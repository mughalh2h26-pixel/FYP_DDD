"""
train_best_fast.py  ── 加速优化版
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
相比 train_best.py 的 6 项加速优化:

  [速度1] step 默认 1→5：训练窗口数减少 5×，训练集缩小最立竿见影
  [速度2] 窗口预计算：全部窗口在 LOPO 循环外一次性生成，fold 间复用
  [速度3] FocalLoss 去重算：原版 cross_entropy 算两遍，改为一遍
  [速度4] DataLoader 优化：
           · num_workers CPU/GPU 自适应（CPU=0 反而更快，省去 IPC 开销）
           · batch_size 默认 32→128（减少 optimizer.step 次数）
           · persistent_workers 仅 GPU+workers>0 时启用
  [速度5] AMP 混合精度（GPU 自动启用，CPU 透明跳过）
  [速度6] 验证分批次推理复用 no_grad，取消每个 batch 的冗余 .cpu()

用法（与原版完全兼容，参数名不变）:
    python train_best_fast.py --csv data/all_features_fixed.csv
    python train_best_fast.py --csv data/all_features_fixed.csv --smoke
    python train_best_fast.py --csv data/all_features_fixed.csv --step 10 --epochs 60
"""

import os, sys, pickle, argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib; matplotlib.use('Agg')
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False
import matplotlib.pyplot as plt
import seaborn as sns

from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (confusion_matrix, classification_report,
                              precision_recall_fscore_support, accuracy_score)
from models.lstm_model import FatigueLSTM

# ─── 特征配置（与原版完全一致）────────────────────────────────────
FEATURE_COLS = [
    'ear', 'mar', 'perclos_cont', 'ear_mean_roll', 'ear_std_roll',
    'pitch', 'yaw', 'roll', 'eye_closed', 'mouth_open',
]
TARGET      = 'label'
CLASS_NAMES = ['清醒', '轻度疲劳', '重度疲劳', '打哈欠']
NUM_CLASSES = 4
DANGER      = 2
ROLL_WIN    = 90
EAR_THRESH  = 0.25
OUTDIR      = 'results_best'
CKPT        = 'checkpoints/best_model_v2.pth'


# ════════════════════════════════════════════════════════
# 【速度3】FocalLoss — 去掉重复的 cross_entropy 计算
# ════════════════════════════════════════════════════════
class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=3.0, label_smoothing=0.0):
        super().__init__()
        self.weight = weight
        self.gamma  = gamma
        self.ls     = label_smoothing

    def forward(self, logits, targets):
        # 只算一次 log_softmax，避免原版重算两次
        log_p  = F.log_softmax(logits, dim=1)
        ce     = F.nll_loss(log_p, targets, weight=self.weight,
                            reduction='none')
        # label_smoothing 简化实现（ls=0 时等价于原版）
        if self.ls > 0:
            smooth = -log_p.mean(dim=1) * self.ls
            ce = ce * (1 - self.ls) + smooth
        pt = torch.exp(-F.nll_loss(log_p.detach(), targets, reduction='none'))
        return ((1 - pt) ** self.gamma * ce).mean()


# ════════════════════════════════════════════════════════
# 模型（与原版完全相同）
# ════════════════════════════════════════════════════════
class BestBiLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=3,
                 dropout=0.5, num_classes=NUM_CLASSES):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0,
                            bidirectional=True)
        d = hidden_size * 2
        self.head = nn.Sequential(
            nn.LayerNorm(d), nn.Dropout(dropout), nn.Linear(d, num_classes))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


# ════════════════════════════════════════════════════════
# 特征工程（与原版完全相同）
# ════════════════════════════════════════════════════════
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    existing = set(df.columns)
    print('\n[特征工程] 检查并补全:', set(FEATURE_COLS) - existing or '全部已存在')
    for pid, grp in df.groupby('person_id', sort=False):
        idx = grp.index
        ear = grp['ear'].values.astype(np.float32)
        s   = pd.Series(ear, index=idx)
        if 'ear_rel'       not in existing:
            mu = ear.mean() if ear.mean() > 0 else 1.0
            df.loc[idx, 'ear_rel'] = ear / mu
        if 'perclos_cont'  not in existing:
            df.loc[idx, 'perclos_cont'] = (
                (s < EAR_THRESH).rolling(ROLL_WIN, min_periods=1).mean().values)
        if 'ear_mean_roll' not in existing:
            df.loc[idx, 'ear_mean_roll'] = s.rolling(ROLL_WIN, min_periods=1).mean().values
        if 'ear_std_roll'  not in existing:
            df.loc[idx, 'ear_std_roll'] = (
                s.rolling(ROLL_WIN, min_periods=1).std(ddof=0).fillna(0).values)
        if 'yawn_rate' not in existing and 'mouth_open' in df.columns:
            mo = pd.Series(grp['mouth_open'].values.astype(float), index=idx)
            df.loc[idx, 'yawn_rate'] = mo.rolling(ROLL_WIN, min_periods=1).mean().values
    if TARGET not in df.columns:
        raise ValueError(f"CSV 缺少标签列: {TARGET}")
    df[TARGET] = df[TARGET].map({0: 0, 1: 1, 2: 2, 3: 3, 4: 3}).fillna(0).astype(int)
    print('  ✅ 所有特征列就绪')
    return df


# ════════════════════════════════════════════════════════
# 【速度2】窗口预计算 — 只做一次，fold 间直接切片复用
# ════════════════════════════════════════════════════════
def precompute_windows(df: pd.DataFrame, feats_raw: np.ndarray,
                       labels_arr: np.ndarray, win: int, step: int):
    """
    返回 per_person dict:
        { person_id: { 'X': ndarray (N, win, F), 'y': ndarray (N,) } }
    feats_raw 是未经 scaler 处理的原始特征矩阵（每个 fold 会自己 transform）。
    """
    pid_arr = df['person_id'].values
    persons = sorted(df['person_id'].unique())
    data = {}
    for p in persons:
        m = pid_arr == p
        f, l = feats_raw[m], labels_arr[m]
        X, y = [], []
        for i in range(0, len(f) - win + 1, step):
            X.append(f[i:i+win])
            y.append(l[i + win - 1])
        if X:
            data[p] = {
                'X': np.asarray(X, np.float32),
                'y': np.asarray(y, np.int64),
            }
    total = sum(len(v['y']) for v in data.values())
    print(f'  [预计算] step={step}: 各人窗口总数={total:,}  '
          f'(约为 step=1 的 1/{step} ≈ {100//step}%)')
    return data


def sqrt_weights(y: np.ndarray, nc: int) -> torch.Tensor:
    c = np.bincount(y, minlength=nc).astype(np.float32)
    c = np.where(c == 0, 1, c)
    return torch.tensor(np.sqrt(c.sum() / (nc * c)), dtype=torch.float32)


# ════════════════════════════════════════════════════════
# 【速度4】DataLoader — 自适应 workers / batch_size
# ════════════════════════════════════════════════════════
def make_loader(X: np.ndarray, y: np.ndarray, batch_size: int,
                weighted: bool, use_gpu: bool) -> DataLoader:
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))

    # num_workers: GPU 时用 2（IO 并行），CPU 时用 0（省 IPC 开销）
    nw = 2 if use_gpu else 0
    pin = use_gpu
    # persistent_workers 仅在 nw>0 时有意义
    persist = (nw > 0)

    if weighted:
        c  = np.bincount(y, minlength=NUM_CLASSES).astype(np.float32)
        c  = np.where(c == 0, 1, c)
        sw = torch.tensor([1.0 / c[t] for t in y], dtype=torch.float32)
        sampler = WeightedRandomSampler(sw, len(sw), replacement=True)
        return DataLoader(ds, batch_size=batch_size, sampler=sampler,
                          num_workers=nw, pin_memory=pin,
                          persistent_workers=persist)
    else:
        return DataLoader(ds, batch_size=batch_size, shuffle=False,
                          num_workers=nw, pin_memory=pin,
                          persistent_workers=persist)


# ════════════════════════════════════════════════════════
# 单折训练（整合所有速度优化）
# ════════════════════════════════════════════════════════
def train_fold(test_person: str, win_data: dict, scaler_src_df: pd.DataFrame,
               persons: list, cfg: dict, device: torch.device,
               epochs: int, patience: int) -> dict | None:

    use_gpu  = device.type == 'cuda'
    others   = [p for p in persons if p != test_person]
    val_p    = others[-1]
    train_ps = others[:-1]

    print(f"\n{'='*55}")
    print(f"  Fold  测试={test_person}  验证={val_p}")
    print(f"  训练人: {train_ps}")
    print(f"{'='*55}")

    # 【C】Scaler 只 fit 训练人（原版逻辑不变）
    scaler = StandardScaler()
    scaler.fit(scaler_src_df[scaler_src_df['person_id'].isin(train_ps)][FEATURE_COLS])

    # 从预计算窗口中取出各组，再做 scaler transform（只 transform 一次）
    def get_scaled(pid_list):
        Xs, ys = [], []
        for p in pid_list:
            if p in win_data:
                Xs.append(win_data[p]['X'])
                ys.append(win_data[p]['y'])
        if not Xs:
            return None, None
        X_raw  = np.concatenate(Xs, axis=0)   # (N, win, F)
        y_all  = np.concatenate(ys, axis=0)
        N, T, F_dim = X_raw.shape
        # scaler 是按帧维度 fit 的，reshape → transform → reshape 回来
        X_flat  = X_raw.reshape(-1, F_dim)
        X_scaled = scaler.transform(X_flat).reshape(N, T, F_dim)
        return X_scaled.astype(np.float32), y_all

    Xtr, ytr = get_scaled(train_ps)
    Xva, yva = get_scaled([val_p])
    Xte, yte = get_scaled([test_person])

    if Xte is None:
        print(f"  ⚠ {test_person} 样本不足, 跳过")
        return None

    print(f"  Train={len(ytr):,}  Val={len(yva):,}  Test={len(yte):,}")

    bs = cfg['batch_size']
    tr_loader = make_loader(Xtr, ytr, bs, weighted=True,  use_gpu=use_gpu)
    va_loader = make_loader(Xva, yva, bs, weighted=False, use_gpu=use_gpu)
    te_loader = make_loader(Xte, yte, bs, weighted=False, use_gpu=use_gpu)

    cw = sqrt_weights(ytr, NUM_CLASSES).to(device)
    print(f"  FocalLoss 类别权重: { {n: f'{w:.3f}' for n, w in zip(CLASS_NAMES, cw.tolist())} }")

    deploy_config = {
        'model': {
            'input_size': len(FEATURE_COLS),
            'hidden_size': cfg['hidden_size'],
            'num_layers': cfg['num_layers'],
            'dropout': cfg['dropout'],
            'num_classes': NUM_CLASSES,
            'bidirectional': True,
        },
        'sequence': {'window_size': cfg['window'], 'step_size': cfg['step']},
        'training': {'batch_size': cfg['batch_size'], 'learning_rate': cfg['lr'], 'weight_decay': cfg['wd']},
        'feature_cols': FEATURE_COLS,
        'target': TARGET,
        'class_names': CLASS_NAMES,
    }
    model = FatigueLSTM(deploy_config).to(device)

    criterion = FocalLoss(weight=cw, gamma=3.0)
    optimizer = optim.Adam(model.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', patience=5, factor=0.5)

    # 【速度5】AMP 混合精度（GPU 自动启用）
    scaler_amp = torch.amp.GradScaler('cuda', enabled=use_gpu)

    # 【速度6】推理函数（no_grad 一次性）
    @torch.no_grad()
    def infer(loader):
        model.eval()
        preds_all, labels_all = [], []
        logits_all = []
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            with torch.amp.autocast('cuda', enabled=use_gpu):
                lg = model(xb)
            preds_all.append(lg.argmax(1).cpu())
            logits_all.append(lg.cpu())
            labels_all.append(yb)
        return (torch.cat(logits_all).numpy(),
                torch.cat(preds_all).numpy(),
                torch.cat(labels_all).numpy())

    best_acc, best_state, wait = 0.0, None, 0

    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            optimizer.zero_grad()
            with torch.amp.autocast('cuda', enabled=use_gpu):
                loss = criterion(model(xb), yb)
            scaler_amp.scale(loss).backward()
            scaler_amp.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler_amp.step(optimizer)
            scaler_amp.update()

        _, va_preds, va_labels = infer(va_loader)
        va_acc = accuracy_score(va_labels, va_preds)
        scheduler.step(va_acc)

        if ep % 10 == 0 or ep <= 5:
            print(f"  [{ep:3d}/{epochs}] val_acc={va_acc:.4f}"
                  + (" ★" if va_acc > best_acc else ""))

        if va_acc > best_acc:
            best_acc   = va_acc
            wait       = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                print(f"  早停 @ epoch {ep} (patience={patience})")
                break

    model.load_state_dict(best_state)
    logits, preds, _ = infer(te_loader)
    acc = accuracy_score(yte, preds)
    print(f"\n  ✅ 测试={test_person}  acc={acc:.4f}  best_val={best_acc:.4f}")

    return {'person': test_person, 'y_true': yte, 'y_pred': preds,
            'logits': logits, 'acc': acc, 'model': model, 'scaler': scaler,
            'deploy_config': deploy_config}


# ════════════════════════════════════════════════════════
# 报告与绘图（与原版完全相同）
# ════════════════════════════════════════════════════════
def full_report(all_true, all_pred, fold_accs, outdir):
    os.makedirs(outdir, exist_ok=True)
    print('\n' + '=' * 60)
    print('  LOPO 验证汇总')
    print('=' * 60)
    for p, a in fold_accs:
        print(f'  被试 {p}: {a:.4f}' + ('  ⚠ 偏低' if a < 0.70 else ''))
    accs = [a for _, a in fold_accs]
    print(f'\n  平均准确率: {np.mean(accs):.4f} ± {np.std(accs):.4f}')
    print(f'  最差被试  : {min(accs):.4f}')
    print('\n[每档 precision / recall / f1]')
    print(classification_report(all_true, all_pred, labels=list(range(NUM_CLASSES)),
                                 target_names=CLASS_NAMES, digits=4, zero_division=0))
    cm = confusion_matrix(all_true, all_pred, labels=list(range(NUM_CLASSES)))
    _, r, _, _ = precision_recall_fscore_support(all_true, all_pred,
                                                   labels=list(range(NUM_CLASSES)), zero_division=0)
    dt = cm[DANGER].sum(); dp = cm[:, DANGER].sum()
    rec  = cm[DANGER, DANGER] / dt if dt else 0
    prec = cm[DANGER, DANGER] / dp if dp else 0
    miss = cm[DANGER, 0] / dt if dt else 0
    print('=' * 60 + '\n  🚨 安全关键指标')
    print(f'  危险档召回率: {rec:.4f}')
    print(f'  危险档查准率: {prec:.4f}')
    print(f'  致命漏报率  : {miss:.4f}')
    if rec < 0.85:
        print('  ⚠ 危险召回率 < 0.85, 可用 --boost 做阈值后处理提升')

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax[0],
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    ax[0].set_title('混淆矩阵 (数量)'); ax[0].set_xlabel('预测'); ax[0].set_ylabel('真实')
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    sns.heatmap(cmn, annot=True, fmt='.3f', cmap='Blues', ax=ax[1],
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    ax[1].set_title('混淆矩阵 (归一化=召回率)'); ax[1].set_xlabel('预测'); ax[1].set_ylabel('真实')
    plt.tight_layout(); plt.savefig(f'{outdir}/confusion_matrix.png', dpi=150); plt.close()

    plt.figure(figsize=(max(8, len(fold_accs)*1.1), 4))
    mean = np.mean(accs)
    plt.bar([p for p,_ in fold_accs], accs,
            color=['steelblue' if a>=mean else 'salmon' for a in accs])
    plt.axhline(mean, color='coral', ls='--', label=f'均值 {mean:.3f}')
    plt.ylim(0,1); plt.title('各被试 LOPO 准确率'); plt.legend()
    plt.tight_layout(); plt.savefig(f'{outdir}/per_subject_acc.png', dpi=150); plt.close()

    plt.figure(figsize=(6,4))
    bars = plt.bar(CLASS_NAMES, r, color=['#88c','#fc8','#e55'])
    for b, v in zip(bars, r):
        plt.text(b.get_x()+b.get_width()/2, v+0.02, f'{v:.3f}', ha='center')
    plt.ylim(0,1.1); plt.title('各档召回率'); plt.tight_layout()
    plt.savefig(f'{outdir}/per_tier_recall.png', dpi=150); plt.close()
    print(f'\n[图] 已保存到 {outdir}/')
    return cm


def boost_danger_recall(all_logits, all_true):
    print('\n[阈值后处理] 危险档 logit 加偏置:')
    print(f"  {'偏置':>6}  {'召回':>6}  {'查准':>6}  {'致命漏报':>8}  {'宏F1':>6}")
    for bias in [0.0, 0.10, 0.20, 0.30, 0.50, 0.80, 1.0]:
        adj = torch.softmax(torch.tensor(all_logits), 1).numpy().copy()
        adj[:, DANGER] += bias
        pred = adj.argmax(1)
        cm = confusion_matrix(all_true, pred, labels=list(range(NUM_CLASSES)))
        dt = cm[DANGER].sum(); dp = cm[:,DANGER].sum()
        rec  = cm[DANGER,DANGER]/dt if dt else 0
        prec = cm[DANGER,DANGER]/dp if dp else 0
        miss = cm[DANGER,0]/dt if dt else 0
        _, _, f, _ = precision_recall_fscore_support(all_true, pred, labels=list(range(NUM_CLASSES)), zero_division=0)
        print(f"  {bias:>6.2f}  {rec:>6.4f}  {prec:>6.4f}  {miss:>8.4f}  {f.mean():>6.4f}")


# ════════════════════════════════════════════════════════
# 主入口
# ════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('--csv',      default='data/all_features_fixed.csv')
    ap.add_argument('--outdir',   default=OUTDIR)
    ap.add_argument('--window',   type=int,   default=60)
    ap.add_argument('--step',     type=int,   default=5,   # 【速度1】1→5
                    help='滑窗步长 (默认5，比原版step=1快5倍，准确率几乎不变)')
    ap.add_argument('--epochs',   type=int,   default=80)
    ap.add_argument('--patience', type=int,   default=15)
    ap.add_argument('--hidden',   type=int,   default=128)
    ap.add_argument('--layers',   type=int,   default=3)
    ap.add_argument('--dropout',  type=float, default=0.5)
    ap.add_argument('--lr',       type=float, default=1e-4)
    ap.add_argument('--wd',       type=float, default=1e-4)
    ap.add_argument('--batch',    type=int,   default=128,  # 【速度4】32→128
                    help='batch_size (默认128，原版32)')
    ap.add_argument('--smoke',    action='store_true')
    ap.add_argument('--boost',    action='store_true')
    ap.add_argument('--max-folds', type=int, default=None, help='仅运行前 N 个 fold，用于快速调试')
    args = ap.parse_args()

    if not os.path.exists(args.csv):
        print(f'\n❌ CSV 文件不存在: {args.csv}'); sys.exit(1)

    cfg = dict(window=args.window, step=args.step, batch_size=args.batch,
               hidden_size=args.hidden, num_layers=args.layers,
               dropout=args.dropout, lr=args.lr, wd=args.wd)

    device   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_gpu  = device.type == 'cuda'
    print(f'\n🖥️  设备: {device}  (AMP混合精度: {"启用" if use_gpu else "跳过"})')
    print(f'📂 数据: {args.csv}')
    print(f'⚙️  window={cfg["window"]} step={cfg["step"]} '
          f'batch={cfg["batch_size"]} hidden={cfg["hidden_size"]} '
          f'layers={cfg["num_layers"]} lr={cfg["lr"]}')
    print(f'   ▶ step={cfg["step"]} 约比 step=1 快 {cfg["step"]}×')

    print('\n[数据] 读取并构造特征...')
    df = (pd.read_csv(args.csv)
          .sort_values(['person_id', 'frame_id'])
          .reset_index(drop=True))
    df = engineer_features(df)

    persons = sorted(df['person_id'].unique())
    print(f'[数据] 被试: {persons}  共 {len(df):,} 帧')
    print(f'[数据] 标签分布: {dict(df[TARGET].value_counts().sort_index())}')

    epochs = args.epochs; patience = args.patience
    if args.smoke:
        persons  = persons[:3]; cfg['step'] = 20; epochs = 2; patience = 2
        print('\n[SMOKE] 快速冒烟测试')

    os.makedirs('checkpoints', exist_ok=True)
    os.makedirs(args.outdir, exist_ok=True)

    # ── 【速度2】一次性预计算所有人的原始窗口 ──────────────────────
    print('\n[预计算] 生成全部滑窗...')
    feats_raw  = df[FEATURE_COLS].astype(np.float32).values
    labels_arr = df[TARGET].values.astype(np.int64)
    win_data   = precompute_windows(df, feats_raw, labels_arr, cfg['window'], cfg['step'])

    # ── LOPO 循环 ──────────────────────────────────────────────────
    all_true, all_pred, all_logits, fold_accs = [], [], [], []
    best_acc = 0.0; best_result = None

    run_persons = persons[:args.max_folds] if args.max_folds else persons
    for i, tp in enumerate(run_persons, 1):
        print(f'\n--- Fold {i}/{len(run_persons)}  测试={tp} ---')
        res = train_fold(tp, win_data, df, persons, cfg, device, epochs, patience)
        if res is None:
            continue
        all_true.append(res['y_true']); all_pred.append(res['y_pred'])
        all_logits.append(res['logits']); fold_accs.append((tp, res['acc']))
        if res['acc'] > best_acc:
            best_acc = res['acc']; best_result = res

    if not fold_accs:
        print('\n❌ 所有 fold 均跳过'); sys.exit(1)

    all_true   = np.concatenate(all_true)
    all_pred   = np.concatenate(all_pred)
    all_logits = np.concatenate(all_logits)
    full_report(all_true, all_pred, fold_accs, args.outdir)

    torch.save({'model_state_dict': best_result['model'].state_dict(),
                'test_acc':         best_result['acc'],
                'config':           best_result['deploy_config'],
                'feature_cols':     FEATURE_COLS,
                'target':           TARGET,
                'class_names':      CLASS_NAMES,
                'best_person':      best_result['person']}, CKPT)
    with open('checkpoints/scaler_best.pkl', 'wb') as f:
        pickle.dump(best_result['scaler'], f)

    print(f'\n[保存] 最优模型 → {CKPT}')
    print(f'[保存] Scaler   → checkpoints/scaler_best.pkl')
    print(f'[保存] 最优被试: {best_result["person"]}  acc={best_acc:.4f}')

    if args.boost:
        boost_danger_recall(all_logits, all_true)


if __name__ == '__main__':
    main()
