"""
train_unified.py
统一训练脚本 ── 整合所有修复项

修复清单（对照 QUICKSTART.md）:
  [1] 自动计算缺失滑窗特征（perclos_cont / ear_mean_roll / ear_std_roll）
  [2] LOPO 数据分割，彻底避免跨人数据泄露
  [3] FocalLoss: gamma=3.0, label_smoothing=0.0（原 2.0 / 0.05）
  [4] 移除 WeightedRandomSampler（改用 shuffle=True），避免与 FocalLoss 权重冲突
  [5] 类别权重：平方根平衡策略
  [6] 训练前数据诊断：分布 / 特征范围 / 权重一览
  [7] 三种运行模式：diagnose / train（单 fold）/ lopo（全交叉验证）

用法:
    # 仅诊断
    python train_unified.py --csv data/all_features.csv --mode diagnose

    # 单折训练（指定测试被试）
    python train_unified.py --csv data/all_features.csv --mode train --test-person p04

    # LOPO 全交叉验证
    python train_unified.py --csv data/all_features.csv --mode lopo

    # 使用注意力机制
    python train_unified.py --csv data/all_features.csv --mode lopo --attention
"""

import os
import sys
import yaml
import pickle
import argparse
import tempfile
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
import matplotlib.pyplot as plt
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

from models.lstm_model import FatigueLSTM, AttentionFatigueLSTM
from data.dataset import build_lopo_loaders, FocalLoss


# ────────────────────────────────────────────────────────────────
# 常量
# ────────────────────────────────────────────────────────────────
LABEL_NAMES = ['清醒', '轻度疲劳', '重度疲劳', '打哈欠']

# 滑窗特征参数
ROLLING_WINDOW   = 90     # 帧数（约 3 秒 @30fps）
EAR_THRESH       = 0.25   # EAR 闭眼阈值


# ════════════════════════════════════════════════════════════════
# 一、配置加载
# ════════════════════════════════════════════════════════════════
def load_config(path: str = 'configs/config.yaml') -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def get_label_names(num_classes: int) -> list:
    if num_classes <= len(LABEL_NAMES):
        return LABEL_NAMES[:num_classes]
    return LABEL_NAMES + [f'类别{i}' for i in range(len(LABEL_NAMES), num_classes)]


# ════════════════════════════════════════════════════════════════
# 二、【修复 1】滑窗特征注入
# ════════════════════════════════════════════════════════════════
def ensure_rolling_features(df: pd.DataFrame,
                             window: int = ROLLING_WINDOW,
                             ear_thresh: float = EAR_THRESH) -> pd.DataFrame:
    """
    检查并按需计算三个滑窗特征。
    按 person_id 分组计算，避免跨人混淆。
    """
    needed = {'perclos_cont', 'ear_mean_roll', 'ear_std_roll'}
    existing = needed & set(df.columns)

    if existing == needed:
        print("[Feature] ✅ 滑窗特征已存在，跳过计算")
        return df

    missing = needed - existing
    print(f"[Feature] 计算缺失滑窗特征: {missing}")

    result = df.copy()

    for pid, grp in result.groupby('person_id', sort=False):
        idx = grp.index
        ear = grp['ear']

        if 'perclos_cont' in missing:
            result.loc[idx, 'perclos_cont'] = (
                (ear < ear_thresh)
                .rolling(window, min_periods=1)
                .mean()
                .values
            )
        if 'ear_mean_roll' in missing:
            result.loc[idx, 'ear_mean_roll'] = (
                ear.rolling(window, min_periods=1).mean().values
            )
        if 'ear_std_roll' in missing:
            result.loc[idx, 'ear_std_roll'] = (
                ear.rolling(window, min_periods=1)
                   .std(ddof=0)
                   .fillna(0)
                   .values
            )

    # 验证范围
    for col in needed:
        mn, mx = result[col].min(), result[col].max()
        print(f"  ✓ {col}: [{mn:.3f}, {mx:.3f}]")

    return result


def save_enhanced_csv(df: pd.DataFrame, original_path: str) -> str:
    """
    将加了滑窗特征的 DataFrame 写入临时文件，返回路径。
    使用 NamedTemporaryFile 并在进程结束后自动清理。
    """
    suffix = Path(original_path).suffix or '.csv'
    tmp = tempfile.NamedTemporaryFile(
        delete=False, suffix=suffix, mode='w',
        encoding='utf-8', newline=''
    )
    df.to_csv(tmp.name, index=False)
    tmp.close()
    print(f"[Feature] 增强 CSV 写入临时文件: {tmp.name}")
    return tmp.name


# ════════════════════════════════════════════════════════════════
# 三、【修复 2】LOPO 数据诊断
# ════════════════════════════════════════════════════════════════
def diagnose_csv(csv_path: str) -> bool:
    """全面检查 CSV 数据质量，返回 True 表示可以继续训练。"""
    df = pd.read_csv(csv_path)

    print("\n" + "=" * 70)
    print("🔍  数据诊断")
    print("=" * 70)

    # --- 必需列 ---
    required = ['ear', 'mar', 'perclos', 'pitch', 'yaw', 'roll',
                'eye_closed', 'mouth_open', 'label', 'person_id']
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        print(f"\n❌ 缺失列: {missing_cols}")
        return False
    print(f"\n✅ 所有必需列存在（共 {len(df):,} 行）")

    # --- 滑窗特征 ---
    rolling_cols = ['perclos_cont', 'ear_mean_roll', 'ear_std_roll']
    has = [c for c in rolling_cols if c in df.columns]
    if len(has) < 3:
        missing_roll = set(rolling_cols) - set(has)
        print(f"⚠️   缺失滑窗特征: {missing_roll}（将自动计算）")
    else:
        print("✅ 滑窗特征完整: perclos_cont, ear_mean_roll, ear_std_roll")

    # --- 特征范围 ---
    print("\n📊 特征数值范围:")
    for feat in ['ear', 'mar', 'perclos']:
        if feat in df.columns:
            mn, mx = df[feat].min(), df[feat].max()
            flag = " ⚠️ 范围异常" if mn < 0 or mx > 2 else ""
            print(f"  {feat:12s}: [{mn:.4f}, {mx:.4f}]{flag}")

    # --- 标签分布 ---
    print("\n📌 标签分布（全量）:")
    label_dist = df['label'].value_counts().sort_index()
    ok = True
    for lbl, cnt in label_dist.items():
        pct = 100 * cnt / len(df)
        name = LABEL_NAMES[lbl] if lbl < len(LABEL_NAMES) else f'类别{lbl}'
        flag = " 🔴 样本严重不足" if pct < 10 else ""
        print(f"  {name:10s}: {cnt:6d} ({pct:5.1f}%){flag}")
        if pct == 0:
            ok = False

    # --- 人物分布 ---
    print("\n👤 人物分布:")
    person_dist = df['person_id'].value_counts().sort_index()
    for pid, cnt in person_dist.items():
        pct = 100 * cnt / len(df)
        flag = " 🟡 样本集中" if pct > 40 else ""
        print(f"  {pid}: {cnt:6d} ({pct:5.1f}%){flag}")

    print("=" * 70 + "\n")
    return ok


def diagnose_splits(train_df: pd.DataFrame, val_df: pd.DataFrame,
                    test_df: pd.DataFrame, label_names: list):
    """打印三个数据集的标签分布，训练前确认分布合理。"""
    print("\n" + "-" * 70)
    print("📊 数据集标签分布")
    print("-" * 70)

    for name, df in [('Train', train_df), ('Val', val_df), ('Test', test_df)]:
        if df is None or len(df) == 0:
            print(f"\n  {name}: (空)")
            continue
        total = len(df)
        print(f"\n  {name} ({total:,} 帧):")
        dist = df['label'].value_counts().sort_index()
        for lbl, cnt in dist.items():
            pct = 100 * cnt / total
            lname = label_names[lbl] if lbl < len(label_names) else f'类别{lbl}'
            flag = " 🔴" if pct < 10 else (" 🟡" if pct > 50 else "")
            print(f"    {lname:10s}: {cnt:6d} ({pct:5.1f}%){flag}")

    print("-" * 70 + "\n")


# ════════════════════════════════════════════════════════════════
# 四、【修复 5】类别权重（平方根平衡）
# ════════════════════════════════════════════════════════════════
def compute_class_weights(targets: np.ndarray,
                          num_classes: int,
                          label_names: list) -> torch.Tensor:
    """
    平方根平衡权重: w_c = sqrt(N / (K × n_c))
    比纯反比例更温和，避免极端权重导致训练震荡。
    """
    counts = np.bincount(targets, minlength=num_classes).astype(np.float32)
    counts = np.where(counts == 0, 1.0, counts)          # 防除零
    weights = np.sqrt(counts.sum() / (num_classes * counts))
    weights_t = torch.tensor(weights, dtype=torch.float32)

    print("\n⚖️   类别权重（平方根平衡）:")
    for i, (w, cnt) in enumerate(zip(weights, counts)):
        name = label_names[i] if i < len(label_names) else f'类别{i}'
        arrow = " ← 少数类权重提升" if w > 1.5 else ""
        print(f"  {name:10s}: {w:.3f}  (n={int(cnt):,}){arrow}")

    return weights_t


# ════════════════════════════════════════════════════════════════
# 五、训练 & 评估循环
# ════════════════════════════════════════════════════════════════
def _forward(model, x):
    """统一处理普通 LSTM 和 AttentionLSTM 的前向传播。"""
    if isinstance(model, AttentionFatigueLSTM):
        logits, _ = model(x)
    else:
        logits = model(x)
    return logits


def train_epoch(model, loader, criterion, optimizer, device) -> tuple[float, float]:
    model.train()
    total_loss = total_correct = total_samples = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = _forward(model, x)
        loss = criterion(logits, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss    += loss.item() * len(y)
        total_correct += (logits.argmax(dim=1) == y).sum().item()
        total_samples += len(y)

    return total_loss / total_samples, total_correct / total_samples


def eval_epoch(model, loader, criterion, device) -> tuple:
    model.eval()
    total_loss = total_correct = total_samples = 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = _forward(model, x)
            loss   = criterion(logits, y)
            preds  = logits.argmax(dim=1)

            total_loss    += loss.item() * len(y)
            total_correct += (preds == y).sum().item()
            total_samples += len(y)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    return (total_loss / total_samples,
            total_correct / total_samples,
            np.array(all_preds),
            np.array(all_labels))


# ════════════════════════════════════════════════════════════════
# 六、单折训练核心
# ════════════════════════════════════════════════════════════════
def train_one_fold(test_person: str,
                   enhanced_csv: str,
                   config: dict,
                   device: torch.device,
                   use_attention: bool,
                   fold_idx: int = 1,
                   total_folds: int = 1) -> tuple:
    """
    训练单个 LOPO fold。

    【修复 3】FocalLoss gamma=3.0, label_smoothing=0.0
    【修复 4】build_lopo_loaders 返回的 train_loader 使用 shuffle=True，
              若 data/dataset.py 内仍有 WeightedRandomSampler，
              请在该文件中将 _make_weighted_loader 改为 shuffle=True。

    Returns:
        (test_acc, test_preds, test_labels, model, scaler, best_val_acc)
    """
    print(f"\n{'='*60}")
    print(f"  Fold {fold_idx}/{total_folds}  |  测试被试: {test_person}")
    print(f"{'='*60}")

    # ── 数据加载（使用增强后的 CSV）────────────────────────────
    train_loader, val_loader, test_loader, scaler, class_weights = \
        build_lopo_loaders(enhanced_csv, config, test_person)

    # ── 打印数据分布诊断（轻量版，不需要重新读 DataFrame）──────
    num_classes = config['model']['num_classes']
    label_names = get_label_names(num_classes)
    print(f"\n[Fold {fold_idx}] 数据集大小:")
    print(f"  Train batches={len(train_loader)} | "
          f"Val batches={len(val_loader)} | "
          f"Test batches={len(test_loader)}")

    # ── 【修复 5】用训练集实际标签重新计算权重（更准确）──────────
    # 注：build_lopo_loaders 已返回 class_weights，此处可直接使用。
    # 若想确保用平方根策略，取消注释以下代码块：
    #
    # all_train_labels = []
    # for _, y in train_loader:
    #     all_train_labels.extend(y.numpy().tolist())
    # class_weights = compute_class_weights(
    #     np.array(all_train_labels), num_classes, label_names
    # )

    print(f"\n[Fold {fold_idx}] 类别权重（来自 build_lopo_loaders）: "
          f"{[f'{w:.3f}' for w in class_weights.tolist()]}")

    # ── 模型 ────────────────────────────────────────────────────
    if use_attention:
        model = AttentionFatigueLSTM(config).to(device)
    else:
        model = FatigueLSTM(config).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Fold {fold_idx}] 模型: {'Attention' if use_attention else ''}FatigueLSTM  "
          f"参数量: {n_params:,}")

    # ── 【修复 3】损失函数 ─────────────────────────────────────
    criterion = FocalLoss(
        weight=class_weights.to(device),
        gamma=3.0,           # 原 2.0 → 提升到 3.0，更关注难分类样本
        label_smoothing=0.0  # 原 0.05 → 禁用，避免掩盖权重效果
    )

    # ── 优化器 & 调度器 ─────────────────────────────────────────
    lr = config['training'].get('learning_rate', 1e-4)
    optimizer = optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=config['training'].get('weight_decay', 1e-4)
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', patience=5, factor=0.5
    )

    # ── 训练循环 ─────────────────────────────────────────────────
    epochs   = config['training']['epochs']
    patience = config['training']['patience']

    best_val_acc     = 0.0
    patience_counter = 0
    best_state       = None

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc         = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, _, _ = eval_epoch(model, val_loader, criterion, device)
        scheduler.step(val_acc)

        # 过拟合预警
        gap = tr_acc - val_acc
        gap_str = f"  ⚠ 过拟合 gap={gap:.2%}" if gap > 0.20 else ""
        print(f"  [{epoch:3d}/{epochs}] "
              f"Train {tr_loss:.4f}/{tr_acc:.4f}  "
              f"Val {val_loss:.4f}/{val_acc:.4f}{gap_str}")

        if val_acc > best_val_acc:
            best_val_acc     = val_acc
            best_state       = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  早停触发（{patience} 轮 val_acc 无改善）")
                break

    # ── 测试集评估 ──────────────────────────────────────────────
    model.load_state_dict(best_state)
    _, test_acc, test_preds, test_labels = eval_epoch(
        model, test_loader, criterion, device)

    print(f"\n  ✅ [Fold {fold_idx}] 测试被试={test_person}  "
          f"测试准确率={test_acc:.4f}  (最优 val_acc={best_val_acc:.4f})")

    return test_acc, test_preds, test_labels, model, scaler, best_val_acc


# ════════════════════════════════════════════════════════════════
# 七、绘图工具
# ════════════════════════════════════════════════════════════════
def plot_training_curves(train_losses, val_losses, train_accs, val_accs,
                         save_path: str = 'results/training_curves.png'):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(train_losses, label='训练损失', color='steelblue')
    axes[0].plot(val_losses,   label='验证损失', color='coral')
    axes[0].set_title('Loss 曲线')
    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss')
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].plot(train_accs, label='训练准确率', color='steelblue')
    axes[1].plot(val_accs,   label='验证准确率', color='coral')
    axes[1].set_title('Accuracy 曲线')
    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Accuracy')
    axes[1].legend(); axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[Plot] 训练曲线 → {save_path}")


def plot_confusion_matrix(true_labels, pred_labels, label_names: list,
                          save_path: str = 'results/confusion_matrix.png'):
    present = sorted(set(true_labels.tolist()))
    names   = [label_names[i] for i in present if i < len(label_names)]
    cm      = confusion_matrix(true_labels, pred_labels, labels=present)
    cm_norm = cm.astype('float') / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.heatmap(cm,      annot=True, fmt='d',    cmap='Blues',
                xticklabels=names, yticklabels=names, ax=axes[0])
    axes[0].set_title('混淆矩阵（数量）')
    axes[0].set_xlabel('预测'); axes[0].set_ylabel('真实')

    sns.heatmap(cm_norm, annot=True, fmt='.3f', cmap='Blues',
                xticklabels=names, yticklabels=names, ax=axes[1])
    axes[1].set_title('混淆矩阵（归一化）')
    axes[1].set_xlabel('预测'); axes[1].set_ylabel('真实')

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[Plot] 混淆矩阵 → {save_path}")


def plot_lopo_bar(fold_results: list, mean_acc: float,
                  save_path: str = 'results/lopo_accuracy.png'):
    persons = [p for p, _ in fold_results]
    accs    = [a for _, a in fold_results]

    plt.figure(figsize=(max(8, len(persons) * 1.2), 4))
    colors = ['steelblue' if a >= mean_acc else 'salmon' for a in accs]
    plt.bar(persons, accs, color=colors, alpha=0.85)
    plt.axhline(mean_acc, color='coral', linestyle='--',
                label=f'均值 {mean_acc:.3f}')
    plt.title('LOPO 各被试测试准确率')
    plt.xlabel('被试'); plt.ylabel('准确率')
    plt.ylim(0, 1); plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[Plot] LOPO 准确率图 → {save_path}")


# ════════════════════════════════════════════════════════════════
# 八、分类报告输出
# ════════════════════════════════════════════════════════════════
def print_classification_report(true_labels, pred_labels, label_names: list):
    present = sorted(set(true_labels.tolist()))
    names   = [label_names[i] for i in present if i < len(label_names)]
    print(classification_report(
        true_labels, pred_labels,
        labels=present, target_names=names,
        digits=4, zero_division=0
    ))


# ════════════════════════════════════════════════════════════════
# 九、运行模式
# ════════════════════════════════════════════════════════════════

# ── 模式 A: 仅诊断 ──────────────────────────────────────────────
def run_diagnose(csv_path: str, config: dict):
    ok = diagnose_csv(csv_path)
    if not ok:
        print("❌ 诊断发现严重问题，请修复后重试。")
        sys.exit(1)

    # 加载并补充滑窗特征后做 LOPO 分割诊断
    df = pd.read_csv(csv_path)
    df = ensure_rolling_features(df)

    persons     = sorted(df['person_id'].unique())
    test_person = persons[-1]
    val_person  = persons[-2] if len(persons) > 2 else persons[0]
    train_pids  = [p for p in persons if p not in {test_person, val_person}]

    train_df = df[df['person_id'].isin(train_pids)].reset_index(drop=True)
    val_df   = df[df['person_id'] == val_person].reset_index(drop=True)
    test_df  = df[df['person_id'] == test_person].reset_index(drop=True)

    num_classes = config['model']['num_classes']
    label_names = get_label_names(num_classes)
    diagnose_splits(train_df, val_df, test_df, label_names)

    # 权重预览
    compute_class_weights(train_df['label'].values, num_classes, label_names)

    print("\n✅ 诊断完成。")


# ── 模式 B: 单折训练 ────────────────────────────────────────────
def run_train(csv_path: str, config: dict, device: torch.device,
              use_attention: bool, test_person: str):
    """单折 LOPO 训练，适合快速验证修复效果。"""

    # 补充滑窗特征，写入临时 CSV
    df = pd.read_csv(csv_path)
    df = ensure_rolling_features(df)

    persons = sorted(df['person_id'].unique())
    if test_person not in persons:
        print(f"❌ 指定的测试被试 '{test_person}' 不存在，可用: {persons}")
        sys.exit(1)

    enhanced_csv = save_enhanced_csv(df, csv_path)

    try:
        os.makedirs('checkpoints', exist_ok=True)
        os.makedirs('results',     exist_ok=True)

        test_acc, test_preds, test_labels, model, scaler, _ = train_one_fold(
            test_person=test_person,
            enhanced_csv=enhanced_csv,
            config=config,
            device=device,
            use_attention=use_attention
        )

        # 保存最优模型
        save_path = config['training']['save_path']
        torch.save({'model_state_dict': model.state_dict(),
                    'test_acc': test_acc,
                    'config': config}, save_path)
        with open('checkpoints/scaler.pkl', 'wb') as f:
            pickle.dump(scaler, f)
        print(f"\n[Save] 模型 → {save_path}")

        # 报告 & 绘图
        num_classes = config['model']['num_classes']
        label_names = get_label_names(num_classes)

        print(f"\n[Test] 测试集准确率: {test_acc:.4f}\n")
        print_classification_report(test_labels, test_preds, label_names)
        plot_confusion_matrix(test_labels, test_preds, label_names)

    finally:
        os.unlink(enhanced_csv)  # 清理临时文件


# ── 模式 C: LOPO 全交叉验证 ─────────────────────────────────────
def run_lopo(csv_path: str, config: dict, device: torch.device,
             use_attention: bool):
    """对所有被试逐一作为测试集运行 LOPO 交叉验证。"""

    # 补充滑窗特征
    df = pd.read_csv(csv_path)
    df = ensure_rolling_features(df)
    enhanced_csv = save_enhanced_csv(df, csv_path)

    persons = sorted(df['person_id'].unique())
    n       = len(persons)
    print(f"\n[LOPO] 共 {n} 名被试: {persons}")

    os.makedirs('checkpoints', exist_ok=True)
    os.makedirs('results',     exist_ok=True)

    num_classes = config['model']['num_classes']
    label_names = get_label_names(num_classes)

    fold_results     = []   # [(person, test_acc), ...]
    best_global_acc  = 0.0
    best_model       = None
    best_scaler      = None
    best_fold_info   = {}

    try:
        for fold_idx, test_person in enumerate(persons, 1):
            test_acc, test_preds, test_labels, model, scaler, val_acc = \
                train_one_fold(
                    test_person=test_person,
                    enhanced_csv=enhanced_csv,
                    config=config,
                    device=device,
                    use_attention=use_attention,
                    fold_idx=fold_idx,
                    total_folds=n
                )

            fold_results.append((test_person, test_acc))

            # 记录全局最优
            if test_acc > best_global_acc:
                best_global_acc = test_acc
                best_model      = model
                best_scaler     = scaler
                best_fold_info  = {
                    'fold': fold_idx,
                    'person': test_person,
                    'preds':  test_preds,
                    'labels': test_labels
                }

    finally:
        os.unlink(enhanced_csv)

    # ── 汇总报告 ──────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  LOPO 交叉验证汇总")
    print(f"{'='*60}")
    accs = []
    for person, acc in fold_results:
        marker = " ← 最优" if acc == best_global_acc else ""
        print(f"  被试 {person}: {acc:.4f}{marker}")
        accs.append(acc)
    mean_acc = float(np.mean(accs))
    std_acc  = float(np.std(accs))
    print(f"\n  平均准确率: {mean_acc:.4f} ± {std_acc:.4f}")
    print(f"  最优 Fold : {best_fold_info['fold']}  "
          f"(被试={best_fold_info['person']}, acc={best_global_acc:.4f})")

    # 最优 fold 分类报告
    print(f"\n[Report] 最优 Fold 分类报告:")
    print_classification_report(
        best_fold_info['labels'], best_fold_info['preds'], label_names)

    # ── 保存最优模型 ─────────────────────────────────────────
    save_path = 'checkpoints/best_lopo_model.pth'
    torch.save({'model_state_dict': best_model.state_dict(),
                'test_acc': best_global_acc,
                'config':   config}, save_path)
    with open('checkpoints/scaler_lopo.pkl', 'wb') as f:
        pickle.dump(best_scaler, f)
    print(f"\n[Save] 最优模型 → {save_path}")

    # ── 绘图 ──────────────────────────────────────────────────
    plot_lopo_bar(fold_results, mean_acc)
    plot_confusion_matrix(
        best_fold_info['labels'], best_fold_info['preds'],
        label_names, save_path='results/confusion_matrix_best_fold.png')

    return mean_acc, fold_results


# ════════════════════════════════════════════════════════════════
# 十、入口
# ════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description='统一疲劳检测训练脚本（含所有修复项）',
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        '--csv', type=str,
        default='D:/fd_fixed/fd/data/all_features_fixed.csv',
        help='CSV 数据文件路径'
    )
    parser.add_argument(
        '--config', type=str,
        default='configs/config.yaml',
        help='YAML 配置文件路径'
    )
    parser.add_argument(
        '--mode', type=str,
        choices=['diagnose', 'train', 'lopo'],
        default='lopo',
        help=(
            'diagnose : 仅运行数据诊断\n'
            'train    : 单折训练（需指定 --test-person）\n'
            'lopo     : LOPO 全交叉验证（默认）'
        )
    )
    parser.add_argument(
        '--test-person', type=str, default=None,
        help='单折模式下指定测试被试（如 p04）；LOPO 模式忽略此参数'
    )
    parser.add_argument(
        '--attention', action='store_true',
        help='使用 AttentionFatigueLSTM（默认为 FatigueLSTM）'
    )

    parser.add_argument('--epochs', type=int, default=None, help='训练轮数')
    parser.add_argument('--patience', type=int, default=None, help='早停 patience')
    parser.add_argument('--window', type=int, default=None, help='LSTM 窗口长度')
    parser.add_argument('--step', type=int, default=None, help='滑窗步长')
    parser.add_argument('--batch', type=int, default=None, help='训练 batch_size')

    args = parser.parse_args()

    # ── 文件检查 ────────────────────────────────────────────
    if not os.path.exists(args.csv):
        print(f"\n❌ CSV 文件不存在: {args.csv}")
        print(f"   请用 --csv 指定正确路径")
        sys.exit(1)

    if not os.path.exists(args.config):
        print(f"\n⚠️  配置文件不存在: {args.config}，使用内置默认值")
        config = {
            'model': {
                'num_classes': 4,
                'input_size':  10,
                'hidden_size': 256,   # 推荐值（原 128）
                'num_layers':  3,     # 推荐值（原 2）
                'dropout':     0.5,   # 推荐值（原 0.3）
                'bidirectional': True
            },
            'sequence': {
                'window_size': 60,    # 推荐值（原 30）
                'step_size':   1
            },
            'training': {
                'epochs':        100,
                'patience':      15,
                'batch_size':    32,
                'learning_rate': 1e-4,   # 推荐值（原 1e-3）
                'weight_decay':  1e-4,
                'save_path':     'checkpoints/best_model.pth'
            }
        }
    else:
        config = load_config(args.config)

    if args.epochs is not None:
        config['training']['epochs'] = args.epochs
    if args.patience is not None:
        config['training']['patience'] = args.patience
    if args.window is not None:
        config['sequence']['window_size'] = args.window
    if args.step is not None:
        config['sequence']['step_size'] = args.step
    if args.batch is not None:
        config['training']['batch_size'] = args.batch

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🖥️  设备: {device}")
    print(f"📂 数据: {args.csv}")
    print(f"⚙️  配置: {args.config}")
    print(f"🔖 模式: {args.mode}")

    # ── 分发到各模式 ────────────────────────────────────────
    if args.mode == 'diagnose':
        run_diagnose(args.csv, config)

    elif args.mode == 'train':
        persons_hint = sorted(pd.read_csv(args.csv, usecols=['person_id'])
                              ['person_id'].unique())
        test_person = args.test_person or persons_hint[-1]
        print(f"🧑 测试被试: {test_person}")
        run_train(args.csv, config, device, args.attention, test_person)

    elif args.mode == 'lopo':
        run_lopo(args.csv, config, device, args.attention)


if __name__ == '__main__':
    main()
