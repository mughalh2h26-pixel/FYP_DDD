"""
data/dataset.py  ——  v3
新增：
  1. 标签合并：5类→4类（重度+严重疲劳合并）
  2. 数据增强：高斯噪声 / 随机缩放 / 时间遮蔽（仅训练集）
  3. LOPO 交叉验证完整支持
"""

import os
import pickle

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.preprocessing import StandardScaler


# ================================================================
# 标签重映射：5类 → 4类
#   原始: 0=清醒  1=轻度疲劳  2=重度疲劳  3=严重疲劳  4=打哈欠
#   合并: 0=清醒  1=轻度疲劳  2=重度/严重疲劳         3=打哈欠
# ================================================================
_LABEL_REMAP = {0: 0, 1: 1, 2: 2, 3: 2, 4: 3}


def remap_labels(labels: np.ndarray) -> np.ndarray:
    return np.array([_LABEL_REMAP[int(l)] for l in labels], dtype=np.int64)


# ================================================================
# 修复问题四：连续 perclos 特征计算
# ================================================================
def _add_continuous_perclos(df: pd.DataFrame, window: int = 90,
                             ear_thresh: float = 0.25) -> pd.DataFrame:
    """
    原始 perclos = rolling(90).mean(eye_closed)，其中 eye_closed 已是 0/1 阈值结果。
    这导致 perclos 大量取 0 或 1，LSTM 看到的是平台而非动态变化。

    改进方案——用 EAR 原始数值计算三个连续特征，替换二值化的 perclos：
      perclos_cont  : 滑窗内 EAR < ear_thresh 的帧占比（0~1 连续）
      ear_mean_roll : 滑窗内 EAR 均值（捕捉眼睛整体开合趋势）
      ear_std_roll  : 滑窗内 EAR 标准差（捕捉闭眼抖动/动态变化）

    保留原始 perclos 列不删除（不破坏其他代码），仅新增三列供 FEATURE_COLS 使用。
    """
    result = df.copy()
    for pid, grp in df.groupby('person_id', sort=False):
        idx = grp.index
        s   = grp['ear']
        result.loc[idx, 'perclos_cont']  = (s < ear_thresh).rolling(window, min_periods=1).mean().values
        result.loc[idx, 'ear_mean_roll'] = s.rolling(window, min_periods=1).mean().values
        result.loc[idx, 'ear_std_roll']  = s.rolling(window, min_periods=1).std(ddof=0).fillna(0).values

    cont = result['perclos_cont']
    print(f"[Dataset] perclos_cont 四分位: "
          f"0%={cont.min():.3f} 25%={cont.quantile(.25):.3f} "
          f"50%={cont.median():.3f} 75%={cont.quantile(.75):.3f} 100%={cont.max():.3f}")
    print(f"[Dataset] perclos_cont 饱和比例: "
          f"==0: {(cont==0).mean():.1%}  ==1: {(cont==1).mean():.1%}  "
          f"(原始 perclos==0: {(df['perclos']==0).mean():.1%}  ==1: {(df['perclos']==1).mean():.1%})")
    return result


# ================================================================
# FocalLoss
# ================================================================
class FocalLoss(nn.Module):
    """
    Focal Loss，签名与 nn.CrossEntropyLoss 完全一致，可直接替换。
    """
    def __init__(self, weight: torch.Tensor = None, gamma: float = 2.0,
                 label_smoothing: float = 0.05):
        super().__init__()
        self.weight          = weight
        self.gamma           = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce    = F.cross_entropy(logits, targets, weight=self.weight,
                                label_smoothing=self.label_smoothing,
                                reduction='none')
        pt    = torch.exp(-F.cross_entropy(logits, targets, reduction='none'))
        focal = (1 - pt) ** self.gamma * ce
        return focal.mean()


# ================================================================
# FatigueDataset
# ================================================================
class FatigueDataset(Dataset):
    """
    驾驶员疲劳检测数据集（4类版）。

    augment=True 时对每个 __getitem__ 实时做随机增强，仅用于训练集。
    """

    # 修复问题四：原始 perclos 为二值化结果，用三个连续特征替换。
    # perclos_cont  = 滑窗内 EAR < 阈值的帧占比（连续 0~1）
    # ear_mean_roll = 滑窗内 EAR 均值
    # ear_std_roll  = 滑窗内 EAR 标准差
    FEATURE_COLS = ['ear', 'mar', 'perclos_cont', 'ear_mean_roll', 'ear_std_roll',
                    'pitch', 'yaw', 'roll', 'eye_closed', 'mouth_open']
    LABEL_NAMES  = {0: '清醒', 1: '轻度疲劳', 2: '重度/严重疲劳', 3: '打哈欠'}

    def __init__(self, csv_path: str, window_size: int = 30,
                 step_size: int = 1, scaler=None,
                 fit_scaler: bool = False, augment: bool = False):
        df = pd.read_csv(csv_path)
        self._init_from_df(df, window_size, step_size, scaler, fit_scaler, augment)

    @classmethod
    def build_from_df(cls, df: pd.DataFrame, window_size: int = 30,
                      step_size: int = 1, scaler=None,
                      fit_scaler: bool = False,
                      augment: bool = False) -> 'FatigueDataset':
        obj = cls.__new__(cls)
        obj._init_from_df(df, window_size, step_size, scaler, fit_scaler, augment)
        return obj

    def _init_from_df(self, df: pd.DataFrame, window_size: int,
                      step_size: int, scaler, fit_scaler: bool, augment: bool):
        self.window_size = window_size
        self.step_size   = step_size
        self.augment     = augment

        # ── 修复问题四：计算连续 perclos 特征（需要 person_id 列）──────
        if 'person_id' in df.columns:
            df = _add_continuous_perclos(df)
        else:
            # 无 person_id 时退化为单人全局计算
            tmp = df.copy()
            tmp['person_id'] = 'all'
            tmp = _add_continuous_perclos(tmp)
            df = tmp

        features_raw = df[self.FEATURE_COLS].values.astype(np.float32)
        labels_raw   = df['label'].values.astype(np.int64)

        # ── 标签合并（5→4类）──────────────────────────────────────
        labels_raw = remap_labels(labels_raw)

        # ── 标准化（只在训练集 fit）────────────────────────────────
        if fit_scaler:
            self.scaler  = StandardScaler()
            features_raw = self.scaler.fit_transform(features_raw)
        elif scaler is not None:
            self.scaler  = scaler
            features_raw = self.scaler.transform(features_raw)
        else:
            self.scaler  = None

        # ── 按人构建滑窗（若有 person_id）──────────────────────────
        if 'person_id' in df.columns:
            all_samples, all_targets = [], []
            persons    = df['person_id'].values
            change_pts = np.where(persons[:-1] != persons[1:])[0] + 1
            starts     = np.concatenate([[0], change_pts])
            ends       = np.concatenate([change_pts, [len(persons)]])

            for s, e in zip(starts, ends):
                f_chunk = features_raw[s:e]
                l_chunk = labels_raw[s:e]
                for i in range(0, len(f_chunk) - window_size + 1, step_size):
                    all_samples.append(f_chunk[i:i + window_size])
                    all_targets.append(l_chunk[i + window_size - 1])

            self.samples = np.array(all_samples, dtype=np.float32)
            self.targets = np.array(all_targets,  dtype=np.int64)
        else:
            samples, targets = [], []
            n = len(features_raw)
            for i in range(0, n - window_size + 1, step_size):
                samples.append(features_raw[i:i + window_size])
                targets.append(labels_raw[i + window_size - 1])
            self.samples = np.array(samples, dtype=np.float32)
            self.targets = np.array(targets, dtype=np.int64)

        n_total = len(self.targets)
        print(f"[Dataset] 样本数: {n_total}  augment={augment}")
        unique, counts = np.unique(self.targets, return_counts=True)
        for u, c in zip(unique, counts):
            print(f"  {self.LABEL_NAMES.get(int(u), u)}: {c} ({100*c/n_total:.1f}%)")

    # ── 数据增强 ───────────────────────────────────────────────────
    def _augment_sample(self, x: np.ndarray) -> np.ndarray:
        """对 (window_size, feature_dim) 序列做随机增强，三种方式可叠加。"""
        # 1. 高斯噪声（70%）：模拟人际面部差异
        if np.random.rand() < 0.7:
            x = x + np.random.normal(0, 0.03, x.shape).astype(np.float32)

        # 2. 随机幅度缩放（50%）：模拟不同人特征量纲差异
        if np.random.rand() < 0.5:
            scale = np.random.uniform(0.85, 1.15, (1, x.shape[1])).astype(np.float32)
            x = x * scale

        # 3. 时间遮蔽（40%）：随机遮蔽1~5帧，增强对遮挡的鲁棒性
        if np.random.rand() < 0.4:
            mask_len   = np.random.randint(1, 6)
            mask_start = np.random.randint(0, max(1, x.shape[0] - mask_len))
            x[mask_start:mask_start + mask_len] = 0.0

        return x

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x = self.samples[idx].copy()
        if self.augment:
            x = self._augment_sample(x)
        return (torch.from_numpy(x),
                torch.tensor(self.targets[idx], dtype=torch.long))

    def save_scaler(self, path: str):
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(self.scaler, f)

    @staticmethod
    def load_scaler(path: str):
        with open(path, 'rb') as f:
            return pickle.load(f)


# ================================================================
# build_dataloaders  ——  普通训练入口
# ================================================================
def build_dataloaders(csv_path: str, config: dict) -> tuple:
    """返回 (train_loader, val_loader, test_loader, scaler, class_weights)"""
    seq_cfg   = config['sequence']
    train_cfg = config['training']

    window_size = seq_cfg['window_size']
    step_size   = seq_cfg.get('step_size', 1)
    batch_size  = train_cfg['batch_size']
    train_ratio = train_cfg.get('train_ratio', 0.70)
    val_ratio   = train_cfg.get('val_ratio',   0.15)

    df_all = pd.read_csv(csv_path)
    print(f"[DataLoader] 读取 {len(df_all)} 帧，列: {list(df_all.columns)}")

    if 'person_id' in df_all.columns and df_all['person_id'].nunique() >= 3:
        return _build_by_person(df_all, window_size, step_size,
                                batch_size, train_cfg, config)
    else:
        print("[DataLoader] person_id 不足或不存在，使用时间顺序切分")
        return _build_by_time(df_all, window_size, step_size,
                              batch_size, train_ratio, val_ratio,
                              train_cfg, config)


# ================================================================
# 按人切分
# ================================================================
def _build_by_person(df_all, window_size, step_size,
                     batch_size, train_cfg, config) -> tuple:
    persons = sorted(df_all['person_id'].unique())
    n       = len(persons)
    print(f"[DataLoader] 发现 {n} 名被试: {persons}")

    # ── 修复：4人时分配为 train=2人 / val=1人 / test=1人 ──────────
    # 原来 val 占2人导致 train 只剩1人，模型无法学到跨人泛化特征。
    # 规则：test 固定最后1人；val 取倒数第2人；其余全部归 train。
    test_persons  = [persons[-1]]
    val_persons   = [persons[-2]]
    train_persons = [p for p in persons
                     if p not in test_persons and p not in val_persons]

    if len(train_persons) < 1:
        raise ValueError(f"[DataLoader] 训练集无人员！请增加受试者数量（当前 {n} 人）。")

    print(f"[DataLoader] 训练={train_persons}({len(train_persons)}人), "
          f"验证={val_persons}({len(val_persons)}人), "
          f"测试={test_persons}({len(test_persons)}人)")

    for split_name, pids in [('Train', train_persons),
                              ('Val',   val_persons),
                              ('Test',  test_persons)]:
        sub  = df_all[df_all['person_id'].isin(pids)]
        dist = sub['label'].value_counts().sort_index().to_dict()
        print(f"  {split_name:5s} {len(sub):6d} 帧 | {dist}")

    train_df = df_all[df_all['person_id'].isin(train_persons)].reset_index(drop=True)
    val_df   = df_all[df_all['person_id'].isin(val_persons)].reset_index(drop=True)
    test_df  = df_all[df_all['person_id'].isin(test_persons)].reset_index(drop=True)

    print("[DataLoader] 构建训练集（逐人滑窗 + 数据增强）...")
    train_set = FatigueDataset.build_from_df(
        train_df, window_size, step_size, fit_scaler=True, augment=True)

    print("[DataLoader] 构建验证集...")
    val_set = FatigueDataset.build_from_df(
        val_df, window_size, step_size, scaler=train_set.scaler, augment=False)

    print("[DataLoader] 构建测试集...")
    test_set = FatigueDataset.build_from_df(
        test_df, window_size, step_size, scaler=train_set.scaler, augment=False)

    class_weights = _compute_class_weights(train_set.targets, config)
    train_loader  = _make_weighted_loader(train_set, train_cfg)
    val_loader    = DataLoader(val_set,  batch_size=batch_size,
                               shuffle=False, num_workers=0)
    test_loader   = DataLoader(test_set, batch_size=batch_size,
                               shuffle=False, num_workers=0)

    print(f"[DataLoader] 最终: Train={len(train_set)}, "
          f"Val={len(val_set)}, Test={len(test_set)}")
    return train_loader, val_loader, test_loader, train_set.scaler, class_weights


# ================================================================
# 时间顺序切分（兜底）
# ================================================================
def _build_by_time(df_all, window_size, step_size,
                   batch_size, train_ratio, val_ratio,
                   train_cfg, config) -> tuple:
    n        = len(df_all)
    n_train  = int(n * train_ratio)
    n_val    = int(n * val_ratio)
    train_df = df_all.iloc[:n_train].reset_index(drop=True)
    val_df   = df_all.iloc[n_train:n_train + n_val].reset_index(drop=True)
    test_df  = df_all.iloc[n_train + n_val:].reset_index(drop=True)

    train_set = FatigueDataset.build_from_df(
        train_df, window_size, step_size, fit_scaler=True, augment=True)
    val_set   = FatigueDataset.build_from_df(
        val_df, window_size, step_size, scaler=train_set.scaler, augment=False)
    test_set  = FatigueDataset.build_from_df(
        test_df, window_size, step_size, scaler=train_set.scaler, augment=False)

    class_weights = _compute_class_weights(train_set.targets, config)
    train_loader  = _make_weighted_loader(train_set, train_cfg)
    val_loader    = DataLoader(val_set,  batch_size=batch_size,
                               shuffle=False, num_workers=0)
    test_loader   = DataLoader(test_set, batch_size=batch_size,
                               shuffle=False, num_workers=0)

    print(f"[DataLoader] 最终: Train={len(train_set)}, "
          f"Val={len(val_set)}, Test={len(test_set)}")
    return train_loader, val_loader, test_loader, train_set.scaler, class_weights


# ================================================================
# LOPO 交叉验证
# ================================================================
def build_lopo_loaders(csv_path: str, config: dict,
                       test_person: str) -> tuple:
    """
    Leave-One-Person-Out：指定一人做测试，训练集启用数据增强。
    """
    seq_cfg     = config['sequence']
    train_cfg   = config['training']
    window_size = seq_cfg['window_size']
    step_size   = seq_cfg.get('step_size', 1)
    batch_size  = train_cfg['batch_size']

    df_all  = pd.read_csv(csv_path)
    persons = sorted(df_all['person_id'].unique())
    others  = [p for p in persons if p != test_person]

    val_person    = others[-1]
    train_persons = others[:-1]

    print(f"[LOPO] Test={test_person}, Val={val_person}, Train={train_persons}")

    train_df = df_all[df_all['person_id'].isin(train_persons)].reset_index(drop=True)
    val_df   = df_all[df_all['person_id'] == val_person].reset_index(drop=True)
    test_df  = df_all[df_all['person_id'] == test_person].reset_index(drop=True)

    train_set = FatigueDataset.build_from_df(
        train_df, window_size, step_size, fit_scaler=True, augment=True)
    val_set   = FatigueDataset.build_from_df(
        val_df, window_size, step_size, scaler=train_set.scaler, augment=False)
    test_set  = FatigueDataset.build_from_df(
        test_df, window_size, step_size, scaler=train_set.scaler, augment=False)

    class_weights = _compute_class_weights(train_set.targets, config)
    train_loader  = _make_weighted_loader(train_set, train_cfg)
    val_loader    = DataLoader(val_set,  batch_size=batch_size,
                               shuffle=False, num_workers=0)
    test_loader   = DataLoader(test_set, batch_size=batch_size,
                               shuffle=False, num_workers=0)

    return train_loader, val_loader, test_loader, train_set.scaler, class_weights


# ================================================================
# 辅助函数
# ================================================================
def _compute_class_weights(targets: np.ndarray, config: dict) -> torch.Tensor:
    num_classes = config['model']['num_classes']
    counts  = np.bincount(targets, minlength=num_classes).astype(np.float32)
    counts  = np.where(counts == 0, 1, counts)
    weights = counts.sum() / (num_classes * counts)
    weights = torch.tensor(weights, dtype=torch.float32)
    print(f"[DataLoader] 类别权重: {[f'{w:.3f}' for w in weights.tolist()]}")
    return weights


def _make_weighted_loader(dataset: FatigueDataset,
                          train_cfg: dict) -> DataLoader:
    targets      = dataset.targets
    class_counts = np.bincount(targets,
                               minlength=int(targets.max()) + 1).astype(np.float32)
    class_counts = np.where(class_counts == 0, 1, class_counts)
    sample_w     = torch.tensor([1.0 / class_counts[t] for t in targets],
                                dtype=torch.float32)
    sampler      = WeightedRandomSampler(sample_w,
                                         num_samples=len(sample_w),
                                         replacement=True)
    return DataLoader(dataset, batch_size=train_cfg['batch_size'],
                      sampler=sampler, num_workers=0, pin_memory=True)


# ================================================================
# FeatureRecorder（采集脚本用，保持不变）
# ================================================================
class FeatureRecorder:
    def __init__(self, save_path: str):
        self.save_path = save_path
        self.records   = []
        self.columns   = [
            'frame_id', 'timestamp',
            'ear', 'mar', 'perclos',
            'perclos_cont', 'ear_mean_roll', 'ear_std_roll',
            'pitch', 'yaw', 'roll',
            'eye_closed', 'mouth_open',
            'label',
            'person_id', 'glasses', 'lighting', 'posture',
        ]

    def add(self, frame_id, timestamp, features, label,
            person_id='unknown', glasses='no',
            lighting='day', posture='normal'):
        self.records.append({
            'frame_id':   frame_id,
            'timestamp':  timestamp,
            'ear':        features['ear'],
            'mar':        features['mar'],
            'perclos':    features.get('perclos',    0.0),
            'pitch':      features.get('pitch',      0.0),
            'yaw':        features.get('yaw',        0.0),
            'roll':       features.get('roll',       0.0),
            'eye_closed': 1 if features.get('eye_closed', False) else 0,
            'mouth_open': 1 if features.get('mouth_open', False) else 0,
            'label':      label,
            'person_id':  person_id,
            'glasses':    glasses,
            'lighting':   lighting,
            'posture':    posture,
        })

    def save(self):
        df       = pd.DataFrame(self.records, columns=self.columns)
        save_dir = os.path.dirname(self.save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        df.to_csv(self.save_path, index=False, encoding='utf-8-sig')
        print(f"[FeatureRecorder] 保存 {len(df)} 条记录至 {self.save_path}")
        return df
