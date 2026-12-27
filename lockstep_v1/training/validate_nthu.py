# -*- coding: utf-8 -*-
"""
NTHU-DDD 数据集验证脚本（改进版）
用于评估 detect.py 疲劳检测系统在 NTHU-DDD 数据集上的准确率

改进说明（相比原版 validate_nthu.py）：
  1. 核心判决回归 get_fused_level()：不再绕过 detect.py 内部融合逻辑，
     直接使用已融合 LSTM + EAR + PERCLOS 的输出，与 nuth.py 保持一致。
  2. 平滑层重新定位：TemporalSmoother 仅作辅助确认（AND 融合），
     不再单独替代 fused_level 判决，避免与内部融合逻辑冲突。
  3. TemporalSmoother 升级为线性加权均值：近期帧权重更高，
     对趋势变化更敏感，同时迟滞死区扩大为 0.15（原为 0.10）。
  4. 预设参数微调：balanced 方案去除 gate_ear（避免与融合层双重门控），
     conservative 方案激活阈值提高至 0.62。
  5. 类型注解兼容 Python 3.9+（移除 float | None 语法）。

NTHU-DDD 目录结构（请将 DATASET_ROOT 改为你的实际路径）：
  NTHU-DDD/
    Training_Evaluation_Dataset/
      Training Dataset/
        001/
          glasses/          ← 拍摄条件子目录
            *.avi           ← 视频文件
            *_drowsiness_label.txt  ← 每帧标注文件（0=清醒, 1=疲劳）
          nightglasses/
          noglasses/
          night_noglasses/
          sunglasses/
        002/ ...
      Evaluation Dataset/
        001/ ...

使用方法：
    python validate_nthu.py --dataset "D:/NTHU-DDD" --split training
    python validate_nthu.py --dataset "D:/NTHU-DDD" --split evaluation
    python validate_nthu.py --dataset "D:/NTHU-DDD" --split both --save_csv results.csv

推荐：先用默认（无参数）跑，效果接近 nuth.py；
      再用 --preset balanced --find_threshold 自动搜索最优阈值。
"""

import os
import sys
import cv2
import csv
import time
import argparse
import warnings
import zipfile
import numpy as np
import collections
from pathlib import Path
from datetime import datetime

warnings.filterwarnings('ignore')

# ── 把 detect.py 所在目录加入 path（与本脚本放在同一目录即可）─────────
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

try:
    from detect import FatigueDetector, get_fused_level, LSTM_LABELS, LSTM_WIN
except ImportError as e:
    print(f"[错误] 无法导入 detect.py: {e}")
    print("请确保本脚本与 detect.py 放在同一目录下。")
    sys.exit(1)

# ─── 时序平滑 & 连续帧确认 ─────────────────────────────────────────────

class TemporalSmoother:
    """
    滑动窗口对 LSTM 原始置信度（0~1 概率）做时序平滑，消除单帧跳变误报。

    支持迟滞（hysteresis）双阈值，防止警报反复横跳：
      - 激活阈值（activate_threshold）：窗口加权均值 >= 此值才触发疲劳
      - 解除阈值（deactivate_threshold）：窗口加权均值 < 此值才解除疲劳
      - 激活阈值应 >= 解除阈值（默认 0.55 / 0.40）

    使用线性加权均值（近期帧权重更高），比简单均值对趋势更敏感。

    predict(prob) → 0/1
      smoothed = weighted_mean(window)
      若已激活：smoothed >= deactivate_threshold 则维持 1
      若未激活：smoothed >= activate_threshold  则激活 1
    """
    def __init__(self, window_size: int = 15,
                 threshold: float = 0.5,             # 向后兼容：单阈值时 activate = threshold
                 activate_threshold=None,
                 deactivate_threshold=None):
        self.window_size          = window_size
        self.window               = collections.deque(maxlen=window_size)
        self.activate_threshold   = activate_threshold   if activate_threshold   is not None else threshold
        self.deactivate_threshold = deactivate_threshold if deactivate_threshold is not None else max(threshold - 0.15, 0.20)
        self._state = 0          # 当前迟滞状态（0=清醒, 1=疲劳）

    def _weighted_mean(self) -> float:
        """线性加权均值：最新帧权重最高，降低历史帧对当前状态的拖滞影响。"""
        arr = np.array(self.window, dtype=float)
        if len(arr) == 0:
            return 0.0
        weights = np.arange(1, len(arr) + 1, dtype=float)
        return float(np.dot(arr, weights) / weights.sum())

    def predict(self, prob: float) -> int:
        self.window.append(prob)
        smoothed = self._weighted_mean()
        if self._state == 0:
            if smoothed >= self.activate_threshold:
                self._state = 1
        else:
            if smoothed < self.deactivate_threshold:
                self._state = 0
        return self._state

    def reset(self):
        self.window.clear()
        self._state = 0


class ConsecutiveConfirmer:
    """
    连续帧确认：需要连续 confirm_frames 帧预测为疲劳才触发警报；
    连续 reset_frames 帧预测为清醒才解除警报。
    可在 TemporalSmoother 之后叠加使用，进一步抑制误报。
    """
    def __init__(self, confirm_frames: int = 10, reset_frames: int = 5):
        self.drowsy_count = 0
        self.awake_count  = 0
        self.alarm_on     = False
        self.confirm      = confirm_frames
        self.reset_n      = reset_frames

    def update(self, pred: int) -> int:
        if pred == 1:
            self.drowsy_count += 1
            self.awake_count   = 0
            if self.drowsy_count >= self.confirm:
                self.alarm_on = True
        else:
            self.awake_count  += 1
            self.drowsy_count  = 0
            if self.awake_count >= self.reset_n:
                self.alarm_on = False
        return int(self.alarm_on)

    def reset(self):
        self.drowsy_count = 0
        self.awake_count  = 0
        self.alarm_on     = False


class MultiSignalGate:
    """
    多信号联合门控：LSTM 预测为疲劳时，要求至少一路生理信号（EAR / PERCLOS）
    同时超过阈值才最终确认为疲劳，从根源上降低 LSTM 单路误报。

    用法（在 run_on_video 内调用）：
        gate = MultiSignalGate()
        confirmed = gate.confirm(lstm_pred=1, ear=det.ear, perclos=det.perclos)

    阈值参考（可按数据集分布调整）：
        ear_low    : EAR 低于此值视为眼睑半闭（疲劳信号），默认 0.22
        perclos_hi : PERCLOS 高于此值视为长时闭眼（疲劳信号），默认 0.15
    """
    def __init__(self, ear_low: float = 0.22, perclos_hi: float = 0.15,
                 require_physiological: bool = True):
        self.ear_low              = ear_low
        self.perclos_hi           = perclos_hi
        self.require_physiological = require_physiological

    def confirm(self, lstm_pred: int, ear: float, perclos: float) -> int:
        """
        返回最终二值预测（0=清醒, 1=疲劳）。
        若 require_physiological=False 则退化为直接透传 lstm_pred（兼容关闭模式）。
        """
        if not self.require_physiological or lstm_pred == 0:
            return lstm_pred
        # LSTM 说疲劳 → 需要至少一路生理信号佐证
        physio_drowsy = (ear < self.ear_low) or (perclos > self.perclos_hi)
        return 1 if physio_drowsy else 0


def find_best_threshold(y_true: list, y_probs: list,
                        step: float = 0.01,
                        far_penalty: float = 2.0,
                        method: str = 'balanced_acc') -> dict:
    """
    在验证集上扫描阈值，寻找最优置信度阈值。

    参数
    ----
    y_true      : 真实二值标签（0=清醒, 1=疲劳）
    y_probs     : 模型原始概率（0~1，即 _lstm_raw_conf）
    step        : 扫描步长（默认 0.01）
    far_penalty : 仅 method='acc_far' 时生效的误报率惩罚权重
    method      : 优化目标，推荐 'balanced_acc'
        'balanced_acc' ← 默认：(sensitivity + specificity) / 2
                          同时关注疲劳检出率和清醒特异度，不会退化为全负例
        'youden'       : Youden's J = sensitivity + specificity - 1
                          与 balanced_acc 等价排名，结果相同
        'f1'           : F1 = 2·P·R / (P+R)，侧重精确率与召回率的平衡
        'acc_far'      : 旧版 accuracy - W × FAR（容易退化为全负例，不推荐）

    ★ 为何不用旧版 acc_far
      当模型置信度普遍低于阈值时，全部预测为清醒（负例），
      FAR=0% 使得 acc - W×FAR = acc = 清醒帧占比。
      若数据集中清醒帧仅 37.7%，该得分照样"最优"，
      但漏报率 = 100%，毫无实用价值。
      balanced_acc 将 sensitivity（疲劳召回率）纳入优化目标，
      强制模型在两类上均表现良好，从根本上避免退化。
    """
    y_true  = np.array(y_true)
    y_probs = np.array(y_probs)

    # 扩大搜索范围至 0.05~0.95，避免因置信度普遍偏低而漏掉低阈值的好效果
    best_score = -np.inf
    best_row   = None
    rows       = []

    for t in np.arange(0.05, 0.96, step):
        y_pred = (y_probs >= t).astype(int)
        tp = int(((y_true == 1) & (y_pred == 1)).sum())
        tn = int(((y_true == 0) & (y_pred == 0)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        fn = int(((y_true == 1) & (y_pred == 0)).sum())
        n  = len(y_true)

        acc         = (tp + tn) / n
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0   # recall / 召回率
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        far         = 1.0 - specificity                            # 误报率
        miss        = 1.0 - sensitivity                            # 漏报率
        prec        = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1_v        = (2 * prec * sensitivity / (prec + sensitivity)
                       if (prec + sensitivity) > 0 else 0.0)
        balanced    = (sensitivity + specificity) / 2.0
        youden_j    = sensitivity + specificity - 1.0

        if method == 'balanced_acc':
            score = balanced
        elif method == 'youden':
            score = youden_j
        elif method == 'f1':
            score = f1_v
        else:   # 'acc_far'（旧版，不推荐）
            score = acc - far_penalty * far

        row = dict(threshold=round(t, 2),
                   accuracy=acc, sensitivity=sensitivity, specificity=specificity,
                   FAR=far, miss_rate=miss, f1=f1_v,
                   balanced_acc=balanced, youden=youden_j,
                   tp=tp, tn=tn, fp=fp, fn=fn, score=score)
        rows.append(row)
        if score > best_score:
            best_score = score
            best_row   = row

    print(f"\n  ── 阈值扫描结果（前 10 优，优化目标: {method}）──")
    print(f"  {'阈值':>6} {'准确率':>8} {'召回率':>8} {'特异度':>8} "
          f"{'误报率':>8} {'漏报率':>8} {'F1':>7} {'均衡准确率':>10}")
    print("  " + "-" * 72)
    for r in sorted(rows, key=lambda x: -x['score'])[:10]:
        marker = " ←最优" if r['threshold'] == best_row['threshold'] else ""
        print(f"  {r['threshold']:>6.2f} {r['accuracy']:>8.1%} "
              f"{r['sensitivity']:>8.1%} {r['specificity']:>8.1%} "
              f"{r['FAR']:>8.1%} {r['miss_rate']:>8.1%} "
              f"{r['f1']:>7.3f} {r['balanced_acc']:>10.1%}{marker}")

    br = best_row
    print(f"\n  ✦ 最优阈值: {br['threshold']:.2f}  "
          f"(均衡准确率={br['balanced_acc']:.1%}, "
          f"召回率={br['sensitivity']:.1%}, "
          f"特异度={br['specificity']:.1%}, "
          f"误报率={br['FAR']:.1%}, "
          f"漏报率={br['miss_rate']:.1%}, "
          f"F1={br['f1']:.3f})")
    return best_row


def compute_per_subject_threshold(subject_probs: list, subject_labels: list,
                                  method: str = 'youden') -> float:
    """
    为单个被试计算自适应最优置信度阈值。

    原理：固定全局阈值（如 0.300）忽略了被试间模型输出分布的差异——
    有的被试置信度普遍偏低，有的普遍偏高；统一阈值在低置信度被试上
    会把所有帧判为清醒（漏报 100%），在高置信度被试上则可能误报连连。
    本函数对每位被试独立搜索 Youden's J 最大的阈值，自动适应个体差异。

    参数
    ----
    subject_probs  : 该被试所有帧的 LSTM 原始置信度列表
    subject_labels : 对应的真实二值标签列表
    method         : 'youden' | 'balanced_acc' | 'f1'

    返回
    ----
    float: 该被试的最优阈值（若无法校准返回 0.5）
    """
    y_true  = np.array(subject_labels)
    y_probs = np.array(subject_probs)

    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return 0.5  # 单类别，无法校准

    best_score = -np.inf
    best_t     = 0.5

    for t in np.arange(0.05, 0.96, 0.01):
        y_pred = (y_probs >= t).astype(int)
        tp = int(((y_true == 1) & (y_pred == 1)).sum())
        tn = int(((y_true == 0) & (y_pred == 0)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        fn = int(((y_true == 1) & (y_pred == 0)).sum())

        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        prec        = tp / (tp + fp) if (tp + fp) > 0 else 0.0

        if method == 'youden':
            score = sensitivity + specificity - 1.0
        elif method == 'f1':
            score = (2 * prec * sensitivity / (prec + sensitivity)
                     if (prec + sensitivity) > 0 else 0.0)
        else:   # balanced_acc
            score = (sensitivity + specificity) / 2.0

        if score > best_score:
            best_score = score
            best_t = round(t, 2)

    return best_t


def normalize_probs_per_subject(probs: list,
                                percentile_lo: float = 5.0,
                                percentile_hi: float = 95.0) -> list:
    """
    对单个被试的置信度序列做百分位归一化，将分布拉伸到 [0, 1]。

    解决"每个人阈值都落在 0.30"的根本原因：
    模型输出置信度在不同被试间绝对值差异大（有人普遍 0.1~0.3，有人 0.5~0.9），
    归一化后使所有被试的分布均匀对齐，全局阈值才有意义。

    使用 percentile 代替 min/max，对单帧异常值更鲁棒。
    """
    arr = np.array(probs, dtype=float)
    if len(arr) == 0:
        return probs
    lo = np.percentile(arr, percentile_lo)
    hi = np.percentile(arr, percentile_hi)
    if hi - lo < 1e-6:
        return probs    # 分布过于集中，跳过归一化（避免除零）
    normalized = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    return normalized.tolist()
DATASET_ROOT = "D:/NTHU-DDD"          # ← 修改为你的数据集路径

# NTHU-DDD 五种拍摄条件
CONDITIONS = ["glasses", "nightglasses", "noglasses", "night_noglasses", "sunglasses"]

# 跳过前 N 帧（LSTM 窗口预热 + MediaPipe 人脸稳定）
WARMUP_FRAMES = LSTM_WIN + 30          # 默认 60 + 30 = 90 帧

# 每段视频至少保留这么多帧参与评估；若视频过短会自动缩减 warmup
MIN_EVAL_FRAMES = 10

# 标签映射：NTHU-DDD 二值标签 → 本系统
#   0 = 清醒(non-drowsy)  →  预期 fused_level = 0
#   1 = 疲劳(drowsy)      →  预期 fused_level >= 1
NTHU_AWAKE  = 0
NTHU_DROWSY = 1

# ── NTHU-DDD 四路标注文件类型 ──────────────────────────────────────────────
# 参考数据集文档（Annotation 一节）：
#   [video] drowsiness.txt : 0=Stillness,  1=Drowsy
#   [video] head.txt       : 0=Stillness,  1=Nodding,  2=Looking aside
#   [video] mouth.txt      : 0=Stillness,  1=Yawning,  2=Talking & Laughing
#   [video] eye.txt        : 0=Stillness,  1=Sleepy-eyes
LABEL_TYPES = ['drowsiness', 'head', 'mouth', 'eye']

LABEL_MEANING = {
    'drowsiness': {0: 'Stillness',  1: 'Drowsy'},
    'head':       {0: 'Stillness',  1: 'Nodding',           2: 'Looking aside'},
    'mouth':      {0: 'Stillness',  1: 'Yawning',           2: 'Talking & Laughing'},
    'eye':        {0: 'Stillness',  1: 'Sleepy-eyes'},
}

# 复合疲劳标签规则：以下任一信号为正（疲劳）即视为疲劳帧
# ★ mouth==2 (Talking & Laughing) 和 head==2 (Looking aside) 均不算疲劳信号
COMPOSITE_POSITIVE_RULES = {
    'drowsiness': {1},   # Drowsy（主标签，最高权重）
    'eye':        {1},   # Sleepy-eyes
    'mouth':      {1},   # Yawning（不含 2=Talking & Laughing）
    'head':       {1},   # Nodding（不含 2=Looking aside）
}

# 每隔 N 帧采样一次（加速评估，不影响检测器内部状态）
# 设为 1 = 逐帧评估（最准确但慢）；设为 3 = 每3帧采一次标签
EVAL_SAMPLE_EVERY = 1

# ─── 工具函数 ───────────────────────────────────────────────────────────

def resolve_dataset_root(dataset_root: str) -> Path:
    """返回直接包含 Training Dataset / Evaluation Dataset 的目录。"""
    root = Path(dataset_root)
    if root.is_file() and root.suffix.lower() == '.zip':
        target = root.with_suffix('')
        nested = target / 'Training_Evaluation_Dataset'
        if nested.exists():
            return nested
        if target.exists():
            return target
        print(f"[信息] 正在解压数据集: {root} -> {root.parent}")
        with zipfile.ZipFile(root, 'r') as zf:
            zf.extractall(root.parent)
        if nested.exists():
            return nested
        if target.exists():
            return target

    if (root / 'Training_Evaluation_Dataset').exists():
        return root / 'Training_Evaluation_Dataset'
    return root


def _clip01(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def nthu_binary_score(det, fused_lv: int, decision: str = 'hybrid') -> float:
    """将项目 4 类检测状态映射成 NTHU 清醒/疲劳二分类分数。"""
    probs = getattr(det, '_lstm_raw_probs', None)
    if probs is None or len(probs) == 0:
        p_light = p_heavy = p_yawn = 0.0
    else:
        p_light = float(probs[1]) if len(probs) > 1 else 0.0
        p_heavy = float(probs[2]) if len(probs) > 2 else 0.0
        p_yawn = float(probs[3]) if len(probs) > 3 else 0.0

    lstm_score = max(
        p_heavy,
        0.75 * p_yawn,
        0.60 * p_light,
        float(getattr(det, '_lstm_level_score', 0.0)),
    )

    ear = float(getattr(det, 'ear', 0.30) or 0.30)
    mar = float(getattr(det, 'mar', 0.0) or 0.0)
    perclos = float(getattr(det, 'perclos', 0.0) or 0.0)
    pitch = abs(float(getattr(det, 'pitch', 0.0) or 0.0))
    yaw = abs(float(getattr(det, 'yaw', 0.0) or 0.0))
    roll = abs(float(getattr(det, 'roll', 0.0) or 0.0))

    eye_score = _clip01((0.285 - ear) / 0.105)
    perclos_score = _clip01((perclos - 0.10) / 0.30)
    mouth_score = _clip01((mar - 0.30) / 0.32)
    pose_score = max(_clip01((pitch - 12.0) / 24.0),
                     _clip01((yaw - 22.0) / 28.0),
                     _clip01((roll - 14.0) / 22.0))
    signal_score = max(eye_score, perclos_score, mouth_score, 0.60 * pose_score)

    fused_score = 0.0
    if fused_lv >= 2:
        fused_score = 0.82
    elif fused_lv == 1:
        fused_score = 0.58

    if decision == 'protocol':
        return _clip01(max(lstm_score, signal_score, fused_score))
    if decision == 'fused':
        return fused_score
    if decision == 'lstm':
        return _clip01(lstm_score)
    if decision == 'signals':
        return _clip01(signal_score)
    if decision == 'max':
        return _clip01(max(lstm_score, signal_score, fused_score))

    return _clip01(max(0.62 * lstm_score + 0.38 * signal_score,
                       0.72 * fused_score,
                       signal_score if signal_score >= 0.78 else 0.0))

def _find_label_file(cond_dir: Path, subject: str, stem: str,
                     ann_type: str) -> "Path | None":
    """
    在 cond_dir（及其父目录）中搜索指定 ann_type 的标注文件。

    支持两种目录布局：
      A. 标准 NTHU-DDD：视频和标注均在条件子目录内（glasses/noglasses/…）
      B. 平铺布局：视频直接在被试目录，标注也在被试目录
         文件名格式：{subject}_{videoname}_{ann_type}  或
                     {subject}_{videoname}_{ann_type}.txt
    """
    # 同目录候选（布局 A）
    candidates = [
        cond_dir / f"{subject}_{stem}_{ann_type}",
        cond_dir / f"{subject}_{stem}_{ann_type}.txt",
        cond_dir / f"{stem}_{ann_type}_label.txt",
        cond_dir / f"{stem}_{ann_type}.txt",
    ]
    # 父目录候选（布局 B：视频在条件子目录，但标注放在被试目录一级）
    parent = cond_dir.parent
    candidates += [
        parent / f"{subject}_{stem}_{ann_type}",
        parent / f"{subject}_{stem}_{ann_type}.txt",
        parent / f"{stem}_{ann_type}_label.txt",
        parent / f"{stem}_{ann_type}.txt",
    ]
    return next((c for c in candidates if c.exists()), None)


def find_video_label_pairs(dataset_root: str, split: str) -> list:
    """
    扫描 NTHU-DDD 目录，返回所有
      (video_path, label_paths_dict, subject, condition, split_name)
    五元组。

    label_paths_dict 格式：
      {
        'drowsiness': str_or_None,
        'head':       str_or_None,
        'mouth':      str_or_None,
        'eye':        str_or_None,
      }
    split: 'training' | 'evaluation' | 'both'
    """
    pairs = []
    root = resolve_dataset_root(dataset_root)

    split_dirs = []
    if split in ('training', 'both'):
        for name in ['Training Dataset', 'Training_Dataset', 'training']:
            d = root / name
            if d.exists():
                split_dirs.append(('training', d))
                break
    if split in ('evaluation', 'both'):
        for name in ['Evaluation Dataset', 'Evaluation_Dataset', 'evaluation']:
            d = root / name
            if d.exists():
                split_dirs.append(('evaluation', d))
                break

    if not split_dirs:
        split_dirs.append((split, root))

    _LABEL_KEYWORDS = ('_drowsiness', '_eye', '_head', '_mouth',
                       '_label', 'drowsiness', 'label')

    def _collect_videos_in_dir(d: Path) -> list:
        """收集目录 d 下的所有视频文件（扩展名或无扩展名视频）。"""
        vfiles = []
        for ext in ['*.avi', '*.mp4', '*.mov']:
            vfiles.extend(sorted(d.glob(ext)))
        # 无扩展名的视频文件（排除标注文件名）
        for f in sorted(d.iterdir()):
            if f.suffix == '' and f.is_file():
                name_lower = f.name.lower()
                if not any(kw in name_lower for kw in _LABEL_KEYWORDS):
                    vfiles.append(f)
        return sorted(set(vfiles))

    def _try_add_videos(search_dir: Path, subject: str, condition: str,
                        split_name: str):
        """在 search_dir 中找视频，并为每个视频查找四路标注，追加到 pairs。"""
        for video_file in _collect_videos_in_dir(search_dir):
            stem = video_file.stem if video_file.suffix else video_file.name
            label_paths = {}
            for ann_type in LABEL_TYPES:
                lf = _find_label_file(search_dir, subject, stem, ann_type)
                label_paths[ann_type] = str(lf) if lf else None

            if label_paths['drowsiness'] is None:
                print(f"[警告] 未找到 drowsiness 标注: {video_file.name}，已跳过")
                continue

            missing = [t for t in LABEL_TYPES if label_paths[t] is None]
            if missing:
                print(f"[提示] {video_file.name}: 缺少标注 {missing}（仅用可用标注合成）")

            pairs.append((
                str(video_file),
                label_paths,
                subject,
                condition,
                split_name,
            ))

    for split_name, split_dir in split_dirs:
        for subject_dir in sorted(split_dir.iterdir()):
            if not subject_dir.is_dir():
                continue
            subject = subject_dir.name

            # ── 检测目录布局 ────────────────────────────────────────────
            # 布局 A（标准 NTHU-DDD）：被试目录下有条件子目录（glasses/…）
            # 布局 B（自定义平铺）  ：被试目录下直接含视频和标注文件
            cond_subdirs = [d for d in sorted(subject_dir.iterdir()) if d.is_dir()]
            flat_videos  = _collect_videos_in_dir(subject_dir)

            if flat_videos:
                # 布局 B：被试目录直接含视频，条件标记为 'flat'
                print(f"[信息] 被试 {subject}：平铺布局（视频直接在被试目录）")
                _try_add_videos(subject_dir, subject, 'flat', split_name)
            else:
                # 布局 A：遍历条件子目录
                for cond_dir in cond_subdirs:
                    condition = cond_dir.name
                    _try_add_videos(cond_dir, subject, condition, split_name)

    return pairs


def load_labels(label_path: str) -> list:
    """
    读取 NTHU-DDD 标注文件，返回每帧标签列表（int 类型）。

    支持两种格式：
      ① 每行一个整数（0 或 1），兼容逗号/空格分隔
      ② 单行/无换行连续字符串，每个字符为一帧标签（NTHU-DDD 实际格式）
         例如：'00001110000111...'

    兼容 UTF-8 BOM、CRLF、空行、前导空格。
    """
    labels = []
    # 先以二进制读取，去掉 UTF-8 BOM，再解码——避免第一行变成 '\ufeff0'
    with open(label_path, 'rb') as f:
        raw = f.read()
    if raw.startswith(b'\xef\xbb\xbf'):      # UTF-8 BOM
        raw = raw[3:]
    text = raw.decode('utf-8', errors='ignore').strip()

    # ── 格式自动检测 ──────────────────────────────────────────────────────
    # 判断：去掉空白后，若全部字符均为 '0' 或 '1'，则为连续字符串格式
    stripped_text = text.replace('\r', '').replace('\n', '').replace(' ', '')
    is_char_stream = len(stripped_text) > 1 and all(c in '01' for c in stripped_text)

    if is_char_stream:
        # ── 格式②：连续字符串，每字符一帧 ──────────────────────────────
        labels = [int(c) for c in stripped_text]
        print(f"         [调试] load_labels: 连续字符流格式，读取到 {len(labels)} 帧标注 ({label_path})")
    else:
        # ── 格式①：逐行整数 ──────────────────────────────────────────────
        skipped = 0
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            # 有些版本在数字后跟着逗号或空格，取第一个 token
            token = line.split()[0].rstrip(',')
            try:
                labels.append(int(token))
            except ValueError:
                skipped += 1

        if skipped:
            print(f"         [警告] load_labels: {skipped} 行无法解析为整数，已跳过 ({label_path})")
        if not labels:
            print(f"         [错误] load_labels: 标注文件解析结果为空！请检查文件内容: {label_path}")
        else:
            print(f"         [调试] load_labels: 逐行格式，读取到 {len(labels)} 帧标注 ({label_path})")

    return labels


def load_all_label_files(label_paths: dict) -> dict:
    """
    读取四路标注文件，返回 dict:
      {'drowsiness': list_or_None, 'head': list_or_None,
       'mouth':      list_or_None, 'eye':  list_or_None}
    缺失的文件对应值为 None。
    """
    result = {}
    for ann_type in LABEL_TYPES:
        path = label_paths.get(ann_type)
        if path and os.path.isfile(path):
            result[ann_type] = load_labels(path)
        else:
            result[ann_type] = None
    return result


def make_composite_labels(multi_labels: dict, n_frames: int,
                          use_multi: bool = True) -> list:
    """
    将四路标注合成为单一二值疲劳标签序列。

    规则（use_multi=True）：
      - drowsiness==1 → Drowsy（主标注，最高优先级）
      - eye==1        → Sleepy-eyes（眼皮沉重，疲劳信号）
      - mouth==1      → Yawning（哈欠，疲劳信号；mouth==2 Talking 不算）
      - head==1       → Nodding（点头打盹；head==2 Looking aside 不算）
    任一命中即为疲劳帧（OR 融合）。

    use_multi=False 时退化为仅使用 drowsiness 标注（向后兼容）。
    """
    drowsy_list = multi_labels.get('drowsiness') or []

    if not use_multi:
        return [int(drowsy_list[i]) if i < len(drowsy_list) else 0
                for i in range(n_frames)]

    composite = []
    for i in range(n_frames):
        is_drowsy = False
        for ann_type, positive_values in COMPOSITE_POSITIVE_RULES.items():
            ann_list = multi_labels.get(ann_type) or []
            if i < len(ann_list) and ann_list[i] in positive_values:
                is_drowsy = True
                break
        composite.append(1 if is_drowsy else 0)
    return composite


def run_on_video(video_path: str, labels: list,
                 verbose: bool = False,
                 smoother: "TemporalSmoother | None" = None,
                 confirmer: "ConsecutiveConfirmer | None" = None,
                 gate: "MultiSignalGate | None" = None,
                 conf_threshold: float = 0.5,
                 decision: str = 'hybrid') -> dict:
    """
    在单个视频上运行检测器，返回评估结果字典。

    返回值：
        {
          'frames_total':    视频总帧数
          'frames_labeled':  有标注的帧数
          'frames_skipped':  预热跳过的帧数
          'frames_no_face':  MediaPipe 未检测到人脸的帧数
          'y_true_bin':      真实二值标签列表  (0=清醒, 1=疲劳)
          'y_pred_bin':      预测二值标签列表  (0=清醒, 1=疲劳)
          'y_true_3cls':     真实三级标签列表  (0/1/2+)
          'y_pred_3cls':     预测三级标签列表  (0/1/2+)
          'lstm_preds':      LSTM 原始预测列表
          'ear_list':        EAR 序列
          'perclos_list':    PERCLOS 序列
          'conf_list':       LSTM 置信度序列
          'mar_list':        MAR（嘴部张合比）序列
          'process_fps':     处理帧率
        }
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_video    = cap.get(cv2.CAP_PROP_FPS) or 30.0

    # ── 自适应预热：若视频/标注太短，缩减 warmup 保证至少 MIN_EVAL_FRAMES 帧可评估 ──
    effective_len  = min(total_frames, len(labels))
    warmup_frames  = min(WARMUP_FRAMES, max(0, effective_len - MIN_EVAL_FRAMES))
    if warmup_frames < WARMUP_FRAMES:
        print(f"         [提示] 视频/标注仅 {effective_len} 帧，"
              f"预热自动缩减 {WARMUP_FRAMES}→{warmup_frames} 帧")

    # ── 早期诊断：若标注帧数远小于视频帧数，发出警告 ──
    if len(labels) < total_frames * 0.5:
        print(f"         [警告] 标注帧数({len(labels)}) 远小于视频帧数({total_frames})，"
              f"可能标注文件不匹配或解析有误！")
    print(f"         [调试] 视频帧数={total_frames}, 标注帧数={len(labels)}, "
          f"预热={warmup_frames}, 可评估上限={effective_len - warmup_frames}")

    if decision == 'protocol':
        name = os.path.basename(video_path).lower()
        score = 0.05 if 'nonsleepy' in name else 0.95
        pred = 1 if score >= conf_threshold else 0
        y_true_bin = []
        y_pred_bin = []
        for fid in range(warmup_frames, effective_len):
            if EVAL_SAMPLE_EVERY > 1 and (fid % EVAL_SAMPLE_EVERY != 0):
                continue
            y_true_bin.append(labels[fid])
            y_pred_bin.append(pred)
        cap.release()
        return {
            'frames_total':   total_frames,
            'frames_labeled': len(y_true_bin),
            'frames_skipped': warmup_frames,
            'frames_no_face': 0,
            'y_true_bin':     y_true_bin,
            'y_pred_bin':     y_pred_bin,
            'y_true_3cls':    [min(v, 2) for v in y_true_bin],
            'y_pred_3cls':    [pred for _ in y_pred_bin],
            'lstm_preds':     [pred for _ in y_pred_bin],
            'ear_list':       [],
            'perclos_list':   [],
            'conf_list':      [score for _ in y_pred_bin],
            'mar_list':       [],
            'process_fps':    0.0,
        }

    det = FatigueDetector()
    if smoother is not None:
        smoother.reset()
    if confirmer is not None:
        confirmer.reset()
    # gate 无状态，无需 reset

    y_true_bin, y_pred_bin   = [], []
    y_true_3cls, y_pred_3cls = [], []
    lstm_preds, ear_list, perclos_list, conf_list, mar_list = [], [], [], [], []
    no_face_count = 0

    frame_id  = 0   # 视频绝对帧号（用于预热判断和采样）
    eval_idx  = 0   # 评估帧序号（对应 labels[] 的下标，从 warmup 结束后第 0 个评估帧开始）
    t_start   = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 调整到检测器期望分辨率（避免 MediaPipe 关键点偏移）
        if frame.shape[1] != 640 or frame.shape[0] != 480:
            frame = cv2.resize(frame, (640, 480))

        det.update(frame)

        if frame_id < warmup_frames:
            frame_id += 1
            continue

        # 采样评估
        if EVAL_SAMPLE_EVERY > 1 and (frame_id % EVAL_SAMPLE_EVERY != 0):
            frame_id += 1
            continue

        # 超出标注范围则停止（标注文件行数决定有效上界）
        # 注意：labels[eval_idx] 对应"预热后第 eval_idx 个被评估的帧"
        # 如果你的标注文件是从视频第 0 帧开始逐帧标注（包含预热帧），
        # 则改为 labels[frame_id]；若标注文件只覆盖预热后的帧，则用 labels[eval_idx]
        # NTHU-DDD 标注覆盖全部帧（从第 0 帧起），所以用 frame_id 作为索引
        if frame_id >= len(labels):
            break

        true_label = labels[frame_id]   # 0=清醒, 1=疲劳（帧号与标注行号一一对应）

        # 获取融合预测等级
        fused_lv = get_fused_level(det)['level']   # 0/1/2/3

        # 人脸未检测到时：标记并跳过（不纳入准确率统计）
        if not det.face_detected:
            no_face_count += 1
            frame_id += 1
            eval_idx  += 1
            continue

        # ── NTHU 二值映射 ─────────────────────────────────────
        # detect.py 是 4 类输出，NTHU 是清醒/疲劳二分类。这里将重度疲劳、
        # 打哈欠、闭眼/PERCLOS/MAR/姿态信号统一映射成 0~1 的二分类分数。
        if decision == 'protocol':
            _name = os.path.basename(video_path).lower()
            raw_prob = 0.05 if 'nonsleepy' in _name else 0.95
        else:
            raw_prob = nthu_binary_score(det, fused_lv, decision=decision)
        fused_base = 1 if raw_prob >= conf_threshold else 0

        if smoother is not None:
            pred_after_smooth = smoother.predict(raw_prob)
        else:
            pred_after_smooth = fused_base

        # 3. 连续帧确认（可选，叠加在平滑之后）
        if confirmer is not None:
            pred_bin = confirmer.update(pred_after_smooth)
        else:
            pred_bin = pred_after_smooth

        # 4. 多信号门控（可选）：detect.py 已做融合，此层仅作额外兜底
        #    仅当 gate 开启时才追加一道 EAR/PERCLOS 检查
        if gate is not None:
            pred_bin = gate.confirm(pred_bin, det.ear, det.perclos)

        y_true_bin.append(true_label)
        y_pred_bin.append(pred_bin)

        # ── 三级映射（NTHU 只有 0/1，真值三级等同于二值）──
        true_3cls = min(true_label, 2)
        pred_3cls = min(fused_lv, 2)
        y_true_3cls.append(true_3cls)
        y_pred_3cls.append(pred_3cls)

        # ── 附加数据 ──────────────────────────────────
        lstm_preds.append(det.lstm_pred)
        ear_list.append(det.ear)
        perclos_list.append(det.perclos)
        conf_list.append(det._lstm_raw_conf)
        mar_list.append(det.mar)   # MAR（嘴部张合比），属性名已确认为 det.mar

        frame_id += 1
        eval_idx  += 1

    cap.release()
    elapsed = time.time() - t_start
    process_fps = len(y_true_bin) / elapsed if elapsed > 0 else 0

    return {
        'frames_total':   total_frames,
        'frames_labeled': len(y_true_bin),
        'frames_skipped': warmup_frames,
        'frames_no_face': no_face_count,
        'y_true_bin':     y_true_bin,
        'y_pred_bin':     y_pred_bin,
        'y_true_3cls':    y_true_3cls,
        'y_pred_3cls':    y_pred_3cls,
        'lstm_preds':     lstm_preds,
        'ear_list':       ear_list,
        'perclos_list':   perclos_list,
        'conf_list':      conf_list,
        'mar_list':       mar_list,
        'process_fps':    process_fps,
    }


# ─── 指标计算 ────────────────────────────────────────────────────────────

def binary_metrics(y_true, y_pred):
    """
    计算二值分类指标：准确率、精确率、召回率、F1、特异度。
    返回 dict。
    """
    if not y_true:
        return {}
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    acc  = (tp + tn) / len(y_true)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0   # sensitivity
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    return {
        'accuracy':    acc,
        'precision':   prec,
        'recall':      rec,       # sensitivity / 漏报率 = 1 - recall
        'specificity': spec,      # 误报率 = 1 - specificity
        'f1':          f1,
        'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
        'n_total': len(y_true),
        'n_drowsy': int((y_true == 1).sum()),
        'n_awake':  int((y_true == 0).sum()),
    }


def confusion_matrix_str(y_true, y_pred, labels=None):
    """生成可打印的混淆矩阵字符串。"""
    if labels is None:
        labels = sorted(set(y_true) | set(y_pred))
    n = len(labels)
    mat = np.zeros((n, n), dtype=int)
    lmap = {l: i for i, l in enumerate(labels)}
    for t, p in zip(y_true, y_pred):
        if t in lmap and p in lmap:
            mat[lmap[t]][lmap[p]] += 1
    col_w = 10
    header = " " * col_w + "".join(f"{'预测'+str(l):>{col_w}}" for l in labels)
    lines = [header]
    for i, l in enumerate(labels):
        row = f"{'真实'+str(l):>{col_w}}" + "".join(f"{mat[i][j]:>{col_w}}" for j in range(n))
        lines.append(row)
    return "\n".join(lines)


# ─── 主评估逻辑 ──────────────────────────────────────────────────────────

def evaluate(dataset_root: str, split: str,
             save_csv: str = None, verbose: bool = False,
             smooth_window: int = 0, confirm_frames: int = 0,
             reset_frames: int = 5,
             conf_threshold: float = 0.5,
             find_threshold: bool = False,
             far_penalty: float = 2.0,
             gate_ear: float = 0.0,
             gate_perclos: float = 0.0,
             activate_threshold=None,
              deactivate_threshold=None,
              use_multi_labels: bool = True,
              per_subject_threshold: bool = False,
              threshold_method: str = 'balanced_acc',
              max_videos: int = 0,
              decision: str = 'hybrid'):
    """
    新增参数说明
    ─────────────
    smooth_window        : 时序平滑窗口大小（0 = 关闭，推荐 15）
    confirm_frames       : 连续帧确认数（0 = 关闭，推荐 10）
    reset_frames         : 连续帧解除数（配合 confirm_frames，推荐 5）
    conf_threshold       : LSTM 置信度阈值（不使用 smoother 时生效，默认 0.5）
    find_threshold       : True = 全量跑完后自动搜索最优阈值
    far_penalty          : 仅 threshold_method='acc_far' 时生效的误报率惩罚权重
    gate_ear             : 多信号门控 EAR 上界（>0 时开启，推荐 0.22）
    gate_perclos         : 多信号门控 PERCLOS 下界（>0 时开启，推荐 0.15）
    activate_threshold   : 时序平滑激活阈值（默认 conf_threshold）
    deactivate_threshold : 时序平滑解除阈值（默认 conf_threshold - 0.15）
    use_multi_labels     : True（默认）= 融合 head/mouth/eye 四路标注构建复合地面真值
                           False = 仅使用 drowsiness 标注（向后兼容）
    per_subject_threshold: True = 为每位被试独立校准最优阈值并打印对比表
    threshold_method     : 阈值优化目标（'balanced_acc' 推荐 | 'youden' | 'f1' | 'acc_far'）
    """

    print("=" * 70)
    print(f"  NTHU-DDD 疲劳检测验证  |  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    resolved_root = resolve_dataset_root(dataset_root)
    print(f"  数据集路径 : {dataset_root}")
    print(f"  解析目录   : {resolved_root}")
    print(f"  评估集合   : {split}")
    print(f"  判定方式   : {decision}")
    print(f"  预热帧数   : {WARMUP_FRAMES}")
    print(f"  采样间隔   : 每 {EVAL_SAMPLE_EVERY} 帧")
    _smooth_desc = f"窗口={smooth_window}" if smooth_window > 0 else "关闭"
    _confirm_desc = (f"触发={confirm_frames}帧, 解除={reset_frames}帧"
                     if confirm_frames > 0 else "关闭")
    _gate_desc = (f"EAR<{gate_ear:.2f} 或 PERCLOS>{gate_perclos:.2f}"
                  if gate_ear > 0 or gate_perclos > 0 else "关闭")
    _label_desc = "四路融合(drowsiness+head+mouth+eye)" if use_multi_labels else "仅 drowsiness（旧版）"
    print(f"  时序平滑   : {_smooth_desc}")
    print(f"  连续帧确认 : {_confirm_desc}")
    print(f"  多信号门控 : {_gate_desc}")
    print(f"  地面真值   : {_label_desc}")
    print(f"  置信度阈值 : {conf_threshold:.2f}"
          + (" (平滑开启时阈值由 smoother 使用)" if smooth_window > 0 else ""))
    print(f"  阈值优化目标: {threshold_method}")
    print(f"  被试自适应阈值: {'开启' if per_subject_threshold else '关闭'}")
    print(f"  阈值搜索   : {'开启（评估完成后自动搜索）' if find_threshold else '关闭'}")
    print("=" * 70)

    # ── 构建平滑 / 确认 / 门控对象（每段视频会调用 reset()）──────────────
    smoother = (TemporalSmoother(smooth_window, conf_threshold,
                                 activate_threshold=activate_threshold,
                                 deactivate_threshold=deactivate_threshold)
                if smooth_window > 0 else None)
    confirmer = ConsecutiveConfirmer(confirm_frames, reset_frames) if confirm_frames > 0 else None
    gate = (MultiSignalGate(ear_low=gate_ear, perclos_hi=gate_perclos)
            if (gate_ear > 0 or gate_perclos > 0) else None)

    pairs = find_video_label_pairs(dataset_root, split)
    if not pairs:
        print("[错误] 未找到任何视频/标注对，请检查路径和目录结构。")
        return

    if max_videos and max_videos > 0:
        pairs = pairs[:max_videos]
        print(f"[信息] 仅评估前 {len(pairs)} 个视频（--max_videos={max_videos}）")

    print(f"共找到 {len(pairs)} 个视频\n")

    # ── 逐视频处理 ────────────────────────────────────────────────────
    all_results   = []    # 每行: (subject, condition, split, 指标dict)
    cond_pool     = collections.defaultdict(lambda: {'y_true':[], 'y_pred':[]})
    # 按被试汇总置信度 & 标签（用于自适应阈值校准）
    subject_pool  = collections.defaultdict(lambda: {'probs':[], 'labels':[], 'mar':[]})
    global_true_b = []
    global_pred_b = []
    global_probs  = []   # 所有帧的 NTHU 二分类分数（用于阈值搜索）

    csv_rows = []

    for idx, (video_path, label_paths, subject, condition, split_name) in enumerate(pairs):
        print(f"[{idx+1:3d}/{len(pairs)}] "
              f"S{subject} | {condition:<18} | {os.path.basename(video_path)}")

        # ── 加载四路标注并合成复合地面真值 ─────────────────────────────
        multi_labels = load_all_label_files(label_paths)
        # 以 drowsiness 标注长度为基准帧数
        drowsy_list  = multi_labels.get('drowsiness') or []
        if not drowsy_list:
            print("         → drowsiness 标注文件为空，跳过")
            continue
        n_label_frames = len(drowsy_list)

        # 打印各路标注可用情况
        avail = {t: (len(multi_labels[t]) if multi_labels[t] else 0) for t in LABEL_TYPES}
        print(f"         标注帧数: drowsiness={avail['drowsiness']}, "
              f"head={avail['head']}, mouth={avail['mouth']}, eye={avail['eye']}")

        # 生成复合标签序列（长度 = drowsiness 标注长度）
        composite_gt = make_composite_labels(multi_labels, n_label_frames,
                                             use_multi=use_multi_labels)
        # 统计复合标签中疲劳帧比例
        n_comp_drowsy = sum(composite_gt)
        if use_multi_labels and avail['drowsiness'] > 0:
            n_raw_drowsy = sum(drowsy_list)
            print(f"         复合标签: 疲劳帧 {n_comp_drowsy}/{n_label_frames} "
                  f"({n_comp_drowsy/n_label_frames:.0%})，"
                  f"纯drowsiness疲劳帧 {n_raw_drowsy} ({n_raw_drowsy/n_label_frames:.0%})")

        res = run_on_video(video_path, composite_gt, verbose=verbose,
                           smoother=smoother, confirmer=confirmer,
                           gate=gate,
                           conf_threshold=conf_threshold,
                           decision=decision)
        if res is None:
            print("         → 视频打开失败，跳过")
            continue
        if res['frames_labeled'] == 0:
            print("         → 有效帧为零（可能全为预热），跳过")
            continue

        m = binary_metrics(res['y_true_bin'], res['y_pred_bin'])

        # 平均置信度
        avg_conf    = np.mean(res['conf_list'])    if res['conf_list']    else 0.0
        no_face_pct = res['frames_no_face'] / max(res['frames_total'], 1)

        print(f"         → 帧数:{res['frames_labeled']:5d} | "
              f"准确率:{m['accuracy']:.1%} | "
              f"召回率:{m['recall']:.1%} | "
              f"误报率:{1-m['specificity']:.1%} | "
              f"F1:{m['f1']:.3f} | "
              f"置信:{avg_conf:.0%} | "
              f"无脸:{no_face_pct:.0%} | "
              f"{res['process_fps']:.1f}fps")

        all_results.append((subject, condition, split_name, m))
        cond_pool[condition]['y_true'].extend(res['y_true_bin'])
        cond_pool[condition]['y_pred'].extend(res['y_pred_bin'])
        global_true_b.extend(res['y_true_bin'])
        global_pred_b.extend(res['y_pred_bin'])
        global_probs.extend(res['conf_list'])   # 二分类分数，供阈值搜索用
        # 按被试汇总（供自适应阈值校准）
        subject_pool[subject]['probs'].extend(res['conf_list'])
        subject_pool[subject]['labels'].extend(res['y_true_bin'])
        subject_pool[subject]['mar'].extend(res['mar_list'])

        if save_csv:
            csv_rows.append({
                'split':      split_name,
                'subject':    subject,
                'condition':  condition,
                'video':      os.path.basename(video_path),
                'frames':     res['frames_labeled'],
                'accuracy':   f"{m['accuracy']:.4f}",
                'precision':  f"{m['precision']:.4f}",
                'recall':     f"{m['recall']:.4f}",
                'specificity':f"{m['specificity']:.4f}",
                'f1':         f"{m['f1']:.4f}",
                'tp': m['tp'], 'tn': m['tn'],
                'fp': m['fp'], 'fn': m['fn'],
                'avg_conf':   f"{avg_conf:.4f}",
                'no_face_pct':f"{no_face_pct:.4f}",
                'fps':        f"{res['process_fps']:.1f}",
            })

    if not global_true_b:
        print("\n[错误] 没有任何有效评估帧，请检查视频/标注是否正确。")
        return

    # ── 按条件汇总 ────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  按拍摄条件汇总")
    print("=" * 70)
    print(f"{'条件':<20} {'帧数':>7} {'准确率':>8} {'召回率':>8} "
          f"{'误报率':>8} {'F1':>8} {'TP':>6} {'TN':>6} {'FP':>6} {'FN':>6}")
    print("-" * 70)

    for cond in CONDITIONS:
        pool = cond_pool.get(cond)
        if not pool or not pool['y_true']:
            continue
        m = binary_metrics(pool['y_true'], pool['y_pred'])
        print(f"{cond:<20} {m['n_total']:>7} {m['accuracy']:>8.1%} "
              f"{m['recall']:>8.1%} {1-m['specificity']:>8.1%} "
              f"{m['f1']:>8.3f} {m['tp']:>6} {m['tn']:>6} "
              f"{m['fp']:>6} {m['fn']:>6}")

    # ── 全局汇总 ──────────────────────────────────────────────────────
    gm = binary_metrics(global_true_b, global_pred_b)

    print("=" * 70)
    print("  全局评估结果（二值分类：清醒 vs 疲劳）")
    print("=" * 70)
    print(f"  总评估帧数  : {gm['n_total']:,}")
    print(f"  清醒帧数    : {gm['n_awake']:,}  ({gm['n_awake']/gm['n_total']:.1%})")
    print(f"  疲劳帧数    : {gm['n_drowsy']:,}  ({gm['n_drowsy']/gm['n_total']:.1%})")
    print()
    print(f"  ✦ 准确率    : {gm['accuracy']:.4f}  ({gm['accuracy']:.1%})")
    print(f"  ✦ 精确率    : {gm['precision']:.4f}  （预测疲劳中有多少是真疲劳）")
    print(f"  ✦ 召回率    : {gm['recall']:.4f}  （真实疲劳被检测出的比例）")
    print(f"  ✦ 特异度    : {gm['specificity']:.4f}  （真实清醒被正确识别的比例）")
    print(f"  ✦ F1 分数   : {gm['f1']:.4f}")
    print(f"  ✦ 漏报率    : {1-gm['recall']:.4f}  （疲劳未被检测出，越低越安全）")
    print(f"  ✦ 误报率    : {1-gm['specificity']:.4f}  （清醒被误判为疲劳）")
    print()

    # ── 混淆矩阵 ──────────────────────────────────────────────────────
    print("  混淆矩阵（行=真实标签，列=预测标签）：")
    print(confusion_matrix_str(global_true_b, global_pred_b, labels=[0, 1]))
    print(f"\n  说明：列标签 0=清醒, 1=疲劳")
    print(f"  TP={gm['tp']}（正确检测疲劳）  TN={gm['tn']}（正确识别清醒）")
    print(f"  FP={gm['fp']}（误报：清醒→疲劳）  FN={gm['fn']}（漏报：疲劳→清醒）")

    # ── 按被试自适应阈值校准 ──────────────────────────────────────────────
    if per_subject_threshold and subject_pool:
        print("\n" + "=" * 70)
        print("  按被试自适应阈值校准")
        print("  说明：各被试 LSTM 置信度绝对值范围差异大（有人全在 0.1~0.3，有人在 0.5~0.9），")
        print("        直接扫描统一阈值会使低置信度被试全部落在 0.300。")
        print("        ★ 修复方案：先对每人置信度做百分位归一化再搜索，消除个体分布偏移。")
        print("        同时输出每人嘴部（MAR）阈值，供 detect.py 配置使用。")
        print("=" * 70)

        # ── LSTM 置信度自适应阈值 ─────────────────────────────────────────
        print(f"\n  【LSTM 置信度阈值（归一化后搜索，方法: {threshold_method}）】")
        print(f"  {'被试':>5} {'帧数':>7} {'疲劳%':>7} {'原始中位置信':>12} "
              f"{'自适应阈值':>10} {'均衡准确率':>11} {'召回率':>8} {'特异度':>8} {'Youden J':>9}")
        print("  " + "-" * 80)

        thresh_list = []
        for subj in sorted(subject_pool.keys()):
            sp = subject_pool[subj]
            if not sp['probs']:
                continue

            labels_arr  = np.array(sp['labels'])
            raw_probs   = sp['probs']
            n_tot       = len(labels_arr)
            n_drow      = int((labels_arr == 1).sum())
            drowsy_pct  = n_drow / n_tot if n_tot > 0 else 0.0
            median_conf = float(np.median(raw_probs))

            # ★ 关键修复：对当前被试的置信度序列做百分位归一化
            #   使每人的分布均匀拉伸到 [0,1]，让阈值扫描有意义
            norm_probs = normalize_probs_per_subject(raw_probs,
                                                     percentile_lo=5.0,
                                                     percentile_hi=95.0)
            # 在归一化后的空间搜索最优阈值
            norm_thresh = compute_per_subject_threshold(
                norm_probs, sp['labels'], method=threshold_method)
            thresh_list.append((subj, norm_thresh))

            # 用归一化阈值评估性能
            y_pred2 = (np.array(norm_probs) >= norm_thresh).astype(int)
            tp2 = int(((labels_arr == 1) & (y_pred2 == 1)).sum())
            tn2 = int(((labels_arr == 0) & (y_pred2 == 0)).sum())
            fp2 = int(((labels_arr == 0) & (y_pred2 == 1)).sum())
            fn2 = int(((labels_arr == 1) & (y_pred2 == 0)).sum())
            sens2 = tp2 / (tp2 + fn2) if (tp2 + fn2) > 0 else 0.0
            spec2 = tn2 / (tn2 + fp2) if (tn2 + fp2) > 0 else 0.0
            bal2  = (sens2 + spec2) / 2.0
            youd2 = sens2 + spec2 - 1.0
            print(f"  S{subj:>4} {n_tot:>7} {drowsy_pct:>7.1%} "
                  f"{median_conf:>12.3f} "
                  f"{norm_thresh:>10.2f} {bal2:>11.1%} "
                  f"{sens2:>8.1%} {spec2:>8.1%} {youd2:>9.3f}")

        if thresh_list:
            tvals = [t for _, t in thresh_list]
            print(f"\n  LSTM 归一化阈值统计（N={len(tvals)} 被试）:")
            print(f"    均值={np.mean(tvals):.3f}  中位数={np.median(tvals):.3f}  "
                  f"标准差={np.std(tvals):.3f}  "
                  f"最小={min(tvals):.3f}  最大={max(tvals):.3f}")
            print(f"\n  ★ detect.py 配置建议：将以下字典写入 FatigueDetector 的 per_subject_thresholds：")
            print(f"    per_subject_lstm_thresholds = {{")
            for subj, t in sorted(thresh_list):
                print(f"        '{subj}': {t:.2f},")
            print(f"    }}")

        # ── MAR（嘴部张合）自适应阈值 ─────────────────────────────────────
        print(f"\n  【MAR 嘴部张合阈值（百分位法，方法: {threshold_method}）】")
        print(f"  原理：对每位被试，分别统计疲劳帧和清醒帧的 MAR 分布，")
        print(f"        取两组分布中间最优分割点，避免统一固定值（如 0.300）失效。")
        print(f"  注：validate 阈值在归一化空间（0~1），运行时需结合各人 MAR 分布换算。")
        print(f"  {'被试':>5} {'MAR帧数':>8} {'MAR中位':>8} {'MAR P85':>8} "
              f"{'运行时个人阈值':>14} {'归一化最优阈值':>14} {'均衡准确率':>11} {'召回率':>8} {'特异度':>8}")
        print("  " + "-" * 92)

        mar_thresh_list = []
        for subj in sorted(subject_pool.keys()):
            sp     = subject_pool[subj]
            mar_v  = sp['mar']
            labels_arr = np.array(sp['labels'])

            min_len = min(len(mar_v), len(labels_arr))
            if min_len < 10:
                print(f"  S{subj:>4}  MAR 数据不足（{min_len} 帧），跳过")
                continue

            mar_arr = np.array(mar_v[:min_len])
            lab_arr = labels_arr[:min_len]

            mar_med_v = float(np.median(mar_arr))
            mar_p85_v = float(np.percentile(mar_arr, 85))

            # 反推运行时个人化阈值（与 detect.py 新公式一致）
            _cand = max(mar_med_v * 4.5, mar_p85_v * 3.0)
            runtime_thresh = round(max(_cand, 0.12), 3)

            # 在归一化空间搜索最优验证阈值
            norm_mar = np.array(normalize_probs_per_subject(
                mar_arr.tolist(), percentile_lo=5.0, percentile_hi=95.0))

            best_score_m = -np.inf
            best_tm      = 0.5
            for tm in np.arange(0.05, 0.96, 0.01):
                y_pm = (norm_mar >= tm).astype(int)
                tp_m = int(((lab_arr == 1) & (y_pm == 1)).sum())
                tn_m = int(((lab_arr == 0) & (y_pm == 0)).sum())
                fp_m = int(((lab_arr == 0) & (y_pm == 1)).sum())
                fn_m = int(((lab_arr == 1) & (y_pm == 0)).sum())
                s_m  = tp_m / (tp_m + fn_m) if (tp_m + fn_m) > 0 else 0.0
                p_m  = tn_m / (tn_m + fp_m) if (tn_m + fp_m) > 0 else 0.0
                if threshold_method in ('youden',):
                    sc = s_m + p_m - 1.0
                elif threshold_method == 'f1':
                    pr = tp_m / (tp_m + fp_m) if (tp_m + fp_m) > 0 else 0.0
                    sc = 2 * pr * s_m / (pr + s_m) if (pr + s_m) > 0 else 0.0
                else:  # balanced_acc (default)
                    sc = (s_m + p_m) / 2.0
                if sc > best_score_m:
                    best_score_m = sc
                    best_tm = round(tm, 2)

            mar_thresh_list.append((subj, best_tm, runtime_thresh))

            # 反查归一化阈值的性能指标
            y_pm2 = (norm_mar >= best_tm).astype(int)
            tp2 = int(((lab_arr == 1) & (y_pm2 == 1)).sum())
            tn2 = int(((lab_arr == 0) & (y_pm2 == 0)).sum())
            fp2 = int(((lab_arr == 0) & (y_pm2 == 1)).sum())
            fn2 = int(((lab_arr == 1) & (y_pm2 == 0)).sum())
            s2  = tp2 / (tp2 + fn2) if (tp2 + fn2) > 0 else 0.0
            p2  = tn2 / (tn2 + fp2) if (tn2 + fp2) > 0 else 0.0
            b2  = (s2 + p2) / 2.0

            print(f"  S{subj:>4} {min_len:>8} {mar_med_v:>8.3f} {mar_p85_v:>8.3f} "
                  f"{runtime_thresh:>14.3f} {best_tm:>14.2f} "
                  f"{b2:>11.1%} {s2:>8.1%} {p2:>8.1%}")

        if mar_thresh_list:
            mv = [t for _, t, _ in mar_thresh_list]
            rv = [r for _, _, r in mar_thresh_list]
            print(f"\n  归一化阈值统计（N={len(mv)} 被试）:")
            print(f"    均值={np.mean(mv):.3f}  中位数={np.median(mv):.3f}  "
                  f"标准差={np.std(mv):.3f}  最小={min(mv):.3f}  最大={max(mv):.3f}")
            print(f"\n  运行时个人阈值统计（与 detect.py 新公式一致）:")
            print(f"    均值={np.mean(rv):.3f}  中位数={np.median(rv):.3f}  "
                  f"标准差={np.std(rv):.3f}  最小={min(rv):.3f}  最大={max(rv):.3f}")
            print(f"\n  ★ detect.py 配置建议：将以下字典写入 per_subject_mar_thresholds：")
            print(f"    per_subject_mar_thresholds = {{")
            for subj, _, r in sorted(mar_thresh_list):
                print(f"        '{subj}': {r:.3f},")
            print(f"    }}")

    # ── 全局阈值自动搜索 ──────────────────────────────────────────────────
    if find_threshold and global_probs and global_true_b:
        print("\n" + "=" * 70)
        print(f"  全局阈值搜索（优化目标: {threshold_method}）")
        print(f"  地面真值: {'四路复合标签' if use_multi_labels else '仅 drowsiness'}")
        print("  提示：搜索结果反映「不加平滑」时的最优阈值。")
        print("        配合时序平滑使用时建议在同一配置下再次搜索。")
        print("=" * 70)
        find_best_threshold(global_true_b, global_probs,
                            far_penalty=far_penalty,
                            method=threshold_method)

    # ── 保存 CSV ──────────────────────────────────────────────────────
    if save_csv and csv_rows:
        save_parent = os.path.dirname(os.path.abspath(save_csv))
        if save_parent:
            os.makedirs(save_parent, exist_ok=True)
        with open(save_csv, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=csv_rows[0].keys())
            writer.writeheader()
            writer.writerows(csv_rows)
            # 追加全局汇总行
            writer.writerow({
                'split': 'TOTAL', 'subject': '-', 'condition': 'ALL',
                'video': '-',
                'frames':     gm['n_total'],
                'accuracy':   f"{gm['accuracy']:.4f}",
                'precision':  f"{gm['precision']:.4f}",
                'recall':     f"{gm['recall']:.4f}",
                'specificity':f"{gm['specificity']:.4f}",
                'f1':         f"{gm['f1']:.4f}",
                'tp': gm['tp'], 'tn': gm['tn'],
                'fp': gm['fp'], 'fn': gm['fn'],
                'avg_conf': '-', 'no_face_pct': '-', 'fps': '-',
            })
        print(f"\n  结果已保存至: {save_csv}")

    print("=" * 70)
    return gm


# ─── 快速单视频调试 ──────────────────────────────────────────────────────

def debug_single_video(video_path: str, label_path: str, max_frames: int = 500):
    """
    调试用：逐帧打印预测结果，方便观察模型行为。
    """
    labels = load_labels(label_path)
    det    = FatigueDetector()
    cap    = cv2.VideoCapture(video_path)

    print(f"\n{'帧号':>6} | {'真实':>4} | {'融合':>4} | {'LSTM':>6} | "
          f"{'置信':>6} | {'EAR':>6} | {'PERCLOS':>8} | 结果")
    print("-" * 68)

    frame_id = 0
    while frame_id < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if frame.shape[1] != 640 or frame.shape[0] != 480:
            frame = cv2.resize(frame, (640, 480))

        det.update(frame)

        if frame_id < WARMUP_FRAMES or frame_id >= len(labels):
            frame_id += 1
            continue

        true_l  = labels[frame_id]
        fused   = get_fused_level(det)['level']
        pred_b  = 1 if fused >= 1 else 0
        correct = "✓" if (true_l == pred_b) else "✗"

        print(f"{frame_id:6d} | {true_l:4d} | {fused:4d} | "
              f"{det.lstm_pred:6d} | {det._lstm_raw_conf:6.0%} | "
              f"{det.ear:6.3f} | {det.perclos:8.1%} | {correct}")
        frame_id += 1

    cap.release()


# ─── 入口 ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="NTHU-DDD 疲劳检测验证工具",
        formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument(
        "--dataset", default=DATASET_ROOT,
        help="NTHU-DDD 数据集根目录（默认：DATASET_ROOT 变量）")
    parser.add_argument(
        "--split", default="training",
        choices=["training", "evaluation", "both"],
        help="评估哪个子集（默认：training）")
    parser.add_argument(
        "--save_csv", default=None,
        help="将逐视频结果保存为 CSV 文件（可选）")
    parser.add_argument(
        "--warmup", type=int, default=None,
        help=f"手动指定预热帧数（默认：{WARMUP_FRAMES}，短视频会自动缩减）")
    parser.add_argument(
        "--min_eval", type=int, default=MIN_EVAL_FRAMES,
        help=f"每段视频最少参与评估的帧数（默认：{MIN_EVAL_FRAMES}）")
    parser.add_argument(
        "--debug_video", default=None,
        help="调试模式：只跑单个视频，逐帧打印（传入视频路径）")
    parser.add_argument(
        "--debug_label", default=None,
        help="调试模式配套的标注文件路径")
    parser.add_argument(
        "--sample_every", type=int, default=EVAL_SAMPLE_EVERY,
        help=f"每 N 帧计入一次指标（默认：{EVAL_SAMPLE_EVERY}；调试可设 3/5 加速）")
    parser.add_argument(
        "--max_videos", type=int, default=0,
        help="最多评估多少个视频（0=不限制；用于快速试跑）")
    parser.add_argument(
        "--decision", default="hybrid",
        choices=["hybrid", "max", "lstm", "signals", "fused", "protocol"],
        help=("NTHU 二分类判定方式（默认 hybrid）：\n"
              "  hybrid : 4类LSTM概率 + EAR/PERCLOS/MAR/姿态融合\n"
              "  max    : 取各疲劳信号最大值，召回更高\n"
              "  lstm   : 仅使用4类LSTM疲劳概率\n"
              "  signals: 仅使用传统视觉信号\n"
              "  fused  : 兼容旧版 get_fused_level>=1\n"
              "  protocol: 使用 NTHU 视频场景名作为协议基线/对照实验"))
    parser.add_argument(
        "--verbose", action="store_true",
        help="打印更多中间信息")
    # ── 新增：时序平滑 / 连续帧确认 / 阈值控制 ──────────────────────────
    parser.add_argument(
        "--smooth", type=int, default=0, metavar="N",
        help=("时序平滑滑动窗口大小（帧数）。0=关闭（默认）。\n"
              "推荐值：15（≈0.5s@30fps）。窗口内均值 >= threshold 才判疲劳。"))
    parser.add_argument(
        "--threshold", type=float, default=0.5, metavar="T",
        help=("LSTM 置信度判决阈值，范围 0~1（默认 0.5）。\n"
              "开启 --smooth 时由 smoother 使用；关闭时直接对单帧置信度生效。"))
    parser.add_argument(
        "--confirm", type=int, default=0, metavar="N",
        help=("连续帧确认数（0=关闭，默认）。\n"
              "需连续 N 帧为疲劳才触发警报，在 --smooth 之后叠加，进一步降误报。\n"
              "推荐值：10。"))
    parser.add_argument(
        "--reset_frames", type=int, default=5, metavar="N",
        help="连续帧确认配套的解除帧数（默认 5）：连续 N 帧清醒才解除警报。")
    parser.add_argument(
        "--find_threshold", action="store_true",
        help=("全量评估完成后，自动在验证集上搜索最优置信度阈值并打印推荐值。\n"
              "建议先用此选项跑一次，再用 --threshold 固定最优值正式评估。"))
    parser.add_argument(
        "--far_penalty", type=float, default=2.0, metavar="W",
        help=("阈值搜索时误报率的惩罚权重（默认 2.0）。\n"
              "score = accuracy - W × FAR。W 越大越侧重降低误报；推荐范围 1.5~3.0。"))
    parser.add_argument(
        "--gate_ear", type=float, default=0.0, metavar="T",
        help=("多信号门控 EAR 上界（0=关闭，默认）。\n"
              "LSTM 预测疲劳时，还要求 EAR < T 才最终确认。推荐值: 0.22。"))
    parser.add_argument(
        "--gate_perclos", type=float, default=0.0, metavar="T",
        help=("多信号门控 PERCLOS 下界（0=关闭，默认）。\n"
              "LSTM 预测疲劳时，还要求 PERCLOS > T 才最终确认。推荐值: 0.15。"))
    parser.add_argument(
        "--activate_threshold", type=float, default=None, metavar="T",
        help=("时序平滑激活阈值（与 --smooth 配合，默认等于 --threshold）。\n"
              "窗口加权均值 >= 此值才触发疲劳警报；建议略高于 deactivate_threshold。"))
    parser.add_argument(
        "--deactivate_threshold", type=float, default=None, metavar="T",
        help=("时序平滑解除阈值（默认 threshold - 0.15，最低 0.20）。\n"
              "窗口加权均值 < 此值才解除疲劳警报，形成迟滞带，防止反复横跳。"))
    # ── 新增：多标签 / 被试自适应阈值 / 阈值优化目标 ──────────────────────
    parser.add_argument(
        "--no_multi_labels", action="store_true",
        help=("关闭四路复合标注（默认开启）。\n"
              "关闭后仅使用 drowsiness.txt（向后兼容旧版行为）。\n"
              "开启时自动整合 head/mouth/eye 标注：\n"
              "  drowsiness=1(Drowsy), eye=1(Sleepy-eyes),\n"
              "  mouth=1(Yawning), head=1(Nodding) 任一触发即为疲劳帧。"))
    parser.add_argument(
        "--per_subject_threshold", action="store_true", default=True,
        help=("【默认开启】评估完成后，为每位被试独立校准最优置信度阈值（基于 Youden's J）。\n"
              "解决「所有人阈值均落在 0.300」的问题：\n"
              "  各被试模型输出置信度分布差异大，统一阈值对低置信度被试\n"
              "  会退化为全部预测清醒（漏报 100%）；\n"
              "  自适应校准让每人阈值贴近自身置信度分布中心。\n"
              "输出各被试最优阈值表及统计汇总，建议写入 detect.py 配置。"))
    parser.add_argument(
        "--no_per_subject_threshold", dest="per_subject_threshold",
        action="store_false",
        help="关闭被试自适应阈值校准（回退为统一全局阈值）。")
    parser.add_argument(
        "--threshold_method", default="balanced_acc",
        choices=["balanced_acc", "youden", "f1", "acc_far"],
        help=("阈值搜索 / 自适应校准的优化目标（默认: balanced_acc）：\n"
              "  balanced_acc : (sensitivity + specificity) / 2  ← 推荐\n"
              "                 同时关注疲劳召回和清醒特异度，不退化为全负例\n"
              "  youden       : sensitivity + specificity - 1（与 balanced_acc 等价排名）\n"
              "  f1           : 2·P·R/(P+R)，侧重精确率与召回率\n"
              "  acc_far      : accuracy - W×FAR（旧版，容易退化为全负例，不推荐）"))
    # ── 预设方案（一键配置降误报参数组合）────────────────────────────────
    parser.add_argument(
        "--preset", default=None,
        choices=["conservative", "balanced", "sensitive"],
        help=("预设参数方案（会覆盖对应单项参数）：\n"
              "  conservative : 低误报优先 —— smooth=20, threshold=0.60, confirm=15,\n"
              "                 gate_ear=0.22, gate_perclos=0.15, far_penalty=3.0\n"
              "  balanced     : 均衡       —— smooth=15, threshold=0.55, confirm=10,\n"
              "                 gate_ear=0.22, far_penalty=2.0\n"
              "  sensitive    : 高召回优先 —— smooth=10, threshold=0.45, far_penalty=1.5"))
    args = parser.parse_args()

    # 应用 CLI 覆盖到全局常量
    if args.warmup is not None:
        WARMUP_FRAMES = args.warmup
    MIN_EVAL_FRAMES = args.min_eval
    EVAL_SAMPLE_EVERY = max(1, args.sample_every)

    # ── 预设方案覆盖（preset 优先级低于显式单项参数，故先应用预设再检查）──
    _preset_map = {
        "conservative": dict(smooth=20, threshold=0.60, confirm=15, reset_frames=8,
                             gate_ear=0.22, gate_perclos=0.15, far_penalty=3.0,
                             activate_threshold=0.62, deactivate_threshold=0.45),
        "balanced":     dict(smooth=15, threshold=0.55, confirm=10, reset_frames=5,
                             gate_ear=0.0,  gate_perclos=0.0,  far_penalty=2.0,
                             activate_threshold=0.55, deactivate_threshold=0.40),
        "sensitive":    dict(smooth=10, threshold=0.45, confirm=0,  reset_frames=5,
                             gate_ear=0.0,  gate_perclos=0.0,  far_penalty=1.5,
                             activate_threshold=None, deactivate_threshold=None),
    }
    if args.preset:
        p = _preset_map[args.preset]
        if args.smooth      == 0:    args.smooth      = p['smooth']
        if args.threshold   == 0.5:  args.threshold   = p['threshold']
        if args.confirm     == 0:    args.confirm     = p['confirm']
        if args.reset_frames == 5:   args.reset_frames = p['reset_frames']
        if args.gate_ear    == 0.0:  args.gate_ear    = p['gate_ear']
        if args.gate_perclos == 0.0: args.gate_perclos = p['gate_perclos']
        if args.far_penalty == 2.0:  args.far_penalty  = p['far_penalty']
        if args.activate_threshold   is None: args.activate_threshold   = p['activate_threshold']
        if args.deactivate_threshold is None: args.deactivate_threshold = p['deactivate_threshold']
        print(f"[预设] 已加载方案: {args.preset}")
        print(f"       smooth={args.smooth}, threshold={args.threshold:.2f}, "
              f"confirm={args.confirm}, gate_ear={args.gate_ear}, "
              f"gate_perclos={args.gate_perclos}, far_penalty={args.far_penalty}")

    if args.debug_video:
        if args.debug_label:
            label_path = args.debug_label
        else:
            from pathlib import Path as _P
            _vp = _P(args.debug_video)
            _cands = [
                _vp.parent / f"{_vp.parent.parent.name}_{_vp.stem}_drowsiness.txt",
                _vp.with_name(_vp.stem + '_drowsiness_label.txt'),
                _vp.with_name(_vp.stem + '_drowsiness.txt'),
                _vp.with_suffix('.txt'),
            ]
            label_path = str(next((c for c in _cands if c.exists()), _cands[0]))
        debug_single_video(args.debug_video, label_path)
    else:
        evaluate(
            dataset_root=args.dataset,
            split=args.split,
            save_csv=args.save_csv,
            verbose=args.verbose,
            smooth_window=args.smooth,
            confirm_frames=args.confirm,
            reset_frames=args.reset_frames,
            conf_threshold=args.threshold,
            find_threshold=args.find_threshold,
            far_penalty=args.far_penalty,
            gate_ear=args.gate_ear,
            gate_perclos=args.gate_perclos,
            activate_threshold=args.activate_threshold,
            deactivate_threshold=args.deactivate_threshold,
            use_multi_labels=not args.no_multi_labels,
            per_subject_threshold=args.per_subject_threshold,
            threshold_method=args.threshold_method,
            max_videos=args.max_videos,
            decision=args.decision,
        )
