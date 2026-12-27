"""
alert_labeling.py
跨人一致的疲劳报警标签 —— 训练用离线重标 + 车载在线因果标注器

核心思想:
  旧标签的问题是"同一个等级、不同人特征差两倍"(轻度疲劳EAR 0.11~0.24)。
  本模块用【每个人自己的睁眼基线】把疲劳定义成"相对自身正常状态的偏离",
  使"疲劳"对所有人含义一致, 从而大幅降低 LOPO 跨人方差。

报警分级 (可直接驱动车载动作):
  0 正常 → 无动作
  1 预警 → 轻提示(柔和提示音 / 仪表盘图标)
  2 危险 → 强报警(响铃 + 建议停车休息)

依赖: numpy, pandas (在线类只需 numpy + collections)
"""

import numpy as np
import pandas as pd
from collections import deque


# ════════════════════════════════════════════════════════════════
# 默认参数 —— 训练与部署务必保持一致
# ════════════════════════════════════════════════════════════════
WIN          = 90      # PERCLOS 滑窗帧数 (~3s @30fps)
OPEN_PCT     = 90      # 个人睁眼基线 = 该人 EAR 的此分位数
CLOSED_FRAC  = 0.50    # 闭眼判定: EAR < CLOSED_FRAC × 个人睁眼基线
T1, T2       = 0.20, 0.45   # 分级阈值: <T1 正常; [T1,T2) 预警; ≥T2 危险
YAWN_WIN     = 60      # 哈欠率滑窗 (~2s)
YAWN_RATE_TH = 0.35    # 哈欠率 > 此值 → 至少升到"预警"
CALIB_FRAMES = 300     # 在线模式: 开车头 ~10s(@30fps) 作为清醒校准期


# ════════════════════════════════════════════════════════════════
# 一、离线重标 —— 用来重新标注整份训练 CSV
# ════════════════════════════════════════════════════════════════
def relabel_offline(df: pd.DataFrame,
                    win=WIN, open_pct=OPEN_PCT, closed_frac=CLOSED_FRAC,
                    t1=T1, t2=T2, yawn_win=YAWN_WIN, yawn_rate_th=YAWN_RATE_TH
                    ) -> pd.DataFrame:
    """
    按 person_id 分组, 为每帧生成一致的 alert_level (0/1/2),
    并附带个人相对特征列。所有滑窗均后向计算(满足因果性)。
    需要列: ear, mouth_open, person_id, frame_id
    """
    df = df.sort_values(['person_id', 'frame_id']).reset_index(drop=True).copy()
    for col in ['ear_open_base', 'ear_rel', 'perclos_personal', 'yawn_rate']:
        df[col] = 0.0

    for pid, g in df.groupby('person_id', sort=False):
        idx = g.index
        ear = g['ear'].values
        eo  = np.percentile(ear, open_pct)          # 个人睁眼基线
        df.loc[idx, 'ear_open_base'] = eo
        df.loc[idx, 'ear_rel']       = (ear / eo).round(5)
        closed = (ear < closed_frac * eo).astype(float)
        df.loc[idx, 'perclos_personal'] = (
            pd.Series(closed, index=idx).rolling(win, min_periods=1).mean().round(5).values)
        mo = g['mouth_open'].values.astype(float)
        df.loc[idx, 'yawn_rate'] = (
            pd.Series(mo, index=idx).rolling(yawn_win, min_periods=1).mean().round(5).values)

    pp  = df['perclos_personal'].values
    lvl = np.where(pp < t1, 0, np.where(pp < t2, 1, 2))
    bump = (df['yawn_rate'].values > yawn_rate_th) & (lvl == 0)   # 哈欠 → 预警
    lvl[bump] = 1
    df['alert_level'] = lvl.astype(int)
    df['alert_name']  = pd.Series(lvl).map({0: '正常', 1: '预警', 2: '危险'}).values
    return df


# ════════════════════════════════════════════════════════════════
# 二、车载在线标注器 —— 实时、因果、逐帧
# ════════════════════════════════════════════════════════════════
class OnlineDrowsinessLabeler:
    """
    实时疲劳分级 (车载部署用)。

    用法:
        labeler = OnlineDrowsinessLabeler()
        # 每帧调用:
        result = labeler.update(ear=ear_t, mouth_open=mo_t)
        # result = {'level':0/1/2, 'name':..., 'perclos':..., 'calibrating':bool, 'ear_rel':...}

    设计要点:
      · 开车头 CALIB_FRAMES 帧作为"清醒校准期", 用其 EAR 高分位估计个人睁眼基线;
        校准期内只输出"正常"并标记 calibrating=True。
      · 之后用后向滑窗计算个人相对 PERCLOS 与哈欠率, 完全不依赖未来帧。
      · ear_rel 可作为喂给 LSTM 的个人相对特征(替代原始 ear)。
    """

    def __init__(self, win=WIN, closed_frac=CLOSED_FRAC, t1=T1, t2=T2,
                 yawn_win=YAWN_WIN, yawn_rate_th=YAWN_RATE_TH,
                 calib_frames=CALIB_FRAMES, open_pct=OPEN_PCT):
        self.win = win; self.closed_frac = closed_frac
        self.t1 = t1; self.t2 = t2
        self.yawn_win = yawn_win; self.yawn_rate_th = yawn_rate_th
        self.calib_frames = calib_frames; self.open_pct = open_pct

        self._calib_ear = []          # 校准期 EAR 缓存
        self.ear_open = None          # 个人睁眼基线(校准完成后确定)
        self._closed = deque(maxlen=win)
        self._mouth  = deque(maxlen=yawn_win)
        self.n = 0

    def _level_from(self, perclos, yawn_rate):
        lvl = 0 if perclos < self.t1 else (1 if perclos < self.t2 else 2)
        if lvl == 0 and yawn_rate > self.yawn_rate_th:
            lvl = 1
        return lvl

    def update(self, ear: float, mouth_open) -> dict:
        self.n += 1
        mo = 1.0 if (mouth_open is True or mouth_open == 1 or
                     (isinstance(mouth_open, (int, float)) and mouth_open >= 0.5)) else 0.0

        # ── 校准期: 估计个人睁眼基线, 期间一律输出"正常" ──
        if self.ear_open is None:
            self._calib_ear.append(ear)
            if self.n >= self.calib_frames:
                self.ear_open = float(np.percentile(self._calib_ear, self.open_pct))
            return {'level': 0, 'name': '正常', 'perclos': 0.0,
                    'yawn_rate': 0.0, 'ear_rel': 1.0, 'calibrating': True}

        # ── 正常运行期 ──
        ear_rel = ear / (self.ear_open + 1e-6)
        self._closed.append(1.0 if ear < self.closed_frac * self.ear_open else 0.0)
        self._mouth.append(mo)
        perclos   = float(np.mean(self._closed))
        yawn_rate = float(np.mean(self._mouth))
        lvl = self._level_from(perclos, yawn_rate)
        return {'level': lvl, 'name': ['正常', '预警', '危险'][lvl],
                'perclos': round(perclos, 4), 'yawn_rate': round(yawn_rate, 4),
                'ear_rel': round(ear_rel, 4), 'calibrating': False}


# ════════════════════════════════════════════════════════════════
# 三、命令行: 重标一份 CSV
# ════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='离线重标疲劳报警标签')
    ap.add_argument('--csv', required=True, help='输入 CSV (需含 ear, mouth_open, person_id, frame_id)')
    ap.add_argument('--out', default='all_features_relabeled.csv', help='输出 CSV 路径')
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    out = relabel_offline(df)
    out.to_csv(args.out, index=False, encoding='utf-8-sig')
    print(f'[OK] 已写入 {args.out}  形状={out.shape}')
    vc = out['alert_level'].value_counts().sort_index()
    for k, v in vc.items():
        print(f"  {['正常','预警','危险'][k]}: {v} ({100*v/len(out):.1f}%)")
