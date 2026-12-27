# -*- coding: utf-8 -*-
"""
疲劳检测系统 v5.8  （LSTM 主导等级判断 + 连续概率评分 + 延迟大幅压缩）
- 【v5.8-lstm-primary】疲劳等级判断策略彻底重构，LSTM 为主、规则侧为辅：
  ① 新增 _lstm_level_score（LSTM 等级连续概率评分，0~1 区间），每帧基于
     class2 原始概率指数平滑更新（alpha=0.25），不依赖硬性帧数门槛；
  ② LSTM 等级由评分直接驱动：score>=LSTM_SCORE_HEAVY(0.40) → level2（重度），
     score>=LSTM_SCORE_MILD(0.25) → level1（轻度），否则 level0；
  ③ 规则侧（PERCLOS 计时）作为保底：仅当 LSTM 不可用或 LSTM 等级 < 规则等级时才参与取高；
  ④ 融合公式：fused = max(lstm_level, rule_level_capped)
     rule_level_capped 对规则侧最高限定为 level1（防止规则侧单独跳 level2/3 误报）；
     只有 LSTM 主动给出 level2 时 fused 才能达到 level2；
  ⑤ LSTM 不可用（模型未加载/窗口未满）时退化为纯规则模式（无上限）。
- 【v5.8-latency】投票窗口 15→10 帧，LSTM_FUSE_HOLD 10→5 帧，
  LSTM_FUSE_CONF 0.65→0.55，LSTM_SCORE_EMA alpha=0.25（时间常数≈3帧），
  端到端等级响应延迟从原来≥10s压缩至约3~5s（视模型置信度）。
- 【v5.7-alert】警报条件改为：融合等级 >= 2（重度疲劳）持续 SEVERE_FATIGUE_DELAY=5秒 后触发，
  去掉微睡眠(持续闭眼)依赖；提示语改为"检测到严重疲劳  请及时休息"；
  行为卡片标签改为"严重疲劳警报"；冷却时间延长至 8 秒。
- 【v5.7-nod】点头检测三项增强：
  ① NOD_DELTA_DOWN: 0.05 → 0.04；② NOD_MIN_FRAMES: 12 → 8；③ nose_ratio 平滑: 5→3帧。
- 【v5.7-ui】右侧等级卡片显示：规则侧 | LSTM侧 → 融合等级。
- 【v5.5】删去"中度疲劳"等级，规则侧 4 级（0/1/2/3）。
- 【v5.4 4 类适配】LSTM 输出 4 类（0=清醒/1=轻度/2=重度+严重/3=打哈欠）。
"""

import cv2
import numpy as np
import time
import argparse
import collections
import threading
import os
os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("ABSL_LOGGING_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
from PIL import Image, ImageDraw, ImageFont
import mediapipe as mp
try:
    from absl import logging as absl_logging
    absl_logging.set_verbosity(absl_logging.ERROR)
except Exception:
    pass

try:
    import winsound
    HAS_SOUND = True
except ImportError:
    HAS_SOUND = False

# ─── LSTM 推理依赖（可选，缺少时自动降级为纯规则模式）──────────────
try:
    import torch
    import pickle
    import warnings
    warnings.filterwarnings('ignore', category=UserWarning)  # 过滤所有 UserWarning
    warnings.filterwarnings('ignore', category=FutureWarning)  # 过滤版本迁移警告
    import sys, os
    _proj = os.path.dirname(os.path.abspath(__file__))
    if _proj not in sys.path:
        sys.path.insert(0, _proj)
    from models.lstm_model import FatigueLSTM, AttentionFatigueLSTM
    HAS_LSTM = True
except Exception as _e:
    HAS_LSTM = False
    print(f"[LSTM] 依赖加载失败，退回规则模式: {_e}")

_DETECT_DIR = os.path.dirname(os.path.abspath(__file__))
DEPLOY_FEATURE_COLS = [
    'ear', 'mar', 'perclos_cont', 'ear_mean_roll', 'ear_std_roll',
    'pitch', 'yaw', 'roll', 'eye_closed', 'mouth_open',
]
LSTM_CKPT_CANDIDATES = [
    os.path.join(_DETECT_DIR, 'checkpoints', 'best_lopo_model.pth'),
    os.path.join(_DETECT_DIR, 'checkpoints', 'best_model.pth'),
    os.path.join(_DETECT_DIR, 'checkpoints', 'best_model_v2.pth'),
]
SCALER_BY_CKPT = {
    'best_lopo_model.pth': os.path.join(_DETECT_DIR, 'checkpoints', 'scaler_lopo.pkl'),
    'best_model.pth': os.path.join(_DETECT_DIR, 'checkpoints', 'scaler.pkl'),
    'best_model_v2.pth': os.path.join(_DETECT_DIR, 'checkpoints', 'scaler_best.pkl'),
}
SCALER_PKT_CANDIDATES = list(SCALER_BY_CKPT.values())
LSTM_CKPT = LSTM_CKPT_CANDIDATES[0]
SCALER_PKT = SCALER_PKT_CANDIDATES[0]
LSTM_WIN    = 60   # 与训练时 window_size 一致（train_unified.py 默认 60）
# 特征顺序与 data/dataset.py FEATURE_COLS 完全一致（共 10 维）：
# ['ear', 'mar', 'perclos_cont', 'ear_mean_roll', 'ear_std_roll',
#  'pitch', 'yaw', 'roll', 'eye_closed', 'mouth_open']
# perclos_cont = 滑窗(90帧)闭眼率，EAR_THRESH_PERCLOS=0.25 与训练一致
# ear_mean_roll / ear_std_roll = EAR 在 90 帧窗口的均值与标准差
# 【v5.4】4 类标签：0=清醒 1=轻度疲劳 2=重度/严重疲劳(合并) 3=打哈欠
LSTM_LABELS = ['清醒', '轻度疲劳', '重度/严重疲劳', '打哈欠']
LSTM_NUM_CLASSES = 4
LSTM_YAWN_IDX    = 3   # 打哈欠在 4 类系统中的索引（旧版为 4）

# ─── 字体 ──────────────────────────────────────────────────────────
FONT_PATH = "C:/Windows/Fonts/msyh.ttc"
def gf(s):
    try:    return ImageFont.truetype(FONT_PATH, s)
    except: return ImageFont.load_default()

F11=gf(11); F13=gf(13); F14=gf(14); F15=gf(15)
F17=gf(17); F19=gf(19); F22=gf(22); F26=gf(26); F30=gf(30)

# ─── 布局常量 ──────────────────────────────────────────────────────
CAM_W, CAM_H = 640, 480
PANEL_W      = 380
TITLE_H      = 46
BOTTOM_H     = 40
EXTRA_H      = 110             # 右侧面板向下延伸，放置 LSTM 卡片（含4类概率条）
WIN_W        = CAM_W + PANEL_W                    # 1020
PANEL_H      = CAM_H + EXTRA_H                   # 560
FULL_H       = TITLE_H + PANEL_H + BOTTOM_H      # 646

# ─── 颜色 ──────────────────────────────────────────────────────────
class C:
    BG     = (18, 18, 28)
    PANEL  = (24, 26, 40)
    CARD   = (32, 36, 54)
    CARD2  = (28, 32, 48)
    BORDER = (52, 58, 82)
    SEP    = (42, 48, 70)
    WHITE  = (255, 255, 255)
    GRAY   = (148, 153, 173)
    DGRAY  = (90, 95, 115)
    CYAN   = (65, 220, 220)
    GREEN  = (65, 205, 105)
    YELLOW = (248, 212, 50)
    ORANGE = (252, 138, 22)
    RED    = (252, 52, 52)
    PURPLE = (195, 75, 252)
    BLUE   = (72, 140, 252)
    LEVEL  = [
        # 规则侧 4 级配色（FATIGUE_LEVELS 0~3，已删去中度疲劳），LSTM 4 类预测仅取 0~3：
        (65,  210, 110),   # 0 清醒（规则侧 / LSTM class0）
        (172, 222,  52),   # 1 轻度（规则侧 / LSTM class1）
        (252,  82,  32),   # 2 重度（规则侧）/ LSTM class2 重度+严重合并
        (252,  32,  32),   # 3 极度危险（规则侧）
    ]
    # 【v5.4】LSTM 4 类预测专用配色（卡片 / 底栏共用）：
    #   class0 清醒 = 绿；class1 轻度 = 黄绿；
    #   class2 重度/严重合并 = 红（提升视觉权重，匹配合并后的严重程度）；
    #   class3 打哈欠 = 紫（与疲劳等级解耦，便于一眼区分）
    LSTM_PRED = [
        (65,  210, 110),   # 0 清醒
        (172, 222,  52),   # 1 轻度疲劳
        (252,  82,  32),   # 2 重度/严重疲劳
        (195,  75, 252),   # 3 打哈欠
    ]

# ─── PIL 绘图工具 ───────────────────────────────────────────────────
def cv2pil(img): return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
def pil2cv(img): return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

def txt(img, items):
    p = cv2pil(img); d = ImageDraw.Draw(p)
    for it in items:
        t, pos, font, color = it[:4]
        if t: d.text(pos, t, font=font, fill=color,
                     anchor=it[4] if len(it)>4 else "lt")
    return pil2cv(p)

def filled(img, x1,y1,x2,y2, color, alpha=1.0):
    if alpha>=1.0: cv2.rectangle(img,(x1,y1),(x2,y2),color,-1)
    else:
        ov=img.copy(); cv2.rectangle(ov,(x1,y1),(x2,y2),color,-1)
        cv2.addWeighted(ov,alpha,img,1-alpha,0,img)

def pbar(img, x,y,w,h, val,maxv, color):
    filled(img,x,y,x+w,y+h,C.BG)
    cv2.rectangle(img,(x,y),(x+w,y+h),C.BORDER,1)
    fw=int(w*min(val/max(maxv,1e-4),1.0))
    if fw>2: filled(img,x+1,y+1,x+fw-1,y+h-1,color)

def hsep(img, x1,y,x2): cv2.line(img,(x1,y),(x2,y),C.SEP,1)
def vsep(img, x,y1,y2): cv2.line(img,(x,y1),(x,y2),C.SEP,1)

# ─── 三级疲劳（规则侧，已删去中度疲劳）──────────────────────────
FATIGUE_LEVELS = [
    {"level":0,"name":"状态正常","desc":"保持专注，继续行驶",   "min_sec":0,  "blink":False},
    {"level":1,"name":"轻度疲劳","desc":"建议适当休息",         "min_sec":2,  "blink":False},
    {"level":2,"name":"重度疲劳","desc":"立即靠边停车！",       "min_sec":10, "blink":True},
    {"level":3,"name":"极度危险","desc":"危险！立即停车！",     "min_sec":20, "blink":True},
]
def get_level(fatigued, dur):
    if not fatigued: return FATIGUE_LEVELS[0]
    for lv in reversed(FATIGUE_LEVELS[1:]):
        if dur >= lv["min_sec"]: return lv
    return FATIGUE_LEVELS[1]

def get_fused_level(det):
    """
    【v5.8】LSTM 主导融合策略：LSTM 为主，规则侧为保底兜底。

    LSTM 侧（主信号）：
      - 基于 _lstm_level_score（class2 概率 EMA 平滑，0~1 区间）直接给出等级，
        无需硬性帧数门槛，响应延迟约 3~5 帧（0.1~0.17s@30fps）。
      - score >= LSTM_SCORE_HEAVY → lstm_level=2（重度）
      - score >= LSTM_SCORE_MILD  → lstm_level=1（轻度）
      - 否则                      → lstm_level=0（清醒）
      - 打哈欠（class3）不升等级，哈欠保护同之前逻辑。

    规则侧（保底兜底）：
      - 仅当 LSTM 不可用（模型未加载/窗口未满）时无上限；
      - LSTM 可用时规则侧最高限定为 level1（防止 PERCLOS 计时单独触发 level2/3 误报）。
      - 这样规则侧确保"LSTM 刚采集/置信度不足时"不会完全没有等级显示。

    融合：fused = max(lstm_level, rule_level_capped)
    """
    rule_lv = get_level(det.is_fatigued, det.fatigue_duration)

    # LSTM 不可用（模型未加载或窗口未填满，lstm_pred==-1）→ 纯规则模式
    lstm_ready = (det._lstm_raw_pred >= 0)
    if not lstm_ready:
        return rule_lv

    # ── LSTM 侧等级：基于连续 EMA 评分，快速响应 ──────────────────
    # 哈欠保护：嘴明显张开时 class2 评分不参与升等级
    _mar_th_fuse = det._personal_mar_thresh if det._personal_mar_thresh else MAR_THRESH
    _is_yawning  = (det.mar > _mar_th_fuse and det._yc >= LSTM_YAWN_ASSIST_FRAMES)
    score = det._lstm_level_score
    if _is_yawning:
        # 哈欠时将评分压制为 0，避免眯眼误升 level2
        score = 0.0

    mild_evidence = (
        det.perclos >= 0.34
        or det._closed_frames >= 14
        or det.fatigue_duration >= 5.0
    )
    heavy_evidence = (
        det.perclos >= 0.42
        or det._closed_frames >= 28
        or det.fatigue_duration >= 8.0
    )

    # 重度必须同时满足 EMA 分数、原始置信度、连续确认和生理证据，避免眨眼尖峰误报。
    if (score >= LSTM_SCORE_HEAVY
            and det._lstm_raw_pred == 2
            and det._lstm_raw_conf >= LSTM_FUSE_CONF
            and det._lstm_fuse_cnt >= LSTM_FUSE_HOLD
            and heavy_evidence):
        lstm_level = 2
    elif (score >= LSTM_SCORE_MILD
            and det._lstm_raw_conf >= 0.68
            and det._lstm_raw_pred in (1, 2)
            and mild_evidence):
        lstm_level = 1
    else:
        lstm_level = 0

    # ── 规则侧保底（LSTM 可用时上限为 level1）────────────────────
    # 规则侧仅在慢信号持续时提供轻度保底，不让短眨眼/短低头直接推高等级。
    rule_capped = 1 if (rule_lv["level"] >= 1 and det.perclos >= 0.40 and det.fatigue_duration >= 6.0) else 0

    fused = max(lstm_level, rule_capped)
    return FATIGUE_LEVELS[fused]

# ─── 关键点 ────────────────────────────────────────────────────────
RIGHT_EYE = [33,  160, 158, 133, 153, 144]
LEFT_EYE  = [362, 385, 387, 263, 373, 380]

# 【方案C】12 点稳健 PnP：在原 6 点基础上新增鼻梁、眉心、下颌两侧、左右颧下
# 更多约束点 → solvePnP 对单点噪声更不敏感 → pitch 符号更一致、低头检测更准
# 3D 坐标参考标准人脸模型（单位 mm），与 MediaPipe FaceMesh 关键点一一对应：
#   [1]  鼻尖        [152] 下巴       [263] 左眼外角  [33]  右眼外角
#   [234] 左颧骨     [454] 右颧骨     [168] 鼻梁上端  [8]   额头中心
#   [200] 下巴下缘   [58]  左下颌角   [288] 右下颌角  [6]   鼻根
FACE_IDX = [1, 152, 263, 33, 234, 454, 168, 8, 200, 58, 288, 6]
FACE_3D = np.array([
    [  0.0,    0.0,    0.0 ],   # 1   鼻尖（原点）
    [  0.0,  -63.6,  -12.5],   # 152 下巴
    [-43.3,   32.7,  -26.0],   # 263 左眼外角
    [ 43.3,   32.7,  -26.0],   # 33  右眼外角
    [-57.0,    4.5,  -40.0],   # 234 左颧骨
    [ 57.0,    4.5,  -40.0],   # 454 右颧骨
    [  0.0,   14.0,   -8.0],   # 168 鼻梁上端
    [  0.0,   68.0,  -20.0],   # 8   额头中心
    [  0.0,  -45.0,  -10.0],   # 200 下巴下缘
    [-38.0,  -20.0,  -30.0],   # 58  左下颌角
    [ 38.0,  -20.0,  -30.0],   # 288 右下颌角
    [  0.0,    8.0,   -5.0],   # 6   鼻根
], dtype=np.float64)

# ─── 阈值 ──────────────────────────────────────────────────────────
EAR_THRESH    = 0.22
# 【修复】lm[13]/lm[14] 唇内缘点的 MAR：嘴闭合≈0.02~0.08，张开≈0.35~0.65
# 原来 0.35 是为 lm[0]/lm[17]（鼻尖-下巴）设定的，换点后阈值调整为 0.30
MAR_THRESH    = 0.30
BLINK_CONSEC  = 2
BLINK_MAX     = 15
YAWN_FRAMES   = 12     # 纯规则哈欠帧数（≈0.4s@30fps）
PERCLOS_WIN   = 90     # 与训练时 window_size 一致（rolling_window=90）

# ─── LSTM 专用阈值（必须与训练 dataset.py 中标注阈值完全一致）────────
# 与 MAR_THRESH/EAR_THRESH 解耦，避免规则侧调参污染 LSTM 特征
LSTM_EAR_THRESH  = 0.22   # 训练时 eye_closed 标注阈值
# 【修复】lm[13]/lm[14] 唇内点 MAR 范围约 0.02~0.65，哈欠阈值改为 0.30
LSTM_MAR_THRESH  = 0.30   # 与规则侧 MAR_THRESH 保持一致
# perclos_cont 计算所用 EAR 阈值（train_unified.py EAR_THRESH=0.25）
LSTM_PERCLOS_EAR_THRESH = 0.25  # ← 与 train_unified.py 中 EAR_THRESH 保持一致
LSTM_DEBUG       = False  # True 时打印每帧特征和预测概率，用于排查分布偏移 / 置信度调参
LSTM_YAWN_ASSIST_FRAMES = 4   # LSTM 辅助哈欠：张嘴至少 N 帧才允许提前计入
LSTM_YAWN_CONF  = 0.45        # LSTM 辅助哈欠所需最低置信度（原始概率，不经降级过滤）
LSTM_FUSE_CONF  = 0.78        # class2 低置信不升级，减少清醒/眨眼误报
LSTM_FUSE_HOLD  = 18          # 连续确认帧数，避免几次眨眼直接跳重度
# 实时检测阈值收紧：原先为追求响应速度调低到 0.20/0.35，容易清醒误判轻/重度。
LSTM_SCORE_HEAVY = 0.80
LSTM_SCORE_MILD  = 0.58
LSTM_SCORE_ALPHA = 0.08       # 更慢的 EMA，过滤短时眨眼尖峰
# 【v5.3 方案A】点头阈值改为 nose_ratio 单位（无量纲，约 0~1）
# nose_ratio 正脸基准约 0.45~0.55；低头 10~15° 时 ratio 约上升 0.06~0.10
# NOD_DELTA_DOWN=0.07 对应约 10~12° 低头；NOD_DELTA_UP=0.03 为回抬容忍
NOD_DELTA_DOWN    =  0.065  # 低头触发收紧，减少自然坐姿变化误报
NOD_DELTA_UP      =  0.035
NOD_PITCH_DELTA   = 10.0    # pitch 辅助低头阈值，配合 nose_ratio 防止单一比例漂移
NOD_BASELINE_WIN  = 180     # 基准更稳，不被缓慢低头快速带偏
NOD_MIN_FRAMES    =  12     # 至少约 0.4s 低头才算有效
NOD_MAX_FRAMES    = 100
NOD_UP_MAX_FRAMES =  36
YAWN_COOLDOWN     =  45
PITCH_SMOOTH      =   5
ALERT_HOLD_SEC         =  3.0   # 警报持续时间（秒）
ALERT_COOLDOWN_SEC     =  8.0   # 警报结束后冷却时间（秒），冷却期内不重新触发
SEVERE_FATIGUE_DELAY   =  5.0   # 持续检测到严重疲劳多少秒后才触发警报

# ─── 辅助函数 ──────────────────────────────────────────────────────
def _d(a,b): return np.linalg.norm(np.array(a)-np.array(b))

def calc_ear(lm,idx,w,h):
    p=[(lm[i].x*w,lm[i].y*h) for i in idx]
    return (_d(p[1],p[5])+_d(p[2],p[4]))/(2*_d(p[0],p[3])+1e-6)

def calc_mar(lm,w,h):
    # 【修复】lm[0]=鼻尖, lm[17]=下巴，两者距离与嘴部无关，闭嘴时值也很大 → 误报张嘴
    # 正确点位：lm[13]=上唇内缘中心, lm[14]=下唇内缘中心, lm[61/291]=左右口角
    # 嘴闭合时 lm[13]≈lm[14]，MAR 接近 0；张开时 MAR 明显上升，阈值 0.35 准确有效
    lo =(lm[61].x*w,  lm[61].y*h)
    ro =(lm[291].x*w, lm[291].y*h)
    top=(lm[13].x*w,  lm[13].y*h)   # 上唇内缘中心
    bot=(lm[14].x*w,  lm[14].y*h)   # 下唇内缘中心
    return _d(top, bot) / (_d(lo, ro) + 1e-6)

def calc_nose_ratio(lm):
    """
    【方案A】鼻尖在额头-下巴之间的归一化位置（无量纲，与摄像头/焦距/PnP 无关）。
    使用归一化坐标（0~1），无需 w/h。
      正脸：ratio ≈ 0.45~0.55（鼻尖在额头-下巴中点附近）
      低头：鼻尖相对靠近下巴，ratio 增大（> baseline + NOD_DELTA_DOWN）
      抬头：鼻尖相对靠近额头，ratio 减小
    关键点：lm[10]=额头中心，lm[152]=下巴，lm[1]=鼻尖（均为 MediaPipe 归一化坐标）
    """
    forehead_y = lm[10].y
    chin_y     = lm[152].y
    nose_y     = lm[1].y
    span = chin_y - forehead_y
    if span < 1e-4:
        return 0.50
    return (nose_y - forehead_y) / span

def calc_head_pose(lm, w, h):
    """返回 (pitch, yaw, roll, rvec, tvec)，均以度为单位。

    【方案C】使用 12 个关键点 + SOLVEPNP_SQPNP 算法：
      - 12 点覆盖额头、鼻梁、下颌、颧骨，提供更多几何约束
      - SQPNP 在点数 > 6 时比 ITERATIVE 更稳定，对称噪声鲁棒性更好
      - 回退策略：SQPNP 失败时自动用前 6 点 + ITERATIVE 兜底
      - pitch 附加几何校验：用鼻尖相对脸部中点的偏移方向验证符号，
        确保"低头"始终对应 pitch > 0，不受摄像头/坐姿影响
    """
    pts2d = np.array([(lm[i].x*w, lm[i].y*h) for i in FACE_IDX], dtype=np.float64)
    focal = w
    K = np.array([[focal,0,w/2],[0,focal,h/2],[0,0,1]], dtype=np.float64)
    dist = np.zeros((4,1), dtype=np.float64)

    # 优先用 SQPNP（12 点时更稳定）
    ok = False
    try:
        ok, rvec, tvec = cv2.solvePnP(FACE_3D, pts2d, K, dist,
                                       flags=cv2.SOLVEPNP_SQPNP)
    except cv2.error:
        pass

    # 回退：前 6 点 + ITERATIVE
    if not ok:
        ok, rvec, tvec = cv2.solvePnP(
            FACE_3D[:6], pts2d[:6], K, dist,
            flags=cv2.SOLVEPNP_ITERATIVE)

    if not ok:
        return 0.0, 0.0, 0.0, None, None

    rmat, _ = cv2.Rodrigues(rvec)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
    pitch = float(angles[0])
    yaw   = float(angles[1])
    roll  = float(angles[2])

    # ── 几何符号校验：用鼻尖 vs 脸部中心 y 偏移验证 pitch 方向 ──────
    # 图像坐标系 y 向下：低头时鼻尖 y > 脸部中点 y，geo_sign > 0
    forehead_y = lm[10].y    # 额头（归一化）
    chin_y     = lm[152].y   # 下巴（归一化）
    nose_y     = lm[1].y     # 鼻尖（归一化）
    face_mid_y = (forehead_y + chin_y) / 2.0
    geo_sign   = nose_y - face_mid_y   # >0 低头，<0 抬头
    # 若 PnP pitch 符号与几何方向矛盾，翻转 pitch
    if   geo_sign >  0.01 and pitch < 0:
        pitch = -pitch
    elif geo_sign < -0.01 and pitch > 0:
        pitch = -pitch

    return pitch, yaw, roll, rvec, tvec

def draw_axes(frame,rvec,tvec,w,h):
    K=np.array([[w,0,w/2],[0,w,h/2],[0,0,1]],dtype=np.float64)
    dist=np.zeros((4,1),dtype=np.float64)
    ax=np.array([[45,0,0],[0,45,0],[0,0,-45]],dtype=np.float64)
    og,_=cv2.projectPoints(np.zeros((1,3),dtype=np.float64),rvec,tvec,K,dist)
    ep,_=cv2.projectPoints(ax,rvec,tvec,K,dist)
    o=tuple(og[0][0].astype(int))
    for i,(col,lbl) in enumerate(zip([(0,0,210),(0,190,0),(200,0,0)],["X","Y","Z"])):
        e=tuple(ep[i][0].astype(int))
        cv2.line(frame,o,e,col,2)
        cv2.putText(frame,lbl,e,cv2.FONT_HERSHEY_SIMPLEX,0.45,col,1)

# ─── 检测器 ────────────────────────────────────────────────────────
class FatigueDetector:
    def __init__(self):
        self._mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=0.6, min_tracking_confidence=0.6)

        self.ear=0.30; self.mar=0.20; self.perclos=0.0
        self.face_detected=False
        self.blink_count=0; self._bc=0
        self.yawn_count=0; self._yc=0; self._yawning=False; self._yawn_cd=0
        self._ebuf=collections.deque(maxlen=PERCLOS_WIN)
        # 【修复1】EAR 3帧平滑缓冲——原始 EAR 帧间抖动达 ±0.03，
        # 未平滑直接送入 LSTM 特征会造成训练/推理分布差异（训练帧连续但推理帧有噪声）
        self._ear_buf = collections.deque(maxlen=3)
        self.is_fatigued=False; self.fatigue_start=None; self.fatigue_duration=0.0
        self.pitch=0.0; self.yaw=0.0; self.roll=0.0
        self._pitch_buf=collections.deque(maxlen=PITCH_SMOOTH)
        self._mar_buf=collections.deque(maxlen=5)            # MAR 5帧平滑，消除单帧抖动
        self._rvec=None; self._tvec=None

        # ── 启动校准（前150帧≈5秒采集个人基线）────────────────────
        self._calib_frames     = 0
        self._calib_ear_buf    = []
        self._calib_mar_buf    = []
        self._personal_ear_thresh = None   # 校准完成后替换 EAR_THRESH
        self._personal_mar_thresh = None   # 校准完成后替换 MAR_THRESH
        self._nod_state='idle'; self._nod_frames=0; self._nod_up_frames=0
        self._nod_dir=0
        # 【v5.3 方案A】nose_ratio 独立平滑缓冲 + 基准窗口（替代 pitch 作为状态机信号）
        self.nose_ratio=0.50                                 # 当前帧 nose_ratio 平滑值
        self._nose_ratio_buf=collections.deque(maxlen=3)    # 3 帧平滑（减少压缩，保留低头峰值信号）
        self._nod_baseline=None                              # 基准 nose_ratio
        self._baseline_buf=collections.deque(maxlen=NOD_BASELINE_WIN)  # idle 时持续更新
        # pitch 基准字段保留以兼容 P 键诊断打印（v5.3 不再用于状态机）
        self._pitch_baseline=None
        self.is_nodding=False; self.nod_count=0
        self.nod_eye_alert=False; self._alert_start=None
        self.nod_eye_count=0; self._sounded=False
        self._closed_frames=0   # 连续闭眼帧计数
        self._microsleep_frames=0   # 持续闭眼帧数（保留字段，当前版本不用于警报触发）
        self._severe_fatigue_start=None  # 严重疲劳(level>=2)首次出现时间戳，持续SEVERE_FATIGUE_DELAY秒后触发警报
        # 【v5.5 修复】快速清醒短窗口（30帧≈1秒），避免 PERCLOS 90帧惰性导致疲劳状态卡死无法恢复
        self._ear_awake_buf = collections.deque(maxlen=30)
        # 预初始化延迟加载的疲劳计时字段，避免 getattr 掩盖未初始化问题
        self._fatigue_acc       = 0.0
        self._last_tired_ts     = 0.0
        self._fatigue_clear_cnt = 0
        self._alert_armed=True  # 边沿触发锁：trigger 必须先变 False 才能再次触发
        self._alert_cooldown_end=0.0  # 冷却结束时间戳

        # ── LSTM ─────────────────────────────────────────────────
        self._lstm_model  = None
        self._lstm_scaler = None
        self._lstm_device = None
        self._lstm_input_size = 10  # 实际由 _load_lstm 从模型 LSTM 层读取并更新
                                    # 10 = 8基础特征 + ear_mean_roll + ear_std_roll
        self._feat_buf    = collections.deque(maxlen=LSTM_WIN)
        # ── 用于在线计算 perclos_cont / ear_mean_roll / ear_std_roll ────
        # perclos_cont: 同 _ebuf 但固定使用 LSTM_PERCLOS_EAR_THRESH=0.25（与训练一致）
        self._perclos_cont_buf = collections.deque(maxlen=PERCLOS_WIN)  # 0/1 序列
        self._ear_roll_buf     = collections.deque(maxlen=PERCLOS_WIN)  # 原始 EAR 值
        self.lstm_pred    = -1            # 展示用（阈值过滤 + 投票平滑后）
        self.lstm_label   = '等待中...'
        self.lstm_conf    = 0.0
        # ── 原始推理结果（未经阈值过滤，用于融合和概率条展示）────────
        self._lstm_raw_pred  = -1         # argmax(probs)，未经阈值降级
        self._lstm_raw_conf  = 0.0        # max(probs)
        self._lstm_raw_probs = np.zeros(LSTM_NUM_CLASSES, dtype=np.float32)  # 全类概率
        self._lstm_raw_prob_yawn = 0.0    # 哈欠类原始概率（4类系统 index=3）
        # ── 滑动投票窗口（10帧置信度加权表决）─────
        self._lstm_vote_buf  = collections.deque(maxlen=10)  # 存 (pred, conf) 元组
        # ── LSTM 融合持续确认计数器（防止单帧误报升级等级）────────
        self._lstm_fuse_cnt  = 0          # 当前 LSTM 等级持续帧数
        self._lstm_fuse_lv   = 0          # 当前 LSTM 等级（连续确认中）
        self._lstm_stable_lv = 0          # 已通过连续确认的稳定等级（兼容旧逻辑保留）
        # 【v5.8】LSTM 等级 EMA 评分（class2 概率平滑，0~1），主导融合等级判断
        self._lstm_level_score = 0.0
        self._load_lstm()

    # ── 加载 LSTM ──────────────────────────────────────────────────
    def _load_lstm(self):
        if not HAS_LSTM:
            print("[LSTM] torch/model dependency unavailable; rule mode only")
            return
        global LSTM_CKPT, SCALER_PKT, LSTM_WIN
        existing_ckpts = [x for x in LSTM_CKPT_CANDIDATES if os.path.exists(x)]

        def _checkpoint_score(path):
            try:
                meta = torch.load(path, map_location='cpu', weights_only=False)
                return float(meta.get('test_acc', meta.get('val_acc', 0.0)))
            except Exception:
                return -1.0

        LSTM_CKPT = (max(existing_ckpts, key=_checkpoint_score)
                     if existing_ckpts else LSTM_CKPT_CANDIDATES[0])
        SCALER_PKT = SCALER_BY_CKPT.get(os.path.basename(LSTM_CKPT), SCALER_PKT_CANDIDATES[0])
        if not os.path.exists(SCALER_PKT):
            SCALER_PKT = next((x for x in SCALER_PKT_CANDIDATES if os.path.exists(x)), SCALER_PKT)
        if not os.path.exists(LSTM_CKPT):
            print(f"[LSTM] checkpoint not found: {LSTM_CKPT_CANDIDATES}; rule mode only")
            return
        try:
            self._lstm_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            ckpt = torch.load(LSTM_CKPT, map_location=self._lstm_device)
            cfg = ckpt.get('config', {})
            if 'model' not in cfg:
                cfg = {
                    'model': {
                        'input_size': len(DEPLOY_FEATURE_COLS),
                        'hidden_size': int(cfg.get('hidden_size', 64)),
                        'num_layers': int(cfg.get('num_layers', 2)),
                        'dropout': float(cfg.get('dropout', 0.5)),
                        'num_classes': int(ckpt.get('num_classes', LSTM_NUM_CLASSES)),
                        'bidirectional': True,
                    },
                    'sequence': {'window_size': int(cfg.get('window', LSTM_WIN))},
                }
            ckpt_features = ckpt.get('feature_cols') or cfg.get('feature_cols')
            if ckpt_features and list(ckpt_features) != DEPLOY_FEATURE_COLS:
                print(f"[LSTM][WARN] checkpoint feature order differs: {ckpt_features} != {DEPLOY_FEATURE_COLS}")
            ckpt_num_classes = cfg.get('model', {}).get('num_classes', None)
            if ckpt_num_classes is not None and ckpt_num_classes != LSTM_NUM_CLASSES:
                print(f"[LSTM][WARN] checkpoint num_classes={ckpt_num_classes}, detect.py expects {LSTM_NUM_CLASSES}")
            win = cfg.get('sequence', {}).get('window_size')
            if win and win != LSTM_WIN:
                LSTM_WIN = int(win)
                self._feat_buf = collections.deque(maxlen=LSTM_WIN)
                print(f"[LSTM] aligned window_size from checkpoint: LSTM_WIN={LSTM_WIN}")
            has_attn = any('attention' in k for k in ckpt['model_state_dict'])
            if has_attn:
                self._lstm_model = AttentionFatigueLSTM(cfg).to(self._lstm_device)
                print("[LSTM] model: AttentionFatigueLSTM")
            else:
                self._lstm_model = FatigueLSTM(cfg).to(self._lstm_device)
                print("[LSTM] model: FatigueLSTM")
            self._lstm_model.load_state_dict(ckpt['model_state_dict'])
            self._lstm_model.eval()

            self._lstm_input_size = len(DEPLOY_FEATURE_COLS)
            try:
                import torch.nn as _nn
                for _m in self._lstm_model.modules():
                    if isinstance(_m, _nn.LSTM):
                        self._lstm_input_size = _m.input_size
                        break
            except Exception:
                pass
            if self._lstm_input_size != len(DEPLOY_FEATURE_COLS):
                print(f"[LSTM][WARN] model input_size={self._lstm_input_size}, current features={len(DEPLOY_FEATURE_COLS)}")

            if os.path.exists(SCALER_PKT):
                with open(SCALER_PKT, 'rb') as f:
                    self._lstm_scaler = pickle.load(f)
                _scaler_feats = getattr(self._lstm_scaler, 'n_features_in_', None)
                if _scaler_feats is not None and _scaler_feats != self._lstm_input_size:
                    print(f"[LSTM][WARN] scaler features={_scaler_feats}, model input={self._lstm_input_size}; scaler disabled")
                    self._lstm_scaler = None
                else:
                    print(f"[LSTM] scaler loaded ({_scaler_feats} features): {SCALER_PKT}")
            else:
                print(f"[LSTM] scaler not found: {SCALER_PKT}")
            _acc = ckpt.get('test_acc', ckpt.get('val_acc', None))
            _acc_text = f", acc={float(_acc):.4f}" if _acc is not None else ""
            print(f"[LSTM] checkpoint loaded: {LSTM_CKPT}, device={self._lstm_device}{_acc_text}")
        except Exception as e:
            print(f"[LSTM] load failed: {e}")
            self._lstm_model = None

    def _infer_lstm(self, ear, mar, perclos, pitch, yaw, roll,
                    eye_closed, mouth_open):
        """
        追加当前帧 10 维特征到滑动窗口；满 60 帧后推理。
        特征顺序严格对应 dataset.py FEATURE_COLS（10 维）:
          [ear, mar, perclos_cont, pitch, yaw, roll,
           eye_closed, mouth_open, ear_mean_roll, ear_std_roll]

        与 train_unified.py 对齐的改动：
          - perclos_cont: 用 LSTM_PERCLOS_EAR_THRESH=0.25 重算，匹配训练标注
          - ear_mean_roll / ear_std_roll: 来自 90 帧 EAR 滑动窗口
          - eye_closed / mouth_open 使用 LSTM_EAR_THRESH / LSTM_MAR_THRESH
          - 连续特征在 transform 前做物理范围裁剪，防止离群值误导模型
        """
        if self._lstm_model is None:
            return

        # ── 更新滑窗缓冲（每帧都要做，不管窗口是否填满）─────────
        self._perclos_cont_buf.append(1.0 if ear < LSTM_PERCLOS_EAR_THRESH else 0.0)
        self._ear_roll_buf.append(float(ear))

        # 使用训练时的阈值重新计算布尔特征，与规则侧阈值解耦
        lstm_eye_closed = float(ear  < LSTM_EAR_THRESH)
        lstm_mouth_open = float(mar  > LSTM_MAR_THRESH)

        # 物理范围裁剪：将连续特征限制在合理范围内，避免离群值放大误差
        ear_c          = float(np.clip(ear,     0.0,  1.0))
        mar_c          = float(np.clip(mar,     0.0,  2.0))
        pitch_c        = float(np.clip(pitch,  -90.0, 90.0))
        yaw_c          = float(np.clip(yaw,    -90.0, 90.0))
        roll_c         = float(np.clip(roll,   -90.0, 90.0))

        # perclos_cont：90 帧闭眼率（固定 EAR 阈值=0.25，与训练一致）
        perclos_cont_c = float(np.clip(
            sum(self._perclos_cont_buf) / max(len(self._perclos_cont_buf), 1),
            0.0, 1.0))

        # ear_mean_roll / ear_std_roll：90 帧 EAR 均值 / 标准差
        _ear_arr       = np.array(self._ear_roll_buf, dtype=np.float32)
        ear_mean_roll  = float(np.clip(np.mean(_ear_arr),           0.0, 1.0))
        ear_std_roll   = float(np.clip(np.std(_ear_arr, ddof=0),    0.0, 0.5))

        # 组装 10 维特征向量（顺序严格对应 dataset.py FEATURE_COLS）:
        # ['ear', 'mar', 'perclos_cont', 'ear_mean_roll', 'ear_std_roll',
        #  'pitch', 'yaw', 'roll', 'eye_closed', 'mouth_open']
        feat = [ear_c, mar_c, perclos_cont_c,
                ear_mean_roll, ear_std_roll,
                pitch_c, yaw_c, roll_c,
                lstm_eye_closed, lstm_mouth_open]
        self._feat_buf.append(feat)
        buf_len = len(self._feat_buf)

        if LSTM_DEBUG and buf_len % 30 == 0:
            print(f"[LSTM_FEAT] ear={ear_c:.3f} mar={mar_c:.3f} "
                  f"perclos_cont={perclos_cont_c:.2%} pitch={pitch_c:.1f} "
                  f"yaw={yaw_c:.1f} roll={roll_c:.1f} "
                  f"closed={lstm_eye_closed:.0f} open={lstm_mouth_open:.0f} "
                  f"ear_mean={ear_mean_roll:.3f} ear_std={ear_std_roll:.3f}")

        if buf_len < LSTM_WIN:
            self.lstm_label = f'采集中 {buf_len}/{LSTM_WIN}'
            return

        seq = np.array(self._feat_buf, dtype=np.float32)   # (60, 10)

        # ── 零值填充：若模型/scaler 期望维数 > 当前 10 维，补零至目标维数 ──
        _target_dim = getattr(self, '_lstm_input_size', 10)
        if _target_dim > seq.shape[1]:
            pad = np.zeros((seq.shape[0], _target_dim - seq.shape[1]), dtype=np.float32)
            seq = np.concatenate([seq, pad], axis=1)   # (30, _target_dim)

        if self._lstm_scaler is not None:
            seq = self._lstm_scaler.transform(seq)
            # 对 Scaler 归一化后再做一次裁剪，防止极端离群值
            seq = np.clip(seq, -5.0, 5.0)
        else:
            # 【修复】无 Scaler 时用固定物理量程归一化，匹配训练数据分布。
            # 原来对 60 帧窗口做 min-max 会产生完全不同的分布（每窗口归一化基准不同），
            # 导致模型永远看到和训练时截然不同的输入，始终预测"清醒"。
            # 各列物理范围严格对应 feat[] 实际组装顺序（共 10 维）：
            #   [0] ear[0~1], [1] mar[0~2], [2] perclos_cont[0~1],
            #   [3] ear_mean_roll[0~1], [4] ear_std_roll[0~0.5],
            #   [5] pitch[-90~90], [6] yaw[-90~90], [7] roll[-90~90],
            #   [8] eye_closed[0~1], [9] mouth_open[0~1]
            # 【修复 v5.5】原来注释和数组把 pitch/yaw/roll 排在 [3~5]，ear_mean/std 排在 [8~9]，
            #   与 feat = [ear,mar,perclos_cont, ear_mean_roll,ear_std_roll, pitch,yaw,roll, ...]
            #   的实际顺序错位，导致 ear_mean_roll 被当作 pitch 量程(-90~90)归一化，
            #   输入模型后始终接近 -1，LSTM 哈欠/疲劳预测严重失准。
            _feat_mins = np.array(
                [0.0, 0.0, 0.0,  0.0,  0.0, -90.0, -90.0, -90.0, 0.0, 0.0],
                dtype=np.float32)
            _feat_maxs = np.array(
                [1.0, 2.0, 1.0,  1.0,  0.5,  90.0,  90.0,  90.0, 1.0, 1.0],
                dtype=np.float32)
            # 若实际特征维数超过 10（填充过），扩展 ranges
            _n = seq.shape[1]
            if _n > len(_feat_mins):
                _feat_mins = np.concatenate([_feat_mins, np.zeros(_n - len(_feat_mins), dtype=np.float32)])
                _feat_maxs = np.concatenate([_feat_maxs, np.ones(_n - len(_feat_maxs), dtype=np.float32)])
            _feat_range = np.where((_feat_maxs - _feat_mins) < 1e-6, 1.0, _feat_maxs - _feat_mins)
            seq = (seq - _feat_mins) / _feat_range * 2.0 - 1.0   # → [-1, 1]
        try:
            x = torch.tensor(seq, dtype=torch.float32).unsqueeze(0).to(self._lstm_device)
            with torch.no_grad():
                if isinstance(self._lstm_model, AttentionFatigueLSTM):
                    logits, _ = self._lstm_model(x)
                else:
                    logits = self._lstm_model(x)
                probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        except Exception as _infer_err:
            print(f"[LSTM] 推理失败（{_infer_err}），本帧跳过")
            return
        self.lstm_pred  = int(probs.argmax())
        self.lstm_conf  = float(probs.max())
        # ── 保存原始推理结果（用于融合 + 概率条显示，不受阈值过滤影响）─
        self._lstm_raw_pred  = self.lstm_pred
        self._lstm_raw_conf  = self.lstm_conf
        self._lstm_raw_probs = probs.copy()
        # 【v5.4】哈欠原始概率从 4 类输出的 index=LSTM_YAWN_IDX(=3) 读取
        self._lstm_raw_prob_yawn = (float(probs[LSTM_YAWN_IDX])
                                    if len(probs) > LSTM_YAWN_IDX else 0.0)

        # ── 置信度阈值过滤（【修复6】原 class1=0.35/class2=0.38 已偏高，
        # 4类均分时每类约0.25；疲劳类置信度普遍偏低时全部被降为"清醒"。
        # 调低非清醒类阈值至 0.28，增大疲劳检测灵敏度）
        _thresholds = {0: 0.50, 1: 0.55, 2: 0.68, 3: 0.45}
        _threshold  = _thresholds.get(self.lstm_pred, 0.50)

        # 计算阈值过滤后的展示标签（lstm_pred 先保留原始，投票后再决定最终展示值）
        if self.lstm_conf < _threshold and self.lstm_pred > 0:
            _display_pred  = 0
            _display_label = f'清醒(低置信{self.lstm_conf:.0%})'
        else:
            _display_pred  = self.lstm_pred
            _display_label = LSTM_LABELS[self.lstm_pred]

        # ── 哈欠保护：打哈欠时眼睛会眯起(EAR↓)，LSTM 可能将"眯眼+张嘴"误判为 class2(重度疲劳)
        # 当当前持续张嘴帧数达到辅助阈值时，将 class2 强制重映射为 class3(哈欠)，避免误升等级
        _mar_th_now = self._personal_mar_thresh if self._personal_mar_thresh else MAR_THRESH
        if _display_pred == 2 and self.mar > _mar_th_now and self._yc >= LSTM_YAWN_ASSIST_FRAMES:
            _display_pred = LSTM_YAWN_IDX   # class2 → class3 打哈欠
            if LSTM_DEBUG:
                print(f"[YAWN_GUARD] class2→class3 哈欠保护  mar={self.mar:.3f} _yc={self._yc}")

        # ── 置信度加权投票平滑（【修复5】原简单多数表决不考虑置信度，
        # 置信度 0.36 的疲劳预测和置信度 0.90 的清醒预测权重相同，导致疲劳被稀释）
        # 改为：每票权重 = 原始置信度，高置信预测有更大话语权
        self._lstm_vote_buf.append((_display_pred, self._lstm_raw_conf))
        vote_weights = [0.0] * LSTM_NUM_CLASSES
        for _v, _c in self._lstm_vote_buf:
            if 0 <= _v < LSTM_NUM_CLASSES:
                vote_weights[_v] += float(_c)   # 累积置信度权重
        _voted_pred = int(np.argmax(vote_weights))

        # 用投票结果更新展示字段
        self.lstm_pred  = _voted_pred
        self.lstm_conf  = self._lstm_raw_conf   # 仍显示当前帧原始置信度（供概率条参考）
        self.lstm_label = LSTM_LABELS[_voted_pred]

        if LSTM_DEBUG:
            print(f"[LSTM_PRED] raw={LSTM_LABELS[self._lstm_raw_pred]}({self._lstm_raw_conf:.0%}) "
                  f"→ display={_display_label} → voted={self.lstm_label}  "
                  f"probs={np.round(probs,2)}  raw_p_yawn={self._lstm_raw_prob_yawn:.3f}")

    # ── update ─────────────────────────────────────────────────────
    def update(self, frame):
        h,w=frame.shape[:2]
        res=self._mesh.process(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))

        if not res.multi_face_landmarks:
            self.face_detected=False
            self._ebuf.append(0)
            self.perclos=sum(self._ebuf)/max(len(self._ebuf),1)
            self._set_fatigue(False)
            self.is_nodding=False
            self._tick_alert(False)
            return

        self.face_detected=True
        lm=res.multi_face_landmarks[0].landmark

        # EAR / 眨眼 / PERCLOS
        # 【修复1】EAR 先平滑再使用，减少帧间噪声对 LSTM 特征的污染
        _raw_ear=(calc_ear(lm,LEFT_EYE,w,h)+calc_ear(lm,RIGHT_EYE,w,h))/2
        self._ear_buf.append(_raw_ear)
        self.ear = sum(self._ear_buf) / len(self._ear_buf)  # 3帧平滑 EAR
        _ear_th_now = self._personal_ear_thresh if self._personal_ear_thresh else EAR_THRESH
        closed=self.ear<_ear_th_now
        if closed: self._bc+=1
        else:
            if BLINK_CONSEC <= self._bc <= BLINK_MAX: self.blink_count+=1
            self._bc=0
        self._ebuf.append(1 if closed else 0)
        self.perclos=sum(self._ebuf)/len(self._ebuf)

        # 【v5.5 修复】疲劳触发/恢复双信号：
        #   触发：PERCLOS>0.25（慢信号，90帧窗口，稳定防误报）
        #   恢复：额外检查近30帧（≈1秒）睁眼率；若 >= 75% 说明当前已清醒，
        #         允许立即清除疲劳——不再被旧的 PERCLOS 尾巴卡住无法恢复。
        self._ear_awake_buf.append(0 if closed else 1)
        _ear_awake_ratio = sum(self._ear_awake_buf) / max(len(self._ear_awake_buf), 1)
        # 实时检测收紧：90帧 PERCLOS 要明显升高，且近1秒大部分时间处于闭眼。
        # 这样普通眨眼、连眨几下不会进入疲劳计时。
        _is_tired = self.perclos > 0.42 and _ear_awake_ratio < 0.50
        self._set_fatigue(_is_tired)

        # 头部姿态（pitch / yaw / roll 全部更新）
        raw_pitch, raw_yaw, raw_roll, self._rvec, self._tvec = calc_head_pose(lm, w, h)
        self._pitch_buf.append(raw_pitch)
        self.pitch = sum(self._pitch_buf) / len(self._pitch_buf)
        self.yaw   = raw_yaw
        self.roll  = raw_roll

        # MAR 5帧平滑（必须在 _nod_machine 之前，状态机内部用 self.mar）
        self._mar_buf.append(calc_mar(lm,w,h))
        self.mar = sum(self._mar_buf) / len(self._mar_buf)

        # 【v5.3 方案A】nose_ratio 5帧平滑（状态机触发信号，与 pitch 解耦）
        self._nose_ratio_buf.append(calc_nose_ratio(lm))
        self.nose_ratio = sum(self._nose_ratio_buf) / len(self._nose_ratio_buf)

        # ── 启动校准（静坐5秒，自动计算个人 EAR/MAR 基线阈值）────
        if self._calib_frames < 150:
            self._calib_frames += 1
            self._calib_ear_buf.append(self.ear)
            self._calib_mar_buf.append(self.mar)
            if self._calib_frames == 150:
                ear_med = float(np.median(self._calib_ear_buf))
                mar_med = float(np.median(self._calib_mar_buf))
                mar_std = float(np.std(self._calib_mar_buf))
                mar_p85 = float(np.percentile(self._calib_mar_buf, 85))
                self._personal_ear_thresh = round(float(np.clip(ear_med * 0.72, 0.16, 0.23)), 3)

                # ── 个人化 MAR 张嘴阈值（修复：不再用全局 MAR_THRESH=0.30 做下限）──
                # 原因：闭嘴静止时 MAR ≈ 0.02~0.08，mar_med×3.5 ≈ 0.07~0.28，
                #       始终小于 0.30，max(…, MAR_THRESH) 把所有人都压回 0.300，
                #       导致个人化阈值失效。
                #
                # 新公式：取以下两种估计中的较大值，两者均基于个人闭嘴分布：
                #   ① 中位数 × 4.5   ：覆盖说话/微张的上浮空间，对平均水平稳健
                #   ② P85 × 3.0      ：对偶发轻微张嘴（P85 较高）更保守
                # 下限改为 0.12（足够区分闭嘴 vs 轻微张嘴），不再锁死到 0.30
                # LSTM 特征所用的 LSTM_MAR_THRESH 保持不变（训练时固定值，不受此影响）
                _mar_candidate = max(mar_med * 4.5, mar_p85 * 3.0)
                self._personal_mar_thresh = round(max(_mar_candidate, 0.12), 3)

                print(f"[CALIB] EAR 基线={ear_med:.3f}  → 个人闭眼阈值={self._personal_ear_thresh:.3f}")
                print(f"[CALIB] MAR 基线={mar_med:.3f}  std={mar_std:.3f}  P85={mar_p85:.3f}")
                print(f"[CALIB]   候选值: med×4.5={mar_med*4.5:.3f}  P85×3.0={mar_p85*3.0:.3f}")
                print(f"[CALIB]   → 个人张嘴阈值={self._personal_mar_thresh:.3f}"
                      + ("  ★已个人化" if self._personal_mar_thresh != MAR_THRESH else "  与默认相同"))
                print(f"[CALIB] 校准完成，切换为个人化阈值")

        # 使用个人化阈值（校准完成后）或默认阈值
        _ear_th = self._personal_ear_thresh if self._personal_ear_thresh else EAR_THRESH
        _mar_th = self._personal_mar_thresh if self._personal_mar_thresh else MAR_THRESH

        # 点头状态机（保留，用于显示点头次数）
        self._nod_machine()
        open_=self.mar > (self._personal_mar_thresh if self._personal_mar_thresh else MAR_THRESH)
        if self._yawn_cd>0: self._yawn_cd-=1
        if open_:
            self._yc += 1
        elif not open_:
            if self._yc >= YAWN_FRAMES and self._yawn_cd == 0:
                self.yawn_count += 1
                self._yawn_cd = YAWN_COOLDOWN
            self._yc = 0

        # 连续闭眼帧计数（保留字段，不再用于警报触发）
        _ear_th_alert = self._personal_ear_thresh if self._personal_ear_thresh else EAR_THRESH
        if self.ear < _ear_th_alert:
            self._closed_frames += 1
            self._microsleep_frames += 1
        else:
            self._closed_frames = 0
            self._microsleep_frames = 0

        # ── LSTM 推理（【修复4】必须在 alert 判断之前执行，否则本帧等级判断用上一帧的 LSTM 结果）──
        self._infer_lstm(
            ear        = self.ear,
            mar        = self.mar,
            perclos    = self.perclos,
            pitch      = self.pitch,
            yaw        = self.yaw,
            roll       = self.roll,
            eye_closed = closed,
            mouth_open = open_,
        )

        # ── 【v5.8】LSTM 等级 EMA 评分（主导融合，替代硬性帧数门槛）──────
        # 仅在 class2 高置信且有持续生理证据时累计，避免清醒/短眨眼概率尖峰推高等级。
        _p2 = 0.0
        if self._lstm_raw_pred >= 0:
            _mar_th_ema = self._personal_mar_thresh if self._personal_mar_thresh else MAR_THRESH
            _is_yawning_ema = self.mar > _mar_th_ema and self._yc >= LSTM_YAWN_ASSIST_FRAMES
            _has_fatigue_evidence = (
                self.perclos >= 0.30
                or self._closed_frames >= 10
                or self.fatigue_duration >= 3.0
            )
            if (self._lstm_raw_pred == 2
                    and self._lstm_raw_conf >= 0.65
                    and _has_fatigue_evidence
                    and not _is_yawning_ema):
                _p2 = float(self._lstm_raw_probs[2]) if len(self._lstm_raw_probs) > 2 else 0.0
                if self._closed_frames < 8 and self.perclos < 0.28:
                    _p2 *= 0.25
        self._lstm_level_score = (LSTM_SCORE_ALPHA * _p2
                                  + (1.0 - LSTM_SCORE_ALPHA) * self._lstm_level_score)
        if LSTM_DEBUG and self._lstm_raw_pred >= 0:
            print(f"[LSTM_SCORE] p2={_p2:.3f}  ema_score={self._lstm_level_score:.3f}  "
                  f"heavy>={LSTM_SCORE_HEAVY}? {self._lstm_level_score >= LSTM_SCORE_HEAVY}")

        # ── 警报条件：融合等级 >= 2（重度疲劳）持续 SEVERE_FATIGUE_DELAY 秒后触发 ──
        _now_alert = time.time()
        _fused_level = get_fused_level(self)["level"]
        _is_severe   = (_fused_level >= 2)
        if _is_severe:
            if self._severe_fatigue_start is None:
                self._severe_fatigue_start = _now_alert
            _severe_elapsed = _now_alert - self._severe_fatigue_start
        else:
            self._severe_fatigue_start = None
            _severe_elapsed = 0.0
        self._tick_alert(_is_severe and _severe_elapsed >= SEVERE_FATIGUE_DELAY)

        # ── LSTM 辅助哈欠计数（保留在 EMA 更新之后）────────────────
        if (self._lstm_raw_prob_yawn >= LSTM_YAWN_CONF
                and self._yc >= LSTM_YAWN_ASSIST_FRAMES
                and self._yawn_cd == 0
                and self._nod_state == 'idle'):
            self.yawn_count += 1
            self._yawn_cd = YAWN_COOLDOWN
            self._yc = 0
            if LSTM_DEBUG:
                print(f"[YAWN_ASSIST] LSTM 辅助确认哈欠 #{self.yawn_count}  "
                      f"raw_p_yawn={self._lstm_raw_prob_yawn:.2f}")

        # ── LSTM 融合持续确认计数器（兼容保留）──
        _lstm_class_to_level = {0: 0, 1: 0, 2: 2, 3: 0}
        _cur_lv = _lstm_class_to_level.get(
            self._lstm_raw_pred if self._lstm_raw_pred >= 0 else 0, 0)
        # 哈欠保护：嘴明显张开时 class2 不触发等级升级，避免哈欠被误判为重度疲劳
        _mar_th_fuse = self._personal_mar_thresh if self._personal_mar_thresh else MAR_THRESH
        _is_yawning_now = (self.mar > _mar_th_fuse and self._yc >= LSTM_YAWN_ASSIST_FRAMES)
        # 只有原始置信度达标且原始预测为 class2 且当前非哈欠才参与升级确认
        if self._lstm_raw_pred == 2 and self._lstm_raw_conf >= LSTM_FUSE_CONF and not _is_yawning_now:
            if _cur_lv == self._lstm_fuse_lv:
                self._lstm_fuse_cnt = min(self._lstm_fuse_cnt + 1, LSTM_FUSE_HOLD * 2)
            else:
                self._lstm_fuse_lv  = _cur_lv
                self._lstm_fuse_cnt = 1
            if self._lstm_fuse_cnt >= LSTM_FUSE_HOLD:
                self._lstm_stable_lv = self._lstm_fuse_lv
        else:
            # 条件不满足时逐帧衰减，避免等级卡住
            self._lstm_fuse_cnt = max(self._lstm_fuse_cnt - 1, 0)
            if self._lstm_fuse_cnt == 0:
                self._lstm_stable_lv = 0
                self._lstm_fuse_lv   = 0

        # 关键点标注
        self._draw_lm(frame,lm,w,h)
        if self._rvec is not None:
            draw_axes(frame,self._rvec,self._tvec,w,h)

    # ── 点头状态机（三段式：idle → down → up 回抬确认）────────────
    # ── 点头状态机（三段式：idle → down → up）────────────────────
    # 【v5.3 方案A】用 nose_ratio 替代 pitch 作为触发信号：
    #   - nose_ratio = (鼻尖y - 额头y) / (下巴y - 额头y)，正脸约 0.45~0.55
    #   - 低头时 ratio 增大，与摄像头焦距/PnP 符号完全无关
    #   - pitch 保留用于 LSTM 特征，不参与状态机判断
    #   - 保留 v5.1 修复：先算 delta 再更新基准 + 15% 滞后容忍
    def _nod_machine(self):
        mouth_open = self.mar > (self._personal_mar_thresh if self._personal_mar_thresh else MAR_THRESH)

        # 先用旧基准计算 delta（v5.1 修复：避免当前帧污染基准）
        baseline = self._nod_baseline if self._nod_baseline is not None else self.nose_ratio
        delta = self.nose_ratio - baseline   # 低头时 > 0
        pitch_baseline = self._pitch_baseline if self._pitch_baseline is not None else self.pitch
        pitch_delta = abs(self.pitch - pitch_baseline)
        down_by_ratio = delta > NOD_DELTA_DOWN
        down_by_pitch = (delta > NOD_DELTA_DOWN * 0.45 and pitch_delta > NOD_PITCH_DELTA)
        hold_down = delta > NOD_DELTA_DOWN * 0.85 or (
            delta > NOD_DELTA_DOWN * 0.40 and pitch_delta > NOD_PITCH_DELTA * 0.80
        )
        returned_upright = delta < NOD_DELTA_UP and pitch_delta < NOD_PITCH_DELTA * 0.55

        if self._nod_state == 'idle':
            # 【修复】idle 时嘴张开（哈欠/说话）则跳过本帧，不更新基准也不触发，
            # 但 down/up 阶段不受影响，避免点头途中偶发张嘴被错误重置
            if mouth_open:
                self.is_nodding = False
                return

            # 【修复】基准只在 delta 较小（接近真正静止）时更新，
            # 避免用户缓慢低头时基准漂移跟上，导致 delta 始终无法超过阈值
            if abs(delta) < NOD_DELTA_DOWN * 0.6:
                self._baseline_buf.append(self.nose_ratio)
                if len(self._baseline_buf) >= 10:
                    self._nod_baseline = sum(self._baseline_buf) / len(self._baseline_buf)
                    self._pitch_baseline = self.pitch

            if down_by_ratio or down_by_pitch:
                self._nod_dir = 1
                self._nod_state='down'; self._nod_frames=1
                self.is_nodding=False
                if LSTM_DEBUG:
                    print(f"[NOD] 触发低头 nose_ratio={self.nose_ratio:.3f} "
                          f"delta={delta:+.3f} pitch_delta={pitch_delta:+.1f} baseline={baseline:.3f}")
            else:
                self.is_nodding=False

        elif self._nod_state == 'down':
            # 维持阈值加入 15% 滞后（v5.1 修复）；此阶段不受 mouth_open 影响
            if hold_down:
                self._nod_frames += 1
                self.is_nodding = (self._nod_frames >= NOD_MIN_FRAMES)
                if self._nod_frames > NOD_MAX_FRAMES:
                    self._nod_state='idle'; self._nod_frames=0; self._nod_dir=0
                    self.is_nodding=False
                    if LSTM_DEBUG:
                        print(f"[NOD] 超时重置（持续低头 > {NOD_MAX_FRAMES} 帧）")
            else:
                if self._nod_frames >= NOD_MIN_FRAMES:
                    self._nod_state='up'; self._nod_up_frames=1; self.is_nodding=True
                else:
                    self._nod_state='idle'; self._nod_frames=0; self._nod_dir=0
                    self.is_nodding=False

        elif self._nod_state == 'up':
            # 此阶段不受 mouth_open 影响
            self._nod_up_frames += 1
            # 【修复】改为单侧判断 delta < NOD_DELTA_UP：只要鼻尖回到基准附近或以上
            # 即可确认，不再要求精确落入 ±NOD_DELTA_UP 的双侧窗口（过严导致抬头到位也判不出）
            if returned_upright:
                self.nod_count += 1
                self._nod_state='idle'; self._nod_frames=0; self._nod_up_frames=0
                self._nod_dir=0; self.is_nodding=False
                if LSTM_DEBUG:
                    print(f"[NOD] 确认点头 #{self.nod_count}  "
                          f"nose_ratio={self.nose_ratio:.3f} delta={delta:+.3f}")
            elif self._nod_up_frames > NOD_UP_MAX_FRAMES:
                self._nod_state='idle'; self._nod_frames=0; self._nod_up_frames=0
                self._nod_dir=0; self.is_nodding=False
            else:
                self.is_nodding=True

    # ── 复合警告 ──────────────────────────────────────────────────
    def _tick_alert(self, trigger):
        now=time.time()

        # ① trigger 松开后重新上弦（边沿触发：必须先 False 再 True 才触发）
        if not trigger:
            self._alert_armed = True

        # ② 触发条件：trigger 上升沿 + 已上弦 + 不在冷却期
        if (trigger
                and self._alert_armed
                and not self.nod_eye_alert
                and now >= self._alert_cooldown_end):
            self.nod_eye_alert = True
            self._alert_start  = now
            self.nod_eye_count += 1
            self._sounded      = False
            self._alert_armed  = False   # 锁定，直到 trigger 变 False

        # ③ 警报持续期间处理
        if self.nod_eye_alert:
            if not self._sounded:
                if HAS_SOUND:
                    threading.Thread(target=lambda:winsound.Beep(1200,700),
                                     daemon=True).start()
                self._sounded=True
            # ④ 持续时间到 → 清除警报，启动冷却
            if now-(self._alert_start or now) > ALERT_HOLD_SEC:
                self.nod_eye_alert        = False
                self._alert_start         = None
                self._alert_cooldown_end  = now + ALERT_COOLDOWN_SEC  # 冷却 5 秒

    def _set_fatigue(self, tired):
        now = time.time()
        if tired:
            if not self.is_fatigued:
                # 疲劳发作：记录起始时刻，重置累计时长
                self.fatigue_start     = now
                self._fatigue_acc      = 0.0   # 累计疲劳时长（仅计 tired=True 的帧）
                self._last_tired_ts    = now
                self.is_fatigued       = True
            else:
                # 持续疲劳：只累加 tired=True 帧之间的时间差（不计 tired=False 的间隙）
                dt = now - getattr(self, '_last_tired_ts', now)
                self._fatigue_acc = getattr(self, '_fatigue_acc', 0.0) + min(dt, 0.5)
                self._last_tired_ts = now
            self._fatigue_clear_cnt = 0
            self.fatigue_duration = getattr(self, '_fatigue_acc', now - self.fatigue_start)
        else:
            # tired=False：暂停计时（不更新 fatigue_duration），等待连续20帧后彻底清除
            self._last_tired_ts = now   # 更新时间戳，避免下次恢复时突跳
            self._fatigue_clear_cnt = getattr(self, '_fatigue_clear_cnt', 0) + 1
            if self._fatigue_clear_cnt >= 20:
                self.is_fatigued       = False
                self.fatigue_start     = None
                self.fatigue_duration  = 0.0
                self._fatigue_acc      = 0.0
                self._fatigue_clear_cnt = 0

    def _draw_lm(self, frame, lm, w, h):
        for eye in [LEFT_EYE,RIGHT_EYE]:
            for i in eye: cv2.circle(frame,(int(lm[i].x*w),int(lm[i].y*h)),2,(0,205,205),-1)
            pts=np.array([(int(lm[i].x*w),int(lm[i].y*h)) for i in eye],np.int32)
            cv2.polylines(frame,[pts],True,(0,185,185),1)
        # 【修复】嘴部标注改为实际计算用的 lm[13]/lm[14]（唇内缘），不再用 lm[0]/lm[17]
        for i in [61,291,13,14]:
            cv2.circle(frame,(int(lm[i].x*w),int(lm[i].y*h)),2,(0,205,245),-1)
        cv2.line(frame,(int(lm[61].x*w),int(lm[61].y*h)),
                       (int(lm[291].x*w),int(lm[291].y*h)),(0,185,235),1)
        cv2.line(frame,(int(lm[13].x*w),int(lm[13].y*h)),
                       (int(lm[14].x*w),int(lm[14].y*h)),(0,185,235),1)


# ─── 渲染 ──────────────────────────────────────────────────────────
def render(frame, det, lv, flash):
    canvas=np.zeros((FULL_H,WIN_W,3),dtype=np.uint8)
    canvas[:]=C.BG
    lvc=C.LEVEL[lv["level"]]

    # ══ 标题栏 ═══════════════════════════════════════════════════
    filled(canvas,0,0,WIN_W,TITLE_H,C.PANEL)
    hsep(canvas,0,TITLE_H,WIN_W)
    canvas=txt(canvas,[
        ("疲劳驾驶检测系统",                              (WIN_W//2, 6),  F22, C.CYAN, "mt"),
        ("MediaPipe 精准识别  |  LSTM 模型融合  |  实时监控", (WIN_W//2,29), F13, C.GRAY, "mt"),
    ])

    # ══ 摄像头区域（左侧，高度仍为 CAM_H）════════════════════════
    cy0=TITLE_H
    cam=cv2.resize(frame,(CAM_W,CAM_H))

    if lv["blink"] and flash:
        cv2.rectangle(cam,(0,0),(CAM_W-1,CAM_H-1),lvc,6 if lv["level"]==4 else 4)

    if det.nod_eye_alert and flash:
        filled(cam,0,0,CAM_W,CAM_H,C.RED,0.12)
        filled(cam,0,CAM_H//2-50,CAM_W,CAM_H//2+50,(100,0,0),0.82)
        cv2.rectangle(cam,(0,CAM_H//2-50),(CAM_W-1,CAM_H//2+50),C.RED,3)
        cam=txt(cam,[
            ("⚠  严重疲劳警报  ⚠",          (CAM_W//2,CAM_H//2-34), F30, C.RED,   "mm"),
            ("检测到严重疲劳  请及时休息",    (CAM_W//2,CAM_H//2+4),  F19, C.WHITE, "mm"),
            (f"已触发 {det.nod_eye_count} 次",(CAM_W//2,CAM_H//2+30),F15, C.YELLOW,"mm"),
        ])

    ov=cam.copy(); cv2.rectangle(ov,(0,0),(CAM_W,44),C.BG,-1)
    cv2.addWeighted(ov,0.76,cam,0.24,0,cam)
    cam_items=[
        (f"疲劳等级：{lv['name']}",(10,4), F17,lvc),
        (lv["desc"],              (10,26),F13,C.GRAY),
    ]
    if not det.face_detected:
        cam_items.append(("未检测到人脸",(CAM_W//2,20),F15,C.YELLOW,"mm"))
    elif det.is_fatigued:
        cam_items.append((f"持续 {det.fatigue_duration:.1f}s",(CAM_W-8,20),F15,lvc,"rm"))
    cam=txt(cam,cam_items)

    pc2=C.RED if det.is_nodding else C.GREEN
    nod_lbl="[ 低头 ]" if det.is_nodding else ""
    cam=txt(cam,[
        (f"俯仰 {det.pitch:+.1f}°",(8,CAM_H-56),F15,pc2),
        (nod_lbl,                  (115,CAM_H-56),F15,C.RED),
        (f"偏转 {det.yaw:+.1f}°", (8,CAM_H-38),F13,C.DGRAY),
        (f"翻滚 {det.roll:+.1f}°",(8,CAM_H-22),F13,C.DGRAY),
    ])

    canvas[cy0:cy0+CAM_H, 0:CAM_W]=cam
    # 摄像头下方 EXTRA_H 填充背景色
    filled(canvas,0,cy0+CAM_H, CAM_W, cy0+CAM_H+EXTRA_H, C.BG)
    vsep(canvas,CAM_W,TITLE_H,TITLE_H+PANEL_H)

    # ══ 右侧面板（PANEL_H = CAM_H + EXTRA_H = 560px）══════════
    PX=CAM_W+8
    PW=PANEL_W-16
    py=TITLE_H+7

    # ── 1. 综合疲劳等级卡片（LSTM 主导 + 规则保底）────────────────────────
    ch=94   # 扩高：容纳标题 + 描述 + 融合来源说明 + 持续时间
    if lv["level"]>=2 and flash: filled(canvas,PX,py,PX+PW,py+ch,lvc,0.14)
    else: filled(canvas,PX,py,PX+PW,py+ch,C.CARD)
    cv2.rectangle(canvas,(PX,py),(PX+PW,py+ch),lvc,2)
    dur_t=f"{det.fatigue_duration:.1f} 秒" if det.is_fatigued else "—"
    nf="（未检测到人脸）" if not det.face_detected else ""
    # 计算规则侧等级（保底，最高 level1）和 LSTM 侧等级（EMA 评分驱动）
    _rule_lv_obj  = get_level(det.is_fatigued, det.fatigue_duration)
    _rule_lv_name = _rule_lv_obj["name"]
    _lstm_score   = det._lstm_level_score
    _lstm_ready   = det._lstm_raw_pred >= 0
    _mild_evidence = det.perclos >= 0.34 or det._closed_frames >= 14 or det.fatigue_duration >= 5.0
    _heavy_evidence = det.perclos >= 0.42 or det._closed_frames >= 28 or det.fatigue_duration >= 8.0
    _show_heavy = (
        _lstm_score >= LSTM_SCORE_HEAVY
        and det._lstm_raw_pred == 2
        and det._lstm_raw_conf >= LSTM_FUSE_CONF
        and det._lstm_fuse_cnt >= LSTM_FUSE_HOLD
        and _heavy_evidence
    )
    _show_mild = (
        _lstm_score >= LSTM_SCORE_MILD
        and det._lstm_raw_conf >= 0.68
        and det._lstm_raw_pred in (1, 2)
        and _mild_evidence
    )
    if not _lstm_ready:
        _lstm_lv_name = "采集中"
    elif _show_heavy:
        _lstm_lv_name = "重度"
    elif _show_mild:
        _lstm_lv_name = "轻度"
    else:
        _lstm_lv_name = "清醒"
    _score_color = C.RED if _show_heavy else C.ORANGE if _show_mild else C.GREEN
    canvas=txt(canvas,[
        ("综合疲劳等级  ( LSTM 主导 + 规则保底 )", (PX+PW//2,py+4),  F13, C.GRAY,  "mt"),
        (f"【第{lv['level']}级】{lv['name']}",     (PX+PW//2,py+22), F22, lvc,    "mt"),
        (lv["desc"]+nf,                            (PX+PW//2,py+50), F13, C.WHITE, "mt"),
        (f"规则(保底)：{_rule_lv_name}  |  LSTM评分：{_lstm_score:.2f}→{_lstm_lv_name}",
                                                   (PX+PW//2,py+68), F11, C.DGRAY, "mt"),
        (f"持续：{dur_t}",                         (PX+PW-6, py+4),  F11, C.GRAY,  "rt"),
    ])
    # LSTM 评分进度条（右上角小条）
    _score_bar_w = 60
    _score_bar_h = 6
    _sbx = PX + PW - _score_bar_w - 6
    _sby = py + 16
    filled(canvas, _sbx, _sby, _sbx+_score_bar_w, _sby+_score_bar_h, C.CARD2)
    cv2.rectangle(canvas, (_sbx, _sby), (_sbx+_score_bar_w, _sby+_score_bar_h), C.BORDER, 1)
    _sfw = int(_score_bar_w * min(_lstm_score, 1.0))
    if _sfw > 1:
        filled(canvas, _sbx+1, _sby+1, _sbx+_sfw, _sby+_score_bar_h-1, _score_color, 0.9)
    py+=ch+6

    # ── 2. 疲劳进度条 ────────────────────────────────────────────
    canvas=txt(canvas,[("疲劳累积进度",(PX,py),F13,C.GRAY)])
    py+=16
    thresholds=[2,10,20]; bar_labels=["轻度 2s","重度10s","极危20s"]
    for i in range(3):
        lo=thresholds[i-1] if i>0 else 0; hi=thresholds[i]
        val=max(0,det.fatigue_duration-lo)
        pbar(canvas,PX,py,PW,15,val,hi-lo,C.LEVEL[i+1])
        ratio=min(val/max(hi-lo,1),1.0)
        canvas=txt(canvas,[
            (bar_labels[i],(PX+4,py+1),  F11,C.WHITE),
            (f"{ratio:.0%}",(PX+PW-4,py+1),F11,C.LEVEL[i+1],"rt"),
        ])
        py+=22
    py+=4; hsep(canvas,PX,py,PX+PW); py+=7

    # ── 3. 实时指标：EAR / MAR / PERCLOS ─────────────────────────
    canvas=txt(canvas,[("实时检测指标",(PX,py),F13,C.GRAY)])
    py+=16
    ew=det.ear<EAR_THRESH and det.face_detected
    mw=det.mar>MAR_THRESH and det.face_detected
    pw2=det.perclos>0.40
    metrics3=[
        ("EAR 闭眼",  f"{det.ear:.3f}",     ew,  C.CYAN),
        ("MAR 张嘴",  f"{det.mar:.3f}",     mw,  C.YELLOW),
        ("PERCLOS",   f"{det.perclos:.1%}", pw2, C.ORANGE),
    ]
    cw3=(PW-8)//3; rh3=54
    for i,(label,val,warn,color) in enumerate(metrics3):
        cx=PX+i*(cw3+4); cy=py
        filled(canvas,cx,cy,cx+cw3,cy+rh3,C.CARD)
        cv2.rectangle(canvas,(cx,cy),(cx+cw3,cy+rh3),
                      C.RED if warn else C.BORDER, 2 if warn else 1)
        canvas=txt(canvas,[
            (label,        (cx+5,cy+4),  F11,C.GRAY),
            (val,          (cx+5,cy+22), F22,C.RED if warn else color),
            ("!" if warn else "",(cx+cw3-5,cy+4),F13,C.RED,"rt"),
        ])
    py+=rh3+6; hsep(canvas,PX,py,PX+PW); py+=7

    # ── 4. 行为统计：2×2 网格 ────────────────────────────────────
    canvas=txt(canvas,[("行为统计",(PX,py),F13,C.GRAY)])
    py+=16
    alert_val  = str(det.nod_eye_count)
    alert_warn = det.nod_eye_alert
    alert_color= C.RED if alert_warn else C.PURPLE
    behaviors=[
        ("眨眼次数", str(det.blink_count), False,      C.BLUE,   None, None),
        ("哈欠次数", str(det.yawn_count),  False,      C.ORANGE, None, None),
        ("点头次数", str(det.nod_count),   det.is_nodding, C.CYAN,
            "低头中" if det.is_nodding else "正常",
            C.RED if det.is_nodding else C.GREEN),
        ("严重疲劳警报", alert_val,         alert_warn, alert_color,
            "警报中" if alert_warn else "正常",
            C.RED if alert_warn else C.GREEN),
    ]
    cw2=(PW-4)//2; rh2=62; row_gap=4
    for i,(label,val,hl,color,sublbl,subclr) in enumerate(behaviors):
        col=i%2; row=i//2
        cx=PX+col*(cw2+4); cy=py+row*(rh2+row_gap)
        is_alert_card=(i==3)
        if hl and flash and is_alert_card:
            filled(canvas,cx,cy,cx+cw2,cy+rh2,C.RED,0.20)
        else:
            filled(canvas,cx,cy,cx+cw2,cy+rh2,C.CARD)
        cv2.rectangle(canvas,(cx,cy),(cx+cw2,cy+rh2),
                      C.RED if (hl and is_alert_card) else (C.CYAN if hl else C.BORDER),
                      2 if hl else 1)
        canvas=txt(canvas,[
            (label, (cx+cw2//2, cy+5),  F13, C.GRAY, "mt"),
            (val,   (cx+cw2//2, cy+22), F30, color,  "mt"),
        ])
        if sublbl:
            canvas=txt(canvas,[(sublbl,(cx+cw2//2,cy+rh2-16),F11,subclr,"mt")])
    py+=2*(rh2+row_gap)+2; hsep(canvas,PX,py,PX+PW); py+=6

    # ── 5. LSTM 预测卡片（4类概率条）──────────────────────────────
    canvas=txt(canvas,[("LSTM 模型预测",(PX,py),F13,C.GRAY)])
    py+=16
    card_h=82   # 扩高：容纳标签行 + 4类概率条 + 标签文字
    if det._lstm_raw_pred >= 0:
        lc_lstm = (C.LSTM_PRED[det.lstm_pred]
                   if 0 <= det.lstm_pred < len(C.LSTM_PRED) else C.DGRAY)
        raw_lc  = (C.LSTM_PRED[det._lstm_raw_pred]
                   if 0 <= det._lstm_raw_pred < len(C.LSTM_PRED) else C.DGRAY)
        if det.lstm_pred >= 2 and flash:
            filled(canvas,PX,py,PX+PW,py+card_h,lc_lstm,0.14)
        else:
            filled(canvas,PX,py,PX+PW,py+card_h,C.CARD)
        cv2.rectangle(canvas,(PX,py),(PX+PW,py+card_h),lc_lstm,2)

        # 行①：投票结果标签 + 原始单帧标签
        _raw_lbl = LSTM_LABELS[det._lstm_raw_pred] if det._lstm_raw_pred >= 0 else '?'
        canvas=txt(canvas,[
            (det.lstm_label,        (PX+6,         py+4),  F17, lc_lstm,  "lt"),
            (f"单帧:{_raw_lbl}",    (PX+PW-6,      py+4),  F11, raw_lc,   "rt"),
            (f"置信 {det._lstm_raw_conf:.0%}", (PX+PW-6, py+18), F11, C.GRAY, "rt"),
        ])

        # 行②：4类概率横向进度条
        _bar_x0 = PX+4;  _bar_w_total = PW-8
        _bar_cw  = (_bar_w_total-6)//4   # 每个子条宽度（含间距 2px）
        _bar_y0  = py+32; _bar_h = 18
        _cls_labels = ['清醒','轻度','重度','哈欠']
        for ci in range(LSTM_NUM_CLASSES):
            _cx = _bar_x0 + ci*(_bar_cw+2)
            _prob = float(det._lstm_raw_probs[ci]) if len(det._lstm_raw_probs)>ci else 0.0
            _bclr = C.LSTM_PRED[ci]
            # 底框
            filled(canvas,_cx,_bar_y0,_cx+_bar_cw,_bar_y0+_bar_h,C.CARD2)
            cv2.rectangle(canvas,(_cx,_bar_y0),(_cx+_bar_cw,_bar_y0+_bar_h),
                          C.BORDER if ci!=det.lstm_pred else _bclr,1)
            # 填充条
            _fw = int(_bar_cw * _prob)
            if _fw>1:
                filled(canvas,_cx+1,_bar_y0+1,_cx+_fw,_bar_y0+_bar_h-1,_bclr,
                       0.85 if ci==det.lstm_pred else 0.45)
            # 行③：概率百分比 + 类名
            canvas=txt(canvas,[
                (f"{_prob:.0%}", (_cx+_bar_cw//2, _bar_y0+1),  F11, C.WHITE, "mt"),
                (_cls_labels[ci],(_cx+_bar_cw//2, _bar_y0+_bar_h+2), F11,
                 _bclr if ci==det.lstm_pred else C.DGRAY, "mt"),
            ])
    else:
        filled(canvas,PX,py,PX+PW,py+card_h,C.CARD)
        cv2.rectangle(canvas,(PX,py),(PX+PW,py+card_h),C.BORDER,1)
        canvas=txt(canvas,[
            (det.lstm_label,(PX+PW//2,py+28),F17,C.DGRAY,"mt"),
        ])
    py+=card_h+6; hsep(canvas,PX,py,PX+PW); py+=6

    # ── 6. 阈值参数说明 ──────────────────────────────────────────
    _ear_disp = f"{det._personal_ear_thresh:.3f}★" if det._personal_ear_thresh else f"{EAR_THRESH}(校准中)"
    _mar_disp = f"{det._personal_mar_thresh:.3f}★" if det._personal_mar_thresh else f"{MAR_THRESH}(校准中)"
    _calib_pct = min(det._calib_frames / 150 * 100, 100)
    canvas=txt(canvas,[
        (f"EAR<{_ear_disp}  MAR>{_mar_disp}  PERCLOS>40%",
         (PX,py),F11,C.DGRAY),
        (f"点头: nose_ratio 偏移>{NOD_DELTA_DOWN:.3f}  {NOD_MIN_FRAMES}-{NOD_MAX_FRAMES}帧有效"
         + (f"  校准{_calib_pct:.0f}%" if _calib_pct < 100 else "  ★个人化")
         + f"  LSTM哈欠概率阈值:{LSTM_YAWN_CONF}",
         (PX,py+14),F11,C.DGRAY if _calib_pct>=100 else C.YELLOW),
    ])

    # ══ 底部全宽状态栏（跟随 FULL_H）═════════════════════════════
    by0=TITLE_H+PANEL_H
    filled(canvas,0,by0,WIN_W,FULL_H,C.PANEL)
    hsep(canvas,0,by0,WIN_W)
    ec=C.RED if det.ear<EAR_THRESH else C.CYAN
    mc=C.RED if det.mar>MAR_THRESH  else C.YELLOW
    pc=C.RED if det.perclos>0.40    else C.ORANGE
    nc=C.RED if det.is_nodding      else C.GREEN
    lc_bot=C.LSTM_PRED[det.lstm_pred] if 0 <= det.lstm_pred < len(C.LSTM_PRED) else C.DGRAY
    _p_yawn_color = C.ORANGE if det._lstm_raw_prob_yawn >= LSTM_YAWN_CONF else C.DGRAY
    ts=time.strftime("%Y-%m-%d %H:%M:%S")
    canvas=txt(canvas,[
        (f"EAR:{det.ear:.3f}",         (10,  by0+12),F15,ec),
        (f"MAR:{det.mar:.3f}",         (118, by0+12),F15,mc),
        (f"PERCLOS:{det.perclos:.1%}", (226, by0+12),F15,pc),
        (f"俯仰:{det.pitch:+.1f}°",   (374, by0+12),F15,nc),
        (f"眨眼:{det.blink_count}",    (468, by0+12),F15,C.BLUE),
        (f"哈欠:{det.yawn_count}",     (548, by0+12),F15,C.ORANGE),
        (f"点头:{det.nod_count}",      (628, by0+12),F15,C.CYAN),
        (f"LSTM:{det.lstm_label}",     (718, by0+12),F13,lc_bot),
        (ts,                           (WIN_W-8,by0+12),F13,C.GRAY,"rt"),
    ])

    return canvas


# ─── 主程序 ────────────────────────────────────────────────────────
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--source",default="0")
    args=ap.parse_args()
    src=int(args.source) if args.source.isdigit() else args.source
    cap=cv2.VideoCapture(src)
    if not cap.isOpened(): print("无法打开视频源:",args.source); return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
    cap.set(cv2.CAP_PROP_FPS,30)

    det=FatigueDetector()
    cv2.namedWindow("疲劳驾驶检测系统",cv2.WINDOW_NORMAL)
    cv2.resizeWindow("疲劳驾驶检测系统",WIN_W,FULL_H)

    flash_on=False; last_flash=time.time()
    print(f"系统启动 | {WIN_W}×{FULL_H} | Q/ESC 退出")
    print(f"  LSTM: {'已加载 ✓' if det._lstm_model else '未加载（纯规则模式）'}")
    print(f"  PERCLOS 窗口: {PERCLOS_WIN} 帧  LSTM_MAR_THRESH: {LSTM_MAR_THRESH}  LSTM_EAR_THRESH: {LSTM_EAR_THRESH}  LSTM_PERCLOS_EAR_THRESH: {LSTM_PERCLOS_EAR_THRESH}")
    print(f"  点头阈值: nose_ratio 偏移>{NOD_DELTA_DOWN:.3f}  回抬<{NOD_DELTA_UP:.3f}  有效帧:{NOD_MIN_FRAMES}-{NOD_MAX_FRAMES}")
    print(f"  调试日志: 按 D 键开关 | 按 P 键打印当前 pitch（用于诊断点头方向）")
    print(f"  提示: 启动后请静坐 5 秒等待个人化校准完成")

    while True:
        ret,frame=cap.read()
        if not ret: print("读取失败"); break
        det.update(frame)
        lv=get_fused_level(det)
        now=time.time()
        if now-last_flash>0.35: flash_on=not flash_on; last_flash=now
        canvas=render(frame,det,lv,flash_on)
        cv2.imshow("疲劳驾驶检测系统",canvas)
        key=cv2.waitKey(1)&0xFF
        if key in(ord('q'),27): break
        elif key==ord('d') or key==ord('D'):
            import models.lstm_model as _lm_mod  # noqa
            import detect as _self_mod            # noqa
            # 直接切换全局 LSTM_DEBUG
            import sys as _sys
            _mod = _sys.modules[__name__]
            _mod.LSTM_DEBUG = not _mod.LSTM_DEBUG
            print(f"[调试] LSTM_DEBUG = {_mod.LSTM_DEBUG}")
        elif key==ord('p') or key==ord('P'):
            bl = det._nod_baseline if det._nod_baseline is not None else det.nose_ratio
            print(f"[NOD诊断] nose_ratio={det.nose_ratio:.4f}  baseline={bl:.4f}  "
                  f"delta={det.nose_ratio-bl:+.4f}  pitch={det.pitch:+.1f}°  "
                  f"nod_state={det._nod_state}")
            print(f"  → 低头时 delta 应超过 +{NOD_DELTA_DOWN:.3f}，"
                  f"当前 delta={det.nose_ratio-bl:+.4f}")

    cap.release(); cv2.destroyAllWindows(); print("已退出")

if __name__=="__main__":
    main()
