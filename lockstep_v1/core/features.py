# lockstep/features.py
"""
Per-frame feature extraction for the (third-party) LSTM. Produces the 10
features in FEATURE_ORDER, matching detect.py of the original project.

!! PARITY WARNING !!
The training CSV was produced by the original authors' collection code
(utils/feature_extractor.py: 6-point MAR on outer lips [61,291,0,17,267,37],
EAR threshold 0.25, MAR threshold 0.6, 6-point PnP). detect.py (the code that
was used for NTHU/YawDD validation) uses a DIFFERENT MAR (inner lips 13/14,
threshold 0.30), 12-point PnP, and EAR threshold 0.22 for eye_closed. Which of
the two matches the numbers in all_features_fixed.csv decides whether the
model sees in-distribution data. Run feature_parity_check.py to find out, then
change ONLY the constants / functions in the block marked SPEC below.

Changes vs the previous features.py:
  * returns None when there is no face (never pushes zeros into the window)
  * `warm` is False until the 90-frame buffers are full
  * same physical clipping as detect.py
  * head-pose pitch sign guard identical to detect.py (see note in _head_pose)
"""
import collections
import numpy as np

# ===================== SPEC (must equal the training data) =====================
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
MOUTH     = [61, 291, 13, 14]            # corner L, corner R, inner upper, inner lower
FACE_IDX  = [1, 152, 263, 33, 234, 454, 168, 8, 200, 58, 288, 6]
FACE_3D   = np.array([
    [0.0, 0.0, 0.0], [0.0, -63.6, -12.5], [-43.3, 32.7, -26.0],
    [43.3, 32.7, -26.0], [-57.0, 4.5, -40.0], [57.0, 4.5, -40.0],
    [0.0, 14.0, -8.0], [0.0, 68.0, -20.0], [0.0, -45.0, -10.0],
    [-38.0, -20.0, -30.0], [38.0, -20.0, -30.0], [0.0, 8.0, -5.0],
], dtype=np.float64)
EAR_TH = 0.22            # eye_closed feature
MAR_TH = 0.30            # mouth_open feature
PERCLOS_EAR_TH = 0.25    # perclos_cont
ROLL_WIN = 90            # frames for perclos_cont / ear_mean_roll / ear_std_roll
# ===============================================================================

FEATURE_ORDER = ['ear', 'mar', 'perclos_cont', 'ear_mean_roll', 'ear_std_roll',
                 'pitch', 'yaw', 'roll', 'eye_closed', 'mouth_open']


def _d(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def _ear(p):
    return (_d(p[1], p[5]) + _d(p[2], p[4])) / (2.0 * _d(p[0], p[3]) + 1e-6)


def _mar(p):
    return _d(p[2], p[3]) / (_d(p[0], p[1]) + 1e-6)


def _head_pose(lm, w, h):
    import cv2
    pts2d = np.array([(lm[i].x * w, lm[i].y * h) for i in FACE_IDX], dtype=np.float64)
    K = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=np.float64)
    dist = np.zeros((4, 1))
    ok = False
    try:
        ok, rvec, tvec = cv2.solvePnP(FACE_3D, pts2d, K, dist, flags=cv2.SOLVEPNP_SQPNP)
    except cv2.error:
        pass
    if not ok:
        ok, rvec, tvec = cv2.solvePnP(FACE_3D[:6], pts2d[:6], K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return 0.0, 0.0, 0.0
    rmat, _ = cv2.Rodrigues(rvec)
    ang, *_ = cv2.RQDecomp3x3(rmat)
    pitch, yaw, roll = float(ang[0]), float(ang[1]), float(ang[2])
    # Same geometric sign guard as detect.py. It exists because the 3D model's y axis
    # points up while image y points down; a symptom of that is a flipped pitch. If your
    # parity check shows frontal pose near (0,0,0) without this guard, remove it.
    geo = lm[1].y - (lm[10].y + lm[152].y) / 2.0
    if geo > 0.01 and pitch < 0:
        pitch = -pitch
    elif geo < -0.01 and pitch > 0:
        pitch = -pitch
    return pitch, yaw, roll


class FeatureExtractor:
    def __init__(self):
        self.closed_buf = collections.deque(maxlen=ROLL_WIN)
        self.ear_buf = collections.deque(maxlen=ROLL_WIN)
        self.last_ear = None

    @property
    def warm(self) -> bool:
        return len(self.ear_buf) >= ROLL_WIN

    def reset(self):
        self.closed_buf.clear()
        self.ear_buf.clear()
        self.last_ear = None

    def update(self, lm, w, h):
        """lm: MediaPipe landmark list or None. Returns 10 floats, or None if no face."""
        if lm is None:
            self.last_ear = None
            return None
        le = [(lm[i].x * w, lm[i].y * h) for i in LEFT_EYE]
        re = [(lm[i].x * w, lm[i].y * h) for i in RIGHT_EYE]
        ear = (_ear(le) + _ear(re)) / 2.0
        mar = _mar([(lm[i].x * w, lm[i].y * h) for i in MOUTH])
        self.last_ear = ear

        self.closed_buf.append(1.0 if ear < PERCLOS_EAR_TH else 0.0)
        self.ear_buf.append(ear)
        perclos = sum(self.closed_buf) / len(self.closed_buf)
        arr = np.asarray(self.ear_buf, dtype=np.float32)
        pitch, yaw, roll = _head_pose(lm, w, h)
        clip = np.clip
        return [float(clip(ear, 0, 1)), float(clip(mar, 0, 2)), float(clip(perclos, 0, 1)),
                float(clip(arr.mean(), 0, 1)), float(clip(arr.std(), 0, 0.5)),
                float(clip(pitch, -90, 90)), float(clip(yaw, -90, 90)), float(clip(roll, -90, 90)),
                1.0 if ear < EAR_TH else 0.0, 1.0 if mar > MAR_TH else 0.0]
