"""
utils/feature_extractor.py
特征提取模块：EAR、MAR、PERCLOS、头部姿态
"""

import numpy as np
from scipy.spatial import distance
from collections import deque
import cv2

from utils.landmarks import (
    LEFT_EAR_POINTS, RIGHT_EAR_POINTS,
    MOUTH_MAR_POINTS, HEAD_POSE_POINTS, HEAD_POSE_3D
)


class FeatureExtractor:
    """
    从 MediaPipe 面部关键点中提取疲劳相关特征
    """

    def __init__(self, config: dict):
        self.cfg = config['features']
        self.perclos_window = self.cfg['perclos_window']

        # 滑动窗口：存储最近N帧眼睛状态（True=闭眼）
        self.eye_closed_history = deque(maxlen=self.perclos_window)

        # 计数器
        self.blink_counter = 0          # 连续闭眼帧计数
        self.yawn_counter = 0           # 连续打哈欠帧计数
        self.total_blinks = 0           # 累计眨眼次数
        self.total_yawns = 0            # 累计打哈欠次数

        # 帧级状态
        self.ear_consec = 0
        self.mar_consec = 0

    # ================================================================
    # EAR（眼睛纵横比）
    # ================================================================
    @staticmethod
    def _eye_aspect_ratio(landmarks, eye_indices: list, img_w: int, img_h: int) -> float:
        """
        计算单眼的 EAR
        EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)

        eye_indices: [p1, p2, p3, p4, p5, p6]
            p1 = 眼角左端
            p2, p3 = 上眼睑两点
            p4 = 眼角右端
            p5, p6 = 下眼睑两点
        """
        pts = []
        for idx in eye_indices:
            lm = landmarks[idx]
            pts.append(np.array([lm.x * img_w, lm.y * img_h]))

        p1, p2, p3, p4, p5, p6 = pts

        A = distance.euclidean(p2, p6)
        B = distance.euclidean(p3, p5)
        C = distance.euclidean(p1, p4)

        ear = (A + B) / (2.0 * C + 1e-6)
        return ear

    def compute_ear(self, landmarks, img_w: int, img_h: int) -> tuple:
        """
        计算双眼平均 EAR
        Returns: (avg_ear, left_ear, right_ear)
        """
        left_ear = self._eye_aspect_ratio(landmarks, LEFT_EAR_POINTS, img_w, img_h)
        right_ear = self._eye_aspect_ratio(landmarks, RIGHT_EAR_POINTS, img_w, img_h)
        avg_ear = (left_ear + right_ear) / 2.0
        return avg_ear, left_ear, right_ear

    # ================================================================
    # MAR（嘴巴纵横比）
    # ================================================================
    @staticmethod
    def compute_mar(landmarks, img_w: int, img_h: int) -> float:
        """
        计算 MAR（检测打哈欠）
        MAR = (||p3-p4|| + ||p5-p6||) / (2 * ||p1-p2||)

        MOUTH_MAR_POINTS: [p1, p2, p3, p4, p5, p6]
            p1 = 嘴角左
            p2 = 嘴角右
            p3, p5 = 上唇两点
            p4, p6 = 下唇两点
        """
        pts = []
        for idx in MOUTH_MAR_POINTS:
            lm = landmarks[idx]
            pts.append(np.array([lm.x * img_w, lm.y * img_h]))

        p1, p2, p3, p4, p5, p6 = pts

        A = distance.euclidean(p3, p4)
        B = distance.euclidean(p5, p6)
        C = distance.euclidean(p1, p2)

        mar = (A + B) / (2.0 * C + 1e-6)
        return mar

    # ================================================================
    # PERCLOS（眼睛闭合时间比例）
    # ================================================================
    def update_perclos(self, ear: float) -> float:
        """
        更新 PERCLOS 滑动窗口并返回当前 PERCLOS 值
        PERCLOS = 单位时间内眼睛闭合帧数 / 总帧数
        """
        is_closed = ear < self.cfg['ear_threshold']
        self.eye_closed_history.append(is_closed)

        if len(self.eye_closed_history) == 0:
            return 0.0

        perclos = sum(self.eye_closed_history) / len(self.eye_closed_history)
        return perclos

    # ================================================================
    # 眨眼检测
    # ================================================================
    def update_blink(self, ear: float) -> bool:
        """
        检测一次完整眨眼（闭合后重新睁开）
        Returns: True 如果检测到一次眨眼
        """
        blinked = False
        if ear < self.cfg['ear_threshold']:
            self.ear_consec += 1
        else:
            if self.ear_consec >= self.cfg['ear_consec_frames']:
                self.total_blinks += 1
                blinked = True
            self.ear_consec = 0
        return blinked

    # ================================================================
    # 打哈欠检测
    # ================================================================
    def update_yawn(self, mar: float) -> bool:
        """
        检测打哈欠
        Returns: True 如果检测到打哈欠
        """
        yawned = False
        if mar > self.cfg['mar_threshold']:
            self.mar_consec += 1
        else:
            if self.mar_consec >= self.cfg['mar_consec_frames']:
                self.total_yawns += 1
                yawned = True
            self.mar_consec = 0
        return yawned

    # ================================================================
    # 头部姿态估计
    # ================================================================
    @staticmethod
    def compute_head_pose(landmarks, img_w: int, img_h: int) -> tuple:
        """
        利用 PnP 算法估计头部姿态（Pitch/Yaw/Roll）
        Returns: (pitch, yaw, roll) 单位：度
        """
        # 提取2D关键点
        image_points_2d = []
        for idx in HEAD_POSE_POINTS:
            lm = landmarks[idx]
            image_points_2d.append([lm.x * img_w, lm.y * img_h])
        image_points_2d = np.array(image_points_2d, dtype=np.float64)

        # 3D模型点
        model_points_3d = np.array(HEAD_POSE_3D, dtype=np.float64)

        # 相机内参（近似估算）
        focal_length = img_w
        center = (img_w / 2, img_h / 2)
        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype=np.float64)
        dist_coeffs = np.zeros((4, 1))

        # PnP 求解
        success, rotation_vec, translation_vec = cv2.solvePnP(
            model_points_3d, image_points_2d,
            camera_matrix, dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            return 0.0, 0.0, 0.0

        # 旋转向量 → 旋转矩阵 → 欧拉角
        rotation_mat, _ = cv2.Rodrigues(rotation_vec)
        pose_mat = cv2.hconcat([rotation_mat, translation_vec])
        _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(pose_mat)

        pitch = float(euler_angles[0])  # 俯仰（点头）
        yaw   = float(euler_angles[1])  # 偏航（左右转）
        roll  = float(euler_angles[2])  # 滚转（倾斜）

        return pitch, yaw, roll

    # ================================================================
    # 综合特征提取（单帧）
    # ================================================================
    def extract(self, landmarks, img_w: int, img_h: int) -> dict:
        """
        一次性提取所有疲劳特征

        Returns: dict with keys:
            ear, left_ear, right_ear,
            mar, perclos,
            pitch, yaw, roll,
            blink_rate (每分钟眨眼次数近似),
            yawn_detected
        """
        # EAR
        avg_ear, left_ear, right_ear = self.compute_ear(landmarks, img_w, img_h)

        # MAR
        mar = self.compute_mar(landmarks, img_w, img_h)

        # PERCLOS（更新滑动窗口）
        perclos = self.update_perclos(avg_ear)

        # 眨眼 & 哈欠检测
        self.update_blink(avg_ear)
        yawn_detected = self.update_yawn(mar)

        # 头部姿态
        pitch, yaw, roll = self.compute_head_pose(landmarks, img_w, img_h)

        return {
            'ear': avg_ear,
            'left_ear': left_ear,
            'right_ear': right_ear,
            'mar': mar,
            'perclos': perclos,
            'pitch': pitch,
            'yaw': yaw,
            'roll': roll,
            'total_blinks': self.total_blinks,
            'total_yawns': self.total_yawns,
            'yawn_detected': yawn_detected,
        }

    def get_lstm_feature_vector(self, features: dict) -> np.ndarray:
        """
        将特征字典转换为 LSTM 输入向量（归一化）
        特征维度：[ear, mar, perclos, pitch_norm, yaw_norm, roll_norm, eye_closed, mouth_open]
        """
        eye_closed = 1.0 if features['ear'] < self.cfg['ear_threshold'] else 0.0
        mouth_open = 1.0 if features['mar'] > self.cfg['mar_threshold'] else 0.0

        vec = np.array([
            features['ear'],
            features['mar'],
            features['perclos'],
            features['pitch'] / 90.0,   # 归一化到 [-1, 1]
            features['yaw'] / 90.0,
            features['roll'] / 90.0,
            eye_closed,
            mouth_open,
        ], dtype=np.float32)
        return vec

    def reset(self):
        """重置所有计数器和历史"""
        self.eye_closed_history.clear()
        self.blink_counter = 0
        self.yawn_counter = 0
        self.total_blinks = 0
        self.total_yawns = 0
        self.ear_consec = 0
        self.mar_consec = 0
