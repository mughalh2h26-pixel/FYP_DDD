# lockstep/classifier.py
"""ONNX wrapper for the face-state LSTM. Torch-free."""
import json
import numpy as np
import onnxruntime as ort
import yaml

CLASS_LABELS = ['alert', 'mild', 'severe', 'yawning']

# Physical clipping applied by detect.py BEFORE scaling, and +-5 sigma AFTER scaling.
# Missing this makes outliers (bad head pose, landmark jumps) look like extreme fatigue.
RAW_MIN = np.array([0, 0, 0, 0, 0, -90, -90, -90, 0, 0], dtype=np.float32)
RAW_MAX = np.array([1, 2, 1, 1, 0.5, 90, 90, 90, 1, 1], dtype=np.float32)


class FatigueClassifier:
    def __init__(self, cfg_path='configs/config.yaml',
                 onnx_path='checkpoints/fatigue_lstm.onnx',
                 scaler_path='checkpoints/scaler.json'):
        with open(cfg_path) as f:
            self.cfg = yaml.safe_load(f)
        self.window = int(self.cfg['sequence']['window_size'])
        sc = json.load(open(scaler_path))
        self.mean = np.asarray(sc['mean'], dtype=np.float32)
        self.scale = np.asarray(sc['scale'], dtype=np.float32)
        if self.mean.shape != (10,) or (self.scale == 0).any():
            raise ValueError('scaler.json must hold 10 means and 10 non-zero scales')
        self.sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape                                    # e.g. ['batch', 30, 10] or [1, 30, 10]
        if isinstance(shape[1], int) and shape[1] != self.window:
            raise ValueError(f'ONNX expects window {shape[1]}, config says {self.window}')

    def predict(self, window_features) -> dict:
        x = np.asarray(window_features, dtype=np.float32)
        if x.shape != (self.window, 10):
            raise ValueError(f'expected ({self.window}, 10), got {x.shape}')
        if not np.isfinite(x).all():
            raise ValueError('non-finite feature in window')
        x = np.clip(x, RAW_MIN, RAW_MAX)
        x = np.clip((x - self.mean) / self.scale, -5.0, 5.0)
        out = self.sess.run(None, {self.input_name: x[None]})[0]
        logits = np.asarray(out, dtype=np.float64).reshape(-1)[:len(CLASS_LABELS)]
        p = np.exp(logits - logits.max())
        p /= p.sum()
        cid = int(p.argmax())
        return {'class_id': cid, 'label': CLASS_LABELS[cid],
                'confidence': float(p[cid]), 'probs': p.tolist()}
