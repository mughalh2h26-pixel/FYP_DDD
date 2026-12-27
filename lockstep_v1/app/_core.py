# lockstep/app/_core.py
"""
Path shim + model wiring for the LockStep Guard single project.

This is the ONE place that knows where things live inside the consolidated
`lockstep/` folder, so nothing depends on the current working directory:

    lockstep/
      core/     <- tested pipeline modules (ble_packet, sanity_gate, pipeline, ...)
      app/      <- this v1 AI/additive layer
      models/   <- pretrained face-state LSTM (fatigue_lstm.onnx + scaler.json)
      training/ <- scripts + LOPO weights + feature CSVs used to train the LSTM

Importing this module adds ../core to sys.path so `from pipeline import ...`
works for every module in app/.
"""
from __future__ import annotations

import pathlib
import sys

PROJECT_DIR = pathlib.Path(__file__).resolve().parent.parent
CORE_DIR = PROJECT_DIR / "core"
MODELS_DIR = PROJECT_DIR / "models"

if CORE_DIR.is_dir() and str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

CORE_AVAILABLE = CORE_DIR.is_dir()

# Pretrained face-state Attention-LSTM, extracted from the Code Ocean capsule
# (CC0) into models/ so the project is self-contained.
MODEL_ONNX = MODELS_DIR / "fatigue_lstm.onnx"
MODEL_SCALER = MODELS_DIR / "scaler.json"
MODEL_CONFIG = MODELS_DIR / "model_config.yaml"

# BehaviourModel (the NEW fused model) -- drop a trained .onnx here when ready.
BEHAVIOUR_ONNX = MODELS_DIR / "behaviour_model.onnx"


def build_classifier():
    """FatigueClassifier wired to the project's models/ folder (CWD-independent)."""
    from classifier import FatigueClassifier      # noqa: E402  (from ../core)
    return FatigueClassifier(cfg_path=str(MODEL_CONFIG),
                             onnx_path=str(MODEL_ONNX),
                             scaler_path=str(MODEL_SCALER))


def build_extractor():
    """Per-frame 10-feature extractor (from ../core)."""
    from features import FeatureExtractor          # noqa: E402
    return FeatureExtractor()


def models_present() -> bool:
    return MODEL_ONNX.is_file() and MODEL_SCALER.is_file() and MODEL_CONFIG.is_file()
