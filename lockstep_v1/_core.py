# lockstep_v1/_core.py
"""
Path shim so the v1 scaffold can import the EXISTING tested core that lives in
../claude's_plan/ (flat modules, no package). Import this first, then import the
core modules normally.

Nothing here modifies the core; it only puts the folder on sys.path and
re-exports the names the v1 modules need.
"""
import pathlib
import sys

CORE_DIR = pathlib.Path(__file__).resolve().parent.parent / "claude's_plan"
if CORE_DIR.is_dir() and str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

# re-exports (import side effect adds CORE_DIR to sys.path)
from steering_activity import SteeringActivity, SteeringState  # noqa: E402,F401
from vision_monitor import VisionEvidence  # noqa: E402,F401
from sanity_gate import SanityGate, GateConfig  # noqa: E402,F401

CORE_AVAILABLE = CORE_DIR.is_dir()
