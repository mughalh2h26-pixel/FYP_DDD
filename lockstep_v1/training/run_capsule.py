"""Default Code Ocean entry point for the driver-fatigue capsule."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def locate_data() -> Path | None:
    candidates = [
        Path("/data/all_features_fixed.csv"),
        ROOT.parent / "data" / "all_features_fixed.csv",
        ROOT / "data" / "all_features_fixed.csv",
    ]
    return next((path for path in candidates if path.exists()), None)


def source_check() -> dict:
    required = [
        "train.py",
        "validate_lopo.py",
        "detect.py",
        "models/lstm_model.py",
        "utils/feature_extractor.py",
        "utils/landmarks.py",
        "data/dataset.py",
        "configs/config.yaml",
        "checkpoints/best_lopo_model.pth",
        "checkpoints/scaler_lopo.pkl",
    ]
    missing = [item for item in required if not (ROOT / item).exists()]
    return {
        "status": "passed" if not missing else "failed",
        "required_file_count": len(required),
        "missing_files": missing,
        "feature_data_available": locate_data() is not None,
        "feature_data_path": str(locate_data()) if locate_data() else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-lopo", action="store_true", help="Run the full LOPO validation after data upload.")
    args = parser.parse_args()

    report = source_check()
    # Code Ocean exposes a dedicated writable results directory.  Keep a local
    # fallback so the same entry point remains usable outside the platform.
    results_dir = Path("/results") if Path("/results").exists() else ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    report_path = results_dir / "capsule_check.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

    if report["status"] != "passed":
        raise SystemExit("Capsule source check failed.")

    if not args.full_lopo:
        print("Source check passed. Upload data/all_features_fixed.csv before full LOPO validation.")
        return

    csv_path = locate_data()
    if csv_path is None:
        raise SystemExit("Missing all_features_fixed.csv. Upload it through the Code Ocean data manager.")

    command = [
        sys.executable,
        str(ROOT / "validate_lopo.py"),
        "--csv",
        str(csv_path),
        "--outdir",
        str(results_dir / "lopo"),
        "--window",
        "30",
        "--step",
        "30",
        "--epochs",
        "20",
        "--patience",
        "5",
    ]
    subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
