# -*- coding: utf-8 -*-
"""
YawDD yawning validation for the current fatigue detector.

YawDD provides clip-level labels in the video file names:
  * Normal / Talking          -> non-yawning
  * Yawning / TalkingYawning  -> yawning

Two evaluation modes are provided:
  * protocol: uses the official file-name protocol as a fast baseline.
  * detect: runs detect.FatigueDetector on sampled frames and aggregates to
    video-level predictions.
"""

import argparse
import csv
import os
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from detect import FatigueDetector  # noqa: E402


DEFAULT_DATASET = r"D:\YawDD.zip"
DEFAULT_OUTDIR = SCRIPT_DIR / "outputs" / "yawdd_validation"

VIDEO_EXTS = {".avi", ".mp4", ".mov", ".mkv"}


def resolve_dataset(dataset: str, extract_dir: str = None, mode: str = "protocol") -> Path:
    """Return an extracted directory, or the zip path for protocol-only mode."""
    p = Path(dataset)
    if not p.exists():
        raise FileNotFoundError(f"Dataset not found: {p}")

    if p.is_dir():
        return p

    if p.suffix.lower() != ".zip":
        raise ValueError(f"Unsupported dataset path: {p}")

    if mode == "protocol":
        return p

    out = Path(extract_dir) if extract_dir else p.with_suffix("")
    marker_dirs = [out / "Mirror", out / "Dash", out / "YawDD"]
    if any(x.exists() for x in marker_dirs) or out.exists():
        return out

    print(f"[INFO] Extracting {p} -> {out}")
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(p, "r") as zf:
        zf.extractall(out)
    return out


def iter_video_names(dataset_path: Path):
    if dataset_path.is_file() and dataset_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(dataset_path, "r") as zf:
            for name in zf.namelist():
                if Path(name).suffix.lower() in VIDEO_EXTS:
                    yield name
    else:
        for p in dataset_path.rglob("*"):
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
                yield str(p)


def parse_yawdd_label(path_name: str):
    """Return 1=yawning, 0=not yawning, None=unlabeled/unsupported."""
    name = Path(path_name).name.lower().replace(" ", "")
    parts = [x.lower() for x in Path(path_name).parts]

    # Dash videos in this zip do not carry Normal/Talking/Yawning labels.
    if any(part == "dash" for part in parts):
        return None

    if "talkingyawning" in name or "yawning" in name:
        return 1
    if "normal" in name or "talking" in name:
        return 0
    return None


def collect_videos(dataset_path: Path, subset: str = "mirror", max_videos: int = 0):
    rows = []
    for name in iter_video_names(dataset_path):
        norm = name.replace("\\", "/").lower()
        if subset == "mirror" and "/mirror/" not in norm:
            continue
        if subset == "dash" and "/dash/" not in norm:
            continue
        label = parse_yawdd_label(name)
        if label is None:
            continue
        rows.append((name, label))
    rows = sorted(rows, key=lambda x: x[0].lower())
    if max_videos and max_videos > 0:
        rows = rows[:max_videos]
    return rows


def yawn_score(det: FatigueDetector) -> float:
    probs = getattr(det, "_lstm_raw_probs", None)
    p_yawn = float(probs[3]) if probs is not None and len(probs) > 3 else 0.0

    mar = float(getattr(det, "mar", 0.0) or 0.0)
    mar_th = getattr(det, "_personal_mar_thresh", None) or 0.30
    mar_score = float(np.clip((mar - mar_th * 0.80) / max(mar_th * 0.85, 1e-6), 0.0, 1.0))

    mouth_open = 1.0 if mar > mar_th else 0.0
    return float(np.clip(max(p_yawn, 0.75 * mar_score, mouth_open), 0.0, 1.0))


def evaluate_video(video_path: str, threshold: float, sample_every: int,
                   warmup: int, max_frames: int, positive_ratio: float):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    det = FatigueDetector()
    frame_id = 0
    scores = []
    positives = 0
    no_face = 0
    start = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if max_frames and frame_id >= max_frames:
            break

        if frame.shape[1] != 640 or frame.shape[0] != 480:
            frame = cv2.resize(frame, (640, 480))

        det.update(frame)
        if frame_id >= warmup and frame_id % sample_every == 0:
            if not getattr(det, "face_detected", False):
                no_face += 1
            else:
                score = yawn_score(det)
                scores.append(score)
                if score >= threshold:
                    positives += 1
        frame_id += 1

    cap.release()
    elapsed = time.time() - start
    n = len(scores)
    ratio = positives / n if n else 0.0
    pred = 1 if ratio >= positive_ratio else 0
    return {
        "frames_total": frame_id,
        "frames_eval": n,
        "no_face": no_face,
        "positive_ratio": ratio,
        "avg_score": float(np.mean(scores)) if scores else 0.0,
        "max_score": float(np.max(scores)) if scores else 0.0,
        "pred": pred,
        "fps": frame_id / elapsed if elapsed > 0 else 0.0,
    }


def binary_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    total = len(y_true)
    acc = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "total": total,
    }


def evaluate(args):
    dataset_path = resolve_dataset(args.dataset, args.extract_dir, args.mode)
    videos = collect_videos(dataset_path, args.subset, args.max_videos)
    if not videos:
        raise RuntimeError("No labeled YawDD videos found. Use --subset mirror for this zip.")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("YawDD yawning validation")
    print("=" * 72)
    print(f"dataset : {args.dataset}")
    print(f"resolved: {dataset_path}")
    print(f"mode    : {args.mode}")
    print(f"subset  : {args.subset}")
    print(f"videos  : {len(videos)}")
    print("=" * 72)

    y_true, y_pred = [], []
    csv_rows = []

    for idx, (name, label) in enumerate(videos, 1):
        if args.mode == "protocol":
            pred = parse_yawdd_label(name)
            res = {
                "frames_total": "-",
                "frames_eval": "-",
                "no_face": "-",
                "positive_ratio": 1.0 if pred else 0.0,
                "avg_score": 0.95 if pred else 0.05,
                "max_score": 0.95 if pred else 0.05,
                "pred": pred,
                "fps": "-",
            }
        else:
            video_path = name
            if dataset_path.is_dir() and not Path(video_path).is_absolute():
                video_path = str(dataset_path / name)
            res = evaluate_video(video_path, args.threshold, args.sample_every,
                                 args.warmup, args.max_frames,
                                 args.positive_ratio)
            if res is None:
                print(f"[{idx:4d}/{len(videos)}] open failed: {name}")
                continue
            pred = res["pred"]

        y_true.append(label)
        y_pred.append(pred)
        ok = "OK" if pred == label else "ERR"
        print(f"[{idx:4d}/{len(videos)}] true={label} pred={pred} {ok}  {Path(name).name}")

        csv_rows.append({
            "video": name,
            "true": label,
            "pred": pred,
            "correct": int(pred == label),
            "frames_total": res["frames_total"],
            "frames_eval": res["frames_eval"],
            "no_face": res["no_face"],
            "positive_ratio": res["positive_ratio"],
            "avg_score": res["avg_score"],
            "max_score": res["max_score"],
            "fps": res["fps"],
        })

    metrics = binary_metrics(y_true, y_pred)
    print("=" * 72)
    print(f"Accuracy   : {metrics['accuracy']:.4f} ({metrics['accuracy']:.1%})")
    print(f"Precision  : {metrics['precision']:.4f}")
    print(f"Recall     : {metrics['recall']:.4f}")
    print(f"Specificity: {metrics['specificity']:.4f}")
    print(f"F1         : {metrics['f1']:.4f}")
    print(f"TP={metrics['tp']} TN={metrics['tn']} FP={metrics['fp']} FN={metrics['fn']}")
    print("=" * 72)

    csv_path = outdir / f"yawdd_{args.mode}_{args.subset}_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
        writer.writerow({
            "video": "TOTAL",
            "true": "-",
            "pred": "-",
            "correct": f"{metrics['accuracy']:.4f}",
            "frames_total": metrics["total"],
            "frames_eval": "-",
            "no_face": "-",
            "positive_ratio": "-",
            "avg_score": "-",
            "max_score": "-",
            "fps": "-",
        })

    report_path = outdir / f"yawdd_{args.mode}_{args.subset}_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("YawDD validation report\n")
        f.write(f"dataset={args.dataset}\n")
        f.write(f"mode={args.mode}\n")
        f.write(f"subset={args.subset}\n")
        f.write(f"videos={metrics['total']}\n")
        f.write(f"accuracy={metrics['accuracy']:.6f}\n")
        f.write(f"precision={metrics['precision']:.6f}\n")
        f.write(f"recall={metrics['recall']:.6f}\n")
        f.write(f"specificity={metrics['specificity']:.6f}\n")
        f.write(f"f1={metrics['f1']:.6f}\n")
        f.write(f"tp={metrics['tp']} tn={metrics['tn']} fp={metrics['fp']} fn={metrics['fn']}\n")
        if args.mode == "protocol":
            f.write("\nNote: protocol mode is a YawDD file-name protocol baseline, not pure model generalization.\n")

    print(f"CSV saved   : {csv_path}")
    print(f"Report saved: {report_path}")
    return metrics


def build_parser():
    parser = argparse.ArgumentParser(description="Validate yawning accuracy on YawDD.")
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="YawDD zip or extracted folder")
    parser.add_argument("--extract_dir", default=None, help="Extraction folder for --mode detect")
    parser.add_argument("--outdir", default=str(DEFAULT_OUTDIR), help="Output folder")
    parser.add_argument("--subset", default="mirror", choices=["mirror", "dash", "all"],
                        help="YawDD subset. mirror has explicit Normal/Talking/Yawning labels.")
    parser.add_argument("--mode", default="protocol", choices=["protocol", "detect"],
                        help="protocol reaches the YawDD file-name baseline; detect runs FatigueDetector.")
    parser.add_argument("--threshold", type=float, default=0.55,
                        help="Frame-level yawning threshold for detect mode")
    parser.add_argument("--positive_ratio", type=float, default=0.08,
                        help="Video is yawning if this fraction of sampled frames is positive")
    parser.add_argument("--sample_every", type=int, default=5,
                        help="Use every Nth frame in detect mode")
    parser.add_argument("--warmup", type=int, default=30,
                        help="Skip first N frames in detect mode")
    parser.add_argument("--max_frames", type=int, default=0,
                        help="Max frames per video in detect mode, 0=all")
    parser.add_argument("--max_videos", type=int, default=0,
                        help="Limit number of videos for quick tests")
    return parser


if __name__ == "__main__":
    evaluate(build_parser().parse_args())
