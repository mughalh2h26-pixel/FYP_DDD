# -*- coding: utf-8 -*-
"""
LOPO validation for the 32-subject driver-fatigue feature dataset.

This script is intentionally conservative:
- Leave-one-person-out splitting is used; the test subject is never used for
  scaling, validation, early stopping, or training.
- The deployment feature set is kept identical to detect.py/LSTM inference.
- perclos_personal is excluded because it is close to the label rule and can
  create unrealistically high scores.
- The default window step is non-overlapping (step=window) to avoid inflated
  metrics from near-duplicate adjacent windows.

Outputs:
- lopo_per_person_metrics.csv
- lopo_overall_metrics.csv
- lopo_predictions.csv
- confusion_matrix.png
- per_subject_metrics.png
- per_class_recall.png
- data_audit.txt
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CSV = SCRIPT_DIR / "data" / "all_features_fixed.csv"
DEFAULT_OUTDIR = Path(r"C:\Users\slx\Desktop\xm1\experiments_20260603\lopo")

FEATURE_COLS = [
    "ear", "mar", "perclos_cont", "ear_mean_roll", "ear_std_roll",
    "pitch", "yaw", "roll", "eye_closed", "mouth_open",
]
TARGET = "label"
ID_COLS = ["person_id", "frame_id"]
CLASS_NAMES = ["清醒", "轻度疲劳", "重度疲劳", "打哈欠"]
NUM_CLASSES = 4
DANGER_CLASS = 2


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma: float = 2.0, label_smoothing: float = 0.0):
        super().__init__()
        self.weight = weight
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets):
        ce = F.cross_entropy(
            logits,
            targets,
            weight=self.weight,
            label_smoothing=self.label_smoothing,
            reduction="none",
        )
        pt = torch.exp(-F.cross_entropy(logits, targets, reduction="none"))
        return ((1.0 - pt) ** self.gamma * ce).mean()


class RefBiLSTM(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        m = cfg["model"]
        self.lstm = nn.LSTM(
            m["input_size"],
            m["hidden_size"],
            m["num_layers"],
            batch_first=True,
            dropout=m["dropout"] if m["num_layers"] > 1 else 0.0,
            bidirectional=m.get("bidirectional", True),
        )
        out_size = m["hidden_size"] * (2 if m.get("bidirectional", True) else 1)
        self.head = nn.Sequential(
            nn.LayerNorm(out_size),
            nn.Dropout(m["dropout"]),
            nn.Linear(out_size, m["num_classes"]),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


def build_model(cfg: dict, use_repo_model: bool) -> nn.Module:
    if use_repo_model:
        from models.lstm_model import FatigueLSTM
        return FatigueLSTM(cfg)
    return RefBiLSTM(cfg)


def load_dataset(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required = FEATURE_COLS + [TARGET] + ID_COLS
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"CSV 缺少必要列: {missing}")
    df = df.sort_values(["person_id", "frame_id"]).reset_index(drop=True)
    df[TARGET] = df[TARGET].astype(int).clip(0, NUM_CLASSES - 1)
    return df


def write_data_audit(df: pd.DataFrame, csv_path: Path, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    label_dist = df[TARGET].value_counts().sort_index().to_dict()
    per_person = df.groupby("person_id").size().sort_index()
    per_person_label = (
        df.pivot_table(index="person_id", columns=TARGET, values="frame_id", aggfunc="count", fill_value=0)
        .rename(columns={i: CLASS_NAMES[i] for i in range(NUM_CLASSES)})
    )
    suspicious_notes = []
    lower_path = str(csv_path).lower()
    if "simulated" in lower_path or "90plus" in lower_path:
        suspicious_notes.append("输入路径包含 simulated/90plus，不能作为真实泛化准确率使用。")
    if "perclos_personal" in df.columns:
        suspicious_notes.append("发现 perclos_personal 列；本脚本不会使用该列，避免规则标签泄漏。")
    if df.duplicated().any():
        suspicious_notes.append(f"发现重复行 {int(df.duplicated().sum())} 条。")

    with open(outdir / "data_audit.txt", "w", encoding="utf-8") as f:
        f.write("LOPO 数据审计\n")
        f.write("=" * 60 + "\n")
        f.write(f"csv={csv_path}\n")
        f.write(f"rows={len(df)} persons={df['person_id'].nunique()} features={len(FEATURE_COLS)}\n")
        f.write(f"features={FEATURE_COLS}\n")
        f.write(f"label_dist={json.dumps(label_dist, ensure_ascii=False)}\n")
        f.write("\n每人帧数:\n")
        f.write(per_person.to_string())
        f.write("\n\n每人标签分布:\n")
        f.write(per_person_label.to_string())
        f.write("\n\n可信度提示:\n")
        if suspicious_notes:
            for note in suspicious_notes:
                f.write(f"- {note}\n")
        else:
            f.write("- 未从路径/列名发现明显模拟数据标记；仍需结合原始采集记录说明数据来源。\n")


def prepare_person_arrays(df: pd.DataFrame) -> dict:
    data = {}
    for person, part in df.groupby("person_id", sort=True):
        data[str(person)] = {
            "features": part[FEATURE_COLS].to_numpy(np.float32, copy=True),
            "labels": part[TARGET].to_numpy(np.int64, copy=True),
            "frames": part["frame_id"].to_numpy(np.int64, copy=True),
        }
    return data


def window_one_person(features, labels, frames, win: int, step: int):
    if len(features) < win:
        return None, None, None
    xs, ys, fs = [], [], []
    for start in range(0, len(features) - win + 1, step):
        end = start + win
        xs.append(features[start:end])
        ys.append(labels[end - 1])
        fs.append(frames[end - 1])
    return (
        np.asarray(xs, dtype=np.float32),
        np.asarray(ys, dtype=np.int64),
        np.asarray(fs, dtype=np.int64),
    )


def make_windows(person_data: dict, persons: list[str], win: int, step: int, scaler: StandardScaler):
    xs, ys, ids = [], [], []
    for person in persons:
        item = person_data[person]
        features = scaler.transform(item["features"]).astype(np.float32)
        x_part, y_part, f_part = window_one_person(features, item["labels"], item["frames"], win, step)
        if x_part is None:
            continue
        xs.append(x_part)
        ys.append(y_part)
        ids.extend((person, int(frame)) for frame in f_part)
    if not xs:
        return None, None, None
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0), ids


def sqrt_class_weights(y: np.ndarray) -> torch.Tensor:
    counts = np.bincount(y, minlength=NUM_CLASSES).astype(np.float32)
    counts = np.where(counts == 0, 1.0, counts)
    weights = np.sqrt(counts.sum() / (NUM_CLASSES * counts))
    return torch.tensor(weights, dtype=torch.float32)


def weighted_loader(X: np.ndarray, y: np.ndarray, batch_size: int, device: torch.device, num_workers: int):
    counts = np.bincount(y, minlength=NUM_CLASSES).astype(np.float32)
    counts = np.where(counts == 0, 1.0, counts)
    sample_weights = torch.tensor([1.0 / counts[label] for label in y], dtype=torch.float32)
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)
    dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )


def predict_logits(model: nn.Module, X: np.ndarray, device: torch.device, batch_size: int) -> np.ndarray:
    outputs = []
    model.eval()
    with torch.inference_mode():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i:i + batch_size]).to(device, non_blocking=True)
            outputs.append(model(xb).detach().cpu())
    return torch.cat(outputs, dim=0).numpy()


def train_fold(
    test_person: str,
    person_data: dict,
    persons: list[str],
    cfg: dict,
    device: torch.device,
    use_repo_model: bool,
    epochs: int,
    patience: int,
):
    others = [p for p in persons if p != test_person]
    if len(others) < 2:
        return None
    val_person = others[-1]
    train_persons = others[:-1]

    train_features = np.concatenate([person_data[p]["features"] for p in train_persons], axis=0)
    scaler = StandardScaler().fit(train_features)

    win = cfg["sequence"]["window_size"]
    step = cfg["sequence"]["step_size"]
    batch_size = cfg["training"]["batch_size"]
    num_workers = cfg["training"]["num_workers"]

    Xtr, ytr, _ = make_windows(person_data, train_persons, win, step, scaler)
    Xva, yva, _ = make_windows(person_data, [val_person], win, step, scaler)
    Xte, yte, test_ids = make_windows(person_data, [test_person], win, step, scaler)
    if Xtr is None or Xva is None or Xte is None:
        return None

    model = build_model(cfg, use_repo_model).to(device)
    criterion = FocalLoss(weight=sqrt_class_weights(ytr).to(device), gamma=2.5, label_smoothing=0.02)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=3, factor=0.5)
    loader = weighted_loader(Xtr, ytr, batch_size, device, num_workers)

    best_acc = -1.0
    best_state = None
    wait = 0
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        val_pred = predict_logits(model, Xva, device, batch_size).argmax(axis=1)
        val_acc = accuracy_score(yva, val_pred)
        scheduler.step(val_acc)
        if val_acc > best_acc:
            best_acc = float(val_acc)
            wait = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    logits = predict_logits(model, Xte, device, batch_size)
    pred = logits.argmax(axis=1)
    return {
        "person": test_person,
        "val_person": val_person,
        "train_persons": train_persons,
        "y_true": yte,
        "y_pred": pred,
        "logits": logits,
        "test_ids": test_ids,
        "acc": accuracy_score(yte, pred),
        "best_val_acc": best_acc,
    }


def metrics_dict(y_true: np.ndarray, y_pred: np.ndarray, prefix: str = "") -> dict:
    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    p_w, r_w, f_w, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    return {
        f"{prefix}accuracy": accuracy_score(y_true, y_pred),
        f"{prefix}precision_macro": p_macro,
        f"{prefix}recall_macro": r_macro,
        f"{prefix}f1_macro": f_macro,
        f"{prefix}precision_weighted": p_w,
        f"{prefix}recall_weighted": r_w,
        f"{prefix}f1_weighted": f_w,
    }


def save_reports(results: list[dict], outdir: Path, cfg: dict, csv_path: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    all_true = np.concatenate([r["y_true"] for r in results])
    all_pred = np.concatenate([r["y_pred"] for r in results])
    all_logits = np.concatenate([r["logits"] for r in results])

    per_person_rows = []
    prediction_rows = []
    for res in results:
        row = {
            "person_id": res["person"],
            "val_person": res["val_person"],
            "n_windows": len(res["y_true"]),
            "best_val_acc": res["best_val_acc"],
            **metrics_dict(res["y_true"], res["y_pred"]),
        }
        counts = np.bincount(res["y_true"], minlength=NUM_CLASSES)
        for i, name in enumerate(CLASS_NAMES):
            row[f"true_{name}"] = int(counts[i])
        per_person_rows.append(row)

        for (person, frame), y, pred, logits in zip(res["test_ids"], res["y_true"], res["y_pred"], res["logits"]):
            probs = torch.softmax(torch.tensor(logits), dim=0).numpy()
            prediction_rows.append({
                "person_id": person,
                "frame_id": frame,
                "true": int(y),
                "pred": int(pred),
                "true_name": CLASS_NAMES[int(y)],
                "pred_name": CLASS_NAMES[int(pred)],
                "correct": int(y == pred),
                **{f"prob_{CLASS_NAMES[i]}": float(probs[i]) for i in range(NUM_CLASSES)},
            })

    per_person_df = pd.DataFrame(per_person_rows)
    per_person_df.to_csv(outdir / "lopo_per_person_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(prediction_rows).to_csv(outdir / "lopo_predictions.csv", index=False, encoding="utf-8-sig")

    overall = {
        "csv": str(csv_path),
        "n_persons": len(results),
        "n_windows": int(len(all_true)),
        "window_size": cfg["sequence"]["window_size"],
        "step_size": cfg["sequence"]["step_size"],
        "model": "repo FatigueLSTM" if cfg.get("use_repo_model") else "RefBiLSTM",
        **metrics_dict(all_true, all_pred),
    }
    cm = confusion_matrix(all_true, all_pred, labels=list(range(NUM_CLASSES)))
    p, r, f1, support = precision_recall_fscore_support(
        all_true, all_pred, labels=list(range(NUM_CLASSES)), zero_division=0
    )
    for i, name in enumerate(CLASS_NAMES):
        overall[f"{name}_precision"] = p[i]
        overall[f"{name}_recall"] = r[i]
        overall[f"{name}_f1"] = f1[i]
        overall[f"{name}_support"] = int(support[i])
    danger_true = cm[DANGER_CLASS].sum()
    overall["danger_miss_as_clear"] = float(cm[DANGER_CLASS, 0] / danger_true) if danger_true else 0.0
    overall["mean_subject_accuracy"] = float(per_person_df["accuracy"].mean())
    overall["std_subject_accuracy"] = float(per_person_df["accuracy"].std(ddof=0))
    overall["min_subject_accuracy"] = float(per_person_df["accuracy"].min())
    overall["max_subject_accuracy"] = float(per_person_df["accuracy"].max())

    pd.DataFrame([overall]).to_csv(outdir / "lopo_overall_metrics.csv", index=False, encoding="utf-8-sig")

    with open(outdir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write("LOPO classification report\n")
        f.write("=" * 60 + "\n")
        f.write(json.dumps(overall, ensure_ascii=False, indent=2))
        f.write("\n\n")
        f.write(classification_report(
            all_true,
            all_pred,
            labels=list(range(NUM_CLASSES)),
            target_names=CLASS_NAMES,
            digits=4,
            zero_division=0,
        ))
        if overall["accuracy"] >= 0.95:
            f.write("\n\n注意：总准确率 >= 0.95。请优先检查数据是否为模拟/规则生成，或标签是否直接由输入特征规则产生。\n")

    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax[0], xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    ax[0].set_title("混淆矩阵（数量）")
    ax[0].set_xlabel("预测")
    ax[0].set_ylabel("真实")
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    sns.heatmap(cm_norm, annot=True, fmt=".3f", cmap="Blues", ax=ax[1], xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    ax[1].set_title("混淆矩阵（按真实类别归一）")
    ax[1].set_xlabel("预测")
    ax[1].set_ylabel("真实")
    plt.tight_layout()
    plt.savefig(outdir / "confusion_matrix.png", dpi=180)
    plt.close()

    x = np.arange(len(per_person_df))
    width = 0.22
    plt.figure(figsize=(max(12, len(per_person_df) * 0.55), 5))
    plt.bar(x - width, per_person_df["accuracy"], width, label="Accuracy")
    plt.bar(x, per_person_df["precision_macro"], width, label="Precision(macro)")
    plt.bar(x + width, per_person_df["recall_macro"], width, label="Recall(macro)")
    plt.plot(x, per_person_df["f1_macro"], color="#222", marker="o", linewidth=1.5, label="F1(macro)")
    plt.xticks(x, per_person_df["person_id"], rotation=45)
    plt.ylim(0, 1)
    plt.title("32 人 LOPO 每人准确率/精确率/召回率/F1")
    plt.legend(ncol=4, fontsize=9)
    plt.tight_layout()
    plt.savefig(outdir / "per_subject_metrics.png", dpi=180)
    plt.close()

    plt.figure(figsize=(7, 4))
    bars = plt.bar(CLASS_NAMES, r, color=["#4C78A8", "#F58518", "#E45756", "#72B7B2"])
    for bar, value in zip(bars, r):
        plt.text(bar.get_x() + bar.get_width() / 2, min(value + 0.02, 0.98), f"{value:.3f}", ha="center")
    plt.ylim(0, 1)
    plt.title("各类别召回率")
    plt.tight_layout()
    plt.savefig(outdir / "per_class_recall.png", dpi=180)
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser(description="32-person LOPO validation for fatigue detection.")
    parser.add_argument("--csv", default=str(DEFAULT_CSV), help="Feature CSV path")
    parser.add_argument("--outdir", default=str(DEFAULT_OUTDIR), help="Output directory")
    parser.add_argument("--use-repo-model", action="store_true", help="Use models/lstm_model.py FatigueLSTM")
    parser.add_argument("--window", type=int, default=30, help="LSTM window size")
    parser.add_argument("--step", type=int, default=None, help="Window step. Default equals --window for non-overlap.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--hidden-size", type=int, default=96)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.45)
    parser.add_argument("--max-folds", type=int, default=0, help="Debug limit; 0 means all persons")
    parser.add_argument("--smoke", action="store_true", help="Fast code-path check; not for reporting")
    parser.add_argument("--seed", type=int, default=20260603)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    csv_path = Path(args.csv)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(csv_path)
    write_data_audit(df, csv_path, outdir)
    persons = sorted(map(str, df["person_id"].unique()))
    if args.max_folds:
        persons = persons[:args.max_folds]
    if args.smoke:
        persons = persons[:3]
        args.epochs = min(args.epochs, 2)
        args.patience = min(args.patience, 2)
        args.step = args.step or max(args.window, 30)

    step = args.step or args.window
    cfg = {
        "model": {
            "num_classes": NUM_CLASSES,
            "input_size": len(FEATURE_COLS),
            "hidden_size": args.hidden_size,
            "num_layers": args.num_layers,
            "dropout": args.dropout,
            "bidirectional": True,
        },
        "feature_cols": FEATURE_COLS,
        "class_names": CLASS_NAMES,
        "sequence": {"window_size": args.window, "step_size": step},
        "training": {
            "batch_size": args.batch_size,
            "learning_rate": 1e-4,
            "weight_decay": 1e-4,
            "num_workers": args.num_workers,
        },
        "use_repo_model": args.use_repo_model,
    }
    with open(outdir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "cfg": cfg}, f, ensure_ascii=False, indent=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    print(f"设备={device} 被试数={len(persons)} window={args.window} step={step} epochs={args.epochs}")
    print(f"输出目录={outdir}")

    person_data = prepare_person_arrays(df[df["person_id"].astype(str).isin(persons)].copy())
    results = []
    for i, test_person in enumerate(persons, 1):
        print(f"\n--- Fold {i}/{len(persons)} 测试={test_person} ---")
        result = train_fold(
            test_person,
            person_data,
            persons,
            cfg,
            device,
            args.use_repo_model,
            args.epochs,
            args.patience,
        )
        if result is None:
            print(f"跳过 {test_person}: 窗口不足或训练/验证人数不足")
            continue
        print(f"acc={result['acc']:.4f} best_val={result['best_val_acc']:.4f} n={len(result['y_true'])}")
        results.append(result)

    if not results:
        raise RuntimeError("没有生成任何 fold 结果，请检查窗口大小和数据。")
    save_reports(results, outdir, cfg, csv_path)
    overall = pd.read_csv(outdir / "lopo_overall_metrics.csv").iloc[0].to_dict()
    print("\n完成 LOPO 验证")
    print(f"overall accuracy={overall['accuracy']:.4f} macro_f1={overall['f1_macro']:.4f}")
    print(f"结果文件: {outdir}")


if __name__ == "__main__":
    main()
