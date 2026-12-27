from __future__ import annotations

import argparse
import csv
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


CANONICAL_LABELS = {
    0: "Alert",
    1: "Mild fatigue",
    2: "Severe fatigue",
    3: "Yawning",
}


@dataclass(frozen=True)
class AdapterRecord:
    dataset: str
    source: str
    canonical_label: int
    native_label: str
    subject: str


@dataclass(frozen=True)
class AdapterSummary:
    dataset: str
    sample_count: int
    native_classes: str
    supported_labels: str
    supported_ratio: float
    evaluation_scope: str
    note_cn: str
    note_en: str


class BaseAdapter:
    dataset_name: str = ""
    native_classes: tuple[str, ...] = ()
    supported_labels: tuple[int, ...] = ()
    evaluation_scope: str = ""
    note_cn: str = ""
    note_en: str = ""

    def iter_records(self) -> Iterable[AdapterRecord]:
        raise NotImplementedError

    def summarize(self) -> AdapterSummary:
        count = sum(1 for _ in self.iter_records())
        supported = ", ".join(CANONICAL_LABELS[idx] for idx in self.supported_labels)
        return AdapterSummary(
            dataset=self.dataset_name,
            sample_count=count,
            native_classes=", ".join(self.native_classes),
            supported_labels=supported,
            supported_ratio=len(self.supported_labels) / len(CANONICAL_LABELS),
            evaluation_scope=self.evaluation_scope,
            note_cn=self.note_cn,
            note_en=self.note_en,
        )


class YawDDAdapter(BaseAdapter):
    dataset_name = "YawDD"
    native_classes = ("normal", "talking", "yawning", "talkingyawning")
    supported_labels = (0, 3)
    evaluation_scope = "supported-class subset (alert / yawning)"
    note_cn = (
        "YawDD 原生标签主要覆盖正常说话与打哈欠相关片段，"
        "统一映射时仅统计清醒与打哈欠子集，不强行补出轻度/重度疲劳标签。"
    )
    note_en = (
        "YawDD natively exposes normal/talking and yawning-like clips. "
        "The unified adapter therefore evaluates only the alert/yawning subset."
    )

    def __init__(self, dataset: Path):
        self.dataset = dataset

    @staticmethod
    def _parse_label(path_name: str) -> tuple[int, str] | None:
        name = Path(path_name).name.lower().replace(" ", "")
        parts = [part.lower() for part in Path(path_name).parts]
        if any(part == "dash" for part in parts):
            return None
        if "talkingyawning" in name:
            return 3, "talkingyawning"
        if "yawning" in name:
            return 3, "yawning"
        if "normal" in name:
            return 0, "normal"
        if "talking" in name:
            return 0, "talking"
        return None

    def _iter_video_names(self) -> Iterable[str]:
        video_exts = {".avi", ".mp4", ".mov", ".mkv"}
        if self.dataset.is_file() and self.dataset.suffix.lower() == ".zip":
            with zipfile.ZipFile(self.dataset, "r") as zf:
                for name in zf.namelist():
                    if Path(name).suffix.lower() in video_exts:
                        yield name
            return
        for path in self.dataset.rglob("*"):
            if path.is_file() and path.suffix.lower() in video_exts:
                yield str(path)

    def iter_records(self) -> Iterable[AdapterRecord]:
        for name in self._iter_video_names():
            parsed = self._parse_label(name)
            if parsed is None:
                continue
            canonical_label, native_label = parsed
            yield AdapterRecord(
                dataset=self.dataset_name,
                source=name,
                canonical_label=canonical_label,
                native_label=native_label,
                subject=Path(name).parent.name,
            )


class RTUDDDAdapter(BaseAdapter):
    dataset_name = "RTUDDD"
    native_classes = ("0", "5", "10")
    supported_labels = (0, 1, 2)
    evaluation_scope = "supported-class subset (alert / mild / severe)"
    note_cn = (
        "RTUDDD 目录名仅提供 0、5、10 三档标签。"
        "本文统一映射为清醒、轻度疲劳和重度疲劳三类，并显式标记其不含打哈欠标签。"
    )
    note_en = (
        "RTUDDD exposes only three native levels (0, 5, 10). "
        "The adapter maps them to alert, mild fatigue, and severe fatigue, "
        "while marking yawning as unsupported."
    )

    def __init__(self, dataset: Path):
        self.dataset = dataset

    @staticmethod
    def _map_stem(stem: str) -> tuple[int, str] | None:
        mapping = {
            "0": (0, "0"),
            "5": (1, "5"),
            "10": (2, "10"),
        }
        return mapping.get(stem)

    def iter_records(self) -> Iterable[AdapterRecord]:
        for path in self.dataset.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in {".mov", ".mp4", ".avi", ".mkv"}:
                continue
            parsed = self._map_stem(path.stem.lower())
            if parsed is None:
                continue
            canonical_label, native_label = parsed
            yield AdapterRecord(
                dataset=self.dataset_name,
                source=str(path),
                canonical_label=canonical_label,
                native_label=native_label,
                subject=path.parent.name,
            )


class MRLAdapter(BaseAdapter):
    dataset_name = "MRL"
    native_classes = ("awake", "sleepy")
    supported_labels = (0, 2)
    evaluation_scope = "supported-class subset (alert / severe-proxy)"
    note_cn = (
        "MRL 原生仅包含 awake / sleepy 二分类。"
        "统一四分类评测时仅保留清醒与疲劳阳性代理子集，用于眼部基线而不直接等同于完整四分类结果。"
    )
    note_en = (
        "MRL contains only awake / sleepy labels. "
        "Within the unified four-class space it is therefore treated as an alert vs. fatigue-positive proxy subset."
    )

    def __init__(self, dataset: Path):
        self.dataset = dataset

    @staticmethod
    def _map_part(part: str) -> tuple[int, str] | None:
        lowered = part.lower()
        if lowered == "awake":
            return 0, "awake"
        if lowered == "sleepy":
            return 2, "sleepy"
        return None

    def _iter_names(self) -> Iterable[str]:
        if self.dataset.is_file() and self.dataset.suffix.lower() == ".zip":
            with zipfile.ZipFile(self.dataset, "r") as zf:
                for name in zf.namelist():
                    if Path(name).suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
                        yield name
            return
        for path in self.dataset.rglob("*"):
            if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
                yield str(path)

    def iter_records(self) -> Iterable[AdapterRecord]:
        for name in self._iter_names():
            parts = Path(name).parts
            parsed = None
            for part in parts:
                parsed = self._map_part(part)
                if parsed is not None:
                    break
            if parsed is None:
                continue
            canonical_label, native_label = parsed
            yield AdapterRecord(
                dataset=self.dataset_name,
                source=name,
                canonical_label=canonical_label,
                native_label=native_label,
                subject=Path(name).name.split("_")[0],
            )


def build_adapters(args: argparse.Namespace) -> list[BaseAdapter]:
    return [
        YawDDAdapter(Path(args.yawdd)),
        RTUDDDAdapter(Path(args.rtuddd)),
        MRLAdapter(Path(args.mrl)),
    ]


def write_records_csv(path: Path, adapters: list[BaseAdapter]) -> None:
    rows = []
    for adapter in adapters:
        for record in adapter.iter_records():
            rows.append(
                {
                    "dataset": record.dataset,
                    "source": record.source,
                    "subject": record.subject,
                    "native_label": record.native_label,
                    "canonical_label_id": record.canonical_label,
                    "canonical_label_name": CANONICAL_LABELS[record.canonical_label],
                }
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "source",
                "subject",
                "native_label",
                "canonical_label_id",
                "canonical_label_name",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def write_summary_csv(path: Path, adapters: list[BaseAdapter]) -> None:
    rows = [adapter.summarize() for adapter in adapters]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "sample_count",
                "native_classes",
                "supported_labels",
                "supported_ratio",
                "evaluation_scope",
                "note_cn",
                "note_en",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "dataset": row.dataset,
                    "sample_count": row.sample_count,
                    "native_classes": row.native_classes,
                    "supported_labels": row.supported_labels,
                    "supported_ratio": f"{row.supported_ratio:.2f}",
                    "evaluation_scope": row.evaluation_scope,
                    "note_cn": row.note_cn,
                    "note_en": row.note_en,
                }
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build unified four-class label adapters for external fatigue datasets."
    )
    parser.add_argument("--yawdd", default=r"D:\YawDD.zip", help="YawDD zip or extracted folder")
    parser.add_argument("--rtuddd", default=r"D:\数据集RTUDDD", help="RTUDDD root directory")
    parser.add_argument("--mrl", default=r"D:\MRL.zip", help="MRL zip or extracted folder")
    parser.add_argument(
        "--outdir",
        default=str(Path(__file__).resolve().parents[1] / "outputs" / "external_dataset_adapters"),
        help="Output folder for adapter CSV files",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    outdir = Path(args.outdir)
    adapters = build_adapters(args)
    write_records_csv(outdir / "external_dataset_records.csv", adapters)
    write_summary_csv(outdir / "external_dataset_summary.csv", adapters)
    print(outdir)


if __name__ == "__main__":
    main()
