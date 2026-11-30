import hashlib
import io
import json
import random
import threading
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from PIL import Image, UnidentifiedImageError

from . import config

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
SPLIT_NAMES = {"train", "training", "val", "valid", "validation", "test", "testing"}
ANNOTATION_EXTENSIONS = {".xml", ".json", ".txt"}


@dataclass(frozen=True)
class ImageRecord:
    label: str
    source: str
    path: Path | None = None
    archive_path: Path | None = None
    member_name: str | None = None
    sha256: str = ""
    phash: int = 0
    width: int = 0
    height: int = 0

    def display_path(self) -> str:
        if self.path is not None:
            return str(self.path)
        return f"{self.archive_path}::{self.member_name}"


class ArchiveImageReader:
    def __init__(self) -> None:
        self._archives: dict[Path, zipfile.ZipFile] = {}
        self._lock = threading.Lock()

    def read(self, record: ImageRecord) -> bytes:
        if record.path is not None:
            return record.path.read_bytes()
        if record.archive_path is None or record.member_name is None:
            raise ValueError("Image record has no readable source.")
        with self._lock:
            archive = self._archives.get(record.archive_path)
            if archive is None:
                archive = zipfile.ZipFile(record.archive_path)
                self._archives[record.archive_path] = archive
            return archive.read(record.member_name)

    def close(self) -> None:
        with self._lock:
            for archive in self._archives.values():
                archive.close()
            self._archives.clear()

    def __enter__(self) -> "ArchiveImageReader":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def _is_image(path: str | Path) -> bool:
    return Path(path).suffix.lower() in IMAGE_EXTENSIONS


def _member_label(member_name: str) -> str | None:
    parts = [part for part in member_name.replace("\\", "/").split("/") if part]
    if len(parts) < 2:
        return None
    parent = parts[-2]
    if parent.lower() in SPLIT_NAMES:
        return None
    if parent.lower() in {"images", "annotations", "labels", "annotations_voc"}:
        return None
    return parent


def _iter_zip_members(archive_path: Path) -> Iterable[tuple[str, int]]:
    try:
        with zipfile.ZipFile(archive_path) as archive:
            for info in archive.infolist():
                if not info.is_dir():
                    yield info.filename, info.file_size
    except (zipfile.BadZipFile, OSError):
        return


def _discover_candidates(root: Path) -> tuple[list[ImageRecord], dict[str, Any]]:
    records: list[ImageRecord] = []
    source_info: dict[str, Any] = {
        "directories_with_images": [],
        "archives": [],
        "annotation_files": 0,
        "unclassified_images": 0,
        "seven_zip_archives": [],
        "archive_errors": [],
    }

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix in IMAGE_EXTENSIONS:
            label = path.parent.name
            if label.lower() in SPLIT_NAMES or label.lower() in {"images", "annotations", "labels"}:
                label = ""
                source_info["unclassified_images"] += 1
            records.append(ImageRecord(label=label, source="directory", path=path))
            directory_key = str(path.parent)
            if directory_key not in source_info["directories_with_images"]:
                source_info["directories_with_images"].append(directory_key)
        elif suffix in ANNOTATION_EXTENSIONS:
            source_info["annotation_files"] += 1
        elif suffix == ".7z":
            source_info.setdefault("seven_zip_archives", []).append(str(path))
        elif ".zip" in path.name.lower():
            archive_counts: Counter[str] = Counter()
            image_count = 0
            unclassified = 0
            annotations = 0
            try:
                for member_name, _ in _iter_zip_members(path):
                    member_suffix = Path(member_name).suffix.lower()
                    if member_suffix in IMAGE_EXTENSIONS:
                        image_count += 1
                        label = _member_label(member_name) or ""
                        if label:
                            archive_counts[label] += 1
                        else:
                            unclassified += 1
                        records.append(
                            ImageRecord(label=label, source="zip", archive_path=path, member_name=member_name)
                        )
                    elif member_suffix in ANNOTATION_EXTENSIONS:
                        annotations += 1
                source_info["archives"].append(
                    {
                        "path": str(path),
                        "images": image_count,
                        "class_counts": dict(archive_counts),
                        "unclassified_images": unclassified,
                        "annotation_files": annotations,
                    }
                )
                source_info["annotation_files"] += annotations
                source_info["unclassified_images"] += unclassified
            except Exception as exc:
                source_info["archive_errors"].append({"path": str(path), "error": str(exc)})
    return records, source_info


def _annotation_summary(root: Path, source_info: dict[str, Any]) -> dict[str, Any]:
    import re

    class_names: dict[int, str] = {}
    yolo_counts: Counter[str] = Counter()
    voc_counts: Counter[str] = Counter()
    manifests: list[dict[str, Any]] = []
    documentation_notes: list[str] = []

    def read_text_file(path: Path) -> str:
        try:
            return path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""

    def parse_class_definitions(name: str, text: str) -> None:
        lowered = name.lower()
        if lowered.endswith("data.yaml"):
            for match in re.finditer(r"^\s*(\d+)\s*:\s*['\"]?([^'\"\r\n]+)", text, re.MULTILINE):
                class_names[int(match.group(1))] = match.group(2).strip()
        elif lowered == "labels.txt":
            for index, line in enumerate(text.splitlines()):
                value = line.strip()
                if value:
                    class_names.setdefault(index, value)

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        lowered = path.name.lower()
        if lowered.endswith("data.yaml") or lowered == "labels.txt":
            parse_class_definitions(lowered, read_text_file(path))
        elif lowered == "readme.md":
            text = read_text_file(path)
            if "no labels" in text.lower() or "not include" in text.lower() and "annotation" in text.lower():
                documentation_notes.append(f"{path.name}: label or annotation limitations are documented.")

    for archive_info in source_info["archives"]:
        archive_path = Path(archive_info["path"])
        try:
            with zipfile.ZipFile(archive_path) as archive:
                for info in archive.infolist():
                    if info.is_dir() or info.file_size > 5 * 1024 * 1024:
                        continue
                    lowered = info.filename.lower()
                    if lowered.endswith("data.yaml") or lowered.endswith("/labels.txt") or lowered == "labels.txt":
                        text = archive.read(info).decode("utf-8", errors="replace")
                        parse_class_definitions(Path(info.filename).name, text)
                    elif info.filename.lower().endswith(".txt") and "labels" in info.filename.replace("\\", "/").lower().split("/"):
                        text = archive.read(info).decode("utf-8", errors="replace")
                        for line in text.splitlines():
                            fields = line.split()
                            if fields:
                                yolo_counts[fields[0]] += 1
                    elif lowered.endswith(".xml") and "annotation" in lowered:
                        text = archive.read(info).decode("utf-8", errors="replace")
                        for name in re.findall(r"<name>(.*?)</name>", text, flags=re.DOTALL):
                            voc_counts[name.strip()] += 1
                    elif lowered.endswith(".csv"):
                        text = archive.read(info).decode("utf-8-sig", errors="replace")
                        lines = [line for line in text.splitlines() if line.strip()]
                        manifests.append(
                            {
                                "archive": str(archive_path),
                                "member": info.filename,
                                "rows": max(0, len(lines) - 1),
                                "columns": lines[0].split(",") if lines else [],
                                "contains_defect_labels": any("label" in column.lower() or "class" in column.lower() for column in (lines[0].split(",") if lines else [])),
                            }
                        )
                    elif lowered.endswith("readme.md"):
                        text = archive.read(info).decode("utf-8", errors="replace")
                        if "no labels" in text.lower() or "does not include" in text.lower() and "annotation" in text.lower():
                            documentation_notes.append(f"{archive_path.name}!/{info.filename}: label or annotation limitations are documented.")
        except (OSError, zipfile.BadZipFile):
            continue

    named_yolo_counts = {
        class_names.get(int(class_id), f"class_{class_id}") if class_id.isdigit() else class_id: count
        for class_id, count in yolo_counts.items()
    }
    return {
        "class_definitions": {str(index): name for index, name in sorted(class_names.items())},
        "yolo_object_counts": dict(sorted(named_yolo_counts.items())),
        "voc_object_counts": dict(sorted(voc_counts.items())),
        "manifests": manifests,
        "documentation_notes": documentation_notes,
        "note": "Object annotations identify objects, not packaging defects, unless an object class explicitly describes a defect.",
    }


def _dhash(image: Image.Image) -> int:
    gray = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = list(gray.getdata())
    value = 0
    for row in range(8):
        for column in range(8):
            value = (value << 1) | int(pixels[row * 9 + column] > pixels[row * 9 + column + 1])
    return value


def _inspect_record(reader: ArchiveImageReader, record: ImageRecord) -> tuple[ImageRecord | None, str | None]:
    try:
        data = reader.read(record)
        digest = hashlib.sha256(data).hexdigest()
        with Image.open(io.BytesIO(data)) as image:
            image.verify()
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
            image.draft("RGB", (128, 128))
            phash = _dhash(image)
        return (
            ImageRecord(
                label=record.label,
                source=record.source,
                path=record.path,
                archive_path=record.archive_path,
                member_name=record.member_name,
                sha256=digest,
                phash=phash,
                width=width,
                height=height,
            ),
            None,
        )
    except (OSError, ValueError, zipfile.BadZipFile, UnidentifiedImageError) as exc:
        return None, f"{record.display_path()}: {exc}"


def _hamming_distance(left: int, right: int) -> int:
    return (left ^ right).bit_count()


def duplicate_groups(records: list[ImageRecord], near_threshold: int = 3) -> tuple[list[list[int]], dict[str, Any]]:
    parent = list(range(len(records)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    exact: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        exact[record.sha256].append(index)
    exact_duplicate_groups = [indices for indices in exact.values() if len(indices) > 1]
    for indices in exact.values():
        for index in indices[1:]:
            union(indices[0], index)

    bands: dict[tuple[int, int], list[int]] = defaultdict(list)
    seen_exact_hashes: set[str] = set()
    for index, record in enumerate(records):
        if record.sha256 in seen_exact_hashes:
            continue
        seen_exact_hashes.add(record.sha256)
        for band in range(4):
            key = (band, (record.phash >> (band * 16)) & 0xFFFF)
            for other in bands[key]:
                if _hamming_distance(records[other].phash, record.phash) <= near_threshold:
                    union(other, index)
            bands[key].append(index)

    grouped: dict[int, list[int]] = defaultdict(list)
    for index in range(len(records)):
        grouped[find(index)].append(index)
    groups = sorted(grouped.values(), key=lambda values: values[0])
    near_groups = [group for group in groups if len(group) > 1]
    return groups, {
        "algorithm": "SHA-256 exact hash plus 64-bit dHash Hamming distance <= 3",
        "exact_duplicate_groups": len(exact_duplicate_groups),
        "near_duplicate_groups_including_exact": len(near_groups),
        "duplicate_images": sum(len(group) for group in near_groups),
        "cross_label_duplicate_groups": sum(
            1 for group in near_groups if len({records[index].label for index in group}) > 1
        ),
    }


def split_records(records: list[ImageRecord], groups: list[list[int]]) -> dict[str, list[ImageRecord]]:
    splits: dict[str, list[ImageRecord]] = {"train": [], "val": [], "test": []}
    rng = random.Random(config.RANDOM_SEED)
    for label in sorted({record.label for record in records}):
        label_groups = [group for group in groups if records[group[0]].label == label]
        conflicting = [group for group in label_groups if any(records[index].label != label for index in group)]
        if conflicting:
            raise ValueError(f"Duplicate or near-duplicate images occur in multiple classes, including '{label}'. Resolve labels before splitting.")
        count = sum(len(group) for group in label_groups)
        if count < config.MIN_IMAGES_PER_CLASS:
            raise ValueError(
                f"Class '{label}' has only {count} valid images; at least {config.MIN_IMAGES_PER_CLASS} are required per class."
            )
        rng.shuffle(label_groups)
        test_target = max(1, int(count * 0.15))
        val_target = max(1, int(count * 0.15))
        remaining = count - test_target - val_target
        if remaining < 1:
            raise ValueError(f"Class '{label}' has too few images after reserving validation and test sets.")
        assigned = Counter()
        order = ("test", "val", "train")
        for group in label_groups:
            split = next(name for name in order if assigned[name] < {"test": test_target, "val": val_target, "train": remaining}[name])
            splits[split].extend(records[index] for index in group)
            assigned[split] += len(group)
    for split in splits.values():
        rng.shuffle(split)
    return splits


def _scan_dataset(root: Path, save_report: bool) -> tuple[dict[str, Any], list[ImageRecord], list[list[int]], dict[str, list[ImageRecord]]]:
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    candidates, source_info = _discover_candidates(root)
    reader = ArchiveImageReader()
    valid_records: list[ImageRecord] = []
    corrupted: list[str] = []
    try:
        for index, candidate in enumerate(candidates, start=1):
            record, error = _inspect_record(reader, candidate)
            if record is not None:
                valid_records.append(record)
            elif error:
                corrupted.append(error)
            if index % 1000 == 0:
                print(f"Analyzed {index}/{len(candidates)} images...", flush=True)
    finally:
        reader.close()

    labeled_records = [record for record in valid_records if record.label]
    class_counts = dict(sorted(Counter(record.label for record in labeled_records).items()))
    annotation_summary = _annotation_summary(root, source_info)
    report: dict[str, Any] = {
        "dataset_root": str(root),
        "total_image_files_found": len(candidates),
        "valid_images": len(valid_records),
        "labeled_images": len(labeled_records),
        "unclassified_valid_images": len(valid_records) - len(labeled_records),
        "corrupted_images": len(corrupted),
        "corrupted_examples": corrupted[:25],
        "class_counts": class_counts,
        "class_count": len(class_counts),
        "sources": source_info,
        "annotations": {
            "files_found": source_info["annotation_files"],
            **annotation_summary,
        },
        "suitable_for_classification": len(class_counts) >= 2,
        "suitable_for_object_detection": source_info["annotation_files"] > 0,
    }
    groups: list[list[int]] = []
    splits: dict[str, list[ImageRecord]] = {}
    if valid_records:
        groups, duplicate_info = duplicate_groups(valid_records)
        report["duplicates"] = duplicate_info
        if labeled_records:
            labeled_groups, _ = duplicate_groups(labeled_records)
            try:
                splits = split_records(labeled_records, labeled_groups)
                report["split_counts"] = {name: len(records) for name, records in splits.items()}
                report["split_class_counts"] = {
                    name: dict(sorted(Counter(record.label for record in records).items()))
                    for name, records in splits.items()
                }
                report["split_status"] = "ready"
            except ValueError as exc:
                report["split_status"] = "blocked"
                report["split_error"] = str(exc)
        else:
            report["split_status"] = "blocked"
            report["split_error"] = "Images are present, but no image-level class labels or defect annotations are available."
    else:
        report["duplicates"] = {"status": "not_available"}
        report["split_status"] = "blocked"
        report["split_error"] = "No valid images were found."

    if not report["suitable_for_classification"]:
        report["recommendation"] = (
            "This dataset does not expose at least two image-level class folders. Do not invent defect labels. "
            "Use annotated object classes only for object detection, or provide a labeled classification folder structure."
        )
    elif report["split_status"] != "ready":
        report["recommendation"] = report["split_error"]
    else:
        report["recommendation"] = "Classification training can use the duplicate-grouped, stratified train/validation/test split."

    if save_report:
        config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
        (config.REPORT_DIR / "dataset_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        lines = [
            "DATASET ANALYSIS REPORT",
            f"Root: {root}",
            f"Image files found: {len(candidates)}",
            f"Valid images: {len(valid_records)}",
            f"Corrupted images: {len(corrupted)}",
            "Class counts:",
        ]
        lines.extend(f"  {name}: {count}" for name, count in class_counts.items())
        lines.extend(
            [
                f"Suitable for classification: {report['suitable_for_classification']}",
                f"Suitable for object detection: {report['suitable_for_object_detection']}",
                f"Split status: {report['split_status']}",
                f"Recommendation: {report['recommendation']}",
            ]
        )
        (config.REPORT_DIR / "dataset_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report, valid_records, groups, splits


def analyze_dataset(root: Path | None = None, save_report: bool = True) -> dict[str, Any]:
    report, _, _, _ = _scan_dataset(root or config.DATASET_DIR, save_report)
    return report


def load_training_records(root: Path | None = None, require_ready: bool = True) -> tuple[dict[str, list[ImageRecord]], dict[str, Any]]:
    report, _, _, splits = _scan_dataset(root or config.DATASET_DIR, save_report=False)
    if report["split_status"] != "ready":
        if require_ready:
            raise ValueError(report["split_error"])
        return {}, report
    return splits, report
