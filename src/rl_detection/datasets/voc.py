from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image


SUPPORTED_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


class ImageReadError(RuntimeError):
    """Raised when an image cannot be decoded from disk."""


def _path_debug_info(path: str | Path) -> dict:
    path_obj = Path(path)
    path_str = os.fspath(path_obj)
    exists = path_obj.exists()
    file_size = None
    if exists:
        try:
            file_size = path_obj.stat().st_size
        except OSError:
            file_size = None
    return {
        "image_path": path_str,
        "image_path_repr": repr(path_str),
        "exists": exists,
        "file_size": file_size,
    }


def format_image_issue(
    reason: str,
    *,
    path: str | Path,
    stage: str,
    sample_id: str | None = None,
    data_root: str | Path | None = None,
    raised_from: str | None = None,
    extra: dict | None = None,
) -> str:
    info = _path_debug_info(path)
    lines = [
        f"[ERROR] Stage: {stage}",
        "[ERROR] Image read failed",
    ]
    if sample_id is not None:
        lines.append(f"[ERROR] Sample id: {sample_id}")
    if data_root is not None:
        data_root_str = os.fspath(Path(data_root))
        lines.append(f"[ERROR] Data root: {data_root_str}")
        lines.append(f"[ERROR] Data root repr: {repr(data_root_str)}")
    lines.extend(
        [
            f"[ERROR] Image path: {info['image_path']}",
            f"[ERROR] Image path repr: {info['image_path_repr']}",
            f"[ERROR] Exists: {info['exists']}",
            f"[ERROR] File size: {info['file_size']}",
            "[ERROR] Decode method: numpy.fromfile + cv2.imdecode",
            f"[ERROR] Reason: {reason}",
        ]
    )
    if raised_from is not None:
        lines.append(f"[ERROR] Raised from: {raised_from}")
    if extra:
        for key, value in extra.items():
            lines.append(f"[ERROR] {key}: {value}")
    return "\n".join(lines)


def read_image_bgr(
    path: str | Path,
    *,
    stage: str = "image read",
    sample_id: str | None = None,
    data_root: str | Path | None = None,
    raised_from: str | None = None,
) -> np.ndarray:
    image_path = Path(path)
    debug = _path_debug_info(image_path)
    if not debug["exists"]:
        raise ImageReadError(
            format_image_issue(
                "image file does not exist",
                path=image_path,
                stage=stage,
                sample_id=sample_id,
                data_root=data_root,
                raised_from=raised_from,
            )
        )
    if debug["file_size"] == 0:
        raise ImageReadError(
            format_image_issue(
                "image file is empty (0 bytes)",
                path=image_path,
                stage=stage,
                sample_id=sample_id,
                data_root=data_root,
                raised_from=raised_from,
            )
        )

    try:
        buffer = np.fromfile(os.fspath(image_path), dtype=np.uint8)
    except Exception as exc:  # pragma: no cover - platform/FS specific
        raise ImageReadError(
            format_image_issue(
                f"numpy.fromfile failed: {exc}",
                path=image_path,
                stage=stage,
                sample_id=sample_id,
                data_root=data_root,
                raised_from=raised_from,
            )
        ) from exc

    if buffer.size == 0:
        raise ImageReadError(
            format_image_issue(
                "numpy.fromfile returned an empty buffer",
                path=image_path,
                stage=stage,
                sample_id=sample_id,
                data_root=data_root,
                raised_from=raised_from,
            )
        )

    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise ImageReadError(
            format_image_issue(
                "cv2.imdecode returned None; the file may be corrupt or unreadable by OpenCV",
                path=image_path,
                stage=stage,
                sample_id=sample_id,
                data_root=data_root,
                raised_from=raised_from,
            )
        )
    return image


def probe_image_file(
    path: str | Path,
    *,
    stage: str = "dataset probe",
    sample_id: str | None = None,
    data_root: str | Path | None = None,
) -> dict:
    probe = _path_debug_info(path)
    probe.update(
        {
            "ok": False,
            "stage": stage,
            "sample_id": sample_id,
            "shape": None,
            "message": None,
        }
    )
    try:
        image = read_image_bgr(
            path,
            stage=stage,
            sample_id=sample_id,
            data_root=data_root,
            raised_from="src\\rl_detection\\datasets\\voc.py:read_image_bgr",
        )
    except ImageReadError as exc:
        probe["message"] = str(exc)
        return probe

    probe["ok"] = True
    probe["shape"] = tuple(int(value) for value in image.shape)
    return probe


def _parse_xml(xml_path: str | Path, class_to_id: dict[str, int]) -> list[tuple[int, list[int]]]:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    gts: list[tuple[int, list[int]]] = []
    for obj in root.findall("object"):
        name = obj.findtext("name", default="")
        if name not in class_to_id:
            continue
        bb = obj.find("bndbox")
        if bb is None:
            continue
        xmin = int(float(bb.findtext("xmin", default="0")))
        ymin = int(float(bb.findtext("ymin", default="0")))
        xmax = int(float(bb.findtext("xmax", default="0")))
        ymax = int(float(bb.findtext("ymax", default="0")))
        gts.append((class_to_id[name], [xmin, xmax, ymin, ymax]))
    return gts


def _resolve_split_file(
    data_root: str | Path,
    split: str = "trainval",
    image_set: str = "Main",
    split_dir: str | Path | None = None,
    split_file: str | Path | None = None,
) -> Path:
    if split_file:
        return Path(split_file)
    if split_dir:
        return Path(split_dir) / f"{split}.txt"
    return Path(data_root) / "ImageSets" / image_set / f"{split}.txt"


def _find_image_path(images_dir: Path, sample_id: str) -> Path | None:
    for extension in SUPPORTED_IMAGE_EXTENSIONS:
        candidate = images_dir / f"{sample_id}{extension}"
        if candidate.exists():
            return candidate
    return None


def _available_image_ids(images_dir: Path) -> set[str]:
    if not images_dir.exists():
        return set()
    ids: set[str] = set()
    for item in images_dir.iterdir():
        if item.is_file() and item.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
            ids.add(item.stem)
    return ids


def list_split(
    data_root: str | Path,
    split: str = "trainval",
    image_set: str = "Main",
    split_dir: str | Path | None = None,
    split_file: str | Path | None = None,
) -> list[str]:
    split_path = _resolve_split_file(
        data_root=data_root,
        split=split,
        image_set=image_set,
        split_dir=split_dir,
        split_file=split_file,
    )
    with split_path.open("r", encoding="utf-8") as handle:
        ids = [line.strip().split()[0] for line in handle.readlines() if line.strip()]
    return ids


def list_available_pairs(data_root: str | Path) -> list[str]:
    root = Path(data_root)
    images_dir = root / "JPEGImages"
    annotations_dir = root / "Annotations"
    image_ids = _available_image_ids(images_dir)
    annotation_ids = {item.stem for item in annotations_dir.glob("*.xml")}
    return sorted(image_ids & annotation_ids)


def inspect_voc_dataset(
    data_root: str | Path,
    classes: Iterable[str],
    split: str = "trainval",
    image_set: str = "Main",
    split_dir: str | Path | None = None,
    split_file: str | Path | None = None,
    max_examples: int = 8,
) -> dict:
    root = Path(data_root)
    images_dir = root / "JPEGImages"
    annotations_dir = root / "Annotations"
    image_sets_dir = root / "ImageSets" / image_set
    split_path = _resolve_split_file(
        data_root=root,
        split=split,
        image_set=image_set,
        split_dir=split_dir,
        split_file=split_file,
    )
    classes = list(classes)
    class_to_id = {name: idx for idx, name in enumerate(classes)}

    report = {
        "data_root": str(root),
        "images_dir": str(images_dir),
        "annotations_dir": str(annotations_dir),
        "image_sets_dir": str(image_sets_dir),
        "split": split,
        "split_file": str(split_path),
        "split_file_exists": split_path.exists(),
        "images_dir_exists": images_dir.exists(),
        "annotations_dir_exists": annotations_dir.exists(),
        "image_sets_dir_exists": image_sets_dir.exists(),
        "classes": classes,
        "split_ids": 0,
        "paired_ids_in_split": 0,
        "usable_samples_in_split": 0,
        "missing_images_in_split": 0,
        "missing_annotations_in_split": 0,
        "missing_image_examples": [],
        "missing_annotation_examples": [],
        "usable_examples": [],
        "available_pairs_total": 0,
        "available_pairs_for_classes": 0,
        "available_pair_examples": [],
        "notes": [],
    }

    available_pairs = list_available_pairs(root)
    report["available_pairs_total"] = len(available_pairs)
    report["available_pair_examples"] = available_pairs[:max_examples]

    available_pairs_for_classes = 0
    for sample_id in available_pairs:
        annotation_path = annotations_dir / f"{sample_id}.xml"
        if _parse_xml(annotation_path, class_to_id):
            available_pairs_for_classes += 1
    report["available_pairs_for_classes"] = available_pairs_for_classes

    if not split_path.exists():
        report["notes"].append("split file is missing")
        return report

    split_ids = list_split(
        data_root=root,
        split=split,
        image_set=image_set,
        split_dir=split_dir,
        split_file=split_file,
    )
    report["split_ids"] = len(split_ids)

    for sample_id in split_ids:
        image_path = _find_image_path(images_dir, sample_id)
        annotation_path = annotations_dir / f"{sample_id}.xml"
        has_image = image_path is not None
        has_annotation = annotation_path.exists()

        if not has_image:
            report["missing_images_in_split"] += 1
            if len(report["missing_image_examples"]) < max_examples:
                report["missing_image_examples"].append(sample_id)
        if not has_annotation:
            report["missing_annotations_in_split"] += 1
            if len(report["missing_annotation_examples"]) < max_examples:
                report["missing_annotation_examples"].append(sample_id)
        if not (has_image and has_annotation):
            continue

        report["paired_ids_in_split"] += 1
        gts = _parse_xml(annotation_path, class_to_id)
        if not gts:
            continue
        report["usable_samples_in_split"] += 1
        if len(report["usable_examples"]) < max_examples:
            report["usable_examples"].append(sample_id)

    if report["split_ids"] == 0:
        report["notes"].append("split file is empty")
    if report["missing_images_in_split"] == report["split_ids"] and report["available_pairs_total"] > 0:
        report["notes"].append("split file does not match the images currently present under JPEGImages")
    if report["usable_samples_in_split"] == 0 and report["available_pairs_for_classes"] > 0:
        report["notes"].append("configured classes exist in the dataset, but not inside the selected split")
    if report["available_pairs_total"] == 0 and report["annotations_dir_exists"]:
        report["notes"].append("annotations exist but no matching images were found")

    return report


def run_voc_preflight(
    data_root: str | Path,
    classes: Iterable[str],
    split: str = "trainval",
    image_set: str = "Main",
    split_dir: str | Path | None = None,
    split_file: str | Path | None = None,
    decode_limit: int = 8,
    report: dict | None = None,
) -> dict:
    root = Path(data_root)
    classes = list(classes)
    class_to_id = {name: idx for idx, name in enumerate(classes)}
    report = report or inspect_voc_dataset(
        data_root=root,
        classes=classes,
        split=split,
        image_set=image_set,
        split_dir=split_dir,
        split_file=split_file,
    )

    preflight = {
        "ok": True,
        "data_root": str(root),
        "data_root_repr": repr(os.fspath(root)),
        "split_file": report["split_file"],
        "split_file_exists": report["split_file_exists"],
        "images_dir": report["images_dir"],
        "annotations_dir": report["annotations_dir"],
        "image_sets_dir": report["image_sets_dir"],
        "checked_samples": [],
        "decode_failures": [],
        "issues": [],
        "warnings": list(report["notes"]),
    }

    images_dir = root / "JPEGImages"
    annotations_dir = root / "Annotations"
    image_sets_dir = root / "ImageSets" / image_set

    if not root.exists():
        preflight["issues"].append(f"data root does not exist: {root}")
    if not images_dir.exists():
        preflight["issues"].append(f"JPEGImages directory does not exist: {images_dir}")
    if not annotations_dir.exists():
        preflight["issues"].append(f"Annotations directory does not exist: {annotations_dir}")
    if not image_sets_dir.exists():
        preflight["issues"].append(f"ImageSets/{image_set} directory does not exist: {image_sets_dir}")
    if not report["split_file_exists"]:
        preflight["issues"].append(f"split file does not exist: {report['split_file']}")

    if report["usable_samples_in_split"] <= 0:
        preflight["issues"].append("no usable samples with GT boxes were found in the selected split")

    if preflight["issues"]:
        preflight["ok"] = False
        return preflight

    split_ids = list_split(
        data_root=root,
        split=split,
        image_set=image_set,
        split_dir=split_dir,
        split_file=split_file,
    )
    sample_preview: list[dict] = []
    for sample_id in split_ids:
        image_path = _find_image_path(images_dir, sample_id)
        annotation_path = annotations_dir / f"{sample_id}.xml"
        if image_path is None or not annotation_path.exists():
            continue
        gts = _parse_xml(annotation_path, class_to_id)
        if not gts:
            continue
        sample_preview.append(
            {
                "id": sample_id,
                "img": os.fspath(image_path),
                "ann": os.fspath(annotation_path),
                "gt_count": len(gts),
            }
        )
        if len(sample_preview) >= max(1, int(decode_limit)):
            break

    if not sample_preview:
        preflight["issues"].append("usable samples were reported, but no decodable preview samples could be collected")
        preflight["ok"] = False
        return preflight

    for sample in sample_preview:
        probe = probe_image_file(
            sample["img"],
            stage="dataset precheck",
            sample_id=sample["id"],
            data_root=root,
        )
        probe["gt_count"] = sample["gt_count"]
        probe["annotation_path"] = sample["ann"]
        preflight["checked_samples"].append(probe)
        if not probe["ok"]:
            preflight["decode_failures"].append(probe)

    if preflight["decode_failures"]:
        preflight["issues"].append(
            f"{len(preflight['decode_failures'])} preview image(s) failed to decode before training"
        )
        preflight["ok"] = False

    if report["missing_images_in_split"] > 0 or report["missing_annotations_in_split"] > 0:
        preflight["warnings"].append(
            "split and dataset root look mismatched; some ids from the split file are missing under JPEGImages/Annotations"
        )

    if any(sample_id.startswith("2007_") for sample_id in split_ids[: min(16, len(split_ids))]):
        preflight["warnings"].append(
            "split preview contains 2007_* ids. That is normal for Pascal VOC 2012 trainval; treat it as a version mismatch only if files are actually missing."
        )

    return preflight


def format_voc_diagnostic(report: dict, purpose: str) -> str:
    lines = [
        f"{purpose} could not start because no usable VOC samples were found.",
        f"data root: {report['data_root']}",
        f"split file: {report['split_file']}",
        f"split ids: {report['split_ids']}",
        f"paired ids in split: {report['paired_ids_in_split']}",
        f"usable samples in split: {report['usable_samples_in_split']}",
        f"missing images in split: {report['missing_images_in_split']}",
        f"missing annotations in split: {report['missing_annotations_in_split']}",
        f"available image/annotation pairs under data root: {report['available_pairs_total']}",
        f"available pairs for configured classes: {report['available_pairs_for_classes']}",
    ]
    if report["missing_image_examples"]:
        lines.append(f"missing image examples: {', '.join(report['missing_image_examples'])}")
    if report["usable_examples"]:
        lines.append(f"usable sample examples: {', '.join(report['usable_examples'])}")
    if report["notes"]:
        lines.append(f"notes: {'; '.join(report['notes'])}")
    lines.append("Try: python scripts\\check_dataset.py --data-root data\\raw\\VOCdevkit\\VOC2012")
    lines.append("Try: python tools\\voc_tools.py check")
    lines.append("Try: python tools\\voc_tools.py make-splits")
    return "\n".join(lines)


def load_samples(
    data_root: str | Path,
    classes: list[str],
    split: str = "trainval",
    image_set: str = "Main",
    split_dir: str | Path | None = None,
    split_file: str | Path | None = None,
    logger=None,
) -> list[dict]:
    class_to_id = {name: idx for idx, name in enumerate(classes)}
    ids = list_split(
        data_root=data_root,
        split=split,
        image_set=image_set,
        split_dir=split_dir,
        split_file=split_file,
    )
    samples: list[dict] = []
    for sample_id in ids:
        img_path = _find_image_path(Path(data_root) / "JPEGImages", sample_id)
        ann_path = Path(data_root) / "Annotations" / f"{sample_id}.xml"
        if img_path is None or not ann_path.exists():
            continue
        gts = _parse_xml(ann_path, class_to_id)
        if not gts:
            continue
        try:
            with Image.open(img_path) as image:
                width, height = image.size
        except Exception as exc:
            if logger:
                logger.error(
                    "%s",
                    format_image_issue(
                        f"PIL.Image.open failed while reading image size: {exc}",
                        path=img_path,
                        stage="dataset loading",
                        sample_id=sample_id,
                        data_root=data_root,
                        raised_from="src\\rl_detection\\datasets\\voc.py:load_samples",
                    ),
                )
            continue
        class_ids = [cls_id for cls_id, _ in gts]
        unique_classes = sorted(set(class_ids))
        class_hist = {classes[class_id]: class_ids.count(class_id) for class_id in unique_classes}
        multi_hot = [0] * len(classes)
        for class_id in unique_classes:
            multi_hot[class_id] = 1
        samples.append(
            {
                "id": sample_id,
                "img": os.fspath(img_path),
                "ann": os.fspath(ann_path),
                "data_root": os.fspath(Path(data_root)),
                "size": (width, height),
                "gts": gts,
                "class_ids": class_ids,
                "classes_present": unique_classes,
                "class_names_present": [classes[class_id] for class_id in unique_classes],
                "class_hist": class_hist,
                "multi_hot_labels": multi_hot,
                "num_objects": len(gts),
            }
        )
    return samples
