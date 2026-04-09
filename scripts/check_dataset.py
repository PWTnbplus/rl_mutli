from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from rl_detection.config import VOC2007_CLASS_NAMES
from rl_detection.datasets import inspect_voc_dataset, load_samples, probe_image_file, run_voc_preflight
from rl_detection.datasets.voc import list_split


def resolve_repo_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def print_line(level: str, message: str) -> None:
    print(f"[{level}] {message}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check VOC-style dataset layout, split alignment, and image decoding.")
    parser.add_argument("--data-root", default="data/raw/VOCdevkit/VOC2012", help="VOC root directory.")
    parser.add_argument("--split-dir", default="data/splits", help="Directory containing split txt files. Use 'none' to disable.")
    parser.add_argument("--split", default="train_available", help="Split name without extension.")
    parser.add_argument("--image-set", default="Main", help="VOC image set subdirectory.")
    parser.add_argument("--classes", nargs="+", default=VOC2007_CLASS_NAMES, help="Target classes used by training.")
    parser.add_argument("--probe", type=int, default=8, help="How many usable samples to decode-check.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sample probing.")
    parser.add_argument("--preview", type=int, default=10, help="How many ids to preview from the split file.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_root = resolve_repo_path(args.data_root)
    split_dir = None if str(args.split_dir).lower() in {"", "none", "null"} else resolve_repo_path(args.split_dir)

    report = inspect_voc_dataset(
        data_root=data_root,
        classes=args.classes,
        split=args.split,
        image_set=args.image_set,
        split_dir=split_dir,
    )
    preflight = run_voc_preflight(
        data_root=data_root,
        classes=args.classes,
        split=args.split,
        image_set=args.image_set,
        split_dir=split_dir,
        decode_limit=args.probe,
        report=report,
    )

    print_line("INFO", f"Data root: {data_root}")
    print_line("INFO", f"Split file: {report['split_file']}")
    print_line("INFO", f"Configured classes: {', '.join(args.classes)}")

    if data_root.exists():
        print_line("OK", f"Data root found: {data_root}")
    else:
        print_line("ERROR", f"Data root missing: {data_root}")

    for label, exists, path in (
        ("JPEGImages", report["images_dir_exists"], report["images_dir"]),
        ("Annotations", report["annotations_dir_exists"], report["annotations_dir"]),
        (f"ImageSets/{args.image_set}", report["image_sets_dir_exists"], report["image_sets_dir"]),
    ):
        if exists:
            print_line("OK", f"{label} found: {path}")
        else:
            print_line("ERROR", f"{label} missing: {path}")

    if report["split_file_exists"]:
        print_line("OK", f"Split file found: {report['split_file']}")
        split_ids = list_split(
            data_root=data_root,
            split=args.split,
            image_set=args.image_set,
            split_dir=split_dir,
        )
        preview_ids = ", ".join(split_ids[: max(0, args.preview)])
        print_line("INFO", f"Split id count: {len(split_ids)}")
        if preview_ids:
            print_line("INFO", f"Split preview: {preview_ids}")
    else:
        print_line("ERROR", f"Split file missing: {report['split_file']}")
        split_ids = []

    if report["missing_images_in_split"] == 0:
        print_line("OK", f"All split ids have matching images under JPEGImages ({report['paired_ids_in_split']}/{report['split_ids']})")
    else:
        print_line(
            "ERROR",
            f"{report['missing_images_in_split']} image id(s) from the split are missing under JPEGImages; examples: {', '.join(report['missing_image_examples'])}",
        )

    if report["missing_annotations_in_split"] == 0:
        print_line(
            "OK",
            f"All split ids have matching annotations under Annotations ({report['paired_ids_in_split']}/{report['split_ids']})",
        )
    else:
        print_line(
            "ERROR",
            f"{report['missing_annotations_in_split']} image id(s) from the split are missing annotations; examples: {', '.join(report['missing_annotation_examples'])}",
        )

    if report["usable_samples_in_split"] > 0:
        print_line(
            "OK",
            f"Usable samples for classes {args.classes}: {report['usable_samples_in_split']} (examples: {', '.join(report['usable_examples'])})",
        )
    else:
        print_line("ERROR", f"No usable samples for classes {args.classes} were found in the selected split.")

    if split_ids and any(sample_id.startswith("2007_") for sample_id in split_ids[: min(16, len(split_ids))]):
        print_line(
            "INFO",
            "Split preview contains 2007_* ids. That is normal for Pascal VOC 2012 trainval; treat it as a version mismatch only if files are missing under JPEGImages/Annotations.",
        )

    for warning in preflight["warnings"]:
        print_line("WARN", warning)

    can_probe_random = (
        data_root.exists()
        and report["split_file_exists"]
        and report["images_dir_exists"]
        and report["annotations_dir_exists"]
        and report["usable_samples_in_split"] > 0
    )
    samples = []
    if can_probe_random:
        samples = load_samples(
            data_root=data_root,
            classes=list(args.classes),
            split=args.split,
            image_set=args.image_set,
            split_dir=split_dir,
        )
    if samples:
        rng = random.Random(args.seed)
        chosen = rng.sample(samples, min(len(samples), max(1, args.probe)))
        print_line("INFO", f"Random decode probe count: {len(chosen)}")
        for sample in chosen:
            probe = probe_image_file(
                sample["img"],
                stage="dataset check script",
                sample_id=sample["id"],
                data_root=data_root,
            )
            if probe["ok"]:
                print_line(
                    "OK",
                    f"Decode ok: id={sample['id']} path={probe['image_path']} shape={probe['shape']} gt_boxes={len(sample['gts'])}",
                )
            else:
                print_line("ERROR", probe["message"])
    else:
        print_line("WARN", "No usable samples were loaded for the configured classes, so random decode probing was skipped.")

    if preflight["issues"]:
        for issue in preflight["issues"]:
            print_line("ERROR", issue)

    return 0 if preflight["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
