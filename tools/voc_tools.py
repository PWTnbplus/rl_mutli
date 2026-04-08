from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from rl_detection.datasets import inspect_voc_dataset, list_available_pairs


VOC2012_URL = "http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar"
STANDARD_DIRS = [
    PROJECT_ROOT / "data" / "raw" / "VOCdevkit",
    PROJECT_ROOT / "data" / "processed",
    PROJECT_ROOT / "data" / "splits",
    PROJECT_ROOT / "checkpoints",
    PROJECT_ROOT / "logs",
    PROJECT_ROOT / "outputs" / "train_runs",
    PROJECT_ROOT / "outputs" / "infer_results",
    PROJECT_ROOT / "outputs" / "eval_results",
]


def resolve_repo_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def prepare_dirs() -> None:
    for directory in STANDARD_DIRS:
        directory.mkdir(parents=True, exist_ok=True)
        print(f"ready: {directory}")


def print_report(report: dict) -> None:
    print(f"data root: {report['data_root']}")
    print(f"split file: {report['split_file']}")
    print(f"images dir exists: {report['images_dir_exists']}")
    print(f"annotations dir exists: {report['annotations_dir_exists']}")
    print(f"image sets dir exists: {report['image_sets_dir_exists']}")
    print(f"split file exists: {report['split_file_exists']}")
    print(f"split ids: {report['split_ids']}")
    print(f"paired ids in split: {report['paired_ids_in_split']}")
    print(f"usable samples in split: {report['usable_samples_in_split']}")
    print(f"missing images in split: {report['missing_images_in_split']}")
    print(f"missing annotations in split: {report['missing_annotations_in_split']}")
    print(f"available image/annotation pairs: {report['available_pairs_total']}")
    print(f"available pairs for classes {report['classes']}: {report['available_pairs_for_classes']}")
    if report["missing_image_examples"]:
        print("missing image examples:", ", ".join(report["missing_image_examples"]))
    if report["usable_examples"]:
        print("usable sample examples:", ", ".join(report["usable_examples"]))
    if report["notes"]:
        print("notes:")
        for note in report["notes"]:
            print(f"  - {note}")


def make_splits(data_root: Path, output_dir: Path, train_name: str, val_name: str, all_name: str) -> None:
    available_ids = list_available_pairs(data_root)
    if not available_ids:
        raise RuntimeError(f"No matching image/annotation pairs found under {data_root}")

    train_ids: list[str] = []
    val_ids: list[str] = []
    if len(available_ids) == 1:
        train_ids = available_ids[:]
        val_ids = available_ids[:]
    else:
        for index, sample_id in enumerate(available_ids):
            if index % 5 == 0:
                val_ids.append(sample_id)
            else:
                train_ids.append(sample_id)
        if not train_ids:
            train_ids = available_ids[:-1]
        if not val_ids:
            val_ids = available_ids[-1:]

    output_dir.mkdir(parents=True, exist_ok=True)
    for file_name, ids in (
        (f"{train_name}.txt", train_ids),
        (f"{val_name}.txt", val_ids),
        (f"{all_name}.txt", available_ids),
    ):
        path = output_dir / file_name
        path.write_text("\n".join(ids) + "\n", encoding="utf-8")
        print(f"wrote {len(ids):4d} ids -> {path}")


def download_voc2012(destination: Path, url: str, archive_name: str | None) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    archive_path = destination / (archive_name or Path(url).name)
    if not archive_path.exists():
        print(f"downloading: {url}")
        urllib.request.urlretrieve(url, archive_path)
    else:
        print(f"archive already exists: {archive_path}")

    voc_root = destination / "VOCdevkit" / "VOC2012"
    if voc_root.exists():
        print(f"dataset already extracted: {voc_root}")
        return

    print(f"extracting: {archive_path}")
    with tarfile.open(archive_path, "r:*") as handle:
        handle.extractall(destination)
    print(f"ready: {voc_root}")


def copy_tree(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        target = dst / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            shutil.copy2(item, target)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare and diagnose VOC-style resources for this repo.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("prepare-dirs", help="Create the standard repo output/data directories.")

    check_parser = subparsers.add_parser("check", help="Inspect the current VOC layout and split usability.")
    check_parser.add_argument("--data-root", default="data/raw/VOCdevkit/VOC2012")
    check_parser.add_argument("--split-dir", default="data/splits")
    check_parser.add_argument("--split", default="train_available")
    check_parser.add_argument("--image-set", default="Main")
    check_parser.add_argument("--classes", nargs="+", default=["aeroplane"])

    split_parser = subparsers.add_parser("make-splits", help="Generate split files from the images actually present.")
    split_parser.add_argument("--data-root", default="data/raw/VOCdevkit/VOC2012")
    split_parser.add_argument("--output-dir", default="data/splits")
    split_parser.add_argument("--train-name", default="train_available")
    split_parser.add_argument("--val-name", default="val_available")
    split_parser.add_argument("--all-name", default="all_available")

    download_parser = subparsers.add_parser("download-voc2012", help="Download and extract the official VOC2012 trainval archive.")
    download_parser.add_argument("--dest", default="data/raw")
    download_parser.add_argument("--url", default=VOC2012_URL)
    download_parser.add_argument("--archive-name", default=None)

    copy_parser = subparsers.add_parser("copy-voc", help="Copy an existing VOC2012 directory into the repo.")
    copy_parser.add_argument("--src", required=True)
    copy_parser.add_argument("--dest", default="data/raw/VOCdevkit/VOC2012")

    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.command == "prepare-dirs":
        prepare_dirs()
        return 0

    if args.command == "check":
        split_dir = None if args.split_dir in ("", "none", "None") else resolve_repo_path(args.split_dir)
        report = inspect_voc_dataset(
            data_root=resolve_repo_path(args.data_root),
            classes=args.classes,
            split=args.split,
            image_set=args.image_set,
            split_dir=split_dir,
        )
        print_report(report)
        return 0 if report["usable_samples_in_split"] > 0 else 1

    if args.command == "make-splits":
        make_splits(
            data_root=resolve_repo_path(args.data_root),
            output_dir=resolve_repo_path(args.output_dir),
            train_name=args.train_name,
            val_name=args.val_name,
            all_name=args.all_name,
        )
        return 0

    if args.command == "download-voc2012":
        download_voc2012(
            destination=resolve_repo_path(args.dest),
            url=args.url,
            archive_name=args.archive_name,
        )
        return 0

    if args.command == "copy-voc":
        copy_tree(resolve_repo_path(args.src), resolve_repo_path(args.dest))
        print(f"copied to: {resolve_repo_path(args.dest)}")
        return 0

    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
