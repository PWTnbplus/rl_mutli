from pathlib import Path
import argparse
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from rl_detection.config import finalize_runtime_config, load_runtime_config, set_nested
from rl_detection.inference.evaluate import evaluate_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on a VOC split.")
    parser.add_argument("--checkpoint", required=True, help="Path to a saved .pth checkpoint.")
    parser.add_argument("--split", default="val", help="Dataset split, e.g. val or trainval.")
    parser.add_argument(
        "--config",
        action="append",
        default=[],
        help="Additional YAML config files applied after the defaults.",
    )
    parser.add_argument("--data-root", default=None, help="VOC root directory.")
    parser.add_argument("--split-dir", default=None, help="Directory containing split .txt files.")
    parser.add_argument("--device", default=None, help="cuda / cpu / cuda:0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_runtime_config(args.config or None, mode="eval")
    if args.data_root:
        set_nested(cfg, ("data", "root"), args.data_root)
    if args.split_dir:
        set_nested(cfg, ("data", "split_dir"), args.split_dir)
    if args.device:
        set_nested(cfg, ("run", "device"), args.device)
    cfg = finalize_runtime_config(cfg, mode="eval")

    result = evaluate_split(
        cfg=cfg,
        checkpoint_path=args.checkpoint,
        split=args.split,
    )
    print("evaluation complete")
    print(f"summary: {result['summary_json']}")
    print(f"mean_iou: {result['summary']['mean_iou']:.4f}")
    print(f"precision@0.5: {result['summary']['precision_at_0_5']:.4f}")


if __name__ == "__main__":
    main()
