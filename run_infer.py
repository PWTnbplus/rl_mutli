from pathlib import Path
import argparse
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from rl_detection.config import finalize_runtime_config, load_runtime_config, set_nested
from rl_detection.inference.predict import run_inference


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference on one image.")
    parser.add_argument("--checkpoint", required=True, help="Path to a saved .pth checkpoint.")
    parser.add_argument("--image", required=True, help="Input image path.")
    parser.add_argument(
        "--config",
        action="append",
        default=[],
        help="Additional YAML config files applied after the defaults.",
    )
    parser.add_argument("--output-dir", default=None, help="Optional custom output directory.")
    parser.add_argument("--device", default=None, help="cuda / cpu / cuda:0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_runtime_config(args.config or None, mode="infer")
    if args.output_dir:
        set_nested(cfg, ("paths", "infer_outputs_root"), args.output_dir)
    if args.device:
        set_nested(cfg, ("run", "device"), args.device)
    cfg = finalize_runtime_config(cfg, mode="infer")

    result = run_inference(
        cfg=cfg,
        checkpoint_path=args.checkpoint,
        image_path=args.image,
    )
    print("inference complete")
    print(f"image: {result['annotated_image']}")
    print(f"predictions: {result['prediction_json']}")


if __name__ == "__main__":
    main()
