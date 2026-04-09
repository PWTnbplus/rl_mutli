from pathlib import Path
import argparse
import json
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
    parser.add_argument("--debug", action="store_true", help="Print inference debug information.")
    parser.add_argument(
        "--debug-low-thresholds",
        action="store_true",
        help="Use relaxed score/objectness thresholds for debugging.",
    )
    parser.add_argument("--conf-threshold", type=float, default=None, help="Override confidence threshold.")
    parser.add_argument("--class-threshold", type=float, default=None, help="Override class threshold.")
    parser.add_argument("--objectness-threshold", type=float, default=None, help="Override objectness threshold.")
    parser.add_argument("--score-threshold", type=float, default=None, help="Override final score threshold.")
    parser.add_argument("--nms-threshold", type=float, default=None, help="Override NMS IoU threshold.")
    parser.add_argument("--max-detections", type=int, default=None, help="Override maximum detections after NMS.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_runtime_config(args.config or None, mode="infer")
    if args.output_dir:
        set_nested(cfg, ("paths", "infer_outputs_root"), args.output_dir)
    if args.device:
        set_nested(cfg, ("run", "device"), args.device)
    if args.conf_threshold is not None:
        set_nested(cfg, ("evaluation", "confidence_threshold"), float(args.conf_threshold))
    if args.class_threshold is not None:
        set_nested(cfg, ("evaluation", "class_threshold"), float(args.class_threshold))
    if args.objectness_threshold is not None:
        set_nested(cfg, ("evaluation", "objectness_threshold"), float(args.objectness_threshold))
    if args.score_threshold is not None:
        set_nested(cfg, ("evaluation", "score_threshold"), float(args.score_threshold))
    if args.nms_threshold is not None:
        set_nested(cfg, ("evaluation", "nms_threshold"), float(args.nms_threshold))
    if args.max_detections is not None:
        set_nested(cfg, ("evaluation", "max_detections"), int(args.max_detections))
        set_nested(cfg, ("evaluation", "max_boxes"), int(args.max_detections))
    cfg = finalize_runtime_config(cfg, mode="infer")

    result = run_inference(
        cfg=cfg,
        checkpoint_path=args.checkpoint,
        image_path=args.image,
        debug=args.debug,
        debug_low_thresholds=args.debug_low_thresholds,
    )
    print("inference complete")
    print(f"image: {result['annotated_image']}")
    print(f"predictions: {result['prediction_json']}")
    if args.debug:
        print(json.dumps(result["debug"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
