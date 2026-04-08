from pathlib import Path
import argparse
import sys
import traceback

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from rl_detection.config import build_run_dirs, finalize_runtime_config, load_runtime_config, set_nested
from rl_detection.trainers.multi_agent import train
from rl_detection.utils import setup_run_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the multi-agent RL detector.")
    parser.add_argument(
        "--config",
        action="append",
        default=[],
        help="Additional YAML config files applied after the defaults.",
    )
    parser.add_argument("--data-root", type=str, default=None, help="VOC root directory.")
    parser.add_argument("--split-dir", type=str, default=None, help="Directory containing split .txt files.")
    parser.add_argument("--run-name", type=str, default=None, help="Output run name.")
    parser.add_argument("--device", type=str, default=None, help="cuda / cpu / cuda:0")
    return parser.parse_args()


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="backslashreplace")


def main() -> None:
    logger = None
    error_log_path = None
    try:
        _configure_stdio()
        args = parse_args()
        cfg = load_runtime_config(args.config or None, mode="train")
        if args.data_root:
            set_nested(cfg, ("data", "root"), args.data_root)
        if args.split_dir:
            set_nested(cfg, ("data", "split_dir"), args.split_dir)
        if args.run_name:
            set_nested(cfg, ("run", "name"), args.run_name)
        if args.device:
            set_nested(cfg, ("run", "device"), args.device)
        cfg = finalize_runtime_config(cfg, mode="train")

        run_dirs = build_run_dirs(cfg, mode="train", ensure=True)
        logger, info_log_path, error_log_path = setup_run_logger(run_dirs["log_dir"], "train")
        logger.info("train entry ready | config=%s", cfg)

        result = train(cfg, logger=logger)
        print("training complete")
        print(f"checkpoint: {result['best_checkpoint']}")
        print(f"log: {result['train_log']}")
        print(f"runtime log: {info_log_path}")
    except Exception:
        if logger:
            logger.exception("unhandled exception from run_train.py")
        if error_log_path:
            print(f"training failed; detailed traceback was written to: {error_log_path}", file=sys.stderr)
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
