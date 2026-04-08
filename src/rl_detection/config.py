from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
from typing import Any, Iterable

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_FILES = [
    PROJECT_ROOT / "configs" / "default.yaml",
    PROJECT_ROOT / "configs" / "rl.yaml",
]


def deep_update(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = value
    return base


def read_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return data


def resolve_path(path_str: str | Path) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def set_nested(mapping: dict[str, Any], keys: Iterable[str], value: Any) -> None:
    keys = list(keys)
    cur = mapping
    for key in keys[:-1]:
        cur = cur.setdefault(key, {})
    cur[keys[-1]] = value


def _normalize_config(cfg: dict[str, Any], mode: str) -> dict[str, Any]:
    cfg = deepcopy(cfg)

    data = cfg.setdefault("data", {})
    run = cfg.setdefault("run", {})
    paths = cfg.setdefault("paths", {})
    model = cfg.setdefault("model", {})
    rl = cfg.setdefault("rl", {})
    infer = cfg.setdefault("infer", {})
    train = cfg.setdefault("train", {})
    replay = cfg.setdefault("replay", {})
    reward = cfg.setdefault("reward", {})
    loss = cfg.setdefault("loss", {})
    visualization = cfg.setdefault("visualization", {})

    run.setdefault("name", f"{mode}_baseline")
    run.setdefault("seed", 42)
    run.setdefault("device", "cuda")

    data.setdefault("root", "data/raw/VOCdevkit/VOC2012")
    data.setdefault("split_dir", "data/splits")
    data.setdefault("train_split", "train_available")
    data.setdefault("eval_split", "val_available")
    data.setdefault("image_set", "Main")
    data.setdefault("classes", ["aeroplane"])

    model.setdefault("image_size", 160)
    model.setdefault("stride", 16)
    model.setdefault("token_stride", 16)
    model.setdefault("code_dim", 320)
    model.setdefault("encoder_variant", "multiscale_pyramid_rvq")
    model.setdefault("encoder_low_stage", 3)
    model.setdefault("encoder_mid_stage", 8)
    model.setdefault("encoder_high_stage", 12)
    model.setdefault("encoder_low_channels", 24)
    model.setdefault("encoder_mid_channels", 48)
    model.setdefault("encoder_high_channels", 576)
    model.setdefault("encoder_multiscale_fusion", True)
    model.setdefault("encoder_skip_connections", True)
    model.setdefault("encoder_detail_enhance", True)
    model.setdefault("encoder_downsample_strategy", "fpn_target_stride")
    model.setdefault("encoder_low_weight", 0.40)
    model.setdefault("encoder_mid_weight", 0.85)
    model.setdefault("encoder_high_weight", 1.00)
    model.setdefault("encoder_skip_weight", 0.35)
    model.setdefault("encoder_detail_weight", 0.25)
    model.setdefault("encoder_low_detail_weight", 0.60)
    model.setdefault("encoder_mid_detail_weight", 1.00)
    model.setdefault("encoder_log_shapes", True)
    model.setdefault("rvq_levels", 5)
    model.setdefault("rvq_m", 384)
    model.setdefault("rvq_topk", 4)
    model.setdefault("codebook_bootstrap_images", 8)
    model.setdefault("codebook_bootstrap_tokens", 2048)
    model.setdefault("min_box_hw", 1e-3)
    model.setdefault("use_checkpoint", True)
    model.setdefault("alpha_blend", 0.9)

    rl.setdefault("move_actions", 4)
    rl.setdefault("his_actions", 8)
    rl.setdefault("subscale", 0.3)
    rl.setdefault("max_steps", 32)
    rl.setdefault("gamma", 0.9)
    rl.setdefault("stop_warmup_steps", 10_000)
    rl.setdefault("eps_start", 0.95)
    rl.setdefault("eps_end", 0.10)
    rl.setdefault("eps_decay_steps", 400_000)
    rl.setdefault("eps_burnin", 8_000)
    rl["action_k"] = int(model["rvq_levels"]) * int(model["rvq_topk"])
    rl["num_actions"] = int(rl["move_actions"]) + int(rl["action_k"]) + 1
    rl["stop_id"] = int(rl["num_actions"]) - 1

    train.setdefault("epochs", 30)
    train.setdefault("batch_size", 128)
    train.setdefault("accum_steps", 2)
    train.setdefault("lr", 5e-3)
    train.setdefault("memory_capacity", 40_000)
    train.setdefault("update_every", 2)
    train.setdefault("min_replay", 12_000)
    train.setdefault("images_per_iter", 4)
    train.setdefault("n_agents_per_image", 4)
    train.setdefault("target_momentum", 0.005)
    train.setdefault("target_warmup_steps", 10_000)
    train.setdefault("max_grad_norm", 5.0)
    train.setdefault("weight_decay", 5e-4)
    train.setdefault("optimizer", "sgd")
    train.setdefault("use_amp", True)
    train.setdefault("allow_tf32", True)
    train.setdefault("chunk_train_forward", 2)
    train.setdefault("table_fp16", True)
    train.setdefault("table_workers", 0 if os.name == "nt" else 6)
    train.setdefault("table_batch", 256)
    train.setdefault("save_every_epoch", True)

    replay.setdefault("per_alpha", 0.6)
    replay.setdefault("per_beta0", 0.4)
    replay.setdefault("per_beta_inc", 1.5e-6)
    replay.setdefault("per_eps", 1e-2)

    reward.setdefault("normalize_terms", True)
    reward.setdefault("normalization_scale", 0.35)
    reward.setdefault("reward_clip", 2.5)
    reward.setdefault("quality_iou_weight", 0.45)
    reward.setdefault("quality_diou_weight", 0.35)
    reward.setdefault("quality_cls_weight", 0.20)
    reward.setdefault("localization_iou_weight", 0.45)
    reward.setdefault("localization_diou_weight", 0.55)
    reward.setdefault("localization_quality_weight", 0.25)
    reward.setdefault("classification_gain_weight", 0.30)
    reward.setdefault("classification_correct_weight", 0.20)
    reward.setdefault("detection_success_reward", 1.10)
    reward.setdefault("detection_quality_bonus_weight", 0.75)
    reward.setdefault("false_positive_penalty", 0.80)
    reward.setdefault("miss_penalty", 0.95)
    reward.setdefault("action_step_penalty", 0.015)
    reward.setdefault("action_step_growth", 1.30)
    reward.setdefault("action_repeat_penalty", 0.03)
    reward.setdefault("action_idle_penalty", 0.04)
    reward.setdefault("action_oscillation_penalty", 0.03)
    reward.setdefault("boundary_penalty", 0.04)
    reward.setdefault("idle_iou_threshold", 0.002)
    reward.setdefault("boundary_eps", 0.002)
    reward.setdefault("success_cls_threshold", 0.40)
    reward.setdefault("tau_min", 0.2)
    reward.setdefault("tau_max", 0.7)
    reward.setdefault("tau_init", 0.3)
    reward.setdefault("cls_th", reward["success_cls_threshold"])

    loss.setdefault("lambda_bbox", 0.25)
    loss.setdefault("lambda_cls", 1.0)
    loss.setdefault("aux_box", 0.5)

    infer.setdefault("conf_th", 0.30)
    infer.setdefault("cls_th", reward["success_cls_threshold"])
    infer.setdefault("nms_iou", 0.5)
    infer.setdefault("max_boxes", 50)
    infer.setdefault("max_agents", 3)
    infer.setdefault("stop_on_low_conf", True)

    visualization.setdefault(
        "palette",
        ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"],
    )

    paths["project_root"] = str(PROJECT_ROOT)
    paths["checkpoints_root"] = str(resolve_path(paths.get("checkpoints_root", "checkpoints")))
    paths["logs_root"] = str(resolve_path(paths.get("logs_root", "logs")))
    paths["train_outputs_root"] = str(resolve_path(paths.get("train_outputs_root", "outputs/train_runs")))
    paths["infer_outputs_root"] = str(resolve_path(paths.get("infer_outputs_root", "outputs/infer_results")))
    paths["eval_outputs_root"] = str(resolve_path(paths.get("eval_outputs_root", "outputs/eval_results")))
    data["root"] = str(resolve_path(data["root"]))
    split_dir = data.get("split_dir")
    if split_dir in (None, "", False):
        data["split_dir"] = None
    else:
        data["split_dir"] = str(resolve_path(split_dir))

    return cfg


def finalize_runtime_config(cfg: dict[str, Any], mode: str = "train") -> dict[str, Any]:
    return _normalize_config(cfg, mode=mode)


def load_runtime_config(extra_files: list[str] | None = None, mode: str = "train") -> dict[str, Any]:
    config_files = list(DEFAULT_CONFIG_FILES)
    mode_path = PROJECT_ROOT / "configs" / f"{mode}.yaml"
    if mode_path.exists():
        config_files.append(mode_path)
    if extra_files:
        config_files.extend(Path(path) for path in extra_files)

    cfg: dict[str, Any] = {}
    for config_file in config_files:
        deep_update(cfg, read_yaml(config_file))
    return finalize_runtime_config(cfg, mode=mode)


def build_run_dirs(cfg: dict[str, Any], mode: str, ensure: bool = True) -> dict[str, Path]:
    mapping = {
        "train": Path(cfg["paths"]["train_outputs_root"]),
        "infer": Path(cfg["paths"]["infer_outputs_root"]),
        "eval": Path(cfg["paths"]["eval_outputs_root"]),
    }
    output_dir = mapping[mode] / cfg["run"]["name"]
    checkpoint_dir = Path(cfg["paths"]["checkpoints_root"]) / cfg["run"]["name"]
    log_dir = Path(cfg["paths"]["logs_root"]) / cfg["run"]["name"]
    dirs = {
        "output_dir": output_dir,
        "checkpoint_dir": checkpoint_dir,
        "log_dir": log_dir,
    }
    if ensure:
        for directory in dirs.values():
            directory.mkdir(parents=True, exist_ok=True)
    return dirs
