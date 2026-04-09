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
VOC2007_CLASS_NAMES = [
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
]
DEFAULT_AGENT_ROLES = [
    "global_context",
    "local_region",
    "class_focus",
    "box_refine",
    "policy_fusion",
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


def _merged_section(cfg: dict[str, Any], modern_key: str, legacy_key: str | None = None) -> dict[str, Any]:
    merged = deepcopy(cfg.get(modern_key, {}))
    if legacy_key:
        deep_update(merged, deepcopy(cfg.get(legacy_key, {})))
    return merged


def _setdefault_dict(mapping: dict[str, Any], key: str, value: dict[str, Any]) -> dict[str, Any]:
    current = mapping.setdefault(key, {})
    if not isinstance(current, dict):
        mapping[key] = {}
        current = mapping[key]
    deep_update(current, value)
    return current


def _normalize_config(cfg: dict[str, Any], mode: str) -> dict[str, Any]:
    cfg = deepcopy(cfg)

    project = _setdefault_dict(cfg, "project", {"name": "rl-object-detection"})
    run = _setdefault_dict(cfg, "run", {})
    paths = _setdefault_dict(cfg, "paths", {})

    dataset = _merged_section(cfg, "dataset", "data")
    training = _merged_section(cfg, "training", "train")
    encoder = _merged_section(cfg, "encoder")
    legacy_model = deepcopy(cfg.get("model", {}))
    deep_update(encoder, legacy_model)
    model = deepcopy(legacy_model)
    loss = _setdefault_dict(cfg, "loss", cfg.get("loss", {}))
    replay = _merged_section(cfg, "replay")
    reward = _merged_section(cfg, "reward")
    agents = _merged_section(cfg, "agents")
    logging_cfg = _merged_section(cfg, "logging")
    evaluation = _merged_section(cfg, "evaluation", "infer")
    visualization = _merged_section(cfg, "visualization")
    rl = _merged_section(cfg, "rl")

    run.setdefault("name", f"{mode}_baseline")
    run.setdefault("seed", int(training.get("seed", 42)))
    run.setdefault("device", "cuda")

    dataset.setdefault("type", "voc")
    dataset.setdefault("root", "data/raw/VOCdevkit/VOC2012")
    dataset.setdefault("split_dir", "data/splits")
    dataset.setdefault("train_split", "train_available")
    dataset.setdefault("val_split", dataset.get("eval_split", "val_available"))
    dataset.setdefault("eval_split", dataset["val_split"])
    dataset.setdefault("image_set", "Main")
    dataset.setdefault("multi_class", True)
    dataset.setdefault("class_names", dataset.get("classes", VOC2007_CLASS_NAMES))
    dataset["class_names"] = list(dataset["class_names"])
    dataset["num_classes"] = int(dataset.get("num_classes", len(dataset["class_names"])))
    if dataset["num_classes"] != len(dataset["class_names"]):
        dataset["num_classes"] = len(dataset["class_names"])
    dataset["class_to_idx"] = {name: idx for idx, name in enumerate(dataset["class_names"])}

    training.setdefault("seed", int(run["seed"]))
    training.setdefault("batch_size", 128)
    training.setdefault("epochs", 30)
    training.setdefault("optimizer", "sgd")
    training.setdefault("lr", 5e-3)
    training.setdefault("weight_decay", 5e-4)
    training.setdefault("scheduler", "cosine")
    training.setdefault("scheduler_min_lr", 1e-5)
    training.setdefault("num_workers", 0 if os.name == "nt" else 4)
    training.setdefault("accum_steps", 2)
    training.setdefault("memory_capacity", 40_000)
    training.setdefault("update_every", 2)
    training.setdefault("min_replay", 12_000)
    training.setdefault("images_per_iter", 4)
    training.setdefault("target_momentum", 0.005)
    training.setdefault("target_warmup_steps", 10_000)
    training.setdefault("max_grad_norm", 5.0)
    training.setdefault("use_amp", True)
    training.setdefault("allow_tf32", True)
    training.setdefault("chunk_train_forward", 2)
    training.setdefault("table_fp16", True)
    training.setdefault("table_workers", 0 if os.name == "nt" else 6)
    training.setdefault("table_batch", 256)
    training.setdefault("save_every_epoch", True)
    training.setdefault("augmentation", {"horizontal_flip": True, "color_jitter": False})

    encoder.setdefault("type", "multiscale_pyramid_rvq")
    encoder.setdefault("image_size", 160)
    encoder.setdefault("target_stride", int(encoder.get("token_stride", 16)))
    encoder.setdefault("token_stride", int(encoder["target_stride"]))
    encoder.setdefault("latent_dim", int(encoder.get("code_dim", 320)))
    encoder.setdefault("token_dim", int(encoder["latent_dim"]))
    encoder.setdefault("max_token_count", 144)
    encoder.setdefault("shared_latent", True)
    encoder.setdefault("token_reuse", True)
    encoder.setdefault("feature_reuse", True)
    encoder.setdefault("global_encoding_mode", "pooled+roi")
    encoder.setdefault("memory_efficient_mode", True)
    encoder.setdefault("encoder_low_stage", 3)
    encoder.setdefault("encoder_mid_stage", 8)
    encoder.setdefault("encoder_high_stage", 12)
    encoder.setdefault("encoder_low_channels", 24)
    encoder.setdefault("encoder_mid_channels", 48)
    encoder.setdefault("encoder_high_channels", 576)
    encoder.setdefault("multi_scale_fusion", bool(encoder.get("encoder_multiscale_fusion", True)))
    encoder.setdefault("skip_connections", bool(encoder.get("encoder_skip_connections", True)))
    encoder.setdefault("detail_enhance", bool(encoder.get("encoder_detail_enhance", True)))
    encoder.setdefault("low_weight", float(encoder.get("encoder_low_weight", 0.40)))
    encoder.setdefault("mid_weight", float(encoder.get("encoder_mid_weight", 0.85)))
    encoder.setdefault("high_weight", float(encoder.get("encoder_high_weight", 1.00)))
    encoder.setdefault("skip_weight", float(encoder.get("encoder_skip_weight", 0.35)))
    encoder.setdefault("detail_weight", float(encoder.get("encoder_detail_weight", 0.25)))
    encoder.setdefault("low_detail_weight", float(encoder.get("encoder_low_detail_weight", 0.60)))
    encoder.setdefault("mid_detail_weight", float(encoder.get("encoder_mid_detail_weight", 1.00)))
    encoder.setdefault("log_shapes", bool(encoder.get("encoder_log_shapes", False)))
    encoder.setdefault("rvq_levels", 5)
    encoder.setdefault("codebook_size", int(encoder.get("rvq_m", 384)))
    encoder.setdefault("rvq_topk", 4)
    encoder.setdefault("codebook_bootstrap_images", 8)
    encoder.setdefault("codebook_bootstrap_tokens", 2048)
    encoder.setdefault("quantization", True)
    encoder.setdefault("min_box_hw", float(encoder.get("min_box_hw", 1e-3)))

    model.setdefault("hidden_dim", 256)
    model.setdefault("fusion_dim", 192)
    model.setdefault("message_dim", 64)
    model.setdefault("class_embedding_dim", 32)
    model.setdefault("role_embedding_dim", 16)
    model.setdefault("class_presence_dim", 64)
    model.setdefault("peer_message_dim", int(model["message_dim"]))
    model.setdefault("alpha_blend", float(model.get("alpha_blend", 0.9)))
    model.setdefault("use_checkpoint", bool(model.get("use_checkpoint", True)))
    model.setdefault("presence_teacher_blend", 0.20)

    agents.setdefault("num_agents", len(agents.get("agent_roles", DEFAULT_AGENT_ROLES)) or len(DEFAULT_AGENT_ROLES))
    agents.setdefault("agent_roles", agents.get("roles", DEFAULT_AGENT_ROLES))
    agents["agent_roles"] = list(agents["agent_roles"])
    agents["num_agents"] = int(agents.get("num_agents", len(agents["agent_roles"])))
    if agents["num_agents"] != len(agents["agent_roles"]):
        agents["num_agents"] = len(agents["agent_roles"])
    agents.setdefault("collaboration_mode", "gated_mean")
    agents.setdefault("communication_steps", 1)
    agents.setdefault("policy_temperature", 1.0)
    agents.setdefault("history_actions", int(rl.get("his_actions", 8)))
    agents.setdefault("exploration_start", float(rl.get("eps_start", 0.95)))
    agents.setdefault("exploration_end", float(rl.get("eps_end", 0.10)))
    agents.setdefault("exploration_decay_steps", int(rl.get("eps_decay_steps", 400_000)))
    agents.setdefault("exploration_burnin", int(rl.get("eps_burnin", 8_000)))
    agents.setdefault("shared_state_dim", int(encoder["token_dim"]))
    agents.setdefault("local_state_dim", int(encoder["token_dim"]))
    agents.setdefault("collaboration_weight", 0.20)
    agents.setdefault("update_schedule", {})
    agents.setdefault("idle_update_scale", 0.35)
    agents.setdefault("redundancy_iou_threshold", 0.65)
    agents.setdefault("target_selection", "coverage_first")
    agents.setdefault("role_reward_weights", {})
    default_role_schedule = {
        "global_context": 2,
        "local_region": 1,
        "class_focus": 2,
        "box_refine": 1,
        "policy_fusion": 1,
    }
    default_role_rewards = {
        "global_context": {"localization": 0.9, "classification": 1.2, "detection": 1.0, "collaboration": 1.3},
        "local_region": {"localization": 1.2, "classification": 0.8, "detection": 1.0, "collaboration": 0.8},
        "class_focus": {"localization": 0.8, "classification": 1.4, "detection": 1.0, "collaboration": 1.0},
        "box_refine": {"localization": 1.4, "classification": 0.8, "detection": 1.1, "collaboration": 0.9},
        "policy_fusion": {"localization": 1.0, "classification": 1.0, "detection": 1.3, "collaboration": 1.2},
    }
    for role_name in agents["agent_roles"]:
        agents["update_schedule"].setdefault(role_name, default_role_schedule.get(role_name, 1))
        agents["role_reward_weights"].setdefault(role_name, default_role_rewards.get(role_name, default_role_rewards["policy_fusion"]))

    rl.setdefault("move_actions", 4)
    rl.setdefault("subscale", 0.3)
    rl.setdefault("max_steps", 32)
    rl.setdefault("gamma", 0.9)
    rl.setdefault("stop_warmup_steps", 10_000)
    rl.setdefault("his_actions", int(agents["history_actions"]))
    rl.setdefault("eps_start", float(agents["exploration_start"]))
    rl.setdefault("eps_end", float(agents["exploration_end"]))
    rl.setdefault("eps_decay_steps", int(agents["exploration_decay_steps"]))
    rl.setdefault("eps_burnin", int(agents["exploration_burnin"]))
    rl["action_k"] = int(encoder["rvq_levels"]) * int(encoder["rvq_topk"])
    rl["num_actions"] = int(rl["move_actions"]) + int(rl["action_k"]) + 1
    rl["stop_id"] = int(rl["num_actions"]) - 1

    replay.setdefault("per_alpha", 0.6)
    replay.setdefault("per_beta0", 0.4)
    replay.setdefault("per_beta_inc", 1.5e-6)
    replay.setdefault("per_eps", 1e-2)

    reward.setdefault("class_aware", True)
    reward.setdefault("normalize_terms", True)
    reward.setdefault("normalization_scale", 0.35)
    reward.setdefault("reward_clip", 2.5)
    reward.setdefault("quality_iou_weight", 0.45)
    reward.setdefault("quality_diou_weight", 0.35)
    reward.setdefault("quality_cls_weight", 0.20)
    reward.setdefault("quality_obj_weight", 0.20)
    reward.setdefault("localization_iou_weight", 0.45)
    reward.setdefault("localization_diou_weight", 0.55)
    reward.setdefault("localization_quality_weight", 0.25)
    reward.setdefault("classification_gain_weight", 0.30)
    reward.setdefault("classification_correct_weight", 0.20)
    reward.setdefault("classification_margin_weight", 0.12)
    reward.setdefault("objectness_gain_weight", 0.18)
    reward.setdefault("category_consistency_gain_weight", 0.18)
    reward.setdefault("presence_gain_weight", 0.10)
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
    reward.setdefault("collaboration_consistency_weight", 0.12)
    reward.setdefault("redundancy_penalty", 0.10)
    reward.setdefault("idle_iou_threshold", 0.002)
    reward.setdefault("boundary_eps", 0.002)
    reward.setdefault("success_cls_threshold", 0.40)
    reward.setdefault("success_obj_threshold", 0.40)
    reward.setdefault("tau_min", 0.2)
    reward.setdefault("tau_max", 0.7)
    reward.setdefault("tau_init", 0.3)

    loss.setdefault("lambda_bbox", loss.get("box_weight", 0.25))
    loss.setdefault("lambda_cls", loss.get("cls_weight", 1.0))
    loss.setdefault("lambda_obj", loss.get("objectness_weight", 0.35))
    loss.setdefault("lambda_comm", loss.get("communication_weight", 0.10))
    loss.setdefault("lambda_presence", 0.15)
    loss.setdefault("lambda_consistency", 0.20)
    loss.setdefault("lambda_collab_aux", 0.05)
    loss.setdefault("aux_box", 0.5)
    loss.setdefault("objectness_weight", loss["lambda_obj"])
    loss.setdefault("box_weight", loss["lambda_bbox"])
    loss.setdefault("cls_weight", loss["lambda_cls"])

    logging_cfg.setdefault("level", "normal")
    logging_cfg.setdefault("log_memory", True)
    logging_cfg.setdefault("log_shapes", False)
    logging_cfg.setdefault("console_interval", 1)
    logging_cfg.setdefault("shape_trace_interval", 1)

    evaluation.setdefault("confidence_threshold", float(evaluation.get("conf_th", 0.25)))
    evaluation.setdefault("class_threshold", float(evaluation.get("cls_th", 0.25)))
    evaluation.setdefault("objectness_threshold", float(evaluation.get("obj_th", 0.05)))
    evaluation.setdefault("score_threshold", float(evaluation.get("score_th", 0.05)))
    evaluation.setdefault("presence_threshold", float(evaluation.get("presence_th", 0.05)))
    evaluation.setdefault("category_threshold", float(evaluation.get("category_th", 0.10)))
    evaluation.setdefault("nms_threshold", float(evaluation.get("nms_iou", 0.5)))
    evaluation.setdefault("max_boxes", 50)
    evaluation.setdefault("max_detections", int(evaluation.get("max_boxes", 50)))
    evaluation["max_boxes"] = int(evaluation.get("max_boxes", evaluation["max_detections"]))
    evaluation["max_detections"] = int(evaluation.get("max_detections", evaluation["max_boxes"]))
    evaluation.setdefault("max_agents", int(agents["num_agents"]))
    evaluation.setdefault("stop_on_low_conf", True)
    evaluation.setdefault("force_finalize_on_max_steps", True)
    evaluation.setdefault("retry_with_relaxed_thresholds_when_empty", True)
    evaluation.setdefault("debug_topk", 5)
    evaluation.setdefault(
        "debug_low_thresholds",
        {
            "confidence_threshold": 0.05,
            "class_threshold": 0.05,
            "objectness_threshold": 0.01,
            "score_threshold": 0.01,
            "presence_threshold": 0.01,
            "category_threshold": 0.01,
        },
    )
    evaluation.setdefault("metric", "voc2007_map50")
    evaluation.setdefault("iou_threshold", 0.5)
    evaluation.setdefault("use_11_point", True)
    evaluation.setdefault("save_visualizations", True)

    visualization.setdefault(
        "palette",
        ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"],
    )

    paths["project_root"] = str(PROJECT_ROOT)
    paths["checkpoints_root"] = str(resolve_path(paths.get("checkpoints_root", "checkpoints")))
    paths["logs_root"] = str(resolve_path(paths.get("logs_root", "logs")))
    paths["train_outputs_root"] = str(resolve_path(paths.get("train_outputs_root", "outputs/train_runs")))
    paths["infer_outputs_root"] = str(resolve_path(paths.get("infer_outputs_root", "outputs/infer_results")))
    paths["eval_outputs_root"] = str(resolve_path(paths.get("eval_outputs_root", "outputs/eval_results")))
    dataset["root"] = str(resolve_path(dataset["root"]))
    split_dir = dataset.get("split_dir")
    if split_dir in (None, "", False):
        dataset["split_dir"] = None
    else:
        dataset["split_dir"] = str(resolve_path(split_dir))

    data_alias = {
        "root": dataset["root"],
        "split_dir": dataset["split_dir"],
        "train_split": dataset["train_split"],
        "eval_split": dataset["eval_split"],
        "val_split": dataset["val_split"],
        "image_set": dataset["image_set"],
        "classes": list(dataset["class_names"]),
        "class_names": list(dataset["class_names"]),
        "num_classes": dataset["num_classes"],
        "multi_class": bool(dataset["multi_class"]),
        "type": dataset["type"],
    }
    model_alias = {
        "image_size": encoder["image_size"],
        "token_stride": encoder["token_stride"],
        "target_stride": encoder["target_stride"],
        "code_dim": encoder["token_dim"],
        "latent_dim": encoder["latent_dim"],
        "rvq_levels": encoder["rvq_levels"],
        "rvq_m": encoder["codebook_size"],
        "rvq_topk": encoder["rvq_topk"],
        "encoder_low_stage": encoder["encoder_low_stage"],
        "encoder_mid_stage": encoder["encoder_mid_stage"],
        "encoder_high_stage": encoder["encoder_high_stage"],
        "encoder_low_channels": encoder["encoder_low_channels"],
        "encoder_mid_channels": encoder["encoder_mid_channels"],
        "encoder_high_channels": encoder["encoder_high_channels"],
        "encoder_multiscale_fusion": encoder["multi_scale_fusion"],
        "encoder_skip_connections": encoder["skip_connections"],
        "encoder_detail_enhance": encoder["detail_enhance"],
        "encoder_low_weight": encoder["low_weight"],
        "encoder_mid_weight": encoder["mid_weight"],
        "encoder_high_weight": encoder["high_weight"],
        "encoder_skip_weight": encoder["skip_weight"],
        "encoder_detail_weight": encoder["detail_weight"],
        "encoder_low_detail_weight": encoder["low_detail_weight"],
        "encoder_mid_detail_weight": encoder["mid_detail_weight"],
        "encoder_log_shapes": encoder["log_shapes"] or logging_cfg["log_shapes"],
        "codebook_bootstrap_images": encoder["codebook_bootstrap_images"],
        "codebook_bootstrap_tokens": encoder["codebook_bootstrap_tokens"],
        "min_box_hw": encoder["min_box_hw"],
        "alpha_blend": model["alpha_blend"],
        "use_checkpoint": model["use_checkpoint"],
        "hidden_dim": model["hidden_dim"],
        "fusion_dim": model["fusion_dim"],
        "message_dim": model["message_dim"],
        "class_embedding_dim": model["class_embedding_dim"],
        "role_embedding_dim": model["role_embedding_dim"],
        "class_presence_dim": model["class_presence_dim"],
        "shared_latent": encoder["shared_latent"],
        "token_reuse": encoder["token_reuse"],
        "feature_reuse": encoder["feature_reuse"],
        "global_encoding_mode": encoder["global_encoding_mode"],
        "memory_efficient_mode": encoder["memory_efficient_mode"],
        "max_token_count": encoder["max_token_count"],
    }
    infer_alias = {
        "conf_th": evaluation["confidence_threshold"],
        "cls_th": evaluation["class_threshold"],
        "obj_th": evaluation["objectness_threshold"],
        "score_th": evaluation["score_threshold"],
        "presence_th": evaluation["presence_threshold"],
        "category_th": evaluation["category_threshold"],
        "nms_iou": evaluation["nms_threshold"],
        "max_boxes": evaluation["max_boxes"],
        "max_detections": evaluation["max_detections"],
        "max_agents": evaluation["max_agents"],
        "stop_on_low_conf": evaluation["stop_on_low_conf"],
    }

    cfg["project"] = project
    cfg["run"] = run
    cfg["paths"] = paths
    cfg["dataset"] = dataset
    cfg["training"] = training
    cfg["encoder"] = encoder
    cfg["model"] = model_alias
    cfg["agents"] = agents
    cfg["reward"] = reward
    cfg["loss"] = loss
    cfg["logging"] = logging_cfg
    cfg["evaluation"] = evaluation
    cfg["visualization"] = visualization
    cfg["replay"] = replay
    cfg["rl"] = rl
    cfg["data"] = data_alias
    cfg["train"] = training
    cfg["infer"] = infer_alias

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
