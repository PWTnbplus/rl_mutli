from __future__ import annotations

import logging
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
from tqdm import tqdm

from ..agents import (
    denorm_to_pixels,
    init_pointer_from_box,
    iou_xyxy,
    move_box_norm,
    rectify_norm,
    replace_code_many_gpu,
    roi_gem_from_grid_gpu,
    step_pointer_move,
)
from ..config import build_run_dirs
from ..datasets import format_voc_diagnostic, inspect_voc_dataset, load_samples, run_voc_preflight
from ..encoders import build_encoder, build_token_table
from ..models import MultiAgentDQN
from ..utils import (
    TensorReplayCPU,
    amp_autocast_context,
    build_grad_scaler,
    format_seconds,
    resolve_runtime_device,
    write_json,
    write_yaml,
)
from .rewarding import compute_reward_terms


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def eps_by_step(step: int, cfg: dict) -> float:
    rl_cfg = cfg["rl"]
    if step < rl_cfg["eps_burnin"]:
        return 1.0
    progress = min(1.0, (step - rl_cfg["eps_burnin"]) / max(1, rl_cfg["eps_decay_steps"]))
    return float(rl_cfg["eps_start"] + (rl_cfg["eps_end"] - rl_cfg["eps_start"]) * progress)


def safe_actions(tensor: torch.Tensor, cfg: dict) -> torch.Tensor:
    return torch.clamp(tensor.long(), 0, int(cfg["rl"]["num_actions"]) - 1)


def safe_classes(tensor: torch.Tensor, n_classes: int) -> torch.Tensor:
    return torch.remainder(tensor.long(), n_classes)


def pixels_to_norm(boxes_pix: torch.Tensor, widths: torch.Tensor, heights: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        [boxes_pix[:, 0] / widths, boxes_pix[:, 1] / widths, boxes_pix[:, 2] / heights, boxes_pix[:, 3] / heights],
        dim=1,
    ).clamp(0, 1)


def _build_model(cfg: dict, n_classes: int, n_roles: int) -> MultiAgentDQN:
    return MultiAgentDQN(
        feat_dim=int(cfg["encoder"]["token_dim"]),
        global_dim=int(cfg["encoder"]["token_dim"]),
        n_classes=n_classes,
        n_roles=n_roles,
        n_actions=int(cfg["rl"]["num_actions"]),
        action_k=int(cfg["rl"]["action_k"]),
        move_actions=int(cfg["rl"]["move_actions"]),
        his_actions=int(cfg["rl"]["his_actions"]),
        use_checkpoint=bool(cfg["model"]["use_checkpoint"]),
        hidden_dim=int(cfg["model"]["hidden_dim"]),
        fusion_dim=int(cfg["model"]["fusion_dim"]),
        message_dim=int(cfg["model"]["message_dim"]),
        class_embedding_dim=int(cfg["model"]["class_embedding_dim"]),
        role_embedding_dim=int(cfg["model"]["role_embedding_dim"]),
        class_presence_dim=int(cfg["model"]["class_presence_dim"]),
        presence_teacher_blend=float(cfg["model"].get("presence_teacher_blend", 0.20)),
    )


def _build_optimizer(cfg: dict, model: torch.nn.Module) -> torch.optim.Optimizer:
    optimizer_name = str(cfg["training"]["optimizer"]).lower()
    if optimizer_name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=float(cfg["training"]["lr"]),
            weight_decay=float(cfg["training"]["weight_decay"]),
        )
    return torch.optim.SGD(
        model.parameters(),
        lr=float(cfg["training"]["lr"]),
        momentum=0.9,
        nesterov=True,
        weight_decay=float(cfg["training"]["weight_decay"]),
    )


def _build_scheduler(cfg: dict, optimizer: torch.optim.Optimizer):
    scheduler_name = str(cfg["training"]["scheduler"]).lower()
    if scheduler_name == "none":
        return None
    if scheduler_name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, int(cfg["training"]["epochs"])),
            eta_min=float(cfg["training"]["scheduler_min_lr"]),
        )
    return None


def _save_checkpoint(
    path: Path,
    epoch: int,
    metric: float,
    model: torch.nn.Module,
    target: torch.nn.Module,
    encoder: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    cfg: dict,
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "metric": metric,
            "model_state": model.state_dict(),
            "target_state": target.state_dict(),
            "encoder_state": encoder.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "config": cfg,
        },
        path,
    )


def _should_log_progress(index: int, total: int, cfg: dict) -> bool:
    interval = max(1, int(cfg["logging"]["console_interval"]))
    if total <= 0:
        return False
    if index in (1, total):
        return True
    return (index % interval) == 0


def _pooled_from_grid(z_grid: torch.Tensor) -> torch.Tensor:
    return F.adaptive_avg_pool2d(z_grid.float(), output_size=1).flatten(1)


def _box_area(box: list[int]) -> float:
    return float(max(0.0, box[1] - box[0]) * max(0.0, box[3] - box[2]))


def _center_bias(box: list[int], size: tuple[int, int]) -> float:
    width, height = size
    cx = 0.5 * (box[0] + box[1])
    cy = 0.5 * (box[2] + box[3])
    return abs(cx - width * 0.5) + abs(cy - height * 0.5)


def _assign_targets_to_image(sample: dict, roles: list[str]) -> list[dict]:
    entries = [
        {
            "cls_id": int(cls_id),
            "box": list(box),
            "area": _box_area(box),
            "center_bias": _center_bias(box, sample["size"]),
        }
        for cls_id, box in sample["gts"]
    ]
    if not entries:
        return []

    by_area_desc = sorted(entries, key=lambda item: item["area"], reverse=True)
    by_area_asc = sorted(entries, key=lambda item: item["area"])
    by_center = sorted(entries, key=lambda item: item["center_bias"])
    coverage = []
    seen_classes: set[int] = set()
    for entry in by_area_desc:
        if entry["cls_id"] not in seen_classes:
            coverage.append(entry)
            seen_classes.add(entry["cls_id"])
    cycle_pool = coverage + [entry for entry in by_area_desc if entry not in coverage]
    assignments = []
    for role_index, role_name in enumerate(roles):
        if role_name == "global_context":
            choice = by_area_desc[0]
        elif role_name == "local_region":
            choice = by_area_asc[0]
        elif role_name == "class_focus":
            choice = coverage[role_index % len(coverage)]
        elif role_name == "box_refine":
            choice = by_center[0]
        elif role_name == "policy_fusion":
            choice = by_area_desc[min(1, len(by_area_desc) - 1)]
        else:
            choice = cycle_pool[role_index % len(cycle_pool)]
        assignments.append({"role": role_name, "cls_id": choice["cls_id"], "box": choice["box"]})
    return assignments


def _gather_batch_targets(pack: list[dict], roles: list[str], n_classes: int, device: torch.device) -> dict[str, torch.Tensor]:
    class_ids = []
    target_boxes = []
    role_ids = []
    class_presence = []
    for sample in pack:
        assignments = _assign_targets_to_image(sample, roles)
        if not assignments:
            continue
        class_presence.append(torch.tensor(sample["multi_hot_labels"], dtype=torch.float32))
        for role_index, target in enumerate(assignments):
            class_ids.append(target["cls_id"])
            target_boxes.append(target["box"])
            role_ids.append(role_index)
    if not target_boxes:
        raise RuntimeError("batch target assignment failed because no GT targets were available.")
    return {
        "class_ids": safe_classes(torch.tensor(class_ids, dtype=torch.long, device=device), n_classes),
        "target_boxes": torch.tensor(target_boxes, dtype=torch.float32, device=device),
        "role_ids": torch.tensor(role_ids, dtype=torch.long, device=device),
        "class_presence": torch.stack(class_presence, dim=0).to(device=device),
    }


def _peer_context(
    *,
    agent_messages: torch.Tensor,
    boxes_norm: torch.Tensor,
    image_ids: torch.Tensor,
    class_ids: torch.Tensor,
    role_ids: torch.Tensor,
    selected: torch.Tensor,
    redundancy_iou_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    msg_dim = agent_messages.size(1)
    device = agent_messages.device
    peer_message = torch.zeros((selected.numel(), msg_dim), device=device, dtype=agent_messages.dtype)
    peer_overlap = torch.zeros((selected.numel(),), device=device, dtype=torch.float32)
    for local_index, global_index in enumerate(selected.tolist()):
        same_image = image_ids == int(image_ids[global_index].item())
        others = same_image.clone()
        others[global_index] = False
        if others.any():
            overlap_all = iou_xyxy(
                boxes_norm[global_index].unsqueeze(0).repeat(int(others.sum().item()), 1),
                boxes_norm[others],
            ).float()
            weights = torch.ones_like(overlap_all, dtype=torch.float32)
            weights = weights + 0.75 * class_ids[others].eq(int(class_ids[global_index].item())).float()
            weights = weights + 0.50 * overlap_all.clamp(0.0, 1.0)
            weights = weights - 0.20 * role_ids[others].eq(int(role_ids[global_index].item())).float()
            weights = weights.clamp_min(0.10)
            weights = weights / weights.sum().clamp_min(1e-6)
            peer_message[local_index] = (agent_messages[others] * weights.unsqueeze(1).to(agent_messages.dtype)).sum(dim=0)
        same_class = others & class_ids.eq(int(class_ids[global_index].item()))
        if same_class.any():
            cur_box = boxes_norm[global_index].unsqueeze(0).repeat(int(same_class.sum().item()), 1)
            overlap = iou_xyxy(cur_box, boxes_norm[same_class]).float().max()
            if float(overlap.item()) >= redundancy_iou_threshold:
                peer_overlap[local_index] = overlap
    return peer_message, peer_overlap


def _role_update_weights(role_ids: torch.Tensor, update_index: int, cfg: dict) -> torch.Tensor:
    weights = torch.ones_like(role_ids, dtype=torch.float32)
    idle_scale = float(cfg["agents"]["idle_update_scale"])
    for role_index, role_name in enumerate(cfg["agents"]["agent_roles"]):
        mask = role_ids == role_index
        if not mask.any():
            continue
        frequency = max(1, int(cfg["agents"]["update_schedule"].get(role_name, 1)))
        if update_index % frequency != 0:
            weights[mask] = idle_scale
    return weights


def _detach_to_match(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return source.detach().to(device=target.device, dtype=target.dtype)


def _parameter_counts(module: torch.nn.Module) -> dict[str, int]:
    total = sum(parameter.numel() for parameter in module.parameters())
    trainable = sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}


def _parameter_counts_for_names(module: torch.nn.Module, names: tuple[str, ...]) -> dict[str, int]:
    total = 0
    trainable = 0
    for name, parameter in module.named_parameters():
        if any(name == prefix or name.startswith(f"{prefix}.") for prefix in names):
            total += parameter.numel()
            if parameter.requires_grad:
                trainable += parameter.numel()
    return {"total": int(total), "trainable": int(trainable)}


def _format_param_m(value: int) -> str:
    return f"{value / 1_000_000:.2f} M"


def _estimate_model_flops(
    *,
    encoder: torch.nn.Module,
    model: MultiAgentDQN,
    cfg: dict,
    device: torch.device,
    amp_enabled: bool,
) -> int | None:
    try:
        from torch.profiler import ProfilerActivity, profile
    except Exception:
        return None

    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    encoder_training = encoder.training
    model_training = model.training
    use_checkpoint = bool(getattr(model, "use_checkpoint", False))
    model.use_checkpoint = False
    encoder.eval()
    model.eval()
    try:
        image_size = int(cfg["encoder"]["image_size"])
        num_classes = int(cfg["dataset"]["num_classes"])
        his_actions = int(cfg["rl"]["his_actions"])
        num_actions = int(cfg["rl"]["num_actions"])
        message_dim = int(cfg["model"]["message_dim"])
        dummy_x = torch.zeros((1, 3, image_size, image_size), device=device, dtype=torch.float32)
        dummy_box = torch.tensor([[0.0, 1.0, 0.0, 1.0]], device=device, dtype=torch.float32)
        dummy_cls = torch.zeros((1,), device=device, dtype=torch.long)
        dummy_role = torch.zeros((1,), device=device, dtype=torch.long)
        dummy_presence = torch.zeros((1, num_classes), device=device, dtype=torch.float32)
        dummy_presence[:, 0] = 1.0
        dummy_peer = torch.zeros((1, message_dim), device=device, dtype=torch.float32)
        dummy_hist = F.one_hot(
            torch.zeros((1, his_actions), device=device, dtype=torch.long),
            num_classes=num_actions,
        ).reshape(1, -1).float()

        with profile(activities=activities, with_flops=True) as prof:
            with torch.no_grad():
                with amp_autocast_context(use_amp=amp_enabled, device_type=device.type):
                    z_grid, _, _ = encoder(dummy_x)
                    global_feat = _pooled_from_grid(z_grid)
                    feat_roi = roi_gem_from_grid_gpu(z_grid, dummy_box)
                    model(
                        feat_roi,
                        global_feat,
                        dummy_hist,
                        dummy_cls,
                        dummy_role,
                        dummy_box,
                        dummy_presence,
                        dummy_peer,
                    )
        total_flops = int(sum(int(getattr(event, "flops", 0) or 0) for event in prof.key_averages()))
        return total_flops if total_flops > 0 else None
    except Exception:
        return None
    finally:
        model.use_checkpoint = use_checkpoint
        encoder.train(encoder_training)
        model.train(model_training)


def _gpu_mem_snapshot(device: torch.device) -> dict[str, float | str]:
    if device.type != "cuda":
        return {"label": "cpu", "allocated_gb": 0.0, "reserved_gb": 0.0, "peak_gb": 0.0}
    allocated = torch.cuda.memory_allocated(device) / (1024 ** 3)
    reserved = torch.cuda.memory_reserved(device) / (1024 ** 3)
    peak = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    return {
        "label": f"{allocated:.2f}/{reserved:.2f}/{peak:.2f}G",
        "allocated_gb": allocated,
        "reserved_gb": reserved,
        "peak_gb": peak,
    }


def _format_mem(device: torch.device) -> str:
    return str(_gpu_mem_snapshot(device)["label"])


def _build_progress_postfix(level: str, metrics: dict[str, float | int | str]) -> dict[str, str]:
    if level == "brief":
        keys = ("lr", "loss", "reward", "classes", "mem")
    elif level == "debug":
        keys = ("lr", "loss", "cls", "box", "obj", "pres", "cons", "reward", "iou_r", "fp_pen", "collab", "classes", "mem")
    else:
        keys = ("lr", "loss", "cls", "box", "pres", "cons", "reward", "iou_r", "fp_pen", "classes", "mem")
    return {key: str(metrics[key]) for key in keys if key in metrics}


def train(cfg: dict, logger: logging.Logger | None = None) -> dict:
    stage = "initializing"
    train_start = time.time()
    try:
        seed_everything(int(cfg["run"]["seed"]))
        runtime = resolve_runtime_device(
            cfg["run"]["device"],
            enable_amp=bool(cfg["training"]["use_amp"]),
            logger=logger,
            context="training",
        )
        device = runtime["device"]
        use_cuda = runtime["use_cuda"]
        amp_enabled = runtime["use_amp"]
        use_pin_memory = runtime["use_pin_memory"]

        if bool(cfg["training"]["allow_tf32"]) and use_cuda:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
        cudnn.benchmark = use_cuda

        run_dirs = build_run_dirs(cfg, mode="train", ensure=True)
        write_yaml(run_dirs["output_dir"] / "config.snapshot.yaml", cfg)

        if logger:
            logger.info(
                "training started | run=%s | device=%s | requested_device=%s | use_cuda=%s | use_amp=%s | pin_memory=%s | dataset=%s | train_split=%s | classes=%d",
                cfg["run"]["name"],
                device,
                runtime["requested_device"],
                use_cuda,
                amp_enabled,
                use_pin_memory,
                cfg["dataset"]["type"],
                cfg["dataset"]["train_split"],
                cfg["dataset"]["num_classes"],
            )

        stage = "dataset inspection"
        dataset_report = inspect_voc_dataset(
            data_root=cfg["dataset"]["root"],
            classes=list(cfg["dataset"]["class_names"]),
            split=cfg["dataset"]["train_split"],
            image_set=cfg["dataset"]["image_set"],
            split_dir=cfg["dataset"].get("split_dir"),
        )
        preflight = run_voc_preflight(
            data_root=cfg["dataset"]["root"],
            classes=list(cfg["dataset"]["class_names"]),
            split=cfg["dataset"]["train_split"],
            image_set=cfg["dataset"]["image_set"],
            split_dir=cfg["dataset"].get("split_dir"),
            decode_limit=8,
            report=dataset_report,
        )
        if logger:
            logger.info(
                "dataset summary | split_ids=%d | paired_ids=%d | usable=%d | missing_images=%d | missing_annotations=%d | split_file=%s",
                dataset_report["split_ids"],
                dataset_report["paired_ids_in_split"],
                dataset_report["usable_samples_in_split"],
                dataset_report["missing_images_in_split"],
                dataset_report["missing_annotations_in_split"],
                dataset_report["split_file"],
            )
            for warning in preflight["warnings"]:
                logger.warning("dataset precheck warning | %s", warning)
            for issue in preflight["issues"]:
                logger.error("dataset precheck issue | %s", issue)
        if not preflight["ok"]:
            lines = [format_voc_diagnostic(dataset_report, purpose="training"), "dataset precheck failed before training started."]
            lines.extend(f"- {issue}" for issue in preflight["issues"])
            raise RuntimeError("\n".join(lines))

        stage = "dataset loading"
        samples_all = load_samples(
            data_root=cfg["dataset"]["root"],
            classes=list(cfg["dataset"]["class_names"]),
            split=cfg["dataset"]["train_split"],
            image_set=cfg["dataset"]["image_set"],
            split_dir=cfg["dataset"].get("split_dir"),
            logger=logger,
        )
        samples = [sample for sample in samples_all if sample["num_objects"] > 0]
        if not samples:
            raise RuntimeError(format_voc_diagnostic(dataset_report, purpose="training"))

        stage = "encoder initialization"
        encoder = build_encoder(device=device, cfg=cfg, use_amp=amp_enabled)

        stage = "token table build"
        z_grid_cpu, idx_cpu, id_to_index, grid_hw, codebooks, samples = build_token_table(
            encoder=encoder,
            samples=samples,
            device=device,
            cfg=cfg,
            logger=logger,
            use_pin_memory=use_pin_memory,
        )
        codebooks_gpu = [codebook.to(device) for codebook in codebooks]

        n_classes = int(cfg["dataset"]["num_classes"])
        roles = list(cfg["agents"]["agent_roles"])
        n_roles = len(roles)
        widths_heights = torch.tensor([sample["size"] for sample in samples], dtype=torch.float32)
        image_class_presence = torch.tensor([sample["multi_hot_labels"] for sample in samples], dtype=torch.float32)

        stage = "model initialization"
        model = _build_model(cfg, n_classes=n_classes, n_roles=n_roles).to(device).train()
        target = _build_model(cfg, n_classes=n_classes, n_roles=n_roles).to(device).eval()
        target.load_state_dict(model.state_dict(), strict=True)
        encoder_params = _parameter_counts(encoder)
        model_params = _parameter_counts(model)
        head_params = _parameter_counts_for_names(
            model,
            (
                "global_presence_head",
                "collaboration_head",
                "proto_features",
                "classifier",
                "class_prototypes",
                "prototype_scale",
                "category_consistency_head",
                "message_head",
                "val_head",
                "adv_move",
                "adv_rep",
                "adv_stop",
                "reg_rep",
                "obj_head",
            ),
        )
        agent_params = {
            "total": max(0, model_params["total"] - head_params["total"]),
            "trainable": max(0, model_params["trainable"] - head_params["trainable"]),
        }
        total_params = {
            "total": int(encoder_params["total"] + model_params["total"]),
            "trainable": int(encoder_params["trainable"] + model_params["trainable"]),
        }
        flops = _estimate_model_flops(
            encoder=encoder,
            model=model,
            cfg=cfg,
            device=device,
            amp_enabled=amp_enabled,
        )

        optimizer = _build_optimizer(cfg, model)
        scheduler = _build_scheduler(cfg, optimizer)
        scaler = build_grad_scaler(use_amp=amp_enabled, device_type=device.type)
        optimizer.zero_grad(set_to_none=True)

        replay = TensorReplayCPU(
            capacity=int(cfg["training"]["memory_capacity"]),
            feat_dim=int(cfg["encoder"]["token_dim"]),
            global_dim=int(cfg["encoder"]["token_dim"]),
            class_dim=n_classes,
            his_actions=int(cfg["rl"]["his_actions"]),
            num_actions=int(cfg["rl"]["num_actions"]),
            message_dim=int(cfg["model"]["message_dim"]),
            per_alpha=float(cfg["replay"]["per_alpha"]),
            per_eps=float(cfg["replay"]["per_eps"]),
            pin_memory=use_pin_memory,
        )

        log = defaultdict(list)
        tau_iou = float(cfg["reward"]["tau_init"])
        global_step = 0
        update_index = 0
        best_metric = float("-inf")
        best_checkpoint = run_dirs["checkpoint_dir"] / "best.pth"
        last_checkpoint = run_dirs["checkpoint_dir"] / "last.pth"
        epochs = int(cfg["training"]["epochs"])
        images_per_iter = int(cfg["training"]["images_per_iter"])
        num_agents = int(cfg["agents"]["num_agents"])

        if logger:
            logger.info("Total Params: %s", _format_param_m(total_params["total"]))
            logger.info("Trainable Params: %s", _format_param_m(total_params["trainable"]))
            logger.info("Encoder Params: %s", _format_param_m(encoder_params["total"]))
            logger.info("Agent Params: %s", _format_param_m(agent_params["total"]))
            logger.info("Detection Head Params: %s", _format_param_m(head_params["total"]))
            logger.info(
                "model stats | encoder_trainable=%s | agent_trainable=%s | head_trainable=%s | flops=%s | memory=%s",
                _format_param_m(encoder_params["trainable"]),
                _format_param_m(agent_params["trainable"]),
                _format_param_m(head_params["trainable"]),
                f"{flops:,}" if flops is not None else "unavailable",
                _format_mem(device),
            )

        epoch_bar = tqdm(
            range(epochs),
            desc="Training epochs",
            total=epochs,
            ascii=True,
            dynamic_ncols=True,
            mininterval=0.5,
        )

        for epoch in epoch_bar:
            stage = f"epoch {epoch + 1}/{epochs} setup"
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            random.shuffle(samples)
            total_reward = 0.0
            step_count = 0
            loss_running = q_running = reg_running = cls_running = obj_running = comm_running = 0.0
            presence_running = consistency_running = collab_aux_running = 0.0
            loss_steps = 0
            miou_sum_epoch = 0.0
            miou_count_epoch = 0
            accum = 0
            reward_component_sums = defaultdict(float)
            behavior_counts = defaultdict(int)
            classes_per_batch_sum = 0.0
            quality_sum_epoch = 0.0
            objectness_sum_epoch = 0.0
            per_class_stop_hits = defaultdict(int)
            per_class_stop_total = defaultdict(int)

            batch_starts = range(0, len(samples), images_per_iter)
            num_batches = (len(samples) + images_per_iter - 1) // images_per_iter
            batch_bar = tqdm(
                batch_starts,
                desc=f"Epoch {epoch + 1}/{epochs}",
                total=num_batches,
                ascii=True,
                dynamic_ncols=True,
                leave=False,
                mininterval=0.5,
            )

            for batch_index, start_idx in enumerate(batch_bar, start=1):
                stage = f"epoch {epoch + 1}/{epochs} batch {batch_index}/{num_batches} rollout"
                pack = samples[start_idx : start_idx + images_per_iter]
                if not pack:
                    continue

                idxs_cpu = torch.tensor([id_to_index[item["id"]] for item in pack], dtype=torch.long)
                pack_count = idxs_cpu.numel()
                wh_pack = widths_heights.index_select(0, idxs_cpu)
                presence_pack = image_class_presence.index_select(0, idxs_cpu).to(device)
                img_w = wh_pack[:, 0].to(device)
                img_h = wh_pack[:, 1].to(device)

                assigned = _gather_batch_targets(pack, roles, n_classes, device)
                cls_ids = assigned["class_ids"]
                targets_pix = assigned["target_boxes"]
                role_ids = assigned["role_ids"]
                batch_class_presence = presence_pack
                classes_per_batch_sum += float(int(batch_class_presence.sum(dim=0).gt(0).sum().item()))

                batch_agents = pack_count * num_agents
                z_grid_batch = z_grid_cpu.index_select(0, idxs_cpu).to(device, non_blocking=True)
                idx_batch = idx_cpu.index_select(0, idxs_cpu).to(device, non_blocking=True).long()
                img_id_of_batch = torch.arange(pack_count, device=device, dtype=torch.long).repeat_interleave(num_agents)
                batch_w = img_w.repeat_interleave(num_agents)
                batch_h = img_h.repeat_interleave(num_agents)
                box_pix = torch.stack([torch.zeros(batch_agents, device=device), batch_w.clone(), torch.zeros(batch_agents, device=device), batch_h.clone()], dim=1)
                box_norm = torch.stack(
                    [torch.zeros(batch_agents, device=device), torch.ones(batch_agents, device=device), torch.zeros(batch_agents, device=device), torch.ones(batch_agents, device=device)],
                    dim=1,
                )
                hist_ids = torch.zeros(batch_agents, int(cfg["rl"]["his_actions"]), dtype=torch.long, device=device)
                alive = torch.ones(batch_agents, dtype=torch.bool, device=device)
                cx, cy = init_pointer_from_box(box_norm, grid_hw)
                gt_norm_all = pixels_to_norm(targets_pix, batch_w, batch_h).to(device)
                agent_messages = torch.zeros(batch_agents, int(cfg["model"]["message_dim"]), device=device)

                for step in range(int(cfg["rl"]["max_steps"])):
                    stage = f"epoch {epoch + 1}/{epochs} batch {batch_index}/{num_batches} rl-step {step + 1}"
                    if not alive.any():
                        break
                    selected = alive.nonzero(as_tuple=False).squeeze(1)
                    if selected.numel() == 0:
                        break

                    global_summary = _pooled_from_grid(z_grid_batch) if bool(cfg["encoder"]["shared_latent"]) else torch.zeros(
                        (pack_count, int(cfg["encoder"]["token_dim"])),
                        device=device,
                    )
                    peer_message_sel, _ = _peer_context(
                        agent_messages=agent_messages,
                        boxes_norm=box_norm,
                        image_ids=img_id_of_batch,
                        class_ids=cls_ids,
                        role_ids=role_ids,
                        selected=selected,
                        redundancy_iou_threshold=float(cfg["agents"]["redundancy_iou_threshold"]),
                    )

                    img_sel = img_id_of_batch.index_select(0, selected)
                    box_norm_sel = box_norm.index_select(0, selected)
                    box_pix_sel = box_pix.index_select(0, selected)
                    cls_sel = cls_ids.index_select(0, selected)
                    role_sel = role_ids.index_select(0, selected)
                    gt_pix_sel = targets_pix.index_select(0, selected)
                    gt_norm_sel = gt_norm_all.index_select(0, selected)
                    class_presence_sel = batch_class_presence.index_select(0, img_sel)
                    global_feat_sel = global_summary.index_select(0, img_sel)
                    z_grid_sel = z_grid_batch.index_select(0, img_sel)
                    feat_roi = roi_gem_from_grid_gpu(z_grid_sel, box_norm_sel)
                    hist_sel_ids = hist_ids.index_select(0, selected)
                    hist_sel_oh = F.one_hot(hist_sel_ids.long(), int(cfg["rl"]["num_actions"])).reshape(
                        -1,
                        int(cfg["rl"]["num_actions"]) * int(cfg["rl"]["his_actions"]),
                    ).float()

                    with amp_autocast_context(use_amp=amp_enabled, device_type=device.type):
                        q_all, reg_k, cls_logits, obj_logits, current_message, aux = model(
                            feat_roi,
                            global_feat_sel,
                            hist_sel_oh,
                            cls_sel,
                            role_sel,
                            box_norm_sel,
                            class_presence_sel,
                            peer_message_sel,
                        )

                    if global_step < int(cfg["rl"]["stop_warmup_steps"]):
                        q_all[:, -1] = q_all[:, -1] - 1e9

                    eps = eps_by_step(global_step, cfg)
                    q_policy = q_all / max(1e-3, float(cfg["agents"]["policy_temperature"]))
                    greedy = torch.argmax(q_policy, dim=1)
                    if eps >= 1.0:
                        upper = int(cfg["rl"]["num_actions"]) - (1 if global_step < int(cfg["rl"]["stop_warmup_steps"]) else 0)
                        actions = torch.randint(upper, (q_policy.size(0),), device=device)
                    else:
                        rand_mask = torch.rand(q_policy.size(0), device=device) < eps
                        upper = int(cfg["rl"]["num_actions"]) - (1 if global_step < int(cfg["rl"]["stop_warmup_steps"]) else 0)
                        rand_actions = torch.randint(upper, (q_policy.size(0),), device=device)
                        actions = torch.where(rand_mask, rand_actions, greedy)
                    actions = safe_actions(actions, cfg)

                    new_norm = box_norm_sel.clone()
                    move_mask = actions < int(cfg["rl"]["move_actions"])
                    if move_mask.any():
                        for move_id in range(int(cfg["rl"]["move_actions"])):
                            active = move_mask & (actions == move_id)
                            if not active.any():
                                continue
                            idx_move = selected[active]
                            moved = move_box_norm(
                                new_norm[active],
                                torch.tensor(move_id, device=device),
                                step=float(cfg["rl"]["subscale"]),
                                min_box_hw=float(cfg["encoder"]["min_box_hw"]),
                            )
                            new_norm[active] = moved
                            cx_new, cy_new = step_pointer_move(
                                cx.index_select(0, idx_move),
                                cy.index_select(0, idx_move),
                                torch.tensor(move_id, device=device),
                                moved,
                                grid_hw,
                            )
                            cx.index_copy_(0, idx_move, cx_new)
                            cy.index_copy_(0, idx_move, cy_new)

                    rep_mask = (actions >= int(cfg["rl"]["move_actions"])) & (actions < int(cfg["rl"]["stop_id"]))
                    if rep_mask.any():
                        rep_global = selected[rep_mask]
                        rep_actions = actions[rep_mask]
                        replace_code_many_gpu(
                            z_grid=z_grid_batch,
                            idx_levels=idx_batch,
                            codebooks=codebooks_gpu,
                            img_idx=img_sel[rep_mask],
                            cx=cx.index_select(0, rep_global),
                            cy=cy.index_select(0, rep_global),
                            actions=rep_actions,
                            move_actions=int(cfg["rl"]["move_actions"]),
                            rvq_levels=int(cfg["encoder"]["rvq_levels"]),
                            rvq_topk=int(cfg["encoder"]["rvq_topk"]),
                        )
                        picks = (rep_actions - int(cfg["rl"]["move_actions"])).clamp(0, int(cfg["rl"]["action_k"]) - 1)
                        reg_rows = reg_k[rep_mask]
                        reg_sel = reg_rows[torch.arange(picks.numel(), device=device), picks, :]
                        reg_sel = rectify_norm(reg_sel, min_box_hw=float(cfg["encoder"]["min_box_hw"]))
                        new_norm[rep_mask] = (
                            (1.0 - float(cfg["model"]["alpha_blend"])) * new_norm[rep_mask]
                            + float(cfg["model"]["alpha_blend"]) * reg_sel
                        )
                        cx_rep, cy_rep = init_pointer_from_box(new_norm[rep_mask], grid_hw)
                        cx.index_copy_(0, rep_global, cx_rep)
                        cy.index_copy_(0, rep_global, cy_rep)

                    new_pix = denorm_to_pixels(new_norm, batch_w.index_select(0, selected), batch_h.index_select(0, selected))
                    hist_next = torch.roll(hist_sel_ids, shifts=-1, dims=1)
                    hist_next[:, -1] = actions.long()

                    temp_messages = agent_messages.clone()
                    source_message = _detach_to_match(current_message, temp_messages)
                    temp_messages.index_copy_(0, selected, source_message)
                    temp_boxes = box_norm.clone()
                    temp_boxes.index_copy_(0, selected, new_norm.detach())
                    peer_message_next, peer_overlap_next = _peer_context(
                        agent_messages=temp_messages,
                        boxes_norm=temp_boxes,
                        image_ids=img_id_of_batch,
                        class_ids=cls_ids,
                        role_ids=role_ids,
                        selected=selected,
                        redundancy_iou_threshold=float(cfg["agents"]["redundancy_iou_threshold"]),
                    )
                    global_summary_next = _pooled_from_grid(z_grid_batch) if bool(cfg["encoder"]["shared_latent"]) else global_summary
                    global_feat_next = global_summary_next.index_select(0, img_sel)
                    feat_next = roi_gem_from_grid_gpu(z_grid_batch.index_select(0, img_sel), new_norm)
                    hist_next_oh = F.one_hot(hist_next.long(), int(cfg["rl"]["num_actions"])).reshape(
                        -1,
                        int(cfg["rl"]["num_actions"]) * int(cfg["rl"]["his_actions"]),
                    ).float()

                    with torch.no_grad():
                        with amp_autocast_context(use_amp=amp_enabled, device_type=device.type):
                            _, _, cls_logits_next, obj_logits_next, _, aux_next = model(
                                feat_next,
                                global_feat_next,
                                hist_next_oh,
                                cls_sel,
                                role_sel,
                                new_norm,
                                class_presence_sel,
                                peer_message_next,
                            )

                    p0 = torch.softmax(cls_logits.float(), dim=1)
                    p1 = torch.softmax(cls_logits_next.float(), dim=1)
                    presence0 = aux["presence_prob"].float().gather(1, cls_sel.unsqueeze(1)).squeeze(1)
                    presence1 = aux_next["presence_prob"].float().gather(1, cls_sel.unsqueeze(1)).squeeze(1)
                    cat_cons0 = torch.sigmoid(aux["category_consistency_logit"].view(-1).float())
                    cat_cons1 = torch.sigmoid(aux_next["category_consistency_logit"].view(-1).float())
                    reward_terms = compute_reward_terms(
                        cfg=cfg,
                        step=step,
                        actions=actions,
                        previous_actions=hist_sel_ids[:, -1].long(),
                        role_ids=role_sel,
                        box_norm_prev=box_norm_sel,
                        box_norm_next=new_norm,
                        box_pix_prev=box_pix_sel,
                        box_pix_next=new_pix,
                        gt_pix=gt_pix_sel,
                        p0=p0,
                        p1=p1,
                        obj0=obj_logits.float(),
                        obj1=obj_logits_next.float(),
                        cat_consistency0=cat_cons0,
                        cat_consistency1=cat_cons1,
                        presence0=presence0,
                        presence1=presence1,
                        cls_sel=cls_sel,
                        tau_iou=tau_iou,
                        terminal_step=step == int(cfg["rl"]["max_steps"]) - 1,
                        peer_message=peer_message_next,
                        current_message=current_message,
                        peer_overlap=peer_overlap_next,
                    )
                    reward_sel = reward_terms["total"]
                    stop_mask = reward_terms["stop_mask"]
                    success_mask = reward_terms["success_mask"]

                    hist_ids.index_copy_(0, selected, hist_next)
                    box_norm.index_copy_(0, selected, new_norm)
                    box_pix.index_copy_(0, selected, new_pix)
                    agent_messages.index_copy_(0, selected, source_message)

                    obj_target = (reward_terms["iou"].ge(tau_iou) & p1.argmax(dim=1).eq(cls_sel)).float().unsqueeze(1)
                    replay.add_batch(
                        feat=feat_roi.detach().cpu(),
                        feat_next=feat_next.detach().cpu(),
                        global_feat=global_feat_sel.detach().cpu(),
                        global_feat_next=global_feat_next.detach().cpu(),
                        hist_ids=hist_sel_ids.detach().cpu(),
                        cls=cls_sel.detach().cpu(),
                        role=role_sel.detach().cpu(),
                        box=box_norm_sel.detach().cpu(),
                        act=actions.detach().unsqueeze(1).cpu(),
                        rew=reward_sel.detach().unsqueeze(1).cpu(),
                        nbox=new_norm.detach().cpu(),
                        gtb=gt_norm_sel.detach().cpu(),
                        class_presence=class_presence_sel.detach().cpu(),
                        peer_message=peer_message_sel.detach().cpu(),
                        peer_message_next=peer_message_next.detach().cpu(),
                        obj_target=obj_target.detach().cpu(),
                    )

                    total_reward += float(reward_sel.sum().item())
                    step_count += int(reward_sel.numel())
                    global_step += int(reward_sel.numel())

                    for key in (
                        "localization",
                        "classification",
                        "collaboration",
                        "detection",
                        "fp_penalty",
                        "miss_penalty",
                        "action_penalty",
                        "redundancy_penalty",
                        "step_penalty",
                        "repeat_penalty",
                        "idle_penalty",
                        "oscillation_penalty",
                        "boundary_penalty",
                        "iou_reward",
                        "diou_reward",
                        "quality_reward",
                        "cls_gain_reward",
                        "cls_correct_reward",
                        "cls_margin_reward",
                        "obj_gain_reward",
                        "category_consistency_reward",
                        "presence_gain_reward",
                    ):
                        reward_component_sums[key] += float(reward_terms[key].sum().item())
                    quality_sum_epoch += float(reward_terms["quality"].sum().item())
                    objectness_sum_epoch += float(reward_terms["obj_prob"].sum().item())
                    behavior_counts["repeat"] += int(reward_terms["repeat_mask"].sum().item())
                    behavior_counts["idle"] += int(reward_terms["idle_mask"].sum().item())
                    behavior_counts["oscillation"] += int(reward_terms["oscillation_mask"].sum().item())
                    behavior_counts["boundary"] += int(reward_terms["boundary_mask"].sum().item())
                    behavior_counts["stop"] += int(stop_mask.sum().item())
                    behavior_counts["stop_success"] += int(success_mask.sum().item())
                    miou_sum_epoch += float(reward_terms["iou"][stop_mask].sum().item()) if stop_mask.any() else 0.0
                    miou_count_epoch += int(stop_mask.sum().item())

                    if stop_mask.any():
                        stop_classes = cls_sel[stop_mask].detach().cpu().tolist()
                        stop_hits = success_mask[stop_mask].detach().cpu().tolist()
                        for class_id, hit in zip(stop_classes, stop_hits):
                            per_class_stop_total[int(class_id)] += 1
                            per_class_stop_hits[int(class_id)] += int(bool(hit))
                        alive[selected[stop_mask]] = False

                    if step == int(cfg["rl"]["max_steps"]) - 1:
                        alive[selected] = False

                    ready_for_update = replay.ready(int(cfg["training"]["min_replay"])) and ((step_count % int(cfg["training"]["update_every"])) == 0)
                    if not ready_for_update:
                        continue

                    stage = f"epoch {epoch + 1}/{epochs} batch {batch_index}/{num_batches} optimizer-step"
                    (
                        ids_batch,
                        feat_batch,
                        feat_next_batch,
                        global_batch,
                        global_next_batch,
                        hist_ids_batch,
                        hist_batch,
                        cls_batch,
                        role_batch,
                        box_batch,
                        act_batch,
                        rew_batch,
                        nbox_batch,
                        gtb_batch,
                        class_presence_batch_sample,
                        peer_batch,
                        peer_next_batch,
                        obj_target_batch,
                        isw_batch,
                    ) = replay.sample(int(cfg["training"]["batch_size"]))

                    feat_batch = feat_batch.to(device, non_blocking=True)
                    feat_next_batch = feat_next_batch.to(device, non_blocking=True)
                    global_batch = global_batch.to(device, non_blocking=True)
                    global_next_batch = global_next_batch.to(device, non_blocking=True)
                    hist_ids_batch = hist_ids_batch.to(device, non_blocking=True)
                    hist_batch = hist_batch.to(device, non_blocking=True)
                    cls_batch = cls_batch.to(device, non_blocking=True)
                    role_batch = role_batch.to(device, non_blocking=True)
                    box_batch = box_batch.to(device, non_blocking=True)
                    act_batch = act_batch.to(device, non_blocking=True)
                    rew_batch = rew_batch.to(device, non_blocking=True)
                    nbox_batch = nbox_batch.to(device, non_blocking=True)
                    gtb_batch = gtb_batch.to(device, non_blocking=True)
                    class_presence_batch_sample = class_presence_batch_sample.to(device, non_blocking=True)
                    peer_batch = peer_batch.to(device, non_blocking=True)
                    peer_next_batch = peer_next_batch.to(device, non_blocking=True)
                    obj_target_batch = obj_target_batch.to(device, non_blocking=True)
                    isw_batch = isw_batch.to(device, non_blocking=True).float()

                    if device.type != "cuda":
                        feat_batch = feat_batch.float()
                        feat_next_batch = feat_next_batch.float()
                        global_batch = global_batch.float()
                        global_next_batch = global_next_batch.float()
                        box_batch = box_batch.float()
                        rew_batch = rew_batch.float()
                        nbox_batch = nbox_batch.float()
                        gtb_batch = gtb_batch.float()
                        peer_batch = peer_batch.float()
                        peer_next_batch = peer_next_batch.float()
                        obj_target_batch = obj_target_batch.float()

                    next_hist_ids = torch.roll(hist_ids_batch, shifts=-1, dims=1)
                    next_hist_ids[:, -1] = act_batch.squeeze(1).long()
                    next_hist_batch = F.one_hot(next_hist_ids.long(), int(cfg["rl"]["num_actions"])).reshape(next_hist_ids.size(0), -1).float()

                    chunks = max(1, int(cfg["training"]["chunk_train_forward"]))
                    prio_ids = []
                    prio_vals = []
                    tensor_groups = zip(
                        feat_batch.chunk(chunks, dim=0),
                        feat_next_batch.chunk(chunks, dim=0),
                        global_batch.chunk(chunks, dim=0),
                        global_next_batch.chunk(chunks, dim=0),
                        hist_batch.chunk(chunks, dim=0),
                        next_hist_batch.chunk(chunks, dim=0),
                        cls_batch.chunk(chunks, dim=0),
                        role_batch.chunk(chunks, dim=0),
                        box_batch.chunk(chunks, dim=0),
                        act_batch.chunk(chunks, dim=0),
                        rew_batch.chunk(chunks, dim=0),
                        nbox_batch.chunk(chunks, dim=0),
                        gtb_batch.chunk(chunks, dim=0),
                        class_presence_batch_sample.chunk(chunks, dim=0),
                        peer_batch.chunk(chunks, dim=0),
                        peer_next_batch.chunk(chunks, dim=0),
                        obj_target_batch.chunk(chunks, dim=0),
                        isw_batch.chunk(chunks, dim=0),
                        ids_batch.chunk(chunks, dim=0),
                    )

                    for fs, fns, gs, gns, hs, nhs, cs, rs, bs, ac, rw, nb, gtb_part, cps, pb, pnb, obj_tar, isw_part, ids_part in tensor_groups:
                        with amp_autocast_context(use_amp=amp_enabled, device_type=device.type):
                            q_eval_all, reg_k_batch, cls_logits_batch, obj_logits_batch, message_batch, aux_batch = model(fs, gs, hs, cs, rs, bs, cps, pb)
                            q_eval = q_eval_all.gather(1, ac)
                            with torch.no_grad():
                                q_next_eval, _, _, _, _, _ = model(fns, gns, nhs, cs, rs, nb, cps, pnb)
                                a_star = torch.argmax(q_next_eval, dim=1, keepdim=True)
                                q_next_tgt, _, _, _, _, _ = target(fns, gns, nhs, cs, rs, nb, cps, pnb)
                                qn = q_next_tgt.gather(1, a_star)
                                qn = torch.where((ac.squeeze(1) == int(cfg["rl"]["stop_id"])).unsqueeze(1), torch.zeros_like(qn), qn)
                                q_target = rw.to(q_eval.dtype) + float(cfg["rl"]["gamma"]) * qn

                            td = q_eval - q_target
                            role_weights = _role_update_weights(rs, update_index + 1, cfg).to(device).view(-1, 1)
                            sample_weights = (isw_part * role_weights) / (isw_part * role_weights).mean().clamp_min(1e-6)
                            q_loss = (sample_weights * (td**2)).mean()

                            rep_only = (ac.squeeze(1) >= int(cfg["rl"]["move_actions"])) & (ac.squeeze(1) < int(cfg["rl"]["stop_id"]))
                            if rep_only.any():
                                pick = (ac[rep_only] - int(cfg["rl"]["move_actions"])).clamp(0, int(cfg["rl"]["action_k"]) - 1).squeeze(1)
                                reg_rows = reg_k_batch[rep_only]
                                reg_sel = reg_rows[torch.arange(pick.numel(), device=device), pick, :]
                                reg_sel = rectify_norm(reg_sel, min_box_hw=float(cfg["encoder"]["min_box_hw"]))
                                reg_loss_tar = F.smooth_l1_loss(reg_sel, nb[rep_only].to(reg_sel.dtype), reduction="none").mean(dim=1, keepdim=True)
                                reg_loss_aux = F.smooth_l1_loss(reg_sel, gtb_part[rep_only].to(reg_sel.dtype), reduction="none").mean(dim=1, keepdim=True)
                                reg_loss = ((reg_loss_tar + float(cfg["loss"]["aux_box"]) * reg_loss_aux) * sample_weights[rep_only]).mean()
                            else:
                                reg_loss = torch.zeros((), device=device, dtype=q_loss.dtype)

                            cls_loss = (F.cross_entropy(cls_logits_batch, cs.long(), reduction="none").view(-1, 1) * sample_weights).mean()
                            obj_loss = (F.binary_cross_entropy_with_logits(obj_logits_batch.float(), obj_tar.float(), reduction="none") * sample_weights).mean()
                            presence_loss = (
                                F.binary_cross_entropy_with_logits(aux_batch["presence_logits"].float(), cps.float(), reduction="none")
                                .mean(dim=1, keepdim=True)
                                * sample_weights
                            ).mean()
                            consistency_target = (
                                iou_xyxy(nb.float(), gtb_part.float()).ge(max(0.30, tau_iou * 0.85)).float()
                                * cps.gather(1, cs.unsqueeze(1)).float().squeeze(1)
                            ).unsqueeze(1)
                            consistency_loss = (
                                F.binary_cross_entropy_with_logits(
                                    aux_batch["category_consistency_logit"].float(),
                                    consistency_target,
                                    reduction="none",
                                )
                                * sample_weights
                            ).mean()
                            collab_target = ((obj_tar.float() + consistency_target) * 0.5).clamp(0.0, 1.0)
                            collab_aux_loss = (
                                F.binary_cross_entropy_with_logits(
                                    aux_batch["collaboration_logit"].float(),
                                    collab_target,
                                    reduction="none",
                                )
                                * sample_weights
                            ).mean()
                            comm_loss = ((1.0 - F.cosine_similarity(message_batch.float(), pnb.float(), dim=1).nan_to_num(0.0)).view(-1, 1) * sample_weights).mean()
                            loss = (
                                q_loss
                                + float(cfg["loss"]["lambda_bbox"]) * reg_loss
                                + float(cfg["loss"]["lambda_cls"]) * cls_loss
                                + float(cfg["loss"]["lambda_obj"]) * obj_loss
                                + float(cfg["loss"]["lambda_presence"]) * presence_loss
                                + float(cfg["loss"]["lambda_consistency"]) * consistency_loss
                                + float(cfg["loss"]["lambda_collab_aux"]) * collab_aux_loss
                                + float(cfg["loss"]["lambda_comm"]) * comm_loss
                            ) / float(cfg["training"]["accum_steps"])

                        scaler.scale(loss).backward()
                        prio_ids.append(ids_part.cpu())
                        prio_vals.append(td.detach().abs().float().cpu().view(-1))
                        loss_running += float(loss.item() * float(cfg["training"]["accum_steps"]))
                        q_running += float(q_loss.item())
                        reg_running += float(reg_loss.item())
                        cls_running += float(cls_loss.item())
                        obj_running += float(obj_loss.item())
                        presence_running += float(presence_loss.item())
                        consistency_running += float(consistency_loss.item())
                        collab_aux_running += float(collab_aux_loss.item())
                        comm_running += float(comm_loss.item())
                        loss_steps += 1

                    accum += 1
                    if accum % int(cfg["training"]["accum_steps"]) == 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["training"]["max_grad_norm"]))
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                        update_index += 1
                        if global_step > int(cfg["training"]["target_warmup_steps"]):
                            with torch.no_grad():
                                for target_param, param in zip(target.parameters(), model.parameters()):
                                    target_param.data.mul_(1.0 - float(cfg["training"]["target_momentum"])).add_(param.data, alpha=float(cfg["training"]["target_momentum"]))
                        replay.update_priorities(torch.cat(prio_ids, dim=0), torch.cat(prio_vals, dim=0))

                avg_loss_so_far = loss_running / max(1, loss_steps)
                avg_reward_so_far = total_reward / max(1, step_count)
                progress_metrics = {
                    "lr": f"{optimizer.param_groups[0]['lr']:.2e}",
                    "loss": f"{avg_loss_so_far:.4f}",
                    "cls": f"{(cls_running / max(1, loss_steps)):.4f}",
                    "box": f"{(reg_running / max(1, loss_steps)):.4f}",
                    "obj": f"{(obj_running / max(1, loss_steps)):.4f}",
                    "pres": f"{(presence_running / max(1, loss_steps)):.4f}",
                    "cons": f"{(consistency_running / max(1, loss_steps)):.4f}",
                    "reward": f"{avg_reward_so_far:.3f}",
                    "iou_r": f"{(reward_component_sums['iou_reward'] / max(1, step_count)):.3f}",
                    "fp_pen": f"{(reward_component_sums['fp_penalty'] / max(1, step_count)):.3f}",
                    "collab": f"{(reward_component_sums['collaboration'] / max(1, step_count)):.3f}",
                    "classes": str(int(batch_class_presence.sum(dim=0).gt(0).sum().item())),
                    "mem": _format_mem(device),
                }
                batch_bar.set_postfix(_build_progress_postfix(str(cfg["logging"]["level"]).lower(), progress_metrics))
                if logger and _should_log_progress(batch_index, num_batches, cfg):
                    logger.info(
                        "train progress | epoch=%d/%d | batch=%d/%d | device=%s | lr=%s | loss=%.4f | q=%.4f | cls=%.4f | box=%.4f | obj=%.4f | presence=%.4f | consistency=%.4f | collab_aux=%.4f | comm=%.4f | reward=%.4f | iou_r=%.4f | cls_r=%.4f | collab_r=%.4f | fp_pen=%.4f | miss_pen=%.4f | classes_in_batch=%d | mem=%s",
                        epoch + 1,
                        epochs,
                        batch_index,
                        num_batches,
                        device,
                        progress_metrics["lr"],
                        avg_loss_so_far,
                        q_running / max(1, loss_steps),
                        cls_running / max(1, loss_steps),
                        reg_running / max(1, loss_steps),
                        obj_running / max(1, loss_steps),
                        presence_running / max(1, loss_steps),
                        consistency_running / max(1, loss_steps),
                        collab_aux_running / max(1, loss_steps),
                        comm_running / max(1, loss_steps),
                        avg_reward_so_far,
                        reward_component_sums["iou_reward"] / max(1, step_count),
                        reward_component_sums["classification"] / max(1, step_count),
                        reward_component_sums["collaboration"] / max(1, step_count),
                        reward_component_sums["fp_penalty"] / max(1, step_count),
                        reward_component_sums["miss_penalty"] / max(1, step_count),
                        int(batch_class_presence.sum(dim=0).gt(0).sum().item()),
                        _format_mem(device),
                    )
                    if bool(cfg["logging"]["log_shapes"]) and batch_index % int(cfg["logging"]["shape_trace_interval"]) == 0:
                        logger.info("encoder trace | epoch=%d | batch=%d | %s", epoch + 1, batch_index, encoder.last_debug)

            batch_bar.close()

            stage = f"epoch {epoch + 1}/{epochs} finalize"
            hit_sum = sum(per_class_stop_hits.values())
            total_sum = sum(per_class_stop_total.values())
            succ = (hit_sum / total_sum) if total_sum > 0 else 0.0
            tau_iou = max(float(cfg["reward"]["tau_min"]), min(float(cfg["reward"]["tau_max"]), tau_iou + 0.02 * (succ - 0.5)))

            avg_loss = loss_running / max(1, loss_steps)
            avg_reward = total_reward / max(1, step_count)
            avg_loc_reward = reward_component_sums["localization"] / max(1, step_count)
            avg_cls_reward = reward_component_sums["classification"] / max(1, step_count)
            avg_collab_reward = reward_component_sums["collaboration"] / max(1, step_count)
            avg_det_reward = reward_component_sums["detection"] / max(1, step_count)
            avg_fp_penalty = reward_component_sums["fp_penalty"] / max(1, step_count)
            avg_miss_penalty = reward_component_sums["miss_penalty"] / max(1, step_count)
            avg_action_penalty = reward_component_sums["action_penalty"] / max(1, step_count)
            avg_redundancy_penalty = reward_component_sums["redundancy_penalty"] / max(1, step_count)
            repeat_rate = behavior_counts["repeat"] / max(1, step_count)
            idle_rate = behavior_counts["idle"] / max(1, step_count)
            oscillation_rate = behavior_counts["oscillation"] / max(1, step_count)
            boundary_rate = behavior_counts["boundary"] / max(1, step_count)
            stop_success_rate = behavior_counts["stop_success"] / max(1, behavior_counts["stop"])
            mean_quality = quality_sum_epoch / max(1, step_count)
            mean_objectness = objectness_sum_epoch / max(1, step_count)
            miou_stop = miou_sum_epoch / max(1, miou_count_epoch)
            avg_classes_per_batch = classes_per_batch_sum / max(1, num_batches)

            log["epoch"].append(epoch + 1)
            log["loss"].append(avg_loss)
            log["q_loss"].append(q_running / max(1, loss_steps))
            log["reg_loss"].append(reg_running / max(1, loss_steps))
            log["cls_loss"].append(cls_running / max(1, loss_steps))
            log["obj_loss"].append(obj_running / max(1, loss_steps))
            log["presence_loss"].append(presence_running / max(1, loss_steps))
            log["consistency_loss"].append(consistency_running / max(1, loss_steps))
            log["collab_aux_loss"].append(collab_aux_running / max(1, loss_steps))
            log["comm_loss"].append(comm_running / max(1, loss_steps))
            log["avg_reward"].append(avg_reward)
            log["reward_localization"].append(avg_loc_reward)
            log["reward_classification"].append(avg_cls_reward)
            log["reward_collaboration"].append(avg_collab_reward)
            log["reward_detection"].append(avg_det_reward)
            log["reward_fp_penalty"].append(avg_fp_penalty)
            log["reward_miss_penalty"].append(avg_miss_penalty)
            log["reward_action_penalty"].append(avg_action_penalty)
            log["reward_redundancy_penalty"].append(avg_redundancy_penalty)
            log["reward_iou_term"].append(reward_component_sums["iou_reward"] / max(1, step_count))
            log["reward_diou_term"].append(reward_component_sums["diou_reward"] / max(1, step_count))
            log["reward_quality_term"].append(reward_component_sums["quality_reward"] / max(1, step_count))
            log["reward_cls_gain_term"].append(reward_component_sums["cls_gain_reward"] / max(1, step_count))
            log["reward_cls_correct_term"].append(reward_component_sums["cls_correct_reward"] / max(1, step_count))
            log["reward_cls_margin_term"].append(reward_component_sums["cls_margin_reward"] / max(1, step_count))
            log["reward_obj_gain_term"].append(reward_component_sums["obj_gain_reward"] / max(1, step_count))
            log["reward_category_consistency_term"].append(reward_component_sums["category_consistency_reward"] / max(1, step_count))
            log["reward_presence_gain_term"].append(reward_component_sums["presence_gain_reward"] / max(1, step_count))
            log["classes_per_batch"].append(avg_classes_per_batch)
            log["repeat_rate"].append(repeat_rate)
            log["idle_rate"].append(idle_rate)
            log["oscillation_rate"].append(oscillation_rate)
            log["boundary_rate"].append(boundary_rate)
            log["stop_success_rate"].append(stop_success_rate)
            log["mean_quality"].append(mean_quality)
            log["mean_objectness"].append(mean_objectness)
            log["miou_stop"].append(miou_stop)
            log["tau_iou"].append(tau_iou)
            log["lr"].append(optimizer.param_groups[0]["lr"])
            if scheduler is not None:
                scheduler.step()

            epoch_bar.set_postfix(
                loss=f"{avg_loss:.4f}",
                reward=f"{avg_reward:.3f}",
                miou=f"{miou_stop:.3f}",
                classes=f"{avg_classes_per_batch:.1f}",
                mem=_format_mem(device),
            )

            _save_checkpoint(last_checkpoint, epoch + 1, miou_stop, model, target, encoder, optimizer, cfg)
            if miou_stop >= best_metric:
                best_metric = miou_stop
                _save_checkpoint(best_checkpoint, epoch + 1, miou_stop, model, target, encoder, optimizer, cfg)

            if logger:
                logger.info(
                    "epoch end | epoch=%d/%d | loss=%.4f | q=%.4f | cls=%.4f | box=%.4f | obj=%.4f | presence=%.4f | consistency=%.4f | collab_aux=%.4f | comm=%.4f | reward=%.4f | loc=%.4f | cls_r=%.4f | collab_r=%.4f | det=%.4f | fp_pen=%.4f | miss_pen=%.4f | action_pen=%.4f | redundancy_pen=%.4f | stop_success=%.4f | mean_quality=%.4f | mean_objectness=%.4f | miou_stop=%.4f | classes_per_batch=%.2f | mem=%s | elapsed=%s",
                    epoch + 1,
                    epochs,
                    avg_loss,
                    q_running / max(1, loss_steps),
                    cls_running / max(1, loss_steps),
                    reg_running / max(1, loss_steps),
                    obj_running / max(1, loss_steps),
                    presence_running / max(1, loss_steps),
                    consistency_running / max(1, loss_steps),
                    collab_aux_running / max(1, loss_steps),
                    comm_running / max(1, loss_steps),
                    avg_reward,
                    avg_loc_reward,
                    avg_cls_reward,
                    avg_collab_reward,
                    avg_det_reward,
                    avg_fp_penalty,
                    avg_miss_penalty,
                    avg_action_penalty,
                    avg_redundancy_penalty,
                    stop_success_rate,
                    mean_quality,
                    mean_objectness,
                    miou_stop,
                    avg_classes_per_batch,
                    _format_mem(device),
                    format_seconds(time.time() - train_start),
                )

        epoch_bar.close()

        summary = {
            "best_metric": best_metric,
            "best_checkpoint": str(best_checkpoint),
            "last_checkpoint": str(last_checkpoint),
            "train_log": None,
            "elapsed": format_seconds(time.time() - train_start),
            "num_classes": n_classes,
            "class_names": list(cfg["dataset"]["class_names"]),
            "agent_roles": roles,
            "encoder_params": encoder_params,
            "agent_params": agent_params,
            "head_params": head_params,
            "policy_params": model_params,
            "total_params": total_params,
            "flops": flops,
        }
        log_path = write_json(run_dirs["log_dir"] / "train_log.json", dict(log))
        summary["train_log"] = str(log_path)
        summary_path = write_json(run_dirs["output_dir"] / "summary.json", summary)
        if logger:
            logger.info(
                "training complete | best_checkpoint=%s | last_checkpoint=%s | train_log=%s | elapsed=%s",
                best_checkpoint,
                last_checkpoint,
                log_path,
                format_seconds(time.time() - train_start),
            )
        return {
            "best_checkpoint": str(best_checkpoint),
            "last_checkpoint": str(last_checkpoint),
            "train_log": str(log_path),
            "summary": str(summary_path),
        }

    except Exception as exc:
        message = f"Training failed at stage '{stage}'."
        if logger:
            logger.exception("%s", message)
        raise RuntimeError(f"{message} {exc}") from exc
