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
from .rewarding import compute_reward_terms
from ..utils import (
    TensorReplayCPU,
    amp_autocast_context,
    build_grad_scaler,
    format_seconds,
    resolve_runtime_device,
    write_json,
    write_yaml,
)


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


def _build_model(cfg: dict, n_classes: int) -> MultiAgentDQN:
    return MultiAgentDQN(
        feat_dim=int(cfg["model"]["code_dim"]),
        n_classes=n_classes,
        n_actions=int(cfg["rl"]["num_actions"]),
        action_k=int(cfg["rl"]["action_k"]),
        move_actions=int(cfg["rl"]["move_actions"]),
        his_actions=int(cfg["rl"]["his_actions"]),
        min_box_hw=float(cfg["model"]["min_box_hw"]),
        use_checkpoint=bool(cfg["model"]["use_checkpoint"]),
    )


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


def _should_log_progress(index: int, total: int) -> bool:
    if total <= 0:
        return False
    if index in (1, total):
        return True
    return index % max(1, total // 5) == 0


def train(cfg: dict, logger: logging.Logger | None = None) -> dict:
    stage = "initializing"
    train_start = time.time()
    try:
        seed_everything(int(cfg["run"]["seed"]))
        runtime = resolve_runtime_device(
            cfg["run"]["device"],
            enable_amp=bool(cfg["train"]["use_amp"]),
            logger=logger,
            context="training",
        )
        device = runtime["device"]
        use_cuda = runtime["use_cuda"]
        amp_enabled = runtime["use_amp"]
        use_pin_memory = runtime["use_pin_memory"]

        if bool(cfg["train"]["allow_tf32"]) and use_cuda:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
        cudnn.benchmark = use_cuda

        run_dirs = build_run_dirs(cfg, mode="train", ensure=True)
        write_yaml(run_dirs["output_dir"] / "config.snapshot.yaml", cfg)

        if logger:
            logger.info(
                "training started | run=%s | device=%s | requested_device=%s | use_cuda=%s | use_amp=%s | pin_memory=%s | data_root=%s | split=%s | split_dir=%s",
                cfg["run"]["name"],
                device,
                runtime["requested_device"],
                use_cuda,
                amp_enabled,
                use_pin_memory,
                cfg["data"]["root"],
                cfg["data"]["train_split"],
                cfg["data"].get("split_dir"),
            )
            logger.info(
                "training paths | data_root_repr=%r | split_dir_repr=%r",
                cfg["data"]["root"],
                cfg["data"].get("split_dir"),
            )

        stage = "dataset inspection"
        dataset_report = inspect_voc_dataset(
            data_root=cfg["data"]["root"],
            classes=list(cfg["data"]["classes"]),
            split=cfg["data"]["train_split"],
            image_set=cfg["data"]["image_set"],
            split_dir=cfg["data"].get("split_dir"),
        )
        preflight = run_voc_preflight(
            data_root=cfg["data"]["root"],
            classes=list(cfg["data"]["classes"]),
            split=cfg["data"]["train_split"],
            image_set=cfg["data"]["image_set"],
            split_dir=cfg["data"].get("split_dir"),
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
            logger.info(
                "dataset precheck | ok=%s | checked=%d | decode_failures=%d",
                preflight["ok"],
                len(preflight["checked_samples"]),
                len(preflight["decode_failures"]),
            )
            for warning in preflight["warnings"]:
                logger.warning("dataset precheck warning | %s", warning)
            for issue in preflight["issues"]:
                logger.error("dataset precheck issue | %s", issue)
            for probe in preflight["checked_samples"]:
                logger.info(
                    "dataset precheck sample | id=%s | ok=%s | image_path=%s | image_path_repr=%r | shape=%s | gt_count=%s",
                    probe.get("sample_id"),
                    probe.get("ok"),
                    probe.get("image_path"),
                    probe.get("image_path_repr"),
                    probe.get("shape"),
                    probe.get("gt_count"),
                )
            for failure in preflight["decode_failures"]:
                logger.error("%s", failure["message"])
        if not preflight["ok"]:
            lines = [format_voc_diagnostic(dataset_report, purpose="training"), "dataset precheck failed before training started."]
            lines.extend(f"- {issue}" for issue in preflight["issues"])
            if preflight["decode_failures"]:
                lines.append("first decode failure:")
                lines.append(preflight["decode_failures"][0]["message"])
            raise RuntimeError("\n".join(lines))

        stage = "dataset loading"
        samples_all = load_samples(
            data_root=cfg["data"]["root"],
            classes=list(cfg["data"]["classes"]),
            split=cfg["data"]["train_split"],
            image_set=cfg["data"]["image_set"],
            split_dir=cfg["data"].get("split_dir"),
            logger=logger,
        )
        samples = [sample for sample in samples_all if len(sample["gts"]) > 0]
        if not samples:
            raise RuntimeError(format_voc_diagnostic(dataset_report, purpose="training"))
        if logger:
            first_sample = samples[0]
            logger.info(
                "loaded %d usable training samples | first_sample_id=%s | first_image=%s | first_image_repr=%r",
                len(samples),
                first_sample["id"],
                first_sample["img"],
                first_sample["img"],
            )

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
        if logger:
            logger.info("token table usable samples | count=%d", len(samples))
        codebooks_gpu = [codebook.to(device) for codebook in codebooks]

        stage = "model initialization"
        model = _build_model(cfg, n_classes=len(cfg["data"]["classes"])).to(device).train()
        target = _build_model(cfg, n_classes=len(cfg["data"]["classes"])).to(device).eval()
        target.load_state_dict(model.state_dict(), strict=True)

        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=float(cfg["train"]["lr"]),
            momentum=0.9,
            nesterov=True,
            weight_decay=float(cfg["train"]["weight_decay"]),
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(cfg["train"]["epochs"]))
        scaler = build_grad_scaler(use_amp=amp_enabled, device_type=device.type)

        replay = TensorReplayCPU(
            capacity=int(cfg["train"]["memory_capacity"]),
            feat_dim=int(cfg["model"]["code_dim"]),
            his_actions=int(cfg["rl"]["his_actions"]),
            num_actions=int(cfg["rl"]["num_actions"]),
            per_alpha=float(cfg["replay"]["per_alpha"]),
            per_eps=float(cfg["replay"]["per_eps"]),
            pin_memory=use_pin_memory,
        )

        n_classes = len(cfg["data"]["classes"])
        widths_heights = torch.tensor([sample["size"] for sample in samples], dtype=torch.float32)
        log = {
            "epoch": [],
            "loss": [],
            "q_loss": [],
            "reg_loss": [],
            "cls_loss": [],
            "avg_reward": [],
            "reward_localization": [],
            "reward_classification": [],
            "reward_detection": [],
            "reward_fp_penalty": [],
            "reward_miss_penalty": [],
            "reward_action_penalty": [],
            "reward_step_penalty": [],
            "reward_repeat_penalty": [],
            "reward_idle_penalty": [],
            "reward_oscillation_penalty": [],
            "reward_boundary_penalty": [],
            "reward_iou_term": [],
            "reward_diou_term": [],
            "reward_quality_term": [],
            "reward_cls_gain_term": [],
            "reward_cls_correct_term": [],
            "repeat_rate": [],
            "idle_rate": [],
            "oscillation_rate": [],
            "boundary_rate": [],
            "stop_success_rate": [],
            "mean_quality": [],
            "stop_iou@0.5": [],
            "miou_stop": [],
            "lr": [],
        }
        per_class_stop_hits = defaultdict(int)
        per_class_stop_total = defaultdict(int)

        tau_iou = float(cfg["reward"]["tau_init"])
        global_step = 0
        beta = float(cfg["replay"]["per_beta0"])
        empty_every = 200
        best_metric = float("-inf")
        best_checkpoint = run_dirs["checkpoint_dir"] / "best.pth"
        last_checkpoint = run_dirs["checkpoint_dir"] / "last.pth"
        epochs = int(cfg["train"]["epochs"])
        images_per_iter = int(cfg["train"]["images_per_iter"])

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
            random.shuffle(samples)
            total_reward = 0.0
            step_count = 0
            loss_running = q_running = reg_running = cls_running = 0.0
            loss_steps = 0
            miou_sum_epoch = 0.0
            miou_count_epoch = 0
            accum = 0
            reward_component_sums = defaultdict(float)
            behavior_counts = defaultdict(int)
            quality_sum_epoch = 0.0

            batch_starts = range(0, len(samples), images_per_iter)
            num_batches = (len(samples) + images_per_iter - 1) // images_per_iter
            if logger:
                logger.info("epoch start | epoch=%d/%d | batches=%d", epoch + 1, epochs, num_batches)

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
                img_w = wh_pack[:, 0].to(device)
                img_h = wh_pack[:, 1].to(device)

                targets_list = []
                class_list = []
                for item in pack:
                    gts = item["gts"]
                    if len(gts) >= int(cfg["train"]["n_agents_per_image"]):
                        chosen = random.sample(gts, int(cfg["train"]["n_agents_per_image"]))
                    else:
                        repeat = int(cfg["train"]["n_agents_per_image"]) // len(gts) + 1
                        chosen = (gts * repeat)[: int(cfg["train"]["n_agents_per_image"])]
                    class_list.append(torch.tensor([cls_id for cls_id, _ in chosen], dtype=torch.long))
                    targets_list.append(torch.tensor([box for _, box in chosen], dtype=torch.float32))

                cls_ids = safe_classes(torch.cat(class_list, dim=0).to(device, non_blocking=True), n_classes)
                targets_pix = torch.cat(targets_list, dim=0).to(device, non_blocking=True)

                batch = pack_count * int(cfg["train"]["n_agents_per_image"])
                z_grid_batch = z_grid_cpu.index_select(0, idxs_cpu).to(device, non_blocking=True)
                idx_batch = idx_cpu.index_select(0, idxs_cpu).to(device, non_blocking=True).long()

                agent_ids = torch.arange(int(cfg["train"]["n_agents_per_image"]), device=device).repeat(pack_count)
                batch_w = torch.cat([img_w[i].repeat(int(cfg["train"]["n_agents_per_image"])) for i in range(pack_count)], dim=0)
                batch_h = torch.cat([img_h[i].repeat(int(cfg["train"]["n_agents_per_image"])) for i in range(pack_count)], dim=0)
                img_id_of_batch = torch.cat(
                    [torch.full((int(cfg["train"]["n_agents_per_image"]),), i, device=device, dtype=torch.long) for i in range(pack_count)],
                    dim=0,
                )

                box_pix = torch.stack([torch.zeros(batch, device=device), batch_w.clone(), torch.zeros(batch, device=device), batch_h.clone()], dim=1)
                box_norm = torch.stack(
                    [torch.zeros(batch, device=device), torch.ones(batch, device=device), torch.zeros(batch, device=device), torch.ones(batch, device=device)],
                    dim=1,
                )
                hist_ids = torch.zeros(batch, int(cfg["rl"]["his_actions"]), dtype=torch.uint8, device=device)
                alive = torch.ones(batch, dtype=torch.bool, device=device)
                cx, cy = init_pointer_from_box(box_norm, grid_hw)
                gt_norm_all = pixels_to_norm(targets_pix, batch_w, batch_h).to(device)

                for step in range(int(cfg["rl"]["max_steps"])):
                    stage = f"epoch {epoch + 1}/{epochs} batch {batch_index}/{num_batches} rl-step {step + 1}"
                    if not alive.any():
                        break
                    selected = alive.nonzero(as_tuple=False).squeeze(1)

                    img_sel = img_id_of_batch.index_select(0, selected)
                    box_norm_sel = box_norm.index_select(0, selected)
                    box_pix_sel = box_pix.index_select(0, selected)
                    cls_sel = cls_ids.index_select(0, selected)
                    aid_sel = agent_ids.index_select(0, selected)
                    gt_pix_sel = targets_pix.index_select(0, selected)
                    gt_norm_sel = gt_norm_all.index_select(0, selected)

                    z_grid_sel = z_grid_batch.index_select(0, img_sel)
                    feat_roi = roi_gem_from_grid_gpu(z_grid_sel, box_norm_sel)
                    hist_sel_ids = hist_ids.index_select(0, selected)
                    hist_sel_oh = F.one_hot(hist_sel_ids.long(), int(cfg["rl"]["num_actions"])).reshape(
                        -1,
                        int(cfg["rl"]["num_actions"]) * int(cfg["rl"]["his_actions"]),
                    ).float()

                    with amp_autocast_context(use_amp=amp_enabled, device_type=device.type):
                        q_all, reg_k, cls_logits = model(feat_roi, hist_sel_oh, cls_sel, aid_sel, box_norm_sel)

                    if global_step < int(cfg["rl"]["stop_warmup_steps"]):
                        q_all[:, -1] = q_all[:, -1] - 1e9

                    eps = eps_by_step(global_step, cfg)
                    greedy = torch.argmax(q_all, dim=1)
                    if eps >= 1.0:
                        upper = int(cfg["rl"]["num_actions"]) - (1 if global_step < int(cfg["rl"]["stop_warmup_steps"]) else 0)
                        actions = torch.randint(upper, (q_all.size(0),), device=device)
                    else:
                        rand_mask = torch.rand(q_all.size(0), device=device) < eps
                        upper = int(cfg["rl"]["num_actions"]) - (1 if global_step < int(cfg["rl"]["stop_warmup_steps"]) else 0)
                        rand_actions = torch.randint(upper, (q_all.size(0),), device=device)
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
                                min_box_hw=float(cfg["model"]["min_box_hw"]),
                            )
                            new_norm[active] = moved
                            cx_sel = cx.index_select(0, idx_move)
                            cy_sel = cy.index_select(0, idx_move)
                            cx_new, cy_new = step_pointer_move(
                                cx_sel,
                                cy_sel,
                                torch.tensor(move_id, device=device),
                                moved,
                                grid_hw,
                            )
                            cx.index_copy_(0, idx_move, cx_new)
                            cy.index_copy_(0, idx_move, cy_new)

                    replace_mask = (actions >= int(cfg["rl"]["move_actions"])) & (actions < int(cfg["rl"]["stop_id"]))
                    if replace_mask.any():
                        rep_idx = replace_mask.nonzero(as_tuple=False).squeeze(1)
                        for ridx in rep_idx:
                            batch_row = int(selected[ridx].item())
                            image_row = int(img_sel[ridx].item())
                            x = int(cx[batch_row].item())
                            y = int(cy[batch_row].item())
                            action_id = int(actions[ridx].item())

                            rel = action_id - int(cfg["rl"]["move_actions"])
                            level = int(rel // int(cfg["model"]["rvq_topk"]))
                            kth = int(rel % int(cfg["model"]["rvq_topk"]))

                            codebook = codebooks_gpu[level]
                            current_id = int(idx_batch[image_row, level, y, x].item())
                            token = z_grid_batch[image_row, :, y, x].float()

                            sim = F.normalize(token, dim=0) @ F.normalize(codebook, dim=1).t()
                            top_idx = torch.topk(sim, k=int(cfg["model"]["rvq_topk"]) + 1, largest=True).indices.tolist()
                            candidates = [item for item in top_idx if item != current_id][: int(cfg["model"]["rvq_topk"])]
                            if not candidates:
                                continue
                            new_id = candidates[min(kth, len(candidates) - 1)]
                            delta = (codebook[new_id] - codebook[current_id]).to(token.dtype)
                            z_grid_batch[image_row, :, y, x] = (token + delta).to(z_grid_batch.dtype)
                            idx_batch[image_row, level, y, x] = int(new_id)

                        pick = (actions[replace_mask] - int(cfg["rl"]["move_actions"])).clamp(0, int(cfg["rl"]["action_k"]) - 1)
                        reg_sel = reg_k[replace_mask, :, :][torch.arange(pick.numel(), device=device), pick, :]
                        reg_sel = rectify_norm(reg_sel, min_box_hw=float(cfg["model"]["min_box_hw"]))
                        new_norm_replace = (1.0 - float(cfg["model"]["alpha_blend"])) * new_norm[replace_mask] + float(cfg["model"]["alpha_blend"]) * reg_sel
                        new_norm[replace_mask] = new_norm_replace

                    new_pix = denorm_to_pixels(
                        new_norm,
                        img_w.index_select(0, img_sel),
                        img_h.index_select(0, img_sel),
                    )
                    feat_next = roi_gem_from_grid_gpu(z_grid_batch.index_select(0, img_sel), new_norm)

                    with torch.no_grad(), amp_autocast_context(use_amp=amp_enabled, device_type=device.type):
                        p0 = torch.softmax(cls_logits, dim=1).clamp_min(1e-8)
                        _, _, cls_logits_new = model(feat_next, hist_sel_oh, cls_sel, aid_sel, new_norm)
                        p1 = torch.softmax(cls_logits_new, dim=1).clamp_min(1e-8)
                    previous_actions = hist_sel_ids[:, -1].to(actions.dtype)
                    reward_terms = compute_reward_terms(
                        cfg=cfg,
                        step=step,
                        actions=actions,
                        previous_actions=previous_actions,
                        box_norm_prev=box_norm_sel,
                        box_norm_next=new_norm,
                        box_pix_prev=box_pix_sel,
                        box_pix_next=new_pix,
                        gt_pix=gt_pix_sel,
                        p0=p0,
                        p1=p1,
                        cls_sel=cls_sel,
                        tau_iou=tau_iou,
                        terminal_step=(step == int(cfg["rl"]["max_steps"]) - 1),
                    )
                    reward_sel = reward_terms["total"]
                    stop_mask = reward_terms["stop_mask"]
                    success_mask = reward_terms["success_mask"]

                    if stop_mask.any():
                        stop_ious = reward_terms["iou"][stop_mask]
                        miou_sum_epoch += float(stop_ious.sum().item())
                        miou_count_epoch += int(stop_mask.sum().item())
                        for cls_id, ok in zip(cls_sel[stop_mask].tolist(), success_mask[stop_mask].tolist()):
                            per_class_stop_total[cls_id] += 1
                            if ok:
                                per_class_stop_hits[cls_id] += 1

                    for key in (
                        "localization",
                        "classification",
                        "detection",
                        "fp_penalty",
                        "miss_penalty",
                        "action_penalty",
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
                    ):
                        reward_component_sums[key] += float(reward_terms[key].sum().item())
                    quality_sum_epoch += float(reward_terms["quality"].sum().item())
                    behavior_counts["repeat"] += int(reward_terms["repeat_mask"].sum().item())
                    behavior_counts["idle"] += int(reward_terms["idle_mask"].sum().item())
                    behavior_counts["oscillation"] += int(reward_terms["oscillation_mask"].sum().item())
                    behavior_counts["boundary"] += int(reward_terms["boundary_mask"].sum().item())
                    behavior_counts["stop"] += int(stop_mask.sum().item())
                    behavior_counts["stop_success"] += int(success_mask.sum().item())

                    hist_next = torch.roll(hist_sel_ids, shifts=-1, dims=1)
                    hist_next[:, -1] = actions.to(torch.uint8)
                    hist_ids.index_copy_(0, selected, hist_next)
                    box_norm.index_copy_(0, selected, new_norm)
                    box_pix.index_copy_(0, selected, new_pix)

                    replay.add_batch(
                        feat=feat_roi.detach().cpu(),
                        feat_next=feat_next.detach().cpu(),
                        hist_ids=hist_next.detach().cpu(),
                        cls=cls_sel.detach().cpu(),
                        aid=aid_sel.detach().cpu(),
                        box=box_norm_sel.detach().cpu(),
                        act=actions.detach().unsqueeze(1).cpu(),
                        rew=reward_sel.detach().unsqueeze(1).cpu(),
                        nbox=new_norm.detach().cpu(),
                        gtb=gt_norm_sel.detach().cpu(),
                    )

                    total_reward += float(reward_sel.sum().item())
                    step_count += int(reward_sel.numel())
                    global_step += int(reward_sel.numel())
                    beta = min(1.0, beta + float(cfg["replay"]["per_beta_inc"]) * int(reward_sel.numel()))

                    if stop_mask.any():
                        alive[selected[stop_mask]] = False

                    ready_for_update = replay.ready(int(cfg["train"]["min_replay"])) and ((step_count % int(cfg["train"]["update_every"])) == 0)
                    if not ready_for_update:
                        continue

                    stage = f"epoch {epoch + 1}/{epochs} batch {batch_index}/{num_batches} optimizer-step"
                    (
                        ids_batch,
                        feat_batch,
                        feat_next_batch,
                        hist_batch,
                        cls_batch,
                        aid_batch,
                        box_batch,
                        act_batch,
                        rew_batch,
                        nbox_batch,
                        gtb_batch,
                        isw_batch,
                    ) = replay.sample(int(cfg["train"]["batch_size"]))

                    feat_batch = feat_batch.to(device, non_blocking=True)
                    feat_next_batch = feat_next_batch.to(device, non_blocking=True)
                    hist_batch = hist_batch.to(device, non_blocking=True)
                    cls_batch = cls_batch.to(device, non_blocking=True)
                    aid_batch = aid_batch.to(device, non_blocking=True)
                    box_batch = box_batch.to(device, non_blocking=True)
                    act_batch = act_batch.to(device, non_blocking=True)
                    rew_batch = rew_batch.to(device, non_blocking=True)
                    nbox_batch = nbox_batch.to(device, non_blocking=True)
                    gtb_batch = gtb_batch.to(device, non_blocking=True)
                    isw_batch = isw_batch.to(device, non_blocking=True).float()

                    if device.type != "cuda":
                        feat_batch = feat_batch.float()
                        feat_next_batch = feat_next_batch.float()
                        box_batch = box_batch.float()
                        rew_batch = rew_batch.float()
                        nbox_batch = nbox_batch.float()
                        gtb_batch = gtb_batch.float()

                    chunks = max(1, int(cfg["train"]["chunk_train_forward"]))
                    feat_splits = feat_batch.chunk(chunks, dim=0)
                    feat_next_splits = feat_next_batch.chunk(chunks, dim=0)
                    hist_splits = hist_batch.chunk(chunks, dim=0)
                    cls_splits = cls_batch.chunk(chunks, dim=0)
                    aid_splits = aid_batch.chunk(chunks, dim=0)
                    box_splits = box_batch.chunk(chunks, dim=0)
                    act_splits = act_batch.chunk(chunks, dim=0)
                    rew_splits = rew_batch.chunk(chunks, dim=0)
                    nbox_splits = nbox_batch.chunk(chunks, dim=0)
                    gtb_splits = gtb_batch.chunk(chunks, dim=0)
                    isw_splits = isw_batch.chunk(chunks, dim=0)
                    ids_splits = ids_batch.chunk(chunks, dim=0)

                    prio_ids = []
                    prio_vals = []
                    for fs, fns, hs, cs, ads, bs, ac, rs, nb, gtb_part, isw_part, ids_part in zip(
                        feat_splits,
                        feat_next_splits,
                        hist_splits,
                        cls_splits,
                        aid_splits,
                        box_splits,
                        act_splits,
                        rew_splits,
                        nbox_splits,
                        gtb_splits,
                        isw_splits,
                        ids_splits,
                    ):
                        with amp_autocast_context(use_amp=amp_enabled, device_type=device.type):
                            q_eval_all, reg_k_batch, cls_logits_batch = model(fs, hs, cs, ads, bs)
                            q_eval = q_eval_all.gather(1, ac)
                            with torch.no_grad():
                                q_next_eval, _, _ = model(fns, hs, cs, ads, nb)
                                a_star = torch.argmax(
                                    q_next_eval[:, int(cfg["rl"]["move_actions"]) : int(cfg["rl"]["move_actions"]) + int(cfg["rl"]["action_k"])],
                                    dim=1,
                                    keepdim=True,
                                )
                                q_next_tgt, _, _ = target(fns, hs, cs, ads, nb)
                                qn = q_next_tgt[:, int(cfg["rl"]["move_actions"]) : int(cfg["rl"]["move_actions"]) + int(cfg["rl"]["action_k"])].gather(1, a_star)
                                is_stop = (ac.squeeze(1) == int(cfg["rl"]["stop_id"])).unsqueeze(1)
                                qn = torch.where(is_stop, torch.zeros_like(qn), qn)
                                q_target = rs.to(q_eval.dtype) + float(cfg["rl"]["gamma"]) * qn

                            td = q_eval - q_target
                            q_loss = (isw_part * (td**2)).mean()

                            rep_only = (ac.squeeze(1) >= int(cfg["rl"]["move_actions"])) & (ac.squeeze(1) < int(cfg["rl"]["stop_id"]))
                            if rep_only.any():
                                pick = (ac[rep_only] - int(cfg["rl"]["move_actions"])).clamp(0, int(cfg["rl"]["action_k"]) - 1).squeeze(1)
                                reg_sel = reg_k_batch[rep_only, :, :][torch.arange(pick.numel(), device=device), pick, :]
                                reg_sel = rectify_norm(reg_sel, min_box_hw=float(cfg["model"]["min_box_hw"]))
                                reg_loss_tar = F.smooth_l1_loss(reg_sel, nb[rep_only].to(reg_sel.dtype))
                                reg_loss_aux = F.smooth_l1_loss(reg_sel, gtb_part[rep_only].to(reg_sel.dtype))
                                reg_loss = (reg_loss_tar + float(cfg["loss"]["aux_box"]) * reg_loss_aux) * isw_part[rep_only].mean()
                            else:
                                reg_loss = torch.zeros((), device=device, dtype=q_loss.dtype)

                            cls_loss = F.cross_entropy(cls_logits_batch, cs.long(), reduction="none")
                            cls_loss = (cls_loss.view(-1, 1) * isw_part).mean()
                            loss = (
                                q_loss
                                + float(cfg["loss"]["lambda_bbox"]) * reg_loss
                                + float(cfg["loss"]["lambda_cls"]) * cls_loss
                            ) / float(cfg["train"]["accum_steps"])

                        scaler.scale(loss).backward()
                        prio_ids.append(ids_part.cpu())
                        prio_vals.append(td.detach().abs().float().cpu().view(-1))
                        loss_running += float(loss.item() * float(cfg["train"]["accum_steps"]))
                        q_running += float(q_loss.item())
                        reg_running += float(reg_loss.item())
                        cls_running += float(cls_loss.item())
                        loss_steps += 1

                    accum += 1
                    if accum % int(cfg["train"]["accum_steps"]) == 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["train"]["max_grad_norm"]))
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)

                        if global_step > int(cfg["train"]["target_warmup_steps"]):
                            with torch.no_grad():
                                for target_param, param in zip(target.parameters(), model.parameters()):
                                    target_param.data.mul_(1.0 - float(cfg["train"]["target_momentum"])).add_(
                                        param.data,
                                        alpha=float(cfg["train"]["target_momentum"]),
                                    )

                        replay.update_priorities(torch.cat(prio_ids, dim=0), torch.cat(prio_vals, dim=0))
                        if device.type == "cuda" and (accum // int(cfg["train"]["accum_steps"])) % empty_every == 0:
                            torch.cuda.empty_cache()
                            torch.cuda.synchronize()

                avg_loss_so_far = loss_running / max(1, loss_steps)
                avg_reward_so_far = total_reward / max(1, step_count)
                avg_loc_so_far = reward_component_sums["localization"] / max(1, step_count)
                avg_cls_so_far = reward_component_sums["classification"] / max(1, step_count)
                avg_det_so_far = reward_component_sums["detection"] / max(1, step_count)
                avg_pen_so_far = (reward_component_sums["fp_penalty"] + reward_component_sums["miss_penalty"] + reward_component_sums["action_penalty"]) / max(1, step_count)
                progress_stage = "update" if replay.ready(int(cfg["train"]["min_replay"])) else "warmup"
                batch_bar.set_postfix(
                    stage=progress_stage,
                    loss=f"{avg_loss_so_far:.4f}",
                    avg_r=f"{avg_reward_so_far:.3f}",
                    loc=f"{avg_loc_so_far:.3f}",
                    cls=f"{avg_cls_so_far:.3f}",
                    eps=f"{eps_by_step(global_step, cfg):.2f}",
                )
                if logger and _should_log_progress(batch_index, num_batches):
                    logger.info(
                        "train progress | epoch=%d/%d | batch=%d/%d | stage=%s | loss=%.4f | avg_reward=%.4f | reward_loc=%.4f | reward_cls=%.4f | reward_det=%.4f | reward_pen=%.4f | elapsed=%s",
                        epoch + 1,
                        epochs,
                        batch_index,
                        num_batches,
                        progress_stage,
                        avg_loss_so_far,
                        avg_reward_so_far,
                        avg_loc_so_far,
                        avg_cls_so_far,
                        avg_det_so_far,
                        avg_pen_so_far,
                        format_seconds(time.time() - train_start),
                    )

            batch_bar.close()

            stage = f"epoch {epoch + 1}/{epochs} finalize"
            hit_sum = sum(per_class_stop_hits.values())
            total_sum = sum(per_class_stop_total.values())
            succ = (hit_sum / total_sum) if total_sum > 0 else 0.0
            tau_iou = max(float(cfg["reward"]["tau_min"]), min(float(cfg["reward"]["tau_max"]), tau_iou + 0.02 * (succ - 0.5)))

            miou_stop = miou_sum_epoch / max(1, miou_count_epoch)
            avg_loss = loss_running / max(1, loss_steps)
            avg_reward = total_reward / max(1, step_count)
            avg_loc_reward = reward_component_sums["localization"] / max(1, step_count)
            avg_cls_reward = reward_component_sums["classification"] / max(1, step_count)
            avg_det_reward = reward_component_sums["detection"] / max(1, step_count)
            avg_fp_penalty = reward_component_sums["fp_penalty"] / max(1, step_count)
            avg_miss_penalty = reward_component_sums["miss_penalty"] / max(1, step_count)
            avg_action_penalty = reward_component_sums["action_penalty"] / max(1, step_count)
            avg_step_penalty = reward_component_sums["step_penalty"] / max(1, step_count)
            avg_repeat_penalty = reward_component_sums["repeat_penalty"] / max(1, step_count)
            avg_idle_penalty = reward_component_sums["idle_penalty"] / max(1, step_count)
            avg_oscillation_penalty = reward_component_sums["oscillation_penalty"] / max(1, step_count)
            avg_boundary_penalty = reward_component_sums["boundary_penalty"] / max(1, step_count)
            avg_iou_term = reward_component_sums["iou_reward"] / max(1, step_count)
            avg_diou_term = reward_component_sums["diou_reward"] / max(1, step_count)
            avg_quality_term = reward_component_sums["quality_reward"] / max(1, step_count)
            avg_cls_gain_term = reward_component_sums["cls_gain_reward"] / max(1, step_count)
            avg_cls_correct_term = reward_component_sums["cls_correct_reward"] / max(1, step_count)
            repeat_rate = behavior_counts["repeat"] / max(1, step_count)
            idle_rate = behavior_counts["idle"] / max(1, step_count)
            oscillation_rate = behavior_counts["oscillation"] / max(1, step_count)
            boundary_rate = behavior_counts["boundary"] / max(1, step_count)
            stop_success_rate = behavior_counts["stop_success"] / max(1, behavior_counts["stop"])
            mean_quality = quality_sum_epoch / max(1, step_count)
            log["epoch"].append(epoch + 1)
            log["loss"].append(avg_loss)
            log["q_loss"].append(q_running / max(1, loss_steps))
            log["reg_loss"].append(reg_running / max(1, loss_steps))
            log["cls_loss"].append(cls_running / max(1, loss_steps))
            log["avg_reward"].append(avg_reward)
            log["reward_localization"].append(avg_loc_reward)
            log["reward_classification"].append(avg_cls_reward)
            log["reward_detection"].append(avg_det_reward)
            log["reward_fp_penalty"].append(avg_fp_penalty)
            log["reward_miss_penalty"].append(avg_miss_penalty)
            log["reward_action_penalty"].append(avg_action_penalty)
            log["reward_step_penalty"].append(avg_step_penalty)
            log["reward_repeat_penalty"].append(avg_repeat_penalty)
            log["reward_idle_penalty"].append(avg_idle_penalty)
            log["reward_oscillation_penalty"].append(avg_oscillation_penalty)
            log["reward_boundary_penalty"].append(avg_boundary_penalty)
            log["reward_iou_term"].append(avg_iou_term)
            log["reward_diou_term"].append(avg_diou_term)
            log["reward_quality_term"].append(avg_quality_term)
            log["reward_cls_gain_term"].append(avg_cls_gain_term)
            log["reward_cls_correct_term"].append(avg_cls_correct_term)
            log["repeat_rate"].append(repeat_rate)
            log["idle_rate"].append(idle_rate)
            log["oscillation_rate"].append(oscillation_rate)
            log["boundary_rate"].append(boundary_rate)
            log["stop_success_rate"].append(stop_success_rate)
            log["mean_quality"].append(mean_quality)
            log["stop_iou@0.5"].append(succ)
            log["miou_stop"].append(miou_stop)
            log["lr"].append(scheduler.get_last_lr()[0])
            scheduler.step()

            epoch_bar.set_postfix(
                loss=f"{avg_loss:.4f}",
                reward=f"{avg_reward:.3f}",
                miou=f"{miou_stop:.3f}",
                tau=f"{tau_iou:.2f}",
                eps=f"{eps_by_step(global_step, cfg):.2f}",
            )

            _save_checkpoint(last_checkpoint, epoch + 1, miou_stop, model, target, encoder, optimizer, cfg)
            if miou_stop >= best_metric:
                best_metric = miou_stop
                _save_checkpoint(best_checkpoint, epoch + 1, miou_stop, model, target, encoder, optimizer, cfg)

            if logger:
                logger.info(
                    "epoch end | epoch=%d/%d | avg_loss=%.4f | avg_reward=%.4f | loc=%.4f | cls=%.4f | det=%.4f | fp_pen=%.4f | miss_pen=%.4f | action_pen=%.4f | step_pen=%.4f | repeat_pen=%.4f | idle_pen=%.4f | osc_pen=%.4f | boundary_pen=%.4f | repeat_rate=%.4f | idle_rate=%.4f | stop_success=%.4f | mean_quality=%.4f | miou_stop=%.4f | elapsed=%s",
                    epoch + 1,
                    epochs,
                    avg_loss,
                    avg_reward,
                    avg_loc_reward,
                    avg_cls_reward,
                    avg_det_reward,
                    avg_fp_penalty,
                    avg_miss_penalty,
                    avg_action_penalty,
                    avg_step_penalty,
                    avg_repeat_penalty,
                    avg_idle_penalty,
                    avg_oscillation_penalty,
                    avg_boundary_penalty,
                    repeat_rate,
                    idle_rate,
                    stop_success_rate,
                    mean_quality,
                    miou_stop,
                    format_seconds(time.time() - train_start),
                )

        epoch_bar.close()

        log_path = write_json(run_dirs["log_dir"] / "train_log.json", log)
        summary_path = write_json(
            run_dirs["output_dir"] / "summary.json",
            {
                "best_metric": best_metric,
                "best_checkpoint": best_checkpoint,
                "last_checkpoint": last_checkpoint,
                "train_log": log_path,
                "elapsed": format_seconds(time.time() - train_start),
            },
        )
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
