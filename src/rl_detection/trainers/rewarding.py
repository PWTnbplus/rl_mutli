from __future__ import annotations

import torch

from ..agents import iou_xyxy


def diou_xyxy(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    iou = iou_xyxy(a, b)
    xa1, xa2, ya1, ya2 = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    xb1, xb2, yb1, yb2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]

    cxa = 0.5 * (xa1 + xa2)
    cya = 0.5 * (ya1 + ya2)
    cxb = 0.5 * (xb1 + xb2)
    cyb = 0.5 * (yb1 + yb2)
    center_dist = (cxa - cxb).pow(2) + (cya - cyb).pow(2)

    enc_x1 = torch.minimum(xa1, xb1)
    enc_y1 = torch.minimum(ya1, yb1)
    enc_x2 = torch.maximum(xa2, xb2)
    enc_y2 = torch.maximum(ya2, yb2)
    enc_diag = (enc_x2 - enc_x1).clamp_min(1e-6).pow(2) + (enc_y2 - enc_y1).clamp_min(1e-6).pow(2)
    return iou - center_dist / enc_diag


def _normalize_term(x: torch.Tensor, cfg: dict) -> torch.Tensor:
    reward_cfg = cfg["reward"]
    if not bool(reward_cfg["normalize_terms"]):
        return x
    scale = max(1e-6, float(reward_cfg["normalization_scale"]))
    return torch.tanh(x / scale)


def _quality_score(iou: torch.Tensor, diou: torch.Tensor, cls_prob: torch.Tensor, cfg: dict) -> torch.Tensor:
    reward_cfg = cfg["reward"]
    iou_term = float(reward_cfg["quality_iou_weight"]) * iou
    diou_term = float(reward_cfg["quality_diou_weight"]) * ((diou + 1.0) * 0.5)
    cls_term = float(reward_cfg["quality_cls_weight"]) * cls_prob
    denom = max(
        1e-6,
        float(reward_cfg["quality_iou_weight"]) + float(reward_cfg["quality_diou_weight"]) + float(reward_cfg["quality_cls_weight"]),
    )
    return ((iou_term + diou_term + cls_term) / denom).clamp(0.0, 1.0)


def _opposite_move_mask(actions: torch.Tensor, previous_actions: torch.Tensor, move_actions: int) -> torch.Tensor:
    opposite_pairs = ((actions == 0) & (previous_actions == 1)) | ((actions == 1) & (previous_actions == 0))
    opposite_pairs = opposite_pairs | (((actions == 2) & (previous_actions == 3)) | ((actions == 3) & (previous_actions == 2)))
    return opposite_pairs & (actions < move_actions) & (previous_actions < move_actions)


def compute_reward_terms(
    *,
    cfg: dict,
    step: int,
    actions: torch.Tensor,
    previous_actions: torch.Tensor,
    box_norm_prev: torch.Tensor,
    box_norm_next: torch.Tensor,
    box_pix_prev: torch.Tensor,
    box_pix_next: torch.Tensor,
    gt_pix: torch.Tensor,
    p0: torch.Tensor,
    p1: torch.Tensor,
    cls_sel: torch.Tensor,
    tau_iou: float,
    terminal_step: bool,
) -> dict[str, torch.Tensor]:
    reward_cfg = cfg["reward"]
    move_actions = int(cfg["rl"]["move_actions"])
    stop_id = int(cfg["rl"]["stop_id"])

    stop_mask = actions == stop_id
    move_mask = actions < move_actions

    iou0 = iou_xyxy(box_pix_prev, gt_pix).float()
    iou1 = iou_xyxy(box_pix_next, gt_pix).float()
    diou0 = diou_xyxy(box_pix_prev, gt_pix).float()
    diou1 = diou_xyxy(box_pix_next, gt_pix).float()

    cls_prob0 = p0.gather(1, cls_sel.unsqueeze(1)).squeeze(1).float()
    cls_prob1 = p1.gather(1, cls_sel.unsqueeze(1)).squeeze(1).float()
    pred_ok0 = p0.argmax(dim=1).eq(cls_sel).float()
    pred_ok1 = p1.argmax(dim=1).eq(cls_sel).float()

    quality0 = _quality_score(iou0, diou0, cls_prob0, cfg)
    quality1 = _quality_score(iou1, diou1, cls_prob1, cfg)

    loc_iou = _normalize_term(float(reward_cfg["localization_iou_weight"]) * (iou1 - iou0), cfg)
    loc_diou = _normalize_term(float(reward_cfg["localization_diou_weight"]) * (diou1 - diou0), cfg)
    loc_quality = _normalize_term(float(reward_cfg["localization_quality_weight"]) * (quality1 - quality0), cfg)
    localization = loc_iou + loc_diou + loc_quality

    cls_gain = _normalize_term(float(reward_cfg["classification_gain_weight"]) * (cls_prob1 - cls_prob0), cfg)
    cls_correct = _normalize_term(float(reward_cfg["classification_correct_weight"]) * (pred_ok1 - pred_ok0), cfg)
    classification = cls_gain + cls_correct

    detect_success = stop_mask & (iou1 >= tau_iou) & (cls_prob1 >= float(reward_cfg["success_cls_threshold"])) & pred_ok1.bool()
    detection = _normalize_term(
        detect_success.float() * (float(reward_cfg["detection_success_reward"]) + float(reward_cfg["detection_quality_bonus_weight"]) * quality1),
        cfg,
    )

    false_positive_penalty = _normalize_term(
        stop_mask.float() * (~detect_success).float() * float(reward_cfg["false_positive_penalty"]) * (1.0 - quality1),
        cfg,
    )

    terminal_miss_mask = (~stop_mask) if terminal_step else torch.zeros_like(stop_mask)
    miss_penalty = _normalize_term(
        terminal_miss_mask.float() * float(reward_cfg["miss_penalty"]) * (1.0 - quality1),
        cfg,
    )

    progress = float(step) / max(1, int(cfg["rl"]["max_steps"]) - 1)
    step_penalty = _normalize_term(
        torch.full_like(iou1, float(reward_cfg["action_step_penalty"]) * (1.0 + float(reward_cfg["action_step_growth"]) * progress)),
        cfg,
    )

    repeat_mask = actions.eq(previous_actions)
    repeat_penalty = _normalize_term(repeat_mask.float() * float(reward_cfg["action_repeat_penalty"]), cfg)

    idle_mask = move_mask & ((iou1 - iou0).abs() < float(reward_cfg["idle_iou_threshold"]))
    idle_penalty = _normalize_term(idle_mask.float() * float(reward_cfg["action_idle_penalty"]), cfg)

    oscillation_mask = _opposite_move_mask(actions, previous_actions, move_actions)
    oscillation_penalty = _normalize_term(
        oscillation_mask.float() * float(reward_cfg["action_oscillation_penalty"]),
        cfg,
    )

    box_delta = (box_norm_next - box_norm_prev).abs().sum(dim=1)
    boundary_mask = move_mask & (box_delta < float(reward_cfg["boundary_eps"]))
    boundary_penalty = _normalize_term(boundary_mask.float() * float(reward_cfg["boundary_penalty"]), cfg)

    action_penalty = step_penalty + repeat_penalty + idle_penalty + oscillation_penalty + boundary_penalty

    total = localization + classification + detection - false_positive_penalty - miss_penalty - action_penalty
    total = total.clamp(-float(reward_cfg["reward_clip"]), float(reward_cfg["reward_clip"])).to(torch.float32)

    return {
        "total": total,
        "localization": localization.to(torch.float32),
        "classification": classification.to(torch.float32),
        "detection": detection.to(torch.float32),
        "iou_reward": loc_iou.to(torch.float32),
        "diou_reward": loc_diou.to(torch.float32),
        "quality_reward": loc_quality.to(torch.float32),
        "cls_gain_reward": cls_gain.to(torch.float32),
        "cls_correct_reward": cls_correct.to(torch.float32),
        "fp_penalty": false_positive_penalty.to(torch.float32),
        "miss_penalty": miss_penalty.to(torch.float32),
        "action_penalty": action_penalty.to(torch.float32),
        "step_penalty": step_penalty.to(torch.float32),
        "repeat_penalty": repeat_penalty.to(torch.float32),
        "idle_penalty": idle_penalty.to(torch.float32),
        "oscillation_penalty": oscillation_penalty.to(torch.float32),
        "boundary_penalty": boundary_penalty.to(torch.float32),
        "quality": quality1.to(torch.float32),
        "iou": iou1.to(torch.float32),
        "diou": diou1.to(torch.float32),
        "cls_prob": cls_prob1.to(torch.float32),
        "stop_mask": stop_mask,
        "success_mask": detect_success,
        "repeat_mask": repeat_mask,
        "idle_mask": idle_mask,
        "oscillation_mask": oscillation_mask,
        "boundary_mask": boundary_mask,
    }
