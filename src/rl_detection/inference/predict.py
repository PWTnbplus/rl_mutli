from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from ..agents import (
    denorm_to_pixels,
    init_pointer_from_box,
    move_box_norm,
    rectify_norm,
    replace_code_many_gpu,
    roi_gem_from_grid_gpu,
    step_pointer_move,
)
from ..config import build_run_dirs, deep_update
from ..encoders import build_encoder, load_tensor_fast
from ..models import MultiAgentDQN
from ..utils import class_aware_nms, resolve_runtime_device, write_json


def _merge_runtime_cfg(base_cfg: dict, override_cfg: dict) -> dict:
    merged = deepcopy(base_cfg)
    deep_update(merged, override_cfg)
    return merged


def _build_model(cfg: dict) -> MultiAgentDQN:
    return MultiAgentDQN(
        feat_dim=int(cfg["encoder"]["token_dim"]),
        global_dim=int(cfg["encoder"]["token_dim"]),
        n_classes=int(cfg["dataset"]["num_classes"]),
        n_roles=len(cfg["agents"]["agent_roles"]),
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


def _pooled_from_grid(z_grid: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.adaptive_avg_pool2d(z_grid.float(), output_size=1).flatten(1)


def _detach_to_match(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return source.detach().to(device=target.device, dtype=target.dtype)


def _internal_box_to_xyxy(box: list[float] | tuple[float, float, float, float]) -> list[float]:
    x1, x2, y1, y2 = [float(value) for value in box]
    left, right = sorted((x1, x2))
    top, bottom = sorted((y1, y2))
    return [left, top, right, bottom]


def _clamp_box_xyxy(box_xyxy: list[float], image_size: tuple[int, int]) -> list[float]:
    width, height = image_size
    x1, y1, x2, y2 = box_xyxy
    max_x = max(0.0, float(width - 1))
    max_y = max(0.0, float(height - 1))
    x1 = min(max(0.0, x1), max_x)
    x2 = min(max(0.0, x2), max_x)
    y1 = min(max(0.0, y1), max_y)
    y2 = min(max(0.0, y2), max_y)
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    return [x1, y1, x2, y2]


def _prediction_topk(predictions: list[dict], topk: int) -> list[dict]:
    topk = max(1, int(topk))
    top_predictions = sorted(predictions, key=lambda item: float(item["score"]), reverse=True)[:topk]
    return [
        {
            "class_name": item["class_name"],
            "score": round(float(item["score"]), 4),
            "confidence": round(float(item["confidence"]), 4),
            "class_probability": round(float(item["class_probability"]), 4),
            "objectness": round(float(item["objectness"]), 4),
            "presence_probability": round(float(item.get("presence_probability", 0.0)), 4),
            "category_consistency": round(float(item.get("category_consistency", 0.0)), 4),
            "box_xyxy": [round(float(value), 2) for value in item["box_xyxy"]],
            "source": item.get("source", "unknown"),
            "role_name": item.get("role_name", "unknown"),
            "agent_id": int(item.get("agent_id", -1)),
        }
        for item in top_predictions
    ]


class RLDetector:
    def __init__(self, cfg: dict, checkpoint_path: str | Path, device: str | None = None) -> None:
        runtime = resolve_runtime_device(device or cfg["run"]["device"], enable_amp=bool(cfg["training"]["use_amp"]))
        self.device = runtime["device"]
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.cfg = _merge_runtime_cfg(checkpoint["config"], cfg)
        self.model = _build_model(self.cfg).to(self.device).eval()
        self.model.load_state_dict(checkpoint["model_state"], strict=True)

        self.encoder = build_encoder(self.device, self.cfg, use_amp=runtime["use_amp"])
        self.encoder.load_state_dict(checkpoint["encoder_state"], strict=True)
        self.encoder.eval()

        self.codebooks = [level.weight.detach().to(self.device).float() for level in self.encoder.rvq.levels]
        self.checkpoint_path = Path(checkpoint_path)

    def _resolve_thresholds(self, debug_low_thresholds: bool = False) -> dict:
        evaluation = self.cfg["evaluation"]
        thresholds = {
            "confidence_threshold": float(evaluation["confidence_threshold"]),
            "class_threshold": float(evaluation["class_threshold"]),
            "objectness_threshold": float(evaluation["objectness_threshold"]),
            "score_threshold": float(evaluation["score_threshold"]),
            "presence_threshold": float(evaluation["presence_threshold"]),
            "category_threshold": float(evaluation["category_threshold"]),
            "nms_threshold": float(evaluation["nms_threshold"]),
            "max_detections": int(evaluation["max_detections"]),
        }
        if debug_low_thresholds:
            debug_cfg = dict(evaluation.get("debug_low_thresholds", {}))
            for key in (
                "confidence_threshold",
                "class_threshold",
                "objectness_threshold",
                "score_threshold",
                "presence_threshold",
                "category_threshold",
            ):
                if key in debug_cfg:
                    thresholds[key] = float(debug_cfg[key])
        return thresholds

    def _passes_thresholds(self, prediction: dict, thresholds: dict) -> bool:
        return (
            float(prediction["confidence"]) >= float(thresholds["confidence_threshold"])
            and float(prediction["class_probability"]) >= float(thresholds["class_threshold"])
            and float(prediction["objectness"]) >= float(thresholds["objectness_threshold"])
            and float(prediction.get("presence_probability", 1.0)) >= float(thresholds["presence_threshold"])
            and float(prediction.get("category_consistency", 1.0)) >= float(thresholds["category_threshold"])
            and float(prediction["score"]) >= float(thresholds["score_threshold"])
        )

    def _forward_agents(
        self,
        *,
        z_grid: torch.Tensor,
        active: torch.Tensor,
        box_norm: torch.Tensor,
        hist_ids: torch.Tensor,
        cls_tensor: torch.Tensor,
        role_tensor: torch.Tensor,
        class_presence: torch.Tensor,
        peer_messages: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        active_boxes = box_norm.index_select(0, active)
        hist_one_hot = torch.nn.functional.one_hot(
            hist_ids.index_select(0, active),
            int(self.cfg["rl"]["num_actions"]),
        ).reshape(active.numel(), -1).float()
        peer_mean = []
        for global_index in active.tolist():
            others = torch.ones(peer_messages.size(0), dtype=torch.bool, device=self.device)
            others[global_index] = False
            if others.any():
                peer_mean.append(peer_messages[others].mean(dim=0))
            else:
                peer_mean.append(torch.zeros(peer_messages.size(1), device=self.device, dtype=peer_messages.dtype))
        peer_mean = torch.stack(peer_mean, dim=0)
        feat_roi = roi_gem_from_grid_gpu(z_grid.repeat(active.numel(), 1, 1, 1), active_boxes)
        global_feat = _pooled_from_grid(z_grid).repeat(active.numel(), 1)
        q_all, reg_k, cls_logits, obj_logits, message, aux = self.model(
            feat_roi,
            global_feat,
            hist_one_hot,
            cls_tensor.index_select(0, active),
            role_tensor.index_select(0, active),
            active_boxes,
            class_presence.repeat(active.numel(), 1),
            peer_mean,
        )
        return active_boxes, q_all, reg_k, cls_logits, obj_logits, message, aux

    def _decode_predictions(
        self,
        *,
        cls_id: int,
        active_indices: torch.Tensor,
        active_boxes: torch.Tensor,
        q_all: torch.Tensor,
        cls_logits: torch.Tensor,
        obj_logits: torch.Tensor,
        aux: dict[str, torch.Tensor],
        widths: torch.Tensor,
        heights: torch.Tensor,
        role_names: list[str],
        source: str,
        step_index: int,
        action_ids: torch.Tensor | None = None,
    ) -> list[dict]:
        cls_prob = torch.softmax(cls_logits.float(), dim=1)[:, cls_id]
        obj_prob = torch.sigmoid(obj_logits.view(-1))
        stop_conf = torch.sigmoid(q_all[:, int(self.cfg["rl"]["stop_id"])])
        presence_prob = aux["presence_prob"][:, cls_id].float()
        category_consistency = torch.sigmoid(aux["category_consistency_logit"].view(-1).float())
        box_pix = denorm_to_pixels(active_boxes, widths, heights)
        stacked_score = torch.stack(
            [
                stop_conf.float().clamp_min(1e-6),
                cls_prob.clamp_min(1e-6),
                obj_prob.float().clamp_min(1e-6),
                presence_prob.clamp_min(1e-6),
                category_consistency.clamp_min(1e-6),
            ],
            dim=1,
        )
        joint_score = torch.exp(torch.log(stacked_score).mean(dim=1))

        predictions: list[dict] = []
        for local_index, global_index in enumerate(active_indices.tolist()):
            internal_box = [float(value) for value in box_pix[local_index].detach().cpu().tolist()]
            box_xyxy = _clamp_box_xyxy(_internal_box_to_xyxy(internal_box), (int(widths[local_index].item()), int(heights[local_index].item())))
            predictions.append(
                {
                    "class_id": int(cls_id),
                    "class_name": self.cfg["dataset"]["class_names"][cls_id],
                    "role_name": role_names[global_index],
                    "agent_id": int(global_index),
                    "score": float(joint_score[local_index].item()),
                    "confidence": float(stop_conf[local_index].item()),
                    "class_probability": float(cls_prob[local_index].item()),
                    "objectness": float(obj_prob[local_index].item()),
                    "presence_probability": float(presence_prob[local_index].item()),
                    "category_consistency": float(category_consistency[local_index].item()),
                    "box": internal_box,
                    "box_xyxy": [float(value) for value in box_xyxy],
                    "source": source,
                    "step": int(step_index),
                    "action_id": int(action_ids[local_index].item()) if action_ids is not None else None,
                }
            )
        return predictions

    @torch.no_grad()
    def predict_image(
        self,
        image_path: str | Path,
        *,
        debug: bool = False,
        debug_low_thresholds: bool = False,
    ) -> tuple[list[dict], Image.Image, dict]:
        image_path = Path(image_path)
        image = Image.open(image_path).convert("RGB")
        width, height = image.size

        thresholds = self._resolve_thresholds(debug_low_thresholds=debug_low_thresholds)
        x = load_tensor_fast(str(image_path), device=self.device, size=int(self.cfg["encoder"]["image_size"]))
        z_grid, idx_levels, _ = self.encoder(x)
        grid_hw = (z_grid.shape[2], z_grid.shape[3])

        global_feat_image = _pooled_from_grid(z_grid)
        image_presence_logits = self.model.predict_presence_logits(global_feat_image)
        image_presence = torch.sigmoid(image_presence_logits.float()).to(device=self.device)
        predictions: list[dict] = []
        decoded_candidates: list[dict] = []
        per_class_debug: list[dict] = []

        for cls_id in range(int(self.cfg["dataset"]["num_classes"])):
            class_predictions, class_candidates, class_debug = self._run_agents_for_class(
                z_grid=z_grid.clone(),
                idx_levels=idx_levels.clone().long(),
                grid_hw=grid_hw,
                width=width,
                height=height,
                cls_id=cls_id,
                class_presence=image_presence,
                thresholds=thresholds,
                debug=debug,
            )
            decoded_candidates.extend(class_candidates)
            predictions.extend(class_predictions)
            if debug:
                per_class_debug.append(class_debug)

        normal_filtered_count = len(predictions)
        nms_pre_count = len(predictions)
        predictions = class_aware_nms(
            predictions,
            iou_th=float(thresholds["nms_threshold"]),
            max_boxes=int(thresholds["max_detections"]),
        )

        rescue_used = False
        rescue_thresholds = None
        rescue_filtered_count = 0
        if (
            not predictions
            and not debug_low_thresholds
            and bool(self.cfg["evaluation"].get("retry_with_relaxed_thresholds_when_empty", True))
        ):
            rescue_thresholds = self._resolve_thresholds(debug_low_thresholds=True)
            rescue_predictions = [item for item in decoded_candidates if self._passes_thresholds(item, rescue_thresholds)]
            rescue_filtered_count = len(rescue_predictions)
            rescue_predictions = class_aware_nms(
                rescue_predictions,
                iou_th=float(rescue_thresholds["nms_threshold"]),
                max_boxes=int(rescue_thresholds["max_detections"]),
            )
            if rescue_predictions:
                predictions = rescue_predictions
                rescue_used = True

        debug_info = {
            "image_path": str(image_path),
            "input_tensor_shape": list(x.shape),
            "original_image_size": [int(width), int(height)],
            "encoder_grid_shape": list(z_grid.shape),
            "quantized_index_shape": list(idx_levels.shape),
            "thresholds": thresholds,
            "predicted_presence_topk": [
                {
                    "class_name": self.cfg["dataset"]["class_names"][int(index.item())],
                    "score": round(float(score.item()), 4),
                }
                for score, index in zip(
                    torch.topk(image_presence[0], k=min(int(self.cfg["evaluation"]["debug_topk"]), image_presence.size(1))).values,
                    torch.topk(image_presence[0], k=min(int(self.cfg["evaluation"]["debug_topk"]), image_presence.size(1))).indices,
                )
            ],
            "decoded_box_count": int(len(decoded_candidates)),
            "normal_filtered_box_count": int(normal_filtered_count),
            "filtered_box_count": int(len(predictions)),
            "nms_pre_count": int(nms_pre_count),
            "nms_post_count": int(len(predictions)),
            "final_box_count": int(len(predictions)),
            "used_relaxed_threshold_retry": bool(rescue_used),
            "relaxed_thresholds": rescue_thresholds,
            "relaxed_retry_box_count": int(rescue_filtered_count),
            "final_scores_topk": [round(float(item["score"]), 4) for item in sorted(predictions, key=lambda row: float(row["score"]), reverse=True)[: int(self.cfg["evaluation"]["debug_topk"])]],
            "final_labels_topk": [item["class_name"] for item in sorted(predictions, key=lambda row: float(row["score"]), reverse=True)[: int(self.cfg["evaluation"]["debug_topk"])]],
            "final_boxes_topk": [
                [round(float(value), 2) for value in item["box_xyxy"]]
                for item in sorted(predictions, key=lambda row: float(row["score"]), reverse=True)[: int(self.cfg["evaluation"]["debug_topk"])]
            ],
            "per_class": per_class_debug if debug else [],
        }
        annotated = self._draw_predictions(image.copy(), predictions, debug_info=debug_info)
        return predictions, annotated, debug_info

    @torch.no_grad()
    def _run_agents_for_class(
        self,
        *,
        z_grid: torch.Tensor,
        idx_levels: torch.Tensor,
        grid_hw: tuple[int, int],
        width: int,
        height: int,
        cls_id: int,
        class_presence: torch.Tensor,
        thresholds: dict,
        debug: bool = False,
    ) -> tuple[list[dict], list[dict], dict]:
        role_names = list(self.cfg["agents"]["agent_roles"])
        num_agents = min(int(self.cfg["evaluation"]["max_agents"]), len(role_names))
        box_norm = torch.tensor([[0.0, 1.0, 0.0, 1.0]], device=self.device).repeat(num_agents, 1)
        hist_ids = torch.zeros((num_agents, int(self.cfg["rl"]["his_actions"])), dtype=torch.long, device=self.device)
        cls_tensor = torch.full((num_agents,), cls_id, dtype=torch.long, device=self.device)
        role_tensor = torch.arange(num_agents, dtype=torch.long, device=self.device)
        widths = torch.full((num_agents,), float(width), device=self.device)
        heights = torch.full((num_agents,), float(height), device=self.device)
        cx, cy = init_pointer_from_box(box_norm, grid_hw)
        alive = torch.ones(num_agents, dtype=torch.bool, device=self.device)
        peer_messages = torch.zeros((num_agents, int(self.cfg["model"]["message_dim"])), device=self.device)

        predictions: list[dict] = []
        decoded_candidates: list[dict] = []
        stop_candidates = 0
        fallback_candidates = 0
        raw_output_shapes: dict[str, list[int]] = {}

        for step_index in range(int(self.cfg["rl"]["max_steps"])):
            if not alive.any():
                break
            active = alive.nonzero(as_tuple=False).squeeze(1)
            active_boxes, q_all, reg_k, cls_logits, obj_logits, message, aux = self._forward_agents(
                z_grid=z_grid,
                active=active,
                box_norm=box_norm,
                hist_ids=hist_ids,
                cls_tensor=cls_tensor,
                role_tensor=role_tensor,
                class_presence=class_presence,
                peer_messages=peer_messages,
            )
            raw_output_shapes = {
                "q_all": list(q_all.shape),
                "reg_k": list(reg_k.shape),
                "cls_logits": list(cls_logits.shape),
                "obj_logits": list(obj_logits.shape),
                "message": list(message.shape),
                "presence_logits": list(aux["presence_logits"].shape),
                "category_consistency_logit": list(aux["category_consistency_logit"].shape),
            }
            actions = torch.argmax(q_all, dim=1)
            peer_messages.index_copy_(0, active, _detach_to_match(message, peer_messages))

            new_norm = active_boxes.clone()
            move_mask = actions < int(self.cfg["rl"]["move_actions"])
            if move_mask.any():
                for move_id in range(int(self.cfg["rl"]["move_actions"])):
                    local_mask = move_mask & (actions == move_id)
                    if not local_mask.any():
                        continue
                    idx_move = active[local_mask]
                    moved = move_box_norm(
                        new_norm[local_mask],
                        torch.tensor(move_id, device=self.device),
                        step=float(self.cfg["rl"]["subscale"]),
                        min_box_hw=float(self.cfg["encoder"]["min_box_hw"]),
                    )
                    new_norm[local_mask] = moved
                    cx_new, cy_new = step_pointer_move(
                        cx.index_select(0, idx_move),
                        cy.index_select(0, idx_move),
                        torch.tensor(move_id, device=self.device),
                        moved,
                        grid_hw,
                    )
                    cx.index_copy_(0, idx_move, cx_new)
                    cy.index_copy_(0, idx_move, cy_new)

            rep_mask = (actions >= int(self.cfg["rl"]["move_actions"])) & (actions < int(self.cfg["rl"]["stop_id"]))
            if rep_mask.any():
                rep_global = active[rep_mask]
                rep_actions = actions[rep_mask]
                replace_code_many_gpu(
                    z_grid=z_grid,
                    idx_levels=idx_levels,
                    codebooks=self.codebooks,
                    img_idx=torch.zeros(rep_actions.numel(), dtype=torch.long, device=self.device),
                    cx=cx.index_select(0, rep_global),
                    cy=cy.index_select(0, rep_global),
                    actions=rep_actions,
                    move_actions=int(self.cfg["rl"]["move_actions"]),
                    rvq_levels=int(self.cfg["encoder"]["rvq_levels"]),
                    rvq_topk=int(self.cfg["encoder"]["rvq_topk"]),
                )
                picks = (rep_actions - int(self.cfg["rl"]["move_actions"])).clamp(0, int(self.cfg["rl"]["action_k"]) - 1)
                rep_rows = reg_k[rep_mask]
                reg_sel = rep_rows[torch.arange(picks.numel(), device=self.device), picks, :]
                reg_sel = rectify_norm(reg_sel, min_box_hw=float(self.cfg["encoder"]["min_box_hw"]))
                new_norm[rep_mask] = (
                    (1.0 - float(self.cfg["model"]["alpha_blend"])) * new_norm[rep_mask]
                    + float(self.cfg["model"]["alpha_blend"]) * reg_sel
                )

            box_norm.index_copy_(0, active, new_norm)
            hist_next = torch.roll(hist_ids.index_select(0, active), shifts=-1, dims=1)
            hist_next[:, -1] = actions.long()
            hist_ids.index_copy_(0, active, hist_next)

            stop_mask = actions == int(self.cfg["rl"]["stop_id"])
            if stop_mask.any():
                active_stop = active[stop_mask]
                stop_predictions = self._decode_predictions(
                    cls_id=cls_id,
                    active_indices=active_stop,
                    active_boxes=box_norm.index_select(0, active_stop),
                    q_all=q_all[stop_mask],
                    cls_logits=cls_logits[stop_mask],
                    obj_logits=obj_logits[stop_mask],
                    aux={key: value[stop_mask] for key, value in aux.items()},
                    widths=widths.index_select(0, active_stop),
                    heights=heights.index_select(0, active_stop),
                    role_names=role_names,
                    source="stop",
                    step_index=step_index,
                    action_ids=actions[stop_mask],
                )
                stop_candidates += len(stop_predictions)
                decoded_candidates.extend(stop_predictions)
                predictions.extend(item for item in stop_predictions if self._passes_thresholds(item, thresholds))
                alive[active_stop] = False

        if alive.any() and bool(self.cfg["evaluation"]["force_finalize_on_max_steps"]):
            active = alive.nonzero(as_tuple=False).squeeze(1)
            active_boxes, q_all, _, cls_logits, obj_logits, _, aux = self._forward_agents(
                z_grid=z_grid,
                active=active,
                box_norm=box_norm,
                hist_ids=hist_ids,
                cls_tensor=cls_tensor,
                role_tensor=role_tensor,
                class_presence=class_presence,
                peer_messages=peer_messages,
            )
            raw_output_shapes = {
                "q_all": list(q_all.shape),
                "reg_k": raw_output_shapes.get("reg_k", []),
                "cls_logits": list(cls_logits.shape),
                "obj_logits": list(obj_logits.shape),
                "message": raw_output_shapes.get("message", []),
                "presence_logits": list(aux["presence_logits"].shape),
                "category_consistency_logit": list(aux["category_consistency_logit"].shape),
            }
            fallback_predictions = self._decode_predictions(
                cls_id=cls_id,
                active_indices=active,
                active_boxes=active_boxes,
                q_all=q_all,
                cls_logits=cls_logits,
                obj_logits=obj_logits,
                aux=aux,
                widths=widths.index_select(0, active),
                heights=heights.index_select(0, active),
                role_names=role_names,
                source="max_step_fallback",
                step_index=int(self.cfg["rl"]["max_steps"]),
                action_ids=torch.argmax(q_all, dim=1),
            )
            fallback_candidates += len(fallback_predictions)
            decoded_candidates.extend(fallback_predictions)
            predictions.extend(item for item in fallback_predictions if self._passes_thresholds(item, thresholds))

        class_debug = {
            "class_id": int(cls_id),
            "class_name": self.cfg["dataset"]["class_names"][cls_id],
            "raw_output_shapes": raw_output_shapes,
            "decoded_box_count": int(len(decoded_candidates)),
            "filtered_box_count": int(len(predictions)),
            "stop_candidate_count": int(stop_candidates),
            "fallback_candidate_count": int(fallback_candidates),
            "top_candidates": _prediction_topk(decoded_candidates, topk=int(self.cfg["evaluation"]["debug_topk"])) if debug else [],
            "top_filtered": _prediction_topk(predictions, topk=int(self.cfg["evaluation"]["debug_topk"])) if debug else [],
        }
        return predictions, decoded_candidates, class_debug

    def _draw_predictions(self, image: Image.Image, predictions: list[dict], *, debug_info: dict | None = None) -> Image.Image:
        palette = self.cfg["visualization"]["palette"]
        draw = ImageDraw.Draw(image)
        image_size = image.size
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", 16)
        except Exception:
            font = ImageFont.load_default()

        line_width = max(2, int(round(min(image_size) / 240.0)))
        draw_count = 0

        for index, prediction in enumerate(predictions):
            box_xyxy = prediction.get("box_xyxy") or _internal_box_to_xyxy(prediction["box"])
            x1, y1, x2, y2 = _clamp_box_xyxy(box_xyxy, image_size)
            if x2 <= x1 or y2 <= y1:
                continue
            color = palette[index % len(palette)]
            draw.rectangle([x1, y1, x2, y2], outline=color, width=line_width)
            label = f"{prediction['class_name']} {prediction['score']:.2f}"
            bbox = draw.textbbox((x1, y1), label, font=font)
            draw.rectangle([bbox[0] - 2, bbox[1] - 2, bbox[2] + 2, bbox[3] + 2], fill=color)
            draw.text((x1, bbox[1] - 2), label, fill="white", font=font)
            draw_count += 1

        if debug_info is not None:
            debug_info["final_draw_count"] = int(draw_count)
        return image


def run_inference(
    cfg: dict,
    checkpoint_path: str | Path,
    image_path: str | Path,
    *,
    debug: bool = False,
    debug_low_thresholds: bool = False,
) -> dict:
    detector = RLDetector(cfg=cfg, checkpoint_path=checkpoint_path)
    predictions, annotated, debug_info = detector.predict_image(
        image_path,
        debug=debug,
        debug_low_thresholds=debug_low_thresholds,
    )
    run_dirs = build_run_dirs(detector.cfg, mode="infer", ensure=True)

    image_path = Path(image_path)
    image_output = run_dirs["output_dir"] / f"{image_path.stem}.pred.jpg"
    json_output = run_dirs["output_dir"] / f"{image_path.stem}.pred.json"
    annotated.save(image_output)

    debug_info["save_path"] = str(image_output)
    payload = {
        "image": str(image_path),
        "checkpoint": str(checkpoint_path),
        "predictions": predictions,
    }
    if debug:
        payload["debug"] = debug_info
    write_json(json_output, payload)
    return {
        "annotated_image": str(image_output),
        "prediction_json": str(json_output),
        "predictions": predictions,
        "debug": debug_info,
    }
