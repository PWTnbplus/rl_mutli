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
from ..utils import nms, resolve_runtime_device, write_json


def _merge_runtime_cfg(base_cfg: dict, override_cfg: dict) -> dict:
    merged = deepcopy(base_cfg)
    deep_update(merged, override_cfg)
    return merged


def _build_model(cfg: dict) -> MultiAgentDQN:
    return MultiAgentDQN(
        feat_dim=int(cfg["model"]["code_dim"]),
        n_classes=len(cfg["data"]["classes"]),
        n_actions=int(cfg["rl"]["num_actions"]),
        action_k=int(cfg["rl"]["action_k"]),
        move_actions=int(cfg["rl"]["move_actions"]),
        his_actions=int(cfg["rl"]["his_actions"]),
        min_box_hw=float(cfg["model"]["min_box_hw"]),
        use_checkpoint=bool(cfg["model"]["use_checkpoint"]),
    )


class RLDetector:
    def __init__(self, cfg: dict, checkpoint_path: str | Path, device: str | None = None) -> None:
        runtime = resolve_runtime_device(device or cfg["run"]["device"], enable_amp=bool(cfg["train"]["use_amp"]))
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

    @torch.no_grad()
    def predict_image(self, image_path: str | Path) -> tuple[list[dict], Image.Image]:
        image_path = Path(image_path)
        image = Image.open(image_path).convert("RGB")
        width, height = image.size

        x = load_tensor_fast(str(image_path), device=self.device, size=int(self.cfg["model"]["image_size"]))
        z_grid, idx_levels, _ = self.encoder(x)
        grid_hw = (z_grid.shape[2], z_grid.shape[3])

        predictions = []
        for cls_id in range(len(self.cfg["data"]["classes"])):
            for agent_id in range(int(self.cfg["infer"]["max_agents"])):
                candidate = self._run_agent(
                    z_grid=z_grid.clone(),
                    idx_levels=idx_levels.clone().long(),
                    grid_hw=grid_hw,
                    width=width,
                    height=height,
                    cls_id=cls_id,
                    agent_id=agent_id,
                )
                if candidate is not None:
                    predictions.append(candidate)

        if predictions:
            keep = nms(
                [item["box"] for item in predictions],
                [item["score"] for item in predictions],
                iou_th=float(self.cfg["infer"]["nms_iou"]),
            )
            predictions = [predictions[index] for index in keep[: int(self.cfg["infer"]["max_boxes"])]]

        annotated = self._draw_predictions(image.copy(), predictions)
        return predictions, annotated

    @torch.no_grad()
    def _run_agent(
        self,
        z_grid: torch.Tensor,
        idx_levels: torch.Tensor,
        grid_hw: tuple[int, int],
        width: int,
        height: int,
        cls_id: int,
        agent_id: int,
    ) -> dict | None:
        box_norm = torch.tensor([[0.0, 1.0, 0.0, 1.0]], device=self.device)
        hist_ids = torch.zeros((1, int(self.cfg["rl"]["his_actions"])), dtype=torch.long, device=self.device)
        cls_tensor = torch.tensor([cls_id], dtype=torch.long, device=self.device)
        agent_tensor = torch.tensor([agent_id], dtype=torch.long, device=self.device)
        widths = torch.tensor([float(width)], device=self.device)
        heights = torch.tensor([float(height)], device=self.device)
        cx, cy = init_pointer_from_box(box_norm, grid_hw)
        best_candidate = None

        for _ in range(int(self.cfg["rl"]["max_steps"])):
            hist_one_hot = torch.nn.functional.one_hot(hist_ids, int(self.cfg["rl"]["num_actions"])).reshape(1, -1).float()
            feat_roi = roi_gem_from_grid_gpu(z_grid, box_norm)
            q_all, reg_k, cls_logits = self.model(feat_roi, hist_one_hot, cls_tensor, agent_tensor, box_norm)
            action = int(torch.argmax(q_all, dim=1).item())

            if action < int(self.cfg["rl"]["move_actions"]):
                box_norm = move_box_norm(
                    box_norm,
                    torch.tensor(action, device=self.device),
                    step=float(self.cfg["rl"]["subscale"]),
                    min_box_hw=float(self.cfg["model"]["min_box_hw"]),
                )
                cx, cy = step_pointer_move(cx, cy, torch.tensor(action, device=self.device), box_norm, grid_hw)
            elif action < int(self.cfg["rl"]["stop_id"]):
                action_tensor = torch.tensor([action], device=self.device)
                replace_code_many_gpu(
                    z_grid=z_grid,
                    idx_levels=idx_levels,
                    codebooks=self.codebooks,
                    img_idx=torch.zeros((1,), dtype=torch.long, device=self.device),
                    cx=cx,
                    cy=cy,
                    actions=action_tensor,
                    move_actions=int(self.cfg["rl"]["move_actions"]),
                    rvq_levels=int(self.cfg["model"]["rvq_levels"]),
                    rvq_topk=int(self.cfg["model"]["rvq_topk"]),
                )
                pick = action - int(self.cfg["rl"]["move_actions"])
                reg_sel = rectify_norm(reg_k[:, pick, :], min_box_hw=float(self.cfg["model"]["min_box_hw"]))
                box_norm = (1.0 - float(self.cfg["model"]["alpha_blend"])) * box_norm + float(self.cfg["model"]["alpha_blend"]) * reg_sel
            else:
                cls_prob = torch.softmax(cls_logits, dim=1)[0]
                prob = float(cls_prob[cls_id].item())
                conf = float(torch.sigmoid(q_all.max()).item())
                box_pix = denorm_to_pixels(box_norm, widths, heights)[0].detach().cpu().tolist()
                score = conf * prob
                candidate = {
                    "class_id": cls_id,
                    "class_name": self.cfg["data"]["classes"][cls_id],
                    "agent_id": agent_id,
                    "score": score,
                    "confidence": conf,
                    "class_probability": prob,
                    "box": [float(box_pix[0]), float(box_pix[1]), float(box_pix[2]), float(box_pix[3])],
                }
                if best_candidate is None or candidate["score"] > best_candidate["score"]:
                    best_candidate = candidate
                if conf >= float(self.cfg["infer"]["conf_th"]) and prob >= float(self.cfg["infer"]["cls_th"]):
                    return candidate
                if bool(self.cfg["infer"]["stop_on_low_conf"]):
                    break

            hist_ids = torch.roll(hist_ids, shifts=-1, dims=1)
            hist_ids[:, -1] = action

        return best_candidate

    def _draw_predictions(self, image: Image.Image, predictions: list[dict]) -> Image.Image:
        palette = self.cfg["visualization"]["palette"]
        draw = ImageDraw.Draw(image)
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", 16)
        except Exception:
            font = ImageFont.load_default()

        for index, prediction in enumerate(predictions):
            x1, x2, y1, y2 = prediction["box"]
            color = palette[index % len(palette)]
            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
            label = f"{prediction['class_name']} {prediction['score']:.2f}"
            bbox = draw.textbbox((x1, y1), label, font=font)
            draw.rectangle([bbox[0] - 2, bbox[1] - 2, bbox[2] + 2, bbox[3] + 2], fill=color)
            draw.text((x1, bbox[1] - 2), label, fill="white", font=font)
        return image


def run_inference(cfg: dict, checkpoint_path: str | Path, image_path: str | Path) -> dict:
    detector = RLDetector(cfg=cfg, checkpoint_path=checkpoint_path)
    predictions, annotated = detector.predict_image(image_path)
    run_dirs = build_run_dirs(detector.cfg, mode="infer", ensure=True)

    image_path = Path(image_path)
    image_output = run_dirs["output_dir"] / f"{image_path.stem}.pred.jpg"
    json_output = run_dirs["output_dir"] / f"{image_path.stem}.pred.json"
    annotated.save(image_output)
    write_json(
        json_output,
        {
            "image": str(image_path),
            "checkpoint": str(checkpoint_path),
            "predictions": predictions,
        },
    )
    return {
        "annotated_image": str(image_output),
        "prediction_json": str(json_output),
        "predictions": predictions,
    }
