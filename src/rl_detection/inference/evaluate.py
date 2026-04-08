from __future__ import annotations

from pathlib import Path

import torch

from ..agents import iou_xyxy
from ..config import build_run_dirs
from ..datasets import format_voc_diagnostic, inspect_voc_dataset, load_samples
from ..utils import write_json
from .predict import RLDetector


def _best_iou(predictions: list[dict], gts: list[tuple[int, list[int]]]) -> float:
    if not predictions or not gts:
        return 0.0
    pred_boxes = torch.tensor([item["box"] for item in predictions], dtype=torch.float32)
    gt_boxes = torch.tensor([item[1] for item in gts], dtype=torch.float32)
    best = 0.0
    for pred in pred_boxes:
        pred_batch = pred.unsqueeze(0).repeat(gt_boxes.size(0), 1)
        best = max(best, float(iou_xyxy(pred_batch, gt_boxes).max().item()))
    return best


def evaluate_split(cfg: dict, checkpoint_path: str | Path, split: str) -> dict:
    detector = RLDetector(cfg=cfg, checkpoint_path=checkpoint_path)
    dataset_report = inspect_voc_dataset(
        data_root=detector.cfg["data"]["root"],
        classes=list(detector.cfg["data"]["classes"]),
        split=split,
        image_set=detector.cfg["data"]["image_set"],
        split_dir=detector.cfg["data"].get("split_dir"),
    )
    samples = load_samples(
        data_root=detector.cfg["data"]["root"],
        classes=list(detector.cfg["data"]["classes"]),
        split=split,
        image_set=detector.cfg["data"]["image_set"],
        split_dir=detector.cfg["data"].get("split_dir"),
    )
    if not samples:
        raise RuntimeError(format_voc_diagnostic(dataset_report, purpose="evaluation"))

    run_dirs = build_run_dirs(detector.cfg, mode="eval", ensure=True)
    split_dir = run_dirs["output_dir"] / split
    split_dir.mkdir(parents=True, exist_ok=True)

    records = []
    iou_values = []
    precision_hits = 0
    detections = 0

    for sample in samples:
        predictions, _ = detector.predict_image(sample["img"])
        best_iou = _best_iou(predictions, sample["gts"])
        if predictions:
            detections += 1
        if best_iou >= 0.5:
            precision_hits += 1
        iou_values.append(best_iou)
        records.append(
            {
                "id": sample["id"],
                "image": sample["img"],
                "num_predictions": len(predictions),
                "best_iou": best_iou,
                "predictions": predictions,
            }
        )

    summary = {
        "split": split,
        "num_images": len(samples),
        "num_detected_images": detections,
        "mean_iou": float(sum(iou_values) / max(1, len(iou_values))),
        "precision_at_0_5": float(precision_hits / max(1, len(samples))),
    }
    per_image_path = write_json(split_dir / "per_image.json", records)
    summary_path = write_json(split_dir / "summary.json", summary)
    return {
        "summary": summary,
        "per_image_json": str(per_image_path),
        "summary_json": str(summary_path),
    }
