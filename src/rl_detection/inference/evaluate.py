from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import torch

from ..agents import iou_xyxy
from ..config import build_run_dirs
from ..datasets import format_voc_diagnostic, inspect_voc_dataset, load_samples
from ..utils import write_json
from .predict import RLDetector


def _voc2007_ap(recalls: list[float], precisions: list[float]) -> float:
    ap = 0.0
    for threshold in [value / 10.0 for value in range(11)]:
        candidates = [precision for recall, precision in zip(recalls, precisions) if recall >= threshold]
        ap += max(candidates) if candidates else 0.0
    return ap / 11.0


def _evaluate_class(class_id: int, predictions: list[dict], gt_index: dict[str, list[dict]], iou_threshold: float) -> dict:
    predictions = sorted(predictions, key=lambda item: float(item["score"]), reverse=True)
    tp = []
    fp = []
    total_gt = sum(len(items) for items in gt_index.values())
    matched = {image_id: [False] * len(items) for image_id, items in gt_index.items()}

    for prediction in predictions:
        image_id = str(prediction["image_id"])
        gts = gt_index.get(image_id, [])
        if not gts:
            tp.append(0.0)
            fp.append(1.0)
            continue
        pred_box = torch.tensor(prediction["box"], dtype=torch.float32).unsqueeze(0).repeat(len(gts), 1)
        gt_boxes = torch.tensor([gt["box"] for gt in gts], dtype=torch.float32)
        ious = iou_xyxy(pred_box, gt_boxes)
        best_iou, best_index = float(ious.max().item()), int(ious.argmax().item())
        if best_iou >= iou_threshold and not matched[image_id][best_index]:
            matched[image_id][best_index] = True
            tp.append(1.0)
            fp.append(0.0)
        else:
            tp.append(0.0)
            fp.append(1.0)

    tp_cum = []
    fp_cum = []
    tp_sum = fp_sum = 0.0
    for tp_item, fp_item in zip(tp, fp):
        tp_sum += tp_item
        fp_sum += fp_item
        tp_cum.append(tp_sum)
        fp_cum.append(fp_sum)

    recalls = [value / max(1, total_gt) for value in tp_cum]
    precisions = [tp_value / max(1e-6, tp_value + fp_value) for tp_value, fp_value in zip(tp_cum, fp_cum)]
    return {
        "class_id": class_id,
        "num_gt": total_gt,
        "num_predictions": len(predictions),
        "recall": recalls[-1] if recalls else 0.0,
        "precision": precisions[-1] if precisions else 0.0,
        "ap50": _voc2007_ap(recalls, precisions) if predictions or total_gt else 0.0,
    }


def evaluate_split(cfg: dict, checkpoint_path: str | Path, split: str) -> dict:
    detector = RLDetector(cfg=cfg, checkpoint_path=checkpoint_path)
    dataset_report = inspect_voc_dataset(
        data_root=detector.cfg["dataset"]["root"],
        classes=list(detector.cfg["dataset"]["class_names"]),
        split=split,
        image_set=detector.cfg["dataset"]["image_set"],
        split_dir=detector.cfg["dataset"].get("split_dir"),
    )
    samples = load_samples(
        data_root=detector.cfg["dataset"]["root"],
        classes=list(detector.cfg["dataset"]["class_names"]),
        split=split,
        image_set=detector.cfg["dataset"]["image_set"],
        split_dir=detector.cfg["dataset"].get("split_dir"),
    )
    if not samples:
        raise RuntimeError(format_voc_diagnostic(dataset_report, purpose="evaluation"))

    run_dirs = build_run_dirs(detector.cfg, mode="eval", ensure=True)
    split_dir = run_dirs["output_dir"] / split
    split_dir.mkdir(parents=True, exist_ok=True)

    records = []
    all_predictions: dict[int, list[dict]] = defaultdict(list)
    gt_by_class: dict[int, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))

    for sample in samples:
        predictions, _ = detector.predict_image(sample["img"])
        for prediction in predictions:
            prediction = dict(prediction)
            prediction["image_id"] = sample["id"]
            all_predictions[int(prediction["class_id"])].append(prediction)
        for cls_id, box in sample["gts"]:
            gt_by_class[int(cls_id)][sample["id"]].append({"box": box})
        records.append(
            {
                "id": sample["id"],
                "image": sample["img"],
                "classes_present": sample["class_names_present"],
                "num_predictions": len(predictions),
                "predictions": predictions,
            }
        )

    per_class = []
    for class_id, class_name in enumerate(detector.cfg["dataset"]["class_names"]):
        metrics = _evaluate_class(
            class_id=class_id,
            predictions=all_predictions.get(class_id, []),
            gt_index=gt_by_class.get(class_id, {}),
            iou_threshold=float(detector.cfg["evaluation"]["iou_threshold"]),
        )
        metrics["class_name"] = class_name
        per_class.append(metrics)

    summary = {
        "split": split,
        "num_images": len(samples),
        "metric": detector.cfg["evaluation"]["metric"],
        "mAP50": float(sum(item["ap50"] for item in per_class) / max(1, len(per_class))),
        "per_class": per_class,
    }
    per_image_path = write_json(split_dir / "per_image.json", records)
    summary_path = write_json(split_dir / "summary.json", summary)
    return {
        "summary": summary,
        "per_image_json": str(per_image_path),
        "summary_json": str(summary_path),
    }
