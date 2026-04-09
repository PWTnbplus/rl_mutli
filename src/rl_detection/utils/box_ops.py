from __future__ import annotations

import numpy as np


def nms(boxes: list[list[float]], scores: list[float], iou_th: float = 0.5) -> list[int]:
    if not boxes:
        return []
    boxes_arr = np.asarray(boxes, dtype=np.float32)
    scores_arr = np.asarray(scores, dtype=np.float32)
    order = scores_arr.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes_arr[i, 0], boxes_arr[rest, 0])
        yy1 = np.maximum(boxes_arr[i, 2], boxes_arr[rest, 2])
        xx2 = np.minimum(boxes_arr[i, 1], boxes_arr[rest, 1])
        yy2 = np.minimum(boxes_arr[i, 3], boxes_arr[rest, 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        area_i = (boxes_arr[i, 1] - boxes_arr[i, 0]) * (boxes_arr[i, 3] - boxes_arr[i, 2])
        area_r = (boxes_arr[rest, 1] - boxes_arr[rest, 0]) * (boxes_arr[rest, 3] - boxes_arr[rest, 2])
        overlap = inter / (area_i + area_r - inter + 1e-9)
        order = rest[overlap <= iou_th]
    return keep


def class_aware_nms(
    predictions: list[dict],
    *,
    iou_th: float = 0.5,
    max_boxes: int | None = None,
) -> list[dict]:
    if not predictions:
        return []
    grouped: dict[int, list[dict]] = {}
    for prediction in predictions:
        grouped.setdefault(int(prediction["class_id"]), []).append(prediction)

    kept: list[dict] = []
    for class_id, items in grouped.items():
        del class_id
        boxes = [item["box"] for item in items]
        scores = [float(item["score"]) for item in items]
        keep = nms(boxes, scores, iou_th=iou_th)
        kept.extend(items[index] for index in keep)
    kept.sort(key=lambda item: float(item["score"]), reverse=True)
    if max_boxes is not None:
        kept = kept[: int(max_boxes)]
    return kept
