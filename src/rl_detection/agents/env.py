from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn.functional as F


def iou_xyxy(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    xa1, xa2, ya1, ya2 = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    xb1, xb2, yb1, yb2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    x1 = torch.maximum(xa1, xb1)
    y1 = torch.maximum(ya1, yb1)
    x2 = torch.minimum(xa2, xb2)
    y2 = torch.minimum(ya2, yb2)
    inter = (x2 - x1).clamp_min(0) * (y2 - y1).clamp_min(0)
    area_a = (xa2 - xa1).clamp_min(0) * (ya2 - ya1).clamp_min(0)
    area_b = (xb2 - xb1).clamp_min(0) * (yb2 - yb1).clamp_min(0)
    union = (area_a + area_b - inter).clamp_min(1e-9)
    return inter / union


def rectify_norm(boxes: torch.Tensor, min_box_hw: float) -> torch.Tensor:
    boxes = boxes.clamp(0, 1)
    x1 = torch.minimum(boxes[:, 0], boxes[:, 1])
    x2 = torch.maximum(boxes[:, 0], boxes[:, 1])
    y1 = torch.minimum(boxes[:, 2], boxes[:, 3])
    y2 = torch.maximum(boxes[:, 2], boxes[:, 3])
    bw = (x2 - x1).clamp_min(min_box_hw)
    bh = (y2 - y1).clamp_min(min_box_hw)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    x1 = cx - 0.5 * bw
    x2 = cx + 0.5 * bw
    y1 = cy - 0.5 * bh
    y2 = cy + 0.5 * bh
    return torch.stack([x1, x2, y1, y2], dim=1).clamp(0, 1)


def denorm_to_pixels(boxes_norm: torch.Tensor, widths: torch.Tensor, heights: torch.Tensor) -> torch.Tensor:
    x1 = boxes_norm[:, 0] * widths
    x2 = boxes_norm[:, 1] * widths
    y1 = boxes_norm[:, 2] * heights
    y2 = boxes_norm[:, 3] * heights
    return torch.stack([x1, x2, y1, y2], dim=1)


@torch.no_grad()
def roi_gem_from_grid_gpu(z_grid_b: torch.Tensor, boxes_norm: torch.Tensor, p: float = 3.0) -> torch.Tensor:
    batch, channels, height, width = z_grid_b.shape
    boxes_norm = boxes_norm.to(
        device=z_grid_b.device,
        dtype=torch.float32 if z_grid_b.dtype == torch.float16 else z_grid_b.dtype,
    )
    out = torch.empty((batch, channels), device=z_grid_b.device, dtype=z_grid_b.dtype)
    for index in range(batch):
        x1 = int(torch.floor(boxes_norm[index, 0] * width).clamp(0, width - 1).item())
        x2 = int(torch.ceil(boxes_norm[index, 1] * width).clamp(1, width).item()) - 1
        y1 = int(torch.floor(boxes_norm[index, 2] * height).clamp(0, height - 1).item())
        y2 = int(torch.ceil(boxes_norm[index, 3] * height).clamp(1, height).item()) - 1
        if x2 < x1:
            x1 = x2
        if y2 < y1:
            y1 = y2
        patch = z_grid_b[index, :, y1 : y2 + 1, x1 : x2 + 1].clamp_min(1e-6)
        out[index] = patch.pow(p).mean(dim=(1, 2)).pow(1.0 / p).to(z_grid_b.dtype)
    return out


@torch.no_grad()
def init_pointer_from_box(boxes_norm: torch.Tensor, grid_hw: Tuple[int, int]):
    height, width = grid_hw
    cx = (0.5 * (boxes_norm[:, 0] + boxes_norm[:, 1]) * width).clamp(0, width - 1)
    cy = (0.5 * (boxes_norm[:, 2] + boxes_norm[:, 3]) * height).clamp(0, height - 1)
    return cx, cy


@torch.no_grad()
def token_bounds_in_box(boxes_norm: torch.Tensor, grid_hw: Tuple[int, int]):
    height, width = grid_hw
    x1 = torch.floor(boxes_norm[:, 0] * width).clamp(0, width - 1)
    x2 = torch.ceil(boxes_norm[:, 1] * width).clamp(1, width) - 1
    y1 = torch.floor(boxes_norm[:, 2] * height).clamp(0, height - 1)
    y2 = torch.ceil(boxes_norm[:, 3] * height).clamp(1, height) - 1
    return x1.long(), x2.long(), y1.long(), y2.long()


@torch.no_grad()
def step_pointer_move(
    cx: torch.Tensor,
    cy: torch.Tensor,
    move_id: torch.Tensor,
    boxes_norm: torch.Tensor,
    grid_hw: Tuple[int, int],
):
    dx = torch.tensor([-1, 1, 0, 0], device=cx.device)
    dy = torch.tensor([0, 0, -1, 1], device=cy.device)
    x1, x2, y1, y2 = token_bounds_in_box(boxes_norm, grid_hw)
    move = int(move_id.item())
    cx = (cx + dx[move]).clamp_min(x1.float()).clamp_max(x2.float())
    cy = (cy + dy[move]).clamp_min(y1.float()).clamp_max(y2.float())
    return cx, cy


@torch.no_grad()
def move_box_norm(
    boxes_norm: torch.Tensor,
    move_id: torch.Tensor,
    step: float,
    min_box_hw: float,
) -> torch.Tensor:
    boxes = boxes_norm.clone()
    width = (boxes[:, 1] - boxes[:, 0]).clamp_min(min_box_hw)
    height = (boxes[:, 3] - boxes[:, 2]).clamp_min(min_box_hw)
    dx = torch.zeros_like(width)
    dy = torch.zeros_like(height)
    move = int(move_id.item())
    if move == 0:
        dx = -width * step
    elif move == 1:
        dx = width * step
    elif move == 2:
        dy = -height * step
    elif move == 3:
        dy = height * step
    boxes[:, 0] = (boxes[:, 0] + dx).clamp(0, 1)
    boxes[:, 1] = (boxes[:, 1] + dx).clamp(0, 1)
    boxes[:, 2] = (boxes[:, 2] + dy).clamp(0, 1)
    boxes[:, 3] = (boxes[:, 3] + dy).clamp(0, 1)
    return rectify_norm(boxes, min_box_hw=min_box_hw)


def decode_replace(action: torch.Tensor, move_actions: int, rvq_topk: int, rvq_levels: int):
    rel = (action - move_actions).clamp(min=0)
    level = (rel // rvq_topk).clamp_max(rvq_levels - 1)
    kth = (rel % rvq_topk).clamp_max(rvq_topk - 1)
    return level, kth


@torch.no_grad()
def replace_code_many_gpu(
    z_grid: torch.Tensor,
    idx_levels: torch.Tensor,
    codebooks: List[torch.Tensor],
    img_idx: torch.Tensor,
    cx: torch.Tensor,
    cy: torch.Tensor,
    actions: torch.Tensor,
    move_actions: int,
    rvq_levels: int,
    rvq_topk: int,
):
    _, _, height, width = z_grid.shape
    cx_i = cx.long().clamp(0, width - 1)
    cy_i = cy.long().clamp(0, height - 1)
    level, kth = decode_replace(actions, move_actions=move_actions, rvq_topk=rvq_topk, rvq_levels=rvq_levels)

    for index in range(actions.size(0)):
        img = int(img_idx[index].item())
        lvl = int(level[index].item())
        choice = int(kth[index].item())
        y = int(cy_i[index].item())
        x = int(cx_i[index].item())
        code = codebooks[lvl]
        current_id = int(idx_levels[img, lvl, y, x].item())
        token = z_grid[img, :, y, x].float()
        sim = F.normalize(token, dim=0) @ F.normalize(code, dim=1).t()
        top_idx = torch.topk(sim, k=rvq_topk + 1, largest=True).indices.tolist()
        candidates = [item for item in top_idx if item != current_id][:rvq_topk]
        if not candidates:
            continue
        new_id = candidates[min(choice, len(candidates) - 1)]
        delta = (code[new_id] - code[current_id]).to(token.dtype)
        z_grid[img, :, y, x] = (token + delta).to(z_grid.dtype)
        idx_levels[img, lvl, y, x] = int(new_id)
