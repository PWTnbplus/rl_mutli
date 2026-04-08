# env_vec.py —— 几何/IOU + 盒归一化/像素映射 + 指针/移动 + 强化学习编码动作（GPU就地替换码字）+ ROI GeM
from typing import Tuple, List
import torch
import torch.nn.functional as F
from config import (
    MIN_BOX_HW, MOVE_ACTIONS, ACTION_K, RVQ_LEVELS, RVQ_TOPK,
    STOP_ID, NUM_ACTIONS, SUBSCALE
)

# ---------------- IoU in pixels ----------------
def iou_xyxy(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # a,b: (N,4) [x1,x2,y1,y2] in pixels
    xa1, xa2, ya1, ya2 = a[:,0], a[:,1], a[:,2], a[:,3]
    xb1, xb2, yb1, yb2 = b[:,0], b[:,1], b[:,2], b[:,3]
    x1 = torch.maximum(xa1, xb1); y1 = torch.maximum(ya1, yb1)
    x2 = torch.minimum(xa2, xb2); y2 = torch.minimum(ya2, yb2)
    inter = (x2 - x1).clamp_min(0) * (y2 - y1).clamp_min(0)
    area_a = (xa2 - xa1).clamp_min(0) * (ya2 - ya1).clamp_min(0)
    area_b = (xb2 - xb1).clamp_min(0) * (yb2 - yb1).clamp_min(0)
    union = (area_a + area_b - inter).clamp_min(1e-9)
    return inter / union

# ---------------- Box helpers (norm space [0,1]) ----------------
def rectify_norm(b: torch.Tensor) -> torch.Tensor:
    """
    输入/输出: (B,4) 归一化 [x1,x2,y1,y2]，确保 x1<=x2, y1<=y2 且最小宽高 MIN_BOX_HW
    若输入为网络回归的未归一化量，可先经 sigmoid。
    """
    # 假设网络回归输出在 [0,1] ；若你输出是 logits 可改成 torch.sigmoid(b)
    b = b.clamp(0, 1)
    x1 = torch.minimum(b[:,0], b[:,1])
    x2 = torch.maximum(b[:,0], b[:,1])
    y1 = torch.minimum(b[:,2], b[:,3])
    y2 = torch.maximum(b[:,2], b[:,3])
    bw = (x2 - x1).clamp_min(MIN_BOX_HW)
    bh = (y2 - y1).clamp_min(MIN_BOX_HW)
    cx = 0.5 * (x1 + x2); cy = 0.5 * (y1 + y2)
    x1 = (cx - 0.5 * bw); x2 = (cx + 0.5 * bw)
    y1 = (cy - 0.5 * bh); y2 = (cy + 0.5 * bh)
    out = torch.stack([x1, x2, y1, y2], dim=1)
    return out.clamp(0, 1)

def denorm_to_pixels(bn: torch.Tensor, W: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    # bn: (B,4) norm; W,H: (B,)
    x1 = bn[:,0] * W; x2 = bn[:,1] * W
    y1 = bn[:,2] * H; y2 = bn[:,3] * H
    return torch.stack([x1, x2, y1, y2], dim=1)

# ---------------- ROI GeM on code-grid ----------------
@torch.no_grad()
def roi_gem_from_grid_gpu(z_grid_b: torch.Tensor, boxes_norm: torch.Tensor, p: float = 3.0) -> torch.Tensor:
    """
    z_grid_b: (B,C,Ht,Wt) float16/float32
    boxes_norm: (B,4) norm [x1,x2,y1,y2]
    return: (B,C)
    """
    assert z_grid_b.dim()==4 and boxes_norm.dim()==2
    B, C, Ht, Wt = z_grid_b.shape
    boxes_norm = boxes_norm.to(device=z_grid_b.device, dtype=(torch.float32 if z_grid_b.dtype==torch.float16 else z_grid_b.dtype))
    out = torch.empty((B, C), device=z_grid_b.device, dtype=z_grid_b.dtype)
    for i in range(B):
        x1 = int(torch.floor(boxes_norm[i,0]*Wt).clamp(0, Wt-1).item())
        x2 = int(torch.ceil (boxes_norm[i,1]*Wt).clamp(1, Wt).item()) - 1
        y1 = int(torch.floor(boxes_norm[i,2]*Ht).clamp(0, Ht-1).item())
        y2 = int(torch.ceil (boxes_norm[i,3]*Ht).clamp(1, Ht).item()) - 1
        if x2 < x1: x1 = x2
        if y2 < y1: y1 = y2
        patch = z_grid_b[i, :, y1:y2+1, x1:x2+1].clamp_min(1e-6)
        pooled = patch.pow(p).mean(dim=(1,2)).pow(1.0/p)
        out[i] = pooled.to(z_grid_b.dtype)
    return out

# ---------------- Pointer on grid ----------------
@torch.no_grad()
def init_pointer_from_box(bn: torch.Tensor, grid_hw: Tuple[int,int]):
    Ht, Wt = grid_hw
    cx = (0.5 * (bn[:,0] + bn[:,1]) * Wt).clamp(0, Wt-1)
    cy = (0.5 * (bn[:,2] + bn[:,3]) * Ht).clamp(0, Ht-1)
    return cx, cy  # float

@torch.no_grad()
def token_bounds_in_box(bn: torch.Tensor, grid_hw: Tuple[int,int]):
    Ht, Wt = grid_hw
    x1 = torch.floor(bn[:,0]*Wt).clamp(0, Wt-1)
    x2 = torch.ceil (bn[:,1]*Wt).clamp(1, Wt) - 1
    y1 = torch.floor(bn[:,2]*Ht).clamp(0, Ht-1)
    y2 = torch.ceil (bn[:,3]*Ht).clamp(1, Ht) - 1
    return x1.long(), x2.long(), y1.long(), y2.long()

@torch.no_grad()
def step_pointer_move(cx: torch.Tensor, cy: torch.Tensor, move_id: torch.Tensor,
                      bn: torch.Tensor, grid_hw: Tuple[int,int]):
    # 0← 1→ 2↑ 3↓，指针限制在当前框内的token范围
    Ht, Wt = grid_hw
    dx = torch.tensor([-1, +1, 0, 0], device=cx.device)
    dy = torch.tensor([0, 0, -1, +1], device=cy.device)
    x1,x2,y1,y2 = token_bounds_in_box(bn, grid_hw)
    mv = int(move_id.item())
    cx = (cx + dx[mv]).clamp_min(x1.float()).clamp_max(x2.float())
    cy = (cy + dy[mv]).clamp_min(y1.float()).clamp_max(y2.float())
    return cx, cy

# ---------------- Move box by action ----------------
@torch.no_grad()
def move_box_norm(bn: torch.Tensor, move_id: torch.Tensor, step: float = SUBSCALE) -> torch.Tensor:
    # bn:(B,4) in [0,1]; 0← 1→ 2↑ 3↓
    b = bn.clone()
    w = (b[:,1]-b[:,0]).clamp_min(MIN_BOX_HW)
    h = (b[:,3]-b[:,2]).clamp_min(MIN_BOX_HW)
    dx = torch.zeros_like(w); dy = torch.zeros_like(h)
    mv = int(move_id.item())
    if mv==0: dx = -w*step
    elif mv==1: dx =  w*step
    elif mv==2: dy = -h*step
    elif mv==3: dy =  h*step
    b[:,0] = (b[:,0] + dx).clamp(0,1)
    b[:,1] = (b[:,1] + dx).clamp(0,1)
    b[:,2] = (b[:,2] + dy).clamp(0,1)
    b[:,3] = (b[:,3] + dy).clamp(0,1)
    return rectify_norm(b)

# ---------------- Action encoding/decoding ----------------
def encode_replace(level: torch.Tensor, kth: torch.Tensor) -> torch.Tensor:
    return MOVE_ACTIONS + level * RVQ_TOPK + kth

def decode_replace(action: torch.Tensor):
    rel = (action - MOVE_ACTIONS).clamp(min=0)
    lvl = (rel // RVQ_TOPK).clamp_max(RVQ_LEVELS-1)
    kth = (rel %  RVQ_TOPK).clamp_max(RVQ_TOPK-1)
    return lvl, kth

# ---------------- Replace codes on GPU (in-place) ----------------
@torch.no_grad()
def replace_code_many_gpu(
    z_grid: torch.Tensor,            # (B,C,Ht,Wt) float*
    idx_levels: torch.Tensor,        # (B,RVQ_LEVELS,Ht,Wt) int64
    codebooks: List[torch.Tensor],   # list of (M,C) float32 on same device
    img_idx: torch.Tensor,           # (B,) 保留接口
    cx: torch.Tensor, cy: torch.Tensor,  # (B,) grid coords float/int
    actions: torch.Tensor            # (B,) 全局动作id
):
    """
    在每个样本当前位置 (cy,cx) 执行“替换”：
      - 取对应 RVQ 层 l 的当前码字 id_cur；
      - 以当前 token 向量与该层 codebook 的相似度做 topk，排除 id_cur；
      - 选择第 kth 个候选的新码字 new_id；
      - z_grid[...,y,x] += (code[new_id] - code[id_cur])，并更新 idx_levels。
    """
    B, C, Ht, Wt = z_grid.shape
    cx_i = cx.long().clamp(0, Wt-1)
    cy_i = cy.long().clamp(0, Ht-1)
    lvl, kth = decode_replace(actions)

    for n in range(B):
        l = int(lvl[n].item()); k = int(kth[n].item())
        y = int(cy_i[n].item()); x = int(cx_i[n].item())
        code = codebooks[l]              # (M,C) float32
        id_cur = int(idx_levels[n, l, y, x].item())
        ztok   = z_grid[n, :, y, x].float()       # (C,)
        # 相似度并取候选
        sim = F.normalize(ztok, dim=0) @ F.normalize(code, dim=1).t()  # (M,)
        top_idx = torch.topk(sim, k=RVQ_TOPK+1, largest=True).indices.tolist()
        cand = [ix for ix in top_idx if ix != id_cur][:RVQ_TOPK]
        if not cand:  # 没有可替换候选
            continue
        new_id = cand[min(k, len(cand)-1)]
        delta  = (code[new_id] - code[id_cur]).to(ztok.dtype)
        z_grid[n, :, y, x] = (ztok + delta).to(z_grid.dtype)
        idx_levels[n, l, y, x] = int(new_id)
