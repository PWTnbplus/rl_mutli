from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint_sequential


def box_pe(xyxy: torch.Tensor, dim: int = 32) -> torch.Tensor:
    batch = xyxy.size(0)
    dim = max(16, dim)
    half = dim // 2
    pe_dtype = torch.float32 if xyxy.device.type == "cpu" and xyxy.dtype in (torch.float16, torch.bfloat16) else xyxy.dtype
    coords = torch.stack([xyxy[:, 0], xyxy[:, 1], xyxy[:, 2], xyxy[:, 3]], dim=1).to(pe_dtype)
    freqs = torch.arange(half, device=xyxy.device, dtype=pe_dtype)
    freqs = 1.0 / (10000.0 ** (2 * freqs / float(half)))
    pe = []
    for index in range(4):
        value = coords[:, index].unsqueeze(1) * freqs.unsqueeze(0)
        pe.extend([torch.sin(value), torch.cos(value)])
    encoded = torch.cat(pe, dim=1)
    return F.layer_norm(encoded, encoded.shape[1:])[:, :dim].view(batch, dim)


class MultiAgentDQN(nn.Module):
    def __init__(
        self,
        feat_dim: int,
        n_classes: int,
        n_actions: int,
        action_k: int,
        move_actions: int,
        his_actions: int,
        min_box_hw: float,
        use_checkpoint: bool,
    ) -> None:
        super().__init__()
        self.n_actions = n_actions
        self.action_k = action_k
        self.move_actions = move_actions
        self.min_box_hw = min_box_hw
        self.use_checkpoint = bool(use_checkpoint)

        self.cls_emb = nn.Embedding(n_classes, 32)
        self.agent_emb = nn.Embedding(32, 8)

        in_dim = feat_dim + (n_actions * his_actions) + 32 + 8 + 32
        self.fc1 = nn.Linear(in_dim, 256)
        self.act1 = nn.GELU()
        self.dropout = nn.Dropout(0.1)
        self.fc2 = nn.Linear(256, 192)
        self.act2 = nn.GELU()

        self.val_head = nn.Linear(192, 1)
        self.adv_move = nn.Linear(192, move_actions)
        self.adv_rep = nn.Linear(192, action_k)
        self.reg_rep = nn.Linear(192, action_k * 4)
        self.adv_stop = nn.Linear(192, 1)
        self.cls_head = nn.Linear(192, n_classes)

    def _backbone(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_checkpoint and not torch.jit.is_scripting() and not torch.jit.is_tracing():
            blocks = [self.fc1, self.act1, self.dropout, self.fc2, self.act2]
            return checkpoint_sequential(blocks, segments=2, input=x)
        x = self.act1(self.fc1(x))
        x = self.dropout(x)
        return self.act2(self.fc2(x))

    def forward(
        self,
        feat_roi: torch.Tensor,
        act_hist: torch.Tensor,
        cls_id: torch.Tensor,
        agent_id: torch.Tensor,
        cur_box: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cls_emb = self.cls_emb(torch.clamp(cls_id.long(), 0, self.cls_emb.num_embeddings - 1))
        agent_emb = self.agent_emb(torch.remainder(agent_id.long(), self.agent_emb.num_embeddings))
        box_emb = box_pe(cur_box, dim=32)
        x = torch.cat([feat_roi, act_hist, cls_emb, agent_emb, box_emb], dim=1)
        x = self._backbone(x)

        value = self.val_head(x)
        adv_move = self.adv_move(x)
        adv_rep = self.adv_rep(x)
        adv_stop = self.adv_stop(x).squeeze(1)

        q_move = value + adv_move
        q_rep = value + adv_rep
        q_stop = value.squeeze(1) + (adv_stop - adv_stop.mean())
        q_all = torch.cat([q_move, q_rep, q_stop.unsqueeze(1)], dim=1)

        reg_k = self.reg_rep(x).view(-1, self.action_k, 4)
        cls_logits = self.cls_head(x)
        return q_all, reg_k, cls_logits
