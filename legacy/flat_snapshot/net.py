# net.py — Dueling + 编码动作头（TorchScript 兼容）
from typing import Tuple
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint_sequential
from config import (NUM_ACTIONS, ACTION_K, MOVE_ACTIONS, STOP_ID,
                    HIS_ACTIONS, CLASSES, MIN_BOX_HW, USE_CHECKPOINT)

NCLS = len(CLASSES)

def box_pe(xyxy: torch.Tensor, dim: int = 32) -> torch.Tensor:
    B = xyxy.size(0); dim = max(16, dim); half = dim // 2
    coords = torch.stack([xyxy[:,0], xyxy[:,1], xyxy[:,2], xyxy[:,3]], 1)
    freqs = torch.arange(half, device=xyxy.device, dtype=xyxy.dtype)
    freqs = 1.0 / (10000.0 ** (2 * freqs / float(half)))
    pe = []
    for k in range(4):
        v = coords[:,k].unsqueeze(1) * freqs.unsqueeze(0)
        pe += [torch.sin(v), torch.cos(v)]
    pe = torch.cat(pe, 1)
    return F.layer_norm(pe, pe.shape[1:])[:, :dim]

class MultiAgentDQN(nn.Module):
    def __init__(self, fdim: int = 256, n_actions: int = NUM_ACTIONS, his_actions: int = HIS_ACTIONS):
        super().__init__()
        assert n_actions == MOVE_ACTIONS + ACTION_K + 1
        self.n_actions = n_actions

        # 将“是否使用checkpoint”作为模块属性，便于 TorchScript/trace 控制
        self.use_checkpoint: bool = bool(USE_CHECKPOINT)

        # 嵌入
        self.cls_emb   = nn.Embedding(NCLS, 32)
        self.agent_emb = nn.Embedding(32, 8)  # 32 个智能体槽位

        in_dim = fdim + (n_actions * his_actions) + 32 + 8 + 32
        h1, h2 = 256, 192
        self.fc1 = nn.Linear(in_dim, h1)
        self.fc2 = nn.Linear(h1,  h2)

        # 头
        self.val_head = nn.Linear(h2, 1)
        self.adv_move = nn.Linear(h2, MOVE_ACTIONS)
        self.adv_rep  = nn.Linear(h2, ACTION_K)
        self.reg_rep  = nn.Linear(h2, ACTION_K*4)
        self.adv_stop = nn.Linear(h2, 1)
        self.cls_head = nn.Linear(h2, self.cls_emb.num_embeddings)

    @staticmethod
    def rectify_norm_xyxy(b: torch.Tensor) -> torch.Tensor:
        b = torch.sigmoid(b).float()
        x1, x2 = torch.minimum(b[:,0], b[:,1]), torch.maximum(b[:,0], b[:,1])
        y1, y2 = torch.minimum(b[:,2], b[:,3]), torch.maximum(b[:,2], b[:,3])
        x2 = torch.maximum(x2, x1 + MIN_BOX_HW)
        y2 = torch.maximum(y2, y1 + MIN_BOX_HW)
        return torch.stack([x1,x2,y1,y2], 1)

    def _backbone(self, z):
        # 在 scripting / tracing 模式下禁用 checkpoint；导出时走普通前向
        if self.use_checkpoint and (not torch.jit.is_scripting()) and (not torch.jit.is_tracing()):
            blocks = [self.fc1, nn.GELU(), nn.Dropout(0.1), self.fc2, nn.GELU()]
            x = checkpoint_sequential(blocks, segments=2, input=z)
        else:
            x = F.gelu(self.fc1(z)); x = F.dropout(x, 0.10, self.training)
            x = F.gelu(self.fc2(x))
        return x

    def forward(self, feat_roi, act_hist, cls_id, agent_id, cur_box) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        max_cls_idx = int(self.cls_emb.num_embeddings) - 1
        cls_e = self.cls_emb(torch.clamp(cls_id.long(), 0, max_cls_idx))

        max_agent = int(self.agent_emb.num_embeddings)
        agt_e = self.agent_emb(torch.remainder(agent_id.long(), max_agent))

        box_e = box_pe(cur_box, dim=32)
        z = torch.cat([feat_roi, act_hist, cls_e, agt_e, box_e], 1)
        x = self._backbone(z)

        V = self.val_head(x)
        A_move = self.adv_move(x)
        A_rep  = self.adv_rep(x)
        A_stop = self.adv_stop(x).squeeze(1)

        A_all = torch.cat([A_move, A_rep], 1)
        A_all = A_all - A_all.mean(dim=1, keepdim=True)

        q_move = V + A_move
        q_rep  = V + A_rep
        q_stop = (V.squeeze(1) + (A_stop - A_stop.mean()))
        q_all  = torch.cat([q_move, q_rep, q_stop.unsqueeze(1)], 1)

        reg_k  = self.reg_rep(x).view(-1, ACTION_K, 4)
        cls_logits = self.cls_head(x)
        return q_all, reg_k, cls_logits
