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


class ResidualGate(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualAdapter(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultiAgentDQN(nn.Module):
    def __init__(
        self,
        *,
        feat_dim: int,
        global_dim: int,
        n_classes: int,
        n_roles: int,
        n_actions: int,
        action_k: int,
        move_actions: int,
        his_actions: int,
        use_checkpoint: bool,
        hidden_dim: int = 256,
        fusion_dim: int = 192,
        message_dim: int = 64,
        class_embedding_dim: int = 32,
        role_embedding_dim: int = 16,
        class_presence_dim: int = 64,
        presence_teacher_blend: float = 0.20,
    ) -> None:
        super().__init__()
        self.n_actions = int(n_actions)
        self.action_k = int(action_k)
        self.move_actions = int(move_actions)
        self.his_actions = int(his_actions)
        self.use_checkpoint = bool(use_checkpoint)
        self.n_classes = int(n_classes)
        self.n_roles = max(1, int(n_roles))
        self.presence_teacher_blend = float(presence_teacher_blend)

        self.cls_emb = nn.Embedding(self.n_classes, class_embedding_dim)
        self.cls_query = nn.Embedding(self.n_classes, fusion_dim)
        self.role_emb = nn.Embedding(self.n_roles, role_embedding_dim)

        self.local_proj = nn.Linear(feat_dim, fusion_dim)
        self.global_proj = nn.Linear(global_dim, fusion_dim)
        self.global_presence_head = nn.Sequential(
            nn.Linear(global_dim, fusion_dim),
            nn.GELU(),
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, self.n_classes),
        )
        self.hist_proj = nn.Linear(n_actions * his_actions, 96)
        self.presence_proj = nn.Sequential(
            nn.Linear(self.n_classes, class_presence_dim),
            nn.GELU(),
            nn.LayerNorm(class_presence_dim),
        )
        self.peer_proj = nn.Sequential(
            nn.Linear(message_dim, message_dim),
            nn.GELU(),
            nn.LayerNorm(message_dim),
        )
        self.box_proj = nn.Linear(32, fusion_dim)
        self.class_query_proj = nn.Linear(class_embedding_dim + fusion_dim, fusion_dim)

        in_dim = (fusion_dim * 2) + 96 + role_embedding_dim + 32 + class_presence_dim + message_dim
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act1 = nn.GELU()
        self.drop1 = nn.Dropout(0.1)
        self.fc2 = nn.Linear(hidden_dim, fusion_dim)
        self.act2 = nn.GELU()
        self.drop2 = nn.Dropout(0.1)

        self.token_residual = ResidualAdapter(fusion_dim * 2, fusion_dim, fusion_dim)
        self.token_gate = ResidualGate(fusion_dim * 3, fusion_dim, fusion_dim)

        self.category_residual = ResidualAdapter((fusion_dim * 3) + class_presence_dim, fusion_dim, fusion_dim)
        self.category_gate = ResidualGate((fusion_dim * 2) + class_presence_dim, fusion_dim, fusion_dim)

        self.geometry_residual = ResidualAdapter((fusion_dim * 2) + 32, fusion_dim, fusion_dim)
        self.geometry_gate = ResidualGate((fusion_dim * 2) + 32, fusion_dim, fusion_dim)

        self.shared_state_residual = ResidualAdapter((fusion_dim * 2) + message_dim + role_embedding_dim, fusion_dim, fusion_dim)
        self.shared_state_gate = ResidualGate((fusion_dim * 2) + message_dim + role_embedding_dim, fusion_dim, fusion_dim)

        self.role_adapters = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(fusion_dim, fusion_dim),
                    nn.GELU(),
                    nn.Linear(fusion_dim, fusion_dim),
                )
                for _ in range(self.n_roles)
            ]
        )
        self.role_gate = ResidualGate(fusion_dim + role_embedding_dim + class_presence_dim, fusion_dim, fusion_dim)
        self.collaboration_head = nn.Sequential(
            nn.Linear((fusion_dim * 2) + message_dim, fusion_dim),
            nn.GELU(),
            nn.Linear(fusion_dim, 1),
        )

        self.proto_features = nn.Linear(fusion_dim, fusion_dim, bias=False)
        self.classifier = nn.Linear(fusion_dim, self.n_classes)
        self.class_prototypes = nn.Parameter(torch.empty(self.n_classes, fusion_dim))
        self.prototype_scale = nn.Parameter(torch.tensor(2.2))

        self.category_consistency_head = nn.Sequential(
            nn.Linear((fusion_dim * 2) + class_presence_dim, fusion_dim),
            nn.GELU(),
            nn.Linear(fusion_dim, 1),
        )
        self.message_head = nn.Linear(fusion_dim, message_dim)
        self.val_head = nn.Linear(fusion_dim, 1)
        self.adv_move = nn.Linear(fusion_dim, move_actions)
        self.adv_rep = nn.Linear(fusion_dim, action_k)
        self.adv_stop = nn.Linear(fusion_dim, 1)
        self.reg_rep = nn.Linear(fusion_dim, action_k * 4)
        self.obj_head = nn.Linear(fusion_dim, 1)

        nn.init.normal_(self.class_prototypes, std=0.02)

    def _backbone(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_checkpoint and not torch.jit.is_scripting() and not torch.jit.is_tracing():
            blocks = [self.fc1, self.act1, self.drop1, self.fc2, self.act2, self.drop2]
            return checkpoint_sequential(blocks, segments=2, input=x, use_reentrant=False)
        x = self.act1(self.fc1(x))
        x = self.drop1(x)
        x = self.act2(self.fc2(x))
        return self.drop2(x)

    def predict_presence_logits(self, global_feat: torch.Tensor) -> torch.Tensor:
        compute_dtype = self.local_proj.weight.dtype
        return self.global_presence_head(global_feat.to(dtype=compute_dtype))

    def _mix_presence(self, class_presence: torch.Tensor, global_feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        presence_logits = self.predict_presence_logits(global_feat)
        predicted_presence = torch.sigmoid(presence_logits.float()).to(presence_logits.dtype)
        teacher_presence = class_presence.float().to(predicted_presence.dtype)
        mixed_presence = torch.lerp(predicted_presence, teacher_presence, self.presence_teacher_blend)
        return mixed_presence, presence_logits

    def _prototype_logits(self, state: torch.Tensor) -> torch.Tensor:
        proto_state = F.normalize(self.proto_features(state), dim=1)
        prototypes = F.normalize(self.class_prototypes.to(dtype=proto_state.dtype), dim=1)
        scale = torch.clamp(self.prototype_scale.exp(), min=1.0, max=32.0)
        return scale * torch.matmul(proto_state, prototypes.t())

    def forward(
        self,
        feat_roi: torch.Tensor,
        global_feat: torch.Tensor,
        act_hist: torch.Tensor,
        cls_id: torch.Tensor,
        role_id: torch.Tensor,
        cur_box: torch.Tensor,
        class_presence: torch.Tensor,
        peer_message: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        compute_dtype = self.local_proj.weight.dtype
        feat_roi = feat_roi.to(dtype=compute_dtype)
        global_feat = global_feat.to(dtype=compute_dtype)
        act_hist = act_hist.to(dtype=compute_dtype)
        cur_box = cur_box.to(dtype=compute_dtype)
        class_presence = class_presence.to(dtype=compute_dtype)
        peer_message = peer_message.to(dtype=compute_dtype)

        cls_id = torch.clamp(cls_id.long(), 0, self.cls_emb.num_embeddings - 1)
        role_id = torch.remainder(role_id.long(), self.n_roles)
        cls_emb = self.cls_emb(cls_id)
        cls_query = self.cls_query(cls_id)
        role_emb = self.role_emb(role_id)

        local_feat = self.local_proj(feat_roi)
        global_feat_proj = self.global_proj(global_feat)
        hist_feat = self.hist_proj(act_hist)
        box_emb = box_pe(cur_box, dim=32).to(dtype=compute_dtype)
        box_feat = self.box_proj(box_emb)
        mixed_presence, presence_logits = self._mix_presence(class_presence, global_feat)
        presence_feat = self.presence_proj(mixed_presence.float()).to(dtype=compute_dtype)
        peer_feat = self.peer_proj(peer_message)
        class_query = self.class_query_proj(torch.cat([cls_emb, cls_query], dim=1))

        base = torch.cat([local_feat, global_feat_proj, hist_feat, role_emb, box_emb, presence_feat, peer_feat], dim=1)
        base_state = self._backbone(base)

        token_res = self.token_residual(torch.cat([local_feat, global_feat_proj], dim=1))
        token_gate = self.token_gate(torch.cat([base_state, local_feat, global_feat_proj], dim=1))
        token_state = base_state + token_gate * token_res

        category_res = self.category_residual(torch.cat([token_state, class_query, local_feat, presence_feat], dim=1))
        category_gate = self.category_gate(torch.cat([token_state, class_query, presence_feat], dim=1))

        geometry_res = self.geometry_residual(torch.cat([token_state, local_feat + box_feat, box_emb], dim=1))
        geometry_gate = self.geometry_gate(torch.cat([token_state, local_feat + box_feat, box_emb], dim=1))

        shared_res = self.shared_state_residual(torch.cat([token_state, global_feat_proj, peer_feat, role_emb], dim=1))
        shared_gate = self.shared_state_gate(torch.cat([token_state, global_feat_proj, peer_feat, role_emb], dim=1))

        role_delta = torch.zeros_like(token_state)
        for index, adapter in enumerate(self.role_adapters):
            mask = role_id == index
            if mask.any():
                role_delta[mask] = adapter(token_state[mask])
        role_gate = self.role_gate(torch.cat([token_state, role_emb, presence_feat], dim=1))

        fused_state = token_state
        fused_state = fused_state + category_gate * category_res
        fused_state = fused_state + geometry_gate * geometry_res
        fused_state = fused_state + shared_gate * shared_res
        fused_state = fused_state + role_gate * role_delta

        proto_logits = self._prototype_logits(fused_state)
        cls_logits = self.classifier(fused_state) + proto_logits

        target_prototypes = F.normalize(self.class_prototypes.index_select(0, cls_id).to(dtype=fused_state.dtype), dim=1)
        category_consistency_logit = self.category_consistency_head(
            torch.cat([fused_state, target_prototypes, presence_feat], dim=1)
        )
        collaboration_logit = self.collaboration_head(torch.cat([fused_state, shared_res, peer_feat], dim=1))

        value = self.val_head(fused_state)
        adv_move = self.adv_move(fused_state + 0.2 * geometry_res)
        adv_rep = self.adv_rep(fused_state + 0.3 * category_res + 0.3 * geometry_res)
        adv_stop = self.adv_stop(fused_state + 0.25 * shared_res + 0.25 * category_res).squeeze(1)

        q_move = value + adv_move
        q_rep = value + adv_rep
        q_stop = value.squeeze(1) + (adv_stop - adv_stop.mean())
        q_all = torch.cat([q_move, q_rep, q_stop.unsqueeze(1)], dim=1)

        reg_k = self.reg_rep(fused_state + geometry_gate * geometry_res).view(-1, self.action_k, 4)
        obj_logit = self.obj_head(fused_state + 0.25 * geometry_res + 0.15 * category_res) + 0.2 * category_consistency_logit
        message_seed = fused_state + 0.25 * shared_res + 0.15 * category_res
        message = torch.tanh(self.message_head(message_seed))

        aux = {
            "presence_logits": presence_logits,
            "presence_prob": torch.sigmoid(presence_logits.float()).to(fused_state.dtype),
            "category_consistency_logit": category_consistency_logit,
            "category_logits": proto_logits,
            "collaboration_logit": collaboration_logit,
            "token_state": token_state,
            "category_state": category_res,
            "geometry_state": geometry_res,
            "shared_state": shared_res,
        }
        return q_all, reg_k, cls_logits, obj_logit, message, aux
