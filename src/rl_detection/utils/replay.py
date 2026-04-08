from __future__ import annotations

import torch
import torch.nn.functional as F


class TensorReplayCPU:
    def __init__(
        self,
        capacity: int,
        feat_dim: int,
        his_actions: int,
        num_actions: int,
        per_alpha: float,
        per_eps: float,
        pin_memory: bool = False,
    ) -> None:
        self.capacity = int(capacity)
        self.feat_dim = feat_dim
        self.his_actions = his_actions
        self.num_actions = num_actions
        self.per_alpha = per_alpha
        self.per_eps = per_eps
        self.ptr = 0
        self.full = False
        memory_kwargs = {"pin_memory": True} if pin_memory else {}

        self.feat = torch.empty((self.capacity, feat_dim), dtype=torch.float16, **memory_kwargs)
        self.feat_next = torch.empty((self.capacity, feat_dim), dtype=torch.float16, **memory_kwargs)
        self.hist = torch.empty((self.capacity, his_actions), dtype=torch.uint8, **memory_kwargs)
        self.cls = torch.empty((self.capacity,), dtype=torch.int16, **memory_kwargs)
        self.aid = torch.empty((self.capacity,), dtype=torch.uint8, **memory_kwargs)
        self.box = torch.empty((self.capacity, 4), dtype=torch.float16, **memory_kwargs)
        self.act = torch.empty((self.capacity, 1), dtype=torch.uint8, **memory_kwargs)
        self.rew = torch.empty((self.capacity, 1), dtype=torch.float16, **memory_kwargs)
        self.nbox = torch.empty((self.capacity, 4), dtype=torch.float16, **memory_kwargs)
        self.gtb = torch.empty((self.capacity, 4), dtype=torch.float16, **memory_kwargs)
        self.prio = torch.ones((self.capacity,), dtype=torch.float32)

    def __len__(self) -> int:
        return self.capacity if self.full else self.ptr

    def ready(self, batch_size: int) -> bool:
        return len(self) >= batch_size

    @torch.no_grad()
    def add_batch(
        self,
        feat: torch.Tensor,
        feat_next: torch.Tensor,
        hist_ids: torch.Tensor,
        cls: torch.Tensor,
        aid: torch.Tensor,
        box: torch.Tensor,
        act: torch.Tensor,
        rew: torch.Tensor,
        nbox: torch.Tensor,
        gtb: torch.Tensor,
        td_abs: torch.Tensor | None = None,
    ) -> None:
        batch = feat.size(0)
        idx = torch.arange(self.ptr, self.ptr + batch) % self.capacity
        self.feat[idx] = feat.to(torch.float16, non_blocking=True).cpu()
        self.feat_next[idx] = feat_next.to(torch.float16, non_blocking=True).cpu()
        self.hist[idx] = hist_ids.to(torch.uint8, non_blocking=True).cpu()
        self.cls[idx] = cls.to(torch.int16, non_blocking=True).cpu()
        self.aid[idx] = aid.to(torch.uint8, non_blocking=True).cpu()
        self.box[idx] = box.to(torch.float16, non_blocking=True).cpu()
        self.act[idx] = act.to(torch.uint8, non_blocking=True).cpu()
        self.rew[idx] = rew.to(torch.float16, non_blocking=True).cpu()
        self.nbox[idx] = nbox.to(torch.float16, non_blocking=True).cpu()
        self.gtb[idx] = gtb.to(torch.float16, non_blocking=True).cpu()
        if td_abs is not None:
            self.prio[idx] = td_abs.detach().abs().to(torch.float32).cpu().view(-1) + self.per_eps
        else:
            self.prio[idx] = self.prio.max().clamp_min(1.0)
        self.ptr = int((self.ptr + batch) % self.capacity)
        if self.ptr == 0:
            self.full = True

    @torch.no_grad()
    def sample(self, batch_size: int) -> tuple[torch.Tensor, ...]:
        length = len(self)
        prob = self.prio[:length].pow(self.per_alpha)
        prob = prob / (prob.sum() + 1e-8)
        ids = torch.multinomial(prob, batch_size, replacement=True)
        weights = (length * prob[ids]).reciprocal().clamp_max(1e4)
        weights = weights / weights.max()
        hist_ids = self.hist.index_select(0, ids).long()
        hist_one_hot = F.one_hot(hist_ids, num_classes=self.num_actions).reshape(batch_size, -1).to(torch.float32)
        return (
            ids,
            self.feat.index_select(0, ids),
            self.feat_next.index_select(0, ids),
            hist_one_hot,
            self.cls.index_select(0, ids).to(torch.int64),
            self.aid.index_select(0, ids).to(torch.int64),
            self.box.index_select(0, ids).to(torch.float16),
            self.act.index_select(0, ids).to(torch.int64),
            self.rew.index_select(0, ids).to(torch.float16),
            self.nbox.index_select(0, ids).to(torch.float16),
            self.gtb.index_select(0, ids).to(torch.float16),
            weights.view(-1, 1),
        )

    @torch.no_grad()
    def update_priorities(self, ids: torch.Tensor, new_prio: torch.Tensor) -> None:
        priorities = new_prio.detach().abs().to(torch.float32).cpu().view(-1) + self.per_eps
        self.prio.index_copy_(0, ids.cpu(), priorities)
