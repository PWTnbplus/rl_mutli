# replay.py — CPU-PER
import torch, torch.nn.functional as F
from config import NUM_ACTIONS, HIS_ACTIONS, PER_ALPHA, PER_EPS

class TensorReplayCPU:
    def __init__(self, capacity: int, feat_dim: int, pin_memory: bool=True):
        self.N = int(capacity); self.C = feat_dim; self.H = HIS_ACTIONS
        self.ptr = 0; self.full = False
        pm = dict(pin_memory=True) if pin_memory else {}
        self.feat      = torch.empty((self.N, self.C), dtype=torch.float16, **pm)
        self.feat_next = torch.empty((self.N, self.C), dtype=torch.float16, **pm)
        self.hist = torch.empty((self.N, self.H), dtype=torch.uint8, **pm)
        self.cls  = torch.empty((self.N,), dtype=torch.int16, **pm)
        self.aid  = torch.empty((self.N,), dtype=torch.uint8, **pm)
        self.box  = torch.empty((self.N,4), dtype=torch.float16, **pm)
        self.act  = torch.empty((self.N,1), dtype=torch.uint8, **pm)
        self.rew  = torch.empty((self.N,1), dtype=torch.float16, **pm)
        self.nbox = torch.empty((self.N,4), dtype=torch.float16, **pm)
        self.gtb  = torch.empty((self.N,4), dtype=torch.float16, **pm)
        self.prio = torch.ones((self.N,), dtype=torch.float32)

    def __len__(self): return self.N if self.full else self.ptr
    def ready(self, k): return len(self) >= k

    @torch.no_grad()
    def add_batch(self, feat, feat_next, hist_ids, cls, aid, box, act, rew, nbox, gtb, td_abs=None):
        B = feat.size(0)
        idx = torch.arange(self.ptr, self.ptr+B) % self.N
        self.feat[idx]      = feat.to(torch.float16, non_blocking=True).cpu()
        self.feat_next[idx] = feat_next.to(torch.float16, non_blocking=True).cpu()
        self.hist[idx]      = hist_ids.to(torch.uint8, non_blocking=True).cpu()
        self.cls[idx]       = cls.to(torch.int16, non_blocking=True).cpu()
        self.aid[idx]       = aid.to(torch.uint8, non_blocking=True).cpu()
        self.box[idx]       = box.to(torch.float16, non_blocking=True).cpu()
        self.act[idx]       = act.to(torch.uint8, non_blocking=True).cpu()
        self.rew[idx]       = rew.to(torch.float16, non_blocking=True).cpu()
        self.nbox[idx]      = nbox.to(torch.float16, non_blocking=True).cpu()
        self.gtb[idx]       = gtb.to(torch.float16, non_blocking=True).cpu()
        if td_abs is not None:
            p = td_abs.detach().abs().to(torch.float32).cpu().view(-1)
            self.prio[idx] = p + PER_EPS
        else:
            self.prio[idx] = self.prio.max().clamp_min(1.0)
        self.ptr = int((self.ptr + B) % self.N)
        if self.ptr == 0: self.full = True

    @torch.no_grad()
    def sample(self, batch: int, beta: float):
        L = len(self); pr = self.prio[:L].pow(PER_ALPHA)
        prob = pr / (pr.sum() + 1e-8)
        ids = torch.multinomial(prob, batch, replacement=True)
        w = (L * prob[ids]).reciprocal().clamp_max(1e4)
        w = w / w.max()
        feat      = self.feat.index_select(0, ids)
        feat_next = self.feat_next.index_select(0, ids)
        hist_ids  = self.hist.index_select(0, ids).long()
        hist_one  = F.one_hot(hist_ids, num_classes=NUM_ACTIONS).reshape(batch, -1).to(torch.float32)
        cls  = self.cls.index_select(0, ids).to(torch.int64)
        aid  = self.aid.index_select(0, ids).to(torch.int64)
        box  = self.box.index_select(0, ids).to(torch.float16)
        act  = self.act.index_select(0, ids).to(torch.int64)
        rew  = self.rew.index_select(0, ids).to(torch.float16)
        nbox = self.nbox.index_select(0, ids).to(torch.float16)
        gtb  = self.gtb.index_select(0, ids).to(torch.float16)
        return ids, feat, feat_next, hist_one, cls, aid, box, act, rew, nbox, gtb, w.view(-1,1)

    @torch.no_grad()
    def update_priorities(self, ids: torch.Tensor, new_prio: torch.Tensor):
        newp = new_prio.detach().abs().to(torch.float32).cpu().view(-1) + PER_EPS
        self.prio.index_copy_(0, ids.cpu(), newp)
