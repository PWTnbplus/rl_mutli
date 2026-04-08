# encoders.py — PeRVQEncoder：冻结轻骨干 + 残差向量量化（RVQ）+ GeM
import torch, torch.nn as nn, torch.nn.functional as F
from torchvision import models
import cv2

from config import (
    IMG_SIZE, STRIDE, CODE_DIM,
    RVQ_LEVELS, RVQ_M,
    TABLE_FP16, TABLE_BATCH, TABLE_WORKERS,
    USE_AMP, ALLOW_TF32
)

if ALLOW_TF32:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

class GeM(nn.Module):
    def __init__(self, p=3.0, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(3.0))
        self.eps = eps
    def forward(self, x):
        x = x.clamp(min=self.eps).pow(self.p)
        x = torch.mean(x, dim=(2,3), keepdim=True).pow(1.0/self.p)
        return x.flatten(1)

def _mnetv3_small_backbone():
    try:
        w = models.MobileNet_V3_Small_Weights.DEFAULT
        m = models.mobilenet_v3_small(weights=w)
    except Exception:
        m = models.mobilenet_v3_small(pretrained=True)
    feats = m.features.eval()
    for p in feats.parameters(): p.requires_grad_(False)
    return feats, 576

class RVQ(nn.Module):
    def __init__(self, levels=RVQ_LEVELS, code_dim=CODE_DIM, M=RVQ_M):
        super().__init__()
        self.levels = nn.ModuleList([nn.Embedding(M, code_dim) for _ in range(levels)])
        for emb in self.levels:
            nn.init.normal_(emb.weight, std=0.02)

    @torch.no_grad()
    def forward(self, x):  # x:(B,C,H,W)
        B,C,H,W = x.shape
        R = x.permute(0,2,3,1).contiguous().view(-1, C)  # (BHW,C)
        out = torch.zeros_like(R)
        idxs = []
        for emb in self.levels:
            code = emb.weight.data                 # (M,C)
            r = F.normalize(R - out, dim=1)
            c = F.normalize(code, dim=1).t()       # (C,M)
            sim = r @ c                            # (BHW,M)
            ix  = sim.argmax(1)                    # (BHW,)
            e   = code[ix]                         # (BHW,C)
            out = out + e
            idxs.append(ix.view(B, H, W))
        z = out.view(B, H, W, C).permute(0,3,1,2).contiguous()
        idx = torch.stack(idxs, dim=1)            # (B,L,H,W)
        return z, idx

class PeRVQEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        feats, cin = _mnetv3_small_backbone()
        self.feats = feats
        self.proj  = nn.Conv2d(cin, CODE_DIM, 1, bias=False)
        self.rvq   = RVQ()
        self.gem   = GeM()
        for p in self.parameters(): p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x):  # x:(B,3,H,W)[0,1]
        x = x.to(memory_format=torch.channels_last)
        with torch.cuda.amp.autocast(enabled=USE_AMP):
            f  = self.feats(x)            # (B,576,h,w)
            z0 = self.proj(f)             # (B,256,h,w)
            z, idx = self.rvq(z0)         # (B,256,h,w), (B,L,h,w)
            zg = self.gem(z)              # (B,256)
        return z, idx, zg

def build_encoder(device):
    return PeRVQEncoder().to(device).eval()

@torch.no_grad()
def load_tensor_fast(path: str, device, size: int = IMG_SIZE):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    im = cv2.resize(im, (size, size), interpolation=cv2.INTER_LINEAR)
    x  = torch.from_numpy(im).permute(2,0,1).float()/255.0
    return x.unsqueeze(0).to(device)

@torch.no_grad()
def build_token_table(encoder, samples, device):
    """
    生成 token 表：
      z_grid_cpu: (N,C,h,w)  fp16/32
      idx_cpu:    (N,L,h,w)  int16
      id2idx:     dict(sample_id -> row)
      grid_hw:    (h,w)
      codebooks:  list[L] of (M,C)
    """
    from torch.utils.data import DataLoader, Dataset

    class _DS(Dataset):
        def __init__(self, arr): self.arr = arr
        def __len__(self): return len(self.arr)
        def __getitem__(self, i):
            s = self.arr[i]
            return s["id"], s["img"], s["size"]

    def _collate(b):
        ids=[t[0] for t in b]; ps=[t[1] for t in b]; sz=[t[2] for t in b]
        return ids, ps, sz

    dl = DataLoader(_DS(samples), batch_size=TABLE_BATCH, shuffle=False,
                    num_workers=TABLE_WORKERS, pin_memory=True, collate_fn=_collate)

    x0 = load_tensor_fast(samples[0]["img"], device)
    z0, _, _ = encoder(x0)
    _, C, H, W = z0.shape
    N = len(samples)

    dtype = torch.float16 if TABLE_FP16 else torch.float32
    z_grid_cpu = torch.empty((N, C, H, W), dtype=dtype, pin_memory=True)
    idx_cpu    = torch.empty((N, RVQ_LEVELS, H, W), dtype=torch.int16, pin_memory=True)
    id2idx = {}

    ofs=0
    for ids, paths, _ in dl:
        xs = [load_tensor_fast(p, device) for p in paths]
        x  = torch.cat(xs, 0)
        z, idx, _ = encoder(x)                          # GPU
        z = (z.half() if TABLE_FP16 else z.float()).cpu()
        idx = idx.cpu().short()
        B2 = z.size(0)
        z_grid_cpu[ofs:ofs+B2] = z
        idx_cpu[ofs:ofs+B2]    = idx
        for k,i in enumerate(ids): id2idx[i] = ofs + k
        ofs += B2

    codebooks = []
    for l in range(RVQ_LEVELS):
        code = encoder.rvq.levels[l].weight.detach().cpu().float()  # (M,C)
        codebooks.append(code)

    grid_hw = (H, W)
    return z_grid_cpu, idx_cpu, id2idx, grid_hw, codebooks
