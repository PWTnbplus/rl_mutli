# pack_feats.py —— 批量编码+PCA降维→单文件打包（FP16）
import os, json, math
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from config import *
from encoders import build_visual_encoder, encode_image, load_tensor_fast
from data_multi import load_samples

class ImgList(Dataset):
    def __init__(self, samples): self.samples=samples
    def __len__(self): return len(self.samples)
    def __getitem__(self, i): s=self.samples[i]; return s["id"], s["img"]

def collate(batch):
    ids=[b[0] for b in batch]; paths=[b[1] for b in batch]; return ids, paths

@torch.no_grad()
def main():
    device=torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.dirname(PACKED_FEATS_PATH), exist_ok=True)
    samples=load_samples("trainval")     # 每条含 id,img,size,gts

    # 准备编码器与维度
    enc=build_visual_encoder(device)
    fdim = encode_image(enc, torch.zeros(1,3,IMG_SIZE,IMG_SIZE,device=device)).shape[1]

    # 批量编码（AMP）
    dl=DataLoader(ImgList(samples), batch_size=256, shuffle=False,
                  num_workers=6, pin_memory=True, collate_fn=collate)
    feats = torch.empty(len(samples), fdim, dtype=torch.float16 if PACK_FP16 else torch.float32)
    id2idx={}

    bar=tq
