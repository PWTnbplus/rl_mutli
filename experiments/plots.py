# plots.py
import os
import matplotlib.pyplot as plt
from config import NATURE, PLOT_IMG_W, PLOT_IMG_H

def _fig():
    return plt.figure(figsize=(PLOT_IMG_W/100, PLOT_IMG_H/100), dpi=100)

def _save(fig, path):
    fig.tight_layout(); fig.savefig(path); plt.close(fig)

def plot_curves(log, save_dir):
    os.makedirs(save_dir, exist_ok=True); ep = log["epoch"]

    fig=_fig(); 
    plt.plot(ep, log["loss"], label="Total Loss", lw=2, c=NATURE[0])
    plt.plot(ep, log["q_loss"], label="Q Loss", lw=2, c=NATURE[1])
    plt.plot(ep, log["reg_loss"], label="Reg Loss", lw=2, c=NATURE[2])
    plt.plot(ep, log["cls_loss"], label="Cls Loss", lw=2, c=NATURE[3])
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); _save(fig, f"{save_dir}/curve_loss.png")

    fig=_fig(); 
    plt.plot(ep, log["avg_reward"], label="Avg Reward", lw=2, c=NATURE[4])
    plt.xlabel("Epoch"); plt.ylabel("Reward"); plt.legend(); _save(fig, f"{save_dir}/curve_reward.png")

    fig=_fig(); 
    plt.plot(ep, log["stop_iou@0.5"], label="Stop IoU≥0.5", lw=2, c=NATURE[5])
    plt.xlabel("Epoch"); plt.ylabel("Rate"); plt.ylim(0,1); plt.legend(); _save(fig, f"{save_dir}/curve_stop_iou05.png")

    fig=_fig(); 
    plt.plot(ep, log["lr"], label="Learning Rate", lw=2, c=NATURE[6])
    plt.xlabel("Epoch"); plt.ylabel("LR"); plt.legend(); _save(fig, f"{save_dir}/curve_lr.png")
