# multi_env.py
import numpy as np
import torch
from config import SUBSCALE, MAX_STEPS, NUM_ACTIONS, HIS_ACTIONS

def update_bbx(bbx, a, W, H):
    new = np.array(bbx, dtype=np.float32)
    w, h = new[1]-new[0], new[3]-new[2]
    if a==0: new[0]-=w*SUBSCALE; new[1]-=w*SUBSCALE        # ←
    elif a==1: new[0]+=w*SUBSCALE; new[1]+=w*SUBSCALE      # →
    elif a==2: new[2]-=h*SUBSCALE; new[3]-=h*SUBSCALE      # ↑
    elif a==3: new[2]+=h*SUBSCALE; new[3]+=h*SUBSCALE      # ↓
    elif a==4: new[2]+=h*SUBSCALE/2; new[3]-=h*SUBSCALE/2  # 垂直收缩
    elif a==5: new[0]+=w*SUBSCALE/2; new[1]-=w*SUBSCALE/2  # 水平收缩
    elif a==6:                                                # 同比收缩
        new[0]+=w*SUBSCALE/2; new[1]-=w*SUBSCALE/2
        new[2]+=h*SUBSCALE/2; new[3]-=h*SUBSCALE/2
    elif a==7:                                                # 同比扩张
        new[0]-=w*SUBSCALE/2; new[1]+=w*SUBSCALE/2
        new[2]-=h*SUBSCALE/2; new[3]+=h*SUBSCALE/2
    new[0]=np.clip(new[0],0,W-1); new[1]=np.clip(new[1],0,W-1)
    new[2]=np.clip(new[2],0,H-1); new[3]=np.clip(new[3],0,H-1)
    return new

class AgentState:
    def __init__(self, W, H, cls_id, agent_id, device):
        self.box = np.array([0,W,0,H], dtype=np.float32)
        self.hist = torch.zeros(NUM_ACTIONS*HIS_ACTIONS, dtype=torch.float32, device=device)
        self.cls_id = int(cls_id)
        self.agent_id = int(agent_id)
        self.steps = 0
        self.done = False
        self._device = device

    def step_hist(self, a: int):
        # 后移一格，拼入新 onehot
        self.hist = torch.roll(self.hist, shifts=-NUM_ACTIONS)
        self.hist[-NUM_ACTIONS:] = 0.0
        self.hist[-NUM_ACTIONS + a] = 1.0

def spawn_agents(W, H, gts, mode="per_gt", device="cpu"):
    agents = []
    if mode=="per_gt":
        for k,(cls_id,_) in enumerate(gts):
            agents.append(AgentState(W,H,cls_id,k,device))
    else:
        K = int(mode)
        for k in range(K):
            agents.append(AgentState(W,H,0,k,device))
    return agents
