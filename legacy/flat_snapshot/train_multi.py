# train_multi.py —— 强化学习编码训练（动作=移动/替换/停止；替换=GPU原地改码字；移动=平移框；新版形状化奖励）
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:64")

import json, random
from collections import defaultdict
import torch, torch.backends.cudnn as cudnn
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

from config import *
from encoders import build_encoder, build_token_table
from data_multi import load_samples
from env_vec import (
    iou_xyxy, denorm_to_pixels, rectify_norm,
    roi_gem_from_grid_gpu, init_pointer_from_box, step_pointer_move,
    move_box_norm
)
from net import MultiAgentDQN
from replay import TensorReplayCPU

# ===== 数值设置 =====
if ALLOW_TF32:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision('high')
cudnn.benchmark = True
device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")

def eps_by_step(step: int) -> float:
    if step < EPS_BURNIN: return 1.0
    k = min(1.0, (step - EPS_BURNIN) / max(1, EPS_DECAY_STEPS))
    return float(EPS_START + (EPS_END - EPS_START) * k)

def safe_actions(t): return torch.clamp(t.long(), 0, NUM_ACTIONS-1)
def safe_classes(t, ncls): return torch.remainder(t.long(), ncls)

def entropy_from_logits(logits):
    logits = logits.float()
    p = torch.softmax(logits, dim=1).clamp_min(1e-8).float()
    ent = -(p * p.log()).sum(1)
    return ent, p

def pix_to_norm(bp, W, H):
    return torch.stack([bp[:,0]/W, bp[:,1]/W, bp[:,2]/H, bp[:,3]/H],1).clamp(0,1)

def train():
    os.makedirs(SAVE_DIR, exist_ok=True)

    samples_all = load_samples("trainval")
    samples = [s for s in samples_all if len(s["gts"]) > 0]
    if len(samples) == 0:
        raise RuntimeError("no samples with gts found")

    # 1) 编码表（CPU→按批拷到GPU）
    encoder = build_encoder(device)
    z_grid_cpu, idx_cpu, id2idx, grid_hw, codebooks = build_token_table(encoder, samples, device)
    Ht, Wt = grid_hw
    codebooks_gpu = [cb.to(device) for cb in codebooks]  # (M,C) float32 on GPU
    fdim = CODE_DIM

    # 2) 网络与目标网络
    net = MultiAgentDQN(fdim=fdim, n_actions=NUM_ACTIONS, his_actions=HIS_ACTIONS).to(device).train()
    tgt = MultiAgentDQN(fdim=fdim, n_actions=NUM_ACTIONS, his_actions=HIS_ACTIONS).to(device).eval()
    tgt.load_state_dict(net.state_dict(), strict=True)

    opt = torch.optim.SGD(net.parameters(), lr=LR, momentum=0.9, nesterov=True, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    scaler = GradScaler(enabled=USE_AMP)

    replay = TensorReplayCPU(MEMORY_CAPACITY, fdim, pin_memory=True)
    ncls = len(CLASSES)
    WH = torch.tensor([s["size"] for s in samples], dtype=torch.float32)  # (N,2) CPU

    log = {"epoch": [], "loss": [], "q_loss": [], "reg_loss": [], "cls_loss": [],
           "avg_reward": [], "stop_iou@0.5": [], "miou_stop": [], "lr": []}
    per_class_stop_hits = defaultdict(int); per_class_stop_total = defaultdict(int)

    tau_iou = float(TAU_INIT)
    global_step = 0
    beta = PER_BETA0
    empty_every = 200

    epoch_bar = tqdm(range(EPOCHS), desc="Epoch", dynamic_ncols=True)
    for ep in epoch_bar:
        random.shuffle(samples)
        total_r = 0.0; step_cnt = 0
        loss_running = q_running = reg_running = cls_running = 0.0; loss_steps=0
        miou_sum_ep = 0.0; miou_cnt_ep = 0
        accum = 0

        for i0 in tqdm(range(0, len(samples), IMAGES_PER_ITER), desc=f"Data E{ep+1}/{EPOCHS}", leave=False, dynamic_ncols=True):
            pack = samples[i0:i0+IMAGES_PER_ITER]
            if len(pack)==0: break

            idxs_cpu = torch.tensor([id2idx[p["id"]] for p in pack], dtype=torch.long)
            P = idxs_cpu.numel()

            WHs = WH.index_select(0, idxs_cpu)
            Wimg, Himg = WHs[:,0].to(device), WHs[:,1].to(device)

            # 多智能体展开
            tgts_list=[]; cls_list=[]
            for p in pack:
                gts = p["gts"]
                if len(gts) >= N_AGENTS_PER_IMAGE:
                    sel = random.sample(gts, N_AGENTS_PER_IMAGE)
                else:
                    sel = (gts * (N_AGENTS_PER_IMAGE // len(gts) + 1))[:N_AGENTS_PER_IMAGE]
                clss = torch.tensor([c for c,_ in sel], dtype=torch.long)
                tgts = torch.tensor([b for _,b in sel], dtype=torch.float32)
                cls_list.append(clss[:N_AGENTS_PER_IMAGE])
                tgts_list.append(tgts[:N_AGENTS_PER_IMAGE])

            cls_ids = torch.cat(cls_list, 0).to(device, non_blocking=True)
            cls_ids = safe_classes(cls_ids, ncls)
            targets_pix = torch.cat(tgts_list, 0).to(device, non_blocking=True)

            B = P * N_AGENTS_PER_IMAGE

            # 批网格到GPU
            z_grid_batch = z_grid_cpu.index_select(0, idxs_cpu).to(device, non_blocking=True)        # (P,C,Ht,Wt)
            idx_batch    = idx_cpu.index_select(0, idxs_cpu).to(device, non_blocking=True).long()    # (P,L,Ht,Wt)

            agent_ids = torch.arange(N_AGENTS_PER_IMAGE, device=device).repeat(P)
            Wb = torch.cat([Wimg[j].repeat(N_AGENTS_PER_IMAGE) for j in range(P)], 0)
            Hb = torch.cat([Himg[j].repeat(N_AGENTS_PER_IMAGE) for j in range(P)], 0)
            img_id_of_b = torch.cat([torch.full((N_AGENTS_PER_IMAGE,), j, device=device, dtype=torch.long) for j in range(P)], 0)

            # 初始盒/历史/指针
            box_pix = torch.stack([torch.zeros(B, device=device), Wb.clone(),
                                   torch.zeros(B, device=device), Hb.clone()], 1)
            box_norm = torch.stack([torch.zeros(B, device=device), torch.ones (B, device=device),
                                    torch.zeros(B, device=device), torch.ones (B, device=device)], 1)
            hist_ids = torch.zeros(B, HIS_ACTIONS, dtype=torch.uint8, device=device)
            alive = torch.ones(B, dtype=torch.bool, device=device)

            cx, cy = init_pointer_from_box(box_norm, grid_hw)
            cx = cx.to(device); cy = cy.to(device)

            # 归一化GT（每步都要用）
            gt_bn_all = pix_to_norm(targets_pix, Wb, Hb).to(device)

            for t in range(MAX_STEPS):
                if not alive.any(): break
                sel = alive.nonzero(as_tuple=False).squeeze(1)   # Long

                img_sel = img_id_of_b.index_select(0, sel)
                bn_sel  = box_norm.index_select(0, sel)
                bp_sel  = box_pix.index_select(0, sel)
                cls_sel = cls_ids.index_select(0, sel)
                aid_sel = agent_ids.index_select(0, sel)
                gt_pix_sel = targets_pix.index_select(0, sel)
                gt_bn_sel  = gt_bn_all.index_select(0, sel)

                zg_sel = z_grid_batch.index_select(0, img_sel)
                feat_roi = roi_gem_from_grid_gpu(zg_sel, bn_sel)

                hist_sel_ids = hist_ids.index_select(0, sel)
                hist_sel_oh  = F.one_hot(hist_sel_ids.long(), NUM_ACTIONS).reshape(-1, NUM_ACTIONS*HIS_ACTIONS).float()

                with autocast(enabled=USE_AMP):
                    q_all, reg_k, cls_logits = net(feat_roi, hist_sel_oh, cls_sel, aid_sel, bn_sel)

                # 禁止早停（热身）
                if global_step < STOP_WARMUP_STEPS:
                    q_all[:, -1] = q_all[:, -1] - 1e9

                # ε-greedy
                eps = eps_by_step(global_step)
                greedy = torch.argmax(q_all, dim=1)
                if eps >= 1.0:
                    acts = torch.randint(NUM_ACTIONS-1 if global_step<STOP_WARMUP_STEPS else NUM_ACTIONS,
                                         (q_all.size(0),), device=device)
                else:
                    rand_mask = (torch.rand(q_all.size(0), device=device) < eps)
                    rand_act  = torch.randint(NUM_ACTIONS-1 if global_step<STOP_WARMUP_STEPS else NUM_ACTIONS,
                                              (q_all.size(0),), device=device)
                    acts = torch.where(rand_mask, rand_act, greedy)
                acts = safe_actions(acts)

                # —— 状态转移 —— #
                new_bn = bn_sel.clone()

                # 1) 移动：平移盒 + 指针在盒内移动
                move_mask = acts < MOVE_ACTIONS
                if move_mask.any():
                    for mv in range(MOVE_ACTIONS):
                        msel = move_mask & (acts==mv)
                        if msel.any():
                            idx_m = sel[msel]
                            bn_ms  = new_bn[msel]
                            bn_ms2 = move_box_norm(bn_ms, torch.tensor(mv, device=device))
                            new_bn[msel] = bn_ms2
                            cx_ms = cx.index_select(0, idx_m)
                            cy_ms = cy.index_select(0, idx_m)
                            cx_n, cy_n = step_pointer_move(cx_ms, cy_ms, torch.tensor(mv, device=device), bn_ms2, grid_hw)
                            cx.index_copy_(0, idx_m, cx_n)
                            cy.index_copy_(0, idx_m, cy_n)

                # 2) 替换：GPU 原地改码字 + 回归细化
                rep_mask = (acts >= MOVE_ACTIONS) & (acts < STOP_ID)
                if rep_mask.any():
                    rep_idx = rep_mask.nonzero(as_tuple=False).squeeze(1)
                    for ridx in rep_idx:
                        b_row = sel[ridx]                     # B维
                        j     = int(img_sel[ridx].item())     # 图索引 0..P-1
                        x     = int(cx[b_row].item())
                        y     = int(cy[b_row].item())
                        a     = int(acts[ridx].item())

                        rel   = a - MOVE_ACTIONS
                        level = int((rel // RVQ_TOPK))
                        kth   = int((rel %  RVQ_TOPK))

                        code  = codebooks_gpu[level]          # (M,C) float32
                        id_cur= int(idx_batch[j, level, y, x].item())
                        ztok  = z_grid_batch[j, :, y, x].float()

                        sim    = F.normalize(ztok, dim=0) @ F.normalize(code, dim=1).t()
                        top_idx= torch.topk(sim, k=RVQ_TOPK+1, largest=True).indices.tolist()
                        cand   = [ix for ix in top_idx if ix != id_cur][:RVQ_TOPK]
                        if not cand:
                            continue
                        new_id = cand[min(kth, len(cand)-1)]
                        delta  = (code[new_id] - code[id_cur]).to(ztok.dtype)

                        z_grid_batch[j, :, y, x] = (ztok + delta).to(z_grid_batch.dtype)
                        idx_batch[j, level, y, x] = int(new_id)

                    pick = (acts[rep_mask] - MOVE_ACTIONS).clamp(0, ACTION_K-1)
                    reg_sel = reg_k[rep_mask, :, :][torch.arange(pick.numel(), device=device), pick, :]
                    reg_sel = rectify_norm(reg_sel)
                    new_bn_r = (1.0 - ALPHA_BLEND) * new_bn[rep_mask] + ALPHA_BLEND * reg_sel
                    new_bn[rep_mask] = new_bn_r

                # 新像素框与下一状态特征
                new_bp = denorm_to_pixels(new_bn, Wimg.index_select(0, img_sel), Himg.index_select(0, img_sel))
                zg_sel_after = z_grid_batch.index_select(0, img_sel)
                feat_next = roi_gem_from_grid_gpu(zg_sel_after, new_bn)

                # 预测分布（前后）
                with torch.no_grad(), autocast(enabled=USE_AMP):
                    p0 = torch.softmax(cls_logits, dim=1).clamp_min(1e-8)
                    _, _, cls_new_logits = net(feat_next, hist_sel_oh, cls_sel, aid_sel, new_bn)
                    p1 = torch.softmax(cls_new_logits, dim=1).clamp_min(1e-8)

                # ===== 新版奖励：形状化且有边界 =====
                # IoU 增益（归一化：相对剩余空间）
                iou0 = iou_xyxy(bp_sel,  gt_pix_sel).float()
                iou1 = iou_xyxy(new_bp,  gt_pix_sel).float()
                diou = iou1 - iou0
                diou_norm = diou / (1.0 - iou0 + 1e-6)

                # 置信增益（针对真类）
                conf0 = p0.gather(1, cls_sel.unsqueeze(1)).squeeze(1)
                conf1 = p1.gather(1, cls_sel.unsqueeze(1)).squeeze(1)
                dconf = (conf1 - conf0).float()

                # 熵下降
                H0 = -(p0 * p0.log()).sum(1)
                H1 = -(p1 * p1.log()).sum(1)
                dent = (H0 - H1).float()

                # 中心距缩短（归一化到[0,√2]）
                c0x = 0.5*(bn_sel[:,0]+bn_sel[:,1]); c0y = 0.5*(bn_sel[:,2]+bn_sel[:,3])
                c1x = 0.5*(new_bn[:,0]+new_bn[:,1]); c1y = 0.5*(new_bn[:,2]+new_bn[:,3])
                gtx = 0.5*(gt_bn_sel[:,0]+gt_bn_sel[:,1]); gty = 0.5*(gt_bn_sel[:,2]+gt_bn_sel[:,3])
                d0  = torch.sqrt((c0x-gtx)**2 + (c0y-gty)**2)
                d1  = torch.sqrt((c1x-gtx)**2 + (c1y-gty)**2)
                dcenter = (d0 - d1) / 1.41421356  # 归一化到最大√2

                # 步惩罚（随时间线性增大）
                t_frac = float(t) / max(1, (MAX_STEPS-1))
                step_pen = STEP_PENALTY_BASE * (1.0 + STEP_PENALTY_GROWTH * t_frac)

                # 重复动作惩罚（和上一动作相同则惩罚）
                last_act = hist_sel_ids[:, -1].to(acts.dtype)
                repeat_pen = torch.where(acts == last_act, torch.full_like(dconf, REPEAT_PENALTY), torch.zeros_like(dconf))

                # 组合 + 裁剪
                r_raw = (REW_W_IOU*diou_norm + REW_W_CONF*dconf + REW_W_ENT*dent + REW_W_CENTER*dcenter
                         - step_pen - repeat_pen).to(torch.float32)
                rSel = torch.clamp(r_raw, -REW_CLIP, REW_CLIP)

                # 停止奖励（覆盖）
                stop_mask = acts == STOP_ID
                if stop_mask.any():
                    good = (iou1[stop_mask] >= tau_iou) & (conf1[stop_mask] >= CLS_TH)
                    base  = torch.where(good,
                                        torch.full_like(conf1[stop_mask], R_STOP_POS),
                                        -torch.full_like(conf1[stop_mask], R_STOP_NEG))
                    bonus = STOP_BONUS_SCALE * (iou1[stop_mask] - tau_iou).clamp_min(0.0)
                    rSel[stop_mask] = torch.clamp(base + bonus, -REW_CLIP, REW_CLIP)

                    miou_sum_ep += float(iou1[stop_mask].sum().item())
                    miou_cnt_ep += int(stop_mask.sum().item())
                    for c, ok in zip(cls_sel[stop_mask].tolist(), good.tolist()):
                        per_class_stop_total[c]+=1
                        if ok: per_class_stop_hits[c]+=1

                # 状态写回
                htmp = torch.roll(hist_sel_ids, shifts=-1, dims=1)
                htmp[:,-1] = acts.to(torch.uint8)
                hist_ids.index_copy_(0, sel, htmp)
                box_norm.index_copy_(0, sel, new_bn)
                box_pix.index_copy_(0, sel, new_bp)

                # 回放
                replay.add_batch(
                    feat=feat_roi.detach().cpu(),
                    feat_next=feat_next.detach().cpu(),
                    hist_ids=htmp.detach().cpu(),
                    cls=cls_sel.detach().cpu(),
                    aid=aid_sel.detach().cpu(),
                    box=bn_sel.detach().cpu(),
                    act=acts.detach().unsqueeze(1).cpu(),
                    rew=rSel.detach().unsqueeze(1).cpu(),
                    nbox=new_bn.detach().cpu(),
                    gtb=gt_bn_sel.detach().cpu()
                )

                total_r   += float(rSel.sum().item())
                step_cnt  += int(rSel.numel())
                global_step += int(rSel.numel())
                beta = min(1.0, beta + PER_BETA_INC * int(rSel.numel()))

                if stop_mask.any():
                    alive[sel[stop_mask]] = False

                # —— 学习 —— #
                if not (replay.ready(MIN_REPLAY) and ((step_cnt % UPDATE_EVERY) == 0)):
                    continue

                ids_b, feat_b, featn_b, hist_b_oh, cls_b, aid_b, box_b, act_b, rew_b, nbox_b, gtb_b, isw_b = replay.sample(BATCH_SIZE, beta)
                feat_b  = feat_b.to(device, non_blocking=True)
                featn_b = featn_b.to(device, non_blocking=True)
                hist_b_oh = hist_b_oh.to(device, non_blocking=True)
                cls_b   = cls_b.to(device, non_blocking=True)
                aid_b   = aid_b.to(device, non_blocking=True)
                box_b   = box_b.to(device, non_blocking=True)
                act_b   = act_b.to(device, non_blocking=True)
                rew_b   = rew_b.to(device, non_blocking=True)
                nbox_b  = nbox_b.to(device, non_blocking=True)
                gtb_b   = gtb_b.to(device, non_blocking=True)
                isw_b   = isw_b.to(device, non_blocking=True).float()

                if CHUNK_TRAIN_FORWARD > 1:
                    chunks = CHUNK_TRAIN_FORWARD
                    feat_s, featn_s = feat_b.chunk(chunks,0), featn_b.chunk(chunks,0)
                    hist_s = hist_b_oh.chunk(chunks,0)
                    cls_s, aid_s = cls_b.chunk(chunks,0), aid_b.chunk(chunks,0)
                    box_s, act_s = box_b.chunk(chunks,0), act_b.chunk(chunks,0)
                    rew_s, nbox_s= rew_b.chunk(chunks,0), nbox_b.chunk(chunks,0)
                    gtb_s, isw_s = gtb_b.chunk(chunks,0), isw_b.chunk(chunks,0)
                    ids_s        = ids_b.chunk(chunks,0)
                else:
                    feat_s=[feat_b]; featn_s=[featn_b]; hist_s=[hist_b_oh]
                    cls_s=[cls_b]; aid_s=[aid_b]; box_s=[box_b]; act_s=[act_b]
                    rew_s=[rew_b]; nbox_s=[nbox_b]; gtb_s=[gtb_b]; isw_s=[isw_b]; ids_s=[ids_b]

                prio_ids, prio_vals = [], []
                for fs,fns,hs,cs,as_,bs,ac,rs,nb,gtb,isw,ids_part in zip(
                    feat_s, featn_s, hist_s, cls_s, aid_s, box_s, act_s, rew_s, nbox_s, gtb_s, isw_s, ids_s
                ):
                    with autocast(enabled=USE_AMP):
                        q_eval_all, reg_k_b, cls_logits_b = net(fs, hs, cs, as_, bs)
                        q_eval = q_eval_all.gather(1, ac)
                        with torch.no_grad():
                            q_next_eval, _, _ = net(fns, hs, cs, as_, nb)
                            a_star = torch.argmax(q_next_eval[:, MOVE_ACTIONS:MOVE_ACTIONS+ACTION_K], dim=1, keepdim=True)
                            q_next_tgt, _, _ = tgt(fns, hs, cs, as_, nb)
                            qn = q_next_tgt[:, MOVE_ACTIONS:MOVE_ACTIONS+ACTION_K].gather(1, a_star)
                            is_stop = (ac.squeeze(1) == STOP_ID).unsqueeze(1)
                            qn = torch.where(is_stop, torch.zeros_like(qn), qn)
                            q_tar = rs.to(q_eval.dtype) + GAMMA * qn

                        td = q_eval - q_tar
                        q_loss = (isw * (td**2)).mean()

                        rep_only = ((ac.squeeze(1) >= MOVE_ACTIONS) & (ac.squeeze(1) < STOP_ID))
                        if rep_only.any():
                            pick = (ac[rep_only] - MOVE_ACTIONS).clamp(0, ACTION_K-1).squeeze(1)
                            reg_sel = reg_k_b[rep_only, :, :][torch.arange(pick.numel(), device=device), pick, :]
                            reg_sel = rectify_norm(reg_sel)
                            reg_loss_tar = F.smooth_l1_loss(reg_sel, nb[rep_only].to(reg_sel.dtype))
                            reg_loss_aux = F.smooth_l1_loss(reg_sel, gtb[rep_only].to(reg_sel.dtype))
                            reg_loss = (reg_loss_tar + AUX_BOX*reg_loss_aux) * isw[rep_only].mean()
                        else:
                            reg_loss = torch.zeros((), device=device, dtype=q_loss.dtype)

                        cls_loss = F.cross_entropy(cls_logits_b, cs.long(), reduction="none")
                        cls_loss = (cls_loss.view(-1,1) * isw).mean()

                        loss = (q_loss + LAMBDA_BBOX*reg_loss + LAMBDA_CLS*cls_loss) / float(ACCUM_STEPS)

                    scaler.scale(loss).backward()
                    prio_ids.append(ids_part.cpu())
                    prio_vals.append(td.detach().abs().float().cpu().view(-1))
                    loss_running += float(loss.item()*ACCUM_STEPS)
                    q_running    += float(q_loss.item())
                    reg_running  += float(reg_loss.item())
                    cls_running  += float(cls_loss.item())
                    loss_steps   += 1

                accum += 1
                if accum % ACCUM_STEPS == 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(net.parameters(), MAX_GRAD_NORM)
                    scaler.step(opt); scaler.update()
                    opt.zero_grad(set_to_none=True)

                    if global_step > TGT_WARMUP_STEPS:
                        with torch.no_grad():
                            for p_t, p in zip(tgt.parameters(), net.parameters()):
                                p_t.data.mul_(1.0 - TGT_MOMENTUM).add_(p.data, alpha=TGT_MOMENTUM)

                    ids_cat = torch.cat(prio_ids,0); val_cat = torch.cat(prio_vals,0)
                    replay.update_priorities(ids_cat, val_cat)
                    prio_ids.clear(); prio_vals.clear()

                    if (accum // ACCUM_STEPS) % empty_every == 0:
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()

        hit_sum = sum(per_class_stop_hits.values()); tot_sum = sum(per_class_stop_total.values())
        succ = (hit_sum/tot_sum) if tot_sum>0 else 0.0
        tau_iou = max(TAU_MIN, min(TAU_MAX, tau_iou + 0.02*(succ-0.5)))

        miou_stop = (miou_sum_ep / max(1, miou_cnt_ep))
        avg_loss = loss_running/max(1,loss_steps)
        avg_R    = total_r/max(1,step_cnt)
        log["epoch"].append(ep+1)
        log["loss"].append(avg_loss); log["q_loss"].append(q_running/max(1,loss_steps))
        log["reg_loss"].append(reg_running/max(1,loss_steps)); log["cls_loss"].append(cls_running/max(1,loss_steps))
        log["avg_reward"].append(avg_R); log["stop_iou@0.5"].append(succ)
        log["miou_stop"].append(miou_stop); log["lr"].append(sched.get_last_lr()[0])
        sched.step()

        epoch_bar.set_postfix(avg_loss=f"{avg_loss:.4f}",
                              avg_R=f"{avg_R:.3f}",
                              miou_stop=f"{miou_stop:.3f}",
                              tau=f"{tau_iou:.2f}",
                              stop_succ=f"{succ:.3f}",
                              eps=f"{eps_by_step(global_step):.2f}")

    with open(os.path.join(SAVE_DIR, "train_log.json"), "w") as f:
        json.dump(log, f, indent=2)

if __name__ == "__main__":
    train()
