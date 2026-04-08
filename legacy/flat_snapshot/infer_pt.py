# infer_pt.py
import os, torch, numpy as np
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms as T
from config import SAVE_DIR, CONF_TH, CLS_TH, NMS_IOU, CLASSES, NATURE, IMG_SIZE
from utils import nms
from env_vec import step_boxes

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pre = T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.ToTensor()])

def run_image(pt_path, img_path, max_boxes=50):
    m = torch.jit.load(pt_path, map_location=device).eval()
    im = Image.open(img_path).convert("RGB")
    W,H = im.size; x = pre(im).unsqueeze(0).to(device)

    preds=[]
    for cls_id in range(len(CLASSES)):
        for ag in range(3):
            cur = torch.tensor([[0.,W,0.,H]], device=device)
            hist = torch.zeros(1, 9*10, device=device)
            cls_t = torch.tensor([cls_id], dtype=torch.long, device=device)
            ag_t  = torch.tensor([ag], dtype=torch.long, device=device)
            for _ in range(40):
                cur_norm = torch.stack([cur[:,0]/W, cur[:,1]/W, cur[:,2]/H, cur[:,3]/H], dim=1)
                q, reg, cls_logits, _ = m(x, hist, cls_t, ag_t, cur_norm)
                a = int(torch.argmax(q, dim=1).item())
                cur = step_boxes(cur, torch.tensor([a], device=device), W, H)
                cls_prob = torch.softmax(cls_logits, dim=1)[0]
                prob = float(cls_prob[cls_id].item())
                conf = float(torch.sigmoid(q.max()).item())
                if a==8 and conf>=CONF_TH and prob>=CLS_TH:
                    preds.append((cls_id,
                                 [float(cur[0,0].item()), float(cur[0,1].item()),
                                  float(cur[0,2].item()), float(cur[0,3].item())],
                                  conf*prob))
                    break

    if len(preds)==0: return im
    boxes = [p[1] for p in preds]; scores=[p[2] for p in preds]
    keep = nms(boxes, scores, iou_th=NMS_IOU)

    draw = ImageDraw.Draw(im)
    try: font = ImageFont.truetype("DejaVuSans.ttf", 16)
    except: font = None

    for i, idx in enumerate(keep[:max_boxes]):
        cls_id, b, sc = preds[idx]
        x1,x2,y1,y2 = b
        color = NATURE[cls_id % len(NATURE)]
        draw.rectangle([x1,y1,x2,y2], outline=color, width=2)
        label = f"{CLASSES[cls_id]} {sc:.2f}"
        tw, th = draw.textsize(label, font=font)
        draw.rectangle([x1, y1-th-2, x1+tw+4, y1], fill=color)
        draw.text((x1+2, y1-th-2), label, fill="white", font=font)
    return im

if __name__=="__main__":
    out = run_image(f"{SAVE_DIR}/multiagent_dqn.pt", "test.jpg")
    os.makedirs(SAVE_DIR, exist_ok=True)
    out.save(f"{SAVE_DIR}/demo.jpg")
    print("saved:", f"{SAVE_DIR}/demo.jpg")
