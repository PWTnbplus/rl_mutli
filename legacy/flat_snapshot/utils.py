# utils.py
import numpy as np
import torch

def nms(boxes, scores, iou_th=0.5):
    if len(boxes)==0: return []
    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    order = scores.argsort()[::-1]
    keep=[]
    while order.size>0:
        i=order[0]
        keep.append(i)
        if order.size==1: break
        rest=order[1:]
        xx1 = np.maximum(boxes[i,0], boxes[rest,0])
        yy1 = np.maximum(boxes[i,2], boxes[rest,2])
        xx2 = np.minimum(boxes[i,1], boxes[rest,1])
        yy2 = np.minimum(boxes[i,3], boxes[rest,3])
        inter = np.maximum(0, xx2-xx1)*np.maximum(0, yy2-yy1)
        area_i = (boxes[i,1]-boxes[i,0])*(boxes[i,3]-boxes[i,2])
        area_r = (boxes[rest,1]-boxes[rest,0])*(boxes[rest,3]-boxes[rest,2])
        ovr = inter/(area_i+area_r-inter+1e-9)
        order = rest[ovr<=iou_th]
    return keep
