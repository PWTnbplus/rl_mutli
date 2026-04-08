import os, xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
from config import CLASS_TO_ID, DATA_ROOT

def _parse_xml(xml_path):
    tree = ET.parse(xml_path); root = tree.getroot()
    gts = []
    for obj in root.findall('object'):
        name = obj.find('name').text
        if name not in CLASS_TO_ID: continue
        bb = obj.find('bndbox')
        xmin = int(float(bb.find('xmin').text))
        ymin = int(float(bb.find('ymin').text))
        xmax = int(float(bb.find('xmax').text))
        ymax = int(float(bb.find('ymax').text))
        gts.append((CLASS_TO_ID[name], [xmin, xmax, ymin, ymax]))
    return gts

def list_split(split="trainval", set_name="Main"):
    p = os.path.join(DATA_ROOT, "ImageSets", set_name, f"{split}.txt")
    with open(p,'r') as f: ids=[line.strip().split()[0] for line in f.readlines()]
    return ids

def load_samples(split="trainval"):
    ids = list_split(split)
    samples = []
    for i in ids:
        img = os.path.join(DATA_ROOT,"JPEGImages",f"{i}.jpg")
        ann = os.path.join(DATA_ROOT,"Annotations",f"{i}.xml")
        if not (os.path.exists(img) and os.path.exists(ann)): continue
        gts = _parse_xml(ann)  # [(cls_id, [x1,x2,y1,y2]), ...]
        if len(gts)==0: continue
        w,h = Image.open(img).size
        samples.append(dict(id=i, img=img, size=(w,h), gts=gts))
    return samples
