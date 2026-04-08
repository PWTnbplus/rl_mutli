import torchvision

from data import load_images_names_in_data_set, get_bb_of_gt_from_pascal_xml_annotation
import torchvision.transforms as T
import torch
import torch.nn as nn
import numpy as np
import argparse
import os
from PIL import Image, ImageDraw, ImageFont
from utils import cal_iou
import time
from train import DQN

start = time.time()
NUM_ACTIONS = 9  # 动作总数
his_actions = 10  # 已执行的最后4个动作数
subscale = 0.2  # 放缩系数
Lambda = 0.1
NUM_STATES = 7*7*512 + his_actions * NUM_ACTIONS  # 7*7*512+6*4个值表示状态
path_voc = "home/data/VOCtest_06-Nov-2007/VOCdevkit/VOC2007/"  # 数据集路径

def init_process(image, transform=None):
    # image.show()
    # time.sleep(5)
    if transform:
        image = transform(image)
    return image.unsqueeze(0)  # 在第0位的位置添加一维


def inter_process(image, bbx, transform=None):
    (left, upper, right, lower) = (bbx[0], bbx[2], bbx[1], bbx[3])
    image_crop = image.crop((left, upper, right, lower))  # 使用image.crop()方法对图片进行切割
    # image_crop.show()
    # time.sleep(5)
    if transform:
        image_crop = transform(image_crop)
    return image_crop.unsqueeze(0)  # 在第0位的位置添加一维


def update_bbx(bbx, action):
    new_bbx = np.zeros(4)
    if action == 0:  # 左移
        new_bbx[0] = bbx[0] - (bbx[1] - bbx[0]) * subscale  # x1
        new_bbx[1] = bbx[1] - (bbx[1] - bbx[0]) * subscale  # x2
        new_bbx[2] = bbx[2]  # y1
        new_bbx[3] = bbx[3]  # y2
    elif action == 1:  # 右移
        new_bbx[0] = bbx[0] + (bbx[1] - bbx[0]) * subscale  # x1
        new_bbx[1] = bbx[1] + (bbx[1] - bbx[0]) * subscale  # x2
        new_bbx[2] = bbx[2]  # y1
        new_bbx[3] = bbx[3]  # y2
    elif action == 2:  # 上移
        new_bbx[0] = bbx[0]  # x1
        new_bbx[1] = bbx[1]  # x2
        new_bbx[2] = bbx[2] - (bbx[3] - bbx[2]) * subscale  # y1
        new_bbx[3] = bbx[3] - (bbx[3] - bbx[2]) * subscale  # y2
    elif action == 3:  # 下移
        new_bbx[0] = bbx[0]  # x1
        new_bbx[1] = bbx[1]  # x2
        new_bbx[2] = bbx[2] + (bbx[3] - bbx[2]) * subscale  # y1
        new_bbx[3] = bbx[3] + (bbx[3] - bbx[2]) * subscale  # y2
    elif action == 4:  # 水平压缩
        new_bbx[0] = bbx[0]  # x1
        new_bbx[1] = bbx[1]  # x2
        new_bbx[2] = bbx[2] + (bbx[3] - bbx[2]) * subscale * 1 / 2  # y1
        new_bbx[3] = bbx[3] - (bbx[3] - bbx[2]) * subscale * 1 / 2  # y2
    elif action == 5:  # 垂直压缩
        new_bbx[0] = bbx[0] + (bbx[1] - bbx[0]) * subscale * 1 / 2  # x1
        new_bbx[1] = bbx[1] - (bbx[1] - bbx[0]) * subscale * 1 / 2  # x2
        new_bbx[2] = bbx[2]  # y1
        new_bbx[3] = bbx[3]  # y2
        """
    elif action == 6:  # 水平扩展
        new_bbx[0] = bbx[0]  # x1
        new_bbx[1] = bbx[1]  # x2
        new_bbx[2] = bbx[2] - (bbx[3] - bbx[2]) * subscale  # y1
        new_bbx[3] = bbx[3] + (bbx[3] - bbx[2]) * subscale  # y2
    elif action == 7:  # 垂直扩展
        new_bbx[0] = bbx[0] - (bbx[1] - bbx[0]) * subscale  # x1
        new_bbx[1] = bbx[1] + (bbx[1] - bbx[0]) * subscale  # x2
        new_bbx[2] = bbx[2]  # y1
        new_bbx[3] = bbx[3]  # y2
        """
    elif action == 6:  # 中心压缩
        new_bbx[0] = bbx[0] + (bbx[1] - bbx[0]) * subscale * 1 / 2  # x1
        new_bbx[1] = bbx[1] - (bbx[1] - bbx[0]) * subscale * 1 / 2  # x2
        new_bbx[2] = bbx[2] + (bbx[3] - bbx[2]) * subscale * 1 / 2  # y1
        new_bbx[3] = bbx[3] - (bbx[3] - bbx[2]) * subscale * 1 / 2  # y2

    elif action == 7:  # 中心扩展
        new_bbx[0] = bbx[0] - (bbx[1] - bbx[0]) * subscale * 1 / 2  # x1
        new_bbx[1] = bbx[1] + (bbx[1] - bbx[0]) * subscale * 1 / 2  # x2
        new_bbx[2] = bbx[2] - (bbx[3] - bbx[2]) * subscale * 1 / 2  # y1
        new_bbx[3] = bbx[3] + (bbx[3] - bbx[2]) * subscale * 1 / 2  # y2

    elif action == 8:  # 不变
        new_bbx = bbx

    return new_bbx

def main(args):
    # Class category of PASCAL that the RL agent will be searching
    device = torch.device("cuda:0" if (torch.cuda.is_available() and args.use_gpu) else "cpu")  # GPU or CPU
    image_names = np.array(load_images_names_in_data_set('aeroplane_val', path_voc))  # 读取某类的图片名

    feature_exactrator  = torchvision.models.vgg16(pretrained=True).features.to(device)

    single_plane_image_names = []
    single_plane_image_gts = []

    dqn = DQN(device)
    EPISILO = args.EPISILO  # e-贪婪系数
    dqn.load()#加train的

    miou = 0
    iou_sum = 0
    precision50 = 0


    for image_name in image_names:
        annotation = get_bb_of_gt_from_pascal_xml_annotation(image_name, path_voc)
        if len(annotation) > 1:  # len(矩阵)获取矩阵的行数
            continue  # 跳过有多个目标的图片
        single_plane_image_names.append(image_name)  # 获取只有单个目标的图片名
        single_plane_image_gts.append(annotation[0][1:])  # [[x1,x2,y1,y2] ...] 获取单张飞机图片的飞机目标框

    trans = T.Compose([  # Compose整合多个步骤
        T.Resize((224, 224)),  # 把给定的图片resize到given size
        T.ToTensor(),  # ToTensor()能够把灰度范围从0-255变换到0-1之间
    ])

    ep_reward = 0  # episode reword
    n = 0
    for index, image_name in enumerate(single_plane_image_names):
        # enumerate() 函数用于将一个可遍历的数据对象(如列表、元组或字符串)组合为一个索引序列，同时列出数据和数据下标
        image_path = os.path.join(path_voc + "JPEGImages", image_name + ".jpg")  # 把目录和文件名合成一个路径
        image_original = Image.open(image_path)
        width, height = image_original.size
        # image_original = image_original.resize((224,224))
        bbx_gt = single_plane_image_gts[index]  # 获取一张图片的目标框

        image = init_process(image_original, trans).to(device)  # resize和灰度归一

        bbx = [0, width, 0, height]  # 初始边界框(就是整个图像)
        history_action = np.zeros(his_actions * NUM_ACTIONS)
        with torch.no_grad():  # 用torch.no_grad来屏蔽梯度计算
            vector = feature_exactrator(image).cpu().detach().numpy().reshape(7*7*512)  # 7*7*512个元素的一维数组
            # .detach()是一个方法，就是返回一个新的tensor，并且这个tensor是从当前的计算图中分离出来的
            # .numpy()将Tensor转化为ndarray(多维数组),dtype(数据类型)不变
        state = np.concatenate([history_action, vector])
        step = 0
        while step < 50:
            action = dqn.choose_action(state, EPISILO)
            new_bbx = update_bbx(bbx, action)  # 新边界框

            # get new state
            action_vec = np.zeros(NUM_ACTIONS)
            action_vec[action] = 1.0
            history_action = np.concatenate([history_action[NUM_ACTIONS:], action_vec])

            with torch.no_grad():
                vector = feature_exactrator(
                    inter_process(image_original, new_bbx, trans).to(device)).cpu().detach().numpy().reshape(
                    7*7*512)
                # 对按照new_bbx裁剪后的图片进行特征提取
            next_state = np.concatenate([history_action, vector])  # 新状态

            # 终止
            if action == 8 or step == 49:
                draw = ImageDraw.Draw(image_original)
                draw.rectangle([bbx_gt[0], bbx_gt[2], bbx_gt[1], bbx_gt[3]], outline='green', width=2)  # 绿框为目标框
                draw.rectangle([bbx[0], bbx[2], bbx[1], bbx[3]], outline='red', width=2)  # 红框为搜索框
                font = ImageFont.truetype('home/fonts/Droid-Sans.ttf', 30)
                iou = cal_iou(bbx, bbx_gt)
                draw.text([bbx[0], bbx[2]], str(round(iou, 2)), fill=(255, 0, 0), font=font)

                iou_sum += iou
                if iou > 0.5:
                    precision50 += 1
                image_original.save('home/visualization/visualization_aeroplane_test' + "/" + image_name + ".jpg")
                n += 1
                break

            state = next_state
            bbx = new_bbx
            step += 1

    miou = iou_sum/n
    p50 = precision50/n
    print("miou = {}, precision50 = {}".format(miou, p50))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Hierarchical Object Detection with Deep Reinforcement Learning')
    parser.add_argument('--gpu-devices', default='0', type=str, help='gpu device ids for CUDA_VISIBLE_DEVICES')
    parser.add_argument('--use_gpu', default=True, action='store_true')
    parser.add_argument('--EPISILO', type=int, default=0)

    main(parser.parse_args())

end = time.time()
print('Running time: %s Seconds' % (end - start))