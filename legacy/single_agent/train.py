import torch
import torchvision
from data import load_images_names_in_data_set, get_bb_of_gt_from_pascal_xml_annotation
import torchvision.transforms as T
import torch.nn.functional as F
import torch.nn as nn
import numpy as np
import argparse
import os
from PIL import Image, ImageDraw, ImageFont
from net import Net, weights_init_kaiming
from utils import cal_iou, reward_func
import matplotlib.pyplot as plt
import cv2
import math
import time

# hyper-parameters 超参数
BATCH_SIZE = 128  # 每次从记忆库中取的样本数量   这个影响越大越好
LR = 1e-6  # 学习率
GAMMA = 0.9  # 奖励衰减因子
Lambda = 0.1
MEMORY_CAPACITY = 1000  # 记忆库大小，即store_transition(state, action, reward, next_state)最多可以存储多少条#越大越好 
Q_NETWORK_ITERATION = 100  # 每100步更新一次target_net的参数
epochs = 50  # 轮次
NUM_ACTIONS = 9  # 动作总数
his_actions = 10  # 已执行的最后4个动作数
subscale = 0.1  # 放缩系数
NUM_STATES = 7*7*512 + his_actions * NUM_ACTIONS  # 7*7*512+6*4个值表示状态
path_voc = r"VOCdevkit/VOC2012//"  # 数据集路径

np.random.seed(1)
torch.manual_seed(1)
#要加一个边界框回归
#这里可以改2
class DQN:
    """docstring for DQN"""

    def __init__(self, device):
        super().__init__()
        self.device = device  # 数据的处理设备
        self.eval_net, self.target_net = Net(), Net()  # eval_net 和 target_net
        self.eval_net.apply(weights_init_kaiming)
        self.target_net.apply(weights_init_kaiming)
        self.eval_net.to(self.device)
        self.target_net.to(self.device)
        self.learn_step_counter = 0  # 用这个记录学习了多少步
        self.train_loss = []
        self.learn_step = []
        self.memory_counter = 0  # 记录储存了多少条transition
        self.memory = np.zeros((MEMORY_CAPACITY, NUM_STATES * 2 + 2))  # 存储记忆的表
        self.optimizer = torch.optim.Adam(params=self.eval_net.parameters(), lr=LR)
        self.loss_func = nn.MSELoss()  # DQN损失函数

    def choose_action(self, state, EPISILO):  # 选择动作
        state = torch.unsqueeze(torch.FloatTensor(state), 0).to(self.device)
        if np.random.uniform() <= EPISILO:  # random policy
            action = np.random.randint(0, NUM_ACTIONS)
        else:  # greedy policy
            action_value = self.eval_net.forward(state)
            action = torch.max(action_value, 1)[1].cpu().item()
        return action

    def store_transition(self, state, action, reward, next_state):  # 储存记忆
        transition = np.hstack((state, [action, reward], next_state))
        index = self.memory_counter % MEMORY_CAPACITY
        self.memory[index, :] = transition
        self.memory_counter += 1

    def learn(self):  # 学习
        if self.learn_step_counter % Q_NETWORK_ITERATION == 0:
            self.target_net.load_state_dict(self.eval_net.state_dict())
        self.learn_step_counter += 1

        sample_index = np.random.choice(MEMORY_CAPACITY, BATCH_SIZE)
        batch_memory = self.memory[sample_index, :]
        batch_state = torch.FloatTensor(batch_memory[:, :NUM_STATES]).to(self.device)
        batch_action = torch.LongTensor(batch_memory[:, NUM_STATES:NUM_STATES + 1].astype(int)).to(self.device)
        batch_reward = torch.FloatTensor(batch_memory[:, NUM_STATES + 1:NUM_STATES + 2]).to(self.device)
        batch_next_state = torch.FloatTensor(batch_memory[:, NUM_STATES + 2:2 * NUM_STATES + 2]).to(self.device)

        q_eval = self.eval_net(batch_state).gather(1, batch_action)
        q_next = self.target_net(batch_next_state).detach()
        q_eval4next = self.eval_net(batch_next_state).detach()
        max_act4next = q_eval4next.max(1)[1].view(BATCH_SIZE, 1)
        selected_q_next = q_next.gather(1, max_act4next)
        q_target_unterminated = batch_reward + GAMMA * selected_q_next.view(BATCH_SIZE, 1)
        q_target = torch.where(batch_action != 10, q_target_unterminated, batch_reward)
        loss = self.loss_func(q_eval, q_target)

        self.train_loss.append(loss.cpu().detach().item())
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def save(self, save_dir):
        weights_dir = os.path.join(save_dir, 'weights')
        os.makedirs(weights_dir, exist_ok=True)
        eval_net_path = os.path.join(weights_dir, 'eval_net_aeroplane.pth')
        torch.save(self.eval_net, eval_net_path)
        print(f'模型权重已保存至: {eval_net_path}')

    def load(self, path):
        self.eval_net = torch.load(path)

def init_process(image, transform=None):
    if transform:
        image = transform(image)
    return image.unsqueeze(0)  # 在第0位的位置添加一维

def inter_process(image, bbx, transform=None):
    (left, upper, right, lower) = (bbx[0], bbx[2], bbx[1], bbx[3])
    image_crop = image.crop((left, upper, right, lower))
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
    device = torch.device("cuda:0" if (torch.cuda.is_available() and args.use_gpu) else "cpu")
    
    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)
    vis_dir = os.path.join(args.save_dir, 'visualization')
    os.makedirs(vis_dir, exist_ok=True)
    weights_dir = os.path.join(args.save_dir, 'weights')
    os.makedirs(weights_dir, exist_ok=True)

    image_names = np.array(load_images_names_in_data_set('aeroplane_trainval', path_voc))
    single_plane_image_names = []
    single_plane_image_gts = []

    for image_name in image_names:
        annotation = get_bb_of_gt_from_pascal_xml_annotation(image_name, path_voc)
        if len(annotation) > 1:
            continue
        single_plane_image_names.append(image_name)
        single_plane_image_gts.append(annotation[0][1:])

    trans = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
    ])

    dqn = DQN(device)
    EPISILO = args.EPISILO
    feature_exactrator = torchvision.models.vgg16(pretrained=True).features.to(device)

    # 使用系统默认英文字体
    try:
        font = ImageFont.load_default()  # 使用系统默认字体
    except:
        font = ImageFont.truetype("arial.ttf", 30)  # 备用英文字体

    for i in range(epochs):
        ep_reward = 0
        for index, image_name in enumerate(single_plane_image_names):
            image_path = os.path.join(path_voc + "JPEGImages", image_name + ".jpg")
            image_original = Image.open(image_path)
            width, height = image_original.size
            bbx_gt = single_plane_image_gts[index]

            if len(image_original.split()) == 1:
                img = cv2.imread(image_path)
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                img2 = np.zeros_like(img)
                img2[:, :, 0] = gray
                img2[:, :, 1] = gray
                img2[:, :, 2] = gray
                cv2.imwrite(image_path, img2)
                image_original = Image.open(image_path)

            image = init_process(image_original, trans).to(device)
            bbx = [0, width, 0, height]
            history_action = np.zeros(his_actions * NUM_ACTIONS)
            
            with torch.no_grad():
                vector = feature_exactrator(image).cpu().detach().numpy().reshape(7 * 7 * 512)
            state = np.concatenate([history_action, vector])
            step = 0

            while step < 50:
                iou = cal_iou(bbx, bbx_gt)
                if iou >= 0.9:
                    action = 8
                else:
                    action = dqn.choose_action(state, EPISILO)

                new_bbx = update_bbx(bbx, action)
                reward = reward_func(bbx, new_bbx, bbx_gt, action)

                action_vec = np.zeros(NUM_ACTIONS)
                action_vec[action] = 1.0
                history_action = np.concatenate([history_action[NUM_ACTIONS:], action_vec])

                with torch.no_grad():
                    vector = feature_exactrator(
                        inter_process(image_original, new_bbx, trans).to(device)
                    ).cpu().detach().numpy().reshape(7 * 7 * 512)
                next_state = np.concatenate([history_action, vector])

                dqn.store_transition(state, action, reward, next_state)
                ep_reward += reward

                if dqn.memory_counter >= MEMORY_CAPACITY:
                    dqn.learn()

                if action == 8 or step == 49:
                    if i == epochs - 1:
                        draw = ImageDraw.Draw(image_original)
                        # 绘制目标框（绿色）和搜索框（红色）
                        draw.rectangle([bbx_gt[0], bbx_gt[2], bbx_gt[1], bbx_gt[3]], outline='green', width=2)
                        draw.rectangle([bbx[0], bbx[2], bbx[1], bbx[3]], outline='red', width=2)
                        # 使用系统字体显示IOU值
                        draw.text(
                            (bbx[0], bbx[2]), 
                            f'IOU: {round(iou, 2)}', 
                            fill=(255, 0, 0), 
                            font=font, 
                            align='left'
                        )
                        # 保存可视化图片
                        vis_subdir = os.path.join(vis_dir, 'visualization_aeroplane_train')
                        os.makedirs(vis_subdir, exist_ok=True)
                        save_path = os.path.join(vis_subdir, f"{image_name}.jpg")
                        image_original.save(save_path)
                    break

                state = next_state
                bbx = new_bbx
                step += 1

        if EPISILO > 0.1:
            EPISILO = max(0.1, EPISILO - 0.1)

        print(f"Epoch: {i+1}/{epochs}, Reward: {round(ep_reward, 4)}")

    # 保存训练损失曲线
    plt.figure(figsize=(10, 6))
    plt.plot(np.arange(len(dqn.train_loss)), dqn.train_loss, label='Training Loss')
    plt.xlabel('Learning Steps')
    plt.ylabel('Loss')
    plt.legend()
    loss_save_path = os.path.join(vis_dir, 'loss', 'aeroplane_train.png')
    os.makedirs(os.path.dirname(loss_save_path), exist_ok=True)
    plt.savefig(loss_save_path)
    plt.close()

    # 保存模型权重
    dqn.save(args.save_dir)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Hierarchical Object Detection with Deep Reinforcement Learning')
    parser.add_argument('--gpu-devices', default='0', type=str, help='GPU device IDs for CUDA_VISIBLE_DEVICES')
    parser.add_argument('--use_gpu', action='store_true', help='Enable GPU usage', default=True)
    parser.add_argument('--EPISILO', type=float, default=0.9, help='Epsilon for epsilon-greedy policy')
    parser.add_argument('--save-dir', type=str, default='/root/autodl-tmp/results', help='Parent directory for saving outputs')
    
    args = parser.parse_args()
    main(args)