# config.py —— 强化学习编码与训练配置（统一推理/训练动作空间）

# ===== 编码器 / 码本 =====
IMG_SIZE   = 160
STRIDE     = 16
CODE_DIM   = 256
RVQ_LEVELS = 4
RVQ_M      = 256
RVQ_TOPK   = 4

# ===== 动作集合 =====
MOVE_ACTIONS = 4                      # 0← 1→ 2↑ 3↓
ACTION_K     = RVQ_LEVELS * RVQ_TOPK  # 替换动作总数
NUM_ACTIONS  = MOVE_ACTIONS + ACTION_K + 1
STOP_ID      = NUM_ACTIONS - 1
HIS_ACTIONS  = 8

# ===== 类别（按需改）=====
CLASSES = ["aeroplane"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}

# ===== 训练 =====
EPOCHS       = 30
LR           = 5e-3
BATCH_SIZE   = 128
ACCUM_STEPS  = 2
GAMMA        = 0.90
MEMORY_CAPACITY = 40000
UPDATE_EVERY    = 2
MIN_REPLAY      = 12000
MAX_STEPS       = 32

# ===== 并行/采样 =====
IMAGES_PER_ITER    = 4
N_AGENTS_PER_IMAGE = 4

# ===== 表征/缓存 =====
TABLE_FP16    = True
TABLE_WORKERS = 6
TABLE_BATCH   = 256

# ===== 显存/数值 =====
USE_AMP              = True
ALLOW_TF32           = True
USE_CHECKPOINT       = True
CHUNK_TRAIN_FORWARD  = 2
DEVICE = "cuda"

# ===== 损失/权重 =====
LAMBDA_BBOX   = 0.25
LAMBDA_CLS    = 1.00
AUX_BOX       = 0.50
MAX_GRAD_NORM = 5.0

# ===== 盒更新与最小宽高/移动步长 =====
ALPHA_BLEND = 0.90         # 替换后的回归框与当前框融合权重
MIN_BOX_HW  = 1e-3
SUBSCALE    = 0.30         # 移动动作步长（相对当前盒宽/高）

# ===== 奖励参数（新版）=====
# 形状化奖励：归一化IoU增益 + 置信增益 + 熵下降 + 中心距缩短 − 步惩罚 − 连续同动作惩罚
REW_W_IOU      = 0.55
REW_W_CONF     = 0.25
REW_W_ENT      = 0.10
REW_W_CENTER   = 0.10
REW_CLIP       = 2.0        # 奖励裁剪幅度

STEP_PENALTY_BASE   = 0.002  # 初始步惩罚
STEP_PENALTY_GROWTH = 1.5     # 随时间线性增大倍数（最后一步≈ base*(1+growth)）

REPEAT_PENALTY = 0.02         # 连续重复上一步动作的惩罚

# 停止奖励
R_STOP_POS        = 1.0
R_STOP_NEG        = 1.0
STOP_BONUS_SCALE  = 0.5       # IoU 超阈的额外加成比例

# ===== 终止门限调度 =====
TAU_MIN, TAU_MAX = 0.20, 0.70
TAU_INIT = 0.30
CLS_TH   = 0.40
STOP_WARMUP_STEPS = 10000

# ===== ε-greedy =====
EPS_START = 0.95
EPS_END   = 0.10
EPS_DECAY_STEPS = 400_000     # 放慢探索衰减
EPS_BURNIN      = 8_000

# ===== 目标网络 =====
TGT_MOMENTUM     = 0.005
TGT_WARMUP_STEPS = 10_000

# ===== PER（CPU）=====
PER_ALPHA    = 0.6
PER_BETA0    = 0.4
PER_BETA_INC = 1.5e-6
PER_EPS      = 1e-2

# ===== 可视化配色（Nature风格）=====
PLOT_ENABLE = False
NATURE = ["#1f77b4","#ff7f0e","#2ca02c","#d62728","#9467bd",
          "#8c564b","#e377c2","#7f7f7f","#bcbd22","#17becf"]

DATA_ROOT = "VOCdevkit/VOC2012"
SAVE_DIR  = "runs/dqn_multi"
