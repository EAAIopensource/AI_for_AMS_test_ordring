from enum import Flag
import os

from utils.seed_utils import bootstrap_cuda_deterministic_env

bootstrap_cuda_deterministic_env()

import torch
import yaml

class Config:
    """全局配置(RL 训练/推理与环境等；不再包含已弃用的监督学习预训练超参）。

    属性分为两大类，便于区分：
    （一）机制开关与行为模式：以 bool 为主的启用/关闭项，以及决定走哪条算法/结构分支的字符串枚举。
    （二）参数与其它：路径、设备、随机种子、数值超参、维度、列表与结构化配置；含 PPO→GSPO 的别名引用，
        书写顺序保持「被引用项先于引用项」。
    """

    # =====================================================================
    # （一）机制开关与行为模式
    # =====================================================================

    # --- 图、约束、输入重排与顺序检验 ---
    USE_DYNAMIC_GRAPH = True  # 硬/软约束需 True（mask 随步刷新）
    # 训练约束三档：none | soft | hard → checkpoint 标签 cstr-none / cstr-soft / cstr-hard
    TRAIN_CONSTRAINT_MODE = "soft"
    ENABLE_TEST_ITEM_ID_SHUFFLE = True
    INPUT_ORDER_CHECK_ENABLED = False
    INPUT_ORDER_CHECK_VERBOSE = False  # False: 签名变化或重排时打；True: 每次 reset 打

    # --- 解码器与训练算法分支（字符串枚举）---
    RL_ALGORITHM = 'light_gspo'  # 本开源包仅保留 Light-GSPO
    # light_gspo：经典序列级 REINFORCE，L_policy = -E[L_i·A_i]（L_i=联合 log π，无 T_i 归一化）
    POLICY_ENCODER_TYPE = 'gnn'  # 'gnn' | 'mlp'
    DECODER_TYPE = 'pointer'  # 'transformer' | 'pointer'
    TRANSFORMER_DECODER_TGT_MODE = 'node_memory'  # 'node_memory' | 'id_embed'
    POINTER_QUERY_GENERATOR = 'lstm'  # 'lstm' | 'transformer'
    STEPWISE_AGGREGATION_METHOD = 'mean'  # 'mean' | 'weighted_sum'
    MULTI_SOURCE_STRATEGY = 'sequential'  # 'sequential' | 'shuffled_round_robin' | 'round_robin' | 'weighted_random'

    # --- Transformer 序列生成诊断（开关）---
    # 下列生成行为已固定于 utils/transformer_fixed.py，不再在本文件展开：
    # TRANSFORMER_REQUIRE_VALID_PERMUTATION_FOR_REWARD / TRANSFORMER_GSPO_SIMPLE_NEGATIVE_TIME_REWARD / ...
    TRANSFORMER_SEQUENCE_DEBUG = False
    TRANSFORMER_SEQUENCE_DEBUG_ON_INCOMPLETE = True
    TRANSFORMER_SEQUENCE_LOG_TRAIN_BATCH = True
    TRANSFORMER_SEQUENCE_LOG_EVERY_GENERATION = False

    # --- Pointer 解码（仅优化头 v；约束由 GSPO 复合时间奖励 + 推理可选 data.mask 硬抑制）---
    POINTER_USE_GLIMPSE = True

    # --- 约束上下文模块（在 GNN 前聚合约束边，可选）---
    CONSTRAINT_CONTEXT_ENABLED = True
    CONSTRAINT_CONTEXT_USE_EDGE_DIR = True

    # --- 推理策略与 checkpoint 合并 ---
    POLICY_CHECKPOINT_USE_ARCH_SUBDIR = True  # 权重是否按 编码器_解码器 子目录存放
    INFER_USE_GREEDY = False
    INFER_USE_RANDOM_SEQUENCE = False
    INFER_APPLY_CHECKPOINT_TRAINING_CONFIG = True
    INFER_RESTORE_MASK_CONSTRAINT_KEYS_IF_CKPT_OVERWROTE = True
    # 推理 logits 硬掩码兜底（仅推理）：none | always_hard | on_violation
    INFER_CONSTRAINT_MASK_FALLBACK = "on_violation"

    # --- 仿真噪声（开关）---
    EXECUTION_TIME_NOISE_ENABLED = False
    PARAM_CHANGE_TIME_NOISE_ENABLED = True

    # --- 逐步决策与价值估计 ---
    USE_STEPWISE_DECISION = True
    USE_STATE_VALUE_ESTIMATION = True

    # --- 策略网络校验 ---
    POLICY_ENABLE_INDEX_VALIDATION = True

    # --- 多数据源（Light GSPO 单命令顺序增量见 MULTI_SOURCE_AUTO_INCREMENTAL）---
    MULTI_SOURCE_TRAINING = False
    # True：首源随机初始化、不 --load_pretrained；切到下一源时自动以当前策略快照为冻结参考并启用 KL
    MULTI_SOURCE_AUTO_INCREMENTAL = True
    # sequential 策略下按总步数均分每源步数（num_steps // 源数量）；False 时用 MULTI_SOURCE_STEPS_PER_SOURCE
    MULTI_SOURCE_SEQUENTIAL_AUTO_SPLIT = True
    # 多源 checkpoint / 日志命名连接符，如 HCE8055+HCE8056+HCE4644
    MULTI_SOURCE_CHECKPOINT_TAG_JOIN = "+"

    # --- Light-GSPO / 复合时间奖励 ---
    RL_USE_LR_SCHEDULER = True
    PPO_USE_LR_SCHEDULER = RL_USE_LR_SCHEDULER  # 兼容旧键名
    GSPO_REWARD_USE_NEGATIVE_TIME_ONLY = True
    GSPO_USE_COMPOSITE_TIME_REWARD = True
    # 提出方法固定：composite_time
    CONSTRAINT_REWARD_MODE = "composite_time"
    CONSTRAINT_FIXED_WEIGHT = 10.0
    CONSTRAINT_LAGRANGIAN_INITIAL_LAMBDA = 1.0
    CONSTRAINT_LAGRANGIAN_LR = 0.01
    CONSTRAINT_LAGRANGIAN_TOLERANCE = 0.0
    CONSTRAINT_LAGRANGIAN_MAX = 1000.0
    CONSTRAINT_LAGRANGIAN_MIN = 0.0
    GSPO_RANDOM_BASELINE_SAMPLES = 20
    # PPO ratio clip：标准 GSPO 序列级 clip；True=全程裁剪，False=不裁剪
    GSPO_RATIO_CLIP_ENABLED = True
    GSPO_ZERO_ADVANTAGE_RESAMPLE_ENABLED = True
    # 组内 advantage 全 0（raw_reward 全相同）时：强制温度随机采样并加宽温度区间
    GSPO_ZERO_ADVANTAGE_RESAMPLE_FORCE_STOCHASTIC = True
    GSPO_ZERO_ADVANTAGE_RESAMPLE_TEMP_SCALE = 2.0
    GSPO_STEP_SUMMARY_LOG_ENABLED = True
    # 标准 GSPO 无 KL；GRPO / Light GSPO 增量训练由 unified_rl_train 或 LIGHT_GSPO_ENABLE_KL 单独开启
    GSPO_ENABLE_KL = False
    GSPO_DISABLE_KL_WHEN_SCRATCH = False
    # 增量训练：参考网络加载 GSPO_REFERENCE_MODEL_PATH 后冻结，KL 约束「当前 vs 旧策略」
    # 首源从头训（无 --load_pretrained）→ KL 关闭；次源起加 --load_pretrained 并指向首源 checkpoint 即可启用
    GSPO_REF_FREEZE_CROSS_TASK = True
    GSPO_CLIP_ADVANTAGES = True
    GSPO_OUTLIER_REMOVAL = True
    # True 时组采样全程 argmax，易致轨迹/时间相同 → 组内 advantage≈0；light_gspo 建议保持 False
    GSPO_USE_GREEDY = False
    # 可选：仅参考网络硬掩码 rollout（需 USE_DYNAMIC_GRAPH、参考网络；与 hard 训练互斥时保持 False）
    GSPO_REF_HARD_MASK_SAMPLING = False
    GSPO_VERBOSE_STEP_DIAGNOSTIC = True
    # 训练日志：打印/写入 metrics 中的重要性比值 exp(log π - log π_ref)（同组 rollout 序列）；关闭可减少输出
    GSPO_DEBUG_IMPORTANCE_RATIO = True
    GSPO_DIAGNOSTIC_ALERTS_ENABLED = True
    GSPO_REPLAY_CONSISTENCY_CHECK_ENABLED = True
    PHASE_ADJUSTED_CLIPPING = True
    GSPO_USE_PARALLEL_GENERATION = False
    # S(t)/GSC 在线调 G；Light-GSPO / 标准 GSPO 共用
    GSC_ENABLED = True

    # --- 其它调试 ---
    JSP_TIME_BREAKDOWN_DEBUG_ENABLED = False
    # 训练结束后在 log 目录写入 CSV + 曲线图（约束/时间/奖励）
    TRAINING_CURVES_ENABLED = True
    TRAINING_CURVES_SUBDIR = "training_curves"
    # 同步导出 training_curves/training_history.json（全量逐步 metrics，便于二次加工）
    TRAINING_EXPORT_FULL_HISTORY_JSON = True
    TRAINING_EXPORT_ARTIFACTS_MANIFEST = True
    # 训练过程 rollout 序列保存 + t-SNE/PCA 可视化（CUSUM 两阶段着色）
    SEQUENCE_SPACE_VIZ_ENABLED = True
    SEQUENCE_SPACE_SUBDIR = "sequence_space"

    # =====================================================================
    # （二）参数 — 路径、设备、种子、数值超参、维度、列表与结构化配置
    # =====================================================================

    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    SEED = 123
    SEED_DETERMINISTIC = True  # True: cuDNN/CuBLAS 确定性（CUBLAS_WORKSPACE_CONFIG=:4096:8）；False: 允许 benchmark

    # --- 多随机种子 RL 训练（unified_rl_train.py / 实验一至四）---
    MULTI_SEED_TRAINING_ENABLED = False  # True: 按 MULTI_SEED_LIST 依次训练多轮
    MULTI_SEED_PRIMARY = 123  # 须与 SEED 一致；仅该 seed 的权重写入 *_latest_* checkpoint
    MULTI_SEED_COUNT = 10  # 正式实验统计检验：主种子起连续 N 个，步长 +1
    # 类体内 list 推导式无法引用同类属性（Py3 作用域），须用 list(range(...))
    MULTI_SEED_LIST = list(range(MULTI_SEED_PRIMARY, MULTI_SEED_PRIMARY + MULTI_SEED_COUNT))
    MULTI_SEED_UPDATE_LATEST_ALL_SEEDS = False  # True: 每个 seed 都覆盖 latest（一般不推荐）
    MULTI_SEED_SUMMARY_DIR = "./experiment/results"  # 多 seed 汇总 JSON / 性能评估输出目录
    RL_PERF_EVAL_REWARD_THRESHOLD = -40.0  # 收敛评估：首次 avg_reward ≥ 该阈值 的步数
    # 多种子命名：logs/ms-{session}/... 与 checkpoint 含 ms-/seed- 标签
    MULTI_SEED_USE_SESSION_SUBDIR = True  # True: 日志写入 logs/ms-{session_id}/
    MULTI_SEED_RUN_NAME_INCLUDE_SESSION = True  # run 名含 ms-{session_id}_
    MULTI_SEED_CHECKPOINT_INCLUDE_SESSION = True  # checkpoint 文件名含 ms-{session_id}
    MULTI_SEED_RUN_NAME_SEED_STYLE = "hyphen"  # hyphen: seed-123_；compact: seed123_
    MULTI_SEED_WRITE_SESSION_MANIFEST = True  # 多种子结束后写 logs/ms-{session}/session_manifest.json
    RL_TRAINING_LOG_LAYOUT = "default"

    # --- 路径 ---
    INSTRUMENT_CONFIG_PATH = "./configs/instruments_config.yaml"
    TEST_CONFIG_PATH = "./configs/HCE8055.yaml"
    INFER_TEST_CONFIG_PATH = "./configs/HCE4620.yaml"
    # 对照实验权重库根（exp1/exp2/exp4）；SAVE_DIR 可指向其子目录，加载时仍回退到此根
    MODELS_LIBRARY_ROOT = "./saved_models"
    # 对照实验权重布局：exp1/{algo}/ | exp2/{hard|soft|none|rw-*}/{curron|curroff}/ | exp4/{arch}/V*
    PRETRAINED_MODEL_PATH = "./saved_models/exp1/light_gspo/light_gspo_latest_cstr-soft_HCE8055.pth"
    SAVE_DIR = "./saved_models"
    LOG_DIR = "./logs"
    TB_LOG_ROOT = "./logs"  # TensorBoard 等日志根路径（checkpoint 合并时保留本机项）
    CONFIG_DIR = "./configs"
    # 默认推理：实验二硬掩码 + 无课程（curroff）seed-123
    INFER_MODEL_PATH = (
        "./saved_models/exp2/hard/curroff/"
        "light_gspo_cstr-hard_HCE8055_ms-20260703_205023_seed-123_20260704_091121.pth"
    )
    # 增量/参考策略：实验二硬掩码 + 课程开（curron）seed-123 ep200
    GSPO_REFERENCE_MODEL_PATH = (
        "./saved_models/exp2/hard/curron/"
        "light_gspo_cstr-hard_HCE8055_ms-20260711_154417_seed-123_curron_ep200.pth"
    )

    # --- 推理采样参数（非 bool）---
    INFER_TEMPERATURE = 0.7
    INFER_NUM_SAMPLES = 5
    # 推理结束后按最优排序导出内容 JSON（testInfo/testSequence/type）
    INFER_EXPORT_OPTIMIZED_JSON = True
    INFER_OUTPUT_JSON_DIR = "./output/infer"
    INFER_OUTPUT_JSON_PATH = None  # 非空时作为固定输出路径

    # --- 顺序检验预览长度；Transformer 诊断步长/文件 ---
    INPUT_ORDER_CHECK_PREVIEW_N = 12
    TRANSFORMER_SEQUENCE_DEBUG_EVERY_N_STEPS = 0
    TRANSFORMER_SEQUENCE_DEBUG_FILE = ''

    # --- Pointer 结构数值 ---
    POINTER_TRANSFORMER_LAYERS = 2
    POINTER_TRANSFORMER_NHEADS = 8
    POINTER_TRANSFORMER_FF_DIM = 1024
    POINTER_TRANSFORMER_DROPOUT = 0.1
    POINTER_GLIMPSE_HEADS = 8
    POINTER_LOGIT_CLIP = 10.0

    # --- 约束上下文数值 ---
    CONSTRAINT_CONTEXT_DROPOUT = 0.1
    CONSTRAINT_CONTEXT_GATE_INIT = 0.1

    # --- 时间噪声区间 ---
    EXECUTION_TIME_NOISE_LOW = 0.9
    EXECUTION_TIME_NOISE_HIGH = 1.1
    PARAM_CHANGE_TIME_NOISE_LOW = 0.98
    PARAM_CHANGE_TIME_NOISE_HIGH = 1.02

    # --- 逐步决策 / MC 数值 ---
    MC_STATE_SAMPLES = 5
    DISCOUNT_FACTOR = 1.0
    MC_CACHE_SIZE = 1000

    # --- GNN 与边特征 ---
    GNN_INPUT_DIM = 64
    GNN_HIDDEN_DIM = 256
    GNN_OUTPUT_DIM = 256
    GNN_NUM_LAYERS = 4
    GNN_DROPOUT = 0.1
    EDGE_FEATURE_DIM = 11

    # --- Transformer 序列生成器数值 ---
    TRANSFORMER_NHEADS = 8
    TRANSFORMER_FF_DIM = 512
    TRANSFORMER_DROPOUT = 0.1
    TRANSFORMER_DECODER_LAYERS = 4
    # 自回归步数上限；须 ≥ 最大评估芯片测试项数，且 ≥ TRANSFORMER_VOCAB_SIZE
    MAX_SEQUENCE_LENGTH = 300
    # Transformer 固定词表（action_embedding / output_proj）；0 = 仅用数据源自动探测。
    # 设为 300 以覆盖当前 configs 下全部芯片（最大约 163）；改此值后须重新训练 Transformer 权重。
    TRANSFORMER_VOCAB_SIZE = 300

    # --- 策略网络正则与校验阈值 ---
    POLICY_WEIGHT_DECAY = 1e-5
    POLICY_INDEX_VALIDATION_THRESHOLD = 0.1

    # --- 纯 RL 微调（学习率见 RL_LR）---
    FINE_TUNE_BATCH_SIZE = 1
    # 正式对照实验（exp1–4）与 unified 默认训练步数；可用 --num-steps 覆盖
    FINE_TUNE_TOTAL_STEPS = 200
    # 对比实验：各算法统一跑满 FINE_TUNE_TOTAL_STEPS，禁用稳定性早停（便于观察模式崩溃）
    RL_FIXED_STEP_TRAINING = True
    FINE_TUNE_EVAL_SAMPLES = 1
    FINE_TUNE_EVAL_SAMPLES_DEFAULT = 1

    # --- 多数据源列表与步长 ---
    # sequential + AUTO_SPLIT 时由 num_steps÷源数 覆盖；此处为 AUTO_SPLIT 关闭时的默认值
    MULTI_SOURCE_STEPS_PER_SOURCE = 25
    TRAINING_SOURCES = [
        {
            "name": "HCE8055",
            "test_config_path": "./configs/HCE8055.yaml",
            "pretrain_csv": None,
            "weight": 1.0,
        },
        {
            "name": "HCE3009",
            "test_config_path": "./configs/HCE3009.yaml",
            "pretrain_csv": None,
            "weight": 1.0,
        },
        # {
        #     "name": "HCE4644",
        #     "test_config_path": "./configs/HCE4644.yaml",
        #     "pretrain_csv": None,
        #     "weight": 1.0,
        # },
    ]

    # --- JSP ---
    JSP_MAX_OPERATIONS = 30
    # 单测试项局部调度时限（秒）。原 0.05 过紧，正常优先规则调度常略超并刷屏“超时”。
    JSP_TIME_LIMIT = 1.0

    # --- RL 共用学习率 ---
    RL_LR = 1e-4
    RL_LR_SCHEDULER_TYPE = 'cosine'
    RL_LR_MIN_RATIO = 0.1
    RL_LR_STEP_SIZE = 500
    RL_LR_GAMMA = 0.5
    FINE_TUNE_LR = RL_LR

    # --- 组大小 / 价值头等数值（Light-GSPO 与兼容键）---
    PPO_LR = RL_LR
    PPO_ROLLOUT_SIZE = 8  # Light-GSPO 默认组大小
    PPO_EPOCHS = 4
    PPO_MINIBATCH_SIZE = PPO_ROLLOUT_SIZE
    PPO_GAMMA = 0.99
    PPO_GAE_LAMBDA = 0.95
    PPO_LAMBDA_ACTOR = 0.95
    PPO_LAMBDA_CRITIC = 1.0
    PPO_RATIO_CLIP_EPS = 0.35
    PPO_VALUE_CLIP_EPS = 0.2
    PPO_POLICY_LOSS_COEF = 1.0
    PPO_VALUE_LOSS_COEF = 0.5
    PPO_ENTROPY_COEF = 0.01
    PPO_MAX_GRAD_NORM = 0.5
    PPO_VALUE_WARMUP_STEPS = 0
    PPO_VALUE_WARMUP_COEF = 0.8
    PPO_POLICY_WARMUP_COEF = 0.3
    PPO_VALUE_HEAD_HIDDEN_DIM = 256
    PPO_VALUE_HEAD_DROPOUT = 0.1
    PPO_LR_SCHEDULER_TYPE = RL_LR_SCHEDULER_TYPE
    PPO_LR_MIN_RATIO = RL_LR_MIN_RATIO
    PPO_LR_STEP_SIZE = RL_LR_STEP_SIZE
    PPO_LR_GAMMA = RL_LR_GAMMA

    # --- GSPO：别名引用 PPO；专有数值 ---
    GSPO_GROUP_SIZE = PPO_ROLLOUT_SIZE
    GSPO_RATIO_CLIP_EPS = PPO_RATIO_CLIP_EPS
    GSPO_PPO_EPOCHS = PPO_EPOCHS
    GSPO_PPO_MINIBATCH_SIZE = PPO_MINIBATCH_SIZE
    GSPO_ZERO_ADVANTAGE_RESAMPLE_MAX_RETRIES = 1
    GSPO_DIAGNOSTIC_ALERT_EVERY_N_STEPS = 10
    GSPO_DIAGNOSTIC_ALERT_WARMUP_STEPS = 5
    GSPO_ALERT_RATIO_MEAN_MIN = 0.2
    GSPO_ALERT_RATIO_MEAN_MAX = 1.8
    GSPO_ALERT_CLIP_FRACTION_HIGH = 0.6
    GSPO_ALERT_TOKEN_RATIO_NEAR_ZERO = 1e-3
    GSPO_REPLAY_CONSISTENCY_ATOL = 1e-3
    GSPO_REPLAY_CONSISTENCY_RTOL = 1e-2
    GSPO_REPLAY_ALERT_MEAN_ABS_THRESHOLD = 0.5
    GSPO_REPLAY_ALERT_MAX_ABS_THRESHOLD = 2.0
    GSPO_KL_WARMUP_STEPS = 5
    GSPO_KL_COEFF = 0.05  # GSPO KL 系数
    GSPO_KL_TARGET = 1
    GSPO_ENTROPY_COEFF = PPO_ENTROPY_COEF
    GSPO_MAX_GRAD_NORM = PPO_MAX_GRAD_NORM
    GSPO_NORM_STRATEGY = 'mean'
    # Light GSPO 优势基准：'min'=R_i-min(R)（非零和，避免 mean-center+相近 L_i 使 loss→0）；'mean'=组内减均值
    GSPO_LIGHT_ADV_BASELINE = 'min'
    GSPO_CLIP_VALUE = 5.0
    GSPO_OUTLIER_SIGMA = 2.0
    # 组采样温度区间 [T_lo, T_hi]：首条固定 T=1.0，其余在区间内 linspace；放宽可提高组内轨迹/时间差异
    GSPO_TEMPERATURE_RANGE = [0.6, 1.4]
    GSPO_LR = RL_LR
    GSPO_USE_LR_SCHEDULER = RL_USE_LR_SCHEDULER
    GSPO_LR_SCHEDULER_TYPE = RL_LR_SCHEDULER_TYPE
    GSPO_LR_MIN_RATIO = RL_LR_MIN_RATIO
    GSPO_LR_STEP_SIZE = RL_LR_STEP_SIZE
    GSPO_LR_GAMMA = RL_LR_GAMMA
    GSPO_REF_PERF_WINDOW = 50
    GSPO_REF_IMPROVEMENT_THRESHOLD = 0.001
    GSPO_REF_STABLE_STEPS = 2
    GSPO_REF_EVAL_FREQUENCY = 5

    # 兼容键（本包不再提供标准 GSPO/GRPO 训练器）
    GSPO_USE_STANDARD_GSPO_LOSS = False
    GSPO_STANDARD_ENTROPY_COEFF = 0.01
    GSPO_USE_GRPO_STANDARD_LOSS = False
    GRPO_RATIO_CLIP_EPS = 0.2
    GRPO_KL_COEFF = 0.04
    GRPO_ENTROPY_COEFF = 0.01
    GRPO_ENABLE_KL = False
    GRPO_PPO_EPOCHS = PPO_EPOCHS
    GRPO_GROUP_SIZE = PPO_ROLLOUT_SIZE
    GRPO_RATIO_CLIP_ENABLED = False
    GRPO_GSC_ENABLED = False
    GRPO_DISABLE_KL_WHEN_SCRATCH = False
    GRPO_REF_FREEZE_CROSS_TASK = False
    GSPO_REF_INIT_EVAL_SAMPLES = 20
    GSPO_KL_EXP_SCALE = 10.0
    GSPO_KL_MIN_COEFF = 0.001
    GSPO_KL_MAX_COEFF = 0.1
    KL_DYNAMIC_ADJUST_ENABLED = False

    # --- Light GSPO（RL/light_gspo_trainer.py；默认读 GSPO_*，LIGHT_GSPO_* 可覆盖）---
    LIGHT_GSPO_GROUP_SIZE = GSPO_GROUP_SIZE
    LIGHT_GSPO_ENABLE_KL = False
    LIGHT_GSPO_KL_COEFF = GSPO_KL_COEFF
    LIGHT_GSPO_KL_MIN_COEFF = GSPO_KL_MIN_COEFF
    LIGHT_GSPO_KL_MAX_COEFF = GSPO_KL_MAX_COEFF
    LIGHT_GSPO_TEMPERATURE_RANGE = GSPO_TEMPERATURE_RANGE
    LIGHT_GSPO_NORM_STRATEGY = GSPO_NORM_STRATEGY
    LIGHT_GSPO_REF_HARD_MASK_SAMPLING = GSPO_REF_HARD_MASK_SAMPLING
    LIGHT_GSPO_ENTROPY_COEFF = 0.0
    LIGHT_GSPO_GSC_ENABLED = GSC_ENABLED
    LIGHT_GSPO_ZERO_ADVANTAGE_RESAMPLE_ENABLED = GSPO_ZERO_ADVANTAGE_RESAMPLE_ENABLED
    LIGHT_GSPO_ZERO_ADVANTAGE_RESAMPLE_MAX_RETRIES = GSPO_ZERO_ADVANTAGE_RESAMPLE_MAX_RETRIES

    # --- 训练阶段平台检测（课程 time_only→full 与 CUSUM rising→refinement 共用）---
    TRAINING_PLATEAU_WINDOW = 20
    TRAINING_PLATEAU_MIN_STEPS = 20
    TRAINING_PLATEAU_PERSIST_STEPS = 5
    TRAINING_PLATEAU_MAX_MEAN_ABS_DELTA = 0.35
    TRAINING_PLATEAU_MAX_ABS_SLOPE = 0.05
    TRAINING_PLATEAU_MAX_REL_RANGE = None
    TRAINING_PLATEAU_MAX_REL_MEAN_ABS_DELTA = 0.008
    # --- RL 课程学习：soft=先仅时间奖励再约束惩罚；hard=先无硬掩码再施加硬掩码 ---
    RL_CURRICULUM_ENABLED = True
    RL_CURRICULUM_BASELINE_GAP_RATIO = 0.02

    # --- GSC（group-size control）：S(t) 与 G 自适应 ---
    # S(t) 滑动窗 W 与 TRAINING_PLATEAU_WINDOW 一致（见 training_plateau_from_config）
    # S(t) 复合指标权重（收紧判据：精调期连续 K 步 S(t) > S_goal+offset）
    GSC_ALPHA = 0.5
    GSC_BETA = 0.2
    # 人为最终达标目标 S_goal（精调期收紧、早停）
    GSC_S_GOAL = 0.15
    GSC_S_GOAL_PLATEAU = None
    # 稳定性早停（RL_FIXED_STEP_TRAINING=True 时强制关闭，see RL.gsc_controller)
    GSC_EARLY_STOP_ENABLED = False
    GSC_EARLY_STOP_S_GOAL = None
    GSC_EARLY_STOP_ALIGN_PHASE3_UPPER = True
    GSC_EARLY_STOP_MARGIN = 0.05  # ALIGN=False 时用 S_goal×(1+margin)
    GSC_EARLY_STOP_CONSECUTIVE = 15
    GSC_EARLY_STOP_MIN_STEPS = 40
    GSC_EARLY_STOP_REQUIRE_MONITORING = True
    # S(t) KNN 去趋势：始终拟合批次总奖励 avg_reward（时间+约束），不用 -avg_time
    GSC_USE_KNN_DETREND = True  # S(t) 用 ε=R_total-R_knn；False=窗口线性去趋势
    # 总奖励常为负，KNN 默认线性 y；仅当序列全为正时可设 False 启用 log(y)
    GSC_KNN_LINEAR_Y = True
    GSC_KNN_K_BANDWIDTH = 24
    GSC_KNN_PHASE_MODE = "k"
    GSC_KNN_PHASE_STEP = 20.0
    GSC_KNN_K_EARLY = 2.0
    GSC_KNN_K_LATE = 8.0
    GSC_KNN_HISTORY_MODE = "window"  # window=因果 W 步；full=全历史
    # --- 两阶段稳定性调控：上升期 / 精调期（平台判据见 TRAINING_PLATEAU_*）---
    # 收紧：连续 K 步 S(t) > S_goal+offset
    GSC_TWO_PHASE_TIGHTEN_CONSECUTIVE = 5
    GSC_TWO_PHASE_TARGET_UPPER_OFFSET = 0.05
    GSC_TWO_PHASE_TARGET_MARGIN = 0.15
    GSC_TWO_PHASE_ENABLE_LOGGING = False
    # 课程学习：time_only→full 时重置 S(t) 窗；time_only 平台期提前启用 G 调控
    GSC_CURRICULUM_RESET_S_ON_SWITCH = True
    GSC_G_DURING_CURRICULUM_TIME_ONLY = True
    # G 启动延时 + 每次收紧后冷却：训练前 N 步与每次 G↑ 后各冷却 N 步，期间禁止再次收紧
    GSC_N_COOLDOWN = 10
    GSC_G_MIN = 8
    # Light-GSPO CUSUM 收紧时 G 上限（初始 G=GSPO_GROUP_SIZE=16）
    GSC_G_MAX = 16
    # G 在 [G_MIN,G_MAX] 上均分 n 个控制间隔（n+1 档）；收紧/放松每次只挪一档
    GSC_N_INTERVALS = 4
    GSC_G_INTERVALS = None  # None 则用 N_INTERVALS
    GSC_INIT_GROUP_SIZE = None  # None → GSPO_GROUP_SIZE；须在 [G_MIN, G_MAX] 档位内
    GSC_PLOT_ENABLED = True
    GSC_PLOT_KNN_OVERLAY = True  # 控制图 reward 子图叠加 R_total（时间+约束）KNN 拟合曲线
    GSC_PLOT_EVERY_N_STEPS = 100
    GSC_PLOT_SUBDIR = "gsc_control"
    # 训练结束后在 gsc_control/ 输出两阶段稳定性诊断 dashboard
    GSC_DASHBOARD_ENABLED = True
    # False=GSPO_RATIO_CLIP_ENABLED 时全程裁剪；True=仅 G 达收紧上界后才启用 clip
    GSC_RATIO_CLIP_LAST_RESORT = False

    # --- Performance 曲线离线分析（experiment/lwlr_fit_performance.py；KNN/稳定性/控制见上 GSC_*）---
    # True：默认使用 logs 下与当前 enc/dec/arch/src 匹配的最新训练 run（按目录名时间戳）
    PERF_FIT_USE_LATEST_RUN = True
    # None=按 config 自动推导匹配片段；非空字符串则作为目录名子串过滤
    PERF_FIT_RUN_MATCH = None
    # 无匹配 run 时的回退目录名（相对 logs/）
    PERF_FIT_DEFAULT_RUN = (
        "rl-gspo_enc-gnn_dec-pointer_arch-gnn_pointer_src-HCE8055_20260503_114656"
    )
    PERF_FIT_DEFAULT_TAG = "BatchAvgTime"
    # 离线数据路径（相对项目根或绝对路径；None 表示走默认推导）
    # 优先级: PERF_FIT_OFFLINE_CSV > PERF_FIT_OFFLINE_LOGDIR > logs/PERF_FIT_DEFAULT_RUN
    PERF_FIT_OFFLINE_CSV = None
    PERF_FIT_OFFLINE_LOGDIR = None
    PERF_FIT_OFFLINE_OUTDIR = None
    PERF_FIT_STABILITY_ENABLED = True
    PERF_FIT_SIMULATE_GSPO_CONTROL = True

    # =====================================================================
    # （三）实验区 — 泛化性检验（experiment/exp3_generalization_evaluation.py）
    # =====================================================================
    # 总开关与输出
    GENERALIZATION_EVAL_ENABLED = True
    GENERALIZATION_EVAL_TRAIN_SOURCE = "HCE8055"  # 自动解析 latest 权重时的训练芯片 ID
    GENERALIZATION_EVAL_NUM_SAMPLES = 10
    # Random 基线独立采样次数；MRI 参考 = 每个测试芯片上该次数随机可行序列耗时的均值
    GENERALIZATION_EVAL_RANDOM_NUM_SAMPLES = 1000
    # 随机基线磁盘缓存（跨实验复用，按芯片 + 采样次数 + 配置哈希校验）
    GENERALIZATION_EVAL_RANDOM_BASELINE_CACHE_ENABLED = True
    GENERALIZATION_EVAL_RANDOM_BASELINE_CACHE_DIR = "./experiment/cache/random_baselines"
    # True：泛化评估含 GA / ACO / BA（可与 --full 联用）
    GENERALIZATION_EVAL_INCLUDE_META_HEURISTICS = True
    GENERALIZATION_EVAL_OUTPUT_DIR = "./experiment/results"
    GENERALIZATION_EVAL_POR_THRESHOLD_PCT = 0.0  # 正优化率阈值（%），0 表示提升>0 即计为正优化
    # MRI / POR / 箱线图节省率 的参考基准：random（n 次随机可行序列的耗时均值）| manual
    GENERALIZATION_EVAL_MRI_REFERENCE = "random"
    GENERALIZATION_EVAL_BASELINE_ID = "random"
    GENERALIZATION_EVAL_BASELINE_LABEL = "随机基线"
    GENERALIZATION_EVAL_MANUAL_BASELINE_LABEL = "产线原始序列"
    # True：推理时强制 USE_DYNAMIC_GRAPH + INFER_DISABLE_CONSTRAINT_LOGIT_RELAX
    GENERALIZATION_EVAL_FORCE_CONSTRAINT_MASK = True

    # 泛化评估约束 preset 见 utils.train_constraint_mode.build_generalization_constraint_mode_entries()

    # --- 强化学习方法（本包仅 Light-GSPO + 复合时间奖励）---
    GENERALIZATION_EVAL_PREFERRED_SEED = 123
    GENERALIZATION_EVAL_RL_METHODS = [
        {
            "name": "Light GSPO",
            "algorithm": "light_gspo",
            "enabled": True,
            "highlight": True,
            "train_source": "HCE8055",
            "constraint_mode": "cstr-soft",
            "model_path": None,
        },
    ]

    # --- 元启发式共用默认（GA / ACO / BA；可被各方法条目覆盖）---
    # 与 RL 训练预算对齐：组内 G=8 × 200 步 ≈ 1600 次仿真
    # → population_size × max_iterations = 40 × 40 = 1600
    # population_size ↔ GA种群 / ACO蚂蚁数 / BA蜂群规模
    # max_iterations  ↔ GA代数 / ACO迭代 / BA周期
    GENERALIZATION_EVAL_META_SHARED = {
        "num_samples": 10,       # 每芯片独立运行次数（种子 123–132）
        "population_size": 40,   # 群体规模（对等 RL 组采样×迭代预算）
        "max_iterations": 40,    # 外层迭代轮数
    }

    # --- 启发式 / 基线算法（id 供脚本分支；run_chapter_baselines / baseline_methods）---
    GENERALIZATION_EVAL_HEURISTIC_METHODS = [
        {
            "name": "工程师手写顺序",
            "id": "manual",
            "enabled": True,
            "description": "YAML test_items 文件顺序（产线 Manual 基线）",
        },
        {
            "name": "随机基线",
            "id": "random",
            "enabled": True,
            "description": "逐步 create_mask 内均匀随机采样",
        },
        {
            "name": "SPT",
            "id": "spt",
            "enabled": True,
            "description": "最短预估加工时间优先（约束可行域内；确定性，每芯片 1 次）",
            "num_samples": 1,
        },
        {
            "name": "LPT",
            "id": "lpt",
            "enabled": True,
            "description": "最长预估加工时间优先（约束可行域内；确定性，每芯片 1 次）",
            "num_samples": 1,
        },
        {
            "name": "遗传算法",
            "id": "ga",
            "enabled": False,
            "description": "TestSchedulingGA；共用 population_size/max_iterations；专有交叉/变异率",
            # 共用（可省略，回退 GENERALIZATION_EVAL_META_SHARED）
            "num_samples": 10,
            "population_size": 40,
            "max_iterations": 40,
            # GA 专有
            "ga_mutation_rate": 0.15,
            "ga_crossover_rate": 0.7,
        },
        {
            "name": "蚁群算法",
            "id": "aco",
            "enabled": False,
            "description": "TestSchedulingACO；共用 population_size/max_iterations；专有信息素参数",
            "num_samples": 10,
            "population_size": 40,
            "max_iterations": 40,
            # ACO 专有
            "aco_alpha": 1.0,
            "aco_beta": 2.0,
            "aco_evaporation": 0.1,
            "aco_q": 1.0,
        },
        {
            "name": "蜜蜂算法",
            "id": "ba",
            "enabled": False,
            "description": "TestSchedulingBeeAlgorithm (ABC)；共用 population_size/max_iterations；专有放弃阈值",
            "num_samples": 10,
            "population_size": 40,
            "max_iterations": 40,
            # BA 专有
            "ba_limit": 10,
        },
    ]

    # --- 泛化性评估数据源（测试用例名称 + YAML 路径）---
    # True：Config.__init__ 自动扫描 CONFIG_DIR 下全部含 test_items 的 YAML
    GENERALIZATION_EVAL_AUTO_DISCOVER_DATASETS = True
    # Exp1 Light-GSPO 芯片均值 MRI≤0 的负优化用例，不再参与泛化评估
    # Exp1 Light-GSPO 芯片均值 MRI≤0 的负优化用例，不再参与泛化评估；
    # 训练源 HCE8055 必须排除，避免测试集被训练数据污染；
    # HCE4644 同型号变体（MB / CH1）排除，泛化集面向跨型号外推
    GENERALIZATION_EVAL_DATASET_EXCLUDE = [
        "instruments_config.yaml",
        "HCE8055.yaml",  # 训练源：禁止混入泛化/MRI 测试集
        "HCE4644_MB.yaml",
        "HCE4644_MB_单通道.yaml",
        "HCE00804.yaml",
        "HCECLK946.yaml",
        "HCECLK950.yaml",
    ]
    # AUTO_DISCOVER=False 时可手写；否则由 __init__ 从 configs/ 填充
    GENERALIZATION_EVAL_DATASETS = []

    def __init__(self):
        # 确保目录存在
        os.makedirs(self.SAVE_DIR, exist_ok=True)
        os.makedirs(self.LOG_DIR, exist_ok=True)
        os.makedirs(self.CONFIG_DIR, exist_ok=True)
        try:
            from utils.checkpoint_paths import ensure_policy_checkpoint_dir

            ensure_policy_checkpoint_dir(self)
        except Exception:
            pass

        # 自动探测测试项数量（按当前数据源或多数据源），并兼容旧代码中的 MAX_TEST_ITEMS 引用
        auto_num_tests = self._detect_max_test_items()
        if auto_num_tests is None or auto_num_tests <= 0:
            auto_num_tests = getattr(self, 'MAX_SEQUENCE_LENGTH', 300)
        self.AUTO_DETECTED_MAX_TEST_ITEMS = int(auto_num_tests)
        # Transformer 固定词表下限：训练/构建模型用 MAX_TEST_ITEMS（Pointer 推理时仍可按芯片覆盖）
        vocab_floor = int(getattr(self, "TRANSFORMER_VOCAB_SIZE", 0) or 0)
        self.MAX_TEST_ITEMS = max(int(auto_num_tests), vocab_floor) if vocab_floor > 0 else int(auto_num_tests)
        if vocab_floor > 0 and int(auto_num_tests) < vocab_floor:
            print(
                f"[Config] TRANSFORMER_VOCAB_SIZE={vocab_floor} > 自动探测 {auto_num_tests}，"
                f"MAX_TEST_ITEMS={self.MAX_TEST_ITEMS}（超出部分训练/推理时掩码）"
            )

        from utils.train_constraint_mode import apply_train_constraint_mode

        apply_train_constraint_mode(self)

        if bool(getattr(self, "GENERALIZATION_EVAL_AUTO_DISCOVER_DATASETS", False)):
            from utils.generalization_eval_config import discover_generalization_eval_datasets

            exclude = set(getattr(self, "GENERALIZATION_EVAL_DATASET_EXCLUDE", []) or [])
            exclude.add("instruments_config.yaml")
            # 训练源不得进入泛化测试集（文件名与 YAML stem 均排除）
            train_src = str(getattr(self, "GENERALIZATION_EVAL_TRAIN_SOURCE", "HCE8055") or "").strip()
            if train_src:
                exclude.add(f"{train_src}.yaml")
                exclude.add(train_src)
            self.GENERALIZATION_EVAL_DATASETS = discover_generalization_eval_datasets(
                getattr(self, "CONFIG_DIR", "./configs"),
                exclude_filenames=exclude,
            )

    def _detect_max_test_items(self) -> int:
        """按数据源自动识别测试项数量（多数据源时取最大值）。"""
        candidate_paths = []

        test_config_path = getattr(self, 'TEST_CONFIG_PATH', None)
        if isinstance(test_config_path, str) and test_config_path.strip():
            candidate_paths.append(test_config_path)

        training_sources = getattr(self, 'TRAINING_SOURCES', None)
        if isinstance(training_sources, list):
            for src in training_sources:
                if isinstance(src, dict):
                    p = src.get('test_config_path')
                    if isinstance(p, str) and p.strip():
                        candidate_paths.append(p)

        max_count = 0
        seen = set()
        for path in candidate_paths:
            norm_path = os.path.normpath(path)
            if norm_path in seen:
                continue
            seen.add(norm_path)
            if not os.path.exists(norm_path):
                continue
            try:
                with open(norm_path, 'r', encoding='utf-8') as f:
                    cfg = yaml.safe_load(f) or {}
                count = len(cfg.get('test_items', []))
                if count > max_count:
                    max_count = count
            except Exception:
                continue

        return max_count



    @classmethod
    def _install_gspo_legacy_grpo_aliases(cls) -> None:
        """Deprecated GRPO_* names alias to GSPO_* for old checkpoints/scripts."""
        for key, val in list(vars(cls).items()):
            if not key.startswith("GSPO_"):
                continue
            legacy = "GRPO_" + key[5:]
            if not hasattr(cls, legacy):
                setattr(cls, legacy, val)


Config._install_gspo_legacy_grpo_aliases()

config = Config()
