"""
Light GSPO 训练器：
- log π：generate_sequence 直出联合 log_prob，不做 PPO 回放对齐
- 优势：RelativeRewardCalculator（组内 mean-center）
- 策略损失：-mean(L_i · A_i)（不对 T_i 归一化）
- 可选熵正则：由 LIGHT_GSPO_ENTROPY_COEFF 控制（默认关闭）
- KL：按序列长度归一化后与参考策略的差值平方（多源增量时启用）
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

LIGHT_GSPO_FAMILY = frozenset({"light_gspo"})

_LIGHT_GSPO_ALGO_ALIASES = {
    "light_grpo": "light_gspo",
    "light-gspo": "light_gspo",
}


def normalize_light_gspo_algorithm(name: str) -> str:
    """规范化算法名；本包仅保留 light_gspo。"""
    raw = str(name or "").strip().lower().replace("-", "_")
    return _LIGHT_GSPO_ALGO_ALIASES.get(raw, raw)


def is_light_gspo_family(algorithm: str) -> bool:
    return normalize_light_gspo_algorithm(algorithm) in LIGHT_GSPO_FAMILY


def apply_light_gspo_entropy_for_algorithm(config, algorithm: Optional[str] = None) -> float:
    """写入熵系数 LIGHT_GSPO_ENTROPY_COEFF（默认 0），并同步到兼容键。"""
    _ = algorithm  # 本包仅 light_gspo，忽略算法名分支
    beta = float(getattr(config, "LIGHT_GSPO_ENTROPY_COEFF", 0.0))
    config.RL_ALGORITHM = "light_gspo"
    config.LIGHT_GSPO_ENTROPY_COEFF = beta
    config.GSPO_ENTROPY_COEFF = beta
    config.GRPO_ENTROPY_COEFF = beta
    return beta


_LIGHT_GSPO_GRPO_ALIASES = (
    'GROUP_SIZE', 'ENABLE_KL', 'KL_COEFF', 'KL_MIN_COEFF', 'KL_MAX_COEFF',
    'KL_TARGET', 'KL_WARMUP_STEPS', 'KL_EXP_SCALE', 'ENTROPY_COEFF',
    'MAX_GRAD_NORM', 'USE_LR_SCHEDULER', 'LR', 'LR_SCHEDULER_TYPE',
    'LR_MIN_RATIO', 'LR_STEP_SIZE', 'LR_GAMMA', 'REF_EVAL_FREQUENCY',
    'DEBUG_IMPORTANCE_RATIO', 'DIAGNOSTIC_ALERTS_ENABLED',
    'REPLAY_CONSISTENCY_CHECK_ENABLED', 'DISABLE_KL_WHEN_SCRATCH',
    'REF_FREEZE_CROSS_TASK', 'RATIO_CLIP_EPS', 'RATIO_CLIP_ENABLED',
    'STABILITY_CTRL_ENABLED', 'PPO_EPOCHS',
)


def _sync_light_gspo_config(config) -> None:
    """将 LIGHT_GSPO/GSPO 配置同步到 GRPO_* 键，供训练器内部读取。"""
    config.RL_ALGORITHM = "light_gspo"
    apply_light_gspo_entropy_for_algorithm(config, "light_gspo")
    for name in _LIGHT_GSPO_GRPO_ALIASES:
        val = None
        for prefix in ('LIGHT_GSPO', 'GSPO', 'GRPO'):
            key = f'{prefix}_{name}'
            if hasattr(config, key):
                val = getattr(config, key)
                break
        if val is not None:
            setattr(config, f'GRPO_{name}', val)

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from tqdm import tqdm
import os
from collections import deque

from RL.light_group_sampler import LightGroupSequenceSampler
from RL.rl_curriculum import RLCurriculumController
from RL.relative_reward import RelativeRewardCalculator
from RL.reference_network import ReferenceNetwork
from RL.universal_reward import UniversalRewardFunction
from RL.constraint_penalty import compute_training_progress
from RL.composite_rollout_reward import (
    composite_reward_from_sequence_eval,
    constraint_rollout_metrics_dict,
    summarize_constraint_rollout_from_infos,
    update_lagrangian_after_rollout,
)
from RL.constraint_augmented_reward import LagrangianMultiplierController
from RL.composite_time_reward import (
    estimate_random_baseline_average_time,
)
from utils.constraint_reward_mode import (
    describe_constraint_reward_mode,
    get_constraint_reward_mode,
    use_composite_time_reward_for_training,
)
from utils.train_constraint_mode import (
    resolve_rollout_apply_data_constraint_mask,
    sync_rollout_hard_mask_override,
)
from environment.sequence_evaluator import SequenceEvaluator
from models.policy_network import AutoregressivePolicyNetwork
from torch_geometric.data import Batch
from utils.transformer_fixed import (
    TRANSFORMER_GSPO_SIMPLE_NEGATIVE_TIME_REWARD,
    TRANSFORMER_REQUIRE_VALID_PERMUTATION_FOR_REWARD,
)


class LightGSPOTrainer:
    """
    Light GSPO训练器 - 与现有UniversalRewardFunction完全兼容
    """
    
    def __init__(self, policy_net, env, config,
                 universal_reward_fn: UniversalRewardFunction, logger=None,
                 pretrained_model_path=None, sequence_recorder=None):
        """
        初始化Light GSPO训练器
        
        Args:
            policy_net: 策略网络（从随机初始化开始）
            env: 环境实例
            config: 配置对象
            universal_reward_fn: 通用奖励函数
            logger: TensorBoard日志记录器
            pretrained_model_path: 预训练模型路径（用于初始化参考网络）
        """
        self.policy_net = policy_net
        self.env = env
        self.config = config
        _sync_light_gspo_config(config)
        self.device = config.DEVICE
        self.logger = logger
        self.sequence_recorder = sequence_recorder
        
        # ✅ 使用传入的UniversalRewardFunction（与REINFORCE完全相同）
        self.reward_fn = universal_reward_fn
        
        # 🆕 将奖励函数引用传递给环境（用于重排时切换基准）
        if hasattr(env, 'reward_fn'):
            env.reward_fn = universal_reward_fn
        
        # 🔧 修复：参考模型从预训练模型初始化（如果提供），否则从当前策略网络复制
        self.reference_net = ReferenceNetwork(policy_net, config, pretrained_model_path)
        
        # GRPO核心组件
        # 🆕 优化：传入reference_net，支持同步计算
        self.group_sampler = LightGroupSequenceSampler(policy_net, config, reference_net=self.reference_net)
        # 与采样器保持一致的动态图开关，避免属性缺失导致new_log_prob重算回退
        self.use_dynamic_graph = bool(getattr(config, 'USE_DYNAMIC_GRAPH', True))
        self.reward_calculator = RelativeRewardCalculator(config)
        self.curriculum = RLCurriculumController(config, log_tag="LightGSPO")
        self.lagrangian_controller: Optional[LagrangianMultiplierController] = None
        if get_constraint_reward_mode(config) == "lagrangian":
            self.lagrangian_controller = LagrangianMultiplierController(config)
        
        # 序列评估器
        self.sequence_evaluator = SequenceEvaluator(env)
        
        # 🆕 性能跟踪（只使用测试时间作为基准）
        self.policy_performance_history = []  # 策略网络性能历史（平均执行时间）
        self.performance_eval_frequency = getattr(config, 'GRPO_REF_EVAL_FREQUENCY', 10)  # 每N步评估一次性能
        
        # 训练参数：优先 Light-GSPO 专用组大小，再回退 GSPO / GRPO
        self.group_size = int(
            getattr(
                config,
                "LIGHT_GSPO_GROUP_SIZE",
                getattr(config, "GSPO_GROUP_SIZE", getattr(config, "GRPO_GROUP_SIZE", 4)),
            )
        )
        
        # KL总开关：读 unified 写入的 GSPO_ENABLE_KL（单源关闭；多源由训练脚本开启）
        from utils.rl_kl_config import read_light_gspo_kl_enabled

        self.enable_kl = read_light_gspo_kl_enabled(config)
        self.kl_warmup_steps = int(max(0, getattr(config, 'GRPO_KL_WARMUP_STEPS', 5)))
        self.kl_warmup_steps = int(max(0, getattr(config, 'GRPO_KL_WARMUP_STEPS', 5)))

        # 🔧 修复：直接从config对象读取KL系数（支持实例属性和类属性）
        # 先尝试直接访问（实例属性）
        if hasattr(config, 'GRPO_KL_COEFF'):
            self.base_kl_coeff = config.GRPO_KL_COEFF  # 🆕 基准KL系数
            self.kl_coeff = config.GRPO_KL_COEFF  # 当前KL系数
        # 再尝试从类属性读取
        elif hasattr(type(config), 'GRPO_KL_COEFF'):
            self.base_kl_coeff = type(config).GRPO_KL_COEFF
            self.kl_coeff = type(config).GRPO_KL_COEFF
        # 最后使用getattr（会查找实例和类属性）
        else:
            self.base_kl_coeff = getattr(config, 'GRPO_KL_COEFF', 0.1)
            self.kl_coeff = self.base_kl_coeff
            print(f"⚠️ 警告：无法从config读取GRPO_KL_COEFF，使用默认值 {self.kl_coeff}")
            print(f"   config类型: {type(config)}")
            print(f"   config是否有GRPO_KL_COEFF: {hasattr(config, 'GRPO_KL_COEFF')}")
            print(f"   config类是否有GRPO_KL_COEFF: {hasattr(type(config), 'GRPO_KL_COEFF')}")
        
        # 🆕 KL系数动态调整参数（基于性能差异，使用指数函数）
        self.kl_adjustment_factor = getattr(config, 'GRPO_KL_ADJUSTMENT_FACTOR', 0.5)  # 已废弃，保留用于兼容性
        self.kl_exp_scale = getattr(config, 'GRPO_KL_EXP_SCALE', 10.0)  # 🆕 指数函数缩放因子
        self.kl_min_coeff = getattr(config, 'GRPO_KL_MIN_COEFF', 0.001)
        self.kl_max_coeff = getattr(config, 'GRPO_KL_MAX_COEFF', 0.1)
        if not self.enable_kl:
            self.kl_coeff = 0.0
            self.kl_min_coeff = 0.0
            self.kl_max_coeff = 0.0
        
        # 同样修复KL目标值
        if hasattr(config, 'GRPO_KL_TARGET'):
            self.kl_target = config.GRPO_KL_TARGET
        elif hasattr(type(config), 'GRPO_KL_TARGET'):
            self.kl_target = type(config).GRPO_KL_TARGET
        else:
            self.kl_target = getattr(config, 'GRPO_KL_TARGET', 0.01)
        self.entropy_coeff = getattr(config, 'GRPO_ENTROPY_COEFF', 0.01)
        self.max_grad_norm = getattr(config, 'GRPO_MAX_GRAD_NORM', 0.5)
        self.use_ratio_clip = bool(getattr(config, 'GRPO_USE_RATIO_CLIP', True))
        self.ratio_clip_eps = float(getattr(config, 'GRPO_RATIO_CLIP_EPS', 0.2))
        self.ppo_epochs = int(max(1, getattr(config, 'GRPO_PPO_EPOCHS', 1)))
        self.ppo_minibatch_size = int(max(1, getattr(config, 'GRPO_PPO_MINIBATCH_SIZE', 4)))
        self.log_dir = getattr(logger, "log_dir", None) if logger is not None else None
        self.ratio_clip_master_enabled = False
        self.use_ratio_clip = False
        self.param_controller = None
        _gsc_on = bool(
            getattr(
                config,
                "LIGHT_GSPO_GSC_ENABLED",
                getattr(config, "GSC_ENABLED", False),
            )
        )
        if _gsc_on:
            from RL.gsc_controller import GscController

            self.param_controller = GscController(config)
            self.group_size = int(self.param_controller.group_size)
            c = self.param_controller.cfg
            st_goal = (
                f"S_goal={c.s_goal}"
                if c.s_goal is not None
                else "S_goal=未配置"
            )
            print(
                "✅ Light GSPO GSC 已启用: "
                f"G={self.group_size} (两阶段仅调控 G) "
                f"E={self.ppo_epochs} mb={self.ppo_minibatch_size} 固定 | "
                f"W={c.window_size} | two_phase, {st_goal}"
            )
            self.param_controller.apply_to_trainer(self)
        else:
            print(
                "ℹ️ Light GSPO GSC 未启用 "
                "(config.LIGHT_GSPO_GSC_ENABLED / GSC_ENABLED=False)"
            )
        # 诊断提醒配置：用于快速判别 ratio 失真根因
        self.diag_alerts_enabled = bool(getattr(config, 'GRPO_DIAGNOSTIC_ALERTS_ENABLED', True))
        self.diag_alert_every_n_steps = int(max(1, getattr(config, 'GRPO_DIAGNOSTIC_ALERT_EVERY_N_STEPS', 10)))
        self.diag_alert_warmup_steps = int(max(0, getattr(config, 'GRPO_DIAGNOSTIC_ALERT_WARMUP_STEPS', 5)))
        self.alert_ratio_mean_min = float(getattr(config, 'GRPO_ALERT_RATIO_MEAN_MIN', 0.2))
        self.alert_ratio_mean_max = float(getattr(config, 'GRPO_ALERT_RATIO_MEAN_MAX', 1.8))
        self.alert_clip_fraction_high = float(getattr(config, 'GRPO_ALERT_CLIP_FRACTION_HIGH', 0.6))
        self.alert_token_ratio_near_zero = float(getattr(config, 'GRPO_ALERT_TOKEN_RATIO_NEAR_ZERO', 1e-3))
        self.replay_check_enabled = bool(getattr(config, 'GRPO_REPLAY_CONSISTENCY_CHECK_ENABLED', True))
        self.replay_check_atol = float(getattr(config, 'GRPO_REPLAY_CONSISTENCY_ATOL', 1e-3))
        self.replay_check_rtol = float(getattr(config, 'GRPO_REPLAY_CONSISTENCY_RTOL', 1e-2))
        self.replay_alert_mean_abs_threshold = float(
            getattr(config, 'GRPO_REPLAY_ALERT_MEAN_ABS_THRESHOLD', 0.5)
        )
        self.replay_alert_max_abs_threshold = float(
            getattr(config, 'GRPO_REPLAY_ALERT_MAX_ABS_THRESHOLD', 2.0)
        )
        
        # 训练统计（与REINFORCE格式兼容）
        self.training_history = {
            'rewards': [],
            'advantages': [],
            'kl_divergences': [],
            'entropies': [],
            'best_times': [],  # 每个ep的最佳时间
            'avg_times': [],  # 🆕 每个ep的平均时间
            'current_best_time': float('inf'),
            'episode_rewards': [],
            'episode_times': [],  # 记录平均时间（与best_times区分）
            'reward_components': []
        }
        
        self.total_steps = 0
        
        # 🆕 多数据源采样器（如果启用多数据源混合训练）
        self.multi_source_sampler = None
        self._current_source_name = None  # 当前数据源名称（用于日志）
        # 多数据源下按“数据源”隔离性能历史与参考基准，避免跨源混合比较导致误更新
        self._source_performance_history = {}  # {source_key: [median_time, ...]}
        self._ref_source_baselines = {}  # {source_key: baseline_time}
        self._random_baseline_by_source = {}  # {source_key: average_time from random rollout}
        self._multi_source_auto_incremental = bool(
            getattr(config, "MULTI_SOURCE_AUTO_INCREMENTAL", False)
            and getattr(config, "MULTI_SOURCE_TRAINING", False)
            and not pretrained_model_path
            and str(getattr(config, "MULTI_SOURCE_STRATEGY", "")).lower() == "sequential"
        )
        self._incremental_last_source: Optional[str] = None
        if (
            getattr(config, "MULTI_SOURCE_AUTO_INCREMENTAL", False)
            and getattr(config, "MULTI_SOURCE_TRAINING", False)
            and not pretrained_model_path
            and str(getattr(config, "MULTI_SOURCE_STRATEGY", "")).lower() != "sequential"
        ):
            print(
                "   ⚠️ MULTI_SOURCE_AUTO_INCREMENTAL 仅支持 sequential 策略，"
                "已忽略（请设 MULTI_SOURCE_STRATEGY='sequential'）"
            )
        if getattr(config, 'MULTI_SOURCE_TRAINING', False):
            from RL.multi_source_sampler import MultiSourceSampler
            self.multi_source_sampler = MultiSourceSampler(config)
        if self._multi_source_auto_incremental:
            self.enable_kl = False
            self.kl_coeff = 0.0
            print(
                "   🔗 多源顺序增量：首数据源 KL 关闭；"
                "切换至下一源时自动冻结上一源策略为参考并启用 KL"
            )
        
        # 🆕 初始化时评估参考网络性能（顺序增量模式在切源时再评估）
        if (
            hasattr(self.reference_net, 'evaluate_initial_performance')
            and not self._multi_source_auto_incremental
        ):
            num_samples = getattr(config, 'GRPO_REF_INIT_EVAL_SAMPLES', 20)
            self.reference_net.evaluate_initial_performance(self.env, num_samples=num_samples)
        
        print(f"✅ LightGSPOTrainer初始化完成")
        print(f"   - 使用现有UniversalRewardFunction")
        print(f"   - 组大小: {self.group_size}")
        print(f"   - KL开关: {'启用' if self.enable_kl else '关闭'}")
        print(f"   - KL预热步数: {self.kl_warmup_steps}")
        print(f"   - KL warmup步数: {self.kl_warmup_steps}")
        print(f"   - 基准KL系数: {self.base_kl_coeff} (config.GRPO_KL_COEFF = {getattr(config, 'GRPO_KL_COEFF', 'N/A')})")
        print(f"   - 当前KL系数: {self.kl_coeff}")
        print(f"   - KL系数范围: [{self.kl_min_coeff}, {self.kl_max_coeff}]")
        _kl_dyn = bool(getattr(config, 'KL_DYNAMIC_ADJUST_ENABLED', False))
        print(
            f"   - KL调控模式: {'动态(策略vs参考耗时指数调整)' if _kl_dyn else '固定(全程使用基准系数)'}"
        )
        if _kl_dyn:
            print(f"   - KL指数缩放因子: {self.kl_exp_scale} (控制调整敏感度)")
        print(f"   - KL目标值: {self.kl_target} (config.GRPO_KL_TARGET = {getattr(config, 'GRPO_KL_TARGET', 'N/A')})")
        print(f"   - 奖励函数阶段: {self.reward_fn.phase}")
        print(f"   - 性能评估频率: 每{self.performance_eval_frequency}步")
        print(f"   - 优势: 组内序列级相对优势（GRPO 组采样，不使用逐步价值网络/MC）")
        if use_composite_time_reward_for_training(config):
            print(
                "   - 约束奖励: "
                f"{describe_constraint_reward_mode(config)}; "
                f"随机基线样本数={getattr(config, 'GRPO_RANDOM_BASELINE_SAMPLES', 20)}"
            )
        else:
            print("   - 约束奖励: 关闭（rollout 仅用 -total_time）")
        if self.curriculum.enabled:
            from utils.train_constraint_mode import get_train_constraint_mode

            if get_train_constraint_mode(config) == "hard":
                print(
                    "   - 课程学习: 先无硬掩码优化测试时间 → "
                    f"{self.curriculum.plateau_criterion_text()} 且优于基线 "
                    f"{self.curriculum.baseline_gap_ratio:.1%} 连续 "
                    f"{self.curriculum.stable_steps_required} 步后施加硬掩码"
                )
            else:
                print(
                    "   - 课程学习: 先仅优化测试时间 → "
                    f"{self.curriculum.plateau_criterion_text()} 且优于基线 "
                    f"{self.curriculum.baseline_gap_ratio:.1%} 连续 "
                    f"{self.curriculum.stable_steps_required} 步后引入约束奖励"
                )
        else:
            if use_composite_time_reward_for_training(config):
                print("   - 课程学习: 关闭（全程时间+约束奖励）")
            else:
                from utils.train_constraint_mode import get_train_constraint_mode

                if get_train_constraint_mode(config) == "hard":
                    print("   - 课程学习: 关闭（全程施加硬掩码）")
                else:
                    print("   - 课程学习: 关闭（全程仅测试时间）")

    def _get_current_source_key(self) -> str:
        """获取当前训练步骤对应的数据源键（多源按source_name，单源按路径）。"""
        if self._current_source_name:
            return str(self._current_source_name)
        cfg_path = getattr(self, '_current_test_config_path', None) or getattr(self.config, 'TEST_CONFIG_PATH', None)
        return str(cfg_path) if cfg_path else 'single_source'

    def _ensure_reference_baseline_for_source(self, source_key: str) -> None:
        """
        多数据源场景：为每个数据源建立独立参考基准（首次触达时评估一次）。
        这样 should_update_reference 的比较不会跨源串味。
        """
        if source_key in self._ref_source_baselines:
            return
        if not hasattr(self.reference_net, 'evaluate_initial_performance'):
            return
        try:
            num_samples = int(getattr(self.config, 'GRPO_REF_INIT_EVAL_SAMPLES', 20))
            baseline = self.reference_net.evaluate_initial_performance(self.env, num_samples=num_samples)
            if baseline is not None and np.isfinite(baseline) and baseline > 0:
                self._ref_source_baselines[source_key] = float(baseline)
                print(f"📌 [GRPO] 已建立数据源参考基准: source={source_key}, baseline={baseline:.4f}s")
        except Exception as e:
            print(f"⚠️ [GRPO] 建立数据源参考基准失败: source={source_key}, err={e}")

    def _ensure_random_baseline_average_time(self) -> float:
        """随机采样序列耗时的均值，作为约束惩罚项中的 average_time。"""
        source_key = self._get_current_source_key()
        if source_key in self._random_baseline_by_source:
            return float(self._random_baseline_by_source[source_key])

        cfg_path = getattr(self, '_current_test_config_path', None) or getattr(
            self.config, 'TEST_CONFIG_PATH', ''
        )
        n_samples = int(getattr(self.config, 'GRPO_RANDOM_BASELINE_SAMPLES', 20))
        seed = int(getattr(self.config, 'GRPO_RANDOM_BASELINE_SEED', 42))

        avg_t = estimate_random_baseline_average_time(
            self.env,
            self.sequence_evaluator,
            str(cfg_path),
            num_samples=n_samples,
            seed=seed,
        )
        if avg_t is None or not np.isfinite(avg_t) or avg_t <= 0:
            ref_perf = getattr(self.reference_net, 'initial_performance', None)
            if ref_perf is not None and np.isfinite(ref_perf) and ref_perf > 0:
                avg_t = float(ref_perf)
                print(
                    f"⚠️ [GRPO] 随机基线估计失败，回退参考网络初始性能: {avg_t:.4f}s (source={source_key})"
                )
            else:
                avg_t = float(getattr(self.config, 'GRPO_INVALID_TIME_FALLBACK', 120.0))
                print(
                    f"⚠️ [GRPO] 随机基线估计失败，回退 GRPO_INVALID_TIME_FALLBACK: {avg_t:.4f}s "
                    f"(source={source_key})"
                )

        self._random_baseline_by_source[source_key] = float(avg_t)
        print(
            f"📌 [GRPO] 随机采样基线 average_time={avg_t:.4f}s "
            f"(source={source_key}, samples={n_samples})"
        )
        return float(avg_t)

    def _maybe_handle_multi_source_incremental_transition(
        self,
        *,
        new_source_name: str,
        test_config_path: str,
    ) -> None:
        """多源顺序增量：离开上一源时，将当前策略快照为冻结参考并启用 KL。"""
        if not self._multi_source_auto_incremental:
            return
        from utils.rl_kl_config import light_gspo_kl_allowed

        if not light_gspo_kl_allowed(self.config):
            return

        if self._incremental_last_source is None:
            self._incremental_last_source = new_source_name
            return
        if new_source_name == self._incremental_last_source:
            return

        prev_source = self._incremental_last_source
        self.reference_net.snapshot_from_policy(
            self.policy_net,
            freeze_cross_task=True,
        )
        from utils.rl_kl_config import sync_gspo_kl_flags

        sync_gspo_kl_flags(self.config, True)
        self.enable_kl = True
        self.base_kl_coeff = float(getattr(self.config, "GSPO_KL_COEFF", self.base_kl_coeff))
        self.kl_coeff = self.base_kl_coeff
        self.kl_min_coeff = float(
            getattr(self.config, "GSPO_KL_MIN_COEFF", getattr(self.config, "LIGHT_GSPO_KL_MIN_COEFF", 0.001))
        )
        self.kl_max_coeff = float(
            getattr(self.config, "GSPO_KL_MAX_COEFF", getattr(self.config, "LIGHT_GSPO_KL_MAX_COEFF", 0.1))
        )
        num_samples = int(getattr(self.config, "GRPO_REF_INIT_EVAL_SAMPLES", 20))
        try:
            self.reference_net.evaluate_initial_performance(self.env, num_samples=num_samples)
        except Exception as exc:
            print(f"⚠️ [LightGSPO] 新源参考性能评估失败: {exc}")

        print(
            f"\n🔗 [LightGSPO] 多源增量切换: {prev_source} → {new_source_name}\n"
            f"   参考网络已冻结为上一源结束时的策略 (KL coeff={self.kl_coeff:.4f})"
        )
        self._incremental_last_source = new_source_name

    def _composite_grpo_reward_from_sequence_eval(
        self,
        current_time: float,
        valid_seq: List[int],
        is_complete_permutation: bool,
        constraint_rules_total: int,
        invalid_time_fallback: float,
        penalty_info: Optional[Dict] = None,
        constraint_scale: float = 1.0,
    ) -> Tuple[float, Dict[str, Any]]:
        average_time = self._ensure_random_baseline_average_time()
        lam = (
            self.lagrangian_controller.current_lambda
            if self.lagrangian_controller is not None
            else None
        )
        return composite_reward_from_sequence_eval(
            current_time,
            valid_seq,
            is_complete_permutation,
            constraint_rules_total,
            invalid_time_fallback,
            average_time,
            penalty_info=penalty_info,
            constraint_scale=constraint_scale,
            config=self.config,
            lagrangian_lambda=lam,
        )

    def _grpo_ref_hard_mask_sampling(self) -> bool:
        """Pointer + GRPO_REF_HARD_MASK_SAMPLING：回放与 KL 中策略用软约束、参考用硬掩码。"""
        if not bool(getattr(self.config, 'GRPO_REF_HARD_MASK_SAMPLING', False)):
            return False
        if str(getattr(self.config, 'DECODER_TYPE', '')).lower() != 'pointer':
            return False
        return True

    def _policy_soft_constraint_logprob_kwargs(self) -> dict:
        if self._grpo_ref_hard_mask_sampling():
            return {'apply_data_constraint_mask': False}
        mask = resolve_rollout_apply_data_constraint_mask(self.config, self.curriculum)
        return {'apply_data_constraint_mask': bool(mask)}

    def _ref_hard_constraint_logprob_kwargs(self) -> dict:
        return {'apply_data_constraint_mask': True} if self._grpo_ref_hard_mask_sampling() else {}

    def _compute_group_mean_entropies(
        self,
        sequences: List,
        rollout_cache: Optional[List],
        normalize_seq_fn,
        replay_wrapper=None,
    ) -> Optional[torch.Tensor]:
        """
        组内每条序列的平均 token 熵：
            H̄_i = (1/T_i) Σ_t H(π_θ(·|s_{i,t}))
        对固定 rollout 做一次带梯度回放（仅用于熵项；策略项仍用采样直出 log π）。
        """
        if abs(float(self.entropy_coeff)) <= 1e-12:
            return None
        use_dynamic = bool(getattr(self, "use_dynamic_graph", True))
        mean_ents: List[torch.Tensor] = []
        for idx, seq_obj in enumerate(sequences):
            seq_list = normalize_seq_fn(seq_obj)
            if not seq_list:
                continue
            temp_f = 1.0
            if rollout_cache is not None and idx < len(rollout_cache):
                rec = rollout_cache[idx]
                if isinstance(rec, dict) and "temperature" in rec:
                    t = rec["temperature"]
                    temp_f = float(t.item()) if isinstance(t, torch.Tensor) else float(t)
            try:
                fresh = self.env.reset(
                    test_config_path=self._current_test_config_path,
                    skip_shuffle_check=True,
                )
                if fresh is None:
                    continue
                state_batch = Batch.from_data_list([fresh]).to(self.device)
                seq_tensor = torch.tensor([seq_list], dtype=torch.long, device=self.device)
                kw = self._policy_soft_constraint_logprob_kwargs()

                def _forward():
                    out = self.policy_net.compute_sequence_log_prob(
                        state_batch,
                        seq_tensor,
                        normalize=False,
                        env=self.env if use_dynamic else None,
                        update_state_dynamically=use_dynamic,
                        temperature=temp_f,
                        return_step_entropies=True,
                        **kw,
                    )
                    if not isinstance(out, tuple) or out[1] is None:
                        return None
                    return out[1].reshape(-1)

                with torch.enable_grad():
                    step_ent = replay_wrapper(_forward) if replay_wrapper is not None else _forward()
                if step_ent is None or (isinstance(step_ent, torch.Tensor) and step_ent.numel() == 0):
                    continue
                mean_ents.append(step_ent.mean())
            except Exception as e:
                if self.total_steps % 10 == 0:
                    print(f"⚠️  [LightGSPO] 序列[{idx}] 熵回放失败: {e}")
                continue
        if not mean_ents:
            return None
        return torch.stack(mean_ents)

    def _importance_ratio_debug_stats(
        self, seq_log_policy: torch.Tensor, seq_log_ref: torch.Tensor
    ) -> Dict[str, float]:
        """同组 rollout 序列上 exp(log π - log π_ref) 的统计量（联合 log 概率差），用于重要性采样调试。"""
        with torch.no_grad():
            sp = seq_log_policy.detach().float().reshape(-1)
            sr = seq_log_ref.detach().float().reshape(-1)
            n = min(int(sp.numel()), int(sr.numel()))
            if n <= 0:
                z = 0.0
                return {
                    'importance_ratio_mean': z,
                    'importance_ratio_std': z,
                    'importance_ratio_min': z,
                    'importance_ratio_max': z,
                    'importance_log_prob_delta_mean': z,
                }
            dr = sp[:n] - sr[:n]
            rat = torch.exp(torch.clamp(dr, min=-10.0, max=10.0))
            std_val = float(rat.std(unbiased=False).item()) if n > 1 else 0.0
        return {
            'importance_ratio_mean': float(rat.mean().item()),
            'importance_ratio_std': std_val,
            'importance_ratio_min': float(rat.min().item()),
            'importance_ratio_max': float(rat.max().item()),
            'importance_log_prob_delta_mean': float(dr.mean().item()),
        }

    def _log_transformer_train_batch_compliance(self, sequences: List) -> None:
        """并行组采样不走 generate_sequence，在此打印各序列是否为结构上完整排列。"""
        if str(getattr(self.config, 'DECODER_TYPE', '')).lower() != 'transformer':
            return
        if not bool(getattr(self.config, 'TRANSFORMER_SEQUENCE_LOG_TRAIN_BATCH', True)):
            return
        n_items = len(self.env.test_items) if hasattr(self.env, 'test_items') else 0
        parts = []
        for i, seq in enumerate(sequences):
            ok = LightGroupSequenceSampler._is_complete_permutation_list(seq, n_items)
            valid = [
                int(x)
                for x in seq
                if isinstance(x, (int, float)) and n_items > 0 and 0 <= int(x) < n_items
            ]
            head = list(seq[: min(12, len(seq))]) if isinstance(seq, (list, tuple)) else []
            tag = 'perm' if ok else 'BAD'
            parts.append(f"{i}:{tag}(L={len(seq)},uniq={len(set(valid))},n={n_items},h={head})")
        tqdm.write(
            f"[GRPO][TransformerPerm] train_step={self.total_steps} " + " | ".join(parts)
        )
    
    def train_step(self, batch_size: int, optimizer) -> Dict:
        """
        单步GRPO训练，使用现有奖励函数计算原始奖励
        🔧 修复：KL散度加到奖励中，而不是损失函数中（避免有偏估计）
        🔧 修复：每次训练步骤开始时完整重置环境，确保图数据干净
        """
        self.policy_net.train()
        
        # 🆕 多数据源切换：在每个训练步骤开始时选择数据源
        self._original_test_config_path = self.config.TEST_CONFIG_PATH  # 保存原始值
        self._current_test_config_path = self.config.TEST_CONFIG_PATH
        if self.multi_source_sampler is not None:
            source = self.multi_source_sampler.next()
            if source is not None:
                self._current_test_config_path = source['test_config_path']
                self._current_source_name = source['name']
                self._maybe_handle_multi_source_incremental_transition(
                    new_source_name=str(source['name']),
                    test_config_path=str(source['test_config_path']),
                )
                # 临时更新 config.TEST_CONFIG_PATH，使 light_group_sampler 等子组件也读到正确的路径
                self.config.TEST_CONFIG_PATH = self._current_test_config_path
                # 每10步打印一次当前数据源
                if self.total_steps % 10 == 0 and getattr(
                    self.config, "GRPO_VERBOSE_STEP_DIAGNOSTIC", True
                ):
                    tag = "LightGSPO" if self._multi_source_auto_incremental else "GRPO"
                    print(
                        f"🔄 [{tag}] 步骤 {self.total_steps}: 使用数据源 {source['name']} "
                        f"({self._current_test_config_path})"
                    )
        
        try:
            return self._train_step_impl(batch_size, optimizer)
        finally:
            # 🔧 恢复原始 TEST_CONFIG_PATH（防止多数据源训练对全局配置的永久污染）
            if self.multi_source_sampler is not None:
                self.config.TEST_CONFIG_PATH = self._original_test_config_path
    
    def _train_step_impl(self, batch_size: int, optimizer) -> Dict:
        """train_step 的实际实现（抽取出来以便在 try/finally 中使用）"""
        _grpo_diag = bool(getattr(self.config, "GRPO_VERBOSE_STEP_DIAGNOSTIC", True)) and (
            self.total_steps % 10 == 0
        )
        kl_active = self.enable_kl and (self.total_steps >= self.kl_warmup_steps)
        def _normalize_sequence_to_list(seq_obj):
            if isinstance(seq_obj, torch.Tensor):
                vals = seq_obj.detach().cpu().view(-1).tolist()
            elif isinstance(seq_obj, np.ndarray):
                vals = seq_obj.reshape(-1).tolist()
            elif isinstance(seq_obj, (list, tuple)):
                vals = list(seq_obj)
            else:
                vals = [seq_obj]
            out = []
            for x in vals:
                try:
                    out.append(int(x))
                except Exception:
                    continue
            return out

        def _run_deterministic_rollout(callable_fn):
            """
            在log_prob相关回放中临时关闭环境随机噪声，确保同序列可重放一致。
            注意：仅用于采样/重放概率计算，不用于奖励评估逻辑。
            """
            old_exec_noise = bool(getattr(self.config, 'EXECUTION_TIME_NOISE_ENABLED', False))
            old_param_noise = bool(getattr(self.config, 'PARAM_CHANGE_TIME_NOISE_ENABLED', False))
            self.config.EXECUTION_TIME_NOISE_ENABLED = False
            self.config.PARAM_CHANGE_TIME_NOISE_ENABLED = False
            try:
                return callable_fn()
            finally:
                self.config.EXECUTION_TIME_NOISE_ENABLED = old_exec_noise
                self.config.PARAM_CHANGE_TIME_NOISE_ENABLED = old_param_noise
        # 为保证 old/new/ref log_prob 可重放一致，在 eval 下计算 log_prob（固定机制）
        sync_rollout_hard_mask_override(self.config, self.curriculum)
        self.policy_net.eval()
        if hasattr(self.reference_net, 'reference_net') and self.reference_net.reference_net is not None:
            self.reference_net.reference_net.eval()
        # 🔧 修复：每次训练步骤开始时完整重置环境，确保图数据干净
        # 这是关键修复：确保每次推理都使用干净的环境状态，避免图数据污染导致的NaN问题
        # 🆕 计算训练进度（用于控制随机化启用时机）
        training_progress = compute_training_progress(
            self.total_steps,
            getattr(self.config, 'FINE_TUNE_TOTAL_STEPS', 2000)
        )
        state = self.env.reset(test_config_path=self._current_test_config_path, training_progress=training_progress)
        constraint_rules_total = AutoregressivePolicyNetwork.count_constraint_rules(
            getattr(self.env, 'constraints', None)
            or getattr(self.env, 'source_constraints', None)
            or {}
        )
        if use_composite_time_reward_for_training(self.config):
            self._ensure_random_baseline_average_time()

        # 🆕 确保奖励函数知道当前重排顺序（在reset后设置）
        if hasattr(self.env, 'test_items') and self.env.test_items:
            self.reward_fn.set_shuffle_order(self.env.test_items)
        
        # 2. 生成一组序列（组内多样性）
        use_greedy = bool(
            getattr(self.config, 'LIGHT_GSPO_USE_GREEDY', getattr(self.config, 'GSPO_USE_GREEDY', False))
        )
        greedy_mode = "greedy" if use_greedy else "temperature(multinomial)"

        # 每10步打印一次当前阶段和greedy策略状态
        if _grpo_diag:
            current_phase = getattr(self.reward_fn, 'phase', None)
            phase_name = {'exploration': '探索', 'optimization': '优化', 'refinement': '精炼'}.get(current_phase, current_phase)
            greedy_status = "启用" if use_greedy else "禁用"
            print(f"📊 当前阶段: {phase_name} ({current_phase}), Greedy策略: {greedy_status} (mode={greedy_mode}, step {self.total_steps})")
            if self.curriculum.enabled:
                _dr = self.curriculum.last_dr
                _gap = self.curriculum.last_baseline_gap
                dr_s = f"{_dr:.3f}" if _dr == _dr else "—"
                gap_s = f"{_gap:.2%}" if _gap == _gap else "—"
                print(
                    f"   课程: {self.curriculum.phase_label} "
                    f"(scale={self.curriculum.constraint_scale:.0f}, |ΔR|={dr_s}, gap={gap_s})"
                )
        
        # 🆕 优化：同步计算参考网络log_probs，共享环境状态
        # 🆕 优化：支持并行生成（如果配置启用）
        use_parallel = getattr(self.config, 'GRPO_USE_PARALLEL_GENERATION', False)
        # Transformer + 动态图场景下，并行采样分支会共享掩码环境，可能导致
        # “采样old_log_prob”与“回放重算old_log_prob”口径不一致（ratio塌到0）。
        # 为确保训练口径一致，自动回退到串行采样。
        if (
            use_parallel
            and str(getattr(self.config, 'DECODER_TYPE', '')).lower() == 'transformer'
            and bool(getattr(self.config, 'USE_DYNAMIC_GRAPH', True))
        ):
            use_parallel = False
            if _grpo_diag:
                print("ℹ️ [GRPO] Transformer+动态图下禁用并行采样，避免old/new log_prob口径不一致。")
        sequences, log_probs_list, _, ref_log_probs, rollout_cache = _run_deterministic_rollout(
            lambda: self.group_sampler.sample_group_sequences(
                state, env=self.env, batch_size=self.group_size, return_ref_log_probs=True,
                use_parallel=use_parallel,
                greedy=use_greedy,  # 🆕 传递greedy参数
                return_rollout_cache=True,
            )
        )
        # 采样器在 rollout τ 上算的参考联合 log π；KL warmup 时训练里会把 ref 置成策略 log π，调试 IS 仍应用此真实参考
        ref_log_probs_from_sampler: Optional[torch.Tensor] = ref_log_probs
        self._log_transformer_train_batch_compliance(sequences)
        
        def _to_seq_log_probs_tensor(cur_log_probs_list):
            valid_log_probs = []
            for idx, log_probs in enumerate(cur_log_probs_list):
                if isinstance(log_probs, torch.Tensor):
                    if log_probs.requires_grad:
                        valid_log_probs.append(log_probs)
                    else:
                        print(f"⚠️  Warning: log_probs[{idx}] does not require grad, may cause loss=0")
                        valid_log_probs.append(log_probs)
                else:
                    print(f"⚠️  Warning: log_probs[{idx}] is not a Tensor: {type(log_probs)}, setting to 0.0")
                    valid_log_probs.append(torch.tensor(0.0, device=self.device, requires_grad=True))
            return torch.stack(valid_log_probs)

        seq_probs_tensor = _to_seq_log_probs_tensor(log_probs_list)  # [group_size] 采样策略的联合对数概率（old log prob）
        
        # 🔧 修复：检查seq_probs_tensor是否全为0
        if (seq_probs_tensor == 0.0).all():
            print(f"⚠️  Critical: seq_probs_tensor is all zeros! This will cause loss=0 and KL=0")
            print(f"   log_probs_list types: {[type(lp) for lp in log_probs_list]}")
            print(f"   log_probs_list values: {[lp.item() if isinstance(lp, torch.Tensor) and lp.numel() == 1 else 'N/A' for lp in log_probs_list]}")
        
        # 🔧 修复：检查seq_probs_tensor是否包含NaN/Inf（但不要直接设为0）
        if torch.isnan(seq_probs_tensor).any() or torch.isinf(seq_probs_tensor).any():
            nan_count = torch.isnan(seq_probs_tensor).sum().item()
            inf_count = torch.isinf(seq_probs_tensor).sum().item()
            print(f"⚠️  Warning: seq_probs_tensor contains NaN/Inf! NaN={nan_count}, Inf={inf_count}")
            print(f"   seq_probs_tensor values: {seq_probs_tensor.tolist()}")
            # 🔧 修复：不要直接设为0，而是使用一个小的非零值，或者跳过这次更新
            # 如果全为NaN/Inf，跳过这次更新
            if (torch.isnan(seq_probs_tensor) | torch.isinf(seq_probs_tensor)).all():
                print(f"⚠️  Critical: All seq_probs_tensor are NaN/Inf, skipping this update!")
                self.total_steps += 1
                return {
                    'total_loss': float('nan'),
                    'policy_loss': float('nan'),
                    'kl_loss': 0.0,
                    'raw_kl_loss': 0.0,  # 🆕 原始KL损失
                    'entropy_loss': float('nan'),
                    'avg_reward': 0.0,
                    'best_reward': 0.0,
                    'min_time': float('inf'),
                    'avg_time': float('inf'),
                    'avg_advantage': 0.0,
                    'kl_divergence': float('nan'),
                    'kl_coeff': self.kl_coeff,
                    'reward_phase': self.reward_fn.phase,
                    'episode_reward': 0.0,
                    'episode_time': float('inf'),
                    'reward_components': {},
                    'reward_weights': getattr(self.reward_fn, 'weights', {}),
                    'reward_details': {},
                    'learning_rate': 0.0,  # 🆕 占位符
                    **self._constraint_rollout_metrics_dict({}, constraint_rules_total),
                }
            # 只修复NaN/Inf的值，保留其他有效值
            seq_probs_tensor = torch.where(
                torch.isnan(seq_probs_tensor) | torch.isinf(seq_probs_tensor),
                torch.tensor(-10.0, device=self.device),  # 使用一个小的负值而不是0
                seq_probs_tensor
            )
        
        # 🔧 修复：移除对对数概率的clamp，因为对数概率可以是任意负数
        # 对数概率不会导致数值溢出，只有在计算exp时才需要clamp
        # 如果值太大（比如 > 100），说明计算有问题，应该检查而不是clamp
        if (seq_probs_tensor > 100.0).any():
            print(f"⚠️  Warning: seq_probs_tensor contains unusually large positive values!")
            print(f"   seq_probs_tensor values: {seq_probs_tensor.tolist()}")
        
        # 4. 计算参考模型的对数概率（参照AIj建议.md）
        # 🆕 优化：直接使用group_sampler同步计算的参考网络log_probs
        # 不再需要单独计算参考网络log_probs，避免重复的环境重置
        if kl_active:
            if ref_log_probs is not None:
                ref_log_probs_tensor = ref_log_probs.reshape(-1)
            else:
                clean_state = self.env.reset(test_config_path=self._current_test_config_path, skip_shuffle_check=True)
                ref_log_probs_tensor = self.reference_net.get_sequence_log_probs(
                    sequences, clean_state, env=self.env, **self._ref_hard_constraint_logprob_kwargs()
                ).reshape(-1)
            n = int(seq_probs_tensor.numel())
            if ref_log_probs_tensor.numel() != n:
                print(
                    f"⚠️ [LightGSPO] ref_log_probs 长度 {ref_log_probs_tensor.numel()} "
                    f"!= seq_probs {n}，已截断对齐"
                )
                ref_log_probs_tensor = ref_log_probs_tensor[:n]
        else:
            # KL warmup期间不引入KL约束：参考logprob置为当前logprob，保证KL项恒为0且不告警
            ref_log_probs_tensor = seq_probs_tensor.detach()
        
        # 🔍 诊断：检查参考网络返回的log_probs（已注释）
        # if self.total_steps % 10 == 0:
        #     print(f"   ref_log_probs (raw): {ref_log_probs_tensor.detach().cpu().tolist()}")
        #     print(f"   ref_log_probs requires_grad: {ref_log_probs_tensor.requires_grad}")
        
        # 🔧 修复：检查ref_log_probs是否包含NaN/Inf
        if kl_active and (torch.isnan(ref_log_probs_tensor).any() or torch.isinf(ref_log_probs_tensor).any()):
            nan_count = torch.isnan(ref_log_probs_tensor).sum().item()
            inf_count = torch.isinf(ref_log_probs_tensor).sum().item()
            print(f"⚠️  Warning: ref_log_probs contains NaN/Inf! NaN={nan_count}, Inf={inf_count}")
            print(f"   ref_log_probs values: {ref_log_probs_tensor.tolist()}")
            # 只修复NaN/Inf的值，保留其他有效值
            ref_log_probs_tensor = torch.where(
                torch.isnan(ref_log_probs_tensor) | torch.isinf(ref_log_probs_tensor),
                torch.tensor(-10.0, device=self.device),  # 使用一个小的负值而不是0
                ref_log_probs_tensor
            )
        
        # 🔧 修复：移除对对数概率的clamp，因为对数概率可以是任意负数
        # 对数概率不会导致数值溢出，只有在计算exp时才需要clamp
        # 如果值太大（比如 > 100），说明计算有问题，应该检查而不是clamp
        if kl_active and (ref_log_probs_tensor > 100.0).any():
            print(f"⚠️  Warning: ref_log_probs contains unusually large positive values!")
            print(f"   ref_log_probs values: {ref_log_probs_tensor.tolist()}")
        
        # 🔧 修复：检查ref_log_probs是否全为0
        if kl_active and (ref_log_probs_tensor == 0.0).all():
            print(f"⚠️  Critical: ref_log_probs is all zeros! This will cause KL=0")
            print(f"   ref_log_probs values: {ref_log_probs_tensor.tolist()}")
        
        # 5. 计算每个序列的KL散度（参照AIj建议.md）
        # KL散度 = 当前策略的对数概率 - 参考策略的对数概率
        
        # 🔍 诊断：在计算KL散度前，添加详细的诊断信息（已注释）
        # if self.total_steps % 10 == 0:
        #     print(f"🔍 KL散度计算诊断 (step {self.total_steps}):")
        #     print(f"   seq_probs_tensor shape: {seq_probs_tensor.shape}")
        #     print(f"   seq_probs_tensor values: {seq_probs_tensor.detach().cpu().tolist()}")
        #     print(f"   seq_probs_tensor requires_grad: {seq_probs_tensor.requires_grad}")
        #     print(f"   ref_log_probs shape: {ref_log_probs_tensor.shape}")
        #     print(f"   ref_log_probs values: {ref_log_probs_tensor.detach().cpu().tolist()}")
        #     print(f"   ref_log_probs requires_grad: {ref_log_probs_tensor.requires_grad}")
        
        kl_divergences = seq_probs_tensor - ref_log_probs_tensor  # [group_size] 每个序列的KL散度
        
        # if self.total_steps % 10 == 0:
        #     print(f"   kl_divergences (before fix): {kl_divergences.detach().cpu().tolist()}")
        
        # 序列级 KL 近似为 log π_θ - log π_ref；二者相等则 KL 恒为 0（预期情形，勿报 Critical）
        if kl_active and (kl_divergences == 0.0).all():
            are_equal = torch.allclose(
                seq_probs_tensor.detach(),
                ref_log_probs_tensor.detach(),
                atol=1e-6,
                rtol=1e-5,
            )
            if are_equal:
                if self.total_steps % max(1, self.diag_alert_every_n_steps) == 0:
                    print(
                        "ℹ️ [GRPO] 序列级 KL 近似全为 0：当前参考策略与采样策略在每条序列上的 "
                        "联合 log π 一致（常见于参考网刚复制策略、或与策略同步更新后不久）。"
                        "策略继续更新后或与参考错位后即可非零。"
                    )
            else:
                print(f"⚠️ Critical: kl_divergences is all zeros but seq/ref log_probs differ (unexpected)!")
                print(f"   seq_probs_tensor: {seq_probs_tensor.detach().cpu().tolist()}")
                print(f"   ref_log_probs_tensor: {ref_log_probs_tensor.detach().cpu().tolist()}")
                diff = (seq_probs_tensor - ref_log_probs_tensor).detach().cpu()
                print(f"   Actual difference: {diff.tolist()}")
                print(f"   Max absolute difference: {diff.abs().max().item():.8f}")
        
        # 🔧 修复：检查kl_divergences是否包含NaN/Inf
        if kl_active and (torch.isnan(kl_divergences).any() or torch.isinf(kl_divergences).any()):
            nan_count = torch.isnan(kl_divergences).sum().item()
            inf_count = torch.isinf(kl_divergences).sum().item()
            print(f"⚠️  Warning: kl_divergences contains NaN/Inf! NaN={nan_count}, Inf={inf_count}")
            # 只修复NaN/Inf的值，保留其他有效值
            kl_divergences = torch.where(
                torch.isnan(kl_divergences) | torch.isinf(kl_divergences),
                torch.tensor(0.0, device=self.device),  # KL散度为0是合理的（表示策略相同）
                kl_divergences
            )
        
        # if self.total_steps % 10 == 0:
        #     print(f"   kl_divergences (after fix): {kl_divergences.detach().cpu().tolist()}")
        #     print(f"   Average KL divergence: {kl_divergences.mean().item():.6f}")
        
        def _evaluate_sequences_for_rewards(cur_sequences):
            raw_rewards = []
            execution_times = []
            all_reward_infos = []

            invalid_seq_unit_penalty = float(getattr(self.config, 'GRPO_INVALID_SEQUENCE_UNIT_PENALTY', 20.0))
            invalid_time_fallback = float(getattr(self.config, 'GRPO_INVALID_TIME_FALLBACK', 120.0))
            reward_neg_time_only = bool(getattr(self.config, 'GRPO_REWARD_USE_NEGATIVE_TIME_ONLY', True))
            use_composite_time_reward = use_composite_time_reward_for_training(self.config)
            constraint_scale = float(self.curriculum.constraint_scale)
            simple_transformer_neg_t = (
                reward_neg_time_only
                and str(getattr(self.config, 'DECODER_TYPE', '')).lower() == 'transformer'
                and TRANSFORMER_GSPO_SIMPLE_NEGATIVE_TIME_REWARD
            )

            expected_len = len(self.env.test_items)
            transformer_strict_perm = (
                str(getattr(self.config, 'DECODER_TYPE', '')).lower() == 'transformer'
                and TRANSFORMER_REQUIRE_VALID_PERMUTATION_FOR_REWARD
                and not simple_transformer_neg_t
            )

            for seq_idx, seq in enumerate(cur_sequences):
                valid_seq = [a for a in seq if 0 <= a < len(self.env.test_items)]
                if len(valid_seq) == 0:
                    reward_info = {
                        'invalid_sequence': True,
                        'original_sequence': seq,
                        'valid_sequence': valid_seq,
                    }
                    if use_composite_time_reward:
                        reward, reward_info = self._composite_grpo_reward_from_sequence_eval(
                            float('inf'),
                            valid_seq,
                            False,
                            constraint_rules_total,
                            invalid_time_fallback,
                            penalty_info={
                                'violation_count': max(1, int(constraint_rules_total)),
                                'violation_score': float(max(1, int(constraint_rules_total))),
                            },
                            constraint_scale=constraint_scale,
                        )
                        reward_info['invalid_sequence'] = True
                        reward_info['original_sequence'] = seq
                        raw_rewards.append(reward)
                        execution_times.append(float('inf'))
                    elif simple_transformer_neg_t:
                        raw_rewards.append(0.0)
                        execution_times.append(float('inf'))
                    else:
                        raw_rewards.append(-invalid_time_fallback)
                        execution_times.append(float('inf'))
                    all_reward_infos.append(reward_info)
                    continue

                structural_permutation = (
                    len(valid_seq) == expected_len
                    and len(set(valid_seq)) == expected_len
                )
                if transformer_strict_perm and not structural_permutation:
                    reward_info = {
                        'transformer_rejected_non_permutation': True,
                        'expected_len': int(expected_len),
                        'actual_len': int(len(valid_seq)),
                        'unique_len': int(len(set(valid_seq))),
                        'sequence': valid_seq,
                        'original_sequence': seq,
                        'reward_from_negative_time_only': bool(reward_neg_time_only),
                    }
                    if use_composite_time_reward:
                        reward, comp_info = self._composite_grpo_reward_from_sequence_eval(
                            float('inf'),
                            valid_seq,
                            False,
                            constraint_rules_total,
                            invalid_time_fallback,
                            constraint_scale=constraint_scale,
                        )
                        reward_info.update(comp_info)
                        raw_rewards.append(reward)
                    else:
                        raw_rewards.append(-invalid_time_fallback)
                    all_reward_infos.append(reward_info)
                    execution_times.append(float('inf'))
                    continue

                self.env.reset(test_config_path=self._current_test_config_path, skip_shuffle_check=True)
                total_time, _, eval_info = self.sequence_evaluator.evaluate_sequence(valid_seq)
                execution_times.append(total_time)

                unique_len = len(set(valid_seq))
                all_completed = bool((eval_info or {}).get('all_completed', False))
                is_complete_permutation = (
                    len(valid_seq) == expected_len
                    and unique_len == expected_len
                    and all_completed
                )

                def _strict_penalty_info() -> dict:
                    # none 模式下 env.constraints 为空（不注入掩码），须用 source_constraints
                    # 才能统计相对 YAML 的真实违反数（与 composite_rollout_reward / GSPO 一致）
                    constraints_for_check = (
                        getattr(self.env, 'source_constraints', None)
                        or getattr(self.env, 'constraints', None)
                        or {}
                    )
                    if not constraints_for_check:
                        return {
                            "violation_count": 0,
                            "violation_score": 0.0,
                            "strict_violation_count": 0,
                            "strict_valid": True,
                        }
                    seq_ids_for_check = []
                    if isinstance(valid_seq, list) and getattr(self.env, 'test_items', None):
                        n_items = len(self.env.test_items)
                        for idx in valid_seq:
                            if isinstance(idx, int) and 0 <= idx < n_items:
                                seq_ids_for_check.append(int(self.env.test_items[idx].get('id', idx)))
                    strict_check = (
                        AutoregressivePolicyNetwork.validate_constraints(
                            seq_ids_for_check, constraints_for_check, verbose=False
                        )
                        if seq_ids_for_check
                        else {"valid": False, "violations": []}
                    )
                    strict_violation_count = int(len(strict_check.get('violations', []) or []))
                    strict_valid = bool(strict_check.get('valid', False))
                    penalty_info = {
                        "violation_count": int(strict_violation_count),
                        "violation_score": float(strict_violation_count),
                    }
                    penalty_info['strict_violation_count'] = strict_violation_count
                    penalty_info['strict_valid'] = strict_valid
                    return penalty_info

                if use_composite_time_reward:
                    penalty_for_reward = (
                        _strict_penalty_info() if len(valid_seq) > 0 else {'violation_count': 0}
                    )
                    reward, reward_info = self._composite_grpo_reward_from_sequence_eval(
                        total_time,
                        valid_seq,
                        is_complete_permutation,
                        constraint_rules_total,
                        invalid_time_fallback,
                        penalty_info=penalty_for_reward,
                        constraint_scale=constraint_scale,
                    )
                    reward_info.update({
                        'total_time': total_time,
                        'eval_info': eval_info,
                        'incomplete_or_duplicate_sequence': not is_complete_permutation,
                        'expected_len': int(expected_len),
                        'actual_len': int(len(valid_seq)),
                        'unique_len': int(unique_len),
                        'all_completed': bool(all_completed),
                        'sequence': valid_seq,
                        'constraint_penalty': penalty_for_reward,
                        'n_vio': int(penalty_for_reward.get('violation_count', 0) or 0),
                    })
                    if not is_complete_permutation:
                        execution_times[-1] = float('inf')
                    raw_rewards.append(reward)
                    all_reward_infos.append(reward_info)
                    continue

                # 与 Pointer 简化奖励一致：GRPO 组内 raw_reward 仅用 -total_time（环境 makespan）
                if reward_neg_time_only:
                    if simple_transformer_neg_t:
                        if isinstance(total_time, (int, float)) and np.isfinite(total_time):
                            reward = -float(total_time)
                        else:
                            reward = 0.0
                    elif not is_complete_permutation:
                        reward = -invalid_time_fallback
                        execution_times[-1] = float('inf')
                    elif (
                        total_time > 0
                        and isinstance(total_time, (int, float))
                        and np.isfinite(total_time)
                    ):
                        reward = -float(total_time)
                    else:
                        reward = -invalid_time_fallback
                    reward_info = {
                        'reward': float(reward),
                        'task_reward': float(reward),
                        'constraint_reward': 0.0,
                        'raw_time': float(total_time) if np.isfinite(total_time) else total_time,
                        'task_time': float(total_time) if np.isfinite(total_time) else total_time,
                        'total_time': total_time,
                        'eval_info': eval_info,
                        'reward_from_negative_time_only': True,
                        'incomplete_or_duplicate_sequence': not is_complete_permutation,
                        'expected_len': int(expected_len),
                        'actual_len': int(len(valid_seq)),
                        'unique_len': int(unique_len),
                        'all_completed': bool(all_completed),
                        'sequence': valid_seq,
                    }
                    if simple_transformer_neg_t:
                        reward_info['reward_from_simple_negative_time'] = True
                    if is_complete_permutation:
                        cp = _strict_penalty_info()
                        reward_info['constraint_penalty'] = cp
                        reward_info['n_vio'] = int(cp.get('violation_count', 0) or 0)
                    raw_rewards.append(reward)
                    all_reward_infos.append(reward_info)
                    continue

                if not is_complete_permutation:
                    missing_count = max(0, expected_len - unique_len)
                    duplicate_count = max(0, len(valid_seq) - unique_len)
                    invalid_reward = -(
                        float(total_time)
                        + invalid_seq_unit_penalty * float(missing_count + duplicate_count + 1)
                    )
                    reward_info = {
                        'incomplete_or_duplicate_sequence': True,
                        'expected_len': int(expected_len),
                        'actual_len': int(len(valid_seq)),
                        'unique_len': int(unique_len),
                        'missing_count': int(missing_count),
                        'duplicate_count': int(duplicate_count),
                        'invalid_reward': float(invalid_reward),
                        'all_completed': bool(all_completed),
                        'sequence': valid_seq,
                        'eval_info': eval_info,
                    }
                    raw_rewards.append(float(invalid_reward))
                    all_reward_infos.append(reward_info)
                    execution_times[-1] = float('inf')
                    continue

                if total_time <= 0 or not isinstance(total_time, (int, float)) or not np.isfinite(total_time):
                    reward_info = {
                        'invalid_time': True,
                        'total_time': total_time,
                        'sequence': valid_seq,
                        'eval_info': eval_info
                    }
                    raw_rewards.append(-invalid_time_fallback)
                    all_reward_infos.append(reward_info)
                    continue

                try:
                    penalty_info = _strict_penalty_info()
                    task_reward, reward_info = self.reward_fn.compute_reward(
                        total_time=total_time,
                        step=self.total_steps,
                        sequence=valid_seq,
                        metadata={
                            'sequence_idx': seq_idx,
                            'step': self.total_steps,
                            'eval_info': eval_info,
                            'raw_time': total_time,
                            'task_time': total_time,
                            'constraint_reward': 0.0,
                            'constraint_penalty': penalty_info,
                        }
                    )
                    reward = float(task_reward)
                    reward_info['task_reward'] = float(task_reward)
                    reward_info['constraint_reward'] = 0.0
                    reward_info['reward'] = float(reward)
                    reward_info['raw_time'] = float(total_time)
                    reward_info['task_time'] = float(total_time)
                    reward_info['constraint_penalty'] = penalty_info
                except ValueError as e:
                    print(f"⚠️ 奖励函数计算失败: {e}, 使用默认惩罚值")
                    reward = -invalid_time_fallback
                    reward_info = {
                        'reward_error': str(e),
                        'total_time': total_time,
                        'sequence': valid_seq
                    }

                raw_rewards.append(reward)
                all_reward_infos.append(reward_info)

            raw_rewards_tensor = torch.tensor(raw_rewards, dtype=torch.float32, device=self.device)
            return raw_rewards_tensor, execution_times, all_reward_infos

        def _constraint_group_scoring_info(rollout_reward_infos, rollout_exec_times):
            """训练日志：约束满足度统计（与 rollout 评估一致，不参与组内优势）。"""
            return summarize_constraint_rollout_from_infos(
                rollout_reward_infos,
                rollout_exec_times,
                total_steps=self.total_steps,
                verbose=bool(getattr(self.config, "GRPO_VERBOSE_STEP_DIAGNOSTIC", True)),
                log_prefix="LightGSPO",
            )

        raw_rewards_tensor, execution_times, all_reward_infos = _evaluate_sequences_for_rewards(sequences)
        group_scoring_info = _constraint_group_scoring_info(all_reward_infos, execution_times)
        feasible_ratio = float(group_scoring_info.get('feasible_ratio', 0.0))
        feasible_count = int(group_scoring_info.get('feasible_count', 0))

        # 7. 组内序列级相对优势（raw_reward = −(任务时间+约束时间) 或 −任务时间）
        advantages = self.reward_calculator.compute_relative_advantages(
            raw_rewards_tensor, reward_phase=self.reward_fn.phase
        )
        
        # 🔧 修复：检查advantages是否包含NaN/Inf
        if torch.isnan(advantages).any() or torch.isinf(advantages).any():
            nan_count = torch.isnan(advantages).sum().item()
            inf_count = torch.isinf(advantages).sum().item()
            print(f"⚠️  Warning: advantages contains NaN/Inf! NaN={nan_count}, Inf={inf_count}")
            advantages = torch.nan_to_num(advantages, nan=0.0, posinf=0.0, neginf=0.0)
        
        # 🔧 修复：检查advantages是否全为0
        if (advantages == 0.0).all():
            print(f"⚠️  Critical: advantages is all zeros! This will cause policy_loss=0")
            print(f"   raw_rewards: {raw_rewards_tensor.tolist()}")
            print(f"   advantages: {advantages.tolist()}")
            if bool(getattr(self.config, 'GRPO_ZERO_ADVANTAGE_RESAMPLE_ENABLED', True)):
                max_retries = int(max(0, getattr(self.config, 'GRPO_ZERO_ADVANTAGE_RESAMPLE_MAX_RETRIES', 1)))
                for retry_idx in range(max_retries):
                    print(
                        f"🔁 [GRPO] advantages全0，触发自动重采样 "
                        f"({retry_idx + 1}/{max_retries})"
                    )
                    sequences, log_probs_list, _, ref_log_probs, rollout_cache = self.group_sampler.sample_group_sequences(
                        state, env=self.env, batch_size=self.group_size, return_ref_log_probs=True,
                        use_parallel=use_parallel,
                        greedy=use_greedy,
                        return_rollout_cache=True,
                    )
                    ref_log_probs_from_sampler = ref_log_probs
                    self._log_transformer_train_batch_compliance(sequences)
                    seq_probs_tensor = _to_seq_log_probs_tensor(log_probs_list)

                    if ref_log_probs is not None:
                        ref_log_probs_tensor = ref_log_probs
                    else:
                        clean_state = self.env.reset(test_config_path=self._current_test_config_path, skip_shuffle_check=True)
                        ref_log_probs_tensor = self.reference_net.get_sequence_log_probs(
                    sequences, clean_state, env=self.env, **self._ref_hard_constraint_logprob_kwargs()
                )
                    if torch.isnan(ref_log_probs_tensor).any() or torch.isinf(ref_log_probs_tensor).any():
                        ref_log_probs_tensor = torch.where(
                            torch.isnan(ref_log_probs_tensor) | torch.isinf(ref_log_probs_tensor),
                            torch.tensor(-10.0, device=self.device),
                            ref_log_probs_tensor
                        )
                    kl_divergences = seq_probs_tensor - ref_log_probs_tensor
                    if torch.isnan(kl_divergences).any() or torch.isinf(kl_divergences).any():
                        kl_divergences = torch.where(
                            torch.isnan(kl_divergences) | torch.isinf(kl_divergences),
                            torch.tensor(0.0, device=self.device),
                            kl_divergences
                        )

                    raw_rewards_tensor, execution_times, all_reward_infos = _evaluate_sequences_for_rewards(sequences)
                    group_scoring_info = _constraint_group_scoring_info(all_reward_infos, execution_times)
                    feasible_ratio = float(group_scoring_info.get('feasible_ratio', 0.0))
                    feasible_count = int(group_scoring_info.get('feasible_count', 0))
                    advantages = self.reward_calculator.compute_relative_advantages(
                        raw_rewards_tensor, reward_phase=self.reward_fn.phase
                    )
                    if torch.isnan(advantages).any() or torch.isinf(advantages).any():
                        advantages = torch.nan_to_num(advantages, nan=0.0, posinf=0.0, neginf=0.0)
                    if not (advantages == 0.0).all():
                        print("✅ [GRPO] 重采样成功：advantages恢复非零。")
                        break

        _debug_is = bool(getattr(self.config, 'GRPO_DEBUG_IMPORTANCE_RATIO', True))
        is_ratio_stats: Dict[str, float] = {}
        ref_rollout_constraint_stats: Dict[str, float] = {}
        if _debug_is:
            ref_lp_for_is = ref_log_probs_tensor
            _rfs = ref_log_probs_from_sampler
            if _rfs is not None and isinstance(_rfs, torch.Tensor) and _rfs.shape == seq_probs_tensor.shape:
                ref_lp_for_is = _rfs
            is_ratio_stats = self._importance_ratio_debug_stats(seq_probs_tensor, ref_lp_for_is)
            if self._grpo_ref_hard_mask_sampling():
                ref_summ = self._summarize_constraint_rollout_from_infos(all_reward_infos, execution_times)
                ref_base = self._constraint_rollout_metrics_dict(ref_summ, constraint_rules_total)
                ref_rollout_constraint_stats = {f'ref_rollout_{k}': v for k, v in ref_base.items()}
            if _grpo_diag:
                with torch.no_grad():
                    dr = (seq_probs_tensor.detach().float() - ref_lp_for_is.detach().float()).reshape(-1)
                    n_show = min(int(dr.numel()), 8)
                    ratios_head = torch.exp(torch.clamp(dr[:n_show], min=-10.0, max=10.0)).tolist()
                def _fmt_is(v: float) -> str:
                    if v != v:
                        return "nan"
                    a = abs(v)
                    return f"{v:.4f}" if 1e-3 <= a < 1e3 else f"{v:.3e}"

                tqdm.write(
                    f"[LightGSPO][IS] step={self.total_steps} "
                    f"ratio_mean={_fmt_is(float(is_ratio_stats.get('importance_ratio_mean', float('nan'))))} "
                    f"std={_fmt_is(float(is_ratio_stats.get('importance_ratio_std', float('nan'))))} "
                    f"min={_fmt_is(float(is_ratio_stats.get('importance_ratio_min', float('nan'))))} "
                    f"max={_fmt_is(float(is_ratio_stats.get('importance_ratio_max', float('nan'))))} "
                    f"Δlogπ_mean={float(is_ratio_stats.get('importance_log_prob_delta_mean', float('nan'))):.4f} "
                    f"per_seq_ratio[0:{n_show}]={[ _fmt_is(float(x)) for x in ratios_head]}"
                )
                if ref_rollout_constraint_stats:
                    tqdm.write(
                        f"[LightGSPO][RefRolloutConstr] step={self.total_steps} "
                        f"feas_tol={ref_rollout_constraint_stats.get('ref_rollout_constraint_feasible_ratio', 0.0):.2%} "
                        f"strict0={ref_rollout_constraint_stats.get('ref_rollout_constraint_strict_feasible_ratio', 0.0):.2%} "
                        f"avg_viol={ref_rollout_constraint_stats.get('ref_rollout_constraint_avg_violation_count', 0.0):.3f} "
                        f"n={int(ref_rollout_constraint_stats.get('ref_rollout_constraint_rollout_size', 0))}"
                    )


        # light_GRPO 对照：REINFORCE风格的序列级损失，不走PPO比率与minibatch重放
        adv_detached = advantages.detach()
        # 与下方 KL 完全一致：步数来自 rollout_cache.old_step_log_probs；无缓存时为 1。
        if rollout_cache is not None and len(rollout_cache) > 0:
            seq_lens = []
            for i in range(len(seq_probs_tensor)):
                seq_len_i = 1.0
                if i < len(rollout_cache) and isinstance(rollout_cache[i], dict):
                    old_steps_i = rollout_cache[i].get('old_step_log_probs', None)
                    if isinstance(old_steps_i, torch.Tensor):
                        seq_len_i = float(max(1, int(old_steps_i.numel())))
                seq_lens.append(seq_len_i)
            seq_lens_tensor = torch.tensor(seq_lens, dtype=seq_probs_tensor.dtype, device=self.device)
        else:
            seq_lens_tensor = torch.ones_like(seq_probs_tensor)
        seq_len_denom = torch.clamp(seq_lens_tensor, min=1.0)
        # 联合 log_prob / 步数 ≈ 每步均值，与 KL 中 (sum Δlogp)/T 同口径
        # 当前 Light 公式：联合 log π，不对 T_i 归一化
        policy_loss = -((seq_probs_tensor) * adv_detached).mean()
        # 熵正则（AIj建议）：L = L_pol - β · mean_i H̄_i
        entropy_loss = torch.tensor(0.0, device=self.device)
        mean_entropy_value = 0.0
        if abs(float(self.entropy_coeff)) > 1e-12:
            seq_mean_ents = self._compute_group_mean_entropies(
                sequences,
                rollout_cache,
                _normalize_sequence_to_list,
                _run_deterministic_rollout,
            )
            if seq_mean_ents is not None and seq_mean_ents.numel() > 0:
                mean_entropy = seq_mean_ents.mean()
                entropy_loss = -self.entropy_coeff * mean_entropy
                mean_entropy_value = float(mean_entropy.detach().item())
        if kl_active:
            # 关键修复：light_GRPO 的 KL 口径与标准 GRPO 对齐到“近似 token 级均值”。
            # 历史实现直接用“序列联合log_prob差值平方”：
            #   ((sum_t log p_t - sum_t log q_t)^2)
            # 序列越长该值越大，量级会远高于标准 GRPO（通常关注 token 级均值）。
            # 这里按序列长度归一化后再平方，近似为：
            #   (mean_t (log p_t - log q_t))^2
            # 可显著消除长度带来的量级膨胀。
            seq_delta_mean = (seq_probs_tensor - ref_log_probs_tensor) / seq_len_denom
            kl_raw = torch.mean(seq_delta_mean ** 2)
            kl_loss = self.kl_coeff * kl_raw
            avg_kl_div_for_loss = float(kl_raw.item())
            avg_kl_div = avg_kl_div_for_loss
        else:
            kl_loss = torch.tensor(0.0, device=self.device)
            avg_kl_div_for_loss = 0.0
            avg_kl_div = 0.0

        total_loss = policy_loss + entropy_loss + kl_loss

        if not (torch.isnan(total_loss) or torch.isinf(total_loss)):
            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.max_grad_norm)
            optimizer.step()

        valid_times = [t for t in execution_times if t < float('inf') and t > 0]
        if len(valid_times) > 0:
            min_time = min(valid_times)
            avg_time = float(np.mean(valid_times))
            best_seq_idx = execution_times.index(min_time)
        else:
            min_time = float('inf')
            avg_time = float('inf')
            best_seq_idx = 0
        avg_reward = raw_rewards_tensor.mean().item() if raw_rewards_tensor.numel() > 0 else 0.0

        baseline_time = self._ensure_random_baseline_average_time()
        switched = self.curriculum.observe(
            step=self.total_steps,
            avg_reward=avg_reward,
            avg_time=avg_time,
            baseline_time=baseline_time,
        )
        update_lagrangian_after_rollout(
            self.lagrangian_controller,
            all_reward_infos,
            config=self.config,
        )

        rollout_adv_mean = float(advantages.mean().item()) if advantages.numel() > 0 else 0.0
        rollout_adv_abs_mean = float(advantages.abs().mean().item()) if advantages.numel() > 0 else 0.0
        rollout_adv_std = float(advantages.std(unbiased=False).item()) if advantages.numel() > 1 else 0.0

        if kl_active and len(valid_times) > 0:
            policy_median_time = float(np.median(valid_times))
            self.kl_coeff = self._adjust_kl_coefficient_by_performance(policy_median_time)

        best_reward_info = all_reward_infos[best_seq_idx] if len(all_reward_infos) > best_seq_idx else {}
        best_components = best_reward_info.get('components', {}) if isinstance(best_reward_info, dict) else {}
        batch_reward_details = {
            'reward_type': 'universal',
            'batch_avg_reward': avg_reward,
            'batch_avg_time': avg_time if avg_time < float('inf') else 0.0,
            'batch_best_time': min_time if min_time < float('inf') else 0.0,
            'batch_worst_time': max(valid_times) if len(valid_times) > 0 else 0.0,
            'phase': self.reward_fn.phase,
            'components': best_components,
        }

        self.total_steps += 1
        effective_kl_coeff = self.kl_coeff if kl_active else 0.0
        stats = {
            'total_loss': float(total_loss.item()) if torch.isfinite(total_loss) else float('nan'),
            'policy_loss': float(policy_loss.item()) if torch.isfinite(policy_loss) else float('nan'),
            'kl_loss': float(kl_loss.item()) if torch.isfinite(kl_loss) else 0.0,
            'raw_kl_loss': avg_kl_div_for_loss,
            'entropy_loss': float(entropy_loss.item()) if torch.isfinite(entropy_loss) else 0.0,
            'mean_entropy': mean_entropy_value,
            'entropy_coeff': float(self.entropy_coeff),
            'avg_reward': avg_reward,
            'best_reward': float(raw_rewards_tensor[best_seq_idx].item()) if raw_rewards_tensor.numel() > 0 else 0.0,
            'min_time': min_time,
            'avg_time': avg_time,
            'avg_advantage': rollout_adv_mean,
            'avg_abs_advantage': rollout_adv_abs_mean,
            'advantage_std': rollout_adv_std,
            'kl_divergence': avg_kl_div,
            'kl_coeff': effective_kl_coeff,
            'kl_active': bool(kl_active),
            'reward_phase': self.reward_fn.phase,
            'episode_reward': avg_reward,
            'episode_time': min_time,
            'learning_rate': 0.0,
            'reward_components': best_components,
            'reward_weights': getattr(self.reward_fn, 'weights', {}),
            'reward_details': batch_reward_details,
            'ppo_mb_update_count': 0,
            'ppo_ratio_mean': 1.0,
            'ppo_ratio_std': 0.0,
            'ppo_clip_fraction': 0.0,
        }
        stats.update(self.curriculum.status_dict())
        stats["curriculum_phase_just_switched"] = bool(switched)
        if self.lagrangian_controller is not None:
            stats.update(self.lagrangian_controller.status_dict())
        stats.update(self._constraint_rollout_metrics_dict(group_scoring_info, constraint_rules_total))
        stats.update(self._composite_metrics_from_reward_infos(all_reward_infos))
        stats.update(is_ratio_stats)
        stats.update(ref_rollout_constraint_stats)
        stats['source_name'] = self._current_source_name if self._current_source_name else 'single_source'
        stats['test_config_path'] = getattr(self, '_current_test_config_path', getattr(self.config, 'TEST_CONFIG_PATH', ''))
        stats['test_items_count'] = int(len(getattr(self.env, 'test_items', []) or []))

        if self.param_controller is not None:
            ctrl_out = self.param_controller.step(self.total_steps - 1, stats)
            self.param_controller.apply_to_trainer(self)
            stats.update(ctrl_out)

        self._record_sequence_rollout_if_enabled(
            stats, sequences, raw_rewards_tensor, execution_times, all_reward_infos
        )

        self.training_history['rewards'].append(avg_reward)
        self.training_history['advantages'].append(rollout_adv_mean)
        self.training_history['kl_divergences'].append(avg_kl_div)
        self.training_history['entropies'].append(0.0)
        self.training_history['best_times'].append(min_time)
        self.training_history['avg_times'].append(avg_time)
        self.training_history['episode_rewards'].append(avg_reward)
        self.training_history['episode_times'].append(avg_time)
        self.training_history['reward_components'].append(best_components)
        return stats

    def _record_sequence_rollout_if_enabled(
        self,
        stats: Dict,
        sequences,
        raw_rewards_tensor: torch.Tensor,
        execution_times: List,
        all_reward_infos: List,
    ) -> None:
        if self.sequence_recorder is None:
            return
        reward_list = raw_rewards_tensor.detach().cpu().tolist()
        self.sequence_recorder.record_rollout(
            self.total_steps,
            stats,
            sequences,
            reward_list,
            execution_times,
            all_reward_infos,
            env=self.env,
        )

    def _composite_metrics_from_reward_infos(
        self, reward_infos: List[Dict]
    ) -> Dict[str, float]:
        """从 reward_info 汇总复合总评分（仅日志 / TensorBoard）。"""
        total_scores: List[float] = []
        constraint_times: List[float] = []
        task_times: List[float] = []
        task_rewards: List[float] = []
        constraint_rewards: List[float] = []
        raw_rewards: List[float] = []
        for info in reward_infos or []:
            if not isinstance(info, dict) or not info.get('reward_from_composite_time'):
                continue
            ts = info.get('grpo_total_score')
            ct = info.get('constraint_time')
            tt = info.get('task_time')
            tr = info.get('task_reward')
            cr = info.get('constraint_reward')
            rw = info.get('reward')
            if ts is not None and np.isfinite(float(ts)):
                total_scores.append(float(ts))
            if ct is not None and np.isfinite(float(ct)):
                constraint_times.append(float(ct))
            if tt is not None and np.isfinite(float(tt)):
                task_times.append(float(tt))
            if tr is not None and np.isfinite(float(tr)):
                task_rewards.append(float(tr))
            if cr is not None and np.isfinite(float(cr)):
                constraint_rewards.append(float(cr))
            if rw is not None and np.isfinite(float(rw)):
                raw_rewards.append(float(rw))
        return {
            'grpo_total_score_mean': float(np.mean(total_scores)) if total_scores else 0.0,
            'grpo_constraint_time_mean': float(np.mean(constraint_times)) if constraint_times else 0.0,
            'grpo_task_time_mean': float(np.mean(task_times)) if task_times else 0.0,
            'grpo_task_reward_mean': float(np.mean(task_rewards)) if task_rewards else 0.0,
            'grpo_constraint_reward_mean': float(np.mean(constraint_rewards)) if constraint_rewards else 0.0,
            'grpo_raw_reward_mean': float(np.mean(raw_rewards)) if raw_rewards else 0.0,
        }

    def _constraint_rollout_metrics_dict(
        self, group_scoring_info: Optional[Dict], constraint_rules_total: int = 0
    ) -> Dict[str, float]:
        return constraint_rollout_metrics_dict(group_scoring_info, constraint_rules_total)

    def _summarize_constraint_rollout_from_infos(
        self,
        reward_infos: List[Dict],
        execution_times: List[float],
    ) -> Dict[str, Any]:
        return summarize_constraint_rollout_from_infos(
            reward_infos,
            execution_times,
            total_steps=self.total_steps,
            verbose=bool(getattr(self.config, "GRPO_VERBOSE_STEP_DIAGNOSTIC", True)),
            log_prefix="LightGSPO",
        )

    def _adapt_kl_coefficient(self, kl_divergence: float):
        """自适应调整KL系数（已废弃，改用基于性能差异的调整）"""
        old_kl_coeff = self.kl_coeff
        if kl_divergence > self.kl_target * 1.5:
            self.kl_coeff *= 1.1
        elif kl_divergence < self.kl_target * 0.5:
            self.kl_coeff *= 0.9
        self.kl_coeff = max(0.01, min(1.0, self.kl_coeff))
        
        # 🔍 调试信息：每次调整都记录（在调用处打印，这里只做调整）
    
    def _adjust_kl_coefficient_by_performance(self, policy_median_time: float) -> float:
        """
        基于策略网络与参考网络的性能差异动态调整KL系数（使用指数函数）
        
        Args:
            policy_median_time: 当前ep策略网络的中位数执行时间（组内测试时间的中位数）
            
        Returns:
            调整后的KL系数
        """
        if not getattr(self.config, 'KL_DYNAMIC_ADJUST_ENABLED', False):
            return self.base_kl_coeff

        # 检查参考网络是否已评估性能
        if not hasattr(self.reference_net, 'initial_performance') or \
           self.reference_net.initial_performance is None:
            # 如果参考网络性能未评估，使用基准值
            return self.base_kl_coeff
        
        ref_time = self.reference_net.initial_performance
        
        # 1. 计算性能差异比例（百分比形式）
        # 如果 policy_median_time > ref_time：性能差于参考网络（时间更长，差异为正）
        # 如果 policy_median_time < ref_time：性能优于参考网络（时间更短，差异为负）
        performance_diff_ratio = (policy_median_time - ref_time) / ref_time
        
        # 2. 将性能差异带入指数函数，计算调整比率
        # 使用指数函数可以产生更大的调整幅度
        # scale_factor 控制敏感度：值越大，调整幅度越大
        adjustment_ratio = np.exp(performance_diff_ratio * self.kl_exp_scale)
        
        # 3. GRPO_KL_COEFF 乘以调整比率，形成动态调整系数
        dynamic_kl_coeff = self.base_kl_coeff * adjustment_ratio
        
        # 4. 限制在合理范围内
        dynamic_kl_coeff = max(self.kl_min_coeff, min(self.kl_max_coeff, dynamic_kl_coeff))
        
        # 记录调整信息（每10步打印一次）
        if self.total_steps % 10 == 0 and getattr(
            self.config, "GRPO_VERBOSE_STEP_DIAGNOSTIC", True
        ):
            print(f"🔧 KL系数动态调整 (step {self.total_steps}):")
            print(f"   参考网络中位数时间: {ref_time:.4f}s")
            print(f"   策略网络中位数时间: {policy_median_time:.4f}s")
            print(f"   性能差异比例: {performance_diff_ratio*100:.2f}%")
            print(f"   指数调整比率: {adjustment_ratio:.4f} (scale_factor={self.kl_exp_scale})")
            print(f"   基准KL系数: {self.base_kl_coeff:.6f}")
            print(f"   动态KL系数: {dynamic_kl_coeff:.6f} = {self.base_kl_coeff:.6f} × {adjustment_ratio:.4f}")
            print(f"   调整原因: {'性能差于参考网络，增加约束' if performance_diff_ratio > 0 else '性能优于参考网络，减少约束'}")
        
        return dynamic_kl_coeff


def _format_importance_ratio_for_log(x: Optional[float]) -> str:
    """比值 exp(Δlog) 常极小；用 .3f 会误显示为 0.000。"""
    if x is None or x != x:
        return "—"
    fx = float(x)
    ax = abs(fx)
    if 1e-3 <= ax < 1e3:
        return f"{fx:.4f}"
    return f"{fx:.3e}"


def light_gspo_train(policy_net, env, config,
               universal_reward_fn: UniversalRewardFunction,
               num_steps: int = 2000, batch_size: int = 16, logger=None,
               pretrained_model_path=None, log_dir=None):
    """
    Light GSPO 训练流程
    
    Args:
        policy_net: 策略网络（从随机初始化开始）
        env: 环境实例
        config: 配置对象
        universal_reward_fn: 通用奖励函数（与REINFORCE完全相同）
        num_steps: 总训练步数
        batch_size: 批次大小（实际使用 group_size）
        logger: TensorBoard日志记录器
        pretrained_model_path: 预训练模型路径（用于初始化参考网络）
        
    Returns:
        训练后的策略网络和训练历史
    """
    print("\n" + "=" * 70)
    _algo = normalize_light_gspo_algorithm(getattr(config, "RL_ALGORITHM", "light_gspo"))
    _label = "Light GSPO"
    print(f"🚀 开始 {_label} 强化学习训练（对比实验）")
    print("=" * 70)
    
    effective_log_dir = log_dir
    if effective_log_dir is None and logger is not None:
        effective_log_dir = getattr(logger, "log_dir", None)
    sequence_recorder = None
    if bool(getattr(config, "SEQUENCE_SPACE_VIZ_ENABLED", True)) and effective_log_dir:
        from RL.sequence_space_viz import SequenceSpaceRecorder

        sequence_recorder = SequenceSpaceRecorder(
            effective_log_dir,
            config,
            enabled=True,
        )
        print(
            f"📊 序列空间可视化: 启用，输出至 "
            f"{sequence_recorder.out_dir}/"
        )

    # 创建Light GSPO训练器（传入预训练模型路径）
    _sync_light_gspo_config(config)
    trainer = LightGSPOTrainer(
        policy_net=policy_net,
        env=env,
        config=config,
        universal_reward_fn=universal_reward_fn,
        logger=logger,
        pretrained_model_path=pretrained_model_path,
        sequence_recorder=sequence_recorder,
    )
    if abs(float(trainer.entropy_coeff)) > 1e-12:
        print(
            f"   熵正则: 启用 β={trainer.entropy_coeff} "
            f"(L = L_pol - β·mean_i H̄_i)"
        )
    else:
        print("   熵正则: 关闭（baseline Light GSPO）")
    if log_dir is not None:
        trainer.log_dir = log_dir
    elif trainer.log_dir is None and logger is not None:
        trainer.log_dir = getattr(logger, "log_dir", None)

    plot_every = int(max(0, getattr(config, "GSC_PLOT_EVERY_N_STEPS", 100)))
    plot_enabled = bool(getattr(config, "GSC_PLOT_ENABLED", True))

    def _maybe_export_control_plot(train_step: int, *, final: bool = False) -> None:
        ctrl = trainer.param_controller
        if ctrl is None or not plot_enabled or not trainer.log_dir:
            return
        paths = ctrl.export_control_plot(trainer.log_dir, config, tag_suffix="")
        if paths is not None:
            print(f"📈 Light GSPO 参数控制图: {paths[1]}")
        if final:
            final_paths = ctrl.export_control_plot(
                trainer.log_dir, config, tag_suffix="final"
            )
            if final_paths is not None:
                print(f"📈 Light GSPO 参数控制图（最终）: {final_paths[1]}")
    
    # 创建优化器（与REINFORCE相同配置）
    initial_lr = getattr(config, 'GRPO_LR', getattr(config, 'FINE_TUNE_LR', 3e-4))
    optimizer = torch.optim.AdamW(
        policy_net.parameters(),
        lr=initial_lr,
        weight_decay=getattr(config, 'POLICY_WEIGHT_DECAY', 1e-5)
    )
    
    # 🆕 创建学习率调度器（退火机制）
    scheduler = None
    use_lr_scheduler = getattr(config, 'GRPO_USE_LR_SCHEDULER', True)
    if use_lr_scheduler:
        scheduler_type = getattr(config, 'GRPO_LR_SCHEDULER_TYPE', 'cosine')
        lr_min_ratio = getattr(config, 'GRPO_LR_MIN_RATIO', 0.01)
        min_lr = initial_lr * lr_min_ratio
        
        if scheduler_type == 'cosine':
            # 余弦退火：学习率从初始值平滑降低到最小值
            from torch.optim.lr_scheduler import CosineAnnealingLR
            scheduler = CosineAnnealingLR(
                optimizer,
                T_max=num_steps,  # 总步数
                eta_min=min_lr  # 最小学习率
            )
            print(f"✅ 使用余弦退火学习率调度器: {initial_lr:.6f} -> {min_lr:.6f}")
        elif scheduler_type == 'step':
            # 阶梯退火：每隔一定步数衰减一次
            from torch.optim.lr_scheduler import StepLR
            step_size = getattr(config, 'GRPO_LR_STEP_SIZE', 500)
            gamma = getattr(config, 'GRPO_LR_GAMMA', 0.5)
            scheduler = StepLR(
                optimizer,
                step_size=step_size,
                gamma=gamma
            )
            print(f"✅ 使用阶梯退火学习率调度器: 每{step_size}步衰减{gamma}倍")
        elif scheduler_type == 'exponential':
            # 指数退火：每步按固定比例衰减
            from torch.optim.lr_scheduler import ExponentialLR
            gamma = getattr(config, 'GRPO_LR_GAMMA', 0.9995)  # 默认每步衰减0.05%
            scheduler = ExponentialLR(
                optimizer,
                gamma=gamma
            )
            print(f"✅ 使用指数退火学习率调度器: 每步衰减{gamma:.4f}倍")
        else:
            print(f"⚠️ 未知的学习率调度器类型: {scheduler_type}，不使用调度器")
    else:
        print(f"ℹ️ 未启用学习率调度器，使用固定学习率: {initial_lr:.6f}")
    
    # 训练历史
    training_history = []
    
    # 训练循环
    print(f"\n🔄 开始训练（共 {num_steps} 步）...")
    if trainer.param_controller is not None:
        if trainer.log_dir and plot_enabled:
            sub = getattr(config, "GSC_PLOT_SUBDIR", "gsc_control")
            print(
                f"📐 稳定性调控: 每 {max(1, plot_every)} 步刷新控制图至 "
                f"{trainer.log_dir}/{sub}/"
            )
        else:
            print(
                "📐 稳定性调控: GSC control plot not written（无 log_dir 或 GSC_PLOT_ENABLED=False）"
            )
    progress_bar = tqdm(range(num_steps), desc="LightGSPO训练进度")
    from utils.training_step_timing import TrainingStepTimer

    step_timer = TrainingStepTimer()
    
    for step in progress_bar:
        step_timer.start()
        metrics = trainer.train_step(batch_size, optimizer)
        step_timer.annotate(metrics, step=step)
        training_history.append(metrics)

        if trainer.param_controller is not None and plot_enabled and plot_every > 0:
            if step % plot_every == 0 or step == num_steps - 1:
                _maybe_export_control_plot(step, final=(step == num_steps - 1))
        
        # 🆕 更新学习率调度器
        if scheduler is not None:
            scheduler.step()
            current_lr = optimizer.param_groups[0]['lr']
            metrics['learning_rate'] = current_lr
        else:
            metrics['learning_rate'] = initial_lr
        
        # 更新进度条（精简单行显示，避免重复）
        # 处理平均时间和最小时间的显示（处理无效值）
        avg_time = metrics.get('avg_time', float('inf'))
        min_time = metrics.get('min_time', float('inf'))
        avg_time_str = f"{avg_time:.2f}s" if avg_time < float('inf') else "N/A"
        min_time_str = f"{min_time:.2f}s" if min_time < float('inf') else "N/A"

        from RL.gsc_controller import group_size_terminal_display

        g_postfix, g_summary = group_size_terminal_display(trainer, metrics)

        # 精简显示：只显示最重要的指标
        progress_bar.set_postfix({
            'G': g_postfix,
            'Loss': f"{metrics['total_loss']:.3f}",
            'R': f"{metrics['avg_reward']:.2f}",
            'AvgT': avg_time_str,
            'MinT': min_time_str,
            'KL': f"{metrics['kl_coeff']:.4f}",
            'ViolTol': (
                f"{int(metrics.get('constraint_violation_tolerance', 0))}/"
                f"{int(metrics.get('constraint_rules_total', 0))}"
            ),
            'Feas': f"{metrics.get('constraint_feasible_ratio', 0.0):.2f}",
            'ISμ': (
                _format_importance_ratio_for_log(float(metrics['importance_ratio_mean']))
                if metrics.get('importance_ratio_mean') is not None
                and metrics.get('importance_ratio_mean') == metrics.get('importance_ratio_mean')
                else '—'
            ),
        })

        # 🆕 每步输出结构化日志（不被tqdm覆盖），便于核对多数据源是否切换
        if bool(getattr(config, 'GRPO_STEP_SUMMARY_LOG_ENABLED', True)):
            src = metrics.get('source_name', 'unknown')
            cfg_path = metrics.get('test_config_path', '')
            n_items = metrics.get('test_items_count', 0)
            ppo_u = int(metrics.get('ppo_mb_update_count', 0))
            ppo_r = float(metrics.get('ppo_ratio_mean', 0.0))
            ppo_c = float(metrics.get('ppo_clip_fraction', 0.0))
            c_tol = float(metrics.get('constraint_feasible_ratio', 0.0))
            c_strict = float(metrics.get('constraint_strict_feasible_ratio', 0.0))
            c_vavg = float(metrics.get('constraint_avg_violation_count', 0.0))
            c_tol_n = int(metrics.get('constraint_violation_tolerance', 0))
            rules_tot = int(metrics.get('constraint_rules_total', 0))
            is_mu = metrics.get('importance_ratio_mean')
            is_dlog = metrics.get('importance_log_prob_delta_mean')
            if is_mu is not None and is_mu == is_mu:
                is_mu_s = f" ISrμ={_format_importance_ratio_for_log(float(is_mu))}"
                if is_dlog is not None and is_dlog == is_dlog:
                    is_mu_s += f" Δlog={float(is_dlog):.3f}"
            else:
                is_mu_s = ""
            ref_feas = metrics.get('ref_rollout_constraint_feasible_ratio')
            ref_feas_s = (
                f" RefRollFeasTol={float(ref_feas):.2%}"
                if ref_feas is not None and ref_feas == ref_feas
                else ""
            )
            tot_sc = metrics.get('grpo_total_score_mean')
            ctim = metrics.get('grpo_constraint_time_mean')
            composite_s = ""
            if tot_sc is not None and tot_sc == tot_sc:
                composite_s = f" TotScoreμ={float(tot_sc):.2f}"
                if ctim is not None and ctim == ctim:
                    composite_s += f" ConstrTμ={float(ctim):.2f}"
            progress_bar.write(
                f"[LightGSPO][StepSummary] step={step} source={src} "
                f"cfg={cfg_path} items={n_items} "
                f"AvgT={avg_time_str} MinT={min_time_str} "
                f"R={metrics.get('avg_reward', float('nan')):.2f} "
                f"{g_summary} "
                f"Curr={metrics.get('curriculum_phase_label', '—')} "
                f"KL={metrics.get('kl_coeff', float('nan')):.4f} "
                f"ConstrFeasTol={c_tol:.2%} ConstrStrict0={c_strict:.2%} "
                f"AvgViol={c_vavg:.3f} violtol={c_tol_n}/{rules_tot}"
                f"{is_mu_s}{ref_feas_s}{composite_s}"
            )
        
        # 记录到TensorBoard
        if logger is not None:
            logger.add_scalar('LightGSPO/TotalLoss', metrics['total_loss'], step)
            logger.add_scalar('LightGSPO/PolicyLoss', metrics['policy_loss'], step)
            logger.add_scalar('LightGSPO/KLLoss', metrics['kl_loss'], step)
            logger.add_scalar('LightGSPO/RawKLLoss', metrics.get('raw_kl_loss', 0.0), step)
            logger.add_scalar('LightGSPO/EntropyLoss', metrics['entropy_loss'], step)
            if 'mean_entropy' in metrics:
                logger.add_scalar('LightGSPO/MeanEntropy', metrics['mean_entropy'], step)
            if 'entropy_coeff' in metrics:
                logger.add_scalar('LightGSPO/EntropyCoeff', metrics['entropy_coeff'], step)
            logger.add_scalar('LightGSPO/AvgReward', metrics['avg_reward'], step)
            logger.add_scalar('LightGSPO/AvgAdvantage', metrics['avg_advantage'], step)
            logger.add_scalar('LightGSPO/AvgAbsAdvantage', metrics.get('avg_abs_advantage', 0.0), step)
            logger.add_scalar('LightGSPO/AdvantageStd', metrics.get('advantage_std', 0.0), step)
            logger.add_scalar('LightGSPO/KLDivergence', metrics['kl_divergence'], step)
            logger.add_scalar('LightGSPO/KLCoeff', metrics['kl_coeff'], step)
            _cdr = metrics.get('curriculum_reward_dr_mean')
            if _cdr is not None and _cdr == _cdr:
                logger.add_scalar('LightGSPO/CurriculumRewardDrMean', float(_cdr), step)
            _cgap = metrics.get('curriculum_baseline_gap_ratio')
            if _cgap is not None and _cgap == _cgap:
                logger.add_scalar('LightGSPO/CurriculumBaselineGap', float(_cgap), step)
            logger.add_scalar(
                'LightGSPO/CurriculumConstraintScale',
                float(metrics.get('curriculum_constraint_scale', 1.0)),
                step,
            )
            _cphase = metrics.get('curriculum_phase')
            if _cphase == 'time_only':
                logger.add_scalar('LightGSPO/CurriculumPhase', 0.0, step)
            elif _cphase == 'full':
                logger.add_scalar('LightGSPO/CurriculumPhase', 1.0, step)
            for _tb_key, _m_key in (
                ('LightGSPO/ImportanceRatioMean', 'importance_ratio_mean'),
                ('LightGSPO/ImportanceRatioStd', 'importance_ratio_std'),
                ('LightGSPO/ImportanceRatioMin', 'importance_ratio_min'),
                ('LightGSPO/ImportanceRatioMax', 'importance_ratio_max'),
                ('LightGSPO/ImportanceLogProbDeltaMean', 'importance_log_prob_delta_mean'),
            ):
                _v = metrics.get(_m_key)
                if _v is not None and _v == _v:
                    logger.add_scalar(_tb_key, float(_v), step)
            for _tb_key, _m_key in (
                ('Constraint/RefRolloutFeasibleRatioTol', 'ref_rollout_constraint_feasible_ratio'),
                ('Constraint/RefRolloutFeasibleCount', 'ref_rollout_constraint_feasible_count'),
                ('Constraint/RefRolloutStrictFeasibleRatio', 'ref_rollout_constraint_strict_feasible_ratio'),
                ('Constraint/RefRolloutAvgViolationCount', 'ref_rollout_constraint_avg_violation_count'),
            ):
                _v = metrics.get(_m_key)
                if _v is not None and _v == _v:
                    logger.add_scalar(_tb_key, float(_v), step)
            if metrics.get('grpo_total_score_mean') is not None:
                logger.add_scalar(
                    'LightGSPO/CompositeTotalScoreMean',
                    float(metrics.get('grpo_total_score_mean', 0.0)),
                    step,
                )
            if metrics.get('grpo_constraint_time_mean') is not None:
                logger.add_scalar(
                    'LightGSPO/CompositeConstraintTimeMean',
                    float(metrics.get('grpo_constraint_time_mean', 0.0)),
                    step,
                )
            logger.add_scalar('Constraint/FeasibleRatioTol', metrics.get('constraint_feasible_ratio', 0.0), step)
            logger.add_scalar('Constraint/FeasibleCount', metrics.get('constraint_feasible_count', 0.0), step)
            logger.add_scalar('Constraint/StrictFeasibleRatio', metrics.get('constraint_strict_feasible_ratio', 0.0), step)
            logger.add_scalar('Constraint/AvgViolationCount', metrics.get('constraint_avg_violation_count', 0.0), step)
            logger.add_scalar('Constraint/ViolationTolerance', metrics.get('constraint_violation_tolerance', 0.0), step)
            logger.add_scalar('Constraint/RulesTotal', metrics.get('constraint_rules_total', 0.0), step)

            # 🆕 记录性能指标（修复：直接使用metrics中的值）
            # 处理无效时间（float('inf')）的情况
            min_time = metrics.get('min_time', float('inf'))
            avg_time = metrics.get('avg_time', float('inf'))
            
            # 只记录有效的时间值
            if min_time < float('inf'):
                logger.add_scalar('Performance/BatchBestTime', min_time, step)  # 🔧 修复：每个ep的最佳时间
            if avg_time < float('inf'):
                logger.add_scalar('Performance/BatchAvgTime', avg_time, step)  # 🆕 每个ep的平均时间
            
            # 🆕 记录奖励详细信息（与REINFORCE兼容）
            if 'reward_details' in metrics and metrics['reward_details'] is not None:
                details = metrics['reward_details']
                reward_type = details.get('reward_type', 'universal')
                
                # 🔧 修复：记录batch级别的统计信息
                logger.add_scalar('Reward/BatchAvgReward', details.get('batch_avg_reward', 0.0), step)
                logger.add_scalar('Performance/BatchAvgTime', details.get('batch_avg_time', 0.0), step)
                logger.add_scalar('Performance/BatchBestTime', details.get('batch_best_time', 0.0), step)
                logger.add_scalar('Performance/BatchWorstTime', details.get('batch_worst_time', 0.0), step)
                
                # 🆕 根据奖励函数类型记录不同的详细信息（与REINFORCE相同）
                if reward_type == 'universal':
                    # 通用奖励函数的记录
                    components = details.get('components', {})
                    logger.add_scalar('Reward/Absolute', components.get('absolute', 0.0), step)
                    logger.add_scalar('Reward/Relative', components.get('relative', 0.0), step)
                    logger.add_scalar('Reward/Breakthrough', components.get('breakthrough', 0.0), step)
                    logger.add_scalar('Reward/Consistency', components.get('consistency', 0.0), step)
                    logger.add_scalar('Reward/Baseline', details.get('baseline', 0.0) or 0.0, step)
                    logger.add_scalar('Reward/BestTime', details.get('best_time', 0.0) or 0.0, step)
                    logger.add_scalar('Reward/RewardScale', details.get('reward_scale', 1.0), step)
                    logger.add_scalar('Reward/Phase', {'exploration': 0, 'optimization': 1, 'refinement': 2}.get(details.get('phase', 'exploration'), 0), step)
                elif reward_type == 'single_sequence':
                    # 单序列奖励函数的记录（向后兼容）
                    logger.add_scalar('Reward/Absolute', details.get('avg_absolute', 0.0), step)
                    logger.add_scalar('Reward/Relative', details.get('avg_relative', 0.0), step)
                    logger.add_scalar('Reward/Breakthrough', details.get('avg_breakthrough', 0.0), step)
    
    if trainer.param_controller is not None:
        final_step = len(training_history) - 1 if training_history else max(0, num_steps - 1)
        _maybe_export_control_plot(final_step, final=True)

    control_dash_paths = []
    if trainer.log_dir and bool(
        getattr(
            config,
            "LIGHT_GSPO_GSC_ENABLED",
            getattr(config, "GSC_ENABLED", False),
        )
    ):
        from RL.sequence_space_viz import finalize_cusum_control_dashboard

        control_dash_paths = finalize_cusum_control_dashboard(
            trainer.log_dir,
            config,
            training_history,
            algorithm="light_gspo",
        )

    print("\n✅ Light GSPO 训练完成")
    if trainer.param_controller is not None and trainer.log_dir:
        sub = str(getattr(config, "GSC_PLOT_SUBDIR", "gsc_control"))
        print(f"\n📐 GSC control plot directory: {os.path.join(trainer.log_dir, sub)}/")
    if control_dash_paths:
        for p in control_dash_paths:
            print(f"   - {p}")

    viz_paths: List[str] = []
    if sequence_recorder is not None:
        from RL.sequence_space_viz import finalize_sequence_space_viz

        viz_paths = finalize_sequence_space_viz(
            sequence_recorder,
            env,
            algorithm="light_gspo",
        )
        if viz_paths:
            print("\n📊 Sequence-space figures saved (English):")
            for p in viz_paths:
                print(f"   - {p}")
    
    return policy_net, training_history

