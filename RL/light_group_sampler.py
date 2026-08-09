"""
Light GSPO 专用组采样器。

log π：generate_sequence 直出联合 log_prob，不做 PPO 回放对齐（_replay_aligned_old_log_probs）。
行为基于根目录 legacy group_sampler.py，配置读 LIGHT_GSPO_* → GSPO_* → GRPO_*。
"""


import torch
import numpy as np
import copy
from typing import List, Tuple, Optional
from torch_geometric.data import Batch

from utils.transformer_fixed import (
    TRANSFORMER_COMPLETE_RESAMPLE_MAX_TRIES,
    TRANSFORMER_MASK_ALIGN_REINFORCE,
    TRANSFORMER_RESAMPLE_UNTIL_COMPLETE,
)
from utils.train_constraint_mode import rollout_constraint_mask_kwargs


def _light_sampler_cfg(config, name, default=None):
    for prefix in ('LIGHT_GSPO', 'GSPO', 'GRPO'):
        key = f'{prefix}_{name}'
        if hasattr(config, key):
            return getattr(config, key)
    return default

class LightGroupSequenceSampler:
    """
    生成一组多样性序列，与现有环境完全兼容
    🆕 优化：支持同步计算参考网络log_probs，共享环境状态
    """
    
    def __init__(self, policy_net, config, reference_net=None):
        self.policy_net = policy_net
        self.config = config  # 🔧 修复：保存config引用，用于重置环境
        self.reference_net = reference_net  # 🆕 添加参考网络引用
        self.group_size = int(_light_sampler_cfg(config, 'GROUP_SIZE', 4))
        self.device = config.DEVICE
        
        # 多样性增强参数
        self.temperature_range = list(_light_sampler_cfg(config, 'TEMPERATURE_RANGE', [0.5, 1.5]))
        self.use_dynamic_graph = getattr(config, 'USE_DYNAMIC_GRAPH', True)
        # 采样/回放 log_prob：固定为 eval 下计算，避免 dropout 导致 old/new 不一致（不读 config）
        
        print(f"✅ LightGroupSequenceSampler初始化: group_size={self.group_size}")
        if reference_net is not None:
            print(f"   🆕 已启用参考网络同步计算优化")

    def _rollout_constraint_mask_kwargs(self) -> dict:
        return rollout_constraint_mask_kwargs(self.config)

    def _light_ref_hard_mask_sampling_enabled(self) -> bool:
        """Light GSPO：参考硬掩码采样 τ + 当前策略软约束评估 log π。"""
        from utils.train_constraint_mode import train_env_constraints_enabled

        return (
            bool(_light_sampler_cfg(self.config, 'REF_HARD_MASK_SAMPLING', False))
            and str(getattr(self.config, 'DECODER_TYPE', '')).lower() == 'pointer'
            and self.reference_net is not None
            and train_env_constraints_enabled(self.config)
        )
    
    def sample_group_sequences(self, state, env=None, batch_size=None,
                               return_ref_log_probs=False, use_parallel=False,
                               greedy=False, return_rollout_cache=False,
                               temperature_range=None):
        """
        生成一组K个序列
        🆕 优化：支持同步计算参考网络log_probs，共享环境状态
        🆕 优化：支持并行生成（use_parallel=True）
        🆕 优化：支持greedy策略（greedy=True）
        
        🔧 修复：每次推理完成都要重新更新环境，确保图数据干净
        这是关键修复：确保每次推理都使用干净的环境状态，避免图数据污染导致的NaN问题
        
        Args:
            state: 当前状态（Data对象）
            env: 环境对象（用于动态图，可选）
            batch_size: 组大小（默认使用self.group_size）
            return_ref_log_probs: 是否返回参考网络log_probs（如果reference_net不为None）
            use_parallel: 是否使用并行生成（需要环境支持）
            greedy: 是否使用贪心策略（默认False）
            
        Returns:
            sequences: 序列列表
            log_probs_list: 每个序列的对数概率列表（策略网络）
            seq_probs: 序列概率张量
            ref_log_probs: 参考网络log_probs（如果return_ref_log_probs=True）[group_size]，否则None
        """
        if batch_size is None:
            batch_size = self.group_size
        tr = temperature_range if temperature_range is not None else self.temperature_range
        temp_lo, temp_hi = float(tr[0]), float(tr[1])
        if temp_lo > temp_hi:
            temp_lo, temp_hi = temp_hi, temp_lo

        # 参考硬掩码逐步采样与策略软 logits 无法安全并行（环境/掩码步进需一致）
        if use_parallel and self._light_ref_hard_mask_sampling_enabled():
            use_parallel = False
        
        # 🆕 优化：如果启用并行且环境支持，使用并行生成
        if use_parallel and env is not None:
            return self.sample_group_sequences_parallel(
                state, env, batch_size, return_ref_log_probs, greedy=greedy,
                return_rollout_cache=return_rollout_cache
            )
        
        sequences = []
        all_log_probs = []
        all_sequence_probs = []
        all_ref_log_probs = [] if return_ref_log_probs and self.reference_net is not None else None  # 🆕 参考网络log_probs
        rollout_cache = []
        
        # 🔧 修复：保存配置路径，避免重复读取
        test_config_path = getattr(self.config, 'TEST_CONFIG_PATH', None)
        
        # 辅助函数：完整重置环境并获取新的state_batch
        def _get_fresh_state_batch():
            """获取重置后的环境状态（完整重置，确保图数据干净）"""
            if env is not None and hasattr(env, 'reset'):
                try:
                    # 🔧 修复：使用skip_shuffle_check=True，避免每次生成序列时重新shuffle
                    # 这确保组内所有序列使用相同的test_items映射
                    fresh_state = env.reset(test_config_path=test_config_path, skip_shuffle_check=True)
                    if fresh_state is not None:
                        return Batch.from_data_list([fresh_state]).to(self.device)
                    else:
                        # 如果reset返回None，使用传入的state
                        if not isinstance(state, Batch):
                            return Batch.from_data_list([state]).to(self.device)
                        else:
                            return state.to(self.device)
                except Exception as e:
                    # 🔧 修复：如果reset失败，尝试轻量级重置
                    print(f"⚠️ 环境完整重置失败: {e}，尝试轻量级重置")
                    try:
                        if hasattr(env, 'completed_tests'):
                            env.completed_tests = []
                        if hasattr(env, 'current_time'):
                            env.current_time = 0.0
                        if hasattr(env, 'total_test_time'):
                            env.total_test_time = 0.0
                        fresh_state = env.get_state()
                        if fresh_state is not None:
                            return Batch.from_data_list([fresh_state]).to(self.device)
                    except Exception as e2:
                        print(f"⚠️ 轻量级重置也失败: {e2}，使用初始状态")
            
            # 如果reset返回None或没有环境对象，使用传入的state
            if not isinstance(state, Batch):
                return Batch.from_data_list([state]).to(self.device)
            else:
                return state.to(self.device)
        
        # 策略1：确定性生成（最佳序列）
        # 🔧 修复：每次生成前重置环境
        # 🆕 优化：支持greedy策略（在精炼阶段使用）
        state_batch = _get_fresh_state_batch()
        # 🆕 优化：同步计算策略网络和参考网络的log_probs
        result = self._generate_sequence(
            state_batch, env, temperature=1.0, greedy=greedy,
            compute_ref_log_prob=return_ref_log_probs and self.reference_net is not None,
        )
        
        if return_ref_log_probs and self.reference_net is not None:
            greedy_seq, greedy_log_probs, greedy_seq_probs, greedy_ref_log_prob, greedy_token_log_probs = result
            if all_ref_log_probs is not None:
                all_ref_log_probs.append(greedy_ref_log_prob)
        else:
            greedy_seq, greedy_log_probs, greedy_seq_probs, greedy_token_log_probs = result
        
        # 转换为列表格式
        seq_list = self._tensor_to_list(greedy_seq)
        # 🔧 修复：_generate_sequence现在返回标量，不需要再sum
        log_probs_sum = greedy_log_probs if isinstance(greedy_log_probs, torch.Tensor) and greedy_log_probs.dim() == 0 else greedy_log_probs
        seq_prob = greedy_seq_probs if isinstance(greedy_seq_probs, torch.Tensor) and greedy_seq_probs.dim() == 0 else greedy_seq_probs
        
        sequences.append(seq_list)
        all_log_probs.append(log_probs_sum)
        all_sequence_probs.append(seq_prob)
        rollout_cache.append({
            'old_step_log_probs': greedy_token_log_probs.detach().reshape(-1),
            'temperature': torch.tensor(1.0, dtype=torch.float32, device=self.device),
        })
        
        # 策略2：多样化温度采样
        num_temp_samples = batch_size - 1
        if num_temp_samples > 0:
            temperatures = np.linspace(temp_lo, temp_hi, num_temp_samples)
            
            for idx, temp in enumerate(temperatures):
                # 🔧 修复：每次生成前重置环境
                state_batch = _get_fresh_state_batch()
                # 🆕 优化：同步计算策略网络和参考网络的log_probs
                result = self._generate_sequence(
                    state_batch, env, temperature=temp, greedy=greedy,
                    compute_ref_log_prob=return_ref_log_probs and self.reference_net is not None,
                )
                
                if return_ref_log_probs and self.reference_net is not None:
                    seq, log_probs, seq_probs, ref_log_prob, token_log_probs = result
                else:
                    seq, log_probs, seq_probs, token_log_probs = result
                    ref_log_prob = None
                
                seq_list = self._tensor_to_list(seq)
                # 🔧 修复：_generate_sequence现在返回标量，不需要再sum
                log_probs_sum = log_probs if isinstance(log_probs, torch.Tensor) and log_probs.dim() == 0 else log_probs
                seq_prob = seq_probs if isinstance(seq_probs, torch.Tensor) and seq_probs.dim() == 0 else seq_probs
                
                # 检查序列是否重复
                if not self._is_duplicate_sequence(seq_list, sequences):
                    sequences.append(seq_list)
                    all_log_probs.append(log_probs_sum)
                    all_sequence_probs.append(seq_prob)
                    if all_ref_log_probs is not None and ref_log_prob is not None:
                        all_ref_log_probs.append(ref_log_prob)
                    rollout_cache.append({
                        'old_step_log_probs': token_log_probs.detach().reshape(-1),
                        'temperature': torch.tensor(float(temp), dtype=torch.float32, device=self.device),
                    })
                else:
                    # 如果重复，使用更高温度重新生成（也要重置环境）
                    state_batch = _get_fresh_state_batch()
                    result = self._generate_sequence(
                        state_batch, env, temperature=temp*1.5, greedy=greedy,
                        compute_ref_log_prob=return_ref_log_probs and self.reference_net is not None,
                    )
                    
                    if return_ref_log_probs and self.reference_net is not None:
                        seq, log_probs, seq_probs, ref_log_prob, token_log_probs = result
                    else:
                        seq, log_probs, seq_probs, token_log_probs = result
                        ref_log_prob = None
                    
                    seq_list = self._tensor_to_list(seq)
                    # 🔧 修复：_generate_sequence现在返回标量，不需要再sum
                    log_probs_sum = log_probs if isinstance(log_probs, torch.Tensor) and log_probs.dim() == 0 else log_probs
                    seq_prob = seq_probs if isinstance(seq_probs, torch.Tensor) and seq_probs.dim() == 0 else seq_probs
                    sequences.append(seq_list)
                    all_log_probs.append(log_probs_sum)
                    all_sequence_probs.append(seq_prob)
                    if all_ref_log_probs is not None and ref_log_prob is not None:
                        all_ref_log_probs.append(ref_log_prob)
                    rollout_cache.append({
                        'old_step_log_probs': token_log_probs.detach().reshape(-1),
                        'temperature': torch.tensor(float(temp * 1.5), dtype=torch.float32, device=self.device),
                    })
        
        # 确保返回指定数量的序列
        while len(sequences) < batch_size:
            # 🔧 修复：每次生成前重置环境
            state_batch = _get_fresh_state_batch()
            temp = np.random.uniform(temp_lo, temp_hi)
            # 🆕 优化：同步计算策略网络和参考网络的log_probs
            result = self._generate_sequence(
                state_batch, env, temperature=temp, greedy=greedy,
                compute_ref_log_prob=return_ref_log_probs and self.reference_net is not None,
            )
            
            if return_ref_log_probs and self.reference_net is not None:
                seq, log_probs, seq_probs, ref_log_prob, token_log_probs = result
                if all_ref_log_probs is not None:
                    all_ref_log_probs.append(ref_log_prob)
            else:
                seq, log_probs, seq_probs, token_log_probs = result
            
            seq_list = self._tensor_to_list(seq)
            # 🔧 修复：_generate_sequence现在返回标量，不需要再sum
            log_probs_sum = log_probs if isinstance(log_probs, torch.Tensor) and log_probs.dim() == 0 else log_probs
            seq_prob = seq_probs if isinstance(seq_probs, torch.Tensor) and seq_probs.dim() == 0 else seq_probs
            sequences.append(seq_list)
            all_log_probs.append(log_probs_sum)
            all_sequence_probs.append(seq_prob)
            rollout_cache.append({
                'old_step_log_probs': token_log_probs.detach().reshape(-1),
                'temperature': torch.tensor(float(temp), dtype=torch.float32, device=self.device),
            })
        
        # 转换为tensor
        seq_probs_tensor = torch.stack(all_sequence_probs)
        
        # 🆕 返回参考网络log_probs（如果计算了）
        if return_ref_log_probs and self.reference_net is not None and all_ref_log_probs is not None:
            if len(all_ref_log_probs) != len(sequences):
                raise RuntimeError(
                    f"LightGroupSequenceSampler: ref_log_probs 条数 ({len(all_ref_log_probs)}) "
                    f"与 sequences ({len(sequences)}) 不一致"
                )
            ref_log_probs_tensor = torch.stack(all_ref_log_probs)  # [group_size]
            if return_rollout_cache:
                return sequences, all_log_probs, seq_probs_tensor, ref_log_probs_tensor, rollout_cache
            return sequences, all_log_probs, seq_probs_tensor, ref_log_probs_tensor
        else:
            if return_rollout_cache:
                return sequences, all_log_probs, seq_probs_tensor, None, rollout_cache
            return sequences, all_log_probs, seq_probs_tensor, None

    @staticmethod
    def _is_complete_permutation_list(seq_list, n: int) -> bool:
        """与 Transformer 完整性一致：长度 n、无重复、下标均在 [0, n)。"""
        if n <= 0:
            return True
        if not isinstance(seq_list, list):
            return False
        valid = [int(x) for x in seq_list if isinstance(x, (int, float)) and 0 <= int(x) < n]
        return len(valid) == n and len(set(valid)) == n

    def _transformer_complete_resample_enabled(self) -> bool:
        return (
            str(getattr(self.config, 'DECODER_TYPE', '')).lower() == 'transformer'
            and TRANSFORMER_RESAMPLE_UNTIL_COMPLETE
        )
    
    def _generate_sequence(self, state_batch, env, temperature=1.0, greedy=False, 
                          compute_ref_log_prob=False):
        """
        生成序列并计算log_probs
        🆕 优化：支持同步计算参考网络log_probs，共享环境状态
        🔧 修复：步骤级别同步 - 策略网络和参考网络在每个步骤同步执行
        
        Args:
            state_batch: 状态批次
            env: 环境对象
            temperature: 温度参数
            greedy: 是否贪心
            compute_ref_log_prob: 是否同时计算参考网络log_prob
            
        Returns:
            如果compute_ref_log_prob=True: (sequence, log_prob, seq_prob, ref_log_prob, token_log_probs)
            否则: (sequence, log_prob, seq_prob, token_log_probs)
        """
        max_tries = int(TRANSFORMER_COMPLETE_RESAMPLE_MAX_TRIES)
        tr_retry = self._transformer_complete_resample_enabled() and env is not None
        test_config_path = getattr(self.config, 'TEST_CONFIG_PATH', None)
        current_state = state_batch
        last_sync = None
        last_plain = None

        for attempt in range(max_tries):
            sync_eligible = (
                self.reference_net is not None
                and self.use_dynamic_graph
                and env is not None
                and (compute_ref_log_prob or self._light_ref_hard_mask_sampling_enabled())
            )
            if sync_eligible:
                last_sync = self._generate_sequence_with_sync_ref(
                    current_state, env, temperature, greedy
                )
                seq_list = self._tensor_to_list(last_sync[0])
                n = len(env.test_items)
                if (
                    not tr_retry
                    or LightGroupSequenceSampler._is_complete_permutation_list(seq_list, n)
                    or attempt >= max_tries - 1
                ):
                    return last_sync
            elif (
                self._light_ref_hard_mask_sampling_enabled()
                and self.reference_net is not None
                and env is not None
            ):
                last_plain = self._generate_sequence_ref_hard_mask_static(
                    current_state, env, temperature, greedy, compute_ref_log_prob
                )
                seq_list = self._tensor_to_list(last_plain[0])
                n = len(env.test_items)
                if (
                    not tr_retry
                    or LightGroupSequenceSampler._is_complete_permutation_list(seq_list, n)
                    or attempt >= max_tries - 1
                ):
                    return last_plain
            else:
                self.policy_net.eval()
                self.policy_net._require_grad = True
                sequence, log_probs, _ = self.policy_net.generate_sequence(
                    current_state,
                    temperature=temperature,
                    greedy=greedy,
                    env=env if self.use_dynamic_graph else None,
                    update_state_dynamically=self.use_dynamic_graph,
                    **self._rollout_constraint_mask_kwargs(),
                )
                if hasattr(self.policy_net, '_require_grad'):
                    delattr(self.policy_net, '_require_grad')
                if sequence.dim() == 1:
                    sequence_tensor = sequence.unsqueeze(0).to(self.device)
                elif sequence.dim() == 2 and sequence.shape[0] > 1:
                    sequence_tensor = sequence[:1].to(self.device)
                else:
                    sequence_tensor = sequence.to(self.device)
                if log_probs.dim() == 1:
                    log_probs = log_probs.unsqueeze(0)
                token_log_probs = log_probs[0].reshape(-1).detach()
                seq_log_prob = log_probs.sum(dim=1)
                if seq_log_prob.dim() > 0:
                    seq_log_prob = seq_log_prob[0]
                seq_list = self._tensor_to_list(sequence_tensor)
                if compute_ref_log_prob and self.reference_net is not None:
                    ref_tensor = self.reference_net.get_sequence_log_probs(
                        [seq_list], current_state, env
                    )
                    ref_seq_log_prob = ref_tensor[0]
                    last_plain = (
                        sequence_tensor,
                        seq_log_prob,
                        seq_log_prob,
                        ref_seq_log_prob,
                        token_log_probs,
                    )
                else:
                    last_plain = (sequence_tensor, seq_log_prob, seq_log_prob, token_log_probs)
                n = len(env.test_items) if env is not None else 0
                if (
                    not tr_retry
                    or n <= 0
                    or LightGroupSequenceSampler._is_complete_permutation_list(seq_list, n)
                    or attempt >= max_tries - 1
                ):
                    return last_plain

            if not tr_retry:
                break
            try:
                fresh = env.reset(test_config_path=test_config_path, skip_shuffle_check=True)
            except Exception:
                fresh = None
            if fresh is not None:
                current_state = Batch.from_data_list([fresh]).to(self.device)
            else:
                current_state = state_batch.to(self.device) if hasattr(state_batch, 'to') else state_batch

        if last_sync is not None:
            return last_sync
        if last_plain is not None:
            return last_plain
        raise RuntimeError('LightGroupSequenceSampler._generate_sequence: 无可用生成结果')

    def _generate_sequence_ref_hard_mask_static(
        self, state_batch, env, temperature: float, greedy: bool, compute_ref_log_prob: bool
    ):
        """
        非动态图下的回退：参考网络硬掩码生成整段 τ，再在干净环境上分别重算策略软 / 参考硬 log prob。
        """
        device = self.device
        test_config_path = getattr(self.config, 'TEST_CONFIG_PATH', None)
        ref_net = self.reference_net.reference_net
        ref_net.eval()
        self.policy_net.eval()
        self.policy_net._require_grad = True

        fresh = env.reset(test_config_path=test_config_path, skip_shuffle_check=True)
        if fresh is None:
            raise RuntimeError('_generate_sequence_ref_hard_mask_static: env.reset 返回 None')
        state_b = Batch.from_data_list([fresh]).to(device)

        with torch.no_grad():
            sequence, _, _ = ref_net.generate_sequence(
                state_b,
                temperature=temperature,
                greedy=greedy,
                env=env,
                update_state_dynamically=True,
                require_grad=False,
                apply_data_constraint_mask=True,
            )

        fresh2 = env.reset(test_config_path=test_config_path, skip_shuffle_check=True)
        if fresh2 is None:
            raise RuntimeError('_generate_sequence_ref_hard_mask_static: 二次 reset 返回 None')
        state_b2 = Batch.from_data_list([fresh2]).to(device)

        if sequence.dim() == 1:
            sequence_tensor = sequence.unsqueeze(0).to(device)
        elif sequence.dim() == 2 and sequence.shape[0] > 1:
            sequence_tensor = sequence[:1].to(device)
        else:
            sequence_tensor = sequence.to(device)

        seq_mat = self.policy_net.compute_sequence_log_prob(
            state_b2,
            sequence_tensor,
            normalize=False,
            env=env,
            update_state_dynamically=True,
            temperature=float(temperature),
            apply_data_constraint_mask=False,
        )
        seq_log_prob = seq_mat.sum(dim=1)[0]

        fresh3 = env.reset(test_config_path=test_config_path, skip_shuffle_check=True)
        if fresh3 is None:
            raise RuntimeError('_generate_sequence_ref_hard_mask_static: 三次 reset 返回 None')
        state_b3 = Batch.from_data_list([fresh3]).to(device)
        with torch.no_grad():
            ref_mat = ref_net.compute_sequence_log_prob(
                state_b3,
                sequence_tensor,
                normalize=False,
                env=env,
                update_state_dynamically=True,
                temperature=float(temperature),
                apply_data_constraint_mask=True,
            )
        ref_seq_log_prob = ref_mat.sum(dim=1)[0]
        token_log_probs = ref_mat[0].reshape(-1).detach()

        if hasattr(self.policy_net, '_require_grad'):
            delattr(self.policy_net, '_require_grad')

        if compute_ref_log_prob and self.reference_net is not None:
            return (
                sequence_tensor,
                seq_log_prob,
                seq_log_prob,
                ref_seq_log_prob,
                token_log_probs,
            )
        return (sequence_tensor, seq_log_prob, seq_log_prob, token_log_probs)
    
    def _generate_sequence_with_sync_ref(self, state_batch, env, temperature=1.0, greedy=False):
        """
        步骤级别的同步生成：策略网络和参考网络在每个步骤同步执行
        1. 策略网络生成一个动作
        2. 延迟环境更新
        3. 参考网络使用当前环境状态计算该动作的log_prob
        4. 更新环境状态
        5. 重复直到序列生成完成
        """
        import torch.nn.functional as F
        
        # 获取生成器
        generator = self.policy_net.generator
        device = self.device
        
        # 初始化
        current_data = state_batch
        if isinstance(current_data, Batch) and (not hasattr(current_data, 'batch') or current_data.batch is None):
            # 如果是单个图，添加batch索引
            current_data.batch = torch.zeros(current_data.x.size(0), dtype=torch.long, device=device)
        
        sequences = []
        log_probs_list = []
        ref_log_probs_list = []
        selected_actions = torch.zeros(1, 0, dtype=torch.long, device=device)
        
        # 获取目标长度
        target_length = len(env.test_items) if env is not None else getattr(self.config, 'MAX_SEQUENCE_LENGTH', 50)
        
        ref_net = self.reference_net.reference_net
        ref_net.eval()
        
        # log_prob 口径固定为 eval；仍通过 _require_grad 保留生成路径上的梯度需求
        self.policy_net.eval()
        self.policy_net._require_grad = True
        ref_hard = self._light_ref_hard_mask_sampling_enabled()
        ref_gen = ref_net.generator
        
        # 逐步生成序列
        for step in range(target_length):
            # 🆕 动态更新：如果启用，在生成前更新图状态
            if self.use_dynamic_graph and env is not None:
                # 重新获取当前状态（包含已执行测试项后的仪器状态）
                current_data = env.get_state()
                current_data = current_data.to(device)
                if not isinstance(current_data, Batch):
                    current_data = Batch.from_data_list([current_data]).to(device)
                    current_data.batch = torch.zeros(current_data.x.size(0), dtype=torch.long, device=device)
            
            if ref_hard:
                # 参考：硬 data.mask；当前策略：仅软约束头（不施加硬 mask），用于 log π_new(a|s)
                step_logits_pol = generator.generate_step(
                    current_data,
                    selected_actions,
                    apply_masking=True,
                    env=env,
                    apply_data_constraint_mask=False,
                )
                step_logits_ref = ref_gen.generate_step(
                    current_data,
                    selected_actions,
                    apply_masking=True,
                    env=env,
                    apply_data_constraint_mask=True,
                )
                if (
                    hasattr(generator, '_apply_reinforce_style_visit_mask')
                    and TRANSFORMER_MASK_ALIGN_REINFORCE
                    and env is not None
                ):
                    step_logits_pol = generator._apply_reinforce_style_visit_mask(step_logits_pol, env)
                if (
                    hasattr(ref_gen, '_apply_reinforce_style_visit_mask')
                    and TRANSFORMER_MASK_ALIGN_REINFORCE
                    and env is not None
                ):
                    step_logits_ref = ref_gen._apply_reinforce_style_visit_mask(step_logits_ref, env)
                logits_for_action = step_logits_ref
            else:
                # 策略网络：生成当前步骤的动作
                step_logits_pol = generator.generate_step(
                    current_data,
                    selected_actions,
                    apply_masking=True,
                    env=env,
                    **self._rollout_constraint_mask_kwargs(),
                )
                if (
                    hasattr(generator, '_apply_reinforce_style_visit_mask')
                    and TRANSFORMER_MASK_ALIGN_REINFORCE
                    and env is not None
                ):
                    step_logits_pol = generator._apply_reinforce_style_visit_mask(step_logits_pol, env)
                logits_for_action = step_logits_pol
            
            # 采样动作（ref_hard 下按参考硬掩码分布采样 τ）
            if greedy:
                action = torch.argmax(logits_for_action, dim=-1)
            else:
                step_probs = F.softmax(logits_for_action / temperature, dim=-1)
                action = torch.multinomial(step_probs, 1).squeeze(1)
            
            if ref_hard:
                action_prob_pol = F.softmax(step_logits_pol / temperature, dim=-1).gather(
                    1, action.unsqueeze(1)
                ).squeeze(1)
                log_prob = torch.log(action_prob_pol + 1e-8)
                ref_action_prob = F.softmax(step_logits_ref / temperature, dim=-1).gather(
                    1, action.unsqueeze(1)
                ).squeeze(1)
                ref_log_prob = torch.log(ref_action_prob + 1e-8)
            else:
                action_prob = F.softmax(step_logits_pol / temperature, dim=-1).gather(
                    1, action.unsqueeze(1)
                ).squeeze(1)
                log_prob = torch.log(action_prob + 1e-8)
                ref_step_logits = ref_gen.generate_step(
                    current_data,
                    selected_actions,
                    apply_masking=True,
                    env=env,
                    **self._rollout_constraint_mask_kwargs(),
                )
                ref_action_prob = F.softmax(ref_step_logits / temperature, dim=-1).gather(
                    1, action.unsqueeze(1)
                ).squeeze(1)
                ref_log_prob = torch.log(ref_action_prob + 1e-8)
            
            log_probs_list.append(log_prob)
            ref_log_probs_list.append(ref_log_prob)
            
            # 保存动作
            action_item = action[0].item() if action.dim() > 0 else action.item()
            sequences.append(action_item)
            
            # 🔧 关键：延迟环境更新
            # 此时环境状态还没有被更新（因为还没有调用env.step），
            # 所以参考网络可以直接使用当前环境状态计算该动作的log_prob
            
            # 3. 现在更新环境状态（策略网络执行动作）
            try:
                next_state, reward, done, info = env.step(action_item)
                # 更新current_data为next_state（用于下一步）
                current_data = next_state.to(device)
                if not isinstance(current_data, Batch):
                    current_data = Batch.from_data_list([current_data]).to(device)
                    current_data.batch = torch.zeros(current_data.x.size(0), dtype=torch.long, device=device)
            except Exception as e:
                if step == 0:
                    print(f"⚠️ 执行测试项 {action_item} 失败: {e}")
                if hasattr(env, 'completed_tests'):
                    if action_item not in env.completed_tests:
                        env.completed_tests.append(action_item)
                if hasattr(env, 'completed_tests') and len(env.completed_tests) >= len(env.test_items):
                    break
            
            # 更新selected_actions（包括当前动作，用于下一步）
            selected_actions = torch.cat([selected_actions, action.unsqueeze(1)], dim=1)
            
            if hasattr(env, 'completed_tests') and len(env.completed_tests) >= len(env.test_items):
                break
        
        # 转换为tensor
        sequence_tensor = torch.tensor([sequences], dtype=torch.long, device=device)
        log_probs_tensor = torch.stack(log_probs_list)  # [seq_len]
        ref_log_probs_tensor = torch.stack(ref_log_probs_list)  # [seq_len]
        
        # 计算序列的联合对数概率
        seq_log_prob = log_probs_tensor.sum()
        ref_seq_log_prob = ref_log_probs_tensor.sum()
        
        # 清除require_grad标志
        if hasattr(self.policy_net, '_require_grad'):
            delattr(self.policy_net, '_require_grad')

        rollout_tokens = ref_log_probs_tensor.detach() if ref_hard else log_probs_tensor.detach()
        return sequence_tensor, seq_log_prob, seq_log_prob, ref_seq_log_prob, rollout_tokens
    
    def _tensor_to_list(self, tensor):
        """将tensor转换为列表"""
        if isinstance(tensor, torch.Tensor):
            seq_list = tensor.cpu().tolist()
            # 处理2D张量（batch_size=1时可能是[[...]]）
            if isinstance(seq_list, list) and len(seq_list) > 0 and isinstance(seq_list[0], list):
                seq_list = seq_list[0]  # 如果是嵌套列表，取第一个元素
            return seq_list
        return tensor
    
    def _is_duplicate_sequence(self, seq, sequences):
        """检查序列是否重复"""
        for existing_seq in sequences:
            if len(seq) == len(existing_seq) and all(a == b for a, b in zip(seq, existing_seq)):
                return True
        return False
    
    def sample_group_sequences_parallel(self, state, env=None, batch_size=None,
                                         return_ref_log_probs=False,
                                         greedy=False, return_rollout_cache=False):
        """
        并行生成一组K个序列
        使用多个环境实例，批量调用模型进行推理
        
        Args:
            state: 初始状态（Data对象）
            env: 环境对象（用于创建多个环境实例）
            batch_size: 组大小（默认使用self.group_size）
            return_ref_log_probs: 是否返回参考网络log_probs
            greedy: 是否使用贪心策略（默认False）
            
        Returns:
            sequences: 序列列表
            log_probs_list: 每个序列的对数概率列表（策略网络）
            seq_probs: 序列概率张量
            ref_log_probs: 参考网络log_probs（如果return_ref_log_probs=True）
        """
        if batch_size is None:
            batch_size = self.group_size
        
        # 🆕 创建多个环境实例（每个序列一个）
        envs = []
        test_config_path = getattr(self.config, 'TEST_CONFIG_PATH', None)
        
        if env is not None:
            # 获取环境的配置和模式
            env_config = env.config
            env_mode = getattr(env, 'mode', 'train')
            
            # 创建新的环境实例
            from environment.test_env import ConfigDrivenTestEnvironment
            for i in range(batch_size):
                new_env = ConfigDrivenTestEnvironment(
                    config=env_config,
                    mode=env_mode
                )
                # 🆕 设置采样索引，用于显示"采样1"、"采样2"等
                new_env.sample_index = i + 1
                envs.append(new_env)
        else:
            envs = [None] * batch_size
        
        def _build_parallel_batch_data():
            batch_states_local = []
            for env_instance in envs:
                if env_instance is not None:
                    try:
                        env_instance.reset(
                            test_config_path=test_config_path, skip_shuffle_check=True
                        )
                        env_instance.test_items = copy.deepcopy(env.test_items)
                        env_instance.constraints = copy.deepcopy(env.constraints)
                        fresh_state = env_instance.get_state()
                        if fresh_state is not None:
                            batch_states_local.append(fresh_state)
                        else:
                            batch_states_local.append(state)
                    except Exception as e:
                        print(f"⚠️ 环境重置失败: {e}，使用初始状态")
                        batch_states_local.append(state)
                else:
                    batch_states_local.append(state)
            return Batch.from_data_list(batch_states_local).to(self.device)

        max_batch_tries = int(TRANSFORMER_COMPLETE_RESAMPLE_MAX_TRIES)
        p_retry = self._transformer_complete_resample_enabled() and env is not None
        n_items = len(env.test_items) if env is not None else 0

        # 🔧 修复：为每个序列生成不同的温度，确保组内多样性
        if not greedy and batch_size > 1:
            temperatures = np.linspace(
                self.temperature_range[0],
                self.temperature_range[1],
                batch_size,
            )
            temperatures[0] = 1.0
        else:
            temperatures = np.ones(batch_size)

        sequences = None
        log_probs_list = None
        ref_log_probs_list = None
        token_log_probs_list = None
        for _batch_try in range(max_batch_tries):
            batch_data = _build_parallel_batch_data()
            sequences, log_probs_list, ref_log_probs_list, token_log_probs_list = self._generate_sequences_batch(
                batch_data,
                envs,
                greedy=greedy,
                compute_ref_log_prob=return_ref_log_probs and self.reference_net is not None,
                temperatures=temperatures,
            )
            if (
                not p_retry
                or n_items <= 0
                or all(
                    LightGroupSequenceSampler._is_complete_permutation_list(sequences[b], n_items)
                    for b in range(batch_size)
                )
            ):
                break
        
        # 转换为tensor
        seq_probs_tensor = torch.stack(log_probs_list)
        rollout_cache = []
        if token_log_probs_list is not None:
            for b in range(batch_size):
                rollout_cache.append({
                    'old_step_log_probs': token_log_probs_list[b].detach().reshape(-1),
                    'temperature': torch.tensor(float(temperatures[b]), dtype=torch.float32, device=self.device),
                })
        
        if return_ref_log_probs and self.reference_net is not None and ref_log_probs_list:
            ref_log_probs_tensor = torch.stack(ref_log_probs_list)
            if return_rollout_cache:
                return sequences, log_probs_list, seq_probs_tensor, ref_log_probs_tensor, rollout_cache
            return sequences, log_probs_list, seq_probs_tensor, ref_log_probs_tensor
        else:
            if return_rollout_cache:
                return sequences, log_probs_list, seq_probs_tensor, None, rollout_cache
            return sequences, log_probs_list, seq_probs_tensor, None
    
    def _generate_sequences_batch(self, batch_data, envs, temperature=1.0, greedy=False,
                                  compute_ref_log_prob=False, temperatures=None):
        """
        批量生成多个序列（并行）
        所有序列同时生成，共享模型前向传播
        🔧 修复：支持per-sample温度，确保组内多样性
        
        Args:
            batch_data: 批量图数据 Batch对象 [batch_size个图]
            envs: 环境实例列表 [batch_size]
            temperature: 温度参数（标量，当temperatures为None时使用）
            greedy: 是否贪心
            compute_ref_log_prob: 是否同时计算参考网络log_prob
            temperatures: per-sample温度数组 [batch_size]（可选，覆盖temperature标量）
            
        Returns:
            sequences: 序列列表 [batch_size]
            log_probs_list: log_probs列表 [batch_size]（标量tensor）
            ref_log_probs_list: 参考网络log_probs列表 [batch_size]（标量tensor，如果compute_ref_log_prob=True）
        """
        import torch.nn.functional as F
        
        generator = self.policy_net.generator
        device = self.device
        batch_size = len(envs)
        
        # 初始化
        current_batch_data = batch_data
        sequences = [[] for _ in range(batch_size)]
        log_probs_list = [[] for _ in range(batch_size)]
        ref_log_probs_list = [[] for _ in range(batch_size)] if compute_ref_log_prob else None
        selected_actions = torch.zeros(batch_size, 0, dtype=torch.long, device=device)
        
        # 🔧 修复：构建per-sample温度张量 [batch_size, 1]
        if temperatures is not None:
            temp_tensor = torch.tensor(temperatures, dtype=torch.float32, device=device).unsqueeze(1)  # [batch_size, 1]
        else:
            temp_tensor = torch.full((batch_size, 1), temperature, dtype=torch.float32, device=device)
        
        # 获取目标长度
        target_length = len(envs[0].test_items) if envs[0] is not None else getattr(self.config, 'MAX_SEQUENCE_LENGTH', 50)
        
        ref_net = self.reference_net.reference_net if compute_ref_log_prob and self.reference_net is not None else None
        if ref_net is not None:
            ref_net.eval()
        
        self.policy_net.eval()
        self.policy_net._require_grad = True
        
        # 逐步生成序列（批量）
        for step in range(target_length):
            # 🆕 动态更新：如果启用，在生成前更新所有环境的状态
            if self.use_dynamic_graph and envs[0] is not None:
                # 批量获取所有环境的状态
                batch_states = []
                for env_instance in envs:
                    try:
                        state = env_instance.get_state()
                        batch_states.append(state)
                    except Exception as e:
                        if step == 0:
                            print(f"⚠️ 获取环境状态失败: {e}")
                        # 使用当前batch_data中对应的状态（简化处理）
                        if len(batch_states) > 0:
                            batch_states.append(batch_states[-1])
                        else:
                            # 如果完全失败，尝试从current_batch_data提取
                            batch_states.append(None)
                
                # 过滤None值
                batch_states = [s for s in batch_states if s is not None]
                if len(batch_states) == batch_size:
                    current_batch_data = Batch.from_data_list(batch_states).to(device)
                elif len(batch_states) > 0:
                    # 如果部分失败，使用有效的状态（重复最后一个）
                    while len(batch_states) < batch_size:
                        batch_states.append(batch_states[-1])
                    current_batch_data = Batch.from_data_list(batch_states).to(device)
            
            # 🆕 批量生成：策略网络同时为所有序列生成动作
            step_logits = generator.generate_step(
                current_batch_data,
                selected_actions,
                apply_masking=True,
                env=envs[0] if envs[0] is not None else None,  # 用于获取测试项数量
                **self._rollout_constraint_mask_kwargs(),
            )  # [batch_size, num_tests]
            
            # 🔧 修复：使用per-sample温度进行采样
            if greedy:
                actions = torch.argmax(step_logits, dim=-1)  # [batch_size]
            else:
                step_probs = F.softmax(step_logits / temp_tensor, dim=-1)  # [batch_size, num_tests]
                actions = torch.multinomial(step_probs, 1).squeeze(1)  # [batch_size]
            
            # 🔧 修复：使用per-sample温度计算策略网络的log_prob
            action_probs = F.softmax(step_logits / temp_tensor, dim=-1).gather(
                1, actions.unsqueeze(1)
            ).squeeze(1)  # [batch_size]
            log_probs = torch.log(action_probs + 1e-8)  # [batch_size]
            
            # 保存每个序列的动作和log_prob
            for b in range(batch_size):
                action_item = actions[b].item()
                sequences[b].append(action_item)
                log_probs_list[b].append(log_probs[b])
            
            # 🆕 批量计算参考网络log_prob（如果启用）
            if compute_ref_log_prob and ref_net is not None:
                ref_step_logits = ref_net.generator.generate_step(
                    current_batch_data,
                    selected_actions,
                    apply_masking=True,
                    env=envs[0] if envs[0] is not None else None,
                    **self._rollout_constraint_mask_kwargs(),
                )  # [batch_size, num_tests]
                
                # 🔧 修复：使用per-sample温度计算参考网络log_prob（与策略网络一致）
                ref_action_probs = F.softmax(ref_step_logits / temp_tensor, dim=-1).gather(
                    1, actions.unsqueeze(1)
                ).squeeze(1)  # [batch_size]
                ref_log_probs = torch.log(ref_action_probs + 1e-8)  # [batch_size]
                
                for b in range(batch_size):
                    ref_log_probs_list[b].append(ref_log_probs[b])
            
            # 🆕 批量更新环境状态（每个环境独立执行）
            batch_next_states = []
            for b, env_instance in enumerate(envs):
                action_item = actions[b].item()
                try:
                    next_state, reward, done, info = env_instance.step(action_item)
                    batch_next_states.append(next_state)
                except Exception as e:
                    if step == 0 and b == 0:  # 只在首次失败时打印
                        print(f"⚠️ 执行测试项 {action_item} 失败: {e}")
                    if hasattr(env_instance, 'completed_tests'):
                        if action_item not in env_instance.completed_tests:
                            env_instance.completed_tests.append(action_item)
                    # 使用当前状态
                    if hasattr(env_instance, 'get_state'):
                        try:
                            current_state = env_instance.get_state()
                            batch_next_states.append(current_state)
                        except:
                            # 如果获取失败，尝试从current_batch_data中提取
                            if self.use_dynamic_graph and hasattr(current_batch_data, 'x'):
                                # 从batch_data中提取对应图的状态（简化处理，使用最后一个状态）
                                if batch_next_states:
                                    batch_next_states.append(batch_next_states[-1])
                                else:
                                    batch_next_states.append(None)
                            else:
                                batch_next_states.append(None)
                    else:
                        batch_next_states.append(None)
            
            # 过滤None值并更新批量数据
            if self.use_dynamic_graph:
                batch_next_states = [s for s in batch_next_states if s is not None]
                if len(batch_next_states) == batch_size:
                    current_batch_data = Batch.from_data_list(batch_next_states).to(device)
                elif len(batch_next_states) > 0:
                    # 如果部分失败，使用有效的状态（重复最后一个）
                    while len(batch_next_states) < batch_size:
                        batch_next_states.append(batch_next_states[-1])
                    current_batch_data = Batch.from_data_list(batch_next_states).to(device)
            
            # 更新selected_actions（批量）
            selected_actions = torch.cat([selected_actions, actions.unsqueeze(1)], dim=1)  # [batch_size, step+1]
            
            # 检查是否所有序列都完成
            all_done = True
            for env_instance in envs:
                if env_instance is not None:
                    if hasattr(env_instance, 'completed_tests'):
                        if len(env_instance.completed_tests) < len(env_instance.test_items):
                            all_done = False
                            break
            if all_done:
                break
        
        # 转换为tensor并计算序列的联合对数概率
        log_probs_tensors = [torch.stack(log_probs) for log_probs in log_probs_list]
        ref_log_probs_tensors = [torch.stack(ref_log_probs) for ref_log_probs in ref_log_probs_list] if ref_log_probs_list else None
        
        # 计算序列的联合对数概率（标量）
        seq_log_probs = [log_probs.sum() for log_probs in log_probs_tensors]
        ref_seq_log_probs = [ref_log_probs.sum() for ref_log_probs in ref_log_probs_tensors] if ref_log_probs_tensors else None
        
        # 清除require_grad标志
        if hasattr(self.policy_net, '_require_grad'):
            delattr(self.policy_net, '_require_grad')
        
        return sequences, seq_log_probs, ref_seq_log_probs, log_probs_tensors

