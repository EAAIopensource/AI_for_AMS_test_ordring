"""
推理脚本 - 修复版（匹配RL训练脚本）

修复内容：
1. 使用 AutoregressivePolicyNetwork 而不是 PolicyNetwork
2. 移除 ValueNetwork（训练脚本不使用）
3. 使用 generate_sequence 方法，支持动态图更新
4. 修复模型加载逻辑以匹配训练脚本的保存格式
"""
import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from utils.seed_utils import bootstrap_cuda_deterministic_env

bootstrap_cuda_deterministic_env()

import torch
import numpy as np
from tqdm import tqdm
from typing import List, Dict, Optional
from torch_geometric.data import Batch, Data  # type: ignore
from config import config
from models.policy_network import AutoregressivePolicyNetwork  # 🔧 修复：使用正确的模型类
from environment.test_env import ConfigDrivenTestEnvironment
from environment.sequence_evaluator import SequenceEvaluator

def format_sequence_for_copy(seq: List[int]) -> str:
    """将序列格式化为便于复制的逗号分隔字符串。"""
    if not seq:
        return ""
    return ",".join(str(int(x)) for x in seq)

def resolve_inference_test_yaml_path(config, override: Optional[str] = None) -> str:
    """
    推理实际使用的测试 YAML 路径。
    优先级：构造函数/CLI 传入 > INFER_TEST_CONFIG_PATH > TEST_CONFIG_PATH
    """
    if override and str(override).strip():
        return os.path.abspath(os.path.normpath(override))
    infer_p = getattr(config, "INFER_TEST_CONFIG_PATH", None)
    if infer_p is not None and str(infer_p).strip():
        return os.path.abspath(os.path.normpath(str(infer_p).strip()))
    tp = getattr(config, "TEST_CONFIG_PATH", "") or ""
    return os.path.abspath(os.path.normpath(str(tp))) if str(tp).strip() else ""


def adjust_max_test_items(config, test_yaml_path: Optional[str] = None):
    """
    获取实际测试项数量（不修改 config.MAX_TEST_ITEMS）

    Args:
        config: 配置对象（不会被修改）
        test_yaml_path: 要读取的 YAML；默认 None 表示使用 config.TEST_CONFIG_PATH

    Returns:
        actual_num_tests: 实际测试项数量
    """
    test_config_path = test_yaml_path if test_yaml_path else getattr(config, "TEST_CONFIG_PATH", None)
    if not test_config_path or not os.path.exists(test_config_path):
        print(f"⚠️ 警告: 测试配置文件不存在: {test_config_path}")
        print(f"   使用默认 MAX_TEST_ITEMS={config.MAX_TEST_ITEMS}")
        return config.MAX_TEST_ITEMS
    try:
        with open(test_config_path, "r", encoding="utf-8") as f:
            import yaml

            test_config = yaml.safe_load(f)
        actual_num_tests = len(test_config.get("test_items", []))

        if actual_num_tests > 0:
            if actual_num_tests != config.MAX_TEST_ITEMS:
                print(
                    f"📊 实际测试项数量: {actual_num_tests}, 配置的 MAX_TEST_ITEMS: {config.MAX_TEST_ITEMS}"
                )
                print(f"   将使用掩码处理多余的测试项（如果实际数量 < MAX_TEST_ITEMS）")
            else:
                print(f"✅ 测试项数量匹配: {actual_num_tests}")
            return actual_num_tests
        print(f"⚠️ 警告: 测试配置文件中没有测试项，使用默认 MAX_TEST_ITEMS={config.MAX_TEST_ITEMS}")
        return config.MAX_TEST_ITEMS
    except Exception as e:
        print(f"⚠️ 警告: 读取测试配置文件失败: {e}")
        print(f"   使用默认 MAX_TEST_ITEMS={config.MAX_TEST_ITEMS}")
        return config.MAX_TEST_ITEMS


class InferenceEngine:
    """推理引擎 - 修复版（匹配RL训练脚本）"""
    
    def __init__(
        self,
        config,
        model_path=None,
        test_config_path=None,
        runtime_baseline_snapshot=None,
    ):
        self.config = config
        self.inference_test_config_path = resolve_inference_test_yaml_path(config, test_config_path)
        if self.inference_test_config_path:
            print(f"📄 推理加载的测试套件 YAML: {self.inference_test_config_path}")
        
        # 先尝试查找模型文件（如果未提供）
        print("\n📋 检查测试配置...")
        if model_path is None:
            print("\n🔍 自动查找模型文件...")
            model_path = self._find_latest_model()
            if model_path:
                abs_path = os.path.abspath(model_path)
                print(f"📂 自动找到模型文件: {model_path}")
                print(f"   绝对路径: {abs_path}")

        # 预读 checkpoint：合并训练时保存的 config，并供后续 MAX_TEST_ITEMS 推断与 load_model 复用
        self._policy_ckpt_cache = None
        self._policy_ckpt_cache_path = None
        apply_ckpt_cfg = bool(getattr(config, "INFER_APPLY_CHECKPOINT_TRAINING_CONFIG", True))
        if model_path and os.path.exists(model_path):
            try:
                self._policy_ckpt_cache = torch.load(
                    model_path, map_location="cpu", weights_only=False
                )
                self._policy_ckpt_cache_path = os.path.normpath(os.path.abspath(model_path))
            except Exception as e:
                print(f"⚠️ 预读 checkpoint 失败: {e}")
                self._policy_ckpt_cache = None
                self._policy_ckpt_cache_path = None
        if (
            apply_ckpt_cfg
            and isinstance(self._policy_ckpt_cache, dict)
            and isinstance(self._policy_ckpt_cache.get("config"), dict)
        ):
            from utils.checkpoint_config_merge import (
                merge_training_config_for_inference,
                print_applied_checkpoint_config,
                restore_inference_mask_constraint_keys_from_class_if_ckpt_overwrote,
            )

            print(
                "\n🔄 合并 checkpoint 中的训练配置到当前 Config"
                "（保留 TEST_CONFIG_PATH、INFER_TEST_CONFIG_PATH、INFER_*、DEVICE、SEED、本机路径等）"
            )
            applied = merge_training_config_for_inference(
                config, self._policy_ckpt_cache["config"], verbose=True
            )
            print_applied_checkpoint_config(applied)
            restore_inference_mask_constraint_keys_from_class_if_ckpt_overwrote(
                config, applied, verbose=True
            )
        elif apply_ckpt_cfg and model_path and os.path.exists(model_path):
            print(
                "\n⚠️ checkpoint 中无 config 字典，跳过自动对齐训练配置"
                "（旧格式或 reinforce 中间 ckpt 可能如此；统一训练脚本保存的模型含完整 config）"
            )

        # 代码优先：在依赖 config 的 MAX_TEST_ITEMS 推断 / 模型与环境构造之前写回 merge 前快照
        # （跨源对比等传入 runtime_baseline_snapshot；未传入则无操作）
        if runtime_baseline_snapshot is not None:
            from utils.checkpoint_config_merge import (
                reapply_runtime_config_from_baseline_except_architecture_keys,
            )

            reapply_runtime_config_from_baseline_except_architecture_keys(
                config, runtime_baseline_snapshot, verbose=True
            )

        from utils.train_constraint_mode import migrate_legacy_constraint_keys_on_config

        migrate_legacy_constraint_keys_on_config(config)

        # 获取实际测试项数量
        actual_num_tests = adjust_max_test_items(config, self.inference_test_config_path)
        
        # 根据解码器类型决定 MAX_TEST_ITEMS 的处理策略
        decoder_type = getattr(config, 'DECODER_TYPE', 'transformer')
        
        if decoder_type == 'pointer':
            # Pointer Network：无固定维度的可训练参数（无 action_embedding / output_proj MLP），
            # 输出维度由 GNN memory 的节点数自动决定，MAX_TEST_ITEMS 仅用于 logits 填充/截断，
            # 直接设为实际测试项数量即可，无需从 checkpoint 推断。
            config.MAX_TEST_ITEMS = actual_num_tests
            print(f"   📊 Pointer Network 模式: MAX_TEST_ITEMS 自动设为实际测试项数量 {actual_num_tests}")
        else:
            # Transformer 解码器：action_embedding 和 output_proj 的维度绑定 MAX_TEST_ITEMS，
            # 需要从 checkpoint 推断训练时的值以匹配模型权重。
            if model_path and os.path.exists(model_path):
                try:
                    checkpoint = self._policy_ckpt_cache
                    if not isinstance(checkpoint, dict):
                        checkpoint = torch.load(
                            model_path, map_location="cpu", weights_only=False
                        )

                    training_max_test_items = None
                    if "config" in checkpoint:
                        if isinstance(checkpoint["config"], dict):
                            training_max_test_items = checkpoint["config"].get(
                                "MAX_TEST_ITEMS", None
                            )
                        elif hasattr(checkpoint["config"], "MAX_TEST_ITEMS"):
                            training_max_test_items = checkpoint["config"].MAX_TEST_ITEMS

                    # 从 action_embedding.weight 推断
                    if training_max_test_items is None and "policy_state_dict" in checkpoint:
                        state_dict = checkpoint["policy_state_dict"]
                        if "generator.action_embedding.weight" in state_dict:
                            action_embedding_shape = state_dict[
                                "generator.action_embedding.weight"
                            ].shape
                            if len(action_embedding_shape) == 2:
                                training_max_test_items = action_embedding_shape[0] - 1
                                print(
                                    f"   📊 从state_dict推断训练时的 MAX_TEST_ITEMS: {training_max_test_items}"
                                )

                    if training_max_test_items is not None:
                        config.MAX_TEST_ITEMS = training_max_test_items
                        print(
                            f"   ✅ Transformer 模式: MAX_TEST_ITEMS = {training_max_test_items}（与训练时一致）"
                        )
                    else:
                        print(
                            f"   ⚠️ 无法确定训练时的MAX_TEST_ITEMS，使用config.py中的值: {config.MAX_TEST_ITEMS}"
                        )
                except Exception as e:
                    print(f"   ⚠️ 读取checkpoint配置失败: {e}")
            
            if actual_num_tests > config.MAX_TEST_ITEMS:
                print(f"   ⚠️ 警告: 实际测试项 ({actual_num_tests}) > MAX_TEST_ITEMS ({config.MAX_TEST_ITEMS})")
                print(f"   Transformer 固定头无法覆盖超出容量的测试项索引；")
                print(f"   序列会在选满 {config.MAX_TEST_ITEMS} 项后因 no_legal_before_softmax 早停，")
                print(f"   部分 makespan 已被拒绝（total_time=inf），相关芯片 MRI 将无效/跳过。")
        
        print(f"   实际测试项数量: {actual_num_tests}")
        print(f"   模型 MAX_TEST_ITEMS: {config.MAX_TEST_ITEMS}")
        print()
        
        # 🔧 修复：使用 AutoregressivePolicyNetwork 而不是 PolicyNetwork
        # 现在使用训练时的MAX_TEST_ITEMS，确保模型结构匹配
        self.policy_net = AutoregressivePolicyNetwork(config).to(config.DEVICE)
        
        # 🔧 保存加载前的参数统计（用于验证）
        self._model_loaded = False
        self._loaded_model_path = None
        self._actual_num_tests = actual_num_tests  # 保存实际测试项数量，用于掩码
        
        # 🔧 移除 ValueNetwork（训练脚本不使用）
        
        if model_path:
            if not os.path.exists(model_path):
                print(f"❌ 模型文件不存在: {model_path}")
                print("   模型将使用随机初始化的权重，推理结果可能不准确")
            else:
                self.load_model(model_path)
        else:
            print("⚠️ 警告: 未提供模型路径，且未找到自动模型文件")
            print("   模型将使用随机初始化的权重，推理结果可能不准确")
            print("   建议使用: python infer.py <model_path>")
        
        # 切换到评估模式
        self.policy_net.eval()
        
        # 🔧 显示模型加载状态
        if self._model_loaded:
            print(f"\n✅ 模型已成功加载: {self._loaded_model_path}")
        else:
            print(f"\n⚠️ 警告: 模型未加载，使用随机初始化的权重")
            print("   推理结果将是随机的，与训练效果不符")
        
        # 创建配置驱动环境（推理模式）
        self.env = ConfigDrivenTestEnvironment(config, mode='inference')

        # 推理会话：策略 logits 是否施加 data.mask（与 env.constraints 同源；独立于训练侧 ENABLE 时可覆盖）
        from utils.infer_constraint_mask import resolve_infer_session_constraint_mask
        from utils.infer_step_constraint_retry import (
            describe_infer_constraint_mask_fallback,
            get_infer_constraint_mask_fallback_mode,
            infer_soft_first_hard_retry_enabled,
            resolve_step_mask_attempts,
        )

        setattr(
            self.config,
            "INFER_SESSION_CONSTRAINT_MASK",
            resolve_infer_session_constraint_mask(self.config),
        )
        fallback_mode = get_infer_constraint_mask_fallback_mode(self.config)
        self._infer_constraint_mask_fallback = fallback_mode
        self._infer_soft_first_hard_retry = bool(
            infer_soft_first_hard_retry_enabled(self.config)
        )
        self._infer_step_mask_attempts = resolve_step_mask_attempts(self.config)
        print(
            f"📎 推理 YAML 约束: "
            f"{'启用' if self.config.INFER_SESSION_CONSTRAINT_MASK else '关闭'} "
            f"(TRAIN_CONSTRAINT_MODE={getattr(self.config, 'TRAIN_CONSTRAINT_MODE', '?')})"
        )
        print(
            f"📎 推理硬掩码兜底: {describe_infer_constraint_mask_fallback(self.config)} "
            f"(INFER_CONSTRAINT_MASK_FALLBACK={fallback_mode!r})"
        )
        if self._infer_soft_first_hard_retry:
            print(
                "📎 逐步兜底: 启用（首遍软采样 → 违规步硬掩码重选）"
            )
        elif fallback_mode == "always_hard" and self.config.INFER_SESSION_CONSTRAINT_MASK:
            print("📎 逐步兜底: 全程硬掩码")
        else:
            print(
                f"📎 逐步兜底: 关闭 | 每步掩码尝试={self._infer_step_mask_attempts}"
            )
        
        # 创建序列评估器（用于评估生成的序列）
        self.sequence_evaluator = SequenceEvaluator(self.env)

    def load_model(self, path):
        """
        加载模型 - 修复版（匹配训练脚本的保存格式）
        
        Args:
            path: 模型文件路径
        """
        
        # 🔧 显示完整的模型路径信息
        abs_path = os.path.abspath(path)
        print(f"\n{'='*70}")
        print(f"📂 加载模型")
        print(f"{'='*70}")
        print(f"   相对路径: {path}")
        print(f"   绝对路径: {abs_path}")
        print(f"   文件存在: {os.path.exists(path)}")
        if os.path.exists(path):
            file_size = os.path.getsize(path) / (1024 * 1024)  # MB
            print(f"   文件大小: {file_size:.2f} MB")
            import time
            mtime = os.path.getmtime(path)
            mtime_str = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(mtime))
            print(f"   修改时间: {mtime_str}")
        
        try:
            abs_norm = os.path.normpath(os.path.abspath(path))
            checkpoint = None
            cached = getattr(self, "_policy_ckpt_cache", None)
            cached_p = getattr(self, "_policy_ckpt_cache_path", None)
            if cached is not None and cached_p == abs_norm:
                checkpoint = cached
                print("📎 复用预加载的 checkpoint（避免重复读取大文件）")
            if checkpoint is None:
                checkpoint = torch.load(
                    path, map_location=self.config.DEVICE, weights_only=False
                )
            self._policy_ckpt_cache = None
            self._policy_ckpt_cache_path = None
            
            # 🔧 显示checkpoint的键信息
            print(f"\n📋 Checkpoint内容:")
            print(f"   包含的键: {list(checkpoint.keys())}")
            
            # 🔧 修复：匹配训练脚本的保存格式
            if 'policy_state_dict' in checkpoint:
                state_dict = checkpoint['policy_state_dict']
                print(f"   ✅ 找到 'policy_state_dict'")
            elif 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
                print(f"   ✅ 找到 'model_state_dict'")
            else:
                # 兼容旧格式（直接是state_dict）
                state_dict = checkpoint
                print(f"   ⚠️ 使用旧格式（直接是state_dict）")
            
            # 🔧 显示state_dict的统计信息
            total_params = sum(p.numel() for p in state_dict.values())
            print(f"   📊 Checkpoint参数总数: {total_params:,}")
            print(f"   📊 Checkpoint层数: {len(state_dict)}")
            
            # 手动过滤不匹配的键（处理配置变化导致的尺寸不匹配）
            model_state_dict = self.policy_net.state_dict()
            filtered_state_dict = {}
            skipped_keys = []
            matched_keys = []
            verbose_load = bool(getattr(self.config, 'MODEL_LOAD_VERBOSE', False))
            
            if verbose_load:
                print(f"\n🔍 匹配模型层...")
                print(f"   模型层数: {len(model_state_dict)}")
            
            for key, value in state_dict.items():
                if key in model_state_dict:
                    # 检查尺寸是否匹配
                    if model_state_dict[key].shape == value.shape:
                        filtered_state_dict[key] = value
                        matched_keys.append(key)
                    else:
                        skipped_keys.append((key, f"尺寸不匹配: {model_state_dict[key].shape} vs {value.shape}"))
                else:
                    skipped_keys.append((key, "模型中不存在"))
            
            # 🔧 显示匹配统计
            if verbose_load:
                print(f"   ✅ 成功匹配: {len(matched_keys)}/{len(state_dict)} 层")
                print(f"   ⚠️ 跳过: {len(skipped_keys)} 层")
            
            # 🔧 显示前几个匹配的键名（用于验证键名格式）
            if verbose_load and matched_keys:
                print(f"\n   📋 匹配的键名示例（前5个）:")
                for key in matched_keys[:5]:
                    print(f"      - {key}")
                if len(matched_keys) > 5:
                    print(f"      ... 还有 {len(matched_keys) - 5} 个匹配的键")
            
            # 🔧 显示模型的键名示例（用于对比）
            if verbose_load and len(model_state_dict) > 0:
                print(f"\n   📋 模型的键名示例（前5个）:")
                for i, key in enumerate(list(model_state_dict.keys())[:5]):
                    print(f"      - {key}")
                if len(model_state_dict) > 5:
                    print(f"      ... 还有 {len(model_state_dict) - 5} 个键")
            
            # 加载过滤后的状态字典
            missing_keys, unexpected_keys = self.policy_net.load_state_dict(filtered_state_dict, strict=False)
            
            # 🔧 验证加载结果
            loaded_params = sum(p.numel() for p in filtered_state_dict.values())
            model_total_params = sum(p.numel() for p in self.policy_net.parameters())
            load_ratio = loaded_params / model_total_params if model_total_params > 0 else 0.0
            
            print(f"\n📊 加载统计:")
            print(f"   已加载参数: {loaded_params:,} / {model_total_params:,} ({load_ratio*100:.1f}%)")
            
            # 显示加载信息
            if skipped_keys:
                print(f"\n⚠️ 已跳过 {len(skipped_keys)} 个不匹配的层（将使用随机初始化）")
                if len(skipped_keys) <= 10:
                    for key_info in skipped_keys:
                        if isinstance(key_info, tuple):
                            key, reason = key_info
                            print(f"   - {key}: {reason}")
                        else:
                            print(f"   - {key_info}")
                else:
                    for key_info in skipped_keys[:5]:
                        if isinstance(key_info, tuple):
                            key, reason = key_info
                            print(f"   - {key}: {reason}")
                        else:
                            print(f"   - {key_info}")
                    print(f"   ... 还有 {len(skipped_keys) - 5} 个层")
            
            if missing_keys:
                print(f"\n⚠️ 以下层未在checkpoint中找到，将使用随机初始化:")
                for key in missing_keys[:10]:
                    print(f"   - {key}")
                if len(missing_keys) > 10:
                    print(f"   ... 还有 {len(missing_keys) - 10} 个层")
            
            if unexpected_keys:
                print(f"\n⚠️ checkpoint中有以下额外层（已忽略）:")
                for key in unexpected_keys[:10]:
                    print(f"   - {key}")
                if len(unexpected_keys) > 10:
                    print(f"   ... 还有 {len(unexpected_keys) - 10} 个层")
            
            # 🔧 检查加载是否成功
            if len(matched_keys) == 0:
                print(f"\n❌ 错误: 没有成功加载任何层！")
                print(f"   模型将使用随机初始化的权重，推理结果将是随机的")
                self._model_loaded = False
            elif load_ratio < 0.5:
                print(f"\n⚠️ 警告: 加载的参数比例过低 ({load_ratio*100:.1f}%)")
                print(f"   模型可能无法正常工作，推理结果可能不准确")
                self._model_loaded = True
            else:
                print(f"\n✅ 模型加载成功")
                self._model_loaded = True
            
            self._loaded_model_path = abs_path
            
            # 显示模型类型和信息
            model_type = "未知"
            path_basename = os.path.basename(path)
            if 'pure_rl' in path or 'pure_rl' in path_basename:
                model_type = "RL训练模型"
            
            print(f"\n📊 模型信息:")
            print(f"   模型类型: {model_type}")
            
            # 显示数据源信息（如果存在）
            if 'data_source' in checkpoint:
                print(f"   数据源: {checkpoint['data_source']}")
            
            # 显示训练步数（如果是RL模型）
            if 'total_steps' in checkpoint:
                print(f"   训练步数: {checkpoint['total_steps']}")
            
            # 显示时间戳（如果存在）
            if 'timestamp' in checkpoint:
                print(f"   时间戳: {checkpoint['timestamp']}")
            
            print(f"{'='*70}\n")
            
        except Exception as e:
            print(f"\n❌ 加载模型失败: {e}")
            import traceback
            traceback.print_exc()
            self._model_loaded = False
            self._loaded_model_path = None
    
    def _find_latest_model(self):
        """
        自动查找最新的模型文件 - 优先查找RL训练的最终模型
        
        Returns:
            model_path: 模型文件路径，如果未找到则返回None
        """
        from utils.checkpoint_paths import glob_policy_patterns

        patterns = [
            "light_gspo_latest_*.pth",
            "light_gspo_*.pth",
        ]
        for pat in patterns:
            models = glob_policy_patterns(self.config, pat)
            if models:
                print(f"📂 找到匹配模型 ({pat}): {models[0]}")
                return models[0]

        all_models = glob_policy_patterns(self.config, "*.pth")
        if all_models:
            print(f"⚠️ 未找到标准模型文件，使用最新文件: {all_models[0]}")
            return all_models[0]

        return None
    
    def schedule_test_case(self, test_items=None, instruments=None, constraints=None, 
                          greedy=None, temperature=None, verbose=False, use_test_config_path=True):
        """
        为测试用例生成调度 - 修复版（使用 generate_sequence，支持动态图）
        
        Args:
            test_items: 测试项列表（可选，如果为None则使用 inference_test_config_path 对应 YAML）
            instruments: 仪器列表（可选）
            constraints: 约束列表（可选）
            greedy: 是否使用贪心策略（默认None，从config读取INFER_USE_GREEDY）
            temperature: 采样温度（默认None，从config读取INFER_TEMPERATURE）
            verbose: 是否打印详细过程
            use_test_config_path: 若为 True，用引擎解析得到的推理 YAML（INFER_TEST_CONFIG_PATH / CLI 等）重置环境
            
        Returns:
            schedule: 调度序列
            total_time: 总时间
            details: 详细信息
        """
        # 🆕 计时：从构建图网络开始
        import time
        inference_start_time = time.time()
        
        # 使用 inference_test_config_path 对应 YAML 重置环境（包含构建图网络）
        if use_test_config_path and self.inference_test_config_path:
            # 使用配置文件重置环境（包含构建图网络）
            state = self.env.reset(test_config_path=self.inference_test_config_path)
        else:
            # 使用手动构建的测试配置（向后兼容）
            test_config = {
                'test_items': test_items,
                'instrument_instances': instruments,
                'constraints': constraints if isinstance(constraints, dict) else {'sequential': constraints}
            }
            state = self.env.reset(test_config=test_config)
        
        # 🆕 检查是否使用随机序列推理
        use_random_sequence = getattr(self.config, 'INFER_USE_RANDOM_SEQUENCE', False)
        
        if use_random_sequence:
            # 🆕 使用随机序列基线
            seq_list, total_time = self.random_baseline()
            inference_end_time = time.time()
            inference_time = inference_end_time - inference_start_time
            log_probs = None
            sequence_probs = None
        else:
            # 🔧 修复：使用 generate_sequence 而不是 select_action
            # 🆕 支持动态图更新（匹配训练脚本）
            use_dynamic_graph = getattr(self.config, 'USE_DYNAMIC_GRAPH', True)
            
            state_batch = Batch.from_data_list([state]).to(self.config.DEVICE)
            
            with torch.no_grad():
                # 🔧 修复：使用实际测试项数量作为target_length（匹配训练脚本）
                # 模型内部会通过掩码处理多余的测试项（如果actual_num_tests < MAX_TEST_ITEMS）
                actual_num_tests = len(self.env.test_items)
                target_length = actual_num_tests
                
                # 🆕 从config读取推理策略设置（如果未传入参数）
                # 优先使用传入的参数，否则从config读取
                use_greedy = greedy if greedy is not None else getattr(self.config, 'INFER_USE_GREEDY', True)
                infer_temperature = temperature if temperature is not None else getattr(self.config, 'INFER_TEMPERATURE', 0.7)
                
                # 🔧 修复：使用配置的推理策略设置
                # 默认使用贪心策略（与训练时refinement阶段一致），可通过config.INFER_USE_GREEDY调整
                sequence, log_probs, sequence_probs = self.policy_net.generate_sequence(
                    state_batch,
                    temperature=infer_temperature,  # 🆕 从config读取温度设置
                    greedy=use_greedy,  # 🆕 使用传入参数或从config读取
                    target_length=target_length,  # 🔧 使用实际测试项数量
                    env=self.env if use_dynamic_graph else None,  # 🆕 根据配置传入环境对象
                    update_state_dynamically=use_dynamic_graph,  # 🆕 根据配置启用/禁用动态状态更新
                    # apply_data_constraint_mask 必须为 None，由 config.INFER_CONSTRAINT_MASK_FALLBACK
                    # 驱动 on_violation 逐步硬掩码兜底；显式传 False/True 会禁用该机制。
                )
            
            # 🆕 计时：到策略网络生成序列结束
            inference_end_time = time.time()
            inference_time = inference_end_time - inference_start_time
            
            # 🔧 修复：处理序列格式（匹配训练脚本）
            if isinstance(sequence, torch.Tensor):
                seq_list = sequence.cpu().tolist()
                # 处理2D张量（batch_size=1时可能是[[...]]）
                if isinstance(seq_list, list) and len(seq_list) > 0 and isinstance(seq_list[0], list):
                    seq_list = seq_list[0]  # 如果是嵌套列表，取第一个元素
            else:
                seq_list = sequence
                # 确保seq_list是1D列表
                if isinstance(seq_list, list) and len(seq_list) > 0 and isinstance(seq_list[0], list):
                    seq_list = seq_list[0]
            
            # 🔧 关键修复：评估序列真实耗时（匹配训练脚本）
            # 如果使用动态图，环境状态已经在generate_sequence中更新，直接使用环境状态计算时间
            # 如果不使用动态图，需要重新执行序列来计算时间
            if use_dynamic_graph:
                # 🔧 修复：如果使用动态图，环境状态已经在generate_sequence中更新
                # 直接使用环境状态计算时间，而不是重新执行序列（避免重复执行）
                total_time = self.env.current_time
            else:
                # 如果不使用动态图，需要重新执行序列来计算时间
                total_time, _, _ = self.sequence_evaluator.evaluate_sequence(seq_list, initial_state=state)
        
        # 🔧 将环境索引转换为测试项ID（seq_list中的值是环境索引，不是ID）
        seq_ids = [self.env.test_items[idx].get('id', idx) 
                   for idx in seq_list if 0 <= idx < len(self.env.test_items)]
        original_seq_ids = list(seq_ids)

        n_expected = len(self.env.test_items)
        valid_indices = [int(i) for i in seq_list if isinstance(i, (int, float)) and int(i) >= 0]
        unique_valid = len(set(valid_indices))
        sequence_complete = (
            n_expected > 0
            and len(valid_indices) >= n_expected
            and unique_valid >= n_expected
        )
        model_cap = int(getattr(self.config, "MAX_TEST_ITEMS", 0) or 0)
        decoder_type = str(getattr(self.config, "DECODER_TYPE", "transformer")).lower()
        capacity_limited = (
            decoder_type != "pointer"
            and model_cap > 0
            and n_expected > model_cap
        )
        invalid_reason = None
        if capacity_limited and not sequence_complete:
            invalid_reason = (
                f"transformer_capacity_exceeded: chip_n={n_expected} > MAX_TEST_ITEMS={model_cap}"
            )
        elif not sequence_complete:
            invalid_reason = (
                f"incomplete_sequence: generated={len(valid_indices)} "
                f"unique={unique_valid} expected={n_expected}"
            )

        # 未完成序列的 current_time 只是部分工序 makespan，不可与全芯片随机基线比 MRI
        if not sequence_complete:
            if verbose or capacity_limited:
                print(
                    f"⚠️ 序列未完成，拒绝部分 makespan 作为评估时间 "
                    f"({invalid_reason}); total_time=inf"
                )
            total_time = float("inf")

        # 构建详细信息（使用测试项ID）
        step_details = []
        for step, test_id in enumerate(seq_ids):
            step_detail = {
                'step': step + 1,
                'test_id': test_id,
                'test_name': f"Test_{test_id}",
            }
            if log_probs is not None and isinstance(log_probs, torch.Tensor):
                if log_probs.dim() == 2 and step < log_probs.shape[1]:
                    step_detail['log_prob'] = log_probs[0, step].item() if log_probs.shape[0] > 0 else None
            step_details.append(step_detail)
        
        # 🔧 获取动态图配置（用于details和verbose输出）
        use_dynamic_graph = getattr(self.config, 'USE_DYNAMIC_GRAPH', True) if not use_random_sequence else False
        
        if verbose:
            print("开始调度...")
            num_instruments = len(self.env.instrument_instances) if hasattr(self.env, 'instrument_instances') else 0
            print(f"测试项数: {len(self.env.test_items)}, 仪器数: {num_instruments}")
            print(f"使用随机序列: {use_random_sequence}")
            print(f"使用动态图: {use_dynamic_graph}")
            print(f"生成序列（ID）: {format_sequence_for_copy(seq_ids)}")
            print(f"调度完成! 总时间: {total_time:.2f}s")
        
        # 🎯 推理后约束合规性验证（使用测试项ID）
        constraint_result = {'valid': True, 'violations': [], 'summary': '无约束'}
        if hasattr(self.env, 'constraints') and self.env.constraints:
            from models.policy_network import AutoregressivePolicyNetwork
            constraint_result = AutoregressivePolicyNetwork.validate_constraints(
                seq_ids, self.env.constraints, verbose=verbose
            )
        
        details = {
            'schedule': seq_ids,
            'total_time': total_time,
            'step_details': step_details,
            'num_tests': len(self.env.test_items),
            'num_completed': len(seq_ids),
            'sequence_complete': bool(sequence_complete),
            'unique_valid': int(unique_valid),
            'model_max_test_items': int(model_cap) if model_cap > 0 else None,
            'capacity_limited': bool(capacity_limited),
            'invalid_reason': invalid_reason,
            'use_dynamic_graph': use_dynamic_graph,
            'use_random_sequence': use_random_sequence,
            'inference_time': inference_time,
            'constraint_check': constraint_result,
            'original_schedule': original_seq_ids,
        }
        
        return seq_ids, total_time, details
    
    def benchmark(self, num_cases=100, greedy=False):
        """
        基准测试 - 修复版（使用TEST_CONFIG_PATH）
        
        Args:
            num_cases: 测试用例数量
            greedy: 是否使用贪心策略（默认False，与训练时评估一致）
        """
        print(f"开始基准测试 ({num_cases}个测试用例)...")
        
        results = []
        
        for case_idx in tqdm(range(num_cases), desc="基准测试"):
            try:
                # 🔧 修复：使用TEST_CONFIG_PATH（匹配训练脚本）
                schedule, total_time, details = self.schedule_test_case(
                    greedy=greedy,
                    verbose=False,
                    use_test_config_path=True
                )
                
                result = {
                    'case_id': case_idx,
                    'num_tests': len(self.env.test_items),
                    'total_time': total_time,
                    'schedule_length': len(schedule),
                }
                results.append(result)
                
            except Exception as e:
                print(f"⚠️ 测试用例 {case_idx} 失败: {e}")
                continue
        
        # 统计结果
        if results:
            total_times = [r['total_time'] for r in results]
            avg_time = np.mean(total_times)
            std_time = np.std(total_times)
            
            print(f"\n基准测试结果:")
            print(f"测试用例数: {len(results)}")
            print(f"平均总时间: {avg_time:.2f} ± {std_time:.2f}s")
            print(f"最佳时间: {min(total_times):.2f}s")
            print(f"最差时间: {max(total_times):.2f}s")
        else:
            print("❌ 所有测试用例都失败")
        
        return results
    
    def compare_with_baseline(self, baseline_method='random', greedy=False):
        """
        与基线方法比较 - 修复版（使用TEST_CONFIG_PATH）
        
        Args:
            baseline_method: 基线方法（'random' 或 'greedy_fail_rate'）
            greedy: 是否使用贪心策略（默认False，与训练时评估一致）
        """
        # 生成模型调度
        model_schedule, model_time, _ = self.schedule_test_case(
            greedy=greedy,
            verbose=False,
            use_test_config_path=True
        )
        
        # 基线调度
        if baseline_method == 'random':
            baseline_schedule, baseline_time = self.random_baseline()
        elif baseline_method == 'greedy_fail_rate':
            baseline_schedule, baseline_time = self.greedy_fail_rate_baseline()
        else:
            raise ValueError(f"未知基线方法: {baseline_method}")
        
        # 计算改进
        improvement = (baseline_time - model_time) / baseline_time * 100 if baseline_time > 0 else 0.0
        
        print(f"\n比较结果 ({baseline_method}基线):")
        print(f"模型调度时间: {model_time:.2f}s")
        print(f"基线调度时间: {baseline_time:.2f}s")
        print(f"改进: {improvement:.1f}%")
        print(f"模型调度: {format_sequence_for_copy(model_schedule)}")
        print(f"基线调度: {format_sequence_for_copy(baseline_schedule)}")
        
        return {
            'model_time': model_time,
            'baseline_time': baseline_time,
            'improvement': improvement,
            'model_schedule': model_schedule,
            'baseline_schedule': baseline_schedule
        }
    
    def random_baseline(self):
        """
        随机基线 - 修复版（使用TEST_CONFIG_PATH）
        """
        # 重置环境
        state = self.env.reset(test_config_path=self.inference_test_config_path)
        
        test_items = self.env.test_items
        constraints = self.env.constraints
        
        # 处理约束格式
        if isinstance(constraints, dict):
            constraint_list = constraints.get('sequential', [])
        else:
            constraint_list = constraints if constraints else []
        
        available = list(range(len(test_items)))
        schedule = []
        completed = set()
        
        while len(schedule) < len(test_items):
            # 过滤受约束的测试项
            valid = []
            for test_id in available:
                if test_id not in completed:
                    # 检查约束
                    constraints_satisfied = True
                    for constraint in constraint_list:
                        if isinstance(constraint, (list, tuple)) and len(constraint) == 2:
                            i, j = constraint
                            if j == test_id and i not in completed:
                                constraints_satisfied = False
                                break
                    
                    if constraints_satisfied:
                        valid.append(test_id)
            
            if not valid:
                break
            
            # 随机选择
            chosen = np.random.choice(valid)
            schedule.append(chosen)
            completed.add(chosen)
        
        # 评估序列真实耗时
        total_time, _, _ = self.sequence_evaluator.evaluate_sequence(schedule, initial_state=state)
        
        return schedule, total_time

    def _build_id_to_index_map(self) -> Dict[int, int]:
        """构建测试项 ID 到环境索引的映射（与当前 test_items 顺序一致）。"""
        mapping = {}
        for idx, item in enumerate(getattr(self.env, 'test_items', [])):
            mapping[int(item.get('id', idx))] = int(idx)
        return mapping

    def evaluate_sequence_metrics_by_ids(self, seq_ids: List[int]) -> Dict:
        """
        统一评估指定ID序列的耗时与操作数量（含仪器操作数量），并返回操作画像。
        返回：
          - total_time
          - total_ops（全部JSP操作）
          - instrument_ops（instrument_id>=0）
          - operation_profile（按测试项聚合的仪器操作计数）
          - operation_time_profile（按操作类别聚合的耗时统计）
        """
        self.env.reset(test_config_path=self.inference_test_config_path)
        id_to_idx = self._build_id_to_index_map()
        seq_indices = [id_to_idx[x] for x in seq_ids if x in id_to_idx]
        if len(seq_indices) != len(seq_ids):
            return {
                'total_time': float('inf'),
                'total_ops': 0.0,
                'instrument_ops': 0.0,
                'operation_profile': {},
            }

        total_time, _, eval_info = self.sequence_evaluator.evaluate_sequence(seq_indices)

        total_ops = 0
        instrument_ops = 0
        operation_profile = {}  # {"ID=xx 名称=yy": {"op_signature": count}}
        operation_time_profile = {}  # {"op_label": {"count": int, "time_cost": float}}
        step_traces = eval_info.get('step_traces', []) if isinstance(eval_info, dict) else []
        for trace in step_traces:
            step_idx = int(trace.get('step', -1)) if isinstance(trace, dict) else -1
            if 0 <= step_idx < len(seq_ids):
                test_id = int(seq_ids[step_idx])
            else:
                test_id = int(trace.get('action_index', -1)) if isinstance(trace, dict) else -1
            test_name = str(trace.get('test_name', f"Test_{test_id}")) if isinstance(trace, dict) else f"Test_{test_id}"
            test_key = f"ID={test_id} 名称={test_name}"
            if test_key not in operation_profile:
                operation_profile[test_key] = {}

            schedule_ops = trace.get('schedule_ops', []) if isinstance(trace, dict) else []
            for op in schedule_ops:
                total_ops += 1
                inst_id = op.get('instrument_id', -1) if isinstance(op, dict) else -1
                try:
                    inst_val = int(inst_id)
                except (TypeError, ValueError):
                    inst_val = -1
                if inst_val >= 0:
                    instrument_ops += 1
                    op_action = str(op.get('action', '')) if isinstance(op, dict) else ''
                    op_name = str(op.get('operation_name', '')) if isinstance(op, dict) else ''
                    op_label = op_action if op_action else op_name
                    if not op_label:
                        op_label = "UNKNOWN_OP"
                    op_params = op.get('parameters', {}) if isinstance(op, dict) else {}
                    if not isinstance(op_params, dict):
                        op_params = {}
                    op_time_cost = op.get('time_cost', 0.0) if isinstance(op, dict) else 0.0
                    try:
                        op_time_cost = float(op_time_cost)
                    except (TypeError, ValueError):
                        op_time_cost = 0.0

                    # 聚合“操作类别耗时画像”
                    if op_label not in operation_time_profile:
                        operation_time_profile[op_label] = {"count": 0, "time_cost": 0.0}
                    operation_time_profile[op_label]["count"] += 1
                    operation_time_profile[op_label]["time_cost"] += op_time_cost

                    if op_params:
                        params_text = ",".join([f"{k}={op_params[k]}" for k in sorted(op_params.keys())])
                        op_signature = f"inst={inst_val}|op={op_label}|params={params_text}"
                    else:
                        op_signature = f"inst={inst_val}|op={op_label}"
                    operation_profile[test_key][op_signature] = operation_profile[test_key].get(op_signature, 0) + 1

        # 兜底：若未拿到step_traces，则回退到聚合值
        if total_ops == 0 and isinstance(eval_info, dict):
            total_ops = int(eval_info.get('actual_operation_count', eval_info.get('schedule_length', 0)))
            instrument_ops = total_ops

        # 计算每类操作平均耗时
        operation_time_profile_out = {}
        for op_label, stats in operation_time_profile.items():
            cnt = int(stats.get("count", 0))
            t = float(stats.get("time_cost", 0.0))
            operation_time_profile_out[op_label] = {
                "count": cnt,
                "time_cost": t,
                "avg_time_cost": (t / cnt) if cnt > 0 else 0.0,
            }

        return {
            'total_time': float(total_time),
            'total_ops': float(total_ops),
            'instrument_ops': float(instrument_ops),
            'operation_profile': operation_profile,
            'operation_time_profile': operation_time_profile_out,
        }

    def export_optimized_test_case_json(
        self,
        seq_ids: List[int],
        output_json: Optional[str] = None,
        *,
        output_dir: Optional[str] = None,
    ) -> Dict:
        """
        依据最优测试项 ID 排序，生成优化后的内容 JSON（testInfo/testSequence/type）。

        Args:
            seq_ids: 测试项 ID 序列（与 schedule_test_case 返回值一致）
            output_json: 输出路径；默认根据推理 YAML 名写入 output/infer/
            output_dir: 未指定 output_json 时使用的目录

        Returns:
            convert_yaml_sequence_to_content_json 的摘要字典
        """
        from utils.test_case_content_json import (
            convert_yaml_sequence_to_content_json,
            resolve_optimized_json_output_path,
        )

        yaml_path = self.inference_test_config_path
        if not yaml_path or not os.path.isfile(yaml_path):
            raise FileNotFoundError(f"推理 YAML 不存在，无法导出 JSON: {yaml_path!r}")

        if not seq_ids:
            raise ValueError("序列为空，无法生成测试用例 JSON")

        out_dir = output_dir or getattr(self.config, "INFER_OUTPUT_JSON_DIR", None)
        out_path = resolve_optimized_json_output_path(
            yaml_path,
            output_json,
            output_dir=out_dir,
        )
        summary = convert_yaml_sequence_to_content_json(
            yaml_path,
            [int(x) for x in seq_ids],
            out_path,
            config=self.config,
        )
        return summary
    
    def greedy_fail_rate_baseline(self):
        """
        贪心失败率基线(fail-to-stop) - 修复版（使用TEST_CONFIG_PATH）
        """
        # 重置环境
        state = self.env.reset(test_config_path=self.inference_test_config_path)
        
        test_items = self.env.test_items
        constraints = self.env.constraints
        
        # 处理约束格式
        if isinstance(constraints, dict):
            constraint_list = constraints.get('sequential', [])
        else:
            constraint_list = constraints if constraints else []
        
        available = list(range(len(test_items)))
        schedule = []
        completed = set()
        
        while len(schedule) < len(test_items):
            # 过滤受约束的测试项
            valid = []
            for test_id in available:
                if test_id not in completed:
                    # 检查约束
                    constraints_satisfied = True
                    for constraint in constraint_list:
                        if isinstance(constraint, (list, tuple)) and len(constraint) == 2:
                            i, j = constraint
                            if j == test_id and i not in completed:
                                constraints_satisfied = False
                                break
                    
                    if constraints_satisfied:
                        valid.append(test_id)
            
            if not valid:
                break
            
            # 选择失败率最高的（如果test_item有fail_rate属性）
            fail_rates = []
            for test_id in valid:
                # 尝试从test_item中获取fail_rate
                if test_id < len(test_items):
                    test_item = test_items[test_id]
                    if isinstance(test_item, dict):
                        fail_rate = test_item.get('fail_rate', 0.0)
                    else:
                        fail_rate = getattr(test_item, 'fail_rate', 0.0)
                    fail_rates.append(fail_rate)
                else:
                    fail_rates.append(0.0)
            
            chosen = valid[np.argmax(fail_rates)] if fail_rates else valid[0]
            schedule.append(chosen)
            completed.add(chosen)
        
        # 评估序列真实耗时
        total_time, _, _ = self.sequence_evaluator.evaluate_sequence(schedule, initial_state=state)
        
        return schedule, total_time


def main():
    """主函数"""
    import argparse
    import os

    parser = argparse.ArgumentParser(
        description="策略推理：权重来自 checkpoint；测试 YAML 优先级为 "
        "--test-config > config.INFER_TEST_CONFIG_PATH > config.TEST_CONFIG_PATH。"
    )
    parser.add_argument(
        "model",
        nargs="?",
        default=None,
        help="模型 .pth 路径（默认使用 config.INFER_MODEL_PATH）",
    )
    parser.add_argument(
        "--test-config",
        dest="test_config",
        default=None,
        metavar="YAML",
        help="临时指定推理 YAML（最高优先级；持久配置请用 config.INFER_TEST_CONFIG_PATH）",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="全局随机种子（默认 config.SEED；影响 test_items 重排等）",
    )
    parser.add_argument(
        "--no-seed-deterministic",
        action="store_true",
        help="关闭 cuDNN 确定性",
    )
    parser.add_argument(
        "--output-json",
        dest="output_json",
        default=None,
        metavar="PATH",
        help="最优排序对应的内容 JSON 输出路径（默认 output/infer/{yaml}_optimized.json）",
    )
    parser.add_argument(
        "--output-dir",
        dest="output_dir",
        default=None,
        metavar="DIR",
        help="未指定 --output-json 时，JSON 写入此目录（默认 output/infer）",
    )
    parser.add_argument(
        "--no-export-json",
        action="store_true",
        help="跳过根据最优排序生成测试用例 JSON",
    )
    args = parser.parse_args()

    from utils.seed_utils import (
        resolve_experiment_seed,
        seed_deterministic_enabled,
        set_global_seed,
    )

    exp_seed = resolve_experiment_seed(config, args.seed)
    det = seed_deterministic_enabled(config, cli_disable=args.no_seed_deterministic)
    set_global_seed(exp_seed, deterministic=det)

    model_path = args.model or getattr(config, "INFER_MODEL_PATH", None)
    if model_path and not os.path.exists(model_path):
        print(f"❌ 模型文件不存在: {model_path}")
        return

    cli_yaml = None
    if args.test_config:
        cli_yaml = os.path.abspath(os.path.normpath(args.test_config))
        if not os.path.isfile(cli_yaml):
            print(f"❌ 测试配置不存在: {cli_yaml}")
            return
        print(f"📄 CLI 指定推理 YAML: {cli_yaml}")

    engine = InferenceEngine(config, model_path=model_path, test_config_path=cli_yaml)
    
    # 🔧 显示最终使用的模型路径
    print("\n" + "=" * 70)
    print("📊 推理配置")
    print("=" * 70)
    print(f"🎲 随机种子: {exp_seed} (deterministic={det})")
    if engine._model_loaded and engine._loaded_model_path:
        print(f"✅ 已加载模型: {engine._loaded_model_path}")
    else:
        print(f"⚠️ 模型未加载，使用随机初始化的权重")
        if model_path:
            print(f"   指定的模型路径: {model_path}")
    print(f"   训练用套件 (TEST_CONFIG_PATH): {getattr(config, 'TEST_CONFIG_PATH', '')}")
    infer_cfg = getattr(config, "INFER_TEST_CONFIG_PATH", None)
    if infer_cfg:
        print(f"   推理专用配置 (INFER_TEST_CONFIG_PATH): {infer_cfg}")
    print(f"   实际推理加载 YAML: {engine.inference_test_config_path}")
    print(f"   使用动态图: {getattr(config, 'USE_DYNAMIC_GRAPH', True)}")
    print(f"   使用随机序列: {getattr(config, 'INFER_USE_RANDOM_SEQUENCE', False)}")
    print(f"   使用贪心策略: {getattr(config, 'INFER_USE_GREEDY', True)}")
    print(f"   采样温度: {getattr(config, 'INFER_TEMPERATURE', 0.7)}")
    print(f"   推理次数: {getattr(config, 'INFER_NUM_SAMPLES', 10)}")
    print("=" * 70)
    
    print("\n🚀 开始推理（使用上述「实际推理加载 YAML」）")
    
    # 🆕 从config读取推理次数和策略设置
    infer_num_samples = getattr(config, 'INFER_NUM_SAMPLES', 10)
    infer_use_greedy = getattr(config, 'INFER_USE_GREEDY', True)
    infer_temperature = getattr(config, 'INFER_TEMPERATURE', 0.7)
    
    # 🆕 多次推理并收集结果
    results = []
    print(f"\n📊 执行 {infer_num_samples} 次推理...")
    for i in range(infer_num_samples):
        if infer_num_samples > 1:
            print(f"   推理 {i+1}/{infer_num_samples}...", end='\r')
        schedule, total_time, details = engine.schedule_test_case(
            greedy=infer_use_greedy,
            verbose=False if infer_num_samples > 1 else True,  # 多次推理时不打印详细信息
            use_test_config_path=True
        )
        model_metrics = engine.evaluate_sequence_metrics_by_ids(schedule)
        results.append({
            'sequence': schedule,
            'total_time': total_time,
            'inference_time': details.get('inference_time', 0.0),
            'instrument_ops': model_metrics['instrument_ops'],
            'total_ops': model_metrics['total_ops'],
            'operation_profile': model_metrics.get('operation_profile', {}),
            'details': details
        })
    
    if infer_num_samples > 1:
        print()  # 换行
    
    # 🆕 计算统计量
    times = [r['total_time'] for r in results]
    inference_times = [r['inference_time'] for r in results]
    
    # 找到最优结果
    best_idx = np.argmin(times)
    best_result = results[best_idx]
    
    # 计算统计量
    stats = {
        'num_samples': infer_num_samples,
        'total_time': {
            'mean': np.mean(times),
            'std': np.std(times),
            'min': np.min(times),
            'max': np.max(times),
            'median': np.median(times),
            'best': times[best_idx]
        },
        'inference_time': {
            'mean': np.mean(inference_times),
            'std': np.std(inference_times),
            'min': np.min(inference_times),
            'max': np.max(inference_times),
            'median': np.median(inference_times)
        }
    }

    # 🆕 随机序列对照：次数与推理次数一致
    random_results = []
    print(f"\n🎲 执行 {infer_num_samples} 次随机序列对照评估...")
    for i in range(infer_num_samples):
        if infer_num_samples > 1:
            print(f"   随机对照 {i+1}/{infer_num_samples}...", end='\r')
        random_schedule_idx, random_total_time = engine.random_baseline()
        random_seq_ids = [
            engine.env.test_items[idx].get('id', idx)
            for idx in random_schedule_idx
            if 0 <= idx < len(engine.env.test_items)
        ]
        random_metrics = engine.evaluate_sequence_metrics_by_ids(random_seq_ids)
        random_results.append({
            'sequence': random_seq_ids,
            'total_time': float(random_total_time),
            'instrument_ops': float(random_metrics['instrument_ops']),
            'total_ops': float(random_metrics['total_ops']),
            'operation_profile': random_metrics.get('operation_profile', {}),
        })
    if infer_num_samples > 1:
        print()
    
    # 打印结果
    print(f"\n✅ 推理完成!")
    print(f"\n📊 统计结果（{infer_num_samples} 次推理）:")
    print(f"   序列执行时间:")
    print(f"     平均: {stats['total_time']['mean']:.4f} ± {stats['total_time']['std']:.4f}s")
    print(f"     中位数: {stats['total_time']['median']:.4f}s")
    print(f"     最小值: {stats['total_time']['min']:.4f}s")
    print(f"     最大值: {stats['total_time']['max']:.4f}s")
    print(f"     最优: {stats['total_time']['best']:.4f}s")
    
    print(f"\n   推理时间（构建图网络到生成序列）:")
    print(f"     平均: {stats['inference_time']['mean']:.4f} ± {stats['inference_time']['std']:.4f}s")
    print(f"     中位数: {stats['inference_time']['median']:.4f}s")
    print(f"     最小值: {stats['inference_time']['min']:.4f}s")
    print(f"     最大值: {stats['inference_time']['max']:.4f}s")
    
    print(f"\n🏆 最优结果:")
    print(f"   调度序列: {format_sequence_for_copy(best_result['sequence'])}")
    print(f"   总时间: {best_result['total_time']:.4f}s")
    print(f"   推理时间: {best_result['inference_time']:.4f}s")
    print(f"   仪器操作数: {int(best_result.get('instrument_ops', 0))}")
    print(f"   总操作数: {int(best_result.get('total_ops', 0))}")
    print(f"   测试项数: {best_result['details']['num_tests']}")
    print(f"   使用动态图: {best_result['details']['use_dynamic_graph']}")

    # 🆕 模型 vs 随机对照（时间 + 仪器操作数量）
    model_times = np.array([r['total_time'] for r in results], dtype=float)
    model_inst_ops = np.array([r.get('instrument_ops', 0.0) for r in results], dtype=float)
    random_times = np.array([r['total_time'] for r in random_results], dtype=float)
    random_inst_ops = np.array([r.get('instrument_ops', 0.0) for r in random_results], dtype=float)
    model_time_mean = float(np.mean(model_times)) if len(model_times) > 0 else float('nan')
    random_time_mean = float(np.mean(random_times)) if len(random_times) > 0 else float('nan')
    model_ops_mean = float(np.mean(model_inst_ops)) if len(model_inst_ops) > 0 else float('nan')
    random_ops_mean = float(np.mean(random_inst_ops)) if len(random_inst_ops) > 0 else float('nan')
    time_improve_pct = (
        (random_time_mean - model_time_mean) / random_time_mean * 100.0
        if np.isfinite(random_time_mean) and random_time_mean > 0 else 0.0
    )
    ops_improve_pct = (
        (random_ops_mean - model_ops_mean) / random_ops_mean * 100.0
        if np.isfinite(random_ops_mean) and random_ops_mean > 0 else 0.0
    )

    print(f"\n🆚 模型与随机对照（{infer_num_samples} 次）:")
    print(f"   时间均值: 模型={model_time_mean:.4f}s, 随机={random_time_mean:.4f}s, 改善={time_improve_pct:.2f}%")
    print(f"   仪器操作均值: 模型={model_ops_mean:.2f}, 随机={random_ops_mean:.2f}, 改善={ops_improve_pct:.2f}%")

    # 🆕 仪器操作增减定位：最优模型序列 vs 最优随机序列（按测试项名称）
    if random_results:
        random_best_idx = int(np.argmin([r['total_time'] for r in random_results]))
        random_best = random_results[random_best_idx]
        model_profile = best_result.get('operation_profile', {}) or {}
        random_profile = random_best.get('operation_profile', {}) or {}

        removed_by_test = []
        added_by_test = []
        all_tests = sorted(set(model_profile.keys()) | set(random_profile.keys()))
        for test_key in all_tests:
            m_ops = model_profile.get(test_key, {}) or {}
            r_ops = random_profile.get(test_key, {}) or {}
            all_op_keys = sorted(set(m_ops.keys()) | set(r_ops.keys()))

            removed = []
            added = []
            for op_key in all_op_keys:
                m_cnt = int(m_ops.get(op_key, 0))
                r_cnt = int(r_ops.get(op_key, 0))
                if r_cnt > m_cnt:
                    removed.append((op_key, r_cnt - m_cnt))
                elif m_cnt > r_cnt:
                    added.append((op_key, m_cnt - r_cnt))

            if removed:
                removed_by_test.append((test_key, removed))
            if added:
                added_by_test.append((test_key, added))

        print(f"\n🔧 仪器操作增减定位（最优模型 vs 最优随机）:")
        print(f"   模型最优时间: {best_result['total_time']:.4f}s")
        print(f"   随机最优时间: {random_best['total_time']:.4f}s")
        print(f"   有“操作减少”的测试项数: {len(removed_by_test)}")
        print(f"   有“操作新增”的测试项数: {len(added_by_test)}")

        if removed_by_test:
            show_n = min(30, len(removed_by_test))
            print(f"   被优化掉的仪器操作（前{show_n}个测试项）:")
            for test_key, removed_ops in removed_by_test[:show_n]:
                print(f"     - {test_key}")
                for op_key, cnt in removed_ops:
                    print(f"       * -{cnt} {op_key}")

        if added_by_test:
            show_n = min(30, len(added_by_test))
            print(f"   新增的仪器操作（前{show_n}个测试项）:")
            for test_key, added_ops in added_by_test[:show_n]:
                print(f"     - {test_key}")
                for op_key, cnt in added_ops:
                    print(
                        f"       * +{cnt} {op_key}"
                    )

        # 🆕 操作类别耗时分解：帮助解释“操作数量下降但时间改善有限”
        model_time_profile = best_result.get('operation_time_profile', {}) or {}
        random_time_profile = random_best.get('operation_time_profile', {}) or {}

        def _print_time_profile(title: str, profile: Dict, top_k: int = 8):
            if not profile:
                print(f"\n⏱️ {title}: 无可用耗时数据")
                return
            ranked = sorted(
                profile.items(),
                key=lambda kv: float(kv[1].get('time_cost', 0.0)),
                reverse=True,
            )
            top_items = ranked[:top_k]
            low_items = sorted(
                profile.items(),
                key=lambda kv: float(kv[1].get('avg_time_cost', 0.0))
            )[:top_k]

            print(f"\n⏱️ {title}（按总耗时Top{len(top_items)}）:")
            for op_label, s in top_items:
                print(
                    f"   - {op_label}: 总耗时={float(s.get('time_cost', 0.0)):.4f}s, "
                    f"次数={int(s.get('count', 0))}, "
                    f"均耗时={float(s.get('avg_time_cost', 0.0)):.4f}s"
                )

            print(f"⏱️ {title}（按单次均耗时Bottom{len(low_items)}）:")
            for op_label, s in low_items:
                print(
                    f"   - {op_label}: 均耗时={float(s.get('avg_time_cost', 0.0)):.4f}s, "
                    f"总耗时={float(s.get('time_cost', 0.0)):.4f}s, "
                    f"次数={int(s.get('count', 0))}"
                )

        _print_time_profile("最优模型操作类别耗时", model_time_profile)
        _print_time_profile("最优随机操作类别耗时", random_time_profile)
    
    # 🎯 约束合规性检查结果
    constraint_check = best_result['details'].get('constraint_check', {})
    if constraint_check:
        if constraint_check.get('valid', True):
            print(f"\n✅ 约束检查: {constraint_check.get('summary', '通过')}")
        else:
            print(f"\n⚠️ 约束检查: {constraint_check.get('summary', '未知')}")
            for v in constraint_check.get('violations', []):
                print(f"   [{v['type']}] {v['detail']}")

    # 🆕 依据最优排序导出内容 JSON 测试用例
    if not args.no_export_json:
        try:
            export_summary = engine.export_optimized_test_case_json(
                best_result["sequence"],
                output_json=args.output_json,
                output_dir=args.output_dir,
            )
            print(f"\n📄 已生成优化测试用例 JSON:")
            print(f"   路径: {export_summary['output_json']}")
            print(f"   测试项数: {export_summary['num_test_items']}")
            print(f"   排序: {format_sequence_for_copy(export_summary['sequence_ids'])}")
        except Exception as e:
            print(f"\n⚠️ 导出测试用例 JSON 失败: {e}")
    
    # 可选：基准测试
    # print("\n" + "=" * 70)
    # print("📊 开始基准测试...")
    # print("=" * 70)
    # results = engine.benchmark(num_cases=50, greedy=True)
    
    # 可选：与基线比较
    # print("\n" + "=" * 70)
    # print("📊 与基线比较...")
    # print("=" * 70)
    # comparison = engine.compare_with_baseline(baseline_method='random', greedy=True)


def create_inference_engine(
    config,
    model_path: str,
    test_config_path: str = None,
    runtime_baseline_snapshot=None,
) -> InferenceEngine:
    """
    创建并初始化推理引擎（加载模型）

    Args:
        config: 配置对象
        model_path: 模型路径
        test_config_path: 若提供，作为本次推理 YAML（高于 INFER_TEST_CONFIG_PATH / TEST_CONFIG_PATH）

    Returns:
        engine: 已初始化的推理引擎实例
    """
    return InferenceEngine(
        config,
        model_path=model_path,
        test_config_path=test_config_path,
        runtime_baseline_snapshot=runtime_baseline_snapshot,
    )


def run_single_inference(engine: InferenceEngine, test_config_path: str,
                        temperature: float = None, greedy: bool = None) -> Dict:
    """
    使用已初始化的推理引擎进行单次推理（核心推理逻辑）
    
    Args:
        engine: 已初始化的推理引擎实例
        test_config_path: 测试配置文件路径
        temperature: 采样温度（默认None，从config读取INFER_TEMPERATURE）
        greedy: 是否使用贪心策略（默认None，从config读取INFER_USE_GREEDY）
        
    Returns:
        result: 推理结果字典，包含：
            - sequence: 序列
            - total_time: 总时间（序列执行时间）
            - inference_time: 推理时间（从构建图网络到生成序列）
            - details: 详细信息
    """
    # 临时切换推理 YAML（不修改 config.TEST_CONFIG_PATH，避免与训练数据源混淆）
    original_yaml = engine.inference_test_config_path
    engine.inference_test_config_path = os.path.abspath(os.path.normpath(test_config_path))

    # 🆕 从config读取推理策略设置（如果未传入参数）
    if greedy is None:
        greedy = getattr(engine.config, 'INFER_USE_GREEDY', True)
    if temperature is None:
        temperature = getattr(engine.config, 'INFER_TEMPERATURE', 0.7)
    
    try:
        # 执行推理（核心逻辑）
        schedule, total_time, details = engine.schedule_test_case(
            greedy=greedy,
            temperature=temperature,  # 🆕 直接传入temperature参数
            verbose=False,
            use_test_config_path=True
        )
        
        return {
            'sequence': schedule,
            'total_time': total_time,
            'inference_time': details.get('inference_time', 0.0),
            'details': details
        }
    finally:
        engine.inference_test_config_path = original_yaml


def run_inference(config, model_path: str, test_config_path: str, 
                  temperature: float = None, greedy: bool = None,
                  num_samples: int = 1) -> List[Dict]:
    """
    可调用的推理函数 - 完整流程（包含模型加载）
    
    注意：此函数每次调用都会重新加载模型，适用于单次使用。
    如果需要多次推理，请使用 create_inference_engine + run_single_inference。
    
    Args:
        config: 配置对象
        model_path: 模型路径
        test_config_path: 测试配置文件路径
        temperature: 采样温度（默认None，从config读取INFER_TEMPERATURE）
        greedy: 是否使用贪心策略（默认None，从config读取INFER_USE_GREEDY）
        num_samples: 采样次数（默认1，多次采样时取最优）
        
    Returns:
        results: 结果列表，每个结果包含：
            - sequence: 序列
            - total_time: 总时间
            - details: 详细信息
    """
    # 🆕 从config读取推理策略设置（如果未传入参数）
    if greedy is None:
        greedy = getattr(config, 'INFER_USE_GREEDY', True)
    if temperature is None:
        temperature = getattr(config, 'INFER_TEMPERATURE', 0.7)
    # 创建推理引擎（会加载模型）
    engine = create_inference_engine(config, model_path, test_config_path)
    
    results = []
    
    try:
        # 多次采样，取最优
        sequences = []
        times = []
        details_list = []
        inference_times = []
        
        for _ in range(num_samples):
            result = run_single_inference(
                engine=engine,
                test_config_path=test_config_path,
                temperature=temperature,
                greedy=greedy
            )
            sequences.append(result['sequence'])
            times.append(result['total_time'])
            inference_times.append(result['inference_time'])
            details_list.append(result['details'])
        
        # 选择最优序列
        if num_samples > 1:
            best_idx = np.argmin(times)
            best_sequence = sequences[best_idx]
            best_time = times[best_idx]
            best_details = details_list[best_idx]
            avg_inference_time = np.mean(inference_times)
        else:
            best_sequence = sequences[0]
            best_time = times[0]
            best_details = details_list[0]
            avg_inference_time = inference_times[0]
        
        results.append({
            'sequence': best_sequence,
            'total_time': best_time,
            'details': best_details,
            'inference_time': avg_inference_time,  # 🆕 添加推理时间
            'all_samples': [{'sequence': s, 'time': t} for s, t in zip(sequences, times)] if num_samples > 1 else None
        })

        if getattr(config, "INFER_EXPORT_OPTIMIZED_JSON", True):
            try:
                export_summary = engine.export_optimized_test_case_json(
                    best_sequence,
                    output_json=getattr(config, "INFER_OUTPUT_JSON_PATH", None),
                    output_dir=getattr(config, "INFER_OUTPUT_JSON_DIR", None),
                )
                results[-1]["optimized_test_case_json"] = export_summary
            except Exception as e:
                results[-1]["optimized_test_case_json_error"] = str(e)
    
    finally:
        pass  # 引擎会在函数结束时自动清理
    
    return results


if __name__ == "__main__":
    main()
