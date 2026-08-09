"""
模型工具函数 - 公共模块

包含模型加载、数据源标识等通用工具函数，
供 unified_rl_train.py 等脚本复用。
"""
import torch
import os
import sys

# 添加项目根路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Any, Dict, List, Optional, Set

from config import Config
from models.policy_network import AutoregressivePolicyNetwork


def get_data_source_identifier(config):
    """
    根据数据源（测试配置文件）生成标识符
    
    优先级：TEST_CONFIG_PATH > 'default'
    
    Args:
        config: 配置对象
        
    Returns:
        identifier: 数据源标识符字符串
    """
    test_config_path = getattr(config, 'TEST_CONFIG_PATH', None)
    
    # 优先使用YAML测试配置文件名（更直观地反映实际训练数据）
    if test_config_path:
        config_name = os.path.splitext(os.path.basename(test_config_path))[0]
        return config_name
    
    # 如果都没有，使用默认标识符
    return 'default'


def get_multi_source_training_tag(
    config: Any,
    *,
    require_existing_paths: bool = True,
) -> str:
    """
    多数据源 checkpoint / 日志标签，如 HCE8055+HCE8056+HCE4644。
    顺序与 config.TRAINING_SOURCES 一致；默认仅含 YAML 路径存在的数据源。
    """
    joiner = str(getattr(config, "MULTI_SOURCE_CHECKPOINT_TAG_JOIN", "+"))
    sources = getattr(config, "TRAINING_SOURCES", None) or []
    names: List[str] = []
    seen: Set[str] = set()
    for src in sources:
        if not isinstance(src, dict):
            continue
        name = str(src.get("name", "")).strip()
        path = str(src.get("test_config_path", "")).strip()
        if not name and path:
            name = os.path.splitext(os.path.basename(path))[0]
        if not name or name in seen:
            continue
        if require_existing_paths and path and not os.path.isfile(path):
            continue
        seen.add(name)
        names.append(name)
    if not names:
        return "universal"
    return joiner.join(names)


def get_training_source_tag(
    config: Any,
    *,
    require_existing_paths: bool = True,
) -> str:
    """单数据源：芯片 ID；多数据源：HCE8055+HCE8056+..."""
    if bool(getattr(config, "MULTI_SOURCE_TRAINING", False)):
        return get_multi_source_training_tag(
            config, require_existing_paths=require_existing_paths
        )
    return get_data_source_identifier(config)


def load_pretrained_model(
    policy_net: AutoregressivePolicyNetwork,
    model_path: str,
    config: Config,
    checkpoint: Optional[Dict[str, Any]] = None,
) -> bool:
    """
    加载预训练模型

    Args:
        policy_net: 策略网络实例
        model_path: 模型路径
        config: 配置对象
        checkpoint: 若已在外部 torch.load，可传入以避免重复读盘；须为完整 checkpoint 字典

    Returns:
        success: 是否成功加载
    """
    if not os.path.exists(model_path):
        print(f"❌ 预训练模型不存在: {model_path}")
        return False

    try:
        if checkpoint is None:
            checkpoint = torch.load(model_path, map_location=config.DEVICE, weights_only=False)
        
        # 尝试加载模型权重（允许部分加载，跳过不匹配的层）
        if 'policy_state_dict' in checkpoint:
            state_dict = checkpoint['policy_state_dict']
        elif 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            # 兼容旧格式（直接是state_dict）
            state_dict = checkpoint
        
        # 手动过滤不匹配的键（处理配置变化导致的尺寸不匹配）
        model_state_dict = policy_net.state_dict()
        filtered_state_dict = {}
        skipped_keys = []
        
        for key, value in state_dict.items():
            if key in model_state_dict:
                # 检查尺寸是否匹配
                if model_state_dict[key].shape == value.shape:
                    filtered_state_dict[key] = value
                else:
                    skipped_keys.append(key)
            else:
                skipped_keys.append(key)
        
        # 加载过滤后的状态字典
        missing_keys, unexpected_keys = policy_net.load_state_dict(filtered_state_dict, strict=False)
        
        # 显示数据源信息（如果存在）
        if 'data_source' in checkpoint:
            print(f"   📊 预训练模型数据源: {checkpoint['data_source']}")
        
        if skipped_keys:
            print(f"⚠️ 已跳过 {len(skipped_keys)} 个不匹配的层（将使用随机初始化）")
            if len(skipped_keys) <= 5:
                for key in skipped_keys:
                    print(f"   - {key}")
        
        if missing_keys:
            print(f"⚠️ 以下层未在checkpoint中找到，将使用随机初始化:")
            for key in missing_keys[:5]:  # 只显示前5个
                print(f"   - {key}")
            if len(missing_keys) > 5:
                print(f"   ... 还有 {len(missing_keys) - 5} 个层")
        
        if unexpected_keys:
            print(f"⚠️ checkpoint中有以下额外层（已忽略）:")
            for key in unexpected_keys[:5]:  # 只显示前5个
                print(f"   - {key}")
            if len(unexpected_keys) > 5:
                print(f"   ... 还有 {len(unexpected_keys) - 5} 个层")
        
        print(f"✅ 已加载预训练模型: {model_path}")
        return True
        
    except Exception as e:
        print(f"❌ 加载预训练模型失败: {e}")
        import traceback
        traceback.print_exc()
        return False

