"""
相对奖励计算器 - GSPO核心组件
在现有奖励基础上计算组内相对优势
"""

import torch
import numpy as np
from typing import Optional


class RelativeRewardCalculator:
    """
    GSPO核心：计算组内相对奖励和优势函数
    在现有奖励基础上计算相对优势
    """
    
    def __init__(self, config):
        self.normalization_strategy = getattr(config, 'GSPO_NORM_STRATEGY', 'group_mean_center')
        self.clip_advantages = getattr(config, 'GSPO_CLIP_ADVANTAGES', True)
        self.clip_value = getattr(config, 'GSPO_CLIP_VALUE', 3.0)
        
        # 🆕 异常值处理配置
        self.outlier_removal = getattr(config, 'GSPO_OUTLIER_REMOVAL', True)
        self.outlier_sigma = getattr(config, 'GSPO_OUTLIER_SIGMA', 3.0)
        
        # 与UniversalRewardFunction的兼容性
        self.phase_adjusted_clipping = getattr(config, 'PHASE_ADJUSTED_CLIPPING', True)
        
    def compute_relative_advantages(self, raw_rewards: torch.Tensor, 
                                    reward_phase: Optional[str] = None) -> torch.Tensor:
        """
        计算组内相对优势函数
        
        Args:
            raw_rewards: UniversalRewardFunction计算的原始奖励
            reward_phase: 当前奖励函数的阶段（可选）
            
        Returns:
            advantages: 归一化后的优势函数
        """
        if len(raw_rewards) < 2:
            return torch.zeros_like(raw_rewards)

        # 默认策略：组内样本减组内均值，保留最直接的区分度。
        if self.normalization_strategy in ('group_mean_center', 'mean', 'simple'):
            advantages = raw_rewards - raw_rewards.mean()
        else:
            # 兼容旧策略：基于 numpy 的归一化实现
            if raw_rewards.requires_grad:
                rewards_np = raw_rewards.detach().cpu().numpy()
            else:
                rewards_np = raw_rewards.cpu().numpy()
            rewards_cleaned = self._remove_outliers_3sigma(rewards_np)

            if self.normalization_strategy == 'rank':
                adv_np = self._rank_normalization(rewards_cleaned)
            elif self.normalization_strategy == 'median':
                adv_np = self._median_normalization(rewards_cleaned)
            elif self.normalization_strategy == 'zscore':
                adv_np = self._zscore_normalization(rewards_cleaned)
            else:
                # 未识别策略时回退为“组内样本减组内均值”
                adv_np = rewards_cleaned - np.mean(rewards_cleaned)

            advantages = torch.tensor(adv_np, dtype=torch.float32, device=raw_rewards.device)
        
        # 根据奖励阶段调整裁剪值
        if self.phase_adjusted_clipping and reward_phase:
            clip_value = self._get_phase_aware_clip_value(reward_phase)
        else:
            clip_value = self.clip_value
        
        # 可选：裁剪优势值
        if self.clip_advantages:
            advantages = torch.clamp(advantages, -clip_value, clip_value)
        
        return advantages
    
    def _median_normalization(self, rewards):
        """中位数归一化"""
        median = np.median(rewards)
        if median == 0:
            return rewards - np.mean(rewards)
        return (rewards - median) / (np.abs(median) + 1e-8)
    
    def _rank_normalization(self, rewards):
        """排名归一化"""
        ranks = np.argsort(np.argsort(rewards))
        normalized = (ranks - np.mean(ranks)) / (np.std(ranks) + 1e-8)
        return normalized
    
    def _zscore_normalization(self, rewards):
        """Z-score归一化"""
        mean = np.mean(rewards)
        std = np.std(rewards)
        if std == 0:
            return rewards - mean
        return (rewards - mean) / (std + 1e-8)
    
    def _remove_outliers_3sigma(self, rewards):
        """
        使用3sigma准则检测并处理异常值
        
        3sigma准则：如果 |x - mean| > N * std，则认为是异常值（N由配置决定，默认3）
        处理方式：将异常值替换为边界值（mean ± N*std）
        
        Args:
            rewards: 原始奖励数组
            
        Returns:
            cleaned_rewards: 清理后的奖励数组（异常值被替换为边界值）
        """
        if not self.outlier_removal:
            return rewards
        
        if len(rewards) < 3:
            # 样本太少，无法进行异常值检测
            return rewards
        
        rewards = np.array(rewards)
        mean = np.mean(rewards)
        std = np.std(rewards)
        
        # 如果标准差为0或太小，说明所有值相同，无需处理
        if std < 1e-8:
            return rewards
        
        # 计算N*sigma边界（N由配置决定，默认3）
        lower_bound = mean - self.outlier_sigma * std
        upper_bound = mean + self.outlier_sigma * std
        
        # 检测异常值
        outliers_mask = (rewards < lower_bound) | (rewards > upper_bound)
        num_outliers = np.sum(outliers_mask)
        
        # 创建清理后的数组
        cleaned_rewards = rewards.copy()
        
        if num_outliers > 0:
            # 将异常值替换为边界值
            cleaned_rewards[rewards < lower_bound] = lower_bound
            cleaned_rewards[rewards > upper_bound] = upper_bound
            
            # 🆕 提醒：检测到异常值
            outlier_indices = np.where(outliers_mask)[0]
            outlier_values = rewards[outliers_mask]
            outlier_types = ['下界' if rewards[i] < lower_bound else '上界' for i in outlier_indices]
            
            print(f"⚠️  异常值检测提醒（3sigma准则，sigma={self.outlier_sigma}）:")
            print(f"   检测到 {num_outliers}/{len(rewards)} 个异常值")
            print(f"   统计信息: 均值={mean:.4f}, 标准差={std:.4f}")
            print(f"   边界范围: [{lower_bound:.4f}, {upper_bound:.4f}]")
            for idx, (orig_idx, orig_val, outlier_type) in enumerate(zip(outlier_indices, outlier_values, outlier_types)):
                new_val = lower_bound if orig_val < lower_bound else upper_bound
                print(f"   异常值[{orig_idx}]: {orig_val:.4f} ({outlier_type}) → {new_val:.4f}")
        
        return cleaned_rewards
    
    def _get_phase_aware_clip_value(self, phase):
        """根据奖励阶段调整裁剪值"""
        if phase == 'exploration':
            return self.clip_value * 1.5  # 探索阶段允许更大范围
        elif phase == 'optimization':
            return self.clip_value * 1.0  # 优化阶段使用默认
        elif phase == 'refinement':
            return self.clip_value * 0.7  # 精细调优阶段减小范围
        else:
            return self.clip_value

