"""
多数据源采样器 - 用于多数据源混合训练

在每个训练步骤中，从配置的多个数据源中选择一个，
实现 shuffled_round_robin（打散轮训）/ round_robin（轮流）/ weighted_random（加权随机）策略。
"""

import numpy as np
import os
from typing import Dict, List, Optional


class MultiSourceSampler:
    """
    多数据源采样器

    用法：
        sampler = MultiSourceSampler(config)
        source = sampler.next()  # 返回当前数据源字典
        config.TEST_CONFIG_PATH = source['test_config_path']
    """

    def __init__(self, config):
        """
        Args:
            config: 配置对象，需要包含 TRAINING_SOURCES 和 MULTI_SOURCE_STRATEGY
        """
        self.config = config
        self.sources = getattr(config, 'TRAINING_SOURCES', [])
        self.strategy = getattr(config, 'MULTI_SOURCE_STRATEGY', 'shuffled_round_robin')
        self.steps_per_source = max(1, int(getattr(config, 'MULTI_SOURCE_STEPS_PER_SOURCE', 1)))

        # 过滤出 test_config_path 存在的数据源
        self.valid_sources = []
        for src in self.sources:
            path = src.get('test_config_path', '')
            if os.path.exists(path):
                self.valid_sources.append(src)
            else:
                print(f"  [MultiSourceSampler] 跳过不存在的数据源: {src.get('name', '?')} ({path})")

        if len(self.valid_sources) == 0:
            print("[MultiSourceSampler] 警告: 没有可用的训练数据源!")

        self._sequential_index = 0
        # round_robin 状态
        self._rr_index = 0
        # shuffled_round_robin 状态
        self._shuffle_order: List[int] = []
        self._shuffle_pos = 0

        # 计算归一化权重（用于 weighted_random）
        weights = [src.get('weight', 1.0) for src in self.valid_sources]
        total = sum(weights)
        self._weights = [w / total for w in weights] if total > 0 else []

        # 统计
        self._source_counts: Dict[str, int] = {src['name']: 0 for src in self.valid_sources}
        self._total_samples = 0
        # 同源连续采样状态
        self._current_source: Optional[Dict] = None
        self._remaining_hold_steps = 0

        self._print_info()

    def _refill_shuffle_order(self):
        """补充一轮随机打散顺序（确保每轮覆盖全部数据源一次）。"""
        n = len(self.valid_sources)
        if n <= 0:
            self._shuffle_order = []
            self._shuffle_pos = 0
            return
        self._shuffle_order = np.random.permutation(n).tolist()
        self._shuffle_pos = 0

    def _print_info(self):
        print(f"\n[MultiSourceSampler] 初始化完成:")
        print(f"  策略: {self.strategy}")
        print(f"  同源连续步数: {self.steps_per_source}")
        print(f"  可用数据源: {len(self.valid_sources)} 个")
        for i, src in enumerate(self.valid_sources):
            w = self._weights[i] if self._weights else 0
            print(f"    {i+1}. {src['name']}: {src['test_config_path']} (权重={w:.2f})")

    def _pick_new_source(self) -> Dict:
        """根据策略选择一个新的数据源。"""
        if self.strategy == 'sequential':
            idx = min(self._sequential_index, len(self.valid_sources) - 1)
            return self.valid_sources[idx]
        if self.strategy == 'shuffled_round_robin':
            if self._shuffle_pos >= len(self._shuffle_order):
                self._refill_shuffle_order()
            source = self.valid_sources[self._shuffle_order[self._shuffle_pos]]
            self._shuffle_pos += 1
        elif self.strategy == 'round_robin':
            source = self.valid_sources[self._rr_index]
            self._rr_index = (self._rr_index + 1) % len(self.valid_sources)
        else:  # weighted_random
            idx = np.random.choice(len(self.valid_sources), p=self._weights)
            source = self.valid_sources[idx]
        return source

    def next(self) -> Optional[Dict]:
        """
        选择下一个训练数据源

        Returns:
            数据源字典，包含 name, test_config_path, pretrain_csv, weight
            如果没有可用数据源返回 None
        """
        if len(self.valid_sources) == 0:
            return None

        if self._current_source is None or self._remaining_hold_steps <= 0:
            if (
                self.strategy == 'sequential'
                and self._current_source is not None
                and self._remaining_hold_steps <= 0
                and self._sequential_index < len(self.valid_sources) - 1
            ):
                self._sequential_index += 1
            self._current_source = self._pick_new_source()
            self._remaining_hold_steps = self.steps_per_source

        source = self._current_source
        self._remaining_hold_steps -= 1

        # 更新统计
        self._source_counts[source['name']] = self._source_counts.get(source['name'], 0) + 1
        self._total_samples += 1

        return source

    def get_statistics(self) -> Dict:
        """获取数据源使用统计"""
        stats = {
            'total_samples': self._total_samples,
            'source_counts': dict(self._source_counts),
        }
        if self._total_samples > 0:
            stats['source_ratios'] = {
                name: count / self._total_samples
                for name, count in self._source_counts.items()
            }
        return stats

    def print_statistics(self):
        """打印数据源使用统计"""
        stats = self.get_statistics()
        print(f"\n[MultiSourceSampler] 数据源使用统计 (共 {stats['total_samples']} 步):")
        for name, count in stats['source_counts'].items():
            ratio = count / stats['total_samples'] * 100 if stats['total_samples'] > 0 else 0
            print(f"  {name}: {count} 次 ({ratio:.1f}%)")

