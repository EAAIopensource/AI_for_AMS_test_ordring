"""
Transformer 与 REINFORCE / GSPO（简化 −total_time）对齐的固定行为。

原 config 中同名开关已移除；若需实验分支请改此处常量并全局检索引用。
"""

# GSPO：decoder 为 transformer 且 reward 为 −total_time 时，不完整序列的口径（与 gspo_trainer 一致）
TRANSFORMER_GSPO_SIMPLE_NEGATIVE_TIME_REWARD = True

# 仅当非「简化 −T」分支时，对非完整排列前置拒绝仿真（与 gspo_trainer 中 transformer_strict_perm 一致）
TRANSFORMER_REQUIRE_VALID_PERMUTATION_FOR_REWARD = True

# generate_step 后追加与 REINFORCE 相同的 visit 掩码，避免重复与全掩码退化
TRANSFORMER_MASK_ALIGN_REINFORCE = True

# 非完整排列时是否在组采样内反复重试直至完整（常规训练关闭）
TRANSFORMER_RESAMPLE_UNTIL_COMPLETE = False

# 仅当 RESAMPLE_UNTIL_COMPLETE 为 True 时作为重试上限；常量保留便于日后打开重试时无需再找 magic number
TRANSFORMER_COMPLETE_RESAMPLE_MAX_TRIES = 500
