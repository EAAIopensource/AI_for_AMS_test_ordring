"""
Light-GSPO 训练入口（本开源包仅保留该算法）。
"""

import os
import sys
from datetime import datetime
import argparse

# 添加项目路径（须在 config / torch 之前，以便设置 CUBLAS 工作区）
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.seed_utils import bootstrap_cuda_deterministic_env

bootstrap_cuda_deterministic_env()

import torch

from config import Config
from utils.unified_rl_train_session import run_single_seed_training


def _apply_multi_source_sequential_step_split(config, num_steps: int) -> None:
    """sequential 多源：将总步数均分到各有效数据源（每源连续训练一段）。"""
    if not getattr(config, "MULTI_SOURCE_TRAINING", False):
        return
    if not getattr(config, "MULTI_SOURCE_SEQUENTIAL_AUTO_SPLIT", False):
        return
    if str(getattr(config, "MULTI_SOURCE_STRATEGY", "")).lower() != "sequential":
        return
    n_valid = 0
    for src in getattr(config, "TRAINING_SOURCES", []) or []:
        if not isinstance(src, dict):
            continue
        path = str(src.get("test_config_path", "")).strip()
        if path and os.path.isfile(path):
            n_valid += 1
    if n_valid <= 0:
        return
    per_source = max(1, int(num_steps) // n_valid)
    config.MULTI_SOURCE_STEPS_PER_SOURCE = per_source
    print(
        f"📐 多源 sequential 均分: 总步数 {num_steps} ÷ {n_valid} 源 "
        f"= 每源 {per_source} 步（MULTI_SOURCE_STEPS_PER_SOURCE）"
    )


def main():
    """Light-GSPO 训练主函数"""
    parser = argparse.ArgumentParser(
        description="Light-GSPO 训练脚本（复合时间奖励）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python unified_rl_train.py --num_steps 200
  python unified_rl_train.py --multi-seed --num_steps 200
  python unified_rl_train.py --group_size 8 --gsc
  python unified_rl_train.py --no-gsc
  python unified_rl_train.py --no-multi-seed --seed 123
        """,
    )

    parser.add_argument(
        "--policy-encoder",
        type=str,
        default=None,
        choices=["gnn", "mlp"],
        help="图编码器：gnn 或 mlp，覆盖 config.POLICY_ENCODER_TYPE",
    )
    parser.add_argument(
        "--decoder-type",
        type=str,
        default=None,
        choices=["pointer", "transformer"],
        help="解码器：pointer 或 transformer，覆盖 config.DECODER_TYPE",
    )

    parser.add_argument(
        "--load_pretrained",
        action="store_true",
        help="加载预训练 / 热启动模型",
    )
    parser.add_argument(
        "--pretrained_path",
        type=str,
        default=None,
        help="预训练模型路径",
    )
    parser.add_argument(
        "--num_steps",
        type=int,
        default=None,
        help="训练步数（覆盖配置）",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="批次大小（覆盖配置）",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="设备（覆盖配置）",
    )

    parser.add_argument(
        "--multi_source",
        action="store_true",
        help="启用多数据源混合训练",
    )
    parser.add_argument(
        "--multi_source_strategy",
        type=str,
        default=None,
        choices=["sequential", "shuffled_round_robin", "round_robin", "weighted_random"],
        help="数据源选择策略（默认从 config 读取）",
    )
    parser.add_argument(
        "--multi_source_steps_per_source",
        type=int,
        default=None,
        help="每个数据源连续训练步数（默认从 config 读取）",
    )

    parser.add_argument(
        "--group_size",
        type=int,
        default=None,
        help="Light-GSPO 组大小 G（默认 config）",
    )
    parser.add_argument(
        "--kl_coeff",
        type=float,
        default=None,
        help="KL 系数（多源增量时使用，默认 config）",
    )
    parser.add_argument(
        "--gsc",
        dest="gsc",
        action="store_true",
        default=None,
        help="启用 GSC（组大小控制）；覆盖 config.GSC_ENABLED",
    )
    parser.add_argument(
        "--no-gsc",
        dest="no_gsc",
        action="store_true",
        help="关闭 GSC，保持静态组大小",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="全局随机种子（默认 config.SEED）",
    )
    parser.add_argument(
        "--no-seed-deterministic",
        action="store_true",
        help="关闭 cuDNN 确定性（更快，可复现性下降）",
    )
    parser.add_argument(
        "--multi-seed",
        action="store_true",
        help="启用 config.MULTI_SEED_LIST 多随机种子依次训练",
    )
    parser.add_argument(
        "--no-multi-seed",
        action="store_true",
        help="强制单轮训练（覆盖 config.MULTI_SEED_TRAINING_ENABLED）",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="显式指定随机种子列表，如 --seeds 123 42 456",
    )

    args = parser.parse_args()
    # 本包仅支持 Light-GSPO
    args.algorithm = "light_gspo"

    config = Config()
    from utils.seed_utils import seed_deterministic_enabled
    from utils.multi_seed_training import (
        resolve_training_seeds,
        write_multi_seed_summary,
    )

    training_seeds = resolve_training_seeds(config, args)
    multi_seed_run = len(training_seeds) > 1
    det = seed_deterministic_enabled(config, cli_disable=args.no_seed_deterministic)

    from utils.infer_constraint_mask import clear_infer_session_constraint_mask

    clear_infer_session_constraint_mask(config)

    # 固定提出方法：soft + composite_time
    from utils.constraint_reward_mode import apply_constraint_reward_mode, describe_constraint_reward_mode
    from utils.train_constraint_mode import apply_train_constraint_mode, describe_train_constraint_mode

    apply_train_constraint_mode(config, "soft")
    apply_constraint_reward_mode(config, "composite_time")
    config.RL_ALGORITHM = "light_gspo"

    print("=" * 70)
    print("🚀 Light-GSPO 训练")
    print("=" * 70)
    if multi_seed_run:
        print(f"🎲 多随机种子训练: {training_seeds} (deterministic={det})")
    else:
        print(f"🎲 随机种子: {training_seeds[0]} (deterministic={det})")
    print(f"🔒 训练约束: {describe_train_constraint_mode(config)}")
    print(f"📐 约束奖励: {describe_constraint_reward_mode(config)}")

    if args.policy_encoder is not None:
        config.POLICY_ENCODER_TYPE = str(args.policy_encoder)
        print(f"📐 POLICY_ENCODER_TYPE = {config.POLICY_ENCODER_TYPE}")
    if args.decoder_type is not None:
        config.DECODER_TYPE = str(args.decoder_type)
        print(f"📐 DECODER_TYPE = {config.DECODER_TYPE}")

    if args.device:
        config.DEVICE = torch.device(args.device)

    if args.multi_source:
        config.MULTI_SOURCE_TRAINING = True
        print("🔄 启用多数据源混合训练")
    if args.multi_source_strategy:
        config.MULTI_SOURCE_STRATEGY = args.multi_source_strategy
    if args.multi_source_steps_per_source is not None:
        config.MULTI_SOURCE_STEPS_PER_SOURCE = max(1, int(args.multi_source_steps_per_source))

    num_steps = args.num_steps if args.num_steps else getattr(config, "FINE_TUNE_TOTAL_STEPS", 500)
    batch_size = args.batch_size if args.batch_size else getattr(config, "FINE_TUNE_BATCH_SIZE", 4)
    _apply_multi_source_sequential_step_split(config, num_steps)

    session_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    seed_run_results = []

    for seed_index, exp_seed in enumerate(training_seeds):
        if multi_seed_run:
            print("\n" + "=" * 70)
            print(f"🎲 多种子训练 [{seed_index + 1}/{len(training_seeds)}] seed={exp_seed}")
            print("=" * 70)

        result = run_single_seed_training(
            args,
            config,
            exp_seed=int(exp_seed),
            det=det,
            multi_seed_run=multi_seed_run,
            num_steps=num_steps,
            batch_size=batch_size,
            session_id=session_timestamp if multi_seed_run else None,
        )
        seed_run_results.append(result)

    if multi_seed_run:
        summary_path = write_multi_seed_summary(
            config,
            "light_gspo",
            seed_run_results,
            reward_threshold=float(getattr(config, "RL_PERF_EVAL_REWARD_THRESHOLD", -40.0)),
            timestamp=session_timestamp,
        )
        print(f"\n📊 多种子汇总已保存: {summary_path}")
        if bool(getattr(config, "MULTI_SEED_WRITE_SESSION_MANIFEST", True)):
            manifest_path = os.path.join(
                getattr(config, "LOG_DIR", "./logs"),
                f"ms-{session_timestamp}",
                "session_manifest.json",
            )
            print(f"📋 Session 索引: {manifest_path}")


if __name__ == "__main__":
    main()
