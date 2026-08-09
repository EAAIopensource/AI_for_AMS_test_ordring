"""单次随机种子 Light-GSPO 训练会话。"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any, Dict

import torch
from torch.utils.tensorboard import SummaryWriter

from RL.light_gspo_trainer import apply_light_gspo_entropy_for_algorithm, light_gspo_train
from RL.lr_scheduler import resolve_rl_lr
from RL.training_curves import save_training_curves
from RL.universal_reward import UniversalRewardFunction
from environment.test_env import ConfigDrivenTestEnvironment
from models.policy_network import AutoregressivePolicyNetwork
from utils.checkpoint_paths import (
    format_policy_checkpoint_name,
    format_policy_latest_checkpoint_name,
    get_policy_arch_tag,
    get_policy_checkpoint_dir,
    get_policy_constraint_encoding_label,
    get_policy_constraint_encoding_tag,
    resolve_existing_policy_file,
    resolve_rl_warmstart_checkpoint_for_source,
)
from utils.constraint_reward_mode import (
    describe_constraint_reward_mode,
    get_constraint_reward_run_tag,
    use_composite_time_reward_for_training,
)
from utils.model_utils import (
    get_data_source_identifier,
    get_training_source_tag,
    load_pretrained_model,
)
from utils.multi_seed_training import should_update_latest_checkpoint
from utils.rl_run_naming import (
    build_rl_training_log_dir,
    build_rl_training_run_name,
    checkpoint_seed_session_kwargs,
)
from utils.seed_utils import set_global_seed


def _print_rl_curriculum_config(config) -> None:
    """打印 RL 课程学习配置。"""
    from RL.rl_curriculum import resolve_rl_curriculum_enabled
    from RL.training_plateau_config import training_plateau_from_config
    from utils.train_constraint_mode import get_train_constraint_mode

    enabled = resolve_rl_curriculum_enabled(config)
    mode = get_train_constraint_mode(config)
    plateau = training_plateau_from_config(config)
    gap = getattr(config, "RL_CURRICULUM_BASELINE_GAP_RATIO", 0.04)
    if not enabled:
        if mode == "hard":
            print("   课程学习: 关闭（全程硬掩码）")
        elif mode == "soft":
            print("   课程学习: 关闭（全程约束奖励）")
        else:
            print("   课程学习: 关闭")
        return
    if mode == "hard":
        print(
            "   课程学习: 先无硬掩码 → "
            f"平台期(win={plateau.window}, persist={plateau.persist_steps}) "
            f"且快于基线≥{float(gap):.1%} 后施加硬掩码"
        )
        return
    print(
        "   课程学习: 先仅测试时间 → "
        f"平台期(win={plateau.window}, persist={plateau.persist_steps}) "
        f"且快于基线≥{float(gap):.1%} 后引入约束奖励"
    )


def _cli_gsc_enabled(args, config) -> bool:
    """Effective GSC flag after optional --gsc / --no-gsc."""
    if getattr(args, "no_gsc", False):
        return False
    if getattr(args, "gsc", None):
        return True
    return bool(getattr(config, "GSC_ENABLED", False))


def create_universal_reward_function(_config, num_steps):
    """创建通用时间奖励函数：reward = -total_time。"""
    return UniversalRewardFunction({"TOTAL_STEPS": num_steps})


def run_single_seed_training(
    args,
    config,
    *,
    exp_seed: int,
    det: bool,
    multi_seed_run: bool,
    num_steps: int,
    batch_size: int,
    session_id: str | None = None,
) -> Dict[str, Any]:
    """执行单轮种子训练：环境创建 → Light-GSPO → 保存 checkpoint → 关闭 writer。"""
    algorithm = "light_gspo"
    args.algorithm = algorithm
    config.RL_ALGORITHM = algorithm
    config.GSPO_USE_STANDARD_GSPO_LOSS = False
    config.GSPO_USE_GRPO_STANDARD_LOSS = False
    apply_light_gspo_entropy_for_algorithm(config, algorithm)

    config.SEED = int(exp_seed)
    set_global_seed(int(exp_seed), deterministic=det)

    env = ConfigDrivenTestEnvironment(config, mode="train")

    print("\n🤖 初始化策略网络...")
    policy_net = AutoregressivePolicyNetwork(config).to(config.DEVICE)

    pretrained_model_path = None
    if args.load_pretrained:
        print("\n📂 查找预训练模型...")
        pretrained_model_path = args.pretrained_path

        if pretrained_model_path is None:
            config_model_path = getattr(config, "PRETRAINED_MODEL_PATH", None)
            if config_model_path and os.path.isfile(config_model_path):
                pretrained_model_path = config_model_path
                print(f"   🔍 使用config指定的预训练模型: {config_model_path}")
            elif config_model_path:
                bn = os.path.basename(config_model_path)
                alt = resolve_existing_policy_file(config, bn)
                if alt:
                    pretrained_model_path = alt
                    print(f"   🔍 按网络结构目录解析预训练模型: {alt}")
                else:
                    print(
                        f"   ⚠️ config.PRETRAINED_MODEL_PATH 不存在且未在子目录找到同名文件: {config_model_path}"
                    )

        if pretrained_model_path is None:
            data_source_id = get_data_source_identifier(config)
            data_source_latest_path = resolve_rl_warmstart_checkpoint_for_source(
                config, data_source_id
            )
            if data_source_latest_path:
                pretrained_model_path = data_source_latest_path
                print(f"   🔍 自动定位到数据源匹配的 RL checkpoint: {data_source_latest_path}")
            else:
                print("   ❌ 未找到可用于热启动的 RL 权重")
                print(
                    f"   📋 已尝试: config.PRETRAINED_MODEL_PATH={getattr(config, 'PRETRAINED_MODEL_PATH', None)}"
                )
                print(
                    f"   📋 已尝试文件名: light_gspo latest 带数据源后缀 {data_source_id}"
                )
                print("   💡 提示：设置 PRETRAINED_MODEL_PATH 或 --pretrained_path 指向已有 .pth")
                pretrained_model_path = None

        if pretrained_model_path and os.path.exists(pretrained_model_path):
            print("\n📂 加载预训练模型到策略网络...")
            if not load_pretrained_model(policy_net, pretrained_model_path, config):
                print("⚠️ 无法加载预训练模型，将从随机初始化开始")
                pretrained_model_path = None
            else:
                print("   ✅ 策略网络已加载预训练模型")
        else:
            print("⚠️ 未找到预训练模型，将从随机初始化开始")
            pretrained_model_path = None
    else:
        print("\n📝 从随机初始化开始（不使用预训练模型）")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    source_tag = get_training_source_tag(config)
    policy_encoder_tag = str(getattr(config, "POLICY_ENCODER_TYPE", "gnn")).lower()
    decoder_tag = str(getattr(config, "DECODER_TYPE", "pointer")).lower()
    arch_tag = get_policy_arch_tag(config)
    cstr_tag = get_policy_constraint_encoding_tag(config)
    rw_tag = get_constraint_reward_run_tag(config)
    run_name = build_rl_training_run_name(
        algorithm=algorithm,
        policy_encoder_tag=policy_encoder_tag,
        decoder_tag=decoder_tag,
        arch_tag=arch_tag,
        cstr_tag=cstr_tag,
        source_tag=source_tag,
        run_timestamp=timestamp,
        exp_seed=int(exp_seed),
        multi_seed_run=multi_seed_run,
        session_id=session_id,
        config=config,
        reward_mode_tag=rw_tag,
    )
    log_category = str(getattr(config, "RL_TRAINING_LOG_CATEGORY", None) or algorithm)
    log_dir = build_rl_training_log_dir(
        config,
        run_name,
        session_id=session_id,
        multi_seed_run=multi_seed_run,
        algorithm=algorithm,
        log_category=log_category,
        exp_seed=int(exp_seed),
    )
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)
    print(f"📊 TensorBoard日志目录: {log_dir}")
    if multi_seed_run and session_id:
        print(f"   多种子 session: ms-{session_id} | seed: {exp_seed}")
    _ckpt_dir = get_policy_checkpoint_dir(config)
    print(f"📁 策略权重保存目录: {_ckpt_dir} (arch={get_policy_arch_tag(config)})")
    print(
        f"   约束学习: {get_policy_constraint_encoding_label(config)} "
        f"({cstr_tag}, TRAIN_CONSTRAINT_MODE={getattr(config, 'TRAIN_CONSTRAINT_MODE', '?')})"
    )
    if use_composite_time_reward_for_training(config):
        print(f"   约束奖励形式: {describe_constraint_reward_mode(config)}")

    print("\n🎯 创建通用奖励函数...")
    universal_reward_fn = create_universal_reward_function(config, num_steps)

    print("\n📋 训练配置:")
    print(f"   算法: LIGHT_GSPO")
    print(f"   总步数: {num_steps}")
    if bool(getattr(config, "RL_FIXED_STEP_TRAINING", False)):
        print("   固定步数: 已启用（稳定性早停关闭，跑满总步数）")
    print(f"   批次大小: {batch_size}")
    print(f"   学习率: {resolve_rl_lr(config)} (RL_LR)")
    print(f"   设备: {config.DEVICE}")
    if use_composite_time_reward_for_training(config):
        print(
            f"   奖励函数: Light GSPO 约束塑造 "
            f"({describe_constraint_reward_mode(config)}, baseline_samples="
            f"{getattr(config, 'GSPO_RANDOM_BASELINE_SAMPLES', 20)})"
        )
    else:
        print("   奖励函数: UniversalRewardFunction（reward = -total_time）")

    if getattr(config, "MULTI_SOURCE_TRAINING", False):
        src_names = [s["name"] for s in getattr(config, "TRAINING_SOURCES", [])]
        print(f"   多数据源训练: 已启用 ({config.MULTI_SOURCE_STRATEGY})")
        print(f"   同源连续步数: {getattr(config, 'MULTI_SOURCE_STEPS_PER_SOURCE', 1)}")
        print(f"   训练数据源: {', '.join(src_names)}")
        print(f"   多源命名标签: {source_tag}")
        if bool(getattr(config, "MULTI_SOURCE_AUTO_INCREMENTAL", False)):
            if args.load_pretrained:
                print("   顺序增量: 已关闭（使用了 --load_pretrained）")
            else:
                print("   顺序增量: 已启用（首源随机 → 后续源自动衔接 + KL）")
    else:
        print(f"   数据源: {source_tag}")

    _gs = getattr(config, "LIGHT_GSPO_GROUP_SIZE", getattr(config, "GSPO_GROUP_SIZE", 8))
    if args.group_size is not None:
        _gs = args.group_size
    print(f"   Light GSPO 组大小: {_gs}")
    print("   采样器: RL/light_group_sampler.py（generate_sequence 直出 log π）")
    print("   策略损失: REINFORCE -E[L_i·A_i]（L_i 为联合 log π，不对 T_i 归一化）")
    _ent_beta = float(getattr(config, "LIGHT_GSPO_ENTROPY_COEFF", 0.0))
    if abs(_ent_beta) > 1e-12:
        print(f"   熵正则: 启用 β={_ent_beta}")
    else:
        print("   熵正则: 关闭")
    print(
        f"   优势: 组内 mean-center（{getattr(config, 'LIGHT_GSPO_NORM_STRATEGY', getattr(config, 'GSPO_NORM_STRATEGY', 'group_mean_center'))}）"
    )

    _kl_cfg = bool(
        getattr(config, "LIGHT_GSPO_ENABLE_KL", getattr(config, "GSPO_ENABLE_KL", False))
    )
    _multi = bool(getattr(config, "MULTI_SOURCE_TRAINING", False))
    _auto_incr = bool(
        getattr(config, "MULTI_SOURCE_AUTO_INCREMENTAL", False)
        and _multi
        and not args.load_pretrained
        and str(getattr(config, "MULTI_SOURCE_STRATEGY", "")).lower() == "sequential"
    )
    _kl_coeff = getattr(config, "LIGHT_GSPO_KL_COEFF", getattr(config, "GSPO_KL_COEFF", 0.0))
    if _auto_incr:
        print(f"   KL: 多源顺序增量 — 首源关闭，切源后启用（coeff={_kl_coeff}）")
    elif _multi and args.load_pretrained and _kl_cfg:
        print(f"   KL: 多源热启动启用（coeff={_kl_coeff}）")
    elif not _multi:
        print("   KL: 关闭（单数据源）")
    else:
        print("   KL: 关闭（多源非增量 / 未 --load_pretrained，coeff=0）")

    _stab = _cli_gsc_enabled(args, config)
    print(f"   GSC: {'已启用 (S→G)' if _stab else '已关闭（静态组大小）'}")
    if _stab:
        print("   G 调控: 仅收紧（精调期 S>S_goal+offset 连续 K 步 → G↑）")
    _print_rl_curriculum_config(config)

    if getattr(args, "no_gsc", False):
        config.GSC_ENABLED = False
        if hasattr(config, "LIGHT_GSPO_GSC_ENABLED"):
            config.LIGHT_GSPO_GSC_ENABLED = False
    elif getattr(args, "gsc", None):
        config.GSC_ENABLED = True
        if hasattr(config, "LIGHT_GSPO_GSC_ENABLED"):
            config.LIGHT_GSPO_GSC_ENABLED = True

    if args.group_size is not None:
        config.GSPO_GROUP_SIZE = int(args.group_size)
        config.LIGHT_GSPO_GROUP_SIZE = int(args.group_size)
        if bool(getattr(config, "GSC_ENABLED", False)):
            config.GSC_INIT_GROUP_SIZE = int(args.group_size)
    if args.kl_coeff is not None:
        config.GSPO_KL_COEFF = float(args.kl_coeff)
        config.LIGHT_GSPO_KL_COEFF = float(args.kl_coeff)

    print("   Light GSPO: 独立训练器（无 PPO clip / 无回放对齐；REINFORCE -E[L·A]）")

    reference_model_path = None
    if args.load_pretrained:
        cfg_ref = getattr(config, "GSPO_REFERENCE_MODEL_PATH", None)
        if cfg_ref and os.path.isfile(cfg_ref):
            reference_model_path = cfg_ref
            print(f"\n📂 跨任务参考网络（旧芯片策略）: {reference_model_path}")
        elif cfg_ref:
            bn = os.path.basename(cfg_ref)
            alt = resolve_existing_policy_file(config, bn)
            if alt:
                reference_model_path = alt
                print(f"\n📂 按网络结构目录解析参考网络模型: {reference_model_path}")
            else:
                print(f"\n⚠️ GSPO_REFERENCE_MODEL_PATH 不存在: {cfg_ref}，将尝试其它来源")
        if reference_model_path is None:
            reference_model_path = pretrained_model_path
            if reference_model_path:
                print(f"\n📂 参考网络回退为与策略相同的 checkpoint: {reference_model_path}")
        if reference_model_path is None:
            data_source_id = get_data_source_identifier(config)
            reference_model_path = resolve_rl_warmstart_checkpoint_for_source(
                config, data_source_id
            )
            if reference_model_path:
                print(f"\n📂 为参考网络自动查找 RL checkpoint: {reference_model_path}")
            else:
                print(
                    f"\n⚠️ 未找到数据源 '{data_source_id}' 的 light_gspo 权重，"
                    "参考网络将从策略网络复制"
                )
    else:
        print("📂 参考网络模型: 未加载（未使用 --load_pretrained）")

    from utils.rl_kl_config import (
        light_gspo_kl_allowed,
        resolve_light_gspo_incremental_kl,
        sync_gspo_kl_flags,
    )

    multi_source_auto_incr = bool(
        getattr(config, "MULTI_SOURCE_AUTO_INCREMENTAL", False)
        and getattr(config, "MULTI_SOURCE_TRAINING", False)
        and not args.load_pretrained
        and str(getattr(config, "MULTI_SOURCE_STRATEGY", "")).lower() == "sequential"
    )

    kl_allowed = light_gspo_kl_allowed(config)
    incremental_kl = resolve_light_gspo_incremental_kl(
        algorithm=algorithm,
        load_pretrained=bool(args.load_pretrained),
        multi_source_training=bool(getattr(config, "MULTI_SOURCE_TRAINING", False)),
        reference_model_path=reference_model_path,
        kl_allowed=kl_allowed,
    )
    disable_kl_when_scratch = bool(getattr(config, "GSPO_DISABLE_KL_WHEN_SCRATCH", False))

    if incremental_kl:
        sync_gspo_kl_flags(config, True)
        print(
            f"\n🔒 Light GSPO 多源增量训练：KL 已启用（当前策略 vs 冻结参考，coeff="
            f"{getattr(config, 'GSPO_KL_COEFF', 0.0)}）"
        )
    elif multi_source_auto_incr:
        sync_gspo_kl_flags(config, False)
        print(
            "\n🔒 Light GSPO 多源顺序增量：首数据源无 KL；"
            "切换至下一源时自动冻结上一源策略为参考并启用 KL"
        )
    elif not incremental_kl:
        sync_gspo_kl_flags(config, False)
        print("\n🔒 Light GSPO 单数据源训练：KL 已关闭（稳定性来自 on-policy 设计）")
    elif (not args.load_pretrained) and disable_kl_when_scratch:
        sync_gspo_kl_flags(config, False)
        print("\n🔒 KL机制: 已关闭（从头训练且 GSPO_DISABLE_KL_WHEN_SCRATCH=True）")
    else:
        sync_gspo_kl_flags(config, bool(getattr(config, "GSPO_ENABLE_KL", True)))
        print(
            f"\n🔒 KL机制: {'已启用' if config.GSPO_ENABLE_KL else '已关闭'} "
            f"(coeff={getattr(config, 'GSPO_KL_COEFF', 0.0)})"
        )

    final_policy_net, training_history = light_gspo_train(
        policy_net=policy_net,
        env=env,
        config=config,
        universal_reward_fn=universal_reward_fn,
        num_steps=num_steps,
        batch_size=batch_size,
        logger=writer,
        pretrained_model_path=reference_model_path,
        log_dir=log_dir,
    )

    save_dir = get_policy_checkpoint_dir(config)
    os.makedirs(save_dir, exist_ok=True)
    save_source_id = get_training_source_tag(config)
    ckpt_extra = checkpoint_seed_session_kwargs(
        config,
        exp_seed=int(exp_seed),
        multi_seed_run=multi_seed_run,
        session_id=session_id,
    )
    final_path = os.path.join(
        save_dir,
        format_policy_checkpoint_name(
            algorithm, config, save_source_id, timestamp=timestamp, **ckpt_extra
        ),
    )
    latest_path = os.path.join(
        save_dir,
        format_policy_latest_checkpoint_name(algorithm, config, save_source_id),
    )
    ep_based_path = os.path.join(
        save_dir,
        format_policy_checkpoint_name(
            algorithm, config, save_source_id, ep=num_steps, **ckpt_extra
        ),
    )

    model_data = {
        "policy_state_dict": final_policy_net.state_dict(),
        "training_history": training_history,
        "total_steps": num_steps,
        "config": {k: v for k, v in config.__dict__.items() if not k.startswith("_")},
        "timestamp": timestamp,
        "data_source": save_source_id,
        "multi_source_tag": (
            save_source_id if getattr(config, "MULTI_SOURCE_TRAINING", False) else None
        ),
        "policy_arch_tag": get_policy_arch_tag(config),
        "constraint_encoding_tag": cstr_tag,
        "train_constraint_mode": getattr(config, "TRAIN_CONSTRAINT_MODE", None),
        "policy_encoder_type": getattr(config, "POLICY_ENCODER_TYPE", "gnn"),
        "decoder_type": getattr(config, "DECODER_TYPE", "pointer"),
        "algorithm": algorithm,
        "multi_source_training": getattr(config, "MULTI_SOURCE_TRAINING", False),
        "training_sources": (
            [s["name"] for s in getattr(config, "TRAINING_SOURCES", [])]
            if getattr(config, "MULTI_SOURCE_TRAINING", False)
            else None
        ),
        "reward_function_info": {
            "type": "UniversalRewardFunction",
            "phase": universal_reward_fn.phase,
            "best_time": universal_reward_fn.best_time,
        },
        "seed": int(exp_seed),
        "session_id": session_id,
        "multi_seed_run": multi_seed_run,
        "run_name": run_name,
    }

    update_latest = should_update_latest_checkpoint(config, exp_seed)
    torch.save(model_data, final_path)
    if update_latest:
        torch.save(model_data, latest_path)
    torch.save(model_data, ep_based_path)

    curve_paths = save_training_curves(
        log_dir=log_dir,
        training_history=training_history,
        config=config,
        algorithm=algorithm,
    )
    if curve_paths:
        print("\n📈 训练曲线已保存:")
        for p in curve_paths:
            print(f"   - {p}")

    if bool(getattr(config, "TRAINING_EXPORT_ARTIFACTS_MANIFEST", True)):
        from RL.training_artifacts import write_training_artifacts_manifest

        manifest_path = write_training_artifacts_manifest(
            log_dir,
            algorithm=algorithm,
            artifact_paths=curve_paths,
        )
        print(f"\n📋 训练数据索引: {manifest_path}")

    writer.close()

    print("\n✅ 模型已保存:")
    print(f"   - 时间戳版本: {final_path}")
    if update_latest:
        print(f"   - Latest版本: {latest_path}")
    else:
        print(f"   - Latest版本: 跳过（非主种子 {exp_seed}）")
    print(f"   - Ep数版本: {ep_based_path}")
    print(f"📊 TensorBoard日志: {log_dir}")
    print("=" * 70)

    return {
        "seed": int(exp_seed),
        "session_id": session_id,
        "log_dir": log_dir,
        "run_name": run_name,
        "checkpoint_path": final_path,
        "latest_path": latest_path if update_latest else None,
        "timestamp": timestamp,
    }
