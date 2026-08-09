"""多随机种子 RL 训练：种子列表解析与 run 汇总。"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Sequence

from utils.rl_training_performance_metrics import (
    aggregate_seed_metrics,
    compute_run_metrics,
    load_training_metrics_csv,
    metrics_csv_path,
    save_json,
)


def resolve_training_seeds(config: Any, args: Any) -> List[int]:
    """
    解析本次训练要运行的随机种子列表。

    优先级：--no-multi-seed → 单 seed；
            --seeds → 显式列表；
            --multi-seed 或 config.MULTI_SEED_TRAINING_ENABLED → MULTI_SEED_LIST；
            否则 --seed / config.SEED。
    """
    from utils.seed_utils import resolve_experiment_seed

    if getattr(args, "no_multi_seed", False):
        return [resolve_experiment_seed(config, getattr(args, "seed", None))]

    cli_seeds = getattr(args, "seeds", None)
    if cli_seeds:
        out: List[int] = []
        for s in cli_seeds:
            si = int(s)
            if si not in out:
                out.append(si)
        return out

    multi_enabled = bool(getattr(args, "multi_seed", False)) or bool(
        getattr(config, "MULTI_SEED_TRAINING_ENABLED", False)
    )
    if multi_enabled:
        count = int(getattr(config, "MULTI_SEED_COUNT", 0) or 0)
        primary = int(getattr(config, "MULTI_SEED_PRIMARY", getattr(config, "SEED", 123)))
        raw = getattr(config, "MULTI_SEED_LIST", None)
        if raw:
            seeds = [int(s) for s in raw]
        elif count > 0:
            seeds = [primary + i for i in range(count)]
        else:
            seeds = [primary]
        if primary not in seeds:
            seeds = [primary] + seeds
        # 去重且保持顺序
        seen = set()
        ordered: List[int] = []
        for s in seeds:
            if s not in seen:
                seen.add(s)
                ordered.append(s)
        return ordered

    return [resolve_experiment_seed(config, getattr(args, "seed", None))]


def should_update_latest_checkpoint(config: Any, seed: int) -> bool:
    primary = int(getattr(config, "MULTI_SEED_PRIMARY", getattr(config, "SEED", 123)))
    if bool(getattr(config, "MULTI_SEED_UPDATE_LATEST_ALL_SEEDS", False)):
        return True
    return int(seed) == primary


def format_run_name_seed_tag(seed: int, *, multi_run: bool) -> str:
    """向后兼容：请优先使用 utils.rl_run_naming.format_seed_tag。"""
    from utils.rl_run_naming import format_seed_tag

    return format_seed_tag(seed, multi_run=multi_run, style="compact")


def build_multi_seed_summary(
    algorithm: str,
    seed_results: Sequence[Dict[str, Any]],
    *,
    reward_threshold: float = -40.0,
) -> Dict[str, Any]:
    """从各 seed 的 run 元数据与 metrics 路径构建汇总。"""
    per_seed_metrics: List[Dict[str, Any]] = []
    for item in seed_results:
        seed = int(item["seed"])
        log_dir = str(item["log_dir"])
        csv_path = metrics_csv_path(log_dir)
        series = load_training_metrics_csv(csv_path)
        metrics = compute_run_metrics(series, reward_threshold=reward_threshold)
        metrics["seed"] = seed
        metrics["log_dir"] = log_dir
        if item.get("session_id"):
            metrics["session_id"] = item["session_id"]
        if item.get("run_name"):
            metrics["run_name"] = item["run_name"]
        if "checkpoint_path" in item:
            metrics["checkpoint_path"] = item["checkpoint_path"]
        per_seed_metrics.append(metrics)

    scalar_keys = [
        "final_avg_reward",
        "reward_improvement",
        "reward_auc",
        "time_auc",
        "final_avg_time",
        "final_avg_violation",
        f"first_step_avg_reward_ge_{reward_threshold}",
        "total_wall_time_sec",
        "mean_step_wall_time_sec",
        "mean_step_wall_time_ms",
        "median_step_wall_time_sec",
        "final_cumulative_wall_time_min",
    ]
    agg = aggregate_seed_metrics(per_seed_metrics, scalar_keys)

    return {
        "algorithm": algorithm,
        "num_seeds": len(per_seed_metrics),
        "reward_threshold": reward_threshold,
        "per_seed": per_seed_metrics,
        "aggregate": agg,
    }


def write_multi_seed_summary(
    config: Any,
    algorithm: str,
    seed_results: Sequence[Dict[str, Any]],
    *,
    reward_threshold: float = -40.0,
    timestamp: str,
) -> str:
    out_dir = getattr(config, "MULTI_SEED_SUMMARY_DIR", "./experiment/results")
    os.makedirs(out_dir, exist_ok=True)
    payload = build_multi_seed_summary(
        algorithm, seed_results, reward_threshold=reward_threshold
    )
    payload["timestamp"] = timestamp
    session_id = None
    if seed_results and seed_results[0].get("session_id"):
        session_id = seed_results[0]["session_id"]
        payload["session_id"] = session_id
    fname = f"multi_seed_{algorithm}_{timestamp}.json"
    if session_id:
        fname = f"multi_seed_{algorithm}_ms-{session_id}.json"
    path = os.path.join(out_dir, fname)
    save_json(path, payload)
    if session_id and bool(getattr(config, "MULTI_SEED_WRITE_SESSION_MANIFEST", True)):
        write_session_manifest(config, session_id, algorithm, seed_results, summary_path=path)
    return path


def write_session_manifest(
    config: Any,
    session_id: str,
    algorithm: str,
    seed_results: Sequence[Dict[str, Any]],
    *,
    summary_path: Optional[str] = None,
) -> str:
    """
    在 session 目录写 session_manifest.json（default: logs/ms-{id}/；rl_comparison: logs/RL_comparison/ms-{id}/）。
    """
    from utils.rl_run_naming import get_comparison_session_dir

    log_root = str(getattr(config, "LOG_DIR", "./logs"))
    layout = str(getattr(config, "RL_TRAINING_LOG_LAYOUT", "default")).lower()
    if layout in ("rl_comparison", "constraint_comparison", "ablation_comparison"):
        session_dir = get_comparison_session_dir(config, session_id)
    else:
        session_dir = os.path.join(log_root, f"ms-{session_id}")
    os.makedirs(session_dir, exist_ok=True)
    if layout == "constraint_comparison":
        comp = getattr(config, "CONSTRAINT_COMPARISON_LOG_DIRNAME", "Constraint_comparison")
        log_subdir = f"logs/{comp}/ms-{session_id}/"
        curr_tag = getattr(config, "RL_TRAINING_CURRICULUM_LOG_TAG", None)
        if curr_tag:
            run_pat = "{condition}/{curriculum_tag}/seed-{seed}/"
        else:
            run_pat = "{condition}/seed-{seed}/"
    elif layout == "ablation_comparison":
        comp = getattr(config, "ABLATION_COMPARISON_LOG_DIRNAME", "Ablation_comparison")
        log_subdir = f"logs/{comp}/ms-{session_id}/"
        run_pat = "{variant}/seed-{seed}/"
    elif layout == "rl_comparison":
        comp = getattr(config, "RL_COMPARISON_LOG_DIRNAME", "RL_comparison")
        log_subdir = f"logs/{comp}/ms-{session_id}/"
        run_pat = "{algorithm}/seed-{seed}/"
    else:
        log_subdir = f"logs/ms-{session_id}/"
        run_pat = (
            "rl-{algo}_enc-{enc}_dec-{dec}_arch-{arch}_{cstr}_src-{src}_"
            "ms-{session}_seed-{seed}_{timestamp}"
        )
    manifest = {
        "session_id": session_id,
        "algorithm": algorithm,
        "seeds": [int(r["seed"]) for r in seed_results],
        "naming": {
            "log_subdir": log_subdir,
            "run_name_pattern": run_pat,
            "checkpoint_pattern": (
                "{algo}_{cstr}_{src}_ms-{session}_seed-{seed}_{timestamp}.pth"
            ),
            "config_flags": {
                "MULTI_SEED_USE_SESSION_SUBDIR": getattr(config, "MULTI_SEED_USE_SESSION_SUBDIR", True),
                "MULTI_SEED_RUN_NAME_INCLUDE_SESSION": getattr(
                    config, "MULTI_SEED_RUN_NAME_INCLUDE_SESSION", True
                ),
                "MULTI_SEED_CHECKPOINT_INCLUDE_SESSION": getattr(
                    config, "MULTI_SEED_CHECKPOINT_INCLUDE_SESSION", True
                ),
                "MULTI_SEED_RUN_NAME_SEED_STYLE": getattr(
                    config, "MULTI_SEED_RUN_NAME_SEED_STYLE", "hyphen"
                ),
            },
        },
        "runs": [
            {
                "seed": int(r["seed"]),
                "run_name": r.get("run_name"),
                "log_dir": r.get("log_dir"),
                "checkpoint_path": r.get("checkpoint_path"),
            }
            for r in seed_results
        ],
        "summary_path": summary_path,
    }
    path = os.path.join(session_dir, "session_manifest.json")
    save_json(path, manifest)
    return path


def list_session_ids(log_root: str, *, comparison_dirname: str = "RL_comparison") -> List[str]:
    """列出 logs/ms-* 与 logs/*/ms-* 实验 session（按名称倒序、去重）。"""
    root = os.path.abspath(log_root)
    if not os.path.isdir(root):
        return []
    seen: set[str] = set()
    out: List[str] = []
    for name in os.listdir(root):
        if name.startswith("ms-") and os.path.isdir(os.path.join(root, name)):
            sid = name[3:]
            if sid not in seen:
                seen.add(sid)
                out.append(sid)
    for comp_name in (comparison_dirname, "Ablation_comparison", "Constraint_comparison", "RL_comparison"):
        comp_root = os.path.join(root, comp_name)
        if not os.path.isdir(comp_root):
            continue
        for name in os.listdir(comp_root):
            if name.startswith("ms-") and os.path.isdir(os.path.join(comp_root, name)):
                sid = name[3:]
                if sid not in seen:
                    seen.add(sid)
                    out.append(sid)
    out.sort(reverse=True)
    return out
