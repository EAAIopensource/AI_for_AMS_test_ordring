"""
训练过程指标汇总与曲线绘制（约束违规 / 测试时间 / 总奖励分解）。

训练结束后由 unified_rl_train 调用，图片与 CSV 写入 TensorBoard 同级的 log 目录。
"""

from __future__ import annotations

import csv
import os
from typing import Any, Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np

from utils.matplotlib_plot import configure_matplotlib_plots

configure_matplotlib_plots()


def _set_axis_labels(
    ax,
    *,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
) -> None:
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)


def _finite_or_nan(value: Any) -> float:
    if value is None:
        return float("nan")
    try:
        v = float(value)
    except (TypeError, ValueError):
        return float("nan")
    if not np.isfinite(v):
        return float("nan")
    return v


def _series_from_history(
    training_history: Sequence[Dict[str, Any]],
    key: str,
    *,
    default: float = float("nan"),
) -> np.ndarray:
    out: List[float] = []
    for item in training_history:
        if not isinstance(item, dict):
            out.append(default)
            continue
        v = item.get(key, default)
        if v is None:
            out.append(default)
        elif isinstance(v, float) and v == float("inf"):
            out.append(float("nan"))
        else:
            out.append(_finite_or_nan(v))
    return np.asarray(out, dtype=float)


def build_training_series(
    training_history: Sequence[Dict[str, Any]],
    config: Any = None,
) -> Dict[str, np.ndarray]:
    """从各算法 training_history 提取统一曲线序列。"""
    n = len(training_history)
    steps = np.arange(n, dtype=int)
    avg_reward = _series_from_history(training_history, "avg_reward")
    avg_time = _series_from_history(training_history, "avg_time")
    min_time = _series_from_history(training_history, "min_time")
    avg_violation = _series_from_history(
        training_history, "constraint_avg_violation_count", default=0.0
    )
    strict_feasible = _series_from_history(
        training_history, "constraint_strict_feasible_ratio", default=float("nan")
    )

    task_time = _series_from_history(training_history, "gspo_task_time_mean")
    constraint_time = _series_from_history(training_history, "gspo_constraint_time_mean")
    task_reward = _series_from_history(training_history, "gspo_task_reward_mean")
    constraint_reward = _series_from_history(
        training_history, "gspo_constraint_reward_mean"
    )
    raw_reward = _series_from_history(training_history, "gspo_raw_reward_mean")
    lagrangian_lambda = _series_from_history(training_history, "lagrangian_lambda")
    step_wall_time = _series_from_history(training_history, "step_wall_time_sec")
    cumulative_wall_time = _series_from_history(training_history, "cumulative_wall_time_sec")
    total_loss = _series_from_history(training_history, "total_loss")
    policy_loss = _series_from_history(training_history, "policy_loss")
    kl_loss = _series_from_history(training_history, "kl_loss")
    kl_coeff = _series_from_history(training_history, "kl_coeff")
    avg_advantage = _series_from_history(training_history, "avg_advantage")
    gspo_total_score = _series_from_history(training_history, "gspo_total_score_mean")
    s_t = _series_from_history(training_history, "S_t")
    group_size = _series_from_history(training_history, "group_size")

    curriculum_phase_codes: List[float] = []
    curriculum_scale: List[float] = []
    control_phase_codes: List[float] = []
    phase_map = {"time_only": 0.0, "full": 1.0, "disabled": -1.0}
    ctrl_map = {"detecting": 0.0, "monitoring": 1.0, "target_tracking": 2.0, "refinement": 2.0}
    for item in training_history:
        if not isinstance(item, dict):
            curriculum_phase_codes.append(float("nan"))
            curriculum_scale.append(float("nan"))
            control_phase_codes.append(float("nan"))
            continue
        cp = str(item.get("curriculum_phase", "") or "").strip().lower()
        curriculum_phase_codes.append(phase_map.get(cp, float("nan")))
        curriculum_scale.append(_finite_or_nan(item.get("curriculum_constraint_scale")))
        cph = str(item.get("control_phase") or item.get("cusum_phase") or "").strip().lower()
        control_phase_codes.append(ctrl_map.get(cph, float("nan")))

    for i in range(n):
        if not np.isfinite(task_time[i]) and np.isfinite(avg_time[i]):
            task_time[i] = avg_time[i]
        if not np.isfinite(task_reward[i]) and np.isfinite(task_time[i]):
            task_reward[i] = -task_time[i]
        if not np.isfinite(constraint_time[i]):
            constraint_time[i] = 0.0
        if not np.isfinite(constraint_reward[i]):
            constraint_reward[i] = -constraint_time[i]
        if not np.isfinite(raw_reward[i]) and np.isfinite(avg_reward[i]):
            raw_reward[i] = avg_reward[i]
        if not np.isfinite(avg_reward[i]) and np.isfinite(task_reward[i]):
            avg_reward[i] = task_reward[i] + constraint_reward[i]

    return {
        "steps": steps,
        "avg_reward": avg_reward,
        "raw_reward": raw_reward,
        "avg_time": avg_time,
        "min_time": min_time,
        "avg_violation": avg_violation,
        "strict_feasible_ratio": strict_feasible,
        "task_time": task_time,
        "constraint_time": constraint_time,
        "task_reward": task_reward,
        "constraint_reward": constraint_reward,
        "lagrangian_lambda": lagrangian_lambda,
        "step_wall_time_sec": step_wall_time,
        "cumulative_wall_time_sec": cumulative_wall_time,
        "total_loss": total_loss,
        "policy_loss": policy_loss,
        "kl_loss": kl_loss,
        "kl_coeff": kl_coeff,
        "avg_advantage": avg_advantage,
        "gspo_total_score_mean": gspo_total_score,
        "curriculum_phase": np.asarray(curriculum_phase_codes, dtype=float),
        "curriculum_constraint_scale": np.asarray(curriculum_scale, dtype=float),
        "S_t": s_t,
        "control_phase": np.asarray(control_phase_codes, dtype=float),
        "group_size": group_size,
    }


def save_training_metrics_csv(
    out_path: str,
    series: Dict[str, np.ndarray],
) -> str:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fieldnames = [
        "step",
        "avg_violation",
        "strict_feasible_ratio",
        "avg_time",
        "min_time",
        "avg_reward",
        "task_time",
        "constraint_time",
        "task_reward",
        "constraint_reward",
        "lagrangian_lambda",
        "raw_reward",
        "step_wall_time_sec",
        "cumulative_wall_time_sec",
        "total_loss",
        "policy_loss",
        "kl_loss",
        "kl_coeff",
        "avg_advantage",
        "gspo_total_score_mean",
        "curriculum_phase",
        "curriculum_constraint_scale",
        "S_t",
        "control_phase",
        "group_size",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i in range(len(series["steps"])):
            writer.writerow(
                {
                    "step": int(series["steps"][i]),
                    "avg_violation": series["avg_violation"][i],
                    "strict_feasible_ratio": series["strict_feasible_ratio"][i],
                    "avg_time": series["avg_time"][i],
                    "min_time": series["min_time"][i],
                    "avg_reward": series["avg_reward"][i],
                    "task_time": series["task_time"][i],
                    "constraint_time": series["constraint_time"][i],
                    "task_reward": series["task_reward"][i],
                    "constraint_reward": series["constraint_reward"][i],
                    "lagrangian_lambda": series["lagrangian_lambda"][i],
                    "raw_reward": series["raw_reward"][i],
                    "step_wall_time_sec": series["step_wall_time_sec"][i],
                    "cumulative_wall_time_sec": series["cumulative_wall_time_sec"][i],
                    "total_loss": series["total_loss"][i],
                    "policy_loss": series["policy_loss"][i],
                    "kl_loss": series["kl_loss"][i],
                    "kl_coeff": series["kl_coeff"][i],
                    "avg_advantage": series["avg_advantage"][i],
                    "gspo_total_score_mean": series["gspo_total_score_mean"][i],
                    "curriculum_phase": series["curriculum_phase"][i],
                    "curriculum_constraint_scale": series["curriculum_constraint_scale"][i],
                    "S_t": series["S_t"][i],
                    "control_phase": series["control_phase"][i],
                    "group_size": series["group_size"][i],
                }
            )
    return out_path


def _plot_constraint_violations(
    series: Dict[str, np.ndarray],
    out_path: str,
    algorithm: str,
) -> None:
    fig, ax1 = plt.subplots(figsize=(10, 5))
    steps = series["steps"]
    ax1.plot(steps, series["avg_violation"], color="#d62728", label="Avg violation count")
    _set_axis_labels(ax1, xlabel="Training step", ylabel="Avg violation count")
    ax1.tick_params(axis="y", labelcolor="#d62728")
    ax1.grid(True, alpha=0.3)

    if np.any(np.isfinite(series["strict_feasible_ratio"])):
        ax2 = ax1.twinx()
        ax2.plot(
            steps,
            series["strict_feasible_ratio"] * 100.0,
            color="#1f77b4",
            alpha=0.85,
            label="Zero-violation ratio (%)",
        )
        ax2.set_ylabel("Zero-violation ratio (%)", color="#1f77b4")
        ax2.tick_params(axis="y", labelcolor="#1f77b4")
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
    else:
        ax1.legend(loc="upper right")

    fig.suptitle(f"Constraint violations — {algorithm.upper()}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_test_time(
    series: Dict[str, np.ndarray],
    out_path: str,
    algorithm: str,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    steps = series["steps"]
    ax.plot(steps, series["avg_time"], color="#2ca02c", label="Batch avg test time")
    if np.any(np.isfinite(series["min_time"])):
        ax.plot(steps, series["min_time"], color="#ff7f0e", alpha=0.85, label="Batch min test time")
    _set_axis_labels(
        ax,
        xlabel="Training step",
        ylabel="Test time (s)",
        title=f"Test time — {algorithm.upper()}",
    )
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_step_wall_time(
    series: Dict[str, np.ndarray],
    out_path: str,
    algorithm: str,
) -> None:
    if not np.any(np.isfinite(series.get("step_wall_time_sec", np.array([])))):
        return
    fig, ax1 = plt.subplots(figsize=(10, 5))
    steps = series["steps"]
    wall_ms = series["step_wall_time_sec"] * 1000.0
    ax1.plot(steps, wall_ms, color="#1f77b4", alpha=0.55, label="Step wall time (ms)")
    if np.any(np.isfinite(series.get("cumulative_wall_time_sec", np.array([])))):
        ax2 = ax1.twinx()
        ax2.plot(
            steps,
            series["cumulative_wall_time_sec"] / 60.0,
            color="#ff7f0e",
            linewidth=1.8,
            label="Cumulative time (min)",
        )
        ax2.set_ylabel("Cumulative time (min)", color="#ff7f0e")
        ax2.tick_params(axis="y", labelcolor="#ff7f0e")
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    else:
        ax1.legend(loc="upper left")
    _set_axis_labels(
        ax1,
        xlabel="Training step",
        ylabel="Step wall time (ms)",
        title=f"Training wall time — {algorithm.upper()}",
    )
    ax1.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_total_reward(
    series: Dict[str, np.ndarray],
    out_path: str,
    algorithm: str,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    steps = series["steps"]
    ax.plot(steps, series["avg_reward"], color="#9467bd", linewidth=2.0, label="Total reward R")
    ax.plot(
        steps,
        series["task_reward"],
        color="#2ca02c",
        alpha=0.9,
        label="Task time term (-T_task)",
    )
    ax.plot(
        steps,
        series["constraint_reward"],
        color="#d62728",
        alpha=0.9,
        label="Constraint term (-T_constraint)",
    )
    _set_axis_labels(
        ax,
        xlabel="Training step",
        ylabel="Reward / contribution (negative-time)",
        title=f"Total reward decomposition — {algorithm.upper()}",
    )
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_training_curves(
    log_dir: str,
    training_history: Sequence[Dict[str, Any]],
    config: Any = None,
    algorithm: str = "rl",
) -> List[str]:
    """
    将 training_history 写入 CSV 并绘制曲线图。

    返回已保存文件的绝对路径列表。
    """
    if not training_history:
        return []

    enabled = bool(getattr(config, "TRAINING_CURVES_ENABLED", True))
    if not enabled:
        return []

    subdir = str(getattr(config, "TRAINING_CURVES_SUBDIR", "training_curves"))
    out_dir = os.path.join(log_dir, subdir)
    os.makedirs(out_dir, exist_ok=True)

    series = build_training_series(training_history, config)
    saved: List[str] = []

    csv_path = os.path.join(out_dir, "training_metrics.csv")
    save_training_metrics_csv(csv_path, series)
    saved.append(os.path.abspath(csv_path))

    viol_path = os.path.join(out_dir, "constraint_violations.png")
    _plot_constraint_violations(series, viol_path, algorithm)
    saved.append(os.path.abspath(viol_path))

    time_path = os.path.join(out_dir, "test_time.png")
    _plot_test_time(series, time_path, algorithm)
    saved.append(os.path.abspath(time_path))

    reward_path = os.path.join(out_dir, "total_reward.png")
    _plot_total_reward(series, reward_path, algorithm)
    saved.append(os.path.abspath(reward_path))

    wall_path = os.path.join(out_dir, "step_wall_time.png")
    _plot_step_wall_time(series, wall_path, algorithm)
    if os.path.isfile(wall_path):
        saved.append(os.path.abspath(wall_path))

    from RL.training_artifacts import save_training_history_json

    hist_json = save_training_history_json(
        log_dir, training_history, config=config, algorithm=algorithm
    )
    if hist_json:
        saved.append(hist_json)

    return saved
