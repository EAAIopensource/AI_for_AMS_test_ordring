"""从 training_metrics.csv / 曲线序列计算 RL 训练性能指标（收敛、约束、多 seed 聚合）。"""

from __future__ import annotations

import csv
import json
import os
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

_RUN_TS_RE = re.compile(r"_(\d{8}_\d{6})$")
_ALGO_DIR_PREFIX_RE: Dict[str, re.Pattern[str]] = {
    "light_gspo": re.compile(r"^rl-light_gspo_"),
    "gspo": re.compile(r"^rl-gspo_"),
    "grpo": re.compile(r"^rl-grpo_"),
    "ppo": re.compile(r"^rl-ppo_"),
    "reinforce": re.compile(r"^rl-reinforce_"),
}


def metrics_csv_path(log_dir: str) -> str:
    return os.path.join(log_dir, "training_curves", "training_metrics.csv")


def load_training_metrics_csv(metrics_path: str) -> Dict[str, np.ndarray]:
    """读取 training_metrics.csv，返回统一 numpy 序列。"""
    if not os.path.isfile(metrics_path):
        raise FileNotFoundError(f"缺少 metrics: {metrics_path}")

    steps: List[int] = []
    rewards: List[float] = []
    raw_rewards: List[float] = []
    violations: List[float] = []
    avg_times: List[float] = []
    min_times: List[float] = []
    strict_feasible: List[float] = []
    step_wall_times: List[float] = []
    cumulative_wall_times: List[float] = []

    with open(metrics_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"空 CSV: {metrics_path}")
        for row in reader:
            steps.append(int(row["step"]))
            val = row.get("avg_reward")
            if val is None or str(val).strip() == "":
                val = row.get("raw_reward")
            rewards.append(float(val))
            rr = row.get("raw_reward")
            raw_rewards.append(float(rr) if rr not in (None, "") else float("nan"))
            vv = row.get("avg_violation", "0")
            violations.append(float(vv) if vv not in (None, "") else 0.0)
            at = row.get("avg_time")
            avg_times.append(float(at) if at not in (None, "") else float("nan"))
            mt = row.get("min_time")
            min_times.append(float(mt) if mt not in (None, "") else float("nan"))
            sf = row.get("strict_feasible_ratio")
            strict_feasible.append(float(sf) if sf not in (None, "") else float("nan"))
            sw = row.get("step_wall_time_sec")
            step_wall_times.append(float(sw) if sw not in (None, "") else float("nan"))
            cw = row.get("cumulative_wall_time_sec")
            cumulative_wall_times.append(float(cw) if cw not in (None, "") else float("nan"))

    steps_arr = np.asarray(steps, dtype=int)
    reward_arr = np.asarray(rewards, dtype=float)
    if not np.any(np.isfinite(reward_arr)) and np.any(np.isfinite(raw_rewards)):
        reward_arr = np.asarray(raw_rewards, dtype=float)

    return {
        "steps": steps_arr,
        "avg_reward": reward_arr,
        "raw_reward": np.asarray(raw_rewards, dtype=float),
        "avg_violation": np.asarray(violations, dtype=float),
        "avg_time": np.asarray(avg_times, dtype=float),
        "min_time": np.asarray(min_times, dtype=float),
        "strict_feasible_ratio": np.asarray(strict_feasible, dtype=float),
        "step_wall_time_sec": np.asarray(step_wall_times, dtype=float),
        "cumulative_wall_time_sec": np.asarray(cumulative_wall_times, dtype=float),
    }


def _first_step_reaching(
    steps: np.ndarray, values: np.ndarray, *, threshold: float, mode: str = "ge"
) -> Optional[int]:
    """返回首次满足阈值的 step；未到达则 None。"""
    if len(steps) == 0:
        return None
    if mode == "ge":
        mask = values >= threshold
    elif mode == "le":
        mask = values <= threshold
    else:
        raise ValueError(f"未知 mode: {mode}")
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return None
    return int(steps[idx[0]])


def _trapezoid_auc(steps: np.ndarray, values: np.ndarray) -> float:
    if len(steps) < 2:
        return float(values[0]) if len(values) == 1 and np.isfinite(values[0]) else float("nan")
    finite = np.isfinite(values)
    if not np.any(finite):
        return float("nan")
    s = steps[finite].astype(float)
    v = values[finite].astype(float)
    if len(s) < 2:
        return float(v[0])
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(v, s))
    if hasattr(np, "trapz"):
        return float(np.trapz(v, s))
    # 纯 Python 梯形积分兜底（兼容 NumPy 2.x 移除 trapz 的环境）
    return float(np.sum(np.diff(s) * (v[:-1] + v[1:]) / 2.0))


def compute_run_metrics(
    series: Mapping[str, np.ndarray],
    *,
    reward_threshold: float = -40.0,
    violation_threshold: float = 0.0,
    final_step: Optional[int] = None,
) -> Dict[str, Any]:
    """
    单条训练 run 的收敛与约束指标。

    reward 越大越好（通常为负的 total time）；avg_time 越小越好。
    """
    steps = np.asarray(series["steps"], dtype=int)
    rewards = np.asarray(series["avg_reward"], dtype=float)
    violations = np.asarray(series.get("avg_violation", np.zeros_like(rewards)), dtype=float)
    avg_times = np.asarray(series.get("avg_time", np.full_like(rewards, np.nan)), dtype=float)
    min_times = np.asarray(series.get("min_time", np.full_like(rewards, np.nan)), dtype=float)
    strict = np.asarray(
        series.get("strict_feasible_ratio", np.full_like(rewards, np.nan)), dtype=float
    )

    wall = np.asarray(series.get("step_wall_time_sec", np.full_like(rewards, np.nan)), dtype=float)
    cumulative_wall = np.asarray(
        series.get("cumulative_wall_time_sec", np.full_like(rewards, np.nan)), dtype=float
    )

    if final_step is not None and len(steps) > 0:
        mask = steps <= int(final_step)
        if not np.any(mask):
            mask = np.ones_like(steps, dtype=bool)
        steps = steps[mask]
        rewards = rewards[mask]
        violations = violations[mask]
        avg_times = avg_times[mask]
        min_times = min_times[mask]
        strict = strict[mask]
        wall = wall[mask]
        cumulative_wall = cumulative_wall[mask]

    n = len(steps)
    if n == 0:
        return {"num_steps": 0}

    initial_reward = float(rewards[0])
    final_reward = float(rewards[-1])
    initial_time = float(avg_times[0]) if np.isfinite(avg_times[0]) else float("nan")
    final_time = float(avg_times[-1]) if np.isfinite(avg_times[-1]) else float("nan")
    final_min_time = float(min_times[-1]) if np.isfinite(min_times[-1]) else float("nan")

    first_reach_reward = _first_step_reaching(steps, rewards, threshold=reward_threshold, mode="ge")
    first_zero_violation = _first_step_reaching(
        steps, violations, threshold=violation_threshold, mode="le"
    )

    reward_auc = _trapezoid_auc(steps, rewards)
    time_auc = _trapezoid_auc(steps, avg_times)

    out: Dict[str, Any] = {
        "num_steps": int(n),
        "final_step": int(steps[-1]),
        "initial_avg_reward": initial_reward,
        "final_avg_reward": final_reward,
        "reward_improvement": final_reward - initial_reward,
        "initial_avg_time": initial_time,
        "final_avg_time": final_time,
        "final_min_time": final_min_time,
        "time_reduction": initial_time - final_time if np.isfinite(initial_time) and np.isfinite(final_time) else float("nan"),
        "reward_auc": reward_auc,
        "time_auc": time_auc,
        f"first_step_avg_reward_ge_{reward_threshold}": first_reach_reward,
        "first_step_zero_violation": first_zero_violation,
        "initial_avg_violation": float(violations[0]),
        "final_avg_violation": float(violations[-1]),
        "min_avg_violation": float(np.min(violations)),
        "reward_threshold": float(reward_threshold),
    }

    if np.any(np.isfinite(strict)):
        out["final_strict_feasible_ratio"] = float(strict[-1])
        out["max_strict_feasible_ratio"] = float(np.nanmax(strict))

    if np.any(np.isfinite(wall)):
        total_wall = float(np.nansum(wall))
        mean_wall = float(np.nanmean(wall))
        median_wall = float(np.nanmedian(wall))
        finite_wall = wall[np.isfinite(wall)]
        out["total_wall_time_sec"] = total_wall
        out["mean_step_wall_time_sec"] = mean_wall
        out["median_step_wall_time_sec"] = median_wall
        out["mean_step_wall_time_ms"] = mean_wall * 1000.0
        out["median_step_wall_time_ms"] = median_wall * 1000.0
        if finite_wall.size > 0:
            out["p95_step_wall_time_sec"] = float(np.percentile(finite_wall, 95))
            out["p95_step_wall_time_ms"] = out["p95_step_wall_time_sec"] * 1000.0
        if total_wall > 0:
            out["steps_per_sec"] = float(len(finite_wall)) / total_wall
        if np.any(np.isfinite(cumulative_wall)):
            out["final_cumulative_wall_time_sec"] = float(cumulative_wall[np.isfinite(cumulative_wall)][-1])
            out["final_cumulative_wall_time_min"] = out["final_cumulative_wall_time_sec"] / 60.0

    return out


def _is_finite_number(value: Any) -> bool:
    """安全判断标量是否为有限数值（兼容 None / 缺失键）。"""
    if value is None:
        return False
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def _to_finite_float(value: Any) -> Optional[float]:
    if not _is_finite_number(value):
        return None
    return float(value)


def _percentile_summary(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray([v for v in values if _is_finite_number(v)], dtype=float)
    if arr.size == 0:
        return {"count": 0, "median": float("nan"), "q25": float("nan"), "q75": float("nan"), "mean": float("nan"), "std": float("nan")}
    return {
        "count": int(arr.size),
        "median": float(np.median(arr)),
        "q25": float(np.percentile(arr, 25)),
        "q75": float(np.percentile(arr, 75)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
    }


def aggregate_seed_metrics(per_seed: Sequence[Dict[str, Any]], keys: Iterable[str]) -> Dict[str, Dict[str, float]]:
    """对多 seed 的标量指标做 median / IQR 汇总。"""
    agg: Dict[str, Dict[str, float]] = {}
    for key in keys:
        vals: List[float] = []
        for m in per_seed:
            if key not in m:
                continue
            v = _to_finite_float(m[key])
            if v is not None:
                vals.append(v)
        agg[key] = _percentile_summary(vals)
    return agg


def mann_whitney_u_pvalue(
    a: Sequence[float],
    b: Sequence[float],
    *,
    alternative: str = "greater",
) -> Optional[float]:
    """Mann-Whitney U p 值；默认单侧 ``alternative='greater'``（a 是否优于 b，越高越好）。

    越低越好的指标请传 ``alternative='less'``。无 scipy 时返回 None。
    """
    va = [v for v in (_to_finite_float(x) for x in a) if v is not None]
    vb = [v for v in (_to_finite_float(x) for x in b) if v is not None]
    if len(va) < 2 or len(vb) < 2:
        return None
    try:
        from scipy.stats import mannwhitneyu

        _, p = mannwhitneyu(va, vb, alternative=alternative)
        return float(p)
    except ImportError:
        return None


def align_runs_to_common_steps(
    runs: Sequence[Dict[str, np.ndarray]],
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """将多条曲线对齐到公共 step 网格（取交集）。"""
    if not runs:
        return np.asarray([], dtype=int), []
    common = set(runs[0]["steps"].tolist())
    for r in runs[1:]:
        common &= set(r["steps"].tolist())
    if not common:
        max_len = min(len(r["steps"]) for r in runs)
        steps = runs[0]["steps"][:max_len]
        return steps, [r["avg_reward"][:max_len] for r in runs]
    steps = np.sort(list(common))
    aligned = []
    for r in runs:
        step_to_val = {int(s): float(v) for s, v in zip(r["steps"], r["avg_reward"])}
        aligned.append(np.asarray([step_to_val[int(s)] for s in steps], dtype=float))
    return steps, aligned


def mean_curve_with_ci(
    reward_matrix: np.ndarray, *, z: float = 1.96
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """多 seed reward 矩阵 (n_seeds, n_steps) → mean / lower / upper。"""
    mean = np.nanmean(reward_matrix, axis=0)
    std = np.nanstd(reward_matrix, axis=0, ddof=1)
    n = np.sum(np.isfinite(reward_matrix), axis=0).astype(float)
    sem = std / np.sqrt(np.maximum(n, 1.0))
    lower = mean - z * sem
    upper = mean + z * sem
    return mean, lower, upper


def parse_seed_from_run_name(name: str) -> Optional[int]:
    from utils.rl_run_naming import parse_seed_from_run_name as _parse

    return _parse(name)


def parse_session_from_run_name(name: str) -> Optional[str]:
    from utils.rl_run_naming import parse_session_from_run_name as _parse

    return _parse(name)


def match_run_dir_name(
    name: str,
    algorithm: str,
    *,
    source: str,
    constraint: str,
    seed: Optional[int] = None,
    session_id: Optional[str] = None,
) -> bool:
    prefix_re = _ALGO_DIR_PREFIX_RE.get(algorithm)
    if prefix_re is None or not prefix_re.match(name):
        return False
    if _RUN_TS_RE.search(name) is None:
        return False
    if f"_src-{source}_" not in name:
        return False
    if constraint and f"_{constraint}_" not in name:
        return False
    if seed is not None:
        parsed = parse_seed_from_run_name(name)
        if parsed is not None and parsed != seed:
            return False
    if session_id is not None:
        parsed_sess = parse_session_from_run_name(name)
        if parsed_sess is not None and parsed_sess != session_id:
            return False
    return True


def _iter_log_run_dirs(log_root: str) -> List[Tuple[str, str]]:
    """扫描 log_root 及 logs/ms-*/ 下的 rl-* 目录。"""
    root = os.path.abspath(log_root)
    if not os.path.isdir(root):
        return []

    hits: List[Tuple[str, str]] = []
    candidates = [root]
    for name in os.listdir(root):
        if name.startswith("ms-") and os.path.isdir(os.path.join(root, name)):
            candidates.append(os.path.join(root, name))

    for base in candidates:
        if not os.path.isdir(base):
            continue
        for name in os.listdir(base):
            path = os.path.join(base, name)
            if os.path.isdir(path) and name.startswith("rl-"):
                hits.append((name, path))
    return hits


# 课程日志目录别名：代码用 curr-on/curr-off，整理后磁盘常见 curron/curroff
_CURRICULUM_DIR_ALIASES: Dict[str, Tuple[str, ...]] = {
    "curr-on": ("curr-on", "curron"),
    "curron": ("curron", "curr-on"),
    "curr-off": ("curr-off", "curroff"),
    "curroff": ("curroff", "curr-off"),
}


def _curriculum_dir_candidates(curriculum_tag: str) -> Tuple[str, ...]:
    tag = str(curriculum_tag).strip()
    return _CURRICULUM_DIR_ALIASES.get(tag, (tag,))


def _is_curriculum_subdir(name: str) -> bool:
    n = str(name).strip().lower()
    return n.startswith("curr-") or n in ("curron", "curroff")


def _collect_seed_runs_under_category(
    cat_base: str,
    *,
    curriculum_tag: Optional[str],
    seed: Optional[int],
    parsed_session: Optional[str],
) -> List[Tuple[str, str, Optional[int], Optional[str]]]:
    """在 category 目录下收集 seed-*（可选 curr-on/curron 等课程子目录）。"""
    if curriculum_tag:
        cat_dirs = [
            os.path.join(cat_base, name)
            for name in _curriculum_dir_candidates(str(curriculum_tag))
        ]
    else:
        if not os.path.isdir(cat_base):
            return []
        subdirs = [
            os.path.join(cat_base, name)
            for name in os.listdir(cat_base)
            if _is_curriculum_subdir(name) and os.path.isdir(os.path.join(cat_base, name))
        ]
        cat_dirs = subdirs if subdirs else [cat_base]

    hits: List[Tuple[str, str, Optional[int], Optional[str]]] = []
    for cat_dir in cat_dirs:
        if not os.path.isdir(cat_dir):
            continue
        for seed_name in os.listdir(cat_dir):
            if not seed_name.startswith("seed-"):
                continue
            try:
                parsed_seed = int(seed_name.split("-", 1)[1])
            except (IndexError, ValueError):
                continue
            if seed is not None and parsed_seed != seed:
                continue
            path = os.path.join(cat_dir, seed_name)
            if not os.path.isdir(path) or not os.path.isfile(metrics_csv_path(path)):
                continue
            hits.append(("", path, parsed_seed, parsed_session))
    return hits


def _list_category_layout_run_dirs(
    log_root: str,
    category: str,
    *,
    comparison_dirname: str,
    session_id: Optional[str] = None,
    seed: Optional[int] = None,
    curriculum_tag: Optional[str] = None,
) -> List[Tuple[str, str, Optional[int], Optional[str]]]:
    """
    扫描对照实验日志目录，兼容两种布局::

        logs/{comparison}/ms-{session}/{category}/[{curriculum}/]seed-{seed}/
        logs/{comparison}/{category}/[{curriculum}/]seed-{seed}/   # 整理后的扁平布局
    """
    comp_root = os.path.join(os.path.abspath(log_root), comparison_dirname)
    if not os.path.isdir(comp_root):
        return []

    session_names: List[str] = []
    if session_id:
        session_names = [f"ms-{session_id}"]
    else:
        session_names = [
            name
            for name in os.listdir(comp_root)
            if name.startswith("ms-") and os.path.isdir(os.path.join(comp_root, name))
        ]

    hits: List[Tuple[str, str, Optional[int], Optional[str]]] = []
    for session_name in session_names:
        cat_base = os.path.join(comp_root, session_name, category)
        parsed_session = session_name[3:] if session_name.startswith("ms-") else None
        hits.extend(
            _collect_seed_runs_under_category(
                cat_base,
                curriculum_tag=curriculum_tag,
                seed=seed,
                parsed_session=parsed_session,
            )
        )

    # 扁平布局回退（整理后无 ms-* 前缀）
    flat_hits = _collect_seed_runs_under_category(
        os.path.join(comp_root, category),
        curriculum_tag=curriculum_tag,
        seed=seed,
        parsed_session=None,
    )
    if session_id:
        if hits:
            pass  # 优先指定 session
        else:
            hits = flat_hits
    else:
        hits.extend(flat_hits)

    hits.sort(key=lambda x: (x[3] or "", x[2] or 0), reverse=True)
    return hits


def _list_rl_comparison_run_dirs(
    log_root: str,
    algorithm: str,
    *,
    comparison_dirname: str = "RL_comparison",
    session_id: Optional[str] = None,
    seed: Optional[int] = None,
) -> List[Tuple[str, str, Optional[int], Optional[str]]]:
    """扫描 logs/RL_comparison/ms-{session}/{algorithm}/seed-{seed}/。"""
    return _list_category_layout_run_dirs(
        log_root,
        algorithm,
        comparison_dirname=comparison_dirname,
        session_id=session_id,
        seed=seed,
    )


def _list_constraint_comparison_run_dirs(
    log_root: str,
    condition: str,
    *,
    comparison_dirname: str = "Constraint_comparison",
    session_id: Optional[str] = None,
    seed: Optional[int] = None,
    curriculum_tag: Optional[str] = None,
) -> List[Tuple[str, str, Optional[int], Optional[str]]]:
    """扫描 logs/Constraint_comparison/ms-{session}/{condition}/[{curriculum}/]seed-{seed}/。"""
    return _list_category_layout_run_dirs(
        log_root,
        condition,
        comparison_dirname=comparison_dirname,
        session_id=session_id,
        seed=seed,
        curriculum_tag=curriculum_tag,
    )


def list_matching_run_dirs(
    log_root: str,
    algorithm: str,
    *,
    source: str,
    constraint: str,
    seed: Optional[int] = None,
    session_id: Optional[str] = None,
    log_layout: Optional[str] = None,
    comparison_dirname: str = "RL_comparison",
    curriculum_tag: Optional[str] = None,
) -> List[Tuple[str, str, Optional[int], Optional[str]]]:
    layout = (log_layout or "default").lower()
    if layout == "rl_comparison":
        return _list_rl_comparison_run_dirs(
            log_root,
            algorithm,
            comparison_dirname=comparison_dirname,
            session_id=session_id,
            seed=seed,
        )
    if layout == "constraint_comparison":
        return _list_constraint_comparison_run_dirs(
            log_root,
            algorithm,
            comparison_dirname=comparison_dirname,
            session_id=session_id,
            seed=seed,
            curriculum_tag=curriculum_tag,
        )
    if layout == "ablation_comparison":
        return _list_category_layout_run_dirs(
            log_root,
            algorithm,
            comparison_dirname=comparison_dirname,
            session_id=session_id,
            seed=seed,
        )

    hits: List[Tuple[str, str, Optional[int], Optional[str]]] = []
    for name, path in _iter_log_run_dirs(log_root):
        if not match_run_dir_name(
            name, algorithm, source=source, constraint=constraint, seed=seed, session_id=session_id
        ):
            continue
        if not os.path.isfile(metrics_csv_path(path)):
            continue
        ts = _RUN_TS_RE.search(name)
        ts_key = ts.group(1) if ts else ""
        hits.append((ts_key, path, parse_seed_from_run_name(name), parse_session_from_run_name(name)))

    hits.sort(key=lambda x: x[0], reverse=True)
    return hits


def find_runs_by_seed(
    log_root: str,
    algorithm: str,
    *,
    source: str,
    constraint: str,
    session_id: Optional[str] = None,
    log_layout: Optional[str] = None,
    comparison_dirname: str = "RL_comparison",
    curriculum_tag: Optional[str] = None,
) -> Dict[Optional[int], str]:
    """每个 seed 取最新 run（None = 旧式无 seed 标记目录）。"""
    ranked = list_matching_run_dirs(
        log_root,
        algorithm,
        source=source,
        constraint=constraint,
        session_id=session_id,
        log_layout=log_layout,
        comparison_dirname=comparison_dirname,
        curriculum_tag=curriculum_tag,
    )
    by_seed: Dict[Optional[int], str] = {}
    for _, path, seed, _ in ranked:
        if seed not in by_seed:
            by_seed[seed] = path
    return by_seed


def save_json(path: str, payload: Any) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return path
