"""
训练过程 rollout 序列保存 + 特征提取 + t-SNE 可视化（AIj建议.md）。

训练阶段标签使用两阶段 CUSUM（rising / refinement），
不使用固定步数比例划分。
"""

from __future__ import annotations

import json
import os
from dataclasses import replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import ConvexHull
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from RL.gsc_controller import GscControlConfig, GscController
from models.policy_network import AutoregressivePolicyNetwork

# Sequence-space figures use English labels; prefer fonts with Latin coverage.
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

PHASE_LABELS_EN = {
    "rising": "Rising",
    "refinement": "Refinement",
    "detecting": "Rising",
    "monitoring": "Rising",
    "target_tracking": "Refinement",
    "final": "Final (end of training)",
}
# Backward-compatible alias (older callers / meta may still reference this name)
PHASE_LABELS_ZH = PHASE_LABELS_EN

# Only this PNG is published under logs/.../sequence_space/
SEQUENCE_SPACE_PUBLISH_PNGS = frozenset(
    {
        "sequence_space_by_reward.png",
    }
)

PHASE_COLORS = {
    "rising": "#fff59d",
    "refinement": "#b2ebf2",
    "detecting": "#fff59d",
    "monitoring": "#fff59d",
    "target_tracking": "#b2ebf2",
    "final": "#d62728",
}

CUSUM_VIZ_PHASES = ("rising", "refinement")


def _normalize_control_phase(phase: Any) -> str:
    ph = str(phase).strip().lower() or "rising"
    if ph in ("detecting", "monitoring"):
        return "rising"
    if ph == "target_tracking":
        return "refinement"
    return ph


def _final_step_mask(archive: Dict[str, Any]) -> np.ndarray:
    n = len(archive["sequences"])
    return np.asarray(archive.get("is_final_step", np.zeros(n, dtype=bool)), dtype=bool)


def _filter_archive_for_viz(archive: Dict[str, Any]) -> Dict[str, Any]:
    """可视化仅展示两阶段 CUSUM rollout，排除训练结束标记的 final 批次。"""
    is_final = _final_step_mask(archive)
    if not np.any(is_final):
        return archive
    keep = ~is_final
    out: Dict[str, Any] = {}
    n = len(archive["sequences"])
    for key, val in archive.items():
        if key == "sequences":
            out[key] = [val[i] for i in range(n) if keep[i]]
        elif isinstance(val, np.ndarray) and val.shape[0] == n:
            out[key] = val[keep]
        else:
            out[key] = val
    return out


def _rollout_cusum_phase_counts(archive: Dict[str, Any]) -> Dict[str, int]:
    filtered = _filter_archive_for_viz(archive)
    phases = [_normalize_control_phase(p) for p in filtered["control_phase"]]
    return summarize_phase_counts(phases)


class TrainingPhaseTracker:
    """
    与 GscController 相同的两阶段 CUSUM 划分，仅用于序列可视化打标。
    若 metrics 已含 control_phase（训练时启用了稳定性调控），则直接复用。
    """

    def __init__(self, config: Any):
        cfg = GscControlConfig.from_config(config)
        # 打标专用：始终启用 S(t)+两阶段 CUSUM，与训练是否开启稳定性调控无关
        self._cfg = replace(cfg, enabled=True)
        self._controller = GscController(self._cfg)

    def resolve_phase(self, train_step: int, metrics: Dict[str, Any]) -> str:
        phase = metrics.get("control_phase") or metrics.get("cusum_phase")
        if phase:
            return str(phase).strip().lower()
        ctrl_out = self._controller.step(int(train_step), metrics)
        phase = ctrl_out.get("control_phase") or ctrl_out.get("cusum_phase") or "rising"
        return _normalize_control_phase(phase)


def load_training_metrics_rows(metrics_path: str) -> List[Dict[str, Any]]:
    import csv

    with open(metrics_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _finite_metric(value: Any) -> float:
    if value is None or value == "":
        return float("nan")
    try:
        v = float(value)
    except (TypeError, ValueError):
        return float("nan")
    if not np.isfinite(v):
        return float("nan")
    return v


def replay_cusum_phase_timeline(
    metrics_rows: Sequence[Dict[str, Any]],
    config: Any,
) -> Tuple[List[Dict[str, Any]], Dict[int, str]]:
    """
    从 training_metrics.csv 重放两阶段 CUSUM（与 TrainingPhaseTracker 一致）。
    返回 (逐步诊断列表, {train_step: control_phase})。
    """
    tracker = TrainingPhaseTracker(config)
    timeline: List[Dict[str, Any]] = []
    phase_by_step: Dict[int, str] = {}

    for row in metrics_rows:
        step_idx = int(float(row.get("step", 0)))
        train_step = step_idx + 1
        metrics = {
            "avg_time": _finite_metric(row.get("avg_time")),
            "avg_reward": _finite_metric(row.get("avg_reward")),
            "min_time": _finite_metric(row.get("min_time")),
            "raw_reward": _finite_metric(row.get("raw_reward")),
        }
        ctrl_out = tracker._controller.step(train_step, metrics)
        phase = tracker.resolve_phase(train_step, {**metrics, **ctrl_out})
        phase_by_step[train_step] = phase
        timeline.append(
            {
                "csv_step": step_idx,
                "train_step": train_step,
                "avg_time": metrics["avg_time"],
                "avg_reward": metrics["avg_reward"],
                "control_phase": phase,
                "S_t": _finite_metric(ctrl_out.get("S_t")),
                "S_goal": _finite_metric(ctrl_out.get("S_goal")),
                "stability_ready": bool(ctrl_out.get("stability_ready", False)),
                "stability_ctrl_enabled": bool(ctrl_out.get("stability_ctrl_enabled", False)),
            }
        )
    return timeline, phase_by_step


def build_timeline_from_training_history(
    training_history: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[int, str]]:
    """从在线训练 metrics 构建 CUSUM 阶段时间线（含 S_rate_flat 变化率指标）。"""
    timeline: List[Dict[str, Any]] = []
    phase_by_step: Dict[int, str] = {}
    for i, metrics in enumerate(training_history):
        if not isinstance(metrics, dict):
            continue
        train_step = i + 1
        phase = _normalize_control_phase(
            metrics.get("control_phase") or metrics.get("cusum_phase") or "rising"
        )
        phase_by_step[train_step] = phase
        row: Dict[str, Any] = {
            "csv_step": i,
            "train_step": train_step,
            "control_phase": phase,
            "avg_time": _finite_metric(metrics.get("avg_time")),
            "avg_reward": _finite_metric(metrics.get("avg_reward")),
            "S_t": _finite_metric(metrics.get("S_t")),
            "S_goal": _finite_metric(metrics.get("S_goal")),
            "stability_ready": bool(metrics.get("stability_ready", False)),
        }
        for key in (
            "phase3_start_step",
            "phase3_mean_abs_delta",
            "phase3_rel_mean_abs_delta",
            "phase3_abs_slope",
            "phase3_rate_flat",
            "phase3_plateau_streak",
        ):
            if key in metrics:
                val = metrics[key]
                if key == "phase3_rate_flat":
                    row[key] = bool(val) if val is not None else None
                else:
                    row[key] = _finite_metric(val)
        timeline.append(row)
    return timeline, phase_by_step


def finalize_cusum_control_dashboard(
    log_dir: str,
    config: Any,
    training_history: Sequence[Dict[str, Any]],
    *,
    algorithm: str = "rl",
) -> List[str]:
    """训练结束后输出 CUSUM 两阶段诊断控制图（写入 gsc_control/）。"""
    if not bool(getattr(config, "GSC_ENABLED", False)):
        return []
    if not bool(
        getattr(
            config,
            "GSC_DASHBOARD_ENABLED",
            getattr(config, "GSC_CUSUM_DASHBOARD_ENABLED", True),
        )
    ):
        return []
    if not log_dir or not training_history:
        return []

    timeline, phase_by_step = build_timeline_from_training_history(training_history)
    if not timeline:
        return []

    subdir = str(getattr(config, "GSC_PLOT_SUBDIR", "gsc_control"))
    out_dir = os.path.join(log_dir, subdir)
    os.makedirs(out_dir, exist_ok=True)

    archive_before: Optional[Dict[str, Any]] = None
    archive_after: Optional[Dict[str, Any]] = None
    archive_path = os.path.join(
        log_dir,
        str(getattr(config, "SEQUENCE_SPACE_SUBDIR", "sequence_space")),
        "rollout_archive.npz",
    )
    if os.path.isfile(archive_path):
        archive_before = SequenceSpaceRecorder.load_archive(archive_path)
        archive_after = relabel_archive_control_phases(archive_before, phase_by_step)

    group_size = int(getattr(config, "GSPO_GROUP_SIZE", 0)) or None
    if archive_after is not None and timeline:
        group_size = group_size or max(
            1, len(_filter_archive_for_viz(archive_after)["train_step"]) // len(timeline)
        )

    saved = plot_cusum_phase_debug_dashboard(
        timeline,
        out_dir=out_dir,
        archive_before=archive_before,
        archive_after=archive_after,
        algorithm=algorithm,
        group_size=group_size,
    )
    saved.extend(
        _export_cusum_dashboard_numeric_data(
            out_dir,
            timeline,
            archive_before=archive_before,
            archive_after=archive_after,
            algorithm=algorithm,
            group_size=group_size,
        )
    )
    return saved


def _export_cusum_dashboard_numeric_data(
    out_dir: str,
    timeline: Sequence[Dict[str, Any]],
    *,
    archive_before: Optional[Dict[str, Any]] = None,
    archive_after: Optional[Dict[str, Any]] = None,
    algorithm: str = "rl",
    group_size: Optional[int] = None,
) -> List[str]:
    from RL.training_artifacts import save_cusum_dashboard_data

    return save_cusum_dashboard_data(
        out_dir,
        timeline,
        archive_before=archive_before,
        archive_after=archive_after,
        algorithm=algorithm,
        group_size=group_size,
    )


def relabel_archive_control_phases(
    archive: Dict[str, Any],
    phase_by_step: Dict[int, str],
) -> Dict[str, Any]:
    """按 train_step 映射重标 rollout 归档中的 control_phase。"""
    train_steps = np.asarray(archive["train_step"], dtype=np.int32)
    is_final = np.asarray(
        archive.get("is_final_step", np.zeros(len(train_steps), dtype=bool))
    )
    new_phases: List[str] = []
    for i, ts in enumerate(train_steps):
        ph = _normalize_control_phase(phase_by_step.get(int(ts), "rising"))
        new_phases.append(ph)
    out = dict(archive)
    out["control_phase"] = np.asarray(new_phases, dtype=object)
    out["is_final_step"] = is_final
    return out


def summarize_phase_counts(phases: Sequence[str]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for ph in phases:
        key = _normalize_control_phase(ph)
        counts[key] = counts.get(key, 0) + 1
    return counts


def _phase_percentages(counts: Dict[str, int], keys: Sequence[str]) -> List[float]:
    total = sum(counts.get(k, 0) for k in keys)
    if total <= 0:
        return [0.0 for _ in keys]
    return [100.0 * counts.get(k, 0) / total for k in keys]


def _rollout_visual_phase_counts(archive: Dict[str, Any]) -> Dict[str, int]:
    return _rollout_cusum_phase_counts(archive)


def _annotate_percent_bars(ax, bars, values: Sequence[float], counts: Sequence[int]) -> None:
    for bar, pct, cnt in zip(bars, values, counts):
        if cnt <= 0:
            continue
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{pct:.0f}%\n({cnt})",
            ha="center",
            va="bottom",
            fontsize=7,
        )


def plot_cusum_phase_debug_dashboard(
    timeline: Sequence[Dict[str, Any]],
    *,
    out_dir: str,
    archive_before: Optional[Dict[str, Any]] = None,
    archive_after: Optional[Dict[str, Any]] = None,
    algorithm: str = "rl",
    group_size: Optional[int] = None,
) -> List[str]:
    """CUSUM 阶段诊断图：时间线、S(t)、阶段分布对比。"""
    os.makedirs(out_dir, exist_ok=True)
    saved: List[str] = []

    steps = np.array([int(t["train_step"]) for t in timeline], dtype=int)
    avg_time = np.array([float(t["avg_time"]) for t in timeline], dtype=float)
    s_t = np.array([float(t.get("S_t", float("nan"))) for t in timeline], dtype=float)
    phases = [str(t["control_phase"]) for t in timeline]

    fig = plt.figure(figsize=(12, 11))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 0.95], hspace=0.35)
    ax0 = fig.add_subplot(gs[0, :])
    ax1 = fig.add_subplot(gs[1, :], sharex=ax0)
    ax_step = fig.add_subplot(gs[2, 0])
    ax_roll = fig.add_subplot(gs[2, 1])
    for ph in CUSUM_VIZ_PHASES:
        mask = np.array([p == ph for p in phases], dtype=bool)
        if not np.any(mask):
            continue
        ax0.scatter(
            steps[mask],
            avg_time[mask],
            c=PHASE_COLORS.get(ph, "#888"),
            label=PHASE_LABELS_EN.get(ph, ph),
            s=28,
            alpha=0.85,
        )
    ax0.set_ylabel("Avg Time (s)")
    ax0.set_xlabel("Training Step")
    ax0.set_title(f"{algorithm.upper()} Training Steps Colored by CUSUM Phase (avg_time)")
    ax0.legend(loc="best", fontsize=8)
    ax0.grid(True, alpha=0.25)

    valid_s = np.isfinite(s_t)
    for ph in CUSUM_VIZ_PHASES:
        mask = np.array([p == ph for p in phases], dtype=bool) & valid_s
        if not np.any(mask):
            continue
        ax1.scatter(
            steps[mask],
            s_t[mask],
            c=PHASE_COLORS.get(ph, "#888"),
            label=PHASE_LABELS_EN.get(ph, ph),
            s=28,
            alpha=0.85,
        )
    ax1.set_ylabel("S(t)")
    ax1.set_xlabel("Training Step")
    ax1.set_title("Stability Metric S(t) · Two-Phase CUSUM")
    ax1.legend(loc="best", fontsize=8)
    ax1.grid(True, alpha=0.25)

    phase_order = list(CUSUM_VIZ_PHASES)
    tl_counts = summarize_phase_counts(phases)
    tl_keys = [p for p in phase_order if tl_counts.get(p, 0)]
    tl_pcts = _phase_percentages(tl_counts, tl_keys)
    tl_colors = [PHASE_COLORS.get(k, "#888") for k in tl_keys]
    step_bars = ax_step.bar(
        [PHASE_LABELS_EN.get(k, k) for k in tl_keys],
        tl_pcts,
        color=tl_colors,
    )
    _annotate_percent_bars(
        ax_step,
        step_bars,
        tl_pcts,
        [tl_counts.get(k, 0) for k in tl_keys],
    )
    ax_step.set_ylabel("Share (%)")
    ax_step.set_ylim(0, max(tl_pcts + [5.0]) * 1.25)
    ax_step.set_title(f"Training-Step Phase Share (N={len(timeline)} steps)")
    ax_step.grid(True, alpha=0.25, axis="y")

    if archive_after is not None:
        if group_size is None and len(timeline) > 0:
            group_size = max(1, len(archive_after["train_step"]) // len(timeline))
        after_counts = _rollout_visual_phase_counts(archive_after)
        roll_keys = [p for p in phase_order if after_counts.get(p, 0)]
        roll_pcts = _phase_percentages(after_counts, roll_keys)
        roll_colors = [PHASE_COLORS.get(k, "#888") for k in roll_keys]
        roll_bars = ax_roll.bar(
            [PHASE_LABELS_EN.get(k, k) for k in roll_keys],
            roll_pcts,
            color=roll_colors,
        )
        _annotate_percent_bars(
            ax_roll,
            roll_bars,
            roll_pcts,
            [after_counts.get(k, 0) for k in roll_keys],
        )
        filtered_after = _filter_archive_for_viz(archive_after)
        n_roll = len(filtered_after["train_step"])
        gs_note = f", G={group_size}" if group_size else ""
        ax_roll.set_title(
            f"Rollout Share (N={n_roll}{gs_note}, excluding end-of-training batch)"
        )
        ax_roll.tick_params(axis="x", labelrotation=20)
        if archive_before is not None:
            before_counts = _rollout_visual_phase_counts(archive_before)
            before_total = sum(before_counts.values())
            after_total = sum(after_counts.values())
            if before_total == after_total and before_counts != after_counts:
                ax_roll.text(
                    0.02,
                    0.98,
                    "Archive labels before relabel were wrong\n"
                    "(all rising); bars show CUSUM-replayed phases",
                    transform=ax_roll.transAxes,
                    va="top",
                    ha="left",
                    fontsize=7,
                    color="#666666",
                )
    elif archive_before is not None:
        before_counts = _rollout_visual_phase_counts(archive_before)
        roll_keys = [p for p in phase_order if before_counts.get(p, 0)]
        roll_pcts = _phase_percentages(before_counts, roll_keys)
        roll_bars = ax_roll.bar(
            [PHASE_LABELS_EN.get(k, k) for k in roll_keys],
            roll_pcts,
            color=[PHASE_COLORS.get(k, "#888") for k in roll_keys],
        )
        _annotate_percent_bars(
            ax_roll,
            roll_bars,
            roll_pcts,
            [before_counts.get(k, 0) for k in roll_keys],
        )
        ax_roll.set_title("Rollout Share (archive original labels)")
    else:
        ax_roll.set_visible(False)

    ax_roll.set_ylabel("Share (%)")
    if archive_after is not None or archive_before is not None:
        roll_max = max(roll_pcts + [5.0]) * 1.25 if roll_keys else 5.0
        ax_roll.set_ylim(0, roll_max)
    ax_roll.grid(True, alpha=0.25, axis="y")

    fig.subplots_adjust(hspace=0.38, bottom=0.08, top=0.96)
    dash_path = os.path.join(out_dir, "cusum_phase_debug_dashboard.png")
    fig.savefig(dash_path, dpi=200)
    plt.close(fig)
    saved.append(os.path.abspath(dash_path))

    return saved


class SequenceSpaceRecorder:
    """逐步保存 rollout 序列及元数据，训练结束后写入磁盘。"""

    def __init__(
        self,
        log_dir: str,
        config: Any,
        *,
        enabled: bool = True,
    ):
        self.enabled = bool(enabled)
        self.log_dir = str(log_dir)
        subdir = str(getattr(config, "SEQUENCE_SPACE_SUBDIR", "sequence_space"))
        self.out_dir = os.path.join(self.log_dir, subdir)
        self.config = config
        self.phase_tracker = TrainingPhaseTracker(config)
        self._train_steps: List[int] = []
        self._phases: List[str] = []
        self._rewards: List[float] = []
        self._times: List[float] = []
        self._violations: List[float] = []
        self._is_final: List[bool] = []
        self._sequences: List[List[int]] = []
        self._last_train_step: Optional[int] = None

    @property
    def num_sequences(self) -> int:
        return len(self._sequences)

    def record_rollout(
        self,
        train_step: int,
        metrics: Dict[str, Any],
        sequences: Sequence[Sequence[int]],
        rewards: Sequence[float],
        execution_times: Sequence[float],
        reward_infos: Optional[Sequence[Dict[str, Any]]] = None,
        env: Any = None,
    ) -> None:
        if not self.enabled:
            return
        phase = self.phase_tracker.resolve_phase(train_step, metrics)
        self._last_train_step = int(train_step)
        n = len(sequences)
        for i in range(n):
            seq = [int(x) for x in sequences[i]]
            reward = float(rewards[i]) if i < len(rewards) else float("nan")
            t = float(execution_times[i]) if i < len(execution_times) else float("nan")
            viol = 0.0
            if reward_infos is not None and i < len(reward_infos):
                info = reward_infos[i] if isinstance(reward_infos[i], dict) else {}
                penalty = info.get("constraint_penalty") or {}
                if isinstance(penalty, dict):
                    viol = float(penalty.get("violation_count", 0))
            elif env is not None:
                constraints = (
                    getattr(env, "source_constraints", None)
                    or getattr(env, "constraints", None)
                    or {}
                )
                vr = AutoregressivePolicyNetwork.validate_constraints(
                    seq, constraints, verbose=False
                )
                viol = float(len(vr.get("violations", [])))

            self._train_steps.append(int(train_step))
            self._phases.append(phase)
            self._rewards.append(reward)
            self._times.append(t)
            self._violations.append(viol)
            self._is_final.append(False)
            self._sequences.append(seq)

    def mark_final_step(self) -> None:
        if not self.enabled or self._last_train_step is None:
            return
        last = int(self._last_train_step)
        for i, step in enumerate(self._train_steps):
            if step == last:
                self._is_final[i] = True

    def save_archive(self) -> str:
        os.makedirs(self.out_dir, exist_ok=True)
        path = os.path.join(self.out_dir, "rollout_archive.npz")
        seq_obj = np.array(self._sequences, dtype=object)
        np.savez_compressed(
            path,
            train_step=np.asarray(self._train_steps, dtype=np.int32),
            control_phase=np.asarray(self._phases, dtype=object),
            reward=np.asarray(self._rewards, dtype=np.float64),
            total_time=np.asarray(self._times, dtype=np.float64),
            violation_count=np.asarray(self._violations, dtype=np.float64),
            is_final_step=np.asarray(self._is_final, dtype=bool),
            sequences=seq_obj,
        )
        meta = {
            "num_sequences": len(self._sequences),
            "test_config_path": getattr(self.config, "TEST_CONFIG_PATH", ""),
            "phase_labels": PHASE_LABELS_EN,
        }
        with open(os.path.join(self.out_dir, "rollout_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        return os.path.abspath(path)

    @classmethod
    def load_archive(cls, archive_path: str) -> Dict[str, Any]:
        data = np.load(archive_path, allow_pickle=True)
        return {k: data[k] for k in data.files}


def _resolve_test_item(env: Any, token: int) -> Optional[Dict[str, Any]]:
    """rollout 序列元素为 env.test_items 下标（memory idx），兼容极少数按 id 存储的旧数据。"""
    test_items = getattr(env, "test_items", None) or []
    idx = int(token)
    if 0 <= idx < len(test_items):
        item = test_items[idx]
        if isinstance(item, dict):
            return item
    for item in test_items:
        if isinstance(item, dict) and int(item.get("id", -1)) == idx:
            return item
    return None


def _build_instrument_maps(env: Any) -> Tuple[Dict[int, str], List[str]]:
    instances = getattr(env, "instrument_instances", None) or []
    id_to_type: Dict[int, str] = {}
    type_set = set()
    for inst in instances:
        if not isinstance(inst, dict):
            continue
        iid = inst.get("id")
        typ = str(inst.get("type", "unknown"))
        if iid is not None:
            id_to_type[int(iid)] = typ
            type_set.add(typ)
    type_vocab = sorted(type_set) or ["unknown"]
    return id_to_type, type_vocab


def _instrument_ids_for_test(test_item: Dict[str, Any]) -> List[int]:
    reqs = test_item.get("instrument_requirements") or []
    ids: List[int] = []
    for req in reqs:
        if not isinstance(req, dict):
            continue
        iid = req.get("instrument_id")
        if iid is None:
            continue
        ids.append(int(iid))
    return sorted(set(ids))


def extract_sequence_features(
    sequence: Sequence[int],
    env: Any,
    *,
    total_time: float,
    violation_count: float,
    instrument_type_vocab: Optional[List[str]] = None,
    id_to_type: Optional[Dict[int, str]] = None,
) -> np.ndarray:
    """
    序列统计特征（AIj建议 方案A 简化实现）。
    维度: |types|*2 (切换/块) + 5 标量
    """
    if id_to_type is None or instrument_type_vocab is None:
        id_to_type, instrument_type_vocab = _build_instrument_maps(env)

    type_switch = {t: 0 for t in instrument_type_vocab}
    type_blocks = {t: 0 for t in instrument_type_vocab}

    prev_types: Optional[frozenset] = None
    prev_inst: Optional[frozenset] = None
    blocks = 0
    overlap_hits = 0
    pair_count = 0

    for tid in sequence:
        item = _resolve_test_item(env, int(tid))
        if item is None:
            continue
        inst_ids = frozenset(_instrument_ids_for_test(item))
        types = frozenset(id_to_type.get(i, "unknown") for i in inst_ids) or frozenset({"unknown"})

        if prev_inst is not None:
            pair_count += 1
            if prev_inst & inst_ids:
                overlap_hits += 1
            if types != prev_types:
                blocks += 1
                for t in types.symmetric_difference(prev_types):
                    if t in type_switch:
                        type_switch[t] += 1
        else:
            blocks += 1

        for t in types:
            if t in type_blocks:
                type_blocks[t] += 1

        prev_types = types
        prev_inst = inst_ids

    seq_len = max(1, len(sequence))
    switch_vec = [float(type_switch[t]) / seq_len for t in instrument_type_vocab]
    block_vec = [float(type_blocks[t]) / seq_len for t in instrument_type_vocab]
    overlap_ratio = float(overlap_hits) / float(max(1, pair_count))
    norm_blocks = float(blocks) / float(seq_len)
    norm_time = float(total_time) if np.isfinite(total_time) else 0.0
    norm_viol = float(violation_count)

    extras = np.array(
        [overlap_ratio, norm_blocks, norm_viol, norm_time, float(seq_len)],
        dtype=np.float64,
    )
    return np.concatenate([switch_vec, block_vec, extras], dtype=np.float64)


def _visual_phase_labels(phases: Sequence[str], is_final: Sequence[bool]) -> List[str]:
    labels: List[str] = []
    for ph, fin in zip(phases, is_final):
        if fin:
            labels.append("final")
        else:
            labels.append(_normalize_control_phase(ph))
    return labels


def _normalize_sequence(seq: Any) -> List[int]:
    if seq is None:
        return []
    if isinstance(seq, np.ndarray):
        return [int(x) for x in seq.reshape(-1).tolist()]
    return [int(x) for x in seq]


def _sequence_key(seq: Sequence[int]) -> Tuple[int, ...]:
    return tuple(_normalize_sequence(seq))


def _levenshtein_distance(a: Sequence[int], b: Sequence[int]) -> int:
    a_list = _normalize_sequence(a)
    b_list = _normalize_sequence(b)
    if a_list == b_list:
        return 0
    if not a_list:
        return len(b_list)
    if not b_list:
        return len(a_list)
    prev = list(range(len(b_list) + 1))
    for i, ca in enumerate(a_list, start=1):
        curr = [i]
        for j, cb in enumerate(b_list, start=1):
            ins = curr[j - 1] + 1
            delete = prev[j] + 1
            replace_cost = prev[j - 1] + (0 if ca == cb else 1)
            curr.append(min(ins, delete, replace_cost))
        prev = curr
    return prev[-1]


def _convex_hull_area(coords: np.ndarray) -> float:
    if coords.shape[0] < 3:
        return 0.0
    try:
        hull = ConvexHull(coords)
        return float(hull.volume)
    except Exception:
        return 0.0


def _mean_pairwise_edit_distance(
    sequences: Sequence[Sequence[int]],
    *,
    max_pairs: int = 500,
    seed: int = 42,
) -> float:
    n = len(sequences)
    if n < 2:
        return 0.0
    rng = np.random.default_rng(seed)
    pairs: List[Tuple[int, int]] = []
    if n * (n - 1) // 2 <= max_pairs:
        for i in range(n):
            for j in range(i + 1, n):
                pairs.append((i, j))
    else:
        seen = set()
        while len(pairs) < max_pairs:
            i, j = rng.integers(0, n, size=2)
            if i == j:
                continue
            if i > j:
                i, j = j, i
            if (i, j) in seen:
                continue
            seen.add((i, j))
            pairs.append((i, j))
    dists = [
        _levenshtein_distance(sequences[i], sequences[j])
        / max(len(_normalize_sequence(sequences[i])), len(_normalize_sequence(sequences[j])), 1)
        for i, j in pairs
    ]
    return float(np.mean(dists)) if dists else 0.0


def compute_exploration_metrics(
    archive: Dict[str, Any],
    coords: np.ndarray,
) -> Dict[str, Any]:
    archive = _filter_archive_for_viz(archive)
    sequences = archive["sequences"]
    phases = archive["control_phase"]
    violations = np.asarray(archive["violation_count"], dtype=float)
    vis_phases = [_normalize_control_phase(p) for p in phases]

    unique_all = len({_sequence_key(seq) for seq in sequences})
    metrics: Dict[str, Any] = {
        "num_sequences": len(sequences),
        "unique_sequences": unique_all,
        "unique_ratio": float(unique_all) / float(max(1, len(sequences))),
        "mean_normalized_edit_distance": _mean_pairwise_edit_distance(sequences),
        "embedding_convex_hull_area": _convex_hull_area(coords),
        "violation_rate": float(np.mean(violations > 0)) if len(violations) else 0.0,
        "by_phase": {},
    }

    for phase_key in CUSUM_VIZ_PHASES:
        mask = np.array([p == phase_key for p in vis_phases], dtype=bool)
        if not np.any(mask):
            continue
        phase_seqs = [sequences[i] for i in np.where(mask)[0]]
        phase_coords = coords[mask]
        phase_viol = violations[mask]
        phase_unique = len({_sequence_key(seq) for seq in phase_seqs})
        metrics["by_phase"][phase_key] = {
            "count": int(mask.sum()),
            "unique_sequences": phase_unique,
            "unique_ratio": float(phase_unique) / float(max(1, int(mask.sum()))),
            "mean_normalized_edit_distance": _mean_pairwise_edit_distance(phase_seqs),
            "embedding_convex_hull_area": _convex_hull_area(phase_coords),
            "violation_rate": float(np.mean(phase_viol > 0)) if len(phase_viol) else 0.0,
        }
    return metrics


def _fit_embedding(features: np.ndarray, seed: int = 42) -> Tuple[np.ndarray, str]:
    n, d = features.shape
    if n < 3:
        coords = PCA(n_components=min(2, d, n)).fit_transform(features)
        return coords, "pca"
    perplexity = int(min(30, max(5, (n - 1) // 3)))
    try:
        coords = TSNE(
            n_components=2,
            random_state=seed,
            perplexity=perplexity,
            init="pca",
            learning_rate="auto",
        ).fit_transform(features)
        return coords, "tsne"
    except Exception:
        coords = PCA(n_components=2).fit_transform(features)
        return coords, "pca"


def _ensure_env_loaded_for_viz(env: Any) -> None:
    """离线绘图时 env 可能尚未 reset，需先加载 test_items / instrument_instances。"""
    test_items = getattr(env, "test_items", None) or []
    if test_items:
        return
    test_config_path = getattr(getattr(env, "config", None), "TEST_CONFIG_PATH", None)
    if test_config_path and os.path.isfile(str(test_config_path)):
        env.reset(test_config_path=str(test_config_path), skip_shuffle_check=True)
        return
    env.reset(skip_shuffle_check=True)


def plot_sequence_space(
    archive: Dict[str, Any],
    env: Any,
    out_dir: str,
    *,
    algorithm: str = "rl",
    seed: int = 42,
) -> List[str]:
    os.makedirs(out_dir, exist_ok=True)
    _ensure_env_loaded_for_viz(env)
    archive = _filter_archive_for_viz(archive)
    sequences = archive["sequences"]
    rewards = np.asarray(archive["reward"], dtype=float)
    times = np.asarray(archive["total_time"], dtype=float)
    violations = np.asarray(archive["violation_count"], dtype=float)
    phases = archive["control_phase"]
    vis_phases = [_normalize_control_phase(p) for p in phases]

    id_to_type, type_vocab = _build_instrument_maps(env)
    feat_list = []
    for i, seq in enumerate(sequences):
        seq_list = list(seq) if not isinstance(seq, list) else seq
        feat_list.append(
            extract_sequence_features(
                seq_list,
                env,
                total_time=float(times[i]) if i < len(times) else float("nan"),
                violation_count=float(violations[i]) if i < len(violations) else 0.0,
                instrument_type_vocab=type_vocab,
                id_to_type=id_to_type,
            )
        )
    features = np.vstack(feat_list)
    features = StandardScaler().fit_transform(features)
    coords, method = _fit_embedding(features, seed=seed)
    np.save(os.path.join(out_dir, "sequence_features.npy"), features)
    np.save(os.path.join(out_dir, "sequence_embedding_2d.npy"), coords)

    exploration_metrics = compute_exploration_metrics(archive, coords)
    exploration_metrics["embedding_method"] = method
    metrics_path = os.path.join(out_dir, "exploration_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(exploration_metrics, f, ensure_ascii=False, indent=2)

    saved: List[str] = []

    # Publish only sequence_space_by_reward.png (English labels)
    valid_r = np.isfinite(rewards)
    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(
        coords[valid_r, 0],
        coords[valid_r, 1],
        c=rewards[valid_r],
        cmap="RdYlGn",
        alpha=0.7,
        s=40,
        edgecolors="none",
    )
    fig.colorbar(sc, ax=ax, label="Reward")
    ax.set_title(
        f"{algorithm.upper()} Sequence Space Colored by Reward ({method.upper()})"
    )
    ax.set_xlabel("Embedding Dim-1")
    ax.set_ylabel("Embedding Dim-2")
    ax.grid(True, alpha=0.25)
    by_reward_path = os.path.join(out_dir, "sequence_space_by_reward.png")
    fig.tight_layout()
    fig.savefig(by_reward_path, dpi=200)
    plt.close(fig)
    saved.append(os.path.abspath(by_reward_path))

    # Length histogram: CSV data only (no PNG under sequence_space/)
    lengths = [len(list(s) if not isinstance(s, list) else s) for s in sequences]
    viol_arr = np.asarray(violations, dtype=float) if len(violations) else np.array([])
    from RL.training_artifacts import save_sequence_length_histogram_csv

    save_sequence_length_histogram_csv(
        out_dir,
        lengths,
        violations=viol_arr.tolist() if len(viol_arr) else None,
    )

    # Keep only the published PNG under sequence_space/
    for name in os.listdir(out_dir):
        if not name.lower().endswith(".png"):
            continue
        if name not in SEQUENCE_SPACE_PUBLISH_PNGS:
            old_path = os.path.join(out_dir, name)
            try:
                os.remove(old_path)
            except OSError:
                pass

    return [p for p in saved if os.path.basename(p) in SEQUENCE_SPACE_PUBLISH_PNGS]


def finalize_sequence_space_viz(
    recorder: Optional[SequenceSpaceRecorder],
    env: Any,
    *,
    algorithm: str = "rl",
) -> List[str]:
    if recorder is None or not recorder.enabled or recorder.num_sequences == 0:
        return []
    recorder.mark_final_step()
    archive_path = recorder.save_archive()
    archive = SequenceSpaceRecorder.load_archive(archive_path)
    try:
        return plot_sequence_space(
            archive,
            env,
            recorder.out_dir,
            algorithm=algorithm,
            seed=int(getattr(recorder.config, "SEED", 42)),
        )
    except Exception as exc:
        import traceback

        print(
            f"[sequence_space_viz] Plot failed (archive kept: {archive_path}): {exc}"
        )
        traceback.print_exc()
        return []
