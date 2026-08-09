"""
GSC (group-size control)控制图与 CSV（离线模拟与在线训练共用格式）。
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

from RL.gsc_controller import GscControlConfig
from RL.gsc_knn_fit import knn_fit_series


def _configure_gsc_control_fonts() -> None:
    """English labels; DejaVu Sans for consistent export."""
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
    plt.rcParams["axes.unicode_minus"] = False


def _legend_if_labeled(ax, *extra_axes, loc="best", fontsize=8, ncol=1) -> None:
    lines, labels = ax.get_legend_handles_labels()
    for ex in extra_axes:
        if ex is None:
            continue
        l2, lb2 = ex.get_legend_handles_labels()
        lines, labels = lines + l2, labels + lb2
    if labels:
        ax.legend(lines, labels, loc=loc, fontsize=fontsize, ncol=ncol)


def _sim_has_cusum_T_panel(sim: Dict[str, np.ndarray]) -> bool:
    """CUSUM T 子图已移除；保留接口以兼容旧 sim 字典。"""
    return False


def _sim_r_total(sim: Dict[str, np.ndarray]) -> np.ndarray | None:
    """组内复合总奖励（时间+约束）；兼容旧键 avg_reward。"""
    for key in ("R_total", "avg_reward"):
        arr = sim.get(key)
        if arr is None:
            continue
        a = np.asarray(arr, dtype=float)
        if a.size:
            return a
    return None


def _sim_r_time(sim: Dict[str, np.ndarray]) -> np.ndarray | None:
    """稳定性用时间奖励（默认 -avg_time）；兼容旧键 R。"""
    for key in ("R_time", "R"):
        arr = sim.get(key)
        if arr is None:
            continue
        a = np.asarray(arr, dtype=float)
        if a.size:
            return a
    return None


def _sim_has_reward_panel(sim: Dict[str, np.ndarray]) -> bool:
    rt = _sim_r_total(sim)
    rtime = _sim_r_time(sim)
    if rt is not None and np.any(np.isfinite(rt)):
        return True
    if rtime is not None and np.any(np.isfinite(rtime)):
        return True
    return False


def _compute_reward_knn_overlay(
    steps: np.ndarray,
    sim: Dict[str, np.ndarray],
    cfg: GscControlConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """对 R_total（时间+约束复合奖励）做 KNN 拟合。"""
    if not cfg.plot_knn_overlay:
        return np.array([], dtype=float), np.array([], dtype=float)
    y = _sim_r_total(sim)
    if y is None or y.size != steps.size or not np.any(np.isfinite(y)):
        return np.array([], dtype=float), np.array([], dtype=float)
    # 复合总奖励为负值，必须在 y 空间线性拟合（不可用 log(y)）
    return knn_fit_series(
        steps,
        y,
        k_bandwidth=int(cfg.knn_k_bandwidth),
        log_y=False,
        phase_mode=str(cfg.knn_phase_mode),
        phase_step=float(cfg.knn_phase_step),
        k_early=float(cfg.knn_k_early),
        k_late=float(cfg.knn_k_late),
    )


def _sim_r_knn_trend(sim: Dict[str, np.ndarray]) -> np.ndarray | None:
    for key in ("R_knn_trend", "R_knn"):
        arr = sim.get(key)
        if arr is None:
            continue
        a = np.asarray(arr, dtype=float)
        if a.size:
            return a
    return None


def _refinement_start_step(steps: np.ndarray, sim: Dict[str, np.ndarray]) -> float | None:
    """控制精调期起点 step（CUSUM/两阶段）；供对照，KNN 绘制改用课程起点。"""
    events = _collect_cusum_plot_events(steps, sim)
    for key in ("refinement_start", "phase3_start"):
        if key in events:
            x = events[key][0]
            if x is not None and np.isfinite(float(x)):
                return float(x)
    p3 = sim.get("phase3_start_step")
    if p3 is not None:
        arr = np.asarray(p3, dtype=float)
        ok = arr[np.isfinite(arr)]
        if ok.size:
            return float(ok[-1])
    return None


def _is_curriculum_full_phase(value: Any) -> bool:
    """识别课程 full 阶段（兼容数值 1 / 字符串 full）。"""
    if value is None:
        return False
    text = str(value).strip().lower()
    if text in ("full", "1", "1.0", "true"):
        return True
    try:
        return float(text) >= 0.5
    except ValueError:
        return False


def _curriculum_full_start_from_metrics_csv(path: Path | str) -> float | None:
    """从 training_metrics.csv 读取 time_only→full 切换 step。"""
    path = Path(path)
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or "step" not in rows[0]:
        return None
    phase_key = None
    for cand in ("curriculum_phase", "curriculum_constraint_scale"):
        if cand in rows[0]:
            phase_key = cand
            break
    if phase_key is None:
        return None
    prev_full = None
    for row in rows:
        try:
            step = float(row["step"])
        except (TypeError, ValueError):
            continue
        is_full = _is_curriculum_full_phase(row.get(phase_key))
        if prev_full is False and is_full:
            return float(step)
        if prev_full is None:
            prev_full = is_full
            if is_full:
                return float(step)
            continue
        prev_full = is_full
    return None


def _find_sibling_training_metrics_csv(hint: Path | str | None) -> Path | None:
    """相对 gsc_control CSV/目录定位 training_curves/training_metrics.csv。"""
    if hint is None:
        return None
    p = Path(hint)
    bases = []
    if p.is_file():
        bases.extend([p.parent, p.parent.parent])
    else:
        bases.extend([p, p.parent])
    seen = set()
    for base in bases:
        cand = (base / "training_curves" / "training_metrics.csv").resolve()
        key = str(cand)
        if key in seen:
            continue
        seen.add(key)
        if cand.is_file():
            return cand
    return None


def _infer_curriculum_full_start_from_rewards(
    steps: np.ndarray, sim: Dict[str, np.ndarray]
) -> float | None:
    """无课程日志时：以 R_total 与 R_time 首次明显分离近似约束引入点。"""
    r_total = _sim_r_total(sim)
    r_time = _sim_r_time(sim)
    if (
        r_total is None
        or r_time is None
        or int(r_total.size) != int(steps.size)
        or int(r_time.size) != int(steps.size)
    ):
        return None
    diff = np.abs(np.asarray(r_total, dtype=float) - np.asarray(r_time, dtype=float))
    ok = np.isfinite(diff) & (diff > 0.05)
    if not np.any(ok):
        return None
    return float(np.asarray(steps, dtype=float)[int(np.flatnonzero(ok)[0])])


def attach_curriculum_full_start(
    sim: Dict[str, np.ndarray],
    *,
    metrics_csv: Path | str | None = None,
    hint_path: Path | str | None = None,
) -> float | None:
    """把课程 full 起点写入 sim['curriculum_full_start_step']，供 KNN 裁剪。"""
    start: float | None = None
    raw = sim.get("curriculum_full_start_step")
    if raw is not None:
        arr = np.asarray(raw, dtype=float).ravel()
        fin = arr[np.isfinite(arr)]
        if fin.size:
            start = float(fin[0])
    if start is None:
        metrics = Path(metrics_csv) if metrics_csv else _find_sibling_training_metrics_csv(
            hint_path
        )
        if metrics is not None:
            start = _curriculum_full_start_from_metrics_csv(metrics)
    if start is None:
        phase = sim.get("curriculum_phase")
        if phase is not None and int(np.asarray(phase).size) == int(sim["steps"].size):
            arr = np.asarray(phase, dtype=object)
            steps = np.asarray(sim["steps"], dtype=float)
            prev = None
            for i, val in enumerate(arr):
                is_full = _is_curriculum_full_phase(val)
                if prev is False and is_full:
                    start = float(steps[i])
                    break
                if prev is None and is_full:
                    start = float(steps[i])
                    break
                prev = is_full
    if start is None:
        start = _infer_curriculum_full_start_from_rewards(sim["steps"], sim)
    if start is not None and np.isfinite(start):
        sim["curriculum_full_start_step"] = np.asarray([float(start)], dtype=float)
        return float(start)
    return None


def _knn_draw_start_step(steps: np.ndarray, sim: Dict[str, np.ndarray]) -> float | None:
    """KNN 绘制起点：统一用课程 time_only→full，不再用控制精调期。"""
    start = attach_curriculum_full_start(sim)
    if start is not None:
        return start
    # 无课程信息时不画上升期 KNN（保守：整段不显示）
    return None


def _mask_series_before_step(
    steps: np.ndarray,
    values: np.ndarray,
    start_step: float | None,
) -> np.ndarray:
    """将 start_step 之前的点置为 nan。"""
    out = np.asarray(values, dtype=float).copy()
    if start_step is None or out.size != steps.size:
        return np.full_like(out, np.nan, dtype=float) if start_step is None else out
    out[np.asarray(steps, dtype=float) < float(start_step)] = np.nan
    return out


def _plot_reward_panel(
    ax,
    steps: np.ndarray,
    sim: Dict[str, np.ndarray],
    cfg: GscControlConfig,
) -> None:
    """奖励子图：R_total、R_time；KNN 自课程 full 起点起绘制。"""
    r_total = _sim_r_total(sim)
    r_time = _sim_r_time(sim)
    r_knn = _sim_r_knn_trend(sim)
    knn_start = _knn_draw_start_step(steps, sim)
    lines = []
    if r_total is not None and r_total.size == steps.size and np.any(np.isfinite(r_total)):
        ax.plot(steps, r_total, "-", color="#1f77b4", lw=1.6, label="R_total (time+constraint)")
        lines.append("R_total")
    if r_time is not None and r_time.size == steps.size and np.any(np.isfinite(r_time)):
        ax.plot(
            steps,
            r_time,
            ":",
            color="#9467bd",
            lw=1.2,
            alpha=0.75,
            label="R_time raw",
        )
        lines.append("R_time")
    if r_knn is not None and r_knn.size == steps.size and np.any(np.isfinite(r_knn)):
        knn_plot = _mask_series_before_step(steps, r_knn, knn_start)
        if np.any(np.isfinite(knn_plot)):
            ax.plot(
                steps,
                knn_plot,
                "-",
                color="#d62728",
                lw=1.8,
                alpha=0.9,
                label="R_knn trend (from curriculum full)",
            )
            lines.append("R_knn")
    elif cfg.plot_knn_overlay:
        fit_x, fit_y = _compute_reward_knn_overlay(steps, sim, cfg)
        if fit_x.size >= 2 and fit_y.size == fit_x.size:
            order = np.argsort(fit_x)
            fx = fit_x[order]
            fy = fit_y[order]
            if knn_start is None:
                fy = np.full_like(fy, np.nan, dtype=float)
            else:
                fy = fy.copy()
                fy[fx < float(knn_start)] = np.nan
            if np.any(np.isfinite(fy)):
                ax.plot(
                    fx,
                    fy,
                    "-",
                    color="#d62728",
                    lw=1.8,
                    alpha=0.9,
                    label="R_total KNN fit (from curriculum full)",
                )
                lines.append("R_total_knn")
    ax.set_ylabel("R_total / R_time")
    if lines:
        ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.3)


def _step_index(steps: np.ndarray, step_val: float) -> int:
    idx = np.where(np.isclose(steps, step_val))[0]
    if idx.size:
        return int(idx[0])
    return int(np.argmin(np.abs(steps - step_val)))


def _sim_phase_array(sim: Dict[str, np.ndarray]) -> np.ndarray | None:
    phase = sim.get("control_phase")
    if phase is None or not np.asarray(phase).size:
        phase = sim.get("cusum_phase")
    if phase is None or not np.asarray(phase).size:
        return None
    return np.asarray(phase, dtype=object)


def _monitoring_block_start_before(phase_arr: np.ndarray, before_i: int) -> int | None:
    """Phase3 之前最后一次进入 monitoring 的索引（应对 regrowth 后多段阶段）。"""
    if before_i <= 0:
        return None
    i = before_i - 1
    while i >= 0 and str(phase_arr[i]).strip().lower() != "monitoring":
        i -= 1
    if i < 0:
        return None
    while i >= 0 and str(phase_arr[i]).strip().lower() == "monitoring":
        i -= 1
    return int(i + 1)


def _classify_tighten_step(
    i: int,
    zone: str,
    action: str,
    sim: Dict[str, np.ndarray],
) -> str:
    """
    收紧步分类：adjustable=参数仍有档位可动；at_bound=触发收紧但 G/E/B 均已无上界空间。
    非收紧步返回空串。
    """
    z = str(zone or "").strip().lower()
    act = str(action or "").strip()
    if z != "tighten" and not act.lower().startswith("tighten"):
        return ""
    act_l = act.lower()
    if act_l == "tighten:at_bound" or act_l.endswith(":at_bound"):
        return "at_bound"
    if act.startswith("tighten:") and "→" in act:
        return "adjustable"
    if i > 0:
        g = np.asarray(sim.get("group_size", []), dtype=float)
        e = np.asarray(sim.get("ppo_epochs", []), dtype=float)
        b = np.asarray(sim.get("num_minibatches", []), dtype=float)
        if g.size > i and e.size > i and b.size > i:
            changed = (
                g[i] != g[i - 1]
                or e[i] != e[i - 1]
                or b[i] != b[i - 1]
            )
            return "adjustable" if changed else "at_bound"
    return "adjustable"


def _split_tighten_points(
    events: Dict[str, Tuple[float, float, int]],
    sim: Dict[str, np.ndarray],
) -> Tuple[list, list]:
    """将 tighten 事件拆为 (可调, 触顶) 两组 (step, S)。"""
    zone = np.asarray(sim.get("zone", []), dtype=object)
    action = np.asarray(sim.get("action", []), dtype=object)
    adjustable: list = []
    at_bound: list = []
    for k, v in events.items():
        if not k.startswith("tighten_"):
            continue
        i = int(v[2])
        z = str(zone[i]) if i < zone.size else ""
        act = str(action[i]) if i < action.size else ""
        kind = _classify_tighten_step(i, z, act, sim)
        pt = (float(v[0]), float(v[1]))
        if kind == "at_bound":
            at_bound.append(pt)
        elif kind == "adjustable":
            adjustable.append(pt)
    return adjustable, at_bound


def _plot_tighten_markers(
    ax_s,
    all_axes: list,
    adjustable_pts: list,
    at_bound_pts: list,
) -> None:
    """收紧：可调=红▼，触顶=灰▼。"""
    if adjustable_pts:
        xs, ys = zip(*adjustable_pts)
        for x in xs:
            _vline_all_axes(all_axes, x, color="#d62728", ls=":", lw=1.0, alpha=0.7)
        ax_s.scatter(
            xs,
            ys,
            s=60,
            c="#d62728",
            marker="v",
            edgecolors="white",
            linewidths=0.5,
            zorder=8,
            label="Tighten",
        )
    if at_bound_pts:
        xs, ys = zip(*at_bound_pts)
        for x in xs:
            _vline_all_axes(all_axes, x, color="#9e9e9e", ls=":", lw=1.0, alpha=0.65)
        ax_s.scatter(
            xs,
            ys,
            s=60,
            c="#9e9e9e",
            marker="v",
            edgecolors="white",
            linewidths=0.5,
            zorder=8,
            label="Tighten (bound)",
        )


def _collect_cusum_plot_events(
    steps: np.ndarray,
    sim: Dict[str, np.ndarray],
) -> Dict[str, Tuple[float, float, int]]:
    """提取需在图上标出的 CUSUM 事件 (step, S, index)。"""
    events: Dict[str, Tuple[float, float, int]] = {}
    s = np.asarray(sim["S"], dtype=float)

    pk = sim.get("cusum_peak_step")
    if pk is not None:
        pk_arr = np.asarray(pk, dtype=float)
        pk_ok = pk_arr[np.isfinite(pk_arr)]
        if pk_ok.size:
            pk_step = float(pk_ok[-1])
            pi = _step_index(steps, pk_step)
            events["peak"] = (float(steps[pi]), float(s[pi]), pi)

    phase_arr = _sim_phase_array(sim)
    p3_i: int | None = None
    if phase_arr is not None:
        for i in range(int(phase_arr.size)):
            ph = str(phase_arr[i]).strip().lower()
            if ph in ("target_tracking", "refinement"):
                p3_i = i
                events["phase3_start"] = (
                    float(steps[i]),
                    float(s[i]),
                    i,
                )
                if ph == "refinement":
                    events["refinement_start"] = events["phase3_start"]
                break

        p3_step = sim.get("phase3_start_step")
        if p3_step is not None and "phase3_start" not in events:
            p3_arr = np.asarray(p3_step, dtype=float)
            p3_ok = p3_arr[np.isfinite(p3_arr)]
            if p3_ok.size:
                ps = float(p3_ok[-1])
                pi = _step_index(steps, ps)
                events["phase3_start"] = (float(steps[pi]), float(s[pi]), pi)
                p3_i = pi

        if p3_i is not None:
            mon_i = _monitoring_block_start_before(phase_arr, p3_i)
            if mon_i is not None:
                events["monitor_start"] = (
                    float(steps[mon_i]),
                    float(s[mon_i]),
                    mon_i,
                )
        elif "peak" in events:
            _, _, pk_i = events["peak"]
            for i in range(pk_i, int(phase_arr.size)):
                if str(phase_arr[i]).strip().lower() == "monitoring":
                    events["monitor_start"] = (
                        float(steps[i]),
                        float(s[i]),
                        i,
                    )
                    break

    zone = np.asarray(sim.get("zone", []), dtype=object)
    action = np.asarray(sim.get("action", []), dtype=object)
    for i in range(int(steps.size)):
        z = str(zone[i]) if i < zone.size else ""
        act = str(action[i]) if i < action.size else ""
        if z == "tighten" or act.startswith("tighten"):
            events.setdefault(f"tighten_{i}", (float(steps[i]), float(s[i]), i))
        if z == "relax" or act.startswith("relax"):
            events.setdefault(f"relax_{i}", (float(steps[i]), float(s[i]), i))

    return events


def _vline_all_axes(axes, x: float, **kwargs) -> None:
    for ax in axes:
        ax.axvline(x, **kwargs)


def _phase_boundary_events_for_plot(
    steps: np.ndarray,
    sim: Dict[str, np.ndarray],
) -> Dict[str, Tuple[float, float, int]]:
    """绘图用阶段事件：蓝色分割线/色带以课程 full 为准（覆盖控制精调期起点）。"""
    events = _collect_cusum_plot_events(steps, sim)
    curr = attach_curriculum_full_start(sim)
    if curr is None or not np.isfinite(float(curr)):
        return events
    pi = _step_index(steps, float(curr))
    s = np.asarray(sim.get("S", []), dtype=float)
    y = float(s[pi]) if pi < s.size and np.isfinite(s[pi]) else float("nan")
    if not np.isfinite(y):
        for j in range(pi, int(s.size)):
            if np.isfinite(s[j]):
                y = float(s[j])
                break
    if not np.isfinite(y):
        y = 0.0
    boundary = (float(steps[pi]), y, pi)
    events["curriculum_full_start"] = boundary
    events["refinement_start"] = boundary
    events["phase3_start"] = boundary
    return events


def _shade_two_phase_regions(
    ax_s,
    steps: np.ndarray,
    events: Dict[str, Tuple[float, float, int]],
) -> None:
    """上升期 / 精调期背景着色（分割点优先为课程 full）。"""
    n = int(steps.size)
    if n < 2:
        return
    x0 = float(steps[0])
    x1 = float(steps[-1])
    ref_x = events.get(
        "curriculum_full_start",
        events.get("refinement_start", events.get("phase3_start", (None, None, -1))),
    )[0]
    if ref_x is not None and np.isfinite(float(ref_x)):
        ax_s.axvspan(x0, float(ref_x), color="#fff59d", alpha=0.15, zorder=0)
        ax_s.axvspan(float(ref_x), x1, color="#b2ebf2", alpha=0.28, zorder=0)


def _plot_cusum_control_markers(
    ax_s,
    steps: np.ndarray,
    sim: Dict[str, np.ndarray],
    cfg: GscControlConfig,
    all_axes: list,
) -> None:
    """标注课程对齐的精调分界、收紧/放松控制点。"""
    events = _phase_boundary_events_for_plot(steps, sim)

    if "phase3_start" in events:
        x, y, _ = events["phase3_start"]
        _vline_all_axes(
            all_axes,
            x,
            color="#17becf",
            ls="-",
            lw=2.0,
            alpha=0.92,
        )
        ax_s.scatter(
            [x],
            [y],
            s=60,
            c="#17becf",
            marker="D",
            edgecolors="white",
            linewidths=0.5,
            zorder=9,
            label="Curriculum switch",
        )

    tighten_adjust, tighten_bound = _split_tighten_points(events, sim)
    relax_pts = [(v[0], v[1]) for k, v in events.items() if k.startswith("relax_")]

    _plot_tighten_markers(ax_s, all_axes, tighten_adjust, tighten_bound)
    if relax_pts:
        xs, ys = zip(*relax_pts)
        for x in xs:
            _vline_all_axes(all_axes, x, color="#1f77b4", ls=":", lw=1.0, alpha=0.7)
        ax_s.scatter(
            xs,
            ys,
            s=60,
            c="#1f77b4",
            marker="^",
            edgecolors="white",
            linewidths=0.5,
            zorder=8,
            label="Relax",
        )

    if not tighten_adjust and not tighten_bound and not relax_pts:
        streak_arr = np.asarray(sim.get("exceed_streak", []), dtype=float)
        streak_fin = streak_arr[np.isfinite(streak_arr)]
        max_streak = int(np.max(streak_fin)) if streak_fin.size else 0
        k_ref = int(getattr(cfg, "two_phase_tighten_consecutive", 5))
        ax_s.text(
            0.02,
            0.98,
            f"No tighten/relax: max exceed_streak={max_streak} (K={k_ref})",
            transform=ax_s.transAxes,
            fontsize=8,
            va="top",
            ha="left",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.85),
        )

def _repair_rel_mad_for_plot(
    sim: Dict[str, np.ndarray],
) -> np.ndarray:
    """修复旧日志中因负奖励 center 取错导致的 rel_mad≈1e8。"""
    steps = np.asarray(sim.get("steps", []), dtype=float)
    rel_mad = np.asarray(sim.get("phase3_rel_mean_abs_delta", []), dtype=float)
    if rel_mad.size != steps.size or not np.any(np.isfinite(rel_mad)):
        return rel_mad
    finite = rel_mad[np.isfinite(rel_mad)]
    if finite.size == 0 or float(np.median(finite)) <= 1.0:
        return rel_mad
    mad = np.asarray(sim.get("phase3_mean_abs_delta", []), dtype=float)
    r_ref = _sim_r_time(sim)
    if r_ref is None:
        r_ref = _sim_r_total(sim)
    if (
        mad.size != steps.size
        or r_ref is None
        or int(r_ref.size) != int(steps.size)
    ):
        return rel_mad
    repaired = rel_mad.copy()
    for i in range(int(steps.size)):
        if not np.isfinite(rel_mad[i]) or not np.isfinite(mad[i]):
            continue
        if float(rel_mad[i]) <= 1.0:
            continue
        center = max(abs(float(r_ref[i])), 1e-8)
        repaired[i] = float(mad[i]) / center
    return repaired


def _mask_series_after_step(
    steps: np.ndarray,
    values: np.ndarray,
    end_step: float | None,
) -> np.ndarray:
    """将 end_step 及之后的点置为 nan（仅上升期可见）。"""
    out = np.asarray(values, dtype=float).copy()
    if end_step is None or out.size != steps.size:
        return out
    out[np.asarray(steps, dtype=float) >= float(end_step)] = np.nan
    return out


def _plot_rising_rate_on_axis(
    ax,
    steps: np.ndarray,
    sim: Dict[str, np.ndarray],
    cfg: GscControlConfig,
    *,
    curr_start: float | None,
) -> bool:
    """在左轴绘制上升期奖励变化率；返回是否绘出数据。"""
    rel_mad = _repair_rel_mad_for_plot(sim)
    rel_mad = _mask_series_after_step(steps, rel_mad, curr_start)
    if rel_mad.size != steps.size or not np.any(np.isfinite(rel_mad)):
        return False
    ok = np.isfinite(rel_mad)
    y_label = "|ΔR|/|R| window mean"
    ax.plot(
        steps[ok],
        rel_mad[ok],
        "-",
        color="#8e24aa",
        lw=1.2,
        alpha=0.85,
        label=y_label,
    )
    persist = int(getattr(cfg, "two_phase_reward_persistent_steps", 3))
    streak = np.asarray(sim.get("phase3_plateau_streak", []), dtype=float)
    if streak.size == steps.size:
        enter = np.where(
            (streak >= float(persist))
            & np.isfinite(streak)
            & np.isfinite(rel_mad)
        )[0]
        if enter.size:
            ax.scatter(
                steps[enter],
                rel_mad[enter],
                s=36,
                c="#8e24aa",
                marker="o",
                alpha=0.9,
                zorder=5,
                label="Plateau confirmed",
            )
    rate_fin = rel_mad[ok]
    if rate_fin.size:
        lo, hi = float(np.min(rate_fin)), float(np.max(rate_fin))
        pad = 0.12 * max(hi - lo, 1e-6)
        ax.set_ylim(max(0.0, lo - pad), hi + pad)
    ax.set_ylabel(y_label, color="#8e24aa", fontsize=9)
    ax.tick_params(axis="y", labelcolor="#8e24aa", labelsize=8)
    return True


def plot_gsc_control_sim(
    sim: Dict[str, np.ndarray],
    title: str,
    out_png: Path,
    cfg: GscControlConfig,
    *,
    control_mode: str = "sim",
) -> None:
    """多栏图：变化率+S(t)、奖励、G、诊断；不再绘制固定的 E/B 子图。"""
    _configure_gsc_control_fonts()
    steps = sim["steps"]
    with_reward = _sim_has_reward_panel(sim)
    with_cusum_t = _sim_has_cusum_T_panel(sim)
    show_t_panel = with_cusum_t

    # 子图：stability + [CUSUM T] + [reward] + G + ctrl state（E/B 已取消）
    ratios: list[float] = [1.55]
    if show_t_panel:
        ratios.append(0.85)
    if with_reward:
        ratios.append(1.05)
    ratios.extend([1.25, 0.9])  # G 子图加高，避免阶跃被压扁
    nrows = len(ratios)
    fig_h = 7.5 + 0.85 * int(show_t_panel) + 1.4 * int(with_reward)

    fig, axes = plt.subplots(
        nrows,
        1,
        sharex=True,
        figsize=(11, fig_h),
        gridspec_kw={"height_ratios": ratios},
    )
    axes = list(np.atleast_1d(axes))
    idx = 0
    ax_rate = axes[idx]
    idx += 1
    ax_t = None
    if show_t_panel:
        ax_t = axes[idx]
        idx += 1
    ax_r = None
    if with_reward:
        ax_r = axes[idx]
        idx += 1
    ax_g, ax_diag = axes[idx], axes[idx + 1]

    # 左轴：上升期奖励变化率；右轴：精调期 S(t)
    curr_start = attach_curriculum_full_start(sim)
    _plot_rising_rate_on_axis(
        ax_rate, steps, sim, cfg, curr_start=curr_start
    )

    ax_stab = ax_rate.twinx()
    s_plot = _mask_series_before_step(
        steps, np.asarray(sim["S"], dtype=float), curr_start
    )
    s_ok = np.isfinite(s_plot)
    if np.any(s_ok):
        ax_stab.plot(
            steps[s_ok],
            s_plot[s_ok],
            "-",
            color="#2ca02c",
            lw=1.8,
            label="S(t) (refinement)",
        )
    sg_arr = sim.get("S_goal")
    if sg_arr is not None:
        sg = np.asarray(sg_arr, dtype=float)
        sg_ok = np.isfinite(sg)
        if np.any(sg_ok):
            if curr_start is not None:
                post = sg_ok & (np.asarray(steps, dtype=float) >= float(curr_start))
                gval = float(sg[post][0]) if np.any(post) else float(sg[sg_ok][0])
            else:
                gval = float(sg[sg_ok][0])
            ax_stab.axhline(
                gval,
                color="#17becf",
                ls="-",
                lw=1.8,
                alpha=0.95,
                label="S goal",
            )
    s_fin = s_plot[np.isfinite(s_plot)]
    if s_fin.size:
        lo, hi = float(np.min(s_fin)), float(np.max(s_fin))
        pad = 0.10 * max(hi - lo, 1e-3)
        ax_stab.set_ylim(max(0.0, lo - 0.5 * pad), hi + pad)
    ax_stab.set_ylabel("stability", color="#2ca02c", fontsize=9)
    ax_stab.tick_params(axis="y", labelcolor="#2ca02c", labelsize=8)

    if show_t_panel and ax_t is not None:
        ax_t.set_visible(False)

    vline_axes = [ax_rate, ax_g, ax_diag]
    if ax_t is not None:
        vline_axes.insert(1, ax_t)
    if ax_r is not None:
        vline_axes.insert(-2, ax_r)
    # 收紧/课程标记的 y 坐标属于 S，画在右轴
    _plot_cusum_control_markers(ax_stab, steps, sim, cfg, vline_axes)

    events = _phase_boundary_events_for_plot(steps, sim)
    if (
        "curriculum_full_start" in events
        or "refinement_start" in events
        or "phase3_start" in events
    ):
        _shade_two_phase_regions(ax_rate, steps, events)

    _legend_if_labeled(ax_rate, ax_stab, loc="upper right", fontsize=6.5, ncol=2)
    ax_rate.grid(True, alpha=0.3)
    # Formal title only — omit hyperparameter dump from the figure.
    if str(control_mode).lower() == "online":
        ax_rate.set_title("GSC online trajectory")
    else:
        ax_rate.set_title(str(title) if title else "GSC control trajectory")

    if ax_r is not None:
        _plot_reward_panel(ax_r, steps, sim, cfg)

    def _stair(ax, y, label, color):
        ax.step(steps, y, where="post", color=color, lw=2, label=label)
        ax.scatter(steps, y, s=12, color=color, alpha=0.5, zorder=4)
        chg = np.where(np.diff(y, prepend=y[0]) != 0)[0]
        for chg_i in chg:
            if sim["action"][chg_i]:
                ax.axvline(steps[chg_i], color="#888", ls="--", lw=0.8, alpha=0.5)

    g_arr = np.asarray(sim["group_size"], dtype=float)
    _stair(ax_g, g_arr, "group_size (G)", "#9467bd")
    ax_g.set_ylabel("G")
    g_fin = g_arr[np.isfinite(g_arr)]
    if g_fin.size:
        glo, ghi = float(np.min(g_fin)), float(np.max(g_fin))
        span = max(ghi - glo, 1.0)
        # 按数据分布留足边距，使阶跃幅度更易读
        pad = max(2.0, 0.5 * span)
        y0, y1 = glo - pad, ghi + pad
        ax_g.set_ylim(y0, y1)
        ax_g.yaxis.set_major_locator(plt.MaxNLocator(integer=True, nbins=6))
    ax_g.legend(loc="best", fontsize=8)
    ax_g.grid(True, alpha=0.3)

    ax_diag.plot(
        steps, sim["violation_count"], "-", label="violation_count", color="#d62728"
    )
    ax_diag.plot(steps, sim["cooldown"], "-", label="cooldown_left", color="#888")
    ax_diag.set_ylabel("ctrl state")
    ax_diag.set_xlabel("step")
    ax_diag.legend(loc="best", fontsize=8, ncol=2)
    ax_diag.grid(True, alpha=0.3)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_gsc_control_sim_csv(path: Path, sim: Dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(sim["steps"].size)
    r_total = _sim_r_total(sim)
    r_time = _sim_r_time(sim)
    has_r_total = r_total is not None and int(r_total.size) == n
    has_r_time = r_time is not None and int(r_time.size) == n
    r_knn_stored = _sim_r_knn_trend(sim)
    r_knn = np.asarray(
        sim.get("R_total_knn_fit_interp", sim.get("avg_reward_knn_fit_interp", [])),
        dtype=float,
    )
    knn_col = "R_total_knn_fit_interp"
    if r_knn_stored is not None and int(r_knn_stored.size) == n:
        r_knn = r_knn_stored
        knn_col = "R_knn_trend"
    has_r_knn = r_knn.size == n and np.any(np.isfinite(r_knn))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = [
            "step",
            "S_t",
            "S_goal",
            "group_size",
            "ppo_epochs",
            "num_minibatches",
            "ppo_minibatch_size_derived",
            "violation_count",
            "cooldown",
            "zone",
            "action",
        ]
        if has_r_total:
            header.append("R_total")
        if has_r_time:
            header.append("R_time")
        if has_r_knn:
            header.append(knn_col)
        cusum_cols = []
        for col in (
            "control_phase",
            "exceed_streak",
            "phase3_start_step",
            "phase3_mean_abs_delta",
            "phase3_rel_mean_abs_delta",
            "phase3_abs_slope",
            "phase3_rate_flat",
            "phase3_plateau_streak",
        ):
            if col in sim and int(np.asarray(sim[col]).size) == n:
                cusum_cols.append(col)
                header.append(col)
        w.writerow(header)
        for i in range(n):
            row = [
                sim["steps"][i],
                sim["S"][i],
                float(np.asarray(sim.get("S_goal", np.full(n, np.nan)))[i]),
                int(sim["group_size"][i]),
                int(sim["ppo_epochs"][i]),
                int(sim["num_minibatches"][i]),
                int(sim["ppo_minibatch_size"][i]),
                sim["violation_count"][i],
                sim["cooldown"][i],
                sim["zone"][i],
                sim["action"][i],
            ]
            if has_r_total:
                row.append(r_total[i])
            if has_r_time:
                row.append(r_time[i])
            if has_r_knn:
                row.append(r_knn[i])
            for col in cusum_cols:
                val = sim[col][i]
                if isinstance(val, (float, np.floating)):
                    row.append(val)
                else:
                    row.append(val)
            w.writerow(row)


def load_gsc_control_sim_csv(path: Path | str) -> Dict[str, np.ndarray]:
    """从 GscControl_online*.csv 还原绘图用 sim 字典。"""
    path = Path(path)
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {"steps": np.asarray([], dtype=float), "S": np.asarray([], dtype=float)}

    def _col(name: str, *, as_object: bool = False):
        if name not in rows[0]:
            return None
        if as_object:
            return np.asarray([r.get(name, "") for r in rows], dtype=object)
        out = []
        for r in rows:
            v = r.get(name, "")
            if v is None or v == "":
                out.append(float("nan"))
            else:
                try:
                    out.append(float(v))
                except ValueError:
                    out.append(float("nan"))
        return np.asarray(out, dtype=float)

    sim: Dict[str, np.ndarray] = {
        "steps": _col("step"),
        "S": _col("S_t"),
        "S_goal": _col("S_goal"),
        "group_size": _col("group_size"),
        "ppo_epochs": _col("ppo_epochs"),
        "num_minibatches": _col("num_minibatches"),
        "ppo_minibatch_size": _col("ppo_minibatch_size_derived"),
        "violation_count": _col("violation_count"),
        "cooldown": _col("cooldown"),
        "zone": _col("zone", as_object=True),
        "action": _col("action", as_object=True),
    }
    for src, dst in (("R_total", "R_total"), ("R_time", "R_time"), ("R_knn_trend", "R_knn_trend")):
        arr = _col(src)
        if arr is not None:
            sim[dst] = arr
    for col in (
        "control_phase",
        "exceed_streak",
        "phase3_start_step",
        "phase3_mean_abs_delta",
        "phase3_rel_mean_abs_delta",
        "phase3_abs_slope",
        "phase3_rate_flat",
        "phase3_plateau_streak",
    ):
        if col not in rows[0]:
            continue
        if col == "control_phase":
            sim[col] = _col(col, as_object=True)
        else:
            sim[col] = _col(col)
    # 修复旧 CSV 中爆炸的 rel_mad，便于重绘与写回
    repaired = _repair_rel_mad_for_plot(sim)
    if repaired.size and "phase3_rel_mean_abs_delta" in sim:
        sim["phase3_rel_mean_abs_delta"] = repaired
    return sim


def export_gsc_control_artifacts(
    sim: Dict[str, np.ndarray],
    outdir: Path,
    tag: str,
    cfg: GscControlConfig,
    *,
    control_mode: str = "sim",
) -> Optional[Tuple[Path, Path]]:
    """写入 CSV 与 PNG；无数据时返回 None。"""
    if int(sim["steps"].size) < 1:
        return None
    sim_out: Dict[str, np.ndarray] = dict(sim)
    steps = np.asarray(sim_out["steps"], dtype=float)
    if cfg.plot_knn_overlay and _sim_r_knn_trend(sim_out) is None and _sim_r_total(sim_out) is not None:
        fit_x, fit_y = _compute_reward_knn_overlay(steps, sim_out, cfg)
        y_interp = np.full(steps.size, np.nan, dtype=float)
        if fit_x.size >= 2 and fit_y.size == fit_x.size:
            order = np.argsort(fit_x)
            y_interp = np.interp(steps, fit_x[order], fit_y[order])
        sim_out["R_total_knn_fit_interp"] = y_interp
    # 导出前修复爆炸的 rel_mad（兼容旧在线日志）
    if "phase3_rel_mean_abs_delta" in sim_out:
        sim_out["phase3_rel_mean_abs_delta"] = _repair_rel_mad_for_plot(sim_out)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    attach_curriculum_full_start(sim_out, hint_path=outdir)
    out_csv = outdir / f"{tag}.csv"
    out_png = outdir / f"{tag}.png"
    write_gsc_control_sim_csv(out_csv, sim_out)
    plot_gsc_control_sim(
        sim_out, tag, out_png, cfg, control_mode=control_mode
    )
    return out_csv, out_png


def replot_gsc_control_from_csv(
    csv_path: Path | str,
    *,
    cfg: Optional[GscControlConfig] = None,
    out_png: Optional[Path | str] = None,
    rewrite_csv: bool = True,
    control_mode: str = "online",
    metrics_csv: Path | str | None = None,
) -> Path:
    """从已有 CSV 重绘控制图（KNN 对齐课程 full 起点）。"""
    csv_path = Path(csv_path)
    sim = load_gsc_control_sim_csv(csv_path)
    attach_curriculum_full_start(
        sim, metrics_csv=metrics_csv, hint_path=csv_path
    )
    cfg = cfg or GscControlConfig()
    tag = csv_path.stem
    png_path = Path(out_png) if out_png else csv_path.with_suffix(".png")
    if rewrite_csv:
        write_gsc_control_sim_csv(csv_path, sim)
    plot_gsc_control_sim(sim, tag, png_path, cfg, control_mode=control_mode)
    return png_path
