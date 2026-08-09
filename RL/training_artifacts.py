"""
训练产物导出：与曲线图/控制图配套的数值数据，便于二次加工。
"""

from __future__ import annotations

import csv
import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


def json_sanitize(value: Any) -> Any:
    """将 training_history 单步 metrics 转为可 JSON 序列化的结构。"""
    if value is None:
        return None
    if isinstance(value, (str, bool)):
        return value
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if np.isfinite(v) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, dict):
        return {str(k): json_sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_sanitize(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_sanitize(value.tolist())
    try:
        if np.isscalar(value):
            return json_sanitize(float(value))
    except (TypeError, ValueError):
        pass
    return str(value)


def save_training_history_json(
    log_dir: str,
    training_history: Sequence[Dict[str, Any]],
    *,
    config: Any = None,
    algorithm: str = "rl",
) -> Optional[str]:
    """将逐步 metrics 写入 training_curves/training_history.json。"""
    if not training_history:
        return None
    if config is not None and not bool(
        getattr(config, "TRAINING_EXPORT_FULL_HISTORY_JSON", True)
    ):
        return None

    subdir = str(getattr(config, "TRAINING_CURVES_SUBDIR", "training_curves") if config else "training_curves")
    out_dir = os.path.join(log_dir, subdir)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "training_history.json")

    payload = {
        "algorithm": str(algorithm),
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "num_steps": len(training_history),
        "steps": [
            {"step": i, **json_sanitize(dict(item) if isinstance(item, dict) else {})}
            for i, item in enumerate(training_history)
        ],
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return os.path.abspath(out_path)


def save_cusum_dashboard_data(
    out_dir: str,
    timeline: Sequence[Dict[str, Any]],
    *,
    archive_before: Optional[Dict[str, Any]] = None,
    archive_after: Optional[Dict[str, Any]] = None,
    algorithm: str = "rl",
    group_size: Optional[int] = None,
) -> List[str]:
    """为 cusum_phase_debug_dashboard.png 写入 CSV + JSON 摘要。"""
    if not timeline:
        return []

    os.makedirs(out_dir, exist_ok=True)
    saved: List[str] = []

    csv_path = os.path.join(out_dir, "cusum_phase_debug_timeline.csv")
    fieldnames: List[str] = []
    for row in timeline:
        if isinstance(row, dict):
            for k in row:
                if k not in fieldnames:
                    fieldnames.append(k)
    if not fieldnames:
        return saved
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in timeline:
            if isinstance(row, dict):
                writer.writerow({k: row.get(k) for k in fieldnames})
    saved.append(os.path.abspath(csv_path))

    from RL.sequence_space_viz import summarize_phase_counts, _rollout_visual_phase_counts

    phases = [str(t.get("control_phase", "detecting")) for t in timeline if isinstance(t, dict)]
    summary: Dict[str, Any] = {
        "algorithm": algorithm,
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "num_train_steps": len(timeline),
        "group_size": group_size,
        "timeline_phase_counts": summarize_phase_counts(phases),
    }
    if archive_before is not None:
        summary["rollout_phase_counts_before"] = _rollout_visual_phase_counts(archive_before)
    if archive_after is not None:
        summary["rollout_phase_counts_after"] = _rollout_visual_phase_counts(archive_after)

    json_path = os.path.join(out_dir, "cusum_phase_debug_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_sanitize(summary), f, ensure_ascii=False, indent=2)
    saved.append(os.path.abspath(json_path))
    return saved


def save_sequence_length_histogram_csv(
    out_dir: str,
    lengths: Sequence[int],
    *,
    violations: Optional[Sequence[float]] = None,
) -> Optional[str]:
    """写入序列长度分箱频数 CSV（无 PNG）。"""
    if not lengths:
        return None
    lens = [int(x) for x in lengths]
    uniq = len(set(lens))
    n_bins = min(30, max(5, uniq))
    counts, bin_edges = np.histogram(lens, bins=n_bins)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "discrete_sequence_length_hist.csv")
    viol_rate = None
    if violations is not None and len(violations) == len(lens):
        viol_rate = float(np.mean(np.asarray(violations, dtype=float) > 0))
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["bin_left", "bin_right", "count"])
        for i, c in enumerate(counts):
            writer.writerow([float(bin_edges[i]), float(bin_edges[i + 1]), int(c)])
        writer.writerow([])
        writer.writerow(["meta_key", "meta_value"])
        writer.writerow(["num_sequences", len(lens)])
        writer.writerow(["unique_lengths", uniq])
        if viol_rate is not None:
            writer.writerow(["violation_rate", viol_rate])
    return os.path.abspath(out_path)


def write_training_artifacts_manifest(
    log_dir: str,
    *,
    algorithm: str,
    artifact_paths: Optional[Sequence[str]] = None,
) -> str:
    """汇总本次训练落盘的数据文件路径（便于二次加工索引）。"""
    out_path = os.path.join(log_dir, "training_artifacts_manifest.json")
    log_abs = os.path.abspath(log_dir)
    found: set[str] = set()

    if artifact_paths:
        for p in artifact_paths:
            if p:
                found.add(os.path.abspath(p))

    data_exts = {".csv", ".json", ".npz", ".npy"}
    skip_names = {"training_artifacts_manifest.json"}
    for root, _dirs, files in os.walk(log_abs):
        for name in files:
            if name in skip_names:
                continue
            ext = os.path.splitext(name)[1].lower()
            if ext in data_exts:
                found.add(os.path.join(root, name))

    rel_paths = []
    for ap in sorted(found):
        if ap.startswith(log_abs):
            rel_paths.append(os.path.relpath(ap, log_abs).replace("\\", "/"))
        else:
            rel_paths.append(ap)

    payload = {
        "algorithm": algorithm,
        "log_dir": log_abs,
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_artifacts": rel_paths,
        "note": "sequence_space 仅发布 sequence_space_by_reward.png；其余 PNG 可由同目录 CSV/NPZ/JSON 重绘；全量逐步 metrics 见 training_curves/training_history.json",
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return os.path.abspath(out_path)
