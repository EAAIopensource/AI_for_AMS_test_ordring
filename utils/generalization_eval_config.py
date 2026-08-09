"""
扫描 configs/ 下测试芯片 YAML（方法开源精简版：仅保留数据集发现）。
"""

from __future__ import annotations

import glob
import os
from typing import Any, Dict, List, Optional, Set


def discover_generalization_eval_datasets(
    config_dir: str,
    *,
    exclude_filenames: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """扫描 config_dir 下含 test_items 的 *.yaml。"""
    import yaml

    root = os.path.normpath(str(config_dir).strip() or "./configs")
    exclude = {
        str(x).strip().lower()
        for x in (exclude_filenames or {"instruments_config.yaml"})
    }
    pattern = os.path.join(root, "*.yaml")
    paths = sorted(glob.glob(pattern), key=lambda p: os.path.basename(p).lower())

    out: List[Dict[str, Any]] = []
    seen_names: Set[str] = set()
    for path in paths:
        fname = os.path.basename(path)
        stem = os.path.splitext(fname)[0]
        if fname.lower() in exclude or stem.lower() in exclude:
            continue
        if not os.path.isfile(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
        except Exception:
            continue
        if not isinstance(cfg, dict) or "test_items" not in cfg:
            continue
        name = os.path.splitext(fname)[0]
        if name in seen_names:
            continue
        seen_names.add(name)
        out.append(
            {
                "name": name,
                "test_config_path": os.path.normpath(os.path.join(root, fname)),
            }
        )
    return out
