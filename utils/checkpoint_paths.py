"""
策略权重目录：按网络结构（POLICY_ENCODER_TYPE + DECODER_TYPE）在 SAVE_DIR 下分子文件夹，
加载时优先子目录再回退到 SAVE_DIR 根目录（兼容旧版扁平保存）。

正式对照实验整理后的布局（加载时一并搜索）::

    saved_models/exp1/{algo}/
    saved_models/exp2/{hard|soft|none|rw-fixed|rw-lag}/[curron|curroff]/
    saved_models/exp4/{gnn_pointer|mlp_transformer}/V*/
"""
from __future__ import annotations

import glob
import os
from typing import Any, List, Optional

# 实验对照目录名（相对 SAVE_DIR）
EXPERIMENT_CHECKPOINT_TOP_DIRS = ("exp1", "exp2", "exp4")
# 旧版按结构分子目录（迁移前残留）
LEGACY_ARCH_CHECKPOINT_DIRS = ("gnn_pointer", "mlp_transformer")


def get_policy_arch_tag(config: Any) -> str:
    enc = str(getattr(config, "POLICY_ENCODER_TYPE", "gnn")).lower().strip()
    dec = str(getattr(config, "DECODER_TYPE", "pointer")).lower().strip()

    def _safe_token(s: str) -> str:
        out = []
        for c in s:
            if c.isalnum():
                out.append(c)
            elif c in ("_", "-"):
                out.append("_")
        return "".join(out) or "x"

    tag = f"{_safe_token(enc)}_{_safe_token(dec)}"
    return tag


def get_policy_constraint_encoding_tag(config: Any) -> str:
    """
    策略约束编码（日志 / checkpoint 命名）：cstr-none | cstr-soft | cstr-hard。
    优先读 TRAIN_CONSTRAINT_MODE；旧 checkpoint 合并后由 migrate_legacy 迁移。
    """
    from utils.train_constraint_mode import get_train_constraint_checkpoint_tag

    return get_train_constraint_checkpoint_tag(config)


def get_policy_constraint_encoding_label(config: Any) -> str:
    """人类可读标签（终端日志）。"""
    from utils.train_constraint_mode import describe_train_constraint_mode

    return describe_train_constraint_mode(config)


def format_policy_latest_checkpoint_name(
    algorithm: str, config: Any, data_source_id: str
) -> str:
    """如 light_gspo_latest_cstr-soft_HCE8055.pth"""
    alg = str(algorithm).lower().strip()
    cstr = get_policy_constraint_encoding_tag(config)
    from utils.constraint_reward_mode import get_constraint_reward_checkpoint_tag

    rw = get_constraint_reward_checkpoint_tag(config)
    mid = f"_{rw}" if rw else ""
    src = str(data_source_id).strip()
    return f"{alg}_latest_{cstr}{mid}_{src}.pth"


def format_policy_checkpoint_name(
    algorithm: str,
    config: Any,
    data_source_id: str,
    *,
    timestamp: Optional[str] = None,
    ep: Optional[int] = None,
    seed: Optional[int] = None,
    session_id: Optional[str] = None,
) -> str:
    """
    时间戳或 ep 版本 checkpoint 文件名。

    多种子扩展（可选）:
      {algo}_{cstr}_{src}_ms-{session}_seed-{seed}_{timestamp}.pth
      {algo}_{cstr}_{src}_ms-{session}_seed-{seed}_ep{N}.pth
    """
    alg = str(algorithm).lower().strip()
    cstr = get_policy_constraint_encoding_tag(config)
    from utils.constraint_reward_mode import get_constraint_reward_checkpoint_tag

    rw = get_constraint_reward_checkpoint_tag(config)
    rw_mid = f"_{rw}" if rw else ""
    src = str(data_source_id).strip()
    mid = ""
    if session_id:
        mid += f"_ms-{session_id}"
    if seed is not None:
        mid += f"_seed-{int(seed)}"
    curr_tag = getattr(config, "RL_TRAINING_CURRICULUM_CHECKPOINT_TAG", None)
    if curr_tag:
        mid += f"_{str(curr_tag)}"
    if ep is not None:
        return f"{alg}_{cstr}{rw_mid}_{src}{mid}_ep{int(ep)}.pth"
    if timestamp:
        return f"{alg}_{cstr}{rw_mid}_{src}{mid}_{timestamp}.pth"
    if mid:
        return f"{alg}_{cstr}{rw_mid}_{src}{mid}.pth"
    return f"{alg}_{cstr}{rw_mid}_{src}.pth"


def get_policy_save_root(config: Any) -> str:
    return os.path.normpath(os.path.abspath(getattr(config, "SAVE_DIR", "./saved_models")))


def get_models_library_root(config: Any) -> str:
    """
    对照实验权重库根目录（含 exp1/exp2/exp4）。

    优先 ``MODELS_LIBRARY_ROOT``；否则从 ``SAVE_DIR`` 向上找到名为 ``saved_models`` 的目录；
    若实验已把 SAVE_DIR 指到 ``.../saved_models/exp2/hard/curron``，仍能回到库根。
    """
    explicit = getattr(config, "MODELS_LIBRARY_ROOT", None)
    if explicit and str(explicit).strip():
        return os.path.normpath(os.path.abspath(str(explicit).strip()))
    cur = get_policy_save_root(config)
    while True:
        if os.path.basename(cur).lower() == "saved_models":
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return get_policy_save_root(config)


def get_policy_checkpoint_dir(config: Any) -> str:
    root = get_policy_save_root(config)
    if not bool(getattr(config, "POLICY_CHECKPOINT_USE_ARCH_SUBDIR", True)):
        return root
    return os.path.join(root, get_policy_arch_tag(config))


def ensure_policy_checkpoint_dir(config: Any) -> str:
    d = get_policy_checkpoint_dir(config)
    os.makedirs(d, exist_ok=True)
    return d


def iter_policy_search_roots(config: Any) -> List[str]:
    """
    加载用搜索根目录（有序、去重）：
    当前 SAVE_DIR 结构子目录 → SAVE_DIR 根 → 库根下 exp1/exp2/exp4 → 旧 arch 子目录。
    """
    seen = set()
    ordered: List[str] = []

    def _add(path: str) -> None:
        nd = os.path.normpath(os.path.abspath(path))
        if nd not in seen:
            seen.add(nd)
            ordered.append(nd)

    _add(get_policy_checkpoint_dir(config))
    _add(get_policy_save_root(config))
    lib = get_models_library_root(config)
    _add(lib)
    for name in EXPERIMENT_CHECKPOINT_TOP_DIRS + LEGACY_ARCH_CHECKPOINT_DIRS:
        p = os.path.join(lib, name)
        if os.path.isdir(p):
            _add(p)
    return ordered


def iter_policy_load_paths(config: Any, filename: str) -> List[str]:
    """结构子目录优先，其次 SAVE_DIR 根目录；去重（不含递归实验子树）。"""
    seen = set()
    ordered: List[str] = []
    for base in (get_policy_checkpoint_dir(config), get_policy_save_root(config)):
        p = os.path.normpath(os.path.join(base, filename))
        if p not in seen:
            seen.add(p)
            ordered.append(p)
    return ordered


def resolve_existing_policy_file(config: Any, filename: str) -> Optional[str]:
    for p in iter_policy_load_paths(config, filename):
        if os.path.isfile(p):
            return p
    # 对照实验 / 旧 arch 目录：递归匹配同名文件（取最近修改）
    hits: List[str] = []
    for base in iter_policy_search_roots(config):
        hits.extend(glob.glob(os.path.join(base, "**", filename), recursive=True))
        # 顶层直接命中（如 exp2 根下的 latest_*）
        flat = os.path.join(base, filename)
        if os.path.isfile(flat):
            hits.append(flat)
    if not hits:
        return None
    uniq = {os.path.normpath(h): h for h in hits if os.path.isfile(h)}
    ranked = sorted(uniq.values(), key=os.path.getmtime, reverse=True)
    return ranked[0] if ranked else None


def glob_policy_patterns(config: Any, pattern: str) -> List[str]:
    """在结构子目录、根目录与实验对照树下 glob，合并后按修改时间降序。"""
    hits: List[str] = []
    for d in iter_policy_search_roots(config):
        hits.extend(glob.glob(os.path.join(d, pattern)))
        # 实验子树递归（pattern 不含 ** 时补一层）
        if "**" not in pattern:
            hits.extend(glob.glob(os.path.join(d, "**", pattern), recursive=True))
        else:
            hits.extend(glob.glob(os.path.join(d, pattern), recursive=True))
    uniq: dict = {}
    for h in hits:
        if os.path.isfile(h):
            uniq[os.path.normpath(h)] = h
    lst = list(uniq.values())
    lst.sort(key=os.path.getmtime, reverse=True)
    return lst


def resolve_exp1_algorithm_dir(config: Any, algorithm: str) -> str:
    """实验一权重目录：saved_models/exp1/{algorithm}/"""
    lib = get_models_library_root(config)
    return os.path.normpath(
        os.path.join(lib, "exp1", str(algorithm).lower().strip())
    )


def resolve_exp2_condition_save_dir(
    condition_id: str,
    *,
    curriculum_checkpoint_tag: Optional[str] = None,
    save_root: Optional[str] = None,
) -> str:
    """
    实验二权重目录，与磁盘整理布局一致::

        hard|soft|rw-fixed|rw-lag → {cond}/{curron|curroff}
        none → 扁平 ``exp2/none/``（文件名仍可带 curroff）
    """
    lib = os.path.normpath(
        os.path.abspath(save_root)
        if save_root
        else os.path.abspath("./saved_models")
    )
    cond = str(condition_id).lower().strip()
    tag = (curriculum_checkpoint_tag or "").strip()
    cond_dir = {
        "none": "none",
        "hard": "hard",
        "composite_time": "soft",
        "fixed_weight": "rw-fixed",
        "lagrangian": "rw-lag",
    }.get(cond, cond)
    base = os.path.join(lib, "exp2", cond_dir)
    # none 保持扁平；其余条件按课程标签分子目录
    if tag and cond_dir != "none":
        base = os.path.join(base, tag)
    return os.path.normpath(base)


def resolve_seeded_ep_checkpoint(
    search_dirs: List[str],
    algorithm: str,
    constraint_mode: str,
    train_source: str,
    *,
    prefer_seed: int = 123,
) -> Optional[str]:
    """
    在给定目录中查找多种子 ep 权重（无 latest 时的评估回退）。

    优先 ``seed-{prefer_seed}`` 的 ``ep*.pth``，否则取同模式最近修改的 ep 文件。
    """
    algo = str(algorithm).lower().strip()
    mode = str(constraint_mode).strip()
    src = str(train_source).strip()
    if not algo or not mode or not src:
        return None

    prefer_patterns = [
        f"{algo}_{mode}_{src}_*_seed-{int(prefer_seed)}_*_ep*.pth",
        f"{algo}_{mode}_{src}_*_seed-{int(prefer_seed)}_ep*.pth",
    ]
    any_patterns = [
        f"{algo}_{mode}_{src}_*_ep*.pth",
    ]

    def _collect(patterns: List[str]) -> List[str]:
        hits: List[str] = []
        for d in search_dirs:
            if not d or not os.path.isdir(d):
                continue
            for pat in patterns:
                hits.extend(glob.glob(os.path.join(d, pat)))
                hits.extend(glob.glob(os.path.join(d, "**", pat), recursive=True))
        uniq = {os.path.normpath(h): h for h in hits if os.path.isfile(h)}
        return sorted(uniq.values(), key=os.path.getmtime, reverse=True)

    preferred = _collect(prefer_patterns)
    if preferred:
        return preferred[0]
    fallback = _collect(any_patterns)
    return fallback[0] if fallback else None


def resolve_exp4_variant_save_dir(
    config: Any,
    variant_id: str,
    *,
    save_root: Optional[str] = None,
) -> str:
    """实验四权重目录：saved_models/exp4/{arch_tag}/{V*}/"""
    lib = (
        os.path.normpath(os.path.abspath(save_root))
        if save_root
        else get_models_library_root(config)
    )
    arch = get_policy_arch_tag(config)
    return os.path.normpath(
        os.path.join(lib, "exp4", arch, str(variant_id).upper().strip())
    )


def resolve_rl_warmstart_checkpoint_for_source(config: Any, data_source_id: str) -> Optional[str]:
    """按数据源在策略保存目录中查找可用于热启动的 RL checkpoint（不含已弃用的监督预训练权重）。"""
    cstr = get_policy_constraint_encoding_tag(config)
    candidates: List[str] = []
    for prefix in ("light_gspo",):
        candidates.append(f"{prefix}_latest_{cstr}_{data_source_id}.pth")
        candidates.append(f"{prefix}_latest_{data_source_id}.pth")
    seen = set()
    for name in candidates:
        if name in seen:
            continue
        seen.add(name)
        p = resolve_existing_policy_file(config, name)
        if p:
            return p
    return None
