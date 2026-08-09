"""
Matplotlib defaults for server-friendly plots (English labels, DejaVu Sans).
"""

from __future__ import annotations


def configure_matplotlib_plots(*, backend: str = "Agg") -> None:
    """Use DejaVu Sans; safe on Linux servers without CJK fonts."""
    import matplotlib

    if backend:
        try:
            matplotlib.use(backend, force=False)
        except Exception:
            matplotlib.use(backend)

    matplotlib.rcParams["font.family"] = "DejaVu Sans"
    matplotlib.rcParams["axes.unicode_minus"] = False
