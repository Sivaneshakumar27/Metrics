"""Shared helpers for metrics: smoothing of the VO2 series and Training-Effect scoring (0-5)."""
from __future__ import annotations

import numpy as np
import pandas as pd

TE_LABELS = [(1, "no effect"), (2, "minor"), (3, "maintaining"), (4, "improving"), (5, "highly improving")]


def smooth_vo2(vo2kg, window_s=10):
    """Fill gaps and take a centred rolling mean (removes per-second noise)."""
    v = pd.Series(np.asarray(vo2kg, float)).interpolate().bfill().ffill()
    return v.rolling(window_s, min_periods=1, center=True).mean().to_numpy()


def smooth_rer(rer, window_s=30):
    r = pd.Series(np.asarray(rer, float)).interpolate().bfill().ffill()
    return r.rolling(window_s, min_periods=1, center=True).mean().to_numpy()


def te_score(value, anchors, vo2max):
    """Piecewise-linear in log(value) between anchors (defined at VO2max 50, scaled x VO2max/50). 0..5."""
    if not np.isfinite(value) or value <= 0:
        return 0.0
    scale = vo2max / 50.0
    xs = np.log([a * scale for a, _ in anchors])
    ys = [b for _, b in anchors]
    if np.log(value) <= xs[0]:
        return float(max(0.0, ys[0] * value / (anchors[0][0] * scale)))
    return float(np.clip(np.interp(np.log(value), xs, ys, right=5.0), 0, 5))


def te_label(te):
    """Firstbeat wording: <1 none, 1-1.9 minor, 2-2.9 maintaining, 3-3.9 improving, 4-4.9 highly improving, 5 overreaching."""
    return next((lab for lim, lab in TE_LABELS if te < lim), "overreaching")
