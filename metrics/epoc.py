"""
EPOC  (excess post-exercise oxygen consumption, ml O2/kg) - Firstbeat-style, transparent approximation
======================================================================================================
    intensity i(t) = VO2(t) / VO2max            VO2 from vo2_estimation (10-s smoothed)
    dEPOC/dt = K x max(i - 0.30, 0)^3  -  EPOC / tau            (ml/kg per minute)
        K = 42;  tau = 30 min while i > 0.30 (effort), 10 min when easy (EPOC is repaid)
    => 60 min @60 % VO2max ~ 29, 30 min @80 % ~ 100, 10 min @100 % ~ 120 ml/kg
EPOC peak = max over the session (drives aerobic Training Effect).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ._common import smooth_vo2

EPOC_SETTINGS = dict(K=42.0, i0=0.30, p=3.0, tau_effort_min=30.0, tau_easy_min=10.0)


def epoc_series(vo2kg, vo2max) -> np.ndarray:
    """Per-second EPOC (ml/kg) from a per-second VO2 series."""
    i = np.nan_to_num(np.asarray(vo2kg, float) / vo2max)
    s = EPOC_SETTINGS
    out, e = np.empty(len(i)), 0.0
    k, i0, p = s["K"] / 60, s["i0"], s["p"]
    for t, x in enumerate(i):
        tau = (s["tau_effort_min"] if x > i0 else s["tau_easy_min"]) * 60
        e += k * max(x - i0, 0.0) ** p - e / tau
        out[t] = e
    return out


def compute_epoc(vo2_series: pd.DataFrame, vo2max: float) -> dict:
    ep = epoc_series(smooth_vo2(vo2_series.vo2kg), vo2max)
    return dict(EPOC=float(ep.max()) if len(ep) else 0.0, EPOC_end=float(ep[-1]) if len(ep) else 0.0)
