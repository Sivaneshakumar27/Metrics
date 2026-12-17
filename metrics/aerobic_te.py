"""
AEROBIC TRAINING EFFECT (0-5)
=============================
EPOC peak (metrics/epoc.py) relative to the athlete's fitness - fitter athletes need more EPOC.
    anchors at VO2max 50:  EPOC 5 -> 1.0 | 25 -> 2.0 | 70 -> 3.0 | 140 -> 4.0 | 240 -> 5.0
    anchors scale x (VO2max / 50); piecewise-linear in log(EPOC).
"""
from __future__ import annotations

import pandas as pd

from ._common import te_label, te_score
from .epoc import compute_epoc

AEROBIC_ANCHORS = [(5, 1.0), (25, 2.0), (70, 3.0), (140, 4.0), (240, 5.0)]


def aerobic_te_from_epoc(epoc_peak: float, vo2max: float) -> float:
    return te_score(epoc_peak, AEROBIC_ANCHORS, vo2max)


def compute_aerobic_te(vo2_series: pd.DataFrame, vo2max: float, epoc_peak: float | None = None) -> dict:
    if epoc_peak is None:
        epoc_peak = compute_epoc(vo2_series, vo2max)["EPOC"]
    te = aerobic_te_from_epoc(epoc_peak, vo2max)
    return dict(aerobic_TE=round(te, 1), aerobic_TE_label=te_label(te))
