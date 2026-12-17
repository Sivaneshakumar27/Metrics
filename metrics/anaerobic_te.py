"""
ANAEROBIC TRAINING EFFECT (0-5)
===============================
Excess CO2 = CO2 released by bicarbonate buffering of lactate (RER above 1):
    excess_CO2 (ml/kg) = sum over seconds of max(RER - 1, 0) x VO2 / 60
        VO2 (10-s smoothed) and RER (30-s smoothed) from vo2_estimation
    anchors at VO2max 50:  10 -> 1.0 | 30 -> 2.0 | 70 -> 3.0 | 140 -> 4.0 | 250 -> 5.0   (x VO2max / 50)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ._common import smooth_rer, smooth_vo2, te_label, te_score

ANAEROBIC_ANCHORS = [(10, 1.0), (30, 2.0), (70, 3.0), (140, 4.0), (250, 5.0)]


def excess_co2(vo2kg, rer) -> float:
    return float(np.sum(np.clip(smooth_rer(rer) - 1.0, 0, None) * smooth_vo2(vo2kg)) / 60)


def compute_anaerobic_te(vo2_series: pd.DataFrame, vo2max: float) -> dict:
    x = excess_co2(vo2_series.vo2kg, vo2_series.rer)
    te = te_score(x, ANAEROBIC_ANCHORS, vo2max)
    return dict(excess_CO2=x, anaerobic_TE=round(te, 1), anaerobic_TE_label=te_label(te))
