"""
MET  (metabolic equivalent)
===========================
    MET(t) = VO2(t) / 3.5          VO2 in ml/kg/min, from vo2_estimation (per-second VO2 series)

Reported: per-second MET, session mean MET, peak MET (best 60-s rolling mean).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ._common import smooth_vo2

ML_O2_PER_KG_MIN_PER_MET = 3.5


def met_series(vo2kg) -> np.ndarray:
    return smooth_vo2(vo2kg) / ML_O2_PER_KG_MIN_PER_MET


def compute_met(vo2_series: pd.DataFrame) -> dict:
    """vo2_series = output of vo2_estimation.estimate_vo2_for_session."""
    met = met_series(vo2_series.vo2kg)
    return dict(MET_mean=float(np.mean(met)),
                MET_peak=float(pd.Series(met).rolling(60, min_periods=30).mean().max()))
