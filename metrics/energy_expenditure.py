"""
ENERGY EXPENDITURE (EE)
=======================
Two estimates of the same energy, averaged (ensemble):
    1. Weir from the estimated VO2 and RER (vo2_estimation):
           kcal/min = VO2 [ml/kg/min] x weight / 1000 x (3.941 + 1.106 x min(RER, 1))   (non-protein Weir;
           RER > 1 is CO2 from buffering, not extra energy)
    2. Direct EE model (vo2_estimation, trained on CPET EEm)
    EE(t) = 0.5 x Weir + 0.5 x direct

Reported: per-second kcal/min, total kcal, active kcal (above resting metabolic rate), kcal/h.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def weir_kcal_min(vo2kg, rer, weight_kg):
    return np.asarray(vo2kg, float) * weight_kg / 1000 * (3.941 + 1.106 * np.minimum(np.asarray(rer, float), 1.0))


def ee_series(vo2_series: pd.DataFrame, weight_kg: float) -> np.ndarray:
    """Per-second EE (kcal/min)."""
    weir = weir_kcal_min(vo2_series.vo2kg, vo2_series.rer, weight_kg)
    return 0.5 * weir + 0.5 * vo2_series.ee_direct_kcal_min.to_numpy(float)


def compute_ee(vo2_series: pd.DataFrame, weight_kg: float, rmr_kcal_day: float | None = None) -> dict:
    kcal_min = ee_series(vo2_series, weight_kg)
    total = float(np.nansum(kcal_min) / 60)
    hours = len(kcal_min) / 3600
    out = dict(EE_kcal=total, EE_kcal_per_hour=total / max(hours, 1e-9),
               EE_peak_kcal_min=float(pd.Series(kcal_min).rolling(60, min_periods=30).mean().max()))
    if rmr_kcal_day is not None:
        out["EE_active_kcal"] = total - rmr_kcal_day / 1440 * len(kcal_min) / 60
    return out
