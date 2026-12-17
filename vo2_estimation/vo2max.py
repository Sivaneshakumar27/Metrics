"""
VO2max ESTIMATION (v16) - VO2max from wearable training data + height + weight
==============================================================================
    VO2max (ml/kg/min) = intercept + bmi_coef x BMI + slope_coef x slope
        BMI   = weight_kg / height_m^2
        slope = HR-vs-RMS slope of the athlete's stitched reliable segments (hr_rms/)

Coefficients: vo2_estimation/models/vo2max_equation.json (written by vo2_estimation/train_vo2max.py).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cleaning import load_wearable_folder
from hr_rms import analyse_athlete, plot_athlete

EQUATION_FILE = Path(__file__).resolve().parent / "models" / "vo2max_equation.json"
ORIGINAL_V16_EQUATION = dict(intercept=103.967, bmi_coef=-1.8599, slope_coef=-146.723, median_bmi_if_unknown=21.5)


def load_equation() -> dict:
    if EQUATION_FILE.exists():
        return {**json.loads(EQUATION_FILE.read_text()), "source": EQUATION_FILE.name}
    return {**ORIGINAL_V16_EQUATION, "source": "original v16 coefficients"}


def body_mass_index(weight_kg, height_cm):
    return weight_kg / (height_cm / 100) ** 2


def vo2max_from_slope(slope, bmi, eq=None):
    eq = eq or load_equation()
    if slope is None or not np.isfinite(slope):
        return np.nan
    bmi = bmi if np.isfinite(bmi) else eq["median_bmi_if_unknown"]
    return eq["intercept"] + eq["bmi_coef"] * bmi + eq["slope_coef"] * slope


def date_to_epoch(date_text):
    if not date_text:
        return None
    return (pd.Timestamp(date_text, tz="UTC") - pd.Timestamp("1970-01-01", tz="UTC")).total_seconds()


def estimate_vo2max(hr_stream, rms_stream, height_cm, weight_kg, test_date=None) -> dict:
    """VO2max from already-loaded streams. Returns dict(vo2max, bmi, summary, analysis, equation)."""
    eq = load_equation()
    bmi = body_mass_index(weight_kg, height_cm)
    analysis = analyse_athlete(hr_stream, rms_stream, "free_training", date_to_epoch(test_date))
    seg = analysis["segments"]
    seg["segment_vo2max"] = [vo2max_from_slope(s, bmi, eq) for s in seg.slope]
    summary = analysis["summary"]
    return dict(vo2max=vo2max_from_slope(summary["slope"], bmi, eq), bmi=bmi,
                segment_vo2max_median=float(seg[seg.used].segment_vo2max.median()),
                summary=summary, analysis=analysis, equation=eq)


def estimate_vo2max_from_folder(folder, height_cm, weight_kg, test_date=None, name=None, out_dir=None,
                                actual=None) -> dict:
    """Load a wearable export folder, estimate VO2max, optionally write segments table + HR-RMS plot."""
    hr_stream, rms_stream = load_wearable_folder(folder)
    r = estimate_vo2max(hr_stream, rms_stream, height_cm, weight_kg, test_date)
    if out_dir is not None:
        name = name or Path(folder).name
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = name.replace(" ", "_")
        r["analysis"]["segments"].to_csv(out_dir / f"{stem}_segments.csv", index=False)
        plot_athlete(name, r["analysis"], dict(predicted_vo2max=r["vo2max"],
                                               actual_vo2max=np.nan if actual is None else actual),
                     out_dir / f"{stem}_hr_rms.png")
    return r
