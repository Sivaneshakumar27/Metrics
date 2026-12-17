"""
PER-SECOND VO2 ESTIMATION  (VO2, RER and direct EE every second, from HR + movement + VO2max)
=============================================================================================
This is the single source of VO2 values for every metric in metrics/ (MET, EE, EPOC, aerobic / anaerobic TE).

1. Athlete parameters   HRmax / HRrest from the wearable, resting VO2 (Mifflin-St Jeor), VO2max (vo2max.py)
2. Physiological VO2    %HRR = %VO2R (Swain), standing / recovery handling                     (EE v1)
3. Features             physiology VO2 + HR history / future HR + "lactate load" + movement      (EE v4/v5)
4. Models               gradient-boosted VO2 (ml/kg/min), RER, EE (kcal/min/kg) trained on 67 CPET tests
                        (models/vo2_per_second_models.pkl, mode "HR")
"""
from __future__ import annotations

import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

MODEL_FILE = Path(__file__).resolve().parent / "models" / "vo2_per_second_models.pkl"

SETTINGS = {
    "smooth_s": 30,                 # rolling mean used to find HRmax / HRrest
    "hr_max_percentile": 99.8,
    "hr_rest_percentile": 1.0,
    "hr_rest_bounds": (38, 80),
    "stationary_rms": 50,           # below = standing / sitting
    "stand_met": 1.3,               # standing still = 1.3 x resting VO2
    "k_still": 0.20,                # share of HR-implied extra O2 that is real when not moving
    "recovery_tau_s": 45,           # fast O2 recovery after effort
    "hr_interp_s": 60,              # bridge HR gaps up to 60 s
    "rer_base": 0.75, "rer_gain": 0.33, "rer_bounds": (0.76, 1.10),
    "max_fill_gap_s": 300,
}


# ---------------------------------------------------------------------------------------------------
# 1. athlete parameters
# ---------------------------------------------------------------------------------------------------
def resting_vo2(age, sex, height_cm, weight_kg):
    """Mifflin-St Jeor RMR -> (ml O2/kg/min, kcal/day)."""
    rmr = 10 * weight_kg + 6.25 * height_cm - 5 * age + (5 if str(sex).upper().startswith("M") else -161)
    return rmr / 1440 / 4.83 * 1000 / weight_kg, rmr


def athlete_parameters(grids: dict, profile: dict, vo2max: float) -> dict:
    """grids = {session_id: 1-s grid} (cleaning.clean_all_sessions); profile = age, sex, height_cm, weight_kg."""
    s = SETTINGS
    smooth = np.concatenate([g.hr.rolling(s["smooth_s"], min_periods=s["smooth_s"] // 2).mean().dropna().to_numpy()
                             for g in grids.values()])
    hr_max_obs = float(np.percentile(smooth, s["hr_max_percentile"]))
    hr_max_age = 208 - 0.7 * profile["age"]                                     # Tanaka 2001
    hr_rest = float(np.clip(np.percentile(smooth, s["hr_rest_percentile"]), *s["hr_rest_bounds"]))
    vo2_rest, rmr = resting_vo2(profile["age"], profile["sex"], profile["height_cm"], profile["weight_kg"])
    return dict(hr_max=max(hr_max_obs, hr_max_age), hr_rest=hr_rest, vo2max=float(vo2max), vo2_rest=vo2_rest,
                rmr_kcal_day=rmr, weight_kg=profile["weight_kg"])


# ---------------------------------------------------------------------------------------------------
# 2. physiological VO2 from HR
# ---------------------------------------------------------------------------------------------------
def hr_to_vo2(hr, p):
    frac = np.clip((np.asarray(hr, float) - p["hr_rest"]) / (p["hr_max"] - p["hr_rest"]), 0, 1.05)
    return p["vo2_rest"] + frac * (p["vo2max"] - p["vo2_rest"]), frac


def physiological_vo2(hr, moving, p):
    """Per-second VO2 (ml/kg/min), %HRR and Weir kcal/min.
    MOVING: VO2 from %HRR.  STILL: standing level + max(recovery decay of last moving VO2, k_still x HR excess)."""
    s = SETTINGS
    hr = pd.Series(np.asarray(hr, float)).interpolate(limit=s["hr_interp_s"], limit_area="inside").to_numpy()
    moving = np.asarray(moving, bool)
    vo2_hr, hrr = hr_to_vo2(hr, p)
    vo2_stand = s["stand_met"] * p["vo2_rest"]
    vo2 = np.full(len(hr), np.nan)
    decay, carry = np.exp(-1.0 / s["recovery_tau_s"]), vo2_stand
    for i in range(len(hr)):
        if moving[i]:
            v = vo2_hr[i]
            if np.isfinite(v):
                carry = v
        else:
            carry = vo2_stand + (carry - vo2_stand) * decay
            still = vo2_stand + s["k_still"] * max(vo2_hr[i] - vo2_stand, 0) if np.isfinite(vo2_hr[i]) else vo2_stand
            v = max(carry, still)
        vo2[i] = v
    gap = ~np.isfinite(vo2)
    if gap.any() and (~gap).any():
        run_id = np.cumsum(np.r_[True, gap[1:] != gap[:-1]])
        run_len = pd.Series(gap).groupby(run_id).transform("size").to_numpy()
        vo2[gap & (run_len <= s["max_fill_gap_s"])] = np.nanmedian(vo2)
    vo2 = np.clip(vo2, p["vo2_rest"], p["vo2max"])
    rer = np.clip(s["rer_base"] + s["rer_gain"] * vo2 / p["vo2max"], *s["rer_bounds"])
    kcal = vo2 * p["weight_kg"] / 1000 * (3.941 + 1.106 * rer)
    return vo2, hrr, kcal


# ---------------------------------------------------------------------------------------------------
# 3. features
# ---------------------------------------------------------------------------------------------------
def features(hr, moving, p) -> pd.DataFrame:
    h = pd.Series(np.asarray(hr, float)).ffill().bfill()
    mv = pd.Series(np.asarray(moving, float))
    vo2, hrr_phys, kcal = physiological_vo2(h, mv.astype(bool), p)
    idx = np.arange(len(mv))
    last = pd.Series(np.where(mv > 0, idx, np.nan)).ffill().to_numpy()
    X = pd.DataFrame({
        "hrr": hrr_phys, "hr_rel": h.to_numpy() / p["hr_max"],
        "frac_v1": vo2 / p["vo2max"], "vo2_v1": vo2, "kcal_v1_kg": kcal / p["weight_kg"],
        "hr_back60": h.rolling(60, min_periods=1).mean().to_numpy() / p["hr_max"],
        "hr_back180": h.rolling(180, min_periods=1).mean().to_numpy() / p["hr_max"],
        "hr_slope30": (h - h.shift(30).bfill()).to_numpy(),
        "moving": mv.to_numpy(), "moving_frac60": mv.rolling(60, min_periods=1).mean().to_numpy(),
        "since_moving": np.minimum(np.where(np.isfinite(last), idx - last, 600), 600)})
    rev = h[::-1]
    for w in (15, 30, 60):                                   # VO2 leads HR -> future HR (offline analysis)
        X[f"hr_fwd{w}"] = rev.rolling(w, min_periods=1).mean()[::-1].to_numpy() / p["hr_max"]
    hrr = pd.Series(np.clip((h - p["hr_rest"]) / (p["hr_max"] - p["hr_rest"]), 0, 1.1))
    X["hrr_fwd30"] = hrr[::-1].rolling(30, min_periods=1).mean()[::-1].to_numpy()
    hi = np.clip(hrr - 0.75, 0, None)                        # time above ventilatory threshold ("lactate load")
    X["lac180"] = hi.rolling(180, min_periods=1).mean().to_numpy()
    X["lac300"] = hi.rolling(300, min_periods=1).mean().to_numpy()
    X["hrr_max300"] = hrr.rolling(300, min_periods=1).max().to_numpy()
    X["hrr_back300"] = hrr.rolling(300, min_periods=1).mean().to_numpy()
    return X


# ---------------------------------------------------------------------------------------------------
# 4. models
# ---------------------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def load_models(mode="HR"):
    with open(MODEL_FILE, "rb") as f:
        return pickle.load(f)["models"][mode]


def estimate_vo2_series(hr, moving, p, mode="HR") -> pd.DataFrame:
    """Per-second VO2 series for one session.
    -> DataFrame(vo2kg [ml/kg/min], rer, ee_direct_kcal_min [kcal/min], hr, moving)."""
    models = load_models(mode)
    X = features(hr, moving, p)
    f = models["_feats"]
    Z = X[f].fillna(X[f].median())
    return pd.DataFrame({
        "vo2kg": np.maximum(models["vo2"].predict(Z), 2.5),
        "rer": np.clip(models["rer"].predict(Z), 0.65, 1.4),
        "ee_direct_kcal_min": np.maximum(models["ee"].predict(Z), 0) * p["weight_kg"],
        "hr": np.asarray(hr, float), "moving": np.asarray(moving, bool)})


def estimate_vo2_for_session(grid: pd.DataFrame, p: dict) -> pd.DataFrame:
    """1-s grid (time_s, hr, rms) from cleaning -> per-second VO2 series with time_s.
    Movement = RMS >= stationary_rms."""
    moving = np.nan_to_num(grid.rms.to_numpy(float)) >= SETTINGS["stationary_rms"]
    out = estimate_vo2_series(grid.hr.to_numpy(float), moving, p)
    out.insert(0, "time_s", grid.time_s.to_numpy())
    out["rms"] = grid.rms.to_numpy(float)
    return out
