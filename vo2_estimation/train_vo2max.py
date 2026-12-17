"""
TRAIN VO2max EQUATION   VO2max = intercept + bmi_coef x BMI + slope_coef x slope
================================================================================
1. Slope of every training athlete (same code as prediction: cleaning -> segments -> hr_rms).
2. Huber regression on BMI + slope (free-training CPET athletes + 4 ramp-test athletes).
3. Leave-one-athlete-out accuracy over the free-training athletes.
4. Writes vo2_estimation/models/vo2max_equation.json and output/vo2max_training/*.csv.

Run from the wearable_metrics folder:   python -m vo2_estimation.train_vo2max
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import segment_extraction as sx
from cleaning import keep_sessions_overlapping, load_wearable_folder
from hr_rms import FIT_SETTINGS, analyse_athlete

from .vo2max import EQUATION_FILE

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
LABELS_FILE = ROOT.parent / "VO2 estimation" / "vo2max_v16" / "DATA" / "training_labels.csv"
OUT_DIR = ROOT / "output" / "vo2max_training"

VO2_DIR = ROOT.parent / "VO2 estimation"
V11 = VO2_DIR / "vo2max_v11" / "data" / "dataset" / "WEARABLE"
BR = VO2_DIR / "vo2_framework_with_breath_rate" / "data" / "sprint" / "wearable"
RAMP_FOLDER = V11 / "Yesh_Ganesh_Abhisek_Karthikrishna"
RAMP_TEST_DURATION_S, RAMP_PADDING_S = 1800, 120

TRAINING_ATHLETES = {
    "Yesh": [RAMP_FOLDER], "Ganesh": [RAMP_FOLDER], "Abhisek": [RAMP_FOLDER], "Karthikrishna": [RAMP_FOLDER],
    "Nirmal Kumar": [V11 / "Nirmal Kumar", BR / "Nirmal Kumar"],
    "Surendhar G": [V11 / "Surendhar G"],
    "Manoj Kumar S": [V11 / "Manoj kumar S", BR / "Manojkumar S"],
    "Niruba": [V11 / "Niruba"],
    "Pragadeesh SK": [V11 / "Pragadeesh SK", BR / "Pragadesh sk"],
    "Gokul V": [V11 / "Gokul V", BR / "Gokul V"],
    "Akash Raj": [V11 / "Akash Raj", BR / "Akash Raj"],
    "Rahul Balaji": [V11 / "Rahul Balaji", BR / "Rahul Balaji"],
    "Vasan C": [V11 / "Vasan C"],
    "Ajay D": [V11 / "Ajay D", BR / "Ajay D"],
    "Sarabeshwar L": [V11 / "Sarabeshwar L", BR / "Sarabeshwar L"],
    "Vignesh V": [BR / "Vignesh V"],
    "Sri Ashwath": [BR / "Sriaswath"],
}
FEATURES = ["bmi", "slope"]


def athlete_slope(name, folders, label) -> dict:
    hr, rms = load_wearable_folder(folders)
    test_time = float(label.cpet_epoch) if np.isfinite(label.cpet_epoch) else None
    if label.type == "ramp_test":
        hr, rms = keep_sessions_overlapping(hr, rms, test_time - RAMP_PADDING_S,
                                            test_time + RAMP_TEST_DURATION_S + RAMP_PADDING_S)
    summary = analyse_athlete(hr, rms, label.type, test_time)["summary"]
    return dict(athlete=name, type=label.type, label=label.label, actual_vo2max=label.vo2max,
                bmi=label.weight_kg / (label.height_cm / 100) ** 2, **summary)


def new_model():
    return make_pipeline(StandardScaler(), HuberRegressor(max_iter=2000))


def plain_coefficients(model) -> dict:
    scaler, huber = model.steps[0][1], model.steps[1][1]
    coef = huber.coef_ / scaler.scale_
    return dict(intercept=float(huber.intercept_ - coef @ scaler.mean_), bmi_coef=float(coef[0]), slope_coef=float(coef[1]))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    labels = pd.read_csv(LABELS_FILE).set_index("athlete")
    rows = []
    for name, folders in TRAINING_ATHLETES.items():
        try:
            rows.append(athlete_slope(name, folders, labels.loc[name]))
            print(f"  {name:16s} slope {rows[-1]['slope']:.5f}", flush=True)
        except Exception as error:  # noqa: BLE001
            print(f"  {name:16s} SKIPPED: {error}")
    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / "training_table.csv", index=False)
    ok = table.dropna(subset=FEATURES + ["actual_vo2max"])
    free, ramp = ok[(ok.type == "free_training") & (ok.label == "cpet")], ok[ok.type == "ramp_test"]

    loo = []
    for name in free.athlete:
        train = pd.concat([free[free.athlete != name], ramp])
        row = free[free.athlete == name]
        pred = new_model().fit(train[FEATURES], train.actual_vo2max).predict(row[FEATURES])[0]
        loo.append(dict(athlete=name, actual=row.actual_vo2max.iloc[0], predicted=pred))
    loo = pd.DataFrame(loo)
    loo["error"] = loo.predicted - loo.actual
    loo.to_csv(OUT_DIR / "leave_one_out.csv", index=False)
    e = loo.error.to_numpy()
    metrics = dict(n=len(e), MAE=float(np.abs(e).mean()), RMSE=float(np.sqrt((e ** 2).mean())), bias=float(e.mean()),
                   within_5_pct=float(100 * (np.abs(e) <= 5).mean()))
    print(loo.round(2).to_string(index=False), "\n", {k: round(v, 2) for k, v in metrics.items()})

    final = new_model().fit(pd.concat([free, ramp])[FEATURES], pd.concat([free, ramp]).actual_vo2max)
    equation = {**plain_coefficients(final), "median_bmi_if_unknown": float(free.bmi.median()),
                "leave_one_out_metrics": metrics, "fit_settings": FIT_SETTINGS, "segment_settings": sx.SETTINGS}
    EQUATION_FILE.write_text(json.dumps(equation, indent=2))
    print(f"VO2max = {equation['intercept']:.3f} {equation['bmi_coef']:+.4f} x BMI "
          f"{equation['slope_coef']:+.3f} x slope  ->  {EQUATION_FILE}")


if __name__ == "__main__":
    main()
