"""
RUN ALL METRICS for one athlete from a wearable export folder
=============================================================
    cleaning -> segment_extraction -> hr_rms -> vo2_estimation (VO2max, per-second VO2)
             -> metrics (MET, EE, EPOC, aerobic TE, anaerobic TE) per session

Run from this folder:
    python run_metrics.py --folder "D:\\path\\Ajay D" --height 183.8 --weight 74.5 --age 22 --sex M
Optional:  --name "Ajay D"  --test-date 2025-03-03  --vo2max 59.4 (skip VO2max estimation)
Outputs:   output/<name>/  <name>_sessions.csv, <name>_segments.csv, <name>_hr_rms.png
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import pandas as pd

from cleaning import clean_all_sessions, load_wearable_folder
from metrics import session_metrics
from vo2_estimation import athlete_parameters, estimate_vo2_for_session, estimate_vo2max_from_folder

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent


def run_athlete(folder, height_cm, weight_kg, age, sex, name=None, test_date=None, vo2max=None, out_dir=None):
    name = name or Path(folder).name
    out_dir = Path(out_dir or ROOT / "output" / name.replace(" ", "_"))
    profile = dict(age=age, sex=sex, height_cm=height_cm, weight_kg=weight_kg)

    # 1. VO2max (vo2_estimation/vo2max.py)
    if vo2max is None:
        vo2max = estimate_vo2max_from_folder(folder, height_cm, weight_kg, test_date, name, out_dir)["vo2max"]

    # 2. clean sessions + athlete parameters
    hr_stream, rms_stream = load_wearable_folder(folder)
    grids = clean_all_sessions(hr_stream, rms_stream)
    p = athlete_parameters(grids, profile, vo2max)

    # 3. per session: VO2 series (vo2_estimation/vo2_per_second.py) -> metrics
    rows = []
    for sid, grid in grids.items():
        if grid.hr.notna().sum() < 120:
            continue
        vo2 = estimate_vo2_for_session(grid, p)
        rows.append(dict(session_id=sid,
                         start=pd.to_datetime(grid.time_s.iloc[0], unit="s", utc=True).tz_convert("Asia/Kolkata"),
                         duration_min=len(grid) / 60, avg_hr=grid.hr.mean(), max_hr=grid.hr.max(),
                         **session_metrics(vo2, vo2max, weight_kg, p["rmr_kcal_day"])))
    sessions = pd.DataFrame(rows).sort_values("start") if rows else pd.DataFrame()
    out_dir.mkdir(parents=True, exist_ok=True)
    sessions.to_csv(out_dir / f"{name.replace(' ', '_')}_sessions.csv", index=False)
    return dict(name=name, vo2max=vo2max, params=p, sessions=sessions, out_dir=out_dir)


def main():
    a = argparse.ArgumentParser(description="VO2max, MET, EE, EPOC, aerobic / anaerobic TE from wearable data")
    a.add_argument("--folder", required=True)
    a.add_argument("--height", required=True, type=float, help="cm")
    a.add_argument("--weight", required=True, type=float, help="kg")
    a.add_argument("--age", required=True, type=float)
    a.add_argument("--sex", required=True, choices=["M", "F"])
    a.add_argument("--name")
    a.add_argument("--test-date", help="YYYY-MM-DD: VO2max uses +-120 d around this date")
    a.add_argument("--vo2max", type=float, help="known VO2max (skips estimation)")
    args = a.parse_args()
    if not Path(args.folder).is_dir():
        sys.exit(f"Folder not found: {args.folder}")
    r = run_athlete(args.folder, args.height, args.weight, args.age, args.sex, args.name, args.test_date, args.vo2max)
    print(f"\n{r['name']}: VO2max {r['vo2max']:.1f} ml/kg/min, HRmax {r['params']['hr_max']:.0f}, "
          f"HRrest {r['params']['hr_rest']:.0f}, {len(r['sessions'])} sessions")
    cols = ["start", "duration_min", "EE_kcal", "MET_mean", "MET_peak", "EPOC", "aerobic_TE", "anaerobic_TE"]
    if len(r["sessions"]):
        print(r["sessions"][cols].round(1).to_string(index=False))
    print(f"-> {r['out_dir']}")


if __name__ == "__main__":
    main()
