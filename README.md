# wearable_metrics

VO2max, MET, energy expenditure, EPOC, and aerobic and anaerobic Training Effect from wearable HR and accelerometer RMS. This folder brings together VO2max v16 and Energy Expenditure v5.

```
wearable_metrics/
├── run_metrics.py              entry point: one athlete folder -> all metrics per session
├── segment_extraction.py       60-s windows -> reliable segments -> stitching (+ real-time segmenter)
├── cleaning/cleaning.py        load zip/csv exports, artefact removal, 1-s grid
├── hr_rms/hr_rms_relationship.py   HR = a + slope x RMS fitting + plot
├── vo2_estimation/
│   ├── vo2max.py               VO2max = f(BMI, HR-RMS slope)        <- models/vo2max_equation.json
│   ├── vo2_per_second.py       per-second VO2, RER, direct EE        <- models/vo2_per_second_models.pkl
│   └── train_vo2max.py         re-fit the VO2max equation
├── metrics/                    every metric takes its VO2 from vo2_estimation
│   ├── met.py                  MET = VO2 / 3.5
│   ├── energy_expenditure.py   0.5 x Weir(VO2, RER) + 0.5 x direct EE model
│   ├── epoc.py                 EPOC from VO2 / VO2max
│   ├── aerobic_te.py           EPOC peak -> TE 0-5
│   └── anaerobic_te.py         excess CO2 (RER > 1) -> TE 0-5
```

Data flow: `cleaning` → `segment_extraction` → `hr_rms` → `vo2_estimation` (VO2max, then the per-second VO2 series) → `metrics`.

## Run (from this folder)

```
"D:\Metics\VO2 estimation\vo2max_v16\.venv\Scripts\python.exe" run_metrics.py --folder "D:\Metics\VO2 estimation\vo2max_v16\DATA\Ajay D" --height 183.8 --weight 74.5 --age 22 --sex M
"D:\Metics\VO2 estimation\vo2max_v16\.venv\Scripts\python.exe" -m vo2_estimation.train_vo2max
```

## Using it from code

```python
from vo2_estimation import estimate_vo2_for_session, athlete_parameters
from metrics import compute_ee, compute_epoc, compute_met, compute_aerobic_te, compute_anaerobic_te
vo2 = estimate_vo2_for_session(grid, params)        # per-second vo2kg, rer, ee_direct_kcal_min
compute_epoc(vo2, vo2max)
```

The per-second VO2 models are the trained Energy Expenditure v5 "HR" models. They were trained on 67 CPET tests. To retrain them, use `Energy Expenditure/v5/run_v5.py`.
