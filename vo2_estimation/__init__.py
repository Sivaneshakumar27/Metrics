"""VO2 estimation: VO2max (vo2max.py) and per-second VO2 / RER (vo2_per_second.py).
All metrics in metrics/ take their VO2 values from here."""
from .vo2_per_second import athlete_parameters, estimate_vo2_for_session, estimate_vo2_series
from .vo2max import estimate_vo2max, estimate_vo2max_from_folder, load_equation, vo2max_from_slope
