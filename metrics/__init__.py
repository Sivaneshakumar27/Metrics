"""Session metrics. Every function takes the per-second VO2 series from vo2_estimation."""
from .aerobic_te import compute_aerobic_te
from .anaerobic_te import compute_anaerobic_te
from .energy_expenditure import compute_ee, ee_series
from .epoc import compute_epoc, epoc_series
from .met import compute_met, met_series


def session_metrics(vo2_series, vo2max, weight_kg, rmr_kcal_day=None) -> dict:
    """All metrics for one session."""
    out = {**compute_met(vo2_series), **compute_ee(vo2_series, weight_kg, rmr_kcal_day)}
    ep = compute_epoc(vo2_series, vo2max)
    out.update(ep)
    out.update(compute_aerobic_te(vo2_series, vo2max, epoc_peak=ep["EPOC"]))
    out.update(compute_anaerobic_te(vo2_series, vo2max))
    return out
