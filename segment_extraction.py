"""
SEGMENT EXTRACTION  (HR + accelerometer RMS)
============================================
Clean 1-s data (cleaning/) -> 60-s windows -> reliable segments -> stitched segments.

    1. WINDOWING   60-s mean HR and mean RMS every 10 s (HR taken 20 s later = lag correction)
    2. SEGMENTS    unbroken runs of valid windows in one session; keep the RELIABLE ones
    3. STITCHING   choose the segments of the data period, drop outlier segments, pool them
    4. REAL TIME   RealTimeSegmenter - same rules for samples arriving live

Formats
    windows    DataFrame  session_id, time_s, hr, rms, segment_id, reliable
    segments   DataFrame  one row per segment (duration, HR/RMS stats, reliable, reject_reason, ...)
"""
from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd

from cleaning import (CLEANING_SETTINGS, clean_session, remove_hr_artefacts, remove_rms_artefacts,
                      to_one_second_grid)

SEGMENT_SETTINGS = {
    # --- windowing ---
    "window_length_s": 60,         # 60-s means smooth beat noise and the slow HR response
    "window_step_s": 10,           # a new window every 10 s
    "min_valid_fraction": 0.70,    # window valid only if >= 70 % of its seconds have HR AND RMS
    "hr_lag_s": 20,                # HR responds ~20 s after movement -> pair RMS(t) with HR(t+20 s)
    # --- reliable segments ---
    "min_segment_duration_s": 300, # shorter than 5 min -> HR-RMS relation not stable
    "min_hr_std_bpm": 1.0,         # flat HR = frozen / lost sensor
    "min_rms_std": 1.0,            # flat RMS = device not worn
    # --- stitching ---
    "data_period_days": 120,       # segments within +-120 d of the lab test, else the latest 120 d
    "min_hours_in_period": 15,     # if fewer hours: add the segments closest to the test until 15 h
    "reject_outlier_segments": True,
    "outlier_mad_factor": 3.5,     # segment slope > 3.5 robust SD from the median slope -> dropped
    "min_segments_for_outlier_check": 5,
}
SETTINGS = {**CLEANING_SETTINGS, **SEGMENT_SETTINGS}
DAY_S = 86400


# =====================================================================================================
# 1. WINDOWING
# =====================================================================================================
def _window_means(values, window_len, step):
    """Mean (ignoring NaN) and fraction of valid seconds for windows starting every `step` s."""
    ok = ~np.isnan(values)
    cum_sum = np.concatenate([[0.0], np.cumsum(np.where(ok, values, 0.0))])
    cum_cnt = np.concatenate([[0.0], np.cumsum(ok.astype(float))])
    starts = np.arange(0, len(values) - window_len + 1, step)
    n_valid = cum_cnt[starts + window_len] - cum_cnt[starts]
    with np.errstate(invalid="ignore", divide="ignore"):
        means = np.where(n_valid > 0, (cum_sum[starts + window_len] - cum_sum[starts]) / n_valid, np.nan)
    return starts, means, n_valid / window_len


def grid_to_windows(per_second: pd.DataFrame, s=SETTINGS) -> pd.DataFrame:
    """1-s grid -> valid windows (time_s, hr, rms). The RMS window starting at t is paired with the HR window
    starting at t + hr_lag_s (HR keeps rising ~20 s after a sprint)."""
    W, step, lag = int(s["window_length_s"]), int(s["window_step_s"]), int(s["hr_lag_s"])
    if len(per_second) < W + lag:
        return pd.DataFrame(columns=["time_s", "hr", "rms"])
    starts, rms_mean, rms_frac = _window_means(per_second.rms.to_numpy(), W, step)
    _, hr_all, hr_frac_all = _window_means(per_second.hr.to_numpy(), W, 1)
    keep = starts + lag < len(hr_all)
    starts, rms_mean, rms_frac = starts[keep], rms_mean[keep], rms_frac[keep]
    hr_mean, hr_frac = hr_all[starts + lag], hr_frac_all[starts + lag]
    valid = ((hr_frac >= s["min_valid_fraction"]) & (rms_frac >= s["min_valid_fraction"])
             & np.isfinite(hr_mean) & np.isfinite(rms_mean))
    return pd.DataFrame({"time_s": per_second.time_s.to_numpy()[starts][valid],
                         "hr": hr_mean[valid], "rms": rms_mean[valid]})


def make_windows(hr_stream, rms_stream, s=SETTINGS) -> pd.DataFrame:
    """Cleaning + windowing for all sessions -> windows(session_id, time_s, hr, rms)."""
    pieces = []
    for session_id, hr_session in hr_stream.groupby("session_id"):
        rms_session = rms_stream[rms_stream.session_id == session_id]
        if len(hr_session) < 20 or len(rms_session) < 20:
            continue
        grid = clean_session(hr_session.time_s, hr_session.value, rms_session.time_s, rms_session.value, s)
        pieces.append(grid_to_windows(grid, s).assign(session_id=session_id))
    if not pieces:
        return pd.DataFrame(columns=["session_id", "time_s", "hr", "rms"])
    return pd.concat(pieces, ignore_index=True).sort_values(["session_id", "time_s"]).reset_index(drop=True)


# =====================================================================================================
# 2. SEGMENTS
# =====================================================================================================
def reliability_reason(duration_s, hr_std, rms_std, s=SETTINGS) -> str:
    """'' if the segment is reliable, otherwise the first failed check."""
    if duration_s < s["min_segment_duration_s"]:
        return "too short"
    if not hr_std >= s["min_hr_std_bpm"]:
        return "flat HR (sensor)"
    if not rms_std >= s["min_rms_std"]:
        return "flat RMS (not worn)"
    return ""


def extract_segments(hr_stream, rms_stream, s=SETTINGS):
    """A segment = consecutive valid windows exactly one step apart in one session.
    Returns (windows with segment_id + reliable, segments table)."""
    windows = make_windows(hr_stream, rms_stream, s)
    if windows.empty:
        return windows.assign(segment_id=[], reliable=[]), pd.DataFrame()
    new_segment = windows.session_id.ne(windows.session_id.shift()) | windows.time_s.diff().ne(s["window_step_s"])
    windows["segment_id"] = new_segment.cumsum() - 1

    seg = windows.groupby("segment_id").agg(
        session_id=("session_id", "first"), start_s=("time_s", "min"), last_start_s=("time_s", "max"),
        n_windows=("hr", "size"), hr_mean=("hr", "mean"), hr_std=("hr", "std"), hr_max=("hr", "max"),
        rms_mean=("rms", "mean"), rms_std=("rms", "std")).reset_index()
    seg["end_s"] = seg.pop("last_start_s") + s["window_length_s"]
    seg["duration_min"] = (seg.end_s - seg.start_s) / 60
    seg["date"] = pd.to_datetime(seg.start_s, unit="s").dt.date
    seg["reject_reason"] = [reliability_reason(d * 60, h, r, s)
                            for d, h, r in zip(seg.duration_min, seg.hr_std.fillna(0), seg.rms_std.fillna(0))]
    seg["reliable"] = seg.reject_reason == ""
    windows = windows.merge(seg[["segment_id", "reliable"]], on="segment_id")
    return windows, seg


# =====================================================================================================
# 3. STITCHING - POOL the 60-s windows of the chosen segments (raw signals are never glued together)
# =====================================================================================================
def choose_data_period(seg, athlete_type, test_time_s, s=SETTINGS):
    """Boolean mask over reliable segments + a text describing the chosen period."""
    step, days, min_h = s["window_step_s"], s["data_period_days"], s["min_hours_in_period"]
    if athlete_type == "ramp_test":
        return np.ones(len(seg), bool), "all (ramp-test sessions)"
    if test_time_s is None or not np.isfinite(test_time_s):
        return (seg.start_s >= seg.start_s.max() - days * DAY_S).to_numpy(), f"latest {days} d"
    distance = (seg.start_s - test_time_s).abs().to_numpy()
    mask = distance <= days * DAY_S
    if seg.n_windows[mask].sum() * step / 3600 >= min_h:
        return mask, f"+-{days} d of test date"
    mask, hours = np.zeros(len(seg), bool), 0.0
    for i in np.argsort(distance):
        mask[i] = True
        hours += seg.n_windows.iloc[i] * step / 3600
        if hours >= min_h:
            break
    return mask, f"closest {min_h} h to test date"


def flag_outlier_segments(slopes, s=SETTINGS) -> np.ndarray:
    """True where a segment's slope is > outlier_mad_factor robust SDs from the median slope."""
    slopes = np.asarray(slopes, float)
    out, has = np.zeros(len(slopes), bool), np.isfinite(slopes)
    if not s["reject_outlier_segments"] or has.sum() < s["min_segments_for_outlier_check"]:
        return out
    median = np.median(slopes[has])
    robust_sd = 1.4826 * np.median(np.abs(slopes[has] - median))
    if robust_sd > 0:
        out[has] = np.abs(slopes[has] - median) > s["outlier_mad_factor"] * robust_sd
    return out


def stitch_segments(windows, seg, athlete_type="free_training", test_time_s=None, s=SETTINGS):
    """`seg` needs a per-segment `slope` column (hr_rms.fit_each_segment).
    Returns (stitched windows, seg with in_period / slope_outlier / used, period text)."""
    seg = seg.copy()
    seg["in_period"], seg["slope_outlier"], seg["used"] = False, False, False
    reliable = seg[seg.reliable]
    if reliable.empty:
        return windows.iloc[0:0].assign(stitched_time_min=[]), seg, "no reliable segments"
    mask, period = choose_data_period(reliable, athlete_type, test_time_s, s)
    seg.loc[reliable.index[mask], "in_period"] = True
    cand = seg[seg.in_period]
    seg.loc[cand.index[flag_outlier_segments(cand.slope, s)], "slope_outlier"] = True
    seg["used"] = seg.in_period & ~seg.slope_outlier
    stitched = windows[windows.segment_id.isin(seg.segment_id[seg.used])].sort_values("time_s").reset_index(drop=True)
    stitched["stitched_time_min"] = np.arange(len(stitched)) * s["window_step_s"] / 60   # plotting only
    return stitched, seg, period


# =====================================================================================================
# 4. REAL-TIME SEGMENTER
# =====================================================================================================
class RealTimeSegmenter:
    """Feed raw samples as they arrive; get finished windows and finished segments back.

        seg = RealTimeSegmenter()
        for chunk in device:
            new_windows, finished_segments = seg.push(hr_t, hr_v, rms_t, rms_v)
        _, last_segments = seg.end_session()
    """

    def __init__(self, s=SETTINGS):
        self.s = s
        self.end_session()

    def end_session(self):
        finished = self._close_segment() if hasattr(self, "open_windows") else []
        self.hr_samples, self.rms_samples = deque(), deque()
        self.last_good_hr = (np.nan, -np.inf)
        self.next_window_start = None
        self.open_windows = []
        return [], finished

    def push(self, hr_time, hr_values, rms_time, rms_values):
        hr_time = np.asarray(hr_time, float)
        hr_clean, self.last_good_hr = remove_hr_artefacts(hr_time, hr_values, self.s, self.last_good_hr)
        self.hr_samples.extend(zip(hr_time, hr_clean))
        self.rms_samples.extend(zip(np.asarray(rms_time, float), remove_rms_artefacts(rms_values, self.s)))
        if not self.hr_samples or not self.rms_samples:
            return [], []
        latest = min(self.hr_samples[-1][0], self.rms_samples[-1][0])
        if self.next_window_start is None:
            self.next_window_start = min(self.hr_samples[0][0], self.rms_samples[0][0])
        W, step, lag = self.s["window_length_s"], self.s["window_step_s"], self.s["hr_lag_s"]
        new_windows, finished = [], []
        while self.next_window_start + lag + W + self.s["max_interpolated_gap_s"] <= latest:
            window = self._compute_window(self.next_window_start)
            if window is None:
                finished += self._close_segment()
            else:
                self.open_windows.append(window)
                new_windows.append(window)
            self.next_window_start += step
        self._trim_buffers()
        return new_windows, finished

    def _compute_window(self, start):
        gap, W, lag = int(self.s["max_interpolated_gap_s"]), int(self.s["window_length_s"]), int(self.s["hr_lag_s"])
        lo, hi = start - gap, start + lag + W + gap
        hr = np.array([x for x in self.hr_samples if lo <= x[0] < hi]).reshape(-1, 2)
        rms = np.array([x for x in self.rms_samples if lo <= x[0] < hi]).reshape(-1, 2)
        if len(hr) == 0 or len(rms) == 0:
            return None
        n = int(hi - lo)
        hr_grid = to_one_second_grid(hr[:, 0], hr[:, 1], lo, n, gap)
        rms_grid = to_one_second_grid(rms[:, 0], rms[:, 1], lo, n, gap)
        rms_win, hr_win = rms_grid[gap:gap + W], hr_grid[gap + lag:gap + lag + W]
        rms_ok, hr_ok = np.isfinite(rms_win), np.isfinite(hr_win)
        if rms_ok.mean() < self.s["min_valid_fraction"] or hr_ok.mean() < self.s["min_valid_fraction"]:
            return None
        return dict(time_s=float(start), hr=float(hr_win[hr_ok].mean()), rms=float(rms_win[rms_ok].mean()))

    def _close_segment(self):
        if not self.open_windows:
            return []
        w = pd.DataFrame(self.open_windows)
        self.open_windows = []
        duration_s = w.time_s.iloc[-1] - w.time_s.iloc[0] + self.s["window_length_s"]
        reason = reliability_reason(duration_s, w.hr.std() if len(w) > 1 else 0, w.rms.std() if len(w) > 1 else 0, self.s)
        return [dict(start_s=w.time_s.iloc[0], duration_min=duration_s / 60, n_windows=len(w),
                     reliable=reason == "", reject_reason=reason, windows=w)]

    def _trim_buffers(self):
        oldest_needed = self.next_window_start - self.s["max_interpolated_gap_s"] - 1
        for buf in (self.hr_samples, self.rms_samples):
            while buf and buf[0][0] < oldest_needed:
                buf.popleft()
