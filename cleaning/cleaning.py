"""
CLEANING - raw wearable samples -> clean HR and RMS on a 1-s grid
=================================================================
    1. LOADING   raw HR / accelerometer-RMS samples from wearable export folders (zip or csv)
    2. CLEANING  remove impossible / artefact samples
    3. GRID      put HR and RMS on one 1-s grid, fill short holes only

Stream format used everywhere:  DataFrame(session_id, time_s, value)   time_s = epoch seconds (UTC)
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

CLEANING_SETTINGS = {
    "hr_min_bpm": 35,              # HR outside 35-230 bpm is impossible -> removed
    "hr_max_bpm": 230,
    "hr_max_jump_fraction": 0.20,  # HR changing >20 % vs the last good sample within 10 s = optical artefact
    "hr_jump_max_gap_s": 10,
    "rms_max": 10000,              # RMS above this (or below 0) = sensor glitch
    "max_interpolated_gap_s": 9,   # holes <= 9 s are filled linearly; longer holes stay empty
}

HR_FILE_PATTERN = "Corrected-HR-Training"
RMS_FILE_PATTERN = "Accelerometer-RMS"


# ---------------------------------------------------------------------------------------------------
# 1. loading
# ---------------------------------------------------------------------------------------------------
def _csv_blobs(file_path: Path) -> list[bytes]:
    if file_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(file_path) as archive:
            return [archive.read(n) for n in archive.namelist() if n.lower().endswith(".csv")]
    return [file_path.read_bytes()] if file_path.suffix.lower() == ".csv" else []


def read_signal_stream(folders, file_pattern: str) -> pd.DataFrame:
    """All files whose name contains `file_pattern` in the folder(s) -> one stream (duplicates removed)."""
    pieces = []
    for folder in [Path(f) for f in (folders if isinstance(folders, (list, tuple)) else [folders])]:
        if not folder.is_dir():
            raise FileNotFoundError(f"Wearable folder not found: {folder}")
        for file_path in sorted(folder.iterdir()):
            if file_pattern.lower() not in file_path.name.lower():
                continue
            for blob in _csv_blobs(file_path):
                table = pd.read_csv(io.BytesIO(blob))
                if table.empty:
                    continue
                missing = {"session_id", "timestamp", "value"} - set(table.columns)
                if missing:
                    raise ValueError(f"{file_path.name}: missing columns {sorted(missing)}")
                pieces.append(table[["session_id", "timestamp", "value"]])
    if not pieces:
        raise FileNotFoundError(f"No '{file_pattern}' files in {folders}")
    stream = pd.concat(pieces, ignore_index=True)
    stamps = pd.to_datetime(stream["timestamp"], utc=True, errors="coerce", format="mixed")
    stream["time_s"] = (stamps - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(seconds=1)
    stream["value"] = pd.to_numeric(stream["value"], errors="coerce")
    stream = stream.dropna(subset=["time_s"]).drop_duplicates(["session_id", "time_s"])
    return stream.sort_values(["session_id", "time_s"])[["session_id", "time_s", "value"]].reset_index(drop=True)


def load_wearable_folder(folders):
    """-> (hr_stream, rms_stream) from one folder or a list of folders."""
    return read_signal_stream(folders, HR_FILE_PATTERN), read_signal_stream(folders, RMS_FILE_PATTERN)


def keep_sessions_overlapping(hr, rms, start_s, end_s):
    """Shared folder (several athletes' lab tests): keep only sessions overlapping [start_s, end_s]."""
    span = hr.groupby("session_id")["time_s"].agg(["min", "max"])
    ids = span[(span["max"] >= start_s) & (span["min"] <= end_s)].index
    return hr[hr.session_id.isin(ids)], rms[rms.session_id.isin(ids)]


# ---------------------------------------------------------------------------------------------------
# 2. artefact removal
# ---------------------------------------------------------------------------------------------------
def remove_hr_artefacts(time_s, hr_bpm, s=CLEANING_SETTINGS, last_good=(np.nan, -np.inf)):
    """-> (cleaned HR with artefacts = NaN, last good (value, time)).
    Rule 1: outside [hr_min_bpm, hr_max_bpm].
    Rule 2: > hr_max_jump_fraction change vs the last GOOD sample within hr_jump_max_gap_s.
    `last_good` lets a real-time caller continue the jump check across chunks."""
    out = np.asarray(hr_bpm, float).copy()
    out[(out < s["hr_min_bpm"]) | (out > s["hr_max_bpm"])] = np.nan
    last_value, last_time = last_good
    for i, value in enumerate(out):
        if np.isnan(value):
            continue
        if (not np.isnan(last_value) and time_s[i] - last_time <= s["hr_jump_max_gap_s"]
                and abs(value - last_value) / last_value > s["hr_max_jump_fraction"]):
            out[i] = np.nan
            continue
        last_value, last_time = value, time_s[i]
    return out, (last_value, last_time)


def remove_rms_artefacts(rms, s=CLEANING_SETTINGS):
    out = np.asarray(rms, float).copy()
    out[(out < 0) | (out > s["rms_max"])] = np.nan
    return out


# ---------------------------------------------------------------------------------------------------
# 3. 1-s grid
# ---------------------------------------------------------------------------------------------------
def to_one_second_grid(time_s, values, grid_start_s, n_seconds, max_gap_s):
    """Mean of the samples in each 1-s bin, then fill holes <= max_gap_s seconds by straight lines."""
    sums, counts = np.zeros(n_seconds), np.zeros(n_seconds)
    values = np.asarray(values, float)
    ok = ~np.isnan(values)
    idx = np.floor(np.asarray(time_s, float)[ok] - grid_start_s).astype(int)
    inside = (idx >= 0) & (idx < n_seconds)
    np.add.at(sums, idx[inside], values[ok][inside])
    np.add.at(counts, idx[inside], 1)
    grid = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    return pd.Series(grid).interpolate(limit=max_gap_s, limit_area="inside").to_numpy()


def clean_session(hr_time, hr_values, rms_time, rms_values, s=CLEANING_SETTINGS) -> pd.DataFrame:
    """One session of raw samples -> DataFrame(time_s, hr, rms) on a 1-s grid, artefacts = NaN."""
    hr_time, rms_time = np.asarray(hr_time, float), np.asarray(rms_time, float)
    hr_clean, _ = remove_hr_artefacts(hr_time, hr_values, s)
    rms_clean = remove_rms_artefacts(rms_values, s)
    start = min(hr_time.min(), rms_time.min())
    n = int(max(hr_time.max(), rms_time.max()) - start) + 1
    gap = int(s["max_interpolated_gap_s"])
    return pd.DataFrame({"time_s": start + np.arange(n),
                         "hr": to_one_second_grid(hr_time, hr_clean, start, n, gap),
                         "rms": to_one_second_grid(rms_time, rms_clean, start, n, gap)})


def clean_all_sessions(hr_stream, rms_stream, min_samples=20) -> dict:
    """{session_id: 1-s grid}. Sessions without accelerometer are kept HR-only (rms = NaN)."""
    out = {}
    for sid, h in hr_stream.groupby("session_id"):
        if len(h) < min_samples:
            continue
        r = rms_stream[rms_stream.session_id == sid]
        if len(r) < 2:
            r = pd.DataFrame({"time_s": [h.time_s.iloc[0]], "value": [np.nan]})
        out[sid] = clean_session(h.time_s, h.value, r.time_s, r.value)
    return out
