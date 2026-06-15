from __future__ import annotations

import gzip
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from .config import BOOK_TO_SESSION, EYE_FEATURE_NAMES
from .events import pair_rows_rowe, raw_events_path, safe_read_events


def eye_rar_path(data_root: Path, subject: str, book: str, run: int) -> Path:
    session = BOOK_TO_SESSION[book]
    return (
        data_root
        / "derivatives"
        / "eyetracking_data"
        / subject
        / session
        / "eyetracking"
        / f"{subject}_{session}_task-reading_run-{run:02d}_eyetracking.rar"
    )


def _rar_members(rar_path: Path) -> list[str]:
    proc = subprocess.run(
        ["bsdtar", "-tf", str(rar_path)],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return []
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def parse_gaze_from_rar(rar_path: Path) -> pd.DataFrame:
    """Read Tobii G3 gazedata.gz from a .rar archive into tidy columns."""
    if not rar_path.exists():
        return _empty_gaze()
    members = _rar_members(rar_path)
    gaze_member = next((m for m in members if m.endswith("/gazedata.gz")), None)
    if gaze_member is None:
        return _empty_gaze()
    proc = subprocess.Popen(
        ["bsdtar", "-xOf", str(rar_path), gaze_member],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert proc.stdout is not None
    rows: list[dict[str, float | bool]] = []
    try:
        with gzip.GzipFile(fileobj=proc.stdout, mode="rb") as gz:
            for raw_line in gz:
                try:
                    obj = json.loads(raw_line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue
                if obj.get("type") != "gaze":
                    continue
                data = obj.get("data", {})
                g2 = data.get("gaze2d")
                x = float(g2[0]) if isinstance(g2, list) and len(g2) == 2 else np.nan
                y = float(g2[1]) if isinstance(g2, list) and len(g2) == 2 else np.nan
                left = data.get("eyeleft", {}) if isinstance(data.get("eyeleft", {}), dict) else {}
                right = data.get("eyeright", {}) if isinstance(data.get("eyeright", {}), dict) else {}
                pl = left.get("pupildiameter", np.nan)
                pr = right.get("pupildiameter", np.nan)
                rows.append(
                    {
                        "timestamp": float(obj.get("timestamp", np.nan)),
                        "gaze_x": x,
                        "gaze_y": y,
                        "pupil_left": float(pl) if pl is not None else np.nan,
                        "pupil_right": float(pr) if pr is not None else np.nan,
                    }
                )
    finally:
        proc.stdout.close()
        proc.wait(timeout=30)
    if not rows:
        return _empty_gaze()
    df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    return preprocess_gaze(df)


def _empty_gaze() -> pd.DataFrame:
    return pd.DataFrame(
        columns=["timestamp", "gaze_x", "gaze_y", "pupil_left", "pupil_right", "valid", "pupil"]
    )


def preprocess_gaze(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["valid"] = True
    for col in ("gaze_x", "gaze_y"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
        bad = out[col].isna() | (out[col] < 0) | (out[col] > 1)
        out.loc[bad, col] = np.nan
        out.loc[bad, "valid"] = False
    for col in ("pupil_left", "pupil_right"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
        bad = out[col].isna() | (out[col] < 1.0) | (out[col] > 9.0)
        out.loc[bad, col] = np.nan
    out["pupil"] = out[["pupil_left", "pupil_right"]].mean(axis=1, skipna=True)
    return out


def line_eye_features(gaze: pd.DataFrame, start: float, end: float) -> dict[str, float]:
    feats = {name: 0.0 for name in EYE_FEATURE_NAMES}
    seg = gaze[(gaze["timestamp"] >= start) & (gaze["timestamp"] < end)]
    dur = max(end - start, 1e-6)
    if len(seg) < 3:
        return feats
    feats["valid_ratio"] = float(seg["valid"].mean())
    v = seg.dropna(subset=["gaze_x", "gaze_y"])
    if len(v) >= 3:
        t = v["timestamp"].to_numpy(dtype=float)
        x = v["gaze_x"].to_numpy(dtype=float)
        y = v["gaze_y"].to_numpy(dtype=float)
        dt = np.diff(t)
        dt[dt <= 0] = np.nanmedian(dt[dt > 0]) if np.any(dt > 0) else 0.02
        dist = np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2)
        vel = dist / np.maximum(dt, 1e-6)
        is_sacc = vel > 1.2
        fix_durs: list[float] = []
        sacc_amps: list[float] = []
        fix_centers: list[float] = []
        i = 0
        while i < len(is_sacc):
            j = i
            while j < len(is_sacc) and is_sacc[j] == is_sacc[i]:
                j += 1
            event_dur = float(np.nansum(dt[i:j]))
            if is_sacc[i] and event_dur >= 0.02:
                sacc_amps.append(float(np.nansum(dist[i:j])))
            elif (not is_sacc[i]) and event_dur >= 0.08:
                fix_durs.append(event_dur)
                fix_centers.append(float(np.nanmean(x[i : j + 1])))
            i = j
        feats["fixation_rate"] = float(len(fix_durs) / dur)
        feats["mean_fixation_duration"] = float(np.mean(fix_durs)) if fix_durs else 0.0
        feats["saccade_rate"] = float(len(sacc_amps) / dur)
        if len(fix_centers) >= 2:
            feats["regression_rate"] = float(np.sum(np.diff(fix_centers) < -0.02) / dur)
        feats["gaze_dispersion"] = float((np.nanmax(x) - np.nanmin(x)) + (np.nanmax(y) - np.nanmin(y)))
    pupil = seg["pupil"].dropna().to_numpy(dtype=float)
    if len(pupil) >= 3:
        feats["mean_pupil"] = float(np.mean(pupil))
        feats["pupil_variability"] = float(np.std(pupil))
        feats["pupil_slope"] = float(np.polyfit(np.linspace(0, 1, len(pupil)), pupil, 1)[0])
    return feats


def build_eye_features_for_run(
    data_root: Path,
    cache_dir: Path,
    subject: str,
    book: str,
    run: int,
    force: bool = False,
) -> pd.DataFrame:
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"{subject}_{book}_run-{run:02d}_eye.csv"
    if out_path.exists() and not force:
        return pd.read_csv(out_path)
    events = safe_read_events(raw_events_path(data_root, subject, book, run))
    pairs = pair_rows_rowe(events)
    gaze = parse_gaze_from_rar(eye_rar_path(data_root, subject, book, run))
    rows = []
    for _, pair in pairs.iterrows():
        feats = line_eye_features(gaze, float(pair["start"]), float(pair["end"]))
        feats.update(
            {
                "subject": subject,
                "book": book,
                "run": int(run),
                "row_idx": int(pair["row_idx"]),
                "eye_missing": float(len(gaze) == 0),
            }
        )
        rows.append(feats)
    df = pd.DataFrame(rows)
    if df.empty:
        df = pd.DataFrame(columns=["subject", "book", "run", "row_idx", "eye_missing", *EYE_FEATURE_NAMES])
    df.to_csv(out_path, index=False)
    return df
