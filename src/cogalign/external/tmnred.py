"""TMNRED (OpenNeuro ds005383) external-validation loader.

TMNRED = independent Chinese natural-reading EEG, DIFFERENT stimuli from
ChineseEEG (news headlines / short sentences, 15-20 chars). We use it as an
INDEPENDENT-REPLICATION external test for the EEG<->LM-surprisal effect.

Honest framing / differences from the main set (state these in the paper):
  * Paradigm: a fuzzy-semantic TARGET-DETECTION task (each of 50 sentences is
    judged target/non-target), not self-paced passive reading. Target status is
    a strong (P300-like) confound -> we expose ``is_target`` so it can be
    controlled (confound branch / partial-rho / nontarget-only analysis).
  * Montage: 30 channels (10/20) @ 200 Hz, vs ChineseEEG's 128-ch EGI @ 256 Hz.
    -> direct weight transfer is not meaningful; the supported protocol is an
    INDEPENDENT within-TMNRED replication under subject- AND sentence-disjoint
    splits (a TMNRED-native CogAlign), with the same leak-free contract.
  * Stimuli are independent sentences (no cross-sentence narrative context), so
    surprisal is computed with sentence-internal context only.

LEAK-FREE: surprisal is text-derived (label only); the subject/sentence-disjoint
split is enforced exactly like the main protocol; TMNRED is never mixed into the
main training set.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# The 30 EEG channels (10/20); the EDF also carries a "Status" trigger channel.
TMNRED_EEG_CHANNELS = (
    "Fp1", "Fp2", "Fz", "F3", "F4", "F7", "F8", "FC1", "FC2", "FC5", "FC6",
    "Cz", "C3", "C4", "T7", "T8", "CP1", "CP2", "CP5", "CP6", "Pz", "P3", "P4",
    "P7", "P8", "PO3", "PO4", "Oz", "O1", "O2",
)


def load_materials(root: Path | str) -> pd.DataFrame:
    """Load the 50 stimulus sentences with their trigger ``value`` codes.

    Columns: number, value (event trigger == CSV ``Labels``), text, translation,
    is_target (values 15-29 are the 15 target sentences; 30-64 non-target).
    """
    root = Path(root)
    csv = root / "derivatives" / "source material" / "source material_ses.csv"
    df = pd.read_csv(csv)
    df = df.rename(columns={
        "Number": "number", "Material statement": "text",
        "Labels": "value", "Translation": "translation"})
    df["number"] = df["number"].astype(int)
    df["value"] = df["value"].astype(int)
    df["text"] = df["text"].astype(str).str.strip()
    df["is_target"] = (df["value"] <= 29).astype(int)  # 15-29 target, 30-64 nontarget
    return df[["number", "value", "text", "translation", "is_target"]]


def _subject_dirs(root: Path) -> list[str]:
    return sorted(p.name for p in root.glob("sub-*") if p.is_dir())


def build_tmnred_epochs(
    root: Path | str,
    cache_dir: Path | str,
    subjects: tuple[str, ...] | None = None,
    tmin: float = 0.0,
    tmax: float = 1.0,
    n_time: int = 128,
    l_freq: float = 0.5,
    h_freq: float = 30.0,
    overwrite: bool = False,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Epoch TMNRED EEG around each sentence onset; return (eeg, meta).

    eeg: (N, 30, n_time) float32, band-passed 0.5-30 Hz (to match ChineseEEG),
    per-trial z-scored per channel, resampled to ``n_time`` (duration-normalized
    like the main pipeline). meta columns: subject, session, value, trial_type,
    is_target, text, item_id (= sentence number, the disjoint unit).

    Cached to ``cache_dir/tmnred_epochs_{n_time}.npz``.
    """
    import mne
    from scipy.signal import resample as _resample

    root = Path(root)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"tmnred_epochs_{n_time}.npz"
    if cache.exists() and not overwrite:
        d = np.load(cache, allow_pickle=True)
        return d["X"].astype(np.float32), pd.DataFrame(d["meta"])

    mats = load_materials(root)
    value_to_text = dict(zip(mats["value"], mats["text"]))
    value_to_num = dict(zip(mats["value"], mats["number"]))
    value_to_tgt = dict(zip(mats["value"], mats["is_target"]))
    subjects = subjects or tuple(_subject_dirs(root))

    X: list[np.ndarray] = []
    rows: list[dict] = []
    for subj in subjects:
        for ses_dir in sorted((root / subj).glob("ses-*")):
            eeg_dir = ses_dir / "eeg"
            edfs = list(eeg_dir.glob("*_eeg.edf"))
            evs = list(eeg_dir.glob("*_events.tsv"))
            if not edfs or not evs:
                continue
            raw = mne.io.read_raw_edf(edfs[0], preload=True, verbose="ERROR")
            sf = float(raw.info["sfreq"])
            picks = [c for c in TMNRED_EEG_CHANNELS if c in raw.ch_names]
            raw.pick(picks)
            raw.filter(l_freq, h_freq, verbose="ERROR")
            data = raw.get_data()  # (30, T)
            ev = pd.read_csv(evs[0], sep="\t")
            for _, e in ev.iterrows():
                val = int(e["value"])
                if val not in value_to_text:
                    continue
                s0 = int(round(float(e["onset"]) * sf + tmin * sf))
                s1 = int(round(float(e["onset"]) * sf + tmax * sf))
                if s0 < 0 or s1 > data.shape[1] or s1 - s0 < 2:
                    continue
                seg = data[:, s0:s1]
                seg = _resample(seg, n_time, axis=1).astype(np.float32)
                seg = (seg - seg.mean(1, keepdims=True)) / (seg.std(1, keepdims=True) + 1e-8)
                X.append(seg)
                rows.append({
                    "subject": subj, "session": ses_dir.name, "value": val,
                    "trial_type": str(e["trial_type"]), "is_target": int(value_to_tgt[val]),
                    "text": value_to_text[val], "item_id": f"tmnred-{value_to_num[val]:04d}",
                    "n_char": len(value_to_text[val]),
                })
    if not X:
        raise RuntimeError("No TMNRED epochs built; check dataset path.")
    eeg = np.stack(X, axis=0)
    meta = pd.DataFrame(rows)
    np.savez_compressed(cache, X=eeg, meta=meta.to_records(index=False))
    return eeg, meta


def compute_tmnred_surprisal(root, cache_dir, model_name=None, device="cpu"):
    """Per-sentence mean-token surprisal (sentence-internal context only).

    Reuses the main causal-LM scorer by placing each sentence in its OWN
    (book, run) group so reading-order context never crosses sentences.
    Returns the materials df with an added ``surprisal`` column.
    """
    from ..surprisal import DEFAULT_CAUSAL_MODEL, compute_row_surprisal, attach_surprisal
    mats = load_materials(root).copy()
    pseudo = pd.DataFrame({
        "book": "TMNRED", "run": mats["number"].astype(int), "row_idx": 0,
        "text": mats["text"],
    })
    res = compute_row_surprisal(
        pseudo, cache_dir=cache_dir, model_name=model_name or DEFAULT_CAUSAL_MODEL,
        device=device)
    merged = attach_surprisal(pseudo.assign(row_idx=0), res)
    mats["surprisal"] = merged["surprisal"].to_numpy()
    return mats
