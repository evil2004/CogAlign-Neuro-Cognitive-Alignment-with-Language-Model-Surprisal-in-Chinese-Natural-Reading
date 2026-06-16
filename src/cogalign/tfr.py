"""Time-frequency representation for the CogAlign v2 EEG encoder (module 1).

Why band/window TFR
-------------------
Surprisal theory predicts that less predictable text demands more processing
effort, reflected in band-limited oscillatory dynamics (theta/alpha track
cognitive load and memory; the post-onset window carries prediction-error /
N400-style responses). A single global average over the epoch discards this
structure. We therefore expose per-channel, per-time-window, per-band spectral
features that the encoder (channel attention -> region graph -> dynamic time
pooling) can attend over.

IMPORTANT — duration-normalized epochs (leakage-safe)
-----------------------------------------------------
Every cached row was time-resampled to a FIXED 128 samples regardless of its
true reading duration (see scripts/build_epoch_cache.py: ``resample(seg, 128)``).
Consequently the 128 samples do NOT share a common sampling rate in Hz across
rows. To stay leak-free we compute spectral bands in **normalized frequency**
(cycles per epoch), which is derived purely from the EEG and never uses ``dur``
(a forbidden confound). A Hz-based mode (``fs`` given) exists for *analysis only*
and is confound-coupled: do not feed its output to the encoder as a leak-free
input.
"""

from __future__ import annotations

import numpy as np

# Default normalized-frequency band edges as fractions of the Nyquist frequency
# (0..1). Five contiguous bands spanning low->high spectral content. Because
# epochs are duration-normalized these are relative ("cycles per epoch") bands,
# not Hz, and are computed without ``dur``.
DEFAULT_NORM_BAND_EDGES: tuple[float, ...] = (0.0, 0.1, 0.25, 0.45, 0.7, 1.0)

# Hz band edges for the OPTIONAL analysis-only Hz mode (delta..beta; the data is
# low-passed at 30 Hz so gamma is unavailable).
DEFAULT_HZ_BAND_EDGES: tuple[float, ...] = (0.5, 4.0, 8.0, 13.0, 30.0)


def _window_bounds(n_time: int, n_windows: int) -> list[tuple[int, int]]:
    edges = np.linspace(0, n_time, n_windows + 1).astype(int)
    return [(int(edges[i]), int(edges[i + 1])) for i in range(n_windows)]


def compute_tfr(
    epochs: np.ndarray,
    n_windows: int = 4,
    band_edges: tuple[float, ...] | None = None,
    fs: float | None = None,
    feature: str = "de",
    eps: float = 1e-8,
) -> np.ndarray:
    """Per-channel / per-window / per-band spectral features.

    Parameters
    ----------
    epochs : (N, C, T) array of duration-normalized EEG epochs.
    n_windows : number of contiguous time windows the epoch is split into.
    band_edges : band boundaries. In normalized mode (``fs is None``) these are
        fractions of Nyquist in [0, 1] (default :data:`DEFAULT_NORM_BAND_EDGES`).
        In Hz mode they are Hz (default :data:`DEFAULT_HZ_BAND_EDGES`).
    fs : sampling rate in Hz. ``None`` (default) => leak-free normalized-frequency
        mode. Providing ``fs`` enables analysis-only Hz bands (confound-coupled).
    feature : ``"de"`` differential entropy proxy ``log(power)`` (default), or
        ``"power"`` raw band power.

    Returns
    -------
    (N, C, n_windows, n_bands) float32 array.
    """
    x = np.asarray(epochs, dtype=np.float32)
    if x.ndim != 3:
        raise ValueError(f"epochs must be (N, C, T); got shape {x.shape}")
    n, c, t = x.shape
    normalized = fs is None
    if band_edges is None:
        band_edges = DEFAULT_NORM_BAND_EDGES if normalized else DEFAULT_HZ_BAND_EDGES
    edges = np.asarray(band_edges, dtype=float)
    if edges.ndim != 1 or len(edges) < 2:
        raise ValueError("band_edges must list at least two boundaries")
    n_bands = len(edges) - 1

    out = np.zeros((n, c, n_windows, n_bands), dtype=np.float32)
    for wi, (s0, s1) in enumerate(_window_bounds(t, n_windows)):
        if s1 - s0 < 2:
            continue
        seg = x[:, :, s0:s1]
        seg = seg - seg.mean(axis=2, keepdims=True)  # detrend mean per window
        wlen = s1 - s0
        spec = np.fft.rfft(seg, axis=2)
        power = (spec.real**2 + spec.imag**2)  # (N, C, F)
        if normalized:
            # rFFT bin k -> normalized freq k/wlen in cycles/sample; Nyquist=0.5.
            freqs = np.fft.rfftfreq(wlen, d=1.0) / 0.5  # in [0, 1] units of Nyquist
        else:
            freqs = np.fft.rfftfreq(wlen, d=1.0 / fs)  # Hz
        for bi in range(n_bands):
            lo, hi = edges[bi], edges[bi + 1]
            mask = (freqs >= lo) & (freqs < hi if bi < n_bands - 1 else freqs <= hi)
            if not mask.any():
                continue
            band_pow = power[:, :, mask].sum(axis=2)  # (N, C)
            out[:, :, wi, bi] = band_pow
    if feature == "de":
        # Differential entropy of a band-limited Gaussian is monotone in
        # log-variance; log(power) is the standard DE proxy used for EEG.
        out = np.log(out + eps).astype(np.float32)
    elif feature != "power":
        raise ValueError(f"feature must be 'de' or 'power'; got {feature!r}")
    return out


def tfr_feature_dim(n_windows: int = 4, band_edges: tuple[float, ...] | None = None) -> int:
    """Flattened per-channel feature size = n_windows * n_bands."""
    edges = band_edges or DEFAULT_NORM_BAND_EDGES
    return n_windows * (len(edges) - 1)
