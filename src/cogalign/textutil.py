"""Shared text-normalization and overlap utilities.

Used by the stimulus-overlap audit (``scripts/audit_stimulus_overlap.py``) and
by the external-dataset loaders (``cogalign/external/``) so that "is this the
same stimulus?" is decided by a single, deterministic rule across the current
ChineseEEG corpus and any external corpus (LPP Mandarin, ZuCo, ...).

The normalization is intentionally aggressive (drop whitespace + punctuation,
NFKC, casefold) so that surface differences in segmentation/punctuation between
two corpora that contain the *same underlying text* (e.g. ``LittlePrince`` here
vs ``Le Petit Prince`` Mandarin) cannot hide a genuine stimulus overlap.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata

# Punctuation / symbol Unicode categories to strip (P*, S*) plus whitespace.
_PUNCT_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Return a canonical form of ``text`` for cross-corpus identity matching.

    Steps: NFKC normalize -> casefold -> drop every whitespace, punctuation
    (Unicode ``P*``) and symbol (``S*``) character. The result keeps only the
    letters/digits/ideographs that carry the stimulus content.
    """
    if text is None:
        return ""
    s = unicodedata.normalize("NFKC", str(text)).casefold()
    out = []
    for ch in s:
        if ch.isspace():
            continue
        cat = unicodedata.category(ch)
        if cat[0] in ("P", "S", "C", "Z"):
            continue
        out.append(ch)
    return "".join(out)


def text_hash(text: str) -> str:
    """Stable short hash of the normalized text (sha1, 16 hex chars)."""
    return hashlib.sha1(normalize_text(text).encode("utf-8")).hexdigest()[:16]


def char_ngrams(text: str, n: int = 3) -> set[str]:
    """Set of character n-grams of the normalized text (language-agnostic).

    Character n-grams work for both Chinese (ideograph runs) and alphabetic
    scripts, giving a fuzzy overlap signal that survives different sentence
    segmentation between two corpora of the same source text.
    """
    s = normalize_text(text)
    if len(s) < n:
        return {s} if s else set()
    return {s[i : i + n] for i in range(len(s) - n + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    """Jaccard similarity of two sets (0.0 when both empty)."""
    if not a and not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0
