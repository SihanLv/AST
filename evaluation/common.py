"""Shared utilities for LibriSpeech-Edit inference and paper metric evaluation."""
import importlib.util
import os
from typing import List, Optional, Sequence

import numpy as np
import regex


def strip_punctuation(s: str) -> str:
    s = regex.sub(r"^\p{P}+", "", s)
    return regex.sub(r"\p{P}+$", "", s)


def norm_text(text: str) -> str:
    """Normalize English transcript: lowercase, '-' -> space, strip edge punctuation."""
    wds = str(text).lower().replace("-", " ").split(" ")
    return " ".join(strip_punctuation(x.strip()) for x in wds if len(x) > 0).strip()


def norm_words(text: str) -> List[str]:
    """Return normalized word tokens matching the paper evaluation protocol."""
    wds = str(text).lower().replace("-", " ").split(" ")
    return [w for w in (strip_punctuation(x.strip()) for x in wds if len(x) > 0) if w]


def levenshtein_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    """Compute word-level Levenshtein edit distance."""
    n, m = len(ref), len(hyp)
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    dp[:, 0] = np.arange(n + 1)
    dp[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i, j] = min(dp[i - 1, j - 1] + cost, dp[i - 1, j] + 1, dp[i, j - 1] + 1)
    return int(dp[n, m])


def resolve_audio_path(root: str, rel_path: str) -> Optional[str]:
    """Locate audio file under root, falling back between .flac and .wav extensions."""
    cand = os.path.join(root, rel_path)
    if os.path.exists(cand):
        return cand
    stem, ext = os.path.splitext(cand)
    alt_exts = [".wav", ".flac"] if ext.lower() == ".flac" else [".flac", ".wav"]
    for alt in alt_exts:
        alt_path = stem + alt
        if os.path.exists(alt_path):
            return alt_path
    return None


def resolve_attn_impl(attn_impl: str) -> str:
    if attn_impl != "auto":
        return attn_impl
    return "flash_attention_2" if importlib.util.find_spec("flash_attn") is not None else "sdpa"
