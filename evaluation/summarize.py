"""Merge per-utterance metric TSVs and print the 4-metric paper summary table.

Metrics reported (matching Table 1 of the paper):
  WER     Word Error Rate (mean across utterances)
  DNSMOS  ITU-T P.808 DNSMOS
  SpkSim  WavLM-base-plus-sv speaker cosine similarity
  WDTW    Word-level Dynamic Time Warping

Usage:
    python evaluation/summarize.py \
        --wer eval_results/test-clean/wer.tsv \
        --dnsmos eval_results/test-clean/dnsmos.tsv \
        --spksim eval_results/test-clean/spksim.tsv \
        --wdtw eval_results/test-clean/wdtw.tsv \
        --out-merged eval_results/test-clean/all_metrics.tsv
"""
import argparse
import os

import numpy as np
import pandas as pd

METRIC_SPECS = [
    ("WER", "wer", ".4f"),
    ("DNSMOS", "dnsmos", ".3f"),
    ("SpkSim", "spksim", ".4f"),
    ("WDTW", "wdtw", ".4f"),
]


def _boot_std(vals: np.ndarray, n_boot: int = 1000, seed: int = 0) -> float:
    valid = vals[~np.isnan(vals)]
    if len(valid) <= 1:
        return 0.0
    rng = np.random.default_rng(seed)
    means = [valid[rng.integers(0, len(valid), len(valid))].mean() for _ in range(n_boot)]
    return float(np.std(means, ddof=1))


def parse_args():
    p = argparse.ArgumentParser(description="Summarize paper evaluation metrics (WER, DNSMOS, SpkSim, WDTW)")
    p.add_argument("--wer", default="", help="Per-utterance WER TSV from eval_wer.py")
    p.add_argument("--dnsmos", default="", help="Per-utterance DNSMOS TSV from eval_dnsmos.py")
    p.add_argument("--spksim", default="", help="Per-utterance SpkSim TSV from eval_spksim.py")
    p.add_argument("--wdtw", default="", help="Per-utterance WDTW TSV from eval_wdtw.py")
    p.add_argument("--out-merged", default="", help="Optional path to save merged per-utterance TSV")
    p.add_argument("--out-summary", default="", help="Optional path to save summary TSV")
    p.add_argument("--bootstrap-std", action="store_true", help="Report bootstrap standard deviation (as in the paper)")
    return p.parse_args()


def main():
    args = parse_args()
    inputs = [p for p in (args.wer, args.dnsmos, args.spksim, args.wdtw) if p and os.path.exists(p)]
    if not inputs:
        raise ValueError("Provide at least one existing metric TSV (--wer, --dnsmos, --spksim, --wdtw).")

    merged = None
    for path in inputs:
        df = pd.read_csv(path, sep="\t")
        if merged is None:
            merged = df
        else:
            drop_dup = [c for c in df.columns if c != "file" and c in merged.columns]
            merged = merged.merge(df.drop(columns=drop_dup), on="file", how="outer")

    if args.out_merged:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_merged)), exist_ok=True)
        merged.to_csv(args.out_merged, sep="\t", index=False)

    row = {"N": len(merged)}
    for label, col, fmt in METRIC_SPECS:
        if col not in merged.columns:
            continue
        vals = merged[col].to_numpy(dtype=float)
        mean = float(np.nanmean(vals))
        if args.bootstrap_std:
            std = _boot_std(vals)
            row[label] = f"{mean:{fmt}} ± {std:{fmt}}"
        else:
            row[label] = f"{mean:{fmt}}"

    summary_df = pd.DataFrame([row])
    if args.out_summary:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_summary)), exist_ok=True)
        summary_df.to_csv(args.out_summary, sep="\t", index=False)

    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
