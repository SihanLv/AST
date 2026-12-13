"""Compute Word Error Rate (WER) on LibriSpeech-Edit using Qwen3-ASR.

Usage:
    python evaluation/eval_wer.py \
        --tsv benchmark/test-clean.tsv \
        --gen-dir outputs/test-clean \
        --out eval_results/test-clean/wer.tsv
"""
import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import pandas as pd
import torch
from qwen_asr import Qwen3ASRModel
from tqdm import tqdm

from evaluation.common import levenshtein_distance, norm_words, resolve_attn_impl, resolve_audio_path

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def parse_args():
    p = argparse.ArgumentParser(description="Compute WER using Qwen3-ASR")
    p.add_argument("--tsv", required=True, help="Benchmark TSV (file, original_text, modified_text)")
    p.add_argument("--gen-dir", required=True, help="Directory containing edited audio files")
    p.add_argument("--out", required=True, help="Output per-utterance TSV path")
    p.add_argument("--asr-model", default="Qwen/Qwen3-ASR-1.7B", help="Qwen3-ASR model ID or local path")
    p.add_argument("--language", default="English", help="Language passed to Qwen3-ASR")
    p.add_argument("--device", default="cuda:0", help="Torch device (e.g., cuda:0)")
    p.add_argument("--batch-size", type=int, default=16, help="Max inference batch size for Qwen3-ASR")
    p.add_argument(
        "--attn-implementation",
        default="auto",
        choices=["auto", "flash_attention_2", "sdpa", "eager"],
        help="Attention backend for Qwen3-ASR",
    )
    p.add_argument("--limit", type=int, default=0, help="If > 0, evaluate only the first N rows")
    return p.parse_args()


def main():
    args = parse_args()
    data = pd.read_csv(args.tsv, sep="\t")
    if args.limit > 0:
        data = data.head(args.limit)

    valid_rows = []
    paths = []
    for row in data.itertuples(index=False):
        p = resolve_audio_path(args.gen_dir, row.file)
        if p is not None:
            valid_rows.append(row)
            paths.append(p)

    if not valid_rows:
        raise FileNotFoundError(f"No matching audio files found under {args.gen_dir}")

    dtype = torch.bfloat16 if str(args.device).startswith("cuda") else torch.float32
    asr = Qwen3ASRModel.from_pretrained(
        args.asr_model,
        dtype=dtype,
        device_map=args.device,
        attn_implementation=resolve_attn_impl(args.attn_implementation),
        max_inference_batch_size=args.batch_size,
    )

    hyps = []
    for k in tqdm(range(0, len(paths), 256), desc="ASR transcription"):
        hyps.extend([h.text for h in asr.transcribe(paths[k : k + 256], language=args.language)])

    results = []
    for row, hyp in zip(valid_rows, hyps):
        ref_w = norm_words(row.modified_text)
        hyp_w = norm_words(hyp)
        dist = levenshtein_distance(ref_w, hyp_w)
        n_words = len(ref_w)
        results.append({
            "file": row.file,
            "edit_distance": dist,
            "num_words": n_words,
            "wer": dist / n_words if n_words > 0 else np.nan,
            "hyp": hyp,
        })

    df = pd.DataFrame(results)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.to_csv(args.out, sep="\t", index=False)

    print(f"Evaluated N={len(df)} utterances -> saved to {args.out}")
    print(f"  WER: {df['wer'].mean():.4f} ({df['wer'].mean() * 100:.2f}%)")


if __name__ == "__main__":
    main()
