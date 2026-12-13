"""Compute Word-level Dynamic Time Warping (WDTW) on LibriSpeech-Edit.

Uses Qwen3-ForcedAligner-0.6B to obtain word timestamps for source audio (aligned
to original_text) and edited audio (aligned to Qwen3-ASR transcription), then
computes normalized label-constrained segment DTW over interleaved (word, duration)
and (__GAP__, pause) sequences.

Pass --wer-tsv (from eval_wer.py) to reuse ASR transcripts without running
Qwen3-ASR a second time.

Usage:
    python evaluation/eval_wdtw.py \
        --tsv benchmark/test-clean.tsv \
        --ori-dir /path/to/LibriSpeech/test-clean \
        --gen-dir outputs/test-clean \
        --wer-tsv eval_results/test-clean/wer.tsv \
        --out eval_results/test-clean/wdtw.tsv
"""
import argparse
import os
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import pandas as pd
import torch
from qwen_asr import Qwen3ASRModel, Qwen3ForcedAligner
from tqdm import tqdm

from evaluation.common import norm_text, resolve_attn_impl, resolve_audio_path

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

try:
    import numba

    _njit = numba.njit(cache=True)
except ImportError:  # pragma: no cover
    def _njit(fn):
        return fn


@_njit
def _seg_dp(l1, d1, l2, d2):
    n, m = len(l1), len(l2)
    dp = np.full((n + 1, m + 1), np.inf)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        dp[i, 0] = dp[i - 1, 0] + d1[i - 1]
    for j in range(1, m + 1):
        dp[0, j] = dp[0, j - 1] + d2[j - 1]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best = dp[i, j - 1] + d2[j - 1]
            c = dp[i - 1, j] + d1[i - 1]
            if c < best:
                best = c
            if l1[i - 1] == l2[j - 1]:
                c = dp[i - 1, j - 1] + abs(d1[i - 1] - d2[j - 1])
                if c < best:
                    best = c
            dp[i, j] = best
    return dp[n, m]


def _items_of(res):
    its = res.items if hasattr(res, "items") and not callable(res.items) else list(res)
    return [(it.text, float(it.start_time), float(it.end_time)) for it in its]


def batch_align(model, audio, text, bs=16, language="English", desc="Forced alignment"):
    out = [None] * len(audio)
    idx = [i for i, t in enumerate(text) if len(t.split()) > 0]
    for k in tqdm(range(0, len(idx), bs), desc=desc):
        sub = idx[k : k + bs]
        try:
            res = model.align(
                audio=[audio[i] for i in sub],
                text=[text[i] for i in sub],
                language=[language] * len(sub),
            )
            for i, r in zip(sub, res):
                out[i] = _items_of(r)
        except Exception:
            for i in sub:
                try:
                    out[i] = _items_of(model.align(audio=[audio[i]], text=[text[i]], language=[language])[0])
                except Exception:
                    out[i] = []
    return [o if o is not None else [] for o in out]


def build_seq(al):
    """Build (label, duration) sequence interleaving words with __GAP__ pauses."""
    seq = []
    last = -1.0
    for w, s, e in al:
        seq.append(("__GAP__", s - last))
        seq.append((w, e - s))
        last = e
    if seq:
        seq.pop(0)
    if not seq:
        seq.append(("__BLANK__", 0.0))
    return seq


def wdtw_distance(al_ori, al_hyp):
    """Label-constrained segment DTW distance and total sequence duration sum."""
    s1, s2 = build_seq(al_ori), build_seq(al_hyp)
    vocab = {}
    l1 = np.array([vocab.setdefault(w, len(vocab)) for w, _ in s1], dtype=np.int64)
    l2 = np.array([vocab.setdefault(w, len(vocab)) for w, _ in s2], dtype=np.int64)
    d1 = np.array([d for _, d in s1], dtype=np.float64)
    d2 = np.array([d for _, d in s2], dtype=np.float64)
    if len(s1) == 0 or len(s2) == 0:
        dist = float(d1.sum() + d2.sum())
    else:
        dist = float(_seg_dp(l1, d1, l2, d2))
    return dist, float(d1.sum() + d2.sum())


def parse_args():
    p = argparse.ArgumentParser(description="Compute WDTW using Qwen3-ForcedAligner")
    p.add_argument("--tsv", required=True, help="Benchmark TSV (file, original_text, modified_text)")
    p.add_argument("--ori-dir", required=True, help="Directory containing source LibriSpeech audio")
    p.add_argument("--gen-dir", required=True, help="Directory containing edited audio files")
    p.add_argument("--out", required=True, help="Output per-utterance TSV path")
    p.add_argument("--wer-tsv", default="", help="Optional eval_wer.py TSV (reuses ASR hyp to skip re-running ASR)")
    p.add_argument("--asr-model", default="Qwen/Qwen3-ASR-1.7B", help="Qwen3-ASR model ID/path (if --wer-tsv omitted)")
    p.add_argument(
        "--aligner-model",
        default="Qwen/Qwen3-ForcedAligner-0.6B",
        help="Qwen3-ForcedAligner model ID or local path",
    )
    p.add_argument("--language", default="English", help="Language for Qwen3 ASR / ForcedAligner")
    p.add_argument("--device", default="cuda:0", help="Torch device (e.g., cuda:0)")
    p.add_argument("--asr-batch-size", type=int, default=16, help="Batch size for Qwen3-ASR")
    p.add_argument("--align-batch-size", type=int, default=16, help="Sub-batch size for forced alignment")
    p.add_argument(
        "--attn-implementation",
        default="auto",
        choices=["auto", "flash_attention_2", "sdpa", "eager"],
        help="Attention backend for Qwen3 models",
    )
    p.add_argument("--limit", type=int, default=0, help="If > 0, evaluate only the first N rows")
    return p.parse_args()


def main():
    args = parse_args()
    data = pd.read_csv(args.tsv, sep="\t")
    if args.limit > 0:
        data = data.head(args.limit)

    hyp_map = None
    if args.wer_tsv and os.path.exists(args.wer_tsv):
        wdf = pd.read_csv(args.wer_tsv, sep="\t")
        if "hyp" in wdf.columns:
            hyp_map = dict(zip(wdf["file"], wdf["hyp"].fillna("")))

    valid_rows, ori_paths, gen_paths = [], [], []
    for row in data.itertuples(index=False):
        op = resolve_audio_path(args.ori_dir, row.file)
        gp = resolve_audio_path(args.gen_dir, row.file)
        if op is not None and gp is not None:
            valid_rows.append(row)
            ori_paths.append(op)
            gen_paths.append(gp)

    if not valid_rows:
        raise FileNotFoundError(f"No matching audio pairs found under {args.ori_dir} and {args.gen_dir}")

    attn_impl = resolve_attn_impl(args.attn_implementation)
    dtype = torch.bfloat16 if str(args.device).startswith("cuda") else torch.float32

    if hyp_map is not None and all(r.file in hyp_map for r in valid_rows):
        hyps = [str(hyp_map[r.file]) for r in valid_rows]
    else:
        asr = Qwen3ASRModel.from_pretrained(
            args.asr_model,
            dtype=dtype,
            device_map=args.device,
            attn_implementation=attn_impl,
            max_inference_batch_size=args.asr_batch_size,
        )
        hyps = []
        for k in tqdm(range(0, len(gen_paths), 256), desc="ASR transcription"):
            hyps.extend([h.text for h in asr.transcribe(gen_paths[k : k + 256], language=args.language)])
        del asr
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    aligner = Qwen3ForcedAligner.from_pretrained(
        args.aligner_model,
        dtype=dtype,
        device_map=args.device,
        attn_implementation=attn_impl,
    )

    al_ori = batch_align(
        aligner,
        ori_paths,
        [norm_text(r.original_text) for r in valid_rows],
        bs=args.align_batch_size,
        language=args.language,
        desc="Align source audio",
    )
    al_hyp = batch_align(
        aligner,
        gen_paths,
        [norm_text(h) for h in hyps],
        bs=args.align_batch_size,
        language=args.language,
        desc="Align edited audio",
    )

    rows = []
    for row, ao, ah in zip(valid_rows, al_ori, al_hyp):
        dist, total_len = wdtw_distance(ao, ah)
        rows.append({
            "file": row.file,
            "wdtw_dist": dist,
            "total_length": total_len,
            "wdtw": dist / total_len if total_len > 0 else np.nan,
        })

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.to_csv(args.out, sep="\t", index=False)

    print(f"Evaluated N={len(df)} utterances -> saved to {args.out}")
    print(f"  WDTW: {df['wdtw'].mean():.4f}")


if __name__ == "__main__":
    main()
