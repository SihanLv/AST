"""Run AST speech editing on LibriSpeech-Edit (benchmark/*.tsv).

Single-GPU example:
    python evaluation/run_benchmark.py \
        --tsv benchmark/test-clean.tsv \
        --ori-dir /path/to/LibriSpeech/test-clean \
        --out-dir outputs/test-clean

Two-GPU parallel (source inversion + CFG split across GPU 0 and GPU 1):
    python evaluation/run_benchmark.py \
        --tsv benchmark/test-clean.tsv \
        --ori-dir /path/to/LibriSpeech/test-clean \
        --out-dir outputs/test-clean \
        --two-gpu
"""
import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import pandas as pd
import soundfile as sf
import torch
from tqdm import tqdm

from evaluation.common import resolve_audio_path
from indextts.fast_edit import (
    SR,
    FastAST,
    SourceWorker,
    install_fast_gpt,
    install_graph_dit,
    load_lite,
)


def parse_args():
    p = argparse.ArgumentParser(description="Batch AST inference on LibriSpeech-Edit")
    p.add_argument("--tsv", default="benchmark/test-clean.tsv", help="Benchmark TSV (file, original_text, modified_text)")
    p.add_argument("--ori-dir", required=True, help="Directory containing source LibriSpeech audio for this split")
    p.add_argument("--out-dir", required=True, help="Directory to write edited audio files")
    p.add_argument("--ext", default="keep", choices=["keep", "flac", "wav"], help="Output audio extension")
    p.add_argument("--lam", type=float, default=0.8, help="AWFG guidance strength lambda (default: 0.8)")
    p.add_argument("--cfg-rate", type=float, default=0.5, help="Classifier-free guidance rate (default: 0.5)")
    p.add_argument("--language", default="en", choices=["en", "zh"], help="Language for alignment/tokenization")
    p.add_argument("--cfg-path", default="checkpoints/config.yaml", help="IndexTTS-2 config path")
    p.add_argument("--model-dir", default="checkpoints", help="IndexTTS-2 checkpoint directory")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--two-gpu", action="store_true", help="Enable 2-GPU parallel source inversion & CFG split")
    p.add_argument("--no-graph", action="store_true", help="Disable CUDA graph acceleration")
    p.add_argument("--limit", type=int, default=0, help="If > 0, process only the first N rows")
    p.add_argument("--shard-id", type=int, default=0, help="Shard index in [0, num_shards) for data parallelism")
    p.add_argument("--num-shards", type=int, default=1, help="Total number of shards")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing output audio files")
    p.add_argument("--timing-out", default="", help="Optional TSV path for per-utterance timing/RTF")
    return p.parse_args()


def target_output_path(out_dir: str, rel_file: str, ext_mode: str) -> str:
    if ext_mode != "keep":
        rel_file = os.path.splitext(rel_file)[0] + f".{ext_mode}"
    return os.path.join(out_dir, rel_file)


def main():
    args = parse_args()
    if args.num_shards < 1 or not (0 <= args.shard_id < args.num_shards):
        raise ValueError(f"Invalid shard configuration: shard_id={args.shard_id}, num_shards={args.num_shards}")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    df = pd.read_csv(args.tsv, sep="\t")
    if args.limit > 0:
        df = df.head(args.limit)
    rows = [r for idx, r in enumerate(df.itertuples(index=False)) if idx % args.num_shards == args.shard_id]

    os.makedirs(args.out_dir, exist_ok=True)
    timing_path = args.timing_out or os.path.join(
        args.out_dir,
        f"timing_shard{args.shard_id}.tsv" if args.num_shards > 1 else "timing.tsv",
    )

    tts = load_lite(cfg_path=args.cfg_path, model_dir=args.model_dir, language=args.language)
    use_graph = (not args.no_graph) and torch.cuda.is_available()

    worker = None
    if args.two_gpu:
        if torch.cuda.device_count() < 2:
            raise RuntimeError("--two-gpu requires at least 2 visible CUDA devices.")
        worker = SourceWorker(
            gpu=1,
            graph_dit=use_graph,
            cfg_path=args.cfg_path,
            model_dir=args.model_dir,
            language=args.language,
        )
        if use_graph:
            install_graph_dit(tts, split_dev="cuda:1")
            install_fast_gpt(tts, beams=FastAST.GEN["num_beams"])
    elif use_graph:
        install_graph_dit(tts)
        install_fast_gpt(tts, beams=FastAST.GEN["num_beams"])

    records = []
    skipped = 0
    failed = 0
    try:
        editor = FastAST(tts)
        for row in tqdm(rows, desc="AST editing"):
            out_path = target_output_path(args.out_dir, row.file, args.ext)
            if not args.overwrite and os.path.exists(out_path):
                skipped += 1
                continue
            src_path = resolve_audio_path(args.ori_dir, row.file)
            if src_path is None:
                print(f"[WARN] Source audio not found: {os.path.join(args.ori_dir, row.file)}", file=sys.stderr)
                failed += 1
                continue
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            timing = {}
            try:
                wav, _ = editor.edit(
                    src=src_path,
                    text=str(row.modified_text),
                    ori_text=str(row.original_text),
                    lam=args.lam,
                    cfg_rate=args.cfg_rate,
                    worker=worker,
                    timing=timing,
                )
                pcm16 = wav.squeeze(0).type(torch.int16).cpu().numpy()
                sf.write(out_path, pcm16, SR, subtype="PCM_16")
                dur = pcm16.shape[-1] / SR
                elapsed = float(timing.get("total", 0.0))
                records.append({
                    "file": row.file,
                    "duration_s": dur,
                    "elapsed_s": elapsed,
                    "rtf": elapsed / max(dur, 1e-6),
                })
            except Exception as ex:
                print(f"[ERROR] Failed on {row.file}: {ex!r}", file=sys.stderr)
                failed += 1
    finally:
        if worker is not None:
            worker.close()

    if records:
        tdf = pd.DataFrame(records)
        os.makedirs(os.path.dirname(os.path.abspath(timing_path)), exist_ok=True)
        tdf.to_csv(timing_path, sep="\t", index=False)
        mean_rtf = tdf["elapsed_s"].sum() / max(tdf["duration_s"].sum(), 1e-6)
        print(
            f"Finished {len(records)} utterances (skipped={skipped}, failed={failed}). "
            f"Overall RTF={mean_rtf:.3f} (mean per-utt RTF={tdf['rtf'].mean():.3f}). "
            f"Timing saved to {timing_path}"
        )
    else:
        print(f"No new utterances generated (skipped={skipped}, failed={failed}).")


if __name__ == "__main__":
    main()
