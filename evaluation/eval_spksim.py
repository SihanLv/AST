"""Compute Speaker Similarity (SpkSim) on LibriSpeech-Edit using WavLM.

Usage:
    python evaluation/eval_spksim.py \
        --tsv benchmark/test-clean.tsv \
        --ori-dir /path/to/LibriSpeech/test-clean \
        --gen-dir outputs/test-clean \
        --out eval_results/test-clean/spksim.tsv
"""
import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import librosa
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoFeatureExtractor, WavLMForXVector

from evaluation.common import resolve_audio_path

SR = 16000


def parse_args():
    p = argparse.ArgumentParser(description="Compute SpkSim using WavLM-base-plus-sv")
    p.add_argument("--tsv", required=True, help="Benchmark TSV (file, original_text, modified_text)")
    p.add_argument("--ori-dir", required=True, help="Directory containing source LibriSpeech audio")
    p.add_argument("--gen-dir", required=True, help="Directory containing edited audio files")
    p.add_argument("--out", required=True, help="Output per-utterance TSV path")
    p.add_argument("--model", default="microsoft/wavlm-base-plus-sv", help="WavLM SV model ID or local path")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="Torch device")
    p.add_argument("--limit", type=int, default=0, help="If > 0, evaluate only the first N rows")
    return p.parse_args()


def main():
    args = parse_args()
    data = pd.read_csv(args.tsv, sep="\t")
    if args.limit > 0:
        data = data.head(args.limit)

    jobs = []
    for row in data.itertuples(index=False):
        ori_path = resolve_audio_path(args.ori_dir, row.file)
        gen_path = resolve_audio_path(args.gen_dir, row.file)
        if ori_path is not None and gen_path is not None:
            jobs.append((row.file, ori_path, gen_path))

    if not jobs:
        raise FileNotFoundError(f"No matching audio pairs found under {args.ori_dir} and {args.gen_dir}")

    fe = AutoFeatureExtractor.from_pretrained(args.model)
    model = WavLMForXVector.from_pretrained(args.model).to(args.device).eval()

    rows = []
    for file_rel, ori_path, gen_path in tqdm(jobs, desc="SpkSim"):
        rec = {"file": file_rel}
        try:
            ori, _ = librosa.load(ori_path, sr=SR)
            edt, _ = librosa.load(gen_path, sr=SR)
            inputs = fe([ori, edt], sampling_rate=SR, return_tensors="pt", padding=True)
            with torch.no_grad():
                emb = model(**{k: v.to(args.device) for k, v in inputs.items()}).embeddings
            emb = torch.nn.functional.normalize(emb, dim=-1)
            rec["spksim"] = float(torch.nn.functional.cosine_similarity(emb[0], emb[1], dim=-1).item())
        except Exception as ex:
            rec["error"] = repr(ex)
        rows.append(rec)

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.to_csv(args.out, sep="\t", index=False)

    print(f"Evaluated N={len(df)} utterances -> saved to {args.out}")
    print(f"  SpkSim: {df['spksim'].mean():.4f}")


if __name__ == "__main__":
    main()
