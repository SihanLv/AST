"""AST speech editing example using the optimized IndexTTS-2 backend.

Single-GPU (default, CUDA-graph DiT + GPT):
    python main.py \
        --src path/to/source.wav \
        --ori-text "HE NODS HIS CONSENT" \
        --text "HE SHAKES HIS HEAD" \
        --out edited.wav

Two-GPU parallel (source inversion + CFG split across GPU 0 and GPU 1):
    python main.py \
        --src path/to/source.wav \
        --ori-text "HE NODS HIS CONSENT" \
        --text "HE SHAKES HIS HEAD" \
        --out edited.wav \
        --two-gpu
"""
import argparse
import os

import torch
import torchaudio

from indextts.fast_edit import (
    SR,
    FastAST,
    SourceWorker,
    install_fast_gpt,
    install_graph_dit,
    load_lite,
)


def parse_args():
    p = argparse.ArgumentParser(description="AST training-free speech editing example")
    p.add_argument("--src", required=True, help="Path to source audio file")
    p.add_argument("--ori-text", required=True, help="Transcript of source audio")
    p.add_argument("--text", required=True, help="Target edited transcript")
    p.add_argument("--out", default="edited.wav", help="Output wav path")
    p.add_argument("--lam", type=float, default=0.8, help="AWFG guidance strength lambda (default: 0.8)")
    p.add_argument("--cfg-rate", type=float, default=0.5, help="Classifier-free guidance rate (default: 0.5)")
    p.add_argument("--language", default="en", choices=["en", "zh"], help="Language for alignment/tokenization")
    p.add_argument("--cfg-path", default="checkpoints/config.yaml", help="Model config path")
    p.add_argument("--model-dir", default="checkpoints", help="Checkpoint directory")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--two-gpu", action="store_true", help="Enable 2-GPU parallel source inversion & CFG split")
    p.add_argument("--no-graph", action="store_true", help="Disable CUDA graph acceleration")
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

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

    try:
        editor = FastAST(tts)
        timing = {}
        wav, _ = editor.edit(
            src=args.src,
            text=args.text,
            ori_text=args.ori_text,
            lam=args.lam,
            cfg_rate=args.cfg_rate,
            worker=worker,
            timing=timing,
        )
        out_dir = os.path.dirname(os.path.abspath(args.out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        torchaudio.save(args.out, wav.type(torch.int16), SR)
        dur = wav.shape[-1] / SR
        total = timing.get("total", 0.0)
        print(f"Saved edited audio to {args.out} ({dur:.2f}s, elapsed={total:.2f}s, RTF={total / max(dur, 1e-6):.3f})")
    finally:
        if worker is not None:
            worker.close()


if __name__ == "__main__":
    main()
