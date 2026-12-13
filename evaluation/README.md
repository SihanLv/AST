# LibriSpeech-Edit Benchmark & Evaluation

This directory provides the batch inference and objective evaluation scripts for **LibriSpeech-Edit** (`benchmark/test-clean.tsv` and `benchmark/test-other.tsv`), covering the four objective metrics reported in the paper: **WER**, **DNSMOS**, **SpkSim**, and **WDTW**.

## Directory Contents

| File | Purpose |
|---|---|
| `run_benchmark.py` | Batch AST speech editing on `benchmark/*.tsv` (single-GPU CUDA graph, optional `--two-gpu` parallel mode, multi-GPU sharding, resume support) |
| `eval_wer.py` | Computes **WER** using `Qwen3-ASR-1.7B` |
| `eval_dnsmos.py` | Computes **DNSMOS** (ITU-T P.808) using DNSMOS ONNX models |
| `eval_spksim.py` | Computes **SpkSim** using `microsoft/wavlm-base-plus-sv` |
| `eval_wdtw.py` | Computes **WDTW** (Word-level Dynamic Time Warping) using `Qwen3-ForcedAligner-0.6B` |
| `summarize.py` | Merges per-utterance metric TSVs and prints the summary table (`WER`, `DNSMOS`, `SpkSim`, `WDTW`) |
| `run_eval.sh` | One-command pipeline orchestrating inference and all four metrics |

## Prerequisites

1. **LibriSpeech audio**: Download the official `test-clean` and `test-other` splits from [OpenSLR-12](https://www.openslr.org/12/) so that relative paths in `benchmark/test-clean.tsv` (e.g., `1089/134686/1089-134686-0000.flac`) exist under `<LIBRISPEECH_DIR>/test-clean/`.
2. **AST inference models**:
   - IndexTTS-2 checkpoints in `checkpoints/`
   - `Qwen3-ForcedAligner-0.6B` (`Qwen/Qwen3-ForcedAligner-0.6B`)
3. **Evaluation models**:
   - `Qwen/Qwen3-ASR-1.7B` and `Qwen/Qwen3-ForcedAligner-0.6B` (local paths supported via `--asr-model` / `--aligner-model`)
   - `microsoft/wavlm-base-plus-sv` (auto-downloaded by `transformers`, or pass a local path via `--spksim-model`)
   - **DNSMOS ONNX models** (`sig_bak_ovr.onnx` and `model_v8.onnx`) from [Microsoft DNS-Challenge](https://github.com/microsoft/DNS-Challenge/tree/master/DNSMOS/DNSMOS):
     ```bash
     mkdir -p DNSMOS/DNSMOS
     wget -O DNSMOS/DNSMOS/sig_bak_ovr.onnx https://github.com/microsoft/DNS-Challenge/raw/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx
     wget -O DNSMOS/DNSMOS/model_v8.onnx https://github.com/microsoft/DNS-Challenge/raw/master/DNSMOS/DNSMOS/model_v8.onnx
     ```
4. **Python packages** (in addition to IndexTTS-2 requirements): `pandas`, `numba`, `regex`, `librosa`, `soundfile`, `onnxruntime` (or `onnxruntime-gpu`), `qwen-asr`, `transformers`, `tqdm`.

## Quick Start (One-Command Pipeline)

Run both AST inference and full 4-metric evaluation on `test-clean`:

```bash
bash evaluation/run_eval.sh \
    --split test-clean \
    --ori-dir /path/to/LibriSpeech/test-clean \
    --gen-dir outputs/test-clean \
    --work-dir eval_results/test-clean \
    --dnsmos-dir DNSMOS
```

To evaluate an already-generated audio directory, pass `--skip-infer` (add `--bootstrap-std` to report bootstrap standard deviations as in the paper):

```bash
bash evaluation/run_eval.sh \
    --split test-clean \
    --ori-dir /path/to/LibriSpeech/test-clean \
    --gen-dir outputs/test-clean \
    --work-dir eval_results/test-clean \
    --dnsmos-dir DNSMOS \
    --skip-infer --bootstrap-std
```

## Running Each Script Individually

```bash
# 1. Batch AST speech editing
python evaluation/run_benchmark.py \
    --tsv benchmark/test-clean.tsv \
    --ori-dir /path/to/LibriSpeech/test-clean \
    --out-dir outputs/test-clean

# 2. WER
python evaluation/eval_wer.py \
    --tsv benchmark/test-clean.tsv \
    --gen-dir outputs/test-clean \
    --out eval_results/test-clean/wer.tsv

# 3. DNSMOS
python evaluation/eval_dnsmos.py \
    --tsv benchmark/test-clean.tsv \
    --gen-dir outputs/test-clean \
    --dnsmos-dir DNSMOS \
    --procs 16 \
    --out eval_results/test-clean/dnsmos.tsv

# 4. SpkSim
python evaluation/eval_spksim.py \
    --tsv benchmark/test-clean.tsv \
    --ori-dir /path/to/LibriSpeech/test-clean \
    --gen-dir outputs/test-clean \
    --out eval_results/test-clean/spksim.tsv

# 5. WDTW (pass --wer-tsv to reuse ASR transcripts; omit to run Qwen3-ASR standalone)
python evaluation/eval_wdtw.py \
    --tsv benchmark/test-clean.tsv \
    --ori-dir /path/to/LibriSpeech/test-clean \
    --gen-dir outputs/test-clean \
    --wer-tsv eval_results/test-clean/wer.tsv \
    --out eval_results/test-clean/wdtw.tsv

# 6. Summary
python evaluation/summarize.py \
    --wer eval_results/test-clean/wer.tsv \
    --dnsmos eval_results/test-clean/dnsmos.tsv \
    --spksim eval_results/test-clean/spksim.tsv \
    --wdtw eval_results/test-clean/wdtw.tsv \
    --bootstrap-std
```
