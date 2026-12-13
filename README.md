<div align="center">

<h1>AST: Adaptive, Seamless, and Training-Free Precise Speech Editing</h1>

<p>
  <img src="https://img.shields.io/badge/AAAI%202027-Accepted-b31b1b?style=flat-square" alt="AAAI 2027 Accepted" />
  <a href="https://arxiv.org/abs/2604.16056"><img src="https://img.shields.io/badge/arXiv-2604.16056-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv" /></a>
  <img src="https://img.shields.io/badge/Paradigm-Training--Free-0e8a16?style=flat-square" alt="Training-Free" />
  <img src="https://img.shields.io/badge/Benchmark-LibriSpeech--Edit-1f6feb?style=flat-square" alt="LibriSpeech-Edit" />
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-IndexTTS--2-6e7681?style=flat-square" alt="License" /></a>
</p>

<p>
  <a href="#-overview">Overview</a> •
  <a href="#-highlights">Highlights</a> •
  <a href="#-installation">Installation</a> •
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-benchmark">Benchmark</a> •
  <a href="#-citation">Citation</a>
</p>

</div>

---

> **Official implementation** of **"[AST: Adaptive, Seamless, and Training-Free Precise Speech Editing](https://arxiv.org/abs/2604.16056)"** (*Accepted by AAAI 2027*), alongside the **LibriSpeech-Edit** benchmark and the **WDTW** evaluation suite.

## 📣 News

- **`AAAI 2027`** — Our paper **AST: Adaptive, Seamless, and Training-Free Precise Speech Editing** has been accepted by **AAAI 2027**!
- **Code & Benchmark Release** — Released the optimized AST speech editing codebase, the **LibriSpeech-Edit** benchmark (`benchmark/`), and the evaluation pipeline (`evaluation/`).

---

## 🔍 Overview

Text-based speech editing modifies target words in a recording while preserving speaker identity, prosody, and acoustic context in unedited regions. **AST** achieves precise, seamless editing **without any task-specific training or fine-tuning** on top of pre-trained autoregressive–flow-matching (AM-FM) TTS models:

<div align="center">
  <img src="assets/overview.png" width="96%" alt="Overview of the AST speech editing framework" />
</div>

1. **Input & Latent Inversion** — Invert the source speech into the flow-matching latent space while synthesizing the target utterance for the edited transcript.
2. **Word-Level Alignment & Latent Recomposition** — Align source and target transcripts at the word level and stitch preserved source latents with newly generated content for edited regions.
3. **Adaptive Weak Fact Guidance (AWFG)** — Dynamically guide preserved regions toward the aligned source trajectory during ODE sampling to eliminate boundary artifacts while keeping edited regions unconstrained.

---

## ✨ Highlights

- **Training-Free & High Fidelity** — Bridges the quality–controllability trade-off without task-specific training or paired editing data, achieving state-of-the-art speaker preservation and temporal consistency.
- **Fast Optimized Inference** — Supports CUDA-graph accelerated DiT & GPT decoding on a single GPU, with optional 2-GPU parallel execution (`--two-gpu`).
- **Open Benchmark & Metric** — Releases **LibriSpeech-Edit** (curated from LibriSpeech `test-clean` and `test-other`) together with **WDTW** (Word-level Dynamic Time Warping) for evaluating local temporal fidelity.

---

## 📂 Repository Structure

```text
.
├── main.py          # Single-utterance CLI speech editing entry point
├── indextts/        # Core AST + IndexTTS-2 implementation
├── benchmark/       # LibriSpeech-Edit TSVs (test-clean.tsv, test-other.tsv)
├── evaluation/      # Batch inference & objective evaluation scripts (WER, DNSMOS, SpkSim, WDTW)
└── assets/          # Architecture diagram
```

---

## ⚙️ Installation

### 1. Environment Setup

Python `3.10+` and a CUDA-enabled GPU are recommended.

```bash
conda create -n ast python=3.10 -y
conda activate ast

pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers==4.52.1 accelerate safetensors einops omegaconf sentencepiece \
            librosa soundfile wetext g2p-en jieba cn2an descript-audiotools \
            qwen-asr whisperx pandas numba regex onnxruntime tqdm
```

### 2. Download Pretrained Checkpoints

Download **IndexTTS-2** into `checkpoints/` and **Qwen3-ForcedAligner-0.6B** into `Qwen3-ForcedAligner-0.6B/`:

```bash
# Hugging Face
pip install -U huggingface_hub
huggingface-cli download IndexTeam/IndexTTS-2 --local-dir checkpoints
huggingface-cli download Qwen/Qwen3-ForcedAligner-0.6B --local-dir Qwen3-ForcedAligner-0.6B

# ModelScope
pip install -U modelscope
modelscope download --model IndexTeam/IndexTTS-2 --local-dir checkpoints
modelscope download --model Qwen/Qwen3-ForcedAligner-0.6B --local-dir Qwen3-ForcedAligner-0.6B
```

---

## 🚀 Quick Start

```bash
# Single-GPU (default, CUDA-graph accelerated)
python main.py \
    --src path/to/source.wav \
    --ori-text "GIVE NOT SO EARNEST A MIND TO THESE MUMMERIES CHILD" \
    --text "GIVE NOT SO SERIOUS A MIND TO THESE TRICKS CHILD" \
    --out edited.wav

# Optional: 2-GPU parallel inference
python main.py \
    --src path/to/source.wav \
    --ori-text "GIVE NOT SO EARNEST A MIND TO THESE MUMMERIES CHILD" \
    --text "GIVE NOT SO SERIOUS A MIND TO THESE TRICKS CHILD" \
    --out edited.wav \
    --two-gpu
```

Run `python main.py --help` to see all options (`--lam`, `--cfg-rate`, `--language`, `--no-graph`, etc.).

---

## 📊 Benchmark

The **LibriSpeech-Edit** benchmark metadata is located in [`benchmark/`](benchmark/) (`test-clean.tsv` and `test-other.tsv`). To run batch editing and evaluate all four objective metrics from the paper (**WER**, **DNSMOS**, **SpkSim**, **WDTW**):

```bash
bash evaluation/run_eval.sh \
    --split test-clean \
    --ori-dir /path/to/LibriSpeech/test-clean \
    --gen-dir outputs/test-clean \
    --work-dir eval_results/test-clean \
    --dnsmos-dir DNSMOS \
    --bootstrap-std
```

Append `--skip-infer` to evaluate an existing output directory. See [`evaluation/README.md`](evaluation/README.md) for standalone metric scripts and model preparation details.

---

## 📝 Citation

If you find **AST**, **LibriSpeech-Edit**, or **WDTW** useful in your research, please cite our paper:

```bibtex
@article{lv2026ast,
  title={Ast: Adaptive, seamless, and training-free precise speech editing},
  author={Lv, Sihan and Jin, Yechen and Li, Zhen and Chen, Jintao and Zhang, Jinshan and Li, Ying and Yin, Jianwei and Xi, Meng},
  journal={arXiv preprint arXiv:2604.16056},
  year={2026}
}
```

---

## 🙏 Acknowledgements & License

- Built upon [IndexTTS-2](https://github.com/index-tts/index-tts). Please review [`LICENSE`](LICENSE) and [`DISCLAIMER`](DISCLAIMER) for license and usage terms.
- Evaluation leverages [Qwen3-ASR / Qwen3-ForcedAligner](https://github.com/QwenLM/Qwen3-ASR), [WavLM](https://huggingface.co/microsoft/wavlm-base-plus-sv), [DNSMOS](https://github.com/microsoft/DNS-Challenge), and [LibriSpeech](https://www.openslr.org/12/).
