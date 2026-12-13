#!/usr/bin/env bash
set -euo pipefail

# End-to-end LibriSpeech-Edit inference and evaluation pipeline
# (4 objective metrics reported in the paper: WER, DNSMOS, SpkSim, WDTW).
#
# Example (inference + all 4 metrics on test-clean):
#   bash evaluation/run_eval.sh \
#       --split test-clean \
#       --ori-dir /path/to/LibriSpeech/test-clean \
#       --gen-dir outputs/test-clean \
#       --work-dir eval_results/test-clean \
#       --dnsmos-dir DNSMOS
#
# Example (evaluate an already-generated directory, skipping inference):
#   bash evaluation/run_eval.sh \
#       --split test-clean \
#       --ori-dir /path/to/LibriSpeech/test-clean \
#       --gen-dir outputs/test-clean \
#       --work-dir eval_results/test-clean \
#       --dnsmos-dir DNSMOS \
#       --skip-infer

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

SPLIT="test-clean"
TSV=""
ORI_DIR=""
GEN_DIR=""
WORK_DIR=""
DNSMOS_DIR="DNSMOS"
ASR_MODEL="Qwen/Qwen3-ASR-1.7B"
ALIGNER_MODEL="Qwen/Qwen3-ForcedAligner-0.6B"
SPKSIM_MODEL="microsoft/wavlm-base-plus-sv"
CFG_PATH="checkpoints/config.yaml"
MODEL_DIR="checkpoints"
PYTHON="${PYTHON:-python}"
PROCS=16
DNS_DEVICE="cpu"
LIMIT=0
LAM=0.8
CFG_RATE=0.5
SEED=42
TWO_GPU=0
NO_GRAPH=0
SKIP_INFER=0
SKIP_DNSMOS=0
SKIP_SPKSIM=0
SKIP_WDTW=0
BOOTSTRAP_STD=0

usage() {
    cat <<EOF
Usage: bash evaluation/run_eval.sh --ori-dir DIR [OPTIONS]

Required:
  --ori-dir DIR            Source LibriSpeech split directory (e.g. /data/LibriSpeech/test-clean)

Options:
  --split NAME             Benchmark split: test-clean | test-other (default: test-clean)
  --tsv PATH               Custom benchmark TSV (default: benchmark/<split>.tsv)
  --gen-dir DIR            Output directory for edited audio (default: outputs/<split>)
  --work-dir DIR           Output directory for metric TSVs (default: eval_results/<split>)
  --dnsmos-dir DIR         Directory containing DNSMOS ONNX models (default: DNSMOS)
  --asr-model ID_OR_PATH   Qwen3-ASR model (default: Qwen/Qwen3-ASR-1.7B)
  --aligner-model ID_PATH  Qwen3-ForcedAligner model (default: Qwen/Qwen3-ForcedAligner-0.6B)
  --spksim-model ID_PATH   WavLM SV model (default: microsoft/wavlm-base-plus-sv)
  --cfg-path PATH          IndexTTS-2 config.yaml path (default: checkpoints/config.yaml)
  --model-dir DIR          IndexTTS-2 checkpoint dir (default: checkpoints)
  --python BIN             Python executable (default: python)
  --procs N                Worker processes for DNSMOS (default: 16)
  --dns-device DEV         DNSMOS device: cpu | cuda (default: cpu)
  --lam FLOAT              AWFG lambda (default: 0.8)
  --cfg-rate FLOAT         CFG rate (default: 0.5)
  --seed INT               Random seed (default: 42)
  --limit N                Evaluate only the first N utterances (0 = all)
  --two-gpu                Use 2-GPU parallel inference in run_benchmark.py
  --no-graph               Disable CUDA graph acceleration in run_benchmark.py
  --skip-infer             Skip inference and evaluate existing audio in --gen-dir
  --skip-dnsmos            Skip DNSMOS evaluation
  --skip-spksim            Skip SpkSim evaluation
  --skip-wdtw              Skip WDTW evaluation
  --bootstrap-std          Report bootstrap standard deviations in summary
  -h, --help               Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --split) SPLIT="$2"; shift 2 ;;
        --tsv) TSV="$2"; shift 2 ;;
        --ori-dir) ORI_DIR="$2"; shift 2 ;;
        --gen-dir) GEN_DIR="$2"; shift 2 ;;
        --work-dir) WORK_DIR="$2"; shift 2 ;;
        --dnsmos-dir) DNSMOS_DIR="$2"; shift 2 ;;
        --asr-model) ASR_MODEL="$2"; shift 2 ;;
        --aligner-model) ALIGNER_MODEL="$2"; shift 2 ;;
        --spksim-model) SPKSIM_MODEL="$2"; shift 2 ;;
        --cfg-path) CFG_PATH="$2"; shift 2 ;;
        --model-dir) MODEL_DIR="$2"; shift 2 ;;
        --python) PYTHON="$2"; shift 2 ;;
        --procs) PROCS="$2"; shift 2 ;;
        --dns-device) DNS_DEVICE="$2"; shift 2 ;;
        --lam) LAM="$2"; shift 2 ;;
        --cfg-rate) CFG_RATE="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --limit) LIMIT="$2"; shift 2 ;;
        --two-gpu) TWO_GPU=1; shift ;;
        --no-graph) NO_GRAPH=1; shift ;;
        --skip-infer) SKIP_INFER=1; shift ;;
        --skip-dnsmos) SKIP_DNSMOS=1; shift ;;
        --skip-spksim) SKIP_SPKSIM=1; shift ;;
        --skip-wdtw) SKIP_WDTW=1; shift ;;
        --bootstrap-std) BOOTSTRAP_STD=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage; exit 1 ;;
    esac
done

if [[ -z "$ORI_DIR" ]]; then
    echo "Error: --ori-dir is required." >&2
    usage
    exit 1
fi

TSV="${TSV:-$REPO_ROOT/benchmark/${SPLIT}.tsv}"
GEN_DIR="${GEN_DIR:-$REPO_ROOT/outputs/${SPLIT}}"
WORK_DIR="${WORK_DIR:-$REPO_ROOT/eval_results/${SPLIT}}"

mkdir -p "$WORK_DIR"

WER_TSV="$WORK_DIR/wer_${SPLIT}.tsv"
DNSMOS_TSV="$WORK_DIR/dnsmos_${SPLIT}.tsv"
SPKSIM_TSV="$WORK_DIR/spksim_${SPLIT}.tsv"
WDTW_TSV="$WORK_DIR/wdtw_${SPLIT}.tsv"
MERGED_TSV="$WORK_DIR/all_${SPLIT}.tsv"
SUMMARY_TSV="$WORK_DIR/summary_${SPLIT}.tsv"

LIMIT_ARGS=()
if [[ "$LIMIT" -gt 0 ]]; then
    LIMIT_ARGS=(--limit "$LIMIT")
fi

# 1. Batch inference
if [[ "$SKIP_INFER" -eq 0 ]]; then
    echo "=== [1/5] Running AST inference on ${SPLIT} ==="
    INFER_ARGS=(
        --tsv "$TSV"
        --ori-dir "$ORI_DIR"
        --out-dir "$GEN_DIR"
        --cfg-path "$CFG_PATH"
        --model-dir "$MODEL_DIR"
        --lam "$LAM"
        --cfg-rate "$CFG_RATE"
        --seed "$SEED"
    )
    [[ "$TWO_GPU" -eq 1 ]] && INFER_ARGS+=(--two-gpu)
    [[ "$NO_GRAPH" -eq 1 ]] && INFER_ARGS+=(--no-graph)
    "$PYTHON" "$SCRIPT_DIR/run_benchmark.py" "${INFER_ARGS[@]}" "${LIMIT_ARGS[@]}"
else
    echo "=== [1/5] Skipping inference (--skip-infer) ==="
fi

# 2. WER
echo "=== [2/5] Computing WER ==="
"$PYTHON" "$SCRIPT_DIR/eval_wer.py" \
    --tsv "$TSV" \
    --gen-dir "$GEN_DIR" \
    --asr-model "$ASR_MODEL" \
    --out "$WER_TSV" \
    "${LIMIT_ARGS[@]}"

SUM_ARGS=(
    --wer "$WER_TSV"
    --out-merged "$MERGED_TSV"
    --out-summary "$SUMMARY_TSV"
)

# 3. DNSMOS
if [[ "$SKIP_DNSMOS" -eq 0 ]]; then
    echo "=== [3/5] Computing DNSMOS ==="
    "$PYTHON" "$SCRIPT_DIR/eval_dnsmos.py" \
        --tsv "$TSV" \
        --gen-dir "$GEN_DIR" \
        --dnsmos-dir "$DNSMOS_DIR" \
        --procs "$PROCS" \
        --device "$DNS_DEVICE" \
        --out "$DNSMOS_TSV" \
        "${LIMIT_ARGS[@]}"
    SUM_ARGS+=(--dnsmos "$DNSMOS_TSV")
else
    echo "=== [3/5] Skipping DNSMOS (--skip-dnsmos) ==="
fi

# 4. SpkSim
if [[ "$SKIP_SPKSIM" -eq 0 ]]; then
    echo "=== [4/5] Computing SpkSim ==="
    "$PYTHON" "$SCRIPT_DIR/eval_spksim.py" \
        --tsv "$TSV" \
        --ori-dir "$ORI_DIR" \
        --gen-dir "$GEN_DIR" \
        --model "$SPKSIM_MODEL" \
        --out "$SPKSIM_TSV" \
        "${LIMIT_ARGS[@]}"
    SUM_ARGS+=(--spksim "$SPKSIM_TSV")
else
    echo "=== [4/5] Skipping SpkSim (--skip-spksim) ==="
fi

# 5. WDTW (reuses ASR transcripts from WER_TSV)
if [[ "$SKIP_WDTW" -eq 0 ]]; then
    echo "=== [5/5] Computing WDTW ==="
    "$PYTHON" "$SCRIPT_DIR/eval_wdtw.py" \
        --tsv "$TSV" \
        --ori-dir "$ORI_DIR" \
        --gen-dir "$GEN_DIR" \
        --wer-tsv "$WER_TSV" \
        --aligner-model "$ALIGNER_MODEL" \
        --out "$WDTW_TSV" \
        "${LIMIT_ARGS[@]}"
    SUM_ARGS+=(--wdtw "$WDTW_TSV")
else
    echo "=== [5/5] Skipping WDTW (--skip-wdtw) ==="
fi

[[ "$BOOTSTRAP_STD" -eq 1 ]] && SUM_ARGS+=(--bootstrap-std)

echo "=== Summary (${SPLIT}) ==="
"$PYTHON" "$SCRIPT_DIR/summarize.py" "${SUM_ARGS[@]}"
echo "Merged per-utterance results: $MERGED_TSV"
echo "Summary table:                $SUMMARY_TSV"
