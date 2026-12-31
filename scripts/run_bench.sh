#!/usr/bin/env bash
# Token Lab benchmark matrix.
#
# Prerequisite: a vLLM OpenAI-compatible server is already running on
# http://127.0.0.1:8000 (see README for the serve command).
#
# This reproduces the A100 run committed in data/a100-qwen3-8b-bf16.json:
#   1K input / 512 output: c=1, c=8, c=32
#   4K input / 512 output: c=8, c=16
#
# Notes:
# - --random-range-ratio 0.0 is intentional. In vLLM 0.36.0, 1.0 means
#   "sample input length from 0 to random_input_len"; 0.0 fixes the length.
# - --ignore-eos makes generation stop at max_tokens instead of an early EOS.
# - 1K c=32 uses 128 prompts; the other configurations use 32 prompts.

set -euo pipefail

MODEL="${MODEL:-/root/autodl-tmp/Qwen3-8B}"
SERVED_NAME="${SERVED_NAME:-qwen3-8b}"
OUT_DIR="${OUT_DIR:-results}"
BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
NUM_PROMPTS="${NUM_PROMPTS:-32}"

if ! command -v vllm >/dev/null 2>&1; then
  echo "vllm not found in PATH" >&2
  exit 1
fi

if ! curl -sf "${BASE_URL}/health" >/dev/null 2>&1; then
  echo "vLLM server is not healthy at ${BASE_URL}" >&2
  echo "Start it first, e.g.:" >&2
  echo "  vllm serve ${MODEL} --served-model-name ${SERVED_NAME} --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.9 --port 8000" >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"

run_one() {
  local context="$1"  # 1k or 4k
  local concurrency="$2"
  local num_prompts="$3"
  local input_len="$4"
  local result_dir="${OUT_DIR}/${context}_c${concurrency}"
  local log_file="${OUT_DIR}/${context}_c${concurrency}.log"

  echo "============================================================"
  echo " ${context} input / 512 output / concurrency=${concurrency} / prompts=${num_prompts}"
  echo "============================================================"

  vllm bench serve \
    --model "${SERVED_NAME}" \
    --tokenizer "${MODEL}" \
    --dataset-name random \
    --random-input-len "${input_len}" \
    --random-output-len 512 \
    --random-range-ratio 0.0 \
    --num-prompts "${num_prompts}" \
    --max-concurrency "${concurrency}" \
    --request-rate inf \
    --ignore-eos \
    --save-result \
    --result-dir "${result_dir}" \
    | tee "${log_file}"
}

# 1K input
run_one 1k 1  "${NUM_PROMPTS}" 1024
run_one 1k 8  "${NUM_PROMPTS}" 1024
run_one 1k 32 128              1024

# 4K input. 4K x c=32 needs ~147k KV tokens and does not fit the
# measured 138,752-token KV cache on a 40GB A100; c=8 and c=16 fit.
run_one 4k 8  "${NUM_PROMPTS}" 4096
run_one 4k 16 "${NUM_PROMPTS}" 4096

echo
echo "Done. Raw vLLM result JSON and console logs are in ${OUT_DIR}/."
echo "To refresh the dashboard, normalize the result JSON into"
echo "data/a100-qwen3-8b-bf16.json and run:"
echo "  python scripts/build_dashboard.py"
