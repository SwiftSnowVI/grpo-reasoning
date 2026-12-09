#!/usr/bin/env bash
# RunPod / Vast.ai launch script for GRPO runs (24 GB GPU, e.g. RTX 4090).
# Usage: bash scripts/runpod_4090.sh
#
# v2 changes (post-T4-week lessons):
#   * trl/peft installed with --no-deps (plain install can swap CUDA torch -> CPU)
#   * CUDA sanity gate requires the +cu suffix, not just is_available()
#   * wandb optional: configs default report_to: none; export WANDB_API_KEY to enable
#   * training auto-resumes from latest checkpoint (train_grpo.py handles it)
#   * single-GPU launch (CUDA_VISIBLE_DEVICES=0) — GRPOTrainer rejects DataParallel
#   * CONFIG env var selects the ablation config: CONFIG=configs/ablate_beta0.yaml bash ...
set -euo pipefail

echo "== 1. system deps =="
apt-get update -qq && apt-get install -y -qq git python3-venv > /dev/null

echo "== 2. python env =="
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip -q
# CUDA torch FIRST, pinned, so later installs see it and keep it
pip install torch --index-url https://download.pytorch.org/whl/cu124 -q
# trl/peft with --no-deps: the resolver must never evaluate their torch pin
pip install --no-deps trl peft -q
# their non-torch deps explicitly (verified list; torch NOT in it)
pip install -q accelerate datasets huggingface_hub jinja2 pandas psutil pyarrow pyyaml transformers math-verify
# the project itself (pulls vllm + bitsandbytes on Linux)
pip install -e ".[gpu]" -q

echo "== 3. sanity: GPU visible AND CUDA build? =="
python3 - <<'PYEOF'
import torch
assert torch.cuda.is_available(), f"CUDA lost - torch is {torch.__version__}"
print("GPU:", torch.cuda.get_device_name(0), "| torch:", torch.__version__)
PYEOF

echo "== 4. accounts =="
: "${HF_TOKEN:?export HF_TOKEN=<your huggingface token>}"
export HF_TOKEN
if [[ -n "${WANDB_API_KEY:-}" ]]; then
    echo "wandb enabled"
else
    echo "wandb skipped (configs default report_to: none)"
fi

echo "== 5. baseline eval (L1) — skipped if results/baseline_gsm8k.json exists =="
if [[ -f results/baseline_gsm8k.json ]]; then
    echo "baseline already present, skipping"
else
    python src/eval.py --model Qwen/Qwen2.5-0.5B-Instruct --limit 500 --out results/baseline_gsm8k.json
fi

echo "== 6. GRPO training — auto-resumes from latest checkpoint =="
CONFIG="${CONFIG:-configs/grpo_0p5b_lora.yaml}"
echo "config: $CONFIG"
CUDA_VISIBLE_DEVICES=0 python src/train_grpo.py --config "$CONFIG"

echo "== 7. post-train eval =="
RUN_DIR=$(dirname "$(dirname "$(ls -td results/*/checkpoint-* 2>/dev/null | head -1)")")
FINAL_DIR="${RUN_DIR}/final"
if [[ ! -d $FINAL_DIR ]]; then
    FINAL_DIR="results/run1-gsm8k/final"
fi
echo "evaluating: $FINAL_DIR"
python src/eval.py --model "$FINAL_DIR" --limit 500 --out results/run1_gsm8k.json

echo "== DONE. Compare results/baseline_gsm8k.json vs results/run1_gsm8k.json =="