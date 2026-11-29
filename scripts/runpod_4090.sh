#!/usr/bin/env bash
# RunPod / Vast.ai launch script for the GRPO run (24 GB GPU, e.g. RTX 4090).
# Usage: bash scripts/runpod_4090.sh
set -euo pipefail

echo "== 1. system deps =="
apt-get update -qq && apt-get install -y -qq git python3-venv > /dev/null

echo "== 2. python env =="
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip -q
pip install torch --index-url https://download.pytorch.org/whl/cu124 -q
pip install -e ".[gpu]" -q

echo "== 3. sanity: GPU visible? =="
python3 -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"

echo "== 4. accounts (prompts once; exported for this shell only) =="
: "${HF_TOKEN:?export HF_TOKEN=<your huggingface token>}"
: "${WANDB_API_KEY:?export WANDB_API_KEY=<your wandb key>}"

echo "== 5. baseline eval (L1) =="
python src/eval.py --model Qwen/Qwen2.5-0.5B-Instruct --limit 500 --out results/baseline_gsm8k.json

echo "== 6. GRPO training (L2/L3) =="
python src/train_grpo.py --config configs/grpo_0p5b_lora.yaml

echo "== 7. post-train eval =="
python src/eval.py --model results/run1-gsm8k/final --limit 500 --out results/run1_gsm8k.json

echo "== DONE. Compare results/baseline_gsm8k.json vs results/run1_gsm8k.json =="
