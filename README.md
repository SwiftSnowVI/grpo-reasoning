# grpo-reasoning

Train a small LLM to be *measurably better at math* with pure reinforcement
learning — no solution labels, just a programmatic verifier (RLVR) and
**GRPO** (Group Relative Policy Optimization). The research hook: measure and
mitigate **entropy collapse**, the failure mode where the policy turns
deterministic mid-training and learning stalls.

Status: **L2 complete** — first GRPO run trained & evaluated (+3.4 pass@1); L3 ablations next.

## Quickstart (GPU box, 24 GB)

```bash
export HF_TOKEN=hf_xxx        # huggingface.co/settings/tokens (read)
export WANDB_API_KEY=xxx      # wandb.ai/authorize
bash scripts/runpod_4090.sh   # env + baseline + train + eval, end to end
```

Windows/laptop: the code is OS-agnostic, but vLLM is Linux-only — train on
the GPU box, WSL2, or Kaggle; eval-only works anywhere with `pip install -e .`
and a smaller `--limit`.

## Results (fill as runs complete)

| Run | Model | GSM8K test pass@1 | Notes |
|---|---|---|---|
| baseline | Qwen2.5-0.5B-Instruct | **0.4500** | greedy, 500 problems |
| run1 | + GRPO LoRA (G=8, β=0.04) | **0.4840** | 1500 steps, 3k prompts, 1 epoch, T4 8h — `results/run1-gsm8k-t4/` |
| ablations | group 4/16 · β 0/0.1 · temp 0.7 | _pending_ | `scripts/ablate.sh` (L3) |

**run1 delta: +3.4 pts pass@1 from pure RL (no labeled solutions).** Training reward
climbed 0.38 → 0.65+ over 1500 steps; KL held ≤ 0.05, entropy stable — no collapse,
 no hacking. Full records: `results/run1-gsm8k-t4/run1_gsm8k.json` (500 greedy
 completions, per-problem). Adapter: `results/run1-gsm8k-t4/adapter_model.safetensors`.

## Layout

```
src/reward.py      strict verifier reward + anti-hacking unit tests
src/prompts.py     THE single chat-template (train==eval, anti drift)
src/train_grpo.py  TRL GRPOTrainer wiring + entropy logging
src/eval.py        pass@1 / pass@k harness (baseline & checkpoints)
configs/           every hyperparameter, yaml
scripts/           cloud launch + ablation grid
results/           committed JSON results = the evidence
```

## Design decisions worth defending

- **math_verify, not string match** — `0.5` must equal `1/2`; graders that
  string-match train the model to imitate the answer key, not to do math.
- **Format bonus capped at 0.05** — `\boxed{}` alone can never outscore a
  correct unboxed answer (enforced by `tests/test_reward.py`).
- **One shared prompt formatter** — template drift between train and eval is
  the #1 silent failure in RLVR runs; here it is structurally impossible.
- **vLLM at 0.25 memory fraction** — rollouts and the training model share
  24 GB; this is the knob that prevents the classic sync-time OOM.

## Roadmap

1. L1 baseline → `results/baseline_gsm8k.json`
2. L2 first 500-step run, watch reward/KL/entropy
3. L3 full run + ablation grid
4. L4 entropy-collapse analysis (`analysis/` notebook, 1-page writeup)
5. L5 merge learnings into NVIDIA/NeMo-RL DAPO issues, publish model card
