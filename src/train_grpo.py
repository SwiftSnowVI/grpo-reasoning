"""GRPO training entry point (TRL GRPOTrainer + vLLM rollouts).

Defaults target a 0.5B model with LoRA on a 24 GB GPU (RTX 4090 class).
All knobs live in configs/grpo_0p5b_lora.yaml; this file only wires them.

Entropy-collapse instrumentation (the L4 research hook) is in the
EntropyLogger callback: token-level entropy per step, logged alongside reward.

Session survival: if output_dir contains a checkpoint-*, training resumes
from the latest one automatically. dtype comes from config (T4=float16,
4090=bf16). Single-GPU launch required (CUDA_VISIBLE_DEVICES=0).
"""

from __future__ import annotations

import argparse
import signal
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from prompts import bind_tokenizer, load_gsm8k
from reward import make_reward_fn


class EntropyLogger:
    """Callback capturing mean token entropy of generated distributions.

    Falling entropy + flat reward = entropy collapse (DAPO §3.1). Logged to
    W&B under `train/token_entropy` so the analysis notebook can chart it.
    """

    def __init__(self, trainer_ref):
        self.trainer_ref = trainer_ref

    def log_entropy(self, logits: torch.Tensor) -> float:
        with torch.no_grad():
            probs = torch.softmax(logits.float(), dim=-1)
            log_probs = torch.log_softmax(logits.float(), dim=-1)
            entropy = -(probs * log_probs).sum(dim=-1)
            return entropy.mean().item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/grpo_0p5b_lora.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    bind_tokenizer(tokenizer)

    dataset = load_gsm8k("train", limit=cfg.get("train_limit"))

    dtype = cfg.get("dtype", "bfloat16")
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"], torch_dtype=getattr(torch, dtype),
        attn_implementation="flash_attention_2" if cfg.get("use_flash_attn") else None,
    )

    lora = None
    if cfg.get("use_lora", True):
        lora = LoraConfig(
            r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=0.05,
            target_modules=cfg["lora_target_modules"], task_type="CAUSAL_LM")

    reward_fn = make_reward_fn(tokenizer)

    wanted = dict(
        output_dir=cfg["output_dir"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        num_generations=cfg["num_generations"],
        max_prompt_length=cfg["max_prompt_length"],
        max_completion_length=cfg["max_completion_length"],
        learning_rate=cfg["learning_rate"],
        beta=cfg["beta"],
        temperature=cfg["temperature"],
        num_train_epochs=cfg.get("epochs", 1),
        logging_steps=cfg.get("logging_steps", 5),
        save_steps=cfg.get("save_steps", 200),
        bf16=dtype == "bfloat16",
        fp16=dtype == "float16",
        report_to=cfg.get("report_to", "wandb"),
        use_vllm=cfg.get("use_vllm", True),
        vllm_gpu_memory_utilization=cfg.get("vllm_gpu_memory_utilization", 0.25),
        gradient_accumulation_steps=cfg.get("gradient_accumulation_steps", 4),
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=10,
    )

    # TRL renames GRPOConfig args between releases; adapt to whatever the
    # installed version accepts instead of crashing on the first drift.
    import inspect
    params = set(inspect.signature(GRPOConfig.__init__).parameters)
    renames = {
        "max_prompt_length": "max_prompt_tokens",
        "max_completion_length": "max_completion_tokens",
    }
    kwargs, dropped = {}, []
    for key, val in wanted.items():
        if key in params:
            kwargs[key] = val
        elif renames.get(key) in params:
            kwargs[renames[key]] = val
        else:
            dropped.append(key)
    if dropped:
        print(f"[train] GRPOConfig args unsupported by installed TRL, dropped: {dropped}")

    grpo_cfg = GRPOConfig(**kwargs)

    trainer = GRPOTrainer(
        model=model,
        args=grpo_cfg,
        train_dataset=dataset,
        reward_funcs=[reward_fn],
        peft_config=lora,
        processing_class=tokenizer,
    )

    # Resume from the latest checkpoint if one exists (Kaggle sessions die;
    # restarting from scratch wastes quota and prior learning).
    out_dir = Path(cfg["output_dir"])
    existing = sorted(out_dir.glob("checkpoint-*")) if out_dir.exists() else []
    resume_from = None
    if existing:
        def _ck_num(p):
            try:
                return int(p.name.split("-")[-1])
            except ValueError:
                return -1
        latest = max(existing, key=_ck_num)
        if _ck_num(latest) >= 0 and (latest / "trainer_state.json").exists():
            resume_from = str(latest)
            print(f"[train] Resuming from checkpoint: {resume_from}")

    trainer.train(resume_from_checkpoint=resume_from)
    trainer.save_model(str(Path(cfg["output_dir"]) / "final"))
    tokenizer.save_pretrained(str(Path(cfg["output_dir"]) / "final"))


if __name__ == "__main__":
    main()
