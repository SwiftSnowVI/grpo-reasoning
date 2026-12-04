"""Evaluation harness: pass@1 (greedy) and pass@k on GSM8K / MATH.

Shared by the baseline (L1) and every checkpoint eval (L3), so the numbers
on your model card are directly comparable.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from prompts import extract_boxed, format_prompt
from verifier import parse, verify


def is_correct(completion: str, gold: str) -> bool:
    try:
        return bool(verify(parse(completion), parse(gold)))
    except Exception:
        return False


@torch.no_grad()
def evaluate(model_path: str, dataset: str = "openai/gsm8k", split: str = "test",
             limit: int = 500, k_samples: int = 1, temperature: float = 0.0,
             max_new_tokens: int = 512, batch_size: int = 16) -> dict:
    tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.float16, device_map="auto")
    model.eval()

    raw = load_dataset(dataset, "main" if "gsm8k" in dataset else None, split=split)
    if dataset == "openai/gsm8k":
        questions = [ex["question"] for ex in raw.select(range(limit))]
        golds = [ex["answer"].split("####")[-1].strip().replace(",", "") for ex in raw.select(range(limit))]
    else:  # MATH
        questions = [ex["problem"] for ex in raw.select(range(limit))]
        golds = [ex["solution"] for ex in raw.select(range(limit))]

    prompts = [format_prompt(q, tokenizer) for q in questions]
    n_correct = 0
    k_correct = 0
    records = []
    for start in tqdm(range(0, len(prompts), batch_size), desc="eval"):
        batch = prompts[start:start + batch_size]
        gold_batch = golds[start:start + batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True).to(model.device)
        do_sample = temperature > 0
        out = model.generate(
            **inputs, max_new_tokens=max_new_tokens,
            do_sample=do_sample, temperature=temperature if do_sample else None,
            top_p=0.95 if do_sample else None,
            num_return_sequences=k_samples if do_sample else 1)
        text_batch = tokenizer.batch_decode(out, skip_special_tokens=True)
        for gi, gold in enumerate(gold_batch):
            per_sample = text_batch[gi * (k_samples if do_sample else 1):(gi + 1) * (k_samples if do_sample else 1)]
            prompt_text = batch[gi]
            completions = [t[len(prompt_text):] if t.startswith(prompt_text) else t for t in per_sample]
            first = completions[0]
            n_correct += int(is_correct(first, gold))
            if any(is_correct(c, gold) for c in completions):
                k_correct += 1
            records.append({"question": questions[start + gi], "gold": gold,
                            "completion": first[:2000], "correct": bool(is_correct(first, gold))})

    n = len(golds)
    summary = {"model": model_path, "dataset": dataset, "split": split, "n": n,
               "pass@1": round(n_correct / n, 4)}
    if k_samples > 1:
        summary[f"pass@{k_samples}"] = round(k_correct / n, 4)
    return {**summary, "records": records}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", default="openai/gsm8k")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--k", type=int, default=1, help="samples per problem (pass@k)")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--out", default=None, help="write JSON results here")
    args = parser.parse_args()

    results = evaluate(args.model, args.dataset, args.split, args.limit,
                       args.k, args.temperature)
    summary = {k: v for k, v in results.items() if k != "records"}
    print(json.dumps(summary, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
