#!/usr/bin/env bash
# Ablation grid (L3). Each cell writes its own results file.
# Run overnight on the GPU box; ~2-4 h per cell at 500-step budget.
set -euo pipefail

BASE=configs/grpo_0p5b_lora.yaml

run_cell () {  # $1 = yaml override "key: value", $2 = label
  echo "== ablation cell: $2 =="
  python - "$1" "$2" <<'PY'
import sys, subprocess, tempfile, pathlib, yaml
override, label = sys.argv[1], sys.argv[2]
key, value = [s.strip() for s in override.split(":", 1)]
cfg = yaml.safe_load(pathlib.Path("configs/grpo_0p5b_lora.yaml").read_text())
cfg[key] = yaml.safe_load(value)
cfg["output_dir"] = f"results/ablate-{label}"
tmp = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
yaml.safe_dump(cfg, tmp)
tmp.close()
subprocess.run(["python", "src/train_grpo.py", "--config", tmp.name], check=True)
subprocess.run(["python", "src/eval.py", "--model", cfg["output_dir"] + "/final",
                "--limit", "500", "--out", f"results/ablate-{label}.json"], check=True)
PY
}

run_cell "num_generations: 4"   "group4"
run_cell "num_generations: 16"  "group16"
run_cell "beta: 0.0"            "kl0"
run_cell "beta: 0.1"            "kl0p1"
run_cell "temperature: 0.7"     "temp07"

python - <<'PY'
import json, pathlib
rows = [("baseline", "results/baseline_gsm8k.json"), ("main run", "results/run1_gsm8k.json")]
rows += [("ablate-" + p.stem.split("-")[-1], str(p)) for p in pathlib.Path("results").glob("ablate-*.json")]
print(f"{'run':<16} pass@1")
for name, path in rows:
    if pathlib.Path(path).exists():
        print(f"{name:<16} {json.loads(pathlib.Path(path).read_text())['pass@1']:.4f}")
PY
