"""Push training checkpoints to a Kaggle Dataset so they survive session death.

Kaggle working dirs evaporate; Datasets persist. Run this cell periodically
(or schedule it) during long T4 runs.

Setup (once, in a separate browser tab):
  1. kaggle.com -> Settings -> API -> Create New Token (downloads kaggle.json)
  2. kaggle.com -> Datasets -> New Dataset -> make an EMPTY dataset titled
     'grpo-checkpoints' owned by you (SwiftSnowVI)
  3. Notebook: Add-ons -> Secrets -> add label KAGGLE_USERNAME (your kaggle
     username) and KAGGLE_KEY (the key from kaggle.json), attach both.

Usage in the training notebook (run every hour or so):
  from push_checkpoints import push_checkpoints
  push_checkpoints("grpo-reasoning/results/run1-gsm8k-t4")
"""
import json
import os
import subprocess
from pathlib import Path


def _setup_kaggle_creds():
    if os.environ.get("KAGGLE_KEY"):
        return
    from kaggle_secrets import UserSecretsClient
    sec = UserSecretsClient()
    os.environ["KAGGLE_USERNAME"] = sec.get_secret("KAGGLE_USERNAME")
    os.environ["KAGGLE_KEY"] = sec.get_secret("KAGGLE_KEY")


def push_checkpoints(checkpoint_dir: str, dataset_slug: str = "swiftnowvi/grpo-checkpoints",
                     keep_last: int = 2) -> bool:
    """Sync the newest N checkpoints into a persistent Kaggle Dataset.

    Returns True on success. Safe to call repeatedly - it replaces the
    dataset version with current checkpoint state.
    """
    _setup_kaggle_creds()
    src = Path(checkpoint_dir)
    if not src.exists():
        print(f"[push] no checkpoint dir at {src} - nothing to do")
        return False

    ckpts = sorted(
        [p for p in src.glob("checkpoint-*") if (p / "trainer_state.json").exists()],
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
    )
    if not ckpts:
        print("[push] no valid checkpoints found yet")
        return False

    latest = ckpts[-1]
    step = latest.name.split("-")[-1]
    print(f"[push] latest checkpoint: {latest.name} ({len(ckpts)} total)")

    # Build a clean staging dir: metadata + latest checkpoint only (size discipline)
    stage = Path("/tmp/ckpt_stage")
    subprocess.run(["rm", "-rf", str(stage)], check=True)
    stage.mkdir(parents=True)
    (stage / "run_info.json").write_text(json.dumps(
        {"latest_checkpoint": latest.name, "source": str(src)}, indent=2))
    subprocess.run(["cp", "-r", str(latest), str(stage / latest.name)], check=True)

    meta = {
        "title": "GRPO Checkpoints",
        "id": dataset_slug,
        "licenses": [{"name": "CC0-1.0"}],
    }
    (stage / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))

    r = subprocess.run(
        ["kaggle", "datasets", "version", "-p", str(stage),
         "-m", f"checkpoint step {step}", "--dir-mode", "zip"],
        capture_output=True, text=True)
    print(r.stdout[-800:] if r.stdout else "", r.stderr[-800:] if r.stderr else "")
    return r.returncode == 0


if __name__ == "__main__":
    import sys
    push_checkpoints(sys.argv[1] if len(sys.argv) > 1 else "results/run1-gsm8k-t4")
