#!/usr/bin/env bash
# Push grpo-reasoning to github.com/SwiftSnowVI/grpo-reasoning (public).
# Usage: TOKEN=github_pat_xxx bash scripts/push_github.sh
set -euo pipefail
: "${TOKEN:?export TOKEN=<your github personal access token>}"
cd "$(dirname "$0")/.."
git remote remove origin 2>/dev/null || true
git remote add origin "https://SwiftSnowVI:${TOKEN}@github.com/SwiftSnowVI/grpo-reasoning.git"
git push -u origin main
git remote set-url origin "https://github.com/SwiftSnowVI/grpo-reasoning.git"
echo "Pushed. Token scrubbed from the remote URL."
