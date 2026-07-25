#!/usr/bin/env bash
set -euo pipefail
source /opt/pytorch/bin/activate
export HF_HUB_ENABLE_HF_TRANSFER=0
echo "=== $(date) FP8 start ==="
hf download Qwen/Qwen3.6-35B-A3B-FP8
echo "=== $(date) FP8 done, AWQ start ==="
hf download cyankiwi/Qwen3.6-35B-A3B-AWQ-4bit
echo "=== $(date) ALL DONE ==="
df -h / | tail -1
