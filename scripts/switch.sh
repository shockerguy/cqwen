#!/usr/bin/env bash
# Switch the active weight profile and restart the service.
#
#   scripts/switch.sh awq
#   scripts/switch.sh fp8
#
# Rewrites QWEN_PROFILE in config.env, restarts qwen-vllm, and waits until the
# endpoint actually answers. Loading 35 GB of weights plus CUDA graph capture
# takes a few minutes, so "restarted" is not the same as "ready" -- this waits
# for ready.
set -euo pipefail

CQ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROFILE="${1:-}"

if [[ -z "$PROFILE" ]]; then
    echo "usage: switch.sh <profile>" >&2
    echo "available:" >&2
    for f in "$CQ_ROOT"/scripts/profiles/*.env; do
        echo "  $(basename "$f" .env)" >&2
    done
    exit 1
fi

PROFILE_FILE="$CQ_ROOT/scripts/profiles/${PROFILE}.env"
[[ -f "$PROFILE_FILE" ]] || { echo "no such profile: $PROFILE" >&2; exit 1; }

sed -i "s/^QWEN_PROFILE=.*/QWEN_PROFILE=${PROFILE}/" "$CQ_ROOT/config.env"
echo "config.env -> QWEN_PROFILE=$PROFILE"

source "$CQ_ROOT/config.env"

if systemctl list-unit-files qwen-vllm.service &>/dev/null; then
    sudo systemctl restart qwen-vllm
    echo "restarting qwen-vllm ..."
else
    echo "qwen-vllm.service not installed; start scripts/serve.sh yourself" >&2
    exit 1
fi

# vLLM answers /v1/models only once the engine is fully initialized.
URL="http://${QWEN_HOST}:${QWEN_PORT}/v1/models"
for _ in $(seq 1 120); do
    if curl -sf -m 3 "$URL" >/dev/null 2>&1; then
        echo "ready: $(curl -sf "$URL" | python3 -c 'import json,sys; d=json.load(sys.stdin)["data"][0]; print(d["id"], "<-", d["root"])')"
        exit 0
    fi
    if ! systemctl is-active --quiet qwen-vllm; then
        echo "service died during startup; journalctl -u qwen-vllm -n 50" >&2
        exit 1
    fi
    sleep 10
done

echo "timed out waiting for $URL" >&2
exit 1
