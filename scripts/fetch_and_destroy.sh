#!/usr/bin/env bash
# Run this on your Mac after Phase 0 finishes on Vast.ai.
# It pulls results back and destroys the instance.
#
# Usage:
#   bash scripts/fetch_and_destroy.sh
#
# Reads the instance ID from .vast_instance_id in the repo root.

set -euo pipefail
cd "$(dirname "$0")/.."
INSTANCE_ID=$(cat .vast_instance_id)

echo "=== Instance $INSTANCE_ID status ==="
vastai show instance "$INSTANCE_ID" || true
echo

SSH_HOST=$(vastai show instance "$INSTANCE_ID" --raw | python3 -c 'import sys,json; d=json.load(sys.stdin); print(d["ssh_host"])')
SSH_PORT=$(vastai show instance "$INSTANCE_ID" --raw | python3 -c 'import sys,json; d=json.load(sys.stdin); print(d["ssh_port"])')
STATUS=$(vastai show instance "$INSTANCE_ID" --raw | python3 -c 'import sys,json; d=json.load(sys.stdin); print(d.get("actual_status") or d.get("cur_state") or "unknown")')

echo "ssh host: $SSH_HOST  port: $SSH_PORT  status: $STATUS"
echo

# If the instance is "exited" / "stopped", bring it back up briefly so we can scp.
if [ "$STATUS" != "running" ]; then
    echo "Instance not running — bringing it up for fetch..."
    vastai start instance "$INSTANCE_ID"
    for i in {1..30}; do
        s=$(vastai show instance "$INSTANCE_ID" --raw | python3 -c 'import sys,json; d=json.load(sys.stdin); print(d.get("actual_status") or d.get("cur_state") or "unknown")')
        echo "  wait ($i): status=$s"
        [ "$s" = "running" ] && break
        sleep 5
    done
fi

echo "=== Fetching results ==="
mkdir -p vast_results
scp -i ~/.ssh/hermes_vastai -o StrictHostKeyChecking=no -P "$SSH_PORT" \
    -r "root@$SSH_HOST:/workspace/platos-key-dark-memories/results" \
    vast_results/ || true
scp -i ~/.ssh/hermes_vastai -o StrictHostKeyChecking=no -P "$SSH_PORT" \
    "root@$SSH_HOST:/workspace/phase0.log" \
    vast_results/ || true
scp -i ~/.ssh/hermes_vastai -o StrictHostKeyChecking=no -P "$SSH_PORT" \
    "root@$SSH_HOST:/workspace/vast_run.log" \
    vast_results/ || true
scp -i ~/.ssh/hermes_vastai -o StrictHostKeyChecking=no -P "$SSH_PORT" \
    -r "root@$SSH_HOST:/workspace/_status" \
    vast_results/ 2>/dev/null || true

echo
echo "=== What landed locally ==="
ls -la vast_results/
if [ -f vast_results/_status/phase0_exit_code ]; then
    echo "phase0 exit code: $(cat vast_results/_status/phase0_exit_code)"
fi
if [ -d vast_results/results ]; then
    echo
    echo "--- results/*.json ---"
    for f in vast_results/results/*.json; do
        echo "## $f"
        python3 -m json.tool < "$f" | head -40
        echo
    done
fi

echo
read -p "Destroy instance $INSTANCE_ID? (y/N) " ok
if [ "$ok" = "y" ] || [ "$ok" = "Y" ]; then
    vastai destroy instance "$INSTANCE_ID"
    rm -f .vast_instance_id
    echo "Destroyed."
else
    echo "Left the instance alive. Destroy later with:"
    echo "  vastai destroy instance $INSTANCE_ID"
fi
