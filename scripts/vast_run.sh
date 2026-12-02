#!/usr/bin/env bash
# Runs Phase 0 on a Vast.ai GPU instance, then powers off the container so the
# GPU billing stops. Results stay on the instance's disk; fetch via scp from
# the launching machine. Expects:
#   HF_TOKEN   (env)  — HuggingFace read token
#
# Exit with a non-zero code if anything fails before poweroff — Vast will leave
# the instance running so you can SSH in and diagnose.
set -euo pipefail
exec > >(tee -a /workspace/vast_run.log) 2>&1
echo "[vast_run] $(date -u +%FT%TZ) starting"

cd /workspace

# 1. Clone repo (public, no auth needed)
if [ ! -d platos-key-dark-memories ]; then
    git clone --depth=1 https://github.com/alexmmueller/platos-key-dark-memories.git
fi
cd platos-key-dark-memories

# 2. Python env: the pytorch base image already has torch.
#    Install transformers + friends with a constraints file that pins torch
#    (so pip won't replace it with a newer CUDA-13 build) but otherwise lets
#    pip resolve a mutually-consistent set of versions.
TORCH_VER=$(python -c "import torch; print(torch.__version__.split('+')[0])")
cat > /tmp/constraints.txt <<EOF
torch==${TORCH_VER}
EOF
echo "constraints.txt: $(cat /tmp/constraints.txt)"
pip install --no-cache-dir -q -c /tmp/constraints.txt \
    "transformers>=4.46,<5" \
    "datasets>=3.0" \
    "huggingface_hub>=0.26,<1.0" \
    "accelerate>=1.0" \
    "safetensors>=0.4" \
    "scipy" "tqdm" "sentencepiece"

# 3. HF token is passed via vast --env; huggingface_hub picks it up from env.
if [ -z "${HF_TOKEN:-}" ]; then
    echo "[vast_run] ERROR: HF_TOKEN not set. Aborting before download."
    exit 2
fi
export HUGGINGFACE_HUB_TOKEN="$HF_TOKEN"

# 4. CUDA sanity
python - <<'PY'
import torch
print("torch", torch.__version__, "cuda?", torch.cuda.is_available(),
      "device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
PY

# 5. Run Phase 0 end-to-end
python scripts/run_phase0.py 2>&1 | tee /workspace/phase0.log
RC=${PIPESTATUS[0]}

# 6. Status marker on the instance's disk
echo "[vast_run] phase0 exit code: $RC"
mkdir -p /workspace/_status
cp -r results /workspace/_status/ 2>/dev/null || true
du -sh results data/hiddens 2>/dev/null || true
echo "$RC" > /workspace/_status/phase0_exit_code
date -u +%FT%TZ > /workspace/_status/phase0_finished_at

if [ "$RC" -ne 0 ]; then
    echo "[vast_run] Phase 0 failed (rc=$RC) — leaving instance running for diagnosis."
    exit "$RC"
fi

# 7. Clean the HF cache to make scp faster (optional; keep weights if you want)
# rm -rf /root/.cache/huggingface/hub/models-* || true

# 8. Power off so GPU billing stops. Instance stays (minimal storage cost)
#    until you fetch and destroy.
echo "[vast_run] Phase 0 OK — powering off the container."
sync
sleep 5
sudo poweroff || poweroff || shutdown -h now
