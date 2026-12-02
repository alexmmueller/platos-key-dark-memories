# Plato's Key — Dark-Memories Mechanism Study

**Status:** Phase 0 (replication of Cheng/Liu/Yau/Ré 2026) in progress.
See [`PLAN.md`](PLAN.md) for the full research plan.

## Quick start

```bash
cd /Users/amm/oss/platos-key-dark-memories
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# One-time HuggingFace access for Llama-3.2-3B:
#   pip install huggingface_hub
#   huggingface-cli login       # paste token with gated-repo access
#   Also accept the license at https://huggingface.co/meta-llama/Llama-3.2-3B

# Run Phase 0 end-to-end (~2-3 hours on 32 GB M-series MPS, first run)
python scripts/run_phase0.py
```

Outputs land in `results/`:

- `sweep_Qwen_Qwen2.5-1.5B__meta-llama_Llama-3.2-3B.json` — 5×5 transfer
  accuracy grid
- `causal_trace_Qwen_Qwen2.5-1.5B.json` — Meng-style peak-recovery layer
- `causal_trace_meta-llama_Llama-3.2-3B.json` — same for recipient

## Replication target

Match the Plato's Key blog's reported median transfer accuracy of ~41% on
one cross-family base pair before extending to any dark-memories work.

## License

MIT.
