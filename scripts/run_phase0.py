"""Orchestrator for Phase 0: fetch -> filter+extract -> sweep -> causal trace.

Run this with the venv active:
    python scripts/run_phase0.py
or override models:
    python scripts/run_phase0.py \
        --donor Qwen/Qwen2.5-1.5B \
        --recipient meta-llama/Llama-3.2-3B
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_env_file(path: Path) -> None:
    """Read KEY=VALUE lines from path and inject into os.environ (no overwrite)."""
    if not path.exists():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


# Pull HF_TOKEN etc. from the Hermes-managed env file, if present.
load_env_file(Path.home() / ".hermes" / ".env")
load_env_file(ROOT / ".env")


def step(label: str, cmd: list[str]) -> None:
    print(f"\n{'=' * 60}\n{label}\n{'=' * 60}")
    proc = subprocess.run(cmd, cwd=ROOT)
    if proc.returncode != 0:
        print(f"FAILED at step: {label}")
        sys.exit(proc.returncode)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--donor", default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--recipient", default="meta-llama/Llama-3.2-3B")
    p.add_argument("--n-check", type=int, default=5000,
                   help="How many CounterFact records to filter through")
    p.add_argument("--max-facts", type=int, default=3000,
                   help="Cap shared facts after filter")
    p.add_argument("--n-train", type=int, default=1500)
    p.add_argument("--n-test", type=int, default=200)
    p.add_argument("--n-trace", type=int, default=100)
    args = p.parse_args()

    PY = sys.executable

    step("1. Fetch CounterFact",
         [PY, "scripts/fetch_counterfact.py"])

    step(
        "2. Filter + extract hiddens",
        [
            PY, "scripts/filter_and_extract.py",
            "--donor", args.donor,
            "--recipient", args.recipient,
            "--n-check", str(args.n_check),
            "--max-facts", str(args.max_facts),
        ],
    )

    step(
        "3. Procrustes layer sweep",
        [
            PY, "scripts/fit_and_sweep.py",
            "--donor", args.donor,
            "--recipient", args.recipient,
            "--n-train", str(args.n_train),
            "--n-test", str(args.n_test),
        ],
    )

    step(
        "4. Causal trace (donor)",
        [
            PY, "scripts/causal_trace.py",
            "--model", args.donor,
            "--n-facts", str(args.n_trace),
        ],
    )

    step(
        "5. Causal trace (recipient)",
        [
            PY, "scripts/causal_trace.py",
            "--model", args.recipient,
            "--n-facts", str(args.n_trace),
        ],
    )

    print(
        "\nPhase 0 complete. Check results/sweep_*.json for the transfer "
        "accuracy grid and results/causal_trace_*.json for peak layers."
    )


if __name__ == "__main__":
    main()
