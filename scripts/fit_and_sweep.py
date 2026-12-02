"""Procrustes layer sweep + transfer accuracy scoring.

Loads cached per-layer hidden states (from filter_and_extract.py), fits a
closed-form orthogonal Procrustes + global scale at each (L_donor, L_recip)
cell in a sweep window, then measures transfer accuracy by patching the
recipient model's forward pass.

Writes:
    results/sweep_<donor>__<recipient>.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lab_core import (  # noqa: E402
    answer_matches,
    fit_procrustes,
    generate_with_patch,
    load_model,
)

DATA_DIR = ROOT / "data"
HIDDEN_DIR = DATA_DIR / "hiddens"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def slug(name: str) -> str:
    return name.replace("/", "_")


def subject_last_token_pos(tokenizer, pre: str, subject: str) -> int:
    """Index of the subject's last token in the tokenization of (pre+subject+post).

    Because (pre+subject) is a prefix of (pre+subject+post) in text, the
    subject's last token position equals (len(tokenize(pre+subject)) - 1)
    for tokenizers that are prefix-consistent (Llama/Qwen BPE: yes)."""
    ids = tokenizer(pre + subject).input_ids
    return len(ids) - 1


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--donor", required=True)
    p.add_argument("--recipient", required=True)
    p.add_argument(
        "--layers-donor", type=int, nargs="+", default=None,
        help="Donor layers to try. Default: 5 around n/2."
    )
    p.add_argument(
        "--layers-recipient", type=int, nargs="+", default=None,
        help="Recipient layers to try. Default: 5 around n/2."
    )
    p.add_argument("--n-train", type=int, default=1500)
    p.add_argument("--n-test", type=int, default=200)
    p.add_argument(
        "--K", type=int, default=None,
        help="PC rank for Procrustes. Default: min(d_donor, d_recip)."
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], default="fp32")
    args = p.parse_args()

    dtype = {"fp32": torch.float32, "fp16": torch.float16,
             "bf16": torch.bfloat16}[args.dtype]

    with open(DATA_DIR / "shared_facts.json") as f:
        shared_info = json.load(f)
    shared_ids: list[int] = shared_info["shared"]
    N = len(shared_ids)
    print(f"Shared facts: {N}")

    with open(DATA_DIR / "counterfact.json") as f:
        facts = json.load(f)

    H_d = np.load(HIDDEN_DIR / f"{slug(args.donor)}_shared.npy")
    H_r = np.load(HIDDEN_DIR / f"{slug(args.recipient)}_shared.npy")
    print(f"Donor hiddens: {H_d.shape}   Recipient hiddens: {H_r.shape}")
    n_layers_d = H_d.shape[1]
    n_layers_r = H_r.shape[1]

    if args.layers_donor is None:
        c = n_layers_d // 2
        args.layers_donor = list(range(max(0, c - 2), min(n_layers_d, c + 3)))
    if args.layers_recipient is None:
        c = n_layers_r // 2
        args.layers_recipient = list(range(max(0, c - 2), min(n_layers_r, c + 3)))
    print(f"Sweep: donor {args.layers_donor} × recipient {args.layers_recipient}")

    # Train / test split on the shared-fact axis.
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(N)
    n_train = min(args.n_train, N - args.n_test)
    train_idx = perm[:n_train]
    test_idx = perm[n_train: n_train + args.n_test]
    print(f"Train: {len(train_idx)}   Test pairs: {len(test_idx)}")

    # Test pairs: fact A supplies the donor state; fact B supplies recipient
    # prompt. Cyclic pairing ensures A != B for every test item.
    swap_pairs = [
        (int(test_idx[i]), int(test_idx[(i + 1) % len(test_idx)]))
        for i in range(len(test_idx))
    ]

    print("\nLoading recipient model (patched inference)...")
    lm_r = load_model(args.recipient, dtype=dtype)

    grid: dict = {}
    for L_d in args.layers_donor:
        for L_r in args.layers_recipient:
            fit = fit_procrustes(
                H_d[train_idx, L_d],
                H_r[train_idx, L_r],
                K=args.K,
            )
            hits = 0
            skipped = 0
            for (idx_a, idx_b) in tqdm(
                swap_pairs,
                desc=f"  L_d={L_d} L_r={L_r}",
                leave=False,
            ):
                fact_a = facts[shared_ids[idx_a]]
                fact_b = facts[shared_ids[idx_b]]
                target_a = fact_a["requested_rewrite"]["target_true"]["str"]

                h_d = H_d[idx_a, L_d]
                if not np.isfinite(h_d).all():
                    skipped += 1
                    continue
                h_r_patch = fit.apply(h_d)

                rr_b = fact_b["requested_rewrite"]
                pre_b, post_b = rr_b["prompt"].split("{}", 1)
                subject_b = rr_b["subject"]
                full_prompt_b = pre_b + subject_b + post_b
                try:
                    sub_pos = subject_last_token_pos(
                        lm_r.tokenizer, pre_b, subject_b
                    )
                    out = generate_with_patch(
                        lm_r, full_prompt_b, L_r, h_r_patch,
                        patch_token_idx=sub_pos, max_new_tokens=4,
                    )
                    if answer_matches(out, target_a):
                        hits += 1
                except Exception:
                    skipped += 1

            n_eval = len(swap_pairs) - skipped
            acc = hits / max(1, n_eval)
            grid[f"{L_d},{L_r}"] = {
                "acc": acc,
                "hits": hits,
                "n_eval": n_eval,
                "skipped": skipped,
                "K": fit.K,
            }
            print(
                f"  L_d={L_d:>2} L_r={L_r:>2} -> "
                f"acc={acc:.3f} ({hits}/{n_eval}, skip={skipped})"
            )

    out_path = (
        RESULTS_DIR
        / f"sweep_{slug(args.donor)}__{slug(args.recipient)}.json"
    )
    with open(out_path, "w") as f:
        json.dump(
            {
                "donor": args.donor,
                "recipient": args.recipient,
                "n_train": n_train,
                "n_test": len(swap_pairs),
                "K": args.K,
                "grid": grid,
            },
            f,
            indent=2,
        )
    best = max(grid.items(), key=lambda kv: kv[1]["acc"])
    print(f"\nBest cell: {best[0]}  acc={best[1]['acc']:.3f}")
    print(f"Saved sweep to {out_path}")


if __name__ == "__main__":
    main()
