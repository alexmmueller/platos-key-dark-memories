"""Filter CounterFact to facts both models answer top-1 correctly, then
precompute subject-last-token hidden states at every layer for each model.

Outputs:
    data/<donor_slug>_kept.json       indices into counterfact.json
    data/<recipient_slug>_kept.json   indices into counterfact.json
    data/shared_facts.json            {donor, recipient, shared: [idx,...]}
    data/hiddens/<donor_slug>_shared.npy        (N_shared, n_layers, d_donor)
    data/hiddens/<recipient_slug>_shared.npy    (N_shared, n_layers, d_recip)
"""
import argparse
import gc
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
    extract_hiddens_all_layers,
    load_model,
)

DATA_DIR = ROOT / "data"
HIDDEN_DIR = DATA_DIR / "hiddens"
HIDDEN_DIR.mkdir(parents=True, exist_ok=True)


def slug(name: str) -> str:
    return name.replace("/", "_")


def fact_prompts(record: dict) -> tuple[str, str]:
    """Return (subject_prompt, full_prompt).

    subject_prompt ends at the last token of the subject; used for extracting
    the subject-last-token hidden state.
    full_prompt includes the relation's trailing cue ('is', 'was', ...)
    and is used for greedy decoding to score correctness.
    """
    rr = record["requested_rewrite"]
    pre, post = rr["prompt"].split("{}", 1)
    subject_prompt = pre + rr["subject"]
    full_prompt = pre + rr["subject"] + post
    return subject_prompt, full_prompt


def check_fact_correct(lm, record: dict) -> bool:
    _, full_prompt = fact_prompts(record)
    target = record["requested_rewrite"]["target_true"]["str"]
    tok = lm.tokenizer
    enc = tok(full_prompt, return_tensors="pt").to(lm.device)
    with torch.no_grad():
        out = lm.model.generate(
            **enc,
            max_new_tokens=4,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
    generated = tok.decode(
        out[0, enc.input_ids.shape[1]:], skip_special_tokens=True
    )
    return answer_matches(generated, target)


def filter_model(lm, facts: list[dict], n_check: int | None) -> list[int]:
    n = n_check if n_check is not None else len(facts)
    kept: list[int] = []
    for i in tqdm(range(n), desc=f"filter {lm.name}"):
        try:
            if check_fact_correct(lm, facts[i]):
                kept.append(i)
        except Exception:
            continue
    return kept


def extract_all(lm, facts: list[dict], indices: list[int]) -> np.ndarray:
    H = np.zeros((len(indices), lm.n_layers, lm.hidden_dim), dtype=np.float32)
    bad = 0
    for row, idx in enumerate(tqdm(indices, desc=f"extract {lm.name}")):
        subject_prompt, _ = fact_prompts(facts[idx])
        try:
            H[row] = extract_hiddens_all_layers(
                lm, subject_prompt, token_idx=-1
            )
        except Exception:
            H[row] = np.nan
            bad += 1
    if bad:
        print(f"  extract: {bad}/{len(indices)} failed (left as NaN)")
    return H


def free_cuda_mps() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--donor", required=True)
    p.add_argument("--recipient", required=True)
    p.add_argument(
        "--n-check", type=int, default=None,
        help="Only check first N facts (debug / fast runs)"
    )
    p.add_argument(
        "--max-facts", type=int, default=5000,
        help="Cap shared facts after filter"
    )
    p.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], default="fp32")
    args = p.parse_args()

    dtype = {"fp32": torch.float32, "fp16": torch.float16,
             "bf16": torch.bfloat16}[args.dtype]

    with open(DATA_DIR / "counterfact.json") as f:
        facts = json.load(f)
    print(f"Loaded {len(facts)} CounterFact records")

    # ---- Donor: filter ----
    print("\n=== Filtering donor ===")
    lm_d = load_model(args.donor, dtype=dtype)
    kept_d = filter_model(lm_d, facts, n_check=args.n_check)
    print(f"Donor kept: {len(kept_d)} / {args.n_check or len(facts)}")
    with open(DATA_DIR / f"{slug(args.donor)}_kept.json", "w") as f:
        json.dump(kept_d, f)
    del lm_d
    free_cuda_mps()

    # ---- Recipient: filter ----
    print("\n=== Filtering recipient ===")
    lm_r = load_model(args.recipient, dtype=dtype)
    kept_r = filter_model(lm_r, facts, n_check=args.n_check)
    print(f"Recipient kept: {len(kept_r)} / {args.n_check or len(facts)}")
    with open(DATA_DIR / f"{slug(args.recipient)}_kept.json", "w") as f:
        json.dump(kept_r, f)
    del lm_r
    free_cuda_mps()

    # ---- Intersection ----
    shared = sorted(set(kept_d) & set(kept_r))[: args.max_facts]
    print(f"\nShared facts: {len(shared)}")
    with open(DATA_DIR / "shared_facts.json", "w") as f:
        json.dump(
            {
                "donor": args.donor,
                "recipient": args.recipient,
                "shared": shared,
            },
            f,
        )

    # ---- Donor: extract hiddens for shared ----
    print("\n=== Extract donor hiddens (all layers) ===")
    lm_d = load_model(args.donor, dtype=dtype)
    H_d = extract_all(lm_d, facts, shared)
    np.save(HIDDEN_DIR / f"{slug(args.donor)}_shared.npy", H_d)
    print(f"Saved {H_d.shape} donor hiddens")
    del lm_d
    free_cuda_mps()

    # ---- Recipient: extract hiddens for shared ----
    print("\n=== Extract recipient hiddens (all layers) ===")
    lm_r = load_model(args.recipient, dtype=dtype)
    H_r = extract_all(lm_r, facts, shared)
    np.save(HIDDEN_DIR / f"{slug(args.recipient)}_shared.npy", H_r)
    print(f"Saved {H_r.shape} recipient hiddens")


if __name__ == "__main__":
    main()
