"""Meng-style causal tracing on the subject-last token.

For each sampled fact:
    1. Clean forward pass. Logit of target_true at last position = L_clean.
       Also record each layer's hidden state at subject-last-token.
    2. Corrupt the subject token embeddings with Gaussian noise. New logit of
       target_true = L_corrupt.
    3. For each layer L, restore the clean subject-last-token hidden state at
       layer L in the corrupted run. Record the new target_true logit L_r(L).
       Recovery fraction at L = (L_r(L) - L_corrupt) / (L_clean - L_corrupt).

Averaging across facts, the peak-recovery layer is an independent estimator
of the subject-key layer identified by the sweep.

Output:
    results/causal_trace_<model>.json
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
from lab_core import load_model, _layer_module  # noqa: E402

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def slug(name: str) -> str:
    return name.replace("/", "_")


def subject_span(tokenizer, pre: str, subject: str) -> tuple[int, int]:
    """[start, end) token indices of the subject in tokenize(pre + subject)."""
    pre_ids = tokenizer(pre, add_special_tokens=False).input_ids
    all_ids = tokenizer(pre + subject, add_special_tokens=False).input_ids
    return len(pre_ids), len(all_ids)


def causal_trace_one(lm, fact: dict, noise_std: float) -> np.ndarray:
    tok = lm.tokenizer
    rr = fact["requested_rewrite"]
    pre, post = rr["prompt"].split("{}", 1)
    subject = rr["subject"]
    full = pre + subject + post
    target_str = " " + rr["target_true"]["str"]
    tgt_id = tok(target_str, add_special_tokens=False).input_ids[0]

    enc = tok(full, return_tensors="pt").to(lm.device)
    sub_prompt = pre + subject
    sub_last_pos = len(tok(sub_prompt).input_ids) - 1

    # ---- Clean pass: capture hidden at (layer, sub_last_pos) for each layer
    clean_hs: list[torch.Tensor | None] = [None] * lm.n_layers

    def make_cap(i):
        def hook(mod, inp, out):
            hs = out[0] if isinstance(out, tuple) else out
            clean_hs[i] = hs[0, sub_last_pos].detach().clone()
        return hook

    handles = [
        _layer_module(lm, i).register_forward_hook(make_cap(i))
        for i in range(lm.n_layers)
    ]
    with torch.no_grad():
        clean_out = lm.model(**enc)
    for h in handles:
        h.remove()
    L_clean = clean_out.logits[0, -1, tgt_id].item()

    # ---- Corrupt subject embeddings
    emb_layer = lm.model.get_input_embeddings()
    with torch.no_grad():
        emb = emb_layer(enc.input_ids)  # (1, T, D)
    start, end = subject_span(tok, pre, subject)
    with torch.no_grad():
        noise = torch.randn_like(emb[:, start:end]) * noise_std
        emb_corrupt = emb.clone()
        emb_corrupt[:, start:end] = emb_corrupt[:, start:end] + noise

    attn = enc.attention_mask
    with torch.no_grad():
        corr_out = lm.model(inputs_embeds=emb_corrupt, attention_mask=attn)
    L_corrupt = corr_out.logits[0, -1, tgt_id].item()

    gap = L_clean - L_corrupt
    restored = np.zeros(lm.n_layers)
    if gap <= 1e-6:
        return restored

    # ---- For each layer L, restore clean hidden at sub_last_pos
    for L in range(lm.n_layers):
        clean_vec = clean_hs[L]

        def restore_hook(mod, inp, out, _vec=clean_vec):
            hs = out[0] if isinstance(out, tuple) else out
            hs = hs.clone()
            hs[0, sub_last_pos] = _vec
            if isinstance(out, tuple):
                return (hs,) + out[1:]
            return hs

        h = _layer_module(lm, L).register_forward_hook(restore_hook)
        try:
            with torch.no_grad():
                rout = lm.model(
                    inputs_embeds=emb_corrupt, attention_mask=attn
                )
            L_r = rout.logits[0, -1, tgt_id].item()
        finally:
            h.remove()
        restored[L] = (L_r - L_corrupt) / gap
    return restored


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--n-facts", type=int, default=100)
    p.add_argument("--noise-std", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], default="fp32")
    args = p.parse_args()

    dtype = {"fp32": torch.float32, "fp16": torch.float16,
             "bf16": torch.bfloat16}[args.dtype]

    with open(DATA_DIR / "shared_facts.json") as f:
        shared_info = json.load(f)
    shared_ids = shared_info["shared"]
    with open(DATA_DIR / "counterfact.json") as f:
        facts = json.load(f)

    rng = np.random.default_rng(args.seed)
    k = min(args.n_facts, len(shared_ids))
    picks = [shared_ids[i] for i in rng.choice(len(shared_ids), k, replace=False)]

    print(f"Loading {args.model} ...")
    lm = load_model(args.model, dtype=dtype)

    all_recovery = np.full((len(picks), lm.n_layers), np.nan, dtype=np.float32)
    for i, fid in enumerate(tqdm(picks, desc="causal trace")):
        try:
            all_recovery[i] = causal_trace_one(lm, facts[fid], args.noise_std)
        except Exception as e:
            print(f"  skip fid={fid}: {e}")

    mean_recovery = np.nanmean(all_recovery, axis=0)
    peak_layer = int(np.argmax(mean_recovery))

    out_path = RESULTS_DIR / f"causal_trace_{slug(args.model)}.json"
    with open(out_path, "w") as f:
        json.dump(
            {
                "model": args.model,
                "n_layers": lm.n_layers,
                "n_facts": len(picks),
                "noise_std": args.noise_std,
                "mean_recovery_per_layer": [float(x) for x in mean_recovery],
                "peak_layer": peak_layer,
            },
            f,
            indent=2,
        )
    print(f"\nPeak layer: {peak_layer}")
    print(f"Mean recovery: {np.round(mean_recovery, 3).tolist()}")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
