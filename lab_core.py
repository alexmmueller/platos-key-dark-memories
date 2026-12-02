"""
lab_core.py — Procrustes fit + model hooks for Plato's Key replication.

Core math:
    Given donor hidden states H_d (N, D_d) and recipient H_r (N, D_r) at the
    subject-last token, PCA-project each side to K = min(D_d, D_r) dims, then
    fit an orthogonal R (K x K) and a scalar global scale s such that for a
    new donor vector h_d the patched recipient vector is
        h_r_hat = mu_r + s * (((h_d - mu_d) @ P_d) @ R) @ P_r^T
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


# --------------------------------------------------------------------------- #
# Device
# --------------------------------------------------------------------------- #

def best_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


# --------------------------------------------------------------------------- #
# Procrustes
# --------------------------------------------------------------------------- #

@dataclass
class ProcrustesFit:
    """Orthogonal Procrustes map from donor to recipient hidden space."""
    mu_donor: np.ndarray        # (D_d,)
    mu_recipient: np.ndarray    # (D_r,)
    P_donor: np.ndarray         # (D_d, K): donor PC basis
    P_recipient: np.ndarray     # (D_r, K): recipient PC basis
    R: np.ndarray               # (K, K): orthogonal
    scale: float
    K: int
    D_donor: int
    D_recipient: int

    def apply(self, h_donor: np.ndarray) -> np.ndarray:
        """Map a donor hidden vector (or batch) into recipient space."""
        hc = h_donor - self.mu_donor
        z_d = hc @ self.P_donor               # (..., K)
        z_r = self.scale * (z_d @ self.R)     # (..., K)
        return z_r @ self.P_recipient.T + self.mu_recipient

    def save(self, path: str | Path) -> None:
        path = Path(path)
        np.savez_compressed(
            path,
            mu_donor=self.mu_donor,
            mu_recipient=self.mu_recipient,
            P_donor=self.P_donor,
            P_recipient=self.P_recipient,
            R=self.R,
            scale=np.array(self.scale),
            K=np.array(self.K),
            D_donor=np.array(self.D_donor),
            D_recipient=np.array(self.D_recipient),
        )

    @classmethod
    def load(cls, path: str | Path) -> "ProcrustesFit":
        z = np.load(path)
        return cls(
            mu_donor=z["mu_donor"],
            mu_recipient=z["mu_recipient"],
            P_donor=z["P_donor"],
            P_recipient=z["P_recipient"],
            R=z["R"],
            scale=float(z["scale"]),
            K=int(z["K"]),
            D_donor=int(z["D_donor"]),
            D_recipient=int(z["D_recipient"]),
        )


def fit_procrustes(
    H_donor: np.ndarray,
    H_recipient: np.ndarray,
    K: int | None = None,
) -> ProcrustesFit:
    """
    PCA-reduce both sides to K, then fit orthogonal R (K x K) and scalar scale.
    K defaults to min(D_donor, D_recipient) -> "full" rotation.
    """
    assert H_donor.shape[0] == H_recipient.shape[0], "Need paired rows"
    N, D_d = H_donor.shape
    _, D_r = H_recipient.shape
    if K is None:
        K = min(D_d, D_r)
    assert K <= min(D_d, D_r), f"K={K} exceeds min dim {min(D_d, D_r)}"

    mu_d = H_donor.mean(axis=0)
    mu_r = H_recipient.mean(axis=0)
    Hd = (H_donor - mu_d).astype(np.float32)
    Hr = (H_recipient - mu_r).astype(np.float32)

    # PCA via SVD: Hd = U S V^T, right singular vectors V are PC directions.
    _, _, Vdt = np.linalg.svd(Hd, full_matrices=False)
    P_d = Vdt[:K].T  # (D_d, K)
    _, _, Vrt = np.linalg.svd(Hr, full_matrices=False)
    P_r = Vrt[:K].T  # (D_r, K)

    Zd = Hd @ P_d  # (N, K)
    Zr = Hr @ P_r  # (N, K)

    # Orthogonal Procrustes in K-space: minimize ||Zr - Zd R||_F  s.t. R^T R = I.
    M = Zd.T @ Zr                          # (K, K)
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    R = U @ Vt                             # (K, K)

    # Global scalar: equalize RMS magnitudes after rotation.
    scale = float(np.linalg.norm(Zr) / (np.linalg.norm(Zd @ R) + 1e-12))

    return ProcrustesFit(
        mu_donor=mu_d, mu_recipient=mu_r,
        P_donor=P_d, P_recipient=P_r,
        R=R, scale=scale, K=K,
        D_donor=D_d, D_recipient=D_r,
    )


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #

@dataclass
class LoadedModel:
    name: str
    tokenizer: object
    model: object
    n_layers: int
    hidden_dim: int
    device: str
    dtype: torch.dtype


def load_model(name: str, device: str | None = None,
               dtype: torch.dtype = torch.float32) -> LoadedModel:
    """Load an HF causal LM with its tokenizer, placed on device."""
    device = device or best_device()
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        name, torch_dtype=dtype, trust_remote_code=True
    )
    model.eval().to(device)
    cfg = model.config
    # HF naming varies — try the common ones.
    n_layers = getattr(cfg, "num_hidden_layers", None) or getattr(cfg, "n_layer")
    hidden_dim = getattr(cfg, "hidden_size", None) or getattr(cfg, "n_embd")
    return LoadedModel(
        name=name, tokenizer=tok, model=model,
        n_layers=n_layers, hidden_dim=hidden_dim,
        device=device, dtype=dtype,
    )


def _layer_module(lm: LoadedModel, layer_idx: int):
    """Return the transformer block at index layer_idx.

    Works for Llama/Qwen2/Gemma-style HF models. Raise if the attribute path
    isn't recognized."""
    m = lm.model
    # Common paths:
    for path in [
        ("model", "layers"),       # Llama, Qwen2, Mistral, Gemma2
        ("transformer", "h"),      # GPT-2 / OPT style
        ("gpt_neox", "layers"),    # NeoX
    ]:
        obj = m
        ok = True
        for p in path:
            if hasattr(obj, p):
                obj = getattr(obj, p)
            else:
                ok = False
                break
        if ok:
            return obj[layer_idx]
    raise AttributeError(
        f"Cannot find transformer blocks in model {lm.name} "
        f"(expected model.model.layers or model.transformer.h)"
    )


# --------------------------------------------------------------------------- #
# Extraction and patching hooks
# --------------------------------------------------------------------------- #

class _Capture:
    def __init__(self):
        self.out = None

    def __call__(self, module, inputs, output):
        # Llama-style blocks return a tuple (hidden_state, ...)
        hs = output[0] if isinstance(output, tuple) else output
        # Clone so detach can happen after the hook returns.
        self.out = hs.detach()


def extract_hidden_at(
    lm: LoadedModel,
    prompt: str,
    layer_idx: int,
    token_idx: int = -1,
) -> np.ndarray:
    """
    Run a forward pass on prompt and return the hidden state at (layer_idx,
    token_idx) as a numpy vector of shape (hidden_dim,).

    token_idx = -1 means "the last token of the tokenized prompt". For the
    subject-last-token convention used by Meng et al. and the Plato's Key
    post, construct prompt such that the subject ends at the final token
    (e.g., "The capital of France", not "The capital of France is").
    """
    tok = lm.tokenizer
    enc = tok(prompt, return_tensors="pt").to(lm.device)
    layer = _layer_module(lm, layer_idx)
    cap = _Capture()
    h = layer.register_forward_hook(cap)
    try:
        with torch.no_grad():
            _ = lm.model(**enc)
    finally:
        h.remove()
    assert cap.out is not None
    hs = cap.out  # (1, T, D)
    T = hs.shape[1]
    idx = token_idx if token_idx >= 0 else T + token_idx
    return hs[0, idx].to(torch.float32).cpu().numpy()


def extract_hiddens_all_layers(
    lm: LoadedModel,
    prompt: str,
    token_idx: int = -1,
) -> np.ndarray:
    """Return (n_layers, hidden_dim) stack of hiddens at token_idx."""
    tok = lm.tokenizer
    enc = tok(prompt, return_tensors="pt").to(lm.device)
    caps = [_Capture() for _ in range(lm.n_layers)]
    handles = [
        _layer_module(lm, i).register_forward_hook(caps[i])
        for i in range(lm.n_layers)
    ]
    try:
        with torch.no_grad():
            _ = lm.model(**enc)
    finally:
        for h in handles:
            h.remove()
    T = caps[0].out.shape[1]
    idx = token_idx if token_idx >= 0 else T + token_idx
    out = np.stack([
        c.out[0, idx].to(torch.float32).cpu().numpy() for c in caps
    ])
    return out  # (n_layers, D)


def generate_with_patch(
    lm: LoadedModel,
    prompt: str,
    patch_layer: int,
    patch_vec: np.ndarray,
    patch_token_idx: int = -1,
    max_new_tokens: int = 5,
) -> str:
    """
    Greedy-decode max_new_tokens from prompt, with hidden state at
    (patch_layer, patch_token_idx) replaced by patch_vec on the first forward
    pass (which is the prefill — the subsequent tokens are ordinary decoding).

    For single-token answer scoring, max_new_tokens=5 is plenty. The caller
    scores against the expected answer string.
    """
    tok = lm.tokenizer
    enc = tok(prompt, return_tensors="pt").to(lm.device)
    T_prompt = enc.input_ids.shape[1]
    idx = patch_token_idx if patch_token_idx >= 0 else T_prompt + patch_token_idx
    patch_t = torch.from_numpy(patch_vec.astype(np.float32)).to(lm.device).to(lm.dtype)

    first_pass = {"done": False}

    def hook(module, inputs, output):
        if first_pass["done"]:
            return output
        first_pass["done"] = True
        hs = output[0] if isinstance(output, tuple) else output
        hs = hs.clone()
        hs[0, idx] = patch_t
        if isinstance(output, tuple):
            return (hs,) + output[1:]
        return hs

    layer = _layer_module(lm, patch_layer)
    h = layer.register_forward_hook(hook)
    try:
        with torch.no_grad():
            out = lm.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=1.0,
                pad_token_id=tok.pad_token_id,
            )
    finally:
        h.remove()
    new_tokens = out[0, T_prompt:]
    return tok.decode(new_tokens, skip_special_tokens=True)


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #

def answer_matches(generated: str, target: str) -> bool:
    """Loose single-token match: target appears as the first non-whitespace
    answer token prefix in generated. Used for CounterFact-style evaluation
    where target is a single word like 'Paris'."""
    g = generated.strip().lower()
    t = target.strip().lower()
    if not g or not t:
        return False
    # Compare first "word" of generation to target.
    first = g.split()[0]
    # Strip trailing punctuation.
    first = first.rstrip(".,;:!?")
    return first == t or first.startswith(t) or t.startswith(first)


def prompt_from_fact(subject: str, relation_template: str) -> str:
    """CounterFact-style prompt: 'The capital of {subject} is' etc.
    relation_template contains '{}' placeholder."""
    return relation_template.format(subject).rstrip() + ""
