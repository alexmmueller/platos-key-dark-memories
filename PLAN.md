# Plato's Key — Dark-Memories Mechanism Study

Replication-first mechanistic study of the single most striking finding in
Cheng/Liu/Yau/Ré, *Plato's Key* (Hazy Research, 2026-11-25): a rotated donor
hidden state recovers 18 % of the recipient's *dark memories* — facts the
recipient stores but fails to recall — whereas no control recovers more
than 1.1 %. The blog does not mechanistically explain why.

**Reference:** <https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key>

## Phase 0 — replication (now, ~5–7 days)

Reproduce Hazy's ~41 % median transfer accuracy on at least one base pair,
independently find the subject-token key layer per model, and ship a
trusted pipeline before any mechanistic extension.

**Pair (small end of Hazy's 1.5B–27B range, fits 32 GB MPS):**

- Donor: `Qwen/Qwen2.5-1.5B` (28 layers, d=1536)
- Recipient: `meta-llama/Llama-3.2-3B` (28 layers, d=3072)

**Dataset:** CounterFact (Meng et al. 2022), filtered to `(subject, prompt,
target_true)` facts both models answer top-1 correctly with their own key.
Target: at least 2 k shared facts.

**Layer sweep:** 5 donor layers × 5 recipient layers = 25 fits, around each
model's middle (±6 from `n_layers/2`).

**Causal-tracing cross-check (Meng-style):** independently identify the
subject-token key layer per model by noising-and-restoring the subject
tokens, measuring which layer's restoration most recovers the correct
object. Compare to the layer the sweep picks.

**Success criterion:** best `(L_d, L_r)` sweep cell within ±5 pp of Hazy's
cross-family median (41 %) on CounterFact transfer accuracy.

## Phase 1 — dark-memories mechanism (after Phase 0, ~2 weeks)

The blog's headline mechanism-level question is left open. When the rotated
donor key "recovers" a dark memory in the recipient, is it because:

- **(a) Key-correction.** The recipient had the right *value* in its MLP
  but a bad *key*. The donor's rotated key happens to match what the
  recipient's value block expects; the value block then produces the
  correct answer. The rotation acts as a prior over good keys.
- **(b) Prompt-leakage.** The donor's rotated key leaks information *about
  the answer* into the recipient's residual stream via a side channel
  (e.g., later attention heads reading the patched state and promoting the
  donor's answer token directly).
- **(c) Downstream-circuit activation.** A shared downstream circuit
  pattern fires in both models; the donor's key happens to trigger it in
  the recipient regardless of key-value match.

**Resolution plan:** causal tracing + activation patching on the ~18 %
recovery set.

- **E1 (characterisation).** Build a verified dark-memories set: facts the
  recipient misses top-1 on its own but passes Meng-et-al.'s "the model
  knows this" checks (correct answer in top-k, paraphrases pass, etc.).
  Expected N ≈ 1–3 k from a 10 k CounterFact base.
- **E2 (patch-and-trace).** For each recovered dark memory, trace: does
  the recipient's MLP at the key layer (identified in Phase 0) output the
  correct *value* vector when probed with the donor's rotated key? If yes,
  support for (a).
- **E3 (ablate the later path).** Zero-out or shuffle the recipient's
  attention from the patched position after the key layer. If recovery
  survives → the MLP value lookup was doing the work (a). If recovery
  dies → a later attention head was reading the patched state and
  promoting the answer (b or c).
- **E4 (donor-distortion probe).** Replace the donor's rotated key with
  a *random* vector that matches its norm. If recovery survives on even a
  subset → prompt-leakage / circuit-activation (b/c), not key-correction
  (a).

Outcome shape (either direction is interesting and publishable):

- (a) wins: dark-memory recovery is real knowledge unlocking through a
  rotation-corrected key. Strong evidence for PRH *and* that rotational
  mismatch is a measurable, intervenable cause of factual recall failure.
- (b) or (c) wins: dark-memory recovery is a measurement artefact or a
  downstream side effect. Partially deflates the Hazy headline claim.

## Repo layout

```
.
├── PLAN.md                 this file
├── README.md               public-facing writeup (after results)
├── REPORT.md               detailed numbers, method, figures
├── PROVENANCE.md           pinned revisions
├── LICENSE                 MIT
├── requirements.txt
├── lab_core.py             Procrustes math + model hooks
├── scripts/
│   ├── fetch_counterfact.py
│   ├── filter_and_extract.py
│   ├── fit_and_sweep.py
│   ├── causal_trace.py
│   └── run_phase0.py       orchestrator
├── data/                   cached CounterFact + per-model hiddens
├── artifacts/              fitted maps + per-fact predictions
└── results/                JSON + figures
```
