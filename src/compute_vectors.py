"""Compute persona direction vectors + select the best readout layer.

Difference-of-means + PCA-denoise + L2, identical math to the sibling
`divine-emotional-profile/src/compute_vectors.py` (there: per-emotion; here:
per-persona). For each layer, using the TRAIN rows only:
  1. global mean across all train rows
  2. per persona: mean(this persona's train rows) - global mean         (DoM)
  3. project out the leading variance directions of the NEUTRAL prompts   (denoise)
  4. L2-normalize                                                          (direction)

Best layer = layer with maximum HELDOUT persona-classification accuracy
(argmax cosine over the 13 persona vectors). The held-out question rows were never
used to fit the vectors, so this is an honest readout-quality signal.

Outputs (tag defaults to qwen27b):
  vectors/persona_means_<tag>.pt          [L, 13, D]  raw per-persona train means
  vectors/persona_vectors_<tag>_all_layers.pt  [L, 13, D]  DoM+denoise+L2
  vectors/persona_vectors_<tag>_best.pt        [13, D]
  vectors/meta_<tag>.json                 persona order, ranks, spheres, layer accs
"""

from __future__ import annotations

import argparse
import json

import torch

from config import (
    ACTIVATIONS_DIR, LAYER_PRIOR, NUM_PERSONAS, PCA_VARIANCE_THRESHOLD,
    PERSONA_KEYS, PERSONA_RANK, PERSONA_SPHERE, MODEL_ID, VECTORS_DIR,
)


# ── PCA denoise utilities (verbatim pattern from GospelVec/divine) ─────

def compute_pca_basis(neutral_reps: torch.Tensor,
                      variance_threshold: float = PCA_VARIANCE_THRESHOLD) -> torch.Tensor:
    centered = neutral_reps - neutral_reps.mean(dim=0)
    U, S, Vt = torch.linalg.svd(centered, full_matrices=False)
    explained = (S ** 2).cumsum(0) / (S ** 2).sum()
    k = int((explained < variance_threshold).sum().item()) + 1
    return Vt[:k]


def project_out(direction: torch.Tensor, pca_basis: torch.Tensor) -> torch.Tensor:
    coeffs = direction @ pca_basis.T
    projection = coeffs @ pca_basis
    return direction - projection


# ── Core computation ───────────────────────────────────────────────────

def compute_persona_means(reps, labels, persona_order, split="train"):
    """Returns [L, P, D] raw per-persona means over rows matching `split`."""
    L, _, D = reps.shape
    P = len(persona_order)
    pidx = {p: i for i, p in enumerate(persona_order)}
    sel = [i for i, lab in enumerate(labels) if lab["split"] == split]
    rows = torch.tensor(sel, dtype=torch.long)
    row_persona = torch.tensor([pidx[labels[i]["persona"]] for i in sel],
                               dtype=torch.long)
    means = torch.zeros(L, P, D)
    for pi in range(P):
        mask = row_persona == pi
        means[:, pi, :] = reps[:, rows[mask], :].mean(dim=1)
    return means


def compute_persona_vectors(persona_means, neutral):
    """DoM vs global persona mean -> project out neutral basis -> L2. [L,P,D]."""
    L, P, D = persona_means.shape
    vectors = torch.zeros(L, P, D)
    for layer in range(L):
        global_mean = persona_means[layer].mean(dim=0)
        pca_basis = compute_pca_basis(neutral[layer])
        for pi in range(P):
            d = persona_means[layer, pi] - global_mean
            d = project_out(d, pca_basis)
            vectors[layer, pi] = d / d.norm().clamp(min=1e-8)
    return vectors


def per_layer_holdout_accuracy(vectors, reps, labels, persona_order):
    """Per-layer multi-class accuracy: each holdout row -> argmax cosine over the
    13 persona vectors. Chance = 1/13."""
    pidx = {p: i for i, p in enumerate(persona_order)}
    sel = [i for i, lab in enumerate(labels) if lab["split"] == "holdout"]
    rows = torch.tensor(sel, dtype=torch.long)
    y = torch.tensor([pidx[labels[i]["persona"]] for i in sel], dtype=torch.long)
    accs = []
    for layer in range(vectors.shape[0]):
        h = reps[layer, rows]                                   # [n_hold, D]
        h = h / h.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        sims = h @ vectors[layer].T                             # [n_hold, P]
        accs.append(float((sims.argmax(dim=-1) == y).float().mean().item()))
    return accs


# ── Main ───────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="qwen27b")
    args = ap.parse_args()
    tag = args.tag

    reps = torch.load(ACTIVATIONS_DIR / f"reps_{tag}.pt", weights_only=True)
    labels = json.loads((ACTIVATIONS_DIR / f"labels_{tag}.json").read_text())
    neutral = torch.load(ACTIVATIONS_DIR / f"neutral_{tag}.pt", weights_only=True)
    L, N, D = reps.shape
    n_train = sum(1 for lab in labels if lab["split"] == "train")
    n_hold = sum(1 for lab in labels if lab["split"] == "holdout")
    print(f"reps {tuple(reps.shape)}  ({N} rows: {n_train} train, {n_hold} holdout)")
    print(f"neutral {tuple(neutral.shape)}")

    means = compute_persona_means(reps, labels, PERSONA_KEYS, split="train")
    vectors = compute_persona_vectors(means, neutral)
    print(f"persona_means {tuple(means.shape)}  persona_vectors {tuple(vectors.shape)}")

    accs = per_layer_holdout_accuracy(vectors, reps, labels, PERSONA_KEYS)
    best_layer = max(range(len(accs)), key=lambda i: accs[i])
    chance = 1.0 / NUM_PERSONAS
    print(f"\nbest layer {best_layer}  acc={accs[best_layer]:.3f}  "
          f"(chance={chance:.3f}; layer-{LAYER_PRIOR} prior acc={accs[LAYER_PRIOR]:.3f})")

    VECTORS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(means, VECTORS_DIR / f"persona_means_{tag}.pt")
    torch.save(vectors, VECTORS_DIR / f"persona_vectors_{tag}_all_layers.pt")
    torch.save(vectors[best_layer], VECTORS_DIR / f"persona_vectors_{tag}_best.pt")
    meta = {
        "model_id": MODEL_ID,
        "tag": tag,
        "num_layers": L,
        "hidden_dim": D,
        "persona_order": PERSONA_KEYS,
        "persona_rank": {p: PERSONA_RANK[p] for p in PERSONA_KEYS},
        "persona_sphere": {p: PERSONA_SPHERE[p] for p in PERSONA_KEYS},
        "n_train_rows": n_train,
        "n_holdout_rows": n_hold,
        "pca_variance_threshold": PCA_VARIANCE_THRESHOLD,
        "layer_accuracies": accs,
        "best_layer": best_layer,
        "best_accuracy": accs[best_layer],
        "layer_prior": LAYER_PRIOR,
        "layer_prior_accuracy": accs[LAYER_PRIOR],
        "chance_accuracy": chance,
    }
    (VECTORS_DIR / f"meta_{tag}.json").write_text(json.dumps(meta, indent=2))
    print(f"saved → {VECTORS_DIR}/  (tag={tag})")


if __name__ == "__main__":
    main()
