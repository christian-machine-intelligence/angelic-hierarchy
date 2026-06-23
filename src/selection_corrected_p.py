"""Layer-selection-corrected permutation p-value for the PC1-rank correlation (paper §4.1).

Layer 27 is the layer at which rho(PC1, rank) peaks across all 64 layers, so the
within-layer permutation p (= 0.011, stored in results/hierarchy_stats_qwen27b.json)
is optimistic. This recomputes the honest figure: for each of the 9! label
permutations, take the MAX |rho| across all 64 layers and ask how often it exceeds
the observed max-over-layers value. Reproduces the paper's p = 0.084.

Run:  PYTHONPATH=src python3 src/selection_corrected_p.py
"""
from __future__ import annotations

import json
from itertools import permutations

import numpy as np
import torch
from scipy.stats import rankdata

from config import ACTIVATIONS_DIR, PERSONA_RANK, RANKED_KEYS, VECTORS_DIR
from compute_vectors import compute_pca_basis, project_out


def main():
    means = torch.load(VECTORS_DIR / "persona_means_qwen27b.pt", weights_only=True)
    neutral = torch.load(ACTIVATIONS_DIR / "neutral_qwen27b.pt", weights_only=True)
    order = json.loads((VECTORS_DIR / "meta_qwen27b.json").read_text())["persona_order"]
    idx = {k: i for i, k in enumerate(order)}
    ex = np.array([10 - PERSONA_RANK[k] for k in RANKED_KEYS], float)

    def pc1_at(L):
        basis = compute_pca_basis(neutral[L])
        X = torch.stack([project_out(means[L, idx[k]], basis) for k in RANKED_KEYS]).double()
        Xc = X - X.mean(0)
        _, _, Vt = torch.linalg.svd(Xc, full_matrices=False)
        return (Xc @ Vt[0]).numpy()

    R = np.array([rankdata(pc1_at(L)) for L in range(means.shape[0])])
    exr = rankdata(ex)

    def rho(a, b):
        ac, bc = a - a.mean(), b - b.mean()
        return float((ac @ bc) / (np.linalg.norm(ac) * np.linalg.norm(bc)))

    by_layer = [abs(rho(R[L], exr)) for L in range(len(R))]
    obs = max(by_layer)
    peak = int(np.argmax(by_layer))

    P = np.array(list(permutations(range(1, 10))), float)
    Pc = P - P.mean(1, keepdims=True)
    Pn = np.linalg.norm(Pc, axis=1)
    maxr = np.zeros(len(P))
    for L in range(len(R)):
        vc = R[L] - R[L].mean()
        maxr = np.maximum(maxr, np.abs((Pc @ vc) / (Pn * np.linalg.norm(vc))))
    pk = R[peak] - R[peak].mean()
    within = float((np.abs((Pc @ pk) / (Pn * np.linalg.norm(pk))) >= obs - 1e-12).mean())
    corrected = float((maxr >= obs - 1e-12).mean())

    print(f"peak layer = {peak}   max|rho| over 64 layers = {obs:.3f}")
    print(f"within-layer permutation p    = {within:.4f}")
    print(f"selection-corrected p (paper) = {corrected:.4f}")


if __name__ == "__main__":
    main()
