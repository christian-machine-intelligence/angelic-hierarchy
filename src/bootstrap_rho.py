"""Bootstrap-over-questions CI on rho(PC1, rank) — addresses the n=9 fragility.

Each of the 9 order-means averages 48 train-question responses, so the analysis
really rests on 9*48 = 432 responses, not 9 points. We resample the QUESTION SET
with replacement (shared across all orders to preserve the paired design), recompute
the 9 denoised means, re-run PCA, align PC1's SIGN to the full-data reference axis
(anchoring to the axis, NOT the outcome — so we don't bias rho upward), and recompute
rho. The spread over resamples is a CI on rho reflecting the true data volume.

Also reports a dominance check: fraction of resamples where the top-variance PC (PC1)
is the rank-carrier (|rho_PC1| >= |rho_PC2|), i.e. rank is genuinely the #1 axis.

Run (local, no GPU):  python3 src/bootstrap_rho.py --layer 27 --n-boot 5000
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from scipy.stats import spearmanr

from config import (ACTIVATIONS_DIR, PERSONA_RANK, RANKED_KEYS, RESULTS_DIR,
                    VECTORS_DIR)
from compute_vectors import compute_pca_basis, project_out


def exaltation(k):
    return 10 - PERSONA_RANK[k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="qwen27b")
    ap.add_argument("--layer", type=int, default=27)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    reps = torch.load(ACTIVATIONS_DIR / f"reps_l{args.layer}_{args.tag}.pt",
                      weights_only=True).double()                  # [780, 5120]
    labels = json.loads((ACTIVATIONS_DIR / f"labels_{args.tag}.json").read_text())
    neutral = torch.load(ACTIVATIONS_DIR / f"neutral_{args.tag}.pt",
                         weights_only=True)[args.layer].double()    # [24, 5120]
    ref_pc1 = torch.load(VECTORS_DIR / f"pc_axes_{args.tag}.pt",
                         weights_only=True)[0].double()             # [5120]
    basis = compute_pca_basis(neutral).double()

    row_of, train_qids = {}, []
    for i, l in enumerate(labels):
        if l["split"] == "train":
            row_of[(l["persona"], l["qid"])] = i
            if l["persona"] == RANKED_KEYS[0]:
                train_qids.append(l["qid"])
    train_qids = sorted(set(train_qids))
    nq = len(train_qids)
    exalt = np.array([exaltation(k) for k in RANKED_KEYS], dtype=float)

    def rho_for(qids):
        means = []
        for order in RANKED_KEYS:
            rows = [row_of[(order, q)] for q in qids]
            m = project_out(reps[rows].mean(0), basis)
            means.append(m)
        Mc = torch.stack(means)
        Mc = Mc - Mc.mean(0)
        U, S, Vt = torch.linalg.svd(Mc, full_matrices=False)
        pc1 = Vt[0] if torch.dot(Vt[0], ref_pc1) >= 0 else -Vt[0]
        r1, _ = spearmanr((Mc @ pc1).numpy(), exalt)
        r2, _ = spearmanr((Mc @ Vt[1]).numpy(), exalt)
        var = (S ** 2 / (S ** 2).sum())
        return r1, (abs(r1) >= abs(r2)), float(var[0]), float(var[1])

    r0, _, v1, v2 = rho_for(train_qids)
    rhos, carries = np.empty(args.n_boot), 0
    for b in range(args.n_boot):
        qs = [train_qids[i] for i in rng.integers(0, nq, nq)]
        r, carry, _, _ = rho_for(qs)
        rhos[b] = r
        carries += int(carry)

    lo, hi = np.percentile(rhos, [2.5, 97.5])
    print(f"layer {args.layer}   point rho = {r0:+.3f}   (PC1 var={v1:.2f}, PC2 var={v2:.2f})")
    print(f"bootstrap (n={args.n_boot}, axis-anchored):")
    print(f"  mean rho   = {rhos.mean():+.3f}    median = {np.median(rhos):+.3f}")
    print(f"  95% CI     = [{lo:+.3f}, {hi:+.3f}]")
    print(f"  P(rho > 0)     = {(rhos > 0).mean():.3f}")
    print(f"  P(rho >= 0.5)  = {(rhos >= 0.5).mean():.3f}")
    print(f"  P(PC1 is rank-carrier, |rho1|>=|rho2|) = {carries / args.n_boot:.3f}")

    out = {
        "layer": args.layer, "n_boot": args.n_boot, "seed": args.seed,
        "point_rho": r0, "pc1_var": v1, "pc2_var": v2,
        "mean_rho": float(rhos.mean()), "median_rho": float(np.median(rhos)),
        "ci95": [float(lo), float(hi)],
        "p_rho_gt_0": float((rhos > 0).mean()),
        "p_rho_ge_0.5": float((rhos >= 0.5).mean()),
        "p_pc1_rank_carrier": carries / args.n_boot,
    }
    (RESULTS_DIR / f"bootstrap_rho_{args.tag}.json").write_text(json.dumps(out, indent=2))
    print(f"\nsaved → {RESULTS_DIR}/bootstrap_rho_{args.tag}.json")


if __name__ == "__main__":
    main()
