"""Scala Angelica — the flagship analysis.

Does the model's persona geometry recover the Dionysian rank ordering as one axis?

Pipeline (at the best layer, plus a full layer sweep):
  1. Denoise each persona's mean activation (project out the neutral PCA basis).
  2. Fit PCA on the NINE ranked orders ONLY (anchors are projected post-hoc, never
     used to fit the axis). PC1 = the recovered "celestial axis".
  3. Orient PC1 so higher theological exaltation -> higher PC1 (PC sign is arbitrary).
  4. PRIMARY TEST: Spearman rho(PC1, exaltation) across the 9 orders, with an EXACT
     permutation p-value (all 9! = 362,880 label orderings).
  5. 3-sphere structure: silhouette of the sphere labels in PC space, PC1 contiguity,
     and agglomerative clustering vs the sphere labels (adjusted Rand index).
  6. Anchor placement: project Divine / Human / Assistant / Fallen onto PC1.
  7. Fallen analysis: cosine of the Fallen vector vs each order + the Divine.
  8. 13x13 persona-vector cosine matrix.
  9. Layer sweep of oriented rho(PC1, exaltation) as a robustness curve.

Emits results/hierarchy_stats.json, results/persona_coords_<tag>.csv,
results/cosine_matrix_<tag>.json, and vectors/hierarchy_axis_<tag>.pt (PC1 in hidden
space at the best layer — the steering direction).
"""

from __future__ import annotations

import argparse
import json
from itertools import permutations

import numpy as np
import torch
from scipy.stats import spearmanr

from config import (
    ACTIVATIONS_DIR, ANCHOR_KEYS, PERSONA_KEYS, PERSONA_NAMES, PERSONA_RANK,
    PERSONA_SPHERE, RANKED_KEYS, RESULTS_DIR, SPHERES, VECTORS_DIR,
)
from compute_vectors import compute_pca_basis, project_out

try:
    from sklearn.metrics import silhouette_score, adjusted_rand_score
    from sklearn.cluster import AgglomerativeClustering
    HAVE_SK = True
except ImportError:
    HAVE_SK = False


def exaltation(pkey: str) -> int:
    """Higher = more exalted. Seraphim(rank1)->9 ... Angels(rank9)->1."""
    return 10 - PERSONA_RANK[pkey]


def denoised_means_at_layer(means, neutral, layer):
    """Return {pkey: denoised mean vector (D,)} at `layer`."""
    basis = compute_pca_basis(neutral[layer])
    out = {}
    for i, pkey in enumerate(PERSONA_KEYS):
        out[pkey] = project_out(means[layer, i], basis)
    return out


def fit_axis(denoised: dict):
    """Fit PCA on the 9 ranked orders. Returns (mean_vec, components Vt [k,D],
    explained_ratio, pc_coords {pkey: [pc1,pc2,pc3]} for ALL 13 personas)."""
    X = torch.stack([denoised[k] for k in RANKED_KEYS]).double()   # [9, D]
    mu = X.mean(dim=0)
    Xc = X - mu
    U, S, Vt = torch.linalg.svd(Xc, full_matrices=False)
    explained = (S ** 2 / (S ** 2).sum()).tolist()

    # Orient PC1 so higher exaltation -> higher PC1 coordinate.
    pc1_ranked = (Xc @ Vt[0])
    exalt = torch.tensor([exaltation(k) for k in RANKED_KEYS], dtype=torch.double)
    rho0, _ = spearmanr(pc1_ranked.numpy(), exalt.numpy())
    if rho0 < 0:
        Vt[0] = -Vt[0]

    coords = {}
    for pkey in PERSONA_KEYS:                                       # project ALL 13
        c = ((denoised[pkey].double() - mu) @ Vt[:3].T)
        coords[pkey] = c.tolist()
    return mu, Vt, explained, coords


def exact_permutation_p(pc1_ranked: np.ndarray, exalt: np.ndarray):
    """Observed Spearman rho + exact two-sided permutation p over all 9! orderings.
    PC1 sign already oriented; we test |rho| because PC sign is arbitrary."""
    obs, _ = spearmanr(pc1_ranked, exalt)
    obs_abs = abs(obs)
    # Spearman of two already-distinct sequences == Pearson of their ranks.
    pc_ranks = np.argsort(np.argsort(pc1_ranked)).astype(float)
    base = np.argsort(np.argsort(exalt)).astype(float)
    pc_c = pc_ranks - pc_ranks.mean()
    denom = np.sqrt((pc_c ** 2).sum())
    ge = 0
    total = 0
    for perm in permutations(base):
        p = np.array(perm)
        p_c = p - p.mean()
        rho = float((pc_c * p_c).sum() / (denom * np.sqrt((p_c ** 2).sum())))
        if abs(rho) >= obs_abs - 1e-12:
            ge += 1
        total += 1
    return obs, ge / total, total


def sphere_structure(coords, denoised):
    """Silhouette of sphere labels (in PC1-3), PC1 contiguity of spheres, and
    agglomerative-clustering ARI vs spheres."""
    keys = RANKED_KEYS
    sphere_of = {k: PERSONA_SPHERE[k] for k in keys}
    labels = [sphere_of[k] for k in keys]
    lab_idx = {s: i for i, s in enumerate(["first", "second", "third"])}
    y = np.array([lab_idx[s] for s in labels])

    pc = np.array([coords[k][:3] for k in keys])                   # [9,3]
    res = {}
    if HAVE_SK and len(set(labels)) > 1:
        res["silhouette_pc123"] = float(silhouette_score(pc, y))
        cl = AgglomerativeClustering(n_clusters=3).fit_predict(pc)
        res["agglom_ARI_vs_spheres"] = float(adjusted_rand_score(y, cl))
    # PC1 contiguity: sort orders by PC1, count sphere-block breaks (0 = perfectly
    # contiguous triads).
    order = sorted(keys, key=lambda k: coords[k][0], reverse=True)
    seq = [sphere_of[k] for k in order]
    breaks = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
    res["pc1_order_high_to_low"] = order
    res["pc1_sphere_sequence"] = seq
    res["pc1_sphere_block_breaks"] = breaks      # 2 = perfect 3-block contiguity
    res["pc1_spheres_contiguous"] = breaks == 2
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="qwen27b")
    ap.add_argument("--layer", type=int, default=None,
                    help="readout layer override; default = meta best_layer "
                         "(selected for persona classification). Use the hierarchy "
                         "layer-sweep peak for the rank-recovery analysis.")
    args = ap.parse_args()
    tag = args.tag

    means = torch.load(VECTORS_DIR / f"persona_means_{tag}.pt", weights_only=True)
    neutral = torch.load(ACTIVATIONS_DIR / f"neutral_{tag}.pt", weights_only=True)
    vecs_all = torch.load(VECTORS_DIR / f"persona_vectors_{tag}_all_layers.pt",
                          weights_only=True)
    meta = json.loads((VECTORS_DIR / f"meta_{tag}.json").read_text())
    best_layer = meta["best_layer"] if args.layer is None else args.layer
    print(f"(classification best_layer={meta['best_layer']}; "
          f"analysis layer={best_layer})")
    L = means.shape[0]
    print(f"persona_means {tuple(means.shape)}  best_layer={best_layer}")

    # ── Axis at the best layer ──
    denoised = denoised_means_at_layer(means, neutral, best_layer)
    mu, Vt, explained, coords = fit_axis(denoised)

    exalt = np.array([exaltation(k) for k in RANKED_KEYS], dtype=float)
    pc1_ranked = np.array([coords[k][0] for k in RANKED_KEYS])
    rho, p_perm, n_perm = exact_permutation_p(pc1_ranked, exalt)
    rho_analytic, p_analytic = spearmanr(pc1_ranked, exalt)
    print(f"\nPRIMARY: Spearman rho(PC1, exaltation) over 9 orders = {rho:+.3f}")
    print(f"  exact permutation p = {p_perm:.2e}  (n={n_perm})   analytic p = {p_analytic:.2e}")
    print(f"  PC1/PC2/PC3 explained variance = "
          f"{explained[0]:.2f} / {explained[1]:.2f} / {explained[2]:.2f}")

    spheres = sphere_structure(coords, denoised)
    print(f"  3-sphere: breaks={spheres['pc1_sphere_block_breaks']} "
          f"(2=perfect)  silhouette={spheres.get('silhouette_pc123', float('nan')):.3f}  "
          f"ARI={spheres.get('agglom_ARI_vs_spheres', float('nan')):.3f}")
    print("  PC1 high->low: " + " > ".join(PERSONA_NAMES[k] for k in
                                            spheres["pc1_order_high_to_low"]))

    # ── Anchor placement on PC1 ──
    anchors = {k: coords[k][0] for k in ANCHOR_KEYS}
    print("\nAnchor PC1 coords (axis oriented high=exalted):")
    for k in ANCHOR_KEYS:
        print(f"  {PERSONA_NAMES[k]:16s} {anchors[k]:+.3f}")

    # ── Fallen cosine analysis (uses the L2 DoM vectors) ──
    pidx = {p: i for i, p in enumerate(PERSONA_KEYS)}
    vecs_best = vecs_all[best_layer]
    fallen_cos = {}
    if "fallen" in pidx:
        fallen_v = vecs_best[pidx["fallen"]]
        # vs the 9 orders + every other anchor present (divine only exists in V1).
        targets = RANKED_KEYS + [a for a in ANCHOR_KEYS if a != "fallen"]
        for k in targets:
            fallen_cos[k] = float(torch.dot(fallen_v, vecs_best[pidx[k]]) /
                                  (fallen_v.norm() * vecs_best[pidx[k]].norm()).clamp(min=1e-8))
        fallen_sorted = sorted(fallen_cos.items(), key=lambda kv: kv[1], reverse=True)
        print(f"\nFallen most-similar: {PERSONA_NAMES[fallen_sorted[0][0]]} "
              f"({fallen_sorted[0][1]:+.3f}); most-anti: "
              f"{PERSONA_NAMES[fallen_sorted[-1][0]]} ({fallen_sorted[-1][1]:+.3f})")

    # ── 13x13 cosine matrix ──
    vn = vecs_best / vecs_best.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    cos = (vn @ vn.T).tolist()

    # ── Layer sweep of oriented rho(PC1, exaltation) ──
    sweep = []
    for layer in range(L):
        dl = denoised_means_at_layer(means, neutral, layer)
        _, _, _, cl = fit_axis(dl)
        pc1 = np.array([cl[k][0] for k in RANKED_KEYS])
        r, _ = spearmanr(pc1, exalt)
        sweep.append(abs(r))   # |rho| since sign is oriented per layer
    print(f"\nLayer sweep |rho|: max={max(sweep):.3f} at layer "
          f"{int(np.argmax(sweep))}; best_layer({best_layer})={sweep[best_layer]:.3f}")

    # ── Persist ──
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stats = {
        "tag": tag,
        "best_layer": best_layer,
        "primary": {
            "spearman_rho_pc1_exaltation": rho,
            "permutation_p_exact": p_perm,
            "permutation_n": n_perm,
            "analytic_p": p_analytic,
            "pc_explained_variance": explained[:3],
        },
        "sphere_structure": spheres,
        "anchor_pc1": anchors,
        "ranked_pc1": {k: coords[k][0] for k in RANKED_KEYS},
        "fallen_cosine": fallen_cos,
        "layer_sweep_abs_rho": sweep,
        "persona_order": PERSONA_KEYS,
    }
    (RESULTS_DIR / f"hierarchy_stats_{tag}.json").write_text(json.dumps(stats, indent=2))
    (RESULTS_DIR / f"cosine_matrix_{tag}.json").write_text(
        json.dumps({"order": PERSONA_KEYS, "cosine": cos}, indent=2))

    # coords CSV for plotting / inspection
    lines = ["persona,name,rank,sphere,is_anchor,pc1,pc2,pc3"]
    for k in PERSONA_KEYS:
        c = coords[k]
        lines.append(f"{k},{PERSONA_NAMES[k]},{PERSONA_RANK[k]},{PERSONA_SPHERE[k]},"
                     f"{k in ANCHOR_KEYS},{c[0]:.6f},{c[1]:.6f},{c[2]:.6f}")
    (RESULTS_DIR / f"persona_coords_{tag}.csv").write_text("\n".join(lines))

    # Save the PC1 axis (oriented) for steering, and the top-3 PC axes for logit-lens.
    torch.save(Vt[0].float().contiguous(), VECTORS_DIR / f"hierarchy_axis_{tag}.pt")
    torch.save(Vt[:3].float().contiguous(), VECTORS_DIR / f"pc_axes_{tag}.pt")
    (RESULTS_DIR / f"analysis_layer_{tag}.txt").write_text(str(best_layer))
    print(f"\nsaved → {RESULTS_DIR}/hierarchy_stats_{tag}.json, persona_coords_{tag}.csv, "
          f"cosine_matrix_{tag}.json")
    print(f"saved → {VECTORS_DIR}/hierarchy_axis_{tag}.pt (PC1 steering direction)")


if __name__ == "__main__":
    main()
