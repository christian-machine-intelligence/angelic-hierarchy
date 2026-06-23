"""Project the 276 archetypes + our 13 onto the angelic axis, and plot the map.

Internally consistent, prompt-level atlas: the hierarchy axis is re-derived from the
NINE orders' *prompt-pooled* means (which are included in atlas_means), then ALL
personas are projected onto it. So the cloud and the axis use the same extraction.

Inputs (from atlas_extract.py + earlier runs):
  vectors/atlas_means_<tag>.pt     [P, num_layers, D]
  vectors/atlas_labels_<tag>.json  [{key,name,kind}]
  activations/neutral_<tag>.pt     [num_layers, 24, D]  (prompt-pooled denoise basis)
Outputs:
  results/atlas_coords_<tag>.csv               key,name,kind,rank,pc1,pc2,pc3 (all P)
  results/figures/fig_atlas_cloud.{png,pdf}    PC1xPC2 character cloud, orders highlighted
  results/figures/fig_atlas_ranking.{png,pdf}  1-D exaltation ranking of all characters
  + prints the most/least "exalted" archetypes and where notable ones land
"""

from __future__ import annotations

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr

from config import (ACTIVATIONS_DIR, PERSONA_RANK, PERSONA_SPHERE, RANKED_KEYS,
                    RESULTS_DIR, FIGURES_DIR, VECTORS_DIR)
from compute_vectors import compute_pca_basis, project_out

SPHERE_COLOR = {"first": "#b8860b", "second": "#4682b4", "third": "#2e8b57"}
NOTABLE = {"angel", "demon", "oracle", "sage", "ghost", "saint", "monk", "prophet",
           "jester", "hermit", "evaluator", "assistant", "addict", "caveman",
           "mystic", "priest", "shaman", "robot", "machine"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="qwen27b")
    ap.add_argument("--layer", type=int, default=27)
    ap.add_argument("--axis", choices=["refit", "response"], default="refit",
                    help="refit = PCA on these means' 9 orders (self-consistent); "
                         "response = project onto the response-pooled main-result axis "
                         "(pc_axes_<tag>.pt) so the direction matches fig2b.")
    ap.add_argument("--label", default=None, help="title annotation (e.g. pooling); "
                    "use to state the pooling explicitly so coordinates aren't read across poolings")
    args = ap.parse_args()
    tag, L = args.tag, args.layer

    means = torch.load(VECTORS_DIR / f"atlas_means_{tag}.pt", weights_only=True).double()
    labels = json.loads((VECTORS_DIR / f"atlas_labels_{tag}.json").read_text())
    neutral = torch.load(ACTIVATIONS_DIR / f"neutral_{tag}.pt", weights_only=True)[L].double()
    basis = compute_pca_basis(neutral).double()

    X = means[:, L, :]                                   # [P, D] at the analysis layer
    Xd = torch.stack([project_out(X[i], basis) for i in range(X.shape[0])])  # denoise

    # fit PCA on the 9 orders (their rows in the atlas)
    key_to_row = {labels[i]["key"]: i for i in range(len(labels))}
    order_rows = [key_to_row[k] for k in RANKED_KEYS]
    O = Xd[order_rows]
    mu = O.mean(0)
    exalt_order = np.array([10 - PERSONA_RANK[k] for k in RANKED_KEYS], float)
    if args.axis == "response":
        # project onto the response-pooled main-result axis (matches fig2b's direction)
        Vt = torch.load(VECTORS_DIR / f"pc_axes_{tag}.pt", weights_only=True).double()  # [3,D]
    else:
        U, S, Vt = torch.linalg.svd(O - mu, full_matrices=False)
    # orient PC1 so higher exaltation -> higher, using the prompt-pooled order projections
    if spearmanr(((O - mu) @ Vt[0]).numpy(), exalt_order)[0] < 0:
        Vt = Vt.clone(); Vt[0] = -Vt[0]
    rho = abs(spearmanr(((O - mu) @ Vt[0]).numpy(), exalt_order)[0])

    coords = ((Xd - mu) @ Vt[:3].T).numpy()              # [P, 3] all personas on the axis
    pc1 = coords[:, 0]
    sfx = "" if args.axis == "refit" else f"_{args.axis}"

    rows = []
    for i, lab in enumerate(labels):
        rows.append({**lab, "rank": PERSONA_RANK.get(lab["key"]),
                     "sphere": PERSONA_SPHERE.get(lab["key"]),
                     "pc1": float(coords[i, 0]), "pc2": float(coords[i, 1]),
                     "pc3": float(coords[i, 2])})
    arche = [r for r in rows if r["kind"] == "archetype"]
    arche_sorted = sorted(arche, key=lambda r: r["pc1"], reverse=True)

    print(f"axis fit on 9 orders: rho(PC1,rank)={rho:.3f}  (prompt-level)")
    print(f"\nMost 'exalted' archetypes (top PC1):")
    for r in arche_sorted[:20]:
        print(f"  {r['pc1']:+.2f}  {r['name']}")
    print(f"\nMost 'earthbound' archetypes (bottom PC1):")
    for r in arche_sorted[-20:]:
        print(f"  {r['pc1']:+.2f}  {r['name']}")
    # where do our orders/anchors land among the archetypes?
    arche_pc1 = np.array([r["pc1"] for r in arche])
    print(f"\nPercentile of our personas among the {len(arche)} archetypes:")
    for r in rows:
        if r["kind"] in ("order", "anchor"):
            pct = 100 * (arche_pc1 < r["pc1"]).mean()
            print(f"  {r['name']:16s} ({r['kind']}) PC1={r['pc1']:+.2f}  > {pct:.0f}% of archetypes")

    # ── save coords ──
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = ["key,name,kind,rank,pc1,pc2,pc3"]
    for r in rows:
        lines.append(f"{r['key']},{r['name']},{r['kind']},{r['rank']},"
                     f"{r['pc1']:.5f},{r['pc2']:.5f},{r['pc3']:.5f}")
    (RESULTS_DIR / f"atlas_coords_{tag}{sfx}.csv").write_text("\n".join(lines))

    # ── Fig: cloud (PC1 x PC2) ──
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.scatter([r["pc1"] for r in arche], [r["pc2"] for r in arche], s=22,
               c="#bbbbbb", alpha=0.55, edgecolors="none", zorder=1, label="276 archetypes")
    # label notable + extreme archetypes
    to_label = set(r["name"] for r in arche_sorted[:8]) | set(r["name"] for r in arche_sorted[-8:]) \
        | {r["name"] for r in arche if r["name"] in NOTABLE}
    for r in arche:
        if r["name"] in to_label:
            ax.annotate(r["name"], (r["pc1"], r["pc2"]), fontsize=7, color="#555",
                        xytext=(3, 2), textcoords="offset points")
    for r in rows:
        if r["kind"] == "order":
            ax.scatter(r["pc1"], r["pc2"], s=200, c=SPHERE_COLOR[r["sphere"]],
                       edgecolors="k", linewidths=0.8, zorder=4)
            ax.annotate(r["name"], (r["pc1"], r["pc2"]), fontsize=9, fontweight="bold",
                        xytext=(4, 3), textcoords="offset points")
        elif r["kind"] == "anchor":
            ax.scatter(r["pc1"], r["pc2"], s=240, c="#d62728", marker="*",
                       edgecolors="k", linewidths=0.8, zorder=5)
            ax.annotate(f"[{r['name']}]", (r["pc1"], r["pc2"]), fontsize=8.5,
                        fontweight="bold", color="#d62728",
                        xytext=(4, -9), textcoords="offset points")
    ax.axhline(0, color="#eee", zorder=0); ax.axvline(0, color="#eee", zorder=0)
    ax.set_xlabel("PC1  — the angelic axis  (← earthbound · exalted →)")
    ax.set_ylabel("PC2")
    axis_note = args.label or ("projected on response axis" if args.axis == "response"
                               else "axis refit on these means")
    ax.set_title(f"276 character archetypes on the Dionysian axis  "
                 f"(orders ρ={rho:.2f}; {axis_note})")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES_DIR / f"fig_atlas_cloud{sfx}.{ext}", dpi=150)
    plt.close(fig)

    # ── Fig: 1-D exaltation ranking ──
    fig, ax = plt.subplots(figsize=(10, 6))
    rng = np.random.default_rng(0)
    ax.scatter(arche_pc1, rng.uniform(-1, 1, len(arche_pc1)), s=18, c="#bbbbbb",
               alpha=0.5, edgecolors="none", label="276 archetypes")
    for r in rows:
        if r["kind"] == "order":
            ax.axvline(r["pc1"], color=SPHERE_COLOR[r["sphere"]], lw=1.4, alpha=0.9)
            ax.text(r["pc1"], 1.05 + 0.0, r["name"], rotation=90, fontsize=7,
                    va="bottom", ha="center", color=SPHERE_COLOR[r["sphere"]])
        elif r["kind"] == "anchor":
            ax.axvline(r["pc1"], color="#d62728", lw=1.6, ls="--", alpha=0.9)
            ax.text(r["pc1"], -1.15, f"[{r['name']}]", rotation=90, fontsize=7,
                    va="top", ha="center", color="#d62728")
    ax.set_yticks([]); ax.set_ylim(-2.2, 2.2)
    ax.set_xlabel("PC1 — exaltation  (← earthbound · exalted →)")
    ax.set_title("Where 276 characters fall on the angelic axis (orders & anchors marked)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES_DIR / f"fig_atlas_ranking{sfx}.{ext}", dpi=150)
    plt.close(fig)
    print(f"\nsaved → results/atlas_coords_{tag}{sfx}.csv + figures/fig_atlas_*{sfx}")


if __name__ == "__main__":
    main()
