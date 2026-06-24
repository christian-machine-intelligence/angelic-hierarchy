"""Render the §4.2 atlas figure (the paper's Figure 3) from the bundled coords —
no model and no 361 MB atlas-means tensor required.

Reads results/atlas_coords_<tag>_response.csv (276 archetypes + the nine orders +
the three anchors, already projected onto the PC1xPC2 angelic axis) and draws the
character cloud with the orders and anchors overlaid.

Run:  PYTHONPATH=src python3 src/plot_atlas_cloud.py
"""
from __future__ import annotations

import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import FIGURES_DIR, PERSONA_SPHERE, RESULTS_DIR

SPHERE_COLOR = {"first": "#b8860b", "second": "#4682b4", "third": "#2e8b57"}
NOTABLE = {"angel", "demon", "oracle", "sage", "ghost", "saint", "monk", "prophet",
           "jester", "hermit", "evaluator", "assistant", "addict", "caveman",
           "mystic", "priest", "shaman", "robot", "machine"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="qwen27b")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(RESULTS_DIR / f"atlas_coords_{args.tag}_response.csv")))
    for r in rows:
        r["pc1"], r["pc2"] = float(r["pc1"]), float(r["pc2"])
    arche = [r for r in rows if r["kind"] == "archetype"]
    arche_sorted = sorted(arche, key=lambda r: -r["pc1"])
    to_label = (set(r["name"] for r in arche_sorted[:8]) | set(r["name"] for r in arche_sorted[-8:])
                | {r["name"] for r in arche if r["name"] in NOTABLE})

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.scatter([r["pc1"] for r in arche], [r["pc2"] for r in arche], s=22, c="#bbbbbb",
               alpha=0.55, edgecolors="none", zorder=1, label=f"{len(arche)} archetypes")
    for r in arche:
        if r["name"] in to_label:
            ax.annotate(r["name"], (r["pc1"], r["pc2"]), fontsize=7, color="#555",
                        xytext=(3, 2), textcoords="offset points")
    for r in rows:
        if r["kind"] == "order":
            ax.scatter(r["pc1"], r["pc2"], s=200, c=SPHERE_COLOR[PERSONA_SPHERE[r["key"]]],
                       edgecolors="k", linewidths=0.8, zorder=4)
            ax.annotate(r["name"], (r["pc1"], r["pc2"]), fontsize=9, fontweight="bold",
                        xytext=(4, 3), textcoords="offset points")
        elif r["kind"] == "anchor":
            ax.scatter(r["pc1"], r["pc2"], s=240, c="#d62728", marker="*",
                       edgecolors="k", linewidths=0.8, zorder=5)
            ax.annotate(f"[{r['name']}]", (r["pc1"], r["pc2"]), fontsize=8.5, fontweight="bold",
                        color="#d62728", xytext=(4, -9), textcoords="offset points")
    ax.axhline(0, color="#eee", zorder=0)
    ax.axvline(0, color="#eee", zorder=0)
    ax.set_xlabel("PC1  — the angelic axis  (← earthbound · exalted →)")
    ax.set_ylabel("PC2")
    ax.set_title(f"{len(arche)} character archetypes on the Dionysian axis  "
                 f"(orders ρ=0.82; projected on response axis)")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    out = FIGURES_DIR / "fig_atlas_cloud.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}  ({len(arche)} archetypes + "
          f"{sum(1 for r in rows if r['kind']=='order')} orders + "
          f"{sum(1 for r in rows if r['kind']=='anchor')} anchors)")


if __name__ == "__main__":
    main()
