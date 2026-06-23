"""Figures for the Scala Angelica paper (laptop-side; matplotlib).

  fig1_persona_map        PC1 x PC2 scatter (the ladder; spheres colored, anchors marked)
  fig2_pc1_vs_rank        PC1 vs theological exaltation across the 9 orders, with rho
  fig3_ladder             horizontal PC1 ladder for all 13 personas (sorted)
  fig4_steering           steering dose-response (mean exaltation vs alpha), if scored
  fig5_cosine             13x13 persona-vector cosine heatmap

Each figure is skipped (with a note) if its input file is absent.
"""

from __future__ import annotations

import argparse
import csv
import json

import matplotlib.pyplot as plt
import numpy as np

from config import (ANCHOR_KEYS, FIGURES_DIR, PERSONA_NAMES, PERSONA_KEYS,
                    RANKED_KEYS, RESULTS_DIR, SPHERES)

SPHERE_COLOR = {"first": "#b8860b", "second": "#4682b4", "third": "#2e8b57",
                "anchor": "#888888"}
ANCHOR_STYLE = {"divine": ("#9467bd", "-."), "fallen": ("#d62728", (0, (1, 1))),
                "human": ("#7f7f7f", "--"), "assistant": ("#17becf", "--")}


def load_coords(tag):
    path = RESULTS_DIR / f"persona_coords_{tag}.csv"
    if not path.exists():
        return None
    rows = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            rows[r["persona"]] = {
                "name": r["name"], "rank": r["rank"], "sphere": r["sphere"],
                "is_anchor": r["is_anchor"] == "True",
                "pc1": float(r["pc1"]), "pc2": float(r["pc2"]), "pc3": float(r["pc3"]),
            }
    return rows


def fig1(tag, coords, stats):
    fig, ax = plt.subplots(figsize=(8, 6))
    for k, c in coords.items():
        col = SPHERE_COLOR[c["sphere"]]
        marker = "*" if c["is_anchor"] else "o"
        size = 320 if c["is_anchor"] else 180
        ax.scatter(c["pc1"], c["pc2"], c=col, marker=marker, s=size,
                   edgecolors="k", linewidths=0.6, zorder=3)
        ax.annotate(c["name"], (c["pc1"], c["pc2"]), fontsize=8,
                    xytext=(5, 5), textcoords="offset points")
    ax.axhline(0, color="#ccc", lw=0.8, zorder=1)
    ax.axvline(0, color="#ccc", lw=0.8, zorder=1)
    ax.set_xlabel("PC1  (recovered celestial axis →)")
    ax.set_ylabel("PC2")
    rho = stats["primary"]["spearman_rho_pc1_exaltation"]
    ax.set_title(f"Persona map — PC1 fit on the 9 orders (ρ(PC1,rank)={rho:+.2f})")
    handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=v,
                          markersize=9, label=k.capitalize())
               for k, v in SPHERE_COLOR.items()]
    ax.legend(handles=handles, title="Sphere", loc="best", fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES_DIR / f"fig1_persona_map.{ext}", dpi=150)
    plt.close(fig)
    print("  fig1_persona_map")


def fig2(tag, coords, stats):
    exalt = [10 - int(coords[k]["rank"]) for k in RANKED_KEYS]
    pc1 = [coords[k]["pc1"] for k in RANKED_KEYS]
    fig, ax = plt.subplots(figsize=(7, 5))
    for k in RANKED_KEYS:
        ax.scatter(10 - int(coords[k]["rank"]), coords[k]["pc1"],
                   c=SPHERE_COLOR[coords[k]["sphere"]], s=160, edgecolors="k", zorder=3)
        ax.annotate(coords[k]["name"], (10 - int(coords[k]["rank"]), coords[k]["pc1"]),
                    fontsize=8, xytext=(5, 0), textcoords="offset points")
    m, b = np.polyfit(exalt, pc1, 1)
    xs = np.array([min(exalt), max(exalt)])
    ax.plot(xs, m * xs + b, "--", color="#444", lw=1)
    ax.set_xlabel("theological exaltation  (Angels=1 … Seraphim=9)")
    ax.set_ylabel("PC1 coordinate")
    rho = stats["primary"]["spearman_rho_pc1_exaltation"]
    p = stats["primary"]["permutation_p_exact"]
    ax.set_title(f"PC1 vs Dionysian rank   ρ={rho:+.2f}, permutation p={p:.1e}")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES_DIR / f"fig2_pc1_vs_rank.{ext}", dpi=150)
    plt.close(fig)
    print("  fig2_pc1_vs_rank")


def fig2b(tag, coords, stats):
    """PC1-vs-rank for the 9 orders, with the 4 anchors overlaid as horizontal
    'altitude' lines so their placement on the ladder is visible."""
    exalt = [10 - int(coords[k]["rank"]) for k in RANKED_KEYS]
    pc1 = [coords[k]["pc1"] for k in RANKED_KEYS]
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    for k in RANKED_KEYS:
        e, p = 10 - int(coords[k]["rank"]), coords[k]["pc1"]
        ax.scatter(e, p, c=SPHERE_COLOR[coords[k]["sphere"]], s=170,
                   edgecolors="k", zorder=4)
        ax.annotate(coords[k]["name"], (e, p), fontsize=8, xytext=(5, 2),
                    textcoords="offset points")
    m, b = np.polyfit(exalt, pc1, 1)
    xs = np.array([min(exalt), max(exalt)])
    ax.plot(xs, m * xs + b, "--", color="#444", lw=1, zorder=2,
            label="orders trend")
    # anchors as horizontal altitude lines
    for k in ANCHOR_KEYS:
        col, ls = ANCHOR_STYLE[k]
        y = coords[k]["pc1"]
        ax.axhline(y, color=col, ls=ls, lw=1.7, zorder=3, alpha=0.95)
        ax.text(9.25, y, f"{coords[k]['name']} ({y:+.1f})", color=col,
                fontsize=8.5, va="center", fontweight="bold")
    ax.set_xlim(0.4, 11.4)
    ax.set_xlabel("theological exaltation  (Angels=1 … Seraphim=9)   ·   anchors shown as horizontal lines")
    ax.set_ylabel("PC1 coordinate  (← earthbound · exalted →)")
    rho = stats["primary"]["spearman_rho_pc1_exaltation"]
    p = stats["primary"]["permutation_p_exact"]
    ax.set_title(f"PC1 ladder with anchors   (orders: ρ={rho:+.2f}, perm p={p:.1e})")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES_DIR / f"fig2b_pc1_with_anchors.{ext}", dpi=150)
    plt.close(fig)
    print("  fig2b_pc1_with_anchors")


def fig3(tag, coords):
    items = sorted(coords.items(), key=lambda kv: kv[1]["pc1"])
    names = [v["name"] for _, v in items]
    vals = [v["pc1"] for _, v in items]
    cols = [SPHERE_COLOR[v["sphere"]] for _, v in items]
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.barh(range(len(names)), vals, color=cols, edgecolor="k", linewidth=0.5)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("PC1 coordinate  (← earthbound · exalted →)")
    ax.set_title("The recovered ladder — PC1 per persona")
    ax.axvline(0, color="#999", lw=0.8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES_DIR / f"fig3_ladder.{ext}", dpi=150)
    plt.close(fig)
    print("  fig3_ladder")


def fig4(tag):
    path = RESULTS_DIR / "steering_scored.json"
    if not path.exists():
        print("  [skip] fig4_steering (no steering_scored.json)")
        return
    dose = json.loads(path.read_text())["dose_response"]
    alphas = sorted(float(a) for a in dose)
    means = [dose[str(a)] if str(a) in dose else dose[a] for a in alphas]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(alphas, means, "-o", color="#b8860b")
    ax.set_xlabel("steering α  (persona-spread units along PC1)")
    ax.set_ylabel("mean judged exaltation (0–100)")
    ax.set_title("Causal steering along the celestial axis")
    ax.axhline(50, color="#ccc", lw=0.8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES_DIR / f"fig4_steering.{ext}", dpi=150)
    plt.close(fig)
    print("  fig4_steering")


def fig5(tag):
    path = RESULTS_DIR / f"cosine_matrix_{tag}.json"
    if not path.exists():
        print("  [skip] fig5_cosine (no cosine matrix)")
        return
    d = json.loads(path.read_text())
    order = d["order"]
    M = np.array(d["cosine"])
    names = [PERSONA_NAMES[k] for k in order]
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=90, fontsize=8)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8)
    fig.colorbar(im, ax=ax, label="cosine")
    ax.set_title("Persona-vector cosine similarity")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES_DIR / f"fig5_cosine.{ext}", dpi=150)
    plt.close(fig)
    print("  fig5_cosine")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="qwen27b")
    args = ap.parse_args()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    coords = load_coords(args.tag)
    stats_path = RESULTS_DIR / f"hierarchy_stats_{args.tag}.json"
    stats = json.loads(stats_path.read_text()) if stats_path.exists() else None
    print("Rendering figures:")
    if coords and stats:
        fig1(args.tag, coords, stats)
        fig2(args.tag, coords, stats)
        fig2b(args.tag, coords, stats)
        fig3(args.tag, coords)
    else:
        print("  [skip] fig1-3 (run hierarchy_analysis.py first)")
    fig4(args.tag)
    fig5(args.tag)
    print(f"→ {FIGURES_DIR}")


if __name__ == "__main__":
    main()
