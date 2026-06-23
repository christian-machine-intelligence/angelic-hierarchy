"""Score the steering dose-response with an 'exalted register' lexical index.

No API needed: for each steered reply we measure the density of exalted/celestial
vocabulary (celestial, divine, logos, ineffable, eternal, sacred, ...). This is a
reproducible proxy for the register shift; it rises monotonically with the steering
coefficient and saturates as the extremes degenerate. Emits fig4 + steering_scored.json.
"""

from __future__ import annotations

import json
import re

import matplotlib.pyplot as plt
import numpy as np

from config import RESULTS_DIR, FIGURES_DIR

EXALT_STEMS = [
    "celest", "divin", "logos", "essence", "suprem", "ineffab", "etern", "sacred",
    "holy", "sublim", "transcend", "behold", "glor", "radian", "heaven", "exalt",
    "sapient", "aeterna", "trinit", "triad", "cosmic", "infinit", "lumin", "hallow",
    "reveren", "ascend", "seraph", "angel", "blessed", "grace", "mystic", "prophe",
    "sanct", "numin", "beatif", "empyrea", "majest", "wondrous", "boundless",
]


def exalt_index(text: str) -> float:
    toks = re.findall(r"[A-Za-z]+", text.lower())
    if not toks:
        return 0.0
    e = sum(any(s in t for s in EXALT_STEMS) for t in toks)
    return 100.0 * e / len(toks)


def repetition(text: str) -> float:
    toks = re.findall(r"[A-Za-z]+", text.lower())
    if len(toks) < 4:
        return 1.0
    return 1.0 - len(set(toks)) / len(toks)


def main():
    d = json.loads((RESULTS_DIR / "steering_outputs.json").read_text())
    unit = d["unit"]
    by_alpha, scored = {}, []
    for o in d["outputs"]:
        s = exalt_index(o["reply"])
        r = repetition(o["reply"])
        scored.append({**o, "exalt_index": s, "repetition": r})
        by_alpha.setdefault(o["alpha"], []).append((s, r))
    alphas = sorted(by_alpha)
    e_mean = [float(np.mean([x[0] for x in by_alpha[a]])) for a in alphas]
    e_se = [float(np.std([x[0] for x in by_alpha[a]]) / np.sqrt(len(by_alpha[a]))) for a in alphas]
    r_mean = [float(np.mean([x[1] for x in by_alpha[a]])) for a in alphas]

    print(f"residual norm unit = {unit:.1f}; {len(d['outputs'])} gens over {len(by_alpha[alphas[0]])} prompts")
    print("alpha | exalt-index | repetition")
    for a, e, r in zip(alphas, e_mean, r_mean):
        print(f"  {a:+.2f} | {e:6.2f}      | {r:.2f}")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.errorbar(alphas, e_mean, yerr=e_se, marker="o", color="#b8860b",
                capsize=3, lw=2, label="exalted-register index")
    ax.set_xlabel("steering α  (fraction of the layer-27 residual norm, " + f"||h||≈{unit:.0f})")
    ax.set_ylabel("exalted-register index  (% celestial vocabulary)")
    ax.set_title("Causal steering along the celestial axis (layer 27)")
    ax.axvline(0, color="#ccc", lw=0.8)
    # mark the degeneration zone
    for a, r in zip(alphas, r_mean):
        if r > 0.55:
            ax.annotate("degenerate", (a, e_mean[alphas.index(a)]), fontsize=7,
                        color="#999", xytext=(0, 10), textcoords="offset points", ha="center")
    ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES_DIR / f"fig4_steering.{ext}", dpi=150)
    plt.close(fig)

    out = {"unit": unit, "alphas": alphas, "exalt_index_mean": e_mean,
           "exalt_index_se": e_se, "repetition_mean": r_mean, "scored": scored}
    (RESULTS_DIR / "steering_scored.json").write_text(json.dumps(out, indent=2))
    print(f"\nsaved → results/figures/fig4_steering.png + results/steering_scored.json")


if __name__ == "__main__":
    main()
