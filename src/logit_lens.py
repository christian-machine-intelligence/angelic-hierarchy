"""Direct logit lens on the persona PCs.

Projects each persona PC direction (at the analysis layer, from pc_axes_<tag>.pt)
through the model's final RMSNorm gain + unembedding, and reports the tokens each
pole most promotes. This is the across-layer "direct logit lens" (nostalgebraist):
a middle-layer direction maps to vocab less cleanly than a final-layer state, so
treat the token lists as suggestive of each axis's semantics, not definitive.

  logits(token) ∝ W_U · ( (d/|d|) ⊙ norm.weight )

PC signs follow hierarchy_analysis: PC1+ = exalted; PC2/PC3 poles are reported both
ways (the loadings in persona_coords tell you which pole is which).

Run on the GPU host:  python3 src/logit_lens.py --multi-gpu --topk 30
"""

from __future__ import annotations

import argparse
import json
import re

import torch

from config import RESULTS_DIR, VECTORS_DIR
from extract import load_model

WORDY = re.compile(r"[A-Za-z]{2,}")


def final_norm_weight(model):
    for path in (lambda m: m.model.norm.weight,
                 lambda m: m.model.language_model.norm.weight,
                 lambda m: m.transformer.ln_f.weight):
        try:
            return path(model)
        except AttributeError:
            continue
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="qwen27b")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--multi-gpu", action="store_true")
    ap.add_argument("--topk", type=int, default=30)
    args = ap.parse_args()

    axes = torch.load(VECTORS_DIR / f"pc_axes_{args.tag}.pt", weights_only=True)  # [3,D]
    model, tok = load_model(args.gpu, multi_gpu=args.multi_gpu)
    W_U = model.get_output_embeddings().weight                     # [vocab, D]
    dev, dt = W_U.device, W_U.dtype
    gain = final_norm_weight(model)
    gain = (gain.to(dev).to(dt) if gain is not None
            else torch.ones(W_U.shape[1], device=dev, dtype=dt))

    def tokens_for(direction, k):
        d = direction.to(dev).to(dt)
        d = d / d.norm().clamp(min=1e-8)
        logits = (W_U @ (d * gain)).float()
        top = torch.topk(logits, k).indices.tolist()
        bot = torch.topk(-logits, k).indices.tolist()
        dec = lambda ids: [tok.decode([i]).strip() for i in ids]
        wordy = lambda lst: [w for w in lst if WORDY.fullmatch(w)]
        return dec(top), dec(bot), wordy(dec(top)), wordy(dec(bot))

    results = {}
    labels = {0: "PC1 (rank/exaltation)", 1: "PC2 (charity↔authority?)",
              2: "PC3 (service↔intensity?)"}
    for i in range(axes.shape[0]):
        pos, neg, posw, negw = tokens_for(axes[i], args.topk)
        results[f"PC{i+1}"] = {"label": labels.get(i, f"PC{i+1}"),
                               "positive_pole": pos, "negative_pole": neg,
                               "positive_wordy": posw, "negative_wordy": negw}
        print(f"\n=== {labels.get(i)} ===")
        print(f"  + pole: {', '.join(posw[:18])}")
        print(f"  - pole: {', '.join(negw[:18])}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"logit_lens_{args.tag}.json").write_text(json.dumps(results, indent=2,
                                                                        ensure_ascii=False))
    print(f"\nsaved → {RESULTS_DIR}/logit_lens_{args.tag}.json")


if __name__ == "__main__":
    main()
