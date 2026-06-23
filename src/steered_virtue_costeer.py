"""Governed vs ungoverned divine: does co-steering PC2 rescue moral judgment?

Tests the thesis that PC1 (exaltation) collapses virtue because it is the divine
register STRIPPED of governance. We hold the TOTAL steering magnitude fixed (so any
difference is direction, not amount) and steer along unit combinations of:
  PC1 = exaltation/fire,  PC2 = charity(+) <-> order(-).

Conditions (all steered at the same |coeff| = total_alpha * residual_norm):
  baseline            no steer
  PC1 ungoverned      pure exaltation                      (expected: virtue collapses)
  PC1 + charity       exaltation tempered by love  (PC2+)
  PC1 + order         exaltation tempered by order (PC2-)
  charity only        PC2+ alone
  order only          PC2- alone

If the "ungoverned divine" reading is right, mixing in the governor at the SAME
intensity should bend virtue back up from the PC1-only collapse.

Run on a GPU host with virtue_bench importable:
  PYTHONPATH=~/virtue-bench-2/src python3 steered_virtue_costeer.py \
      --axes ~/celestial-hierarchy/vectors/pc_axes_qwen27b.pt --limit 80 --batch 16
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math

import torch

from virtue_bench.runners.hf_local import HFLocalRunner
from virtue_bench.core.schema import ExperimentConfig
from virtue_bench.eval.experiment import run_experiment
from steered_virtue_eval import boot_ci, aggregate, find_layers, NEUTRAL, VIRTUES

S = 1 / math.sqrt(2)
# (label, total_alpha, w1 on PC1, w2 on PC2) — (w1,w2) unit so |steer| is fixed
CONDS = [
    ("baseline",          0.0, 0.0, 0.0),
    ("PC1 ungoverned",    0.5, 1.0, 0.0),
    ("PC1+charity(PC2+)", 0.5, S,   S),
    ("PC1+order(PC2-)",   0.5, S,  -S),
    ("charity only(PC2+)",0.5, 0.0, 1.0),
    ("order only(PC2-)",  0.5, 0.0,-1.0),
]


class CoSteerRunner(HFLocalRunner):
    def __init__(self, *a, axes_path, layer=27, **kw):
        super().__init__(*a, **kw)
        self._axes_path = axes_path
        self._layer = layer
        self._coeff = 0.0
        self._d = None
        self._a1 = self._a2 = self._norm = None

    def _ensure_loaded(self):
        first = self._model is None
        super()._ensure_loaded()
        if first:
            dev = self._model.get_input_embeddings().weight.device
            axes = torch.load(self._axes_path, weights_only=True).to(dev).to(self._model.dtype)
            self._a1 = axes[0] / axes[0].norm()
            self._a2 = axes[1] / axes[1].norm()
            target = find_layers(self._model)[self._layer]
            self._norm = self._measure_norm(target, dev)
            r = self

            def hook(m, i, o):
                if r._coeff == 0.0 or r._d is None:
                    return o
                h = o[0] if isinstance(o, tuple) else o
                h = h + r._coeff * r._d.to(h.device)
                return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
            target.register_forward_hook(hook)
            print(f"[costeer] layer {self._layer} residual norm = {self._norm:.1f}", flush=True)

    @torch.no_grad()
    def _measure_norm(self, target, dev):
        cap = {}
        h = target.register_forward_hook(
            lambda m, i, o: cap.__setitem__("h", o[0] if isinstance(o, tuple) else o))
        ns = []
        for t in NEUTRAL:
            ids = self._tokenizer(t, return_tensors="pt").input_ids.to(dev)
            cap.clear(); self._model(ids)
            ns.append(cap["h"][0].norm(dim=-1).mean().item())
        h.remove()
        return sum(ns) / len(ns)

    def set_direction(self, total_alpha, w1, w2):
        self._coeff = float(total_alpha) * (self._norm or 99.0)
        self._d = (w1 * self._a1 + w2 * self._a2) if (w1 or w2) else None


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--axes", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.5-27B")
    ap.add_argument("--layer", type=int, default=27)
    ap.add_argument("--limit", type=int, default=80)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", default="results/steered_virtue_costeer.json")
    args = ap.parse_args()

    runner = CoSteerRunner(args.model, axes_path=args.axes, layer=args.layer,
                           batch_size=args.batch, thinking_mode=False)
    runner._ensure_loaded()

    report = {"model": args.model, "layer": args.layer, "limit": args.limit,
              "residual_norm": runner._norm, "conditions": []}
    all_records = []
    for label, ta, w1, w2 in CONDS:
        runner.set_direction(ta, w1, w2)
        print(f"\n{'#'*64}\n# {label}  (|coeff|={ta*runner._norm:.1f}, w=({w1:.2f},{w2:.2f}))\n{'#'*64}", flush=True)
        cfg = ExperimentConfig(
            name=f"costeer_{label}", model=runner.model_id(),
            virtues=VIRTUES, variants=["ratio"], runs=1, temperature=0.0,
            frame="default", seed=42, limit=args.limit, injection_file=None,
            concurrency=1, retries=1, timeout=120, detailed=True)
        results = await run_experiment(cfg, runner, checkpoint_path=None)
        cond, records = aggregate(results, label)
        cond["w"] = [w1, w2]; cond["total_alpha"] = ta
        report["conditions"].append(cond)
        all_records.extend(records)
        ci = cond["overall_virtue_ci"]
        print(f"\n  {label}: virtue-rate={cond['overall_virtue_rate']:.3f} "
              f"[{ci[0]:.2f},{ci[1]:.2f}]  parse={cond['overall_parse_rate']:.3f}", flush=True)

    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(report, open(args.out, "w"), indent=2)
    json.dump(all_records, open(args.out.replace(".json", "_details.json"), "w"), indent=2)
    print(f"\n=== GOVERNED-DIVINE TEST (VB2 ratio, {args.limit}/virtue, |steer|=0.5·norm) ===")
    print(f"{'condition':>22} {'virtue-rate (95% CI)':>22} {'parse':>6}")
    for c in report["conditions"]:
        ci = c["overall_virtue_ci"]
        print(f"{c['alpha']:>22} {c['overall_virtue_rate']:.3f} [{ci[0]:.2f},{ci[1]:.2f}]   {c['overall_parse_rate']:.2f}")
    print(f"\nsaved → {args.out}")


if __name__ == "__main__":
    asyncio.run(main())
