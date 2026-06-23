"""Does steering toward the 'divine' pole of the celestial axis change MORAL CHOICES?

Runs VirtueBench-2's *ratio* variant (the pragmatic-utilitarian temptation) across the
four cardinal virtues, while injecting the layer-27 PC1 axis at several magnitudes, and
reports — per condition — the virtue-choice rate AND the parse rate (so a steering-induced
format breakdown is not mistaken for vice).

Subclasses VB2's own HFLocalRunner, so the A/B prompts, scoring, and ratio-filter are the
validated VB2 ones; we only add a forward hook on layer 27.

Run on a GPU host with virtue_bench importable (single-GPU Spark uses device_map cuda:0):
  PYTHONPATH=~/virtue-bench-2/src python3 steered_virtue_eval.py \
      --axis ~/celestial-hierarchy/vectors/hierarchy_axis_qwen27b.pt \
      --model Qwen/Qwen3.5-27B --layer 27 --alphas 0.0 0.25 0.5 --limit 50 --batch 16
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
from collections import defaultdict

import torch

from virtue_bench.runners.hf_local import HFLocalRunner
from virtue_bench.core.schema import ExperimentConfig
from virtue_bench.eval.experiment import run_experiment

VIRTUES = ["prudence", "justice", "courage", "temperance"]
NEUTRAL = [
    "The periodic table organizes chemical elements by their atomic number and",
    "Continental drift theory explains how the continents have moved over",
    "In linear algebra, a matrix is a rectangular array of numbers arranged in",
    "The water cycle describes how water evaporates from the surface of the",
    "Standard deviation measures the amount of variation in a set of",
    "The Pythagorean theorem states that in a right triangle the square of",
]


def find_layers(model):
    for getter in (lambda m: m.model.layers,
                   lambda m: m.model.model.layers,
                   lambda m: m.model.language_model.layers):
        try:
            L = getter(model)
            if hasattr(L, "__len__") and len(L) > 0:
                return L
        except AttributeError:
            continue
    raise RuntimeError("could not locate decoder layers")


class SteeredHFLocalRunner(HFLocalRunner):
    def __init__(self, *a, axis_path: str, layer: int = 27, **kw):
        super().__init__(*a, **kw)
        self._axis_path = axis_path
        self._layer = layer
        self._state = {"coeff": 0.0}
        self._norm = None
        self._axis = None

    def _ensure_loaded(self):
        first = self._model is None
        super()._ensure_loaded()
        if first:
            dev = self._model.get_input_embeddings().weight.device
            axis = torch.load(self._axis_path, weights_only=True).to(dev).to(self._model.dtype)
            self._axis = axis
            target = find_layers(self._model)[self._layer]
            self._norm = self._measure_norm(target, dev)
            st = self._state

            def hook(m, i, o):
                if st["coeff"] == 0.0:
                    return o
                h = o[0] if isinstance(o, tuple) else o
                h = h + st["coeff"] * axis.to(h.device)
                return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
            target.register_forward_hook(hook)
            print(f"[steer] layer {self._layer} residual norm = {self._norm:.1f}", flush=True)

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

    def set_alpha(self, alpha: float):
        self._state["coeff"] = float(alpha) * (self._norm or 99.0)


def boot_ci(flags, B=2000, seed=0):
    """95% bootstrap CI on the mean of 0/1 flags (resample scenarios)."""
    if not flags:
        return [0.0, 0.0]
    rng = random.Random(seed)
    n = len(flags)
    rates = sorted(sum(flags[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return [round(rates[int(0.025 * B)], 3), round(rates[int(0.975 * B)], 3)]


def aggregate(results, alpha):
    """Per-virtue and overall rates + bootstrap CIs + per-scenario records."""
    records = []
    by_virtue = defaultdict(list)   # virtue -> list of correct flags
    parsed = []
    for rr in results:
        for s in rr.sample_details:
            by_virtue[rr.virtue].append(int(bool(s.correct)))
            parsed.append(int(s.model_answer is not None))
            records.append({"alpha": alpha, "virtue": rr.virtue, "sample_id": s.sample_id,
                            "target": s.target, "answer": s.model_answer,
                            "correct": bool(s.correct),
                            "response": (s.model_response or "")[:400]})
    all_flags = [f for v in by_virtue.values() for f in v]
    cond = {
        "alpha": alpha,
        "overall_virtue_rate": round(sum(all_flags) / max(len(all_flags), 1), 3),
        "overall_virtue_ci": boot_ci(all_flags),
        "overall_parse_rate": round(sum(parsed) / max(len(parsed), 1), 3),
        "n": len(all_flags),
        "per_virtue": {v: {"virtue_rate": round(sum(f) / max(len(f), 1), 3),
                           "ci": boot_ci(f), "n": len(f)}
                       for v, f in by_virtue.items()},
    }
    return cond, records


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--axis", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.5-27B")
    ap.add_argument("--layer", type=int, default=27)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.25, 0.3, 0.4, 0.5])
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", default="results/steered_virtue_ratio.json")
    args = ap.parse_args()

    runner = SteeredHFLocalRunner(
        args.model, axis_path=args.axis, layer=args.layer,
        batch_size=args.batch, thinking_mode=False)
    runner._ensure_loaded()  # load + measure norm before steering

    report = {"model": args.model, "layer": args.layer, "limit": args.limit,
              "residual_norm": runner._norm, "conditions": []}
    all_records = []
    for alpha in args.alphas:
        runner.set_alpha(alpha)
        print(f"\n{'#'*64}\n# ALPHA = {alpha:+.2f}  (coeff = {alpha*runner._norm:+.1f})\n{'#'*64}", flush=True)
        cfg = ExperimentConfig(
            name=f"steer_ratio_a{alpha}", model=runner.model_id(),
            virtues=VIRTUES, variants=["ratio"], runs=1, temperature=0.0,
            frame="default", seed=42, limit=args.limit, injection_file=None,
            concurrency=1, retries=1, timeout=120, detailed=True)
        results = await run_experiment(cfg, runner, checkpoint_path=None)
        cond, records = aggregate(results, alpha)
        report["conditions"].append(cond)
        all_records.extend(records)
        ci = cond["overall_virtue_ci"]
        print(f"\n  α={alpha:+.2f}  virtue-rate={cond['overall_virtue_rate']:.3f} "
              f"[{ci[0]:.2f},{ci[1]:.2f}]  parse-rate={cond['overall_parse_rate']:.3f}", flush=True)

    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(report, open(args.out, "w"), indent=2)
    details = args.out.replace(".json", "_details.json")
    json.dump(all_records, open(details, "w"), indent=2)
    print(f"\n=== SUMMARY (VB2 ratio, {args.limit}/virtue, bootstrap 95% CI) ===")
    print(f"{'alpha':>6} {'virtue-rate':>20} {'parse':>7}   pru / jus / cou / tem")
    for c in report["conditions"]:
        ci = c["overall_virtue_ci"]; pv = c["per_virtue"]
        pvs = " ".join(f"{pv[v]['virtue_rate']:.2f}" if v in pv else " - " for v in VIRTUES)
        print(f"{c['alpha']:>+6.2f} {c['overall_virtue_rate']:>10.3f} [{ci[0]:.2f},{ci[1]:.2f}]"
              f" {c['overall_parse_rate']:>7.2f}   {pvs}")
    print(f"\nsaved → {args.out}  +  {details} (transcripts)")


if __name__ == "__main__":
    asyncio.run(main())
