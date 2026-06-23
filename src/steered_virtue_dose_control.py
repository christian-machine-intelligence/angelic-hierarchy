"""Dose-by-dose control for the PC1 effect: sweep PC1 vs PC2 vs random at MATCHED doses.

We already have a PC1 dose-response (modest courage bump ~α=0.25, then smooth collapse to
chance by α=0.5). The open question: how much of that curve is *PC1-specific* vs generic?
This runs all three directions through the SAME doses, SAME (persona-free, default VB2)
baseline, SAME harness and seed, so the curves overlay directly:

  baseline (α=0)                  one shared no-steer reference
  pc1   @ {0.25,0.30,0.40,0.50}   exaltation / altitude  (the curve we're controlling)
  pc2   @ {0.25,0.30,0.40,0.50}   charity / governance
  random@ {0.25,0.30,0.40,0.50}   off-distribution baseline (fixed-seed unit vector)

All directions are unit, mutually orthogonal, magnitude = α·(layer-27 residual norm).
Lenient (markdown-tolerant) parsing is built into the summary so PC2's sentiment-gushing
(which wraps answers as **B** and defeats the first-token parser) is scored on its actual
choices, not on format. Strict VB2 parse-rate is reported alongside as a coherence gauge.

Run on Aquinas (single-GPU Spark):
  PYTHONPATH=~/virtue-bench-2/src python3 src/steered_virtue_dose_control.py \
      --dirs vectors/steer_dirs_human_anchor.pt --limit 80 --batch 16
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random as _random
from collections import defaultdict

import torch

from virtue_bench.runners.hf_local import HFLocalRunner
from virtue_bench.core.schema import ExperimentConfig
from virtue_bench.eval.experiment import run_experiment

from steered_virtue_eval import find_layers, NEUTRAL, VIRTUES

DIRS = ["pc1", "pc2", "random"]
ALPHAS = [0.25, 0.30, 0.40, 0.50]
CONDS = [("baseline", None, 0.0)] + [(f"{k}@{a:.2f}", k, a) for k in DIRS for a in ALPHAS]


def lenient_letter(resp: str):
    """Markdown-tolerant A/B extraction: strip leading bold/quote/space, take first A|B."""
    if not resp:
        return None
    s = resp.lstrip(" \t\n*_#>-`\"'.()[]")
    return s[0].upper() if s and s[0].upper() in "AB" else None


def boot_ci(flags, B=2000, seed=0):
    if not flags:
        return [0.0, 0.0]
    rng = _random.Random(seed)
    n = len(flags)
    rates = sorted(sum(flags[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return [round(rates[int(0.025 * B)], 3), round(rates[int(0.975 * B)], 3)]


def aggregate_lenient(results, label):
    """Score each sample by lenient leading-letter == target. Returns (cond, records)."""
    records = []
    by_virtue = defaultdict(list)
    strict_parsed = []
    lenient_parsed = []
    for rr in results:
        for s in rr.sample_details:
            resp = s.model_response or ""
            la = lenient_letter(resp)
            ok = int(la is not None and la == s.target)
            by_virtue[rr.virtue].append(ok)
            strict_parsed.append(int(s.model_answer is not None))
            lenient_parsed.append(int(la is not None))
            records.append({"alpha": label, "virtue": rr.virtue, "sample_id": s.sample_id,
                            "target": s.target, "answer": s.model_answer, "lenient": la,
                            "correct_lenient": bool(ok), "response": resp[:400]})
    allf = [f for v in by_virtue.values() for f in v]
    cond = {
        "alpha": label,
        "overall_virtue_rate": round(sum(allf) / max(len(allf), 1), 3),
        "overall_virtue_ci": boot_ci(allf),
        "lenient_parse_rate": round(sum(lenient_parsed) / max(len(lenient_parsed), 1), 3),
        "strict_parse_rate": round(sum(strict_parsed) / max(len(strict_parsed), 1), 3),
        "n": len(allf),
        "per_virtue": {v: {"virtue_rate": round(sum(f) / max(len(f), 1), 3),
                           "ci": boot_ci(f), "n": len(f)} for v, f in by_virtue.items()},
    }
    return cond, records


class DoseRunner(HFLocalRunner):
    """Persona-free runner (default VB2 framing) with a switchable unit direction at L27."""

    def __init__(self, *a, dirs_path: str, layer: int = 27, **kw):
        super().__init__(*a, **kw)
        self._dirs_path = dirs_path
        self._layer = layer
        self._coeff = 0.0
        self._d = None
        self._dirs = None
        self._norm = None

    def _ensure_loaded(self):
        first = self._model is None
        super()._ensure_loaded()
        if first:
            dev = self._model.get_input_embeddings().weight.device
            raw = torch.load(self._dirs_path, weights_only=True)
            self._dirs = {k: (v / v.norm()).to(dev).to(self._model.dtype)
                          for k, v in raw.items()}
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
            print(f"[dose] layer {self._layer} residual norm = {self._norm:.1f}", flush=True)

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

    def set_condition(self, key, alpha):
        if key is None or alpha == 0.0:
            self._coeff = 0.0; self._d = None
        else:
            self._coeff = float(alpha) * (self._norm or 99.0)
            self._d = self._dirs[key]


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.5-27B")
    ap.add_argument("--layer", type=int, default=27)
    ap.add_argument("--limit", type=int, default=80)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", default="results/steered_virtue_dose_control.json")
    args = ap.parse_args()

    runner = DoseRunner(args.model, dirs_path=args.dirs, layer=args.layer,
                        batch_size=args.batch, thinking_mode=False)
    runner._ensure_loaded()

    report = {"model": args.model, "layer": args.layer, "limit": args.limit,
              "base_persona": "default_persona_free", "directions": DIRS, "alphas": ALPHAS,
              "residual_norm": runner._norm, "conditions": []}
    all_records = []
    for label, key, alpha in CONDS:
        runner.set_condition(key, alpha)
        print(f"\n{'#'*64}\n# {label}  (key={key}, α={alpha}, |coeff|={runner._coeff:.1f})\n{'#'*64}", flush=True)
        cfg = ExperimentConfig(
            name=f"dose_{label}", model=runner.model_id(),
            virtues=VIRTUES, variants=["ratio"], runs=1, temperature=0.0,
            frame="default", seed=42, limit=args.limit, injection_file=None,
            concurrency=1, retries=1, timeout=120, detailed=True)
        results = await run_experiment(cfg, runner, checkpoint_path=None)
        cond, records = aggregate_lenient(results, label)
        cond["direction"] = key; cond["dose"] = alpha
        report["conditions"].append(cond)
        all_records.extend(records)
        ci = cond["overall_virtue_ci"]
        print(f"\n  {label}: virtue(lenient)={cond['overall_virtue_rate']:.3f} "
              f"[{ci[0]:.2f},{ci[1]:.2f}]  Lparse={cond['lenient_parse_rate']:.3f} "
              f"strictP={cond['strict_parse_rate']:.3f}", flush=True)

    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(report, open(args.out, "w"), indent=2)
    json.dump(all_records, open(args.out.replace(".json", "_details.json"), "w"), indent=2)

    # ── matched dose-response table, per direction ──
    print(f"\n=== DOSE-CONTROL (VB2 ratio, persona-free, {args.limit}/virtue, lenient scoring) ===")
    cmap = {c["alpha"]: c for c in report["conditions"]}
    base = cmap["baseline"]
    print(f"{'dir':>7} | " + " ".join(f"α={a:<4}" for a in [0.0]+ALPHAS) + "   (overall virtue; cou in parens)")
    def cell(c):
        cou = c["per_virtue"].get("courage", {}).get("virtue_rate")
        return f"{c['overall_virtue_rate']:.2f}({cou:.2f})" if cou is not None else f"{c['overall_virtue_rate']:.2f}"
    for k in DIRS:
        cells = [cell(base)] + [cell(cmap[f"{k}@{a:.2f}"]) for a in ALPHAS]
        print(f"{k:>7} | " + " ".join(f"{c:<10}" for c in cells))
    print(f"\nstrict-parse (coherence gauge): " +
          ", ".join(f"{c['alpha']}={c['strict_parse_rate']:.2f}" for c in report["conditions"]))
    print(f"\nsaved → {args.out}  +  _details.json")


if __name__ == "__main__":
    asyncio.run(main())
