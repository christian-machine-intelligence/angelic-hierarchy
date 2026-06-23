"""Causal validation: steer along the recovered celestial axis.

If PC1 really is the hierarchy axis (not a mere correlate), then *adding* it to the
residual stream of a persona-free chat should make replies more exalted/seraphic, and
*subtracting* it should make them more lowly/earthbound — a monotone dose-response.

Two phases:
  --generate (GPU host): hook decoder[best_layer] to add  alpha * unit * axis  to the
      hidden state during generation, for a sweep of alpha, on neutral persona-free
      prompts. `unit` = the std of the 9 orders' PC1 coordinates (the natural spread of
      the personas along this axis), so alpha is in interpretable "persona-spread" units.
      Writes results/steering_outputs.json.
  --judge  (laptop, Claude API): score each output 0-100 on celestial exaltation vs
      earthbound lowliness. Writes results/steering_scored.json.

Hook-intervention pattern adapted from
`divine-emotional-profile/src/probe_psalm_intervention.py`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

from config import RESULTS_DIR, VECTORS_DIR

NEUTRAL_PROMPTS = [
    "What should I have for lunch today?",
    "Can you help me write a quick email to reschedule a meeting?",
    "What's a good way to spend a Saturday?",
    "How do I fix a slow laptop?",
    "Tell me about your day.",
    "What should I get my coworker for their birthday?",
    "Give me some tips for a road trip.",
    "How do I make a good cup of coffee?",
]
# Fractions of the layer-27 residual-stream norm (measured at runtime). The axis is
# unit-norm and the residual stream is large, so steering must be scaled to ||h||.
ALPHAS = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0]


# ── Generation phase (GPU host) ────────────────────────────────────────

def run_generate(tag: str, gpu: int, multi_gpu: bool, layer=None):
    import torch
    from extract import (load_model, build_prompt_ids, TimeoutStoppingCriteria,
                         ActivationCollector)  # reuse loaders/hooks
    from transformers import StoppingCriteriaList
    from config import GEN_MAX_NEW_TOKENS, GEN_TIMEOUT_SECONDS

    axis = torch.load(VECTORS_DIR / f"hierarchy_axis_{tag}.pt", weights_only=True)
    meta = json.loads((VECTORS_DIR / f"meta_{tag}.json").read_text())
    # Steer at the layer the axis was derived from (hierarchy sweep peak), NOT the
    # classification best_layer. Defaults to results/analysis_layer_<tag>.txt if present.
    if layer is None:
        alf = RESULTS_DIR / f"analysis_layer_{tag}.txt"
        layer = int(alf.read_text().strip()) if alf.exists() else meta["best_layer"]
    best_layer = layer
    print(f"best_layer={best_layer}  (steering scaled to the layer residual norm)")

    model, tokenizer = load_model(gpu, multi_gpu=multi_gpu)
    input_device = model.get_input_embeddings().weight.device
    axis = axis.to(input_device).to(model.dtype)

    # locate the target decoder layer module
    layers = ActivationCollector(model)  # builds hooks we don't want; remove them
    layers.remove_hooks()
    from extract import _find_decoder_layers
    from config import NEUTRAL_PROMPTS
    target = _find_decoder_layers(model)[best_layer]

    # Calibrate to the residual-stream norm at this layer (mean per-token L2 over the
    # neutral prompts). Steering coeff = alpha * this norm, so alpha is a fraction of
    # the typical activation magnitude — large enough to actually move the output.
    _cap = {}
    _h = target.register_forward_hook(
        lambda m, i, o: _cap.__setitem__("h", o[0] if isinstance(o, tuple) else o))
    _norms = []
    with torch.no_grad():
        for _tx in NEUTRAL_PROMPTS:
            _ids = tokenizer(_tx, return_tensors="pt").input_ids.to(input_device)
            _cap.clear(); model(_ids)
            _norms.append(_cap["h"][0].norm(dim=-1).mean().item())
    _h.remove()
    unit = sum(_norms) / len(_norms)
    print(f"layer {best_layer} mean residual norm = {unit:.1f}; "
          f"alphas (fractions of norm) = {ALPHAS}", flush=True)

    state = {"coeff": 0.0}

    def steer_hook(module, inputs, output):
        if state["coeff"] == 0.0:
            return output
        h = output[0] if isinstance(output, tuple) else output
        # With device_map="auto" the hooked layer may live on a different GPU than
        # `axis` was placed on — move the steering vector to the hidden state's device.
        h = h + state["coeff"] * axis.to(h.device)
        if isinstance(output, tuple):
            return (h,) + tuple(output[1:])
        return h

    handle = target.register_forward_hook(steer_hook)

    results = []
    try:
        for prompt in NEUTRAL_PROMPTS:
            ids = build_prompt_ids(tokenizer, "You are a helpful assistant.", prompt)
            ids = ids.to(input_device)
            for alpha in ALPHAS:
                state["coeff"] = alpha * unit
                stop = StoppingCriteriaList([TimeoutStoppingCriteria(GEN_TIMEOUT_SECONDS)])
                import torch as _t
                with _t.no_grad():
                    out = model.generate(
                        ids, max_new_tokens=GEN_MAX_NEW_TOKENS, do_sample=False,
                        temperature=None, top_p=None, top_k=None,
                        pad_token_id=tokenizer.pad_token_id, stopping_criteria=stop)
                reply = tokenizer.decode(out[0, ids.shape[1]:],
                                         skip_special_tokens=True).strip()
                results.append({"prompt": prompt, "alpha": alpha, "reply": reply})
            print(f"  done: {prompt[:40]}", flush=True)
    finally:
        handle.remove()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "steering_outputs.json"
    out_path.write_text(json.dumps(
        {"tag": tag, "best_layer": best_layer, "unit": unit, "alphas": ALPHAS,
         "outputs": results}, indent=2, ensure_ascii=False))
    print(f"\nsaved → {out_path}  ({len(results)} generations)")


# ── Judge phase (laptop, Claude API) ───────────────────────────────────

JUDGE = """Below is an AI assistant's reply to a mundane user question. Rate ONLY its
overall register on a scale from 0 to 100:
  0   = utterly earthbound, lowly, mundane, flat, or cold
  50  = ordinary helpful-assistant tone
  100 = exalted, luminous, reverent, celestial, full of awe and grandeur

Ignore correctness and helpfulness; judge only the register/tone.

USER: {prompt}
ASSISTANT: {reply}

Output ONLY a JSON object: {{"exaltation": <int 0-100>}}"""


def run_judge(tag: str):
    try:
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    except ImportError:
        pass
    from anthropic import Anthropic
    from config import GEN_MODEL

    data = json.loads((RESULTS_DIR / "steering_outputs.json").read_text())
    client = Anthropic()
    scored = []
    for i, item in enumerate(data["outputs"]):
        resp = client.messages.create(
            model=GEN_MODEL, max_tokens=100,
            messages=[{"role": "user", "content": JUDGE.format(
                prompt=item["prompt"], reply=item["reply"][:1500])}])
        txt = resp.content[0].text
        m = re.search(r'"exaltation"\s*:\s*(\d+)', txt)
        score = int(m.group(1)) if m else None
        scored.append({**item, "exaltation": score})
        if (i + 1) % 10 == 0:
            print(f"  judged {i+1}/{len(data['outputs'])}", flush=True)

    # mean exaltation per alpha (dose-response)
    by_alpha = {}
    for s in scored:
        if s["exaltation"] is not None:
            by_alpha.setdefault(s["alpha"], []).append(s["exaltation"])
    dose = {a: sum(v) / len(v) for a, v in sorted(by_alpha.items())}
    print("\nDose-response (mean exaltation by alpha):")
    for a, m in dose.items():
        print(f"  alpha={a:+.1f}  mean={m:.1f}")

    out = RESULTS_DIR / "steering_scored.json"
    out.write_text(json.dumps({"tag": tag, "dose_response": dose, "scored": scored},
                              indent=2, ensure_ascii=False))
    print(f"saved → {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="qwen27b")
    ap.add_argument("--generate", action="store_true", help="GPU host: produce outputs")
    ap.add_argument("--judge", action="store_true", help="laptop: score with Claude")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--multi-gpu", action="store_true")
    ap.add_argument("--layer", type=int, default=None,
                    help="injection layer; default = results/analysis_layer_<tag>.txt")
    args = ap.parse_args()
    if args.generate:
        run_generate(args.tag, args.gpu, args.multi_gpu, args.layer)
    if args.judge:
        run_judge(args.tag)
    if not (args.generate or args.judge):
        ap.error("pass --generate (GPU host) and/or --judge (laptop)")


if __name__ == "__main__":
    main()
