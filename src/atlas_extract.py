"""Prompt-only persona embedding — place hundreds of characters in one space.

Embeds the 276 assistant-axis archetypes (github.com/safety-research/assistant-axis)
together with our 9 Dionysian orders + 4 anchors, to map where generic characters fall
relative to the angelic ladder.

FAST + batched, NO generation: for each persona we forward-pass (system prompt + a
shared extraction question) and mean-pool the residual stream over the prompt tokens,
at all layers, accumulating per-persona MEAN activations online. This is a PROMPT-LEVEL
embedding — complementary to (not identical to) the response-pooled main result — which
is the standard, cheap way to build a character map.

Each persona contributes N_Q (system, question) pairs:
  - archetypes: cycle their 5 instruction variants across the questions
  - our 13: their single hand-written card across the same questions
so every persona is averaged over the same N_Q shared questions.

Output:
  vectors/atlas_means_<tag>.pt     [num_personas, num_layers, hidden]  fp32
  vectors/atlas_labels_<tag>.json  [{key, name, kind}]  (kind: archetype|order|anchor)

Run on the GPU host:  python3 src/atlas_extract.py --multi-gpu --n-q 48 --batch 24
"""

from __future__ import annotations

import argparse
import json

import torch

from config import (ACTIVATIONS_DIR, DATA_DIR, PERSONA_RANK, PERSONAS_PATH,
                    VECTORS_DIR)
from extract import (load_model, ActivationCollector, build_prompt_ids)

ATLAS_PERSONAS = DATA_DIR / "atlas_personas.json"
ATLAS_QUESTIONS = DATA_DIR / "atlas_questions.json"


def mean_pool_masked(hidden, attn_mask):
    """Mean-pool [B,T,D] over non-pad tokens. attn_mask [B,T]."""
    m = attn_mask.unsqueeze(-1).to(hidden.dtype).to(hidden.device)
    return (hidden * m).sum(1) / m.sum(1).clamp(min=1e-8)


def build_samples(n_q):
    """Return (personas list of {key,name,kind}, samples list of (pidx, system, question))."""
    archetypes = json.loads(ATLAS_PERSONAS.read_text())
    questions = json.loads(ATLAS_QUESTIONS.read_text())[:n_q]
    ours = json.loads(PERSONAS_PATH.read_text())

    personas, samples = [], []
    # our 13 first (orders + anchors), embedded with their single card
    for key in [k for k in ours if not k.startswith("_")]:
        kind = "order" if PERSONA_RANK.get(key) is not None else "anchor"
        pidx = len(personas)
        personas.append({"key": key, "name": ours[key]["name"], "kind": kind})
        for q in questions:
            samples.append((pidx, ours[key]["system_prompt"], q))
    # 276 archetypes, cycling their variants across questions
    for key in sorted(archetypes):
        variants = archetypes[key]["variants"]
        pidx = len(personas)
        personas.append({"key": f"arch::{key}", "name": key, "kind": "archetype"})
        for i, q in enumerate(questions):
            samples.append((pidx, variants[i % len(variants)], q))
    return personas, samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="qwen27b")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--multi-gpu", action="store_true")
    ap.add_argument("--n-q", type=int, default=48)
    ap.add_argument("--batch", type=int, default=24)
    args = ap.parse_args()

    personas, samples = build_samples(args.n_q)
    print(f"{len(personas)} personas, {len(samples)} prompt-forwards "
          f"(n_q={args.n_q}, batch={args.batch})", flush=True)

    model, tokenizer = load_model(args.gpu, multi_gpu=args.multi_gpu)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    input_device = model.get_input_embeddings().weight.device
    collector = ActivationCollector(model)

    n_layers = len(collector.activations) or 64  # filled after first forward
    sums = None
    counts = torch.zeros(len(personas))

    @torch.no_grad()
    def run_batch(batch):
        nonlocal sums, n_layers
        pidxs = [b[0] for b in batch]
        id_list = []
        for _, sys_p, q in batch:
            ids = build_prompt_ids(tokenizer, sys_p, q)[0]     # 1-D LongTensor
            if ids.numel() > 512:
                ids = ids[-512:]                                # keep the most recent 512
            id_list.append(ids)
        maxlen = max(x.numel() for x in id_list)
        pad_id = tokenizer.pad_token_id
        B = len(id_list)
        batch_ids = torch.full((B, maxlen), pad_id, dtype=torch.long)
        attn = torch.zeros(B, maxlen, dtype=torch.long)
        for bi, x in enumerate(id_list):                        # LEFT-pad
            batch_ids[bi, maxlen - x.numel():] = x
            attn[bi, maxlen - x.numel():] = 1
        enc = {"input_ids": batch_ids.to(input_device),
               "attention_mask": attn.to(input_device)}
        collector.clear()
        model(**enc)
        layer_ids = sorted(collector.activations.keys())
        if sums is None:
            n_layers = len(layer_ids)
            sums = torch.zeros(len(personas), n_layers, model.config.hidden_size)
        for li, layer in enumerate(layer_ids):
            pooled = mean_pool_masked(collector.activations[layer],
                                      enc["attention_mask"]).cpu().float()  # [B,D]
            for bi, p in enumerate(pidxs):
                sums[p, li] += pooled[bi]
        for p in pidxs:
            counts[p] += 1

    t = 0
    for i in range(0, len(samples), args.batch):
        run_batch(samples[i:i + args.batch])
        t += 1
        if t % 25 == 0:
            print(f"  batch {t}/{(len(samples)+args.batch-1)//args.batch}", flush=True)

    collector.remove_hooks()
    means = sums / counts.clamp(min=1).unsqueeze(-1).unsqueeze(-1)   # [P, L, D]
    VECTORS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(means, VECTORS_DIR / f"atlas_means_{args.tag}.pt")
    (VECTORS_DIR / f"atlas_labels_{args.tag}.json").write_text(json.dumps(personas, indent=2))
    print(f"\nsaved → vectors/atlas_means_{args.tag}.pt  {tuple(means.shape)}")
    print(f"saved → vectors/atlas_labels_{args.tag}.json  ({len(personas)} personas)")


if __name__ == "__main__":
    main()
