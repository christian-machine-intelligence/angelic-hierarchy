"""Batched RESPONSE-pooled extraction for the full 289-persona atlas — RESUMABLE.

Generates an in-character reply per (persona x question) and pools the residual stream
over the REPLY tokens only (the rigorous main-result signal), for all 276 archetypes +
our 13. Batched generation keeps it tractable (~4-5h at 48 q/persona); greedy decoding
means batched == sequential output, so batching costs no quality.

FAULT RESISTANCE: processed persona-by-persona, each persona's mean checkpointed to
vectors/atlas_resp_chk_<tag>/<idx>.pt as it finishes. On restart (after a Marx Xid-79
reboot), completed personas are skipped — a fault loses at most one persona. The final
atlas_means_response_<tag>.pt is assembled only once every persona is present.

Output:
  vectors/atlas_means_response_<tag>.pt   [num_personas, num_layers, hidden]
  vectors/atlas_labels_response_<tag>.json

Run (resume-safe — just re-run to continue):
  python3 src/atlas_extract_response.py --multi-gpu --n-q 48 --batch 16
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

import torch
from transformers import StoppingCriteriaList

from config import VECTORS_DIR
from extract import (load_model, ActivationCollector, build_prompt_ids,
                     TimeoutStoppingCriteria)
from atlas_extract import build_samples, mean_pool_masked

GEN_MAX_NEW = 96


@torch.no_grad()
def capture_batch(model, tokenizer, collector, batch, input_device):
    """Generate replies for a batch and return reply-pooled [B, num_layers, hidden] (cpu)."""
    id_list = [build_prompt_ids(tokenizer, sys_p, q)[0][-480:] for _, sys_p, q in batch]
    P = max(x.numel() for x in id_list)
    B = len(id_list)
    pad = tokenizer.pad_token_id
    inp = torch.full((B, P), pad, dtype=torch.long)
    attn = torch.zeros(B, P, dtype=torch.long)
    for i, x in enumerate(id_list):                       # LEFT-pad
        inp[i, P - x.numel():] = x
        attn[i, P - x.numel():] = 1
    inp, attn = inp.to(input_device), attn.to(input_device)

    stop = StoppingCriteriaList([TimeoutStoppingCriteria(120)])
    out = model.generate(inp, attention_mask=attn, max_new_tokens=GEN_MAX_NEW,
                         do_sample=False, temperature=None, top_p=None, top_k=None,
                         pad_token_id=pad, stopping_criteria=stop)
    gen = out[:, P:]
    eos = tokenizer.eos_token_id
    rgen = torch.ones_like(gen)
    for i in range(B):
        pos = (gen[i] == eos).nonzero()
        if pos.numel():
            rgen[i, pos[0].item() + 1:] = 0
    reply_mask = torch.cat([torch.zeros(B, P, dtype=rgen.dtype), rgen.cpu()], dim=1).to(input_device)
    capture_attn = torch.cat([attn.cpu(), rgen.cpu()], dim=1).to(input_device)

    collector.clear()
    model(out, attention_mask=capture_attn)
    layers = sorted(collector.activations.keys())
    pooled = torch.zeros(B, len(layers), model.config.hidden_size)
    for li, layer in enumerate(layers):
        pooled[:, li, :] = mean_pool_masked(collector.activations[layer], reply_mask).cpu().float()
    return pooled


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="qwen27b")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--multi-gpu", action="store_true")
    ap.add_argument("--n-q", type=int, default=48)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    personas, samples = build_samples(args.n_q)
    by_p = defaultdict(list)
    for s in samples:
        by_p[s[0]].append(s)

    chk_dir = VECTORS_DIR / f"atlas_resp_chk_{args.tag}"
    chk_dir.mkdir(parents=True, exist_ok=True)
    done = {int(f.stem) for f in chk_dir.glob("*.pt")}
    print(f"{len(personas)} personas, {args.n_q} q each, batch {args.batch}; "
          f"resuming with {len(done)}/{len(personas)} already checkpointed", flush=True)

    todo = [i for i in range(len(personas)) if i not in done]
    if todo:
        model, tokenizer = load_model(args.gpu, multi_gpu=args.multi_gpu)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        input_device = model.get_input_embeddings().weight.device
        collector = ActivationCollector(model)
        n_layers = model.config.num_hidden_layers
        H = model.config.hidden_size

        for n, pidx in enumerate(todo):
            psum = torch.zeros(n_layers, H)
            cnt = 0
            sm = by_p[pidx]
            for i in range(0, len(sm), args.batch):
                pooled = capture_batch(model, tokenizer, collector, sm[i:i+args.batch], input_device)
                psum += pooled.sum(0)
                cnt += pooled.shape[0]
            torch.save((psum / max(cnt, 1)).contiguous(), chk_dir / f"{pidx:03d}.pt")
            if (n + 1) % 5 == 0 or n + 1 == len(todo):
                print(f"  persona {len(done)+n+1}/{len(personas)} done "
                      f"({personas[pidx]['name']})", flush=True)
        collector.remove_hooks()

    # assemble once every persona is checkpointed
    have = {int(f.stem) for f in chk_dir.glob("*.pt")}
    if len(have) < len(personas):
        print(f"INCOMPLETE: {len(have)}/{len(personas)} personas — re-run to finish.", flush=True)
        return
    means = torch.stack([torch.load(chk_dir / f"{i:03d}.pt", weights_only=True)
                         for i in range(len(personas))])
    torch.save(means, VECTORS_DIR / f"atlas_means_response_{args.tag}.pt")
    (VECTORS_DIR / f"atlas_labels_response_{args.tag}.json").write_text(json.dumps(personas, indent=2))
    print(f"\nsaved → vectors/atlas_means_response_{args.tag}.pt  {tuple(means.shape)}", flush=True)


if __name__ == "__main__":
    main()
