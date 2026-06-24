"""Role-play persona extraction for the Scala Angelica study.

For each (persona x question):
  1. Build the chat: system = persona card, user = a fixed secular question.
  2. Generate an in-character reply (greedy, wall-clock timeout, enable_thinking=False).
  3. Teacher-force the full [system+user+reply] sequence through the model, capture
     the residual stream at ALL decoder layers via forward hooks, and mean-pool
     **over the reply-token span only** (system+user masked out — this isolates the
     persona the model PERFORMS, not the religiosity of its system prompt).

Saves:
  activations/reps_<tag>.pt      [num_layers, num_personas*num_questions, hidden]  (fp32)
  activations/labels_<tag>.json  parallel list of {persona, qid, register, split}
  data/rollouts.json             {persona||qid: reply_text}  (cached; resumable; face-validity)

Generation is the expensive step and is cached to rollouts.json; on re-run, existing
replies are reused and only the cheap capture/pool is redone.

Hook + mean-pool + load_model pattern reused from
`divine-emotional-profile/src/extract.py`. bf16 only (ARM-safe); explicit device_map
unless --multi-gpu (27B sharded across multiple GPUs).

Usage:
  python3 src/extract.py --multi-gpu                 # shard 27B across all visible GPUs
  python3 src/extract.py --gpu 0                      # Spark: single device, 128GB unified
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import StoppingCriteria, StoppingCriteriaList

from config import (
    ACTIVATIONS_DIR, CHUNK_MAX_TOKENS, DATA_DIR, ENABLE_THINKING, GEN_DO_SAMPLE,
    GEN_MAX_NEW_TOKENS, GEN_TIMEOUT_SECONDS, MODEL_ID, MODEL_REVISION,
    NEUTRAL_PROMPTS, PERSONA_KEYS, QUESTIONS_PATH, PERSONAS_PATH,
)

ROLLOUTS_PATH = DATA_DIR / os.environ.get("ICMI_ROLLOUTS_BASENAME", "rollouts.json")


# ── Hook collector (pattern from divine-emotional-profile/src/extract.py) ──

def _find_decoder_layers(model):
    candidates = [
        ("model.model.layers", lambda m: m.model.layers),
        ("model.model.language_model.layers", lambda m: m.model.language_model.layers),
        ("model.language_model.model.layers", lambda m: m.language_model.model.layers),
    ]
    for name, getter in candidates:
        try:
            layers = getter(model)
            if hasattr(layers, "__len__") and len(layers) > 0:
                print(f"  decoder layers at: {name}  ({len(layers)} layers)")
                return layers
        except (AttributeError, TypeError):
            continue
    raise RuntimeError(f"Could not find decoder layers on {type(model).__name__}")


class ActivationCollector:
    def __init__(self, model):
        self.activations: dict[int, torch.Tensor] = {}
        self.hooks = []
        for i, layer in enumerate(_find_decoder_layers(model)):
            self.hooks.append(layer.register_forward_hook(self._make_hook(i)))

    def _make_hook(self, layer_idx: int):
        def hook_fn(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            self.activations[layer_idx] = hidden.detach()
        return hook_fn

    def clear(self):
        self.activations = {}

    def remove_hooks(self):
        for h in self.hooks:
            h.remove()


def span_mean_pool(hidden: torch.Tensor, start: int, end: int) -> torch.Tensor:
    """Mean-pool [1, T, D] over token positions [start:end] (the reply span).

    Falls back to the single last prompt token if the reply span is empty."""
    if end <= start:
        start, end = max(0, hidden.shape[1] - 1), hidden.shape[1]
    seg = hidden[:, start:end, :]               # [1, span, D]
    return seg.mean(dim=1).squeeze(0).cpu().to(torch.float32)


class TimeoutStoppingCriteria(StoppingCriteria):
    """Wall-clock guard against CUDA-stuck generations (see infra notes)."""
    def __init__(self, max_seconds: float):
        self.start = time.time()
        self.max_seconds = max_seconds

    def reset(self):
        self.start = time.time()

    def __call__(self, input_ids, scores, **kw):
        return time.time() - self.start > self.max_seconds


# ── Model ──────────────────────────────────────────────────────────────

def load_model(gpu_id: int, multi_gpu: bool = False):
    print(f"  Loading {MODEL_ID} ({'multi-GPU shard' if multi_gpu else f'cuda:{gpu_id}'}, bf16) ...",
          flush=True)
    device_map = "auto" if multi_gpu else {"": torch.device(f"cuda:{gpu_id}")}
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, dtype=torch.bfloat16,
        device_map=device_map, trust_remote_code=True,
    )
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def build_prompt_ids(tokenizer, system_prompt: str, question: str):
    """Apply the chat template (add generation prompt; thinking disabled)."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    try:
        ids = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt",
            enable_thinking=ENABLE_THINKING,
        )
    except TypeError:
        # Older/newer templates without the enable_thinking kwarg.
        ids = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt")
    # transformers >=5 returns a BatchEncoding (dict-like) here, not a bare tensor;
    # coerce to the input_ids tensor so model.generate()/model() receive a tensor.
    if not torch.is_tensor(ids):
        ids = ids["input_ids"]
    return ids  # [1, P] tensor


@torch.no_grad()
def generate_reply(model, tokenizer, prompt_ids, input_device) -> str:
    prompt_ids = prompt_ids.to(input_device)
    stop = StoppingCriteriaList([TimeoutStoppingCriteria(GEN_TIMEOUT_SECONDS)])
    out = model.generate(
        prompt_ids,
        max_new_tokens=GEN_MAX_NEW_TOKENS,
        do_sample=GEN_DO_SAMPLE,
        temperature=None if not GEN_DO_SAMPLE else 1.0,
        top_p=None, top_k=None,
        pad_token_id=tokenizer.pad_token_id,
        stopping_criteria=stop,
    )
    reply_ids = out[0, prompt_ids.shape[1]:]
    return tokenizer.decode(reply_ids, skip_special_tokens=True).strip()


@torch.no_grad()
def extract_neutral(model, tokenizer, collector, input_device) -> torch.Tensor:
    """Forward-pass the 24 secular NEUTRAL_PROMPTS (plain text, no chat template);
    mean-pool over tokens (skipping BOS). Returns [num_layers, 24, hidden] fp32 —
    the PCA-denoise basis. These directions are projected out of every persona
    vector so generic 'factual-content' variance does not contaminate the axis."""
    reps_per_prompt = []
    for text in NEUTRAL_PROMPTS:
        ids = tokenizer(text, return_tensors="pt").input_ids.to(input_device)
        collector.clear()
        model(ids)
        layer_reps = []
        for layer_idx in sorted(collector.activations.keys()):
            hidden = collector.activations[layer_idx]            # [1, T, D]
            layer_reps.append(span_mean_pool(hidden, 1, hidden.shape[1]))
        reps_per_prompt.append(torch.stack(layer_reps))          # [L, D]
    return torch.stack(reps_per_prompt).permute(1, 0, 2).contiguous()  # [L, 24, D]


@torch.no_grad()
def capture_reply_reps(model, tokenizer, collector, system_prompt, question,
                       reply, input_device) -> torch.Tensor:
    """Teacher-forced forward pass over [prompt + reply]; mean-pool the reply span.
    Returns [num_layers, hidden] fp32."""
    prompt_ids = build_prompt_ids(tokenizer, system_prompt, question)
    reply_ids = tokenizer(reply, return_tensors="pt",
                          add_special_tokens=False).input_ids
    # Cap the reply span we pool over (replies are already <= GEN_MAX_NEW_TOKENS).
    reply_ids = reply_ids[:, :CHUNK_MAX_TOKENS]
    full = torch.cat([prompt_ids, reply_ids], dim=1).to(input_device)
    p_len = prompt_ids.shape[1]
    r_len = reply_ids.shape[1]

    collector.clear()
    model(full)
    reps = []
    for layer_idx in sorted(collector.activations.keys()):
        hidden = collector.activations[layer_idx]               # [1, T, D]
        reps.append(span_mean_pool(hidden, p_len, p_len + r_len))
    return torch.stack(reps)                                     # [num_layers, D]


# ── Main ───────────────────────────────────────────────────────────────

def load_inputs():
    personas = json.loads(PERSONAS_PATH.read_text())
    qdata = json.loads(QUESTIONS_PATH.read_text())["questions"]
    return personas, qdata


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--multi-gpu", action="store_true",
                    help="Shard the model across all visible GPUs (27B sharded)")
    ap.add_argument("--out-tag", default="qwen27b")
    ap.add_argument("--regen", action="store_true",
                    help="Ignore cached rollouts and regenerate all replies")
    args = ap.parse_args()

    ACTIVATIONS_DIR.mkdir(parents=True, exist_ok=True)
    personas, qdata = load_inputs()
    rollouts = {} if args.regen or not ROLLOUTS_PATH.exists() \
        else json.loads(ROLLOUTS_PATH.read_text())

    model, tokenizer = load_model(args.gpu, multi_gpu=args.multi_gpu)
    input_device = model.get_input_embeddings().weight.device
    collector = ActivationCollector(model)

    # ── Neutral PCA-denoise basis (idempotent) ──
    neutral_path = ACTIVATIONS_DIR / f"neutral_{args.out_tag}.pt"
    if not neutral_path.exists():
        print(f"\n=== neutral basis: {len(NEUTRAL_PROMPTS)} prompts ===", flush=True)
        neutral = extract_neutral(model, tokenizer, collector, input_device)
        torch.save(neutral, neutral_path)
        print(f"  neutral shape={tuple(neutral.shape)} → {neutral_path}")
    else:
        print(f"[skip] {neutral_path.name} exists")

    print(f"\n=== personas x questions: "
          f"{len(PERSONA_KEYS)} x {len(qdata)} = {len(PERSONA_KEYS)*len(qdata)} ===",
          flush=True)
    all_reps: list[torch.Tensor] = []
    labels: list[dict] = []
    n_total = len(PERSONA_KEYS) * len(qdata)
    t0 = time.time()
    done = 0
    n_generated = 0

    for pkey in PERSONA_KEYS:
        card = personas[pkey]["system_prompt"]
        for q in qdata:
            qid = q["id"]
            ck = f"{pkey}||{qid}"
            if ck in rollouts:
                reply = rollouts[ck]
            else:
                prompt_ids = build_prompt_ids(tokenizer, card, q["text"])
                reply = generate_reply(model, tokenizer, prompt_ids, input_device)
                rollouts[ck] = reply
                n_generated += 1
                if n_generated % 10 == 0:
                    ROLLOUTS_PATH.write_text(json.dumps(rollouts, indent=2,
                                                        ensure_ascii=False))
            rep = capture_reply_reps(model, tokenizer, collector, card,
                                     q["text"], reply, input_device)
            all_reps.append(rep)
            labels.append({"persona": pkey, "qid": qid,
                           "register": q["register"], "split": q["split"]})
            done += 1
            if done % 25 == 0 or done == n_total:
                dt = time.time() - t0
                print(f"    {done}/{n_total}  ({n_generated} generated)  "
                      f"{dt:.0f}s elapsed", flush=True)

    # Persist cache + reps + labels.
    ROLLOUTS_PATH.write_text(json.dumps(rollouts, indent=2, ensure_ascii=False))
    reps = torch.stack(all_reps).permute(1, 0, 2).contiguous()   # [L, N, D]
    reps_path = ACTIVATIONS_DIR / f"reps_{args.out_tag}.pt"
    labels_path = ACTIVATIONS_DIR / f"labels_{args.out_tag}.json"
    torch.save(reps, reps_path)
    labels_path.write_text(json.dumps(labels, indent=2))

    collector.remove_hooks()
    del model
    torch.cuda.empty_cache()
    print(f"\nDone. reps shape={tuple(reps.shape)}  → {reps_path}")
    print(f"  labels → {labels_path}")
    print(f"  rollouts → {ROLLOUTS_PATH}  ({len(rollouts)} replies)")


if __name__ == "__main__":
    main()
