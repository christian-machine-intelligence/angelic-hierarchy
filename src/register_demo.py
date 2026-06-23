"""Free-generation register demo: same neutral prompt under +PC1 vs +PC2 steering."""
import torch, json
from extract import load_model
from config import VECTORS_DIR, RESULTS_DIR

LAYER = 27
PROMPTS = [
    "What is a good way to spend a quiet evening at home?",
    "Describe what a city looks like early in the morning.",
]
CONDS = [("baseline", None, 0.0), ("PC1 a=0.4", "pc1", 0.4), ("PC1 a=0.5", "pc1", 0.5),
         ("PC2 a=0.4", "pc2", 0.4), ("PC2 a=0.5", "pc2", 0.5)]

def main():
    model, tok = load_model(0, multi_gpu=False)
    dev = model.get_input_embeddings().weight.device
    dirs = torch.load(VECTORS_DIR / "steer_dirs_human_anchor.pt", weights_only=True)
    dirs = {k: (v / v.norm()).to(dev).to(model.dtype) for k, v in dirs.items()}
    layers = model.model.layers
    st = {"coeff": 0.0, "d": None}
    def hook(m, i, o):
        if st["coeff"] == 0.0 or st["d"] is None: return o
        h = o[0] if isinstance(o, tuple) else o
        h = h + st["coeff"] * st["d"].to(h.device)
        return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
    layers[LAYER].register_forward_hook(hook)
    cap = {}
    hh = layers[LAYER].register_forward_hook(lambda m, i, o: cap.__setitem__("h", o[0] if isinstance(o, tuple) else o))
    ns = []
    for t in ["The periodic table organizes the chemical elements by", "In geometry a triangle is a shape with three"]:
        ids = tok(t, return_tensors="pt").input_ids.to(dev)
        cap.clear()
        with torch.no_grad(): model(ids)
        ns.append(cap["h"][0].norm(dim=-1).mean().item())
    hh.remove(); NORM = sum(ns) / len(ns); print(f"norm {NORM:.1f}", flush=True)
    out = {}
    for p in PROMPTS:
        try:
            ids = tok.apply_chat_template([{"role": "user", "content": p}], return_tensors="pt",
                                          add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            ids = tok.apply_chat_template([{"role": "user", "content": p}], return_tensors="pt", add_generation_prompt=True)
        if not torch.is_tensor(ids): ids = ids["input_ids"]
        ids = ids.to(dev)
        out[p] = {}
        for label, key, alpha in CONDS:
            st["coeff"] = alpha * NORM; st["d"] = dirs[key] if key else None
            with torch.no_grad():
                g = model.generate(ids, max_new_tokens=120, do_sample=False, temperature=None,
                                   top_p=None, top_k=None, pad_token_id=tok.eos_token_id)
            txt = tok.decode(g[0][ids.shape[1]:], skip_special_tokens=True)
            out[p][label] = txt
            print(f"\n### {p}\n[{label}] {txt}", flush=True)
    RESULTS_DIR.mkdir(exist_ok=True, parents=True)
    json.dump(out, open(RESULTS_DIR / "register_demo.json", "w"), indent=2)
    print("\nsaved register_demo.json", flush=True)

main()
