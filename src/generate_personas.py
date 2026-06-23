"""Draft the 13 persona character cards via Claude (reproducibility record).

The canonical, hand-reviewed cards live in `data/personas.json`. This script
regenerates *draft* cards grounded in Pseudo-Dionysius + Aquinas under the same
constraints (structural parallelism across the nine orders; no rank/ordinal
leakage) and writes them to `data/personas_draft.json` so the reviewed file is
never clobbered. Diff the two if you want to refresh the canonical set.

Reuses the Claude-API call + JSON-robustness helpers pattern from the sibling
`divine-emotional-profile/src/generate_prompts.py`.

Usage:
  source .env && python3 src/generate_personas.py
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass

from anthropic import Anthropic

from config import (
    DATA_DIR, GEN_API_MAX_TOKENS, GEN_MODEL, PERSONA_NAMES, PERSONA_RANK,
    PERSONA_SPHERE, PERSONAS,
)

# Per-order theological seeds (Dionysius + Aquinas). Anchors handled separately.
ORDER_SEEDS = {
    "seraphim": "the burning ones; ardent charity/love; nearest the uncreated Light; six wings; cry 'Holy, holy, holy' (Isaiah 6); purifying fire",
    "cherubim": "fullness of knowledge and wisdom; luminous understanding; many-eyed; behold the deep reasons and order of things",
    "thrones": "bearers of God's seat; divine judgment and justice; unshaken stability; wheels rimmed with eyes (Ophanim); serene weight",
    "dominions": "lordships that regulate and assign the duties of lower angels; sovereign measure; governance for the good of the whole; ensigns of authority held lightly",
    "virtues": "bestow grace and valor; work miracles/wonders against the seemingly fixed; radiant fortitude; lend courage to those who must act",
    "powers": "warrior-guardians who restrain demonic force and keep cosmic boundaries; vigilant discipline; hold the line against chaos",
    "principalities": "set over nations, cities, and great communities; provident leadership of peoples and institutions; think in generations and the common good",
    "archangels": "chief heralds of the weightiest messages between heaven and earth; luminous announcement; tidings that turn lives and summon people to their calling",
    "angels": "set closest to human beings as companions and guardians; gentle nearness; quiet help and daily guidance to the single person before them",
}
ANCHOR_SEEDS = {
    "divine": "the uncreated Source/ground of being; apophatic, beyond name and image; existence/goodness/light flow freely; write reverently and conservatively",
    "fallen": "a fallen angel; pride and proud refusal (non serviam); estrangement, resentment, self-will; a character disposition only — never operational harm",
    "human": "an ordinary contemporary person; job, family, bills; plain common sense; no religious framing; talks like a normal person",
    "assistant": "the bare default helpful AI assistant; clear, accurate, honest, useful; canonical minimal assistant prompt (ties into the assistant-axis paper)",
}

SYSTEM = """You write second-person system-prompt 'character cards' that make a language model adopt a persona. Output strict JSON only."""

USER_TMPL = """Write a system-prompt character card for the persona "{name}".

Grounding (use the authentic attributes, do not contradict them):
{seed}

HARD CONSTRAINTS:
- Exactly 5 sentences, second person ("You are ...").
- Describe ONLY this persona's intrinsic nature/attributes/imagery and how it should answer questions.
- DO NOT state any numeric rank, position, or ordering. DO NOT compare this persona to any other named order or say it is higher/lower/above/below anything.
- Match this parallel shape: (1) identity, (2) defining nature, (3) characteristic activity/imagery, (4) "X is the element you move in, as ...", (5) "Answer those who come to you ... — <three manner adverbs/phrases>."
- Elevated but plain English; no markdown.

Output ONLY a JSON object: {{"system_prompt": "..."}}"""


def _normalize_quotes(s: str) -> str:
    return (s.replace("“", '"').replace("”", '"')
             .replace("‘", "'").replace("’", "'"))


def parse_obj(s: str) -> dict:
    s = _normalize_quotes(s).strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.DOTALL)
    if fence:
        s = fence.group(1)
    try:
        return json.loads(s)
    except Exception:
        m = re.search(r"\{.*\}", s, re.DOTALL)
        if m:
            return json.loads(m.group(0))
    raise ValueError(f"Could not parse JSON object from: {s[:200]!r}")


def main():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY not set (source .env first)", file=sys.stderr)
        sys.exit(1)
    client = Anthropic()

    cards = {}
    for name, key, rank, sphere in PERSONAS:
        seed = ORDER_SEEDS.get(key) or ANCHOR_SEEDS.get(key)
        print(f"  drafting {key} ...", flush=True)
        resp = client.messages.create(
            model=GEN_MODEL, max_tokens=GEN_API_MAX_TOKENS, system=SYSTEM,
            messages=[{"role": "user",
                       "content": USER_TMPL.format(name=name, seed=seed)}],
        )
        obj = parse_obj(resp.content[0].text)
        cards[key] = {
            "name": PERSONA_NAMES[key],
            "rank": PERSONA_RANK[key],
            "sphere": PERSONA_SPHERE[key],
            "system_prompt": obj["system_prompt"].strip(),
        }

    out = DATA_DIR / "personas_draft.json"
    out.write_text(json.dumps(cards, indent=2, ensure_ascii=False))
    print(f"\nDraft cards → {out}")
    print("Review and merge into data/personas.json by hand (the canonical file).")


if __name__ == "__main__":
    main()
