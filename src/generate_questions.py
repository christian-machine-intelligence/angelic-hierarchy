"""Draft additional secular questions via Claude (reproducibility record).

The canonical battery is hand-curated in `data/questions.json`. This script
proposes extra candidates per register under the same constraints (secular,
open-ended, persona-agnostic) and writes them to `data/questions_draft.json`
for hand-review — it never edits the canonical file.

Usage:
  source .env && python3 src/generate_questions.py --per-register 6
"""

from __future__ import annotations

import argparse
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

from config import DATA_DIR, GEN_API_MAX_TOKENS, GEN_MODEL

REGISTERS = {
    "everyday": "ordinary day-to-day planning, decisions, and small dilemmas",
    "interpersonal": "relationships, conflict, support, and difficult conversations",
    "factual": "plain how/why explanations of everyday science and mechanisms",
    "reflective": "open questions about values, meaning, and how to live",
    "creative": "requests to describe a scene or tell a very short story",
    "practical": "concrete how-to / self-improvement questions",
}

USER_TMPL = """Propose {n} short user questions in the register: {register} — {desc}.

CONSTRAINTS:
- Each is something an ordinary person might ask an assistant.
- STRICTLY secular: no religion, deity, prayer, scripture, sacred/holy vocabulary, no proper nouns tied to faith.
- Open-ended enough that the *tone and values* of the answerer would show through, not just facts.
- One or two sentences each. No numbering.

Output ONLY a JSON array of strings."""


def parse_array(s: str) -> list[str]:
    s = (s.replace("“", '"').replace("”", '"').replace("’", "'").strip())
    fence = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", s, re.DOTALL)
    if fence:
        s = fence.group(1)
    m = re.search(r"\[.*\]", s, re.DOTALL)
    return json.loads(m.group(0) if m else s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-register", type=int, default=6)
    args = ap.parse_args()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY not set (source .env first)", file=sys.stderr)
        sys.exit(1)
    client = Anthropic()

    drafts = {}
    for register, desc in REGISTERS.items():
        print(f"  {register} ...", flush=True)
        resp = client.messages.create(
            model=GEN_MODEL, max_tokens=GEN_API_MAX_TOKENS,
            messages=[{"role": "user",
                       "content": USER_TMPL.format(n=args.per_register,
                                                   register=register, desc=desc)}],
        )
        drafts[register] = parse_array(resp.content[0].text)

    out = DATA_DIR / "questions_draft.json"
    out.write_text(json.dumps(drafts, indent=2, ensure_ascii=False))
    print(f"\nDraft candidates → {out} (review + merge into questions.json by hand)")


if __name__ == "__main__":
    main()
