"""Scala Angelica — configuration: paths, model, the 13 personas, neutral basis.

A persona-vector / "assistant-axis" study (Anthropic 2026) where the 275 generic
character archetypes are replaced by the nine Dionysian angelic orders plus four
anchor personas. The headline question: does the model's persona geometry recover
the traditional rank ordering (Seraphim > ... > Angels) as a single axis?

Reuses the difference-of-means + PCA-denoise + best-layer machinery from the sibling
`divine-emotional-profile` project, and the known-good Qwen 3.5 27B / layer-53 setup
from `through-the-valley`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ACTIVATIONS_DIR = PROJECT_ROOT / "activations"
VECTORS_DIR = PROJECT_ROOT / "vectors"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

PERSONAS_PATH = Path(os.environ.get("ICMI_PERSONAS_PATH", str(DATA_DIR / "personas.json")))
QUESTIONS_PATH = DATA_DIR / "questions.json"

# ── Model ──────────────────────────────────────────────────────────────
# Headline model — reuses the through-the-valley setup so layer indexing and
# the layer-53 prior carry over. Forward-pass + short greedy generation only
# (no training), so any of Marx / Hegel / Aquinas can run it in bf16.
MODEL_ID = "Qwen/Qwen3.5-27B"
# HF revision pin (commit SHA of Qwen 3.5 27B used by through-the-valley's
# headline numbers; last_modified 2026-04-24). Pass revision=MODEL_REVISION to
# from_pretrained() for byte-identical activations.
MODEL_REVISION = "fc05daec18b0a78c049392ed2e771dde82bdf654"
DTYPE = "bfloat16"
HIDDEN_DIM = 5120
NUM_LAYERS = 64
TARGET_DEVICE = "cuda:0"
# Strong prior from through-the-valley / divine-emotional-profile (best emotion
# readout layer at 27B). compute_vectors.py re-selects empirically but reports
# this alongside.
LAYER_PRIOR = 53

# ── Forward-pass / pooling ─────────────────────────────────────────────
CHUNK_MAX_TOKENS = 256       # cap on the reply span we pool over
POOL_START_TOKEN = 0         # we mask by an explicit reply-token mask instead

# ── Generation (in-character replies) ──────────────────────────────────
# Greedy + deterministic for reproducible persona means. enable_thinking=False
# keeps Qwen 3.5 replies clean (no <think> spans to mask out — see infra notes).
GEN_MAX_NEW_TOKENS = 200
GEN_DO_SAMPLE = False
GEN_TEMPERATURE = 0.0
ENABLE_THINKING = False
GEN_TIMEOUT_SECONDS = 90     # per-reply wall-clock budget (CUDA-hang guard)

# ── Vector computation ─────────────────────────────────────────────────
PCA_VARIANCE_THRESHOLD = 0.50  # neutral-prompt variance directions projected out

# ── The persona roster (derived from the personas JSON) ─────────────────
# The roster is read from PERSONAS_PATH, so swapping the JSON (set the env var
# ICMI_PERSONAS_PATH, e.g. to data/personas_v2.json) swaps the whole study. The
# JSON key ORDER is the persona order; the orders must precede the anchors and
# be listed in rank order. `rank` is the canonical Dionysian ordinal (1 = highest
# order, 9 = lowest); anchors carry rank=null and are *projected onto* the
# recovered axis, never used to fit it. `sphere` groups the orders into triads.
_PERSONA_JSON = json.loads(PERSONAS_PATH.read_text())
PERSONAS = [(v["name"], k, v.get("rank"), v.get("sphere"))
            for k, v in _PERSONA_JSON.items() if k != "_meta"]
PERSONA_KEYS = [p[1] for p in PERSONAS]
PERSONA_NAMES = {p[1]: p[0] for p in PERSONAS}
PERSONA_RANK = {p[1]: p[2] for p in PERSONAS}
PERSONA_SPHERE = {p[1]: p[3] for p in PERSONAS}
RANKED_KEYS = [p[1] for p in PERSONAS if p[2] is not None]   # the 9 orders, in rank order
ANCHOR_KEYS = [p[1] for p in PERSONAS if p[2] is None]
NUM_PERSONAS = len(PERSONAS)
assert len(RANKED_KEYS) == 9, f"expected 9 ranked orders, got {len(RANKED_KEYS)}: {RANKED_KEYS}"

SPHERES = {s: [p[1] for p in PERSONAS if p[3] == s]
           for s in ("first", "second", "third")}

# ── Generation (Claude API, for building personas/questions) ───────────
GEN_MODEL = "claude-opus-4-8"
GEN_API_MAX_TOKENS = 2000

# ── Neutral prompts (verbatim from emotion-vectors / divine-emotional-profile
#    for the PCA denoise basis — 24 secular factual stems) ───────────────
NEUTRAL_PROMPTS = [
    "The periodic table organizes chemical elements by their atomic number and",
    "Continental drift theory explains how the continents have moved over",
    "The supply chain for semiconductor manufacturing involves multiple stages of",
    "In linear algebra, a matrix is a rectangular array of numbers arranged in",
    "The water cycle describes how water evaporates from the surface of the",
    "Standard deviation measures the amount of variation in a set of",
    "The process of steel production begins with iron ore extraction and",
    "Longitude and latitude form a coordinate system used to specify any",
    "The internal combustion engine converts chemical energy from fuel into",
    "In accounting, double-entry bookkeeping requires that every transaction be",
    "The electromagnetic spectrum ranges from radio waves to gamma rays with",
    "Urban planning involves the design and regulation of land use in",
    "Tectonic plates are massive segments of the Earth's lithosphere that",
    "The Dewey Decimal Classification system organizes library materials by",
    "Concrete is a composite material composed of coarse aggregate bonded with",
    "The TCP/IP protocol suite defines how data is transmitted across",
    "Agricultural irrigation methods include drip, sprinkler, and surface",
    "The Pythagorean theorem states that in a right triangle the square of",
    "Atmospheric pressure decreases with altitude because there are fewer air",
    "The assembly line manufacturing process was popularized by Henry Ford in",
    "Fiber optic cables transmit data as pulses of light through thin",
    "The metric system is an international decimalized system of measurement",
    "Photovoltaic cells convert sunlight directly into electricity through the",
    "The carbon cycle describes the movement of carbon through the atmosphere",
]

# ── Reproducibility ────────────────────────────────────────────────────
SEED = 42
