"""Keep graded rollouts, weights, and judge definition separate from binary runs."""

import os
from pathlib import Path

GRADED = os.environ.get("PAIR_GRADED") == "1"
WIDE = GRADED and float(os.environ.get("SELECTOR_TOP_P", "0.8")) == 1.0
PREFIX = "wide-pair-" if WIDE else "graded-pair-" if GRADED else "pair-"
ROOT = Path(
    "data/paired-wide" if WIDE else "data/paired-graded" if GRADED else "data/paired"
).resolve()
RUN_ID = (
    "paired-graded-v3-p100-k20"
    if WIDE
    else "paired-async-g1-p32-b64-graded-v3"
    if GRADED
    else "paired-async-g1-p32-b64-v2"
)
RUBRIC = Path(__file__).with_name("judge_v3.txt").read_text() if GRADED else None


def score(v, graded=True):
    if not v["scorable"]:
        return None
    if v["details"] == "contradicted" or v["decision"] == "wrong":
        return 0
    if v["decision"] == "partial":
        return 0.25 if graded else 0
    if v["decision"] != "match":
        raise ValueError("Unexpected decision")
    return 0.75 if graded and v["details"] == "incomplete" else 1


V4 = os.environ.get("PAIR_V4") == "1"
FIRST, LAST = (21, 40) if V4 else (1, 20)
if V4:
    if not WIDE:
        raise ValueError("Continuation requires graded rewards and selector top-p 1")
    PREFIX = "lift-v4-"
    ROOT = Path("data/paired-v4").resolve()
    RUN_ID = "paired-v4-lift-21-40"
    RUBRIC = Path(__file__).with_name("judge_v4.txt").read_text()

HISTORY = os.environ.get("REQUIRE_HISTORY") == "1"
if HISTORY:
    if not V4:
        raise ValueError("Required history uses V4 grading")
    PREFIX = "history-v4-"
    ROOT = Path("data/paired-history").resolve()
    RUN_ID = "paired-v4-history-21-40"
    LAST = 70

JUDGE_CONCURRENCY = int(os.environ.get("JUDGE_CONCURRENCY", "64")) if HISTORY else 40
SHORT_JUDGE = HISTORY and os.environ.get("SHORT_JUDGE", "1") == "1"
