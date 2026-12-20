"""Extra evidence check for status predictions, using the same frozen judge."""

import re
from pathlib import Path

CHECK = Path(__file__).with_name("status_check.txt").read_text()


def applicable(actions):
    return any(
        re.search(r"\bstatus\b|\bupdates?\b", a["details"], re.I) for a in actions
    )


def instructions(rubric, actions):
    return rubric + CHECK if applicable(actions) else rubric


def manifest(rubric):
    return (
        rubric
        + "\n[Conditional instruction for details containing status, update or updates as words, ignoring case]"
        + CHECK
    )
