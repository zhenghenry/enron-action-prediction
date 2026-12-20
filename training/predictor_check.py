"""Verify independent thinking completions on one fixed predictor input."""

import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from signal_pilot import post, student, judge
from predict import sampling, OUTPUT_BUDGET


def check():
    root = Path("data/dynamic-high")
    tasks = {r["id"]: r for r in json.loads((root / "tasks.json").read_text())}
    k, sel = next(
        (k, s)
        for k, s, v in map(json.loads, (root / "score-cache.jsonl").open())
        if s and v
    )
    row = tasks[k]
    messages = row["messages"]
    context = json.loads(messages[1]["content"])
    context["additional_history"] = sorted(
        [row["candidates"][i] for i in sel], key=lambda m: m["time"]
    )
    messages[1]["content"] = json.dumps(context, ensure_ascii=False)
    resp = post(
        "v1/chat/completions",
        model=student,
        messages=messages,
        **sampling("predictor"),
        max_tokens=OUTPUT_BUDGET,
        n=32,
        response_format={"type": "json_object"},
    )
    choices = resp["choices"]
    assert len(choices) == len({r["index"] for r in choices}) == 32
    thinking = sum(
        bool(c["message"].get("reasoning") or c["message"].get("reasoning_content"))
        for c in choices
    )
    assert thinking == 32
    print(
        "thinking",
        thinking,
        "finishes",
        Counter(c["finish_reason"] for c in choices),
        resp["usage"],
        flush=True,
    )

    def grade(c):
        try:
            actions = json.loads(c["message"]["content"])["actions"]
            verdict, _ = judge(context, row["reply"], actions)
            return dict(actions=actions, verdict=verdict)
        except (KeyError, ValueError, TypeError):
            return None

    with ThreadPoolExecutor(24) as pool:
        graded = list(pool.map(grade, choices))
    (root / "predictor-check.json").write_text(
        json.dumps(
            dict(
                id=k,
                selection=sel,
                thinking=thinking,
                usage=resp["usage"],
                outputs=graded,
            )
        )
    )
    print(Counter(x["verdict"].get("decision") if x else "parse_issue" for x in graded))


if __name__ == "__main__":
    check()
