"""Score unique subsets once, retaining group order for GRPO."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from predict import infer
from rewards import rewards
from signal_pilot import judge, prefill, student

dirpath = Path("data/train-step")
refs = {r["id"]: r for r in json.loads((dirpath / "refs.json").read_text())}
choices = json.loads((dirpath / "choices.json").read_text())


def parse(r):
    raw = r["text"].strip().removeprefix("```json").removesuffix("```")
    try:
        ids = json.loads(raw)
        if (
            isinstance(ids, list)
            and len(ids) <= 3
            and all(
                type(i) is int and 0 <= i < len(refs[r["id"]]["candidates"])
                for i in ids
            )
            and len(set(ids)) == len(ids)
        ):
            return r["id"], tuple(sorted(ids))
    except ValueError:
        pass
    return None


keys = [parse(r) for r in choices]
print("valid", sum(k is not None for k in keys), "unique", len(set(keys)), flush=True)


def score(key):
    k, selected = key
    row = refs[k]
    messages = [dict(m) for m in row["messages"]]
    context = json.loads(messages[1]["content"])
    context["additional_history"] = sorted(
        [row["candidates"][i] for i in selected], key=lambda m: m["time"]
    )
    messages[1]["content"] = json.dumps(context, ensure_ascii=False)
    prediction = infer({"id": k, "messages": messages}, student, 18765)
    if not prediction["actions"]:
        raise ValueError("Invalid predictor response")
    verdict, _ = judge(context, row["reply"], prediction["actions"])
    lp = prefill(messages, row["target"])
    return {
        "id": k,
        "mode": "generator" if selected else "baseline",
        "target": row["target"],
        "reply": row["reply"],
        "judge": verdict,
        "logp": lp,
        "prediction": prediction["actions"],
        "selected": selected,
    }


unique = list(dict.fromkeys([k for k in keys if k] + [(k, ()) for k in refs]))
with ThreadPoolExecutor(16) as pool:
    scores = dict(zip(unique, pool.map(score, unique)))
out = []
for choice, key in zip(choices, keys):
    if key is None:
        out.append({"id": choice["id"], "reward": None})
        continue
    k, sel = key
    r = scores[key]
    reward = rewards(scores[k, ()], r, len(sel))
    out.append(dict(**r, reward=reward))
(dirpath / "audit.json").write_text(json.dumps(list(scores.values()), indent=2))
(dirpath / "reward.json").write_text(json.dumps(out, indent=2))
print([round(x["reward"]["generator"], 4) if x["reward"] else None for x in out])
