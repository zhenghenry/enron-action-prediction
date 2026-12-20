"""Build linked GRPO groups without treating repeated selections as new predictor inputs."""

import hashlib, json
from statistics import mean
from training.predictor_groups import Group


def request(task, sel):
    data = json.loads(task["messages"][1]["content"])
    data["additional_history"] = sorted(
        [task["candidates"][i] for i in sel], key=lambda m: m["time"]
    )
    return [
        task["messages"][0],
        dict(role="user", content=json.dumps(data, ensure_ascii=False)),
    ]


def distinct(task, draws):
    result = {}
    for d in draws:
        if (
            not isinstance(d, list)
            or len(d) > 3
            or len(set(d)) != len(d)
            or any(type(i) != int or not 0 <= i < len(task["candidates"]) for i in d)
        ):
            raise ValueError("invalid selection")
        sel = tuple(sorted(d))
        content = request(task, sel)[1]["content"]
        uid = hashlib.sha256((task["id"] + content).encode()).hexdigest()
        result[sel] = uid
    return result


def teacher_score(group, delta):
    if group.status == "unscorable":
        raise ValueError("incomplete judge group")
    return (
        mean(group.valid) + 0.5 * max(-0.5, min(0.5, delta)) - 0.01 * len(group.context)
    )


def assemble(task, draws, verdicts, prefills):
    ids = distinct(task, draws)
    groups = {s: Group(task["id"], s, tuple(verdicts[uid])) for s, uid in ids.items()}
    if any(g.status == "unscorable" for g in groups.values()):
        return groups, None
    scores = {
        s: teacher_score(g, prefills[ids[s]] - prefills["baseline"])
        for s, g in groups.items()
    }
    return groups, [scores[tuple(sorted(d))] for d in draws]


def matched_teacher(group, base, delta):
    """Compare only same-seed, jointly scorable completions. Keep controls out of GRPO."""
    if len(base) != len(group.rewards):
        raise ValueError("Missing controls")
    if not group.context and (delta != 0 or tuple(base) != group.rewards):
        raise ValueError("Identical inputs must share grades")
    pairs = [
        (a, b) for a, b in zip(group.rewards, base) if a is not None and b is not None
    ]
    result = dict(control_rewards=base, paired_count=len(pairs))
    if len(pairs) >= 16:
        lift = mean(a - b for a, b in pairs)
        result.update(
            reward_lift=lift,
            teacher=lift + 0.5 * max(-0.5, min(0.5, delta)) - 0.01 * len(group.context),
        )
    return result
