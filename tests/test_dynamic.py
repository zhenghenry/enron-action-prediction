from io import StringIO
from training import batch_score as batch


def test_dynamic_variance(monkeypatch):
    calls = []

    def score(row, s):
        calls.append((row["id"], s))
        if row["id"] == "bad":
            return None
        win = row["id"] == "easy" or (row["id"] == "mixed" and bool(s))
        return dict(
            mode="generator" if s else "baseline",
            judge=dict(
                scorable=True, decision="match" if win else "wrong", details="complete"
            ),
            logp=[-0.5 + len(s) / 10],
        )

    monkeypatch.setattr(batch, "score", score)
    choices = {
        "easy": [[]] * 32,
        "hard": [[0], []] * 16,
        "mixed": [[0], []] * 16,
        "bad": [[]] * 32,
        "invalid": [[1, 1]] * 32,
    }
    tasks = {
        k: dict(
            id=k,
            candidates=[0, 1],
            category="approval",
            strong=True,
            source="direct",
            target="a",
            reply="b",
        )
        for k in choices
    }
    cache = {}
    rows = list(batch.evaluate(tasks, choices, cache, StringIO()))
    m = batch.summarize(rows)
    assert m["sampling/zero_std"] == 1 and m["sampling/retained"] == 2
    assert m["sampling/invalid"] == m["sampling/unscorable"] == 1
    assert (
        m["sampling/all_correct"] == m["sampling/all_wrong"] == m["sampling/mixed"] == 1
    )
    assert m["predictor/reward"] == 0.25
    assert len(calls) == len(set(calls)) == 6
    assert (
        rows == list(batch.evaluate(tasks, choices, cache, StringIO()))
        and len(calls) == 6
    )


def test_overlapping_timing():
    from training.times import occupied

    assert occupied([]) == 0
    assert occupied([(3, 5), (1, 4), (1, 2), (6, 8)]) == 6


def test_validation_keeps_constant_rewards(tmp_path, monkeypatch):
    from training import validate as val
    import json

    folder = tmp_path / "step-05"
    folder.mkdir()
    tasks = {
        "a": dict(prompt=[], candidates=[{}], reply="reply", target="answer"),
        "b": dict(prompt=[], candidates=[{}], reply="reply", target="answer"),
    }

    def remote(command, body=None):
        if body is not None:
            assert "reply" not in body
        else:
            return json.dumps({"a": [[]], "b": [[0]]})

    def score(row, s):
        return dict(
            mode="generator" if s else "baseline",
            judge=dict(
                scorable=True, decision="match" if s else "wrong", details="complete"
            ),
            logp=[-1],
        )

    monkeypatch.setattr(val, "score", score)
    out = val.validate(5, folder, tasks, {}, remote, "/base", "env")
    assert out["validation/scorable"] == 2 and out["validation/paired_lift"] == 0.5


def test_predictor_grouping():
    from training.predictor_groups import Group, summarize, batch
    import pytest

    groups = [Group(str(i), (3,), tuple([1] + [0] * 31)) for i in range(64)]
    with pytest.raises(ValueError):
        batch(groups[:-1])
    groups.extend(
        [Group(str(300 + i), (), (v,) * 32) for i, v in enumerate([0, 1, None])]
    )
    m = summarize(groups)
    assert m["sampling/zero_std"] == 2 and m["sampling/unscorable"] == 1
    assert m["predictor/reward"] == 1 / 32
    data = batch(groups)
    assert sum(len(a) for _, _, a in data) == 2048
    assert data[0][2][0] == 31 / 32 and sum(data[0][2]) == 0


def test_synchronized_assignments():
    from training.paired import assemble, distinct

    t = {
        "id": "task",
        "messages": [{}, dict(content="{}")],
        "candidates": [dict(time="a"), dict(time="b")],
    }
    draws = [[0, 1], [1, 0], [], []]
    ids = distinct(t, draws)
    assert len(ids) == 2
    yes, no = ids[(0, 1)], ids[()]
    groups, scores = assemble(
        t, draws, {yes: [1, 0] * 16, no: [0] * 32}, {"baseline": -1, yes: -0.8, no: -1}
    )
    assert groups[(0, 1)].status == "retain" and groups[()].status == "all_wrong"
    assert scores == [0.58, 0.58, 0, 0]
