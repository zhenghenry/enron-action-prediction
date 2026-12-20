import json, re
from types import SimpleNamespace
import pytest
from training import cap_comparison as cap
from training.history_policy import valid, selection_regex


def test_limit_override_is_opt_in():
    draw = list(range(8))
    assert valid(draw, 24, 8) and not valid(draw, 24)
    rx = selection_regex(24, True, 8)
    for n in range(10):
        encoded = json.dumps(list(range(n)), separators=(",", ":"))
        assert bool(re.fullmatch(rx, encoded)) == (1 <= n <= 8)
    assert not valid([0, 1, 1, 2], 24, 8)
    with pytest.raises(ValueError):
        selection_regex(24, True, 4)


def test_step25_matching(tmp_path, monkeypatch):
    ts = [
        dict(
            id=k,
            category="information",
            strong=True,
            prompt=[dict(role="system"), {}],
            messages=[{}, dict(content=json.dumps({"recipient": k}))],
            candidates=[dict(time=str(i)) for i in range(24)],
        )
        for k in "abc"
    ]
    base = [dict(id=t["id"], context=[1, 2, 3], rewards=[0.25]) for t in ts]

    def select(req):
        assert all(
            r["history_limit"] == 8 and "one to eight" in r["messages"][0]["content"]
            for r in req
        )
        return {"result": {"a": [[3, 2, 1]], "b": [[1, 2, 3, 4]], "c": [[5]]}}

    def predict(req):
        assert [x["id"] for x in req] == ["b", "c"] and all(x["n"] == 1 for x in req)
        return {"result": {"b": [{}], "c": [{}]}}

    workers = {
        k: SimpleNamespace(job=f, step=25, evaluation=True)
        for k, f in [("generator", select), ("predictor", predict)]
    }
    monkeypatch.setattr(cap, "lengths", lambda w, txts: [len(t) for t in txts])

    def grade(t, sel, p, trace):
        return 0.75 if t["id"] == "b" else None

    stats = cap.run(ts, workers, tmp_path, base, grade)
    assert stats["caps/excluded"] == 1 and stats["caps/changed"] == 2
    assert stats["caps/reward_change"] == 0.25 and stats["caps/over_three"] == 1
    workers["generator"].job = None
    assert cap.run(ts, workers, tmp_path, base, grade)["caps/reward_change"] == 0.25
    workers["generator"].evaluation = False
    with pytest.raises(ValueError):
        cap.run(ts, workers, tmp_path, base, grade)
