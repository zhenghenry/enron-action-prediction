import json, re
from types import SimpleNamespace
import pytest
from signal_pilot import parse_verdict
from training import feed, joint, stream_collect
from training.history_policy import selection_regex, valid, required_prompt
from training.history_eval import compare_history, summarize_history


def task():
    return dict(
        id="a",
        category="task",
        target="secret",
        messages=[{}, dict(content="{}")],
        prompt=[dict(role="system", content="or []"), {}],
        candidates=[dict(time="1", text="history")],
    )


def test_required(monkeypatch):
    monkeypatch.setattr(feed, "HISTORY", True)
    monkeypatch.setattr(feed, "V4", True)
    rx = selection_regex(24, True)
    assert re.fullmatch(rx, "[0,23,8]") and re.fullmatch(rx, "[1]")
    assert not re.fullmatch(rx, "[]") and not re.fullmatch(rx, "[24]")
    for draw in [[], [0, 0], [1], [True], [-1], [0, 1, 2, 3]]:
        assert not valid(draw, 1)
        with pytest.raises(ValueError):
            feed.inputs(task(), draw, 0)
    assert feed.inputs(task(), [0], 0)["controls"] == 0
    assert "[]" not in required_prompt(task()["prompt"])[0]["content"]


def test_no_control_in_eval(monkeypatch, tmp_path):
    monkeypatch.setattr(joint, "HISTORY", True)
    monkeypatch.setattr(joint, "V4", True)

    def job(rows, prefill=False):
        if prefill:
            assert len(rows) == 2
            return dict(result=[-1, -0.95], seconds=1)
        assert [r["id"] for r in rows] == ["a"] and rows[0]["n"] == 1
        return dict(
            result={"a": [dict(tokens=1, thinking=True, truncated=False)]}, seconds=1
        )

    workers = dict(
        generator=None,
        predictor=SimpleNamespace(job=job),
        selections=dict(result={"a": [[0]]}),
    )
    monkeypatch.setattr(joint, "verdict", lambda *a: 0.75)
    rows = joint.collect([task()], workers, tmp_path, None, 25, True)
    assert "baseline" not in rows[0]
    assert summarize_history(rows)["validation/predictor_reward"] == 0.75
    stats = compare_history(
        25,
        rows,
        {20: {"a": {"rewards": [0.25]}}},
        lambda ids, fn: [fn(k) for k in ids],
        {"a": dict(strong=True, category="task")},
    )
    assert stats["rewards_change_since_20"] == [0.5]


def test_single_arm_training(monkeypatch, tmp_path):
    for m in [stream_collect, feed]:
        monkeypatch.setattr(m, "HISTORY", True)
        monkeypatch.setattr(m, "V4", True)
    monkeypatch.setattr(stream_collect, "BATCH", 1)

    def exchange(cmd, body):
        d = json.loads(body)
        if d["add"]:
            assert d["add"][0]["controls"] == 0
        finished = {
            f"a-{i}": dict(tokens=1, thinking=True, truncated=False, grade=i % 2)
            for i in range(32)
        }
        finished.update({"a-base": -1, "a-plus": -0.8})
        return json.dumps(
            dict(
                finished={k: v for k, v in finished.items() if k not in d["seen"]},
                workers={},
            )
        )

    rows = stream_collect.collect(
        [task()],
        {"selections": {"result": {"a": [[0]]}}},
        tmp_path,
        SimpleNamespace(summary={}),
        21,
        exchange,
        "",
        lambda t, s, p, trace: p["grade"],
        joint.progress,
    )
    assert "control_rewards" not in rows[0]
    assert rows[0]["teacher"] == pytest.approx(0.59)


def test_early_stop():
    obj = dict(
        scorable=True,
        evidence="OK",
        actual="yes",
        predicted="yes",
        decision="match",
        details="complete",
    )
    choice = dict(
        finish_reason="stop", message={"content": json.dumps(obj)[:-1] + ",\n"}
    )
    assert parse_verdict(choice, True) == obj
    choice["finish_reason"] = "length"
    with pytest.raises(ValueError):
        parse_verdict(choice, True)
    with pytest.raises(ValueError):
        parse_verdict(
            dict(finish_reason="stop", message={"content": '{"actual":"yes",'}), True
        )
