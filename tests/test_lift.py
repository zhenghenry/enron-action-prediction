import json
from types import SimpleNamespace
import pytest
from training import stream_collect, feed, joint
from training.paired import matched_teacher
from training.predictor_groups import Group


def test_lift_requires_paired_evidence():
    g = Group("a", (1, 2), (0.75,) * 16 + (None,) * 16)
    assert "teacher" not in matched_teacher(g, (None,) * 16 + (1,) * 16, 0)
    a = matched_teacher(g, (0.25,) * 16 + (1,) * 16, 0.8)
    assert a["paired_count"] == 16
    assert a["teacher"] == pytest.approx(0.5 + 0.25 - 0.02)
    assert matched_teacher(g, (1,) * 32, 0)["teacher"] == pytest.approx(-0.27)
    empty = Group("a", (), g.rewards)
    assert matched_teacher(empty, g.rewards, 0)["teacher"] == 0
    with pytest.raises(ValueError):
        matched_teacher(empty, (0,) * 32, 0)


def test_controls_are_separate_and_reusable(tmp_path, monkeypatch):
    monkeypatch.setattr(stream_collect, "BATCH", 1)
    for module in (stream_collect, feed):
        monkeypatch.setattr(module, "V4", True)
        monkeypatch.setattr(module, "HISTORY", False)
    t = dict(
        id="p",
        target="private target",
        category="task",
        messages=[{}, dict(content="{}")],
        candidates=[dict(time="1", text="evidence")],
    )
    workers = {"selections": {"result": {"p": [[0]]}}}
    calls = []

    def remote(cmd, body):
        d = json.loads(body)
        if d["add"]:
            r = d["add"][0]
            assert r["controls"] == 32 and "private target" not in str(
                r["messages"] + r["base"]
            )
        events = {"p-base": -1, "p-plus": -0.8}
        for i in range(32):
            for tag in ("", "c"):
                events[f"p-{tag}{i}"] = dict(
                    control=bool(tag),
                    reward=0 if tag else i % 2,
                    tokens=5,
                    thinking=True,
                    truncated=False,
                )
        return json.dumps(
            dict(
                finished={k: v for k, v in events.items() if k not in d["seen"]},
                workers={},
            )
        )

    def grade(task, sel, pred, trace):
        calls.append((bool(sel), pred["control"]))
        return pred["reward"]

    def run():
        return stream_collect.collect(
            [t],
            workers,
            tmp_path,
            SimpleNamespace(summary={}),
            21,
            remote,
            "",
            grade,
            joint.progress,
        )[0]

    row = run()
    assert len(calls) == 64 and all(x != y for x, y in calls)
    assert len(row["rewards"]) == 32 and row["thinking"] == 32
    assert row["teacher"] == pytest.approx(0.59)
    assert row["status"] == "retain"
    (tmp_path / "rows.jsonl").unlink()
    assert run()["teacher"] == row["teacher"] and len(calls) == 64


def test_empty_eval_shares_one_decision(tmp_path, monkeypatch):
    monkeypatch.setattr(joint, "V4", True)
    monkeypatch.setattr(joint, "HISTORY", False)
    task = {"id": "p", "category": "approval"}
    monkeypatch.setattr(
        joint,
        "generate",
        lambda *args: (
            {"p": ((), 0)},
            {"p": [dict(thinking=True, tokens=1, truncated=False)]},
            0,
            0,
            0,
        ),
    )
    calls = []

    def grade(*args):
        calls.append(1)
        return 0.75

    monkeypatch.setattr(joint, "verdict", grade)
    row = joint.collect([task], {}, tmp_path, None, 25, True)[0]
    assert len(calls) == 1 and row["rewards"] == [row["baseline"]] == [0.75]


def test_status_check_scopes_extra_instruction():
    from training.status_rule import CHECK, instructions

    assert (
        instructions("rubric", [{"details": "Provide a STATUS report"}])
        == "rubric" + CHECK
    )
    assert (
        instructions("rubric", [{"details": "Send updates tomorrow"}])
        == "rubric" + CHECK
    )
    assert instructions("rubric", [{"details": "Agree to meet tomorrow"}]) == "rubric"
