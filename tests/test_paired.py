import json
from types import SimpleNamespace
from training import joint
from training.paired import teacher_score
from training.predictor_groups import Group


def test_teacher_uses_even_constant_groups():
    assert teacher_score(Group("x", (), (1,) * 32), 0) == 1
    assert teacher_score(Group("x", (0,), (0,) * 32), 0.6) == 0.24
    assert teacher_score(Group("x", (0,), (1, 0) * 16), -0.2) == 0.39


def test_batch_replaces_only_for_predictor(monkeypatch, tmp_path):
    tasks = [dict(id=str(i), category="task") for i in range(260)]

    def gen(tasks, workers, evaluation):
        contexts = {t["id"]: ((0,), 0.1) for t in tasks}
        draws = {
            k: [
                dict(
                    tokens=10,
                    thinking=True,
                    truncated=False,
                    match=int(k == "0" or (int(k) > 1 and i % 2)),
                )
                for i in range(32)
            ]
            for k in contexts
        }
        return contexts, draws, 1, 1, 1

    monkeypatch.setattr(joint, "generate", gen)
    monkeypatch.setattr(joint, "verdict", lambda t, s, p, trace=None: p["match"])
    rows = joint.collect(
        tasks,
        {"predictor": SimpleNamespace(run=lambda cmd: None)},
        tmp_path,
        SimpleNamespace(summary={}),
        1,
    )
    assert len(rows) == 66
    assert rows[0]["status"] == "all_correct" and rows[1]["status"] == "all_wrong"
    assert rows[0]["teacher"] == 1.04 and rows[1]["teacher"] == 0.04
    assert sum(len(r["rewards"]) for r in rows if r["status"] == "retain") == 2048


def test_one_selector_call_builds_one_student_prompt():
    t = dict(
        id="a",
        prompt=[{"role": "system", "content": "select"}],
        candidates=[dict(time="1", text="context")],
        messages=[{}, dict(content="{}")],
        target="SECRET_LABEL",
    )

    def generator(rows):
        assert len(rows) == 1 and rows[0]["n"] == 1
        return dict(result={"a": [[0]]}, seconds=1)

    def predictor(rows, prefill=False):
        if prefill:
            assert len(rows) == 2 and rows[0]["target"] == rows[1]["target"]
            return dict(result=[-2, -1.9], seconds=2)
        assert "SECRET_LABEL" not in json.dumps(rows)
        assert len(rows) == 1 and rows[0]["n"] == 32
        assert (
            json.loads(rows[0]["messages"][1]["content"])["additional_history"]
            == t["candidates"]
        )
        return dict(result={"a": [{}] * 32}, seconds=3)

    contexts, draws, *_ = joint.generate(
        [t],
        {
            "generator": SimpleNamespace(job=generator),
            "predictor": SimpleNamespace(job=predictor),
        },
        False,
    )
    assert len(draws["a"]) == 32 and abs(contexts["a"][1] - 0.1) < 1e-8


def test_partial_judgment_excluded_from_both_means():
    from training.predictor_groups import summarize

    scores = (None, 1, 0, 0) + (None,) * 28
    g = Group("mixed", (), scores)
    assert g.status == "retain"
    assert teacher_score(g, 0) == 1 / 3
    advantages = g.advantages()
    assert advantages[0] is None
    assert abs(sum(a for a in advantages if a is not None)) < 1e-8
    assert abs(advantages[1] - 2 / 3) < 1e-8
    assert Group("constant", (), (None,) + (0,) * 31).status == "all_wrong"
    assert Group("good", (), (None,) + (1,) * 31).status == "all_correct"
    assert Group("bad", (), (None,) * 32).status == "unscorable"
    assert summarize([g])["sampling/retained_draws"] == 3


def test_continuous_refill_and_order(tmp_path, monkeypatch):
    from training import stream_collect as sc

    monkeypatch.setattr(sc, "BATCH", 2)
    monkeypatch.setattr(sc.time, "sleep", lambda _: None)
    ts = [
        dict(
            id=str(i),
            target="reference",
            messages=[{}, dict(content="{}")],
            category="task",
            candidates=[dict(time="1", text="context")] if sc.HISTORY else [],
        )
        for i in range(3)
    ]

    def out(k):
        results = {
            str(k) + "-" + str(i): dict(
                tokens=1,
                thinking=True,
                truncated=False,
                reward=None if not i else int(i == 1 and k != 0),
            )
            for i in range(32)
        }
        if sc.HISTORY:
            results.update({f"{k}-base": -1.0, f"{k}-plus": -1.0})
        return results

    calls = []

    def remote(cmd, body):
        calls.append([r["id"] for r in json.loads(body)["add"]])
        items = {}
        if len(calls) == 1:
            items = out(1)
        elif len(calls) == 2:
            items = out(0)
        elif calls[-1] == ["2"]:
            items = out(2)
        assert len(calls) < 50000
        return json.dumps(dict(finished=items, workers={}))

    wb = SimpleNamespace(summary={})
    rows = sc.collect(
        ts,
        {"selections": dict(result={r["id"]: [[0] if sc.HISTORY else []] for r in ts})},
        tmp_path,
        wb,
        1,
        remote,
        "",
        lambda t, s, p, trace: p["reward"],
        joint.progress,
    )
    assert [r["id"] for r in rows] == ["0", "1", "2"]
    assert calls[0] == ["0", "1"] and calls.count(["2"]) == 1
    assert rows[2]["teacher"] == 1 / 31 - (0.01 if sc.HISTORY else 0)
    assert wb.summary["progress/retained_for_update"] == 2
