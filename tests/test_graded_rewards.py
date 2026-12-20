from training.predictor_groups import Group, summarize
from training.reward_version import score


def test_grading():
    for label, detail, value in [
        ("wrong", "complete", 0),
        ("match", "contradicted", 0),
        ("partial", "contradicted", 0),
        ("partial", "incomplete", 0.25),
        ("match", "incomplete", 0.75),
        ("match", "complete", 1),
    ]:
        v = {"scorable": True, "decision": label, "details": detail}
        assert score(v) == value
        assert score(v, False) == int(value >= 0.75)
    assert score({"scorable": False}) is None


def test_fractional_groups():
    g = Group("a", (), (0.25, 0.75) * 16)
    assert g.status == "retain"
    assert g.advantages() == (-0.25, 0.25) * 16
    flat = Group("b", (), (None,) + (0.25,) * 31)
    assert flat.status == "constant_partial"
    assert summarize([g, flat])["sampling/zero_std"] == 1


def test_training_uses_graded_verdict_and_records_trace(tmp_path, monkeypatch):
    import json
    from training import joint

    rubric = "test rubric"
    monkeypatch.setattr(joint, "GRADED", True)
    monkeypatch.setattr(joint, "RUBRIC", rubric)

    def mock(context, reply, actions, **kwargs):
        assert kwargs["rubric"] == rubric
        assert context["additional_history"] == [{"time": "t"}]
        return {"scorable": True, "decision": "partial", "details": "incomplete"}, 0.5

    monkeypatch.setattr(joint, "judge", mock)
    path = tmp_path / "traces.jsonl"
    task = {
        "messages": [{}, dict(content="{}")],
        "candidates": [{"time": "t"}],
        "reply": "OK",
    }
    pred = {"truncated": False, "actions": [{"type": "ACCEPT", "details": "Agreed"}]}
    assert joint.verdict(task, [0], pred, (path, "id-1")) == 0.25
    assert json.loads(path.read_text())["score"] == 0.25
