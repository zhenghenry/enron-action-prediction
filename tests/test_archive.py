import json
from datetime import datetime

import pytest

from decisions import proposed, request
from export import item, memory, rank
from pairs import allowed, split
from predict import score
from retrieve import bm25, search
from screening import reject


def fixture():
    return dict(
        id="a",
        sender="sender",
        employee="rr",
        time="2001-01-02T12:00:00+00:00",
        tier=1,
        subject="Contracts",
        request="Could you please send me a sample agreement?",
        thread=[],
        reply="I am asking Mary to send you the latest form.",
        latency=17,
    )


def test_archive_dates():
    assert split(datetime(2000, 1, 1), True) == "earlier"
    assert split(datetime(2001, 12, 1), True) == "later"
    assert split(datetime(2044, 1, 1), True) == "date_review"
    assert not allowed(datetime(2000, 11, 30), datetime(2000, 12, 1), True)
    assert allowed(datetime(2001, 11, 30), datetime(2001, 12, 7), True)


def test_blind_prompt():
    x = fixture()
    altered = dict(
        x,
        reply="new secret outcome",
        latency=14400,
        category="fabricated",
        actions=["TEST"],
    )
    assert item(x, []) == item(altered, [])
    assert request(x)[0] == "Task assignment"
    assert proposed(x, dict(category="Task assignment", actions=["DELEGATE"]))[
        "actions"
    ] == ["DELEGATE"]
    assert reject(x) == ""
    assert reject(dict(x, tier=2)) == "unvalidated_link"
    assert (
        reject(dict(x, request="Can we meet? Who is he? What happened?"))
        == "multiple_questions"
    )


def test_controls():
    fixture()
    docs = {
        i: dict(mid=i, time=str(10 - i), text="text" + str(i) + "a" * 1200)
        for i in range(5)
    }
    out = memory([1, 1, 2, 3, 4], docs)
    assert len(out) == 3 and all(len(x["text"]) == 850 for x in out)
    assert memory([], docs) == []
    assert bm25(1, 1, 5, 10, 10) > bm25(1, 4, 5, 10, 10)
    assert search({"s"}, {"s": {"a": 1}}, 1, {"a": 4}, 4)["a"] > 0


def test_teacher_does_not_rerank_blind():
    import numpy as np

    x = fixture()
    v = {
        "a": np.array([1.0, 0.0]),
        "aa": np.array([0.0, 1.0]),
        "one": np.array([0.9, 0.1]),
        "two": np.array([0.1, 0.9]),
    }
    r = dict(
        blind=["one", "two"],
        teacher=["two"],
        signals={"one": [1, 0, [], []], "two": [1, 5, [], []]},
    )
    expected = rank(x, r, v)[0]
    assert expected == ["one", "two"]
    v.pop("aa")
    assert rank(x, dict(r, teacher=[]), v)[0] == expected


def test_refuse_unverified(tmp_path):
    p = tmp_path / "ref"
    p.write_text(json.dumps(dict(id="a", actions=["ANSWER"], verified=False)))
    with pytest.raises(ValueError, match="human-verified"):
        score([], p)


def test_h200_client_wire_format(monkeypatch):
    import io
    import predict

    def fake(req, timeout):
        data = json.loads(req.data)
        assert "new secret outcome" not in str(data)
        assert data["temperature"] == 1
        assert data["top_p"] == 0.95 and data["top_k"] == 20
        assert data["chat_template_kwargs"]["enable_thinking"] is True
        assert data["max_tokens"] == 32768
        choice = dict(
            message=dict(
                reasoning="test hidden trace",
                content=json.dumps(
                    dict(actions=[dict(type="DELEGATE", details="Ask a colleague")])
                ),
            ),
            finish_reason="stop",
        )
        return io.BytesIO(
            json.dumps(dict(choices=[choice], usage={"completion_tokens": 13})).encode()
        )

    monkeypatch.setattr(predict.urllib.request, "urlopen", fake)
    result = predict.infer(
        item(dict(fixture(), reply="new secret outcome"), []), "fake", 8000
    )
    assert result["actions"][0]["type"] == "DELEGATE"
    assert "test hidden trace" not in str(result)
