import json

import generator_pilot as gp


def test_selection_is_scoped(monkeypatch):
    candidates = [
        {
            "ref": i,
            "time": "2001-01-01",
            "sender": "a",
            "subject": "b",
            "text": "x" * 900,
            "private": "hidden",
        }
        for i in (101, 102)
    ]
    choices = iter([[99], [0, 0], [1]])

    def server(path, **kwargs):
        prompt = json.loads(kwargs["messages"][1]["content"])
        assert set(prompt) == {"request", "candidates"}
        assert len(prompt["candidates"][0][-1]) == 900
        assert "hidden" not in str(prompt)
        assert not kwargs["chat_template_kwargs"]["enable_thinking"]
        return {
            "choices": [{"message": {"content": json.dumps({"ids": next(choices)})}}]
        }

    monkeypatch.setattr(gp, "post", server)
    assert gp.choose({}, candidates) == [candidates[1]]
