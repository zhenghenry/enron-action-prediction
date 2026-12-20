from datetime import datetime, timedelta

import annotate
from model import inputs
from pairs import WEEK, allowed, clean, norm, tier


def test_matching():
    s = "can you please send me the budget by Friday?"
    a = ("a", "quarterly report", norm(s))
    b = ("b", "quarterly report", norm("this is about a completely different report"))
    body = (
        "Sounds good.\n -----Original Message-----\nFrom: James\nSent: yesterday\nSubject: Quarterly report\n"
        + s
    )
    answer, q = clean(body)
    assert answer == "Sounds good."
    assert tier([a, b], q, a[1], True) == ("a", 1)
    assert tier([a], "", a[1], True) == ("a", 2)
    assert tier([a, b], "", a[1], True) == (None, 0)
    assert tier([a], "unrelated", a[1], True) == (None, 0)


def test_boundaries():
    for month, day in [(8, 31), (10, 31)]:
        d = datetime(2001, month, day)
        assert not allowed(d, d + timedelta(days=1))
    d = datetime(2001, 11, 30)
    assert allowed(d, d + timedelta(seconds=WEEK))
    assert not allowed(d, d + timedelta(seconds=WEEK + 1))
    assert not allowed(d, d)


def test_blind_and_evidence(monkeypatch):
    x = dict(
        request="Approve this?",
        subject="Cost",
        history=[],
        reply="No",
        lag=34,
        user="a",
    )
    assert set(inputs(x)) == {"request", "subject", "history"}

    def fake(task, payload, *args):
        if "reply" not in payload:
            assert payload == inputs(x)
            return dict(category="APPROVAL", quote="Approve this?")
        return dict(actions=[dict(type="APPROVE", evidence="yes", details="")])

    monkeypatch.setattr(annotate, "run", fake)
    assert annotate.annotate(x)["status"] == "review_reply"
