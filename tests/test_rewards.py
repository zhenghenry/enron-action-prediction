import pytest

from rewards import rewards


def test_paired_rewards():
    base = {
        "id": "x",
        "mode": "baseline",
        "target": "a",
        "reply": "b",
        "logp": [-2, -2],
        "judge": {"scorable": True, "decision": "match", "details": "complete"},
    }
    assert rewards(base, base, 0)["generator"] == 1
    r = dict(base, mode="history", logp=[-1, -1])
    assert rewards(base, r, 3)["student"] == 1
    assert rewards(base, r, 3)["generator"] == pytest.approx(1.22)
    r["judge"] = dict(base["judge"], decision="wrong")
    assert rewards(base, r, 3)["student"] == 0
    assert rewards(base, r, 3)["generator"] == pytest.approx(0.22)
    r["judge"] = dict(base["judge"], details="contradicted")
    assert rewards(base, r, 1)["student"] == 0
    r["judge"]["scorable"] = False
    assert rewards(base, r, 2) is None
    with pytest.raises(ValueError):
        rewards(base, dict(r, target="other"), 2)
