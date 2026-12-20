from types import SimpleNamespace

import pytest

from training import supervise as watch


@pytest.fixture(autouse=True)
def isolated_stop(monkeypatch, tmp_path):
    monkeypatch.setattr(watch, "STOP", tmp_path / "STOP_SUPERVISOR")


def test_no_controller_duplicates(monkeypatch):
    monkeypatch.setattr(watch, "commands", lambda: [99])
    assert not watch.recover(3, {})


def test_no_relaunch_while_training(monkeypatch):
    monkeypatch.setattr(watch, "commands", lambda: [])
    assert not watch.recover(
        3, dict(gpu_ready=True, running=[["pair-3/predictor", "joint_train.py"]])
    )


@pytest.mark.parametrize("fallback", [True, False])
def test_relaunch_verifies_both_checkpoints(monkeypatch, tmp_path, fallback):
    calls = []
    monkeypatch.setattr(watch.h200_judge, "ACTIVE", fallback)
    monkeypatch.setattr(
        watch.h200_judge, "stop", lambda remote: calls.append("release")
    )
    monkeypatch.setattr(watch, "commands", lambda: [])
    monkeypatch.setattr(watch, "D", tmp_path)
    monkeypatch.setattr(watch, "next_step", lambda: 4)
    monkeypatch.setattr(watch, "verify", lambda n: calls.append(n))
    monkeypatch.setattr(
        watch.subprocess,
        "Popen",
        lambda argv, **kw: calls.append(argv[-1]) or SimpleNamespace(pid=3),
    )
    assert watch.recover(4, dict(gpu_ready=True, running=[], published=True))
    assert calls == (["release"] if fallback else []) + [3, 4, "training.joint"]

    def failed(n):
        raise ValueError("mismatched")

    monkeypatch.setattr(watch, "verify", failed)
    with pytest.raises(ValueError):
        watch.recover(4, dict(gpu_ready=True, running=[], published=True))
    assert calls.count("training.joint") == 1


def test_recover_clears_partial_judgments_only(monkeypatch, tmp_path):
    example = "a" * 64
    ledger = tmp_path / "judgments.jsonl"
    ledger.write_text('["' + example + '-0",1]\n["other-0",0]\n')
    monkeypatch.setattr(watch, "ssh", lambda cmd: '["' + example + '"]')
    watch.repair_partial(2, tmp_path)
    assert ledger.read_text() == '["other-0",0]\n'
    assert next(tmp_path.glob("*.bak")).exists()
