import pytest
import hashlib, json
from training.packing import owns, layout, packs
from training.overlap import check_stage, update


def row(n, answer):
    return dict(tokens=range(n + 1), routes=range(n), old=range(answer)), 0, 1


def test_offsets_and_clipped_labels():
    rows = [row(9, 4), row(5, 3)]
    assert layout(rows) == ([0, 9, 14], [slice(5, 9), slice(11, 14)])
    rows[0][0]["routes"] = []
    with pytest.raises(ValueError):
        layout(rows)


def test_boundaries_and_kl():
    rows = [row(5, 2) for i in range(36)]
    out = list(packs(iter(rows), 12))
    assert [x for _, p in out for x in p] == rows
    assert [len(p) for probe, p in out if probe] == [1, 1]
    assert max(len(p) for _, p in out) == 2
    assert all(probe and len(p) == 1 for probe, p in packs(rows, 12, True))
    assert all(len(p) == 1 for _, p in packs(rows, 0))
    assert list(packs([row(5, 2), row(20, 5)], 8))[-1][1] == [row(20, 5)]


def test_partition():
    parts = [
        [i for i in range(64) if owns(i, rank, 30)] for rank in ["primary", "helper"]
    ]
    assert sorted(parts[0] + parts[1]) == list(range(64))
    assert len(parts[1]) == 19
    with pytest.raises(ValueError):
        owns(1, "invalid", 30)


def test_stage_requires_correct_pair(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ck = tmp_path / "model"
    ck.write_bytes(b"weights")
    t = tmp_path / "data/dynamic-high/tasks.json"
    t.parent.mkdir(parents=True)
    t.write_bytes(b"abc")
    data = dict(
        prefetched=True,
        step=25,
        source_sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),
        tasks_sha256=hashlib.sha256(t.read_bytes()).hexdigest(),
    )
    check_stage(data, 25, ck)
    with pytest.raises(ValueError):
        check_stage(data, 26, ck)
    ck.write_bytes(b"other")
    with pytest.raises(ValueError):
        check_stage(data, 25, ck)


def test_preselection_order(monkeypatch, tmp_path):
    import threading
    from types import SimpleNamespace

    order = []
    complete = threading.Event()

    def train_replica(rank, *args):
        if rank == "primary":
            assert complete.wait(5)
            return {"ok": 1}
        order.append("helper")

    def prep(*args):
        order.append("preselect")
        complete.set()
        return "staged"

    monkeypatch.setattr("training.overlap.prepare_next", prep)
    workers = dict(
        generator=SimpleNamespace(train=lambda _: order.append("gen")),
        predictor=SimpleNamespace(run=lambda *a: None, train_replica=train_replica),
    )
    result, stage, metrics = update(
        workers, {"generator": {}, "predictor": {}}, 24, tmp_path, True, 30, 12288
    )
    assert order == ["gen", "helper", "preselect"]
    assert result["predictor"] == {"ok": 1} and stage == "staged"
