from training.selection_metrics import training_choices


def test_distinct_selection_denominators():
    rows = [
        {"context": [], "teacher": 0, "status": "all_wrong"},
        {"context": [1], "teacher": 0.5, "status": "retain"},
        {"context": [], "status": "unscorable"},
    ]
    m = training_choices(
        {"result": {"a": [[]], "b": [[1]], "c": [[]], "d": [[1, 2]], "e": [[1, 2, 3]]}},
        rows,
    )
    assert m["generator/pool/empty_fraction"] == 0.4
    assert m["generator/pool/mean_emails"] == 1.2
    assert m["generator/trained/empty_fraction"] == 0.5
    assert m["generator/retained/empty_fraction"] == 0
