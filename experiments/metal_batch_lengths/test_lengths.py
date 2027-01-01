"""Negative checks for the split, raw rows and the training-only fit."""

import copy

import pytest
from length_plan import BLOCKS, MIXED, STEPS, check_rows, sequence
from length_replay import specs, uniform


def test_reversals_and_matched_controls():
    fit = {(s["concurrency"], s["isl"]) for s in specs("fit")}
    held = {(s["concurrency"], s["isl"]) for s in specs("hold")}
    assert len(fit) == 12 and len(held) == 18 and fit.isdisjoint(held)
    for split, grid in [("fit", fit), ("hold", held)]:
        for k in range(0, BLOCKS, 2):
            first, second = sequence(split, k), sequence(split, k + 1)
            assert list(first) == list(reversed(second))
            assert {(b, t) for b, v in first.items() for t, s in v if not s} == grid
            for b, v in first.items():
                assert [(t, -s) for t, s in v] == list(reversed(second[b]))
                assert {t for t, s in v if s} == (set(MIXED) if split == "hold" else set())
                for t, swing in v:
                    assert all((b, x) in grid for x in (t, t - swing, t + swing))
                    assert t % 256 > 8 and t % 256 + STEPS <= 256


def test_mixed_points_are_never_scored():
    rows = [
        dict(block=k, batch=b, live=t, swing=s, ns=[1000 if s else 2] * STEPS)
        for k in range(BLOCKS)
        for b, v in sequence("hold", k).items()
        for t, s in v
    ]
    for omit in (None, 0, 5):
        points = uniform(rows, "hold", omit)
        assert len(points) == 18 and all(p["value"] == 2e-9 for p in points)


def test_repeated_history_validation():
    cells = [(1088, 512), (576, 0), (1600, 0)]
    rows = [
        dict(
            batch=2,
            live=t,
            swing=s,
            ns=[100] * STEPS,
            top=top,
            repeat=n,
            different=0,
            max_abs=0,
            top_changes=0,
        )
        for (t, s), top, n in zip(cells, [[7, 10], [7, 22], [46, 10]], [0, 1, 1], strict=True)
    ]
    check_rows(rows, 2, cells)
    for k, v in [("ns", [50]), ("repeat", 2), ("top", [7, 11]), ("max_abs", 1.0), ("different", 1)]:
        bad = copy.deepcopy(rows)
        bad[-1][k] = v
        with pytest.raises(AssertionError):
            check_rows(bad, 2, cells)
    with pytest.raises(ValueError):
        check_rows(rows[:-1], 2, cells)


def test_paired_difference_before_aggregation():
    from length_report import mixed

    # On even blocks the mixture matches the long batch, on odd the mean.
    def duration(block, live, swing):
        pos = live + (512 if swing and block % 2 == 0 else 0)
        return [1000 * (pos + block * 100)] * STEPS

    rows = [
        dict(block=k, batch=b, live=t, swing=s, ns=duration(k, t, s))
        for k in range(BLOCKS)
        for b, v in sequence("hold", k).items()
        for t, s in v
    ]
    report = list(mixed(list(reversed(rows))))
    assert len(report) == 12
    assert all(x[3:] == (256.0, 256.0, 0, 512, -512, 6) for x in report)
    with pytest.raises(AssertionError):
        list(mixed([*rows, rows[0]]))


def test_corpus_regenerated_from_uniform_windows(tmp_path):
    import yaml
    from length_plan import HERE
    from length_replay import heldout

    published = yaml.safe_load((HERE / "heldout.yaml").read_text())
    revision = published["points"][0]["source"]["url"].split("/tree/")[1].split("/")[0]
    new = tmp_path / "heldout.yaml"
    heldout(new, revision)
    assert yaml.safe_load(new.read_text()) == published
