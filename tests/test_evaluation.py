"""Behavioral checks from the published preregistration. No model is loaded."""
from dataclasses import replace
import pytest
from grok.study import experiments, experiment
from grok.evaluation import Gate, Clock, paired


def test_matrix():
    rows = list(experiments())
    assert [r.number for r in rows] == list(range(1, 53))
    assert [r.number for r in rows if r.target == "stable"] == [13, 26, 39, 52]
    for i, row in enumerate(rows[:26]):
        assert row.harness == "pi"
        assert replace(row, number=i+27, harness="custom") == rows[i+26]
    assert experiment(7).live and not experiment(1).live
    with pytest.raises(ValueError):
        experiment(0)


def test_one_snapshot_for_gap_and_first_hit():
    g = Gate("grokking", 100)
    assert g.check(0, 3792, 894, 0) is None
    assert g.check(25, 3791, 893, 10) is None
    assert g.check(50, 3830, 8850, 30).status == "no_gap"
    with pytest.raises(ValueError):
        g.check(75, 3830, 8900, 40)
    g = Gate("grokking", 100)
    assert g.check(0, 3792, 893, 0) is None
    assert g.check(25, 3830, 8849, 15) is None
    assert g.check(50, 3830, 8850, 45).reward == pytest.approx(.55)


def test_streak_and_deadline():
    g = Gate("stable", 100)
    for i, v in enumerate([8850, 8849, 8850, 8850]):
        assert g.check(i*25, 3810, v, i*15) is None
    assert g.check(100, 3810, 8850, 60).seconds == 60
    assert Gate("generalization", 100).check(0, 0, 8850, 0).reward == 1
    g = Gate("generalization", 100)
    g.check(0, 0, 0, 0)
    assert g.check(25, 3830, 8900, 100).reward == 0


def test_missing_duplicate_and_bad_data():
    g = Gate("stable", 100)
    g.check(0, 0, 0, 0)
    for args in [(0,1,1,0),(50,1,1,2),(25,1,9000,3),(25,1,1,float("nan"))]:
        with pytest.raises(ValueError):
            g.check(*args)


def test_clock_recovery():
    """Include waits during training. Exclude evaluation, inference and pipe delays."""
    unit = 1_000_000_000
    clock = Clock()
    clock.add(0, unit, 16 * unit, 17 * unit)
    resumed = Clock(clock.ns)
    resumed.add(80 * unit, 81 * unit, 111 * unit, 112 * unit)
    assert resumed.seconds == 45


@pytest.mark.parametrize("begin,end", [(9, 15), (10, 21), (11, 11), (12, 11), (10.0, 15), (10, True)])
def test_invalid_worker_interval_is_never_charged(begin, end):
    clock = Clock()
    with pytest.raises(ValueError):
        clock.add(10, begin, end, 20)
    assert clock.ns == 0


def test_paired_estimate():
    assert paired([100, 70], [60, 90], 100)["saved"] == 10
    assert paired([100]*3, [100]*3, 100)["interval"] is None
    with pytest.raises(ValueError):
        paired([100], [100, 100], 100)
