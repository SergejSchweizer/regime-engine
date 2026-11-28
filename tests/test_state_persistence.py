import json
from itertools import chain, repeat

import numpy as np
import pandas as pd
import pytest

from regime_engine.state_persistence import summarize_state_persistence

_MATRIX = np.array([[0.75, 0.25, 0], [0, 0.5, 0.5], [0, 0, 1]])


def _inference(winners, offsets=None, *, unit="s"):
    if offsets is None:
        offsets = np.arange(len(winners))
    return pd.DataFrame(
        {
            "timestamp_m1": pd.Timestamp("2026-01-01", tz="UTC")
            + pd.to_timedelta(offsets, unit=unit),
            **{
                f"filtered_probability_state_{state}": np.equal(winners, state).astype(float)
                for state in range(3)
            },
            "selected_state": 2,
        }
    )


def _from_runs(runs):
    return _inference(list(chain.from_iterable(repeat(state, length) for state, length in runs)))


def _curve(summary, state):
    return {point["horizon_transitions"]: point for point in summary["by_state"][state]["survival"]}


def test_gap_censoring_and_unknown_entry_even_when_states_match_across_gap():
    frame = _inference(
        [0, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1], [0, 1, 2, 6, 7, 12, 13, 14, 19, 20, 21, 22]
    )
    summary = summarize_state_persistence(frame, _MATRIX)

    assert summary["schema_version"] == "regime-state-persistence.v1"
    assert summary["median_step_seconds"] == 1
    assert summary["gap_threshold_seconds"] == 4
    assert summary["gap_count"] == 2
    assert summary["current_run"] == {
        "state_id": 1,
        "count": 3,
        "span_seconds": 2,
        "entry_observed": True,
    }
    state_0, state_1, _ = summary["by_state"]
    assert (
        state_0["completed_runs"],
        state_0["right_censored_runs"],
        state_0["unknown_entry_runs"],
    ) == (0, 1, 2)
    assert (
        state_1["completed_runs"],
        state_1["right_censored_runs"],
        state_1["unknown_entry_runs"],
    ) == (0, 2, 1)
    assert _curve(summary, 0)[1]["at_risk"] == 0
    assert _curve(summary, 1)[1]["at_risk"] == 2
    assert _curve(summary, 1)[3] == {
        "horizon_transitions": 3,
        "at_risk": 1,
        "probability": 1.0,
        "ci_95": None,
    }
    assert _curve(summary, 1)[7]["probability"] is None


@pytest.mark.parametrize("last_gap,gap_count", [(6, 0), (7, 1)])
def test_fractional_median_and_exact_threshold_at_nanosecond_resolution(last_gap, gap_count):
    frame = _inference([0] * 5, [0, 1, 2, 4, 4 + last_gap], unit="ns")
    summary = summarize_state_persistence(frame, _MATRIX)

    assert summary["median_step_seconds"] == pytest.approx(1.5e-9)
    assert summary["gap_threshold_seconds"] == pytest.approx(6e-9)
    assert summary["gap_count"] == gap_count
    assert summary["covered_elapsed_seconds"] == pytest.approx(4e-9 if gap_count else 10e-9)
    assert summary["current_run"]["count"] == (1 if gap_count else 5)
    assert summary["current_run"]["span_seconds"] == pytest.approx(0 if gap_count else 10e-9)
    assert summary["current_run"]["entry_observed"] is False


def test_discrete_survival_at_exit_and_censor_ties_and_after_last_horizon():
    runs = [(0, 1), (1, 1), (0, 1), (1, 3), (0, 1), (1, 31), (0, 1), (1, 4)]
    summary = summarize_state_persistence(_from_runs(runs), _MATRIX)
    curve = _curve(summary, 1)

    assert [(point["at_risk"], point["probability"]) for point in curve.values()] == [
        (4, 0.75),
        (3, 0.5),
        (1, 0.5),
        (1, 0.5),
        (1, 0.5),
    ]
    assert _curve(summary, 0)[1]["probability"] == 0
    assert _curve(summary, 0)[3]["probability"] is None


def test_terminal_singleton_with_observed_entry_is_censored_at_zero():
    summary = summarize_state_persistence(_inference([0, 0, 1]), _MATRIX)

    assert summary["current_run"] == {
        "state_id": 1,
        "count": 1,
        "span_seconds": 0,
        "entry_observed": True,
    }
    assert summary["by_state"][1]["right_censored_runs"] == 1
    assert _curve(summary, 1)[1]["at_risk"] == 0
    assert _curve(summary, 1)[1]["probability"] is None


def test_calendar_occupancy_and_completed_durations_with_irregular_coverage():
    frame = _inference(
        [0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 1],
        [0, 2, 3, 7, 9, 24, 27, 29, 35, 37, 41, 42],
    )
    summary = summarize_state_persistence(frame, _MATRIX)
    state_0, state_1, state_2 = summary["by_state"]

    assert summary["gap_count"] == 1
    assert summary["covered_elapsed_seconds"] == 27
    assert [state["calendar_time_occupancy_pct"] for state in summary["by_state"]] == pytest.approx(
        [100 * 13 / 27, 100 * 14 / 27, 0]
    )
    assert state_0["completed_run_observations"] == pytest.approx(
        {"count": 2, "mean": 1.5, "median": 1.5, "p10": 1.1, "p90": 1.9}
    )
    assert state_0["completed_run_span_seconds"] == pytest.approx(
        {"count": 2, "mean": 4.5, "median": 4.5, "p10": 1.7, "p90": 7.3}
    )
    assert state_1["completed_run_observations"] == {
        "count": 2,
        "mean": 2,
        "median": 2,
        "p10": 2,
        "p90": 2,
    }
    assert state_1["completed_run_span_seconds"] == pytest.approx(
        {"count": 2, "mean": 5.5, "median": 5.5, "p10": 5.1, "p90": 5.9}
    )
    empty = {"count": 0, "mean": None, "median": None, "p10": None, "p90": None}
    assert state_2["completed_run_observations"] == state_2["completed_run_span_seconds"] == empty
    assert state_0["right_censored_runs"] == state_1["right_censored_runs"] == 1
    assert summary["current_run"]["span_seconds"] == 0


def test_single_observation_argmax_tie_and_absorbing_state_without_wins():
    frame = _inference([0])
    frame["filtered_probability_state_0"] = 0.5
    frame["filtered_probability_state_1"] = 0.5
    original = frame.copy()
    summary = summarize_state_persistence(frame, _MATRIX)

    pd.testing.assert_frame_equal(frame, original)
    assert json.loads(json.dumps(summary, allow_nan=False)) == summary
    assert summary["median_step_seconds"] is None
    assert summary["gap_threshold_seconds"] is None
    assert summary["gap_count"] == 0
    assert summary["covered_elapsed_seconds"] == 0
    assert all(state["calendar_time_occupancy_pct"] is None for state in summary["by_state"])
    assert summary["current_run"] == {
        "state_id": 0,
        "count": 1,
        "span_seconds": 0,
        "entry_observed": False,
    }
    state_0, state_1, state_2 = summary["by_state"]
    assert state_0["unknown_entry_runs"] == 1
    assert state_0["p_ii"] == 0.75
    assert state_0["expected_dwell_observations"] == 4
    assert state_0["absorbing"] is False
    assert state_1["expected_dwell_observations"] == 2
    assert state_2["p_ii"] == 1
    assert state_2["absorbing"] is True
    assert state_2["expected_dwell_observations"] is None
    assert state_2["completed_runs"] == state_2["unknown_entry_runs"] == 0
    assert state_2["right_censored_runs"] == 0
    assert all(
        point["at_risk"] == 0 and point["probability"] is None for point in state_2["survival"]
    )


def test_bootstrap_reproducible_with_non_degenerate_intervals_and_boundary_suppression():
    frame = _from_runs([(0, 1), (1, 1), (0, 1), (1, 4)] * 12 + [(0, 1)])
    summary = summarize_state_persistence(frame, _MATRIX)
    curve = _curve(summary, 1)

    assert summary == summarize_state_persistence(frame, _MATRIX)
    bootstrap = summary["bootstrap"]
    assert (bootstrap["rng"], bootstrap["seed"], bootstrap["replicates"]) == ("PCG64", 0, 1000)
    assert bootstrap["block_length_fragments"] == 4
    assert "conditional on the filtered argmax sequence" in bootstrap["interpretation"]
    assert curve[1]["probability"] == 0.5
    # The v1 seed can put two same-state fragments adjacent at a block join.
    assert curve[1]["ci_95"] == pytest.approx([0.48, 0.52])
    assert curve[3]["ci_95"] == curve[1]["ci_95"]
    assert _curve(summary, 0)[1]["probability"] == 0
    assert _curve(summary, 0)[1]["ci_95"] is None


@pytest.mark.parametrize("completions,long_runs", [(9, 5), (12, 4), (365, 5)])
def test_bootstrap_suppresses_for_run_count_risk_set_or_supported_replicates(
    completions, long_runs
):
    # Long runs cluster near the beginning. For the largest history too few sampled
    # blocks hit that edge to support 950 estimates at horizon 3.
    runs = [(0, 1), (1, 4)] * long_runs
    runs += [(0, 1), (1, 1)] * (completions - long_runs) + [(0, 1)]
    summary = summarize_state_persistence(_from_runs(runs), _MATRIX)
    point = _curve(summary, 1)[3]

    assert summary["by_state"][1]["completed_runs"] == completions
    assert point["at_risk"] == long_runs
    assert point["probability"] == pytest.approx(long_runs / completions)
    assert point["ci_95"] is None
    if completions == 365:
        assert _curve(summary, 1)[1]["ci_95"] is not None


def test_bootstrap_suppresses_interval_at_survival_one_with_ample_support():
    frame = _from_runs([(0, 1), (1, 4)] * 12 + [(0, 1)])
    summary = summarize_state_persistence(frame, _MATRIX)

    assert summary["by_state"][1]["completed_runs"] == 12
    assert _curve(summary, 1)[3] == {
        "horizon_transitions": 3,
        "at_risk": 12,
        "probability": 1.0,
        "ci_95": None,
    }


@pytest.mark.parametrize("offsets", [[0, 0], [1, 0], [0, float("nan")]])
def test_rejects_invalid_or_nonincreasing_timestamps(offsets):
    with pytest.raises(ValueError, match="timestamp_m1"):
        summarize_state_persistence(_inference([0, 1], offsets), _MATRIX)


def test_validates_timestamp_awareness_and_compares_absolute_times():
    frame = _inference([0, 1])
    frame["timestamp_m1"] = ["2026-01-01T01:00:00+01:00", "2025-12-31T19:00:01-05:00"]
    assert summarize_state_persistence(frame, _MATRIX)["median_step_seconds"] == 1
    frame["timestamp_m1"] = ["2026-01-01T00:00:00", "2026-01-01T00:00:01+00:00"]
    with pytest.raises(ValueError, match="timezone-aware"):
        summarize_state_persistence(frame, _MATRIX)


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_rejects_nonfinite_probabilities(invalid):
    frame = _inference([0])
    frame["filtered_probability_state_2"] = invalid
    with pytest.raises(ValueError, match="probabilities must be finite"):
        summarize_state_persistence(frame, _MATRIX)


def test_rejects_incompatible_inputs():
    frame = _inference([0])
    with pytest.raises(ValueError, match="one probability column per state"):
        summarize_state_persistence(frame.drop(columns="filtered_probability_state_0"), _MATRIX)
    with pytest.raises(ValueError, match="timestamp_m1"):
        summarize_state_persistence(frame.iloc[:0], _MATRIX)
    with pytest.raises(ValueError, match="square stochastic matrix"):
        summarize_state_persistence(frame, np.array([[0.5, 0.5]]))
