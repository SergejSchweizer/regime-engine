"""Summarize fitted and observed persistence of filtered argmax states."""

from itertools import pairwise
from math import cbrt
from typing import Any

import numpy as np
import pandas as pd

_SCHEMA_VERSION = "regime-state-persistence.v1"
_HORIZONS = (1, 3, 7, 14, 30)
_BOOTSTRAP_SEED_V1 = 0
_BOOTSTRAP_REPLICATES = 1000
_INTERVAL_INTERPRETATION = (
    "Pointwise 95% moving-block bootstrap intervals are conditional on the filtered "
    "argmax sequence, with the fitted model and latent state assignments held fixed."
)


def _timestamps(column: pd.Series) -> pd.DatetimeIndex:
    if isinstance(column.dtype, pd.DatetimeTZDtype):
        timestamps = pd.DatetimeIndex(column).tz_convert("UTC")
    else:
        try:
            parsed = [pd.Timestamp(value) for value in column]
            if any(value.tzinfo is None for value in parsed):
                raise ValueError("Expected timezone-aware values")
            timestamps = pd.to_datetime(parsed, utc=True)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("timestamp_m1 must contain timezone-aware timestamps") from exc
    if timestamps.hasnans or not timestamps.is_unique or not timestamps.is_monotonic_increasing:
        raise ValueError("timestamp_m1 must be valid, unique and strictly increasing")
    return timestamps


def _kaplan_meier(durations: np.ndarray, completed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # A completed run of L observations exits on transition L. A censored run
    # contributes through its last observed transition, L - 1.
    max_horizon = _HORIZONS[-1]
    durations = np.minimum(durations, max_horizon + 1)
    totals = np.bincount(durations, minlength=max_horizon + 2)
    exits = np.bincount(durations[completed], minlength=max_horizon + 2)[1:-1]
    risk = np.cumsum(totals[::-1])[::-1][1:-1]
    exit_fraction = np.divide(exits, risk, out=np.zeros(max_horizon), where=risk > 0)
    survival = np.where(risk > 0, np.cumprod(1.0 - exit_fraction), np.nan)
    indices = np.asarray(_HORIZONS) - 1
    return risk[indices], survival[indices]


def _bootstrap_survival(
    run_states: np.ndarray,
    durations: np.ndarray,
    completed: np.ndarray,
    known_entry: np.ndarray,
    eligible_states: list[int],
    block_length: int,
) -> dict[int, np.ndarray]:
    samples = {
        state: np.empty((_BOOTSTRAP_REPLICATES, len(_HORIZONS))) for state in eligible_states
    }
    if not eligible_states:
        return samples

    fragment_count = len(run_states)
    block_count = (fragment_count + block_length - 1) // block_length
    rng = np.random.Generator(np.random.PCG64(_BOOTSTRAP_SEED_V1))
    offsets = np.arange(block_length)
    for replicate in range(_BOOTSTRAP_REPLICATES):
        starts = rng.integers(fragment_count - block_length + 1, size=block_count)
        indices = (starts[:, None] + offsets).ravel()[:fragment_count]
        for state in eligible_states:
            # Resample intact fragments with their original censoring flags. In
            # particular, consecutive draws of the same state remain distinct.
            selected = indices[(run_states[indices] == state) & known_entry[indices]]
            _, samples[state][replicate] = _kaplan_meier(durations[selected], completed[selected])
    return samples


def _duration_statistics(values: np.ndarray) -> dict[str, int | float | None]:
    if not values.size:
        return {"count": 0, "mean": None, "median": None, "p10": None, "p90": None}
    p10, median, p90 = np.quantile(values, [0.1, 0.5, 0.9]).tolist()
    return {
        "count": int(values.size),
        "mean": float(values.mean()),
        "median": median,
        "p10": p10,
        "p90": p90,
    }


def summarize_state_persistence(
    inference: pd.DataFrame, transition_matrix: np.ndarray
) -> dict[str, Any]:
    """Return a JSON-compatible persistence summary for a nonempty inference history.

    Survival at horizon h is the probability of staying for h transitions after
    entry. The first fragment of each uninterrupted observation segment has
    unknown entry and is excluded from the survival risk sets. Censoring at h
    contributes to the risk set at h. The current run's count and span are
    lower bounds observed through the last timestamp.

    Calendar-time occupancy attributes each covered interval to its starting
    state. Coverage excludes long gaps and ends at the last timestamp.
    Completed calendar spans end at the timestamp of the observed state change.

    Bootstrap intervals are pointwise and conditional on the filtered argmax
    history, with the fitted model and latent state assignments held fixed.
    """
    transition = np.asarray(transition_matrix, dtype=float)
    if (
        transition.ndim != 2
        or transition.shape[0] == 0
        or transition.shape[0] != transition.shape[1]
        or not np.isfinite(transition).all()
        or np.any((transition < 0) | (transition > 1))
        or not np.allclose(transition.sum(axis=1), 1.0, rtol=0.0, atol=1e-8)
    ):
        raise ValueError("transition_matrix must be a finite square stochastic matrix")
    state_count = transition.shape[0]
    probability_columns = [f"filtered_probability_state_{state}" for state in range(state_count)]
    actual_columns = {
        column for column in inference if str(column).startswith("filtered_probability_state_")
    }
    if (
        inference.empty
        or not inference.columns.is_unique
        or "timestamp_m1" not in inference
        or actual_columns != set(probability_columns)
    ):
        raise ValueError("inference must contain timestamp_m1 and one probability column per state")
    probabilities = inference[probability_columns].to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(probabilities).all():
        raise ValueError("filtered probabilities must be finite")
    states = probabilities.argmax(axis=1)
    timestamps = _timestamps(inference["timestamp_m1"])
    ticks = timestamps.asi8.tolist()
    seconds_per_tick = pd.Timedelta(1, unit=timestamps.unit) / pd.Timedelta(seconds=1)

    deltas = [current - previous for previous, current in pairwise(ticks)]
    ordered_deltas = sorted(deltas)
    # Compare integer ticks so a gap exactly four times the median stays in the segment.
    twice_median = (
        ordered_deltas[(len(deltas) - 1) // 2] + ordered_deltas[len(deltas) // 2]
        if deltas
        else None
    )
    threshold = 2 * twice_median if twice_median is not None else None
    gaps = (
        np.array([delta > threshold for delta in deltas], dtype=bool)
        if deltas
        else np.array([], dtype=bool)
    )
    boundaries = np.flatnonzero(gaps | (states[1:] != states[:-1]))
    starts = np.r_[0, boundaries + 1]
    lengths = np.diff(np.r_[starts, len(states)])
    run_states = states[starts]
    known_entry = np.r_[False, ~gaps[boundaries]]
    completed = known_entry & np.r_[~gaps[boundaries], False]
    durations = lengths - ~completed

    occupied_ticks = [0] * state_count
    for state, delta, gap in zip(states[:-1], deltas, gaps, strict=True):
        if not gap:
            occupied_ticks[state] += delta
    covered_ticks = sum(occupied_ticks)
    completed_indices = np.flatnonzero(completed)
    completed_spans_seconds = np.array(
        [(ticks[starts[i + 1]] - ticks[starts[i]]) * seconds_per_tick for i in completed_indices]
    )

    fragment_count = len(starts)
    cube_root = int(cbrt(fragment_count))
    block_length = max(2, cube_root + (cube_root**3 < fragment_count))
    risk_sets, estimates = [], []
    state_summaries = []
    eligible_horizons = {}
    for state, diagonal in enumerate(transition.diagonal()):
        wins = run_states == state
        eligible_runs = wins & known_entry
        completed_count = int(completed[wins].sum())
        risk, survival = _kaplan_meier(durations[eligible_runs], completed[eligible_runs])
        risk_sets.append(risk)
        estimates.append(survival)
        if fragment_count >= 20 and completed_count >= 10:
            supported = np.flatnonzero((risk >= 5) & (survival > 0) & (survival < 1))
            if supported.size:
                eligible_horizons[state] = supported
        p_ii = float(diagonal)
        occupancy_pct = 100 * occupied_ticks[state] / covered_ticks if covered_ticks else None
        state_summaries.append(
            {
                "state_id": state,
                "p_ii": p_ii,
                "expected_dwell_observations": None if p_ii == 1 else 1 / (1 - p_ii),
                "absorbing": p_ii == 1,
                "calendar_time_occupancy_pct": occupancy_pct,
                "completed_runs": completed_count,
                "completed_run_observations": _duration_statistics(lengths[wins & completed]),
                "completed_run_span_seconds": _duration_statistics(
                    completed_spans_seconds[run_states[completed_indices] == state]
                ),
                "right_censored_runs": int((eligible_runs & ~completed).sum()),
                "unknown_entry_runs": int((wins & ~known_entry).sum()),
            }
        )

    samples = _bootstrap_survival(
        run_states, durations, completed, known_entry, list(eligible_horizons), block_length
    )
    for state, summary in enumerate(state_summaries):
        intervals = {}
        for index in eligible_horizons.get(state, ()):
            values = samples[state][:, index]
            supported = values[np.isfinite(values)]
            if supported.size >= 950:
                intervals[index] = np.quantile(supported, [0.025, 0.975]).tolist()
        summary["survival"] = [
            {
                "horizon_transitions": horizon,
                "at_risk": int(risk),
                "probability": float(probability) if risk else None,
                "ci_95": intervals.get(index),
            }
            for index, (horizon, risk, probability) in enumerate(
                zip(_HORIZONS, risk_sets[state], estimates[state], strict=True)
            )
        ]

    return {
        "schema_version": _SCHEMA_VERSION,
        "median_step_seconds": twice_median * seconds_per_tick / 2 if deltas else None,
        "gap_threshold_seconds": threshold * seconds_per_tick if deltas else None,
        "gap_count": int(gaps.sum()),
        "covered_elapsed_seconds": covered_ticks * seconds_per_tick,
        "bootstrap": {
            "replicates": _BOOTSTRAP_REPLICATES,
            "seed": _BOOTSTRAP_SEED_V1,
            "rng": "PCG64",
            "block_length_fragments": block_length,
            "interpretation": _INTERVAL_INTERPRETATION,
        },
        "by_state": state_summaries,
        "current_run": {
            "state_id": int(states[-1]),
            "count": int(lengths[-1]),
            "span_seconds": (ticks[-1] - ticks[starts[-1]]) * seconds_per_tick,
            "entry_observed": bool(known_entry[-1]),
        },
    }
