"""Compare Gaussian states across medallion model summaries."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from fractions import Fraction
from typing import Any

import numpy as np
from scipy.linalg import solve_triangular
from scipy.linalg.lapack import dpocon
from scipy.optimize import linear_sum_assignment

_DISTANCE_THRESHOLD = math.log(2.0)
_PLAUSIBILITY_LOSS = 0.05
_SYMMETRY_REL_TOL = 1e-10
_SYMMETRY_ROUNDOFF_TOL = 8 * np.finfo(np.float64).eps
_RECIPROCAL_CONDITION_FLOOR = 1e-8


def _covariance_average(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    # Add first to preserve subnormal values, but halve before adding where the sum overflows.
    with np.errstate(over="ignore"):
        total = first + second
    return np.where(np.isinf(total), first / 2.0 + second / 2.0, total / 2.0)


def _scale_exponents(variances: np.ndarray) -> np.ndarray:
    # Scale each feature by a power of two to bring its variance near one.
    return -(np.frexp(variances)[1] // 2)


def _rescale_covariance(covariance: np.ndarray, exponents: np.ndarray) -> np.ndarray:
    return np.ldexp(covariance, exponents[:, None] + exponents[None, :])


def _is_materially_asymmetric(
    covariance: np.ndarray, variances: np.ndarray, exponents: np.ndarray
) -> bool:
    # Keep the 1e-10 relative allowance for nonzero entries. Near zero, also
    # allow an absolute difference up to 8 * float64 eps * sqrt(var_i * var_j),
    # the covariance scale of that feature pair. Unrelated variances have no effect.
    pair_scales = np.maximum(np.abs(covariance), np.abs(covariance.T))
    nonzero = pair_scales > 0.0
    normalized = np.divide(covariance, pair_scales, out=np.zeros_like(covariance), where=nonzero)
    beyond_relative_tolerance = np.abs(normalized - normalized.T) > _SYMMETRY_REL_TOL
    if not beyond_relative_tolerance.any():
        return False

    # Compare in power-of-two scaled coordinates to keep the variance product
    # and tolerance in range. Overflow in the difference exceeds the allowance.
    stddevs = np.sqrt(np.ldexp(variances, 2 * exponents))
    with np.errstate(over="ignore", under="ignore"):
        scaled_difference = np.abs(_rescale_covariance(covariance - covariance.T, exponents))
    beyond_roundoff = scaled_difference > _SYMMETRY_ROUNDOFF_TOL * np.outer(stddevs, stddevs)
    return bool(np.any(beyond_relative_tolerance & beyond_roundoff))


def _native_logdet(cholesky: np.ndarray, exponents: np.ndarray) -> float:
    return float(2.0 * (np.log(cholesky.diagonal()).sum() - exponents.sum() * math.log(2.0)))


def _conditioned_cholesky(covariance: np.ndarray) -> np.ndarray | None:
    """Use float arithmetic when the equilibrated covariance is well conditioned."""
    try:
        factor = np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError:
        return None
    reciprocal_condition, info = dpocon(factor, np.linalg.norm(covariance, 1), uplo="L")
    if info == 0 and reciprocal_condition >= _RECIPROCAL_CONDITION_FLOOR:
        return factor
    return None


def _exact_covariance(covariance: np.ndarray) -> list[list[Fraction]]:
    return [[Fraction(float(value)) for value in row] for row in covariance]


def _exact_ldl(covariance: list[list[Fraction]]) -> tuple[list[list[Fraction]], list[Fraction]]:
    dimensions = len(covariance)
    lower = [[Fraction(0) for _ in range(dimensions)] for _ in range(dimensions)]
    pivots: list[Fraction] = []
    for row in range(dimensions):
        for column in range(row + 1):
            correction = sum(lower[row][i] * lower[column][i] * pivots[i] for i in range(column))
            residual = covariance[row][column] - correction
            if row == column:
                if residual <= 0:
                    raise np.linalg.LinAlgError("Matrix is not positive definite")
                pivots.append(residual)
                lower[row][column] = Fraction(1)
            else:
                lower[row][column] = residual / pivots[column]
    return lower, pivots


def _exact_logdet(pivots: list[Fraction]) -> float:
    return math.fsum(math.log(pivot.numerator) - math.log(pivot.denominator) for pivot in pivots)


def _exact_average_terms(
    covariance_a: np.ndarray, covariance_b: np.ndarray, mean_a: np.ndarray, mean_b: np.ndarray
) -> tuple[float, float]:
    # Keep both the covariance average and triangular solve exact. Converting
    # the factor back to floats can corrupt small residuals by cancellation.
    average = [
        [(a + b) / 2 for a, b in zip(row_a, row_b, strict=True)]
        for row_a, row_b in zip(
            _exact_covariance(covariance_a), _exact_covariance(covariance_b), strict=True
        )
    ]
    lower, pivots = _exact_ldl(average)
    residuals: list[Fraction] = []
    for i, (a, b) in enumerate(zip(mean_a, mean_b, strict=True)):
        delta = Fraction(float(a)) - Fraction(float(b))
        residuals.append(
            delta - sum(lower[i][j] * residual for j, residual in enumerate(residuals))
        )
    quadratic = sum(residual**2 / pivot for residual, pivot in zip(residuals, pivots, strict=True))
    try:
        mean_term = float(quadratic / 8)
    except OverflowError:
        mean_term = math.inf
    return mean_term, _exact_logdet(pivots)


def _summary_arrays(
    summary: Mapping[str, Any], label: str
) -> tuple[int, tuple[str, ...], np.ndarray, np.ndarray, list[float]]:
    try:
        k_value = summary["k"]
        feature_names_value = summary["feature_names"]
        means_value = summary["state_means_native"]
        covariances_value = summary["state_covariances_native"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"{label} summary is missing required model parameters") from exc

    if isinstance(k_value, bool) or not isinstance(k_value, (int, np.integer)) or k_value <= 0:
        raise ValueError(f"{label} summary k must be a positive integer")
    k = int(k_value)
    if isinstance(feature_names_value, (str, bytes)) or not isinstance(
        feature_names_value, Sequence
    ):
        raise ValueError(f"{label} feature_names must be an ordered sequence")
    feature_names = tuple(feature_names_value)
    if not feature_names or any(not isinstance(name, str) or not name for name in feature_names):
        raise ValueError(f"{label} feature_names must contain non-empty strings")

    try:
        means = np.asarray(means_value, dtype=np.float64)
        covariances = np.asarray(covariances_value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} native parameters must be numeric arrays") from exc

    dimensions = len(feature_names)
    if means.shape != (k, dimensions):
        raise ValueError(f"{label} state_means_native must have shape {(k, dimensions)}")
    if covariances.shape != (k, dimensions, dimensions):
        raise ValueError(
            f"{label} state_covariances_native must have shape {(k, dimensions, dimensions)}"
        )
    if not np.isfinite(means).all() or not np.isfinite(covariances).all():
        raise ValueError(f"{label} native means and covariances must be finite")

    symmetric_covariances = np.empty_like(covariances)
    logdets: list[float] = []
    for state_id, covariance in enumerate(covariances):
        variances = covariance.diagonal()
        error = f"{label} covariance for state {state_id} is not positive definite"
        if (variances <= 0.0).any():
            raise ValueError(error)
        exponents = _scale_exponents(variances)
        if _is_materially_asymmetric(covariance, variances, exponents):
            raise ValueError(f"{label} covariance for state {state_id} is materially asymmetric")
        symmetric_covariance = _covariance_average(covariance, covariance.T)
        with np.errstate(over="ignore"):
            scaled_covariance = _rescale_covariance(symmetric_covariance, exponents)
        if not np.isfinite(scaled_covariance).all():
            raise ValueError(error)
        cholesky = _conditioned_cholesky(scaled_covariance)
        if cholesky is None:
            try:
                _, pivots = _exact_ldl(_exact_covariance(symmetric_covariance))
            except np.linalg.LinAlgError as exc:
                raise ValueError(error) from exc
            logdets.append(_exact_logdet(pivots))
        else:
            logdets.append(_native_logdet(cholesky, exponents))
        symmetric_covariances[state_id] = symmetric_covariance
    return k, feature_names, means, symmetric_covariances, logdets


def _bhattacharyya_distance(
    mean_a: np.ndarray,
    covariance_a: np.ndarray,
    logdet_a: float,
    mean_b: np.ndarray,
    covariance_b: np.ndarray,
    logdet_b: float,
) -> float:
    exponents = _scale_exponents(np.maximum(covariance_a.diagonal(), covariance_b.diagonal()))
    # Average in common scaled coordinates, where tiny positive variances retain precision.
    average = (
        _rescale_covariance(covariance_a, exponents) + _rescale_covariance(covariance_b, exponents)
    ) / 2
    cholesky_average = _conditioned_cholesky(average)
    if cholesky_average is None:
        mean_term, average_logdet = _exact_average_terms(covariance_a, covariance_b, mean_a, mean_b)
        return max(0.0, mean_term + 0.5 * (average_logdet - 0.5 * (logdet_a + logdet_b)))

    with np.errstate(over="ignore"):
        difference = mean_a - mean_b
        delta = np.ldexp(difference, exponents)
        overflow = np.isinf(difference)
        delta[overflow] = np.ldexp(mean_a[overflow], exponents[overflow]) - np.ldexp(
            mean_b[overflow], exponents[overflow]
        )
    if not np.isfinite(delta).all():
        return math.inf
    whitened_delta = solve_triangular(cholesky_average, delta, lower=True, check_finite=False)
    if not np.isfinite(whitened_delta).all():
        return math.inf
    with np.errstate(over="ignore"):
        mean_term = float((whitened_delta / 8.0) @ whitened_delta)
    logdet_term = 0.5 * (_native_logdet(cholesky_average, exponents) - 0.5 * (logdet_a + logdet_b))
    distance = mean_term + logdet_term
    if math.isnan(distance):
        raise ValueError("Gaussian distance could not be computed from the supplied covariances")
    # Roundoff can produce a tiny negative value for identical distributions.
    return max(0.0, distance)


def _maximum_gain(
    gains: np.ndarray,
    current_ids: Sequence[int],
    reference_ids: Sequence[int],
    *,
    forced_gain: float = 0.0,
) -> float:
    """Return optimal eligible-edge gain with an unmatched dummy per current row."""
    if not current_ids:
        return forced_gain
    n_current = len(current_ids)
    n_reference = len(reference_ids)
    selected_gains = gains[np.ix_(current_ids, reference_ids)]
    assignment_gains = np.full((n_current, n_reference + n_current), -np.inf, dtype=np.float64)
    if n_reference:
        assignment_gains[:, :n_reference] = np.where(selected_gains > 0.0, selected_gains, -np.inf)
    assignment_gains[:, n_reference:] = 0.0
    rows, columns = linear_sum_assignment(assignment_gains, maximize=True)
    return math.fsum([forced_gain, *assignment_gains[rows, columns]])


def _maximum_exact_gain(
    gains: list[list[int]],
    current_ids: Sequence[int],
    reference_ids: Sequence[int],
    *,
    forced_gain: int = 0,
) -> int:
    """Use integer arithmetic in the shortest augmenting path assignment algorithm."""
    n_current, n_reference = len(current_ids), len(reference_ids)
    # There are always at least as many columns as rows. Completing a partial
    # assignment with zero-gain edges preserves its score.
    row_potential = [0] * (n_current + 1)
    column_potential = [0] * (n_reference + 1)
    assigned_row = [0] * (n_reference + 1)
    predecessor = [0] * (n_reference + 1)

    for row in range(1, n_current + 1):
        assigned_row[0] = row
        visited = [False] * (n_reference + 1)
        slack: list[int | None] = [None] * (n_reference + 1)
        column = 0
        while True:
            visited[column] = True
            active_row = assigned_row[column]
            active_gains = gains[current_ids[active_row - 1]]
            step = None
            next_column = 0
            for candidate, reference_id in enumerate(reference_ids, start=1):
                if visited[candidate]:
                    continue
                reduced_cost = (
                    -active_gains[reference_id]
                    - row_potential[active_row]
                    - column_potential[candidate]
                )
                candidate_slack = slack[candidate]
                if candidate_slack is None or reduced_cost < candidate_slack:
                    candidate_slack = reduced_cost
                    slack[candidate] = candidate_slack
                    predecessor[candidate] = column
                if step is None or candidate_slack < step:
                    step = candidate_slack
                    next_column = candidate

            assert step is not None
            for candidate, seen in enumerate(visited):
                if seen:
                    row_potential[assigned_row[candidate]] += step
                    column_potential[candidate] -= step
                elif slack[candidate] is not None:
                    slack[candidate] -= step
            column = next_column
            if not assigned_row[column]:
                break

        while column:
            previous = predecessor[column]
            assigned_row[column] = assigned_row[previous]
            column = previous

    return forced_gain + sum(
        gains[current_ids[row - 1]][reference_id]
        for row, reference_id in zip(assigned_row[1:], reference_ids, strict=True)
        if row
    )


def _plausible_assignments(
    distances: np.ndarray, threshold: float, margin: float
) -> tuple[list[list[bool]], list[bool]]:
    all_current = list(range(distances.shape[0]))
    all_reference = list(range(distances.shape[1]))
    if threshold == _DISTANCE_THRESHOLD and margin == _PLAUSIBILITY_LOSS:
        gains = np.maximum(threshold - distances, 0.0)
        maximum_gain = _maximum_gain
        optimum = maximum_gain(gains, all_current, all_reference)
        # Preserve the diagnostic's one-ULP allowance at the inclusive boundary.
        minimum_gain = optimum - margin - math.ulp(max(optimum, threshold))
    else:
        # Binary64 ratios have power-of-two denominators. Use a common unit
        # before subtracting distances so large thresholds cannot erase them.
        rows = distances.tolist()
        values = {d for row in rows for d in row if d < threshold}
        values.update((threshold, margin))
        ratios = {value: value.as_integer_ratio() for value in values}
        denominator = max(denominator for _, denominator in ratios.values())
        units = {value: num * (denominator // den) for value, (num, den) in ratios.items()}
        gains = [[units[threshold] - units[d] if d < threshold else 0 for d in row] for row in rows]
        maximum_gain = _maximum_exact_gain
        minimum_gain = maximum_gain(gains, all_current, all_reference) - units[margin]

    plausible_edges = [[False] * len(all_reference) for _ in all_current]
    unmatched_plausible = [False] * len(all_current)
    for current_id in all_current:
        remaining_current = [item for item in all_current if item != current_id]
        forced_unmatched_gain = maximum_gain(gains, remaining_current, all_reference)
        unmatched_plausible[current_id] = forced_unmatched_gain >= minimum_gain
        for reference_id, forced_gain in enumerate(gains[current_id]):
            if forced_gain <= 0:
                continue
            remaining_reference = [item for item in all_reference if item != reference_id]
            constrained_gain = maximum_gain(
                gains, remaining_current, remaining_reference, forced_gain=forced_gain
            )
            plausible_edges[current_id][reference_id] = bool(constrained_gain >= minimum_gain)
    return plausible_edges, unmatched_plausible


def _json_safe(value: Any, label: str) -> Any:
    """Convert common metadata values to JSON types or reject unsupported values."""
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{label} metadata must be finite")
        return value
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ValueError(f"{label} metadata keys must be strings")
        return {key: _json_safe(item, label) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item, label) for item in value]
    raise ValueError(f"{label} metadata must contain JSON-compatible values")


def compare_summaries(
    current: Mapping[str, Any],
    reference: Mapping[str, Any],
    *,
    distance_threshold: float = _DISTANCE_THRESHOLD,
    ambiguity_margin: float = _PLAUSIBILITY_LOSS,
) -> dict[str, Any]:
    """Compare two medallion summaries and infer plausible one-to-one state matches.

    State IDs are zero-based array indices local to the two estimates. Each
    current state lists a candidate for every reference state in index order.
    A distance beyond the floating-point range is serialized as null.
    Eligibility uses a strict distance cutoff. The ambiguity margin is the
    inclusive loss in global assignment gain allowed for a plausible outcome.
    """
    if any(
        isinstance(value, bool) or not isinstance(value, (int, float))
        for value in (distance_threshold, ambiguity_margin)
    ):
        raise ValueError("distance_threshold and ambiguity_margin must be finite numbers")
    try:
        distance_threshold = float(distance_threshold)
        ambiguity_margin = float(ambiguity_margin)
    except OverflowError as exc:
        raise ValueError("distance_threshold and ambiguity_margin must be finite numbers") from exc
    if not 0.0 < distance_threshold < math.inf:
        raise ValueError("distance_threshold must be finite and positive")
    if not 0.0 <= ambiguity_margin < math.inf:
        raise ValueError("ambiguity_margin must be finite and nonnegative")
    if not isinstance(current, Mapping) or not isinstance(reference, Mapping):
        raise ValueError("current and reference must be model summary mappings")
    (
        current_k,
        current_features,
        current_means,
        current_covariances,
        current_logdets,
    ) = _summary_arrays(current, "current")
    (
        reference_k,
        reference_features,
        reference_means,
        reference_covariances,
        reference_logdets,
    ) = _summary_arrays(reference, "reference")
    if current_k != reference_k:
        raise ValueError("current and reference summaries have different k values")
    if current_features != reference_features:
        raise ValueError("current and reference summaries have different ordered feature_names")
    if (
        "feature_tuple_sha256" in current
        and "feature_tuple_sha256" in reference
        and current["feature_tuple_sha256"] != reference["feature_tuple_sha256"]
    ):
        raise ValueError("current and reference summaries have different feature_tuple_sha256")

    distances = np.full((current_k, reference_k), np.inf, dtype=np.float64)
    for current_id in range(current_k):
        for reference_id in range(reference_k):
            distance = _bhattacharyya_distance(
                current_means[current_id],
                current_covariances[current_id],
                current_logdets[current_id],
                reference_means[reference_id],
                reference_covariances[reference_id],
                reference_logdets[reference_id],
            )
            distances[current_id, reference_id] = distance

    all_current = list(range(current_k))
    all_reference = list(range(reference_k))
    plausible_edges, unmatched_plausible = _plausible_assignments(
        distances, distance_threshold, ambiguity_margin
    )

    states: list[dict[str, Any]] = []
    definitive_reference_ids: set[int] = set()
    for current_id in all_current:
        plausible_reference_ids = [
            reference_id
            for reference_id in all_reference
            if plausible_edges[current_id][reference_id]
        ]
        if len(plausible_reference_ids) == 1 and not unmatched_plausible[current_id]:
            status = "matched"
            matched_reference_id: int | None = plausible_reference_ids[0]
            definitive_reference_ids.add(matched_reference_id)
        elif not plausible_reference_ids and unmatched_plausible[current_id]:
            status = "unmatched"
            matched_reference_id = None
        else:
            status = "ambiguous"
            matched_reference_id = None

        candidates = []
        for reference_id, distance in enumerate(distances[current_id].tolist()):
            candidates.append(
                {
                    "reference_local_state_id": reference_id,
                    "distance": distance if math.isfinite(distance) else None,
                    "eligible": distance < distance_threshold,
                    "plausible": plausible_edges[current_id][reference_id],
                }
            )
        state: dict[str, Any] = {
            "current_local_state_id": current_id,
            "status": status,
            "candidates": candidates,
            "unmatched_plausible": unmatched_plausible[current_id],
        }
        if matched_reference_id is not None:
            state["reference_local_state_id"] = matched_reference_id
        states.append(state)

    result: dict[str, Any] = {
        "schema_version": "regime-state-matching.v1",
        "current_estimate_id": _json_safe(current.get("estimate_id"), "current"),
        "current_as_of_date": _json_safe(current.get("as_of_date"), "current"),
        "reference_estimate_id": _json_safe(reference.get("estimate_id"), "reference"),
        "reference_as_of_date": _json_safe(reference.get("as_of_date"), "reference"),
        "k": current_k,
        "feature_names": list(current_features),
        "method": "native_gaussian_bhattacharyya_global_assignment",
        "thresholds": {
            "eligible_distance_exclusive": distance_threshold,
            "plausibility_loss_inclusive": ambiguity_margin,
        },
        "current_states": states,
        "unassigned_reference_local_state_ids": [
            reference_id
            for reference_id in all_reference
            if reference_id not in definitive_reference_ids
        ],
        "unassigned_reference_note": (
            "Reference states without a definitive match are listed; ambiguous candidates "
            "can be among them."
        ),
    }
    if "gold_estimate_manifest_sha256" in reference:
        result["reference_gold_estimate_manifest_sha256"] = _json_safe(
            reference["gold_estimate_manifest_sha256"], "reference"
        )
    return result
