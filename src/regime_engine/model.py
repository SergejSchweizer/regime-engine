from __future__ import annotations

import math
import time
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.linalg import solve_triangular
from scipy.special import logsumexp
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

SEEDS = (11, 23, 37, 53, 71, 89, 107, 131)
FALLBACK_SEEDS = (149, 167, 179, 191, 211, 223)
MIN_VALID_STARTS = 6
MIN_STATE_OCCUPANCY = 0.03
N_ITER = 1000
TOLERANCE = 1e-4
MIN_COVARIANCE = 1e-6


def model_configuration() -> dict[str, Any]:
    return {
        "library": "hmmlearn",
        "library_version": "0.3.3",
        "covariance_type": "full",
        "implementation": "log",
        "seeds": list(SEEDS),
        "fallback_seeds": list(FALLBACK_SEEDS),
        "fallback_policy": (
            "run all fallback seeds only when primary valid starts are below minimum"
        ),
        "n_iter": N_ITER,
        "tol": TOLERANCE,
        "min_covar": MIN_COVARIANCE,
        "minimum_valid_starts": MIN_VALID_STARTS,
        "minimum_state_occupancy": MIN_STATE_OCCUPANCY,
        "startprob_prior": 1.0,
        "transmat_prior": 1.0,
        "means_prior": 0.0,
        "means_weight": 0.0,
        "covars_prior": 0.01,
        "covars_weight": 1.0,
        "parameter_prior": "hmmlearn defaults above",
        "scaler": "StandardScaler(with_mean=True, with_std=True), fit on full eligible window",
    }


@dataclass
class ModelResult:
    model: GaussianHMM
    scaler: StandardScaler
    values: pd.DataFrame
    available_at: pd.Series
    filtered_probabilities: np.ndarray
    predictive_log_likelihood: np.ndarray
    seed_results: list[dict[str, Any]]
    winner_seed: int
    train_log_likelihood: float
    native_means: np.ndarray
    native_covariances: np.ndarray
    expected_state_share_pct: list[float]
    selected_state_share_pct: list[float]
    forecasts: pd.DataFrame
    runtime_seconds: float


def _gaussian_log_emission(values: np.ndarray, model: GaussianHMM) -> np.ndarray:
    observations, dimensions = values.shape
    states = model.n_components
    output = np.empty((observations, states), dtype=np.float64)
    constant = dimensions * math.log(2.0 * math.pi)
    covariances = np.asarray(model.covars_, dtype=np.float64)
    for state in range(states):
        covariance = (covariances[state] + covariances[state].T) / 2.0
        cholesky = np.linalg.cholesky(covariance)
        residual = (values - model.means_[state]).T
        transformed = solve_triangular(cholesky, residual, lower=True, check_finite=False)
        mahalanobis = np.einsum("ij,ij->j", transformed, transformed, optimize=True)
        log_determinant = 2.0 * np.log(np.diag(cholesky)).sum()
        output[:, state] = -0.5 * (constant + log_determinant + mahalanobis)
    return output


def forward_filter(values: np.ndarray, model: GaussianHMM) -> tuple[np.ndarray, np.ndarray]:
    emissions = _gaussian_log_emission(values, model)
    transition = np.asarray(model.transmat_, dtype=np.float64)
    start = np.asarray(model.startprob_, dtype=np.float64)
    log_transition = np.full_like(transition, -np.inf)
    log_start = np.full_like(start, -np.inf)
    np.log(transition, out=log_transition, where=transition > 0)
    np.log(start, out=log_start, where=start > 0)
    filtered = np.empty_like(emissions)
    predictive = np.empty(len(values), dtype=np.float64)

    log_joint = log_start + emissions[0]
    predictive[0] = logsumexp(log_joint)
    log_alpha = log_joint - predictive[0]
    filtered[0] = np.exp(log_alpha)

    for index in range(1, len(values)):
        log_prior = logsumexp(log_alpha[:, None] + log_transition, axis=0)
        log_joint = log_prior + emissions[index]
        predictive[index] = logsumexp(log_joint)
        log_alpha = log_joint - predictive[index]
        filtered[index] = np.exp(log_alpha)
    return filtered, predictive


def forecast_distributions(
    model: GaussianHMM,
    filtered_probabilities: np.ndarray,
    last_timestamp: pd.Timestamp,
    observed_timestamps: pd.DatetimeIndex,
    horizons: tuple[int, ...] = (1, 2, 3, 7, 14, 30),
) -> pd.DataFrame:
    """Forecast Gaussian-mixture moments from the final filtered state distribution."""
    probabilities = np.asarray(filtered_probabilities[-1], dtype=np.float64)
    transition = np.asarray(model.transmat_, dtype=np.float64)
    means = np.asarray(model.means_, dtype=np.float64)
    covariances = np.asarray(model.covars_, dtype=np.float64)
    differences = pd.Series(observed_timestamps).diff().dropna()
    positive_differences = differences.loc[differences > pd.Timedelta(0)]
    if positive_differences.empty:
        raise ValueError("At least two distinct observation timestamps are required for forecasts")
    median_step = positive_differences.median()
    origin_probabilities = np.asarray(filtered_probabilities[-1], dtype=np.float64)
    rows: list[dict[str, Any]] = []
    for horizon in horizons:
        probabilities = origin_probabilities @ np.linalg.matrix_power(transition, horizon)
        probabilities = np.maximum(probabilities, 0.0)
        probabilities /= probabilities.sum()
        mean = probabilities @ means
        centered = means - mean
        covariance = np.einsum(
            "s,sij->ij", probabilities, covariances + centered[:, :, None] * centered[:, None, :]
        )
        rows.append(
            {
                "origin_timestamp_utc": last_timestamp,
                "forecast_timestamp_estimated_utc": last_timestamp + median_step * horizon,
                "horizon_observations": horizon,
                "state_probabilities": probabilities.tolist(),
                "mean_scaled": mean.tolist(),
                "covariance_scaled": covariance.tolist(),
            }
        )
    return pd.DataFrame.from_records(rows)


def _fit_seed(
    seed: int,
    values: np.ndarray,
    k: int,
) -> tuple[GaussianHMM | None, dict[str, Any]]:
    result: dict[str, Any] = {"seed": seed, "valid": False, "error": None}
    # threadpoolctl changes native library limits process-wide, but enter the
    # context in each worker so OpenMP and other pools are constrained at fit time.
    with threadpool_limits(limits=1):
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model = GaussianHMM(
                    n_components=k,
                    covariance_type="full",
                    min_covar=MIN_COVARIANCE,
                    startprob_prior=1.0,
                    transmat_prior=1.0,
                    means_prior=0.0,
                    means_weight=0.0,
                    covars_prior=0.01,
                    covars_weight=1.0,
                    n_iter=N_ITER,
                    tol=TOLERANCE,
                    params="stmc",
                    init_params="stmc",
                    implementation="log",
                    random_state=seed,
                )
                model.fit(values)
                likelihood = float(model.score(values))
                covariance = np.asarray(model.covars_, dtype=np.float64)
                if not model.monitor_.converged or int(model.monitor_.iter) >= N_ITER:
                    raise ValueError("EM did not converge before n_iter")
                history = np.asarray(model.monitor_.history, dtype=np.float64)
                if not np.isfinite(history).all():
                    raise ValueError("EM monitor history contains non-finite likelihoods")
                likelihood_history = np.append(history, likelihood)
                if np.any(np.diff(likelihood_history) < -TOLERANCE):
                    raise ValueError(
                        f"EM monitor history has a likelihood regression greater than {TOLERANCE:g}"
                    )
                if not np.isfinite(likelihood) or not np.isfinite(covariance).all():
                    raise ValueError("Fit produced non-finite likelihood or covariance")
                for state_covariance in covariance:
                    np.linalg.cholesky((state_covariance + state_covariance.T) / 2.0)
                if not np.allclose(model.startprob_.sum(), 1.0, atol=1e-8):
                    raise ValueError("Start probabilities do not sum to one")
                if not np.allclose(model.transmat_.sum(axis=1), 1.0, atol=1e-8):
                    raise ValueError("Transition rows do not sum to one")
                warning_counts = Counter(str(item.message) for item in caught)
                warning_messages = [
                    message if count == 1 else f"{message} (repeated {count} times)"
                    for message, count in warning_counts.items()
                ]
            filtered, _ = forward_filter(values, model)
            occupancy = filtered.mean(axis=0)
            if float(occupancy.min()) < MIN_STATE_OCCUPANCY:
                raise ValueError(f"A state has filtered occupancy below {MIN_STATE_OCCUPANCY:.0%}")
            result.update(
                valid=True,
                train_log_likelihood=likelihood,
                iterations=int(model.monitor_.iter),
                converged=bool(model.monitor_.converged),
                expected_occupancy=occupancy.tolist(),
                warnings=warning_messages,
            )
            return model, result
        except Exception as exc:  # per-seed failures are retained in the run manifest
            result["error"] = f"{type(exc).__name__}: {exc}"
            return None, result


def fit_model(
    k: int,
    feature_values: pd.DataFrame,
    available_at: pd.Series,
    cpus: int = 1,
) -> ModelResult:
    started = time.perf_counter()
    if k not in (4, 5):
        raise ValueError("Only K=4 and K=5 are supported")
    if feature_values.columns.has_duplicates:
        raise ValueError("Feature columns must be unique")
    raw = feature_values.to_numpy(dtype=np.float64, copy=True)
    if raw.ndim != 2 or raw.shape[1] != feature_values.shape[1]:
        raise ValueError("Feature matrix must be two-dimensional")
    if not np.isfinite(raw).all():
        raise ValueError("Feature matrix contains missing or non-finite values")
    scaler = StandardScaler(with_mean=True, with_std=True)
    scaled = scaler.fit_transform(raw)
    variances = np.var(raw, axis=0, ddof=0)
    if np.any(variances <= 1e-12):
        names = [feature_values.columns[i] for i in np.flatnonzero(variances <= 1e-12)]
        raise ValueError(f"Constant or near-constant features in expanding window: {names}")
    if len(scaled) < 504:
        raise ValueError(f"At least 504 complete observations are required; found {len(scaled)}")

    fitted: dict[int, GaussianHMM] = {}

    def run_seed_batch(seeds: tuple[int, ...]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        with threadpool_limits(limits=1):
            with ThreadPoolExecutor(max_workers=min(max(1, cpus), len(seeds))) as executor:
                futures = {executor.submit(_fit_seed, seed, scaled, k): seed for seed in seeds}
                for future in as_completed(futures):
                    model, result = future.result()
                    results.append(result)
                    if model is not None:
                        fitted[futures[future]] = model
        return results

    seed_results = run_seed_batch(SEEDS)
    primary_valid_count = sum(bool(result["valid"]) for result in seed_results)
    if primary_valid_count < MIN_VALID_STARTS:
        seed_results.extend(run_seed_batch(FALLBACK_SEEDS))
    seed_results.sort(key=lambda item: item["seed"])
    valid = [
        (result["train_log_likelihood"], result["seed"])
        for result in seed_results
        if result["valid"]
    ]
    if len(valid) < MIN_VALID_STARTS:
        raise RuntimeError(
            f"Only {len(valid)} of {len(SEEDS) + len(FALLBACK_SEEDS)} available starts were valid; "
            f"at least {MIN_VALID_STARTS} are required"
        )
    winner_seed = max(valid, key=lambda item: (item[0], -item[1]))[1]
    winner = fitted[winner_seed]
    likelihood = float(winner.score(scaled))
    filtered, predictive = forward_filter(scaled, winner)
    if not np.isclose(predictive.sum(), likelihood, rtol=1e-7, atol=1e-6):
        raise RuntimeError("Forward-filter likelihood disagrees with HMM training likelihood")

    scale = scaler.scale_
    native_means = winner.means_ * scale[None, :] + scaler.mean_[None, :]
    native_covariances = winner.covars_ * scale[None, :, None] * scale[None, None, :]
    selected = filtered.argmax(axis=1)
    expected_share = (filtered.mean(axis=0) * 100.0).tolist()
    selected_share = (
        np.bincount(selected, minlength=k).astype(np.float64) / len(selected) * 100.0
    ).tolist()
    forecasts = forecast_distributions(
        winner, filtered, feature_values.index[-1], feature_values.index
    )
    for column in ("mean_scaled",):
        forecasts[column.replace("scaled", "native")] = forecasts[column].map(
            lambda value: (np.asarray(value) * scale + scaler.mean_).tolist()
        )
    forecasts["covariance_native"] = forecasts["covariance_scaled"].map(
        lambda value: (np.asarray(value) * scale[:, None] * scale[None, :]).tolist()
    )
    return ModelResult(
        model=winner,
        scaler=scaler,
        values=feature_values,
        available_at=available_at,
        filtered_probabilities=filtered,
        predictive_log_likelihood=predictive,
        seed_results=seed_results,
        winner_seed=winner_seed,
        train_log_likelihood=likelihood,
        native_means=native_means,
        native_covariances=native_covariances,
        expected_state_share_pct=expected_share,
        selected_state_share_pct=selected_share,
        forecasts=forecasts,
        runtime_seconds=time.perf_counter() - started,
    )
