from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_info

import regime_engine.model as model_module


class StubHMM:
    def __init__(self, **kwargs):
        self.monitor_ = SimpleNamespace(converged=True, iter=2, history=[10.0, 10.0])
        self.covars_ = np.repeat(np.eye(1)[None, :, :], kwargs["n_components"], axis=0)
        self.startprob_ = np.full(kwargs["n_components"], 1 / kwargs["n_components"])
        self.transmat_ = np.full(
            (kwargs["n_components"], kwargs["n_components"]), 1 / kwargs["n_components"]
        )
        self.threads_during_fit = None

    def fit(self, values):
        self.threads_during_fit = threadpool_info()
        return self

    def score(self, values):
        return 10.0


@pytest.mark.parametrize(
    ("history", "final_score", "valid"),
    [
        ([10.0, 9.99995], 10.0, True),
        ([10.0, 9.9998], 10.0, False),
        ([10.0, 10.0], 9.0, False),
    ],
)
def test_fit_seed_rejects_material_monitor_likelihood_regression(
    monkeypatch, history, final_score, valid
) -> None:
    class HistoryHMM(StubHMM):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.monitor_.history = history

        def score(self, values):
            return final_score

    monkeypatch.setattr(model_module, "GaussianHMM", HistoryHMM)
    monkeypatch.setattr(
        model_module,
        "forward_filter",
        lambda values, model: (np.full((len(values), 4), 0.25), np.zeros(len(values))),
    )

    fitted, result = model_module._fit_seed(11, np.ones((4, 1)), 4)

    assert result["valid"] is valid
    assert (fitted is not None) is valid
    if not valid:
        assert "likelihood regression" in result["error"]


def test_fit_seed_limits_native_threadpools_inside_worker(monkeypatch) -> None:
    instances = []

    class CapturingHMM(StubHMM):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            instances.append(self)

    monkeypatch.setattr(model_module, "GaussianHMM", CapturingHMM)
    monkeypatch.setattr(
        model_module,
        "forward_filter",
        lambda values, model: (np.full((len(values), 4), 0.25), np.zeros(len(values))),
    )
    with ThreadPoolExecutor(max_workers=1) as executor:
        fitted, result = executor.submit(model_module._fit_seed, 11, np.ones((4, 1)), 4).result()

    assert fitted is not None
    assert result["valid"]
    openmp_pools = [
        pool for pool in instances[0].threads_during_fit if pool["user_api"] == "openmp"
    ]
    assert openmp_pools
    assert all(pool["num_threads"] == 1 for pool in openmp_pools)


def test_fit_model_requires_six_valid_seed_starts(monkeypatch) -> None:
    attempted: set[int] = set()

    def fit_seed(seed, values, k):
        attempted.add(seed)
        valid = seed in model_module.SEEDS[:5]
        result = {"seed": seed, "valid": valid}
        if valid:
            result["train_log_likelihood"] = float(seed)
        return (object() if valid else None), result

    monkeypatch.setattr(model_module, "_fit_seed", fit_seed)
    index = pd.date_range("2020-01-01", periods=504, freq="D", tz="UTC")
    features = pd.DataFrame(
        np.random.default_rng(7).normal(size=(504, 2)), index=index, columns=["a", "b"]
    )

    with pytest.raises(RuntimeError, match="at least 6 are required"):
        model_module.fit_model(4, features, pd.Series(index, index=index), cpus=2)
    assert attempted == set(model_module.SEEDS + model_module.FALLBACK_SEEDS)
