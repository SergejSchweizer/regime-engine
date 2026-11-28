from __future__ import annotations

from datetime import UTC, date, datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

import regime_engine.model as model_module
from regime_engine.config import DatabaseSettings
from regime_engine.dates import exclusive_cutoff, latest_closed_weekday, validate_closed_tuesday
from regime_engine.logging_config import archive_logs
from regime_engine.medallion import (
    clear_uncommitted_estimate,
    load_existing_estimate,
    write_medallion,
)
from regime_engine.model import ModelResult, fit_model, forecast_distributions, forward_filter
from regime_engine.parallelism import available_cpu_count, parse_cpu_count
from regime_engine.pipeline import _feature_source_snapshots, _source_sha256
from regime_engine.policy import load_feature_policy
from regime_engine.publisher import publish_models
from regime_engine.source import SourceSnapshot, pivot_complete_features, snapshot_as_of


def test_fixed_feature_policy_is_pinned_and_per_k() -> None:
    from regime_engine.config import REPO_ROOT

    policy = load_feature_policy(REPO_ROOT / "data" / "engine_eval_feature_policy_v1.json")
    assert tuple(policy.feature_sets) == (4, 5)
    assert policy.feature_sets[4].features != policy.feature_sets[5].features
    assert len(policy.feature_sets[4].features) == 5
    assert len(policy.feature_sets[5].features) == 5


def test_weekday_cutoff_selects_most_recent_fully_closed_date() -> None:
    now = datetime(2026, 11, 26, 8, tzinfo=UTC)
    assert latest_closed_weekday("tue", now) == date(2026, 11, 24)
    assert exclusive_cutoff(date(2026, 11, 24)) == datetime(2026, 11, 25, tzinfo=UTC)


def test_point_in_time_cutoff_must_be_a_closed_tuesday() -> None:
    now = datetime(2026, 11, 26, 8, tzinfo=UTC)
    validate_closed_tuesday(date(2026, 11, 24), now)
    with pytest.raises(ValueError, match="must be a Tuesday"):
        validate_closed_tuesday(date(2026, 11, 25), now)
    with pytest.raises(ValueError, match="not closed"):
        validate_closed_tuesday(date(2026, 12, 1), now)


def test_cpu_auto_uses_available_process_limit() -> None:
    assert available_cpu_count() >= 1
    assert parse_cpu_count("auto") == available_cpu_count()
    assert parse_cpu_count("max") == available_cpu_count()
    assert parse_cpu_count("3") == 3
    with pytest.raises(ValueError, match="positive integer"):
        parse_cpu_count("0")


def test_cpu_auto_respects_fractional_cgroup_quota(tmp_path) -> None:
    cpu_max = tmp_path / "cpu.max"
    cpu_max.write_text("250000 100000", encoding="ascii")
    assert available_cpu_count(cpu_max_path=cpu_max) == min(
        getattr(__import__("os"), "process_cpu_count", lambda: None)() or 1, 3
    )


def test_cpu_auto_finds_nested_v2_ancestor_limit_and_mount_root(tmp_path, monkeypatch) -> None:
    import os

    cgroup_mount = tmp_path / "cgroup mount"
    nested = cgroup_mount / "team" / "job"
    nested.mkdir(parents=True)
    (nested / "cpu.max").write_text("800000 100000", encoding="ascii")
    ancestor = cgroup_mount / "team"
    (ancestor / "cpu.max").write_text("250000 100000", encoding="ascii")
    (cgroup_mount / "cpu.max").write_text("max 100000", encoding="ascii")
    proc_cgroup = tmp_path / "proc-cgroup"
    proc_cgroup.write_text("0::/tenant/team/job\n", encoding="ascii")
    mountinfo = tmp_path / "mountinfo"
    escaped_mount = str(cgroup_mount).replace(" ", r"\040")
    mountinfo.write_text(
        f"31 20 0:28 /tenant {escaped_mount} rw,nosuid - cgroup2 cgroup rw\n",
        encoding="ascii",
    )
    monkeypatch.setattr(os, "process_cpu_count", lambda: 16, raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(12)), raising=False)

    assert (
        available_cpu_count(
            cpu_max_path=tmp_path / "missing-v2" / "cpu.max",
            quota_path=tmp_path / "missing-v1" / "cpu.cfs_quota_us",
            period_path=tmp_path / "missing-v1" / "cpu.cfs_period_us",
            proc_cgroup_path=proc_cgroup,
            mountinfo_path=mountinfo,
        )
        == 3
    )


def test_cpu_auto_finds_nested_v1_cpu_ancestor_limit(tmp_path, monkeypatch) -> None:
    import os

    cgroup_mount = tmp_path / "cpu"
    nested = cgroup_mount / "job"
    nested.mkdir(parents=True)
    (nested / "cpu.cfs_quota_us").write_text("800000", encoding="ascii")
    (nested / "cpu.cfs_period_us").write_text("100000", encoding="ascii")
    (cgroup_mount / "cpu.cfs_quota_us").write_text("150000", encoding="ascii")
    (cgroup_mount / "cpu.cfs_period_us").write_text("100000", encoding="ascii")
    proc_cgroup = tmp_path / "proc-cgroup"
    proc_cgroup.write_text("5:cpu,cpuacct:/tenant/job\n", encoding="ascii")
    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_text(
        f"32 20 0:29 /tenant {cgroup_mount} rw - cgroup cgroup rw,cpu,cpuacct\n",
        encoding="ascii",
    )
    monkeypatch.setattr(os, "process_cpu_count", lambda: 16, raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(12)), raising=False)

    assert (
        available_cpu_count(
            cpu_max_path=tmp_path / "missing-v2" / "cpu.max",
            quota_path=tmp_path / "missing-v1" / "cpu.cfs_quota_us",
            period_path=tmp_path / "missing-v1" / "cpu.cfs_period_us",
            proc_cgroup_path=proc_cgroup,
            mountinfo_path=mountinfo,
        )
        == 2
    )


def test_uncommitted_estimate_cleanup_preserves_committed_gold(tmp_path) -> None:
    uncommitted = tmp_path / "gold" / "dataset_id=uncommitted" / "artifact.parquet"
    uncommitted.parent.mkdir(parents=True)
    uncommitted.write_bytes(b"partial")
    clear_uncommitted_estimate(tmp_path, "uncommitted")
    assert not uncommitted.exists()

    committed = tmp_path / "gold" / "dataset_id=committed" / "artifact.parquet"
    committed.parent.mkdir(parents=True)
    committed.write_bytes(b"complete")
    manifest = (
        tmp_path
        / "gold"
        / "_metadata"
        / "regime_engine"
        / "estimate_id=committed"
        / "manifest.parquet"
    )
    manifest.parent.mkdir(parents=True)
    manifest.write_bytes(b"manifest")
    clear_uncommitted_estimate(tmp_path, "committed")
    assert committed.exists()


def test_per_k_log_archiving_applies_retention_to_every_job(tmp_path) -> None:
    old_k4 = tmp_path / "regime-engine-k4.log.2026-11-04"
    old_k5 = tmp_path / "regime-engine-k5.log.2026-11-04"
    old_k4.write_text("k4", encoding="utf-8")
    old_k5.write_text("k5", encoding="utf-8")
    archive_logs(
        tmp_path,
        now=datetime(2026, 11, 26, tzinfo=UTC),
        log_stem="regime-engine-k4",
    )
    assert (tmp_path / "regime-engine-k4.log.2026-11-04.gz").is_file()
    assert not old_k5.exists()
    assert (tmp_path / "regime-engine-k5.log.2026-11-04.gz").is_file()


def test_pivot_drops_incomplete_rows_and_preserves_requested_order() -> None:
    long = pd.DataFrame(
        [
            ("2026-01-01", "2026-01-02", "b", 2.0),
            ("2026-01-01", "2026-01-02", "a", 1.0),
            ("2026-01-01", "2026-01-04", "unselected", 9.0),
            ("2026-01-02", "2026-01-03", "a", 3.0),
        ],
        columns=["timestamp_m1", "available_at_utc", "feature_name", "value"],
    )
    long["timestamp_m1"] = pd.to_datetime(long["timestamp_m1"], utc=True)
    long["available_at_utc"] = pd.to_datetime(long["available_at_utc"], utc=True)
    snapshot = SourceSnapshot(
        long=long,
        cutoff_exclusive=datetime(2026, 1, 5, tzinfo=UTC),
        fetched_rows=len(long),
        latest_available_at=datetime(2026, 1, 3, tzinfo=UTC),
    )
    values, available = pivot_complete_features(snapshot, ("b", "a"))
    assert list(values.columns) == ["b", "a"]
    assert values.shape == (1, 2)
    assert values.iloc[0].tolist() == [2.0, 1.0]
    assert available.iloc[0] == pd.Timestamp("2026-01-02", tz="UTC")


def test_point_in_time_snapshot_uses_latest_revision_known_at_cutoff() -> None:
    observation = pd.Timestamp("2026-01-01", tz="UTC")
    raw = pd.DataFrame(
        [
            (observation, pd.Timestamp("2026-01-02", tz="UTC"), "a", 1.0),
            (observation, pd.Timestamp("2026-01-05", tz="UTC"), "a", 2.0),
            (observation, pd.Timestamp("2026-01-03", tz="UTC"), "b", 3.0),
        ],
        columns=["timestamp_m1", "available_at_utc", "feature_name", "value"],
    )
    source = SourceSnapshot(
        long=raw,
        cutoff_exclusive=datetime(2026, 1, 7, tzinfo=UTC),
        fetched_rows=len(raw),
        latest_available_at=datetime(2026, 1, 5, tzinfo=UTC),
    )

    early = snapshot_as_of(source, datetime(2026, 1, 4, tzinfo=UTC))
    late = snapshot_as_of(source, datetime(2026, 1, 6, tzinfo=UTC))

    assert early.long.loc[early.long.feature_name == "a", "value"].item() == 1.0
    assert late.long.loc[late.long.feature_name == "a", "value"].item() == 2.0


def test_per_k_dataset_hash_ignores_other_k_features() -> None:
    from regime_engine.config import REPO_ROOT

    policy = load_feature_policy(REPO_ROOT / "data" / "engine_eval_feature_policy_v1.json")
    names = tuple(
        dict.fromkeys(name for fs in policy.feature_sets.values() for name in fs.features)
    )
    timestamp = pd.Timestamp("2026-01-06", tz="UTC")
    available = timestamp + pd.Timedelta(days=1)
    frame = pd.DataFrame(
        [(timestamp, available, name, float(index)) for index, name in enumerate(names)],
        columns=["timestamp_m1", "available_at_utc", "feature_name", "value"],
    )
    snapshot = SourceSnapshot(
        long=frame,
        cutoff_exclusive=datetime(2026, 1, 8, tzinfo=UTC),
        fetched_rows=len(frame),
        latest_available_at=available.to_pydatetime(),
    )
    before = _feature_source_snapshots(snapshot, policy, (4, 5))
    changed = snapshot.long.copy()
    changed.loc[changed["feature_name"] == "move_log_return_5obs", "value"] += 1.0
    after = _feature_source_snapshots(
        SourceSnapshot(
            changed, snapshot.cutoff_exclusive, len(changed), snapshot.latest_available_at
        ),
        policy,
        (4, 5),
    )

    assert _source_sha256(before[4]) == _source_sha256(after[4])
    assert _source_sha256(before[5]) != _source_sha256(after[5])


def test_forward_filter_normalizes_probabilities_and_likelihood() -> None:
    model = SimpleNamespace(
        n_components=2,
        startprob_=np.array([0.5, 0.5]),
        transmat_=np.array([[0.9, 0.1], [0.2, 0.8]]),
        means_=np.array([[-1.0], [1.0]]),
        covars_=np.array([[[1.0]], [[1.0]]]),
    )
    values = np.array([[-1.0], [1.0], [1.2], [-0.9]])
    probabilities, predictive = forward_filter(values, model)
    assert probabilities.shape == (4, 2)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert np.isfinite(predictive).all()
    assert probabilities[1, 1] > probabilities[1, 0]


def test_forward_filter_keeps_unreachable_states_at_zero_probability() -> None:
    model = SimpleNamespace(
        n_components=2,
        startprob_=np.array([1.0, 0.0]),
        transmat_=np.array([[1.0, 0.0], [0.0, 1.0]]),
        means_=np.array([[0.0], [100.0]]),
        covars_=np.array([[[1.0]], [[1.0]]]),
    )
    probabilities, _ = forward_filter(np.array([[100.0]]), model)
    assert probabilities[0, 0] == pytest.approx(1.0)
    assert probabilities[0, 1] == 0.0


def test_forecast_uses_requested_transition_power_and_timestamp_resolution() -> None:
    transition = np.array([[0.8, 0.2], [0.1, 0.9]])
    model = SimpleNamespace(
        transmat_=transition,
        means_=np.array([[0.0], [10.0]]),
        covars_=np.array([[[1.0]], [[1.0]]]),
    )
    timestamps = pd.date_range("2026-01-01", periods=3, freq="D", tz="UTC").as_unit("us")
    result = forecast_distributions(
        model,
        np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]),
        timestamps[-1],
        timestamps,
        horizons=(1, 7),
    )
    expected_probabilities = np.array([1.0, 0.0]) @ np.linalg.matrix_power(transition, 7)
    expected_mean = expected_probabilities @ model.means_
    centered = model.means_ - expected_mean
    expected_covariance = np.einsum(
        "s,sij->ij",
        expected_probabilities,
        model.covars_ + centered[:, :, None] * centered[:, None, :],
    )
    forecast = result.loc[result.horizon_observations == 7].iloc[0]
    assert np.allclose(forecast.state_probabilities, expected_probabilities)
    assert np.allclose(forecast.mean_scaled, expected_mean)
    assert np.allclose(forecast.covariance_scaled, expected_covariance)
    assert forecast.forecast_timestamp_estimated_utc == timestamps[-1] + pd.Timedelta(days=7)


def test_hmm_fit_returns_filtered_states_and_training_diagnostics(monkeypatch) -> None:
    monkeypatch.setattr(model_module, "SEEDS", (11, 23, 37, 53))
    monkeypatch.setattr(model_module, "N_ITER", 300)
    monkeypatch.setattr(model_module, "MIN_VALID_STARTS", 1)
    monkeypatch.setattr(model_module, "MIN_STATE_OCCUPANCY", 0.01)
    rng = np.random.default_rng(20261126)
    labels = np.repeat(np.arange(4), 160)
    centers = np.array(
        [
            [-3, -2, 1, 1, -1],
            [-1, 2, -2, 1, 2],
            [2, -1, 2, -2, 1],
            [3, 2, 1, -1, -2],
        ],
        dtype=float,
    )
    observations = centers[labels] + rng.normal(scale=0.35, size=(len(labels), 5))
    timestamps = pd.date_range("2000-01-01", periods=len(labels), freq="D", tz="UTC")
    values = pd.DataFrame(observations, index=timestamps, columns=[f"f{i}" for i in range(5)])
    available = pd.Series(timestamps + pd.Timedelta(days=1), index=timestamps)

    result = fit_model(4, values, available, cpus=2)

    assert result.filtered_probabilities.shape == (len(values), 4)
    assert np.allclose(result.filtered_probabilities.sum(axis=1), 1.0)
    assert np.isfinite(result.predictive_log_likelihood).all()
    assert sum(result.selected_state_share_pct) == pytest.approx(100.0)
    assert result.train_log_likelihood == pytest.approx(result.predictive_log_likelihood.sum())
    assert result.forecasts["horizon_observations"].tolist() == [1, 2, 3, 7, 14, 30]
    assert np.allclose(
        np.vstack(result.forecasts["state_probabilities"].to_numpy()).sum(axis=1), 1.0
    )
    assert result.runtime_seconds > 0


def test_publisher_rejects_a_single_k_before_connecting(tmp_path) -> None:
    settings = DatabaseSettings(
        host="localhost",
        port=5432,
        database="regime_engine",
        user="regime_writer",
        password_file=tmp_path / "missing-password",
    )
    with pytest.raises(ValueError, match="K4 and K5"):
        publish_models(settings, "regime_engine", date(2026, 1, 6), {4: ({}, pd.DataFrame())})


def test_medallion_uses_shared_bronze_silver_gold_partitions(tmp_path) -> None:
    timestamps = pd.to_datetime(["2026-01-01", "2026-01-02"], utc=True)
    feature_names = tuple(f"feature_{index}" for index in range(5))
    values = pd.DataFrame(np.ones((2, 5)), index=timestamps, columns=feature_names)
    available = pd.Series(pd.to_datetime(["2026-01-02", "2026-01-03"], utc=True), index=timestamps)
    scaler = StandardScaler()
    scaler.mean_ = np.zeros(5)
    scaler.scale_ = np.ones(5)
    model = SimpleNamespace(
        startprob_=np.full(4, 0.25),
        transmat_=np.full((4, 4), 0.25),
        means_=np.zeros((4, 5)),
        covars_=np.tile(np.eye(5), (4, 1, 1)),
    )
    result = ModelResult(
        model=model,
        scaler=scaler,
        values=values,
        available_at=available,
        filtered_probabilities=np.full((2, 4), 0.25),
        predictive_log_likelihood=np.array([-1.0, -1.2]),
        seed_results=[{"seed": 11, "valid": True, "train_log_likelihood": -2.2}],
        winner_seed=11,
        train_log_likelihood=-2.2,
        native_means=np.zeros((4, 5)),
        native_covariances=np.tile(np.eye(5), (4, 1, 1)),
        expected_state_share_pct=[25.0] * 4,
        selected_state_share_pct=[0.0, 100.0, 0.0, 0.0],
        forecasts=pd.DataFrame(
            {
                "horizon_observations": [1, 2],
                "state_probabilities": [[0.25] * 4, [0.25] * 4],
            }
        ),
        runtime_seconds=1.25,
    )
    source_long = pd.DataFrame(
        [
            (timestamp, available_at, name, 1.0)
            for timestamp, available_at in zip(timestamps, available, strict=True)
            for name in feature_names
        ],
        columns=["timestamp_m1", "available_at_utc", "feature_name", "value"],
    )
    snapshot = SourceSnapshot(
        long=source_long,
        cutoff_exclusive=datetime(2026, 1, 4, tzinfo=UTC),
        fetched_rows=len(source_long),
        latest_available_at=datetime(2026, 1, 3, tzinfo=UTC),
    )
    root, summaries = write_medallion(
        tmp_path,
        "runhash",
        date(2026, 1, 3),
        snapshot,
        "policyhash",
        "sourcehash",
        "codehash",
        {4: "estimate-k4"},
        {
            "python_version": "3.15.2",
            "source_sha256": "sourcehash",
            "code_sha256": "codehash",
            "model_config_sha256": "confighash",
        },
        {4: ("gaussian_hmm_k4_full", feature_names, "tuplehash", result)},
    )
    assert root == tmp_path
    assert summaries[4]["estimate_id"] == "estimate-k4"
    assert summaries[4]["source_vintage_mode"] == "retrospective_current_snapshot"
    assert summaries[4]["state_persistence"]["schema_version"] == "regime-state-persistence.v1"
    assert len(summaries[4]["state_persistence"]["by_state"]) == 4
    assert summaries[4]["gold_estimate_manifest_path"].endswith("manifest.parquet")
    assert len(summaries[4]["gold_estimate_manifest_sha256"]) == 64
    assert list((tmp_path / "bronze").rglob("data.parquet"))
    assert list((tmp_path / "silver").rglob("*gaussian_hmm_k4_full_f*2026.parquet"))
    gold_files = list((tmp_path / "gold").rglob("*_INFERENCE_*sourcehash.parquet"))
    assert len(gold_files) == 1
    assert len(pd.read_parquet(gold_files[0])) == 1
    assert all("timeframe=" not in path.as_posix() for path in gold_files)
    assert list((tmp_path / "bronze" / "_metadata").rglob("manifest.parquet"))
    assert list((tmp_path / "silver" / "_metadata").rglob("manifest.parquet"))
    assert list((tmp_path / "gold" / "_metadata").rglob("manifest.parquet"))
    assert list((tmp_path / "gold").rglob("*_FORECAST_*.parquet"))
    assert list((tmp_path / "gold").rglob("*.joblib"))
    assert list((tmp_path / "gold").rglob("*.json"))
    loaded = load_existing_estimate(
        tmp_path,
        "estimate-k4",
        {
            "estimate_id": "estimate-k4",
            "as_of_date": "2026-01-03",
            "k": 4,
            "feature_policy_sha256": "policyhash",
            "feature_tuple_sha256": "tuplehash",
            "source_sha256": "sourcehash",
            "code_sha256": "codehash",
            "model_config_sha256": "confighash",
        },
    )
    assert loaded is not None
    assert loaded[1].shape[0] == 2
