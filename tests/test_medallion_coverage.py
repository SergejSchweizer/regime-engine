from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

import regime_engine.medallion as medallion
from regime_engine.medallion import (
    gold_artifact_types,
    load_existing_estimate,
    register_estimate_in_run,
    sha256_file,
    state_frame,
    write_medallion,
)
from regime_engine.model import ModelResult
from regime_engine.source import SourceSnapshot

FEATURES = ("a", "b", "c", "d", "e")


def _snapshot() -> SourceSnapshot:
    timestamps = pd.date_range("2026-01-01", periods=6, freq="D", tz="UTC")
    rows = []
    for index, timestamp in enumerate(timestamps):
        for feature in FEATURES:
            if index == 3 and feature == "e":
                continue
            rows.append((timestamp, timestamp + pd.Timedelta(days=1), feature, float(index)))
        rows.append((timestamp, timestamp + pd.Timedelta(days=1), "outside_k", 1.0))
    frame = pd.DataFrame(
        rows,
        columns=["timestamp_m1", "available_at_utc", "feature_name", "value"],
    )
    return SourceSnapshot(
        long=frame,
        cutoff_exclusive=datetime(2026, 1, 10, tzinfo=UTC),
        fetched_rows=len(frame),
        latest_available_at=frame["available_at_utc"].max().to_pydatetime(),
    )


def _result(values: pd.DataFrame) -> ModelResult:
    count, dimensions = values.shape
    scaler = StandardScaler()
    scaler.mean_ = np.zeros(dimensions)
    scaler.scale_ = np.ones(dimensions)
    model = SimpleNamespace(
        startprob_=np.full(4, 0.25),
        transmat_=np.full((4, 4), 0.25),
        means_=np.zeros((4, dimensions)),
        covars_=np.tile(np.eye(dimensions), (4, 1, 1)),
    )
    return ModelResult(
        model=model,
        scaler=scaler,
        values=values,
        available_at=pd.Series(values.index + pd.Timedelta(days=1), index=values.index),
        filtered_probabilities=np.full((count, 4), 0.25),
        predictive_log_likelihood=np.full(count, -1.0),
        seed_results=[{"seed": 11, "valid": True}],
        winner_seed=11,
        train_log_likelihood=-float(count),
        native_means=np.zeros((4, dimensions)),
        native_covariances=np.tile(np.eye(dimensions), (4, 1, 1)),
        expected_state_share_pct=[25.0] * 4,
        selected_state_share_pct=[25.0] * 4,
        forecasts=pd.DataFrame({"horizon_observations": [1]}),
        runtime_seconds=0.1,
    )


def _write(root: Path, training_start: str, estimate_id: str) -> ModelResult:
    timestamps = pd.date_range(training_start, "2026-01-06", freq="D", tz="UTC")
    source = _snapshot()
    matrix = source.long.loc[
        source.long["feature_name"].isin(FEATURES) & source.long["timestamp_m1"].isin(timestamps)
    ].pivot(index="timestamp_m1", columns="feature_name", values="value")
    matrix = matrix.reindex(columns=FEATURES).dropna()
    result = _result(matrix)
    write_medallion(
        root,
        "run-fixed",
        date(2026, 1, 9),
        source,
        "policy-hash",
        "same-source-hash",
        "code-hash",
        {4: estimate_id},
        {"training_start_date": training_start},
        {4: ("model_k4", FEATURES, "feature-tuple-hash", result)},
        persist_bronze=False,
    )
    return result


def test_training_origins_get_distinct_immutable_silver_artifacts(tmp_path) -> None:
    _write(tmp_path, "2026-01-02", "estimate-early")
    _write(tmp_path, "2026-01-05", "estimate-late")

    manifest = pd.read_parquet(
        tmp_path / "silver/_metadata/regime_engine/run_id=run-fixed/manifest.parquet"
    )
    paths = manifest["path"].tolist()
    assert len(paths) == 2
    assert len(set(paths)) == 2
    assert all((tmp_path / path).is_file() for path in paths)
    assert manifest["sha256"].nunique() == 2
    assert any("_t20260102" in path for path in paths)
    assert any("_t20260105" in path for path in paths)


def test_silver_counts_only_selected_features_and_training_window(tmp_path) -> None:
    _write(tmp_path, "2026-01-02", "estimate-early")

    manifest = pd.read_parquet(
        tmp_path / "silver/_metadata/regime_engine/run_id=run-fixed/manifest.parquet"
    )
    record = manifest.iloc[0]
    # Five timestamps are in the training window. One has an incomplete K=4 row.
    assert record["raw_observations"] == 5
    assert record["complete_observations"] == 4
    assert record["dropped_incomplete_observations"] == 1
    assert record["non_null_rows_by_feature"] == dict.fromkeys(FEATURES, 5) | {"e": 4}
    silver = pd.read_parquet(tmp_path / record["path"])
    assert len(silver) == 4
    assert silver["timestamp_m1"].min() == pd.Timestamp("2026-01-02", tz="UTC")
    assert silver["timestamp_m1"].max() == pd.Timestamp("2026-01-06", tz="UTC")
    assert pd.Timestamp("2026-01-04", tz="UTC") not in silver["timestamp_m1"].tolist()


def test_write_medallion_atomically_replaces_run_metadata(tmp_path, monkeypatch) -> None:
    _write(tmp_path, "2026-01-02", "estimate-early")
    run_path = tmp_path / "gold/_metadata/regime_engine/run_id=run-fixed/run.json"
    before = run_path.read_bytes()
    replace = medallion.os.replace

    def fail_run_replace(source, destination):
        if destination == run_path:
            assert Path(source).parent == run_path.parent
            assert json.loads(Path(source).read_bytes())["estimate_ids"] == {"4": "estimate-late"}
            assert run_path.read_bytes() == before
            raise OSError("simulated run metadata replacement failure")
        replace(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(medallion.os, "replace", fail_run_replace)
        with pytest.raises(OSError, match="simulated run metadata replacement failure"):
            _write(tmp_path, "2026-01-05", "estimate-late")
        assert run_path.read_bytes() == before
        assert not list(run_path.parent.glob("*.tmp"))

    _write(tmp_path, "2026-01-05", "estimate-late")
    assert json.loads(run_path.read_bytes())["estimate_ids"] == {"4": "estimate-late"}


@pytest.mark.parametrize("completed", [None, [], [4], [4, 5]])
def test_gold_migration_uses_completed_ks_for_partial_and_failed_runs(tmp_path, completed) -> None:
    _write(tmp_path, "2026-01-02", "estimate-early")
    catalog = tmp_path / "gold/_metadata/regime_engine"
    partial = catalog / "run_id=partial"
    partial.mkdir()
    metadata = {
        "run_id": "partial",
        "status": "partial" if completed else "failed",
        "estimate_ids": {"4": "estimate-early", "5": "missing-k5"},
    }
    if completed is not None:
        metadata["completed_ks"] = completed
    (partial / "run.json").write_text(json.dumps(metadata))
    manifest = partial / "manifest.parquet"
    if completed == [4, 5]:
        with pytest.raises(RuntimeError, match="missing completed K=5 estimate missing-k5"):
            medallion.migrate_gold_summaries(tmp_path)
    else:
        medallion.migrate_gold_summaries(tmp_path)
    if completed in (None, [4]):
        assert set(pd.read_parquet(manifest)["estimate_id"]) == {"estimate-early"}
    else:
        assert not manifest.exists()


@pytest.mark.parametrize("legacy", [False, True], ids=["summary", "historical"])
def test_gold_inference_round_trip_and_verified_resume(tmp_path: Path, legacy: bool) -> None:
    estimate_id = "estimate-early"
    result = _write(tmp_path, "2026-01-02", estimate_id)
    expected_history = state_frame(result)
    catalog = tmp_path / "gold/_metadata/regime_engine"
    manifest_path = catalog / f"estimate_id={estimate_id}/manifest.parquet"
    manifest = pd.read_parquet(manifest_path)
    assert set(manifest["record_type"]) == {"summary"}
    assert set(gold_artifact_types(manifest)) == {
        "inference_summary",
        "forecast",
        "model_parameters",
        "model_parameters_json",
        "serialized_model",
    }
    inference_index = manifest.index[manifest["artifact_type"] == "inference_summary"][0]
    inference_path = tmp_path / manifest.loc[inference_index, "path"]
    assert len(pd.read_parquet(inference_path)) == manifest.loc[inference_index, "row_count"] == 1
    if legacy:
        inference_path = inference_path.with_name("historical-timeline.parquet")
        expected_history.to_parquet(inference_path, index=False)
        manifest.loc[inference_index, "path"] = inference_path.relative_to(tmp_path).as_posix()
        manifest.loc[inference_index, "sha256"] = sha256_file(inference_path)
        manifest.loc[inference_index, "row_count"] = len(expected_history)
        manifest.loc[inference_index, "schema_version"] = "filtered-state-timeline.v1"
        manifest["record_type"] = manifest.pop("artifact_type").replace(
            {"inference_summary": "state_timeline"}
        )
        manifest.to_parquet(manifest_path, index=False)

    manifest_digest = sha256_file(manifest_path)
    loaded = load_existing_estimate(tmp_path, estimate_id, {"estimate_id": estimate_id, "k": 4})
    assert loaded is not None
    summary, history = loaded
    pd.testing.assert_frame_equal(history, expected_history, check_names=False)
    assert summary["gold_estimate_manifest_sha256"] == manifest_digest
    assert summary["record_type"] == "summary"
    assert summary["forecasts"] == [{"horizon_observations": 1}]
    assert summary["seed_results"] == result.seed_results
    assert summary["latest_predictive_log_likelihood"] == result.predictive_log_likelihood[-1]
    stored_json_path = (
        tmp_path
        / pd.read_parquet(manifest_path)
        .loc[lambda frame: gold_artifact_types(frame) == "model_parameters_json", "path"]
        .iloc[0]
    )
    stored_json = json.loads(stored_json_path.read_text(encoding="utf-8"))
    assert stored_json["record_type"] == "summary"
    assert stored_json["state_persistence"]["schema_version"] == "regime-state-persistence.v1"
    assert stored_json["inference"]["observations"]

    old_manifest = manifest_path.read_bytes()
    register_estimate_in_run(tmp_path, "resumed", estimate_id)
    run_manifest = pd.read_parquet(catalog / "run_id=resumed/manifest.parquet")
    assert set(run_manifest["record_type"]) == {"summary"}
    assert gold_artifact_types(run_manifest).tolist().count("inference_summary") == 1
    assert (sha256_file(manifest_path) != manifest_digest) == legacy
    assert set(pd.read_parquet(manifest_path)["record_type"]) == {"summary"}
    archive = medallion._external_archive_root(tmp_path) / "files"
    archived_manifests = list(
        archive.glob("gold/_metadata/regime_engine/estimate_id=estimate-early/*.parquet")
    )
    assert len(archived_manifests) == int(legacy)
    if legacy:
        assert archived_manifests[0].read_bytes() == old_manifest

    inference_path = (
        tmp_path
        / run_manifest.loc[run_manifest["artifact_type"] == "inference_summary", "path"].iloc[0]
    )
    with inference_path.open("ab") as artifact:
        artifact.write(b"tampered")
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        load_existing_estimate(tmp_path, estimate_id, {"estimate_id": estimate_id, "k": 4})


def test_gold_loader_rejects_path_components_before_reading_manifest(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        medallion.pd,
        "read_parquet",
        lambda *args, **kwargs: pytest.fail("path validation must precede manifest reads"),
    )

    with pytest.raises(ValueError, match="Invalid estimate ID"):
        load_existing_estimate(tmp_path, "../outside", {"estimate_id": "../outside"})
