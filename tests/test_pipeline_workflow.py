from __future__ import annotations

import json
import logging
from dataclasses import replace
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import regime_engine.medallion as medallion
import regime_engine.pipeline as pipeline
from regime_engine.medallion import migrate_gold_summaries
from regime_engine.policy import FeaturePolicy, FeatureSet
from regime_engine.source import SourceSnapshot


def source_snapshot(
    features: tuple[str, ...] = ("a", "b", "c", "d", "e", "f"),
    count: int = 520,
    as_of: date = date(2026, 11, 24),
) -> SourceSnapshot:
    timestamps = pd.date_range(end=as_of, periods=count + 1, freq="D", tz="UTC")[:-1]
    rows = [
        (timestamp, timestamp + pd.Timedelta(days=1), name, float(index % 37) + 0.1)
        for index, timestamp in enumerate(timestamps)
        for name in features
    ]
    frame = pd.DataFrame(
        rows,
        columns=["timestamp_m1", "available_at_utc", "feature_name", "value"],
    )
    return SourceSnapshot(
        long=frame,
        cutoff_exclusive=pd.Timestamp(as_of + pd.Timedelta(days=1), tz="UTC").to_pydatetime(),
        fetched_rows=len(frame),
        latest_available_at=frame["available_at_utc"].max().to_pydatetime(),
    )


def feature_policy() -> FeaturePolicy:
    k4 = ("a", "b", "c", "d", "e")
    k5 = ("b", "c", "d", "e", "f")
    return FeaturePolicy(
        source_sha256="policy-hash",
        feature_sets={
            4: FeatureSet(4, "gaussian_hmm_k4_full", k4, "tuple-k4"),
            5: FeatureSet(5, "gaussian_hmm_k5_full", k5, "tuple-k5"),
        },
        source_evaluation_id="eval-1",
    )


def fake_fit_result(k: int) -> SimpleNamespace:
    return SimpleNamespace(
        filtered_probabilities=np.full((520, k), 1 / k),
        winner_seed=23,
        train_log_likelihood=-520.0,
        seed_results=[{"seed": 23, "valid": True}],
        runtime_seconds=0.5,
    )


def test_source_mode_change_refreshes_paired_snapshot_without_replacing_legacy_gold_inputs(
    tmp_path, monkeypatch
) -> None:
    cutoff = date(2026, 11, 24)
    legacy = source_snapshot()
    raw = replace(legacy, source_relation="macro_loader.raw_features")
    source_hash = pipeline._source_sha256(legacy)
    legacy_id = pipeline._snapshot_run_id(source_hash, cutoff, legacy.source_relation)
    legacy_metadata = medallion.write_bronze_snapshot(
        tmp_path, legacy_id, cutoff, legacy, source_hash
    )
    legacy_before = legacy_metadata.read_bytes()
    settings = SimpleNamespace(
        medallion_dir=tmp_path,
        source=object(),
        source_schema="macro_loader",
        source_relation="raw_features",
    )
    pipeline._write_active_snapshot(
        pipeline._active_snapshot_path(settings),
        {
            "snapshot_run_id": legacy_id,
            "as_of_date": cutoff.isoformat(),
            "source_sha256": source_hash,
            "completed_ks": [4],
        },
    )
    monkeypatch.setattr(pipeline, "fetch_source_snapshot", lambda *args: raw)
    args = (settings, cutoff, cutoff, ("a",), False, logging.getLogger("test"))
    _, refreshed, raw_id, refreshed_hash = pipeline._load_or_create_backfill_snapshot(*args)
    assert refreshed.source_relation == raw.source_relation
    assert refreshed_hash == source_hash and raw_id != legacy_id
    assert legacy_metadata.read_bytes() == legacy_before
    monkeypatch.setattr(
        pipeline, "fetch_source_snapshot", lambda *args: pytest.fail("must reuse raw snapshot")
    )
    _, restored, restored_id, _ = pipeline._load_or_create_backfill_snapshot(*args)
    assert restored_id == raw_id and restored.source_relation == raw.source_relation


def test_pre_upgrade_custom_snapshot_is_recovered_only_for_its_verified_origin(
    tmp_path, monkeypatch
) -> None:
    cutoff = date(2026, 11, 24)
    legacy = source_snapshot(count=10)
    custom = replace(legacy, source_relation="macro_loader.custom_features")
    source_hash = pipeline._source_sha256(legacy)
    custom_id = pipeline._snapshot_run_id(source_hash, cutoff, custom.source_relation)
    # The pre-upgrade writer used the standard label and partition path for custom data.
    metadata = medallion.write_bronze_snapshot(tmp_path, custom_id, cutoff, legacy, source_hash)
    files_before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    settings = SimpleNamespace(
        medallion_dir=tmp_path,
        source=object(),
        source_schema="macro_loader",
        source_relation="custom_features",
    )
    pointer = pipeline._active_snapshot_path(settings)
    pipeline._write_active_snapshot(
        pointer,
        {
            "snapshot_run_id": custom_id,
            "as_of_date": cutoff.isoformat(),
            "source_sha256": source_hash,
            "completed_ks": [4],
        },
    )
    args = (settings, cutoff, cutoff, ("a",), False, logging.getLogger("test"))
    monkeypatch.setattr(
        pipeline, "fetch_source_snapshot", lambda *args: pytest.fail("unexpected fetch")
    )
    _, recovered, recovered_id, _ = pipeline._load_or_create_backfill_snapshot(*args)
    assert recovered_id == custom_id and recovered.source_relation == custom.source_relation

    pointer.unlink()
    monkeypatch.setattr(pipeline, "fetch_source_snapshot", lambda *args: custom)
    _, reused, reused_id, _ = pipeline._load_or_create_backfill_snapshot(*args)
    assert reused_id == custom_id and reused.source_relation == custom.source_relation
    assert {
        path: path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file() and path != pointer
    } == files_before

    settings.source_relation = "macro_features"
    fetches = []
    monkeypatch.setattr(
        pipeline, "fetch_source_snapshot", lambda *args: fetches.append(args) or legacy
    )
    _, refreshed, refreshed_id, _ = pipeline._load_or_create_backfill_snapshot(*args)
    assert len(fetches) == 1
    assert refreshed_id == pipeline._snapshot_run_id(source_hash, cutoff, legacy.source_relation)
    assert refreshed.source_relation == legacy.source_relation
    assert all(path.read_bytes() == contents for path, contents in files_before.items())

    manifest_path = metadata.with_name("manifest.parquet")
    artifact = tmp_path / pd.read_parquet(manifest_path).iloc[0]["path"]
    artifact.write_bytes(b"corrupt")
    monkeypatch.setattr(
        medallion, "_atomic_parquet", lambda *args: pytest.fail("must verify before writing")
    )
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        medallion.write_bronze_snapshot(tmp_path, custom_id, cutoff, custom, source_hash)


def test_pre_upgrade_interruption_replaces_orphan_bronze_manifest(tmp_path, monkeypatch) -> None:
    cutoff = date(2026, 11, 3)
    legacy = source_snapshot(count=10, as_of=cutoff)
    custom = replace(legacy, source_relation="macro_loader.custom_features")
    source_hash = pipeline._source_sha256(custom)
    snapshot_id = pipeline._snapshot_run_id(source_hash, cutoff, custom.source_relation)
    metadata_path = medallion._bronze_metadata_path(tmp_path, snapshot_id)
    manifest_path = metadata_path.with_name("manifest.parquet")

    def interrupt_metadata(path, _payload):
        assert path == metadata_path
        assert manifest_path.is_file()
        raise OSError("interrupted before snapshot metadata")

    # The old writer used the standard label and partition path for custom data.
    with monkeypatch.context() as interrupted:
        interrupted.setattr(medallion, "_atomic_bytes", interrupt_metadata)
        with pytest.raises(OSError, match="interrupted before snapshot metadata"):
            medallion.write_bronze_snapshot(tmp_path, snapshot_id, cutoff, legacy, source_hash)

    assert not metadata_path.exists()
    orphan = pd.read_parquet(manifest_path)
    legacy_parts = {tmp_path / path: (tmp_path / path).read_bytes() for path in orphan["path"]}
    assert len(legacy_parts) == 2

    assert (
        medallion.write_bronze_snapshot(tmp_path, snapshot_id, cutoff, custom, source_hash)
        == metadata_path
    )
    manifest = pd.read_parquet(manifest_path)
    assert manifest["month"].is_unique
    assert manifest["row_count"].sum() == custom.fetched_rows
    assert set(manifest["path"]).isdisjoint(orphan["path"])
    assert all(path.read_bytes() == contents for path, contents in legacy_parts.items())
    loaded_date, loaded, _ = medallion.load_bronze_snapshot(tmp_path, snapshot_id)
    assert loaded_date == cutoff
    assert loaded.source_relation == custom.source_relation
    assert pipeline._source_sha256(loaded) == source_hash


def test_active_bronze_snapshot_is_reused_and_verified(tmp_path, monkeypatch) -> None:
    from regime_engine.medallion import write_bronze_snapshot

    source = source_snapshot()
    source_hash = pipeline._source_sha256(source)
    snapshot_id = pipeline._snapshot_run_id(source_hash, date(2026, 11, 24), source.source_relation)
    write_bronze_snapshot(tmp_path, snapshot_id, date(2026, 11, 24), source, source_hash)
    settings = SimpleNamespace(
        medallion_dir=tmp_path,
        source=object(),
        source_schema="macro_loader",
        source_relation="macro_features",
    )
    pointer = pipeline._active_snapshot_path(settings)
    pipeline._write_active_snapshot(
        pointer,
        {
            "snapshot_run_id": snapshot_id,
            "as_of_date": "2026-11-24",
            "source_sha256": source_hash,
        },
    )
    monkeypatch.setattr(
        pipeline,
        "fetch_source_snapshot",
        lambda *args, **kwargs: pytest.fail("active snapshot must avoid a second database read"),
    )

    end, loaded, loaded_id, loaded_hash = pipeline._load_or_create_backfill_snapshot(
        settings,
        date(2010, 1, 5),
        date(2026, 11, 24),
        ("a",),
        False,
        logging.getLogger("test"),
    )

    assert end == date(2026, 11, 24)
    assert loaded_id == snapshot_id
    assert loaded_hash == source_hash
    assert pipeline._source_sha256(loaded) == source_hash


def test_active_bronze_snapshot_rejects_pointer_hash_mismatch(tmp_path) -> None:
    from regime_engine.medallion import write_bronze_snapshot

    source = source_snapshot()
    source_hash = pipeline._source_sha256(source)
    snapshot_id = pipeline._snapshot_run_id(source_hash, date(2026, 11, 24), source.source_relation)
    write_bronze_snapshot(tmp_path, snapshot_id, date(2026, 11, 24), source, source_hash)
    settings = SimpleNamespace(
        medallion_dir=tmp_path,
        source=object(),
        source_schema="macro_loader",
        source_relation="macro_features",
    )
    pipeline._write_active_snapshot(
        pipeline._active_snapshot_path(settings),
        {
            "snapshot_run_id": snapshot_id,
            "as_of_date": "2026-11-24",
            "source_sha256": "wrong-hash",
        },
    )
    with pytest.raises(RuntimeError, match="identity check"):
        pipeline._load_or_create_backfill_snapshot(
            settings,
            date(2010, 1, 5),
            date(2026, 11, 24),
            ("a",),
            False,
            logging.getLogger("test"),
        )


@pytest.mark.parametrize("job_order", [(5, 4), (4, 5)])
def test_active_snapshot_is_cleared_only_after_both_k_jobs_finish(tmp_path, job_order) -> None:
    settings = SimpleNamespace(medallion_dir=tmp_path)
    pointer = pipeline._active_snapshot_path(settings)
    pipeline._write_active_snapshot(
        pointer,
        {
            "snapshot_run_id": "snapshot-id",
            "as_of_date": "2026-11-24",
            "start_date": "2010-01-05",
            "completed_ks": [],
            "source_sha256": "source-hash",
        },
    )

    for index, k in enumerate(job_order):
        pipeline._mark_active_snapshot_pass_complete(
            settings,
            "snapshot-id",
            date(2010, 1, 5),
            date(2026, 11, 24),
            k,
            logging.getLogger("test"),
        )
        if index == 0:
            assert json.loads(pointer.read_text(encoding="utf-8"))["completed_ks"] == [k]
            assert pointer.is_file()
        else:
            assert not pointer.exists()


@pytest.mark.parametrize("current_relation", ["macro_features", "raw_features"])
def test_stale_active_snapshot_refreshes_instead_of_skipping_requested_tail(
    tmp_path, monkeypatch, current_relation
) -> None:
    from regime_engine.medallion import write_bronze_snapshot

    settings = SimpleNamespace(
        medallion_dir=tmp_path,
        source=object(),
        source_schema="macro_loader",
        source_relation=current_relation,
    )
    stale_date = date(2026, 11, 17)
    current_date = date(2026, 11, 24)
    old_source = source_snapshot(as_of=stale_date)
    old_hash = pipeline._source_sha256(old_source)
    old_id = pipeline._snapshot_run_id(old_hash, stale_date, "macro_loader.macro_features")
    write_bronze_snapshot(tmp_path, old_id, stale_date, old_source, old_hash)
    pointer = pipeline._active_snapshot_path(settings)
    pipeline._write_active_snapshot(
        pointer,
        {
            "snapshot_run_id": old_id,
            "as_of_date": stale_date.isoformat(),
            "start_date": "2010-01-05",
            "completed_ks": [4],
            "source_sha256": old_hash,
            "computation_generation": "pending-generation",
            "generation_status": "completed",
            "generation_owner": "4",
            "generation_start_date": "2010-01-05",
            "generation_end_date": stale_date.isoformat(),
        },
    )
    old_pointer_contents = pointer.read_bytes()
    current_source = replace(
        source_snapshot(as_of=current_date), source_relation=f"macro_loader.{current_relation}"
    )
    requested_cutoffs = []

    def fetch(_settings, _schema, _relation, _features, cutoff):
        requested_cutoffs.append(cutoff)
        return current_source

    monkeypatch.setattr(pipeline, "fetch_source_snapshot", fetch)
    end, loaded, snapshot_id, source_hash = pipeline._load_or_create_backfill_snapshot(
        settings,
        date(2010, 1, 5),
        current_date,
        ("a",),
        False,
        logging.getLogger("test"),
    )

    assert end == current_date
    assert loaded is current_source
    assert snapshot_id != old_id
    assert source_hash == pipeline._source_sha256(current_source)
    assert requested_cutoffs == [pipeline.exclusive_cutoff(current_date)]
    active = json.loads(pointer.read_text(encoding="utf-8"))
    assert active["as_of_date"] == current_date.isoformat()
    assert active["completed_ks"] == []
    historical = pipeline._active_snapshot_path(settings, stale_date)
    assert historical != pointer
    assert historical.read_bytes() == old_pointer_contents


def test_one_model_stages_gold_and_reports_partner_pending(tmp_path, monkeypatch) -> None:
    settings = SimpleNamespace(medallion_dir=tmp_path, max_source_age_days=7)
    policy = feature_policy()
    source = source_snapshot()
    monkeypatch.setattr(
        pipeline, "_estimate_ids_for_date", lambda *args: {4: "estimate-k4", 5: "estimate-k5"}
    )
    monkeypatch.setattr(pipeline, "load_existing_estimate", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "clear_uncommitted_estimate", lambda *args: None)
    monkeypatch.setattr(pipeline, "fit_model", lambda k, *args, **kwargs: fake_fit_result(k))
    monkeypatch.setattr(
        pipeline, "state_frame", lambda result: pd.DataFrame({"selected_state": [0]})
    )

    def write_medallion(*args, **kwargs):
        assert kwargs["persist_bronze"] is False
        return tmp_path, {4: {"estimate_id": "estimate-4", "latest_confidence": 0.25}}

    monkeypatch.setattr(pipeline, "write_medallion", write_medallion)
    run_status: list[tuple] = []
    monkeypatch.setattr(
        pipeline, "write_run_status", lambda *args, **kwargs: run_status.append(args)
    )
    result = pipeline._run_one_date(
        settings,
        source,
        date(2026, 11, 24),
        6,
        4,
        False,
        True,
        policy,
        "code-hash",
        {"python": "3.15"},
        {"seeds": [1, 2, 3, 4]},
        logging.getLogger("test"),
        bronze_snapshot_run_id="bronze-id",
        bronze_source_sha256="bronze-hash",
    )

    assert result["pending_ks"] == [5]
    assert result["published"] is False
    assert result["models"]["4"]["estimate_id"] == "estimate-k4"
    assert run_status and run_status[-1][5] == "awaiting_partner"


def test_one_model_fit_failure_is_recorded_without_publishing(tmp_path, monkeypatch) -> None:
    settings = SimpleNamespace(medallion_dir=tmp_path, max_source_age_days=7)
    monkeypatch.setattr(pipeline, "load_existing_estimate", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "clear_uncommitted_estimate", lambda *args: None)
    monkeypatch.setattr(
        pipeline, "fit_model", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("fit"))
    )
    monkeypatch.setattr(pipeline, "write_run_status", lambda *args, **kwargs: None)
    result = pipeline._run_one_date(
        settings,
        source_snapshot(),
        date(2026, 11, 24),
        6,
        4,
        False,
        True,
        feature_policy(),
        "code-hash",
        {"python": "3.15"},
        {"seeds": [1, 2, 3, 4]},
        logging.getLogger("test"),
    )
    assert "fit" in result["failures"]["4"]
    assert result["published"] is False


def test_one_date_publishes_when_both_models_fit(tmp_path, monkeypatch) -> None:
    settings = SimpleNamespace(
        medallion_dir=tmp_path,
        max_source_age_days=7,
        destination=object(),
        destination_schema="regime_engine",
    )
    monkeypatch.setattr(
        pipeline, "_estimate_ids_for_date", lambda *args: {4: "estimate-k4", 5: "estimate-k5"}
    )
    cache_reads: dict[str, int] = {"estimate-k4": 0, "estimate-k5": 0}

    def load_verified(_root, estimate_id, _identity, **kwargs):
        cache_reads[estimate_id] += 1
        if cache_reads[estimate_id] == 1:
            return None
        return (
            {"estimate_id": estimate_id, "latest_confidence": 0.75, "code_sha256": "code-hash"},
            pd.DataFrame({"selected_state": [0, 1]}),
        )

    monkeypatch.setattr(pipeline, "load_existing_estimate", load_verified)
    monkeypatch.setattr(pipeline, "clear_uncommitted_estimate", lambda *args: None)
    monkeypatch.setattr(pipeline, "fit_model", lambda k, *args, **kwargs: fake_fit_result(k))
    monkeypatch.setattr(
        pipeline,
        "state_frame",
        lambda result: pd.DataFrame(
            {"selected_state": np.zeros(len(result.filtered_probabilities))}
        ),
    )
    monkeypatch.setattr(
        pipeline,
        "write_medallion",
        lambda *args, **kwargs: (
            tmp_path,
            {
                k: {"estimate_id": f"estimate-k{k}", "latest_confidence": 1 / k}
                for k in (4, 5)
                if k in args[-1]
            },
        ),
    )
    monkeypatch.setattr(pipeline, "write_run_status", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "write_publication_receipt", lambda *args: None)
    published_models: list[dict] = []
    monkeypatch.setattr(
        pipeline, "publish_models", lambda *args, **kwargs: published_models.append(args[3])
    )

    result = pipeline._run_one_date(
        settings,
        source_snapshot(),
        date(2026, 11, 24),
        6,
        None,
        False,
        True,
        feature_policy(),
        "code-hash",
        {"python": "3.15"},
        {"seeds": [1, 2, 3, 4]},
        logging.getLogger("test"),
    )

    assert result["published"] is True
    assert set(result["models"]) == {"4", "5"}
    assert result["pending_ks"] == []
    assert published_models[0][4][0]["latest_confidence"] == 0.75
    assert published_models[0][5][0]["latest_confidence"] == 0.75


def test_fresh_fit_is_not_published_if_committed_gold_fails_verification(
    tmp_path, monkeypatch
) -> None:

    settings = SimpleNamespace(
        medallion_dir=tmp_path,
        max_source_age_days=7,
        destination=object(),
        destination_schema="regime_engine",
    )
    monkeypatch.setattr(
        pipeline, "_estimate_ids_for_date", lambda *args: {4: "estimate-k4", 5: "estimate-k5"}
    )
    monkeypatch.setattr(pipeline, "load_existing_estimate", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "clear_uncommitted_estimate", lambda *args: None)
    monkeypatch.setattr(pipeline, "fit_model", lambda k, *args, **kwargs: fake_fit_result(k))
    monkeypatch.setattr(
        pipeline, "state_frame", lambda _result: pd.DataFrame({"selected_state": [0]})
    )
    monkeypatch.setattr(
        pipeline,
        "write_medallion",
        lambda *args, **kwargs: (tmp_path, {4: {}, 5: {}}),
    )
    monkeypatch.setattr(pipeline, "write_run_status", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        pipeline,
        "publish_models",
        lambda *args, **kwargs: pytest.fail("unverified Gold must not be published"),
    )

    with pytest.raises(RuntimeError, match="failed verification before publication"):
        pipeline._run_one_date(
            settings,
            source_snapshot(),
            date(2026, 11, 24),
            6,
            None,
            False,
            True,
            feature_policy(),
            "code-hash",
            {"python": "3.15"},
            {"seeds": [1, 2, 3, 4]},
            logging.getLogger("test"),
            set(),
        )


def test_one_date_published_cache_reconciles_without_refitting(tmp_path, monkeypatch) -> None:
    settings = SimpleNamespace(
        medallion_dir=tmp_path,
        destination=object(),
        destination_schema="regime_engine",
    )
    monkeypatch.setattr(
        pipeline, "_estimate_ids_for_date", lambda *args: {4: "estimate-k4", 5: "estimate-k5"}
    )
    monkeypatch.setattr(
        pipeline,
        "load_existing_estimate",
        lambda _root, estimate_id, _identity, **kwargs: (
            {"estimate_id": estimate_id, "code_sha256": "code-hash"},
            pd.DataFrame({"selected_state": [0]}),
        ),
    )
    monkeypatch.setattr(pipeline, "_register_pinned_estimate", lambda *args: None)
    monkeypatch.setattr(pipeline, "publish_models", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "write_publication_receipt", lambda *args: None)
    monkeypatch.setattr(pipeline, "write_run_status", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        pipeline,
        "fit_model",
        lambda *args, **kwargs: pytest.fail("published models must not refit"),
    )

    result = pipeline._run_one_date(
        settings,
        source_snapshot(),
        date(2026, 11, 24),
        6,
        4,
        False,
        True,
        feature_policy(),
        "code-hash",
        {"python": "3.15"},
        {"seeds": [1, 2, 3, 4]},
        logging.getLogger("test"),
        {"estimate-k4", "estimate-k5"},
    )

    assert result["already_published"] is True
    assert result["cache_hits"] == 2


def test_published_estimate_with_missing_gold_fails_closed(tmp_path, monkeypatch) -> None:
    settings = SimpleNamespace(medallion_dir=tmp_path)
    monkeypatch.setattr(
        pipeline, "_estimate_ids_for_date", lambda *args: {4: "estimate-k4", 5: "estimate-k5"}
    )
    monkeypatch.setattr(pipeline, "load_existing_estimate", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        pipeline,
        "clear_uncommitted_estimate",
        lambda *args: pytest.fail("published Gold must never be cleaned up"),
    )
    monkeypatch.setattr(
        pipeline,
        "fit_model",
        lambda *args, **kwargs: pytest.fail("published estimates must never be refit"),
    )

    with pytest.raises(RuntimeError, match="published estimate.*Gold artifact is missing"):
        pipeline._run_one_date(
            settings,
            source_snapshot(),
            date(2026, 11, 24),
            6,
            None,
            False,
            True,
            feature_policy(),
            "code-hash",
            {"python": "3.15"},
            {"seeds": [1, 2, 3, 4]},
            logging.getLogger("test"),
            {"estimate-k4", "estimate-k5"},
        )


def test_training_start_date_trims_expanding_window_and_is_recorded(tmp_path, monkeypatch) -> None:
    settings = SimpleNamespace(
        medallion_dir=tmp_path,
        max_source_age_days=7,
        training_start_date=date(2025, 1, 1),
    )
    source = source_snapshot(count=800)
    fitted: dict[str, object] = {}
    monkeypatch.setattr(pipeline, "load_existing_estimate", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "clear_uncommitted_estimate", lambda *args: None)

    def fit(_k, values, _available, **_kwargs):
        fitted["index"] = values.index
        return fake_fit_result(4)

    monkeypatch.setattr(pipeline, "fit_model", fit)
    monkeypatch.setattr(
        pipeline, "state_frame", lambda _result: pd.DataFrame({"selected_state": [0]})
    )
    monkeypatch.setattr(
        pipeline,
        "write_medallion",
        lambda *args, **kwargs: (tmp_path, {4: {"estimate_id": "estimate-k4"}}),
    )
    monkeypatch.setattr(pipeline, "write_run_status", lambda *args, **kwargs: None)

    pipeline._run_one_date(
        settings,
        source,
        date(2026, 11, 24),
        6,
        4,
        False,
        True,
        feature_policy(),
        "code-hash",
        {"python": "3.15"},
        {"seeds": [1, 2, 3, 4]},
        logging.getLogger("test"),
    )

    fitted_index = fitted["index"]
    assert isinstance(fitted_index, pd.DatetimeIndex)
    assert fitted_index.min() == pd.Timestamp("2025-01-01", tz="UTC")
    assert len(fitted_index) > 504
    assert pipeline._effective_model_configuration(settings)["training_start_date"] == (
        "2025-01-01"
    )


def test_k5_only_source_revision_changes_shared_k4_k5_identity(tmp_path, monkeypatch) -> None:
    settings = SimpleNamespace(medallion_dir=tmp_path, max_source_age_days=7)
    original = source_snapshot()
    revised_frame = original.long.copy()
    k5_only_row = revised_frame.index[revised_frame["feature_name"] == "f"][0]
    revised_frame.loc[k5_only_row, "value"] += 0.25
    revised = SourceSnapshot(
        long=revised_frame,
        cutoff_exclusive=original.cutoff_exclusive,
        fetched_rows=original.fetched_rows,
        latest_available_at=original.latest_available_at,
    )
    identity_inputs: list[dict[int, str]] = []
    original_identity = pipeline._estimate_ids_for_date

    def capture_identity(as_of, source_hashes, *args):
        identity_inputs.append(dict(source_hashes))
        return original_identity(as_of, source_hashes, *args)

    monkeypatch.setattr(pipeline, "_estimate_ids_for_date", capture_identity)
    monkeypatch.setattr(pipeline, "load_existing_estimate", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "clear_uncommitted_estimate", lambda *args: None)
    monkeypatch.setattr(pipeline, "fit_model", lambda k, *args, **kwargs: fake_fit_result(k))
    monkeypatch.setattr(
        pipeline, "state_frame", lambda _result: pd.DataFrame({"selected_state": [0]})
    )
    monkeypatch.setattr(
        pipeline,
        "write_medallion",
        lambda *args, **kwargs: (tmp_path, {4: {"estimate_id": "estimate-k4"}}),
    )
    monkeypatch.setattr(pipeline, "write_run_status", lambda *args, **kwargs: None)

    def run(source: SourceSnapshot) -> None:
        pipeline._run_one_date(
            settings,
            source,
            date(2026, 11, 24),
            6,
            4,
            False,
            True,
            feature_policy(),
            "code-hash",
            {"python": "3.15"},
            {"seeds": [1, 2, 3, 4]},
            logging.getLogger("test"),
        )

    run(original)
    run(revised)

    assert identity_inputs[0][4] == identity_inputs[0][5]
    assert identity_inputs[1][4] == identity_inputs[1][5]
    assert identity_inputs[0][4] != identity_inputs[1][4]
    original_ids = original_identity(
        date(2026, 11, 24),
        identity_inputs[0],
        (4, 5),
        feature_policy(),
        "code-hash",
        pipeline.content_sha256({"seeds": [1, 2, 3, 4]}),
        {"python": "3.15"},
    )
    revised_ids = original_identity(
        date(2026, 11, 24),
        identity_inputs[1],
        (4, 5),
        feature_policy(),
        "code-hash",
        pipeline.content_sha256({"seeds": [1, 2, 3, 4]}),
        {"python": "3.15"},
    )
    assert original_ids[4] != revised_ids[4]
    assert original_ids[5] != revised_ids[5]


def test_one_date_resumes_matching_gold_pair_without_refitting(tmp_path, monkeypatch) -> None:
    settings = SimpleNamespace(
        medallion_dir=tmp_path,
        destination=object(),
        destination_schema="regime_engine",
        max_source_age_days=7,
    )
    monkeypatch.setattr(
        pipeline, "_estimate_ids_for_date", lambda *args: {4: "estimate-k4", 5: "estimate-k5"}
    )

    cached_identities = []

    def cached(_root, estimate_id, identity, **kwargs):
        cached_identities.append(identity)
        return {
            "estimate_id": estimate_id,
            "latest_confidence": 0.9,
            "code_sha256": "code-hash",
        }, pd.DataFrame({"selected_state": [0, 1]})

    monkeypatch.setattr(pipeline, "load_existing_estimate", cached)
    monkeypatch.setattr(pipeline, "_register_pinned_estimate", lambda *args: None)
    monkeypatch.setattr(pipeline, "write_run_status", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "write_publication_receipt", lambda *args: None)
    monkeypatch.setattr(pipeline, "publish_models", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        pipeline,
        "fit_model",
        lambda *args, **kwargs: pytest.fail("matching Gold estimates must not refit"),
    )

    result = pipeline._run_one_date(
        settings,
        source_snapshot(),
        date(2026, 11, 24),
        6,
        4,
        False,
        True,
        feature_policy(),
        "code-hash",
        {"python": "3.15"},
        {"seeds": [1, 2, 3, 4]},
        logging.getLogger("test"),
        force_refit=False,
        computation_generation="interrupted-generation",
    )
    assert result["published"] is True
    assert result["cache_hits"] == 2
    assert {identity["computation_generation"] for identity in cached_identities} == {
        "interrupted-generation"
    }


def test_one_date_rejects_too_short_training_history(tmp_path, monkeypatch) -> None:
    settings = SimpleNamespace(medallion_dir=tmp_path, max_source_age_days=7)
    monkeypatch.setattr(pipeline, "load_existing_estimate", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "clear_uncommitted_estimate", lambda *args: None)
    monkeypatch.setattr(
        pipeline,
        "fit_model",
        lambda *args, **kwargs: pytest.fail("short data must be rejected before fitting"),
    )
    monkeypatch.setattr(pipeline, "write_run_status", lambda *args, **kwargs: None)
    result = pipeline._run_one_date(
        settings,
        source_snapshot(count=10),
        date(2026, 11, 24),
        6,
        4,
        False,
        True,
        feature_policy(),
        "code-hash",
        {"python": "3.15"},
        {"seeds": [1]},
        logging.getLogger("test"),
    )
    assert "504 are required" in result["failures"]["4"]


def test_one_date_records_publication_failure_and_reraises(tmp_path, monkeypatch) -> None:
    settings = SimpleNamespace(
        medallion_dir=tmp_path,
        destination=object(),
        destination_schema="regime_engine",
        max_source_age_days=7,
    )
    monkeypatch.setattr(
        pipeline, "_estimate_ids_for_date", lambda *args: {4: "estimate-k4", 5: "estimate-k5"}
    )
    cache_reads: dict[str, int] = {"estimate-k4": 0, "estimate-k5": 0}

    def load_verified(_root, estimate_id, _identity, **kwargs):
        cache_reads[estimate_id] += 1
        if cache_reads[estimate_id] == 1:
            return None
        return {"estimate_id": estimate_id, "code_sha256": "code-hash"}, pd.DataFrame(
            {"selected_state": [0]}
        )

    monkeypatch.setattr(pipeline, "load_existing_estimate", load_verified)
    monkeypatch.setattr(pipeline, "clear_uncommitted_estimate", lambda *args: None)
    monkeypatch.setattr(pipeline, "fit_model", lambda k, *args, **kwargs: fake_fit_result(k))
    monkeypatch.setattr(
        pipeline, "state_frame", lambda result: pd.DataFrame({"selected_state": [0]})
    )
    monkeypatch.setattr(
        pipeline,
        "write_medallion",
        lambda *args, **kwargs: (
            tmp_path,
            {k: {"estimate_id": f"estimate-k{k}"} for k in (4, 5) if k in args[-1]},
        ),
    )
    statuses: list[str] = []
    monkeypatch.setattr(
        pipeline,
        "write_run_status",
        lambda *args, **kwargs: statuses.append(args[5]),
    )
    receipts: list[dict] = []
    monkeypatch.setattr(
        pipeline,
        "write_publication_receipt",
        lambda _root, _run_id, receipt: receipts.append(receipt),
    )
    monkeypatch.setattr(
        pipeline,
        "publish_models",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("database offline")),
    )
    with pytest.raises(RuntimeError, match="database offline"):
        pipeline._run_one_date(
            settings,
            source_snapshot(),
            date(2026, 11, 24),
            6,
            None,
            False,
            True,
            feature_policy(),
            "code-hash",
            {"python": "3.15"},
            {"seeds": [1, 2, 3, 4]},
            logging.getLogger("test"),
        )
    assert statuses[-1] == "publication_failed"
    assert receipts[-1]["status"] == "publication_failed"


def test_backfill_snapshot_is_created_once_and_dry_run_does_not_write(
    tmp_path, monkeypatch
) -> None:
    source = source_snapshot()
    settings = SimpleNamespace(
        medallion_dir=tmp_path,
        source=object(),
        source_schema="macro_loader",
        source_relation="macro_features",
    )
    monkeypatch.setattr(pipeline, "fetch_source_snapshot", lambda *args: source)
    writes: list[str] = []
    monkeypatch.setattr(pipeline, "write_bronze_snapshot", lambda *args: writes.append(args[1]))
    end, loaded, snapshot_id, source_hash = pipeline._load_or_create_backfill_snapshot(
        settings,
        date(2010, 1, 5),
        date(2026, 11, 24),
        ("a", "b"),
        False,
        logging.getLogger("test"),
    )
    assert end == date(2026, 11, 24)
    assert loaded is source
    assert snapshot_id == writes[0]
    assert source_hash == pipeline._source_sha256(source)
    pointer = pipeline._active_snapshot_path(settings)
    assert json.loads(pointer.read_text(encoding="utf-8"))["snapshot_run_id"] == snapshot_id

    pointer.unlink()
    writes.clear()
    dry_end, dry_source, dry_id, _ = pipeline._load_or_create_backfill_snapshot(
        settings,
        date(2010, 1, 5),
        date(2026, 11, 24),
        ("a", "b"),
        True,
        logging.getLogger("test"),
    )
    assert dry_end == end and dry_source is source and dry_id is None
    assert writes == [] and not pointer.exists()


def test_run_compute_fetches_source_and_persists_one_bronze_snapshot(tmp_path, monkeypatch) -> None:
    settings = SimpleNamespace(
        medallion_dir=tmp_path,
        policy_path=tmp_path / "policy.json",
        source=object(),
        source_schema="macro_loader",
        source_relation="macro_features",
        destination=object(),
        destination_schema="regime_engine",
        log_dir=tmp_path / "logs",
    )
    source = source_snapshot(count=10)
    monkeypatch.setattr(pipeline, "load_feature_policy", lambda _path: feature_policy())
    monkeypatch.setattr(pipeline, "fetch_source_snapshot", lambda *args: source)
    bronze: list[tuple] = []
    monkeypatch.setattr(pipeline, "write_bronze_snapshot", lambda *args: bronze.append(args))
    monkeypatch.setattr(pipeline, "_code_sha256", lambda: "code")
    monkeypatch.setattr(pipeline, "_runtime_versions", lambda: {"python": "3.15"})
    monkeypatch.setattr(pipeline, "model_configuration", lambda: {"seeds": [1]})

    def run_one(*args, **kwargs):
        kwargs["before_work"]()
        return {"published": True, "failures": {}}

    monkeypatch.setattr(pipeline, "_run_one_date", run_one)

    result = pipeline.run_compute(settings, date(2026, 11, 24), 6, dry_run=False)
    assert result["published"] is True
    assert len(bronze) == 1


def test_backfill_planning_failures_are_returned_and_next_run_can_advance(
    tmp_path, monkeypatch
) -> None:
    from regime_engine.medallion import write_bronze_snapshot

    settings = SimpleNamespace(
        medallion_dir=tmp_path,
        policy_path=tmp_path / "policy.json",
        source=object(),
        source_schema="macro_loader",
        source_relation="macro_features",
        destination=object(),
        destination_schema="regime_engine",
    )
    initial_source = source_snapshot(count=10)
    initial_source_sha = pipeline._source_sha256(initial_source)
    initial_id = pipeline._snapshot_run_id(
        initial_source_sha, date(2026, 11, 24), initial_source.source_relation
    )
    write_bronze_snapshot(
        tmp_path, initial_id, date(2026, 11, 24), initial_source, initial_source_sha
    )
    original_load_snapshot = pipeline._load_or_create_backfill_snapshot
    monkeypatch.setattr(pipeline, "load_feature_policy", lambda _path: feature_policy())
    monkeypatch.setattr(
        pipeline,
        "_load_or_create_backfill_snapshot",
        lambda *args: (date(2026, 11, 24), initial_source, initial_id, initial_source_sha),
    )
    monkeypatch.setattr(pipeline, "_code_sha256", lambda: "code")
    monkeypatch.setattr(pipeline, "_runtime_versions", lambda: {"python": "3.15"})
    monkeypatch.setattr(pipeline, "model_configuration", lambda: {"seeds": [1]})
    monkeypatch.setattr(
        pipeline,
        "snapshot_as_of",
        lambda *args: (_ for _ in ()).throw(ValueError("source conflict")),
    )
    pointer = pipeline._active_snapshot_path(settings)
    pipeline._write_active_snapshot(
        pointer,
        {
            "snapshot_run_id": initial_id,
            "as_of_date": "2026-11-24",
            "source_sha256": initial_source_sha,
        },
    )
    result = pipeline._run_tuesday_backfill_locked(
        settings,
        date(2026, 11, 24),
        date(2026, 11, 24),
        6,
        logger=logging.getLogger("test"),
    )
    assert result["failed_cutoffs"] == 1
    assert not result["failures"][0]["failures"] == {}
    assert pointer.is_file()
    assert json.loads(pointer.read_text(encoding="utf-8"))["generation_status"] == "failed"

    next_end = date(2026, 12, 1)
    monkeypatch.setattr(pipeline, "_load_or_create_backfill_snapshot", original_load_snapshot)
    requested_cutoffs: list[object] = []
    monkeypatch.setattr(
        pipeline,
        "fetch_source_snapshot",
        lambda *_args: requested_cutoffs.append(next_end) or source_snapshot(),
    )
    resumed_end, _source, resumed_id, _hash = pipeline._load_or_create_backfill_snapshot(
        settings,
        date(2010, 1, 5),
        next_end,
        ("a",),
        False,
        logging.getLogger("test"),
    )
    assert resumed_end == next_end
    assert resumed_id is not None
    assert requested_cutoffs == [next_end]


def test_last_only_skips_verified_date_pair_before_loading_source_or_policy(
    tmp_path, monkeypatch
) -> None:
    import regime_engine.publisher as publisher

    settings = SimpleNamespace(
        medallion_dir=tmp_path,
        destination=object(),
        destination_schema="regime_engine",
    )
    monkeypatch.setattr(publisher, "has_verified_published_pair", lambda *args: True)
    monkeypatch.setattr(pipeline, "_repair_published_run_metadata", lambda *args: None)
    monkeypatch.setattr(
        pipeline, "load_feature_policy", lambda *_: pytest.fail("skip happens before source work")
    )
    result = pipeline._run_tuesday_backfill_locked(
        settings,
        date(2026, 11, 24),
        date(2026, 11, 24),
        1,
        logger=logging.getLogger("test"),
        last_only=True,
    )
    assert result["skipped"] is True
    assert result["already_published_cutoffs"] == 1
    assert result["computation_generation"] is None


def test_last_only_stages_a_fresh_pair_when_equal_content_changes_source(
    tmp_path, monkeypatch
) -> None:
    cutoff = date(2026, 11, 24)
    legacy = source_snapshot(as_of=cutoff)
    raw = replace(legacy, source_relation="macro_loader.raw_features")
    settings = SimpleNamespace(
        medallion_dir=tmp_path,
        policy_path=tmp_path / "policy.json",
        source=object(),
        source_schema="macro_loader",
        source_relation="macro_features",
        destination=object(),
        destination_schema="regime_engine",
        max_source_age_days=7,
    )
    monkeypatch.setattr(pipeline, "load_feature_policy", lambda _path: feature_policy())
    monkeypatch.setattr(pipeline, "_code_sha256", lambda: "code")
    monkeypatch.setattr(pipeline, "model_configuration", lambda: {"seeds": [23]})
    monkeypatch.setattr("regime_engine.publisher.has_verified_published_pair", lambda *args: False)
    monkeypatch.setattr(
        pipeline,
        "fetch_source_snapshot",
        lambda _db, _schema, relation, *_args: raw if relation == "raw_features" else legacy,
    )
    fitted = []

    def fit(k, values, available, *, cpus):
        fitted.append(k)
        result = fake_fit_result(k)
        n_features = values.shape[1]
        result.values = values
        result.available_at = available
        result.predictive_log_likelihood = np.full(len(values), -1.0)
        result.model = SimpleNamespace(
            startprob_=np.full(k, 1 / k),
            transmat_=np.full((k, k), 1 / k),
            means_=np.zeros((k, n_features)),
            covars_=np.repeat(np.eye(n_features)[None, :, :], k, axis=0),
        )
        result.scaler = SimpleNamespace(mean_=np.zeros(n_features), scale_=np.ones(n_features))
        result.native_means = result.model.means_
        result.native_covariances = result.model.covars_
        result.expected_state_share_pct = [100 / k] * k
        result.selected_state_share_pct = [100.0] + [0.0] * (k - 1)
        result.forecasts = pd.DataFrame({"horizon": [1]})
        return result

    monkeypatch.setattr(pipeline, "fit_model", fit)
    publications = []
    monkeypatch.setattr(
        pipeline,
        "publish_models",
        lambda _db, _schema, _cutoff, models, **_kwargs: publications.append(models),
    )

    def run(k):
        result = pipeline.run_tuesday_backfill(
            settings, cutoff, cutoff, 1, selected_k=k, last_only=True
        )
        assert result["failures"] == []
        return result

    legacy_k4 = run(4)
    assert legacy_k4["pending_partner_cutoffs"] == 1
    catalog = tmp_path / "gold" / "_metadata" / "regime_engine"
    (legacy_run_path,) = catalog.glob("run_id=*/run.json")
    legacy_run_contents = legacy_run_path.read_bytes()
    legacy_run = json.loads(legacy_run_contents)

    settings.source_relation = "raw_features"
    raw_k5 = run(5)
    assert raw_k5["bronze_source_sha256"] == legacy_k4["bronze_source_sha256"]
    assert raw_k5["bronze_snapshot_run_id"] != legacy_k4["bronze_snapshot_run_id"]
    assert raw_k5["pending_partner_cutoffs"] == 1
    assert raw_k5["cache_hits"] == 0
    assert publications == []
    assert legacy_run_path.read_bytes() == legacy_run_contents

    raw_k4 = run(4)
    assert raw_k4["newly_published_cutoffs"] == 1
    assert raw_k4["cache_hits"] == 1
    assert fitted == [4, 5, 4]
    (pair,) = publications
    assert set(pair) == {4, 5}
    for k, (summary, _) in pair.items():
        assert summary["source_relation"] == raw.source_relation
        assert summary["bronze_snapshot_run_id"] == raw_k5["bronze_snapshot_run_id"]
        assert summary["estimate_id"] != legacy_run["estimate_ids"][str(k)]
    assert legacy_run_path.read_bytes() == legacy_run_contents
    assert len(list(catalog.glob("run_id=*/run.json"))) == 2
    assert not pipeline._active_snapshot_path(settings).exists()


def test_full_recompute_generation_changes_gold_estimate_ids_but_default_identity_is_stable() -> (
    None
):
    policy = feature_policy()
    common = (
        date(2026, 11, 24),
        {4: "source", 5: "source"},
        (4, 5),
        policy,
        "code",
        "config",
        {"python": "3.15"},
    )
    legacy = pipeline._estimate_ids_for_date(*common)
    full_a = pipeline._estimate_ids_for_date(*common, computation_generation="generation-a")
    full_b = pipeline._estimate_ids_for_date(*common, computation_generation="generation-b")
    assert legacy == pipeline._estimate_ids_for_date(
        *common, source_relation="macro_loader.macro_features"
    )
    assert full_a != full_b
    assert full_a[4] != legacy[4] and full_a[5] != legacy[5]


def test_one_date_dry_run_skips_all_persistence(tmp_path, monkeypatch) -> None:
    settings = SimpleNamespace(medallion_dir=tmp_path, max_source_age_days=7)
    monkeypatch.setattr(
        pipeline,
        "load_existing_estimate",
        lambda *args, **kwargs: pytest.fail("dry run does not read saved Gold estimates"),
    )
    monkeypatch.setattr(pipeline, "fit_model", lambda k, *args, **kwargs: fake_fit_result(k))
    monkeypatch.setattr(
        pipeline,
        "state_frame",
        lambda result: pd.DataFrame({"selected_state": [0]}),
    )
    monkeypatch.setattr(
        pipeline,
        "write_medallion",
        lambda *args, **kwargs: pytest.fail("dry run cannot write Gold"),
    )
    monkeypatch.setattr(
        pipeline,
        "write_run_status",
        lambda *args, **kwargs: pytest.fail("dry run cannot write status"),
    )

    result = pipeline._run_one_date(
        settings,
        source_snapshot(),
        date(2026, 11, 24),
        6,
        4,
        True,
        True,
        feature_policy(),
        "code-hash",
        {"python": "3.15"},
        {"seeds": [1, 2, 3, 4]},
        logging.getLogger("test"),
    )

    assert result["dry_run"] is True
    assert result["models"]["4"]["latest_selected_state"] == 0


def test_source_freshness_rejects_stale_source_unless_allowed() -> None:
    latest = pd.Timestamp("2026-11-01", tz="UTC").to_pydatetime()
    cutoff = pd.Timestamp("2026-11-25", tz="UTC").to_pydatetime()
    with pytest.raises(RuntimeError, match="data is stale"):
        pipeline._check_source_freshness(latest, cutoff, 7, False, 4)
    assert pipeline._check_source_freshness(latest, cutoff, 7, True, 4) == 24


def test_backfill_publishes_cutoff_and_clears_active_snapshot(tmp_path, monkeypatch) -> None:
    settings = SimpleNamespace(
        medallion_dir=tmp_path,
        policy_path=tmp_path / "policy.json",
        source=object(),
        source_schema="macro_loader",
        source_relation="macro_features",
        destination=object(),
        destination_schema="regime_engine",
    )
    source = source_snapshot(features=("a", "b", "c", "d", "e", "f"), count=10)
    monkeypatch.setattr(pipeline, "load_feature_policy", lambda _path: feature_policy())
    monkeypatch.setattr(
        pipeline,
        "_load_or_create_backfill_snapshot",
        lambda *args: (date(2026, 11, 24), source, "bronze-id", "bronze-sha"),
    )
    monkeypatch.setattr(pipeline, "_code_sha256", lambda: "code")
    monkeypatch.setattr(pipeline, "_runtime_versions", lambda: {"python": "3.15"})
    monkeypatch.setattr(pipeline, "model_configuration", lambda: {"seeds": [1]})
    observed = {}

    def run_one(*args, **kwargs):
        observed.update(kwargs)
        return {
            "as_of_date": "2026-11-24",
            "published": True,
            "models": {"4": {"estimate_id": "e4"}, "5": {"estimate_id": "e5"}},
            "failures": {},
            "pending_ks": [],
            "cache_hits": 2,
        }

    monkeypatch.setattr(pipeline, "_run_one_date", run_one)
    pointer = pipeline._active_snapshot_path(settings)
    pipeline._write_active_snapshot(
        pointer,
        {
            "snapshot_run_id": "bronze-id",
            "as_of_date": "2026-11-24",
            "source_sha256": "bronze-sha",
        },
    )

    result = pipeline._run_tuesday_backfill_locked(
        settings,
        date(2026, 11, 24),
        date(2026, 11, 24),
        6,
        logger=logging.getLogger("test"),
    )

    assert result["weekly_cutoffs"] == 1
    assert result["newly_published_cutoffs"] == 1
    assert result["failed_cutoffs"] == 0
    assert observed["force_refit"] is False
    assert not pointer.exists()


def test_backfill_retains_active_snapshot_when_partner_is_pending(tmp_path, monkeypatch) -> None:
    settings = SimpleNamespace(
        medallion_dir=tmp_path,
        policy_path=tmp_path / "policy.json",
        source=object(),
        source_schema="macro_loader",
        source_relation="macro_features",
        destination=object(),
        destination_schema="regime_engine",
    )
    source = source_snapshot(count=10)
    monkeypatch.setattr(pipeline, "load_feature_policy", lambda _path: feature_policy())
    monkeypatch.setattr(
        pipeline,
        "_load_or_create_backfill_snapshot",
        lambda *args: (date(2026, 11, 24), source, "bronze-id", "bronze-sha"),
    )
    monkeypatch.setattr(pipeline, "_code_sha256", lambda: "code")
    monkeypatch.setattr(pipeline, "_runtime_versions", lambda: {"python": "3.15"})
    monkeypatch.setattr(pipeline, "model_configuration", lambda: {"seeds": [1]})
    observed = {}

    def resume_one_date(*args, **kwargs):
        observed.update(kwargs)
        return {
            "as_of_date": "2026-11-24",
            "published": False,
            "models": {"4": {"estimate_id": "e4"}},
            "failures": {},
            "pending_ks": [5],
            "cache_hits": 1,
        }

    monkeypatch.setattr(
        pipeline,
        "_run_one_date",
        resume_one_date,
    )
    pointer = pipeline._active_snapshot_path(settings)
    pipeline._write_active_snapshot(
        pointer,
        {
            "snapshot_run_id": "bronze-id",
            "as_of_date": "2026-11-24",
            "source_sha256": "bronze-sha",
            "completed_ks": [],
            "computation_generation": "interrupted-generation",
            "generation_owner": "4",
            "generation_start_date": "2026-11-24",
            "generation_end_date": "2026-11-24",
            "generation_status": "started",
        },
    )
    result = pipeline._run_tuesday_backfill_locked(
        settings,
        date(2026, 11, 24),
        date(2026, 11, 24),
        6,
        selected_k=4,
        logger=logging.getLogger("test"),
    )
    assert result["pending_partner_cutoffs"] == 1
    assert pointer.is_file()
    metadata = json.loads(pointer.read_text(encoding="utf-8"))
    assert result["computation_generation"] == "interrupted-generation"
    assert metadata["computation_generation"] == result["computation_generation"]
    assert metadata["generation_status"] == "completed"
    assert metadata["generation_owner"] == "4"
    assert metadata["completed_ks"] == [4]
    assert observed["computation_generation"] == "interrupted-generation"
    assert observed["force_refit"] is False


def _retry_fixture(root, *, legacy: bool):
    from regime_engine import medallion

    run_id = "run-pair"
    catalog = root / "gold" / "_metadata" / "regime_engine"
    run_root = catalog / f"run_id={run_id}"
    run_root.mkdir(parents=True)
    day = "2026-11-24"
    estimate_ids = {str(k): f"estimate-k{k}" for k in (4, 5)}
    lineage = {
        "source_sha256_by_k": {"4": "source-k4", "5": "source-k5"},
        "feature_tuple_sha256_by_k": {"4": "tuple-k4", "5": "tuple-k5"},
        "feature_policy_sha256": "policy",
        "code_sha256": "code",
        "model_config_sha256": "model",
    }
    (run_root / "run.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "as_of_date": day,
                "estimate_ids": estimate_ids,
                "source_sha256": "global-source",
                "lineage": lineage,
            }
        ),
        encoding="utf-8",
    )
    timestamps = pd.to_datetime(["2026-11-18", "2026-11-19"], utc=True)
    histories = {}
    paths = {}
    evidence = {}
    for k in (4, 5):
        estimate_id = estimate_ids[str(k)]
        metadata_root = catalog / f"estimate_id={estimate_id}"
        metadata_root.mkdir()
        estimate_root = (
            root
            / "gold"
            / f"dataset_id={estimate_id}"
            / "dataset_type=gold_regime_dataset"
            / "exchange=macro"
            / f"symbol=test_hmm_k{k}"
        )
        estimate_root.mkdir(parents=True)
        history = pd.DataFrame(
            {
                "timestamp_m1": timestamps,
                "feature": [0.1, 0.2],
                "available_at_utc": timestamps + pd.Timedelta(days=1),
                **{
                    f"filtered_probability_state_{state}": [
                        0.7 if state == 0 else (0.3 / (k - 1)),
                        0.8 if state == 1 else (0.2 / (k - 1)),
                    ]
                    for state in range(k)
                },
                "selected_state": [0, 1],
                "confidence": [0.7, 0.8],
                "entropy": [
                    -0.7 * np.log(0.7) - (k - 1) * (0.3 / (k - 1)) * np.log(0.3 / (k - 1)),
                    -0.8 * np.log(0.8) - (k - 1) * (0.2 / (k - 1)) * np.log(0.2 / (k - 1)),
                ],
                "predictive_log_likelihood": [-1.2, -0.7],
            }
        )
        histories[k] = history
        summary = {
            "as_of_date": day,
            "estimate_id": estimate_id,
            "k": k,
            "model_id": f"test_hmm_k{k}",
            "feature_names": ["feature"],
            "observations": len(history),
            "source_sha256": f"source-k{k}" if legacy else "global-source",
            "feature_tuple_sha256": f"tuple-k{k}",
            "feature_policy_sha256": "policy",
            "code_sha256": "code",
            "model_config_sha256": "model",
        }
        inference_version = (
            "filtered-state-timeline.v1" if legacy else medallion.INFERENCE_SCHEMA_VERSION
        )
        artifact = estimate_root / "inference.parquet"
        if legacy:
            history.to_parquet(artifact, index=False)
        else:
            summary["inference"] = medallion.inference_history(history)
            summary["inference_sha256"] = summary["inference"]["sha256"]
            medallion._atomic_parquet(artifact, medallion._inference_summary(history))
        paths[k] = artifact

        parameters = estimate_root / "parameters.parquet"
        pd.DataFrame([summary]).to_parquet(parameters, index=False)
        summary_json = estimate_root / "parameters.json"
        summary_json.write_text(json.dumps(summary), encoding="utf-8")
        forecast = estimate_root / "forecast"
        forecast.write_bytes(b"forecast fixture")
        model = estimate_root / "model"
        model.write_bytes(b"model fixture")
        records = []
        for role, path, version, row_count in (
            ("inference_summary", artifact, inference_version, len(history) if legacy else 1),
            ("forecast", forecast, "forecast.v1", 1),
            ("serialized_model", model, "model.v1", 1),
            ("model_parameters", parameters, "parameters.v1", 1),
            ("model_parameters_json", summary_json, "parameters-json.v1", 1),
        ):
            legacy_role = "state_timeline" if role == "inference_summary" else role
            record = {
                "run_id": run_id,
                "k": k,
                "estimate_id": estimate_id,
                "record_type": legacy_role if legacy else "summary",
                "source_sha256": "global-source",
                "feature_tuple_sha256": f"tuple-k{k}",
                "path": path.relative_to(root).as_posix(),
                "sha256": medallion.sha256_file(path),
                "size_bytes": path.stat().st_size,
                "schema_version": version,
                "row_count": row_count,
            }
            if not legacy:
                record["artifact_type"] = role
            records.append(record)
        manifest = metadata_root / "manifest.parquet"
        pd.DataFrame.from_records(records).to_parquet(manifest, index=False)
        evidence[manifest] = manifest.read_bytes()
        evidence[artifact] = artifact.read_bytes()
    return run_root, histories, paths, evidence


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("catalog_contents", ["corrupt", "stale", "missing"])
def test_retry_reconciles_verified_pair_and_preserves_evidence(
    tmp_path, monkeypatch, legacy, catalog_contents
) -> None:
    run_root, history, paths, evidence = _retry_fixture(tmp_path, legacy=legacy)
    catalog_path = run_root / "manifest.parquet"
    if catalog_contents == "corrupt":
        catalog_path.write_bytes(b"damaged catalog")
    elif catalog_contents == "stale":
        pd.DataFrame([{"estimate_id": "stale"}]).to_parquet(catalog_path, index=False)
    old_catalog = catalog_path.read_bytes() if catalog_path.exists() else None
    old_metadata = (run_root / "run.json").read_bytes()
    old_receipt = b'{"status":"published","rows_per_table":{"4":3,"5":3}}'
    (run_root / "publication.json").write_bytes(old_receipt)
    settings = SimpleNamespace(
        medallion_dir=tmp_path, destination=object(), destination_schema="regime_engine"
    )
    published = []

    def publish(_settings, _schema, _day, models, **kwargs):
        catalog = pd.read_parquet(catalog_path)
        for k, (summary, inference) in models.items():
            assert summary["source_sha256"] == (f"source-k{k}" if legacy else "global-source")
            reference = medallion.estimate_manifest_reference(tmp_path, f"estimate-k{k}")
            for key, value in reference.items():
                assert summary[key] == value
                assert set(catalog.loc[catalog["k"] == k, key]) == {value}
            pd.testing.assert_frame_equal(inference, history[k])
        published.append(models)

    monkeypatch.setattr(pipeline, "publish_models", publish)
    result = pipeline.retry_publication(settings, "run-pair")
    assert result["published"] is True
    assert len(published) == 1
    receipt = json.loads((run_root / "publication.json").read_text())
    assert receipt["rows_per_table"] == {"4": 1, "5": 1}
    catalog = pd.read_parquet(catalog_path)
    assert set(catalog["record_type"]) == (
        {
            "state_timeline",
            "forecast",
            "serialized_model",
            "model_parameters",
            "model_parameters_json",
        }
        if legacy
        else {"summary"}
    )
    assert set(catalog["source_sha256"]) == {"global-source"}
    for record in catalog.loc[catalog["artifact_type"] == "inference_summary"].to_dict("records"):
        output = tmp_path / record["path"]
        assert output == paths[record["k"]]
        assert len(pd.read_parquet(output)) == record["row_count"]
        assert record["schema_version"] == (
            "filtered-state-timeline.v1" if legacy else "regime-inference-summary.v1"
        )
    for path, data in evidence.items():
        assert path.read_bytes() == data
    archive_root = medallion._external_archive_root(tmp_path) / "files"
    archived = list(archive_root.glob("gold/_metadata/regime_engine/run_id=run-pair/*.parquet"))
    assert len(archived) == int(old_catalog is not None)
    if old_catalog is not None:
        assert archived[0].read_bytes() == old_catalog
    assert [p.read_bytes() for p in (run_root / "run-history").glob("*.json")] == [old_metadata]
    assert [p.read_bytes() for p in (run_root / "publication-history").glob("*.json")] == [
        old_receipt
    ]


@pytest.mark.parametrize(
    "problem",
    [
        "artifact",
        "manifest_source",
        "summary_source",
        "relabel",
        "missing_probability",
        "path_escape",
    ],
)
def test_retry_fails_closed_without_verified_history(tmp_path, monkeypatch, problem) -> None:
    run_root, _, paths, _ = _retry_fixture(tmp_path, legacy=True)
    catalog_path = run_root / "manifest.parquet"
    catalog_path.write_bytes(b"preserve this catalog")
    manifest_path = (
        tmp_path / "gold/_metadata/regime_engine/estimate_id=estimate-k5/manifest.parquet"
    )
    if problem == "artifact":
        paths[5].write_bytes(b"tampered")
    elif problem == "missing_probability":
        history = pd.read_parquet(paths[5]).drop(columns="filtered_probability_state_4")
        history.to_parquet(paths[5], index=False)
        manifest = pd.read_parquet(manifest_path)
        manifest.loc[manifest.path == paths[5].relative_to(tmp_path).as_posix(), "sha256"] = (
            medallion.sha256_file(paths[5])
        )
        manifest.loc[manifest.path == paths[5].relative_to(tmp_path).as_posix(), "size_bytes"] = (
            paths[5].stat().st_size
        )
        manifest.to_parquet(manifest_path, index=False)
    elif problem == "path_escape":
        manifest = pd.read_parquet(manifest_path)
        manifest.loc[manifest.path == paths[5].relative_to(tmp_path).as_posix(), "path"] = (
            "gold/dataset_id=outside/inference.parquet"
        )
        manifest.to_parquet(manifest_path, index=False)
    elif problem == "summary_source":
        run_path = run_root / "run.json"
        run = json.loads(run_path.read_text())
        run["lineage"]["source_sha256_by_k"]["5"] = "incorrect-per-k"
        run_path.write_text(json.dumps(run))
    else:
        manifest = pd.read_parquet(manifest_path)
        if problem == "manifest_source":
            manifest["source_sha256"] = "source-k5"
        else:
            manifest["artifact_type"] = manifest["record_type"].replace(
                {"state_timeline": "inference_summary"}
            )
            manifest["record_type"] = "summary"
        manifest.to_parquet(manifest_path, index=False)
    monkeypatch.setattr(
        pipeline,
        "publish_models",
        lambda *args, **kwargs: pytest.fail("must fail before publication"),
    )
    settings = SimpleNamespace(medallion_dir=tmp_path)
    with pytest.raises(
        RuntimeError,
        match="checksum mismatch|identity mismatch|mislabeled|incomplete|escapes its estimate",
    ):
        pipeline.retry_publication(settings, "run-pair")
    assert catalog_path.read_bytes() == b"preserve this catalog"
    assert not (run_root / "publication.json").exists()


@pytest.mark.parametrize(
    "problem", [None, "manifest_source", "lineage_source", "missing_lineage", "parameter_schema"]
)
def test_retry_after_gold_migration_verifies_both_source_hashes(
    tmp_path, monkeypatch, problem
) -> None:
    run_root, history, _, _ = _retry_fixture(tmp_path, legacy=True)
    migrate_gold_summaries(tmp_path)
    manifest_path = (
        tmp_path / "gold/_metadata/regime_engine/estimate_id=estimate-k5/manifest.parquet"
    )
    if problem in {"manifest_source", "parameter_schema"}:
        manifest = pd.read_parquet(manifest_path)
        if problem == "manifest_source":
            manifest["source_sha256"] = "source-k5"
        else:
            manifest.loc[manifest["artifact_type"] == "model_parameters_json", "schema_version"] = (
                "regime-model-summary-json.v1"
            )
        manifest.to_parquet(manifest_path, index=False)
    elif problem in {"lineage_source", "missing_lineage"}:
        run_path = run_root / "run.json"
        run = json.loads(run_path.read_text())
        run["lineage"]["source_sha256_by_k"].pop("5")
        if problem == "lineage_source":
            run["lineage"]["source_sha256_by_k"]["5"] = "incorrect-per-k"
        run_path.write_text(json.dumps(run))

    settings = SimpleNamespace(
        medallion_dir=tmp_path, destination=object(), destination_schema="regime_engine"
    )
    published = []
    monkeypatch.setattr(
        pipeline, "publish_models", lambda *args, **kwargs: published.append(args[3])
    )
    if problem:
        before = (run_root / "manifest.parquet").read_bytes()
        with pytest.raises(RuntimeError, match="identity mismatch for source_sha256"):
            pipeline.retry_publication(settings, "run-pair")
        assert not published
        assert (run_root / "manifest.parquet").read_bytes() == before
    else:
        for _ in range(2):
            assert pipeline.retry_publication(settings, "run-pair")["published"]
        assert len(published) == 2
        for models in published:
            assert set(models) == {4, 5}
            for k, (summary, inference) in models.items():
                assert summary["source_sha256"] == f"source-k{k}"
                reference = medallion.estimate_manifest_reference(tmp_path, f"estimate-k{k}")
                assert (
                    summary["gold_estimate_manifest_sha256"]
                    == reference["gold_estimate_manifest_sha256"]
                )
                pd.testing.assert_frame_equal(inference, history[k])


def test_registration_uses_only_the_current_run_and_estimate_catalogs(tmp_path) -> None:
    run_root, _, _, _ = _retry_fixture(tmp_path, legacy=False)
    unrelated = run_root.with_name("run_id=unrelated") / "manifest.parquet"
    unrelated.parent.mkdir()
    unrelated.write_bytes(b"unreadable unrelated catalog")

    for k in (4, 5):
        medallion.register_estimate_in_run(tmp_path, "run-pair", f"estimate-k{k}")
    manifest = pd.read_parquet(run_root / "manifest.parquet")
    assert set(manifest["estimate_id"]) == {"estimate-k4", "estimate-k5"}
    assert unrelated.read_bytes() == b"unreadable unrelated catalog"


def test_source_snapshot_hash_is_independent_of_row_order() -> None:
    source = source_snapshot(features=("a", "b"), count=20)
    permuted = source.long.sample(frac=1, random_state=17).reset_index(drop=True)
    other = SourceSnapshot(
        long=permuted,
        cutoff_exclusive=source.cutoff_exclusive,
        fetched_rows=source.fetched_rows,
        latest_available_at=source.latest_available_at,
    )
    assert pipeline._source_sha256(source) == pipeline._source_sha256(other)


def test_migrate_all_gold_estimates_to_summary_only_is_lossless_and_repeatable(
    tmp_path, monkeypatch
) -> None:
    run_root, histories, paths, _ = _retry_fixture(tmp_path, legacy=True)
    receipt_path = run_root / "publication.json"
    legacy_receipt = b'{"status":"published","rows_per_table":{"4":3,"5":3}}'
    receipt_path.write_bytes(legacy_receipt)
    original_timeline_hashes = {k: medallion.sha256_file(path) for k, path in paths.items()}
    # Include another run referencing the same estimates to detect per-run scans.
    second_run = run_root.with_name("run_id=second")
    second_run.mkdir()
    (second_run / "run.json").write_bytes((run_root / "run.json").read_bytes())
    cleanup_calls = []
    cleanup = medallion._cleanup_unreferenced_legacy_gold_artifacts

    def count_cleanup(root):
        cleanup_calls.append(root)
        cleanup(root)

    monkeypatch.setattr(medallion, "_cleanup_unreferenced_legacy_gold_artifacts", count_cleanup)

    first = migrate_gold_summaries(tmp_path)

    assert first == {"estimates": 2, "converted_estimates": 2, "run_catalogs": 2}
    assert cleanup_calls == [tmp_path]
    for k in (4, 5):
        estimate_id = f"estimate-k{k}"
        loaded = medallion.load_existing_estimate(
            tmp_path, estimate_id, {"estimate_id": estimate_id}
        )
        assert loaded is not None
        summary, inference = loaded
        pd.testing.assert_frame_equal(inference, histories[k])
        assert summary["inference"]["observations"]
        manifest = pd.read_parquet(
            tmp_path
            / "gold/_metadata/regime_engine"
            / f"estimate_id={estimate_id}/manifest.parquet"
        )
        assert set(manifest["record_type"]) == {"summary"}
        assert "state_timeline" not in set(manifest["schema_version"])
        assert not paths[k].exists()
        archive = medallion._external_archive_root(tmp_path) / "files"
        assert list(archive.rglob(f"{original_timeline_hashes[k]}.parquet"))
    run_manifest = pd.read_parquet(run_root / "manifest.parquet")
    assert set(run_manifest["record_type"]) == {"summary"}

    second = migrate_gold_summaries(tmp_path)
    assert second == {"estimates": 2, "converted_estimates": 0, "run_catalogs": 0}
    assert cleanup_calls == [tmp_path, tmp_path]
    assert receipt_path.read_bytes() == legacy_receipt
