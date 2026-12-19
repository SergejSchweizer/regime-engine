from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import psycopg
import pytest
from test_medallion_coverage import _result
from test_publisher import _Database, _settings, _table_from_query

from regime_engine import medallion, pipeline, publisher
from regime_engine.config import get_settings
from regime_engine.dates import exclusive_cutoff
from regime_engine.policy import canonical_json, load_feature_policy
from regime_engine.source import SourceSnapshot, pivot_complete_features, snapshot_as_of

ANCHOR = date(2026, 1, 13)
CUTOFF = date(2026, 1, 20)
NEXT = date(2026, 1, 27)
KS = (4, 5)


def _deterministic_fit(k, values, available, *, cpus):
    assert cpus == 1
    base = _result(values)
    dimensions = len(values.columns)
    order = [2, 0, 1, *range(3, k)] if values.index[-1].date() > ANCHOR else range(k)
    means = np.repeat((np.asarray(order) * 10.0)[:, None], dimensions, axis=1)
    covariances = np.tile(np.eye(dimensions), (k, 1, 1))
    probabilities = np.full(k, 0.2 / (k - 1))
    probabilities[1] = 0.8
    model = SimpleNamespace(
        startprob_=probabilities,
        transmat_=np.roll(np.eye(k), 1, axis=1),
        means_=means,
        covars_=covariances,
    )
    return replace(
        base,
        model=model,
        available_at=available,
        native_means=means,
        native_covariances=covariances,
        filtered_probabilities=np.tile(probabilities, (len(values), 1)),
        expected_state_share_pct=(100 * probabilities).tolist(),
        selected_state_share_pct=[0.0, 100.0] + [0.0] * (k - 2),
        forecasts=pd.DataFrame(
            {"horizon_observations": [1], "state_probabilities": [probabilities]}
        ),
    )


@pytest.fixture
def workflow(tmp_path, monkeypatch):
    settings = replace(
        get_settings(),
        medallion_dir=tmp_path / "lake",
        destination=_settings(tmp_path),
        identity_policy_path=tmp_path / "policy.json",
    )
    feature_policy = load_feature_policy(settings.policy_path)
    features = sorted(
        {name for item in feature_policy.feature_sets.values() for name in item.features}
    )
    frame = pd.DataFrame.from_records(
        (
            (timestamp, timestamp + pd.Timedelta(days=1), feature, float(index))
            for index, timestamp in enumerate(
                pd.date_range("2024-01-01", NEXT.isoformat(), tz="UTC")
            )
            for feature in features
        ),
        columns=["timestamp_m1", "available_at_utc", "feature_name", "value"],
    )
    full = SourceSnapshot(
        frame,
        exclusive_cutoff(NEXT),
        len(frame),
        frame["available_at_utc"].max().to_pydatetime(),
        source_relation=f"{settings.source_schema}.{settings.source_relation}",
    )
    fits = []
    fetches = []

    def fetch(*args):
        cutoff = args[-1]
        fetches.append(cutoff)
        return snapshot_as_of(full, cutoff)

    def fit(k, values, available, **options):
        fits.append(k)
        return _deterministic_fit(k, values, available, **options)

    db = _Database()
    db.outage = False

    def connect(**options):
        if db.outage:
            raise psycopg.OperationalError("synthetic credential marker")
        connection = db.connect(**options)

        def execute(query, params):
            row = db.rows[_table_from_query(query)].get(params[0])
            return SimpleNamespace(fetchall=lambda: [(json.dumps(row[0]), row[1])] if row else [])

        connection.execute = execute
        return connection

    monkeypatch.setattr(pipeline, "fit_model", fit)
    monkeypatch.setattr(pipeline, "fetch_source_snapshot", fetch)
    monkeypatch.setattr(pipeline, "_code_sha256", lambda: "test-code")
    monkeypatch.setattr(publisher.psycopg, "connect", connect)
    anchor_snapshot = snapshot_as_of(full, exclusive_cutoff(ANCHOR))
    anchor_ids = {k: f"anchor-k{k}" for k in KS}
    anchor_models = {}
    for k, feature_set in feature_policy.feature_sets.items():
        values, available = pivot_complete_features(anchor_snapshot, feature_set.features)
        anchor_models[k] = (
            feature_set.model_id,
            feature_set.features,
            feature_set.feature_tuple_sha256,
            _deterministic_fit(k, values, available, cpus=1),
        )
    _, anchors = medallion.write_medallion(
        settings.medallion_dir,
        "test-anchors",
        ANCHOR,
        anchor_snapshot,
        feature_policy.source_sha256,
        pipeline._source_sha256(anchor_snapshot),
        "test-code",
        anchor_ids,
        {},
        anchor_models,
        persist_bronze=False,
    )

    def epoch(k, *, effective=CUTOFF, policy_id="test-first", reference=None):
        anchor = anchors[k] if reference is None else reference
        reference_time = exclusive_cutoff(date.fromisoformat(anchor["as_of_date"]))
        return {
            "k": k,
            "namespace": f"k{k}",
            "policy_id": policy_id,
            "effective_cutoff_utc": exclusive_cutoff(effective).isoformat(),
            "reference": {
                "estimate_id": anchor["estimate_id"],
                "manifest_sha256": anchor["gold_estimate_manifest_sha256"],
                "cutoff_utc": reference_time.isoformat(),
                "available_at_utc": (reference_time + timedelta(hours=1)).isoformat(),
                "features": anchor["feature_names"],
                "feature_tuple_sha256": anchor["feature_tuple_sha256"],
            },
            "reviewed_at_utc": (reference_time + timedelta(hours=2)).isoformat(),
            "approved_at_utc": (reference_time + timedelta(hours=3)).isoformat(),
            "matching_thresholds": {"distance": 0.7, "ambiguity_margin": 0.05},
            "identities": [
                {
                    "stable_id": f"test_state_{i}",
                    "label": f"Test state {i}",
                    "feature_profile": f"Synthetic mean for state {i}.",
                }
                for i in range(k)
            ],
        }

    def install(*epochs):
        path = settings.identity_policy_path
        raw = canonical_json({"schema_version": "regime-identity-policy.v1", "epochs": epochs})
        path.write_bytes(raw)
        path.with_suffix(".sha256").write_text(hashlib.sha256(raw).hexdigest(), encoding="utf-8")

    def latest(k=None, current=settings):
        return pipeline.run_tuesday_backfill(
            current, CUTOFF, CUTOFF, 1, selected_k=k, last_only=True
        )

    return SimpleNamespace(
        settings=settings,
        disabled=replace(settings, identity_policy_path=None),
        db=db,
        fits=fits,
        fetches=fetches,
        latest=latest,
        epoch=epoch,
        install=install,
        full=full,
    )


def _run_catalog(root: Path, cutoff: date) -> dict:
    records = [
        json.loads(path.read_bytes())
        for path in (root / "gold/_metadata/regime_engine").glob("run_id=*/run.json")
    ]
    [record] = [record for record in records if record["as_of_date"] == cutoff.isoformat()]
    return record


@pytest.mark.parametrize("order", [(4, 5), (5, 4)])
@pytest.mark.parametrize("active_ks", [(), (4,), KS])
def test_separate_jobs_share_one_run_and_skip_without_source(workflow, order, active_ks):
    w = workflow
    w.install(*(w.epoch(k) for k in active_ks))
    settings = w.settings if active_ks else w.disabled
    assert w.latest(order[0], settings)["pending_partner_cutoffs"] == 1
    assert w.db.commits == 0
    assert w.latest(order[1], settings)["newly_published_cutoffs"] == 1
    assert w.fits == list(order)
    assert len(w.fetches) == 1
    record = _run_catalog(settings.medallion_dir, CUTOFF)
    assert record["completed_ks"] == [4, 5]
    assert record["images_created"] is False
    assert set(record["estimate_ids"]) == {"4", "5"}
    digests = []
    for k in KS:
        payload = w.db.rows[f"k{k}"][CUTOFF][0]
        if active_ks:
            identity = payload["state_identity"]
            if k in active_ks:
                assert identity["latest_selected_stable_id"] == "test_state_0"
                digests.append(identity["policy"]["effective_digest"])
            else:
                assert all(s["status"] == "no_applicable_policy" for s in identity["states"])
                digests.append(None)
        else:
            assert "state_identity" not in payload
    assert record["lineage"].get(pipeline.IDENTITY_PAIR_KEY) == (digests if active_ks else None)
    assert w.latest(current=settings)["skipped"] is True
    assert w.fits == list(order)
    assert len(w.fetches) == 1


def test_replaced_policy_blocks_annotated_pair_until_original_is_restored(workflow):
    w = workflow
    assert w.latest(current=w.disabled)["newly_published_cutoffs"] == 1
    legacy = _run_catalog(w.settings.medallion_dir, CUTOFF)
    w.install(w.epoch(4), w.epoch(5))
    with pytest.raises(RuntimeError, match="effective state identity policies"):
        pipeline.retry_publication(w.settings, legacy["run_id"])
    assert w.latest()["newly_published_cutoffs"] == 1
    active = {k: w.db.rows[f"k{k}"][CUTOFF][0]["gold_estimate_manifest_path"] for k in KS}
    records = (w.settings.medallion_dir / "gold/_metadata/regime_engine").glob("run_id=*/run.json")
    old_run = next(
        record["run_id"]
        for record in (json.loads(path.read_bytes()) for path in records)
        if all(record["estimate_ids"][str(k)] in active[k] for k in KS)
    )
    policy_path = w.settings.identity_policy_path
    original_policy = policy_path.read_bytes()
    original_checksum = policy_path.with_suffix(".sha256").read_bytes()
    w.install(w.epoch(4), w.epoch(5, policy_id="test-revised"))
    # The prior epoch is required to authenticate the existing overlay. Its
    # digest does not contain enough information to reconstruct the policy.
    with pytest.raises(publisher.PinnedIdentityPolicyUnavailable, match="K=5"):
        w.latest()
    assert w.fits == [4, 5] * 2 and len(w.fetches) == 2 and w.db.commits == 2
    assert {k: w.db.rows[f"k{k}"][CUTOFF][0]["gold_estimate_manifest_path"] for k in KS} == active
    with pytest.raises(RuntimeError, match="effective state identity policies"):
        pipeline.retry_publication(w.settings, old_run)
    policy_path.write_bytes(original_policy)
    policy_path.with_suffix(".sha256").write_bytes(original_checksum)
    assert w.latest()["skipped"] is True


def test_removed_policy_blocks_replacing_or_skipping_annotated_pair(workflow):
    w = workflow
    w.install(w.epoch(4), w.epoch(5))
    assert w.latest()["newly_published_cutoffs"] == 1
    active = _run_catalog(w.settings.medallion_dir, CUTOFF)
    w.install(w.epoch(4, effective=NEXT))
    with pytest.raises(RuntimeError, match="effective state identity policies"):
        pipeline.retry_publication(w.settings, active["run_id"])
    with pytest.raises(publisher.PinnedIdentityPolicyUnavailable):
        w.latest()
    with pytest.raises(publisher.PinnedIdentityPolicyUnavailable):
        w.latest(current=w.disabled)
    assert w.fits == [4, 5] and len(w.fetches) == 1 and w.db.commits == 1


def test_registry_checksum_failure_precedes_source_and_fit(workflow):
    w = workflow
    w.install(w.epoch(4), w.epoch(5))
    w.settings.identity_policy_path.write_bytes(b"{}")
    with pytest.raises(ValueError, match="identity policy file checksum"):
        w.latest()
    assert not w.fetches and not w.fits and w.db.commits == 0


def test_outage_and_rollback_leave_gold_retriable(workflow, caplog):
    w = workflow
    w.install(w.epoch(4), w.epoch(5))
    w.db.outage = True
    assert w.latest(5)["pending_partner_cutoffs"] == 1
    assert w.latest(4)["failed_cutoffs"] == 1
    assert w.fits == [5, 4]
    assert "synthetic credential marker" not in caplog.text
    root = w.settings.medallion_dir
    run = _run_catalog(root, CUTOFF)
    assert run["status"] == "publication_failed"
    assert "synthetic credential marker" not in str(run)
    w.db.outage = False
    w.db.fail_table = "k5"
    with pytest.raises(RuntimeError, match="injected insert failure"):
        pipeline.retry_publication(w.settings, run["run_id"])
    assert w.db.rollbacks == 1 and w.db.commits == 0
    assert all(not rows for rows in w.db.rows.values())
    w.db.fail_table = None
    assert pipeline.retry_publication(w.settings, run["run_id"])["published"] is True
    assert w.db.commits == 1
    assert w.fits == [5, 4]
    assert len(w.fetches) == 1


def test_new_epoch_between_partner_jobs_keeps_new_staging_reusable(workflow):
    w = workflow
    w.install(w.epoch(4), w.epoch(5))
    assert w.latest(4)["pending_partner_cutoffs"] == 1
    w.install(w.epoch(4), w.epoch(5, policy_id="test-revised"))
    assert w.latest(5)["pending_partner_cutoffs"] == 1
    assert w.db.commits == 0
    assert w.latest(4)["newly_published_cutoffs"] == 1
    assert w.fits == [4, 5, 4]
    assert len(w.fetches) == 1


def test_future_epoch_and_inputs_preserve_earlier_run(workflow, monkeypatch):
    w = workflow
    w.install(w.epoch(4), w.epoch(5))
    first = pipeline.run_compute(w.settings, CUTOFF, 1)
    earlier = w.db.rows["k4"][CUTOFF][0]["state_identity"]
    w.install(w.epoch(4), w.epoch(5), w.epoch(4, effective=NEXT, policy_id="test-future"))
    monkeypatch.setattr(pipeline, "fetch_source_snapshot", lambda *args: w.full)
    later = pipeline.run_compute(w.settings, NEXT, 1)
    replay = pipeline.run_compute(w.settings, CUTOFF, 1)
    assert first["published"] and later["published"] and replay["published"]
    assert replay["run_id"] == first["run_id"]
    assert replay["cache_hits"] == 2 and w.fits == [4, 5, 4, 5]
    assert earlier == w.db.rows["k4"][CUTOFF][0]["state_identity"]
    assert w.db.rows["k4"][NEXT][0]["state_identity"]["policy"]["policy_id"] == "test-future"


def test_concurrent_jobs_serialize_policy_and_gold(workflow, monkeypatch):
    w = workflow
    w.install(w.epoch(4), w.epoch(5))
    original = pipeline._load_identity_resolver
    active = False

    def load(*args):
        nonlocal active
        assert not active
        active = True
        try:
            return original(*args)
        finally:
            active = False

    monkeypatch.setattr(pipeline, "_load_identity_resolver", load)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(w.latest, (4, 5)))
    assert sorted(w.fits) == [4, 5]
    assert len(w.fetches) == 1 and w.db.commits == 1
    assert sum(r["pending_partner_cutoffs"] for r in results) == 1
    assert sum(r["newly_published_cutoffs"] for r in results) == 1


def test_out_of_order_backfills_keep_each_dates_partner_and_source(workflow):
    w = workflow
    w.install(w.epoch(4), w.epoch(5), w.epoch(4, effective=NEXT, policy_id="test-future"))

    def backfill(day, k):
        return pipeline.run_tuesday_backfill(w.settings, day, day, 1, selected_k=k)

    assert backfill(NEXT, 4)["pending_partner_cutoffs"] == 1
    assert backfill(CUTOFF, 5)["pending_partner_cutoffs"] == 1
    assert backfill(NEXT, 5)["newly_published_cutoffs"] == 1
    assert backfill(CUTOFF, 4)["newly_published_cutoffs"] == 1
    assert w.fits == [4, 5, 5, 4]
    assert w.fetches == [exclusive_cutoff(NEXT), exclusive_cutoff(CUTOFF)]
    assert w.db.rows["k4"][CUTOFF][0]["state_identity"]["policy"]["policy_id"] == "test-first"
    assert w.db.rows["k4"][NEXT][0]["state_identity"]["policy"]["policy_id"] == "test-future"


def test_labeled_estimates_can_be_new_anchors_and_compared(workflow):
    w = workflow
    first_epochs = [w.epoch(k) for k in KS]
    w.install(*first_epochs)
    first = pipeline.run_compute(w.settings, CUTOFF, 1)
    first_ids = {k: first["models"][str(k)]["estimate_id"] for k in KS}
    references = {
        k: medallion.load_verified_model_estimate(
            w.settings.medallion_dir, first_ids[k], {"estimate_id": first_ids[k]}
        )[0]
        for k in KS
    }
    new_epochs = [
        w.epoch(k, effective=NEXT, policy_id="test-second", reference=references[k]) for k in KS
    ]
    w.install(*first_epochs, *new_epochs)
    later = pipeline.run_compute(w.settings, NEXT, 1)
    assert later["published"]
    for k in KS:
        identity = w.db.rows[f"k{k}"][NEXT][0]["state_identity"]
        assert identity["reference"]["estimate_id"] == first_ids[k]
        assert identity["policy"]["policy_id"] == "test-second"
        current_id = later["models"][str(k)]["estimate_id"]
        comparison = pipeline.compare_estimates(w.settings, current_id, first_ids[k])
        assert len(comparison["current_states"]) == k


@pytest.mark.parametrize("tampered_key", ["generation", "partner"])
def test_retry_rejects_mixed_generations_and_partner_ids(workflow, tampered_key):
    w = workflow
    scheduled = pipeline.run_compute(w.disabled, CUTOFF, 1)
    full = pipeline.run_tuesday_backfill(w.disabled, CUTOFF, CUTOFF, 1)
    assert full["newly_published_cutoffs"] == 1
    root = w.settings.medallion_dir / "gold/_metadata/regime_engine"
    path = root / f"run_id={scheduled['run_id']}" / "run.json"
    record = json.loads(path.read_text())
    other = next(
        json.loads(p.read_text())
        for p in root.glob("run_id=*/run.json")
        if json.loads(p.read_text())["run_id"] != scheduled["run_id"]
    )
    record["estimate_ids"]["5"] = other["estimate_ids"]["5"]
    record["lineage"]["estimate_ids"] = record["estimate_ids"]
    if tampered_key == "partner":
        # Removing the generation field exercises the independent partner check.
        record["lineage"].pop("computation_generation")
    path.write_text(json.dumps(record))
    commits = w.db.commits
    with pytest.raises(RuntimeError, match="computation_generation|partner IDs"):
        pipeline.retry_publication(w.disabled, scheduled["run_id"])
    assert w.db.commits == commits


def test_receipt_failure_after_commit_is_repaired_by_source_free_skip(workflow, monkeypatch):
    w = workflow
    w.install(w.epoch(4), w.epoch(5))
    write_receipt = pipeline.write_publication_receipt
    failed = False

    def fail_once(*args, **kwargs):
        nonlocal failed
        if not failed:
            failed = True
            raise OSError("injected receipt failure")
        return write_receipt(*args, **kwargs)

    monkeypatch.setattr(pipeline, "write_publication_receipt", fail_once)
    assert w.latest()["failed_cutoffs"] == 1
    assert w.db.commits == 1
    record = _run_catalog(w.settings.medallion_dir, CUTOFF)
    assert record["status"] == "publication_failed"
    assert w.latest()["skipped"] is True
    record = _run_catalog(w.settings.medallion_dir, CUTOFF)
    assert record["status"] == "published"
    receipt = json.loads(
        (
            w.settings.medallion_dir
            / "gold/_metadata/regime_engine"
            / f"run_id={record['run_id']}"
            / "publication.json"
        ).read_text()
    )
    assert receipt["status"] == "published"
    assert receipt["estimate_ids"] == record["estimate_ids"]
    assert w.db.commits == 1 and len(w.fetches) == 1 and w.fits == [4, 5]


@pytest.mark.parametrize("full_backfill", [False, True])
def test_skip_surfaces_generation_mismatch_after_receipt_failure(
    workflow, monkeypatch, full_backfill
):
    w = workflow
    w.install(w.epoch(4), w.epoch(5))
    write_receipt = pipeline.write_publication_receipt
    failed = False

    def fail_once(*args, **kwargs):
        nonlocal failed
        if not failed:
            failed = True
            raise OSError("injected receipt failure")
        return write_receipt(*args, **kwargs)

    monkeypatch.setattr(pipeline, "write_publication_receipt", fail_once)
    if full_backfill:
        initial = pipeline.run_tuesday_backfill(w.settings, CUTOFF, CUTOFF, 1)
    else:
        initial = w.latest()
    assert initial["failed_cutoffs"] == 1 and w.db.commits == 1
    record = _run_catalog(w.settings.medallion_dir, CUTOFF)
    path = (
        w.settings.medallion_dir
        / "gold/_metadata/regime_engine"
        / f"run_id={record['run_id']}"
        / "run.json"
    )
    generation = record["lineage"]["computation_generation"]
    assert (generation is not None) == full_backfill
    record["lineage"]["computation_generation"] = None if full_backfill else "incorrect"
    path.write_text(json.dumps(record))
    with pytest.raises(RuntimeError, match="inconsistent computation_generation"):
        w.latest()
    assert json.loads(path.read_text())["status"] == "publication_failed"
    assert w.db.commits == 1 and w.fits == [4, 5]


@pytest.mark.parametrize("k", [4, 5])
@pytest.mark.parametrize("actual", ["other-generation", "missing"])
def test_published_lineage_checks_each_summary_generation_including_null(tmp_path, k, actual):
    catalog = tmp_path / "gold/_metadata/regime_engine/run_id=run-pair"
    catalog.mkdir(parents=True)
    ids = {4: "estimate-k4", 5: "estimate-k5"}
    expected_ids = {str(key): value for key, value in ids.items()}
    record = {
        "run_id": "run-pair",
        "as_of_date": CUTOFF.isoformat(),
        "estimate_ids": expected_ids,
        "source_sha256": "source",
        "lineage": {"computation_generation": None},
    }
    (catalog / "run.json").write_text(json.dumps(record))
    summaries = {
        key: {
            "as_of_date": CUTOFF.isoformat(),
            "estimate_ids": expected_ids,
            "source_sha256": "source",
            "computation_generation": None,
        }
        for key in KS
    }
    assert publisher._has_gold_pair_lineage(tmp_path, ids, summaries, CUTOFF)
    if actual == "missing":
        del summaries[k]["computation_generation"]
    else:
        summaries[k]["computation_generation"] = actual
    with pytest.raises(RuntimeError, match="inconsistent computation_generation"):
        publisher._has_gold_pair_lineage(tmp_path, ids, summaries, CUTOFF)


def test_receipt_repair_surfaces_gold_read_error_then_recovers(workflow, monkeypatch):
    w = workflow
    w.install(w.epoch(4), w.epoch(5))
    write_receipt = pipeline.write_publication_receipt
    failed = False

    def fail_once(*args, **kwargs):
        nonlocal failed
        if not failed:
            failed = True
            raise OSError("injected receipt failure")
        return write_receipt(*args, **kwargs)

    monkeypatch.setattr(pipeline, "write_publication_receipt", fail_once)
    assert w.latest()["failed_cutoffs"] == 1
    record = _run_catalog(w.settings.medallion_dir, CUTOFF)
    load = pipeline.load_existing_estimate

    def unreadable(root, estimate_id, expected, **options):
        if estimate_id == record["estimate_ids"]["4"]:
            raise OSError("injected Gold read failure")
        return load(root, estimate_id, expected, **options)

    monkeypatch.setattr(pipeline, "load_existing_estimate", unreadable)
    with pytest.raises(OSError, match="injected Gold read failure"):
        w.latest()
    assert _run_catalog(w.settings.medallion_dir, CUTOFF)["status"] == "publication_failed"
    assert w.db.commits == 1 and w.fits == [4, 5]
    monkeypatch.setattr(pipeline, "load_existing_estimate", load)
    assert w.latest()["skipped"] is True
    assert _run_catalog(w.settings.medallion_dir, CUTOFF)["status"] == "published"
    assert w.db.commits == 1 and w.fits == [4, 5] and len(w.fetches) == 1


def test_receipt_repair_write_failure_is_reported(workflow, monkeypatch):
    w = workflow
    w.install(w.epoch(4), w.epoch(5))
    original = pipeline.write_publication_receipt
    failures = 0

    def fail_initial_and_repair(*args, **kwargs):
        nonlocal failures
        if kwargs.get("preserve_previous") or failures == 0:
            failures += 1
            raise OSError("injected receipt write failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(pipeline, "write_publication_receipt", fail_initial_and_repair)
    assert w.latest()["failed_cutoffs"] == 1
    with pytest.raises(OSError, match="injected receipt write failure"):
        w.latest()
    assert _run_catalog(w.settings.medallion_dir, CUTOFF)["status"] == "publication_failed"
    assert w.db.commits == 1 and w.fits == [4, 5]


def test_skip_rejects_catalog_policy_pair_contradiction(workflow):
    w = workflow
    w.install(w.epoch(4), w.epoch(5))
    assert w.latest()["newly_published_cutoffs"] == 1
    record = _run_catalog(w.settings.medallion_dir, CUTOFF)
    path = (
        w.settings.medallion_dir
        / "gold/_metadata/regime_engine"
        / f"run_id={record['run_id']}"
        / "run.json"
    )
    record["lineage"][pipeline.IDENTITY_PAIR_KEY] = ["a" * 64, "b" * 64]
    path.write_text(json.dumps(record))
    with pytest.raises(publisher.PublishedIntegrityError):
        w.latest()


def test_skip_does_not_repair_a_different_published_generation(workflow):
    w = workflow
    old = pipeline.run_compute(w.disabled, CUTOFF, 1)
    assert (
        pipeline.run_tuesday_backfill(w.disabled, CUTOFF, CUTOFF, 1)["newly_published_cutoffs"] == 1
    )
    path = (
        w.settings.medallion_dir
        / "gold/_metadata/regime_engine"
        / f"run_id={old['run_id']}"
        / "run.json"
    )
    record = json.loads(path.read_text())
    record["status"] = "publication_failed"
    path.write_text(json.dumps(record))
    commits = w.db.commits
    assert w.latest(current=w.disabled)["skipped"] is True
    assert json.loads(path.read_text())["status"] == "publication_failed"
    assert w.db.commits == commits


def test_masked_database_error_is_redacted_in_backfill(workflow, monkeypatch, caplog):
    w = workflow
    w.install(w.epoch(4), w.epoch(5))
    w.db.outage = True

    def fail_receipt(*args, **kwargs):
        raise OSError("receipt failed")

    monkeypatch.setattr(pipeline, "write_publication_receipt", fail_receipt)
    result = w.latest()
    assert result["failed_cutoffs"] == 1
    assert "synthetic credential marker" not in caplog.text
    assert "synthetic credential marker" not in json.dumps(result)


@pytest.mark.parametrize("mode", ["compute", "compare"])
def test_cli_redacts_database_error_in_exception_chain(monkeypatch, caplog, capsys, tmp_path, mode):
    from test_cli_dates import compute_regimes

    def fail(*args, **kwargs):
        try:
            raise psycopg.OperationalError("synthetic credential marker")
        except psycopg.Error as exc:
            raise OSError("receipt failed") from exc

    monkeypatch.setattr(compute_regimes, "get_settings", lambda: SimpleNamespace(log_dir=tmp_path))
    if mode == "compare":
        monkeypatch.setattr("sys.argv", ["compute_regimes", "--compare-estimates", "one", "two"])
        monkeypatch.setattr(compute_regimes, "compare_estimates", fail)
    else:
        monkeypatch.setattr("sys.argv", ["compute_regimes", "--as-of-date", CUTOFF.isoformat()])
        monkeypatch.setattr(compute_regimes, "run_compute", fail)
        monkeypatch.setattr(
            compute_regimes, "configure_logging", lambda *_: __import__("logging").getLogger()
        )
    assert compute_regimes.main() == 1
    captured = capsys.readouterr()
    assert "synthetic credential marker" not in caplog.text + captured.err + captured.out
