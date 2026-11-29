from __future__ import annotations

import json
import logging
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import pandas as pd
import psycopg
import pytest
from test_identity_orchestration import CUTOFF, KS, NEXT, _run_catalog
from test_identity_orchestration import workflow as workflow
from test_publisher import _models as _publisher_models
from test_publisher import _seed_pair_lineage, _table_from_query

from regime_engine import medallion, pipeline, publisher, summary_migration
from regime_engine.policy import load_feature_policy
from regime_engine.retrospective_identity import map_retrospective_identity

OVERLAY = publisher.RETROSPECTIVE_IDENTITY_KEY


class _SnapshotConnection:
    def __init__(self, db, *, after_read=None):
        self.db = db
        self.after_read = after_read
        self.snapshot = None
        self.pending = {}
        self.result = []
        self.read_only = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    def cursor(self):
        return self

    def execute(self, query, params):
        table = _table_from_query(query)
        if "payload::text" in repr(query):
            assert self.isolation_level == psycopg.IsolationLevel.REPEATABLE_READ
            if self.snapshot is None:
                self.snapshot = deepcopy(self.db.rows)
            row = self.snapshot[table].get(params[0])
            self.result = [(json.dumps(row[0]), row[1])] if row else []
            if self.after_read is not None:
                self.after_read(table)
        elif "payload =" in repr(query):
            day = params[1]
            payload, published_at = self.pending[table, day]
            self.result = [
                (
                    datetime.combine(day, datetime.min.time(), UTC),
                    payload == json.loads(params[0]),
                    published_at,
                )
            ]
        else:
            raise AssertionError(f"Unexpected query {query!r}")
        return self

    def fetchall(self):
        return self.result

    def executemany(self, query, params):
        assert self.snapshot is not None and not self.read_only
        table = _table_from_query(query)
        if table == self.db.fail_table:
            raise RuntimeError("injected insert failure")
        for day, payload in params:
            if self.db.rows[table].get(day) != self.snapshot[table].get(day):
                raise psycopg.errors.SerializationFailure("concurrent publication")
            self.pending[table, day] = json.loads(payload), self.db.now

    def commit(self):
        for (table, day), value in self.pending.items():
            self.db.rows[table][day] = value
        self.db.commits += 1

    def rollback(self):
        self.pending.clear()
        self.db.rollbacks += 1


def _models(settings, run, *, prospective=None):
    ids = run["estimate_ids"]
    return {
        k: medallion.load_existing_estimate(
            settings.medallion_dir,
            ids[str(k)],
            {"estimate_id": ids[str(k)]},
            **(prospective.context_options(k) if prospective else {}),
        )
        for k in KS
    }


def _overlays(db):
    return {k: deepcopy(db.rows[f"k{k}"][CUTOFF][0][OVERLAY]) for k in KS}


def _verified(w, policy):
    return publisher.has_verified_published_pair(
        w.settings.destination,
        w.settings.destination_schema,
        CUTOFF,
        w.settings.medallion_dir,
        identity_policy=policy,
    )


def _install_snapshot_db(w, monkeypatch):
    def connect(*, autocommit, **_):
        assert autocommit is False
        return _SnapshotConnection(w.db)

    monkeypatch.setattr(publisher.psycopg, "connect", connect)


@pytest.fixture
def annotated(workflow, monkeypatch):
    w = workflow
    _install_snapshot_db(w, monkeypatch)
    w.install(*(w.epoch(k, effective=NEXT) for k in KS))
    assert w.latest()["newly_published_cutoffs"] == 1
    root = w.settings.medallion_dir
    run = _run_catalog(root, CUTOFF)
    policy = publisher.VerifiedIdentityPolicy.load(root, w.settings.identity_policy_path)
    models = _models(w.settings, run)
    for k in KS:
        payload, _ = w.db.rows[f"k{k}"][CUTOFF]
        assert "state_identity" not in payload
        assert payload[OVERLAY] == policy.map_retrospective(*models[k])
    return w, run, policy, models


def test_annotated_last_only_repairs_receipt_then_exact_retry_preserves_pair(annotated):
    w, run, policy, models = annotated
    expected = _overlays(w.db)
    root = w.settings.medallion_dir
    manifest_bytes = {
        k: (root / models[k][0]["gold_estimate_manifest_path"]).read_bytes() for k in KS
    }
    receipt = root / "gold/_metadata/regime_engine" / f"run_id={run['run_id']}/publication.json"
    receipt.unlink()

    assert w.latest()["skipped"] is True
    assert json.loads(receipt.read_text())["reconciled_from_database_and_gold"]
    assert w.db.commits == 1 and w.fits == [4, 5] and len(w.fetches) == 1
    assert pipeline.retry_publication(w.settings, run["run_id"])["published"] is True
    assert _verified(w, policy)
    assert _overlays(w.db) == expected
    assert w.db.commits == 2 and w.fits == [4, 5]
    for k in KS:
        assert (root / models[k][0]["gold_estimate_manifest_path"]).read_bytes() == manifest_bytes[
            k
        ]
        assert {"estimate_id", "record_sha256"}.isdisjoint(expected[k]["target"])
        assert {"estimate_id", "record_sha256"}.isdisjoint(expected[k]["reference"])
        assert expected[k]["source_vintage_mode"] == "retrospective_current_snapshot"
        assert expected[k]["retrospective"] is True


def test_full_backfill_rederives_both_overlays_from_new_generation(annotated):
    w, _, policy, _ = annotated
    before = _overlays(w.db)
    result = pipeline.run_tuesday_backfill(w.settings, CUTOFF, CUTOFF, 1)
    assert result["newly_published_cutoffs"] == 1
    assert _verified(w, policy)
    after = _overlays(w.db)
    for k in KS:
        payload, _ = w.db.rows[f"k{k}"][CUTOFF]
        assert after[k]["target"]["manifest_sha256"] == payload["gold_estimate_manifest_sha256"]
        assert after[k]["target"]["manifest_sha256"] != before[k]["target"]["manifest_sha256"]
        assert after[k]["reference"] == before[k]["reference"]


def test_changed_member_without_verified_gold_preserves_both_rows(annotated):
    w, _, policy, models = annotated
    summary, inference = models[5]
    invalid = {**models, 5: ({**summary, "computation_generation": "unknown"}, inference)}
    before = deepcopy(w.db.rows)

    with pytest.raises(ValueError, match="Published base payload differs from verified Gold"):
        publisher.publish_models(
            w.settings.destination,
            w.settings.destination_schema,
            CUTOFF,
            invalid,
            medallion_dir=w.settings.medallion_dir,
            identity_policy=policy,
        )
    assert w.db.rows == before
    assert w.db.commits == 1 and w.db.rollbacks == 0


def test_retry_keeps_prospective_identity_and_hindsight_separate(workflow, monkeypatch):
    w = workflow
    _install_snapshot_db(w, monkeypatch)
    w.install(*(w.epoch(k) for k in KS))
    assert w.latest()["newly_published_cutoffs"] == 1
    run = _run_catalog(w.settings.medallion_dir, CUTOFF)
    cutoff = pipeline._load_identity_resolver(
        w.settings, load_feature_policy(w.settings.policy_path), logging.getLogger()
    )(CUTOFF)
    models = _models(w.settings, run, prospective=cutoff)
    original = {}
    for k in KS:
        payload, _ = w.db.rows[f"k{k}"][CUTOFF]
        original[k] = deepcopy(payload["state_identity"])
        payload[OVERLAY] = cutoff.verified_policy.map_retrospective(*models[k])
    overlays = _overlays(w.db)

    w.install(*(w.epoch(k) for k in KS), w.epoch(4, effective=NEXT, policy_id="test-later"))
    assert pipeline.retry_publication(w.settings, run["run_id"])["published"] is True
    assert _overlays(w.db) == overlays
    for k in KS:
        assert w.db.rows[f"k{k}"][CUTOFF][0]["state_identity"] == original[k]


@pytest.mark.parametrize("tamper", ["half", "missing_partner", "null", "label", "target", "base"])
def test_rejects_tampering_before_republishing_either_row(annotated, tamper):
    w, run, policy, _ = annotated
    payload, _ = w.db.rows["k5"][CUTOFF]
    if tamper == "half":
        payload.pop(OVERLAY)
    elif tamper == "missing_partner":
        del w.db.rows["k5"][CUTOFF]
    elif tamper == "null":
        payload[OVERLAY] = None
    elif tamper == "label":
        payload[OVERLAY]["latest_selected_label"] = "Unknown"
    elif tamper == "target":
        payload[OVERLAY]["target"]["manifest_sha256"] = "a" * 64
    else:
        payload["inference"]["observations"][0]["confidence"] = 0.3
    before = deepcopy(w.db.rows)

    with pytest.raises(publisher.PublishedIntegrityError):
        _verified(w, policy)
    with pytest.raises(publisher.PublishedIntegrityError):
        pipeline.retry_publication(w.settings, run["run_id"])
    assert w.db.rows == before
    assert w.db.commits == 1 and w.db.rollbacks == 0


def test_retry_without_policy_preserves_annotated_pair(annotated):
    w, run, _, _ = annotated
    before = deepcopy(w.db.rows)
    with pytest.raises(ValueError, match="reviewed identity policy"):
        pipeline.retry_publication(w.disabled, run["run_id"])
    assert w.db.rows == before
    assert w.db.commits == 1


def test_second_upsert_failure_preserves_annotated_pair(annotated):
    w, run, _, _ = annotated
    before = deepcopy(w.db.rows)
    w.db.fail_table = "k5"
    with pytest.raises(RuntimeError, match="injected insert failure"):
        pipeline.retry_publication(w.settings, run["run_id"])
    assert w.db.rows == before
    assert w.db.commits == w.db.rollbacks == 1


def test_consistent_snapshot_and_concurrent_update_protect_both_rows(annotated, monkeypatch):
    w, run, policy, _ = annotated

    def change_after_first_read(table):
        if table == "k4":
            payload, published_at = w.db.rows["k5"][CUTOFF]
            w.db.rows["k5"][CUTOFF] = {**payload, "concurrent_change": True}, published_at

    def connect(**options):
        after_read = (
            change_after_first_read
            if options["application_name"] != "regime-engine-retry-check"
            else None
        )
        return _SnapshotConnection(w.db, after_read=after_read)

    monkeypatch.setattr(publisher.psycopg, "connect", connect)
    assert _verified(w, policy)
    with pytest.raises(publisher.PublishedIntegrityError):
        _verified(w, policy)
    w.db.rows["k5"][CUTOFF][0].pop("concurrent_change")

    with pytest.raises(psycopg.errors.SerializationFailure, match="concurrent publication"):
        pipeline.retry_publication(w.settings, run["run_id"])
    assert w.db.commits == w.db.rollbacks == 1
    assert w.db.rows["k5"][CUTOFF][0]["concurrent_change"] is True


def test_date_summary_migration_verifies_and_preserves_overlay(annotated):
    w, run, policy, _ = annotated
    gold = summary_migration._load_gold(w.settings.medallion_dir, identity_policy=policy)
    rows = {}
    for k in KS:
        payload, published_at = w.db.rows[f"k{k}"][CUTOFF]
        rows[k] = [
            summary_migration.PublishedRow(
                run["estimate_ids"][str(k)],
                None,
                CUTOFF,
                "summary",
                None,
                None,
                json.dumps(payload),
                published_at,
            )
        ]

    staged, count, summary_only = summary_migration._verify_published_rows(
        gold, rows, identity_policy=policy
    )
    assert count == 2 and summary_only
    assert {k: next(iter(staged[k].values()))[0][OVERLAY] for k in KS} == _overlays(w.db)
    payload = json.loads(rows[5][0].payload)
    payload.pop(OVERLAY)
    rows[5][0] = replace(rows[5][0], payload=json.dumps(payload))
    with pytest.raises(RuntimeError, match="only partly annotated"):
        summary_migration._verify_published_rows(gold, rows, identity_policy=policy)


def test_retry_verifies_annotations_before_gold_reconciliation(annotated, monkeypatch):
    w, run, _, models = annotated
    payload = w.db.rows["k4"][CUTOFF][0]
    payload[OVERLAY]["latest_selected_label"] = "tampered"
    manifests = {
        k: (w.settings.medallion_dir / models[k][0]["gold_estimate_manifest_path"]).read_bytes()
        for k in KS
    }
    monkeypatch.setattr(
        pipeline,
        "_reconcile_pinned_run_catalog",
        lambda *args, **kwargs: pytest.fail("Gold reconciliation ran before overlay verification"),
    )
    with pytest.raises(publisher.PublishedIntegrityError):
        pipeline.retry_publication(w.settings, run["run_id"])
    for k in KS:
        assert (
            w.settings.medallion_dir / models[k][0]["gold_estimate_manifest_path"]
        ).read_bytes() == manifests[k]


def _install_legacy_timelines(w, policy, models):
    root = w.settings.medallion_dir
    for k in KS:
        summary, inference = models[k]
        manifest_path = root / summary["gold_estimate_manifest_path"]
        manifest = pd.read_parquet(manifest_path)
        selected = medallion.gold_artifact_types(manifest) == "inference_summary"
        original = root / manifest.loc[selected, "path"].iloc[0]
        timeline = original.with_name(f"legacy-{k}.parquet")
        inference.to_parquet(timeline, index=False)
        manifest.loc[selected, "path"] = timeline.relative_to(root).as_posix()
        manifest.loc[selected, "sha256"] = medallion.sha256_file(timeline)
        manifest.loc[selected, "size_bytes"] = timeline.stat().st_size
        manifest.loc[selected, "schema_version"] = "filtered-state-timeline.v1"
        manifest.loc[selected, "record_type"] = "state_timeline"
        manifest.loc[selected, "row_count"] = len(inference)
        manifest.to_parquet(manifest_path, index=False)
        models[k] = medallion.load_existing_estimate(
            root, summary["estimate_id"], {"estimate_id": summary["estimate_id"]}
        )
        payload = publisher.make_records(*models[k], CUTOFF)[0][1]
        payload[OVERLAY] = policy.map_retrospective(*models[k])
        w.db.rows[f"k{k}"][CUTOFF] = payload, w.db.rows[f"k{k}"][CUTOFF][1]
    return models


def test_retry_keeps_manifest_pins_for_verified_annotations(annotated, monkeypatch):
    w, run, policy, models = annotated
    _install_legacy_timelines(w, policy, models)
    manifests = {
        k: (w.settings.medallion_dir / models[k][0]["gold_estimate_manifest_path"]).read_bytes()
        for k in KS
    }
    monkeypatch.setattr(
        medallion,
        "convert_gold_estimate_to_summary",
        lambda *args, **kwargs: pytest.fail("Annotated Gold manifest must remain pinned"),
    )
    assert pipeline.retry_publication(w.settings, run["run_id"])["published"]
    for k in KS:
        assert (
            w.settings.medallion_dir / models[k][0]["gold_estimate_manifest_path"]
        ).read_bytes() == manifests[k]


@pytest.mark.parametrize("field", ["label", "half", "manifest"])
def test_last_only_rejects_corruption_before_source_or_receipt_changes(annotated, field):
    w, run, _, _ = annotated
    payload = w.db.rows["k5"][CUTOFF][0]
    if field == "label":
        payload[OVERLAY]["latest_selected_label"] = "tampered"
    elif field == "half":
        payload.pop(OVERLAY)
    else:
        payload[OVERLAY]["target"]["manifest_sha256"] = "0" * 64
    catalog = w.settings.medallion_dir / "gold/_metadata/regime_engine" / f"run_id={run['run_id']}"
    files_before = {p.name: p.read_bytes() for p in catalog.iterdir() if p.is_file()}
    fetches = list(w.fetches)
    with pytest.raises(publisher.PublishedIntegrityError):
        w.latest()
    assert w.fetches == fetches
    assert {p.name: p.read_bytes() for p in catalog.iterdir() if p.is_file()} == files_before


def test_receipt_repair_revalidates_new_snapshot_before_skip(annotated, monkeypatch):
    w, run, _, _ = annotated
    receipt = (
        w.settings.medallion_dir
        / "gold/_metadata/regime_engine"
        / f"run_id={run['run_id']}/publication.json"
    )
    before = receipt.read_bytes()
    original = publisher.read_published_pair
    reads = 0

    def changed_pair(*args, **kwargs):
        nonlocal reads
        reads += 1
        if reads == 2:
            payload = w.db.rows["k5"][CUTOFF][0]
            payload.pop(OVERLAY)
            payload["inference"]["observations"][0]["confidence"] = 0.3
            w.db.rows["k4"][CUTOFF][0].pop(OVERLAY)
        return original(*args, **kwargs)

    monkeypatch.setattr(publisher, "read_published_pair", changed_pair)
    with pytest.raises(RuntimeError, match="changed during receipt reconciliation"):
        w.latest()
    assert reads == 2
    assert receipt.read_bytes() == before
    assert len(w.fetches) == 1


@pytest.mark.parametrize("location", ["base", "overlay", "gold"])
def test_literal_record_sha_is_rejected(annotated, location):
    w, run, policy, models = annotated
    if location == "gold":
        summary, inference = models[4]
        with pytest.raises(ValueError, match="record_sha"):
            publisher.make_records({**summary, "record_sha": "forbidden"}, inference, CUTOFF)
        return
    payload = w.db.rows["k4"][CUTOFF][0]
    if location == "base":
        payload["record_sha"] = "forbidden"
    else:
        payload[OVERLAY]["reference"]["record_sha"] = "forbidden"
    before = deepcopy(w.db.rows)
    with pytest.raises(publisher.PublishedIntegrityError):
        _verified(w, policy)
    with pytest.raises(publisher.PublishedIntegrityError):
        pipeline.retry_publication(w.settings, run["run_id"])
    assert w.db.rows == before


def test_pair_lineage_rejects_conflicting_global_source_but_accepts_legacy_per_k(tmp_path):
    models = _publisher_models()
    ids = {k: models[k][0]["estimate_id"] for k in KS}
    summaries = {k: models[k][0] for k in KS}
    _seed_pair_lineage(tmp_path, models)
    path = tmp_path / "gold/_metadata/regime_engine/run_id=run-pair/run.json"
    metadata = json.loads(path.read_text())
    metadata["lineage"]["source_sha256"] = "conflicting"
    path.write_text(json.dumps(metadata))
    with pytest.raises(RuntimeError, match="inconsistent source_sha256"):
        publisher._has_gold_pair_lineage(tmp_path, ids, summaries, date(2026, 2, 3))

    metadata["lineage"]["source_sha256"] = metadata["source_sha256"]
    metadata["lineage"]["source_sha256_by_k"] = {"4": "legacy-4", "5": "legacy-5"}
    for k in KS:
        summaries[k]["source_sha256"] = f"legacy-{k}"
    path.write_text(json.dumps(metadata))
    assert publisher._has_gold_pair_lineage(tmp_path, ids, summaries, date(2026, 2, 3))


def test_new_date_publication_derives_both_overlays_with_unknown_states(workflow, monkeypatch):
    w = workflow
    _install_snapshot_db(w, monkeypatch)
    w.install(*(w.epoch(k, effective=NEXT) for k in KS))
    fit = pipeline.fit_model

    def shifted_fit(*args, **kwargs):
        result = fit(*args, **kwargs)
        return replace(result, native_means=result.native_means + 1000)

    monkeypatch.setattr(pipeline, "fit_model", shifted_fit)
    assert w.latest()["newly_published_cutoffs"] == 1
    policy = publisher.VerifiedIdentityPolicy.load(
        w.settings.medallion_dir, w.settings.identity_policy_path
    )
    assert _verified(w, policy)
    for k in KS:
        payload = w.db.rows[f"k{k}"][CUTOFF][0]
        overlay = payload[OVERLAY]
        assert overlay["latest_selected_label"] == "Unknown"
        assert overlay["latest_selected_stable_id"] is None
        assert all(
            state["label"] == "Unknown" and state["stable_id"] is None
            for state in overlay["states"]
        )
        assert overlay["target"]["manifest_sha256"] == payload["gold_estimate_manifest_sha256"]
        assert {"estimate_id", "record_sha", "record_sha256"}.isdisjoint(payload)
        assert "state_identity" not in payload


def test_new_date_without_identity_policy_has_no_overlay(workflow, monkeypatch):
    w = workflow
    _install_snapshot_db(w, monkeypatch)
    assert w.latest(current=w.disabled)["newly_published_cutoffs"] == 1
    assert all(OVERLAY not in w.db.rows[f"k{k}"][CUTOFF][0] for k in KS)


def test_retry_rejects_an_overlay_switched_to_another_reviewed_epoch(annotated):
    w, run, _, models = annotated
    before = _overlays(w.db)
    later = NEXT + timedelta(days=7)
    w.install(
        *(w.epoch(k, effective=NEXT) for k in KS),
        *(w.epoch(k, effective=later, policy_id="later") for k in KS),
    )
    policy = publisher.VerifiedIdentityPolicy.load(
        w.settings.medallion_dir, w.settings.identity_policy_path
    )
    epoch = policy.registry.epochs_by_k[5][1]
    pin = epoch.reference_estimate_id, epoch.manifest_sha256
    w.db.rows["k5"][CUTOFF][0][OVERLAY] = map_retrospective_identity(
        models[5][0],
        epoch,
        policy.references[pin],
        current_inference=models[5][1],
        reference_inference=policy.reference_histories[pin],
    )
    with pytest.raises(publisher.PublishedIntegrityError):
        _verified(w, policy)
    with pytest.raises(publisher.PublishedIntegrityError):
        pipeline.retry_publication(w.settings, run["run_id"])
    assert w.db.commits == 1

    w.db.rows["k5"][CUTOFF][0][OVERLAY] = before[5]
    assert _verified(w, policy)
    result = pipeline.run_tuesday_backfill(w.settings, CUTOFF, CUTOFF, 1)
    assert result["newly_published_cutoffs"] == 1
    after = _overlays(w.db)
    for k in KS:
        assert after[k]["policy"]["effective_digest"] == before[k]["policy"]["effective_digest"]
        assert after[k]["target"]["manifest_sha256"] != before[k]["target"]["manifest_sha256"]


def test_missing_policy_fails_closed_until_original_registry_is_restored(annotated):
    w, run, _, _ = annotated
    before = deepcopy(w.db.rows)
    policy_path = w.settings.identity_policy_path
    original = policy_path.read_bytes()
    sidecar = policy_path.with_suffix(".sha256")
    original_sha = sidecar.read_bytes()
    w.install(w.epoch(4, effective=NEXT))

    with pytest.raises(publisher.PinnedIdentityPolicyUnavailable, match="K=5"):
        w.latest()
    with pytest.raises(publisher.PinnedIdentityPolicyUnavailable, match="K=5"):
        pipeline.retry_publication(w.settings, run["run_id"])
    assert w.db.rows == before and w.db.commits == 1

    policy_path.write_bytes(original)
    sidecar.write_bytes(original_sha)
    assert w.latest()["skipped"] is True
    assert pipeline.retry_publication(w.settings, run["run_id"])["published"] is True
    assert all(w.db.rows[f"k{k}"][CUTOFF][0] == before[f"k{k}"][CUTOFF][0] for k in KS)


def test_annotated_skip_rejects_global_source_lineage_conflict(annotated):
    w, run, policy, _ = annotated
    path = (
        w.settings.medallion_dir
        / "gold/_metadata/regime_engine"
        / f"run_id={run['run_id']}/run.json"
    )
    metadata = json.loads(path.read_text())
    metadata["lineage"]["source_sha256"] = "different-source"
    path.write_text(json.dumps(metadata))
    with pytest.raises(publisher.PublishedIntegrityError, match="contradictory source"):
        _verified(w, policy)
    fetches = len(w.fetches)
    before = deepcopy(w.db.rows)
    with pytest.raises(publisher.PublishedIntegrityError, match="contradictory source"):
        w.latest()
    assert len(w.fetches) == fetches and w.db.rows == before


@pytest.mark.parametrize("published", [False, True])
def test_manifest_source_mismatch_rejected_for_first_publish_and_skip(annotated, published):
    w, run, policy, models = annotated
    root = w.settings.medallion_dir
    summary, _ = models[5]
    path = root / summary["gold_estimate_manifest_path"]
    manifest = pd.read_parquet(path)
    manifest["source_sha256"] = "different-manifest-source"
    manifest.to_parquet(path, index=False)
    models[5] = medallion.load_existing_estimate(
        root, summary["estimate_id"], {"estimate_id": summary["estimate_id"]}
    )
    payload = publisher.make_records(*models[5], CUTOFF)[0][1]
    payload[OVERLAY] = policy.map_retrospective(*models[5])
    w.db.rows["k5"][CUTOFF] = payload, w.db.rows["k5"][CUTOFF][1]
    if not published:
        w.db.rows = {"k4": {}, "k5": {}}
    before = deepcopy(w.db.rows)
    if published:
        with pytest.raises(RuntimeError, match="manifest identity mismatch for source_sha256"):
            w.latest()
    else:
        with pytest.raises(RuntimeError, match="manifest identity mismatch for source_sha256"):
            publisher.publish_models(
                w.settings.destination,
                w.settings.destination_schema,
                CUTOFF,
                models,
                medallion_dir=root,
                identity_policy=policy,
            )
    assert w.db.rows == before and w.db.commits == 1 and len(w.fetches) == 1


def test_annotated_retry_repairs_corrupt_run_catalog_without_changing_manifests(annotated):
    w, run, _, models = annotated
    root = w.settings.medallion_dir
    catalog = root / "gold/_metadata/regime_engine" / f"run_id={run['run_id']}/manifest.parquet"
    catalog.write_bytes(b"corrupt catalog")
    manifests = {k: (root / models[k][0]["gold_estimate_manifest_path"]).read_bytes() for k in KS}
    assert pipeline.retry_publication(w.settings, run["run_id"])["published"]
    repaired = pd.read_parquet(catalog)
    assert set(repaired["estimate_id"]) == {models[k][0]["estimate_id"] for k in KS}
    for k in KS:
        assert (root / models[k][0]["gold_estimate_manifest_path"]).read_bytes() == manifests[k]
        assert set(repaired.loc[repaired["k"] == k, "gold_estimate_manifest_sha256"]) == {
            models[k][0]["gold_estimate_manifest_sha256"]
        }


@pytest.mark.parametrize("already_published", [False, True])
def test_run_compute_cache_hit_preserves_annotated_legacy_manifests(
    annotated, monkeypatch, already_published
):
    w, _, policy, models = annotated
    root = w.settings.medallion_dir
    _install_legacy_timelines(w, policy, models)
    manifests = {k: (root / models[k][0]["gold_estimate_manifest_path"]).read_bytes() for k in KS}
    before = _overlays(w.db)
    monkeypatch.setattr(
        medallion,
        "convert_gold_estimate_to_summary",
        lambda *args, **kwargs: pytest.fail("cache hit must preserve pinned manifests"),
    )
    if already_published:
        run_one_date = pipeline._run_one_date

        def run_with_published_pair(*args, **kwargs):
            args = list(args)
            args[12] = {models[k][0]["estimate_id"] for k in KS}
            return run_one_date(*args, **kwargs)

        monkeypatch.setattr(pipeline, "_run_one_date", run_with_published_pair)
    result = pipeline.run_compute(w.settings, CUTOFF, 1)
    assert result["published"] and result["cache_hits"] == 2
    assert _overlays(w.db) == before
    for k in KS:
        assert (root / models[k][0]["gold_estimate_manifest_path"]).read_bytes() == manifests[k]


def test_retry_annotation_race_keeps_legacy_manifests_and_new_overlays(annotated, monkeypatch):
    w, run, policy, models = annotated
    root = w.settings.medallion_dir
    _install_legacy_timelines(w, policy, models)
    overlays = _overlays(w.db)
    manifests = {k: (root / models[k][0]["gold_estimate_manifest_path"]).read_bytes() for k in KS}
    for k in KS:
        w.db.rows[f"k{k}"][CUTOFF][0].pop(OVERLAY)

    def install_after_snapshot(table):
        if table == "k4":
            for k in KS:
                w.db.rows[f"k{k}"][CUTOFF][0][OVERLAY] = overlays[k]

    def connect(**options):
        callback = (
            install_after_snapshot
            if options["application_name"] == "regime-engine-retry-check"
            else None
        )
        return _SnapshotConnection(w.db, after_read=callback)

    monkeypatch.setattr(publisher.psycopg, "connect", connect)
    monkeypatch.setattr(
        medallion,
        "convert_gold_estimate_to_summary",
        lambda *args, **kwargs: pytest.fail("retry must preserve pinned manifests"),
    )
    assert pipeline.retry_publication(w.settings, run["run_id"])["published"]
    assert _overlays(w.db) == overlays
    for k in KS:
        assert (root / models[k][0]["gold_estimate_manifest_path"]).read_bytes() == manifests[k]


def test_registering_legacy_reviewed_reference_preserves_its_manifest(workflow, monkeypatch):
    w = workflow
    root = w.settings.medallion_dir
    w.install(*(w.epoch(k, effective=NEXT) for k in KS))
    policy = publisher.VerifiedIdentityPolicy.load(root, w.settings.identity_policy_path)
    epoch, reference = policy.retrospective_context(4)
    pin = epoch.reference_estimate_id, epoch.manifest_sha256
    inference = policy.reference_histories[pin]
    manifest_path = root / reference["gold_estimate_manifest_path"]
    manifest = pd.read_parquet(manifest_path)
    selected = medallion.gold_artifact_types(manifest) == "inference_summary"
    original = root / manifest.loc[selected, "path"].iloc[0]
    timeline = original.with_name("legacy-reviewed-reference.parquet")
    inference.to_parquet(timeline, index=False)
    manifest.loc[selected, "path"] = timeline.relative_to(root).as_posix()
    manifest.loc[selected, "sha256"] = medallion.sha256_file(timeline)
    manifest.loc[selected, "size_bytes"] = timeline.stat().st_size
    manifest.loc[selected, "schema_version"] = "filtered-state-timeline.v1"
    manifest.loc[selected, "record_type"] = "state_timeline"
    manifest.loc[selected, "row_count"] = len(inference)
    manifest.to_parquet(manifest_path, index=False)
    reference, _ = medallion.load_verified_model_estimate(
        root, epoch.reference_estimate_id, {"estimate_id": epoch.reference_estimate_id}
    )
    w.install(w.epoch(4, effective=NEXT, reference=reference), w.epoch(5, effective=NEXT))
    before = manifest_path.read_bytes()
    policy = publisher.VerifiedIdentityPolicy.load(root, w.settings.identity_policy_path)
    monkeypatch.setattr(
        medallion,
        "convert_gold_estimate_to_summary",
        lambda *args, **kwargs: pytest.fail("reviewed reference must remain pinned"),
    )
    pipeline._register_pinned_estimate(root, "reference-cache-run", reference)
    assert manifest_path.read_bytes() == before
    assert policy.retrospective_context(4)[0].manifest_sha256 == medallion.sha256_file(
        manifest_path
    )


def test_verified_pair_accepts_legacy_per_k_sources_with_shared_manifest_source(tmp_path):
    from test_pipeline_workflow import _retry_fixture

    run_root, _, _, _ = _retry_fixture(tmp_path, legacy=True)
    metadata = json.loads((run_root / "run.json").read_text())
    day = date.fromisoformat(metadata["as_of_date"])
    stamp = datetime(2026, 11, 25, tzinfo=UTC)
    rows = {}
    for k in KS:
        estimate_id = metadata["estimate_ids"][str(k)]
        summary, inference = medallion.load_existing_estimate(
            tmp_path,
            estimate_id,
            {"estimate_id": estimate_id, "source_sha256": "global-source"},
            legacy_summary_source_sha256=f"source-k{k}",
        )
        rows[k] = publisher.make_records(summary, inference, day)[0][1], stamp
    verified = publisher._verify_published_models(rows, day, tmp_path, {}, {}, None)
    assert verified is not None
    assert [verified[k].summary["source_sha256"] for k in KS] == ["source-k4", "source-k5"]


def test_first_publication_without_policy_checks_manifest_source(annotated):
    w, _, _, models = annotated
    root = w.settings.medallion_dir
    summary, _ = models[4]
    path = root / summary["gold_estimate_manifest_path"]
    manifest = pd.read_parquet(path)
    manifest["source_sha256"] = "wrong-source"
    manifest.to_parquet(path, index=False)
    models[4] = medallion.load_existing_estimate(
        root, summary["estimate_id"], {"estimate_id": summary["estimate_id"]}
    )
    before = deepcopy(w.db.rows)
    with pytest.raises(RuntimeError, match="manifest identity mismatch for source_sha256"):
        publisher.publish_models(
            w.settings.destination,
            w.settings.destination_schema,
            CUTOFF,
            models,
            medallion_dir=root,
        )
    assert w.db.rows == before and w.db.commits == 1


@pytest.mark.parametrize("first_k", [4, 5])
def test_retry_repairs_completion_after_run_catalog_write_failure(workflow, monkeypatch, first_k):
    w = workflow
    _install_snapshot_db(w, monkeypatch)
    second_k = 9 - first_k
    assert w.latest(first_k, w.disabled)["pending_partner_cutoffs"] == 1
    update_manifest = medallion._update_manifest
    injected = False

    def fail_once(root, layer, run_id, records, **kwargs):
        nonlocal injected
        if layer == "gold" and not injected:
            injected = True
            raise OSError("injected run catalog failure")
        return update_manifest(root, layer, run_id, records, **kwargs)

    monkeypatch.setattr(medallion, "_update_manifest", fail_once)
    failed = w.latest(second_k, w.disabled)
    assert failed["failed_cutoffs"] == 1 and w.db.commits == 0
    run = _run_catalog(w.settings.medallion_dir, CUTOFF)
    assert run["completed_ks"] == [first_k]
    root = w.settings.medallion_dir
    manifests = {}
    for k in KS:
        estimate_id = run["estimate_ids"][str(k)]
        loaded = medallion.load_existing_estimate(root, estimate_id, {"estimate_id": estimate_id})
        assert loaded is not None
        manifest = root / loaded[0]["gold_estimate_manifest_path"]
        manifests[k] = manifest.read_bytes()
    monkeypatch.setattr(
        pipeline, "fetch_source_snapshot", lambda *args: pytest.fail("retry must use only Gold")
    )
    result = pipeline.retry_publication(w.disabled, run["run_id"])
    assert result["published"] and w.db.commits == 1
    assert _run_catalog(root, CUTOFF)["completed_ks"] == [4, 5]
    assert w.fits == [first_k, second_k] and len(w.fetches) == 1
    for k in KS:
        path = root / "gold/_metadata/regime_engine" / f"estimate_id={run['estimate_ids'][str(k)]}"
        assert (path / "manifest.parquet").read_bytes() == manifests[k]


@pytest.mark.parametrize("cached_k", [4, 5])
@pytest.mark.parametrize("tamper_catalog", [False, True])
@pytest.mark.parametrize("with_policy", [False, True])
@pytest.mark.parametrize("run_only_code", [False, True])
def test_fresh_partner_accepts_only_verified_legacy_cached_catalog(
    workflow, monkeypatch, cached_k, tamper_catalog, with_policy, run_only_code
):
    w = workflow
    _install_snapshot_db(w, monkeypatch)
    settings = w.disabled
    context = {}
    if with_policy:
        w.install(*(w.epoch(k) for k in KS))
        settings = w.settings
        identity = pipeline._load_identity_resolver(
            settings, load_feature_policy(settings.policy_path), logging.getLogger()
        )(CUTOFF)
        context = identity.context_options(cached_k)
    fresh_k = 9 - cached_k
    assert w.latest(cached_k, settings)["pending_partner_cutoffs"] == 1
    root = w.settings.medallion_dir
    run = _run_catalog(root, CUTOFF)
    estimate_id = run["estimate_ids"][str(cached_k)]
    summary, inference = medallion.load_existing_estimate(
        root, estimate_id, {"estimate_id": estimate_id}, **context
    )
    path = root / summary["gold_estimate_manifest_path"]
    manifest = pd.read_parquet(path)
    selected = medallion.gold_artifact_types(manifest) == "inference_summary"
    original = root / manifest.loc[selected, "path"].iloc[0]
    timeline = original.with_name(f"legacy-cached-{cached_k}.parquet")
    inference.to_parquet(timeline, index=False)
    manifest.loc[selected, "path"] = timeline.relative_to(root).as_posix()
    manifest.loc[selected, "sha256"] = medallion.sha256_file(timeline)
    manifest.loc[selected, "size_bytes"] = timeline.stat().st_size
    manifest.loc[selected, "schema_version"] = "filtered-state-timeline.v1"
    manifest.loc[selected, "record_type"] = "state_timeline"
    manifest.loc[selected, "row_count"] = len(inference)
    if run_only_code:
        import pyarrow.parquet as pq

        roles = medallion.gold_artifact_types(manifest)
        for role in ("model_parameters_json", "model_parameters"):
            index = manifest.index[roles == role][0]
            artifact = root / manifest.loc[index, "path"]
            legacy_artifact = artifact.with_name(f"legacy-no-code-{artifact.name}")
            if role == "model_parameters_json":
                data = json.loads(artifact.read_text())
                data.pop("code_sha256")
                legacy_artifact.write_text(json.dumps(data))
            else:
                pq.write_table(pq.read_table(artifact).drop(["code_sha256"]), legacy_artifact)
            manifest.loc[index, "path"] = legacy_artifact.relative_to(root).as_posix()
            manifest.loc[index, "sha256"] = medallion.sha256_file(legacy_artifact)
            manifest.loc[index, "size_bytes"] = legacy_artifact.stat().st_size
        run["lineage"].pop("code_sha256")
        if cached_k == 5:
            # Older catalogs can keep the shared source declaration only in lineage.
            run.pop("source_sha256")
        (root / "gold/_metadata/regime_engine" / f"run_id={run['run_id']}/run.json").write_text(
            json.dumps(run)
        )
    manifest.to_parquet(path, index=False)
    summary, _ = medallion.load_existing_estimate(
        root, estimate_id, {"estimate_id": estimate_id}, **context
    )
    pipeline._register_pinned_estimate(root, run["run_id"], summary)
    original_manifest = path.read_bytes()
    catalog_path = (
        root / "gold/_metadata/regime_engine" / f"run_id={run['run_id']}/manifest.parquet"
    )
    if tamper_catalog:
        catalog = pd.read_parquet(catalog_path)
        catalog.loc[catalog["record_type"] == "state_timeline", "sha256"] = "0" * 64
        catalog.to_parquet(catalog_path, index=False)
    result = w.latest(fresh_k, settings)
    assert path.read_bytes() == original_manifest
    if tamper_catalog:
        assert w.fits == [cached_k] and len(w.fetches) == 1
        assert result["failed_cutoffs"] == 1 and w.db.commits == 0
        fresh_manifest = (
            root
            / "gold/_metadata/regime_engine"
            / f"estimate_id={run['estimate_ids'][str(fresh_k)]}/manifest.parquet"
        )
        assert not fresh_manifest.exists()
        assert all(not rows for rows in w.db.rows.values())
    else:
        assert w.fits == [cached_k, fresh_k] and len(w.fetches) == 1
        assert result["newly_published_cutoffs"] == 1 and w.db.commits == 1
        catalog = pd.read_parquet(catalog_path)
        assert set(catalog["estimate_id"]) == set(run["estimate_ids"].values())
        assert "state_timeline" in set(catalog["record_type"])
        assert _run_catalog(root, CUTOFF)["completed_ks"] == [4, 5]


def test_retry_does_not_repair_completion_if_partner_source_is_invalid(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from test_pipeline_workflow import _retry_fixture

    run_root, _, _, _ = _retry_fixture(tmp_path, legacy=True)
    run_path = run_root / "run.json"
    run = json.loads(run_path.read_text())
    run["completed_ks"] = [4]
    run_path.write_text(json.dumps(run))
    before = run_path.read_bytes()
    catalog = run_root / "manifest.parquet"
    previous_catalog = catalog.read_bytes() if catalog.exists() else None
    manifest_path = (
        tmp_path / "gold/_metadata/regime_engine/estimate_id=estimate-k5/manifest.parquet"
    )
    manifest = pd.read_parquet(manifest_path)
    manifest["source_sha256"] = "wrong-source"
    manifest.to_parquet(manifest_path, index=False)
    monkeypatch.setattr(
        pipeline, "publish_models", lambda *args, **kwargs: pytest.fail("invalid pair published")
    )
    settings = SimpleNamespace(
        medallion_dir=tmp_path, destination=object(), destination_schema="regime_engine"
    )

    with pytest.raises(RuntimeError, match="identity mismatch for source_sha256"):
        pipeline.retry_publication(settings, "run-pair")
    assert run_path.read_bytes() == before
    assert (catalog.read_bytes() if catalog.exists() else None) == previous_catalog


@pytest.mark.parametrize("completed", [[4], [5], [4, 5], [5, 4]])
@pytest.mark.parametrize("field", ["code_sha256", "feature_policy_sha256", "model_config_sha256"])
@pytest.mark.parametrize("location", ["top", "lineage"])
def test_retry_rejects_conflicting_declared_hash_before_any_write(
    annotated, completed, field, location, monkeypatch
):
    w, run, _, _ = annotated
    root = w.settings.medallion_dir
    run_dir = root / "gold/_metadata/regime_engine" / f"run_id={run['run_id']}"
    path = run_dir / "run.json"
    metadata = json.loads(path.read_text())
    metadata["completed_ks"] = completed
    if len(completed) == 1:
        metadata["status"] = "partial"
    target = metadata if location == "top" else metadata["lineage"]
    target[field] = "conflicting-hash"
    path.write_text(json.dumps(metadata))
    before = {p.relative_to(run_dir): p.read_bytes() for p in run_dir.rglob("*") if p.is_file()}
    db_before = deepcopy(w.db.rows)
    monkeypatch.setattr(
        pipeline, "fetch_source_snapshot", lambda *args: pytest.fail("source must remain unused")
    )

    with pytest.raises(RuntimeError, match="identity mismatch|inconsistent"):
        pipeline.retry_publication(w.settings, run["run_id"])
    assert {
        p.relative_to(run_dir): p.read_bytes() for p in run_dir.rglob("*") if p.is_file()
    } == before
    assert w.db.rows == db_before and w.db.commits == 1


def test_retry_completion_preserves_verified_top_level_declarations(annotated):
    w, run, _, _ = annotated
    path = (
        w.settings.medallion_dir
        / "gold/_metadata/regime_engine"
        / f"run_id={run['run_id']}/run.json"
    )
    metadata = json.loads(path.read_text())
    metadata["completed_ks"] = [4]
    metadata["status"] = "partial"
    for key in ("code_sha256", "feature_policy_sha256", "model_config_sha256"):
        metadata[key] = metadata["lineage"][key]
    path.write_text(json.dumps(metadata))
    assert pipeline.retry_publication(w.settings, run["run_id"])["published"]
    result = json.loads(path.read_text())
    assert result["completed_ks"] == [4, 5] and result["status"] == "published"
    for key in ("code_sha256", "feature_policy_sha256", "model_config_sha256"):
        assert result[key] == metadata[key]


@pytest.mark.parametrize("selected_k", [4, 5])
@pytest.mark.parametrize("failed_k", [4, 5])
@pytest.mark.parametrize("failure", ["error", "missing"])
def test_published_run_survives_transient_cache_failure_without_source(
    annotated, monkeypatch, selected_k, failed_k, failure
):
    w, run, _, _ = annotated
    root = w.settings.medallion_dir
    path = root / "gold/_metadata/regime_engine" / f"run_id={run['run_id']}/run.json"
    before = path.read_bytes()
    rows_before = deepcopy(w.db.rows)
    load = pipeline.load_existing_estimate
    skip_check = publisher.has_verified_published_pair

    def fail_one(root, estimate_id, expected, **options):
        if estimate_id == run["estimate_ids"][str(failed_k)]:
            if failure == "error":
                raise OSError("transient Gold read failure")
            return None
        return load(root, estimate_id, expected, **options)

    monkeypatch.setattr(publisher, "has_verified_published_pair", lambda *args, **kwargs: False)
    monkeypatch.setattr(pipeline, "load_existing_estimate", fail_one)
    monkeypatch.setattr(
        pipeline, "fetch_source_snapshot", lambda *args: pytest.fail("source must remain unused")
    )
    feature_policy = load_feature_policy(w.settings.policy_path)
    identity = pipeline._load_identity_resolver(w.settings, feature_policy, logging.getLogger())(
        CUTOFF
    )
    result = pipeline._run_one_date(
        w.settings,
        w.full,
        CUTOFF,
        1,
        selected_k,
        False,
        False,
        feature_policy,
        pipeline._code_sha256(),
        pipeline._runtime_versions(),
        pipeline._effective_model_configuration(w.settings),
        logging.getLogger(),
        bronze_snapshot_run_id=run["lineage"].get("bronze_snapshot_run_id"),
        bronze_source_sha256=run["lineage"].get("bronze_source_snapshot_sha256"),
        cutoff_identity=identity,
    )
    assert result["failures"]
    assert path.read_bytes() == before and w.db.rows == rows_before
    assert w.db.commits == 1 and w.fits == [4, 5]

    monkeypatch.setattr(publisher, "has_verified_published_pair", skip_check)
    monkeypatch.setattr(pipeline, "load_existing_estimate", load)
    assert w.latest(selected_k)["skipped"] is True
    assert path.read_bytes() == before and w.db.rows == rows_before


@pytest.mark.parametrize("completed_k", [4, 5])
@pytest.mark.parametrize("corrupt_overlay", [False, True])
def test_partial_annotated_run_recovers_only_after_exact_verification_without_source(
    annotated, monkeypatch, completed_k, corrupt_overlay
):
    w, run, _, _ = annotated
    root = w.settings.medallion_dir
    run_dir = root / "gold/_metadata/regime_engine" / f"run_id={run['run_id']}"
    path = run_dir / "run.json"
    metadata = json.loads(path.read_text())
    metadata["completed_ks"] = [completed_k]
    metadata["status"] = "partial"
    metadata["code_sha256"] = metadata["lineage"]["code_sha256"]
    path.write_text(json.dumps(metadata))
    if corrupt_overlay:
        w.db.rows["k5"][CUTOFF][0][OVERLAY]["latest_selected_label"] = "tampered"
    before = {p.name: p.read_bytes() for p in run_dir.iterdir() if p.is_file()}
    rows_before = deepcopy(w.db.rows)
    monkeypatch.setattr(
        pipeline, "fetch_source_snapshot", lambda *args: pytest.fail("source must remain unused")
    )
    if corrupt_overlay:
        with pytest.raises(publisher.PublishedIntegrityError):
            w.latest(completed_k)
        assert {p.name: p.read_bytes() for p in run_dir.iterdir() if p.is_file()} == before
    else:
        assert w.latest(completed_k)["skipped"] is True
        repaired = json.loads(path.read_text())
        assert repaired["status"] == "published" and repaired["completed_ks"] == [4, 5]
        assert repaired["code_sha256"] == metadata["code_sha256"]
    assert w.db.rows == rows_before and w.db.commits == 1 and w.fits == [4, 5]


@pytest.mark.parametrize("completed_k", [4, 5])
@pytest.mark.parametrize("field", ["code_sha256", "feature_policy_sha256"])
def test_partial_annotated_recovery_rejects_conflicting_top_level_hash(
    annotated, monkeypatch, completed_k, field
):
    w, run, _, _ = annotated
    root = w.settings.medallion_dir
    run_dir = root / "gold/_metadata/regime_engine" / f"run_id={run['run_id']}"
    path = run_dir / "run.json"
    metadata = json.loads(path.read_text())
    metadata["completed_ks"] = [completed_k]
    metadata["status"] = "partial"
    metadata[field] = "conflicting-hash"
    path.write_text(json.dumps(metadata))
    before = {p.name: p.read_bytes() for p in run_dir.iterdir() if p.is_file()}
    rows_before = deepcopy(w.db.rows)
    monkeypatch.setattr(
        pipeline, "fetch_source_snapshot", lambda *args: pytest.fail("source must remain unused")
    )
    with pytest.raises(RuntimeError, match="inconsistent"):
        w.latest(completed_k)
    assert {p.name: p.read_bytes() for p in run_dir.iterdir() if p.is_file()} == before
    assert w.db.rows == rows_before and w.db.commits == 1


def test_partial_annotated_recovery_with_another_complete_run(annotated, monkeypatch):
    w, run, _, _ = annotated
    root = w.settings.medallion_dir
    catalog = root / "gold/_metadata/regime_engine"
    original_path = catalog / f"run_id={run['run_id']}/run.json"
    metadata = json.loads(original_path.read_text())
    duplicate_dir = catalog / "run_id=complete-copy"
    duplicate_dir.mkdir()
    duplicate = {**metadata, "run_id": "complete-copy"}
    (duplicate_dir / "run.json").write_text(json.dumps(duplicate))
    metadata["status"] = "partial"
    metadata["completed_ks"] = [5]
    original_path.write_text(json.dumps(metadata))
    before = deepcopy(w.db.rows)
    monkeypatch.setattr(
        pipeline, "fetch_source_snapshot", lambda *args: pytest.fail("source must remain unused")
    )
    assert w.latest()["skipped"] is True
    repaired = json.loads(original_path.read_text())
    assert repaired["status"] == "published" and repaired["completed_ks"] == [4, 5]
    assert w.db.rows == before and w.db.commits == 1


@pytest.mark.parametrize("first_k", [4, 5])
@pytest.mark.parametrize("location", ["top", "lineage"])
def test_fresh_partner_rejects_prior_hash_conflict_before_any_write(
    workflow, monkeypatch, first_k, location
):
    w = workflow
    _install_snapshot_db(w, monkeypatch)
    assert w.latest(first_k, w.disabled)["pending_partner_cutoffs"] == 1
    run = _run_catalog(w.settings.medallion_dir, CUTOFF)
    root = w.settings.medallion_dir
    run_dir = root / "gold/_metadata/regime_engine" / f"run_id={run['run_id']}"
    path = run_dir / "run.json"
    metadata = json.loads(path.read_text())
    target = metadata if location == "top" else metadata["lineage"]
    target["feature_policy_sha256"] = "conflicting-feature-policy"
    path.write_text(json.dumps(metadata))
    before = {p.relative_to(run_dir): p.read_bytes() for p in run_dir.rglob("*") if p.is_file()}
    lake_before = {
        p.relative_to(root): medallion.sha256_file(p) for p in root.rglob("*") if p.is_file()
    }
    rows = deepcopy(w.db.rows)
    second = 9 - first_k
    manifest = (
        root
        / "gold/_metadata/regime_engine"
        / f"estimate_id={run['estimate_ids'][str(second)]}/manifest.parquet"
    )

    result = w.latest(second, w.disabled)
    assert result["failed_cutoffs"] == 1
    assert not manifest.exists() and w.fits == [first_k] and w.db.rows == rows
    assert {
        p.relative_to(run_dir): p.read_bytes() for p in run_dir.rglob("*") if p.is_file()
    } == before
    assert {
        p.relative_to(root): medallion.sha256_file(p) for p in root.rglob("*") if p.is_file()
    } == lake_before


@pytest.mark.parametrize("first_k", [4, 5])
def test_fresh_partner_preserves_existing_run_declarations(workflow, monkeypatch, first_k):
    w = workflow
    _install_snapshot_db(w, monkeypatch)
    assert w.latest(first_k, w.disabled)["pending_partner_cutoffs"] == 1
    run = _run_catalog(w.settings.medallion_dir, CUTOFF)
    path = (
        w.settings.medallion_dir
        / "gold/_metadata/regime_engine"
        / f"run_id={run['run_id']}/run.json"
    )
    metadata = json.loads(path.read_text())
    metadata["feature_policy_sha256"] = metadata["lineage"]["feature_policy_sha256"]
    metadata["code_sha256"] = metadata["lineage"]["code_sha256"]
    metadata["retained_evidence"] = "reviewed"
    path.write_text(json.dumps(metadata))

    assert w.latest(9 - first_k, w.disabled)["newly_published_cutoffs"] == 1
    result = json.loads(path.read_text())
    assert result["feature_policy_sha256"] == metadata["feature_policy_sha256"]
    assert result["code_sha256"] == metadata["code_sha256"]
    assert result["retained_evidence"] == "reviewed"
    assert result["completed_ks"] == [4, 5]


@pytest.mark.parametrize("completed_k", [4, 5])
def test_retry_replacement_generation_verifies_active_pair_using_its_own_run(
    annotated, completed_k
):
    w, run_a, _, _ = annotated
    root = w.settings.medallion_dir
    old_rows = deepcopy(w.db.rows)
    old_overlays = _overlays(w.db)
    assert (
        pipeline.run_tuesday_backfill(w.settings, CUTOFF, CUTOFF, 1)["newly_published_cutoffs"] == 1
    )
    catalog = root / "gold/_metadata/regime_engine"
    runs = [json.loads(path.read_text()) for path in catalog.glob("run_id=*/run.json")]
    run_b = next(
        record
        for record in runs
        if record.get("as_of_date") == CUTOFF.isoformat() and record["run_id"] != run_a["run_id"]
    )
    path = catalog / f"run_id={run_b['run_id']}/run.json"
    run_b["completed_ks"] = [completed_k]
    run_b["status"] = "partial"
    path.write_text(json.dumps(run_b))
    w.db.rows = old_rows

    assert pipeline.retry_publication(w.settings, run_b["run_id"])["published"]
    for k in KS:
        payload = w.db.rows[f"k{k}"][CUTOFF][0]
        assert run_b["estimate_ids"][str(k)] in payload["gold_estimate_manifest_path"]
        assert (
            payload[OVERLAY]["target"]["manifest_sha256"]
            == payload["gold_estimate_manifest_sha256"]
        )
        assert (
            payload[OVERLAY]["target"]["manifest_sha256"]
            != old_overlays[k]["target"]["manifest_sha256"]
        )


@pytest.mark.parametrize("completed_k", [4, 5])
@pytest.mark.parametrize(
    "field", ["code_sha256", "feature_policy_sha256", "computation_generation"]
)
def test_partial_recovery_checks_every_matching_complete_run_before_writing(
    annotated, monkeypatch, completed_k, field
):
    w, run, _, _ = annotated
    root = w.settings.medallion_dir
    catalog = root / "gold/_metadata/regime_engine"
    path = catalog / f"run_id={run['run_id']}/run.json"
    record = json.loads(path.read_text())
    duplicate_dir = catalog / "run_id=conflicting-complete"
    duplicate_dir.mkdir()
    duplicate = deepcopy(record)
    duplicate["run_id"] = "conflicting-complete"
    duplicate[field] = "conflicting-value"
    (duplicate_dir / "run.json").write_text(json.dumps(duplicate))
    record["status"] = "partial"
    record["completed_ks"] = [completed_k]
    path.write_text(json.dumps(record))
    before = {p.relative_to(catalog): p.read_bytes() for p in catalog.rglob("*") if p.is_file()}
    archive = medallion._external_archive_root(root)
    archived_before = {
        p.relative_to(archive): p.read_bytes() for p in archive.rglob("*") if p.is_file()
    }
    rows = deepcopy(w.db.rows)
    identity = pipeline._load_identity_resolver(
        w.settings, load_feature_policy(w.settings.policy_path), logging.getLogger()
    )(CUTOFF)
    monkeypatch.setattr(
        pipeline, "fetch_source_snapshot", lambda *args: pytest.fail("source must remain unused")
    )

    with pytest.raises(RuntimeError, match="inconsistent"):
        pipeline._recover_partial_annotated_run(w.settings, CUTOFF, identity)
    assert {
        p.relative_to(catalog): p.read_bytes() for p in catalog.rglob("*") if p.is_file()
    } == before
    assert {
        p.relative_to(archive): p.read_bytes() for p in archive.rglob("*") if p.is_file()
    } == archived_before
    assert w.db.rows == rows and w.db.commits == 1


@pytest.mark.parametrize("first_k", [4, 5])
def test_run_compute_rejects_partner_hash_conflict_before_bronze_write(
    workflow, monkeypatch, first_k
):
    w = workflow
    _install_snapshot_db(w, monkeypatch)
    assert w.latest(first_k, w.disabled)["pending_partner_cutoffs"] == 1
    run = _run_catalog(w.settings.medallion_dir, CUTOFF)
    root = w.settings.medallion_dir
    run_dir = root / "gold/_metadata/regime_engine" / f"run_id={run['run_id']}"
    path = run_dir / "run.json"
    metadata = json.loads(path.read_text())
    metadata["feature_policy_sha256"] = "conflicting-feature-policy"
    path.write_text(json.dumps(metadata))
    before = {p.relative_to(run_dir): p.read_bytes() for p in run_dir.rglob("*") if p.is_file()}
    monkeypatch.setattr(
        pipeline, "write_bronze_snapshot", lambda *args, **kwargs: pytest.fail("Bronze write")
    )

    with pytest.raises(RuntimeError, match="inconsistent feature_policy_sha256"):
        pipeline.run_compute(w.disabled, CUTOFF, 1, selected_k=9 - first_k)
    assert w.fits == [first_k]
    assert {
        p.relative_to(run_dir): p.read_bytes() for p in run_dir.rglob("*") if p.is_file()
    } == before


@pytest.mark.parametrize("first_k", [4, 5])
def test_partial_failure_preserves_existing_top_level_declarations(workflow, monkeypatch, first_k):
    w = workflow
    _install_snapshot_db(w, monkeypatch)
    assert w.latest(first_k, w.disabled)["pending_partner_cutoffs"] == 1
    initial = _run_catalog(w.settings.medallion_dir, CUTOFF)
    assert initial["feature_policy_sha256"] == initial["lineage"]["feature_policy_sha256"]
    assert initial["code_sha256"] == initial["lineage"]["code_sha256"]
    monkeypatch.setattr(
        pipeline, "fit_model", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("fit failed"))
    )

    result = w.latest(9 - first_k, w.disabled)
    assert result["failed_cutoffs"] == 1
    partial = _run_catalog(w.settings.medallion_dir, CUTOFF)
    assert partial["status"] == "partial" and partial["completed_ks"] == [first_k]
    assert partial["feature_policy_sha256"] == initial["feature_policy_sha256"]
    assert partial["code_sha256"] == initial["code_sha256"]
    assert w.db.commits == 0


@pytest.mark.parametrize("completed_k", [4, 5])
@pytest.mark.parametrize(
    "field", ["code_sha256", "state_identity_effective_digests", "model_config"]
)
def test_direct_retry_checks_all_matching_runs_before_any_repair(annotated, completed_k, field):
    w, run, _, _ = annotated
    root = w.settings.medallion_dir
    catalog = root / "gold/_metadata/regime_engine"
    path = catalog / f"run_id={run['run_id']}/run.json"
    record = json.loads(path.read_text())
    duplicate_dir = catalog / "run_id=conflicting-complete"
    duplicate_dir.mkdir()
    duplicate = deepcopy(record)
    duplicate["run_id"] = "conflicting-complete"
    if field == "state_identity_effective_digests":
        duplicate[field] = ["a" * 64, "b" * 64]
    elif field == "model_config":
        duplicate["lineage"][field]["seeds"] = [987654]
    else:
        duplicate[field] = "conflict"
    (duplicate_dir / "run.json").write_text(json.dumps(duplicate))
    record["status"] = "partial"
    record["completed_ks"] = [completed_k]
    path.write_text(json.dumps(record))
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    archive = medallion._external_archive_root(root)
    archived = {p.relative_to(archive): p.read_bytes() for p in archive.rglob("*") if p.is_file()}
    rows = deepcopy(w.db.rows)

    with pytest.raises(RuntimeError, match="inconsistent"):
        pipeline.retry_publication(w.settings, run["run_id"])
    assert {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()} == before
    assert {
        p.relative_to(archive): p.read_bytes() for p in archive.rglob("*") if p.is_file()
    } == archived
    assert w.db.rows == rows and w.db.commits == 1


@pytest.mark.parametrize("first_k", [4, 5])
def test_fresh_partner_summary_uses_fit_lineage_not_retained_metadata(
    workflow, monkeypatch, first_k
):
    w = workflow
    _install_snapshot_db(w, monkeypatch)
    original_fit = pipeline.fit_model
    calls = []

    def fit(k, values, available, **options):
        calls.append(options["cpus"])
        return original_fit(k, values, available, **{**options, "cpus": 1})

    monkeypatch.setattr(pipeline, "fit_model", fit)
    assert w.latest(first_k, w.disabled)["pending_partner_cutoffs"] == 1
    run = _run_catalog(w.settings.medallion_dir, CUTOFF)
    path = (
        w.settings.medallion_dir
        / "gold/_metadata/regime_engine"
        / f"run_id={run['run_id']}/run.json"
    )
    record = json.loads(path.read_text())
    record["lineage"]["run_only_marker"] = "retained"
    record["lineage"]["source_vintage_note"] = "previous run-only note"
    path.write_text(json.dumps(record))

    result = pipeline.run_tuesday_backfill(
        w.disabled, CUTOFF, CUTOFF, 2, selected_k=9 - first_k, last_only=True
    )
    assert result["newly_published_cutoffs"] == 1
    fresh = _models(w.disabled, run)[9 - first_k][0]
    retained = json.loads(path.read_text())["lineage"]
    assert calls == [1, 2]
    assert fresh["requested_cpus"] == 2
    assert fresh["parallel_workers"] == min(2, len(fresh["model_config"]["seeds"]))
    assert fresh["model_config"] == pipeline._effective_model_configuration(w.disabled)
    assert fresh["model_config_sha256"] == medallion.content_sha256(fresh["model_config"])
    assert "run_only_marker" not in fresh
    assert fresh["source_vintage_note"] != "previous run-only note"
    assert retained["run_only_marker"] == "retained"
    assert retained["source_vintage_note"] == "previous run-only note"
    assert retained["requested_cpus"] == 1


@pytest.mark.parametrize("first_k", [4, 5])
@pytest.mark.parametrize("location", ["top", "lineage"])
def test_fresh_partner_rejects_conflicting_config_before_any_write(
    workflow, monkeypatch, first_k, location
):
    w = workflow
    _install_snapshot_db(w, monkeypatch)
    assert w.latest(first_k, w.disabled)["pending_partner_cutoffs"] == 1
    run = _run_catalog(w.settings.medallion_dir, CUTOFF)
    root = w.settings.medallion_dir
    path = root / "gold/_metadata/regime_engine" / f"run_id={run['run_id']}/run.json"
    record = json.loads(path.read_text())
    target = record if location == "top" else record["lineage"]
    target["model_config"] = deepcopy(record["lineage"]["model_config"])
    target["model_config"]["seeds"] = [987654]
    path.write_text(json.dumps(record))
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    rows = deepcopy(w.db.rows)

    assert w.latest(9 - first_k, w.disabled)["failed_cutoffs"] == 1
    assert w.fits == [first_k] and w.db.rows == rows
    assert {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("completed_k", [4, 5])
def test_direct_retry_accepts_consistent_matching_complete_run(annotated, completed_k):
    w, run, _, _ = annotated
    catalog = w.settings.medallion_dir / "gold/_metadata/regime_engine"
    path = catalog / f"run_id={run['run_id']}/run.json"
    record = json.loads(path.read_text())
    duplicate_dir = catalog / "run_id=consistent-complete"
    duplicate_dir.mkdir()
    duplicate = deepcopy(record)
    duplicate["run_id"] = "consistent-complete"
    (duplicate_dir / "run.json").write_text(json.dumps(duplicate))
    record["status"] = "partial"
    record["completed_ks"] = [completed_k]
    path.write_text(json.dumps(record))

    assert pipeline.retry_publication(w.settings, run["run_id"])["published"]
    assert json.loads(path.read_text())["completed_ks"] == [4, 5]


@pytest.mark.parametrize("action", ["last_only", "replacement"])
@pytest.mark.parametrize("completed_k", [4, 5])
@pytest.mark.parametrize("annotated_rows", [False, True])
def test_active_pair_conflicting_identity_candidate_blocks_reconciliation_and_replacement(
    annotated, monkeypatch, action, completed_k, annotated_rows
):
    w, active, _, _ = annotated
    root = w.settings.medallion_dir
    if not annotated_rows:
        for k in KS:
            del w.db.rows[f"k{k}"][CUTOFF][0][OVERLAY]
    active_rows = deepcopy(w.db.rows)
    catalog = root / "gold/_metadata/regime_engine"
    target = None
    if action == "replacement":
        assert (
            pipeline.run_tuesday_backfill(w.settings, CUTOFF, CUTOFF, 1)["newly_published_cutoffs"]
            == 1
        )
        records = [json.loads(p.read_text()) for p in catalog.glob("run_id=*/run.json")]
        target = next(
            r
            for r in records
            if r.get("as_of_date") == CUTOFF.isoformat() and r["run_id"] != active["run_id"]
        )
        target_path = catalog / f"run_id={target['run_id']}/run.json"
        target["status"] = "partial"
        target["completed_ks"] = [completed_k]
        target_path.write_text(json.dumps(target))
        w.db.rows = active_rows
    else:
        (catalog / f"run_id={active['run_id']}/publication.json").unlink()
    duplicate = deepcopy(active)
    duplicate["run_id"] = "conflicting-active"
    duplicate["state_identity_effective_digests"] = ["a" * 64, "b" * 64]
    duplicate_dir = catalog / "run_id=conflicting-active"
    duplicate_dir.mkdir()
    (duplicate_dir / "run.json").write_text(json.dumps(duplicate))
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    archive = medallion._external_archive_root(root)
    archived = {p.relative_to(archive): p.read_bytes() for p in archive.rglob("*") if p.is_file()}
    commits = w.db.commits
    monkeypatch.setattr(
        pipeline, "fetch_source_snapshot", lambda *args: pytest.fail("source fetch")
    )

    with pytest.raises(publisher.PublishedIntegrityError, match="inconsistent"):
        if action == "last_only":
            w.latest()
        else:
            pipeline.retry_publication(w.settings, target["run_id"])
    assert {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()} == before
    assert {
        p.relative_to(archive): p.read_bytes() for p in archive.rglob("*") if p.is_file()
    } == archived
    assert w.db.rows == active_rows and w.db.commits == commits


@pytest.mark.parametrize("first_k", [4, 5])
@pytest.mark.parametrize("location", ["top", "lineage"])
def test_fresh_partner_rejects_canonically_distinct_equal_config(
    workflow, monkeypatch, first_k, location
):
    w = workflow
    _install_snapshot_db(w, monkeypatch)
    assert w.latest(first_k, w.disabled)["pending_partner_cutoffs"] == 1
    run = _run_catalog(w.settings.medallion_dir, CUTOFF)
    root = w.settings.medallion_dir
    path = root / "gold/_metadata/regime_engine" / f"run_id={run['run_id']}/run.json"
    record = json.loads(path.read_text())
    target = record if location == "top" else record["lineage"]
    config = deepcopy(record["lineage"]["model_config"])
    assert config["means_prior"] == 0.0
    config["means_prior"] = False
    assert config == record["lineage"]["model_config"]
    target["model_config"] = config
    path.write_text(json.dumps(record))
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    rows = deepcopy(w.db.rows)

    assert w.latest(9 - first_k, w.disabled)["failed_cutoffs"] == 1
    assert w.fits == [first_k] and w.db.rows == rows
    assert {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("completed_k", [4, 5])
@pytest.mark.parametrize("location", ["top", "lineage"])
def test_direct_retry_rejects_canonically_distinct_equal_config(annotated, completed_k, location):
    w, run, _, _ = annotated
    root = w.settings.medallion_dir
    path = root / "gold/_metadata/regime_engine" / f"run_id={run['run_id']}/run.json"
    record = json.loads(path.read_text())
    target = record if location == "top" else record["lineage"]
    config = deepcopy(record["lineage"]["model_config"])
    config["means_prior"] = False
    assert config == record["lineage"]["model_config"]
    target["model_config"] = config
    record["status"] = "partial"
    record["completed_ks"] = [completed_k]
    path.write_text(json.dumps(record))
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    archive = medallion._external_archive_root(root)
    archived = {p.relative_to(archive): p.read_bytes() for p in archive.rglob("*") if p.is_file()}
    rows = deepcopy(w.db.rows)

    with pytest.raises(RuntimeError, match="inconsistent model_config"):
        pipeline.retry_publication(w.settings, run["run_id"])
    assert {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()} == before
    assert {
        p.relative_to(archive): p.read_bytes() for p in archive.rglob("*") if p.is_file()
    } == archived
    assert w.db.rows == rows


def _add_conflicting_active_run(root, active):
    catalog = root / "gold/_metadata/regime_engine"
    duplicate = deepcopy(active)
    duplicate["run_id"] = "conflicting-active-transaction"
    duplicate["state_identity_effective_digests"] = ["a" * 64, "b" * 64]
    duplicate_dir = catalog / "run_id=conflicting-active-transaction"
    duplicate_dir.mkdir()
    (duplicate_dir / "run.json").write_text(json.dumps(duplicate))


@pytest.mark.parametrize("reviewed", [False, True])
def test_full_recompute_validates_unannotated_active_pair_in_write_transaction(
    annotated, monkeypatch, reviewed
):
    w, active, _, _ = annotated
    for k in KS:
        del w.db.rows[f"k{k}"][CUTOFF][0][OVERLAY]
    before = deepcopy(w.db.rows)
    _add_conflicting_active_run(w.settings.medallion_dir, active)
    attempts = []

    class TrackingConnection(_SnapshotConnection):
        def executemany(self, query, params):
            attempts.append(_table_from_query(query))
            return super().executemany(query, params)

    monkeypatch.setattr(publisher.psycopg, "connect", lambda **_: TrackingConnection(w.db))
    commits = w.db.commits
    result = pipeline.run_tuesday_backfill(
        w.settings if reviewed else w.disabled, CUTOFF, CUTOFF, 1
    )
    assert result["failed_cutoffs"] == 1
    assert w.db.rows == before and w.db.commits == commits
    assert attempts == [] and w.db.rollbacks >= 1


@pytest.mark.parametrize("reviewed", [False, True])
def test_retry_checks_unannotated_pair_switched_after_preflight_inside_transaction(
    annotated, monkeypatch, reviewed
):
    w, run_a, _, _ = annotated
    settings = w.settings if reviewed else w.disabled
    for k in KS:
        del w.db.rows[f"k{k}"][CUTOFF][0][OVERLAY]
    rows_a = deepcopy(w.db.rows)
    assert (
        pipeline.run_tuesday_backfill(settings, CUTOFF, CUTOFF, 1)["newly_published_cutoffs"] == 1
    )
    catalog = settings.medallion_dir / "gold/_metadata/regime_engine"
    records = [json.loads(path.read_text()) for path in catalog.glob("run_id=*/run.json")]
    run_b = next(
        record
        for record in records
        if record.get("as_of_date") == CUTOFF.isoformat() and record["run_id"] != run_a["run_id"]
    )
    rows_b = deepcopy(w.db.rows)
    _add_conflicting_active_run(settings.medallion_dir, run_a)
    events = []

    class TrackingConnection(_SnapshotConnection):
        def executemany(self, query, params):
            events.append("upsert")
            return super().executemany(query, params)

    def connect(**options):
        name = options["application_name"]
        if name == "regime-engine-retry-check":
            assert w.db.rows == rows_b
            events.append("preflight")
        elif name == "regime-engine-publisher":
            assert "preflight" in events
            w.db.rows = deepcopy(rows_a)
            events.append("switched")
        return TrackingConnection(w.db)

    monkeypatch.setattr(publisher.psycopg, "connect", connect)
    commits = w.db.commits
    with pytest.raises(publisher.PublishedIntegrityError, match="inconsistent"):
        pipeline.retry_publication(settings, run_b["run_id"])
    assert events == ["preflight", "switched"]
    assert w.db.rows == rows_a and w.db.commits == commits and w.db.rollbacks >= 1


def test_weekly_jobs_keep_separate_generations_when_code_hash_changes(workflow, monkeypatch):
    w = workflow
    _install_snapshot_db(w, monkeypatch)
    assert w.latest(4, w.disabled)["pending_partner_cutoffs"] == 1
    monkeypatch.setattr(pipeline, "_code_sha256", lambda: "different-deployment")
    assert w.latest(5, w.disabled)["pending_partner_cutoffs"] == 1
    assert w.db.commits == 0
    monkeypatch.setattr(pipeline, "_code_sha256", lambda: "test-code")
    assert w.latest(5, w.disabled)["newly_published_cutoffs"] == 1
    assert w.db.commits == 1


@pytest.mark.parametrize("location", ["top", "lineage"])
def test_runtime_version_conflicting_candidate_rejected_by_publisher_and_backfill(
    annotated, monkeypatch, location
):
    from regime_engine import retrospective_backfill as backfill

    w, run, policy, models = annotated
    root = w.settings.medallion_dir
    catalog = root / "gold/_metadata/regime_engine"
    duplicate = deepcopy(run)
    duplicate["run_id"] = "conflicting-runtime"
    container = duplicate if location == "top" else duplicate["lineage"]
    container["runtime_versions"] = deepcopy(run["lineage"]["runtime_versions"])
    container["runtime_versions"]["python"] = "conflicting-python"
    path = catalog / "run_id=conflicting-runtime"
    path.mkdir()
    (path / "run.json").write_text(json.dumps(duplicate))
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    rows = deepcopy(w.db.rows)
    monkeypatch.setattr(publisher.psycopg, "connect", lambda **_: pytest.fail("database access"))

    with pytest.raises((RuntimeError, publisher.PublishedIntegrityError), match="runtime_versions"):
        publisher.publish_models(
            w.settings.destination,
            w.settings.destination_schema,
            CUTOFF,
            models,
            medallion_dir=root,
            identity_policy=policy,
        )
    candidates = [
        backfill._RunEvidence(run, True, True),
        backfill._RunEvidence(duplicate, False, True),
    ]
    with pytest.raises(RuntimeError, match="runtime_versions"):
        backfill._verify_lineage(candidates, [models[k][0] for k in KS])
    assert w.db.rows == rows
    assert {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()} == before


def test_shared_runtime_validator_accepts_legacy_omission(annotated):
    from regime_engine import retrospective_backfill as backfill

    _, run, _, models = annotated
    legacy = deepcopy(run)
    legacy.pop("runtime_versions", None)
    legacy["lineage"].pop("runtime_versions", None)
    summaries = [deepcopy(models[k][0]) for k in KS]
    for summary in summaries:
        summary.pop("runtime_versions", None)
    publisher._validate_run_hashes(legacy, summaries)
    backfill._verify_lineage([backfill._RunEvidence(legacy, True, True)], summaries)


@pytest.mark.parametrize("first_k", [4, 5])
@pytest.mark.parametrize("location", ["top", "lineage"])
def test_fresh_partner_rejects_conflicting_runtime_before_writes(
    workflow, monkeypatch, first_k, location
):
    w = workflow
    _install_snapshot_db(w, monkeypatch)
    assert w.latest(first_k, w.disabled)["pending_partner_cutoffs"] == 1
    run = _run_catalog(w.settings.medallion_dir, CUTOFF)
    root = w.settings.medallion_dir
    path = root / "gold/_metadata/regime_engine" / f"run_id={run['run_id']}/run.json"
    record = json.loads(path.read_text())
    target = record if location == "top" else record["lineage"]
    target["runtime_versions"] = deepcopy(record["lineage"]["runtime_versions"])
    target["runtime_versions"]["python"] = "conflicting-python"
    path.write_text(json.dumps(record))
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    rows = deepcopy(w.db.rows)
    assert w.latest(9 - first_k, w.disabled)["failed_cutoffs"] == 1
    assert w.db.rows == rows and w.fits == [first_k]
    assert {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("missing_k", [4, 5])
def test_declared_runtime_requires_evidence_in_both_gold_summaries(annotated, missing_k):
    _, run, _, models = annotated
    summaries = [deepcopy(models[k][0]) for k in KS]
    summaries[KS.index(missing_k)].pop("runtime_versions")
    with pytest.raises(RuntimeError, match="runtime_versions"):
        publisher._validate_run_hashes(run, summaries)


@pytest.mark.parametrize("declarations", ["omitted", "partial"])
@pytest.mark.parametrize("changed_k", [4, 5])
def test_shared_validator_rejects_conflicting_gold_runtime_without_run_declaration(
    annotated, declarations, changed_k
):
    from regime_engine import retrospective_backfill as backfill

    w, run, _, models = annotated
    candidate = deepcopy(run)
    candidate.pop("runtime_versions", None)
    candidate["lineage"].pop("runtime_versions", None)
    summaries = [deepcopy(models[k][0]) for k in KS]
    if declarations == "partial":
        candidate["lineage"]["runtime_versions"] = {
            "numpy": summaries[0]["runtime_versions"]["numpy"]
        }
    summaries[KS.index(changed_k)]["runtime_versions"]["python"] = "conflicting-python"
    with pytest.raises(RuntimeError, match="inconsistent runtime_versions"):
        publisher._validate_run_hashes(candidate, summaries)
    path = (
        w.settings.medallion_dir
        / "gold/_metadata/regime_engine"
        / f"run_id={run['run_id']}/run.json"
    )
    path.write_text(json.dumps(candidate))
    with pytest.raises(RuntimeError, match="inconsistent runtime_versions"):
        publisher._has_gold_pair_lineage(
            w.settings.medallion_dir,
            {k: run["estimate_ids"][str(k)] for k in KS},
            dict(zip(KS, summaries, strict=True)),
            CUTOFF,
        )
    with pytest.raises(RuntimeError, match="inconsistent runtime_versions"):
        backfill._verify_lineage([backfill._RunEvidence(candidate, True, True)], summaries)


@pytest.mark.parametrize("missing_k", [4, 5])
@pytest.mark.parametrize("missing", ["field", "component", "null_field", "null_component"])
def test_shared_validator_accepts_missing_legacy_gold_runtime(annotated, missing_k, missing):
    from regime_engine import retrospective_backfill as backfill

    _, run, _, models = annotated
    candidate = deepcopy(run)
    candidate.pop("runtime_versions", None)
    candidate["lineage"].pop("runtime_versions", None)
    summaries = [deepcopy(models[k][0]) for k in KS]
    if missing == "field":
        summaries[KS.index(missing_k)].pop("runtime_versions")
    elif missing == "component":
        summaries[KS.index(missing_k)]["runtime_versions"].pop("python")
    elif missing == "null_field":
        summaries[KS.index(missing_k)]["runtime_versions"] = None
    else:
        summaries[KS.index(missing_k)]["runtime_versions"]["python"] = None
    publisher._validate_run_hashes(candidate, summaries)
    backfill._verify_lineage([backfill._RunEvidence(candidate, True, True)], summaries)


@pytest.mark.parametrize("field,component", list(publisher._RUNTIME_SCALAR_KEYS.items()))
@pytest.mark.parametrize("location", ["run", "lineage", "k4", "k5"])
def test_scalar_runtime_declarations_cannot_contradict_maps_or_gold(field, component, location):
    from regime_engine import retrospective_backfill as backfill

    run = {"source_sha256": "source", "lineage": {"source_sha256": "source"}}
    summaries = [{"source_sha256": "source", "runtime_versions": {component: "1.0"}} for _ in KS]
    container = {
        "run": run,
        "lineage": run["lineage"],
        "k4": summaries[0],
        "k5": summaries[1],
    }[location]
    container[field] = "different"
    with pytest.raises(RuntimeError, match="inconsistent runtime_versions"):
        publisher._validate_run_hashes(run, summaries)
    with pytest.raises(RuntimeError, match="inconsistent runtime_versions"):
        backfill._verify_lineage([backfill._RunEvidence(run, False, True)], summaries)


def test_scalar_runtime_legacy_omissions_and_scalar_only_evidence():
    run = {"source_sha256": "source", "lineage": {"source_sha256": "source"}}
    summaries = [
        {"source_sha256": "source", "python_version": "3.15"},
        {"source_sha256": "source"},
    ]
    publisher._validate_run_hashes(run, summaries)
    run["lineage"]["python_version"] = "3.15"
    publisher._validate_run_hashes(run, summaries)
    run["lineage"]["python_version"] = "3.14"
    with pytest.raises(RuntimeError, match="inconsistent runtime_versions"):
        publisher._validate_run_hashes(run, summaries)


@pytest.mark.parametrize("first_k", [4, 5])
@pytest.mark.parametrize("location", ["run", "lineage"])
def test_fresh_partner_rejects_conflicting_scalar_runtime_before_writes(
    workflow, monkeypatch, first_k, location
):
    w = workflow
    _install_snapshot_db(w, monkeypatch)
    assert w.latest(first_k, w.disabled)["pending_partner_cutoffs"] == 1
    run = _run_catalog(w.settings.medallion_dir, CUTOFF)
    root = w.settings.medallion_dir
    path = root / "gold/_metadata/regime_engine" / f"run_id={run['run_id']}/run.json"
    record = json.loads(path.read_text())
    target = record if location == "run" else record["lineage"]
    target["python_version"] = "conflicting-python"
    path.write_text(json.dumps(record))
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert w.latest(9 - first_k, w.disabled)["failed_cutoffs"] == 1
    assert w.fits == [first_k] and w.db.commits == 0
    assert {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("location", ["run", "lineage"])
def test_retry_rejects_sibling_scalar_runtime_conflict_before_writes(annotated, location):
    w, run, _, _ = annotated
    root = w.settings.medallion_dir
    duplicate = deepcopy(run)
    duplicate["run_id"] = "scalar-runtime-conflict"
    target = duplicate if location == "run" else duplicate["lineage"]
    target["python_version"] = "conflicting-python"
    directory = root / "gold/_metadata/regime_engine/run_id=scalar-runtime-conflict"
    directory.mkdir()
    (directory / "run.json").write_text(json.dumps(duplicate))
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    rows = deepcopy(w.db.rows)
    with pytest.raises(RuntimeError, match="inconsistent runtime_versions"):
        pipeline.retry_publication(w.settings, run["run_id"])
    assert w.db.rows == rows and w.db.commits == 1
    assert {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("receiptless", [False, True])
def test_conflicting_runtime_scalars_across_candidates_rejected_without_gold_component(
    annotated, reverse, receiptless
):
    from regime_engine import retrospective_backfill as backfill

    w, run, _, models = annotated
    root = w.settings.medallion_dir
    summaries = [deepcopy(models[k][0]) for k in KS]
    for summary in summaries:
        summary["runtime_versions"].pop("python")
        summary.pop("python_version", None)
    first = deepcopy(run)
    first["lineage"]["runtime_versions"].pop("python")
    first["lineage"]["python_version"] = "3.14"
    second = deepcopy(first)
    second["run_id"] = "runtime-sibling"
    second["lineage"].pop("python_version")
    second["python_version"] = "3.15"
    catalog = root / "gold/_metadata/regime_engine"
    (catalog / f"run_id={run['run_id']}/run.json").write_text(json.dumps(first))
    sibling = catalog / "run_id=runtime-sibling"
    sibling.mkdir()
    (sibling / "run.json").write_text(json.dumps(second))
    ids = {k: run["estimate_ids"][str(k)] for k in KS}
    # Each claim is individually compatible with the available Gold evidence.
    publisher._validate_run_hashes(first, summaries)
    publisher._validate_run_hashes(second, summaries)
    with pytest.raises(RuntimeError, match="inconsistent runtime_versions"):
        publisher._has_gold_pair_lineage(root, ids, dict(zip(KS, summaries, strict=True)), CUTOFF)
    with pytest.raises(RuntimeError, match="inconsistent runtime_versions"):
        publisher._validate_matching_run_candidates(
            root, CUTOFF, {str(k): ids[k] for k in KS}, summaries, None, None
        )
    candidates = [
        backfill._RunEvidence(first, True, True),
        backfill._RunEvidence(second, not receiptless, True),
    ]
    if reverse:
        candidates.reverse()
    with pytest.raises(RuntimeError, match="inconsistent runtime_versions"):
        backfill._verify_lineage(candidates, summaries)


@pytest.mark.parametrize("scalar_ks", [(4, 5), (4,), (5,)])
def test_run_runtime_map_accepts_gold_scalar_evidence(annotated, scalar_ks):
    from regime_engine import retrospective_backfill as backfill

    w, run, _, models = annotated
    summaries = [deepcopy(models[k][0]) for k in KS]
    for k in scalar_ks:
        summary = summaries[KS.index(k)]
        version = summary["runtime_versions"].pop("python")
        summary["python_version"] = version
    publisher._validate_run_hashes(run, summaries)
    ids = {k: run["estimate_ids"][str(k)] for k in KS}
    assert publisher._has_gold_pair_lineage(
        w.settings.medallion_dir, ids, dict(zip(KS, summaries, strict=True)), CUTOFF
    )
    backfill._verify_lineage([backfill._RunEvidence(run, True, True)], summaries)
    summaries[0]["runtime_versions"].pop("python", None)
    summaries[0].pop("python_version", None)
    with pytest.raises(RuntimeError, match="inconsistent runtime_versions"):
        publisher._validate_run_hashes(run, summaries)


def test_writer_persists_explicit_code_hash_when_lineage_omits_it(tmp_path):
    from test_medallion_coverage import _write

    _write(tmp_path, "2026-01-02", "direct-estimate")
    summary, _ = medallion.load_existing_estimate(
        tmp_path, "direct-estimate", {"estimate_id": "direct-estimate", "code_sha256": "code-hash"}
    )
    assert summary["code_sha256"] == "code-hash"
    path = tmp_path / "gold/_metadata/regime_engine/run_id=run-fixed/run.json"
    run = json.loads(path.read_text())
    assert run["code_sha256"] == "code-hash"
    assert "code_sha256" not in run["lineage"]


def test_retry_and_last_only_accept_verified_run_only_legacy_code(annotated, monkeypatch):
    import pyarrow.parquet as pq

    w, run, policy, models = annotated
    root = w.settings.medallion_dir
    run_path = root / "gold/_metadata/regime_engine" / f"run_id={run['run_id']}/run.json"
    run["lineage"].pop("code_sha256")
    run_path.write_text(json.dumps(run))
    for k in KS:
        summary = models[k][0]
        manifest_path = root / summary["gold_estimate_manifest_path"]
        manifest = pd.read_parquet(manifest_path)
        roles = medallion.gold_artifact_types(manifest)
        for role in ("model_parameters_json", "model_parameters"):
            index = manifest.index[roles == role][0]
            path = root / manifest.loc[index, "path"]
            if role == "model_parameters_json":
                data = json.loads(path.read_text())
                data.pop("code_sha256")
                path.write_text(json.dumps(data))
            else:
                pq.write_table(pq.read_table(path).drop(["code_sha256"]), path)
            manifest.loc[index, "sha256"] = medallion.sha256_file(path)
            manifest.loc[index, "size_bytes"] = path.stat().st_size
        manifest.to_parquet(manifest_path, index=False)
        loaded = medallion.load_existing_estimate(
            root, run["estimate_ids"][str(k)], {"estimate_id": run["estimate_ids"][str(k)]}
        )
        assert loaded is not None and "code_sha256" not in loaded[0]
        [(_, payload)] = publisher.make_records(*loaded, CUTOFF)
        payload[OVERLAY] = policy.map_retrospective(*loaded)
        published_at = w.db.rows[f"k{k}"][CUTOFF][1]
        w.db.rows[f"k{k}"][CUTOFF] = payload, published_at
    rows = deepcopy(w.db.rows)
    monkeypatch.setattr(
        pipeline, "fetch_source_snapshot", lambda *args: pytest.fail("source fetch")
    )
    assert w.latest()["skipped"]
    assert pipeline.retry_publication(w.settings, run["run_id"])["published"]
    assert w.db.rows == rows


@pytest.mark.parametrize("location", ["fit", "run"])
def test_writer_rejects_conflicting_code_declarations_before_writes(tmp_path, location):
    from test_medallion_coverage import FEATURES, _result, _snapshot

    source = _snapshot()
    matrix = (
        source.long.loc[source.long["feature_name"].isin(FEATURES)]
        .pivot(index="timestamp_m1", columns="feature_name", values="value")
        .reindex(columns=FEATURES)
        .dropna()
    )
    lineage = {"code_sha256": "other"} if location == "fit" else {}
    run_lineage = {"code_sha256": "other"} if location == "run" else None
    root = tmp_path / "lake"
    with pytest.raises(ValueError, match="code_sha256 differs"):
        medallion.write_medallion(
            root,
            "run",
            date(2026, 1, 9),
            source,
            "policy",
            "source",
            "code-hash",
            {4: "estimate-k4"},
            lineage,
            {4: ("model-k4", FEATURES, "tuple", _result(matrix))},
            persist_bronze=False,
            run_metadata_lineage=run_lineage,
        )
    assert not root.exists()


@pytest.mark.parametrize("annotated_rows", [False, True])
@pytest.mark.parametrize("defect", ["wrong_run_id", "stale_cutoff", "foreign_run_claim"])
def test_last_only_rejects_contradictory_receipt_before_skip_or_repair(
    annotated, monkeypatch, annotated_rows, defect
):
    w, run, _, _ = annotated
    if not annotated_rows:
        for k in KS:
            w.db.rows[f"k{k}"][CUTOFF][0].pop(OVERLAY)
    root = w.settings.medallion_dir
    catalog = root / "gold/_metadata/regime_engine"
    source = catalog / f"run_id={run['run_id']}"
    receipt_path = source / "publication.json"
    receipt = json.loads(receipt_path.read_text())
    if defect == "wrong_run_id":
        receipt["run_id"] = "other"
        receipt_path.write_text(json.dumps(receipt))
    else:
        sibling = catalog / "run_id=stale-receipt"
        sibling.mkdir()
        other = deepcopy(run)
        other["run_id"] = "stale-receipt"
        other["as_of_date"] = NEXT.isoformat()
        if defect == "foreign_run_claim":
            other["estimate_ids"] = {"4": "foreign-k4", "5": "foreign-k5"}
            other["as_of_date"] = CUTOFF.isoformat()
        (sibling / "run.json").write_text(json.dumps(other))
        receipt["run_id"] = run["run_id"] if defect == "foreign_run_claim" else "stale-receipt"
        if defect == "foreign_run_claim":
            receipt["estimate_ids"] = None
        (sibling / "publication.json").write_text(json.dumps(receipt))
    before = {p.relative_to(catalog): p.read_bytes() for p in catalog.rglob("*") if p.is_file()}
    rows = deepcopy(w.db.rows)
    monkeypatch.setattr(
        pipeline, "fetch_source_snapshot", lambda *args: pytest.fail("source fetch")
    )
    with pytest.raises(RuntimeError, match="receipt.*contradicts"):
        w.latest()
    assert w.db.rows == rows and w.db.commits == 1
    assert {
        p.relative_to(catalog): p.read_bytes() for p in catalog.rglob("*") if p.is_file()
    } == before


def test_last_only_accepts_null_legacy_receipt_identity(annotated, monkeypatch):
    w, run, _, _ = annotated
    root = w.settings.medallion_dir
    path = root / "gold/_metadata/regime_engine" / f"run_id={run['run_id']}/publication.json"
    receipt = json.loads(path.read_text())
    receipt.update(run_id=None, estimate_ids=None, as_of_date=None)
    path.write_text(json.dumps(receipt))
    before_receipt = path.read_bytes()
    rows = deepcopy(w.db.rows)
    monkeypatch.setattr(
        pipeline, "fetch_source_snapshot", lambda *args: pytest.fail("source fetch")
    )
    assert w.latest()["skipped"]
    assert w.db.rows == rows and w.db.commits == 1
    assert path.read_bytes() == before_receipt


@pytest.mark.parametrize("cached_k", [4, 5])
def test_fresh_partner_rejects_conflicting_run_code_before_artifacts(
    workflow, monkeypatch, cached_k
):
    w = workflow
    _install_snapshot_db(w, monkeypatch)
    assert w.latest(cached_k, w.disabled)["pending_partner_cutoffs"] == 1
    root = w.settings.medallion_dir
    run = _run_catalog(root, CUTOFF)
    path = root / "gold/_metadata/regime_engine" / f"run_id={run['run_id']}/run.json"
    record = json.loads(path.read_text())
    record["code_sha256"] = "conflicting-code"
    path.write_text(json.dumps(record))
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert w.latest(9 - cached_k, w.disabled)["failed_cutoffs"] == 1
    assert w.fits == [cached_k] and w.db.commits == 0
    assert {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("affected", ["target", "active"])
@pytest.mark.parametrize("defect", ["wrong_run_id", "foreign_claim"])
def test_direct_retry_rejects_receipt_conflict_before_any_write(annotated, affected, defect):
    w, run_a, _, _ = annotated
    root = w.settings.medallion_dir
    rows_a = deepcopy(w.db.rows)
    assert (
        pipeline.run_tuesday_backfill(w.settings, CUTOFF, CUTOFF, 1)["newly_published_cutoffs"] == 1
    )
    catalog = root / "gold/_metadata/regime_engine"
    records = [json.loads(path.read_text()) for path in catalog.glob("run_id=*/run.json")]
    run_b = next(
        record
        for record in records
        if record.get("as_of_date") == CUTOFF.isoformat() and record["run_id"] != run_a["run_id"]
    )
    w.db.rows = rows_a
    selected = run_b if affected == "target" else run_a
    directory = catalog / f"run_id={selected['run_id']}"
    receipt_path = directory / "publication.json"
    receipt = json.loads(receipt_path.read_text())
    if defect == "wrong_run_id":
        receipt["run_id"] = "wrong-run"
        receipt_path.write_text(json.dumps(receipt))
    else:
        foreign = deepcopy(selected)
        foreign["run_id"] = "foreign-retry-receipt"
        foreign["estimate_ids"] = {"4": "foreign-k4", "5": "foreign-k5"}
        foreign["lineage"]["estimate_ids"] = foreign["estimate_ids"]
        foreign_dir = catalog / "run_id=foreign-retry-receipt"
        foreign_dir.mkdir()
        (foreign_dir / "run.json").write_text(json.dumps(foreign))
        receipt.update(run_id=selected["run_id"], estimate_ids=None)
        (foreign_dir / "publication.json").write_text(json.dumps(receipt))
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    archive = medallion._external_archive_root(root)
    archived = {p.relative_to(archive): p.read_bytes() for p in archive.rglob("*") if p.is_file()}
    commits = w.db.commits

    with pytest.raises(RuntimeError, match="receipt.*contradicts"):
        pipeline.retry_publication(w.settings, run_b["run_id"])
    assert w.db.rows == rows_a and w.db.commits == commits
    assert {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()} == before
    assert {
        p.relative_to(archive): p.read_bytes() for p in archive.rglob("*") if p.is_file()
    } == archived


def test_direct_retry_accepts_null_legacy_receipt_identity(annotated):
    w, run, _, _ = annotated
    root = w.settings.medallion_dir
    path = root / "gold/_metadata/regime_engine" / f"run_id={run['run_id']}/publication.json"
    receipt = json.loads(path.read_text())
    receipt.update(run_id=None, estimate_ids=None, as_of_date=None)
    path.write_text(json.dumps(receipt))
    overlays = _overlays(w.db)
    assert pipeline.retry_publication(w.settings, run["run_id"])["published"]
    assert _overlays(w.db) == overlays


@pytest.mark.parametrize("annotated_active", [False, True])
def test_retry_rechecks_transaction_pair_receipt_after_preflight_switch(
    annotated, monkeypatch, annotated_active
):
    w, run_a, _, _ = annotated
    if not annotated_active:
        for k in KS:
            w.db.rows[f"k{k}"][CUTOFF][0].pop(OVERLAY)
    rows_a = deepcopy(w.db.rows)
    assert (
        pipeline.run_tuesday_backfill(w.settings, CUTOFF, CUTOFF, 1)["newly_published_cutoffs"] == 1
    )
    root = w.settings.medallion_dir
    catalog = root / "gold/_metadata/regime_engine"
    records = [json.loads(path.read_text()) for path in catalog.glob("run_id=*/run.json")]
    run_b = next(
        item
        for item in records
        if item.get("as_of_date") == CUTOFF.isoformat() and item["run_id"] != run_a["run_id"]
    )
    rows_b = deepcopy(w.db.rows)
    receipt_path = catalog / f"run_id={run_a['run_id']}/publication.json"
    receipt = json.loads(receipt_path.read_text())
    receipt["run_id"] = "wrong-run"
    receipt_path.write_text(json.dumps(receipt))
    before_receipt = receipt_path.read_bytes()
    events = []
    connections = []

    class TrackingConnection(_SnapshotConnection):
        def executemany(self, query, params):
            events.append("upsert")
            return super().executemany(query, params)

    def connect(**options):
        name = options["application_name"]
        if name == "regime-engine-retry-check":
            assert w.db.rows == rows_b
            events.append("preflight")
        elif name == "regime-engine-publisher":
            assert events == ["preflight"]
            w.db.rows = deepcopy(rows_a)
            events.append("concurrent-switch")
        connection = TrackingConnection(w.db)
        connections.append(connection)
        return connection

    monkeypatch.setattr(publisher.psycopg, "connect", connect)
    commits = w.db.commits
    with pytest.raises(RuntimeError, match="receipt.*contradicts"):
        pipeline.retry_publication(w.settings, run_b["run_id"])
    assert events == ["preflight", "concurrent-switch"]
    assert len(connections) == 2 and connections[0] is not connections[1]
    assert w.db.rows == rows_a and w.db.commits == commits
    assert receipt_path.read_bytes() == before_receipt
