from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import psycopg
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from psycopg import sql
from test_medallion_coverage import FEATURES, _result, _snapshot
from test_summary_migration import postgres_targets as postgres_targets

from regime_engine import identity_policy as identity_policy_module
from regime_engine.config import DatabaseSettings
from regime_engine.dates import exclusive_cutoff
from regime_engine.identity_policy import IdentityEpoch, feature_tuple_sha256
from regime_engine.medallion import (
    gold_artifact_types,
    load_existing_estimate,
    load_verified_model_estimate,
    migrate_gold_summaries,
    model_summary,
    reconcile_gold_run_manifest,
    register_estimate_in_run,
    sha256_file,
    validate_state_identity,
    write_medallion,
)
from regime_engine.policy import FeatureSet, canonical_json
from regime_engine.publisher import (
    PublishedIntegrityError,
    VerifiedIdentityPolicy,
    _has_gold_pair_lineage,
    has_verified_published_pair,
    make_records,
    publish_models,
)
from regime_engine.state_identity import map_state_identity
from regime_engine.state_matching import compare_summaries

ANCHOR_DATE = date(2026, 1, 13)
AS_OF = date(2026, 1, 20)
FEATURE_HASH = feature_tuple_sha256(FEATURES)


def _estimate_inputs(as_of, generation, *, reference=False):
    source = _snapshot()
    source = replace(source, cutoff_exclusive=exclusive_cutoff(as_of))
    values = (
        source.long.pivot(index="timestamp_m1", columns="feature_name", values="value")
        .reindex(columns=FEATURES)
        .dropna()
    )
    base = _result(values)
    models = {}
    estimate_ids = {k: f"{generation}-k{k}" for k in (4, 5)}
    for k in estimate_ids:
        means = np.repeat((np.arange(k) * 10.0)[:, None], len(FEATURES), axis=1)
        if not reference:
            means = means[[2, 0, 1, 3]] if k == 4 else means[[0, 2, 2, 1, 4]]
            if k == 5:
                means[-1] += 100
        covariances = np.tile(np.eye(len(FEATURES)), (k, 1, 1))
        probabilities = np.full(k, 0.5 / (k - 1))
        probabilities[1] = 0.5
        transitions = np.roll(np.eye(k), 1, axis=1)
        result = replace(
            base,
            model=SimpleNamespace(
                startprob_=probabilities,
                transmat_=transitions,
                means_=means,
                covars_=covariances,
            ),
            native_means=means,
            native_covariances=covariances,
            filtered_probabilities=np.tile(probabilities, (len(values), 1)),
            expected_state_share_pct=(100 * probabilities).tolist(),
            selected_state_share_pct=[0.0, 100.0] + [0.0] * (k - 2),
            forecasts=pd.DataFrame(
                {"horizon_observations": [1], "state_probabilities": [probabilities]}
            ),
        )
        models[k] = (f"model_k{k}", FEATURES, FEATURE_HASH, result)
    return source, estimate_ids, models


def _write(root, as_of, generation, *, reference=False, lineage_extra=None, **options):
    source, estimate_ids, models = _estimate_inputs(as_of, generation, reference=reference)
    _, summaries = write_medallion(
        root,
        generation,
        as_of,
        source,
        "feature-policy",
        "source-hash",
        "code-hash",
        estimate_ids,
        {"source_sha256": "source-hash", "code_sha256": "code-hash", **(lineage_extra or {})},
        models,
        persist_bronze=False,
        **options,
    )
    return summaries


def _load(root, estimate_id, **options):
    cached = load_existing_estimate(root, estimate_id, {"estimate_id": estimate_id}, **options)
    assert cached is not None
    return cached


def _epoch(reference):
    k = reference["k"]
    cutoff = exclusive_cutoff(ANCHOR_DATE)
    return IdentityEpoch(
        k=k,
        namespace=f"k{k}",
        policy_id=f"first-k{k}",
        effective_cutoff_utc=exclusive_cutoff(AS_OF),
        reference_estimate_id=reference["estimate_id"],
        manifest_sha256=reference["gold_estimate_manifest_sha256"],
        reference_cutoff_utc=cutoff,
        reference_available_at_utc=cutoff + timedelta(hours=1),
        features=FEATURES,
        feature_tuple_sha256=FEATURE_HASH,
        reviewed_at_utc=cutoff + timedelta(hours=2),
        approved_at_utc=cutoff + timedelta(hours=3),
        distance_threshold=0.7,
        ambiguity_margin=0.05,
        stable_ids=tuple(f"k{k}_state_{local_id}" for local_id in range(k)),
        labels=tuple(f"State {local_id}" for local_id in range(k)),
        feature_profiles={},
        effective_digest=str(k) * 64,
    )


@pytest.fixture
def mapping_inputs(tmp_path):
    root = tmp_path / "lake"
    _write(root, ANCHOR_DATE, "anchor", reference=True)
    references = {k: _load(root, f"anchor-k{k}")[0] for k in (4, 5)}
    epochs = {k: _epoch(reference) for k, reference in references.items()}
    expected = {
        k: {
            "effective_digest": epoch.effective_digest,
            "reference_manifest_sha256": epoch.manifest_sha256,
        }
        for k, epoch in epochs.items()
    }

    def build(summary):
        k = summary["k"]
        return map_state_identity(summary, epochs[k], references[k])

    build.contexts = {k: (epochs[k], references[k]) for k in epochs}
    return root, build, expected


@pytest.fixture
def persisted_pair(mapping_inputs):
    root, build, expected = mapping_inputs
    _, estimate_ids, models = _estimate_inputs(AS_OF, "current")
    model_id, names, tuple_hash, result = models[4]
    current_k4 = model_summary(
        4, model_id, names, tuple_hash, "feature-policy", estimate_ids[4], AS_OF, result
    )
    k4_identity = build(current_k4)

    def build_k5(summary):
        assert summary["inference"]["sha256"] == summary["inference_sha256"]
        assert summary["source_sha256"] == "source-hash"
        identity = build(summary)
        summary["latest_filtered_probabilities"].clear()
        return identity

    written = _write(
        root,
        AS_OF,
        "current",
        state_identity_by_k={4: k4_identity, 5: build_k5},
        expected_state_identity_by_k=expected,
        state_identity_context_by_k=build.contexts,
    )
    loaded = {
        k: _load(
            root,
            written[k]["estimate_id"],
            expected_state_identity=expected[k],
            state_identity_context=build.contexts[k],
        )
        for k in written
    }
    return root, written, loaded, expected, build.contexts


def test_gold_round_trip_preserves_local_inference_and_nulls(persisted_pair):
    root, written, loaded, _, contexts = persisted_pair
    legacy = _write(root, AS_OF, "legacy")
    for k, (summary, inference) in loaded.items():
        original, original_inference = _load(root, legacy[k]["estimate_id"])
        assert "state_identity" not in original
        assert summary["state_identity"] == written[k]["state_identity"]
        assert summary["state_identity"] == json.loads(json.dumps(summary["state_identity"]))
        manifest = pd.read_parquet(root / summary["gold_estimate_manifest_path"])
        parameters = manifest.loc[
            gold_artifact_types(manifest) == "model_parameters", "path"
        ].item()
        assert (
            pq.read_table(root / parameters)["state_identity"][0].as_py()
            == summary["state_identity"]
        )
        for field in (
            "inference",
            "inference_sha256",
            "transition_matrix",
            "forecasts",
            "latest_filtered_probabilities",
            "latest_selected_state",
        ):
            assert summary[field] == original[field]
        pd.testing.assert_frame_equal(inference, original_inference)

    k4 = loaded[4][0]["state_identity"]
    assert [row["reference_local_state_id"] for row in k4["states"]] == [2, 0, 1, 3]
    assert k4["latest_selected_stable_id"] == "k4_state_0"
    assert k4["latest_selected_label"] == "State 0"
    k5 = loaded[5][0]["state_identity"]
    assert [row["status"] for row in k5["states"]] == [
        "matched",
        "ambiguous",
        "ambiguous",
        "matched",
        "unmatched",
    ]
    assert k5["latest_selected_stable_id"] is k5["latest_selected_label"] is None
    assert k5["states"][1]["distance"] is None
    assert k5["states"][1]["candidates"][2]["distance"] == 0
    register_estimate_in_run(root, "retry", "current-k4", state_identity_context=contexts[4])
    assert not reconcile_gold_run_manifest(
        root, "retry", loaded, cleanup_legacy=False, state_identity_context_by_k=contexts
    )

    no_policy = _write(
        root,
        AS_OF,
        "inactive",
        state_identity_by_k={4: lambda summary: map_state_identity(summary, None)},
        expected_state_identity_by_k={4: {"effective_digest": None}},
    )
    inactive = _load(
        root,
        no_policy[4]["estimate_id"],
        expected_state_identity={"effective_digest": None, "reference_manifest_sha256": None},
    )[0]["state_identity"]
    assert inactive["policy"] is inactive["reference"] is None
    assert {row["status"] for row in inactive["states"]} == {"no_applicable_policy"}
    with pytest.raises(RuntimeError, match="state_identity summary field"):
        _load(root, legacy[4]["estimate_id"], expected_state_identity={"effective_digest": None})


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("schema_version",), "future", "schema_version"),
        (("k",), True, "K must match"),
        (("feature_tuple_sha256",), "a" * 64, "feature tuple digest"),
        (("cutoff_utc",), "2026-01-22T00:00:00Z", "cutoff differs"),
        (("policy", "namespace"), "k5", "namespace"),
        (("policy", "effective_digest"), "bad", "SHA256"),
        (("reference", "manifest_sha256"), None, "SHA256"),
        (("reference", "available_at_utc"), "2026-01-22T00:00:00Z", "cutoffs"),
        (("states", 0, "current_local_state_id"), 1, "local state order"),
        (("states", 0, "stable_id"), "k4_state_0", "one-to-one"),
        (("states", 0, "latest_filtered_probability"), 0.5, "state probability"),
        (("states", 0, "distance"), float("nan"), "finite JSON number"),
        (("states", 0, "status"), [], "status or reason"),
        (("states", 0, "candidates", 0, "plausible"), True, "plausibility"),
        (("latest_selected_label",), "Wrong", "selected stable ID or label"),
        (("latest_selected_local_state_id",), 0, "selected local state"),
    ],
)
def test_malformed_identity_is_rejected(persisted_pair, path, value, message):
    _, _, loaded, _, contexts = persisted_pair
    summary, inference = loaded[4]
    broken = deepcopy(summary)
    target = broken["state_identity"]
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError, match=message):
        validate_state_identity(broken, inference, state_identity_context=contexts[4])


def test_gold_rejects_invalid_write_and_stale_or_corrupt_read(mapping_inputs, persisted_pair):
    root, build, expected = mapping_inputs
    stale = {5: {"effective_digest": "a" * 64}}
    with pytest.raises(ValueError, match="effective_digest differs"):
        _write(
            root,
            AS_OF,
            "invalid",
            state_identity_by_k={4: build, 5: build},
            expected_state_identity_by_k=stale,
            state_identity_context_by_k=build.contexts,
        )
    assert load_existing_estimate(root, "invalid-k4", {}) is None
    assert load_existing_estimate(root, "invalid-k5", {}) is None
    with pytest.raises(RuntimeError, match="effective_digest differs"):
        _load(
            root,
            "current-k5",
            expected_state_identity=stale[5],
            state_identity_context=build.contexts[5],
        )
    with pytest.raises(RuntimeError, match="reference_manifest_sha256 differs"):
        _load(
            root,
            "current-k5",
            expected_state_identity={"reference_manifest_sha256": "a" * 64},
            state_identity_context=build.contexts[5],
        )

    _, written, _, _, _ = persisted_pair
    manifest_path = root / written[5]["gold_estimate_manifest_path"]
    manifest = pd.read_parquet(manifest_path)
    row = manifest.index[gold_artifact_types(manifest) == "model_parameters_json"][0]
    summary_path = root / manifest.loc[row, "path"]
    summary = json.loads(summary_path.read_text())
    summary["state_identity"]["states"][1]["stable_id"] = "invented"
    summary_path.write_text(json.dumps(summary))
    manifest.loc[row, "sha256"] = sha256_file(summary_path)
    manifest.loc[row, "size_bytes"] = summary_path.stat().st_size
    manifest.to_parquet(manifest_path)
    with pytest.raises(RuntimeError, match="JSON and Parquet state identity differ"):
        _load(
            root,
            "current-k5",
            expected_state_identity=expected[5],
            state_identity_context=build.contexts[5],
        )


def _replace_identity_artifacts(root, estimate_id, *, json_identity=..., parquet_identity=...):
    manifest_path = (
        root
        / "gold"
        / "_metadata"
        / "regime_engine"
        / f"estimate_id={estimate_id}"
        / "manifest.parquet"
    )
    manifest = pd.read_parquet(manifest_path)
    types = gold_artifact_types(manifest)
    for role, replacement in (
        ("model_parameters_json", json_identity),
        ("model_parameters", parquet_identity),
    ):
        if replacement is ...:
            continue
        index = manifest.index[types == role][0]
        path = root / manifest.loc[index, "path"]
        if role == "model_parameters_json":
            summary = json.loads(path.read_text())
            if replacement is None:
                summary.pop("state_identity")
            else:
                summary["state_identity"] = replacement
            path.write_text(json.dumps(summary))
        else:
            table = pq.read_table(path)
            position = table.schema.get_field_index("state_identity")
            if replacement is None:
                table = table.drop(["state_identity"])
            else:
                column = pa.array([replacement], type=table.schema.field(position).type)
                table = table.set_column(position, "state_identity", column)
            pq.write_table(table, path)
        manifest.loc[index, "sha256"] = sha256_file(path)
        manifest.loc[index, "size_bytes"] = path.stat().st_size
    manifest.to_parquet(manifest_path)


def test_mapper_output_from_different_model_is_rejected_at_all_boundaries(
    mapping_inputs, persisted_pair, tmp_path
):
    root, build, expected = mapping_inputs
    _, _, models, _, contexts = persisted_pair
    summary, states = models[4]
    other = deepcopy(summary)
    other["state_means_native"][0], other["state_means_native"][1] = (
        other["state_means_native"][1],
        other["state_means_native"][0],
    )
    forged = build(other)
    assert (
        forged["latest_selected_stable_id"]
        != summary["state_identity"]["latest_selected_stable_id"]
    )
    forged_summary = dict(summary, state_identity=forged)
    with pytest.raises(ValueError, match="derived from the current model"):
        validate_state_identity(forged_summary, states, state_identity_context=contexts[4])
    with pytest.raises(ValueError, match="validated epoch and verified reference"):
        validate_state_identity(summary, states)
    with pytest.raises(ValueError, match="derived from the current model"):
        _write(
            root,
            AS_OF,
            "forged",
            state_identity_by_k={4: forged},
            state_identity_context_by_k={4: contexts[4]},
        )
    assert not (
        root / "gold/_metadata/regime_engine/estimate_id=forged-k4/manifest.parquet"
    ).exists()

    forged_models = dict(models)
    forged_models[4] = forged_summary, states
    settings = DatabaseSettings("invalid", 5432, "invalid", "invalid", tmp_path / "no-password")
    with pytest.raises(ValueError, match="derived from the current model"):
        publish_models(
            settings,
            "regime_engine",
            AS_OF,
            forged_models,
            medallion_dir=root,
            expected_state_identity_by_k=expected,
            state_identity_context_by_k=contexts,
        )

    _replace_identity_artifacts(root, "current-k4", json_identity=forged, parquet_identity=forged)
    with pytest.raises(RuntimeError, match="derived from the current model"):
        _load(root, "current-k4", state_identity_context=contexts[4])


def test_verified_model_projection_supports_successor_anchor(persisted_pair):
    root, _, loaded, _, contexts = persisted_pair
    projected = load_verified_model_estimate(root, "current-k4", {"estimate_id": "current-k4"})
    assert projected is not None
    anchor, inference = projected
    assert "state_identity" not in anchor
    assert "observations" not in anchor
    assert anchor["state_means_native"] == loaded[4][0]["state_means_native"]
    pd.testing.assert_frame_equal(inference, loaded[4][1])
    assert compare_summaries(anchor, anchor)["current_estimate_id"] == "current-k4"
    with pytest.raises(RuntimeError, match="inference identity is incomplete"):
        make_records(anchor, inference, AS_OF)
    with pytest.raises(RuntimeError, match="validated epoch and verified reference"):
        _load(root, "current-k4")

    activation = date(2026, 2, 3)
    previous_epoch = contexts[4][0]
    cutoff = exclusive_cutoff(AS_OF)
    successor = replace(
        previous_epoch,
        policy_id="second-k4",
        reference_estimate_id=anchor["estimate_id"],
        manifest_sha256=anchor["gold_estimate_manifest_sha256"],
        reference_cutoff_utc=cutoff,
        reference_available_at_utc=cutoff + timedelta(hours=1),
        reviewed_at_utc=cutoff + timedelta(hours=2),
        approved_at_utc=cutoff + timedelta(hours=3),
        effective_cutoff_utc=exclusive_cutoff(activation),
        effective_digest="c" * 64,
    )
    context = (successor, anchor)
    summaries = _write(
        root,
        activation,
        "successor",
        state_identity_by_k={4: lambda current: map_state_identity(current, *context)},
        state_identity_context_by_k={4: context},
    )
    successor_summary, _ = _load(root, summaries[4]["estimate_id"], state_identity_context=context)
    assert successor_summary["state_identity"]["reference"]["estimate_id"] == "current-k4"
    assert successor_summary["state_identity"]["policy"]["effective_digest"] == "c" * 64


def test_model_projection_verifies_artifacts_but_never_exposes_persisted_identity(persisted_pair):
    root, _, loaded, _, contexts = persisted_pair
    summary, _ = loaded[4]
    other = deepcopy(summary)
    other["state_means_native"][0], other["state_means_native"][1] = (
        other["state_means_native"][1],
        other["state_means_native"][0],
    )
    forged = map_state_identity(other, *contexts[4])
    _replace_identity_artifacts(root, "current-k4", json_identity=forged, parquet_identity=forged)
    projected = load_verified_model_estimate(root, "current-k4", {"estimate_id": "current-k4"})
    assert projected is not None and "state_identity" not in projected[0]
    with pytest.raises(RuntimeError, match="derived from the current model"):
        _load(root, "current-k4", state_identity_context=contexts[4])
    _replace_identity_artifacts(root, "current-k4", json_identity=None)
    with pytest.raises(RuntimeError, match="JSON and Parquet state identity differ"):
        load_verified_model_estimate(root, "current-k4", {"estimate_id": "current-k4"})


def test_noncanonical_mapper_numbers_are_rejected_before_gold_write(mapping_inputs, persisted_pair):
    root, build, _ = mapping_inputs
    _, _, loaded, _, contexts = persisted_pair
    correct = deepcopy(loaded[4][0]["state_identity"])
    distance = correct["states"][0]["candidates"][2]["distance"]
    assert type(distance) is float and distance == 0.0
    correct["states"][0]["candidates"][2]["distance"] = 0
    with pytest.raises(ValueError, match="derived from the current model"):
        _write(
            root,
            AS_OF,
            "integer-distance",
            state_identity_by_k={4: correct},
            state_identity_context_by_k={4: build.contexts[4]},
        )
    assert not (
        root / "gold/_metadata/regime_engine/estimate_id=integer-distance-k4/manifest.parquet"
    ).exists()
    restored, _ = _load(root, "current-k4", state_identity_context=contexts[4])
    assert type(restored["state_identity"]["states"][0]["candidates"][2]["distance"]) is float


def test_gold_summary_migration_accepts_contexts_for_active_estimates(persisted_pair):
    root, _, _, _, contexts = persisted_pair
    migrated = migrate_gold_summaries(
        root,
        state_identity_context_by_estimate={
            f"current-k{k}": context for k, context in contexts.items()
        },
    )
    assert migrated["estimates"] == 4
    for k, context in contexts.items():
        summary, _ = _load(root, f"current-k{k}", state_identity_context=context)
        assert summary["state_identity"]["policy"]["effective_digest"] == str(k) * 64


def test_published_pair_lineage_requires_matching_ordered_policy_digests(persisted_pair):
    root, _, models, _, _ = persisted_pair
    ids = {k: f"current-k{k}" for k in (4, 5)}
    summaries = {k: deepcopy(models[k][0]) for k in ids}
    path = root / "gold/_metadata/regime_engine/run_id=current/run.json"
    metadata = json.loads(path.read_text())
    key = "state_identity_effective_digests"
    digests = ["4" * 64, "5" * 64]

    # Existing RE-016 and legacy catalogs need no pair declaration.
    assert _has_gold_pair_lineage(root, ids, summaries, AS_OF)
    for summary in summaries.values():
        summary[key] = digests
    metadata["lineage"][key] = digests
    path.write_text(json.dumps(metadata))
    assert _has_gold_pair_lineage(root, ids, summaries, AS_OF)

    metadata["lineage"][key] = list(reversed(digests))
    path.write_text(json.dumps(metadata))
    assert not _has_gold_pair_lineage(root, ids, summaries, AS_OF)
    metadata["lineage"][key] = digests
    metadata[key] = list(reversed(digests))
    path.write_text(json.dumps(metadata))
    assert not _has_gold_pair_lineage(root, ids, summaries, AS_OF)
    del metadata[key]
    path.write_text(json.dumps(metadata))
    summaries[5][key] = list(reversed(digests))
    assert not _has_gold_pair_lineage(root, ids, summaries, AS_OF)
    summaries[5][key] = digests
    del summaries[4][key]
    assert not _has_gold_pair_lineage(root, ids, summaries, AS_OF)


@pytest.mark.parametrize("mutation", ["json_missing", "parquet_missing", "nested_null"])
def test_gold_checks_arrow_identity_presence_and_nested_content(persisted_pair, mutation):
    root, _, models, _, contexts = persisted_pair
    identity = deepcopy(models[5][0]["state_identity"])
    if mutation == "json_missing":
        _replace_identity_artifacts(root, "current-k5", json_identity=None)
    elif mutation == "parquet_missing":
        _replace_identity_artifacts(root, "current-k5", parquet_identity=None)
    else:
        assert identity["states"][1]["stable_id"] is None
        identity["states"][1]["stable_id"] = "invented"
        _replace_identity_artifacts(root, "current-k5", parquet_identity=identity)
    with pytest.raises(RuntimeError, match="JSON and Parquet state identity differ"):
        _load(root, "current-k5", state_identity_context=contexts[5])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        (("cutoff_utc",), "2026-01-21\x0000:00:00+00:00"),
        (("cutoff_utc",), "2026-01-21 00:00:00+00:00"),
        (("cutoff_utc",), "2026-01-21T00:00:00+0000"),
        (("cutoff_utc",), "2026-01-21T00:00:00.0000000Z"),
        (("policy", "effective_cutoff_utc"), "2026-01-21\x0000:00:00+00:00"),
        (("reference", "cutoff_utc"), "2026-01-14\x0000:00:00+00:00"),
        (("reference", "available_at_utc"), "2026-01-14T25:00:00Z"),
    ],
)
def test_invalid_identity_timestamps_fail_before_gold_commit(mapping_inputs, field, value):
    root, build, _ = mapping_inputs

    def invalid(summary):
        identity = build(summary)
        item = identity
        for key in field[:-1]:
            item = item[key]
        item[field[-1]] = value
        return identity

    with pytest.raises(ValueError, match="ISO-8601 UTC timestamp"):
        _write(
            root,
            AS_OF,
            "invalid-time",
            state_identity_by_k={4: invalid},
            state_identity_context_by_k={4: build.contexts[4]},
        )
    assert not (
        root / "gold/_metadata/regime_engine/estimate_id=invalid-time-k4/manifest.parquet"
    ).exists()


def test_postgres_runtime_publication_retry_and_k5_rollback(
    postgres_targets, tmp_path: Path, persisted_pair, monkeypatch
):
    root, _, models, expected, contexts = persisted_pair
    host = postgres_targets["expected"]
    schema = "regime_engine"
    connection = {"host": host, "port": 5432}
    with psycopg.connect(
        **connection, user="postgres", dbname="postgres", autocommit=True
    ) as admin:
        admin.execute("CREATE DATABASE regime_engine")
    connection["dbname"] = "regime_engine"
    migrations = Path(__file__).resolve().parents[1] / "migrations"
    with psycopg.connect(**connection, user="postgres", autocommit=True) as admin:
        for path in sorted(migrations.glob("00[1-9]_*.sql")):
            admin.execute(path.read_text())

    password = tmp_path / "password"
    password.write_text("unused by local cluster")
    password.chmod(0o600)
    settings = DatabaseSettings(host, 5432, "regime_engine", "regime_writer", password)
    synthetic_feature_policy = SimpleNamespace(
        source_sha256="feature-policy",
        feature_sets={k: FeatureSet(k, f"model_k{k}", FEATURES, FEATURE_HASH) for k in (4, 5)},
    )
    monkeypatch.setattr(identity_policy_module, "_FEATURE_POLICY_SHA256", "feature-policy")
    monkeypatch.setattr(
        identity_policy_module, "load_feature_policy", lambda _: synthetic_feature_policy
    )
    policy_rows = []
    for k in (4, 5):
        epoch = contexts[k][0]
        policy_rows.append(
            {
                "k": k,
                "namespace": epoch.namespace,
                "policy_id": epoch.policy_id,
                "effective_cutoff_utc": epoch.effective_cutoff_utc.isoformat(),
                "reference": {
                    "estimate_id": epoch.reference_estimate_id,
                    "manifest_sha256": epoch.manifest_sha256,
                    "cutoff_utc": epoch.reference_cutoff_utc.isoformat(),
                    "available_at_utc": epoch.reference_available_at_utc.isoformat(),
                    "features": list(epoch.features),
                    "feature_tuple_sha256": epoch.feature_tuple_sha256,
                },
                "reviewed_at_utc": epoch.reviewed_at_utc.isoformat(),
                "approved_at_utc": epoch.approved_at_utc.isoformat(),
                "matching_thresholds": {
                    "distance": epoch.distance_threshold,
                    "ambiguity_margin": epoch.ambiguity_margin,
                },
                "identities": [
                    {"stable_id": stable_id, "label": label, "feature_profile": "Synthetic"}
                    for stable_id, label in zip(epoch.stable_ids, epoch.labels, strict=True)
                ],
            }
        )
    raw = canonical_json({"schema_version": "regime-identity-policy.v1", "epochs": policy_rows})
    policy_path = tmp_path / "identity-policy.json"
    policy_path.write_bytes(raw)
    policy_path.with_suffix(".sha256").write_text(hashlib.sha256(raw).hexdigest())
    policy = VerifiedIdentityPolicy.load(root, policy_path)
    epochs = {k: policy.registry.epochs_by_k[k][0] for k in (4, 5)}
    contexts = {k: policy.context(k, epochs[k].effective_digest) for k in (4, 5)}
    assert all(context is not None for context in contexts.values())
    expected = {
        k: {
            "effective_digest": epoch.effective_digest,
            "reference_manifest_sha256": epoch.manifest_sha256,
        }
        for k, epoch in epochs.items()
    }
    _write(
        root,
        AS_OF,
        "reviewed-current",
        state_identity_by_k={
            k: (lambda summary, k=k: map_state_identity(summary, *contexts[k])) for k in (4, 5)
        },
        expected_state_identity_by_k=expected,
        state_identity_context_by_k=contexts,
    )
    models = {
        k: _load(root, f"reviewed-current-k{k}", state_identity_context=contexts[k]) for k in (4, 5)
    }

    def active_rows():
        with psycopg.connect(**connection, user="regime_writer") as runtime:
            return {
                k: runtime.execute(
                    sql.SQL(
                        "SELECT id,as_of_date,payload,published_at FROM regime_engine.{}"
                    ).format(sql.Identifier(f"k{k}"))
                ).fetchone()
                for k in (4, 5)
            }

    _write(root, AS_OF, "legacy")
    legacy_pair = {k: _load(root, f"legacy-k{k}") for k in (4, 5)}
    publish_models(settings, schema, AS_OF, legacy_pair, medallion_dir=root)
    assert has_verified_published_pair(settings, schema, AS_OF, root)
    assert not has_verified_published_pair(
        settings,
        schema,
        AS_OF,
        root,
        expected_state_identity_by_k=expected,
        state_identity_context_by_k=contexts,
    )

    publish_models(
        settings,
        schema,
        AS_OF,
        models,
        medallion_dir=root,
        identity_policy=policy,
        expected_state_identity_by_k=expected,
        state_identity_context_by_k=contexts,
    )
    active = active_rows()
    for k, (row_id, as_of, payload, _) in active.items():
        assert row_id == 1
        assert as_of == datetime.combine(AS_OF, datetime.min.time(), tzinfo=UTC)
        assert payload["state_identity"] == models[k][0]["state_identity"]
        assert payload["inference_sha256"] == models[k][0]["inference_sha256"]
    assert active[4][3] == active[5][3]
    assert has_verified_published_pair(
        settings,
        schema,
        AS_OF,
        root,
        expected_state_identity_by_k=expected,
        state_identity_context_by_k=contexts,
        identity_policy=policy,
    )
    catalog_path = root / "gold/_metadata/regime_engine/run_id=reviewed-current/run.json"
    original_catalog = catalog_path.read_text()
    catalog = json.loads(original_catalog)
    catalog["lineage"]["state_identity_effective_digests"] = ["5" * 64, "4" * 64]
    catalog_path.write_text(json.dumps(catalog))
    with pytest.raises(PublishedIntegrityError):
        has_verified_published_pair(
            settings,
            schema,
            AS_OF,
            root,
            expected_state_identity_by_k=expected,
            state_identity_context_by_k=contexts,
            identity_policy=policy,
        )
    catalog_path.write_text(original_catalog)
    stale = {5: {"effective_digest": "a" * 64}}
    assert not has_verified_published_pair(
        settings,
        schema,
        AS_OF,
        root,
        expected_state_identity_by_k=stale,
        state_identity_context_by_k=contexts,
        identity_policy=policy,
    )
    with pytest.raises(ValueError, match="effective_digest differs"):
        publish_models(
            settings,
            schema,
            AS_OF,
            models,
            medallion_dir=root,
            identity_policy=policy,
            expected_state_identity_by_k=stale,
            state_identity_context_by_k=contexts,
        )
    malformed = dict(models)
    summary, inference = models[5]
    changed = deepcopy(summary)
    changed["state_identity"]["latest_selected_stable_id"] = "invented"
    malformed[5] = changed, inference
    with pytest.raises(ValueError, match="selected stable ID or label"):
        publish_models(
            settings,
            schema,
            AS_OF,
            malformed,
            medallion_dir=root,
            identity_policy=policy,
            state_identity_context_by_k=contexts,
        )
    assert active_rows() == active

    with psycopg.connect(**connection, user="postgres", autocommit=True) as admin:
        admin.execute(
            "ALTER TABLE regime_engine.k5 ADD CONSTRAINT reject_test_payload "
            "CHECK (NOT (payload ? 'rollback_probe'))"
        )
    _write(
        root,
        AS_OF,
        "rollback",
        lineage_extra={"rollback_probe": True},
        state_identity_by_k={
            k: (lambda summary, k=k: map_state_identity(summary, *contexts[k])) for k in (4, 5)
        },
        expected_state_identity_by_k=expected,
        state_identity_context_by_k=contexts,
    )
    updated = {k: _load(root, f"rollback-k{k}", state_identity_context=contexts[k]) for k in (4, 5)}
    with pytest.raises(psycopg.errors.CheckViolation, match="reject_test_payload"):
        publish_models(
            settings,
            schema,
            AS_OF,
            updated,
            medallion_dir=root,
            identity_policy=policy,
            expected_state_identity_by_k=expected,
            state_identity_context_by_k=contexts,
        )
    assert active_rows() == active

    publish_models(
        settings,
        schema,
        AS_OF,
        models,
        medallion_dir=root,
        identity_policy=policy,
        expected_state_identity_by_k=expected,
        state_identity_context_by_k=contexts,
    )
    retried = active_rows()
    for k in active:
        assert retried[k][:3] == active[k][:3]
        assert retried[k][3] > active[k][3]
    assert retried[4][3] == retried[5][3]
