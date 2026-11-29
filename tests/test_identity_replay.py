from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_medallion_coverage import FEATURES, _result, _snapshot

from regime_engine import identity_replay as replay_module
from regime_engine import medallion
from regime_engine.dates import exclusive_cutoff
from regime_engine.identity_policy import IdentityPolicyRegistry, canonical_json
from regime_engine.medallion import estimate_manifest_reference, sha256_file
from regime_engine.policy import load_feature_policy
from regime_engine.state_identity import map_state_identity


@pytest.fixture(scope="module")
def feature_policy():
    path = Path(__file__).resolve().parents[1] / "data/engine_eval_feature_policy_v1.json"
    return load_feature_policy(path)


def _pin(week, k=4, sha="a"):
    return {
        "week": week,
        "k": k,
        "estimate_id": f"k{k}-{week}",
        "manifest_sha256": sha * 64,
    }


def _epoch(feature_policy, reference, effective, policy_id="anchor"):
    k = reference["k"]
    feature_set = feature_policy.feature_sets[k]
    cutoff = exclusive_cutoff(date.fromisoformat(reference["week"]))
    return {
        "k": k,
        "namespace": f"k{k}",
        "policy_id": policy_id,
        "effective_cutoff_utc": exclusive_cutoff(date.fromisoformat(effective)).isoformat(),
        "reference": {
            "estimate_id": reference["estimate_id"],
            "manifest_sha256": reference["manifest_sha256"],
            "cutoff_utc": cutoff.isoformat(),
            "available_at_utc": (cutoff + timedelta(hours=1)).isoformat(),
            "features": list(feature_set.features),
            "feature_tuple_sha256": feature_set.feature_tuple_sha256,
        },
        "reviewed_at_utc": (cutoff + timedelta(hours=2)).isoformat(),
        "approved_at_utc": (cutoff + timedelta(hours=3)).isoformat(),
        "matching_thresholds": {"distance": 0.7, "ambiguity_margin": 0.05},
        "identities": [
            {
                "stable_id": f"anchor_{i}",
                "label": f"Profile {i}",
                "feature_profile": "Ordered by the first native feature mean.",
            }
            for i in range(k)
        ],
    }


def _candidate(name, *epochs):
    return {
        "id": name,
        "policy": {"schema_version": "regime-identity-policy.v1", "epochs": list(epochs)},
    }


def _manifest(pins, candidates, start, end):
    return {
        "schema_version": "regime-identity-replay-input.v1",
        "estimates": pins,
        "periods": [{"id": "evaluation", "start": start, "end": end}],
        "candidates": candidates,
        "review_floors": {
            "date_coverage": 0.8,
            "all_state_match_rate": 0.7,
            "selected_state_match_rate": 0.7,
        },
        "diagnostics": [],
    }


def _summary_and_history(feature_policy, pin, *, order=None, selected=0, shift=0):
    k = pin["k"]
    feature_set = feature_policy.feature_sets[k]
    dimensions = len(feature_set.features)
    order = list(range(k)) if order is None else order
    probabilities = [float(state == selected) for state in range(k)]
    cutoff = exclusive_cutoff(date.fromisoformat(pin["week"]))
    observation = cutoff - timedelta(days=1, hours=2)
    available = cutoff - timedelta(hours=1)
    summary = {
        "as_of_date": pin["week"],
        "k": k,
        "estimate_id": pin["estimate_id"],
        "gold_estimate_manifest_sha256": pin["manifest_sha256"],
        "feature_policy_sha256": feature_policy.source_sha256,
        "feature_names": list(feature_set.features),
        "feature_tuple_sha256": feature_set.feature_tuple_sha256,
        "state_means_native": [[i * 5 + shift, *([0.0] * (dimensions - 1))] for i in order],
        "state_covariances_native": [np.eye(dimensions).tolist()] * k,
        "latest_selected_state": selected,
        "latest_filtered_probabilities": probabilities,
        "last_observation_utc": observation.isoformat(),
        "latest_available_at_utc": available.isoformat(),
        "source_vintage_mode": "retrospective_current_snapshot",
        "source_sha256": "f" * 64,
        "inference_sha256": "e" * 64,
    }
    history = pd.DataFrame(
        {
            "timestamp_m1": [observation - timedelta(days=7), observation],
            "available_at_utc": [available - timedelta(days=7), available],
            "selected_state": [(selected + 1) % k, selected],
            **{
                f"filtered_probability_state_{i}": [float(i == (selected + 1) % k), p]
                for i, p in enumerate(probabilities)
            },
        }
    )
    return summary, history


@pytest.fixture
def gold(monkeypatch, feature_policy):
    values, manifest_hashes, calls = {}, {}, []

    def add(pin, **options):
        entry = _summary_and_history(feature_policy, pin, **options)
        manifest_hashes[pin["estimate_id"]] = pin["manifest_sha256"]
        values[pin["estimate_id"]] = entry
        return entry

    def lookup(root, estimate_id):
        if estimate_id not in manifest_hashes:
            raise FileNotFoundError(root / estimate_id)
        return {"gold_estimate_manifest_sha256": manifest_hashes[estimate_id]}

    def load(root, estimate_id, expected):
        calls.append(estimate_id)
        result = values[estimate_id]
        if isinstance(result, Exception):
            raise result
        assert all(result[0][key] == value for key, value in expected.items())
        return result

    monkeypatch.setattr(replay_module, "estimate_manifest_reference", lookup)
    monkeypatch.setattr(replay_module, "load_existing_estimate", load)
    return add, values, manifest_hashes, calls


def test_earlier_weeks_keep_their_own_signal_and_never_load_future_anchor(
    tmp_path, feature_policy, gold
):
    add, _, _, calls = gold
    ref, first, second, future = map(_pin, ["2026-01-06", "2026-01-13", "2026-01-20", "2026-01-27"])
    add(ref)
    add(first, selected=0)
    add(second, selected=2, order=[1, 0, 2, 3], shift=0.25)
    old_epoch = _epoch(feature_policy, ref, first["week"])
    later_epoch = _epoch(feature_policy, future, "2026-02-03", policy_id="later")
    initial = _manifest(
        [ref, first, second], [_candidate("one", old_epoch)], ref["week"], second["week"]
    )
    before = replay_module.replay(initial, tmp_path)
    extended = deepcopy(initial)
    extended["estimates"].insert(0, future)
    extended["candidates"][0]["policy"]["epochs"].insert(0, later_epoch)
    calls.clear()
    after = replay_module.replay(extended, tmp_path)

    assert after["weeks"] == before["weeks"]
    assert after["groups"] == before["groups"]
    assert set(calls) == {p["estimate_id"] for p in (ref, first, second)}
    first_epoch, future_epoch = after["candidate_schedules"][0]["proposed_epochs"]
    measured = first_epoch["proposed_identities"][0]["measured_reference_profile"]
    assert measured[feature_policy.feature_sets[4].features[0]] == {"mean": 0.0, "sd": 1.0}
    assert all(
        state["measured_reference_profile"] is None for state in future_epoch["proposed_identities"]
    )
    assert "cannot reconstruct historical data vintages" in after["history_and_vintage"]
    excluded, first_row, second_row = after["weeks"]
    assert excluded["reason"] == "no_applicable_policy"
    assert "reference_pin" not in excluded
    assert first_row["selected_stable_id"] == "anchor_0"
    assert second_row["selected_stable_id"] == "anchor_2"
    assert second_row["selected_label_switch"] is True
    assert second_row["local_permutation_change"] is True
    assert second_row["local_to_reference"] == [1, 0, 2, 3]
    assert second_row["states"][0]["distance"] == pytest.approx(0.25**2 / 8)
    first_feature = feature_policy.feature_sets[4].features[0]
    assert second_row["states"][0]["feature_drift"][first_feature]["mean_delta"] == 0.25
    group = after["groups"][0]
    assert group["selected_label_switch"] == {"n": 1, "comparable_weeks": 1, "rate": 1.0}


@pytest.mark.parametrize(
    "violation", ["same_week", "available_at_cutoff", "reviewed_at_cutoff", "approved_at_cutoff"]
)
def test_rejects_reference_or_review_at_target_cutoff_before_reading_gold(
    tmp_path, feature_policy, gold, violation
):
    _, _, _, calls = gold
    reference, target = map(_pin, ["2026-01-06", "2026-01-13"])
    pin = target if violation == "same_week" else reference
    epoch = _epoch(feature_policy, pin, target["week"])
    field = {
        "available_at_cutoff": ("reference", "available_at_utc"),
        "reviewed_at_cutoff": (None, "reviewed_at_utc"),
        "approved_at_cutoff": (None, "approved_at_utc"),
    }.get(violation)
    if field is not None:
        container, key = field
        (epoch[container] if container else epoch)[key] = epoch["effective_cutoff_utc"]
    document = _manifest(
        [reference, target], [_candidate("one", epoch)], target["week"], target["week"]
    )

    with pytest.raises(ValueError, match="approval < activation"):
        replay_module.replay(document, tmp_path)
    assert not calls


def test_deterministic_rows_include_missing_excluded_and_failed_dates(
    tmp_path, feature_policy, gold
):
    add, values, hashes, calls = gold
    ref, good, absent, corrupt, future_obs, bad_pin, wrong_latest = map(
        _pin,
        [
            "2026-01-06",
            "2026-01-13",
            "2026-01-27",
            "2026-02-03",
            "2026-02-10",
            "2026-02-17",
            "2026-02-24",
        ],
    )
    for pin in (ref, good, corrupt, future_obs, bad_pin, wrong_latest):
        add(pin)
    values[corrupt["estimate_id"]] = RuntimeError("artifact checksum mismatch")
    leaked = values[future_obs["estimate_id"]][1]
    leaked.loc[0, "available_at_utc"] = exclusive_cutoff(date.fromisoformat(future_obs["week"]))
    hashes[bad_pin["estimate_id"]] = "b" * 64
    values[wrong_latest["estimate_id"]][0]["latest_selected_state"] = 1
    ref_k5 = _pin(ref["week"], k=5)
    add(ref_k5)
    epoch = _epoch(feature_policy, ref, good["week"])
    epoch_k5 = _epoch(feature_policy, ref_k5, good["week"])
    candidate_a = _candidate("a", epoch, epoch_k5)
    candidate_z = _candidate("z", epoch)
    document = _manifest(
        [wrong_latest, good, bad_pin, future_obs, corrupt, absent, ref, ref_k5],
        [candidate_z, candidate_a],
        ref["week"],
        wrong_latest["week"],
    )
    document["periods"].insert(0, {"id": "z", "start": good["week"], "end": good["week"]})
    report = replay_module.replay(document, tmp_path)
    shuffled = deepcopy(document)
    for key in ("candidates", "estimates", "periods"):
        shuffled[key].reverse()
    shuffled["candidates"][0]["policy"]["epochs"].reverse()
    other = replay_module.replay(shuffled, tmp_path)

    original_schedule = report["candidate_schedules"][0]
    reordered_schedule = other["candidate_schedules"][0]
    assert original_schedule.pop("policy_document_sha256") != reordered_schedule.pop(
        "policy_document_sha256"
    )
    assert canonical_json(report) == canonical_json(other)
    keys = [(row["candidate"], row["k"], row["period"], row["week"]) for row in report["weeks"]]
    assert keys == sorted(keys)
    pin_keys = [(p["week"], p["k"]) for p in report["inputs"]["estimates"]]
    assert pin_keys == sorted(pin_keys)
    group = report["groups"][0]
    assert group["date_counts"] == {"evaluated": 1, "excluded": 1, "missing": 2, "failed": 4}
    assert group["verified_dates"] == 2
    assert group["all_states"]["denominator"] == 32
    assert group["all_states"]["counts"]["no_applicable_policy"] == 4
    assert group["selected_states"]["denominator"] == 8
    assert group["selected_states"]["rates"]["failed"] == 0.5
    assert group["all_state_match_rate"] == group["selected_state_match_rate"] == 0.125
    rows = report["weeks"][:8]
    assert rows[2]["reason"] == "unpinned_target"
    assert rows[3]["error"]["type"] == "FileNotFoundError"
    assert "artifact checksum mismatch" in rows[4]["error"]["message"]
    assert "must precede" in rows[5]["error"]["message"]
    assert "differs from replay pin" in rows[6]["error"]["message"]
    assert "differs from its weekly inference" in rows[7]["error"]["message"]
    assert bad_pin["estimate_id"] not in calls


@pytest.mark.parametrize("field", ["last_observation_utc", "latest_available_at_utc"])
@pytest.mark.parametrize("violation", ["cutoff", "mismatch", "missing", "naive"])
@pytest.mark.parametrize("inactive", [False, True])
def test_summary_timestamps_verified_before_policy_resolution(
    tmp_path, feature_policy, gold, field, violation, inactive
):
    add, _, _, _ = gold
    ref, target = map(_pin, ["2026-01-06", "2026-01-13"])
    add(ref)
    summary, _ = add(target)
    cutoff = exclusive_cutoff(date.fromisoformat(target["week"]))
    if violation == "cutoff":
        summary[field] = cutoff.isoformat()
    elif violation == "mismatch":
        summary[field] = (cutoff - timedelta(days=2)).isoformat()
    elif violation == "missing":
        del summary[field]
    else:
        summary[field] = "2026-01-12T00:00:00"
    effective = "2026-01-20" if inactive else target["week"]
    doc = _manifest(
        [ref, target],
        [_candidate("one", _epoch(feature_policy, ref, effective))],
        target["week"],
        target["week"],
    )
    report = replay_module.replay(doc, tmp_path)
    (row,) = report["weeks"]
    assert row["status"] == "failed"
    assert not row["verified_target"]
    assert report["groups"][0]["verified_dates"] == 0


def test_malformed_summary_does_not_abort_subsequent_week(
    tmp_path, feature_policy, gold, monkeypatch
):
    add, _, _, _ = gold
    ref, bad, good = map(_pin, ["2026-01-06", "2026-01-13", "2026-01-20"])
    for pin in (ref, good):
        add(pin)
    artifact_dir = tmp_path / "gold" / f"dataset_id={bad['estimate_id']}"
    artifact_dir.mkdir(parents=True)
    records = []
    for role in (
        "inference_summary",
        "forecast",
        "serialized_model",
        "model_parameters",
        "model_parameters_json",
    ):
        artifact = artifact_dir / f"{role}.dat"
        if role == "model_parameters":
            pd.DataFrame({"estimate_id": [bad["estimate_id"]], "k": [4]}).to_parquet(artifact)
        else:
            artifact.write_text("[]" if role == "model_parameters_json" else "unused")
        records.append(
            {
                "record_type": "summary",
                "artifact_type": role,
                "estimate_id": bad["estimate_id"],
                "k": 4,
                "feature_tuple_sha256": feature_policy.feature_sets[4].feature_tuple_sha256,
                "path": artifact.relative_to(tmp_path).as_posix(),
                "sha256": sha256_file(artifact),
            }
        )
    catalog = tmp_path / "gold/_metadata/regime_engine" / f"estimate_id={bad['estimate_id']}"
    catalog.mkdir(parents=True)
    pd.DataFrame(records).to_parquet(catalog / "manifest.parquet")
    bad["manifest_sha256"] = medallion.estimate_manifest_reference(tmp_path, bad["estimate_id"])[
        "gold_estimate_manifest_sha256"
    ]
    fake_reference = replay_module.estimate_manifest_reference
    fake_load = replay_module.load_existing_estimate

    def lookup(root, estimate_id):
        if estimate_id == bad["estimate_id"]:
            return medallion.estimate_manifest_reference(root, estimate_id)
        return fake_reference(root, estimate_id)

    def load(root, estimate_id, expected):
        if estimate_id == bad["estimate_id"]:
            return medallion.load_existing_estimate(root, estimate_id, expected)
        return fake_load(root, estimate_id, expected)

    monkeypatch.setattr(replay_module, "estimate_manifest_reference", lookup)
    monkeypatch.setattr(replay_module, "load_existing_estimate", load)
    doc = _manifest(
        [ref, bad, good],
        [_candidate("one", _epoch(feature_policy, ref, bad["week"]))],
        bad["week"],
        good["week"],
    )
    failed, evaluated = replay_module.replay(doc, tmp_path)["weeks"]
    assert failed["status"] == "failed"
    assert failed["error"]["type"] == "AttributeError"
    assert evaluated["status"] == "evaluated"


def test_policy_hashes_preserve_supplied_epoch_order(tmp_path, feature_policy, gold):
    add, _, _, _ = gold
    first, second, target = map(_pin, ["2026-01-06", "2026-01-13", "2026-01-20"])
    for pin in (first, second, target):
        add(pin)
    epochs = [
        _epoch(feature_policy, first, second["week"]),
        _epoch(feature_policy, second, target["week"], policy_id="next"),
    ]
    doc = _manifest(
        [first, second, target], [_candidate("one", *epochs)], target["week"], target["week"]
    )
    reversed_doc = deepcopy(doc)
    reversed_doc["candidates"][0]["policy"]["epochs"].reverse()
    first_report = replay_module.replay(doc, tmp_path)
    second_report = replay_module.replay(reversed_doc, tmp_path)
    first_schedule = first_report["candidate_schedules"][0]
    second_schedule = second_report["candidate_schedules"][0]
    assert (
        first_schedule["policy_document_sha256"]
        == hashlib.sha256(canonical_json(doc["candidates"][0]["policy"])).hexdigest()
    )
    assert first_schedule["policy_document_sha256"] != second_schedule["policy_document_sha256"]
    assert (
        first_schedule["normalized_policy_document_sha256"]
        == (second_schedule["normalized_policy_document_sha256"])
    )
    assert first_report["weeks"] == second_report["weeks"]


def test_replay_rejects_code_changes_during_run(tmp_path, feature_policy, gold, monkeypatch):
    add, _, _, _ = gold
    ref, target = map(_pin, ["2026-01-06", "2026-01-13"])
    add(ref)
    add(target)
    doc = _manifest(
        [ref, target],
        [_candidate("one", _epoch(feature_policy, ref, target["week"]))],
        target["week"],
        target["week"],
    )
    versions = iter(
        [{"code_sha256": {"medallion.py": "before"}}, {"code_sha256": {"medallion.py": "after"}}]
    )
    monkeypatch.setattr(replay_module, "_runtime", lambda: next(versions))
    with pytest.raises(ValueError, match="code changed during execution"):
        replay_module.replay(doc, tmp_path)


def test_persisted_identity_is_verified_with_its_own_backward_reference_chain(
    tmp_path, feature_policy, gold, monkeypatch
):
    add, values, _, _ = gold
    first, second, target = map(_pin, ["2026-01-06", "2026-01-13", "2026-01-20"])
    for pin in (first, second, target):
        add(pin)
    epoch1 = _epoch(feature_policy, first, second["week"])
    epoch2 = _epoch(feature_policy, second, target["week"], policy_id="next")
    verification = {
        "schema_version": "regime-identity-policy.v1",
        "epochs": [epoch1, epoch2],
    }
    registry = IdentityPolicyRegistry.from_document(verification, verifier=lambda _: True)
    values[second["estimate_id"]][0]["state_identity"] = map_state_identity(
        values[second["estimate_id"]][0],
        registry.resolve(4, exclusive_cutoff(date.fromisoformat(second["week"]))),
        values[first["estimate_id"]][0],
    )
    values[target["estimate_id"]][0]["state_identity"] = map_state_identity(
        values[target["estimate_id"]][0],
        registry.resolve(4, exclusive_cutoff(date.fromisoformat(target["week"]))),
        values[second["estimate_id"]][0],
    )
    base_load = replay_module.load_existing_estimate
    contexts = []

    def verifying_load(root, estimate_id, expected, **kwargs):
        summary, history = base_load(root, estimate_id, expected)
        context = kwargs.get("state_identity_context")
        contexts.append((estimate_id, context))
        try:
            medallion.validate_state_identity(summary, history, state_identity_context=context)
        except ValueError as exc:
            raise medallion.StateIdentityValidationError(str(exc)) from exc
        return summary, history

    monkeypatch.setattr(replay_module, "load_existing_estimate", verifying_load)
    doc = _manifest(
        [first, second, target], [_candidate("older", epoch1)], target["week"], target["week"]
    )
    doc["verification_policy"] = verification
    report = replay_module.replay(doc, tmp_path)
    (row,) = report["weeks"]
    assert row["status"] == "evaluated"
    assert row["reference_pin"] == first
    used_contexts = [
        (estimate, context[0].policy_id, context[1]["estimate_id"])
        for estimate, context in contexts
        if context
    ]
    assert used_contexts == [
        (second["estimate_id"], "anchor", first["estimate_id"]),
        (target["estimate_id"], "next", second["estimate_id"]),
    ]
    assert (
        report["provenance"]["verification_policy_document_sha256"]
        == hashlib.sha256(canonical_json(verification)).hexdigest()
    )

    second_identity = values[second["estimate_id"]][0]["state_identity"]
    values[second["estimate_id"]][0]["state_identity"] = map_state_identity(
        values[second["estimate_id"]][0], None
    )
    failed = replay_module.replay(doc, tmp_path)["weeks"][0]
    assert failed["status"] == "failed"
    assert (
        "persisted identity policy differs from verification_policy" in failed["error"]["message"]
    )
    values[second["estimate_id"]][0]["state_identity"] = second_identity

    target_identity = values[target["estimate_id"]][0]["state_identity"]
    values[target["estimate_id"]][0]["state_identity"] = map_state_identity(
        values[target["estimate_id"]][0], None
    )
    failed = replay_module.replay(doc, tmp_path)["weeks"][0]
    assert failed["status"] == "failed"
    assert (
        "persisted identity policy differs from verification_policy" in failed["error"]["message"]
    )
    values[target["estimate_id"]][0]["state_identity"] = target_identity

    without_policy = deepcopy(doc)
    del without_policy["verification_policy"]
    failed = replay_module.replay(without_policy, tmp_path)["weeks"][0]
    assert failed["status"] == "failed"
    assert "requires an applicable verification_policy" in failed["error"]["message"]

    tampered = deepcopy(values[target["estimate_id"]][0]["state_identity"])
    tampered["policy"]["policy_id"] = "forged"
    values[target["estimate_id"]][0]["state_identity"] = tampered
    failed = replay_module.replay(doc, tmp_path)["weeks"][0]
    assert failed["status"] == "failed"
    assert "differs from mapping" in failed["error"]["message"]


def test_inactive_persisted_policy_and_legacy_estimate_match_verification_schedule(
    tmp_path, feature_policy, gold
):
    add, values, _, _ = gold
    ref, current, later = map(_pin, ["2026-01-06", "2026-01-13", "2026-01-20"])
    for pin in (ref, current, later):
        add(pin)
    values[current["estimate_id"]][0]["state_identity"] = map_state_identity(
        values[current["estimate_id"]][0], None
    )
    candidate = _candidate("candidate", _epoch(feature_policy, ref, current["week"]))
    doc = _manifest([ref, current, later], [candidate], current["week"], later["week"])
    doc["verification_policy"] = {
        "schema_version": "regime-identity-policy.v1",
        "epochs": [_epoch(feature_policy, ref, later["week"])],
    }
    rows = replay_module.replay(doc, tmp_path)["weeks"]
    assert [row["status"] for row in rows] == ["evaluated", "evaluated"]


@pytest.mark.parametrize("value", [None, 1, [], "bad", True])
def test_cli_rejects_nonobject_manifest_without_traceback(tmp_path, capsys, value):
    path = tmp_path / "input.json"
    path.write_text(json.dumps(value))
    with pytest.raises(SystemExit) as result:
        replay_module.main(
            [
                "--manifest",
                str(path),
                "--gold-root",
                str(tmp_path / "lake"),
                "--output-dir",
                str(tmp_path / "output"),
            ]
        )
    assert result.value.code == 2
    error = capsys.readouterr().err
    assert "replay manifest must be a JSON object" in error
    assert "Traceback" not in error


def test_historical_candidate_names_follow_measured_reference_profiles():
    path = Path(__file__).resolve().parents[1] / "docs/identity-replay-study/input.json"
    manifest = json.loads(path.read_text())
    expected = {
        4: ["Lowest VSTOXX", "Lower VSTOXX", "Higher VSTOXX", "Highest VSTOXX"],
        5: ["Lowest VSTOXX", "Lower VSTOXX", "Middle VSTOXX", "Higher VSTOXX", "Highest VSTOXX"],
    }
    for candidate in manifest["candidates"]:
        for epoch in candidate["policy"]["epochs"]:
            identities = epoch["identities"]
            ordered = sorted(
                identities,
                key=lambda identity: float(
                    re.search(r"vstoxx_log_level=([^,]+)", identity["feature_profile"])[1]
                ),
            )
            assert [identity["label"] for identity in ordered] == expected[epoch["k"]]
            for rank, identity in enumerate(ordered, start=1):
                assert f"mean rank {rank} of {epoch['k']}" in identity["feature_profile"]


def test_replay_loads_real_gold_with_persisted_identity_chain(tmp_path, feature_policy):
    names = feature_policy.feature_sets[4].features
    source = _snapshot()
    source.long["feature_name"] = source.long["feature_name"].replace(
        dict(zip(FEATURES, names, strict=True))
    )
    values = (
        source.long[source.long["feature_name"].isin(names)]
        .pivot(index="timestamp_m1", columns="feature_name", values="value")
        .reindex(columns=names)
        .dropna()
    )
    result = _result(values)
    root = tmp_path / "lake"

    def write(week, estimate, epoch=None, reference=None, *, inactive_identity=False):
        as_of = date.fromisoformat(week)
        snapshot = replace(source, cutoff_exclusive=exclusive_cutoff(as_of))
        kwargs = {}
        if inactive_identity:
            kwargs["state_identity_by_k"] = {4: lambda summary: map_state_identity(summary, None)}
        if epoch is not None:
            kwargs = {
                "state_identity_by_k": {
                    4: lambda summary: map_state_identity(summary, epoch, reference)
                },
                "state_identity_context_by_k": {4: (epoch, reference)},
            }
        medallion.write_medallion(
            root,
            estimate,
            as_of,
            snapshot,
            feature_policy.source_sha256,
            "source-hash",
            "code-hash",
            {4: estimate},
            {"source_sha256": "source-hash"},
            {4: ("model_k4", names, feature_policy.feature_sets[4].feature_tuple_sha256, result)},
            persist_bronze=False,
            **kwargs,
        )
        digest = estimate_manifest_reference(root, estimate)["gold_estimate_manifest_sha256"]
        pin = {"week": week, "k": 4, "estimate_id": estimate, "manifest_sha256": digest}
        options = {"state_identity_context": (epoch, reference)} if epoch is not None else {}
        loaded = medallion.load_existing_estimate(
            root, estimate, {"estimate_id": estimate}, **options
        )
        return pin, loaded[0]

    first, first_summary = write("2026-02-03", "first")
    epoch1_doc = _epoch(feature_policy, first, "2026-02-10")
    epoch1 = IdentityPolicyRegistry.from_document(
        {"schema_version": "regime-identity-policy.v1", "epochs": [epoch1_doc]},
        verifier=lambda _: True,
    ).resolve(4, exclusive_cutoff(date(2026, 2, 10)))
    second, second_summary = write("2026-02-10", "second", epoch1, first_summary)
    epoch2_doc = _epoch(feature_policy, second, "2026-02-17", policy_id="next")
    verification = {
        "schema_version": "regime-identity-policy.v1",
        "epochs": [epoch1_doc, epoch2_doc],
    }
    epoch2 = IdentityPolicyRegistry.from_document(verification, verifier=lambda _: True).resolve(
        4, exclusive_cutoff(date(2026, 2, 17))
    )
    target, _ = write("2026-02-17", "target", epoch2, second_summary)
    doc = _manifest(
        [first, second, target],
        [_candidate("older", epoch1_doc)],
        target["week"],
        target["week"],
    )
    doc["verification_policy"] = verification
    (row,) = replay_module.replay(doc, root)["weeks"]
    assert row["status"] == "evaluated"
    assert row["reference_pin"] == first
    assert row["verified_target"]
    assert row["target_provenance"]["persisted_identity"]["policy"]["policy_id"] == "next"

    inactive_target, _ = write("2026-02-24", "inactive-target", inactive_identity=True)
    doc["estimates"].append(inactive_target)
    doc["periods"] = [
        {"id": "inactive", "start": inactive_target["week"], "end": inactive_target["week"]}
    ]
    (row,) = replay_module.replay(doc, root)["weeks"]
    assert row["status"] == "failed"
    assert "persisted identity policy differs from verification_policy" in row["error"]["message"]

    inactive_reference, inactive_summary = write(
        "2026-02-10", "inactive-reference", inactive_identity=True
    )
    new_epoch_doc = _epoch(feature_policy, inactive_reference, "2026-02-17", policy_id="next")
    new_verification = {
        "schema_version": "regime-identity-policy.v1",
        "epochs": [epoch1_doc, new_epoch_doc],
    }
    new_epoch = IdentityPolicyRegistry.from_document(
        new_verification, verifier=lambda _: True
    ).resolve(4, exclusive_cutoff(date(2026, 2, 17)))
    next_target, _ = write("2026-02-17", "next-target", new_epoch, inactive_summary)
    doc["estimates"] = [first, inactive_reference, next_target]
    doc["periods"] = [{"id": "chain", "start": next_target["week"], "end": next_target["week"]}]
    doc["verification_policy"] = new_verification
    (row,) = replay_module.replay(doc, root)["weeks"]
    assert row["status"] == "failed"
    assert "persisted identity reference verification failed" in row["error"]["message"]
    assert "persisted identity policy differs from verification_policy" in row["error"]["message"]


def test_historical_diagnostics_and_cli_outputs_use_the_pinned_epoch(
    tmp_path, feature_policy, gold, capsys
):
    add, _, _, _ = gold
    early, prior, regression, late = map(
        _pin, ["2013-11-26", "2024-01-02", "2024-01-09", "2026-11-24"]
    )
    for pin in (early, prior, regression, late):
        add(pin, shift=4 if pin is late else 0)
    manifest = _manifest(
        [late, regression, early, prior],
        [
            _candidate("early", _epoch(feature_policy, early, "2013-12-03")),
            _candidate("adjacent", _epoch(feature_policy, prior, regression["week"])),
        ],
        late["week"],
        late["week"],
    )
    manifest["diagnostics"] = [
        {
            "case": "covariance_regression",
            "k": 4,
            "candidate": "adjacent",
            "week": regression["week"],
            "reference_week": prior["week"],
        },
    ]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    root = tmp_path / "lake"
    output = tmp_path / "results"
    options = ["--manifest", str(path), "--gold-root", str(root), "--output-dir"]

    assert replay_module.main([*options, str(output)]) == 0
    assert sorted(p.name for p in output.iterdir()) == ["metrics.csv", "replay.json", "report.md"]
    report = json.loads((output / "replay.json").read_text())
    assert report["provenance"]["manifest_file_sha256"] == sha256_file(path)
    covariance, second_covariance, drift = report["diagnostics"]
    assert covariance["case"] == "covariance_regression" and covariance["status"] == "evaluated"
    assert covariance["selection_source"] == "manifest"
    assert second_covariance["reference_pin"] == early
    assert drift["case"] == "reference_drift" and drift["reference_pin"] == early
    assert drift["selection_source"] == "pinned_schedule"
    assert drift["states"][-1]["status"] == "unmatched"
    assert "all_states.rates.ambiguous" in (output / "metrics.csv").read_text()
    assert "2013-11-26 to 2026-11-24" in (output / "report.md").read_text()
    with pytest.raises(SystemExit, match="2"):
        replay_module.main([*options, str(root / "gold" / "review")])
    assert "outside the medallion roots" in capsys.readouterr().err
    assert not root.exists()
    with pytest.raises(SystemExit, match="2"):
        replay_module.main([*options, str(output)])
    assert "output already exists" in capsys.readouterr().err


def test_missing_effective_reference_fails_without_using_an_older_epoch(
    tmp_path, feature_policy, gold
):
    add, _, _, calls = gold
    old, missing, current = map(_pin, ["2026-01-06", "2026-01-13", "2026-01-20"])
    add(old)
    add(current)
    candidate = _candidate(
        "one",
        _epoch(feature_policy, old, missing["week"]),
        _epoch(feature_policy, missing, current["week"], policy_id="new"),
    )
    doc = _manifest([old, missing, current], [candidate], current["week"], current["week"])

    report = replay_module.replay(doc, tmp_path)
    (row,) = report["weeks"]
    assert row["status"] == "failed" and row["reason"] == "reference_gold"
    assert row["reference_pin"] == missing
    assert row["verified_target"]
    assert report["groups"][0]["all_states"]["counts"]["failed"] == 4
    assert calls == [current["estimate_id"]]


def test_status_rates_distinguish_ambiguous_unmatched_and_mapping_errors(
    tmp_path, feature_policy, gold
):
    add, _, _, _ = gold
    ref, current, bad = map(_pin, ["2026-01-06", "2026-01-13", "2026-01-20"])
    ref_summary, _ = add(ref)
    current_summary, _ = add(current)
    bad_summary, _ = add(bad)
    # Two exchangeable states and an outlier, followed by a non-positive covariance.
    ref_summary["state_means_native"][1] = ref_summary["state_means_native"][0]
    current_summary["state_means_native"][1] = current_summary["state_means_native"][0]
    current_summary["state_means_native"][3][0] = 100.0
    bad_summary["state_covariances_native"][0][0][0] = -1
    doc = _manifest(
        [ref, current, bad],
        [_candidate("one", _epoch(feature_policy, ref, current["week"]))],
        current["week"],
        bad["week"],
    )

    report = replay_module.replay(doc, tmp_path)
    evaluated, failed = report["weeks"]
    assert evaluated["selected_status"] == "ambiguous"
    assert failed["reason"] == "identity_mapping"
    group = report["groups"][0]
    assert group["all_states"]["rates"]["ambiguous"] == 2 / 8
    assert group["all_states"]["rates"]["unmatched"] == 1 / 8
    assert group["all_states"]["rates"]["failed"] == 4 / 8
    assert group["selected_states"]["rates"]["ambiguous"] == 1 / 2
    assert group["all_states"]["distance"]["n"] == 1
    assert group["all_states"]["nearest_distance"]["n"] == 4


def test_real_gold_loader_rejects_incomplete_pinned_manifest(tmp_path, feature_policy):
    pin = _pin("2026-01-06")
    catalog = (
        tmp_path
        / "gold"
        / "_metadata"
        / "regime_engine"
        / f"estimate_id={pin['estimate_id']}"
        / "manifest.parquet"
    )
    catalog.parent.mkdir(parents=True)
    pd.DataFrame({"artifact_type": ["forecast"], "record_type": ["summary"]}).to_parquet(catalog)
    pin["manifest_sha256"] = estimate_manifest_reference(tmp_path, pin["estimate_id"])[
        "gold_estimate_manifest_sha256"
    ]
    epoch = _epoch(feature_policy, pin, "2026-01-13")
    doc = _manifest([pin], [_candidate("one", epoch)], pin["week"], pin["week"])

    (row,) = replay_module.replay(doc, tmp_path)["weeks"]
    assert row["status"] == "failed"
    assert "incomplete manifest" in row["error"]["message"]
