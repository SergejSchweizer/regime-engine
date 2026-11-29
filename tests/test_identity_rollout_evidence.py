"""Regression checks for the read-only rollout evidence helpers."""

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from regime_engine.medallion import sha256_file

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs" / "identity-rollout-evidence"


def load_capture():
    spec = importlib.util.spec_from_file_location("rollout_capture", EVIDENCE / "capture.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def anchor(tmp_path):
    estimate_id = "a" * 64
    artifact = tmp_path / "gold" / f"dataset_id={estimate_id}" / "summary.json"
    artifact.parent.mkdir(parents=True)
    artifact.write_text(
        json.dumps(
            {
                "estimate_id": estimate_id,
                "as_of_date": "2024-01-02",
                "k": 4,
                "inference_sha256": "inference",
                "feature_names": ["feature"],
                "feature_tuple_sha256": "feature-hash",
                "state_means_native": [[1]],
                "state_covariances_native": [[[1]]],
            }
        )
    )
    manifest = (
        tmp_path
        / "gold"
        / "_metadata"
        / "regime_engine"
        / f"estimate_id={estimate_id}"
        / "manifest.parquet"
    )
    manifest.parent.mkdir(parents=True)
    record = {
        "artifact_type": "model_parameters_json",
        "path": artifact.relative_to(tmp_path).as_posix(),
        "sha256": sha256_file(artifact),
        "run_id": "b" * 64,
    }

    def write_manifest():
        pd.DataFrame([record]).to_parquet(manifest)

    write_manifest()
    row = {
        "week": "2024-01-02",
        "k": 4,
        "estimate_id": estimate_id,
        "manifest_path": manifest.relative_to(tmp_path).as_posix(),
        "manifest_sha256": sha256_file(manifest),
        "inference_sha256": "inference",
        "published_at": "2026-11-28T17:19:31+00:00",
        "db_observed_at_utc": "2026-11-29T00:00:00+00:00",
    }
    return row, record, write_manifest


def test_capture_verifies_manifest_before_parsing(tmp_path, anchor, monkeypatch):
    row, _, _ = anchor
    row["manifest_sha256"] = "0" * 64

    def fail_if_parsed(*args, **kwargs):
        pytest.fail("untrusted manifest was parsed")

    monkeypatch.setattr(pd, "read_parquet", fail_if_parsed)
    with pytest.raises(ValueError, match="manifest digest differs"):
        load_capture().inspect_anchors(tmp_path, [row])


@pytest.mark.parametrize("path", ["../secret", "/tmp/secret", "gold/dataset_id=other/file"])
def test_capture_rejects_artifact_outside_estimate(tmp_path, anchor, path):
    row, record, write_manifest = anchor
    record["path"] = path
    write_manifest()
    row["manifest_sha256"] = sha256_file(tmp_path / row["manifest_path"])
    with pytest.raises(RuntimeError, match="escapes its estimate"):
        load_capture().inspect_anchors(tmp_path, [row])


def test_capture_rejects_symlinked_artifact(tmp_path, anchor):
    row, record, write_manifest = anchor
    outside = tmp_path / "outside"
    outside.write_text("secret")
    artifact = tmp_path / record["path"]
    artifact.unlink()
    artifact.symlink_to(outside)
    write_manifest()
    row["manifest_sha256"] = sha256_file(tmp_path / row["manifest_path"])
    with pytest.raises(RuntimeError, match="escapes its estimate"):
        load_capture().inspect_anchors(tmp_path, [row])


def test_capture_rejects_symlinked_estimate_directory_outside_gold(tmp_path, anchor):
    row, record, _ = anchor
    estimate_dir = (tmp_path / record["path"]).parent
    outside = tmp_path / "outside-estimate"
    estimate_dir.rename(outside)
    estimate_dir.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="estimate directory escapes Gold root"):
        load_capture().inspect_anchors(tmp_path, [row])


def test_capture_rejects_invalid_run_id_before_receipt_access(tmp_path, anchor):
    row, record, write_manifest = anchor
    record["run_id"] = "../../outside"
    write_manifest()
    row["manifest_sha256"] = sha256_file(tmp_path / row["manifest_path"])
    with pytest.raises(ValueError, match="Invalid Gold run ID"):
        load_capture().inspect_anchors(tmp_path, [row])


def test_capture_rejects_symlinked_receipt(tmp_path, anchor):
    row, record, _ = anchor
    run_dir = tmp_path / "gold" / "_metadata" / "regime_engine" / f"run_id={record['run_id']}"
    run_dir.mkdir()
    outside = tmp_path / "outside-receipt.json"
    outside.write_text("{}")
    (run_dir / "publication.json").symlink_to(outside)
    with pytest.raises(ValueError, match="receipt path escapes"):
        load_capture().inspect_anchors(tmp_path, [row])


def test_capture_accepts_verified_anchor(tmp_path, anchor):
    row, _, _ = anchor
    evidence, profiles = load_capture().inspect_anchors(tmp_path, [row])
    assert evidence[0]["manifest_sha256"] == row["manifest_sha256"]
    assert profiles["2024-01-02", 4]["estimate_id"] == row["estimate_id"]


@pytest.fixture
def replay_data():
    rows, pins, weeks = [], [], []
    for k in (4, 5):
        estimate_id = str(k) * 64
        pin = {
            "week": "2024-01-02",
            "k": k,
            "estimate_id": estimate_id,
            "manifest_sha256": "a" * 64,
        }
        provenance = {
            "inference_sha256": "b" * 64,
            "source_sha256": "c" * 64,
            "feature_tuple_sha256": "d" * 64,
            "source_vintage_mode": "retrospective_current_snapshot",
        }
        rows.append(
            {
                "week": pin["week"],
                "table_k": k,
                "manifest_path": (
                    f"gold/_metadata/regime_engine/estimate_id={estimate_id}/manifest.parquet"
                ),
                "manifest_sha256": pin["manifest_sha256"],
                "published_at": "2026-11-28T17:19:31+00:00",
                "latest_selected_state": 0,
                **provenance,
            }
        )
        pins.append(pin)
        weeks.append(
            {
                "week": pin["week"],
                "k": k,
                "candidate": "test",
                "pin": pin.copy(),
                "verified_target": True,
                "target_provenance": provenance.copy(),
                "selected_local_state_id": 0,
                "status": "evaluated",
                "selected_status": "matched",
                "states": [{"status": "matched"} for _ in range(k)],
                "complete_local_permutation": False,
                "epoch_digest": "epoch",
            }
        )
    return {"rows": rows}, {"inputs": {"estimates": pins}, "weeks": weeks, "diagnostics": []}


def run_summary(tmp_path, snapshot, replay):
    snapshot_file = tmp_path / "snapshot.json"
    replay_file = tmp_path / "replay.json"
    output = tmp_path / "output"
    output.mkdir()
    snapshot_file.write_text(json.dumps(snapshot))
    replay_file.write_text(json.dumps(replay))
    result = subprocess.run(
        [
            sys.executable,
            str(EVIDENCE / "summarize.py"),
            "--snapshot",
            str(snapshot_file),
            "--replay",
            str(replay_file),
            "--out",
            str(output),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    diagnostics = json.loads((output / "target-cross-check.json").read_text())
    return result, diagnostics


def test_summary_accepts_matching_pair(tmp_path, replay_data):
    result, diagnostics = run_summary(tmp_path, *replay_data)
    assert result.returncode == 0, result.stderr
    assert diagnostics["problems"] == []


@pytest.mark.parametrize("section", ["weeks", "diagnostics"])
@pytest.mark.parametrize(
    "status,reason",
    [
        ("failed", "reference_gold"),
        ("failed", "identity_mapping"),
        ("missing", "missing_reference"),
    ],
)
def test_summary_rejects_failed_or_missing_verified_target(
    tmp_path, replay_data, section, status, reason
):
    snapshot, replay = copy.deepcopy(replay_data)
    row = replay["weeks"][0]
    if section == "diagnostics":
        row = copy.deepcopy(row)
        row["case"] = "reference_drift"
        replay[section].append(row)
    row["status"] = status
    row["reason"] = reason
    result, diagnostics = run_summary(tmp_path, snapshot, replay)
    assert result.returncode != 0
    assert [[row["week"], row["k"]], status, reason] in diagnostics["problems"]
    assert (tmp_path / "output" / "comparison.csv").is_file()


@pytest.mark.parametrize(
    "change", ["manifest_path", "publication_time", "pin_id", "missing_pair", "missing_pin"]
)
def test_summary_reports_mismatch_and_exits_nonzero(tmp_path, replay_data, change):
    snapshot, replay = copy.deepcopy(replay_data)
    if change == "manifest_path":
        snapshot["rows"][0]["manifest_path"] = snapshot["rows"][1]["manifest_path"]
        expected = "manifest_path"
    elif change == "publication_time":
        snapshot["rows"][1]["published_at"] = "2026-11-28T17:19:32+00:00"
        expected = "publication_pair_mismatch"
    elif change == "pin_id":
        replay["inputs"]["estimates"][0]["estimate_id"] = "f" * 64
        expected = "manifest_path"
    elif change == "missing_pair":
        snapshot["rows"].pop()
        expected = "publication_pair_mismatch"
    else:
        replay["inputs"]["estimates"].pop()
        expected = "active_pin_mismatch"
    result, diagnostics = run_summary(tmp_path, snapshot, replay)
    assert result.returncode != 0
    assert expected in json.dumps(diagnostics["problems"])
    assert (tmp_path / "output" / "comparison.csv").is_file()
