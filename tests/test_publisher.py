from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import regime_engine.publisher as publisher
from regime_engine.config import DatabaseSettings


def _settings(tmp_path: Path) -> DatabaseSettings:
    password_file = tmp_path / "publisher-password"
    password_file.write_text("do-not-print-this-password\n", encoding="utf-8")
    password_file.chmod(0o600)
    return DatabaseSettings(
        host="db.example",
        port=5432,
        database="regimes",
        user="writer",
        password_file=password_file,
    )


def _with_inference(summary: dict[str, Any], states: pd.DataFrame) -> dict[str, Any]:
    k = int(summary.get("k", 4))
    return {
        **summary,
        "k": k,
        "feature_names": ["feature"],
        "observations": len(states),
        "inference_sha256": publisher.inference_history(states)["sha256"],
        "inference": publisher.inference_history(states),
    }


def _states(k: int = 4) -> pd.DataFrame:
    timestamps = pd.to_datetime(["2026-01-06", "2026-01-07"], utc=True)
    probabilities = np.full((2, k), 0.2 / (k - 1), dtype=float)
    probabilities[0, 0] = 0.8
    probabilities[1, 1] = 0.8
    probabilities[0, 1:] = 0.2 / (k - 1)
    probabilities[1, 0] = 0.2 / (k - 1)
    result = pd.DataFrame(
        {
            "timestamp_m1": timestamps,
            "feature": np.array([0.1, 0.2]),
            "available_at_utc": timestamps + pd.Timedelta(days=1),
            **{
                f"filtered_probability_state_{state}": probabilities[:, state] for state in range(k)
            },
            "selected_state": [0, 1],
            "confidence": probabilities.max(axis=1),
            "entropy": -np.sum(probabilities * np.log(probabilities), axis=1),
            "predictive_log_likelihood": [-1.2, -0.7],
        }
    )
    return result


def _records(summary: dict[str, Any], day: date):
    states = _states().iloc[:1].copy()
    return publisher.make_records(_with_inference(summary, states), states, day)


def _models() -> dict[int, tuple[dict[str, Any], pd.DataFrame]]:
    models = {}
    for k in (4, 5):
        models[k] = (
            {"estimate_id": f"estimate-k{k}", "k": k, "score": 1.25},
            _states(k),
        )
    return {
        k: (_with_inference(summary, states), states) for k, (summary, states) in models.items()
    }


class FakeDatabase:
    def __init__(self) -> None:
        self.rows: dict[str, dict[str, tuple[Any, ...]]] = {"k4": {}, "k5": {}}
        self.inserts: list[tuple[str, list[tuple[Any, ...]]]] = []
        self.query_estimate_ids: list[tuple[Any, ...]] = []
        self.found_ids: set[str] = set()
        self.fail_insert_table: str | None = None
        self.skip_one_insert = False
        self.null_insert_timestamp = False
        self.transaction_timestamp = datetime(2026, 2, 4, tzinfo=UTC)
        self.commit_count = 0
        self.rollback_count = 0
        self.connect_kwargs: dict[str, Any] | None = None
        self._table = "k4"

    def connect(self, **kwargs: Any) -> FakeConnection:
        self.connect_kwargs = kwargs
        return FakeConnection(self)


class FakeConnection:
    def __init__(self, database: FakeDatabase) -> None:
        self.database = database
        self.initial_rows = {table: rows.copy() for table, rows in database.rows.items()}

    def __enter__(self) -> FakeConnection:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def cursor(self) -> FakeCursor:
        return FakeCursor(self.database)

    def execute(self, query: object, params: tuple[Any, ...]) -> FakeResult:
        self.database.query_estimate_ids.append(params)
        return FakeResult([(estimate_id,) for estimate_id in self.database.found_ids])

    def commit(self) -> None:
        self.database.commit_count += 1

    def rollback(self) -> None:
        self.database.rollback_count += 1
        self.database.rows = self.initial_rows


class FakeResult:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self.rows = rows

    def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self.rows)


class FakeCursor:
    def __init__(self, database: FakeDatabase) -> None:
        self.database = database
        self.result = FakeResult([])

    def __enter__(self) -> FakeCursor:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def execute(self, query: object, params: tuple[Any, ...]) -> None:
        expected_json, estimate_id = params
        self.database._table = "k4" if estimate_id.endswith("k4") else "k5"
        rows = self.database.rows[self.database._table]
        expected_payload = json.loads(expected_json)
        row = rows.get(estimate_id)
        self.result = FakeResult(
            [
                (
                    *row[:4],
                    publisher._canonical_json(row[3])
                    == publisher._canonical_json(expected_payload),
                    row[4],
                )
            ]
            if row is not None
            else []
        )

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self.result.fetchall()

    def executemany(self, query: object, params_seq: list[tuple[Any, ...]]) -> None:
        table = "k4" if params_seq[0][0].endswith("k4") else "k5"
        self.database._table = table
        self.database.inserts.append((table, list(params_seq)))
        if self.database.fail_insert_table == table:
            raise RuntimeError("database insert failed")
        for index, values in enumerate(params_seq):
            if self.database.skip_one_insert and index == len(params_seq) - 1:
                self.database.skip_one_insert = False
                continue
            estimate_id, as_of, record_type, digest, payload, published_at = values
            payload_dict = json.loads(payload)
            # Mimic ON CONFLICT DO NOTHING while retaining the Gold content.
            self.database.rows[table].setdefault(
                estimate_id,
                (
                    as_of,
                    record_type,
                    digest,
                    payload_dict,
                    None
                    if self.database.null_insert_timestamp
                    else (published_at or self.database.transaction_timestamp),
                ),
            )


def _patch_connect(monkeypatch: pytest.MonkeyPatch, database: FakeDatabase) -> None:
    monkeypatch.setattr(publisher.psycopg, "connect", database.connect)


def test_make_records_keeps_model_forecast_and_gold_reference_in_one_summary() -> None:
    day = date(2026, 2, 4)
    summary = {
        "estimate_id": "e-1",
        "record_type": "state",
        "state_persistence": {"schema_version": "regime-state-persistence.v1"},
        "transition_matrix": [[1.0]],
        "forecasts": [{"horizon_observations": 1, "state_probabilities": [1.0]}],
        "gold_estimate_manifest_path": "gold/manifest.parquet",
        "gold_estimate_manifest_sha256": "a" * 64,
    }

    [record] = _records(summary, day)

    assert record[:3] == ("e-1", day, "summary")
    assert all(record[4][key] == summary[key] for key in summary if key != "record_type")
    assert record[4]["record_type"] == "summary"
    assert record[4]["state_persistence"] == summary["state_persistence"]
    history = record[4]["inference"]
    assert history["schema_version"] == "regime-inference-summary.v1"
    assert history["observations"][0]["timestamp_m1"] == "2026-01-06T00:00:00+00:00"
    assert history["observations"][0]["selected_state"] == 0
    assert history["sha256"] == publisher.content_sha256(history["observations"])
    assert record[3] == publisher.content_sha256(record[4])


def test_assert_stored_records_match_complete_and_missing() -> None:
    records = _records({"estimate_id": "e-1"}, date(2026, 2, 4))
    stored = [(*record[1:4], record[4]) for record in records]

    assert publisher._assert_stored_records_match(stored, records, 4) == set()
    assert publisher._assert_stored_records_match([], records, 4) == {0}


def test_publish_rejects_mutated_early_inference_before_and_after_insert(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = FakeDatabase()
    _patch_connect(monkeypatch, database)
    models = _models()
    day = date(2026, 2, 4)
    summary, states = models[4]
    changed = states.copy()
    changed.loc[0, "confidence"] = 0.12
    with pytest.raises(
        RuntimeError,
        match="probabilities are inconsistent|inference differs from verified Gold",
    ):
        publisher.make_records(summary, changed, day)

    publisher.publish_models(_settings(tmp_path), "regime_engine", day, models)
    stored = database.rows["k4"]["estimate-k4"]
    observations = stored[3]["inference"]["observations"]
    assert observations[0]["confidence"] == 0.8
    assert observations[1]["confidence"] == 0.8
    observations[0]["confidence"] = 0.12
    with pytest.raises(RuntimeError, match="differs from its Gold payload"):
        publisher.publish_models(_settings(tmp_path), "regime_engine", day, models)
    assert database.commit_count == 1
    assert database.rollback_count == 1


def test_assert_stored_records_compares_payload_types_independently_of_digest() -> None:
    records = _records({"estimate_id": "e-1", "score": 1}, date(2026, 2, 4))
    record = records[0]
    stored_payload = {**record[4], "score": True}
    stored = [(*record[1:4], stored_payload)]

    with pytest.raises(RuntimeError, match="differs from its Gold payload"):
        publisher._assert_stored_records_match(stored, records, 4)


def test_assert_stored_records_accepts_jsonb_signed_zero_normalization() -> None:
    records = _records({"estimate_id": "e-1", "score": -0.0}, date(2026, 2, 4))
    record = records[0]
    stored_payload = {**record[4], "score": 0.0}
    stored = [(*record[1:4], stored_payload)]

    assert publisher._assert_stored_records_match(stored, records, 4) == set()


def test_assert_stored_records_rejects_modified_digest() -> None:
    records = _records({"estimate_id": "e-1", "score": 1.0}, date(2026, 2, 4))
    record = records[0]
    stored = [(*record[1:3], "0" * 64, record[4])]

    with pytest.raises(RuntimeError, match="differs from its Gold payload"):
        publisher._assert_stored_records_match(stored, records, 4)


def test_assert_stored_records_uses_lossless_database_jsonb_equality_flag() -> None:
    records = _records({"estimate_id": "e-1", "score": 1.0}, date(2026, 2, 4))
    record = records[0]
    stored = [(*record[1:4], record[4], False)]

    with pytest.raises(RuntimeError, match="differs from its Gold payload"):
        publisher._assert_stored_records_match(stored, records, 4)


@pytest.mark.parametrize(
    ("stored_change", "message"),
    [
        ("duplicate", "multiple rows"),
        ("unexpected", "multiple rows"),
        ("mismatch", "differs from its Gold payload"),
    ],
)
def test_assert_stored_records_match_rejects_bad_rows(stored_change: str, message: str) -> None:
    records = _records({"estimate_id": "e-1"}, date(2026, 2, 4))
    row = (*records[0][1:4], records[0][4])
    if stored_change == "duplicate":
        stored = [row, row]
    elif stored_change == "unexpected":
        stored = [row, row]
    else:
        stored = [(row[0], "state", *row[2:])]

    with pytest.raises(RuntimeError, match=message):
        publisher._assert_stored_records_match(stored, records, 5)


def test_find_published_estimate_ids_queries_both_ks_once_and_handles_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = FakeDatabase()
    database.found_ids = {"found-1", "found-2"}
    _patch_connect(monkeypatch, database)
    settings = _settings(tmp_path)

    assert publisher.find_published_estimate_ids(settings, "regime_engine", (4, 5), []) == set()
    assert database.connect_kwargs is None
    assert publisher.find_published_estimate_ids(
        settings, "regime_engine", (4, 5), ["found-1", "missing"]
    ) == {"found-1", "found-2"}
    assert database.query_estimate_ids == [(["found-1", "missing"],) * 2]
    assert database.connect_kwargs is not None
    assert database.connect_kwargs["autocommit"] is True
    assert database.connect_kwargs["password"] == "do-not-print-this-password"


def test_find_published_estimate_ids_rejects_unsafe_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_connect(monkeypatch, FakeDatabase())

    with pytest.raises(ValueError, match="Unsafe PostgreSQL identifier"):
        publisher.find_published_estimate_ids(_settings(tmp_path), "public;drop", (4,), ["e1"])


def test_publish_models_inserts_both_estimates_and_does_not_print_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    database = FakeDatabase()
    _patch_connect(monkeypatch, database)
    publisher.publish_models(_settings(tmp_path), "regime_engine", date(2026, 2, 4), _models())

    assert [table for table, _ in database.inserts] == ["k4", "k5"]
    assert [len(values) for _, values in database.inserts] == [1, 1]
    assert database.commit_count == 1
    assert database.rollback_count == 0
    assert len(database.rows["k4"]) == len(database.rows["k5"]) == 1
    assert "do-not-print-this-password" not in capsys.readouterr().out
    assert "do-not-print-this-password" not in capsys.readouterr().err


def test_publish_models_is_idempotent_for_verified_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = FakeDatabase()
    for k, (summary, states) in _models().items():
        table = f"k{k}"
        for record in publisher.make_records(summary, states, date(2026, 2, 4)):
            database.rows[table][record[0]] = (
                *record[1:4],
                record[4],
                database.transaction_timestamp,
            )
    _patch_connect(monkeypatch, database)

    publisher.publish_models(_settings(tmp_path), "regime_engine", date(2026, 2, 4), _models())

    assert database.inserts == []
    assert database.commit_count == 1
    assert database.rollback_count == 0


def test_publish_models_retries_only_the_missing_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = FakeDatabase()
    [record] = publisher.make_records(*_models()[4], date(2026, 2, 4))
    existing_publication_time = datetime(2026, 1, 30, tzinfo=UTC)
    database.rows["k4"][record[0]] = (
        *record[1:4],
        record[4],
        existing_publication_time,
    )
    _patch_connect(monkeypatch, database)

    publisher.publish_models(_settings(tmp_path), "regime_engine", date(2026, 2, 4), _models())

    assert [table for table, _ in database.inserts] == ["k5"]
    assert len(database.rows["k4"]) == len(database.rows["k5"]) == 1
    assert database.rows["k4"][record[0]][4] == existing_publication_time
    assert database.rows["k5"]["estimate-k5"][4] == existing_publication_time
    assert database.commit_count == 1


def test_publish_models_rejects_null_preexisting_publication_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = FakeDatabase()
    [record] = publisher.make_records(*_models()[4], date(2026, 2, 4))
    database.rows["k4"][record[0]] = (
        *record[1:4],
        record[4],
        None,
    )
    _patch_connect(monkeypatch, database)

    with pytest.raises(RuntimeError, match="null publication time"):
        publisher.publish_models(_settings(tmp_path), "regime_engine", date(2026, 2, 4), _models())

    assert database.inserts == []
    assert database.rollback_count == 1


def test_publish_models_rejects_null_final_publication_times(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = FakeDatabase()
    database.null_insert_timestamp = True
    _patch_connect(monkeypatch, database)

    with pytest.raises(RuntimeError, match="null publication time"):
        publisher.publish_models(_settings(tmp_path), "regime_engine", date(2026, 2, 4), _models())

    assert database.commit_count == 0
    assert database.rollback_count == 1


def test_publish_models_mismatch_rolls_back_without_inserting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = FakeDatabase()
    [record] = publisher.make_records(*_models()[4], date(2026, 2, 4))
    database.rows["k4"][record[0]] = (
        date(2026, 2, 4),
        "summary",
        "wrong-digest",
        {**record[4], "score": "tampered"},
        database.transaction_timestamp,
    )
    _patch_connect(monkeypatch, database)

    with pytest.raises(RuntimeError, match="differs from its Gold payload"):
        publisher.publish_models(_settings(tmp_path), "regime_engine", date(2026, 2, 4), _models())

    assert database.inserts == []
    assert database.commit_count == 0
    assert database.rollback_count == 1


def test_publish_models_database_failure_rolls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = FakeDatabase()
    database.fail_insert_table = "k5"
    _patch_connect(monkeypatch, database)

    with pytest.raises(RuntimeError, match="database insert failed"):
        publisher.publish_models(_settings(tmp_path), "regime_engine", date(2026, 2, 4), _models())

    assert [table for table, _ in database.inserts] == ["k4", "k5"]
    assert database.rows == {"k4": {}, "k5": {}}
    assert database.commit_count == 0
    assert database.rollback_count == 1


def test_publish_models_rechecks_and_rolls_back_if_insert_is_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = FakeDatabase()
    database.skip_one_insert = True
    _patch_connect(monkeypatch, database)

    with pytest.raises(RuntimeError, match="still missing its Gold summary"):
        publisher.publish_models(_settings(tmp_path), "regime_engine", date(2026, 2, 4), _models())

    assert database.commit_count == 0
    assert database.rollback_count == 1


def test_publish_models_rejects_incomplete_k_set_before_password_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = DatabaseSettings("host", 5432, "db", "user", tmp_path / "missing")
    monkeypatch.setattr(
        publisher.psycopg,
        "connect",
        lambda **_: pytest.fail("must not connect for an incomplete K set"),
    )

    with pytest.raises(ValueError, match="complete K4 and K5"):
        publisher.publish_models(settings, "regime_engine", date(2026, 2, 4), {4: _models()[4]})
