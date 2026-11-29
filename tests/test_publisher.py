from __future__ import annotations

import json
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psycopg
import pytest
from test_identity_rollout_rehearsal import _connect, _rows
from test_identity_rollout_rehearsal import _settings as _database_settings
from test_identity_rollout_rehearsal import cluster as cluster
from test_summary_migration import _gold_pair, _seed_legacy_gold, _seed_run

import regime_engine.publisher as publisher
from regime_engine.config import DatabaseSettings
from regime_engine.medallion import load_existing_estimate


def _settings(tmp_path: Path) -> DatabaseSettings:
    secret = tmp_path / "password"
    secret.write_text("secret\n", encoding="utf-8")
    secret.chmod(0o600)
    return DatabaseSettings("db", 5432, "regimes", "writer", secret)


def _states(k: int) -> pd.DataFrame:
    times = pd.to_datetime(["2026-01-06", "2026-01-07"], utc=True)
    probs = np.full((2, k), 0.2 / (k - 1))
    probs[0, 0] = probs[1, 1] = 0.8
    probs[0, 1] = probs[1, 0] = 0.2 / (k - 1)
    return pd.DataFrame(
        {
            "timestamp_m1": times,
            "feature": [0.1, 0.2],
            "available_at_utc": times + pd.Timedelta(days=1),
            **{f"filtered_probability_state_{i}": probs[:, i] for i in range(k)},
            "selected_state": [0, 1],
            "confidence": probs.max(axis=1),
            "entropy": -np.sum(probs * np.log(probs), axis=1),
            "predictive_log_likelihood": [-1.2, -0.7],
        }
    )


def _models() -> dict[int, tuple[dict[str, Any], pd.DataFrame]]:
    result = {}
    for k in (4, 5):
        states = _states(k)
        history = publisher.inference_history(states)
        result[k] = (
            {
                "estimate_id": f"estimate-k{k}",
                "as_of_date": "2026-02-03",
                "k": k,
                "feature_names": ["feature"],
                "source_sha256": "source-sha",
                "feature_tuple_sha256": f"tuple-{k}",
                "feature_policy_sha256": "policy-sha",
                "code_sha256": "code-sha",
                "model_config_sha256": "config-sha",
                "precision_probe": 0.1,
                "observations": len(states),
                "inference_sha256": history["sha256"],
                "inference": history,
                "gold_estimate_manifest_path": (
                    f"gold/_metadata/estimate_id=estimate-k{k}/manifest.parquet"
                ),
            },
            states,
        )
    return result


def _table_from_query(query: object) -> str:
    query_repr = repr(query)
    return "k4" if "k4" in query_repr else "k5"


class _Connection:
    def __init__(self, db: _Database):
        self.db = db
        self.before = {k: v.copy() for k, v in db.rows.items()}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    def cursor(self):
        return _Cursor(self.db)

    def commit(self):
        self.db.commits += 1

    def rollback(self):
        self.db.rollbacks += 1
        self.db.rows = self.before


class _Cursor:
    def __init__(self, db: _Database):
        self.db = db
        self.result = []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    def execute(self, query: object, params: tuple[Any, ...]):
        self.db.calls.append((repr(query), params))
        table = _table_from_query(query)
        if "payload =" in repr(query):
            day, expected = params[1], json.loads(params[0])
            row = self.db.rows[table].get(day)
            self.result = (
                []
                if row is None
                else [(datetime.combine(day, datetime.min.time(), UTC), row[0] == expected, row[1])]
            )
        elif "DELETE" in repr(query):
            self.db.rows[table].pop(params[0], None)

    def fetchall(self):
        return self.result

    def executemany(self, query: object, params: list[tuple[Any, ...]]):
        table = _table_from_query(query)
        self.db.calls.append((repr(query), tuple()))
        if self.db.fail_table == table:
            raise RuntimeError("injected insert failure")
        for as_of, payload in params:
            self.db.rows[table][as_of] = (json.loads(payload), self.db.now)


class _Database:
    def __init__(self):
        self.rows: dict[str, dict[date, tuple[dict[str, Any], datetime]]] = {"k4": {}, "k5": {}}
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.fail_table: str | None = None
        self.now = datetime(2026, 2, 4, tzinfo=UTC)
        self.commits = self.rollbacks = 0

    def connect(self, **_):
        return _Connection(self)


def test_make_records_strips_postgres_metadata_but_keeps_inference_integrity() -> None:
    summary, states = _models()[4]
    [record] = publisher.make_records(summary, states, date(2026, 2, 3))
    as_of, payload = record
    assert as_of == date(2026, 2, 3)
    assert not {"estimate_id", "estimate_ids", "record_sha256", "record_type"} & payload.keys()
    assert payload["inference_sha256"] == payload["inference"]["sha256"]


def _verified_generations(root):
    lake = root / "lake"
    result = {}
    for suffix in ("-old", "-new"):
        gold, rows, _ = _gold_pair(suffix)
        _seed_legacy_gold(lake, gold, rows)
        run_dir = _seed_run(lake, f"run{suffix}")
        metadata_path = run_dir / "run.json"
        metadata = json.loads(metadata_path.read_text())
        metadata["estimate_ids"] = {str(k): f"estimate-k{k}{suffix}" for k in (4, 5)}
        metadata_path.write_text(json.dumps(metadata))
        result[suffix] = {
            k: load_existing_estimate(
                lake, f"estimate-k{k}{suffix}", {"estimate_id": f"estimate-k{k}{suffix}"}
            )
            for k in (4, 5)
        }
        assert all(item is not None for item in result[suffix].values())
    return lake, result


def test_publish_atomically_replaces_date_pair_and_uses_date_only_key(cluster) -> None:
    root, socket = cluster
    settings = _database_settings(root, socket)
    lake, generations = _verified_generations(root)
    day = date(2026, 11, 24)
    publisher.publish_models(
        settings.destination,
        settings.destination_schema,
        day,
        generations["-old"],
        medallion_dir=lake,
    )
    with _connect(settings.destination) as writer:
        before = _rows(writer, day)
        publisher.publish_models(
            settings.destination,
            settings.destination_schema,
            day,
            generations["-new"],
            medallion_dir=lake,
        )
        after = _rows(writer, day)
    for k in (4, 5):
        [(old_id, old_date, old_payload, _)] = before[k]
        [(new_id, new_date, new_payload, _)] = after[k]
        assert new_id == old_id and new_date == old_date
        assert new_payload != old_payload
        assert f"estimate-k{k}-new" in new_payload["gold_estimate_manifest_path"]
    assert after[4][0][3] == after[5][0][3]


def test_publish_rolls_back_both_tables_if_second_insert_fails(cluster) -> None:
    root, socket = cluster
    settings = _database_settings(root, socket)
    lake, generations = _verified_generations(root)
    day = date(2026, 11, 24)
    publisher.publish_models(
        settings.destination,
        settings.destination_schema,
        day,
        generations["-old"],
        medallion_dir=lake,
    )
    with (
        _connect(settings.destination, admin=True) as admin,
        _connect(settings.destination) as writer,
    ):
        before = _rows(writer, day)
        admin.execute(
            """
            CREATE FUNCTION regime_engine.fail_test_k5() RETURNS trigger LANGUAGE plpgsql AS $$
            BEGIN
                IF EXISTS (SELECT FROM regime_engine.k4
                           WHERE as_of_date=NEW.as_of_date
                             AND payload->>'gold_estimate_manifest_path'
                                 LIKE '%estimate-k4-new%') THEN
                    RAISE EXCEPTION 'K5 rejected after K4 replacement';
                END IF;
                RAISE EXCEPTION 'K4 was not replaced before K5';
            END $$
            """
        )
        admin.execute("""CREATE TRIGGER fail_test_k5 BEFORE INSERT ON regime_engine.k5
                         FOR EACH ROW EXECUTE FUNCTION regime_engine.fail_test_k5()""")
        with pytest.raises(psycopg.Error, match="K5 rejected after K4 replacement"):
            publisher.publish_models(
                settings.destination,
                settings.destination_schema,
                day,
                generations["-new"],
                medallion_dir=lake,
            )
        assert _rows(writer, day) == before


def test_publish_requires_gold_root_before_database_access(tmp_path, monkeypatch):
    monkeypatch.setattr(publisher.psycopg, "connect", lambda **_: pytest.fail("database access"))
    with pytest.raises(ValueError, match="verified Gold root"):
        publisher.publish_models(_settings(tmp_path), "regime_engine", date(2026, 2, 3), _models())


def test_publish_rejects_single_k_before_database_access(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="complete K4 and K5"):
        publisher.publish_models(
            _settings(tmp_path), "regime_engine", date(2026, 2, 3), {4: _models()[4]}
        )


class _ReadConnection:
    def __init__(self, rows):
        self.rows = rows

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    def execute(self, query, _params):
        table = _table_from_query(query)
        result = self.rows.get(table)
        return type("Result", (), {"fetchall": lambda _self: [] if result is None else [result]})()


def _seed_pair_lineage(root: Path, models, ids=None, run_id="run-pair") -> None:
    ids = ids or {k: models[k][0]["estimate_id"] for k in (4, 5)}
    directory = root / "gold" / "_metadata" / "regime_engine" / f"run_id={run_id}"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "run.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "as_of_date": "2026-02-03",
                "estimate_ids": {str(k): ids[k] for k in (4, 5)},
                "completed_ks": [4, 5],
                "source_sha256": "source-sha",
                "lineage": {
                    "estimate_ids": {str(k): ids[k] for k in (4, 5)},
                    "source_sha256": "source-sha",
                    "feature_tuple_sha256_by_k": {str(k): f"tuple-{k}" for k in (4, 5)},
                    "feature_policy_sha256": "policy-sha",
                    "code_sha256": "code-sha",
                    "model_config_sha256": "config-sha",
                },
            }
        )
    )


def test_last_only_verifies_production_summary_shape_against_gold(tmp_path, monkeypatch) -> None:
    models = _models()
    day = date(2026, 2, 3)
    rows = {
        f"k{k}": (
            json.dumps(publisher.make_records(summary, states, day)[0][1]),
            datetime(2026, 2, 4, tzinfo=UTC),
        )
        for k, (summary, states) in models.items()
    }
    _seed_pair_lineage(tmp_path / "lake", models)
    monkeypatch.setattr(publisher.psycopg, "connect", lambda **_: _ReadConnection(rows))
    monkeypatch.setattr(
        publisher,
        "load_existing_estimate",
        lambda _root, estimate_id, _identity: models[int(estimate_id[-1])],
    )

    assert publisher.has_verified_published_pair(
        _settings(tmp_path), "regime_engine", day, tmp_path / "lake"
    )


def test_last_only_rejects_crossed_gold_vintages_at_same_timestamp(tmp_path, monkeypatch) -> None:
    day = date(2026, 2, 3)
    run_a = _models()
    run_b = _models()
    for k in (4, 5):
        for models, suffix in ((run_a, "a"), (run_b, "b")):
            summary, states = models[k]
            summary["estimate_id"] = f"estimate-k{k}-{suffix}"
            summary["gold_estimate_manifest_path"] = (
                f"gold/_metadata/estimate_id=estimate-k{k}-{suffix}/manifest.parquet"
            )
    rows = {
        "k4": (
            json.dumps(publisher.make_records(*run_a[4], day)[0][1]),
            datetime(2026, 2, 4, tzinfo=UTC),
        ),
        "k5": (
            json.dumps(publisher.make_records(*run_b[5], day)[0][1]),
            datetime(2026, 2, 4, tzinfo=UTC),
        ),
    }
    _seed_pair_lineage(tmp_path / "lake", run_a, run_id="run-a")
    _seed_pair_lineage(tmp_path / "lake", run_b, run_id="run-b")
    monkeypatch.setattr(publisher.psycopg, "connect", lambda **_: _ReadConnection(rows))
    all_models = {
        f"estimate-k{k}-{suffix}": models[k]
        for models, suffix in ((run_a, "a"), (run_b, "b"))
        for k in (4, 5)
    }
    monkeypatch.setattr(
        publisher,
        "load_existing_estimate",
        lambda _root, estimate_id, _identity: all_models[estimate_id],
    )

    assert not publisher.has_verified_published_pair(
        _settings(tmp_path), "regime_engine", day, tmp_path / "lake"
    )


def test_last_only_compares_jsonb_numbers_without_float_rounding(tmp_path, monkeypatch) -> None:
    models = _models()
    day = date(2026, 2, 3)
    rows = {
        f"k{k}": (
            json.dumps(publisher.make_records(summary, states, day)[0][1]),
            datetime(2026, 2, 4, tzinfo=UTC),
        )
        for k, (summary, states) in models.items()
    }
    rows["k4"] = (
        rows["k4"][0].replace(
            '"precision_probe": 0.1',
            '"precision_probe": 0.100000000000000000000000000001',
        ),
        rows["k4"][1],
    )
    _seed_pair_lineage(tmp_path / "lake", models)
    monkeypatch.setattr(publisher.psycopg, "connect", lambda **_: _ReadConnection(rows))
    monkeypatch.setattr(
        publisher,
        "load_existing_estimate",
        lambda _root, estimate_id, _identity: models[int(estimate_id[-1])],
    )

    assert not publisher.has_verified_published_pair(
        _settings(tmp_path), "regime_engine", day, tmp_path / "lake"
    )


def test_canonical_json_preserves_decimal_precision() -> None:
    precise = json.loads('{"value":0.100000000000000001}', parse_float=Decimal)
    rounded = {"value": 0.1}
    assert publisher._canonical_json(precise) != publisher._canonical_json(rounded)

    beyond_context = json.loads('{"value":0.100000000000000000000000000001}', parse_float=Decimal)
    assert publisher._canonical_json(beyond_context) != publisher._canonical_json(rounded)
