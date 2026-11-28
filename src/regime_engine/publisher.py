from __future__ import annotations

import json
import re
from datetime import date
from typing import Any

import pandas as pd
import psycopg
from psycopg import sql

from .config import DatabaseSettings, read_password
from .medallion import _validate_inference_frame, content_sha256, inference_history

_IDENTIFIER = re.compile(r"^[a-z_][a-z0-9_]*$")


def _id(value: str) -> sql.Identifier:
    if not _IDENTIFIER.fullmatch(value):
        raise ValueError(f"Unsafe PostgreSQL identifier: {value!r}")
    return sql.Identifier(value)


def make_records(
    summary: dict[str, Any],
    states: pd.DataFrame,
    as_of_date: date,
) -> list[tuple[str, date, str, str, dict[str, Any]]]:
    inference = inference_history(states)
    _validate_inference_frame(states, summary, str(summary.get("estimate_id", "unknown")))
    if (
        summary.get("inference_sha256") != inference["sha256"]
        or summary.get("observations") != len(states)
        or (summary.get("inference") is not None and summary["inference"] != inference)
    ):
        raise RuntimeError(
            f"Publication inference differs from verified Gold: {summary['estimate_id']}"
        )
    header = {**summary, "inference": inference, "record_type": "summary"}
    return [
        (
            summary["estimate_id"],
            as_of_date,
            "summary",
            content_sha256(header),
            header,
        )
    ]


def _canonical_json(value: Any) -> str:
    def normalize(item: Any) -> Any:
        if isinstance(item, dict):
            return {key: normalize(nested) for key, nested in item.items()}
        if isinstance(item, list):
            return [normalize(nested) for nested in item]
        if isinstance(item, float) and item == 0.0:
            return 0.0
        return item

    return json.dumps(
        normalize(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _assert_stored_records_match(
    stored: list[tuple[Any, ...]],
    records: list[tuple[str, date, str, str, dict[str, Any]]],
    k: int,
) -> set[int]:
    if len(stored) > 1:
        raise RuntimeError(f"Published K={k} contains multiple rows for one estimate")
    if not stored:
        return {0} if records else set()
    row = stored[0]
    record = records[0]
    metadata_matches = row[0] == record[1] and row[1] == record[2] and row[2] == record[3]
    payload_matches = (
        row[4] is True if len(row) > 4 else _canonical_json(row[3]) == _canonical_json(record[4])
    )
    if not metadata_matches or not payload_matches:
        raise RuntimeError(f"Published K={k} summary differs from its Gold payload")
    return set()


def find_published_estimate_ids(
    settings: DatabaseSettings,
    schema: str,
    ks: tuple[int, ...],
    estimate_ids: list[str],
) -> set[str]:
    if not estimate_ids or not ks:
        return set()
    password = read_password(settings.password_file)
    conninfo = {
        "host": settings.host,
        "port": settings.port,
        "dbname": settings.database,
        "user": settings.user,
        "password": password,
        "sslmode": "disable",
        "connect_timeout": 10,
        "application_name": "regime-engine-resume-check",
    }
    query = sql.SQL(" UNION ").join(
        sql.SQL(
            "SELECT estimate_id FROM {}.{} WHERE record_type='summary' AND estimate_id = ANY(%s)"
        ).format(_id(schema), _id(f"k{k}"))
        for k in ks
    )
    with psycopg.connect(**conninfo, autocommit=True) as conn:
        return {row[0] for row in conn.execute(query, (estimate_ids,) * len(ks)).fetchall()}


def publish_models(
    settings: DatabaseSettings,
    schema: str,
    as_of_date: date,
    models: dict[int, tuple[dict[str, Any], pd.DataFrame]],
) -> None:
    if set(models) != {4, 5}:
        raise ValueError("A Tuesday cutoff must publish complete K4 and K5 estimates together")
    password = read_password(settings.password_file)
    conninfo = {
        "host": settings.host,
        "port": settings.port,
        "dbname": settings.database,
        "user": settings.user,
        "password": password,
        "sslmode": "disable",
        "connect_timeout": 10,
        "application_name": "regime-engine-publisher",
    }
    insert_template = sql.SQL(
        """INSERT INTO {}.{} (
             estimate_id, as_of_date, record_type, record_sha256, payload, published_at
           ) VALUES (%s,%s,%s,%s,%s::jsonb,COALESCE(%s::timestamptz, transaction_timestamp()))
           ON CONFLICT (estimate_id) DO NOTHING"""
    )
    with psycopg.connect(**conninfo, autocommit=False) as conn:
        try:
            with conn.cursor() as cursor:
                prepared: dict[
                    int, tuple[dict[str, Any], list[tuple[str, date, str, str, dict[str, Any]]]]
                ] = {}
                stored_by_k: dict[int, list[tuple[Any, ...]]] = {}
                for k in sorted(models):
                    summary, states = models[k]
                    table = _id(f"k{k}")
                    records = make_records(summary, states, as_of_date)
                    prepared[k] = (summary, records)
                    query = sql.SQL(
                        "SELECT existing.as_of_date, existing.record_type, "
                        "existing.record_sha256, existing.payload, "
                        "existing.payload = %s::jsonb, existing.published_at "
                        "FROM {}.{} AS existing WHERE existing.estimate_id=%s"
                    ).format(_id(schema), table)
                    expected_json = json.dumps(records[0][4], ensure_ascii=False, allow_nan=False)
                    cursor.execute(query, (expected_json, summary["estimate_id"]))
                    stored = cursor.fetchall()
                    _assert_stored_records_match(stored, records, k)
                    if stored and stored[0][5] is None:
                        raise RuntimeError(f"Published K={k} summary has a null publication time")
                    stored_by_k[k] = stored

                publication_times = {rows[0][5] for rows in stored_by_k.values() if rows}
                if len(publication_times) > 1:
                    raise RuntimeError("Existing K4/K5 summaries have different publication times")
                shared_published_at = next(iter(publication_times), None)

                for k in sorted(models):
                    summary, records = prepared[k]
                    if stored_by_k[k]:
                        continue
                    insert = insert_template.format(_id(schema), _id(f"k{k}"))
                    cursor.executemany(
                        insert,
                        [
                            (
                                *record[:-1],
                                json.dumps(record[-1], ensure_ascii=False, allow_nan=False),
                                shared_published_at,
                            )
                            for record in records
                        ],
                    )

                final_publication_times = set()
                for k in sorted(models):
                    summary, records = prepared[k]
                    query = sql.SQL(
                        "SELECT existing.as_of_date, existing.record_type, "
                        "existing.record_sha256, existing.payload, "
                        "existing.payload = %s::jsonb, existing.published_at "
                        "FROM {}.{} AS existing WHERE existing.estimate_id=%s"
                    ).format(_id(schema), _id(f"k{k}"))
                    expected_json = json.dumps(records[0][4], ensure_ascii=False, allow_nan=False)
                    cursor.execute(query, (expected_json, summary["estimate_id"]))
                    stored = cursor.fetchall()
                    if _assert_stored_records_match(stored, records, k):
                        raise RuntimeError(f"Published K={k} is still missing its Gold summary")
                    if not stored or stored[0][5] is None:
                        raise RuntimeError(f"Published K={k} summary has a null publication time")
                    final_publication_times.add(stored[0][5])
                if len(final_publication_times) != 1:
                    raise RuntimeError("Published K4/K5 summaries do not share a publication time")
            conn.commit()
        except Exception:
            conn.rollback()
            raise
