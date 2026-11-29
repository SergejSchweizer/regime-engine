from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
import psycopg
from psycopg import sql

from .config import DatabaseSettings, read_password
from .medallion import (
    StateIdentityContext,
    StateIdentityExpectations,
    StateIdentityValidationError,
    _validate_inference_frame,
    inference_history,
    load_existing_estimate,
    validate_state_identity,
)

_IDENTIFIER = re.compile(r"^[a-z_][a-z0-9_]*$")
_IDENTITY_PAIR_KEY = "state_identity_effective_digests"


def _id(value: str) -> sql.Identifier:
    if not _IDENTIFIER.fullmatch(value):
        raise ValueError(f"Unsafe PostgreSQL identifier: {value!r}")
    return sql.Identifier(value)


def make_records(
    summary: dict[str, Any],
    states: pd.DataFrame,
    as_of_date: date,
    *,
    expected_state_identity: StateIdentityExpectations | None = None,
    state_identity_context: StateIdentityContext | None = None,
) -> list[tuple[date, dict[str, Any]]]:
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
    validate_state_identity(
        summary,
        states,
        expected_state_identity=expected_state_identity,
        state_identity_context=state_identity_context,
    )
    # Estimate identity and the payload digest remain in Gold. PostgreSQL exposes
    # only the active date summary and its integrity-checked inference history.
    header = {
        **{
            key: value
            for key, value in summary.items()
            if key not in {"estimate_id", "estimate_ids", "record_sha256", "record_type"}
        },
        "inference": inference,
    }
    return [(as_of_date, header)]


def _canonical_json(value: Any) -> str:
    def encode(item: Any) -> str:
        if item is None:
            return "null"
        if item is True:
            return "true"
        if item is False:
            return "false"
        if isinstance(item, str):
            return json.dumps(item, ensure_ascii=False)
        if isinstance(item, (int, Decimal, float)):
            if isinstance(item, float):
                if not math.isfinite(item):
                    raise ValueError("JSON numbers must be finite")
                number = Decimal(repr(item))
            else:
                number = Decimal(item)
            if not number.is_finite():
                raise ValueError("JSON numbers must be finite")
            if number == 0:
                return "0"
            parts = number.as_tuple()
            digits = list(parts.digits)
            exponent = parts.exponent
            while digits[-1] == 0:
                digits.pop()
                exponent += 1
            coefficient = str(digits[0])
            if len(digits) > 1:
                coefficient += "." + "".join(str(digit) for digit in digits[1:])
            sign = "-" if parts.sign else ""
            return f"{sign}{coefficient}e{exponent + len(digits) - 1}"
        if isinstance(item, list):
            return "[" + ",".join(encode(nested) for nested in item) + "]"
        if isinstance(item, dict):
            return (
                "{"
                + ",".join(
                    json.dumps(key, ensure_ascii=False) + ":" + encode(item[key])
                    for key in sorted(item)
                )
                + "}"
            )
        raise TypeError(f"Unsupported JSON value: {type(item).__name__}")

    return encode(value)


def _decode_jsonb(value: Any) -> Any:
    if isinstance(value, str):
        return json.loads(value, parse_int=Decimal, parse_float=Decimal)
    return value


def _has_gold_pair_lineage(
    medallion_dir: Path,
    estimate_ids: dict[int, str],
    summaries: dict[int, dict[str, Any]],
    as_of_date: date,
) -> bool:
    expected_ids = {str(k): estimate_ids[k] for k in (4, 5)}
    catalog = medallion_dir / "gold" / "_metadata" / "regime_engine"
    found_consistent = False
    for path in catalog.glob("run_id=*/run.json"):
        try:
            metadata = json.loads(path.read_text(encoding="utf-8"))
        except OSError, ValueError:
            continue
        run_id = path.parent.name.removeprefix("run_id=")
        ids = metadata.get("estimate_ids")
        lineage = metadata.get("lineage")
        if not isinstance(lineage, dict):
            continue
        if (
            metadata.get("run_id") != run_id
            or ids != expected_ids
            or lineage.get("estimate_ids", ids) != expected_ids
            or metadata.get("as_of_date") != as_of_date.isoformat()
            or set(metadata.get("completed_ks", [4, 5])) != {4, 5}
        ):
            continue
        if any(
            _IDENTITY_PAIR_KEY in item for item in (metadata, lineage, summaries[4], summaries[5])
        ):
            digests = []
            for k in (4, 5):
                identity = summaries[k].get("state_identity")
                policy = identity.get("policy") if isinstance(identity, dict) else None
                digests.append(policy.get("effective_digest") if isinstance(policy, dict) else None)
            if (
                lineage.get(_IDENTITY_PAIR_KEY) != digests
                or any(summaries[k].get(_IDENTITY_PAIR_KEY) != digests for k in (4, 5))
                or (_IDENTITY_PAIR_KEY in metadata and metadata[_IDENTITY_PAIR_KEY] != digests)
            ):
                continue
        generation_key = "computation_generation"
        if any(generation_key in item for item in (lineage, summaries[4], summaries[5])):
            if generation_key not in lineage or any(
                generation_key not in summaries[k]
                or summaries[k][generation_key] != lineage[generation_key]
                for k in (4, 5)
            ):
                raise RuntimeError(f"Gold run {run_id} has inconsistent computation_generation")
        source_sha = metadata.get("source_sha256") or lineage.get("source_sha256")
        if not source_sha:
            continue
        source_sha_by_k = lineage.get("source_sha256_by_k", {})
        consistent = True
        tuple_hashes = lineage.get("feature_tuple_sha256_by_k", {})
        for k in (4, 5):
            summary = summaries[k]
            if summary.get("as_of_date") != as_of_date.isoformat():
                consistent = False
                break
            if summary.get("source_sha256") not in (None, source_sha, source_sha_by_k.get(str(k))):
                consistent = False
                break
            if tuple_hashes.get(str(k)) not in (None, summary.get("feature_tuple_sha256")):
                consistent = False
                break
            for key in ("feature_policy_sha256", "code_sha256", "model_config_sha256"):
                declared = lineage.get(key, metadata.get(key))
                if declared is not None and summary.get(key) != declared:
                    consistent = False
                    break
            if not consistent:
                break
            declared_pair = summary.get("estimate_ids")
            if declared_pair is not None and declared_pair != expected_ids:
                consistent = False
                break
        if consistent:
            found_consistent = True
    return found_consistent


def has_verified_published_pair(
    settings: DatabaseSettings,
    schema: str,
    as_of_date: date,
    medallion_dir: Path,
    *,
    expected_state_identity_by_k: Mapping[int, StateIdentityExpectations] | None = None,
    state_identity_context_by_k: Mapping[int, StateIdentityContext] | None = None,
) -> bool:
    """Return true when both active date rows match verified Gold and any pinned digests."""
    expectations = expected_state_identity_by_k or {}
    contexts = state_identity_context_by_k or {}
    if (expectations.keys() | contexts.keys()) - {4, 5}:
        raise ValueError("state_identity expectations must be keyed by K4 or K5")
    password = read_password(settings.password_file)
    conninfo = {
        "host": settings.host,
        "port": settings.port,
        "dbname": settings.database,
        "user": settings.user,
        "password": password,
        "sslmode": "disable",
        "connect_timeout": 10,
        "application_name": "regime-engine-last-only-check",
    }
    rows: dict[int, tuple[dict[str, Any], datetime]] = {}
    with psycopg.connect(**conninfo, autocommit=True) as conn:
        for k in (4, 5):
            found = conn.execute(
                sql.SQL(
                    "SELECT payload::text, published_at FROM {}.{} "
                    "WHERE as_of_date=(%s::date::timestamp AT TIME ZONE 'UTC')"
                ).format(_id(schema), _id(f"k{k}")),
                (as_of_date,),
            ).fetchall()
            if not found:
                return False
            if len(found) != 1 or found[0][1] is None:
                raise RuntimeError(f"Published K={k} has an invalid date summary")
            payload = _decode_jsonb(found[0][0])
            if (
                not isinstance(payload, dict)
                or {"estimate_id", "estimate_ids", "record_sha256", "record_type"} & payload.keys()
            ):
                raise RuntimeError(f"Published K={k} payload contains forbidden identity fields")
            rows[k] = (payload, found[0][1])

    verified: dict[int, str] = {}
    gold_summaries: dict[int, dict[str, Any]] = {}
    for k in (4, 5):
        payload = rows[k][0]
        if payload.get("k") != k or payload.get("as_of_date") != as_of_date.isoformat():
            return False
        manifest_path = payload.get("gold_estimate_manifest_path")
        match = re.search(r"estimate_id=([^/]+)", str(manifest_path))
        if not match:
            return False
        estimate_id = match.group(1)
        load_options = {"state_identity_context": contexts[k]} if k in contexts else {}
        try:
            cached = load_existing_estimate(
                medallion_dir, estimate_id, {"estimate_id": estimate_id}, **load_options
            )
        except StateIdentityValidationError:
            return False
        if cached is None:
            return False
        summary, states = cached
        if date.fromisoformat(summary["as_of_date"]) != as_of_date:
            return False
        try:
            [(_, expected)] = make_records(
                summary,
                states,
                as_of_date,
                expected_state_identity=expectations.get(k),
                state_identity_context=contexts.get(k),
            )
        except ValueError:
            return False
        if _canonical_json(expected) != _canonical_json(payload):
            return False
        verified[k] = estimate_id
        gold_summaries[k] = summary
    return (
        rows[4][1] == rows[5][1]
        and verified[4] != verified[5]
        and _has_gold_pair_lineage(medallion_dir, verified, gold_summaries, as_of_date)
    )


def publish_models(
    settings: DatabaseSettings,
    schema: str,
    as_of_date: date,
    models: dict[int, tuple[dict[str, Any], pd.DataFrame]],
    *,
    expected_state_identity_by_k: Mapping[int, StateIdentityExpectations] | None = None,
    state_identity_context_by_k: Mapping[int, StateIdentityContext] | None = None,
) -> None:
    """Validate and publish one complete date pair in a single transaction."""
    if set(models) != {4, 5}:
        raise ValueError("A Tuesday cutoff must publish complete K4 and K5 estimates together")
    expectations = expected_state_identity_by_k or {}
    contexts = state_identity_context_by_k or {}
    if (expectations.keys() | contexts.keys()) - models.keys():
        raise ValueError("state_identity expectations must be keyed by K4 or K5")
    prepared: dict[int, str] = {}
    for k in sorted(models):
        summary, states = models[k]
        if summary.get("k") != k or summary.get("as_of_date") != as_of_date.isoformat():
            raise ValueError(f"K={k} summary identity does not match publication date")
        [(_, payload)] = make_records(
            summary,
            states,
            as_of_date,
            expected_state_identity=expectations.get(k),
            state_identity_context=contexts.get(k),
        )
        prepared[k] = json.dumps(payload, ensure_ascii=False, allow_nan=False)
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
    # The database generates id on insert. Republishing a date keeps its existing id.
    insert_template = sql.SQL(
        """INSERT INTO {}.{} (as_of_date, payload, published_at)
           VALUES ((%s::date::timestamp AT TIME ZONE 'UTC'),%s::jsonb,transaction_timestamp())
           ON CONFLICT (as_of_date) DO UPDATE SET
             payload=EXCLUDED.payload, published_at=EXCLUDED.published_at"""
    )
    verify_template = sql.SQL(
        "SELECT as_of_date, payload = %s::jsonb, published_at FROM {}.{} "
        "WHERE as_of_date=(%s::date::timestamp AT TIME ZONE 'UTC')"
    )
    with psycopg.connect(**conninfo, autocommit=False) as conn:
        try:
            with conn.cursor() as cursor:
                # Both upserts share this transaction; either both active rows
                # advance to the new Gold generation or neither one does.
                for k, payload in prepared.items():
                    insert = insert_template.format(_id(schema), _id(f"k{k}"))
                    cursor.executemany(insert, [(as_of_date, payload)])
                observed_publication_times = []
                expected_midnight = datetime.combine(as_of_date, datetime.min.time(), UTC)
                for k in (4, 5):
                    verify = verify_template.format(_id(schema), _id(f"k{k}"))
                    cursor.execute(verify, (prepared[k], as_of_date))
                    found = cursor.fetchall()
                    if (
                        len(found) != 1
                        or found[0][0] != expected_midnight
                        or found[0][1] is not True
                        or found[0][2] is None
                    ):
                        raise RuntimeError(
                            f"PostgreSQL K={k} publication readback differs from the "
                            "verified summary"
                        )
                    observed_publication_times.append(found[0][2])
                if observed_publication_times[0] != observed_publication_times[1]:
                    raise RuntimeError("PostgreSQL K4/K5 publication timestamps differ")
            conn.commit()
        except Exception:
            conn.rollback()
            raise
