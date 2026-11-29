from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import logging
import os
import re
import secrets
import subprocess
import tempfile
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo

from .config import DatabaseSettings, Settings, read_password
from .dates import exclusive_cutoff
from .locking import compute_lock
from .medallion import (
    INFERENCE_SCHEMA_VERSION,
    StateIdentityContext,
    StateIdentityValidationError,
    _archive_gold_file,
    _external_archive_root,
    _gold_artifact_path,
    content_sha256,
    convert_gold_estimate_to_summary,
    gold_artifact_types,
    inference_history,
    load_existing_estimate,
    load_verified_model_estimate,
    migrate_gold_summaries,
    reconcile_gold_run_manifest,
    sha256_file,
    write_publication_receipt,
)
from .publisher import (
    RETROSPECTIVE_IDENTITY_KEY,
    _decode_jsonb,
    _selected_publication_receipts,
    _validate_matching_run_candidates,
    _validate_run_hashes,
    _verify_published_payload,
    make_records,
)
from .publisher import VerifiedIdentityPolicy as _GoldIdentityPolicy

_IDENTIFIER = re.compile(r"^[a-z_][a-z0-9_]*$")
PairIds = tuple[str, str]
_EXPECTED_UTC_MIDNIGHT_CHECK = (
    "CHECK ((as_of_date = (date_trunc('day'::text, "
    "(as_of_date AT TIME ZONE 'UTC'::text)) AT TIME ZONE 'UTC'::text)))"
)
_EXPECTED_SUMMARY_INTEGRITY_CHECK = (
    "CHECK (((NOT (payload ?| ARRAY['estimate_id'::text, 'estimate_ids'::text, "
    "'record_sha256'::text, "
    "'record_type'::text])) AND COALESCE(((payload ->> 'observations'::text) ~ "
    "'^[1-9][0-9]*$'::text), false) AND CASE WHEN ((jsonb_typeof((payload #> "
    "'{inference,observations}'::text[])) = 'array'::text) AND (COALESCE((payload ->> "
    "'observations'::text), ''::text) ~ '^[1-9][0-9]*$'::text)) THEN "
    "(jsonb_array_length((payload #> '{inference,observations}'::text[])) = "
    "((payload ->> 'observations'::text))::integer) ELSE false END AND COALESCE(((payload #>> "
    "'{inference,sha256}'::text[]) ~ '^[0-9a-f]{64}$'::text), false) AND (NOT "
    "((payload ->> 'inference_sha256'::text) IS DISTINCT FROM "
    "(payload #>> '{inference,sha256}'::text[])))))"
)


def _normalize_pg_definition(definition: str) -> str:
    return " ".join(definition.split())


def _sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


@dataclass(frozen=True)
class GoldEstimate:
    summary: dict[str, Any]
    inference: pd.DataFrame
    legacy_manifest_hashes: frozenset[str] = frozenset()
    legacy_pairs: frozenset[PairIds] = frozenset()
    state_identity_context: StateIdentityContext | None = None
    identity_error: RuntimeError | None = None


@dataclass(frozen=True)
class PublishedRow:
    estimate_id: str
    row_index: int | None
    as_of_date: date
    record_type: str
    observation_ts: datetime | None
    record_sha256: str | None
    payload: str
    published_at: datetime


@dataclass(frozen=True)
class PreflightSession:
    database: str
    backend_pid: int
    lock_key: int


@dataclass(frozen=True)
class DatabaseSnapshot:
    rows: dict[int, list[PublishedRow]]
    table_digests: dict[int, str]
    session: PreflightSession | None = None
    compact_schema: bool = False
    archive_schema_exists: bool = False
    date_keyed_schema: bool = False


StagedRows = dict[int, dict[str, tuple[dict[str, Any], str, datetime]]]


@dataclass(frozen=True)
class MigrationSummary:
    estimates: int
    rows: int
    state_rows: int
    k4_estimates: int
    k5_estimates: int
    already_summary_only: bool


def _identifier(value: str) -> sql.Identifier:
    if not _IDENTIFIER.fullmatch(value):
        raise ValueError(f"Unsafe PostgreSQL identifier: {value!r}")
    return sql.Identifier(value)


def _pair_ids(value: Any) -> PairIds | None:
    if isinstance(value, dict) and set(value) == {"4", "5"}:
        k4, k5 = value["4"], value["5"]
        if all(isinstance(item, str) and item for item in (k4, k5)) and k4 != k5:
            return k4, k5
    return None


def _load_legacy_pairs(
    root: Path, catalog: Path, estimates: dict[int, dict[str, GoldEstimate]]
) -> None:
    shared_keys = (
        "feature_policy_sha256",
        "model_config_sha256",
    )
    for path in sorted(catalog.glob("run_id=*/run.json")):
        metadata = json.loads(path.read_text(encoding="utf-8"))
        pair = _pair_ids(metadata.get("estimate_ids"))
        if pair is None or pair[0] not in estimates[4] or pair[1] not in estimates[5]:
            continue
        models = [estimates[k][item] for k, item in zip((4, 5), pair, strict=True)]
        if any(model.identity_error is not None for model in models):
            continue
        if all("estimate_ids" in model.summary for model in models):
            continue
        lineage = metadata.get("lineage", {})
        source = metadata.get("source_sha256")
        cutoff = metadata.get("as_of_date")
        if (
            metadata.get("run_id") != path.parent.name.removeprefix("run_id=")
            or not source
            or not cutoff
            or set(metadata.get("completed_ks", [4, 5])) != {4, 5}
            or lineage.get("source_sha256", source) != source
            or lineage.get("estimate_ids", metadata["estimate_ids"]) != metadata["estimate_ids"]
            or any(models[0].summary.get(key) != models[1].summary.get(key) for key in shared_keys)
        ):
            continue
        try:
            _validate_run_hashes(metadata, [model.summary for model in models])
        except RuntimeError:
            continue
        for k, estimate_id, model in zip((4, 5), pair, models, strict=True):
            if _pair_ids(model.summary.get("estimate_ids", metadata["estimate_ids"])) != pair:
                break
            identity = {
                "estimate_id": estimate_id,
                "k": k,
                "as_of_date": cutoff,
                "source_sha256": source,
                "feature_tuple_sha256": lineage.get("feature_tuple_sha256_by_k", {}).get(str(k)),
                **{key: lineage.get(key, metadata.get(key)) for key in shared_keys},
            }
            try:
                verified = load_existing_estimate(
                    root,
                    estimate_id,
                    {key: value for key, value in identity.items() if value is not None},
                    legacy_summary_source_sha256=lineage.get("source_sha256_by_k", {}).get(str(k)),
                    state_identity_context=model.state_identity_context,
                )
            except RuntimeError:
                break
            if verified is None:
                break
        else:
            for k, estimate_id, model in zip((4, 5), pair, models, strict=True):
                estimates[k][estimate_id] = replace(model, legacy_pairs=model.legacy_pairs | {pair})


def _load_gold(
    root: Path,
    *,
    identity_policy: _GoldIdentityPolicy | None = None,
    allow_unverified_identity: bool = False,
) -> dict[int, dict[str, GoldEstimate]]:
    catalog = root / "gold" / "_metadata" / "regime_engine"
    estimates: dict[int, dict[str, GoldEstimate]] = {4: {}, 5: {}}
    archives = (
        _external_archive_root(root),
        root.resolve().parent / ".regime-engine-archive" / "summary-only-v1",
    )
    for path in sorted(catalog.glob("estimate_id=*/manifest.parquet")):
        estimate_id = path.parent.name.removeprefix("estimate_id=")
        expected = {"estimate_id": estimate_id}
        context = None
        identity_error = None
        try:
            # Legacy estimates can coexist with labeled estimates at the same cutoff.
            loaded = load_existing_estimate(root, estimate_id, expected)
        except StateIdentityValidationError as exc:
            if identity_policy is None:
                raise RuntimeError(
                    f"Gold estimate {estimate_id} requires identity verification. "
                    "Supply the reviewed registry with REGIME_IDENTITY_POLICY_PATH."
                ) from exc
            projected = load_verified_model_estimate(root, estimate_id, expected)
            if projected is None:
                raise RuntimeError(f"Gold estimate is missing: {estimate_id}") from exc
            model, _ = projected
            expected["gold_estimate_manifest_sha256"] = model["gold_estimate_manifest_sha256"]
            cutoff = exclusive_cutoff(date.fromisoformat(model["as_of_date"]))
            epochs = [
                epoch
                for epoch in identity_policy.registry.epochs_by_k.get(model["k"], ())
                if epoch.effective_cutoff_utc <= cutoff
            ]
            failure = RuntimeError(f"No effective identity policy for Gold estimate {estimate_id}")
            for epoch in reversed(epochs):
                context = (
                    epoch,
                    identity_policy.references[epoch.reference_estimate_id, epoch.manifest_sha256],
                )
                try:
                    loaded = load_existing_estimate(
                        root,
                        estimate_id,
                        expected,
                        expected_state_identity={
                            "effective_digest": epoch.effective_digest,
                            "reference_manifest_sha256": epoch.manifest_sha256,
                        },
                        state_identity_context=context,
                    )
                    break
                except StateIdentityValidationError as error:
                    failure = error
            else:
                if not allow_unverified_identity:
                    raise failure from exc
                loaded = projected
                context = None
                identity_error = failure
        if loaded is None:
            raise RuntimeError(f"Gold estimate is missing: {estimate_id}")
        summary, inference = loaded
        k = int(summary["k"])
        if k not in estimates or estimate_id in estimates[k]:
            raise RuntimeError(f"Gold estimate has an invalid K or duplicate ID: {estimate_id}")
        relative_catalog = path.parent.relative_to(root)
        legacy_manifest_hashes = set()
        for archive in archives:
            for candidate in (archive / "files" / relative_catalog).glob("*.parquet"):
                if not re.fullmatch(r"[0-9a-f]{64}", candidate.stem):
                    continue
                if sha256_file(candidate) != candidate.stem:
                    raise RuntimeError(f"Archived Gold manifest checksum mismatch: {candidate}")
                manifest = pd.read_parquet(candidate)
                if set(manifest["estimate_id"]) == {estimate_id} and "state_timeline" in set(
                    manifest["record_type"]
                ):
                    legacy_manifest_hashes.add(candidate.stem)
        estimates[k][estimate_id] = GoldEstimate(
            summary,
            inference,
            frozenset(legacy_manifest_hashes),
            state_identity_context=context,
            identity_error=identity_error,
        )
    if not any(estimates.values()):
        raise RuntimeError("No verified Gold estimates were found")
    if any(
        "estimate_ids" not in model.summary
        for models in estimates.values()
        for model in models.values()
    ):
        _load_legacy_pairs(root, catalog, estimates)
    return estimates


def _verify_conversion_preserves_reference_pins(
    root: Path, policy: _GoldIdentityPolicy, gold: dict[int, dict[str, GoldEstimate]]
) -> None:
    # A converted manifest cannot stand in for the reviewed manifest pinned by a policy.
    for (estimate_id, digest), reference in policy.references.items():
        summary = gold[reference["k"]][estimate_id].summary
        manifest_path = root / summary["gold_estimate_manifest_path"]
        if sha256_file(manifest_path) != digest:
            raise RuntimeError(f"Gold identity reference manifest changed: {estimate_id}")
        manifest = pd.read_parquet(manifest_path)
        roles = gold_artifact_types(manifest)
        inference = manifest.loc[roles == "inference_summary"].iloc[0]
        parameters = manifest.loc[roles == "model_parameters_json"].iloc[0]
        path = _gold_artifact_path(root, estimate_id, str(parameters["path"]))
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != parameters["sha256"]:
            raise RuntimeError(f"Gold identity reference parameters changed: {estimate_id}")
        stored = json.loads(raw)
        if (
            set(manifest["record_type"]) != {"summary"}
            or inference["schema_version"] != INFERENCE_SCHEMA_VERSION
            or stored.get("inference")
            != inference_history(gold[reference["k"]][estimate_id].inference)
        ):
            raise RuntimeError(
                f"Gold summary conversion would change pinned reference: {estimate_id}"
            )


def _plan_partial_gold_migration(
    root: Path, gold: dict[int, dict[str, GoldEstimate]]
) -> tuple[dict[str, GoldEstimate], dict[str, dict[int, str]]]:
    """Plan conversion while preserving estimates with unavailable identity policies."""
    models = {estimate_id: model for items in gold.values() for estimate_id, model in items.items()}
    unknown = {estimate_id for estimate_id, model in models.items() if model.identity_error}
    changing = set()
    for estimate_id, model in models.items():
        if estimate_id in unknown:
            continue
        path = root / model.summary["gold_estimate_manifest_path"]
        manifest = pd.read_parquet(path)
        roles = gold_artifact_types(manifest)
        inference = manifest.loc[roles == "inference_summary"].iloc[0]
        parameters = manifest.loc[roles == "model_parameters_json"].iloc[0]
        raw = _gold_artifact_path(root, estimate_id, str(parameters["path"])).read_bytes()
        if hashlib.sha256(raw).hexdigest() != parameters["sha256"]:
            raise RuntimeError(f"Gold estimate parameters changed: {estimate_id}")
        stored = json.loads(raw)
        if (
            set(manifest["record_type"]) != {"summary"}
            or inference["schema_version"] != INFERENCE_SCHEMA_VERSION
            or stored.get("inference") != inference_history(model.inference)
        ):
            changing.add(estimate_id)

    runs: dict[str, dict[int, str]] = {}
    catalog = root / "gold" / "_metadata" / "regime_engine"
    for directory in sorted(path for path in catalog.glob("run_id=*") if path.is_dir()):
        run_id = directory.name.removeprefix("run_id=")
        manifest_path = directory / "manifest.parquet"
        metadata_path = directory / "run.json"
        metadata = json.loads(metadata_path.read_bytes()) if metadata_path.is_file() else {}
        completed = metadata.get("completed_ks")
        manifest = pd.read_parquet(manifest_path) if manifest_path.is_file() else pd.DataFrame()
        catalog_ids: dict[int, set[str]] = {}
        if not manifest.empty:
            for k, estimate_id in manifest[["k", "estimate_id"]].itertuples(index=False, name=None):
                catalog_ids.setdefault(int(k), set()).add(str(estimate_id))
        declared = metadata.get("estimate_ids", {})
        referenced = set(declared.values())
        for estimate_ids in catalog_ids.values():
            referenced.update(estimate_ids)
        if referenced & unknown and referenced & changing:
            raise RuntimeError(
                f"Gold run {run_id} requires an unavailable historical identity policy "
                "before its estimates can be converted"
            )
        if completed == []:
            continue
        if completed is None:
            completed = sorted(catalog_ids) or [
                int(k) for k, estimate_id in declared.items() if estimate_id in models
            ]
        run_models = {}
        for k in completed:
            estimate_id = declared.get(str(k))
            if estimate_id is None and len(catalog_ids.get(k, ())) == 1:
                estimate_id = next(iter(catalog_ids[k]))
            if estimate_id not in models or int(models[estimate_id].summary["k"]) != k:
                raise RuntimeError(
                    f"Gold run {run_id} is missing completed K={k} estimate {estimate_id}"
                )
            run_models[k] = estimate_id
        if referenced & unknown:
            continue
        if run_models:
            runs[run_id] = run_models
    return models, runs


def _migrate_verified_gold(
    root: Path, models: dict[str, GoldEstimate], runs: dict[str, dict[int, str]]
) -> dict[str, int]:
    converted = {}
    for estimate_id, model in models.items():
        if model.identity_error is not None:
            continue
        loaded = load_existing_estimate(
            root,
            estimate_id,
            {
                "estimate_id": estimate_id,
                "gold_estimate_manifest_sha256": model.summary["gold_estimate_manifest_sha256"],
            },
            state_identity_context=model.state_identity_context,
        )
        if loaded is None:
            raise RuntimeError(f"Gold estimate is missing: {estimate_id}")
        summary, inference = loaded
        converted[estimate_id] = convert_gold_estimate_to_summary(
            root,
            estimate_id,
            summary,
            inference,
            state_identity_context=model.state_identity_context,
        )
    for run_id, identities in runs.items():
        reconcile_gold_run_manifest(
            root,
            run_id,
            {
                k: (converted[estimate_id], models[estimate_id].inference)
                for k, estimate_id in identities.items()
            },
            cleanup_legacy=False,
            state_identity_context_by_k={
                k: models[estimate_id].state_identity_context
                for k, estimate_id in identities.items()
                if models[estimate_id].state_identity_context is not None
            },
        )
    return {"estimates": len(converted), "preserved_unverified": len(models) - len(converted)}


def _connect_database(settings: DatabaseSettings) -> psycopg.Connection:
    password = read_password(settings.password_file)
    conninfo = {
        "host": settings.host,
        "hostaddr": "",
        "port": settings.port,
        "dbname": settings.database,
        "user": settings.user,
        "password": password,
        "sslmode": "disable",
        "connect_timeout": 10,
        "application_name": "regime-engine-summary-migration-preflight",
        # Startup options scope this override to the migration connection only.
        # Do not change role or server defaults for this long-running read.
        "options": "-c statement_timeout=0",
    }
    return psycopg.connect(**conninfo, autocommit=False)


def _serialized_published_row(k: int, row: PublishedRow) -> dict[str, Any]:
    return {
        "k": k,
        "estimate_id": row.estimate_id,
        "row_index": row.row_index,
        "as_of_date": row.as_of_date.isoformat(),
        "record_type": row.record_type,
        "observation_ts": row.observation_ts.isoformat() if row.observation_ts else None,
        "record_sha256": row.record_sha256,
        "payload": row.payload,
        "published_at": row.published_at.isoformat(),
    }


def _write_preflight_archive(
    root: Path, database: str, schema: str, snapshot: DatabaseSnapshot
) -> Path:
    """Persist the exact repeatable-read rows before a legacy state-row cutover."""
    archive_dir = Path.home() / ".local/share/regime-engine/postgres-archive"
    archive_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    archive_dir.chmod(0o700)
    medallion_root = root.resolve()
    archive_root = archive_dir.resolve()
    if archive_root == medallion_root or medallion_root in archive_root.parents:
        raise RuntimeError("PostgreSQL row archive must be outside the Medallion directory")

    rows = [_serialized_published_row(k, row) for k in (4, 5) for row in snapshot.rows[k]]
    name = f"legacy-rows-{snapshot.table_digests[4][:12]}-{snapshot.table_digests[5][:12]}.jsonl.gz"
    archive = archive_dir / name
    fd, temporary_name = tempfile.mkstemp(prefix=".legacy-rows-", suffix=".gz", dir=archive_dir)
    os.fchmod(fd, 0o600)
    try:
        with os.fdopen(fd, "wb") as raw:
            with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as stream:
                for row in rows:
                    stream.write(
                        json.dumps(
                            row,
                            sort_keys=True,
                            separators=(",", ":"),
                            ensure_ascii=False,
                            allow_nan=False,
                        ).encode("utf-8")
                        + b"\n"
                    )
            raw.flush()
            os.fsync(raw.fileno())
        digest = sha256_file(Path(temporary_name))
        if archive.exists():
            if sha256_file(archive) != digest:
                raise FileExistsError(
                    f"Legacy database archive differs from its preflight: {archive}"
                )
            Path(temporary_name).unlink()
        else:
            os.replace(temporary_name, archive)

        manifest = {
            "schema_version": "regime-postgres-row-archive.v1",
            "database": database,
            "schema": schema,
            "tables": {
                f"k{k}": {
                    "rows": len(snapshot.rows[k]),
                    "sha256": snapshot.table_digests[k],
                }
                for k in (4, 5)
            },
            "archive_file": archive.name,
            "archive_sha256": digest,
        }
        manifest_path = archive.with_suffix(archive.suffix + ".json")
        manifest_bytes = json.dumps(
            manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        if manifest_path.exists():
            if manifest_path.read_bytes() != manifest_bytes:
                raise FileExistsError(f"Legacy database archive manifest differs: {manifest_path}")
        else:
            fd, temporary_manifest = tempfile.mkstemp(
                prefix=".legacy-rows-", suffix=".json", dir=archive_dir
            )
            try:
                os.fchmod(fd, 0o600)
                with os.fdopen(fd, "wb") as output:
                    output.write(manifest_bytes)
                    output.flush()
                    os.fsync(output.fileno())
                os.replace(temporary_manifest, manifest_path)
            except Exception:
                Path(temporary_manifest).unlink(missing_ok=True)
                raise

        directory_fd = os.open(archive_dir, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)

        with gzip.open(archive, "rt", encoding="utf-8") as source:
            archived_rows = [json.loads(line) for line in source]
        if archived_rows != rows:
            raise RuntimeError("Legacy PostgreSQL row archive failed its read-back verification")
        return archive
    except Exception:
        Path(temporary_name).unlink(missing_ok=True)
        raise


_ROW_DIGEST_SQL = "encode(sha256(convert_to(to_jsonb(p)::text,'UTF8')),'hex')"
_ROW_ORDER_SQL = 'estimate_id COLLATE "C",row_index'


@contextmanager
def _stream_database_rows(
    connection: psycopg.Connection, query: sql.Composable, name: str
) -> Iterator[Any]:
    """Stream large JSONB summaries from the repeatable-read snapshot in batches."""
    cursor = connection.cursor(name=name)
    cursor.itersize = 64
    try:
        cursor.execute(query)
        yield cursor
    finally:
        cursor.close()


def _verify_active_keys(
    connection: psycopg.Connection, schema: str, k: int, *, layout: int
) -> None:
    table = f"k{k}"
    table_name = f"{schema}.{table}"
    columns = connection.execute(
        "SELECT a.attname::text, format_type(a.atttypid, a.atttypmod), a.attnotnull, "
        "a.attidentity::text, a.attgenerated::text, pg_get_expr(d.adbin, d.adrelid) "
        "FROM pg_attribute a LEFT JOIN pg_attrdef d "
        "ON d.adrelid=a.attrelid AND d.adnum=a.attnum "
        "WHERE a.attrelid=%s::regclass AND a.attnum>0 AND NOT a.attisdropped ORDER BY a.attnum",
        (table_name,),
    ).fetchall()
    expected_columns = [
        ("as_of_date", "timestamp with time zone", True, "", "", None),
        ("payload", "jsonb", True, "", "", None),
        ("published_at", "timestamp with time zone", True, "", "", "now()"),
    ]
    identity = layout in (8, 9)
    id_column = ("id", "bigint", True, "a", "", None)
    if layout == 8:
        expected_columns.append(id_column)
    elif layout == 9:
        expected_columns.insert(0, id_column)
    if columns != expected_columns:
        raise RuntimeError(f"PostgreSQL K={k} has unexpected active summary column definitions")

    primary_key = "id" if identity else "as_of_date"
    expected_keys = {f"{table}_pkey": ("p", f"PRIMARY KEY ({primary_key})")}
    expected_indexes = {f"{table}_pkey": primary_key}
    if identity:
        expected_keys[f"{table}_as_of_date_key"] = ("u", "UNIQUE (as_of_date)")
        expected_indexes[f"{table}_as_of_date_key"] = "as_of_date"
    constraints = connection.execute(
        "SELECT conname::text, contype::text, pg_get_constraintdef(oid,false), convalidated "
        "FROM pg_constraint WHERE conrelid=%s::regclass AND contype NOT IN ('c', 'n')",
        (table_name,),
    ).fetchall()
    if {name: (kind, definition) for name, kind, definition, _ in constraints} != expected_keys or (
        any(not validated for _, _, _, validated in constraints)
    ):
        raise RuntimeError(f"PostgreSQL K={k} has unexpected active summary key constraints")

    indexes = connection.execute(
        "SELECT c.relname::text, pg_get_indexdef(i.indexrelid), i.indisvalid, i.indisready "
        "FROM pg_index i JOIN pg_class c ON c.oid=i.indexrelid WHERE i.indrelid=%s::regclass",
        (table_name,),
    ).fetchall()
    if sorted(indexes) != sorted(
        (
            name,
            f"CREATE UNIQUE INDEX {name} ON {table_name} USING btree ({column})",
            True,
            True,
        )
        for name, column in expected_indexes.items()
    ):
        raise RuntimeError(f"PostgreSQL K={k} has unexpected active summary indexes")

    if identity:
        sequence = connection.execute(
            "SELECT sequence_namespace.nspname::text, sequence_class.relname::text, "
            "seqtypid::regtype::text, seqstart, seqincrement, seqmin, seqmax, "
            "seqcache, seqcycle, "
            "has_sequence_privilege('regime_writer', seqrelid, 'SELECT'), "
            "has_sequence_privilege('regime_writer', seqrelid, "
            "'USAGE, UPDATE, SELECT WITH GRANT OPTION') FROM pg_sequence "
            "JOIN pg_class AS sequence_class ON sequence_class.oid=seqrelid "
            "JOIN pg_namespace AS sequence_namespace "
            "ON sequence_namespace.oid=sequence_class.relnamespace "
            "WHERE seqrelid=pg_get_serial_sequence(%s, 'id')::regclass",
            (table_name,),
        ).fetchone()
        if sequence is None or sequence[2:-2] != ("bigint", 1, 1, 1, 2**63 - 1, 1, False):
            raise RuntimeError(f"PostgreSQL K={k} has an unexpected identity sequence")
        if sequence[-2:] != (True, False):
            raise RuntimeError(
                f"PostgreSQL regime_writer must have only SELECT on K={k} identity sequence"
            )
        try:
            last_value, is_called = connection.execute(
                sql.SQL("SELECT last_value, is_called FROM {}.{}").format(
                    sql.Identifier(sequence[0]), sql.Identifier(sequence[1])
                )
            ).fetchone()
        except psycopg.errors.InsufficientPrivilege as exc:
            raise RuntimeError(
                "Identity sequence position is not visible to this role. "
                "Run migration verification as a PostgreSQL administrator or grant "
                "SELECT on both identity sequences."
            ) from exc
        maximum_id = connection.execute(
            sql.SQL("SELECT max(id) FROM {}.{}").format(_identifier(schema), _identifier(table))
        ).fetchone()[0]
        next_value = last_value + (1 if is_called else 0)
        if next_value < 1 or next_value > 2**63 - 1:
            raise RuntimeError(
                f"PostgreSQL K={k} identity sequence is exhausted or out of range: "
                f"next value {next_value} is outside 1..{2**63 - 1}"
            )
        if maximum_id is not None and next_value <= maximum_id:
            raise RuntimeError(
                f"PostgreSQL K={k} identity sequence would next issue {next_value}, "
                f"which is not above max(id) {maximum_id}"
            )


def _verify_no_row_level_security(connection: psycopg.Connection, schema: str) -> None:
    tables = (f"{schema}.k4", f"{schema}.k5")
    rls_tables = connection.execute(
        "SELECT c.relname::text FROM pg_class c "
        "WHERE c.oid IN (%s::regclass, %s::regclass) AND ("
        "c.relrowsecurity OR c.relforcerowsecurity "
        "OR EXISTS (SELECT 1 FROM pg_policy p WHERE p.polrelid = c.oid)) "
        "ORDER BY c.relname",
        tables,
    ).fetchall()
    if rls_tables:
        raise RuntimeError(
            "PostgreSQL K4/K5 have row-level security enabled or policies stored: "
            + ", ".join(row[0] for row in rls_tables)
        )


def _verify_no_inbound_foreign_keys(connection: psycopg.Connection, schema: str) -> None:
    tables = (f"{schema}.k4", f"{schema}.k5")
    foreign_keys = connection.execute(
        "SELECT constraint_namespace.nspname::text, constraint_class.relname::text, "
        "constraint_row.conname::text "
        "FROM pg_constraint AS constraint_row "
        "JOIN pg_class AS constraint_class ON constraint_class.oid=constraint_row.conrelid "
        "JOIN pg_namespace AS constraint_namespace "
        "ON constraint_namespace.oid=constraint_class.relnamespace "
        "WHERE constraint_row.contype='f' "
        "AND constraint_row.confrelid IN (%s::regclass, %s::regclass) "
        "ORDER BY constraint_namespace.nspname, constraint_class.relname, constraint_row.conname",
        tables,
    ).fetchall()
    if foreign_keys:
        raise RuntimeError(
            "PostgreSQL K4/K5 have inbound foreign keys: "
            + ", ".join(
                f"{schema_name}.{table_name}.{name}"
                for schema_name, table_name, name in foreign_keys
            )
        )


def _read_database_rows(
    connection: psycopg.Connection,
    schema: str,
    *,
    bind_database: str | None = None,
    verify_session: PreflightSession | None = None,
) -> DatabaseSnapshot:
    connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
    connection.execute("SET LOCAL search_path = pg_catalog, pg_temp")
    connection.execute("SET LOCAL TIME ZONE 'UTC'")
    connection.execute("SET LOCAL row_security = off")
    session = (
        _bind_preflight_session(connection, bind_database) if bind_database is not None else None
    )
    if verify_session is not None:
        result = connection.execute(
            f"SELECT {_preflight_lock_exists_sql(verify_session)}"
        ).fetchone()
        if result != (True,):
            raise RuntimeError("PostgreSQL final verification lost its preflight target identity")

    _verify_no_row_level_security(connection, schema)

    archive_schema_exists = connection.execute(
        "SELECT to_regnamespace('regime_engine_archive') IS NOT NULL"
    ).fetchone()[0]
    rows: dict[int, list[PublishedRow]] = {}
    digests = {}
    table_layouts: set[bool] = set()
    active_layouts: set[int] = set()
    active_columns = ("as_of_date", "payload", "published_at")
    active_column_layouts = {
        active_columns: 7,
        (*active_columns, "id"): 8,
        ("id", *active_columns): 9,
    }
    for k in (4, 5):
        table_name = f"{schema}.k{k}"
        columns = connection.execute(
            "SELECT attname::text, attnum FROM pg_attribute "
            "WHERE attrelid = %s::regclass AND attnum > 0 AND NOT attisdropped "
            "ORDER BY attnum",
            (table_name,),
        ).fetchall()
        column_names = [row[0] for row in columns]
        active_layout = active_column_layouts.get(tuple(column_names))
        if active_layout is not None:
            if active_layout == 9 and [attnum for _, attnum in columns] != [1, 2, 3, 4]:
                raise RuntimeError(f"PostgreSQL K={k} must have physical column positions 1 to 4")
            active_layouts.add(active_layout)
            _verify_active_keys(connection, schema, k, layout=active_layout)
            check_constraints = connection.execute(
                "SELECT conname::text,pg_get_constraintdef(oid,false),convalidated "
                "FROM pg_constraint WHERE conrelid=%s::regclass AND contype='c' "
                "ORDER BY conname",
                (table_name,),
            ).fetchall()
            definitions = {name: definition for name, definition, _ in check_constraints}
            if (
                len(check_constraints) != 2
                or any(not validated for _, _, validated in check_constraints)
                or _normalize_pg_definition(definitions.get(f"k{k}_utc_midnight", ""))
                != _EXPECTED_UTC_MIDNIGHT_CHECK
                or _normalize_pg_definition(definitions.get(f"k{k}_summary_integrity", ""))
                != _EXPECTED_SUMMARY_INTEGRITY_CHECK
            ):
                raise RuntimeError(f"PostgreSQL K={k} has invalid date/inference constraints")
            nulls = connection.execute(
                sql.SQL(
                    "SELECT EXISTS (SELECT 1 FROM {}.{} WHERE as_of_date IS NULL "
                    "OR payload IS NULL OR published_at IS NULL "
                    "OR as_of_date <> date_trunc('day', as_of_date AT TIME ZONE 'UTC') "
                    "AT TIME ZONE 'UTC' "
                    "OR payload ?| ARRAY['estimate_id','estimate_ids','record_sha256',"
                    "'record_type'] "
                    "OR NOT COALESCE((payload->>'observations') ~ '^[1-9][0-9]*$', false) "
                    "OR jsonb_typeof(payload #> '{{inference,observations}}') <> 'array' "
                    "OR jsonb_array_length(payload #> '{{inference,observations}}') "
                    "<> (payload->>'observations')::integer "
                    "OR COALESCE((payload #>> '{{inference,sha256}}') ~ "
                    "'^[0-9a-f]{{64}}$', false) IS NOT TRUE "
                    "OR payload->>'inference_sha256' IS DISTINCT FROM "
                    "payload #>> '{{inference,sha256}}')"
                ).format(_identifier(schema), _identifier(f"k{k}"))
            ).fetchone()[0]
            if nulls:
                raise RuntimeError(f"PostgreSQL K={k} contains an invalid UTC cutoff summary")
            query = sql.SQL(
                "SELECT as_of_date,payload::text,payload->>'gold_estimate_manifest_path',"
                "published_at,{} FROM {}.{} AS p "
                "ORDER BY as_of_date"
            ).format(sql.SQL(_ROW_DIGEST_SQL), _identifier(schema), _identifier(f"k{k}"))
            rows[k] = []
            digest = hashlib.sha256()
            with _stream_database_rows(connection, query, f"regime_migration_k{k}") as records:
                for as_of, payload_text, manifest_path, published_at, row_digest in records:
                    match = re.search(r"estimate_id=([^/]+)", manifest_path or "")
                    estimate_id = match.group(1) if match else ""
                    rows[k].append(
                        PublishedRow(
                            estimate_id,
                            None,
                            as_of.astimezone(UTC).date(),
                            "summary",
                            None,
                            None,
                            payload_text,
                            published_at,
                        )
                    )
                    digest.update(row_digest.encode("ascii"))
            digests[k] = digest.hexdigest()
            table_layouts.add(True)
            continue
        has_row_index = connection.execute(
            "SELECT EXISTS (SELECT 1 FROM pg_attribute "
            "WHERE attrelid = %s::regclass AND attname = 'row_index' "
            "AND attnum > 0 AND NOT attisdropped)",
            (f"{schema}.k{k}",),
        ).fetchone()[0]
        has_observation_ts = connection.execute(
            "SELECT EXISTS (SELECT 1 FROM pg_attribute "
            "WHERE attrelid = %s::regclass AND attname = 'observation_ts' "
            "AND attnum > 0 AND NOT attisdropped)",
            (f"{schema}.k{k}",),
        ).fetchone()[0]
        if has_row_index != has_observation_ts:
            raise RuntimeError(f"PostgreSQL K={k} has a partially compacted table schema")
        expected_columns = (
            [
                "estimate_id",
                "row_index",
                "as_of_date",
                "record_type",
                "observation_ts",
                "record_sha256",
                "payload",
                "published_at",
            ]
            if has_row_index
            else [
                "estimate_id",
                "as_of_date",
                "record_type",
                "record_sha256",
                "payload",
                "published_at",
            ]
        )
        if column_names != expected_columns:
            raise RuntimeError(f"PostgreSQL K={k} has unexpected columns: {column_names}")

        published_at_definition = connection.execute(
            "SELECT attnotnull, atttypid = 'timestamptz'::regtype FROM pg_attribute "
            "WHERE attrelid = %s::regclass AND attname = 'published_at' "
            "AND attnum > 0 AND NOT attisdropped",
            (table_name,),
        ).fetchone()
        if published_at_definition != (True, True):
            raise RuntimeError(f"PostgreSQL K={k} published_at must be NOT NULL timestamptz")

        index_rows = connection.execute(
            "SELECT index_class.relname::text, am.amname, ix.indisvalid, ix.indisready, "
            "ix.indisunique, ix.indnkeyatts, ix.indnatts, ix.indpred IS NULL, "
            "ix.indexprs IS NULL, pg_get_indexdef(index_class.oid), "
            "array_agg(a.attname::text ORDER BY key_column.ordinality) "
            "FILTER (WHERE key_column.ordinality <= ix.indnkeyatts) "
            "FROM pg_class AS index_class "
            "JOIN pg_index AS ix ON ix.indexrelid = index_class.oid "
            "JOIN pg_am AS am ON am.oid = index_class.relam "
            "CROSS JOIN LATERAL unnest(ix.indkey) WITH ORDINALITY "
            "AS key_column(attnum, ordinality) "
            "LEFT JOIN pg_attribute AS a "
            "ON a.attrelid = ix.indrelid AND a.attnum = key_column.attnum "
            "WHERE ix.indrelid = %s::regclass "
            "GROUP BY index_class.oid, index_class.relname, am.amname, "
            "ix.indisvalid, ix.indisready, "
            "ix.indisunique, ix.indnkeyatts, ix.indnatts, "
            "ix.indpred IS NULL, ix.indexprs IS NULL",
            (table_name,),
        ).fetchall()
        expected_key_columns = ["estimate_id", "row_index"] if has_row_index else ["estimate_id"]
        expected_indexes = {
            f"k{k}_pkey": (
                True,
                expected_key_columns,
                f"CREATE UNIQUE INDEX k{k}_pkey ON {schema}.k{k} USING btree "
                f"({', '.join(expected_key_columns)})",
            ),
            f"k{k}_as_of_date_idx": (
                False,
                ["as_of_date"],
                f"CREATE INDEX k{k}_as_of_date_idx ON {schema}.k{k} USING btree (as_of_date)",
            ),
        }
        if has_row_index:
            expected_indexes[f"k{k}_observation_ts_idx"] = (
                False,
                ["observation_ts"],
                f"CREATE INDEX k{k}_observation_ts_idx ON {schema}.k{k} "
                "USING btree (observation_ts)",
            )
        actual_index_names = {row[0] for row in index_rows}
        if actual_index_names != set(expected_indexes):
            raise RuntimeError(
                f"PostgreSQL K={k} has unexpected indexes: {sorted(actual_index_names)}"
            )
        for (
            index_name,
            access_method,
            valid,
            ready,
            unique,
            key_count,
            attribute_count,
            no_predicate,
            no_expressions,
            index_definition,
            key_columns,
        ) in index_rows:
            expected_unique, expected_columns, expected_definition = expected_indexes[index_name]
            if (
                access_method != "btree"
                or not valid
                or not ready
                or unique != expected_unique
                or key_count != len(expected_columns)
                or attribute_count != key_count
                or not no_predicate
                or not no_expressions
                or index_definition != expected_definition
                or key_columns != expected_columns
            ):
                raise RuntimeError(
                    f"PostgreSQL K={k} has an invalid index definition: {index_name}"
                )

        has_null_published_at = connection.execute(
            sql.SQL("SELECT EXISTS (SELECT 1 FROM {}.{} WHERE published_at IS NULL)").format(
                _identifier(schema), _identifier(f"k{k}")
            )
        ).fetchone()[0]
        if has_null_published_at:
            raise RuntimeError(f"PostgreSQL K={k} contains null published_at values")

        primary_key = connection.execute(
            "SELECT array_agg(a.attname::text ORDER BY key_column.ordinality), c.condeferrable "
            "FROM pg_constraint AS c "
            "CROSS JOIN LATERAL unnest(c.conkey) WITH ORDINALITY "
            "AS key_column(attnum, ordinality) "
            "JOIN pg_attribute AS a ON a.attrelid=c.conrelid AND a.attnum=key_column.attnum "
            "WHERE c.conrelid=%s::regclass AND c.contype='p' "
            "GROUP BY c.condeferrable",
            (table_name,),
        ).fetchone()
        expected_key = ["estimate_id", "row_index"] if has_row_index else ["estimate_id"]
        if primary_key != (expected_key, False):
            raise RuntimeError(f"PostgreSQL K={k} has an unexpected or missing primary key")
        table_layouts.add(not has_row_index)
        active_layouts.add(0)
        order_sql = _ROW_ORDER_SQL if has_row_index else 'estimate_id COLLATE "C"'
        selected_columns = (
            "estimate_id,row_index,as_of_date,record_type,observation_ts,"
            if has_row_index
            else "estimate_id,NULL::integer,as_of_date,record_type,NULL::timestamptz,"
        )
        query = sql.SQL(
            "SELECT " + selected_columns + "record_sha256,payload::text,published_at,{} "
            "FROM {}.{} AS p ORDER BY {}"
        ).format(
            sql.SQL(_ROW_DIGEST_SQL),
            _identifier(schema),
            _identifier(f"k{k}"),
            sql.SQL(order_sql),
        )
        digest = hashlib.sha256()
        rows[k] = []
        with _stream_database_rows(connection, query, f"regime_migration_k{k}") as records:
            for *row, row_digest in records:
                rows[k].append(PublishedRow(*row))
                digest.update(row_digest.encode("ascii"))
        digests[k] = digest.hexdigest()
    if len(table_layouts) != 1:
        raise RuntimeError("PostgreSQL K4/K5 table schemas are mixed between legacy and compact")
    if len(active_layouts) != 1:
        raise RuntimeError("PostgreSQL K4/K5 table schemas are mixed across migrations 007/008/009")
    if active_layouts & {7, 8, 9}:
        _verify_no_inbound_foreign_keys(connection, schema)
        tables = connection.execute(
            "SELECT relname::text FROM pg_class WHERE relnamespace=%s::regnamespace "
            "AND relkind IN ('r', 'p', 'f') ORDER BY relname",
            (schema,),
        ).fetchall()
        if tables != [("k4",), ("k5",)]:
            raise RuntimeError(f"PostgreSQL {schema} must contain exactly the K4 and K5 tables")
    connection.commit()
    return DatabaseSnapshot(
        rows,
        digests,
        session,
        table_layouts.pop(),
        archive_schema_exists,
        0 not in active_layouts,
    )


def _bind_preflight_session(connection: psycopg.Connection, database: str) -> PreflightSession:
    # Acquire this in the same read-only transaction that reads the source rows.
    # A session lock survives commit and is visible only on this live PostgreSQL instance.
    key = secrets.randbits(63)
    result = connection.execute(
        "SELECT current_database(), pg_backend_pid(), pg_try_advisory_lock(%s::bigint)",
        (key,),
    ).fetchone()
    if result is None or result[0] != database or result[2] is not True:
        raise RuntimeError("Could not bind the PostgreSQL migration to the configured database")
    return PreflightSession(result[0], result[1], key)


def _preflight_lock_exists_sql(session: PreflightSession) -> str:
    return f"""EXISTS (
    SELECT 1 FROM pg_locks
    WHERE locktype = 'advisory' AND pid = {session.backend_pid}
      AND database = (SELECT oid FROM pg_database WHERE datname = current_database())
      AND classid = {session.lock_key >> 32}::oid
      AND objid = {session.lock_key & 0xFFFFFFFF}::oid
      AND objsubid = 1 AND mode = 'ExclusiveLock' AND granted
  )"""


def _json_number(value: str) -> tuple[Decimal]:
    # Keep exact JSONB precision without equating JSON numbers and booleans.
    return (Decimal(value),)


def _payload_matches(stored: str, expected: dict[str, Any]) -> bool:
    number_hooks = {"parse_int": _json_number, "parse_float": _json_number}
    return json.loads(stored, **number_hooks) == json.loads(
        json.dumps(expected, allow_nan=False), **number_hooks
    )


def _legacy_state_payload(inference: pd.DataFrame, index: int) -> dict[str, Any]:
    # Reproduce the original publisher's serialization for the immutable legacy digest.
    payload = {"record_type": "state"}
    for key, value in inference.iloc[index].to_dict().items():
        if hasattr(value, "item"):
            value = value.item()
        if pd.isna(value):
            payload[key] = None
        elif hasattr(value, "isoformat"):
            payload[key] = value.isoformat()
        else:
            payload[key] = value
    return payload


def _legacy_summary_matches(row: PublishedRow, gold: GoldEstimate) -> bool:
    payload = {
        key: value
        for key, value in gold.summary.items()
        if key not in {"inference", "inference_sha256"}
    }
    payload["record_type"] = "summary"
    for manifest_hash in {payload["gold_estimate_manifest_sha256"], *gold.legacy_manifest_hashes}:
        payload["gold_estimate_manifest_sha256"] = manifest_hash
        if row.record_sha256 == content_sha256(payload) and _payload_matches(row.payload, payload):
            return True
    return False


def _full_summary_matches(
    row: PublishedRow, expected: dict[str, Any], legacy_manifest_hashes: frozenset[str]
) -> bool:
    """Match a summary-only row only when its complete nested inference is present."""
    try:
        number_hooks = {"parse_int": _json_number, "parse_float": _json_number}
        payload = json.loads(row.payload, **number_hooks)
    except TypeError, ValueError:
        return False
    if not isinstance(payload, dict) or not isinstance(payload.get("inference"), dict):
        return False
    cleaned = {
        key: value
        for key, value in payload.items()
        if key not in {"estimate_id", "estimate_ids", "record_sha256", "record_type"}
    }
    manifest_hashes = set(legacy_manifest_hashes)
    manifest_hashes.add(str(expected.get("gold_estimate_manifest_sha256", "")))
    for manifest_hash in manifest_hashes:
        candidate = dict(expected)
        candidate["gold_estimate_manifest_sha256"] = manifest_hash
        if cleaned == json.loads(json.dumps(candidate, allow_nan=False), **number_hooks):
            return True
    return False


def _full_summary_digest_matches(row: PublishedRow, gold: GoldEstimate) -> bool:
    manifest_hashes = set(gold.legacy_manifest_hashes)
    manifest_hashes.add(str(gold.summary.get("gold_estimate_manifest_sha256", "")))
    for manifest_hash in manifest_hashes:
        candidate = {**gold.summary, "record_type": "summary"}
        candidate["gold_estimate_manifest_sha256"] = manifest_hash
        if row.record_sha256 == content_sha256(candidate):
            return True
    return False


def _publication_pairs(
    gold: dict[int, dict[str, GoldEstimate]], staged: StagedRows
) -> dict[PairIds, str]:
    paired: dict[int, dict[PairIds, str]] = {4: {}, 5: {}}
    for own_index, (k, other) in enumerate(((4, 5), (5, 4))):
        for estimate_id, (payload, _, published_at) in staged[k].items():
            estimate = gold[k][estimate_id]
            declared = _pair_ids(payload.get("estimate_ids"))
            if declared is None:
                declared = _pair_ids(estimate.summary.get("estimate_ids"))
            candidates = {declared} if declared is not None else estimate.legacy_pairs
            cutoff = payload["as_of_date"]
            matching = []
            for pair in candidates:
                if pair is None or pair[own_index] != estimate_id:
                    continue
                partner = staged[other].get(pair[1 - own_index])
                if partner is not None and (partner[0]["as_of_date"], partner[2]) == (
                    cutoff,
                    published_at,
                ):
                    matching.append(pair)
            if len(matching) != 1:
                raise RuntimeError(
                    f"PostgreSQL K4/K5 pair IDs differ from verified Gold: {estimate_id}"
                )
            partner_payload = staged[other][matching[0][1 - own_index]][0]
            if (RETROSPECTIVE_IDENTITY_KEY in payload) != (
                RETROSPECTIVE_IDENTITY_KEY in partner_payload
            ):
                raise RuntimeError(f"PostgreSQL K4/K5 pair is only partly annotated: {cutoff}")
            paired[k][matching[0]] = cutoff
    if paired[4] != paired[5]:
        raise RuntimeError("PostgreSQL K4/K5 pair IDs disagree")
    return paired[4]


def _verify_published_rows(
    gold: dict[int, dict[str, GoldEstimate]],
    rows_by_k: dict[int, list[PublishedRow]],
    *,
    identity_policy: _GoldIdentityPolicy | None = None,
) -> tuple[StagedRows, int, bool]:
    """Check all published content against Gold before preparing a cutover."""
    staged: StagedRows = {4: {}, 5: {}}
    # A paired publication inserts both summaries in one transaction, with the same now().
    cutoffs: dict[int, Counter[tuple[date, datetime]]] = {4: Counter(), 5: Counter()}
    total_rows = 0
    summary_modes: set[bool] = set()
    for k in (4, 5):
        grouped: dict[str, list[PublishedRow]] = {}
        for row in rows_by_k[k]:
            grouped.setdefault(row.estimate_id, []).append(row)
        unknown = set(grouped) - set(gold[k])
        if unknown:
            raise RuntimeError(
                f"PostgreSQL K={k} has estimates missing from Gold: {sorted(unknown)[:3]}"
            )
        for estimate_id, rows in grouped.items():
            estimate = gold[k][estimate_id]
            if estimate.identity_error is not None:
                raise estimate.identity_error
            summary, inference = estimate.summary, estimate.inference
            cutoff = date.fromisoformat(summary["as_of_date"])
            expected = make_records(
                summary, inference, cutoff, state_identity_context=estimate.state_identity_context
            )[0]
            if rows[0].row_index is not None and len({row.row_index for row in rows}) != len(rows):
                raise RuntimeError(f"PostgreSQL K={k} contains duplicate indexes: {estimate_id}")
            summaries = [row for row in rows if row.record_type == "summary"]
            states = [row for row in rows if row.record_type == "state"]
            if len(summaries) != 1 or len(summaries) + len(states) != len(rows):
                raise RuntimeError(f"PostgreSQL K={k} has invalid record types: {estimate_id}")
            summary_row = summaries[0]
            if (
                (summary_row.row_index is not None and summary_row.row_index != 0)
                or summary_row.observation_ts is not None
                or summary_row.as_of_date != cutoff
            ):
                raise RuntimeError(f"PostgreSQL summary identity differs from Gold: {estimate_id}")
            is_summary_only = not states
            summary_modes.add(is_summary_only)
            if is_summary_only:
                try:
                    stored = _decode_jsonb(summary_row.payload)
                except ValueError as exc:
                    raise RuntimeError(
                        f"PostgreSQL summary-only row differs from Gold: {estimate_id}"
                    ) from exc
                if isinstance(stored, dict) and RETROSPECTIVE_IDENTITY_KEY in stored:
                    if summary_row.row_index is not None or summary_row.record_sha256 is not None:
                        raise RuntimeError(
                            f"Retrospective identity requires a date-keyed summary: {estimate_id}"
                        )
                    try:
                        overlay = _verify_published_payload(
                            stored, expected[1], summary, inference, identity_policy
                        )
                    except ValueError as exc:
                        raise RuntimeError(
                            f"PostgreSQL annotated summary differs from Gold: {estimate_id}"
                        ) from exc
                    expected[1][RETROSPECTIVE_IDENTITY_KEY] = overlay
                    valid_summary = True
                else:
                    valid_summary = _full_summary_matches(
                        summary_row, expected[1], estimate.legacy_manifest_hashes
                    )
                if summary_row.record_sha256 is not None:
                    valid_summary = valid_summary and _full_summary_digest_matches(
                        summary_row, estimate
                    )
                if not valid_summary:
                    raise RuntimeError(
                        f"PostgreSQL summary-only row differs from Gold: {estimate_id}"
                    )
            else:
                if not _legacy_summary_matches(summary_row, estimate):
                    raise RuntimeError(
                        f"PostgreSQL legacy summary differs from Gold: {estimate_id}"
                    )
                ordered = sorted(states, key=lambda row: row.row_index)
                if [row.row_index for row in ordered] != list(range(1, len(inference) + 1)):
                    raise RuntimeError(f"PostgreSQL state history is incomplete: {estimate_id}")
                for index, row in enumerate(ordered):
                    expected_payload = _legacy_state_payload(inference, index)
                    if (
                        row.observation_ts != inference["timestamp_m1"].iloc[index]
                        or row.as_of_date != cutoff
                        or row.record_sha256 != content_sha256(expected_payload)
                        or not _payload_matches(row.payload, expected_payload)
                    ):
                        raise RuntimeError(
                            f"PostgreSQL state differs from Gold at row {index + 1}: {estimate_id}"
                        )
            cutoffs[k][cutoff, summary_row.published_at] += 1
            staged[k][estimate_id] = (
                expected[1],
                content_sha256(expected[1]),
                summary_row.published_at,
            )
            total_rows += len(rows)
    if len(summary_modes) > 1:
        raise RuntimeError(
            "PostgreSQL contains a partially migrated mixture of summary and state rows"
        )
    if cutoffs[4] != cutoffs[5]:
        unpaired = sorted(
            {cutoff for cutoff, _ in (cutoffs[4] - cutoffs[5]) | (cutoffs[5] - cutoffs[4])}
        )
        raise RuntimeError(f"PostgreSQL has incomplete K4/K5 cutoff pairs: {unpaired[:3]}")
    _publication_pairs(gold, staged)
    return staged, total_rows, False not in summary_modes


def _select_latest_pairs_per_date(
    gold: dict[int, dict[str, GoldEstimate]], staged: StagedRows
) -> StagedRows:
    """Select the newest complete verified publication pair for each cutoff."""
    pairs = _publication_pairs(gold, staged)
    by_date: dict[date, list[tuple[datetime, PairIds]]] = {}
    for pair, cutoff in pairs.items():
        k4_time = staged[4][pair[0]][2]
        k5_time = staged[5][pair[1]][2]
        if k4_time != k5_time:
            raise RuntimeError(f"K4/K5 pair has inconsistent publication times: {pair}")
        by_date.setdefault(date.fromisoformat(cutoff), []).append((k4_time, pair))

    selected: StagedRows = {4: {}, 5: {}}
    for cutoff, choices in by_date.items():
        newest = max(published_at for published_at, _ in choices)
        winners = [pair for published_at, pair in choices if published_at == newest]
        if len(winners) != 1:
            raise RuntimeError(f"Tied latest verified K4/K5 pairs for {cutoff}: {winners[:3]}")
        k4_id, k5_id = winners[0]
        selected[4][k4_id] = staged[4][k4_id]
        selected[5][k5_id] = staged[5][k5_id]
    return selected


def _verify_selected_identity_policies(
    gold: dict[int, dict[str, GoldEstimate]],
    staged: StagedRows,
    identity_policy: _GoldIdentityPolicy | None,
) -> None:
    for k, estimates in staged.items():
        for estimate_id in estimates:
            estimate = gold[k][estimate_id]
            summary = estimate.summary
            if "state_identity" not in summary:
                continue
            if identity_policy is None:
                raise RuntimeError(
                    f"Gold estimate {estimate_id} requires identity verification. "
                    "Supply the reviewed registry with REGIME_IDENTITY_POLICY_PATH."
                )
            cutoff = date.fromisoformat(summary["as_of_date"])
            epoch = identity_policy.registry.resolve(k, exclusive_cutoff(cutoff))
            try:
                make_records(
                    summary,
                    estimate.inference,
                    cutoff,
                    expected_state_identity={
                        "effective_digest": epoch.effective_digest if epoch else None,
                        "reference_manifest_sha256": epoch.manifest_sha256 if epoch else None,
                    },
                    state_identity_context=estimate.state_identity_context,
                )
            except ValueError as exc:
                raise RuntimeError(
                    f"Gold estimate {estimate_id} has invalid state identity: {exc}"
                ) from exc


def _constraint_sql(table: str, k: int, *, compact_schema: bool = False) -> str:
    row_identity = "" if compact_schema else " AND row_index = 0 AND observation_ts IS NULL"
    return f"""ALTER TABLE {table} ADD CONSTRAINT k{k}_summary_only CHECK (
    record_type = 'summary'{row_identity}
    AND (payload->>'record_type') IS NOT DISTINCT FROM 'summary'
    AND (payload #>> '{{inference,schema_version}}')
      IS NOT DISTINCT FROM 'regime-inference-summary.v1'
    AND COALESCE((payload #>> '{{inference,sha256}}') ~ '^[0-9a-f]{{64}}$', false)
    AND (payload #>> '{{inference,sha256}}') IS NOT DISTINCT FROM (payload->>'inference_sha256')
    AND jsonb_typeof(payload #> '{{inference,observations}}') IS NOT DISTINCT FROM 'array'
    AND CASE WHEN COALESCE(payload->>'observations', '') ~ '^[1-9][0-9]*$'
      THEN jsonb_array_length(payload #> '{{inference,observations}}')
        = (payload->>'observations')::integer
      ELSE false END
);"""


def _verify_constraints_sql(schema: str, *, compact_schema: bool = False) -> str:
    statements = []
    for k in (4, 5):
        table = f"{schema}.k{k}"
        reference = f"pg_temp.summary_constraint_k{k}"
        name = f"k{k}_summary_only"
        statements.append(f"""
CREATE TEMP TABLE {reference} (LIKE {table}) ON COMMIT DROP;
{_constraint_sql(reference, k, compact_schema=compact_schema)}
DO $$ BEGIN
  IF EXISTS (
    SELECT 1 FROM pg_constraint AS active
    JOIN pg_constraint AS expected ON expected.conrelid = '{reference}'::regclass
        AND expected.conname = '{name}'
    WHERE active.conrelid = '{table}'::regclass AND active.conname = '{name}'
      AND (NOT active.convalidated OR pg_get_constraintdef(active.oid)
           IS DISTINCT FROM pg_get_constraintdef(expected.oid))
  ) THEN
    RAISE EXCEPTION 'Invalid summary-only constraint {table}.{name}';
  END IF;
END $$;
""")
    return "".join(statements)


def _install_constraints_sql(schema: str, *, compact_schema: bool = False) -> str:
    return "".join(
        f"""
DO $$ BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_constraint
    WHERE conrelid = '{schema}.k{k}'::regclass AND conname = 'k{k}_summary_only'
  ) THEN
    {_constraint_sql(f"{schema}.k{k}", k, compact_schema=compact_schema)}
  END IF;
END $$;
"""
        for k in (4, 5)
    )


def _cutover_safety_sql(schema: str, *, compact_schema: bool) -> str:
    expected_columns = (
        "ARRAY['estimate_id','as_of_date','record_type','record_sha256','payload','published_at']::text[]"
        if compact_schema
        else "ARRAY['estimate_id','row_index','as_of_date','record_type','observation_ts',"
        "'record_sha256','payload','published_at']::text[]"
    )
    expected_key = (
        "ARRAY['estimate_id']::text[]"
        if compact_schema
        else "ARRAY['estimate_id','row_index']::text[]"
    )
    return f"""DO $$
DECLARE
    table_name text;
    table_oid regclass;
    actual_columns text[];
    actual_primary_key text[];
    primary_key_deferrable boolean;
BEGIN
    IF to_regnamespace('regime_engine_archive') IS NOT NULL THEN
        RAISE EXCEPTION 'PostgreSQL archive schema has not been retired';
    END IF;
    IF EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE contype = 'f'
          AND confrelid IN ('{schema}.k4'::regclass, '{schema}.k5'::regclass)
    ) THEN
        RAISE EXCEPTION 'Refusing summary cutover with inbound foreign keys';
    END IF;
    IF EXISTS (
        SELECT 1 FROM pg_trigger
        WHERE tgrelid IN ('{schema}.k4'::regclass, '{schema}.k5'::regclass)
          AND NOT tgisinternal AND (tgtype & 8) = 8
    ) THEN
        RAISE EXCEPTION 'Refusing summary cutover with DELETE triggers';
    END IF;

    FOREACH table_name IN ARRAY ARRAY['k4', 'k5'] LOOP
        table_oid := format('{schema}.%I', table_name)::regclass;
        SELECT array_agg(attname::text ORDER BY attnum)
        INTO actual_columns
        FROM pg_attribute
        WHERE attrelid = table_oid AND attnum > 0 AND NOT attisdropped;
        IF actual_columns IS DISTINCT FROM {expected_columns} THEN
            RAISE EXCEPTION 'Unexpected columns on {schema}.%: %', table_name, actual_columns;
        END IF;

        SELECT array_agg(a.attname::text ORDER BY key_column.ordinality), c.condeferrable
        INTO actual_primary_key, primary_key_deferrable
        FROM pg_constraint AS c
        CROSS JOIN LATERAL unnest(c.conkey) WITH ORDINALITY
            AS key_column(attnum, ordinality)
        JOIN pg_attribute AS a
          ON a.attrelid = c.conrelid AND a.attnum = key_column.attnum
        WHERE c.conrelid = table_oid AND c.contype = 'p'
        GROUP BY c.condeferrable;
        IF actual_primary_key IS DISTINCT FROM {expected_key}
           OR primary_key_deferrable IS DISTINCT FROM false THEN
            RAISE EXCEPTION 'Unexpected or missing primary key on {schema}.%', table_name;
        END IF;
    END LOOP;
END $$;
"""


def _csv_row(
    k: int,
    estimate_id: str,
    as_of: str,
    digest: str,
    payload: dict[str, Any],
    published_at: datetime,
) -> str:
    stream = io.StringIO()
    csv.writer(stream, lineterminator="\n").writerow(
        [
            k,
            estimate_id,
            as_of,
            digest,
            json.dumps(
                payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
            ),
            published_at.isoformat(),
        ]
    )
    return stream.getvalue()


def _admin_preflight_sql(
    schema: str, session: PreflightSession, snapshot: DatabaseSnapshot, *, cutover: bool
) -> str:
    digests = []
    row_order_sql = 'estimate_id COLLATE "C"' if snapshot.compact_schema else _ROW_ORDER_SQL
    for k in (4, 5):
        digest = snapshot.table_digests[k]
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Invalid preflight table digest")
        digests.append(f"""
  IF (SELECT encode(sha256(convert_to(COALESCE(
      string_agg({_ROW_DIGEST_SQL}, '' ORDER BY {row_order_sql}), ''
    ),'UTF8')),'hex') FROM {schema}.k{k} AS p) IS DISTINCT FROM '{digest}' THEN
    RAISE EXCEPTION 'K{k} publication rows changed after migration preflight';
  END IF;""")
    return f"""BEGIN ISOLATION LEVEL READ COMMITTED;
SET LOCAL search_path = pg_catalog, pg_temp;
SET LOCAL TIME ZONE 'UTC';
SET LOCAL statement_timeout = 0;
DO $$ BEGIN
  IF NOT {_preflight_lock_exists_sql(session)} THEN
    RAISE EXCEPTION 'Administrative PostgreSQL target does not match read-only preflight';
  END IF;
END $$;
LOCK TABLE {schema}.k4, {schema}.k5 IN ACCESS EXCLUSIVE MODE;
DO $$ BEGIN
{"".join(digests)}
END $$;
{_cutover_safety_sql(schema, compact_schema=snapshot.compact_schema)}
{_verify_constraints_sql(schema, compact_schema=snapshot.compact_schema)}
"""


@contextmanager
def _admin_transaction(
    admin_container: str,
    session: PreflightSession,
    preflight_sql: str,
    logger: logging.Logger,
) -> Iterator[io.TextIOWrapper]:
    command = [
        "docker",
        "exec",
        "-i",
        "--",
        admin_container,
        "psql",
        "-X",
        "-q",
        "-w",
        "-v",
        "ON_ERROR_STOP=1",
        "-U",
        "postgres",
        "-d",
        make_conninfo(dbname=session.database),
    ]
    with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as errors:
        with subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errors,
            text=True,
            encoding="utf-8",
        ) as process:
            assert process.stdin is not None and process.stdout is not None
            try:
                process.stdin.write(preflight_sql + "\\echo summary_migration_preflight_verified\n")
                process.stdin.flush()
                if process.stdout.readline().strip() != "summary_migration_preflight_verified":
                    raise RuntimeError("Administrative PostgreSQL preflight failed")
                yield process.stdin
                process.stdin.close()
                if process.wait():
                    raise RuntimeError("Administrative PostgreSQL cutover failed")
            except BaseException as exc:
                # EOF without COMMIT rolls back the open transaction.
                try:
                    process.stdin.close()
                except BrokenPipeError:
                    pass
                process.wait()
                errors.seek(0)
                detail = errors.read().strip()
                if detail:
                    logger.error("summary_migration_admin_sql_failed stderr=%s", detail[-4000:])
                    exc.add_note(detail[-4000:])
                raise


def build_admin_migration_script(
    schema: str,
    staged: StagedRows,
    gold: dict[int, dict[str, GoldEstimate]],
    *,
    compact_schema: bool = False,
) -> str:
    _identifier(schema)
    lines = []
    for k in (4, 5):
        for estimate_id, (payload, digest, published_at) in sorted(staged[k].items()):
            lines.append(
                _csv_row(
                    k,
                    estimate_id,
                    gold[k][estimate_id].summary["as_of_date"],
                    digest,
                    payload,
                    published_at,
                )
            )
    if compact_schema:
        insert_staged = f"""INSERT INTO {schema}.k4(
  estimate_id,as_of_date,record_type,record_sha256,payload,published_at
)
  SELECT estimate_id,as_of_date,'summary',record_sha256,payload,published_at
  FROM summary_stage WHERE k=4;
INSERT INTO {schema}.k5(
  estimate_id,as_of_date,record_type,record_sha256,payload,published_at
)
  SELECT estimate_id,as_of_date,'summary',record_sha256,payload,published_at
  FROM summary_stage WHERE k=5;
"""
    else:
        insert_staged = f"""INSERT INTO {schema}.k4(
  estimate_id,row_index,as_of_date,record_type,observation_ts,record_sha256,payload,published_at
)
  SELECT estimate_id,0,as_of_date,'summary',NULL,record_sha256,payload,published_at
  FROM summary_stage WHERE k=4;
INSERT INTO {schema}.k5(
  estimate_id,row_index,as_of_date,record_type,observation_ts,record_sha256,payload,published_at
)
  SELECT estimate_id,0,as_of_date,'summary',NULL,record_sha256,payload,published_at
  FROM summary_stage WHERE k=5;
"""
    final_readback = "".join(
        f"""DO $$ BEGIN
  IF (SELECT count(*) FROM {schema}.k{k}) <> (
      SELECT count(*) FROM summary_stage WHERE k={k}
  ) THEN
    RAISE EXCEPTION 'K{k} final row count differs from verified staging';
  END IF;
  IF EXISTS (
      SELECT 1 FROM summary_stage s LEFT JOIN {schema}.k{k} p
        ON p.as_of_date = s.as_of_date::timestamp AT TIME ZONE 'UTC'
      WHERE s.k={k} AND (
        p.as_of_date IS NULL OR p.payload IS DISTINCT FROM s.payload
        OR p.published_at IS DISTINCT FROM s.published_at
        OR p.payload ?| ARRAY['estimate_id','estimate_ids','record_sha256','record_type']
      )
  ) THEN
    RAISE EXCEPTION 'K{k} final rows differ from verified staging';
  END IF;
END $$;
"""
        for k in (4, 5)
    )
    final_expected_constraints = "".join(
        f"""CREATE TEMP TABLE _migration_expected_k{k} (
  as_of_date timestamptz, payload jsonb
) ON COMMIT DROP;
ALTER TABLE pg_temp._migration_expected_k{k} ADD CONSTRAINT k{k}_utc_midnight CHECK
  (as_of_date = date_trunc('day', as_of_date AT TIME ZONE 'UTC')
   AT TIME ZONE 'UTC');
ALTER TABLE pg_temp._migration_expected_k{k} ADD CONSTRAINT k{k}_summary_integrity CHECK (
  NOT (payload ?| ARRAY['estimate_id','estimate_ids','record_sha256','record_type'])
  AND COALESCE((payload->>'observations') ~ '^[1-9][0-9]*$', false)
  AND CASE WHEN jsonb_typeof(payload #> '{{inference,observations}}') = 'array'
      AND COALESCE(payload->>'observations', '') ~ '^[1-9][0-9]*$'
    THEN jsonb_array_length(payload #> '{{inference,observations}}')
      = (payload->>'observations')::integer
    ELSE false END
  AND COALESCE((payload #>> '{{inference,sha256}}') ~ '^[0-9a-f]{{64}}$', false)
  AND payload->>'inference_sha256' IS NOT DISTINCT FROM payload #>> '{{inference,sha256}}'
);
"""
        for k in (4, 5)
    )
    final_schema_check = "".join(
        f"""DO $$ DECLARE types text[]; primary_key text[]; pk_deferrable boolean;
  indexes text[]; checks text[]; expected_checks text[]; BEGIN
  SELECT array_agg(attname::text || ':' || atttypid::regtype::text || ':' || attnotnull::text
                  ORDER BY attnum) INTO types
    FROM pg_attribute WHERE attrelid='{schema}.k{k}'::regclass
      AND attnum>0 AND NOT attisdropped;
  IF types IS DISTINCT FROM ARRAY[
      'as_of_date:timestamp with time zone:true',
      'payload:jsonb:true',
      'published_at:timestamp with time zone:true'
    ]::text[] THEN
    RAISE EXCEPTION 'Unexpected final column types on {schema}.k{k}';
  END IF;
  SELECT array_agg(a.attname::text ORDER BY u.ordinality), c.condeferrable
    INTO primary_key, pk_deferrable
    FROM pg_constraint c CROSS JOIN LATERAL unnest(c.conkey) WITH ORDINALITY u(attnum, ordinality)
    JOIN pg_attribute a ON a.attrelid=c.conrelid AND a.attnum=u.attnum
    WHERE c.conrelid='{schema}.k{k}'::regclass AND c.contype='p'
    GROUP BY c.condeferrable;
  IF primary_key IS DISTINCT FROM ARRAY['as_of_date']::text[]
      OR pk_deferrable IS DISTINCT FROM false THEN
    RAISE EXCEPTION 'Unexpected final primary key on {schema}.k{k}';
  END IF;
  SELECT array_agg(indexname::text ORDER BY indexname) INTO indexes FROM pg_indexes
    WHERE schemaname='{schema}' AND tablename='k{k}';
  IF indexes IS DISTINCT FROM ARRAY['k{k}_pkey']::text[] THEN
    RAISE EXCEPTION 'Unexpected final indexes on {schema}.k{k}';
  END IF;
  SELECT array_agg(conname::text || ':' || pg_get_constraintdef(oid,false) ORDER BY conname)
    INTO checks FROM pg_constraint WHERE conrelid='{schema}.k{k}'::regclass
      AND contype='c' AND convalidated;
  SELECT array_agg(conname::text || ':' || pg_get_constraintdef(oid,false) ORDER BY conname)
    INTO expected_checks FROM pg_constraint
      WHERE conrelid='pg_temp._migration_expected_k{k}'::regclass AND contype='c';
  IF checks IS DISTINCT FROM expected_checks THEN
    RAISE EXCEPTION 'Unexpected final check constraints on {schema}.k{k}';
  END IF;
END $$;
"""
        for k in (4, 5)
    )
    return f"""CREATE TEMP TABLE summary_stage (
  k integer NOT NULL, estimate_id text NOT NULL, as_of_date date NOT NULL,
  record_sha256 text NOT NULL, payload jsonb NOT NULL, published_at timestamptz NOT NULL,
  PRIMARY KEY (k, estimate_id), UNIQUE (k, as_of_date)
);
COPY summary_stage(
  k,estimate_id,as_of_date,record_sha256,payload,published_at
) FROM STDIN WITH (FORMAT csv);
{"".join(lines)}\\.
ALTER TABLE {schema}.k4 DROP CONSTRAINT IF EXISTS k4_summary_only;
ALTER TABLE {schema}.k5 DROP CONSTRAINT IF EXISTS k5_summary_only;
DELETE FROM {schema}.k4;
DELETE FROM {schema}.k5;
{insert_staged}
ALTER TABLE {schema}.k4 DROP CONSTRAINT IF EXISTS k4_pkey;
ALTER TABLE {schema}.k5 DROP CONSTRAINT IF EXISTS k5_pkey;
ALTER TABLE {schema}.k4 DROP CONSTRAINT IF EXISTS k4_check;
ALTER TABLE {schema}.k5 DROP CONSTRAINT IF EXISTS k5_check;
ALTER TABLE {schema}.k4 DROP CONSTRAINT IF EXISTS k4_record_type_check;
ALTER TABLE {schema}.k5 DROP CONSTRAINT IF EXISTS k5_record_type_check;
ALTER TABLE {schema}.k4 DROP CONSTRAINT IF EXISTS k4_record_sha256_check;
ALTER TABLE {schema}.k5 DROP CONSTRAINT IF EXISTS k5_record_sha256_check;
DROP INDEX IF EXISTS {schema}.k4_as_of_date_idx;
DROP INDEX IF EXISTS {schema}.k5_as_of_date_idx;
DROP INDEX IF EXISTS {schema}.k4_observation_ts_idx;
DROP INDEX IF EXISTS {schema}.k5_observation_ts_idx;
ALTER TABLE {schema}.k4 DROP COLUMN IF EXISTS row_index RESTRICT;
ALTER TABLE {schema}.k4 DROP COLUMN IF EXISTS observation_ts RESTRICT;
ALTER TABLE {schema}.k5 DROP COLUMN IF EXISTS row_index RESTRICT;
ALTER TABLE {schema}.k5 DROP COLUMN IF EXISTS observation_ts RESTRICT;
UPDATE {schema}.k4 SET payload = payload - 'estimate_id' - 'estimate_ids'
  - 'record_sha256' - 'record_type';
UPDATE {schema}.k5 SET payload = payload - 'estimate_id' - 'estimate_ids'
  - 'record_sha256' - 'record_type';
ALTER TABLE {schema}.k4 DROP COLUMN estimate_id RESTRICT;
ALTER TABLE {schema}.k4 DROP COLUMN record_type RESTRICT;
ALTER TABLE {schema}.k4 DROP COLUMN record_sha256 RESTRICT;
ALTER TABLE {schema}.k5 DROP COLUMN estimate_id RESTRICT;
ALTER TABLE {schema}.k5 DROP COLUMN record_type RESTRICT;
ALTER TABLE {schema}.k5 DROP COLUMN record_sha256 RESTRICT;
ALTER TABLE {schema}.k4 ALTER COLUMN as_of_date TYPE timestamptz
  USING (as_of_date::timestamp AT TIME ZONE 'UTC');
ALTER TABLE {schema}.k5 ALTER COLUMN as_of_date TYPE timestamptz
  USING (as_of_date::timestamp AT TIME ZONE 'UTC');
ALTER TABLE {schema}.k4 ADD PRIMARY KEY (as_of_date);
ALTER TABLE {schema}.k5 ADD PRIMARY KEY (as_of_date);
ALTER TABLE {schema}.k4 ADD CONSTRAINT k4_utc_midnight CHECK
  (as_of_date = date_trunc('day', as_of_date AT TIME ZONE 'UTC')
   AT TIME ZONE 'UTC');
ALTER TABLE {schema}.k5 ADD CONSTRAINT k5_utc_midnight CHECK
  (as_of_date = date_trunc('day', as_of_date AT TIME ZONE 'UTC') AT TIME ZONE 'UTC');
{_install_date_summary_constraints(schema)}
DO $$ DECLARE table_name text; columns text[]; BEGIN
  FOREACH table_name IN ARRAY ARRAY['k4','k5'] LOOP
    SELECT array_agg(attname::text ORDER BY attnum) INTO columns
      FROM pg_attribute WHERE attrelid=format('{schema}.%I',table_name)::regclass
        AND attnum>0 AND NOT attisdropped;
    IF columns IS DISTINCT FROM ARRAY['as_of_date','payload','published_at']::text[] THEN
      RAISE EXCEPTION 'Unexpected resulting columns on {schema}.%', table_name;
    END IF;
  END LOOP;
END $$;
{final_expected_constraints}
{final_schema_check}
{final_readback}
GRANT SELECT, INSERT, UPDATE ON {schema}.k4, {schema}.k5 TO regime_writer;
COMMIT;
"""


def _install_date_summary_constraints(schema: str) -> str:
    return "".join(
        f"""ALTER TABLE {schema}.k{k} ADD CONSTRAINT k{k}_summary_integrity CHECK (
  NOT (payload ?| ARRAY['estimate_id','estimate_ids','record_sha256','record_type'])
  AND COALESCE((payload->>'observations') ~ '^[1-9][0-9]*$', false)
  AND CASE WHEN jsonb_typeof(payload #> '{{inference,observations}}') = 'array'
      AND COALESCE(payload->>'observations', '') ~ '^[1-9][0-9]*$'
    THEN jsonb_array_length(payload #> '{{inference,observations}}')
      = (payload->>'observations')::integer
    ELSE false END
  AND COALESCE((payload #>> '{{inference,sha256}}') ~ '^[0-9a-f]{{64}}$', false)
  AND payload->>'inference_sha256' IS NOT DISTINCT FROM payload #>> '{{inference,sha256}}'
);
"""
        for k in (4, 5)
    )


def _reconcile_publication_receipts(root: Path, pairs: dict[PairIds, str]) -> None:
    for path, run_id, original, receipt in _selected_publication_receipts(root, pairs):
        expected_rows = {"4": 1, "5": 1}
        if receipt.get("rows_per_table") != expected_rows:
            _archive_gold_file(root, path, original)
            receipt["rows_per_table"] = expected_rows
            write_publication_receipt(root, run_id, receipt)


def _validate_published_pair_candidates(
    root: Path, gold: dict[int, dict[str, GoldEstimate]], pairs: dict[PairIds, str]
) -> None:
    """Validate every run claiming a verified published pair before any repair."""
    for pair, cutoff in pairs.items():
        summaries = [
            gold[k][estimate_id].summary for k, estimate_id in zip((4, 5), pair, strict=True)
        ]
        _validate_matching_run_candidates(
            root,
            date.fromisoformat(cutoff),
            {str(k): estimate_id for k, estimate_id in zip((4, 5), pair, strict=True)},
            summaries,
            summaries[0].get("state_identity_effective_digests"),
            None,
            require_match=False,
        )


def run_summary_migration(
    settings: Settings,
    *,
    apply: bool,
    admin_container: str,
    logger: logging.Logger,
) -> MigrationSummary:
    schema = settings.destination_schema
    _identifier(schema)
    with (
        compute_lock(settings.medallion_dir) if apply else nullcontext(),
        _connect_database(settings.destination) as connection,
    ):
        root = settings.medallion_dir
        policy_path = getattr(settings, "identity_policy_path", None)
        identity_policy = _GoldIdentityPolicy.load(root, policy_path) if policy_path else None
        policy_options = (
            {"identity_policy": identity_policy, "allow_unverified_identity": True}
            if identity_policy
            else {}
        )
        gold = _load_gold(root, **policy_options)
        snapshot = _read_database_rows(
            connection, schema, bind_database=settings.destination.database if apply else None
        )
        if snapshot.archive_schema_exists:
            raise RuntimeError(
                "The PostgreSQL regime_engine_archive schema still contains legacy tables. "
                "Verify an external archive against the source and retire that schema before "
                "reporting a summary-only database."
            )
        session = snapshot.session
        if apply and session is None:
            raise RuntimeError("PostgreSQL preflight did not provide a target identity")
        all_staged, total_rows, already_summary_only = _verify_published_rows(
            gold, snapshot.rows, identity_policy=identity_policy
        )
        staged = _select_latest_pairs_per_date(gold, all_staged)
        _validate_published_pair_candidates(root, gold, _publication_pairs(gold, staged))
        _selected_publication_receipts(root, _publication_pairs(gold, staged))
        _verify_selected_identity_policies(gold, staged, identity_policy)
        estimates = len(staged[4]) + len(staged[5])
        state_rows = sum(
            row.record_type == "state" for rows in snapshot.rows.values() for row in rows
        )
        logger.info(
            "summary_migration_preflight estimates=%d rows=%d state_rows=%d "
            "already_summary_only=%s",
            estimates,
            total_rows,
            state_rows,
            already_summary_only,
        )
        if apply and not snapshot.date_keyed_schema:
            if identity_policy is not None:
                _verify_conversion_preserves_reference_pins(root, identity_policy, gold)
            if any(model.identity_error for models in gold.values() for model in models.values()):
                partial_plan = _plan_partial_gold_migration(root, gold)
            else:
                partial_plan = None
            archive = _write_preflight_archive(
                settings.medallion_dir,
                settings.destination.database,
                schema,
                snapshot,
            )
            logger.info("summary_migration_preflight_archive_verified path=%s", archive)
        if session is None:
            return MigrationSummary(
                estimates,
                total_rows,
                state_rows,
                len(staged[4]),
                len(staged[5]),
                already_summary_only,
            )

        if snapshot.date_keyed_schema:
            _reconcile_publication_receipts(
                settings.medallion_dir, _publication_pairs(gold, staged)
            )
            return MigrationSummary(estimates, total_rows, 0, len(staged[4]), len(staged[5]), True)

        # Every pre-007 layout needs one atomic date-keyed cutover, even when it
        # already contains only compact summaries and has no duplicate cutoffs.
        cutover = not snapshot.date_keyed_schema
        guard = _admin_preflight_sql(schema, session, snapshot, cutover=cutover)
        with _admin_transaction(admin_container, session, guard, logger) as admin:
            contexts = {
                estimate_id: model.state_identity_context
                for models in gold.values()
                for estimate_id, model in models.items()
                if model.state_identity_context is not None
            }
            if partial_plan is not None:
                gold_result = _migrate_verified_gold(root, *partial_plan)
            elif contexts:
                gold_result = migrate_gold_summaries(
                    root, state_identity_context_by_estimate=contexts
                )
            else:
                gold_result = migrate_gold_summaries(root)
            logger.info("gold_summary_migration_complete %s", gold_result)
            migrated_gold = _load_gold(root, **policy_options)
            # Conversion changes the estimate manifest digest, so verify the original
            # rows against the new artifacts and the checksum-verified legacy manifest.
            all_staged, _, _ = _verify_published_rows(
                migrated_gold, snapshot.rows, identity_policy=identity_policy
            )
            staged = _select_latest_pairs_per_date(migrated_gold, all_staged)
            _validate_published_pair_candidates(
                root, migrated_gold, _publication_pairs(migrated_gold, staged)
            )
            _verify_selected_identity_policies(migrated_gold, staged, identity_policy)
            if cutover:
                admin.write(
                    build_admin_migration_script(
                        schema,
                        staged,
                        migrated_gold,
                        compact_schema=snapshot.compact_schema,
                    )
                )
            else:
                admin.write(
                    _install_constraints_sql(schema, compact_schema=snapshot.compact_schema)
                    + "COMMIT;\n"
                )
        if cutover:
            logger.info("summary_migration_admin_sql_committed container=%s", admin_container)

        final_snapshot = _read_database_rows(connection, schema, verify_session=session)
        verified, final_rows, summary_only = _verify_published_rows(
            migrated_gold, final_snapshot.rows, identity_policy=identity_policy
        )
        _validate_published_pair_candidates(
            root, migrated_gold, _publication_pairs(migrated_gold, verified)
        )
        if not summary_only or final_rows != estimates or verified != staged:
            raise RuntimeError("PostgreSQL summary-only cutover verification failed")
        _reconcile_publication_receipts(
            settings.medallion_dir, _publication_pairs(migrated_gold, verified)
        )
        return MigrationSummary(estimates, final_rows, 0, len(verified[4]), len(verified[5]), True)
