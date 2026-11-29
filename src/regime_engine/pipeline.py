from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import os
import re
import sys
import tempfile
import time
import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import hmmlearn
import numpy as np
import pandas as pd
import psycopg
import scipy
import sklearn

from .config import DatabaseSettings, Settings
from .dates import exclusive_cutoff, validate_closed_tuesday
from .identity_policy import IdentityEpoch, IdentityPolicyRegistry, ReferenceEvidence
from .locking import compute_lock
from .medallion import (
    StateIdentityContext,
    _archive_gold_file,
    _replace_manifest,
    _verify_legacy_run_catalog,
    clear_uncommitted_estimate,
    content_sha256,
    gold_artifact_types,
    load_bronze_snapshot,
    load_existing_estimate,
    load_verified_model_estimate,
    sha256_file,
    state_frame,
    write_bronze_snapshot,
    write_medallion,
    write_publication_receipt,
    write_run_status,
)
from .model import fit_model, model_configuration
from .policy import FeaturePolicy, canonical_json, load_feature_policy
from .publisher import (
    _RUNTIME_SCALAR_KEYS,
    VerifiedIdentityPolicy,
    _validate_matching_run_candidates,
    publish_models,
)
from .source import (
    SourceSnapshot,
    fetch_source_snapshot,
    pivot_complete_features,
    snapshot_as_of,
)
from .state_identity import map_state_identity

PAIR_KS = (4, 5)
IDENTITY_PAIR_KEY = "state_identity_effective_digests"


def _pinned_catalog_records(
    root: Path, run_id: str, summary: dict[str, Any]
) -> list[dict[str, Any]]:
    path = root / summary["gold_estimate_manifest_path"]
    digest = summary["gold_estimate_manifest_sha256"]
    if sha256_file(path) != digest:
        raise RuntimeError(f"Gold estimate manifest changed after verification: {path}")
    manifest = pd.read_parquet(path)
    if sha256_file(path) != digest:
        raise RuntimeError(f"Gold estimate manifest changed while reading: {path}")
    records = manifest.to_dict(orient="records")
    for record, role in zip(records, gold_artifact_types(manifest), strict=True):
        record.update(
            run_id=run_id,
            artifact_type=role,
            gold_estimate_manifest_path=summary["gold_estimate_manifest_path"],
            gold_estimate_manifest_sha256=digest,
        )
    return records


def _register_pinned_estimate(root: Path, run_id: str, summary: dict[str, Any]) -> None:
    records = _pinned_catalog_records(root, run_id, summary)
    path = root / "gold" / "_metadata" / "regime_engine" / f"run_id={run_id}" / "manifest.parquet"
    if path.exists():
        previous = pd.read_parquet(path).to_dict(orient="records")
        previous_hashes = {str(row["path"]): row.get("sha256") for row in previous}
        if any(
            row["path"] in previous_hashes and row["sha256"] != previous_hashes[row["path"]]
            for row in records
        ):
            raise RuntimeError("Manifest path changed content during a run")
        records = [
            row for row in previous if row.get("estimate_id") != summary["estimate_id"]
        ] + records
    _replace_manifest(path, pd.DataFrame.from_records(records).sort_values("path"))


def _reconcile_pinned_run_catalog(
    root: Path, run_id: str, models: dict[int, tuple[dict[str, Any], pd.DataFrame]]
) -> None:
    records = [
        record
        for summary, _ in models.values()
        for record in _pinned_catalog_records(root, run_id, summary)
    ]
    path = root / "gold" / "_metadata" / "regime_engine" / f"run_id={run_id}" / "manifest.parquet"
    if path.is_file():
        _archive_gold_file(root, path)
    _replace_manifest(path, pd.DataFrame.from_records(records).sort_values("path"))


def _validate_existing_declarations(prior: dict[str, Any], expected: dict[str, Any]) -> None:
    """Check existing declarations against the inputs for this exact run."""
    previous_lineage = prior["lineage"]
    for container in (prior, previous_lineage):
        for field, component in _RUNTIME_SCALAR_KEYS.items():
            value = container.get(field)
            if value is not None and (
                not isinstance(value, str) or expected["runtime_versions"].get(component) != value
            ):
                raise RuntimeError("Existing run has inconsistent runtime_versions")
        if "runtime_versions" in container:
            versions = container["runtime_versions"]
            if not isinstance(versions, dict) or any(
                not isinstance(key, str)
                or not isinstance(value, str)
                or expected["runtime_versions"].get(key) != value
                for key, value in versions.items()
            ):
                raise RuntimeError("Existing run has inconsistent runtime_versions")
        if (
            "model_config" in container
            and content_sha256(container["model_config"]) != expected["model_config_sha256"]
        ):
            raise RuntimeError("Existing run has inconsistent model_config")
        for key, value in container.items():
            if key.endswith("_sha256") and value is not None and key in expected:
                if key == "bronze_source_snapshot_sha256" and prior.get("completed_ks"):
                    if previous_lineage.get(key, value) != value:
                        raise RuntimeError(f"Existing run has inconsistent {key}")
                    continue
                if value != expected[key]:
                    raise RuntimeError(f"Existing run has inconsistent {key}")
        for key in ("feature_tuple_sha256_by_k", "source_sha256_by_k"):
            if key not in container:
                continue
            declared = container[key]
            reference = expected.get(key, {})
            if (
                not isinstance(declared, dict)
                or declared.keys() - {"4", "5"}
                or any(reference.get(k) != value for k, value in declared.items())
            ):
                raise RuntimeError(f"Existing run has inconsistent {key}")


@dataclass(frozen=True)
class _CutoffIdentity:
    epochs: dict[int, IdentityEpoch]
    references: dict[int, dict[str, Any]]
    verified_policy: VerifiedIdentityPolicy | None = None

    @property
    def digests(self) -> list[str | None] | None:
        if not self.epochs:
            return None
        return [self.epochs[k].effective_digest if k in self.epochs else None for k in PAIR_KS]

    def pin(self, k: int) -> dict[str, str | None]:
        epoch = self.epochs.get(k)
        return {
            "effective_digest": epoch.effective_digest if epoch else None,
            "reference_manifest_sha256": epoch.manifest_sha256 if epoch else None,
        }

    def load_options(self, k: int) -> dict[str, Any]:
        if not self.epochs:
            return {}
        return {"expected_state_identity": self.pin(k), **self.context_options(k)}

    def context_options(self, k: int) -> dict[str, Any]:
        if k not in self.epochs:
            return {}
        return {"state_identity_context": (self.epochs[k], self.references[k])}

    def pair_context_options(self) -> dict[str, dict[int, StateIdentityContext]]:
        if not self.epochs:
            return {}
        return {
            "state_identity_context_by_k": {
                k: (epoch, self.references[k]) for k, epoch in self.epochs.items()
            }
        }

    def publish_options(self, medallion_dir: Path | None = None) -> dict[str, Any]:
        options: dict[str, Any] = {}
        if medallion_dir is not None:
            options["medallion_dir"] = medallion_dir
        if self.epochs:
            options.update(
                expected_state_identity_by_k={k: self.pin(k) for k in PAIR_KS},
                **self.pair_context_options(),
            )
        if self.verified_policy is not None:
            options["identity_policy"] = self.verified_policy
        return options

    def build(self, summary: dict[str, Any], logger: logging.Logger) -> dict[str, Any]:
        k = summary["k"]
        mapping = map_state_identity(summary, self.epochs.get(k), self.references.get(k))
        logger.debug(
            "state_identity_outcomes as_of_date=%s k=%d outcomes=%s",
            summary["as_of_date"],
            k,
            dict(Counter(state["status"] for state in mapping["states"])),
        )
        return mapping


def _load_identity_resolver(
    settings: Settings, feature_policy: FeaturePolicy, logger: logging.Logger
) -> Callable[[date], _CutoffIdentity]:
    path = settings.identity_policy_path
    if path is None:
        raise ValueError("Identity policy registry path is required")
    gold_by_pin: dict[tuple[str, str], dict[str, Any]] = {}
    histories_by_pin: dict[tuple[str, str], pd.DataFrame] = {}

    def verify(evidence: ReferenceEvidence) -> bool:
        # Keep the verified summary from the registry's reference verification so
        # mapping uses the same bytes, with no second read of the selected anchor.
        pin = (evidence.estimate_id, evidence.manifest_sha256)
        summary = gold_by_pin.get(pin)
        if summary is None:
            loaded = load_verified_model_estimate(
                settings.medallion_dir,
                evidence.estimate_id,
                {"estimate_id": evidence.estimate_id},
            )
            if loaded is None:
                return False
            summary, histories_by_pin[pin] = loaded
        if (
            summary["k"] != evidence.k
            or tuple(summary["feature_names"]) != evidence.features
            or summary["feature_tuple_sha256"] != evidence.feature_tuple_sha256
            or summary.get("feature_policy_sha256") != feature_policy.source_sha256
            or exclusive_cutoff(date.fromisoformat(summary["as_of_date"])) != evidence.cutoff_utc
            or summary["gold_estimate_manifest_sha256"] != evidence.manifest_sha256
        ):
            return False
        gold_by_pin[pin] = summary
        return True

    registry = IdentityPolicyRegistry.load(path, verifier=verify)
    verified_policy = VerifiedIdentityPolicy(registry, gold_by_pin, histories_by_pin)

    def resolve(as_of_date: date) -> _CutoffIdentity:
        cutoff = exclusive_cutoff(as_of_date)
        epochs = {}
        for k in PAIR_KS:
            epoch = registry.resolve(k, cutoff)
            logger.debug(
                "state_identity_selected as_of_date=%s k=%d policy_id=%s digest=%s",
                as_of_date,
                k,
                epoch.policy_id if epoch else None,
                epoch.effective_digest if epoch else None,
            )
            if epoch:
                epochs[k] = epoch
        return _CutoffIdentity(
            epochs,
            {
                k: gold_by_pin[epoch.reference_estimate_id, epoch.manifest_sha256]
                for k, epoch in epochs.items()
            },
            verified_policy,
        )

    return resolve


def _identity_resolver(
    settings: Settings, feature_policy: FeaturePolicy, logger: logging.Logger
) -> Callable[[date], _CutoffIdentity] | None:
    if getattr(settings, "identity_policy_path", None) is None:
        return None
    return _load_identity_resolver(settings, feature_policy, logger)


def _require_no_policy_when_unpinned(summary: dict[str, Any], identity: _CutoffIdentity) -> None:
    if not identity.epochs and summary.get("state_identity", {}).get("policy") is not None:
        raise RuntimeError("Gold estimate has state identity policy where none is effective")


def _identity_write_options(
    identity: _CutoffIdentity, k: int, logger: logging.Logger
) -> dict[str, Any]:
    if not identity.epochs:
        return {}
    options: dict[str, Any] = {
        "state_identity_by_k": {k: lambda summary: identity.build(summary, logger)},
        "expected_state_identity_by_k": {k: identity.pin(k)},
    }
    if k in identity.epochs:
        options["state_identity_context_by_k"] = {k: (identity.epochs[k], identity.references[k])}
    return options


def _contains_database_error(exc: BaseException) -> bool:
    pending = [exc]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, psycopg.Error):
            return True
        if current.__cause__ is not None:
            pending.append(current.__cause__)
        if current.__context__ is not None:
            pending.append(current.__context__)
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)
    return False


def _error_detail(exc: Exception) -> str:
    if _contains_database_error(exc):
        return type(exc).__name__
    return f"{type(exc).__name__}: {exc}"


def _log_exception(logger: logging.Logger, message: str, exc: Exception, *args: Any) -> None:
    if _contains_database_error(exc):
        logger.error("%s error_type=%s", message % args, type(exc).__name__)
    else:
        logger.exception(message, *args)


def _code_sha256() -> str:
    root = Path(__file__).resolve().parents[2]
    sources = [
        root / "compute_regimes.py",
        root / "pyproject.toml",
        root / "uv.lock",
        *sorted((root / "src" / "regime_engine").glob("*.py")),
    ]
    digest = hashlib.sha256()
    for path in sources:
        if path.is_file():
            digest.update(path.relative_to(root).as_posix().encode("utf-8"))
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _runtime_versions() -> dict[str, str]:
    package_names = ("hmmlearn", "numpy", "pandas", "scikit-learn", "scipy", "pyarrow", "joblib")
    versions = {name.replace("-", "_"): importlib.metadata.version(name) for name in package_names}
    versions["python"] = sys.version.split()[0]
    versions["psycopg"] = importlib.metadata.version("psycopg")
    return versions


def _source_sha256(snapshot: SourceSnapshot) -> str:
    frame = snapshot.long[["timestamp_m1", "available_at_utc", "feature_name", "value"]].copy()
    frame = frame.sort_values(
        ["timestamp_m1", "feature_name", "available_at_utc"], kind="stable"
    ).reset_index(drop=True)
    frame["timestamp_m1"] = (
        pd.to_datetime(frame["timestamp_m1"], utc=True)
        .astype("datetime64[ns, UTC]")
        .astype("int64")
    )
    frame["available_at_utc"] = (
        pd.to_datetime(frame["available_at_utc"], utc=True)
        .astype("datetime64[ns, UTC]")
        .astype("int64")
    )
    frame["feature_name"] = frame["feature_name"].astype("string")
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce").astype("float64")
    row_hashes = pd.util.hash_pandas_object(frame, index=False, categorize=True).to_numpy(
        dtype="<u8", copy=False
    )
    digest = hashlib.sha256()
    digest.update(canonical_json({"columns": list(frame.columns), "rows": len(frame)}))
    digest.update(row_hashes.tobytes())
    return digest.hexdigest()


def _snapshot_run_id(source_sha256: str, as_of_date: date, source_relation: str) -> str:
    return hashlib.sha256(
        canonical_json(
            {
                "as_of_date": as_of_date.isoformat(),
                "source_relation": source_relation,
                "source_sha256": source_sha256,
                "source_vintage_mode": "retrospective_current_snapshot",
            }
        )
    ).hexdigest()


def _active_snapshot_path(settings: Settings, end_date: date | None = None) -> Path:
    primary = (
        settings.medallion_dir
        / "bronze"
        / "_metadata"
        / "regime_engine"
        / "active_source_snapshot.json"
    )
    if end_date is None:
        return primary
    historical = primary.with_name(f"active_source_snapshot_{end_date.isoformat()}.json")
    if historical.is_file():
        return historical
    if primary.is_file():
        pointer = json.loads(primary.read_text(encoding="utf-8"))
        if date.fromisoformat(pointer["as_of_date"]) > end_date:
            return historical
    return primary


def _write_active_snapshot(path: Path, metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".active_source_snapshot.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(canonical_json(metadata))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise


def _mark_active_snapshot_pass_complete(
    settings: Settings,
    snapshot_run_id: str,
    start_date: date,
    end_date: date,
    selected_k: int | None,
    logger: logging.Logger,
    partner_pending: bool = False,
) -> None:
    pointer_path = _active_snapshot_path(settings, end_date)
    if not pointer_path.is_file():
        return
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    if pointer.get("snapshot_run_id") != snapshot_run_id:
        return
    snapshot_start = date.fromisoformat(pointer.get("start_date", start_date.isoformat()))
    snapshot_end = date.fromisoformat(pointer["as_of_date"])
    if start_date > snapshot_start or end_date != snapshot_end:
        logger.warning(
            "active_source_snapshot_not_completed snapshot_run_id=%s "
            "requested_range=%s..%s snapshot_range=%s..%s",
            snapshot_run_id,
            start_date,
            end_date,
            snapshot_start,
            snapshot_end,
        )
        return
    if pointer.get("generation_status") == "started":
        expected_owner = str(selected_k) if selected_k is not None else "4+5"
        if pointer.get("generation_owner") != expected_owner:
            logger.warning(
                "active_source_snapshot_generation_owner_changed snapshot_run_id=%s",
                snapshot_run_id,
            )
            return
        if (
            pointer.get("generation_start_date") != start_date.isoformat()
            or pointer.get("generation_end_date") != end_date.isoformat()
        ):
            logger.warning(
                "active_source_snapshot_generation_range_changed snapshot_run_id=%s",
                snapshot_run_id,
            )
            return
    # A complementary pass can find a newly effective policy and leave a new
    # estimate staged. Keep the source vintage for the remaining partner.
    completed = set() if partner_pending else {int(k) for k in pointer.get("completed_ks", [])}
    completed.update((4, 5) if selected_k is None else (selected_k,))
    if completed.issuperset({4, 5}):
        pointer_path.unlink()
        logger.info("active_source_snapshot_cleared snapshot_run_id=%s", snapshot_run_id)
        return
    pointer["completed_ks"] = sorted(completed)
    pointer["generation_status"] = "completed"
    _write_active_snapshot(pointer_path, pointer)
    logger.info(
        "active_source_snapshot_pass_complete snapshot_run_id=%s completed_ks=%s",
        snapshot_run_id,
        sorted(completed),
    )


def _mark_active_snapshot_pass_failed(
    settings: Settings,
    snapshot_run_id: str,
    selected_k: int | None,
    logger: logging.Logger,
    end_date: date,
) -> None:
    pointer_path = _active_snapshot_path(settings, end_date)
    if not pointer_path.is_file():
        return
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    if pointer.get("snapshot_run_id") != snapshot_run_id:
        return
    owner = str(selected_k) if selected_k is not None else "4+5"
    if pointer.get("generation_owner") == owner:
        pointer["generation_status"] = "failed"
        _write_active_snapshot(pointer_path, pointer)
        logger.warning(
            "active_source_snapshot_pass_failed snapshot_run_id=%s generation=%s",
            snapshot_run_id,
            pointer.get("computation_generation"),
        )


def _load_or_create_backfill_snapshot(
    settings: Settings,
    requested_start_date: date,
    requested_end_date: date,
    features: tuple[str, ...],
    dry_run: bool,
    logger: logging.Logger,
) -> tuple[date, SourceSnapshot, str | None, str]:
    """Share one checksum-verified source vintage across the scheduled K4/K5 pair."""
    pointer_path = _active_snapshot_path(settings, requested_end_date)
    stale_pointer = None
    if pointer_path.is_file():
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
        snapshot_run_id = str(pointer["snapshot_run_id"])
        snapshot_date, snapshot, metadata = load_bronze_snapshot(
            settings.medallion_dir, snapshot_run_id
        )
        source_sha256 = _source_sha256(snapshot)
        if (
            source_sha256 != pointer.get("source_sha256")
            or source_sha256 != metadata.get("source_sha256")
            or snapshot_date.isoformat() != pointer.get("as_of_date")
        ):
            raise RuntimeError("Active Bronze source snapshot failed its identity check")
        if snapshot_date > requested_end_date:
            raise RuntimeError(
                "Active Bronze source snapshot is newer than the requested backfill end date"
            )
        if snapshot_date == requested_end_date:
            if "start_date" not in pointer:
                pointer["start_date"] = requested_start_date.isoformat()
                if not dry_run:
                    _write_active_snapshot(pointer_path, pointer)
            return snapshot_date, snapshot, snapshot_run_id, source_sha256
        else:
            stale_pointer = pointer
            logger.warning(
                "active_source_snapshot_is_stale snapshot_as_of_date=%s requested_end_date=%s; "
                "refreshing source to ensure the requested tail is processed",
                snapshot_date,
                requested_end_date,
            )

    cutoff = exclusive_cutoff(requested_end_date)
    source = fetch_source_snapshot(
        settings.source,
        settings.source_schema,
        settings.source_relation,
        features,
        cutoff,
    )
    source_sha256 = _source_sha256(source)
    snapshot_run_id = _snapshot_run_id(
        source_sha256, requested_end_date, f"{settings.source_schema}.{settings.source_relation}"
    )
    if not dry_run:
        write_bronze_snapshot(
            settings.medallion_dir,
            snapshot_run_id,
            requested_end_date,
            source,
            source_sha256,
        )
        if stale_pointer is not None:
            previous_date = stale_pointer["as_of_date"]
            historical = pointer_path.with_name(f"active_source_snapshot_{previous_date}.json")
            os.replace(pointer_path, historical)
        _write_active_snapshot(
            pointer_path,
            {
                "snapshot_run_id": snapshot_run_id,
                "as_of_date": requested_end_date.isoformat(),
                "start_date": requested_start_date.isoformat(),
                "completed_ks": [],
                "source_sha256": source_sha256,
            },
        )
    return requested_end_date, source, snapshot_run_id if not dry_run else None, source_sha256


def _estimate_id(
    k: int,
    as_of_date: date,
    source_sha256: str,
    feature_tuple_sha256: str,
    policy_sha256: str,
    code_sha256: str,
    model_config_sha256: str,
    runtime_versions: dict[str, str],
    computation_generation: str | None = None,
    identity_digests: list[str | None] | None = None,
) -> str:
    identity = {
        "k": k,
        "as_of_date": as_of_date.isoformat(),
        "source_sha256": source_sha256,
        "feature_tuple_sha256": feature_tuple_sha256,
        "policy_sha256": policy_sha256,
        "code_sha256": code_sha256,
        "model_config_sha256": model_config_sha256,
        "runtime_versions": runtime_versions,
    }
    if computation_generation is not None:
        identity["computation_generation"] = computation_generation
    if identity_digests is not None:
        identity[IDENTITY_PAIR_KEY] = identity_digests
    return hashlib.sha256(canonical_json(identity)).hexdigest()


def _estimate_ids_for_date(
    as_of_date: date,
    source_sha_by_k: dict[int, str],
    selected_ks: tuple[int, ...],
    policy: FeaturePolicy,
    code_sha: str,
    config_sha: str,
    runtime_versions: dict[str, str],
    computation_generation: str | None = None,
    identity_digests: list[str | None] | None = None,
) -> dict[int, str]:
    return {
        k: _estimate_id(
            k,
            as_of_date,
            source_sha_by_k[k],
            policy.feature_sets[k].feature_tuple_sha256,
            policy.source_sha256,
            code_sha,
            config_sha,
            runtime_versions,
            computation_generation,
            identity_digests,
        )
        for k in selected_ks
    }


def _feature_source_snapshots(
    snapshot: SourceSnapshot,
    feature_policy: FeaturePolicy,
    ks: tuple[int, ...],
) -> dict[int, SourceSnapshot]:
    result: dict[int, SourceSnapshot] = {}
    for k in ks:
        selected = snapshot.long.loc[
            snapshot.long["feature_name"].isin(feature_policy.feature_sets[k].features)
        ].reset_index(drop=True)
        latest = (
            selected["available_at_utc"].max().to_pydatetime()
            if not selected.empty
            else snapshot.latest_available_at
        )
        result[k] = SourceSnapshot(
            long=selected,
            cutoff_exclusive=snapshot.cutoff_exclusive,
            fetched_rows=len(selected),
            latest_available_at=latest,
        )
    return result


def _check_source_freshness(
    latest_available: datetime,
    cutoff: datetime,
    max_age_days: int,
    allow_stale: bool,
    k: int,
) -> float:
    age_days = max(0.0, (cutoff - latest_available).total_seconds() / 86400)
    if age_days > max_age_days and not allow_stale:
        raise RuntimeError(
            f"K={k} macro feature data is stale: newest complete available_at is "
            f"{latest_available.isoformat()} ({age_days:.1f} days before cutoff); "
            "refresh macro_loader or pass --allow-stale-source for an intentional backfill"
        )
    return age_days


def _run_one_date(
    settings: Settings,
    raw_source: SourceSnapshot,
    as_of_date: date,
    cpus: int,
    selected_k: int | None,
    dry_run: bool,
    allow_stale_source: bool,
    policy: FeaturePolicy,
    code_sha: str,
    runtime_versions: dict[str, str],
    model_config: dict[str, Any],
    logger: logging.Logger,
    published_estimate_ids: set[str] | None = None,
    bronze_snapshot_run_id: str | None = None,
    bronze_source_sha256: str | None = None,
    force_refit: bool = False,
    computation_generation: str | None = None,
    cutoff_identity: _CutoffIdentity | None = None,
    before_work: Callable[[], None] | None = None,
) -> dict[str, Any]:
    cutoff = exclusive_cutoff(as_of_date)
    snapshot = snapshot_as_of(raw_source, cutoff)
    run_source_sha = _source_sha256(snapshot)
    config_sha = content_sha256(model_config)
    selected_ks = (selected_k,) if selected_k else (4, 5)
    required_ks = (4, 5)
    feature_snapshots = _feature_source_snapshots(snapshot, policy, required_ks)
    source_sha_by_k = {k: _source_sha256(item) for k, item in feature_snapshots.items()}
    shared_estimate_source_hashes = {k: run_source_sha for k in required_ks}
    cutoff_identity = cutoff_identity or _CutoffIdentity({}, {})
    identity_digests = cutoff_identity.digests
    run_identity = {
        "as_of_date": as_of_date.isoformat(),
        "source_sha256": run_source_sha,
        "code_sha256": code_sha,
        "policy_sha256": policy.source_sha256,
        "model_config_sha256": config_sha,
        "runtime_versions": runtime_versions,
        "required_ks": required_ks,
        "computation_generation": computation_generation,
    }
    if identity_digests is not None:
        run_identity[IDENTITY_PAIR_KEY] = identity_digests
    run_id = hashlib.sha256(canonical_json(run_identity)).hexdigest()
    lineage = {
        "source_vintage_mode": "retrospective_current_snapshot",
        "source_vintage_note": (
            "macro_loader exposes one current value per observation; historical revisions "
            "and actual release timestamps are unavailable. available_at_utc is generated "
            "from the next weekday, so estimates are retrospective, not true historical PIT."
        ),
        "feature_policy_source_evaluation_id": policy.source_evaluation_id,
        "source_sha256": run_source_sha,
        "source_sha256_by_k": {str(k): value for k, value in source_sha_by_k.items()},
        "training_start_date": getattr(
            settings, "training_start_date", date(2006, 1, 1)
        ).isoformat(),
        "model_config": model_config,
        "code_sha256": code_sha,
        "model_config_sha256": config_sha,
        "requested_cpus": cpus,
        "parallel_workers": min(max(1, cpus), len(model_config.get("seeds", []))),
        "python_version": runtime_versions["python"],
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
        "scipy_version": scipy.__version__,
        "hmmlearn_version": hmmlearn.__version__,
        "runtime_versions": runtime_versions,
        "computation_generation": computation_generation,
    }
    estimate_ids = _estimate_ids_for_date(
        as_of_date,
        shared_estimate_source_hashes,
        required_ks,
        policy,
        code_sha,
        config_sha,
        runtime_versions,
        computation_generation,
        identity_digests,
    )
    lineage.update(
        {
            "bronze_snapshot_run_id": bronze_snapshot_run_id,
            "bronze_source_snapshot_sha256": bronze_source_sha256,
            "estimate_ids": {str(k): value for k, value in estimate_ids.items()},
            "feature_policy_sha256": policy.source_sha256,
            "feature_tuple_sha256_by_k": {
                str(k): policy.feature_sets[k].feature_tuple_sha256 for k in required_ks
            },
        }
    )
    if identity_digests is not None:
        lineage[IDENTITY_PAIR_KEY] = identity_digests
    fit_lineage = dict(lineage)

    prior_published = False
    prior_partial = False
    prior = None
    prior_lineage: dict[str, Any] = {}
    if not dry_run:
        prior_path = (
            settings.medallion_dir
            / "gold"
            / "_metadata"
            / "regime_engine"
            / f"run_id={run_id}"
            / "run.json"
        )
        if prior_path.is_file():
            prior = json.loads(prior_path.read_text(encoding="utf-8"))
            prior_lineage = prior.get("lineage") if isinstance(prior, dict) else None
            if (
                not isinstance(prior_lineage, dict)
                or prior.get("run_id") != run_id
                or prior.get("as_of_date") != as_of_date.isoformat()
                or prior.get("estimate_ids") != lineage["estimate_ids"]
                or (prior.get("source_sha256") or prior_lineage.get("source_sha256"))
                != run_source_sha
                or prior_lineage.get("source_sha256", run_source_sha) != run_source_sha
                or prior_lineage.get("computation_generation") != computation_generation
            ):
                raise RuntimeError(f"Run {run_id} has inconsistent existing lineage")
            _validate_existing_declarations(prior, lineage)
            prior_published = prior.get("status") == "published" and set(
                prior.get("completed_ks", [])
            ) == {4, 5}
            prior_partial = prior.get("status") == "partial"

    def load_current_estimate(k: int) -> tuple[dict[str, Any], pd.DataFrame] | None:
        identity = {
            "estimate_id": estimate_ids[k],
            "as_of_date": as_of_date.isoformat(),
            "k": k,
            "feature_tuple_sha256": policy.feature_sets[k].feature_tuple_sha256,
            "feature_policy_sha256": policy.source_sha256,
            "source_sha256": run_source_sha,
            "model_config_sha256": config_sha,
            "computation_generation": computation_generation,
            IDENTITY_PAIR_KEY: identity_digests,
        }
        loaded = load_existing_estimate(
            settings.medallion_dir,
            estimate_ids[k],
            identity,
            legacy_summary_source_sha256=source_sha_by_k[k],
            **cutoff_identity.load_options(k),
        )
        if loaded is not None:
            stored_code = loaded[0].get("code_sha256")
            if stored_code is None:
                if (
                    dry_run
                    or prior is None
                    or (prior.get("code_sha256") or prior_lineage.get("code_sha256")) != code_sha
                ):
                    raise RuntimeError(
                        f"Gold estimate {estimate_ids[k]} lacks verified code lineage"
                    )
            elif stored_code != code_sha:
                raise RuntimeError(f"Gold estimate {estimate_ids[k]} has inconsistent code_sha256")
            _require_no_policy_when_unpinned(loaded[0], cutoff_identity)
        return loaded

    if not dry_run and prior_path.is_file():
        declared_completed = prior.get("completed_ks", [])
        if (
            not isinstance(declared_completed, list)
            or any(type(k) is not int or k not in required_ks for k in declared_completed)
            or len(declared_completed) != len(set(declared_completed))
        ):
            raise RuntimeError(f"Run {run_id} has invalid completion metadata")
        if not prior_published:
            unknown_hashes = {
                key
                for container in (prior, prior_lineage)
                for key, value in container.items()
                if key.endswith("_sha256") and value is not None and key not in lineage
            }
            if unknown_hashes and not declared_completed:
                raise RuntimeError("Existing run has unverifiable hash declarations")
            for k in declared_completed:
                cached = load_current_estimate(k)
                if cached is None:
                    raise RuntimeError(f"Run {run_id} is missing completed K={k} Gold")
                if (
                    "model_config" in cached[0]
                    and content_sha256(cached[0]["model_config"]) != config_sha
                ):
                    raise RuntimeError(f"Run {run_id} has inconsistent K={k} model_config")
                for container in (prior, prior_lineage):
                    for key, value in container.items():
                        if key.endswith("_sha256") and key != "source_sha256" and value is not None:
                            if key == "code_sha256" and cached[0].get(key) is None:
                                continue
                            if key not in cached[0] or cached[0][key] != value:
                                raise RuntimeError(f"Existing run has inconsistent {key}")
            catalog_path = prior_path.with_name("manifest.parquet")
            if (
                declared_completed
                and set(declared_completed) != set(required_ks)
                and catalog_path.is_file()
            ):
                _verify_legacy_run_catalog(
                    settings.medallion_dir,
                    run_id,
                    as_of_date,
                    estimate_ids,
                    run_source_sha,
                    lineage,
                    pd.read_parquet(catalog_path),
                    {
                        k: (epoch, cutoff_identity.references[k])
                        for k, epoch in cutoff_identity.epochs.items()
                    },
                )
        if (
            prior_partial
            and isinstance(settings.destination, DatabaseSettings)
            and all(
                (
                    settings.medallion_dir
                    / "gold"
                    / "_metadata"
                    / "regime_engine"
                    / f"estimate_id={estimate_ids[k]}"
                    / "manifest.parquet"
                ).is_file()
                for k in required_ks
            )
        ):
            prior_published = _recover_partial_annotated_run(settings, as_of_date, cutoff_identity)
        current_lineage = lineage
        lineage = {**current_lineage, **prior_lineage}
        for key in ("feature_tuple_sha256_by_k", "source_sha256_by_k"):
            if key in prior_lineage:
                lineage[key] = {**current_lineage[key], **prior_lineage[key]}

    if before_work is not None:
        before_work()

    published_gold: dict[int, tuple[dict[str, Any], pd.DataFrame]] = {}
    if not dry_run and published_estimate_ids is not None:
        pair_ids = {estimate_ids[k] for k in required_ks}
        published_pair_ids = pair_ids & published_estimate_ids
        if published_pair_ids and published_pair_ids != pair_ids:
            raise RuntimeError(
                f"PostgreSQL contains only one member of the K4/K5 pair for {as_of_date}"
            )
        for k in required_ks:
            if estimate_ids[k] not in published_estimate_ids:
                break
            cached = load_current_estimate(k)
            if cached is None:
                raise RuntimeError(
                    f"PostgreSQL contains published estimate {estimate_ids[k]} but its "
                    "verified Gold artifact is missing; preserving existing artifacts"
                )
            published_gold[k] = cached
    if len(published_gold) == len(required_ks):
        if prior_published:
            from .publisher import _validate_run_hashes

            _validate_run_hashes(prior, [published_gold[k][0] for k in required_ks])
        publish_models(
            settings.destination,
            settings.destination_schema,
            as_of_date,
            published_gold,
            **cutoff_identity.publish_options(settings.medallion_dir),
        )
        for k in required_ks:
            _register_pinned_estimate(settings.medallion_dir, run_id, published_gold[k][0])
        write_publication_receipt(
            settings.medallion_dir,
            run_id,
            {
                "status": "published",
                "as_of_date": as_of_date.isoformat(),
                "estimate_ids": {str(k): estimate_ids[k] for k in required_ks},
                "rows_per_table": {str(k): 1 for k in required_ks},
                "reconciled_from_database_and_gold": True,
            },
        )
        write_run_status(
            settings.medallion_dir,
            run_id,
            as_of_date,
            required_ks,
            list(required_ks),
            "published",
            {},
            lineage,
            preserve_declarations=True,
        )
        logger.info(
            "point_in_time_already_published_and_gold_verified "
            "as_of_date=%s ks=%s; fitting skipped",
            as_of_date,
            selected_ks,
        )
        return {
            "as_of_date": as_of_date.isoformat(),
            "run_id": run_id,
            "source_sha256": run_source_sha,
            "models": {
                str(k): {"estimate_id": estimate_ids[k], "already_published": True}
                for k in required_ks
            },
            "failures": {},
            "published": True,
            "already_published": True,
            "dry_run": dry_run,
            "cache_hits": len(required_ks),
        }
    completed: dict[int, tuple[dict[str, Any], pd.DataFrame]] = {}
    failures: dict[int, str] = {}
    cache_hits = 0

    for k in selected_ks:
        feature_set = policy.feature_sets[k]
        try:
            values, available = pivot_complete_features(snapshot, feature_set.features)
            training_start_date = getattr(settings, "training_start_date", date(2006, 1, 1))
            training_start = pd.Timestamp(training_start_date, tz="UTC")
            eligible = values.index >= training_start
            values = values.loc[eligible]
            available = available.reindex(values.index)
            stale_age = _check_source_freshness(
                available.max().to_pydatetime(),
                cutoff,
                settings.max_source_age_days,
                allow_stale_source,
                k,
            )
            if stale_age > settings.max_source_age_days:
                logger.warning(
                    "point_in_time_source_stale as_of_date=%s k=%d stale_days=%.1f "
                    "estimate_uses_only_available_at_eligible_rows=true",
                    as_of_date,
                    k,
                    stale_age,
                )
            logger.info(
                "point_in_time_input_ready as_of_date=%s k=%d rows=%d first=%s last=%s "
                "latest_available_at=%s stale_days=%.1f",
                as_of_date,
                k,
                len(values),
                values.index.min().isoformat(),
                values.index.max().isoformat(),
                available.max().isoformat(),
                stale_age,
            )
            if len(values) < 504:
                raise ValueError(
                    f"Only {len(values)} complete observations are available; 504 are required"
                )
            cached = None if dry_run or force_refit else load_current_estimate(k)
            if cached:
                summary, states = cached
                completed[k] = (summary, states)
                cache_hits += 1
                _register_pinned_estimate(settings.medallion_dir, run_id, summary)
                logger.info(
                    "estimate_resumed as_of_date=%s k=%d estimate_id=%s rows=%d",
                    as_of_date,
                    k,
                    estimate_ids[k],
                    len(states),
                )
                continue

            if prior_published:
                raise RuntimeError(
                    f"Previously published Gold estimate is missing: {estimate_ids[k]}"
                )

            if not dry_run:
                clear_uncommitted_estimate(settings.medallion_dir, estimate_ids[k])
            result = fit_model(k, values, available, cpus=cpus)
            states = state_frame(result)
            model_artifacts = {
                k: (
                    feature_set.model_id,
                    feature_set.features,
                    feature_set.feature_tuple_sha256,
                    result,
                )
            }
            if dry_run:
                summary = {
                    "estimate_id": estimate_ids[k],
                    "latest_selected_state": int(result.filtered_probabilities[-1].argmax()),
                    "latest_confidence": float(result.filtered_probabilities[-1].max()),
                    "train_log_likelihood_per_observation": (
                        result.train_log_likelihood / len(values)
                    ),
                }
            else:
                _, summaries = write_medallion(
                    settings.medallion_dir,
                    run_id,
                    as_of_date,
                    snapshot,
                    policy.source_sha256,
                    run_source_sha,
                    code_sha,
                    estimate_ids,
                    fit_lineage,
                    model_artifacts,
                    persist_bronze=False,
                    run_metadata_lineage=lineage,
                    catalog_state_identity_context_by_k={
                        key: (epoch, cutoff_identity.references[key])
                        for key, epoch in cutoff_identity.epochs.items()
                    },
                    **_identity_write_options(cutoff_identity, k, logger),
                )
                summary = summaries[k]
            completed[k] = (summary, states)
            logger.info(
                "point_in_time_model_complete as_of_date=%s k=%d estimate_id=%s rows=%d "
                "winner_seed=%d train_log_likelihood_per_observation=%.8f fit_seconds=%.1f",
                as_of_date,
                k,
                estimate_ids[k],
                len(values),
                result.winner_seed,
                result.train_log_likelihood / len(values),
                result.runtime_seconds,
            )
            for seed_result in result.seed_results:
                logger.debug(
                    "seed_result as_of_date=%s k=%d details=%s",
                    as_of_date,
                    k,
                    json.dumps(seed_result, sort_keys=True),
                )
        except Exception as exc:
            failures[k] = _error_detail(exc)
            _log_exception(
                logger, "point_in_time_model_failed as_of_date=%s k=%d", exc, as_of_date, k
            )

    pending_ks: list[int] = []
    if not dry_run:
        for k in required_ks:
            if k in completed or k in failures:
                continue
            try:
                cached = load_current_estimate(k)
                if cached is None:
                    if prior_published:
                        raise RuntimeError(
                            f"Previously published Gold estimate is missing: {estimate_ids[k]}"
                        )
                    pending_ks.append(k)
                    continue
                completed[k] = cached
                cache_hits += 1
                _register_pinned_estimate(settings.medallion_dir, run_id, cached[0])
                logger.info(
                    "partner_estimate_resumed as_of_date=%s k=%d estimate_id=%s",
                    as_of_date,
                    k,
                    estimate_ids[k],
                )
            except Exception as exc:
                failures[k] = _error_detail(exc)
                _log_exception(
                    logger, "partner_estimate_invalid as_of_date=%s k=%d", exc, as_of_date, k
                )

    if failures:
        status = "partial"
    elif len(completed) == len(required_ks):
        status = "gold_complete"
    else:
        status = "awaiting_partner"
        logger.info(
            "point_in_time_waiting_for_partner as_of_date=%s completed_ks=%s pending_ks=%s",
            as_of_date,
            sorted(completed),
            pending_ks,
        )
    if (
        prior_partial
        and not prior_published
        and not failures
        and set(completed) == set(required_ks)
        and isinstance(settings.destination, DatabaseSettings)
    ):
        from .publisher import (
            _validate_run_hashes,
            _validate_run_pair_metadata,
            read_published_pair,
            verify_annotated_published_pair,
        )

        summaries = [completed[k][0] for k in required_ks]
        _validate_run_hashes(prior, summaries)
        if not _validate_run_pair_metadata(prior, prior_lineage, summaries):
            raise RuntimeError(f"Run {run_id} has inconsistent paired identity lineage")
        rows = read_published_pair(
            settings.destination,
            settings.destination_schema,
            as_of_date,
            application_name="regime-engine-partial-publication-check",
        )
        verify_annotated_published_pair(
            rows, as_of_date, settings.medallion_dir, cutoff_identity.verified_policy
        )
    if not dry_run and not prior_published:
        write_run_status(
            settings.medallion_dir,
            run_id,
            as_of_date,
            required_ks,
            sorted(completed),
            status,
            failures,
            lineage,
            preserve_declarations=True,
        )

    published = False
    if not dry_run and not failures and set(completed) == set(required_ks):
        try:
            verified_completed: dict[int, tuple[dict[str, Any], pd.DataFrame]] = {}
            for k in required_ks:
                verified = load_current_estimate(k)
                if verified is None:
                    raise RuntimeError(
                        f"Gold estimate {estimate_ids[k]} failed verification before publication"
                    )
                verified_completed[k] = verified
            completed = verified_completed
            if prior_published:
                from .publisher import _validate_run_hashes

                _validate_run_hashes(prior, [completed[k][0] for k in required_ks])
            publish_models(
                settings.destination,
                settings.destination_schema,
                as_of_date,
                completed,
                **cutoff_identity.publish_options(settings.medallion_dir),
            )
            published = True
            receipt = {
                "status": "published",
                "as_of_date": as_of_date.isoformat(),
                "estimate_ids": {str(k): estimate_ids[k] for k in required_ks},
                "rows_per_table": {str(k): 1 for k in required_ks},
            }
            write_publication_receipt(settings.medallion_dir, run_id, receipt)
            write_run_status(
                settings.medallion_dir,
                run_id,
                as_of_date,
                required_ks,
                sorted(completed),
                "published",
                {},
                lineage,
                preserve_declarations=True,
            )
            logger.info(
                "point_in_time_publish_complete as_of_date=%s ks=%s",
                as_of_date,
                required_ks,
            )
        except Exception as exc:
            if not prior_published or published:
                write_publication_receipt(
                    settings.medallion_dir,
                    run_id,
                    {"status": "publication_failed", "error": _error_detail(exc)},
                )
                write_run_status(
                    settings.medallion_dir,
                    run_id,
                    as_of_date,
                    required_ks,
                    sorted(completed),
                    "publication_failed",
                    {"database": _error_detail(exc)},
                    lineage,
                    preserve_declarations=True,
                )
            raise

    return {
        "as_of_date": as_of_date.isoformat(),
        "run_id": run_id,
        "source_sha256": run_source_sha,
        "source_sha256_by_k": {str(k): value for k, value in source_sha_by_k.items()},
        "models": {
            str(k): {
                "estimate_id": estimate_ids[k],
                "rows": len(completed[k][1]),
                "latest_selected_state": completed[k][0].get("latest_selected_state"),
                "latest_confidence": completed[k][0].get("latest_confidence"),
            }
            for k in completed
        },
        "failures": {str(k): message for k, message in failures.items()},
        "pending_ks": pending_ks,
        "published": published,
        "already_published": False,
        "dry_run": dry_run,
        "cache_hits": cache_hits,
        "computation_generation": computation_generation,
    }


def _run_compute_locked(
    settings: Settings,
    as_of_date: date,
    cpus: int,
    selected_k: int | None = None,
    dry_run: bool = False,
    allow_stale_source: bool = False,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    logger = logger or logging.getLogger("regime_engine")
    validate_closed_tuesday(as_of_date)
    policy = load_feature_policy(settings.policy_path)
    resolve_identity = _identity_resolver(settings, policy, logger)
    cutoff_identity = resolve_identity(as_of_date) if resolve_identity else None
    required_ks = (4, 5)
    latest_cutoff = exclusive_cutoff(as_of_date)
    feature_union = tuple(
        dict.fromkeys(name for k in required_ks for name in policy.feature_sets[k].features)
    )
    source = fetch_source_snapshot(
        settings.source,
        settings.source_schema,
        settings.source_relation,
        feature_union,
        latest_cutoff,
    )
    source_sha256 = _source_sha256(source)
    bronze_run_id = _snapshot_run_id(
        source_sha256, as_of_date, f"{settings.source_schema}.{settings.source_relation}"
    )

    def persist_snapshot() -> None:
        write_bronze_snapshot(
            settings.medallion_dir, bronze_run_id, as_of_date, source, source_sha256
        )

    code_sha = _code_sha256()
    versions = _runtime_versions()
    model_config = _effective_model_configuration(settings)
    published_ids: set[str] = set()
    return _run_one_date(
        settings,
        source,
        as_of_date,
        cpus,
        selected_k,
        dry_run,
        allow_stale_source,
        policy,
        code_sha,
        versions,
        model_config,
        logger,
        published_ids,
        bronze_snapshot_run_id=bronze_run_id,
        bronze_source_sha256=source_sha256,
        cutoff_identity=cutoff_identity,
        before_work=None if dry_run else persist_snapshot,
    )


def _effective_model_configuration(settings: Settings) -> dict[str, Any]:
    config = model_configuration()
    config["training_start_date"] = getattr(
        settings, "training_start_date", date(2006, 1, 1)
    ).isoformat()
    return config


def compare_estimates(
    settings: Settings,
    current_estimate_id: str,
    reference_estimate_id: str,
) -> dict[str, Any]:
    """Compare states from two checksum-verified Gold estimates without fitting or publishing."""
    from .state_matching import compare_summaries

    loaded: dict[str, dict[str, Any]] = {}
    for estimate_id in (current_estimate_id, reference_estimate_id):
        estimate = load_verified_model_estimate(
            settings.medallion_dir, estimate_id, {"estimate_id": estimate_id}
        )
        if estimate is None:
            raise FileNotFoundError(f"Verified Gold estimate is missing: {estimate_id}")
        loaded[estimate_id] = estimate[0]
    return compare_summaries(loaded[current_estimate_id], loaded[reference_estimate_id])


def run_compute(
    settings: Settings,
    as_of_date: date,
    cpus: int,
    selected_k: int | None = None,
    dry_run: bool = False,
    allow_stale_source: bool = False,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    logger = logger or logging.getLogger("regime_engine")
    with compute_lock(settings.medallion_dir):
        return _run_compute_locked(
            settings,
            as_of_date,
            cpus,
            selected_k,
            dry_run,
            allow_stale_source,
            logger,
        )


def retry_publication(
    settings: Settings, run_id: str, logger: logging.Logger | None = None
) -> dict[str, Any]:
    logger = logger or logging.getLogger("regime_engine")
    run_path = (
        settings.medallion_dir
        / "gold"
        / "_metadata"
        / "regime_engine"
        / f"run_id={run_id}"
        / "run.json"
    )
    selected_ks = (4, 5)
    with compute_lock(settings.medallion_dir):
        run_metadata = json.loads(run_path.read_text(encoding="utf-8"))
        as_of_date = date.fromisoformat(run_metadata["as_of_date"])
        validate_closed_tuesday(as_of_date)
        expected_ids = run_metadata.get("estimate_ids", {})
        if (
            run_metadata.get("run_id") != run_id
            or set(expected_ids) != {str(k) for k in selected_ks}
            or len(set(expected_ids.values())) != len(selected_ks)
        ):
            raise RuntimeError(f"Run {run_id} has no exact K4/K5 estimate identity")
        lineage = dict(run_metadata.get("lineage", {}))
        source_sha256 = run_metadata.get("source_sha256")
        if (
            not source_sha256
            or lineage.get("source_sha256", source_sha256) != source_sha256
            or lineage.get("estimate_ids", expected_ids) != expected_ids
        ):
            raise RuntimeError(f"Run {run_id} has inconsistent source or estimate lineage")
        lineage.update(source_sha256=source_sha256, estimate_ids=expected_ids)
        cutoff_identity = _CutoffIdentity({}, {})
        if getattr(settings, "identity_policy_path", None) is not None:
            feature_policy = load_feature_policy(settings.policy_path)
            cutoff_identity = _load_identity_resolver(settings, feature_policy, logger)(as_of_date)
        if lineage.get(IDENTITY_PAIR_KEY) != cutoff_identity.digests:
            raise RuntimeError(f"Run {run_id} does not match the effective state identity policies")

        def load_pair() -> dict[int, tuple[dict[str, Any], pd.DataFrame]]:
            models = {}
            for k in selected_ks:
                estimate_id = expected_ids[str(k)]
                identity = {
                    "estimate_id": estimate_id,
                    "as_of_date": as_of_date.isoformat(),
                    "k": k,
                    "source_sha256": source_sha256,
                    "feature_tuple_sha256": lineage.get("feature_tuple_sha256_by_k", {}).get(
                        str(k)
                    ),
                    "feature_policy_sha256": lineage.get("feature_policy_sha256"),
                    "model_config_sha256": lineage.get("model_config_sha256"),
                    "computation_generation": lineage.get("computation_generation"),
                    IDENTITY_PAIR_KEY: cutoff_identity.digests,
                }
                required_identity = {
                    key: value for key, value in identity.items() if value is not None
                }
                if "computation_generation" in lineage:
                    required_identity["computation_generation"] = lineage["computation_generation"]
                loaded = load_existing_estimate(
                    settings.medallion_dir,
                    estimate_id,
                    required_identity,
                    legacy_summary_source_sha256=lineage.get("source_sha256_by_k", {}).get(str(k)),
                    **cutoff_identity.load_options(k),
                )
                if loaded is None:
                    raise RuntimeError(f"Gold estimate {estimate_id} is missing")
                _require_no_policy_when_unpinned(loaded[0], cutoff_identity)
                if "estimate_ids" in loaded[0] and loaded[0]["estimate_ids"] != expected_ids:
                    raise RuntimeError(f"Gold estimate {estimate_id} has inconsistent partner IDs")
                models[k] = loaded
            return models

        models = load_pair()
        from .publisher import _validate_run_hashes, _validate_run_pair_metadata

        _validate_run_hashes(run_metadata, [models[k][0] for k in selected_ks])
        if not _validate_run_pair_metadata(
            run_metadata, lineage, [models[k][0] for k in selected_ks]
        ):
            raise RuntimeError(f"Run {run_id} has inconsistent paired identity lineage")
        _validate_matching_run_candidates(
            settings.medallion_dir,
            as_of_date,
            expected_ids,
            [models[k][0] for k in selected_ks],
            cutoff_identity.digests,
            run_id,
        )
        completed_ks = run_metadata.get("completed_ks", list(selected_ks))
        if (
            not isinstance(completed_ks, list)
            or any(type(k) is not int or k not in selected_ks for k in completed_ks)
            or len(completed_ks) != len(set(completed_ks))
        ):
            raise RuntimeError(f"Run {run_id} has invalid completion metadata")
        from .publisher import _selected_publication_receipts

        target_pair = (expected_ids["4"], expected_ids["5"])
        _selected_publication_receipts(
            settings.medallion_dir, {target_pair: as_of_date.isoformat()}
        )
        # Catalog repair reuses verified manifests. It cannot convert an
        # estimate whose digest may already be pinned by another publication.
        if isinstance(settings.destination, DatabaseSettings):
            from .publisher import (
                PublishedIntegrityError,
                _prospective_context,
                _verify_published_models,
                read_published_pair,
                verify_annotated_published_pair,
            )

            rows = read_published_pair(
                settings.destination,
                settings.destination_schema,
                as_of_date,
                application_name="regime-engine-retry-check",
            )
            active_ids = {}
            for k, (payload, _) in rows.items():
                match = re.search(
                    r"estimate_id=([^/]+)", str(payload.get("gold_estimate_manifest_path"))
                )
                if match is not None:
                    active_ids[str(k)] = match.group(1)
            if set(active_ids) == {"4", "5"}:
                active_pair = (active_ids["4"], active_ids["5"])
                if active_pair != target_pair:
                    _selected_publication_receipts(
                        settings.medallion_dir, {active_pair: as_of_date.isoformat()}
                    )
            recovery_run = (
                run_metadata
                if set(completed_ks) != set(selected_ks) and active_ids == expected_ids
                else None
            )
            annotated = verify_annotated_published_pair(
                rows,
                as_of_date,
                settings.medallion_dir,
                cutoff_identity.verified_policy,
                recovery_run=recovery_run,
            )
            if not annotated and set(active_ids) == {"4", "5"}:
                policy = cutoff_identity.verified_policy
                contexts = {}
                for k, (payload, _) in rows.items():
                    if payload.get("state_identity") is not None and policy is None:
                        raise PublishedIntegrityError("Published prospective policy is unavailable")
                    if policy is not None:
                        context = _prospective_context(payload, k, policy)
                        if context is not None:
                            contexts[k] = context
                if (
                    _verify_published_models(
                        rows,
                        as_of_date,
                        settings.medallion_dir,
                        {},
                        contexts,
                        policy,
                        recovery_run=recovery_run,
                    )
                    is None
                ):
                    raise PublishedIntegrityError("Published pair does not match verified Gold")
        _reconcile_pinned_run_catalog(settings.medallion_dir, run_id, models)
        if set(completed_ks) != set(selected_ks):
            write_run_status(
                settings.medallion_dir,
                run_id,
                as_of_date,
                selected_ks,
                list(selected_ks),
                "gold_complete",
                {},
                lineage,
                preserve_previous=True,
                preserve_declarations=True,
            )
        publish_models(
            settings.destination,
            settings.destination_schema,
            as_of_date,
            models,
            **cutoff_identity.publish_options(settings.medallion_dir),
        )
        write_publication_receipt(
            settings.medallion_dir,
            run_id,
            {
                "status": "published",
                "as_of_date": as_of_date.isoformat(),
                "estimate_ids": {str(k): models[k][0]["estimate_id"] for k in selected_ks},
                "rows_per_table": {str(k): 1 for k in selected_ks},
                "retried_from_gold": True,
            },
            preserve_previous=True,
        )
        write_run_status(
            settings.medallion_dir,
            run_id,
            as_of_date,
            selected_ks,
            list(selected_ks),
            "published",
            {},
            lineage,
            preserve_previous=True,
            preserve_declarations=True,
        )
    logger.info("publication_retry_complete run_id=%s ks=%s", run_id, selected_ks)
    return {
        "run_id": run_id,
        "as_of_date": as_of_date.isoformat(),
        "published": True,
        "retried_from_gold": True,
        "models": {str(k): {"estimate_id": models[k][0]["estimate_id"]} for k in selected_ks},
    }


def _repair_published_run_metadata(
    settings: Settings, as_of_date: date, cutoff_identity: _CutoffIdentity
) -> None:
    """Verify and repair metadata for the pair currently published in PostgreSQL."""
    from .publisher import (
        _annotated_pair,
        _selected_publication_receipts,
        _verify_published_models,
        _verify_published_payload,
        make_records,
        read_published_pair,
        verify_annotated_published_pair,
    )

    catalog = settings.medallion_dir / "gold" / "_metadata" / "regime_engine"
    rows = read_published_pair(
        settings.destination,
        settings.destination_schema,
        as_of_date,
        application_name="regime-engine-receipt-repair",
    )
    if set(rows) != {4, 5} or rows[4][1] != rows[5][1]:
        raise RuntimeError("Published pair changed during receipt reconciliation")
    annotated = _annotated_pair(rows)
    verify_annotated_published_pair(
        rows, as_of_date, settings.medallion_dir, cutoff_identity.verified_policy
    )
    options = cutoff_identity.publish_options()
    try:
        verified = _verify_published_models(
            rows,
            as_of_date,
            settings.medallion_dir,
            options.get("expected_state_identity_by_k", {}),
            options.get("state_identity_context_by_k", {}),
            cutoff_identity.verified_policy,
        )
    except ValueError as exc:
        raise RuntimeError("Published pair changed during receipt reconciliation") from exc
    if verified is None:
        raise RuntimeError("Published pair changed during receipt reconciliation")
    active_ids = {}
    for k, (payload, _) in rows.items():
        match = re.search(r"estimate_id=([^/]+)", str(payload.get("gold_estimate_manifest_path")))
        if match is None:
            raise RuntimeError("Published pair has invalid Gold reference during reconciliation")
        active_ids[str(k)] = match.group(1)
    _selected_publication_receipts(
        settings.medallion_dir,
        {(active_ids["4"], active_ids["5"]): as_of_date.isoformat()},
    )
    if annotated:
        for path in catalog.glob("run_id=*/run.json"):
            try:
                candidate = json.loads(path.read_text(encoding="utf-8"))
            except OSError, ValueError:
                continue
            if (
                isinstance(candidate, dict)
                and candidate.get("as_of_date") == as_of_date.isoformat()
                and candidate.get("estimate_ids") == active_ids
                and candidate.get("status") == "partial"
                and isinstance(candidate.get("completed_ks"), list)
                and set(candidate["completed_ks"]) < set(PAIR_KS)
            ):
                if not _recover_partial_annotated_run(settings, as_of_date, cutoff_identity):
                    raise RuntimeError("Published pair changed during partial recovery")
                break
    matched_active = False
    for path in catalog.glob("run_id=*/run.json"):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if not isinstance(record, dict) or record.get("as_of_date") != as_of_date.isoformat():
            continue
        ids = record.get("estimate_ids")
        if not isinstance(ids, dict) or set(ids) != {"4", "5"}:
            continue

        if ids != active_ids:
            continue
        matched_active = True

        lineage = record.get("lineage")
        run_id = path.parent.name.removeprefix("run_id=")
        if (
            record.get("run_id") != run_id
            or not isinstance(lineage, dict)
            or len(set(ids.values())) != 2
            or lineage.get("estimate_ids", ids) != ids
            or lineage.get(IDENTITY_PAIR_KEY) != cutoff_identity.digests
            or set(record.get("completed_ks", [4, 5])) != {4, 5}
            or not record.get("source_sha256")
            or lineage.get("source_sha256", record["source_sha256"]) != record["source_sha256"]
        ):
            raise RuntimeError(f"Published run {run_id} has inconsistent lineage")

        receipt_path = path.parent / "publication.json"
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except FileNotFoundError, ValueError:
            receipt = {}
        receipt_current = (
            record.get("status") == "published"
            and isinstance(receipt, dict)
            and receipt.get("status") == "published"
            and receipt.get("estimate_ids") in (None, ids)
            and receipt.get("as_of_date") in (None, as_of_date.isoformat())
            and receipt.get("run_id") in (None, run_id)
        )
        if receipt_current and not annotated:
            continue

        for k in PAIR_KS:
            expected = {
                "estimate_id": ids[str(k)],
                "as_of_date": as_of_date.isoformat(),
                "k": k,
                IDENTITY_PAIR_KEY: cutoff_identity.digests,
            }
            if "computation_generation" in lineage:
                expected["computation_generation"] = lineage["computation_generation"]
            for key in ("feature_policy_sha256", "model_config_sha256"):
                if lineage.get(key) is not None:
                    expected[key] = lineage[key]
            tuple_hash = lineage.get("feature_tuple_sha256_by_k", {}).get(str(k))
            if tuple_hash is not None:
                expected["feature_tuple_sha256"] = tuple_hash
            loaded = load_existing_estimate(
                settings.medallion_dir, ids[str(k)], expected, **cutoff_identity.load_options(k)
            )
            if loaded is None or loaded[0].get("estimate_ids", ids) != ids:
                raise RuntimeError(f"Published run {run_id} has inconsistent Gold estimates")
            source_hashes = lineage.get("source_sha256_by_k", {})
            if loaded[0].get("source_sha256") not in (
                record["source_sha256"],
                source_hashes.get(str(k)),
            ):
                raise RuntimeError(f"Published run {run_id} has inconsistent Gold source")
            _require_no_policy_when_unpinned(loaded[0], cutoff_identity)
            [(_, payload)] = make_records(
                *loaded,
                as_of_date,
                expected_state_identity=cutoff_identity.pin(k) if cutoff_identity.epochs else None,
                **cutoff_identity.context_options(k),
            )
            try:
                _verify_published_payload(
                    rows[k][0], payload, loaded[0], loaded[1], cutoff_identity.verified_policy
                )
            except ValueError as exc:
                raise RuntimeError(
                    f"Published run {run_id} differs from its Gold estimates"
                ) from exc
        if receipt_current:
            continue
        write_publication_receipt(
            settings.medallion_dir,
            run_id,
            {
                "status": "published",
                "as_of_date": as_of_date.isoformat(),
                "estimate_ids": ids,
                "rows_per_table": {"4": 1, "5": 1},
                "reconciled_from_database_and_gold": True,
            },
            preserve_previous=True,
        )
        write_run_status(
            settings.medallion_dir,
            run_id,
            as_of_date,
            PAIR_KS,
            list(PAIR_KS),
            "published",
            {},
            lineage,
            preserve_previous=True,
            preserve_declarations=True,
        )
    if not matched_active:
        raise RuntimeError("Published pair has no matching run during receipt reconciliation")


def _recover_partial_annotated_run(
    settings: Settings, as_of_date: date, cutoff_identity: _CutoffIdentity
) -> bool:
    """Restore a partial marker only after verifying the exact published pair."""
    from .publisher import (
        _annotated_pair,
        _selected_publication_receipts,
        _verify_published_models,
        read_published_pair,
        verify_annotated_published_pair,
    )

    rows = read_published_pair(
        settings.destination,
        settings.destination_schema,
        as_of_date,
        application_name="regime-engine-partial-recovery",
    )
    if not _annotated_pair(rows) or set(rows) != {4, 5} or rows[4][1] != rows[5][1]:
        return False
    ids = {}
    for k in PAIR_KS:
        match = re.search(
            r"estimate_id=([^/]+)", str(rows[k][0].get("gold_estimate_manifest_path"))
        )
        if match is None:
            return False
        ids[str(k)] = match.group(1)
    _selected_publication_receipts(
        settings.medallion_dir, {(ids["4"], ids["5"]): as_of_date.isoformat()}
    )
    catalog = settings.medallion_dir / "gold" / "_metadata" / "regime_engine"
    candidates = []
    for path in catalog.glob("run_id=*/run.json"):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except OSError, ValueError:
            continue
        if not isinstance(record, dict):
            continue
        completed = record.get("completed_ks")
        if (
            record.get("run_id") == path.parent.name.removeprefix("run_id=")
            and record.get("as_of_date") == as_of_date.isoformat()
            and record.get("estimate_ids") == ids
            and record.get("status") == "partial"
            and isinstance(completed, list)
            and all(type(k) is int and k in PAIR_KS for k in completed)
            and len(completed) == len(set(completed))
            and set(completed) < set(PAIR_KS)
        ):
            candidates.append(record)
    if not candidates:
        return False
    if len(candidates) != 1:
        raise RuntimeError("Multiple partial runs reference the published pair")
    record = candidates[0]
    lineage = record.get("lineage")
    if (
        not isinstance(lineage, dict)
        or lineage.get("estimate_ids", ids) != ids
        or lineage.get(IDENTITY_PAIR_KEY) != cutoff_identity.digests
    ):
        raise RuntimeError("Partial published run has inconsistent lineage")
    verify_annotated_published_pair(
        rows,
        as_of_date,
        settings.medallion_dir,
        cutoff_identity.verified_policy,
        recovery_run=record,
    )
    options = cutoff_identity.publish_options()
    verified = _verify_published_models(
        rows,
        as_of_date,
        settings.medallion_dir,
        options.get("expected_state_identity_by_k", {}),
        options.get("state_identity_context_by_k", {}),
        cutoff_identity.verified_policy,
        recovery_run=record,
    )
    if verified is None:
        raise RuntimeError("Partial published run does not match verified Gold")
    models = {k: (verified[k].summary, verified[k].inference) for k in PAIR_KS}
    summaries = [models[k][0] for k in PAIR_KS]
    _validate_matching_run_candidates(
        settings.medallion_dir,
        as_of_date,
        ids,
        summaries,
        cutoff_identity.digests,
        record["run_id"],
    )
    lineage = {
        **lineage,
        "source_sha256": record.get("source_sha256") or lineage.get("source_sha256"),
        "estimate_ids": ids,
    }
    _reconcile_pinned_run_catalog(settings.medallion_dir, record["run_id"], models)
    write_run_status(
        settings.medallion_dir,
        record["run_id"],
        as_of_date,
        PAIR_KS,
        list(PAIR_KS),
        "gold_complete",
        {},
        lineage,
        preserve_previous=True,
        preserve_declarations=True,
    )
    return True


def _run_tuesday_backfill_locked(
    settings: Settings,
    start_date: date,
    end_date: date,
    cpus: int,
    selected_k: int | None = None,
    dry_run: bool = False,
    allow_stale_source: bool = False,
    logger: logging.Logger | None = None,
    last_only: bool = False,
) -> dict[str, Any]:
    started = time.perf_counter()
    """Run weekly Tuesday point-in-time estimates in chronological order."""
    logger = logger or logging.getLogger("regime_engine")
    if start_date.weekday() != 1 or end_date.weekday() != 1:
        raise ValueError("Backfill start and end dates must both be Tuesdays")
    validate_closed_tuesday(start_date)
    validate_closed_tuesday(end_date)
    if start_date > end_date:
        raise ValueError("Backfill start date must not follow end date")
    if last_only and start_date != end_date:
        raise ValueError("Last-only mode requires a single latest cutoff")
    policy = None
    resolve_identity = None
    latest_identity = None
    if getattr(settings, "identity_policy_path", None) is not None:
        policy = load_feature_policy(settings.policy_path)
        resolve_identity = _load_identity_resolver(settings, policy, logger)
        if last_only:
            latest_identity = resolve_identity(end_date)
    if last_only and not dry_run:
        from .publisher import PublishedIntegrityError, has_verified_published_pair

        skip_options = latest_identity.publish_options() if latest_identity is not None else {}
        try:
            already_published = has_verified_published_pair(
                settings.destination,
                settings.destination_schema,
                end_date,
                settings.medallion_dir,
                **skip_options,
            )
        except PublishedIntegrityError:
            if not _recover_partial_annotated_run(
                settings, end_date, latest_identity or _CutoffIdentity({}, {})
            ):
                raise
            already_published = has_verified_published_pair(
                settings.destination,
                settings.destination_schema,
                end_date,
                settings.medallion_dir,
                **skip_options,
            )
        except psycopg.OperationalError as exc:
            logger.warning(
                "last_only_publication_check_failed as_of_date=%s error_type=%s",
                end_date,
                type(exc).__name__,
            )
            already_published = False
        if already_published:
            _repair_published_run_metadata(
                settings, end_date, latest_identity or _CutoffIdentity({}, {})
            )
            logger.info("last_only_cutoff_already_published_and_verified as_of_date=%s", end_date)
            return {
                "start_date": start_date.isoformat(),
                "end_date": end_date.isoformat(),
                "requested_end_date": end_date.isoformat(),
                "computation_generation": None,
                "weekly_cutoffs": 1,
                "newly_published_cutoffs": 0,
                "pending_partner_cutoffs": 0,
                "already_published_cutoffs": 1,
                "failed_cutoffs": 0,
                "cache_hits": 0,
                "failures": [],
                "skipped": True,
            }
    if policy is None:
        policy = load_feature_policy(settings.policy_path)
    required_ks = (4, 5)
    features = tuple(
        dict.fromkeys(name for k in required_ks for name in policy.feature_sets[k].features)
    )
    requested_end_date = end_date
    end_date, raw_source, bronze_snapshot_run_id, bronze_source_sha256 = (
        _load_or_create_backfill_snapshot(
            settings, start_date, requested_end_date, features, dry_run, logger
        )
    )
    if start_date > end_date:
        raise ValueError("Active source snapshot predates the requested backfill start date")
    dates: list[date] = []
    current = start_date
    while current <= end_date:
        dates.append(current)
        current += timedelta(days=7)
    code_sha = _code_sha256()
    versions = _runtime_versions()
    config = _effective_model_configuration(settings)
    computation_generation = None
    if not last_only:
        computation_generation = uuid.uuid4().hex
        if not dry_run and bronze_snapshot_run_id:
            pointer_path = _active_snapshot_path(settings, end_date)
            if pointer_path.is_file():
                pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
                if pointer.get("snapshot_run_id") == bronze_snapshot_run_id:
                    completed_ks = {int(k) for k in pointer.get("completed_ks", [])}
                    range_matches = (
                        pointer.get("generation_start_date") == start_date.isoformat()
                        and pointer.get("generation_end_date") == end_date.isoformat()
                    )
                    safe_complement = (
                        selected_k is not None
                        and pointer.get("generation_status") == "completed"
                        and pointer.get("generation_owner") in {"4", "5"}
                        and int(pointer["generation_owner"]) != selected_k
                        and int(pointer["generation_owner"]) in completed_ks
                        and selected_k not in completed_ks
                        and range_matches
                        and bool(pointer.get("computation_generation"))
                    )
                    resume_interrupted_pass = (
                        pointer.get("generation_status") in {"started", "failed"}
                        and pointer.get("generation_owner")
                        == (str(selected_k) if selected_k is not None else "4+5")
                        and range_matches
                        and bool(pointer.get("computation_generation"))
                        and (selected_k is None or selected_k not in completed_ks)
                    )
                    if safe_complement or resume_interrupted_pass:
                        computation_generation = pointer["computation_generation"]
                    else:
                        pointer["completed_ks"] = []
                    pointer["computation_generation"] = computation_generation
                    pointer["generation_owner"] = (
                        str(selected_k) if selected_k is not None else "4+5"
                    )
                    pointer["generation_start_date"] = start_date.isoformat()
                    pointer["generation_end_date"] = end_date.isoformat()
                    pointer["generation_status"] = "started"
                    _write_active_snapshot(pointer_path, pointer)
    published_ids: set[str] = set()
    planning_failures: dict[date, str] = {}
    for cutoff_date in dates:
        try:
            point_in_time = snapshot_as_of(raw_source, exclusive_cutoff(cutoff_date))
            if point_in_time.long.empty:
                raise ValueError("No source observations are available at this cutoff")
        except Exception as exc:
            planning_failures[cutoff_date] = _error_detail(exc)
            _log_exception(logger, "backfill_planning_failed as_of_date=%s", exc, cutoff_date)
    results: list[dict[str, Any]] = []
    for index, as_of_date in enumerate(dates, start=1):
        logger.info(
            "backfill_progress date=%s index=%d total=%d",
            as_of_date,
            index,
            len(dates),
        )
        if as_of_date in planning_failures:
            result = {
                "as_of_date": as_of_date.isoformat(),
                "failures": {"planning": planning_failures[as_of_date]},
                "published": False,
                "cache_hits": 0,
            }
            results.append(result)
            continue
        try:
            cutoff_identity = latest_identity
            if not last_only and resolve_identity is not None:
                cutoff_identity = resolve_identity(as_of_date)
            result = _run_one_date(
                settings,
                raw_source,
                as_of_date,
                cpus,
                selected_k,
                dry_run,
                allow_stale_source,
                policy,
                code_sha,
                versions,
                config,
                logger,
                published_ids,
                bronze_snapshot_run_id,
                bronze_source_sha256,
                # Full runs have a unique generation in their estimate IDs. A
                # restart of that generation must reuse any verified immutable
                # Gold cutoffs already completed before the interruption.
                force_refit=False,
                computation_generation=computation_generation,
                cutoff_identity=cutoff_identity,
            )
        except Exception as exc:
            _log_exception(logger, "backfill_cutoff_failed as_of_date=%s", exc, as_of_date)
            result = {
                "as_of_date": as_of_date.isoformat(),
                "failures": {"cutoff": _error_detail(exc)},
                "published": False,
                "cache_hits": 0,
            }
        results.append(result)
        if result["published"]:
            published_ids.update(
                item["estimate_id"] for item in result["models"].values() if item.get("estimate_id")
            )
    failed = [
        {"as_of_date": result["as_of_date"], "failures": result["failures"]}
        for result in results
        if result["failures"]
    ]
    response = {
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "requested_end_date": requested_end_date.isoformat(),
        "bronze_snapshot_run_id": bronze_snapshot_run_id,
        "bronze_source_sha256": bronze_source_sha256,
        "computation_generation": computation_generation,
        "weekly_cutoffs": len(dates),
        "newly_published_cutoffs": sum(
            result["published"] and not result.get("already_published", False) for result in results
        ),
        "pending_partner_cutoffs": sum(bool(result.get("pending_ks")) for result in results),
        "already_published_cutoffs": sum(
            result.get("already_published", False) for result in results
        ),
        "failed_cutoffs": len(failed),
        "cache_hits": sum(result.get("cache_hits", 0) for result in results),
        "runtime_seconds": time.perf_counter() - started,
        "failures": failed,
    }
    logger.info(
        "backfill_complete start=%s end=%s cutoffs=%d newly_published=%d already_published=%d "
        "pending_partner=%d failed=%d runtime_seconds=%.1f",
        start_date,
        end_date,
        len(dates),
        response["newly_published_cutoffs"],
        response["already_published_cutoffs"],
        response["pending_partner_cutoffs"],
        response["failed_cutoffs"],
        response["runtime_seconds"],
    )
    if not dry_run and bronze_snapshot_run_id:
        if response["failed_cutoffs"] == 0:
            _mark_active_snapshot_pass_complete(
                settings,
                bronze_snapshot_run_id,
                start_date,
                end_date,
                selected_k,
                logger,
                partner_pending=bool(response["pending_partner_cutoffs"]),
            )
        else:
            _mark_active_snapshot_pass_failed(
                settings, bronze_snapshot_run_id, selected_k, logger, end_date
            )
    return response


def run_tuesday_backfill(
    settings: Settings,
    start_date: date,
    end_date: date,
    cpus: int,
    selected_k: int | None = None,
    dry_run: bool = False,
    allow_stale_source: bool = False,
    logger: logging.Logger | None = None,
    last_only: bool = False,
) -> dict[str, Any]:
    logger = logger or logging.getLogger("regime_engine")
    with compute_lock(settings.medallion_dir):
        return _run_tuesday_backfill_locked(
            settings,
            start_date,
            end_date,
            cpus,
            selected_k,
            dry_run,
            allow_stale_source,
            logger,
            last_only,
        )
