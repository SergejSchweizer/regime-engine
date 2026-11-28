from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .dates import exclusive_cutoff
from .model import ModelResult, model_configuration
from .policy import canonical_json
from .source import SourceSnapshot
from .state_persistence import summarize_state_persistence

INFERENCE_SCHEMA_VERSION = "regime-inference-summary.v1"
_LEGACY_INFERENCE_SCHEMA = "filtered-state-timeline.v1"
_CONVERTED_PARAMETER_SCHEMA = "regime-model-summary.v2"
_CONVERTED_PARAMETER_JSON_SCHEMA = "regime-model-summary-json.v2"
_ESTIMATE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


def _validate_estimate_id(estimate_id: str) -> None:
    if not isinstance(estimate_id, str) or not _ESTIMATE_ID_PATTERN.fullmatch(estimate_id):
        raise ValueError("Invalid estimate ID")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def estimate_manifest_reference(root: Path, estimate_id: str) -> dict[str, str]:
    _validate_estimate_id(estimate_id)
    path = (
        root
        / "gold"
        / "_metadata"
        / "regime_engine"
        / f"estimate_id={estimate_id}"
        / "manifest.parquet"
    )
    if not path.is_file():
        raise FileNotFoundError(f"Gold estimate manifest is missing: {path}")
    return {
        "gold_estimate_manifest_path": path.relative_to(root).as_posix(),
        "gold_estimate_manifest_sha256": sha256_file(path),
    }


def _json_value(value: Any) -> Any:
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.astimezone(UTC).isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _atomic_parquet(path: Path, frame: pd.DataFrame | pa.Table) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".parquet", dir=path.parent)
    os.close(fd)
    try:
        if isinstance(frame, pa.Table):
            pq.write_table(frame, temporary, compression="zstd")
        else:
            frame.to_parquet(temporary, index=False, engine="pyarrow", compression="zstd")
        with open(temporary, "rb") as stream:
            os.fsync(stream.fileno())
        if path.exists():
            if sha256_file(path) != sha256_file(Path(temporary)):
                raise FileExistsError(
                    f"Immutable Medallion artifact already exists with different content: {path}"
                )
            Path(temporary).unlink()
        else:
            os.replace(temporary, path)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.stem}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists():
            if sha256_file(path) != sha256_file(Path(temporary)):
                raise FileExistsError(
                    f"Immutable Medallion artifact already exists with different content: {path}"
                )
            Path(temporary).unlink()
        else:
            os.replace(temporary, path)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise


def _atomic_joblib(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".joblib", dir=path.parent)
    os.close(fd)
    try:
        joblib.dump(value, temporary, compress=3)
        with open(temporary, "rb") as stream:
            os.fsync(stream.fileno())
        if path.exists():
            if sha256_file(path) != sha256_file(Path(temporary)):
                raise FileExistsError(
                    f"Immutable Medallion artifact already exists with different content: {path}"
                )
            Path(temporary).unlink()
        else:
            os.replace(temporary, path)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise


def _update_manifest(root: Path, layer: str, run_id: str, records: list[dict[str, Any]]) -> Path:
    path = root / layer / "_metadata" / "regime_engine" / f"run_id={run_id}" / "manifest.parquet"
    current: dict[str, dict[str, Any]] = {}
    if path.exists():
        for item in pd.read_parquet(path).to_dict(orient="records"):
            current[str(item["path"])] = item
    for record in records:
        key = str(record["path"])
        previous = current.get(key)
        if previous and previous.get("sha256") != record.get("sha256"):
            raise RuntimeError(f"Manifest path changed content during a run: {key}")
        current[key] = record
    output = pd.DataFrame.from_records(list(current.values())).sort_values("path")
    if layer == "gold" and (
        set(output["record_type"]) != {"summary"}
        or _LEGACY_INFERENCE_SCHEMA in set(output["schema_version"])
    ):
        raise RuntimeError(f"Gold catalog requires verified reconciliation: {path}")
    _replace_manifest(path, output)
    return path


def _replace_manifest(path: Path, output: pd.DataFrame, *, preserve_previous: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".parquet", dir=path.parent)
    os.close(fd)
    try:
        output.to_parquet(temporary, index=False, engine="pyarrow", compression="zstd")
        if preserve_previous and path.exists():
            previous = path.read_bytes()
            digest = hashlib.sha256(previous).hexdigest()
            if digest == sha256_file(Path(temporary)):
                Path(temporary).unlink()
                return
            _archive_previous(path, previous, digest)
        os.replace(temporary, path)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise


def _external_archive_root(root: Path) -> Path:
    return (
        root.resolve().parent / ".regime-engine-archive" / root.resolve().name / "summary-only-v1"
    )


def _archive_gold_file(root: Path, path: Path, payload: bytes | None = None) -> Path:
    resolved_root = root.resolve()
    resolved_path = path.resolve()
    if not resolved_path.is_relative_to(resolved_root):
        raise RuntimeError(f"Refusing to archive a file outside the Medallion root: {path}")
    relative = resolved_path.relative_to(resolved_root)
    content = path.read_bytes() if payload is None else payload
    digest = hashlib.sha256(content).hexdigest()
    destination = (
        _external_archive_root(root) / "files" / relative.parent / f"{digest}{relative.suffix}"
    )
    _atomic_bytes(destination, content)
    return destination


def _archive_previous(path: Path, payload: bytes, digest: str) -> None:
    _atomic_bytes(path.parent / f"{path.stem}-history" / f"{digest}{path.suffix}", payload)


def gold_artifact_types(manifest: pd.DataFrame) -> pd.Series:
    """Read artifact roles from either generation of the Gold catalog."""
    record_types = manifest["record_type"]
    legacy_types = record_types.replace({"state_timeline": "inference_summary"})
    if "artifact_type" not in manifest:
        return legacy_types
    return manifest["artifact_type"].where(record_types == "summary", legacy_types)


def model_summary(
    k: int,
    model_id: str,
    feature_names: tuple[str, ...],
    feature_tuple_sha256: str,
    policy_sha256: str,
    estimate_id: str,
    as_of_date: date,
    result: ModelResult,
) -> dict[str, Any]:
    n_observations = len(result.values)
    return {
        "record_type": "summary",
        "estimate_id": estimate_id,
        "as_of_date": as_of_date.isoformat(),
        "source_vintage_mode": "retrospective_current_snapshot",
        "source_vintage_note": (
            "macro_loader retains one current value per observation. Historical revisions "
            "and actual release timestamps are unavailable; available_at_utc is generated "
            "from the next weekday. These estimates are retrospective, not true historical PIT."
        ),
        "k": k,
        "model_id": model_id,
        "feature_names": list(feature_names),
        "feature_tuple_sha256": feature_tuple_sha256,
        "feature_policy_sha256": policy_sha256,
        "observations": n_observations,
        "first_observation_utc": result.values.index.min().isoformat(),
        "last_observation_utc": result.values.index.max().isoformat(),
        "latest_available_at_utc": result.available_at.max().isoformat(),
        "winner_seed": result.winner_seed,
        "seed_results": result.seed_results,
        "train_log_likelihood": result.train_log_likelihood,
        "train_log_likelihood_per_observation": result.train_log_likelihood / n_observations,
        "start_probabilities": result.model.startprob_.tolist(),
        "transition_matrix": result.model.transmat_.tolist(),
        "state_means_scaled": result.model.means_.tolist(),
        "state_covariances_scaled": result.model.covars_.tolist(),
        "scaler_mean": result.scaler.mean_.tolist(),
        "scaler_scale": result.scaler.scale_.tolist(),
        "state_means_native": result.native_means.tolist(),
        "state_covariances_native": result.native_covariances.tolist(),
        "expected_state_share_pct": result.expected_state_share_pct,
        "selected_state_share_pct": result.selected_state_share_pct,
        "state_persistence": summarize_state_persistence(
            state_frame(result), result.model.transmat_
        ),
        "latest_filtered_probabilities": result.filtered_probabilities[-1].tolist(),
        "latest_selected_state": int(result.filtered_probabilities[-1].argmax()),
        "latest_confidence": float(result.filtered_probabilities[-1].max()),
        "latest_entropy": float(
            -np.sum(
                result.filtered_probabilities[-1]
                * np.log(np.clip(result.filtered_probabilities[-1], 1e-15, 1.0))
            )
        ),
        "latest_predictive_log_likelihood": float(result.predictive_log_likelihood[-1]),
        "runtime_seconds": result.runtime_seconds,
        "forecast_horizons_observations": [1, 2, 3, 7, 14, 30],
        "forecasts": _json_value(result.forecasts.to_dict(orient="records")),
        "source_stale_days": max(
            0.0,
            (
                exclusive_cutoff(as_of_date) - result.available_at.max().to_pydatetime()
            ).total_seconds()
            / 86400,
        ),
    }


def state_frame(result: ModelResult) -> pd.DataFrame:
    frame = result.values.copy().reset_index(names="timestamp_m1")
    frame["available_at_utc"] = result.available_at.to_numpy()
    for state in range(result.filtered_probabilities.shape[1]):
        frame[f"filtered_probability_state_{state}"] = result.filtered_probabilities[:, state]
    frame["selected_state"] = result.filtered_probabilities.argmax(axis=1).astype("int16")
    frame["confidence"] = result.filtered_probabilities.max(axis=1)
    frame["entropy"] = -np.sum(
        result.filtered_probabilities * np.log(np.clip(result.filtered_probabilities, 1e-15, 1.0)),
        axis=1,
    )
    frame["predictive_log_likelihood"] = result.predictive_log_likelihood
    return frame


def _inference_summary(frame: pd.DataFrame) -> pa.Table:
    observations = pa.Table.from_pandas(frame, preserve_index=False).to_struct_array()
    history = pa.ListArray.from_arrays([0, len(frame)], observations.combine_chunks())
    return pa.table({"inference": history})


def _read_inference_summary(path: Path) -> pd.DataFrame:
    summary = pq.ParquetFile(path).read()
    if len(summary) != 1 or summary.column_names != ["inference"]:
        raise RuntimeError(f"Gold inference artifact must contain one summary: {path}")
    observations = summary["inference"][0].values
    return pa.Table.from_struct_array(observations).to_pandas()


def _gold_artifact_path(root: Path, estimate_id: str, relative_path: str) -> Path:
    """Resolve a Gold artifact only when it remains inside its estimate directory."""
    _validate_estimate_id(estimate_id)
    candidate = Path(relative_path)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise RuntimeError(f"Gold artifact path escapes its estimate: {relative_path!r}")
    estimate_root = (root / "gold" / f"dataset_id={estimate_id}").resolve()
    artifact = (root / candidate).resolve()
    if artifact == estimate_root or not artifact.is_relative_to(estimate_root):
        raise RuntimeError(f"Gold artifact path escapes its estimate: {relative_path!r}")
    return artifact


def _validate_inference_frame(
    states: pd.DataFrame, summary: dict[str, Any], estimate_id: str
) -> None:
    """Reject partial or malformed filtered histories before they can be published."""
    try:
        k = int(summary["k"])
        features = tuple(str(name) for name in summary["feature_names"])
        observations = int(summary["observations"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"Gold inference identity is incomplete: {estimate_id}") from exc
    probability_columns = [f"filtered_probability_state_{state}" for state in range(k)]
    required = {
        "timestamp_m1",
        "available_at_utc",
        *features,
        *probability_columns,
        "selected_state",
        "confidence",
        "entropy",
        "predictive_log_likelihood",
    }
    if (
        k < 2
        or len(features) == 0
        or len(set(features)) != len(features)
        or len(states) == 0
        or len(states) != observations
        or not required.issubset(states.columns)
    ):
        raise RuntimeError(f"Gold inference is incomplete or inconsistent: {estimate_id}")
    actual_probability_columns = {
        str(column)
        for column in states.columns
        if str(column).startswith("filtered_probability_state_")
    }
    if actual_probability_columns != set(probability_columns):
        raise RuntimeError(f"Gold inference has the wrong probability columns: {estimate_id}")
    timestamps = pd.to_datetime(states["timestamp_m1"], utc=True, errors="coerce")
    available = pd.to_datetime(states["available_at_utc"], utc=True, errors="coerce")
    if timestamps.isna().any() or available.isna().any() or timestamps.duplicated().any():
        raise RuntimeError(f"Gold inference timestamps are invalid: {estimate_id}")
    if not timestamps.is_monotonic_increasing:
        raise RuntimeError(f"Gold inference timestamps are not ordered: {estimate_id}")
    numeric_columns = [
        *features,
        *probability_columns,
        "confidence",
        "entropy",
        "predictive_log_likelihood",
    ]
    try:
        numeric = states[numeric_columns].to_numpy(dtype=float)
        probabilities = states[probability_columns].to_numpy(dtype=float)
        selected = states["selected_state"].to_numpy(dtype=int)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"Gold inference values are invalid: {estimate_id}") from exc
    if not np.isfinite(numeric).all():
        raise RuntimeError(f"Gold inference contains non-finite values: {estimate_id}")
    if (
        np.any(probabilities < -1e-12)
        or np.any(probabilities > 1.0 + 1e-12)
        or not np.allclose(probabilities.sum(axis=1), 1.0, rtol=0.0, atol=1e-8)
        or not np.array_equal(selected, probabilities.argmax(axis=1))
        or not np.allclose(states["confidence"], probabilities.max(axis=1), rtol=0.0, atol=1e-8)
    ):
        raise RuntimeError(f"Gold inference probabilities are inconsistent: {estimate_id}")
    expected_entropy = -np.sum(probabilities * np.log(np.clip(probabilities, 1e-15, 1.0)), axis=1)
    if not np.allclose(states["entropy"], expected_entropy, rtol=1e-8, atol=1e-10):
        raise RuntimeError(f"Gold inference entropy is inconsistent: {estimate_id}")


def inference_history(frame: pd.DataFrame) -> dict[str, Any]:
    observations = _json_value(frame.to_dict(orient="records"))
    # Integral JSONB numbers can round-trip as integers, including signed zero.
    for observation in observations:
        for key, value in observation.items():
            if isinstance(value, float) and value.is_integer():
                observation[key] = int(value)
    return {
        "schema_version": INFERENCE_SCHEMA_VERSION,
        "sha256": content_sha256(observations),
        "observations": observations,
    }


def _bronze_metadata_path(root: Path, snapshot_run_id: str) -> Path:
    return (
        root
        / "bronze"
        / "_metadata"
        / "regime_engine"
        / f"run_id={snapshot_run_id}"
        / "source_snapshot.json"
    )


def write_bronze_snapshot(
    root: Path,
    snapshot_run_id: str,
    as_of_date: date,
    source_snapshot: SourceSnapshot,
    source_sha256: str,
) -> Path:
    """Persist one immutable, monthly-partitioned Bronze source snapshot."""
    root.mkdir(parents=True, exist_ok=True)
    source_key = f"all_{source_sha256[:12]}_{as_of_date:%Y%m%d}"
    bronze_records: list[dict[str, Any]] = []
    source_frame = source_snapshot.long.copy()
    source_frame["_year"] = source_frame["timestamp_m1"].dt.year
    source_frame["_month"] = source_frame["timestamp_m1"].dt.strftime("%Y-%m")
    for (year, month), part in source_frame.groupby(["_year", "_month"], sort=True):
        output = part.drop(columns=["_year", "_month"])
        path = (
            root
            / "bronze"
            / "dataset_type=macro_features"
            / "exchange=macro"
            / "instrument_type=feature"
            / f"symbol={source_key}"
            / "timeframe=daily"
            / f"year={year}"
            / f"month={month}"
            / "data.parquet"
        )
        _atomic_parquet(path, output)
        bronze_records.append(
            {
                "run_id": snapshot_run_id,
                "as_of_date": as_of_date.isoformat(),
                "path": path.relative_to(root).as_posix(),
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
                "media_type": "application/vnd.apache.parquet",
                "schema_version": "macro-feature-snapshot.v1",
                "row_count": len(output),
                "year": int(year),
                "month": month,
                "source_sha256": source_sha256,
                "available_at_cutoff_utc": source_snapshot.cutoff_exclusive.isoformat(),
                "source_relation": "macro_loader.macro_features",
                "source_vintage_mode": "retrospective_current_snapshot",
                "source_vintage_note": (
                    "Current macro_loader values are used; historical provider vintages "
                    "and actual release timestamps are unavailable."
                ),
                "min_available_at_utc": output["available_at_utc"].min().isoformat(),
                "max_available_at_utc": output["available_at_utc"].max().isoformat(),
            }
        )
    _update_manifest(root, "bronze", snapshot_run_id, bronze_records)
    metadata = {
        "snapshot_run_id": snapshot_run_id,
        "as_of_date": as_of_date.isoformat(),
        "cutoff_exclusive_utc": source_snapshot.cutoff_exclusive.isoformat(),
        "source_sha256": source_sha256,
        "source_relation": "macro_loader.macro_features",
        "source_rows": source_snapshot.fetched_rows,
        "latest_available_at_utc": source_snapshot.latest_available_at.isoformat(),
        "source_vintage_mode": "retrospective_current_snapshot",
    }
    _atomic_bytes(_bronze_metadata_path(root, snapshot_run_id), canonical_json(metadata))
    return _bronze_metadata_path(root, snapshot_run_id)


def load_bronze_snapshot(
    root: Path, snapshot_run_id: str
) -> tuple[date, SourceSnapshot, dict[str, Any]]:
    """Load and checksum-verify a persisted source snapshot for a paired job."""
    metadata_path = _bronze_metadata_path(root, snapshot_run_id)
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Bronze source snapshot metadata is missing: {snapshot_run_id}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("snapshot_run_id") != snapshot_run_id:
        raise RuntimeError("Bronze source snapshot identity mismatch")
    manifest_path = (
        root
        / "bronze"
        / "_metadata"
        / "regime_engine"
        / f"run_id={snapshot_run_id}"
        / "manifest.parquet"
    )
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Bronze source snapshot manifest is missing: {manifest_path}")
    manifest = pd.read_parquet(manifest_path)
    if manifest.empty or set(manifest["source_sha256"].astype(str)) != {
        str(metadata["source_sha256"])
    }:
        raise RuntimeError("Bronze source snapshot manifest does not match its metadata")
    parts: list[pd.DataFrame] = []
    for record in manifest.to_dict(orient="records"):
        artifact = root / str(record["path"])
        if not artifact.is_file() or sha256_file(artifact) != str(record["sha256"]):
            raise RuntimeError(f"Bronze artifact is missing or has a checksum mismatch: {artifact}")
        part = pd.read_parquet(artifact)
        if len(part) != int(record["row_count"]):
            raise RuntimeError(f"Bronze artifact row count is inconsistent: {artifact}")
        parts.append(part)
    frame = pd.concat(parts, ignore_index=True)
    for column in ("timestamp_m1", "available_at_utc"):
        frame[column] = pd.to_datetime(frame[column], utc=True)
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame = frame.sort_values(
        ["timestamp_m1", "feature_name", "available_at_utc"], kind="stable"
    ).reset_index(drop=True)
    source = SourceSnapshot(
        long=frame,
        cutoff_exclusive=pd.Timestamp(metadata["cutoff_exclusive_utc"]).to_pydatetime(),
        fetched_rows=int(metadata["source_rows"]),
        latest_available_at=pd.Timestamp(metadata["latest_available_at_utc"]).to_pydatetime(),
    )
    return date.fromisoformat(metadata["as_of_date"]), source, metadata


def write_medallion(
    root: Path,
    run_id: str,
    as_of_date: date,
    source_snapshot: SourceSnapshot,
    policy_sha256: str,
    source_sha256: str,
    code_sha256: str,
    estimate_ids: dict[int, str],
    lineage: dict[str, Any],
    models: dict[int, tuple[str, tuple[str, ...], str, ModelResult]],
    persist_bronze: bool = True,
) -> tuple[Path, dict[int, dict[str, Any]]]:
    """Write immutable Parquet snapshots using the shared Xetra lake layout."""
    root.mkdir(parents=True, exist_ok=True)
    if persist_bronze:
        write_bronze_snapshot(root, run_id, as_of_date, source_snapshot, source_sha256)

    silver_records: list[dict[str, Any]] = []
    gold_records: list[dict[str, Any]] = []
    summaries: dict[int, dict[str, Any]] = {}
    for k, (model_id, names, tuple_hash, result) in models.items():
        training_start_date = lineage.get("training_start_date")
        training_origin = (
            pd.Timestamp(training_start_date, tz="UTC").strftime("%Y%m%d")
            if training_start_date is not None
            else "unknown"
        )
        symbol = f"{model_id}_f{tuple_hash[:12]}_s{source_sha256[:12]}_t{training_origin}"
        feature_source = source_snapshot.long.loc[source_snapshot.long["feature_name"].isin(names)]
        if training_start_date is not None:
            feature_source = feature_source.loc[
                feature_source["timestamp_m1"] >= pd.Timestamp(training_start_date, tz="UTC")
            ]
        raw_observations = int(feature_source["timestamp_m1"].nunique())
        non_null_by_feature = (
            feature_source.groupby("feature_name", sort=True)["value"].count().astype(int).to_dict()
        )
        silver = result.values.copy().reset_index(names="timestamp_m1")
        silver["available_at_utc"] = result.available_at.to_numpy()
        silver["_year"] = silver["timestamp_m1"].dt.year
        for year, part in silver.groupby("_year", sort=True):
            output = part.drop(columns="_year")
            path = (
                root
                / "silver"
                / "dataset_type=regime_features"
                / "exchange=macro"
                / f"symbol={symbol}"
                / "timeframe=daily"
                / f"year={year}"
                / f"{symbol}-{year}.parquet"
            )
            _atomic_parquet(path, output)
            silver_records.append(
                {
                    "run_id": run_id,
                    "estimate_id": estimate_ids[k],
                    "k": k,
                    "path": path.relative_to(root).as_posix(),
                    "sha256": sha256_file(path),
                    "size_bytes": path.stat().st_size,
                    "media_type": "application/vnd.apache.parquet",
                    "schema_version": "regime-feature-matrix.v1",
                    "row_count": len(output),
                    "year": int(year),
                    "feature_tuple_sha256": tuple_hash,
                    "source_sha256": source_sha256,
                    "raw_observations": raw_observations,
                    "complete_observations": len(result.values),
                    "dropped_incomplete_observations": raw_observations - len(result.values),
                    "non_null_rows_by_feature": non_null_by_feature,
                }
            )

        # Commit the Silver catalog before the immutable Gold estimate marker.
        # A crash after Gold completion can then resume without orphaning Silver.
        _update_manifest(root, "silver", run_id, silver_records)

        gold_root = (
            root
            / "gold"
            / f"dataset_id={estimate_ids[k]}"
            / "dataset_type=gold_regime_dataset"
            / "exchange=macro"
            / f"symbol={model_id}"
        )
        inference_path = (
            gold_root / f"{model_id}_INFERENCE_{tuple_hash[:12]}_{source_sha256[:12]}.parquet"
        )
        inference = state_frame(result)
        _atomic_parquet(inference_path, _inference_summary(inference))
        forecast_path = (
            gold_root / f"{model_id}_FORECAST_{tuple_hash[:12]}_{source_sha256[:12]}.parquet"
        )
        _atomic_parquet(forecast_path, result.forecasts)
        model_path = gold_root / f"{model_id}_MODEL_{tuple_hash[:12]}_{source_sha256[:12]}.joblib"
        _atomic_joblib(model_path, {"model": result.model, "scaler": result.scaler})
        gold_records.append(
            {
                "run_id": run_id,
                "estimate_id": estimate_ids[k],
                "k": k,
                "record_type": "summary",
                "artifact_type": "inference_summary",
                "path": inference_path.relative_to(root).as_posix(),
                "sha256": sha256_file(inference_path),
                "size_bytes": inference_path.stat().st_size,
                "media_type": "application/vnd.apache.parquet",
                "schema_version": INFERENCE_SCHEMA_VERSION,
                "row_count": 1,
                "feature_tuple_sha256": tuple_hash,
                "source_sha256": source_sha256,
            }
        )
        gold_records.extend(
            [
                {
                    "run_id": run_id,
                    "estimate_id": estimate_ids[k],
                    "k": k,
                    "record_type": "summary",
                    "artifact_type": "forecast",
                    "path": forecast_path.relative_to(root).as_posix(),
                    "sha256": sha256_file(forecast_path),
                    "size_bytes": forecast_path.stat().st_size,
                    "media_type": "application/vnd.apache.parquet",
                    "schema_version": "regime-forecast-moments.v1",
                    "row_count": len(result.forecasts),
                    "feature_tuple_sha256": tuple_hash,
                    "source_sha256": source_sha256,
                },
                {
                    "run_id": run_id,
                    "estimate_id": estimate_ids[k],
                    "k": k,
                    "record_type": "summary",
                    "artifact_type": "serialized_model",
                    "path": model_path.relative_to(root).as_posix(),
                    "sha256": sha256_file(model_path),
                    "size_bytes": model_path.stat().st_size,
                    "media_type": "application/x-joblib",
                    "schema_version": "hmmlearn-gaussian-hmm.v1",
                    "row_count": 1,
                    "feature_tuple_sha256": tuple_hash,
                    "source_sha256": source_sha256,
                },
            ]
        )

        summary = model_summary(
            k,
            model_id,
            names,
            tuple_hash,
            policy_sha256,
            estimate_ids[k],
            as_of_date,
            result,
        )
        summary.update(
            {key: value for key, value in lineage.items() if key != "source_sha256_by_k"}
        )
        summary["model_config"] = lineage.get("model_config", model_configuration())
        summary["inference"] = inference_history(inference)
        summary["inference_sha256"] = summary["inference"]["sha256"]
        summary_path = (
            gold_root / f"{model_id}_MODEL_{tuple_hash[:12]}_{source_sha256[:12]}.parquet"
        )
        _atomic_parquet(summary_path, pd.DataFrame([_json_value(summary)]))
        summary_json_path = summary_path.with_suffix(".json")
        _atomic_bytes(summary_json_path, canonical_json(_json_value(summary)))
        gold_records.append(
            {
                "run_id": run_id,
                "estimate_id": estimate_ids[k],
                "k": k,
                "record_type": "summary",
                "artifact_type": "model_parameters",
                "path": summary_path.relative_to(root).as_posix(),
                "sha256": sha256_file(summary_path),
                "size_bytes": summary_path.stat().st_size,
                "media_type": "application/vnd.apache.parquet",
                "schema_version": "regime-model-summary.v1",
                "row_count": 1,
                "feature_tuple_sha256": tuple_hash,
                "source_sha256": source_sha256,
            }
        )
        gold_records.append(
            {
                "run_id": run_id,
                "estimate_id": estimate_ids[k],
                "k": k,
                "record_type": "summary",
                "artifact_type": "model_parameters_json",
                "path": summary_json_path.relative_to(root).as_posix(),
                "sha256": sha256_file(summary_json_path),
                "size_bytes": summary_json_path.stat().st_size,
                "media_type": "application/json",
                "schema_version": "regime-model-summary-json.v1",
                "row_count": 1,
                "feature_tuple_sha256": tuple_hash,
                "source_sha256": source_sha256,
            }
        )
        estimate_manifest = (
            root
            / "gold"
            / "_metadata"
            / "regime_engine"
            / f"estimate_id={estimate_ids[k]}"
            / "manifest.parquet"
        )
        estimate_records = [
            record for record in gold_records if record["estimate_id"] == estimate_ids[k]
        ]
        _atomic_parquet(estimate_manifest, pd.DataFrame.from_records(estimate_records))
        summary.update(estimate_manifest_reference(root, estimate_ids[k]))
        summaries[k] = summary

    _update_manifest(root, "silver", run_id, silver_records)
    _update_manifest(root, "gold", run_id, gold_records)
    run_metadata = {
        "run_id": run_id,
        "as_of_date": as_of_date.isoformat(),
        "selected_ks": sorted(estimate_ids),
        "estimate_ids": {str(k): value for k, value in estimate_ids.items()},
        "source_relation": "macro_loader.macro_features",
        "source_rows": source_snapshot.fetched_rows,
        "source_latest_available_at_utc": source_snapshot.latest_available_at.isoformat(),
        "source_sha256": source_sha256,
        "bronze_snapshot_run_id": lineage.get("bronze_snapshot_run_id"),
        "bronze_source_snapshot_sha256": lineage.get("bronze_source_snapshot_sha256"),
        "lineage": _json_value(lineage),
        "source_vintage_mode": "retrospective_current_snapshot",
        "source_vintage_note": (
            "macro_loader retains one current value per observation. Historical revisions "
            "and actual release timestamps are unavailable; available_at_utc is generated "
            "from the next weekday. These estimates are retrospective, not true historical PIT."
        ),
        "feature_policy_sha256": policy_sha256,
        "code_sha256": code_sha256,
        "cutoff_exclusive_utc": source_snapshot.cutoff_exclusive.isoformat(),
        "images_created": False,
    }
    run_metadata["completed_ks"] = sorted(models)
    run_metadata_path = (
        root / "gold" / "_metadata" / "regime_engine" / f"run_id={run_id}" / "run.json"
    )
    run_metadata_path.parent.mkdir(parents=True, exist_ok=True)
    if run_metadata_path.exists():
        previous = json.loads(run_metadata_path.read_text(encoding="utf-8"))
        run_metadata["completed_ks"] = sorted(
            set(previous.get("completed_ks", [])) | set(run_metadata["completed_ks"])
        )
    _replace_run_json(run_metadata_path, canonical_json(run_metadata), preserve_previous=False)
    return root, summaries


def load_existing_estimate(
    root: Path,
    estimate_id: str,
    expected_identity: dict[str, Any],
    *,
    legacy_summary_source_sha256: str | None = None,
) -> tuple[dict[str, Any], pd.DataFrame] | None:
    """Load a complete, hash-verified estimate for publication retry or model-level resume."""
    _validate_estimate_id(estimate_id)
    manifest_path = (
        root
        / "gold"
        / "_metadata"
        / "regime_engine"
        / f"estimate_id={estimate_id}"
        / "manifest.parquet"
    )
    if not manifest_path.is_file():
        return None
    manifest = pd.read_parquet(manifest_path)
    required = {
        "inference_summary",
        "forecast",
        "serialized_model",
        "model_parameters",
        "model_parameters_json",
    }
    artifact_types = gold_artifact_types(manifest)
    if len(artifact_types) != len(required) or set(artifact_types) != required:
        raise RuntimeError(f"Gold estimate {estimate_id} has an incomplete manifest")
    if set(manifest["estimate_id"].astype(str)) != {estimate_id} or not manifest["path"].is_unique:
        raise RuntimeError(f"Gold estimate manifest identity mismatch: {estimate_id}")
    for key in ("k", "source_sha256", "feature_tuple_sha256"):
        if key in expected_identity and set(manifest[key]) != {expected_identity[key]}:
            raise RuntimeError(f"Gold estimate manifest identity mismatch for {key}: {estimate_id}")
    for record in manifest.to_dict(orient="records"):
        artifact = _gold_artifact_path(root, estimate_id, str(record["path"]))
        if not artifact.is_file() or sha256_file(artifact) != str(record["sha256"]):
            raise RuntimeError(f"Gold artifact is missing or has a checksum mismatch: {artifact}")
    json_record = manifest.loc[artifact_types == "model_parameters_json"].iloc[0]
    parameter_record = manifest.loc[artifact_types == "model_parameters"].iloc[0]
    summary = json.loads(
        _gold_artifact_path(root, estimate_id, str(json_record["path"])).read_text(encoding="utf-8")
    )
    summary.update(estimate_manifest_reference(root, estimate_id))
    inference_record = manifest.loc[artifact_types == "inference_summary"].iloc[0]
    schema_version = inference_record["schema_version"]
    legacy = schema_version == _LEGACY_INFERENCE_SCHEMA
    if legacy:
        if inference_record["record_type"] != "state_timeline":
            raise RuntimeError(f"Gold historical inference is mislabeled: {estimate_id}")
    elif set(manifest["record_type"]) != {"summary"}:
        raise RuntimeError(f"Gold summary manifest has invalid record types: {estimate_id}")
    converted = (
        schema_version == INFERENCE_SCHEMA_VERSION
        and json_record["schema_version"] == _CONVERTED_PARAMETER_JSON_SCHEMA
        and parameter_record["schema_version"] == _CONVERTED_PARAMETER_SCHEMA
        and summary.get("inference") is not None
    )
    for key, expected in expected_identity.items():
        if summary.get(key) != expected:
            # The shared source was checked against the manifest above.
            if (
                key == "source_sha256"
                and (legacy or converted)
                and legacy_summary_source_sha256 is not None
                and summary.get(key) == legacy_summary_source_sha256
            ):
                continue
            raise RuntimeError(f"Gold estimate identity mismatch for {key}: {estimate_id}")
    inference_path = _gold_artifact_path(root, estimate_id, str(inference_record["path"]))
    if schema_version == INFERENCE_SCHEMA_VERSION:
        states = _read_inference_summary(inference_path)
        artifact_rows = 1
    elif legacy:
        states = pd.read_parquet(inference_path)
        artifact_rows = len(states)
    else:
        raise RuntimeError(f"Unsupported Gold inference schema: {schema_version}")
    if artifact_rows != int(inference_record["row_count"]):
        raise RuntimeError(f"Gold state timeline is incomplete or inconsistent: {estimate_id}")
    _validate_inference_frame(states, summary, estimate_id)
    inference_digest = inference_history(states)["sha256"]
    if not (legacy and "inference_sha256" not in summary):
        if summary.get("inference_sha256") != inference_digest:
            raise RuntimeError(f"Gold inference digest mismatch: {estimate_id}")
    summary["inference_sha256"] = inference_digest
    inference = inference_history(states)
    if summary.get("inference") is not None and summary["inference"] != inference:
        raise RuntimeError(f"Gold summary inference differs from its history: {estimate_id}")
    summary["inference"] = inference
    parameters = pd.read_parquet(
        _gold_artifact_path(root, estimate_id, str(parameter_record["path"]))
    )
    if (
        len(parameters) != 1
        or str(parameters.iloc[0]["estimate_id"]) != estimate_id
        or int(parameters.iloc[0]["k"]) != int(summary["k"])
    ):
        raise RuntimeError(f"Gold model parameter summary is inconsistent: {estimate_id}")
    return summary, states


def clear_uncommitted_estimate(root: Path, estimate_id: str) -> None:
    """Remove Gold artifacts only when the immutable estimate manifest is absent."""
    _validate_estimate_id(estimate_id)
    manifest_path = (
        root
        / "gold"
        / "_metadata"
        / "regime_engine"
        / f"estimate_id={estimate_id}"
        / "manifest.parquet"
    )
    if manifest_path.exists():
        return
    shutil.rmtree(root / "gold" / f"dataset_id={estimate_id}", ignore_errors=True)
    shutil.rmtree(manifest_path.parent, ignore_errors=True)


def register_estimate_in_run(root: Path, run_id: str, estimate_id: str) -> None:
    verified = load_existing_estimate(root, estimate_id, {"estimate_id": estimate_id})
    if verified is None:
        raise FileNotFoundError(f"Gold estimate manifest is missing: {estimate_id}")
    records = _summary_catalog_records(root, run_id, *verified)
    _update_manifest(root, "gold", run_id, records)
    # Other run catalogs may still reference legacy artifacts. Reconcile their
    # references during migration or retry, outside routine registration.


def _summary_catalog_records(
    root: Path, run_id: str, summary: dict[str, Any], inference: pd.DataFrame
) -> list[dict[str, Any]]:
    summary = convert_gold_estimate_to_summary(root, summary["estimate_id"], summary, inference)
    manifest_path = root / summary["gold_estimate_manifest_path"]
    digest = summary["gold_estimate_manifest_sha256"]
    if sha256_file(manifest_path) != digest:
        raise RuntimeError(f"Gold estimate manifest changed after verification: {manifest_path}")
    manifest = pd.read_parquet(manifest_path)
    records = manifest.to_dict(orient="records")
    for record, role in zip(records, gold_artifact_types(manifest), strict=True):
        record.update(
            run_id=run_id,
            record_type="summary",
            artifact_type=role,
            gold_estimate_manifest_path=summary["gold_estimate_manifest_path"],
            gold_estimate_manifest_sha256=digest,
        )
    return records


def convert_gold_estimate_to_summary(
    root: Path,
    estimate_id: str,
    summary: dict[str, Any] | None = None,
    inference: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Convert one verified legacy estimate to summary-only active Gold artifacts."""
    _validate_estimate_id(estimate_id)
    loaded = (
        load_existing_estimate(root, estimate_id, {"estimate_id": estimate_id})
        if summary is None or inference is None
        else None
    )
    if loaded is not None:
        summary, inference = loaded
    if summary is None or inference is None:
        raise RuntimeError(f"Cannot load verified Gold estimate: {estimate_id}")
    manifest_path = (
        root
        / "gold"
        / "_metadata"
        / "regime_engine"
        / f"estimate_id={estimate_id}"
        / "manifest.parquet"
    )
    manifest = pd.read_parquet(manifest_path)
    artifact_types = gold_artifact_types(manifest)
    inference_record = manifest.loc[artifact_types == "inference_summary"].iloc[0]
    parameter_json_record = manifest.loc[artifact_types == "model_parameters_json"].iloc[0]
    parameter_json_path = _gold_artifact_path(root, estimate_id, str(parameter_json_record["path"]))
    stored_summary = json.loads(parameter_json_path.read_text(encoding="utf-8"))
    if (
        set(manifest["record_type"]) == {"summary"}
        and inference_record["schema_version"] == INFERENCE_SCHEMA_VERSION
        and stored_summary.get("inference") == inference_history(inference)
    ):
        return {
            **summary,
            "inference": inference_history(inference),
            "inference_sha256": inference_history(inference)["sha256"],
            **estimate_manifest_reference(root, estimate_id),
        }

    inference_payload = inference_history(inference)
    model_id = str(summary.get("model_id", ""))
    if not model_id or Path(model_id).name != model_id:
        raise RuntimeError(f"Gold estimate model identity is invalid: {estimate_id}")
    gold_root = (
        root
        / "gold"
        / f"dataset_id={estimate_id}"
        / "dataset_type=gold_regime_dataset"
        / "exchange=macro"
        / f"symbol={model_id}"
    )
    gold_root.mkdir(parents=True, exist_ok=True)
    version = inference_payload["sha256"][:16]
    inference_path = gold_root / f"{model_id}_INFERENCE_SUMMARY_{version}.parquet"
    _atomic_parquet(inference_path, _inference_summary(inference))

    stored_summary = {
        key: value
        for key, value in summary.items()
        if key not in {"gold_estimate_manifest_path", "gold_estimate_manifest_sha256"}
    }
    stored_summary["inference"] = inference_payload
    stored_summary["inference_sha256"] = inference_payload["sha256"]
    parameter_digest = content_sha256(stored_summary)[:16]
    parameter_path = gold_root / f"{model_id}_MODEL_SUMMARY_{parameter_digest}.parquet"
    parameter_json_path = parameter_path.with_suffix(".json")
    _atomic_parquet(parameter_path, pd.DataFrame([_json_value(stored_summary)]))
    _atomic_bytes(parameter_json_path, canonical_json(_json_value(stored_summary)))

    converted_records = manifest.to_dict(orient="records")
    for record, artifact_type in zip(converted_records, artifact_types, strict=True):
        record.update(record_type="summary", artifact_type=str(artifact_type))
        if artifact_type == "inference_summary":
            record.update(
                path=inference_path.relative_to(root).as_posix(),
                sha256=sha256_file(inference_path),
                size_bytes=inference_path.stat().st_size,
                schema_version=INFERENCE_SCHEMA_VERSION,
                row_count=1,
            )
        elif artifact_type == "model_parameters":
            record.update(
                path=parameter_path.relative_to(root).as_posix(),
                sha256=sha256_file(parameter_path),
                size_bytes=parameter_path.stat().st_size,
                schema_version=_CONVERTED_PARAMETER_SCHEMA,
                row_count=1,
            )
        elif artifact_type == "model_parameters_json":
            record.update(
                path=parameter_json_path.relative_to(root).as_posix(),
                sha256=sha256_file(parameter_json_path),
                size_bytes=parameter_json_path.stat().st_size,
                schema_version=_CONVERTED_PARAMETER_JSON_SCHEMA,
                row_count=1,
            )
    converted = pd.DataFrame.from_records(converted_records).sort_values("path")
    if set(converted["record_type"]) != {"summary"}:
        raise RuntimeError(f"Gold summary conversion failed: {estimate_id}")

    old_manifest = manifest_path.read_bytes()
    _archive_gold_file(root, manifest_path, old_manifest)
    _replace_manifest(manifest_path, converted)
    result = {
        **stored_summary,
        **estimate_manifest_reference(root, estimate_id),
    }
    return result


def reconcile_gold_run_manifest(
    root: Path,
    run_id: str,
    models: dict[int, tuple[dict[str, Any], pd.DataFrame]],
    *,
    cleanup_legacy: bool = True,
) -> bool:
    """Rebuild the run catalog under the compute lock and report estimate manifest changes."""
    records = [
        record
        for summary, inference in models.values()
        for record in _summary_catalog_records(root, run_id, summary, inference)
    ]
    output = pd.DataFrame.from_records(records).sort_values("path")
    path = root / "gold" / "_metadata" / "regime_engine" / f"run_id={run_id}" / "manifest.parquet"
    if path.is_file():
        _archive_gold_file(root, path)
    _replace_manifest(path, output)
    if cleanup_legacy:
        _cleanup_unreferenced_legacy_gold_artifacts(root)
    return any(
        record["gold_estimate_manifest_sha256"]
        != models[record["k"]][0]["gold_estimate_manifest_sha256"]
        for record in records
    )


def _cleanup_unreferenced_legacy_gold_artifacts(root: Path) -> None:
    """Move unreferenced historical timelines out of the active Medallion tree."""
    catalog_root = root / "gold" / "_metadata" / "regime_engine"
    referenced: set[str] = set()
    for manifest_path in catalog_root.glob("*/manifest.parquet"):
        try:
            manifest = pd.read_parquet(manifest_path)
        except Exception as exc:
            raise RuntimeError(f"Cannot verify active Gold catalog: {manifest_path}") from exc
        if not manifest.empty:
            referenced.update(manifest["path"].astype(str))
    archive_manifests = [
        _external_archive_root(root) / "files" / "gold" / "_metadata" / "regime_engine",
        root.resolve().parent
        / ".regime-engine-archive"
        / "summary-only-v1"
        / "files"
        / "gold"
        / "_metadata"
        / "regime_engine",
    ]
    archived_paths = {
        path
        for archive_root in archive_manifests
        for path in archive_root.glob("estimate_id=*/[0-9a-f]*.parquet")
    }
    for archive_path in sorted(archived_paths):
        try:
            previous = pd.read_parquet(archive_path)
        except Exception as exc:
            raise RuntimeError(
                f"Cannot read archived Gold estimate manifest: {archive_path}"
            ) from exc
        legacy = previous.loc[previous["record_type"] == "state_timeline"]
        for record in legacy.to_dict(orient="records"):
            relative = str(record["path"])
            if relative in referenced:
                continue
            active = _gold_artifact_path(root, str(record["estimate_id"]), relative)
            if not active.exists():
                continue
            if sha256_file(active) != str(record["sha256"]):
                raise RuntimeError(f"Historical Gold timeline changed before archival: {active}")
            _archive_gold_file(root, active)
            active.unlink()


def migrate_gold_summaries(root: Path) -> dict[str, int]:
    """Migrate every existing Gold estimate and run catalog to summary-only records."""
    catalog_root = root / "gold" / "_metadata" / "regime_engine"
    estimates: dict[str, tuple[dict[str, Any], pd.DataFrame]] = {}
    converted_count = 0
    for manifest_path in sorted(catalog_root.glob("estimate_id=*/manifest.parquet")):
        estimate_id = manifest_path.parent.name.removeprefix("estimate_id=")
        before = pd.read_parquet(manifest_path)
        was_legacy = set(before["record_type"]) != {"summary"} or ("artifact_type" not in before)
        summary, inference = load_existing_estimate(
            root, estimate_id, {"estimate_id": estimate_id}
        ) or (
            None,
            None,
        )
        if summary is None or inference is None:
            raise RuntimeError(f"Gold estimate is incomplete: {estimate_id}")
        summary = convert_gold_estimate_to_summary(root, estimate_id, summary, inference)
        estimates[estimate_id] = (summary, inference)
        converted_count += int(was_legacy)

    run_count = 0
    migrated_paths = list(catalog_root.glob("estimate_id=*/manifest.parquet"))
    for run_directory in sorted(path for path in catalog_root.glob("run_id=*") if path.is_dir()):
        run_id = run_directory.name.removeprefix("run_id=")
        manifest_path = run_directory / "manifest.parquet"
        run_json_path = run_directory / "run.json"
        metadata = (
            json.loads(run_json_path.read_text(encoding="utf-8")) if run_json_path.is_file() else {}
        )
        completed = metadata.get("completed_ks")
        if completed == []:
            continue
        before = pd.read_parquet(manifest_path) if manifest_path.is_file() else pd.DataFrame()
        catalog_ids: dict[int, set[str]] = {}
        if not before.empty:
            for k, estimate_id in before[["k", "estimate_id"]].itertuples(index=False, name=None):
                catalog_ids.setdefault(int(k), set()).add(str(estimate_id))
        declared_ids = metadata.get("estimate_ids", {})
        if completed is None:
            # Older catalogs identify completed artifacts when run metadata only lists plans.
            completed = sorted(catalog_ids) or [
                int(k) for k, estimate_id in declared_ids.items() if estimate_id in estimates
            ]
        models: dict[int, tuple[dict[str, Any], pd.DataFrame]] = {}
        for k in completed:
            estimate_id = declared_ids.get(str(k))
            if estimate_id is None and len(catalog_ids.get(k, ())) == 1:
                estimate_id = next(iter(catalog_ids[k]))
            if estimate_id not in estimates or int(estimates[estimate_id][0]["k"]) != k:
                raise RuntimeError(
                    f"Gold run {run_id} is missing completed K={k} estimate {estimate_id}"
                )
            models[k] = estimates[estimate_id]
        if not models:
            continue
        if (
            before.empty
            or set(before["record_type"]) != {"summary"}
            or "artifact_type" not in before
        ):
            run_count += 1
        reconcile_gold_run_manifest(root, run_id, models, cleanup_legacy=False)
        migrated_paths.append(manifest_path)
    _cleanup_unreferenced_legacy_gold_artifacts(root)

    for manifest_path in migrated_paths:
        current = pd.read_parquet(manifest_path)
        if set(current["record_type"]) != {"summary"}:
            raise RuntimeError(f"Gold catalog still exposes non-summary records: {manifest_path}")
        if "artifact_type" not in current or _LEGACY_INFERENCE_SCHEMA in set(
            current["schema_version"]
        ):
            raise RuntimeError(f"Gold catalog still exposes legacy inference: {manifest_path}")
    return {
        "estimates": len(estimates),
        "converted_estimates": converted_count,
        "run_catalogs": run_count,
    }


def _replace_run_json(path: Path, payload: bytes, *, preserve_previous: bool) -> None:
    if preserve_previous and path.exists():
        previous = path.read_bytes()
        if previous == payload:
            return
        _archive_previous(path, previous, hashlib.sha256(previous).hexdigest())
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise


def write_publication_receipt(
    root: Path, run_id: str, receipt: dict[str, Any], *, preserve_previous: bool = False
) -> None:
    path = root / "gold" / "_metadata" / "regime_engine" / f"run_id={run_id}" / "publication.json"
    _replace_run_json(
        path, canonical_json(_json_value(receipt)), preserve_previous=preserve_previous
    )


def write_run_status(
    root: Path,
    run_id: str,
    as_of_date: date,
    selected_ks: tuple[int, ...],
    completed_ks: list[int],
    status: str,
    failures: dict[int | str, str],
    lineage: dict[str, Any],
    *,
    preserve_previous: bool = False,
) -> None:
    path = root / "gold" / "_metadata" / "regime_engine" / f"run_id={run_id}" / "run.json"
    record = {
        "run_id": run_id,
        "as_of_date": as_of_date.isoformat(),
        "selected_ks": list(selected_ks),
        "completed_ks": completed_ks,
        "status": status,
        "failures": {str(key): value for key, value in failures.items()},
        "lineage": lineage,
        "estimate_ids": lineage.get("estimate_ids", {}),
        "source_sha256": lineage.get("source_sha256"),
        "images_created": False,
    }
    _replace_run_json(
        path, canonical_json(_json_value(record)), preserve_previous=preserve_previous
    )


def content_sha256(payload: Any) -> str:
    return hashlib.sha256(canonical_json(_json_value(payload))).hexdigest()
