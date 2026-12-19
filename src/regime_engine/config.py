from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_FEATURE_SOURCE = "raw_features"
load_dotenv(REPO_ROOT / ".env", override=False)


def _env_int(name: str, default: int) -> int:
    try:
        value = int(os.environ.get(name, str(default)))
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _env_path(name: str, default: str) -> Path:
    return Path(os.environ.get(name, default)).expanduser().resolve()


def _env_date(name: str, default: date) -> date:
    value = os.environ.get(name, default.isoformat())
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an ISO date (YYYY-MM-DD)") from exc
    if parsed.isoformat() != value:
        raise ValueError(f"{name} must be an ISO date (YYYY-MM-DD)")
    return parsed


@dataclass(frozen=True)
class DatabaseSettings:
    host: str
    port: int
    database: str
    user: str
    password_file: Path


@dataclass(frozen=True)
class Settings:
    source: DatabaseSettings
    destination: DatabaseSettings
    source_schema: str
    source_relation: str
    destination_schema: str
    policy_path: Path
    medallion_dir: Path
    log_dir: Path
    max_source_age_days: int
    training_start_date: date
    identity_policy_path: Path | None = None


def get_settings() -> Settings:
    secret_root = Path.home() / ".config" / "regime-engine"
    identity_policy_path = os.environ.get("REGIME_IDENTITY_POLICY_PATH")
    return Settings(
        source=DatabaseSettings(
            host=os.environ.get("MACRO_DB_HOST", "10.10.1.3"),
            port=_env_int("MACRO_DB_PORT", 5432),
            database=os.environ.get("MACRO_DB_NAME", "macro_loader"),
            user=os.environ.get("MACRO_DB_USER", "macro_reader"),
            password_file=_env_path(
                "MACRO_DB_PASSWORD_FILE", str(secret_root / "macro_reader_password")
            ),
        ),
        destination=DatabaseSettings(
            host=os.environ.get("REGIME_DB_HOST", "10.10.1.3"),
            port=_env_int("REGIME_DB_PORT", 5432),
            database=os.environ.get("REGIME_DB_NAME", "regime_engine"),
            user=os.environ.get("REGIME_DB_USER", "regime_writer"),
            password_file=_env_path(
                "REGIME_DB_PASSWORD_FILE", str(secret_root / "regime_writer_password")
            ),
        ),
        source_schema=os.environ.get("MACRO_DB_SCHEMA", "macro_loader"),
        source_relation=os.environ.get("MACRO_DB_RELATION", RAW_FEATURE_SOURCE),
        destination_schema=os.environ.get("REGIME_DB_SCHEMA", "regime_engine"),
        policy_path=REPO_ROOT / "data" / "engine_eval_feature_policy_v1.json",
        medallion_dir=_env_path("XDL_MEDALLION_ROOT", str(REPO_ROOT / "lake")),
        log_dir=_env_path("REGIME_LOG_DIR", str(REPO_ROOT / ".logs")),
        max_source_age_days=_env_int("REGIME_MAX_SOURCE_AGE_DAYS", 7),
        training_start_date=_env_date("REGIME_TRAINING_START_DATE", date(2006, 1, 1)),
        identity_policy_path=(
            Path(identity_policy_path).expanduser().resolve() if identity_policy_path else None
        ),
    )


def read_password(password_file: Path) -> str:
    if not password_file.is_file():
        raise FileNotFoundError(f"Database password file is missing: {password_file}")
    if os.name == "posix" and password_file.stat().st_mode & 0o077:
        raise PermissionError(f"Database password file must have mode 0600: {password_file}")
    password = password_file.read_text(encoding="utf-8").rstrip("\r\n")
    if not password:
        raise ValueError(f"Database password file is empty: {password_file}")
    return password
