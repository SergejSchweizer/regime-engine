from __future__ import annotations

import fcntl
import gzip
import logging
import os
import re
import shutil
import time
from datetime import UTC, datetime, timedelta
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path
from tempfile import NamedTemporaryFile

_ROTATED = re.compile(
    r"^(regime-engine(?:-k[45]|-summary-migration)?)\.log\.(\d{4}-\d{2}-\d{2})"
    r"(?:\.(\d+))?(\.gz)?$"
)
_LOG_STEMS = (
    "regime-engine",
    "regime-engine-k4",
    "regime-engine-k5",
    "regime-engine-summary-migration",
)


class ForwardingHandler(logging.Handler):
    def __init__(self, target: logging.Logger) -> None:
        super().__init__(level=logging.DEBUG)
        self.target = target

    def emit(self, record: logging.LogRecord) -> None:
        self.target.log(
            record.levelno,
            "component_log logger=%s message=%s",
            record.name,
            record.getMessage(),
        )


class GzipTimedRotatingFileHandler(TimedRotatingFileHandler):
    def __init__(self, filename: Path) -> None:
        super().__init__(
            filename,
            when="midnight",
            interval=1,
            backupCount=0,
            encoding="utf-8",
            utc=True,
        )
        os.chmod(filename, 0o600)

    def doRollover(self) -> None:
        super().doRollover()
        os.chmod(self.baseFilename, 0o600)
        log_stem = Path(self.baseFilename).name.removesuffix(".log")
        archive_logs(Path(self.baseFilename).parent, log_stem=log_stem)


def _compress_log(source: Path, archive: Path) -> None:
    temporary = NamedTemporaryFile(dir=archive.parent, prefix=".regime-engine-", delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary, source.open("rb") as log:
            os.fchmod(temporary.fileno(), 0o600)
            with gzip.GzipFile(filename="", mode="wb", fileobj=temporary) as compressed:
                shutil.copyfileobj(log, compressed)
        # A hard link publishes the finished file atomically and fails if the name is taken.
        candidate = archive
        suffix = 1
        while True:
            try:
                candidate.hardlink_to(temporary_path)
                break
            except FileExistsError:
                candidate = archive.with_name(f"{archive.stem}.{suffix}{archive.suffix}")
                suffix += 1
        source.unlink()
    finally:
        temporary_path.unlink()


def archive_logs(log_dir: Path, now: datetime | None = None, log_stem: str | None = None) -> None:
    now = now or datetime.now(UTC)
    archive_after = now - timedelta(days=21)
    delete_after = now - timedelta(days=111)
    lock_path = log_dir / ".regime-engine-retention.lock"
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    os.chmod(lock_path, 0o600)
    with os.fdopen(descriptor, "a+b") as lock_stream:
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX)
        try:
            # Archive a stale base log for other jobs. The selected base log is
            # about to be opened by the caller and remains active.
            for stem in _LOG_STEMS:
                base = log_dir / f"{stem}.log"
                if stem == log_stem or not base.is_file():
                    continue
                modified = datetime.fromtimestamp(base.stat().st_mtime, UTC)
                if modified < archive_after:
                    dated = base.with_name(f"{base.name}.{modified:%Y-%m-%d}")
                    compressed = dated.with_name(f"{dated.name}.gz")
                    if modified.replace(hour=0, minute=0, second=0, microsecond=0) < delete_after:
                        base.unlink()
                    else:
                        _compress_log(base, compressed)

            for path in log_dir.glob("regime-engine*.log.*"):
                match = _ROTATED.fullmatch(path.name)
                if not match:
                    continue
                rotated_date = datetime.strptime(match.group(2), "%Y-%m-%d").replace(tzinfo=UTC)
                if rotated_date < delete_after:
                    path.unlink(missing_ok=True)
                elif rotated_date < archive_after and not match.group(4):
                    compressed = path.with_name(f"{path.name}.gz")
                    _compress_log(path, compressed)
        finally:
            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)


def configure_logging(log_dir: Path, log_name: str = "regime-engine.log") -> logging.Logger:
    if not re.fullmatch(r"regime-engine(?:-k[45]|-summary-migration)?\.log", log_name):
        raise ValueError(f"Unsupported log file name: {log_name}")
    log_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(log_dir, 0o700)
    archive_logs(log_dir, log_stem=log_name.removesuffix(".log"))
    logger = logging.getLogger("regime_engine")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    formatter = logging.Formatter(
        "%(asctime)sZ %(levelname)s %(name)s %(message)s", datefmt="%Y-%m-%dT%H:%M:%S"
    )
    formatter.converter = time.gmtime
    file_handler = GzipTimedRotatingFileHandler(log_dir / log_name)
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    logger.propagate = False
    component_logger = logging.getLogger("hmmlearn")
    component_logger.handlers.clear()
    component_logger.setLevel(logging.DEBUG)
    component_logger.addHandler(ForwardingHandler(logger))
    component_logger.propagate = False
    return logger
