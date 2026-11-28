from __future__ import annotations

import fcntl
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def compute_lock(root: Path) -> Iterator[None]:
    """Prevent duplicate work across concurrent CLI and cron processes."""
    lock_dir = root / "lake-locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(lock_dir, 0o700)
    path = lock_dir / "regime-engine-compute.lock"
    descriptor = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    os.chmod(path, 0o600)
    with os.fdopen(descriptor, "a+b") as stream:
        # Queue independently scheduled K jobs instead of skipping a cutoff
        # when another process is already computing it.
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
