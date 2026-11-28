from __future__ import annotations

import math
import os
import re
from pathlib import Path, PurePosixPath

_MOUNT_ESCAPE = re.compile(r"\\([0-7]{3})")


def _unescape_mount_field(value: str) -> str:
    return _MOUNT_ESCAPE.sub(lambda match: chr(int(match.group(1), 8)), value)


def _cgroup_directories(
    proc_cgroup_path: Path, mountinfo_path: Path
) -> list[tuple[int, Path, Path]]:
    """Map this process's cgroup paths to their mounts.

    Each tuple contains the cgroup version, the process directory, and the
    mount point. The third value bounds ancestor traversal to the mount.
    """
    try:
        cgroup_entries = proc_cgroup_path.read_text(encoding="ascii").splitlines()
        mount_entries = mountinfo_path.read_text(encoding="ascii").splitlines()
    except OSError:
        return []

    process_paths: dict[int, str] = {}
    for entry in cgroup_entries:
        fields = entry.split(":", 2)
        if len(fields) != 3:
            continue
        _, controllers, cgroup_path = fields
        if not controllers:
            process_paths[2] = cgroup_path
        elif "cpu" in controllers.split(","):
            process_paths[1] = cgroup_path

    directories: list[tuple[int, Path, Path]] = []
    for entry in mount_entries:
        sections = entry.split(" - ", 1)
        if len(sections) != 2:
            continue
        mount_fields = sections[0].split()
        filesystem_fields = sections[1].split()
        if len(mount_fields) < 6 or len(filesystem_fields) < 3:
            continue
        filesystem = filesystem_fields[0]
        version = 2 if filesystem == "cgroup2" else 1 if filesystem == "cgroup" else 0
        if not version or version not in process_paths:
            continue
        if version == 1:
            controllers = set(filesystem_fields[2].split(","))
            controllers.update(mount_fields[5].split(","))
            if "cpu" not in controllers:
                continue

        mount_root = PurePosixPath(_unescape_mount_field(mount_fields[3]))
        mount_point = Path(_unescape_mount_field(mount_fields[4]))
        process_path = PurePosixPath(process_paths[version])
        try:
            relative_path = process_path.relative_to(mount_root)
        except ValueError:
            continue
        directories.append((version, mount_point / str(relative_path), mount_point))
    return directories


def _ancestor_directories(directory: Path, mount_point: Path):
    try:
        relative_path = directory.relative_to(mount_point)
    except ValueError:
        return
    current = directory
    yield current
    for _ in relative_path.parts:
        current = current.parent
        yield current


def _quota_from_files(directory: Path, version: int) -> float | None:
    try:
        if version == 2:
            return _quota_from_v2_file(directory / "cpu.max")
        else:
            quota = int((directory / "cpu.cfs_quota_us").read_text(encoding="ascii").strip())
            period = int((directory / "cpu.cfs_period_us").read_text(encoding="ascii").strip())
    except OSError, ValueError:
        return None
    if quota <= 0 or period <= 0:
        return None
    return quota / period


def _quota_from_v2_file(path: Path) -> float | None:
    try:
        quota_text, period_text = path.read_text(encoding="ascii").split()
        if quota_text == "max":
            return None
        quota, period = int(quota_text), int(period_text)
    except OSError, ValueError:
        return None
    if quota <= 0 or period <= 0:
        return None
    return quota / period


def available_cpu_count(
    cpu_max_path: Path = Path("/sys/fs/cgroup/cpu.max"),
    quota_path: Path = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"),
    period_path: Path = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us"),
    proc_cgroup_path: Path = Path("/proc/self/cgroup"),
    mountinfo_path: Path = Path("/proc/self/mountinfo"),
) -> int:
    """Return CPUs available to this process, respecting affinity and cgroup quotas."""
    process_count = getattr(os, "process_cpu_count", None)
    limits = [count for count in (process_count() if process_count else None,) if count]
    if hasattr(os, "sched_getaffinity"):
        limits.append(len(os.sched_getaffinity(0)))
    limits.append(os.cpu_count() or 1)
    available = max(1, min(limits))

    quotas = [
        quota
        for version, process_directory, mount_point in _cgroup_directories(
            proc_cgroup_path, mountinfo_path
        )
        for directory in _ancestor_directories(process_directory, mount_point)
        if (quota := _quota_from_files(directory, version)) is not None
    ]

    # Keep the explicit paths useful to callers that supply synthetic cgroup
    # files, and as a fallback on systems without proc cgroup metadata.
    quota = _quota_from_v2_file(cpu_max_path)
    if quota is not None:
        quotas.append(quota)
    try:
        legacy_quota = int(quota_path.read_text(encoding="ascii").strip())
        legacy_period = int(period_path.read_text(encoding="ascii").strip())
        if legacy_quota > 0 and legacy_period > 0:
            quotas.append(legacy_quota / legacy_period)
    except OSError, ValueError:
        pass

    if quotas:
        available = min(available, max(1, math.ceil(min(quotas))))
    return max(1, available)


def parse_cpu_count(value: str) -> int:
    if value.strip().lower() in {"auto", "max"}:
        return available_cpu_count()
    try:
        cpus = int(value)
    except ValueError as exc:
        raise ValueError("--cpus must be a positive integer or 'auto'") from exc
    if cpus <= 0:
        raise ValueError("--cpus must be a positive integer or 'auto'")
    return cpus
