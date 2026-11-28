from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta

WEEKDAYS = {
    "mon": 0,
    "tue": 1,
    "wed": 2,
    "thu": 3,
    "fri": 4,
    "sat": 5,
    "sun": 6,
}


def latest_closed_weekday(day_name: str, now: datetime | None = None) -> date:
    try:
        target_weekday = WEEKDAYS[day_name.strip().lower()[:3]]
    except KeyError as exc:
        raise ValueError(f"Unknown weekday: {day_name}") from exc
    now = now or datetime.now(UTC)
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    current_date = now.astimezone(UTC).date()
    days_back = (current_date.weekday() - target_weekday) % 7
    if days_back == 0:
        days_back = 7
    return current_date - timedelta(days=days_back)


def exclusive_cutoff(as_of_date: date) -> datetime:
    return datetime.combine(as_of_date + timedelta(days=1), time.min, tzinfo=UTC)


def validate_closed_tuesday(as_of_date: date, now: datetime | None = None) -> None:
    if as_of_date.weekday() != WEEKDAYS["tue"]:
        raise ValueError(f"Point-in-time estimate date must be a Tuesday: {as_of_date}")
    current = (now or datetime.now(UTC)).astimezone(UTC)
    if exclusive_cutoff(as_of_date) > current:
        raise ValueError(f"Tuesday cutoff is not closed yet: {as_of_date}")
