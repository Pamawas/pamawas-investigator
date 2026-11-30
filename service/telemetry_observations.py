"""Time bounds and the durable representation of admitted telemetry."""

import json
import math
from collections.abc import Callable
from datetime import datetime, timedelta
from decimal import Decimal, InvalidOperation
from typing import Any

from models import IncidentContext

OBSERVATION_VERSION = 1
MAX_OBSERVATION_BYTES = 40 * 1024
_MAX_POINTS_PER_SERIES = 24
_INCIDENT_PADDING = timedelta(minutes=5)


def observation_metadata(descriptor: dict) -> dict[str, str]:
    """Retain the metadata used for evidence identity and unit rendering."""
    fields = ("name", "type", "unit", "help", "result_unit", "expression_unit", "_search_text")
    return {
        key: str(descriptor[key])[:512].replace("\x00", "").encode("utf-8", "replace").decode()
        for key in fields if descriptor.get(key) is not None
    }


def parse_time(value: Any) -> datetime:
    if not isinstance(value, str):
        raise ValueError("Query timestamps must be strings in RFC3339 format")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Query timestamps must include a timezone")
    return parsed


def incident_window(context: IncidentContext, now: datetime) -> tuple[datetime, datetime]:
    start = parse_time(context.started_at) - _INCIDENT_PADDING
    end = parse_time(context.resolved_at) if context.resolved_at else context.evaluated_at or now
    return start, min(end + _INCIDENT_PADDING, now)


def bound_query_window(
    arguments: dict, context: IncidentContext | None, now: datetime
) -> tuple[float, float]:
    """Intersect the requested range with the incident window and collection time."""
    requested_start, requested_end = (parse_time(arguments[key]) for key in ("start", "end"))
    start, end = requested_start, min(requested_end, now)
    if context is not None and context.started_at:
        floor, ceiling = incident_window(context, now)
        start, end = max(start, floor), min(end, ceiling)
    if end <= start:
        raise ValueError("Query range has no overlap with the available incident window")
    if start != requested_start:
        arguments["start"] = start.isoformat()
    if end != requested_end:
        arguments["end"] = end.isoformat()
    return start.timestamp(), end.timestamp()


def _log_time(value: Any) -> Decimal:
    timestamp = Decimal(str(value))
    if not timestamp.is_finite():
        raise ValueError("Invalid Loki timestamp")
    return timestamp.scaleb(-9) if abs(timestamp) > 1e12 else timestamp


def _clean_point(
    point: Any, bounds: tuple[float, float] | tuple[Decimal, Decimal], logs: bool
) -> list | None:
    if not isinstance(point, list) or len(point) < 2:
        return None
    stamp, value = point[:2]
    try:
        timestamp = _log_time(stamp) if logs else float(stamp)
        if not bounds[0] <= timestamp <= bounds[1]:
            return None
        if logs:
            if not isinstance(value, str):
                return None
            line = value[:2000].replace("\x00", "").encode("utf-8", "replace").decode()
            return [str(stamp), line]
        number = float(value)
        return [timestamp, str(number)] if math.isfinite(number) else None
    except (TypeError, ValueError, OverflowError, InvalidOperation):
        return None


def _log_severity(point: list) -> int:
    return sum(word in point[1].lower() for word in ("error", "failed", "disconnect"))


def _representative_points(points: list[list], logs: bool) -> list[list]:
    """Keep the ends of a timeline and extrema needed by deterministic summaries."""
    points.sort(key=lambda point: _log_time(point[0]) if logs else point[0])
    if len(points) <= _MAX_POINTS_PER_SERIES:
        return points
    selected = {0, len(points) - 1}
    if not logs:
        selected.add(min(range(len(points)), key=lambda i: float(points[i][1])))
        selected.add(max(range(len(points)), key=lambda i: float(points[i][1])))
    else:
        selected.update(sorted(range(len(points)), key=lambda i: _log_severity(points[i]),
                               reverse=True)[:2])
    for i in range(1, _MAX_POINTS_PER_SERIES - 3):
        selected.add(i * (len(points) - 1) // (_MAX_POINTS_PER_SERIES - 3))
    return [points[i] for i in sorted(selected)]


def _series(
    row: Any, label_key: str, accept_labels: Callable[[dict], bool],
    bounds: tuple[float, float] | tuple[Decimal, Decimal],
) -> dict | None:
    labels = row.get(label_key) if isinstance(row, dict) else None
    if not isinstance(labels, dict) or not accept_labels(labels):
        return None
    logs = label_key == "stream"
    raw = row.get("values", [row.get("value")])
    if not isinstance(raw, list):
        return None
    points = [point for entry in raw if (point := _clean_point(entry, bounds, logs)) is not None]
    if not points:
        return None
    for key, value in labels.items():
        if not isinstance(key, str) or not isinstance(value, str) or "\x00" in key + value:
            return None
        try:
            key.encode("utf-8")
            value.encode("utf-8")
        except UnicodeEncodeError:
            return None
    return {label_key: labels, "values": _representative_points(points, logs)}


def _select_rows(rows: list[dict], remaining: int, logs: bool) -> list[dict]:
    selected = []
    for row in rows:
        while logs and len(row["values"]) > 2 and len(json.dumps(row).encode()) + 2 > remaining:
            row["values"].pop(1)
        if (size := len(json.dumps(row).encode()) + 2) <= remaining:
            selected.append(row)
            remaining -= size
    return selected


def admitted_observations(
    result: dict[str, Any], provider: str, bounds: tuple[float, float],
    accept_labels: Callable[[dict], bool], *, metadata: dict | None = None,
    coverage: dict | None = None,
) -> dict[str, Any]:
    """Produce one representation for the live evidence gate, model and checkpoint."""
    if result.get("status") != "success":
        return result
    logs = provider == "loki"
    label_key = "stream" if logs else "metric"
    data = result.get("data") or {}
    source = data.get("result") if isinstance(data, dict) else None
    if not isinstance(source, list):
        return {"status": "error", "reason": "invalid_telemetry_result"}
    sample_bounds = (Decimal(str(bounds[0])), Decimal(str(bounds[1]))) if logs else bounds
    rows = [
        row for item in source if (row := _series(item, label_key, accept_labels, sample_bounds))
    ]
    rows.sort(key=lambda row: json.dumps(row[label_key], sort_keys=True))
    envelope = {
        "status": "empty",
        "data": {"resultType": "streams" if logs else "matrix", "result": []},
        "observation_version": OBSERVATION_VERSION,
        "observation_window": list(bounds),
        "observations_omitted": len(rows),
        "reason": "no_admitted_observations",
    }
    if coverage:
        envelope["target_coverage"] = coverage
    if metadata:
        envelope["metric_metadata"] = observation_metadata(metadata)
    remaining = MAX_OBSERVATION_BYTES - len(json.dumps(envelope).encode())
    if remaining < 0:
        return {"status": "error", "reason": "telemetry_observation_budget_exceeded"}
    selected = _select_rows(rows, remaining, logs)
    envelope["data"]["result"] = selected
    if selected or (logs and not source):
        envelope["status"] = "success"
    if selected:
        del envelope["reason"]
    envelope["observations_omitted"] = len(rows) - len(selected)
    return envelope
