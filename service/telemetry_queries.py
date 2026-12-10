"""Execute telemetry queries through the shared admission and evidence boundary."""

import json
import math
import re
from datetime import UTC, datetime

from models import IncidentContext
from service.prometheus_admission import (
    COUNTER_FUNCTION_ON_GAUGE,
    PrometheusAdmissionError,
    admit_prometheus_query,
    counter_function_uses_gauge,
    normalized_promql,
    prometheus_metric_descriptor,
    source_prometheus_scope,
)
from service.telemetry_observations import (
    admitted_observations,
    bound_query_window,
    parse_time,
)


def _query_bounds(arguments: dict, context: IncidentContext | None) -> tuple[float, float] | dict:
    try:
        return bound_query_window(arguments, context, datetime.now(UTC))
    except ValueError as exc:
        return {"status": "error", "reason": "invalid_telemetry_window", "error": str(exc)}


def prometheus_query_key(
    arguments: dict,
    context: IncidentContext | None = None,
    *,
    now: datetime | None = None,
) -> tuple[str, str, str] | None:
    """Use the effective window for a lookup and the recorded window for a stored result."""
    expression = arguments.get("promql")
    if not isinstance(expression, str):
        return None
    try:
        if now is not None:
            arguments = dict(arguments)
            bound_query_window(arguments, context, now)
        start, end = (
            parse_time(arguments.get(key)).astimezone(UTC).isoformat()
            for key in ("start", "end")
        )
    except (KeyError, ValueError):
        return None
    return normalized_promql(expression), start, end


async def query_prometheus_observations(
    adapter, arguments: dict, context: IncidentContext | None, metadata: dict | None = None,
) -> dict:
    expression = arguments["promql"]
    admission = None
    # The full investigation path always pins a catalog. Standalone adapter
    # callers and historical verification helpers may have no incident scope.
    try:
        if context is not None and context.telemetry_catalog_revision_id:
            admission = admit_prometheus_query(expression, context)
        if counter_function_uses_gauge(expression, metadata):
            raise PrometheusAdmissionError(COUNTER_FUNCTION_ON_GAUGE)
    except PrometheusAdmissionError as exc:
        result = {
            "status": "error",
            "reason": exc.reason,
            "required_matchers": source_prometheus_scope(context) if context else {},
        }
        if context and context.prometheus_bindings:
            result["discovered_matchers"] = context.prometheus_bindings
        if exc.reason == COUNTER_FUNCTION_ON_GAUGE:
            result["error"] = "Query the gauge directly or use a function that accepts gauges."
        return result

    bounds = _query_bounds(arguments, context)
    if isinstance(bounds, dict):
        return bounds
    result = await adapter.query_range(expression, arguments["start"], arguments["end"])
    if admission is not None and metadata is None:
        metrics = admission.metrics
        if len(metrics) == 1:
            metadata = prometheus_metric_descriptor(context, metrics[0])
    observations = admitted_observations(
        result, "prometheus", bounds, admission.matches_series if admission else lambda _: True,
        coverage=admission.coverage() if admission else None, metadata=metadata,
    )
    if metadata and (relationship := metadata.get("relationship")):
        observations["incident_relationship"] = relationship
    return observations


async def query_loki_observations(
    adapter, arguments: dict, context: IncidentContext | None, coverage: dict
) -> dict:
    bounds = _query_bounds(arguments, context)
    if isinstance(bounds, dict):
        return bounds
    result = await adapter.query_range(
        arguments["logql"], arguments["start"], arguments["end"], arguments["limit"]
    )
    scope = coverage.get("stream_scope") or {coverage["label"]: coverage["value"]}

    def matches(labels: dict) -> bool:
        return all(labels.get(key) == value for key, value in scope.items())

    if result.get("status") == "success":
        data = result.get("data")
        streams = data.get("result") if isinstance(data, dict) else None
        if not isinstance(streams, list) or any(
            not isinstance(stream, dict) or not isinstance(stream.get("stream"), dict)
            or not matches(stream["stream"]) for stream in streams
        ):
            return {"status": "error", "reason": "loki_result_outside_validated_target"}
        if coverage.get("method") == "structured_log_target":
            streams = [_filter_structured_log_stream(stream, coverage) for stream in streams]
            result = {**result, "data": {**data, "result": streams}}
    return admitted_observations(
        result, "loki", bounds, matches, coverage=coverage,
    )


def _field_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]", "", key.lower())


def _structured_log_observation(line: str, keys: set[str], target: str) -> str | None:
    try:
        records = [json.loads(line)]
    except (TypeError, ValueError, RecursionError):
        return None
    for _ in range(4):
        nested = []
        for record in records:
            if not isinstance(record, dict):
                continue
            for key, value in sorted(record.items()):
                if _field_key(key) in keys and value == target:
                    measurements = [
                        f"{name}={number}" for name, number in sorted(record.items())
                        if type(number) in (int, float) and abs(number) <= 1e18
                        and math.isfinite(number) and len(name) <= 64
                        and any(
                            term in _field_key(name) for term in ("duration", "latency", "status")
                        )
                    ]
                    observation = f"Structured log matched {key}={target}"
                    return ". ".join([observation, *measurements[:3]])
                if isinstance(value, dict):
                    nested.append(value)
        records = nested
    return None


def _filter_structured_log_stream(stream: dict, coverage: dict) -> dict:
    # A substring filter keeps the backend query small. Evidence requires an
    # exact value on a field corresponding to an incident identity label.
    keys = {
        _field_key(label) + suffix for label in coverage["target_labels"]
        for suffix in ("", "name", "id")
    }
    points = [
        [point[0], observation]
        for point in stream.get("values", [])
        if isinstance(point, list) and len(point) >= 2
        and (observation := _structured_log_observation(point[1], keys, coverage["target_value"]))
    ]
    return {**stream, "values": points}
