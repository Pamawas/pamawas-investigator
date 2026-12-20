"""Execute telemetry queries through the shared admission and evidence boundary."""

import asyncio
import json
import math
import re
from datetime import UTC, datetime, timedelta

from adapters import PrometheusError
from models import IncidentContext
from service.prometheus_admission import (
    COUNTER_FUNCTION_ON_GAUGE,
    PrometheusAdmission,
    PrometheusAdmissionError,
    admit_prometheus_query,
    counter_function_uses_gauge,
    normalized_promql,
    prometheus_metric_descriptor,
    scoped_metric_expression,
    source_prometheus_scope,
)
from service.provider_schema import exact_selector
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
) -> tuple[str, str, str, str | None] | None:
    """Use the effective window for a lookup and the recorded window for a stored result."""
    expression = arguments.get("promql")
    scope = arguments.get("scope")
    if not isinstance(expression, str) or (scope is not None and not isinstance(scope, str)):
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
    return normalized_promql(expression), start, end, scope


def prometheus_repeat_key(
    arguments: dict,
    context: IncidentContext | None = None,
) -> tuple[str, str, str, str | None] | None:
    """Window-drift-insensitive identity for repeat detection.

    On an open incident the effective end of a query advances with wall clock,
    so a model re-issuing the same PromQL next turn sends a slightly later
    `end`. The exact-window key then never matches `seen_calls` and the repeat
    cache is bypassed — one production run issued 48 bare re-queries of two
    expressions this way. Requests whose start is at the incident floor and
    whose end is at the incident ceiling are the same question regardless of
    which second `now` had advanced to; a genuinely different window still
    yields a different key.
    """
    key = prometheus_query_key(arguments, context, now=datetime.now(UTC))
    if key is None:
        key = prometheus_query_key(arguments)
    if key is None:
        return None
    expression, start, end, scope = key
    if context is None or not context.started_at or context.resolved_at is not None:
        return key
    try:
        requested_end = parse_time(arguments.get("end"))
    except (KeyError, ValueError, AttributeError):
        return key
    if requested_end >= datetime.now(UTC) - timedelta(seconds=120):
        end = "live"
    return expression, start, end, scope


def _prometheus_admission(
    expression: str, context: IncidentContext | None, metadata: dict | None, scope: str | None,
) -> PrometheusAdmission | dict | None:
    admission = None
    # The full investigation path always pins a catalog. Standalone adapter
    # callers and historical verification helpers may have no incident scope.
    try:
        if context is not None and context.telemetry_catalog_revision_id:
            admission = admit_prometheus_query(expression, context, scope)
        if counter_function_uses_gauge(expression, metadata):
            raise PrometheusAdmissionError(COUNTER_FUNCTION_ON_GAUGE)
    except PrometheusAdmissionError as exc:
        required = source_prometheus_scope(context) if context else {}
        result = {
            "status": "error",
            "reason": exc.reason,
            "required_matchers": required,
            "_admission_rejected": bool(context and context.telemetry_catalog_revision_id),
        }
        if context and context.prometheus_scopes is not None:
            result["available_scopes"] = sorted(context.prometheus_scopes)
        if exc.reason == COUNTER_FUNCTION_ON_GAUGE:
            result["error"] = "Query the gauge directly or use a function that accepts gauges."
        elif required:
            # A bare reason code cost the model turns: it re-issued selectors
            # that were outside scope and then fell into a discovery loop. Tell
            # it the exact matchers to add, and offer a scoped expression when
            # one can be derived.
            matchers = ", ".join(f'{key}="{value}"' for key, value in sorted(required.items()))
            result["error"] = (
                "Selector is outside the incident's scope. Add these exact matchers "
                f"inside the braces: {matchers}. Then query a metric that exists for "
                "the target (find_prometheus_metrics if you have not listed one yet)."
            )
            suggestion = _scoped_expression_suggestion(expression, context)
            if suggestion:
                result["suggested_promql"] = suggestion
        return result
    return admission


def _scoped_expression_suggestion(expression: str, context: IncidentContext | None) -> str | None:
    """Return a scope-correct expression for the first metric in `expression`."""
    if context is None:
        return None
    for name in re.findall(r"(?<![a-zA-Z0-9_:])([a-zA-Z_:][a-zA-Z0-9_:]*)\s*\{", expression or ""):
        descriptor = prometheus_metric_descriptor(context, name)
        if not descriptor:
            continue
        suggested = scoped_metric_expression(name, descriptor, context)
        if suggested:
            return suggested
    return None


async def _verify_metric_names(adapter, admission: PrometheusAdmission, arguments: dict) -> dict:
    """Confirm each metric missing from the metadata catalog in the scoped series index."""
    probes = {
        selector.metric + exact_selector({
            key: value for key, value in selector.exact.items() if key != "__name__"
        })
        for selector in admission.unregistered
    }
    if len(probes) > 8:
        return {"status": "error", "reason": "prometheus_series_discovery_limit"}
    try:
        async with asyncio.timeout(6):
            rows = await adapter.query_series(sorted(probes), arguments["start"], arguments["end"])
    except (PrometheusError, TimeoutError):
        return {"status": "error", "reason": "prometheus_series_unavailable"}
    for selector in admission.unregistered:
        if not any(isinstance(row, dict) and row.get("__name__") == selector.metric
                   and all(row.get(key) == value for key, value in selector.exact.items())
                   for row in rows):
            return {"status": "empty", "reason": "no_series_for_subject"}
    return {}


def _mark_prometheus_scope(result: dict, scope: str, context: IncidentContext) -> None:
    result["signal_role"] = "scoped"
    if scope == "node":
        result["incident_relationship"] = f"on the related node ({context.prometheus_related_host})"
    elif scope == "cluster":
        result["incident_relationship"] = "within the incident's cluster"


async def query_prometheus_observations(
    adapter, arguments: dict, context: IncidentContext | None, metadata: dict | None = None,
) -> dict:
    expression = arguments["promql"]
    scope = arguments.get("scope")
    admission = _prometheus_admission(expression, context, metadata, scope)
    if isinstance(admission, dict):
        return admission

    bounds = _query_bounds(arguments, context)
    if isinstance(bounds, dict):
        return bounds
    if admission and admission.unregistered:
        if unavailable := await _verify_metric_names(adapter, admission, arguments):
            return unavailable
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
    if admission and admission.scope is not None:
        _mark_prometheus_scope(observations, admission.scope, context)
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
