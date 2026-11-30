"""Execute telemetry queries through the shared admission and evidence boundary."""

from datetime import UTC, datetime

from models import IncidentContext
from service.prometheus_admission import (
    PrometheusAdmissionError,
    admit_prometheus_query,
    source_prometheus_scope,
)
from service.telemetry_observations import (
    admitted_observations,
    bound_query_window,
)


def _query_bounds(arguments: dict, context: IncidentContext | None) -> tuple[float, float] | dict:
    try:
        return bound_query_window(arguments, context, datetime.now(UTC))
    except ValueError as exc:
        return {"status": "error", "reason": "invalid_telemetry_window", "error": str(exc)}


async def query_prometheus_observations(
    adapter, arguments: dict, context: IncidentContext | None, metadata: dict | None = None,
) -> dict:
    expression = arguments["promql"]
    admission = None
    # The full investigation path always pins a catalog. Standalone adapter
    # callers and historical verification helpers may have no incident scope.
    if context is not None and context.telemetry_catalog_revision_id:
        try:
            admission = admit_prometheus_query(expression, context)
        except PrometheusAdmissionError as exc:
            return {"status": "error", "reason": exc.reason,
                    "required_matchers": source_prometheus_scope(context)}

    bounds = _query_bounds(arguments, context)
    if isinstance(bounds, dict):
        return bounds
    result = await adapter.query_range(expression, arguments["start"], arguments["end"])
    if admission is not None and metadata is None:
        metrics = admission.metrics
        if len(metrics) == 1:
            catalog = (context.telemetry_catalog or {}).get("prometheus", {})
            metadata = catalog.get(metrics[0])
    return admitted_observations(
        result, "prometheus", bounds, admission.matches_series if admission else lambda _: True,
        coverage=admission.coverage() if admission else None, metadata=metadata,
    )


async def query_loki_observations(
    adapter, arguments: dict, context: IncidentContext | None, coverage: dict
) -> dict:
    bounds = _query_bounds(arguments, context)
    if isinstance(bounds, dict):
        return bounds
    result = await adapter.query_range(
        arguments["logql"], arguments["start"], arguments["end"], arguments["limit"]
    )
    label, value = coverage["label"], coverage["value"]
    if result.get("status") == "success":
        data = result.get("data")
        streams = data.get("result") if isinstance(data, dict) else None
        if not isinstance(streams, list) or any(
            not isinstance(stream, dict) or not isinstance(stream.get("stream"), dict)
            or stream["stream"].get(label) != value for stream in streams
        ):
            return {"status": "error", "reason": "loki_result_outside_validated_target"}
    return admitted_observations(
        result, "loki", bounds, lambda labels: labels.get(label) == value, coverage=coverage,
    )
