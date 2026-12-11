"""Investigation quality counters by bounded alert family."""

from prometheus_client import Counter

from models import EvidenceSource, EvidenceType, Finding, ToolResult

quality_runs = Counter(
    "pamawas_investigator_quality_runs_total",
    "Completed investigations counted once for each applicable quality result",
    ["family", "result"],
)
quality_queries = Counter(
    "pamawas_investigator_quality_queries_total",
    "Telemetry query requests from completed investigations, including cached repeats",
    ["family", "kind"],
)
quality_tool_calls = Counter(
    "pamawas_investigator_quality_tool_calls_total",
    "Tool calls from completed investigations, including repeats and submission attempts",
    ["family"],
)
quality_provider_gaps = Counter(
    "pamawas_investigator_quality_provider_gaps_total",
    "Provider coverage gaps recorded in completed investigations",
    ["family", "provider", "reason"],
)

DATA_QUERY_NAMES = frozenset({"query_prometheus", "query_loki"})
PROVIDER_GAP_DETAIL = "recorded query coverage reason="
_RESULTS = ("completed", "submit_called", "telemetry_fact", "causal_finding", "specific_next_check")
_GAP_REASONS = frozenset({
    "circuit_breaker_open",
    "discovery_only",
    "incident_context_missing",
    "incident_target_or_window_missing",
    "invalid_telemetry_window",
    "live_probe_unavailable",
    "loki_result_outside_validated_target",
    "loki_selector_missing_validated_target",
    "no_exact_target_label_match",
    "no_matching_metrics_in_scope",
    "no_relevant_observations",
    "no_series_for_subject",
    "no_stream_for_subject",
    "not_queried",
    "prometheus_counter_function_on_gauge",
    "prometheus_exact_selector_required",
    "prometheus_metric_outside_incident_domain",
    "prometheus_metric_outside_pinned_catalog",
    "prometheus_scope_unavailable",
    "prometheus_series_discovery_timeout",
    "prometheus_series_unavailable",
    "prometheus_selector_conflicts_with_source_labels",
    "prometheus_selector_missing_incident_target",
    "prometheus_selector_missing_discovered_binding",
    "prometheus_selector_missing_subject_scope",
    "prometheus_selector_outside_incident_scope",
    "prometheus_selector_outside_source_instance",
    "provider_label_catalog_unavailable",
    "query_failed",
    "subject_identity_unavailable",
})


def initialize_investigation_quality(families: tuple[str, ...]) -> None:
    """Expose zero-valued counters before Prometheus scrapes the first completion."""
    for family in families:
        for result in _RESULTS:
            quality_runs.labels(family, result)
        quality_queries.labels(family, "fresh")
        quality_queries.labels(family, "repeat")
        quality_tool_calls.labels(family)


def record_investigation_quality(
    family: str,
    findings: list[Finding],
    tool_calls: list[ToolResult],
    *,
    submit_attempts: int = 0,
    repeated_calls: int = 0,
    repeated_queries: int = 0,
) -> None:
    telemetry_sources = {EvidenceSource.PROMETHEUS, EvidenceSource.LOKI}
    results = {
        "completed": True,
        "submit_called": submit_attempts > 0,
        "telemetry_fact": any(
            finding.type is EvidenceType.FACT and finding.source in telemetry_sources
            for finding in findings
        ),
        "causal_finding": any(
            finding.type in {EvidenceType.LIKELY_CAUSE, EvidenceType.HYPOTHESIS}
            for finding in findings
        ),
        "specific_next_check": any(
            finding.type is EvidenceType.RECOMMENDATION and (
                finding.recommendation_policy is not None
                or finding.source_detail == "alert family next check"
            ) for finding in findings
        ),
    }
    for result, counted in results.items():
        quality_runs.labels(family, result).inc(int(counted))
    queries = sum(call.tool_name in DATA_QUERY_NAMES for call in tool_calls)
    quality_queries.labels(family, "fresh").inc(queries)
    quality_queries.labels(family, "repeat").inc(repeated_queries)
    quality_tool_calls.labels(family).inc(len(tool_calls) + repeated_calls + submit_attempts)

    for finding in findings:
        reason = finding.source_detail.removeprefix(PROVIDER_GAP_DETAIL)
        if (
            finding.type is EvidenceType.UNKNOWN and finding.source in telemetry_sources
            and reason != finding.source_detail
        ):
            quality_provider_gaps.labels(
                family, finding.source.value, reason if reason in _GAP_REASONS else "other",
            ).inc()
