import logging
import time
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import openai
import pytest

from adapters.circuit_breaker import CircuitBreaker, CircuitState
from models import (
    ConditionReference,
    EvidenceSource,
    EvidenceType,
    Finding,
    IncidentContext,
    InvestigationState,
    ToolResult,
)
from service.catalog_refresh import CatalogRefreshWorker
from service.investigator import (
    _ensure_causal_verdict,
    _finalize_findings,
    _ground_findings_in_data_queries,
    _is_reasoning_preamble,
    _logs_from_tool_calls,
    _metrics_from_tool_calls,
)
from service.prometheus_admission import scoped_alert_expression


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "incident_id, title, identity_label, target, measurement, metric_name, at",
    [
        (
            "inc_0b16e879", "PostgreSQL Slow Query", "instance", "postgres-0",
            "2.17 seconds/query", None, "2026-12-02T05:14:40+00:00",
        ),
        ("inc_4cbc65e6", "Ceph OSD High Latency", "ceph_daemon", "osd.0", "400.45 ms",
         "ceph_osd_apply_latency_ms", "2026-12-02T05:15:20+00:00"),
    ],
)
async def test_provider_failure_persists_available_observations(
    investigator, incident_id, title, identity_label, target, measurement, metric_name, at,
):
    labels = {identity_label: target, "alertname": title}
    event = {"id": "firing", "timestamp": at, "status": "firing", "labels": labels,
             "raw_payload": {"commonAnnotations": {"value": measurement}}}
    if metric_name:
        event["expression"] = metric_name
    context = IncidentContext(
        incident_id, title, started_at=at, evaluated_at=datetime.fromisoformat(at),
        affected_services=[target], events=[event], telemetry_catalog_revision_id="tcr_replay",
        telemetry_catalog={"prometheus": {metric_name: {"name": metric_name, "unit": "ms"}}
                           if metric_name else {}},
        condition_ref=ConditionReference(
            1, "grafana", "managed_alerting", "alert_rule", "rule", "condition", labels=labels,
        ),
    )
    adapter = SimpleNamespace(query_range=AsyncMock(return_value={
        "status": "success", "data": {"result": [{
            "metric": {identity_label: target},
            "values": [[datetime.fromisoformat(at).timestamp(), "400.45"]],
        }]},
    }))
    investigator.tools._prometheus_adapter = adapter
    investigator.tools._loki_adapter = None
    investigator.config.investigation_timeout_seconds = 120
    investigator.config.truncation_limit = 8192
    investigator.persistence = MagicMock()
    investigator.persistence.create_investigation_run.return_value = ("irun_replay", True)
    investigator.persistence.get_run_retry_state.return_value = {
        "status": "running", "attempts": 0, "max_attempts": 5,
    }

    clients = [MagicMock(), MagicMock()]
    for client, status in zip(clients, (404, 503), strict=True):
        response = httpx.Response(
            status, request=httpx.Request("POST", "https://model.example/v1/chat/completions"),
        )
        client.chat.completions.create.side_effect = openai.APIStatusError(
            "endpoint unavailable", response=response, body={},
        )
    investigator.llm.clients = clients
    investigator.llm.models = ["primary", "fallback"]
    investigator.llm.MAX_RETRIES = 1
    state = InvestigationState(incident_id, [], [], max_tool_calls=8)
    findings = await investigator._run_investigation_loop(
        incident_id, "replay", state, context, time.monotonic() + 600,
    )

    assert any(finding.source is EvidenceSource.ALERT and measurement.split()[0] in finding.content
               for finding in findings)
    assert any(finding.source is EvidenceSource.PROMETHEUS and finding.type is EvidenceType.FACT
               for finding in findings) == bool(metric_name)
    assert any(finding.content == "Investigation limited. Model provider unavailable."
               for finding in findings)
    # A provider outage is transient: the run is re-scheduled, not completed.
    investigator.persistence.schedule_investigation_retry.assert_called_once()
    retry_kwargs = investigator.persistence.schedule_investigation_retry.call_args
    assert retry_kwargs.kwargs["error"] == "llm_provider_unavailable"
    assert retry_kwargs.kwargs["next_retry_at"] is not None
    assert all(
        call.kwargs.get("status") != "completed"
        for call in investigator.persistence.update_run_status.call_args_list
    )
    for client in clients:
        client.chat.completions.create.assert_called_once()


def metric_call(expression: str, value: str = "1", metadata: dict | None = None) -> ToolResult:
    return ToolResult(
        "query_prometheus",
        {"promql": expression, "start": "s", "end": "e"},
        {
            "status": "success",
            "metric_metadata": metadata or {},
            "data": {"result": [{"metric": {}, "values": [[1, value]]}]},
        },
        1,
    )


def log_call(selector: str, line: str, labels: dict | None = None) -> ToolResult:
    return ToolResult(
        "query_loki",
        {"logql": selector, "start": "s", "end": "e"},
        {
            "status": "success",
            "data": {"result": [{"stream": labels or {}, "values": [["1", line]]}]},
        },
        1,
    )


def test_postgres_rejects_mysql_metrics_and_netbird_logs():
    context = IncidentContext(
        "inc_pg",
        "PostgreSQL Slow Query",
        affected_services=["postgres"],
        telemetry_catalog={
            "prometheus": {
                "pg_stat_statements_mean_exec_time": {
                    "name": "pg_stat_statements_mean_exec_time",
                    "help": "PostgreSQL query duration",
                    "_search_text": "PostgreSQL query duration",
                },
                "mysql_global_status_last_query_cost": {
                    "name": "mysql_global_status_last_query_cost",
                    "help": "MySQL query cost",
                    "_search_text": "MySQL query cost",
                },
            },
            "loki": {},
        },
    )
    calls = [
        metric_call("pg_stat_statements_mean_exec_time"),
        metric_call("mysql_global_status_last_query_cost"),
        log_call('{app="postgres"}', "postgres slow statement duration 3s"),
        log_call('{app="netbird"}', "netbird peer connection error"),
    ]

    findings = _ground_findings_in_data_queries([], calls, context)
    details = " ".join(finding.source_detail for finding in findings)
    contents = " ".join(finding.content for finding in findings).lower()

    assert "pg_stat_statements" in details
    assert "mysql_global_status" not in details
    assert "postgres slow statement" in contents
    assert "netbird" not in contents


def test_traefik_rejects_webhook_metrics_and_unrelated_queue_logs():
    context = IncidentContext(
        "inc_traefik", "Traefik High Latency", affected_services=["monitoring-prometheus"]
    )
    calls = [
        metric_call("traefik_service_request_duration_seconds"),
        metric_call("apiserver_admission_webhook_admission_duration_seconds"),
        log_call(
            '{app="monitoring-prometheus"}',
            "traefik upstream timeout caused high request latency",
        ),
        log_call('{app="monitoring-prometheus"}', "nuq.queue_scrape completed normally"),
    ]

    findings = _ground_findings_in_data_queries([], calls, context)
    rendered = " ".join(
        [
            *(finding.source_detail for finding in findings),
            *(finding.content for finding in findings),
        ]
    ).lower()

    assert "traefik_service_request_duration" in rendered
    assert "admission_webhook" not in rendered
    assert "nuq.queue_scrape" not in rendered


def test_zero_score_telemetry_is_not_admitted_as_incident_evidence():
    context = IncidentContext(
        "inc_pg",
        "PostgreSQL Slow Query",
        affected_services=["postgres"],
    )
    calls = [
        metric_call("ambient_temperature_celsius"),
        log_call('{job="backup-agent"}', "filesystem snapshot completed normally"),
    ]

    findings = _ground_findings_in_data_queries([], calls, context)

    assert findings == []


def test_contextless_telemetry_is_not_admitted_as_incident_evidence():
    calls = [
        metric_call('up{target="api"}'),
        log_call('{service="api"}', "api restarted after timeout"),
    ]

    assert _ground_findings_in_data_queries([], calls) == []


def test_recovered_telemetry_without_validated_target_coverage_is_not_evidence():
    context = IncidentContext(
        "inc_coverage",
        "Vendor latency",
        affected_services=["alpha-target"],
    )
    metric = metric_call('vendor_latency{scope="alpha-target"}', "82")
    metric.result["signal_role"] = "recovered_primary"
    metric.result["target_coverage"] = {
        "validated": False,
        "reason": "no_stream_for_subject",
    }
    log = log_call(
        '{scope="alpha-target"}',
        "vendor request exceeded latency threshold",
    )
    log.result["signal_role"] = "recovered_target"
    log.result["target_coverage"] = {
        "validated": False,
        "reason": "no_stream_for_subject",
    }

    assert _ground_findings_in_data_queries([], [metric, log], context) == []
    assert _metrics_from_tool_calls([metric]) == []
    assert _logs_from_tool_calls([log]) == []


def test_ceph_capacity_is_excluded_from_latency_evidence():
    context = IncidentContext("inc_ceph", "Ceph OSD High Latency", affected_services=["osd.1"])
    findings = _ground_findings_in_data_queries(
        [],
        [
            metric_call("ceph_cluster_total_used_bytes", "1099511627776", {"unit": "bytes"}),
            metric_call("ceph_osd_apply_latency_ms", "87", {"unit": "ms"}),
        ],
        context,
    )

    rendered = " ".join(finding.source_detail for finding in findings)
    assert "ceph_osd_apply_latency_ms" in rendered
    assert "ceph_cluster_total_used_bytes" not in rendered


def test_short_reasoning_note_is_never_a_finding():
    assert _is_reasoning_preamble("Let me query Loki for matching backend logs.")


def test_positive_telemetry_never_independently_declares_recovery():
    context = IncidentContext(
        "inc_capacity",
        "Capacity condition",
        status="open",
        affected_services=["worker-service"],
    )
    findings = _ground_findings_in_data_queries(
        [], [metric_call('active_capacity{service="worker-service"}', "1")], context
    )

    assert findings
    assert all(finding.source is not EvidenceSource.ALERT for finding in findings)
    assert all("recovery" not in finding.content.lower() for finding in findings)


def test_two_distinct_prometheus_facts_can_support_likely_cause():
    findings = [
        Finding(
            EvidenceType.FACT,
            "Vendor queue depth rose before request latency.",
            EvidenceSource.PROMETHEUS,
            1.0,
            "query_prometheus: vendor_queue_depth",
        ),
        Finding(
            EvidenceType.FACT,
            "Vendor worker saturation increased during the same interval.",
            EvidenceSource.PROMETHEUS,
            1.0,
            "query_prometheus: vendor_worker_saturation",
        ),
        Finding(
            EvidenceType.LIKELY_CAUSE,
            "Vendor worker saturation delayed queue processing and caused request latency.",
            EvidenceSource.LLM,
            0.9,
        ),
    ]

    completed = _ensure_causal_verdict(findings, [])
    causal = [finding for finding in completed if finding.type == EvidenceType.LIKELY_CAUSE]
    assert len(causal) == 1
    assert causal[0].confidence == 0.75
    assert causal[0].supports_evidence == [0, 1]


def test_provider_pair_does_not_make_unrelated_fact_causal_support():
    findings = [
        Finding(
            EvidenceType.FACT,
            "Vendor request latency increased.",
            EvidenceSource.PROMETHEUS,
            1.0,
            "query_prometheus: vendor_request_latency",
        ),
        Finding(
            EvidenceType.FACT,
            "The nightly backup completed successfully.",
            EvidenceSource.LOKI,
            1.0,
            "query_loki: backup",
        ),
        Finding(
            EvidenceType.LIKELY_CAUSE,
            "Worker saturation caused vendor request latency.",
            EvidenceSource.LLM,
            0.9,
        ),
    ]

    completed = _ensure_causal_verdict(findings, [])
    assert completed[-1].type == EvidenceType.UNKNOWN


def test_full_finalizer_accepts_same_provider_independent_mechanism_support():
    context = IncidentContext(
        "inc_generic",
        "Vendor request degradation",
        affected_services=["alpha-target"],
    )
    calls = [
        metric_call(
            'vendor_request_latency_seconds{tenant="alpha-target"}',
            "4.2",
        ),
        metric_call(
            'vendor_request_worker_saturation_ratio{tenant="alpha-target"}',
            "0.94",
        ),
    ]
    submitted = [
        Finding(
            EvidenceType.LIKELY_CAUSE,
            "Vendor request worker saturation increased request latency.",
            EvidenceSource.LLM,
            0.9,
        )
    ]

    finalized = _finalize_findings(
        submitted,
        calls,
        context,
        context.incident_id,
        verification=False,
    )

    facts = [finding for finding in finalized if finding.type is EvidenceType.FACT]
    causes = [
        finding for finding in finalized if finding.type is EvidenceType.LIKELY_CAUSE
    ]
    assert len(facts) == 2
    assert len(causes) == 1
    assert causes[0].supports_evidence == [0, 1]


def test_metric_caption_does_not_borrow_incident_title():
    context = IncidentContext("inc_queue", "Database Queue Latency", affected_services=["db"])
    findings = _ground_findings_in_data_queries(
        [], [metric_call('nuq_queue_depth{service="db"}', "12")], context
    )

    assert findings[0].content.startswith("Nuq queue depth peaked")
    assert not findings[0].content.startswith("Database Queue Latency")


def test_target_down_keeps_failed_scrape_before_healthy_latest_sample():
    context = IncidentContext("inc_scrape", "Prometheus Target Down", affected_services=["tunnel"])
    call = metric_call('up{job="tunnel",instance="target:2000"}')
    call.result["data"]["result"][0]["values"] = [[1, "0"], [2, "1"], [3, "1"], [4, "1"]]

    findings = _finalize_findings([], [call], context, context.incident_id, False)

    assert "1 of 4 retained samples failed (up=0)" in findings[0].content
    assert "Latest sample was healthy (up=1)" in findings[0].content
    assert findings[-1].content.startswith("Check Prometheus Targets")


def test_memory_ratio_and_alert_measurement_keep_distinct_units():
    context = IncidentContext(
        "inc_mem", "Linux Node High Memory", affected_services=["node-a"],
        events=[{"id": "e1", "timestamp": "2026-11-30T22:23:30Z", "status": "firing",
                 "measurement": {"value": 85.02, "unit": "%"}}],
    )
    call = metric_call(
        '100 * (node_memory_Active_bytes{instance="node-a"} / '
        'node_memory_MemTotal_bytes{instance="node-a"})',
        "71.384752",
    )

    findings = _ground_findings_in_data_queries([], [call], context)

    assert "85.02%" in findings[0].content
    assert "as a share of" in findings[1].content
    assert "71.38%" in findings[1].content


def test_mysql_slow_query_report_keeps_counter_ahead_of_configuration():
    context = IncidentContext(
        "inc_mysql", "MySQL Slow Query Rate High", affected_services=["mariadb-0"],
        events=[{"id": "e1", "status": "firing", "measurement": {
            "value": 68, "unit": "slow queries/5m",
        }}],
    )
    calls = [
        metric_call(
            'mysql_global_variables_log_slow_query{instance="mariadb-0"}', "0",
            {"help": "Generic gauge metric from SHOW GLOBAL VARIABLES."},
        ),
        metric_call('mysql_global_status_slow_queries{instance="mariadb-0"}', "121"),
    ]

    findings = _ground_findings_in_data_queries([], calls, context)

    assert "68 slow queries/5m" in findings[0].content
    assert "mysql_global_status_slow_queries" in findings[1].source_detail
    assert all("log_slow_query" not in finding.source_detail for finding in findings)


def test_image_pull_payload_names_workload_and_distinguishes_unqueried_loki():
    reference = ConditionReference(
        version=1, source="grafana", evaluator="managed_alerting", resource_type="alert_rule",
        resource_id="image-pull", instance_id="instance", tenant_id="1",
        labels={
            "namespace": "workers", "pod": "worker-f8c", "container": "agent",
            "reason": "ImagePullBackOff", "datasource_uid": "prometheus", "ref_id": "A",
        },
    )
    context = IncidentContext("inc_image", "Kubernetes Image Pull Error", condition_ref=reference)
    blocked = ToolResult(
        "query_prometheus", {},
        {"status": "error", "reason": "prometheus_selector_outside_source_instance"}, 0,
    )

    findings = _finalize_findings([], [blocked], context, context.incident_id, False)

    assert "ImagePullBackOff for container agent in pod workers/worker-f8c" in findings[0].content
    gaps = [finding for finding in findings if finding.source is EvidenceSource.PROMETHEUS]
    assert len(gaps) == 1
    assert gaps[0].source_detail.endswith("reason=prometheus_selector_outside_source_instance")
    assert any(finding.content == "Loki was not queried." for finding in findings)


def test_alert_expression_replay_binds_the_exact_instance_without_alert_metadata():
    labels = {
        "instance": "target:2000", "job": "tunnel", "ref_id": "A", "datasource_uid": "prometheus",
    }
    reference = ConditionReference(
        version=1, source="grafana", evaluator="managed_alerting", resource_type="alert_rule",
        resource_id="scrape", instance_id="instance", tenant_id="1", labels=labels,
    )
    context = IncidentContext(
        "inc_scrape", "Prometheus Target Down", condition_ref=reference,
        events=[{"expression": "up", "labels": labels}],
    )

    assert scoped_alert_expression(context) == 'up{instance="target:2000",job="tunnel"}'
    context.events[0]["labels"] = {**labels, "instance": "neighbour:2000"}
    assert scoped_alert_expression(context) is None


def test_ceph_latency_only_does_not_support_disk_bottleneck():
    context = IncidentContext("inc_ceph", "Ceph OSD High Latency", affected_services=["osd.0"])
    calls = [
        metric_call('ceph_osd_apply_latency_ms{ceph_daemon="osd.0"}', "1683"),
        metric_call('ceph_osd_commit_latency_ms{ceph_daemon="osd.0"}', "1683"),
    ]
    hypothesis = Finding(
        EvidenceType.HYPOTHESIS,
        "The latency spike was caused by a temporary disk I/O bottleneck, as evidenced by "
        "synchronized apply and commit latency.",
        EvidenceSource.LLM,
        0.6,
    )

    findings = _finalize_findings([hypothesis], calls, context, context.incident_id, False)

    assert any("1,683 ms" in finding.content for finding in findings)
    assert any(finding.content.startswith("Root cause unknown.") for finding in findings)
    assert all(finding.type is not EvidenceType.HYPOTHESIS for finding in findings)


def test_circuit_breaker_stdlib_logging_does_not_raise(caplog):
    caplog.set_level(logging.INFO)
    breaker = CircuitBreaker(
        "prometheus", failure_threshold=1, timeout_seconds=0, half_open_max_calls=1
    )

    breaker.record_failure()
    assert breaker.state == CircuitState.OPEN
    assert breaker.allow_call()
    assert breaker.state == CircuitState.HALF_OPEN
    breaker.record_success()

    assert breaker.state == CircuitState.CLOSED
    assert "breaker=prometheus" in caplog.text


@pytest.mark.asyncio
async def test_investigator_pins_last_published_catalog_without_waiting(investigator):
    persistence = MagicMock()
    persistence.load_pinned_telemetry_catalog.return_value = None
    persistence.pin_telemetry_catalog_revision.return_value = {
        "revision_id": "tcr_abc",
        "content_hash": "abc",
        "entry_count": 2,
        "catalog": {
            "prometheus": {
                "pg_stat_statements_mean_exec_time": {
                    "name": "pg_stat_statements_mean_exec_time",
                    "help": "PostgreSQL query duration",
                    "_search_text": "PostgreSQL query duration",
                }
            },
            "loki": {"app": {"name": "app", "_search_text": "app"}},
        },
    }
    investigator.persistence = persistence
    investigator.catalog_refresh = MagicMock()
    context = IncidentContext("inc", "PostgreSQL Slow Query")

    await investigator._ensure_catalog_available(context, "irun_1")

    investigator.catalog_refresh.request_refresh.assert_called_once_with()
    persistence.claim_telemetry_catalog_refresh.assert_not_called()
    assert "pg_stat_statements_mean_exec_time" in context.telemetry_catalog["prometheus"]
    assert context.telemetry_catalog_revision_id == "tcr_abc"
    persistence.pin_telemetry_catalog_revision.assert_called_once_with("irun_1")


@pytest.mark.asyncio
async def test_catalog_refresh_handles_each_provider_independently(investigator):
    persistence = MagicMock()
    persistence.claim_telemetry_catalog_refresh.side_effect = lambda provider, _: provider
    investigator.tools._prometheus_adapter.query_metric_catalog = AsyncMock(
        side_effect=RuntimeError("provider unavailable")
    )
    investigator.tools._loki_adapter.query_labels = AsyncMock(
        return_value={"status": "success", "data": ["target"]}
    )
    worker = CatalogRefreshWorker(persistence, investigator.tools, 86_400)

    await worker.refresh_due()

    persistence.store_telemetry_catalog.assert_called_once_with(
        "loki", "label", [{"name": "target"}], "loki"
    )
    persistence.mark_telemetry_catalog_refresh_failed.assert_called_once_with(
        "prometheus", "RuntimeError", "prometheus"
    )


@pytest.mark.asyncio
async def test_retry_reuses_pinned_catalog_without_live_refresh(investigator):
    persistence = MagicMock()
    persistence.load_pinned_telemetry_catalog.return_value = {
        "revision_id": "tcr_original",
        "content_hash": "original-hash",
        "entry_count": 1,
        "catalog": {
            "prometheus": {
                "vendor_queue_depth": {
                    "name": "vendor_queue_depth",
                    "_search_text": "vendor queue depth",
                }
            },
            "loki": {},
        },
    }
    investigator.persistence = persistence
    context = IncidentContext("inc", "Vendor queue latency")

    await investigator._ensure_catalog_available(context, "irun_retry")

    assert context.telemetry_catalog_revision_id == "tcr_original"
    assert "vendor_queue_depth" in context.telemetry_catalog["prometheus"]
    persistence.claim_telemetry_catalog_refresh.assert_not_called()
    persistence.pin_telemetry_catalog_revision.assert_not_called()
