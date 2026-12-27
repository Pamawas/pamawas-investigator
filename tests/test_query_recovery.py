import json
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from models import (
    ConditionReference,
    EvidenceSource,
    EvidenceType,
    Finding,
    IncidentContext,
    ToolResult,
)
from service.investigator import (
    _ensure_causal_verdict_for_mode,
    _finalize_findings,
    _ground_findings_in_data_queries,
)
from service.query_recovery import QueryRecovery, loki_target_coverage


def context():
    return IncidentContext(
        "inc_recovery", "CPU", started_at="2026-11-23T11:35:10Z",
        resolved_at="2026-11-23T11:40:10Z", affected_services=["alpha-target", "metrics-job"],
        events=[{"labels": {"metric_scope": "alpha-target", "metric_job": "metrics-job"}}],
    )


@pytest.mark.asyncio
async def test_metric_recovery_uses_pinned_catalog_revision():
    incident = context()
    incident.telemetry_catalog_revision_id = "tcr_pinned"
    incident.telemetry_catalog_content_hash = "pinned-hash"
    incident.telemetry_catalog = {
        "prometheus": {
            "vendor_activity_seconds_total": {
                "name": "vendor_activity_seconds_total",
                "type": "counter",
                "unit": "seconds",
            }
        },
        "loki": {},
    }
    adapter = SimpleNamespace(query_metric_catalog=AsyncMock())
    recovery = QueryRecovery(SimpleNamespace(_prometheus_adapter=adapter), incident, 100)

    catalog = await recovery.metric_catalog()

    assert catalog[0]["name"] == "vendor_activity_seconds_total"
    adapter.query_metric_catalog.assert_not_awaited()


@pytest.mark.asyncio
async def test_loki_recovery_uses_its_own_keys_and_values():
    adapter = SimpleNamespace(
        query_labels=AsyncMock(return_value={"status": "success", "data": ["log_scope"]}),
        query_label_values=AsyncMock(return_value={"status": "success", "data": ["alpha-target"]}),
        query_range=AsyncMock(return_value={
            "status": "success", "data": {"result": [{
                "stream": {"log_scope": "alpha-target", "component": "worker"},
                "values": [["1795433800000000000", "worker restarted after timeout"]],
            }]},
        }),
    )
    recovery = QueryRecovery(SimpleNamespace(_loki_adapter=adapter), context(), 100)

    await recovery.recover_loki()

    adapter.query_range.assert_awaited_once_with(
        '{log_scope="alpha-target"}', "2026-11-23T11:30:10+00:00",
        "2026-11-23T11:45:10+00:00", 100,
    )
    grounded = _ground_findings_in_data_queries([], recovery.calls, recovery.context)
    assert "Worker restarted after timeout" in grounded[0].content
    assert "metric_job" not in grounded[0].source_detail


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "emitter_key, emitter, stream_key, target_key, target, field, wrapped",
    [
        ("component", "traefik", "kubernetes_container_name", "service",
         "metrics-stack@kubernetescrd", "ServiceName", True),
        ("process", "queue-dispatcher", "process_name", "queue",
         "jobs-europe", "queue_id", False),
    ],
)
async def test_structured_loki_records_require_exact_identity(
    emitter_key, emitter, stream_key, target_key, target, field, wrapped,
):
    start = "2026-12-01T06:29:40+00:00"
    stamp = str(int(datetime.fromisoformat(start).timestamp()) * 10**9)
    labels = {stream_key: emitter, "cluster": "production"}
    matched = {field: target, "duration_ms": 6590, "request_path": "/private"}
    if wrapped:
        matched = {"record": matched}
    adapter = SimpleNamespace(
        query_label_values=AsyncMock(side_effect=lambda label, **kwargs: {
            "status": "success", "data": [emitter] if label == stream_key else [],
        }),
        query_range=AsyncMock(return_value={"status": "success", "data": {"result": [{
            "stream": labels,
            "values": [
                [stamp, json.dumps(matched)],
                [stamp, json.dumps({field: target + "-other", "message": target})],
            ],
        }]}}),
    )
    context = IncidentContext(
        "inc_structured", "Request latency", started_at=start, resolved_at=start,
        affected_services=[target], telemetry_catalog_revision_id="tcr1",
        telemetry_catalog={"loki": {key: {} for key in labels}},
        condition_ref=ConditionReference(
            1, "alert-source", "rule", "alert_rule", "rule-1", "condition-1",
            labels={emitter_key: emitter, target_key: target, "cluster": "production"},
        ),
    )
    recovery = QueryRecovery(SimpleNamespace(_loki_adapter=adapter), context, 100)
    await recovery.recover_loki()

    query = recovery.calls[-1]
    assert query.arguments["logql"] == (
        f'{{cluster="production",{stream_key}="{emitter}"}} |= "{target}"'
    )
    points = query.result["data"]["result"][0]["values"]
    assert len(points) == 1
    assert f"{field}={target}" in points[0][1]
    assert "duration_ms=6590" in points[0][1]
    assert "/private" not in points[0][1]

    false_claim = Finding(
        EvidenceType.UNKNOWN, "Loki has no log coverage for this target.",
        EvidenceSource.SYSTEM, 0.0,
    )
    findings = _finalize_findings(
        [false_claim], recovery.calls, context, context.incident_id, False,
    )
    assert any(
        finding.type is EvidenceType.FACT and finding.source is EvidenceSource.LOKI
        for finding in findings
    )
    assert false_claim not in findings


@pytest.mark.asyncio
async def test_recovery_reuses_equivalent_prometheus_query(investigator):
    expression = 'up{instance="node-a"}'
    result = {"status": "success", "data": {"result": []}}
    prior = ToolResult("query_prometheus", {
        "promql": expression, "start": "2026-11-23T11:30:10Z", "end": "2026-11-23T11:45:10Z",
    }, result, 1)
    adapter = SimpleNamespace(query_range=AsyncMock())
    recovery = QueryRecovery(SimpleNamespace(_prometheus_adapter=adapter), context(), 10, [prior])
    repeated = {
        "promql": 'up { instance = "node-a" }',
        "start": "2026-11-23T18:30:10+07:00", "end": "2026-11-23T18:45:10+07:00",
    }
    repeated_result = await recovery._call_prometheus(
        repeated["promql"], repeated["start"], repeated["end"],
    )
    assert repeated_result == result
    assert investigator._call_signature("query_prometheus", repeated) == (
        investigator._call_signature("query_prometheus", prior.arguments)
    )
    assert await recovery._call_prometheus(
        repeated["promql"], "2026-11-23T18:29:00+07:00", "2026-11-23T18:47:00+07:00",
    ) == result
    assert recovery.calls == []
    adapter.query_range.assert_not_awaited()


@pytest.mark.asyncio
async def test_loki_recovery_stops_after_incident_identity_labels_do_not_match():
    """Missing Loki target coverage does not trigger unrelated label enumeration."""
    async def label_values(label, **_scope):
        values = {
            "instance": ["armbian-2", "koba-labs"],
            "job": ["system_journal", "kube_logs"],
        }
        return {"status": "success", "data": values[label]}

    adapter = SimpleNamespace(
        query_labels=AsyncMock(return_value={
            "status": "success",
            "data": ["boot_id", "cluster", "filename", "instance", "job"],
        }),
        query_label_values=AsyncMock(side_effect=label_values),
        query_range=AsyncMock(),
    )
    incident = IncidentContext(
        "inc_ceph",
        "Ceph OSD High Latency",
        started_at="2026-11-24T06:51:00Z",
        resolved_at="2026-11-24T06:52:00Z",
        affected_services=["10.1.1.4:9283", "osd.1"],
        events=[{"labels": {
            "instance": "10.1.1.4:9283",
            "job": "proxmox_ceph",
            "ceph_daemon": "osd.1",
        }}],
    )
    recovery = QueryRecovery(SimpleNamespace(_loki_adapter=adapter), incident, 100)

    await recovery.recover_loki()

    probed = [call.args[0] for call in adapter.query_label_values.await_args_list]
    # The incident's own identity is probed first, then the same values are
    # retried against other identity-shaped labels (a node alert says
    # `instance=kube-3` while the journal carries `node=kube-3`). What must not
    # happen is enumeration of unrelated provider dimensions: none of
    # `boot_id`, `filename` or `cluster` names an incident subject.
    assert probed[0] == "instance"
    assert set(probed) <= {"instance", "job", "node", "host", "service_name"}, probed
    assert "boot_id" not in probed and "filename" not in probed
    # A value the provider never returns for any label is still a coverage gap.
    adapter.query_range.assert_not_awaited()


@pytest.mark.asyncio
async def test_selector_discovers_arbitrary_provider_label_name():
    adapter = SimpleNamespace(
        query_labels=AsyncMock(return_value={
            "status": "success", "data": ["opaque_dimension"],
        }),
        query_label_values=AsyncMock(return_value={
            "status": "success", "data": ["alpha-target"],
        }),
        query_range=AsyncMock(return_value={"status": "success", "data": {"result": []}}),
    )
    incident = IncidentContext(
        "inc_arbitrary",
        "Arbitrary Alert",
        started_at="2026-11-24T06:51:00Z",
        resolved_at="2026-11-24T06:52:00Z",
        affected_services=["alpha-target"],
        events=[{"labels": {"different_source_key": "alpha-target"}}],
        telemetry_catalog={
            "prometheus": {},
            "loki": {"opaque_dimension": {"name": "opaque_dimension"}},
        },
        telemetry_catalog_revision_id="tcr_labels",
        telemetry_catalog_content_hash="labels-hash",
    )
    recovery = QueryRecovery(SimpleNamespace(_loki_adapter=adapter), incident, 100)

    await recovery.recover_loki()

    adapter.query_labels.assert_not_awaited()
    adapter.query_label_values.assert_awaited_once_with(
        "opaque_dimension",
        start="2026-11-24T06:46:00+00:00", end="2026-11-24T06:57:00+00:00",
        selector='{opaque_dimension="alpha-target"}',
    )
    adapter.query_range.assert_awaited_once_with(
        '{opaque_dimension="alpha-target"}',
        "2026-11-24T06:46:00+00:00",
        "2026-11-24T06:57:00+00:00",
        100,
    )


@pytest.mark.asyncio
async def test_counter_recovery_preserves_rate_query_and_meaningful_observations(monkeypatch):
    monkeypatch.setenv("TZ", "Asia/Jakarta")
    adapter = SimpleNamespace(
        query_metric_catalog=AsyncMock(return_value={"status": "success", "data": [{
            "name": "vendor_activity_seconds_total", "type": "counter", "unit": "seconds",
        }]}),
        query_range=AsyncMock(return_value={"status": "success", "data": {"result": [{
            "metric": {"metric_scope": "alpha-target", "phase": "busy"},
            "values": [[1795433700, "0.85"], [1795434000, "0.6"]],
        }]}}),
    )
    recovery = QueryRecovery(SimpleNamespace(_prometheus_adapter=adapter), context(), 100)
    original = 'vendor_activity_seconds_total{metric_scope="alpha-target"}'

    await recovery.counter_rate({"promql": original})

    executed = recovery.calls[-1]
    assert executed.arguments["promql"] == f"rate({original}[5m])"
    grounded = _ground_findings_in_data_queries([], recovery.calls, recovery.context)
    assert "0.85 seconds per second" in grounded[0].content
    assert "18:35:00 WIB" in grounded[0].content
    assert "{" not in grounded[0].content


@pytest.mark.asyncio
async def test_recovery_queries_primary_and_two_metadata_ranked_related_signals(monkeypatch):
    monkeypatch.setenv("TZ", "Asia/Jakarta")
    related_context = IncidentContext(
        "inc_related",
        "Vendor compute pressure",
        started_at="2026-11-23T11:35:10Z",
        resolved_at="2026-11-23T11:40:10Z",
        affected_services=["alpha-target", "metrics-job"],
        events=[{"labels": {
            "metric_scope": "alpha-target",
            "metric_job": "metrics-job",
        }}],
    )

    async def query_range(expression, _start, _end):
        values_by_expression = {
            'vendor_compute_utilization{metric_scope="alpha-target"}': (
                [1795433700, "85.6"], [1795434000, "63.51"]
            ),
            'vendor_compute_memory_available_bytes{metric_scope="alpha-target"}': (
                [1795433700, "2147483648"], [1795434000, "3221225472"]
            ),
            'rate(vendor_compute_storage_read_bytes_total{metric_scope="alpha-target"}[5m])': (
                [1795433700, "1048576"], [1795434000, "524288"]
            ),
        }
        return {
            "status": "success",
            "data": {"result": [{
                "metric": {"metric_scope": "alpha-target"},
                "values": list(values_by_expression[expression]),
            }]},
        }

    adapter = SimpleNamespace(
        query_labels=AsyncMock(return_value={
            "status": "success", "data": ["metric_scope"],
        }),
        query_label_values=AsyncMock(return_value={
            "status": "success", "data": ["alpha-target"],
        }),
        query_metric_catalog=AsyncMock(return_value={
            "status": "success",
            "data": [
                {
                    "name": "vendor_compute_utilization",
                    "type": "gauge",
                    "help": "Compute utilization",
                    "unit": "percent",
                },
                {
                    "name": "vendor_compute_memory_available_bytes",
                    "type": "gauge",
                    "help": "Available memory",
                    "unit": "bytes",
                },
                {
                    "name": "vendor_compute_storage_read_bytes_total",
                    "type": "counter",
                    "help": "Bytes read from storage",
                    "unit": "bytes",
                },
            ],
        }),
        query_range=AsyncMock(side_effect=query_range),
    )
    recovery = QueryRecovery(
        SimpleNamespace(_prometheus_adapter=adapter), related_context, 100
    )

    await recovery.recover_prometheus([
        {
            "name": "vendor_compute_utilization",
            "type": "gauge",
            "help": "Compute utilization",
            "unit": "percent",
        },
    ])

    assert [call.args[0] for call in adapter.query_range.await_args_list] == [
        'vendor_compute_utilization{metric_scope="alpha-target"}',
        'vendor_compute_memory_available_bytes{metric_scope="alpha-target"}',
        'rate(vendor_compute_storage_read_bytes_total{metric_scope="alpha-target"}[5m])',
    ]
    grounded = _ground_findings_in_data_queries([], recovery.calls, related_context)
    contents = " ".join(finding.content for finding in grounded)
    assert "85.6%" in contents
    assert "3.00 GiB" in contents
    assert "1.00 MiB per second" in contents


def test_partial_evidence_always_has_actions_and_a_causal_verdict():
    findings = [Finding(
        EvidenceType.UNKNOWN, "Loki unavailable after attempts", EvidenceSource.SYSTEM, 0.0,
    )]
    completed = _ensure_causal_verdict_for_mode(findings, [], False)
    assert any(finding.type == EvidenceType.RECOMMENDATION for finding in completed)
    assert any(
        finding.source_detail.startswith("causal-verdict enforcement")
        for finding in completed
    )
    assert any(finding.source_detail.endswith(":no_candidate") for finding in completed)


def test_weak_model_run_recovers_queries_and_keeps_actions(investigator):
    from tests.test_service import response, tool_call

    investigator._get_incident_context = MagicMock(return_value=context())
    investigator.tools._prometheus_adapter.query_metric_catalog = AsyncMock(
        return_value={"status": "success", "data": [{
            "name": "vendor_activity_seconds_total", "type": "counter", "unit": "seconds",
        }]}
    )
    investigator.tools._prometheus_adapter.query_range = AsyncMock(side_effect=[
        {"status": "success", "data": {"result": [{
            "metric": {"metric_scope": "alpha-target"},
            "values": [[1795433700, "40000"], [1795434000, "40500"]],
        }]}},
        {"status": "success", "data": {"result": [{
            "metric": {"metric_scope": "alpha-target"},
            "values": [[1795433700, "0.85"], [1795434000, "0.6"]],
        }]}},
    ])
    investigator.tools._loki_adapter.query_labels = AsyncMock(
        return_value={"status": "success", "data": ["log_scope"]}
    )
    investigator.tools._loki_adapter.query_label_values = AsyncMock(
        return_value={"status": "success", "data": ["alpha-target"]}
    )
    investigator.tools._loki_adapter.query_range = AsyncMock(return_value={
        "status": "success", "data": {"result": [{
            "stream": {"log_scope": "alpha-target"},
            "values": [["1795433800000000000", "worker restarted after timeout"]],
        }]},
    })
    investigator.llm.chat_completion = MagicMock(side_effect=[
        response(tool_calls=[tool_call("query_prometheus", {
            "promql": 'vendor_activity_seconds_total{metric_scope="alpha-target"}',
            "start": "2026-11-23T11:30:10Z", "end": "2026-11-23T11:45:10Z",
        })]),
        response(tool_calls=[tool_call("query_loki", {
            "logql": '{metric_job="metrics-job"}',
            "start": "2026-11-23T11:30:10Z", "end": "2026-11-23T11:45:10Z",
        })]),
        response('{"cause":"The workload restart may have contributed to the transient activity.",'
                 '"confidence":0.55}'),
    ])

    findings = investigator.investigate("inc_recovery")

    assert any(finding.type == EvidenceType.HYPOTHESIS for finding in findings)
    assert any(finding.type == EvidenceType.RECOMMENDATION for finding in findings)
    assert any("0.85 seconds per second" in finding.content for finding in findings)
    assert any("Worker restarted after timeout" in finding.content for finding in findings)
    assert not any("40500" in finding.content for finding in findings)
    assert investigator.tools._loki_adapter.query_range.await_count == 1


@pytest.mark.asyncio
async def test_recovery_does_not_query_without_a_validated_target():
    adapter = SimpleNamespace(
        query_labels=AsyncMock(return_value={"status": "success", "data": ["log_scope"]}),
        query_label_values=AsyncMock(
            return_value={"status": "success", "data": ["another-target"]}
        ),
        query_range=AsyncMock(),
    )
    recovery = QueryRecovery(SimpleNamespace(_loki_adapter=adapter), context(), 100)
    await recovery.recover_loki()
    adapter.query_range.assert_not_awaited()


@pytest.mark.asyncio
async def test_loki_probes_are_bounded_and_cached_even_for_an_old_incident():
    incident = IncidentContext(
        "inc", "Long provider outage", started_at="2026-11-21T11:00:00Z",
        resolved_at="2026-11-23T11:30:00Z", affected_services=["alpha-target"],
    )
    adapter = SimpleNamespace(
        query_labels=AsyncMock(return_value={
            "status": "success", "data": [f"label_{index:02d}" for index in range(20)],
        }),
        query_label_values=AsyncMock(return_value={"status": "success", "data": []}),
    )

    coverage = await loki_target_coverage(adapter, incident)
    assert coverage == {"validated": False, "reason": "no_stream_for_subject", "probes": 6}
    assert await loki_target_coverage(adapter, incident) == coverage
    assert adapter.query_label_values.await_count == 6
    first = adapter.query_label_values.await_args_list[0].kwargs
    assert first == {
        "start": "2026-11-23T05:35:00+00:00", "end": "2026-11-23T11:35:00+00:00",
        "selector": '{label_00="alpha-target"}',
    }


@pytest.mark.asyncio
async def test_condition_reference_target_label_is_preferred_over_broad_event_scope():
    async def label_values(label, **_scope):
        values = {
            "cluster": ["production"],
            "opaque_target": ["alpha-target"],
        }
        return {"status": "success", "data": values[label]}

    adapter = SimpleNamespace(
        query_labels=AsyncMock(return_value={
            "status": "success", "data": ["cluster", "opaque_target"],
        }),
        query_label_values=AsyncMock(side_effect=label_values),
        query_range=AsyncMock(return_value={"status": "success", "data": {"result": []}}),
    )
    incident = IncidentContext(
        "inc_condition_ref",
        "Arbitrary latency condition",
        started_at="2026-11-24T06:51:00Z",
        resolved_at="2026-11-24T06:52:00Z",
        affected_services=["alpha-target"],
        events=[{
            "labels": {"cluster": "production"},
            "condition_ref": {"labels": {"opaque_target": "alpha-target"}},
        }],
    )
    recovery = QueryRecovery(SimpleNamespace(_loki_adapter=adapter), incident, 100)

    await recovery.recover_loki()

    assert [call.args[0] for call in adapter.query_label_values.await_args_list] == [
        "opaque_target"
    ]
    adapter.query_range.assert_awaited_once_with(
        '{opaque_target="alpha-target"}',
        "2026-11-24T06:46:00+00:00",
        "2026-11-24T06:57:00+00:00",
        100,
    )


@pytest.mark.asyncio
async def test_broad_cluster_match_cannot_authorize_recovery_query():
    adapter = SimpleNamespace(
        query_labels=AsyncMock(return_value={"status": "success", "data": ["cluster"]}),
        query_label_values=AsyncMock(return_value={
            "status": "success", "data": ["production"],
        }),
        query_range=AsyncMock(),
    )
    incident = IncidentContext(
        "inc_broad_scope",
        "Gateway latency",
        started_at="2026-11-24T06:51:00Z",
        resolved_at="2026-11-24T06:52:00Z",
        affected_services=["checkout-api"],
        events=[{"labels": {"cluster": "production"}}],
    )
    recovery = QueryRecovery(SimpleNamespace(_loki_adapter=adapter), incident, 100)

    await recovery.recover_loki()

    adapter.query_label_values.assert_not_awaited()
    adapter.query_range.assert_not_awaited()
    assert recovery.calls[0].result["target_coverage"] == {
        "validated": False,
        "reason": "no_stream_for_subject",
        "probes": 0,
    }


@pytest.mark.asyncio
async def test_caller_supplied_broad_selector_cannot_bypass_target_validation():
    adapter = SimpleNamespace(
        query_metric_catalog=AsyncMock(),
        query_range=AsyncMock(),
    )
    incident = IncidentContext(
        "inc_supplied_scope",
        "Gateway latency",
        started_at="2026-11-24T06:51:00Z",
        resolved_at="2026-11-24T06:52:00Z",
        affected_services=["checkout-api"],
    )
    recovery = QueryRecovery(SimpleNamespace(_prometheus_adapter=adapter), incident, 100)

    await recovery.recover_related_prometheus('{cluster="production"}')

    adapter.query_metric_catalog.assert_not_awaited()
    adapter.query_range.assert_not_awaited()


@pytest.mark.asyncio
async def test_related_recovery_rejects_unrelated_production_shaped_metrics():
    async def query_range(expression, _start, _end):
        assert expression == 'traefik_connections_open{opaque_scope="edge-api"}'
        return {
            "status": "success",
            "data": {"result": [{
                "metric": {"opaque_scope": "edge-api"},
                "values": [[1795502880, "12"], [1795503420, "4"]],
            }]},
        }

    adapter = SimpleNamespace(
        query_labels=AsyncMock(return_value={
            "status": "success", "data": ["opaque_scope"],
        }),
        query_label_values=AsyncMock(return_value={
            "status": "success", "data": ["edge-api"],
        }),
        query_metric_catalog=AsyncMock(return_value={
            "status": "success",
            "data": [
                {
                    "name": "argocd_cluster_cache_age_seconds",
                    "type": "gauge",
                    "help": "Age of the application cache",
                    "unit": "seconds",
                },
                {
                    "name": "kube_pod_service_account",
                    "type": "gauge",
                    "help": "Pod service account metadata",
                    "unit": "",
                },
                {
                    "name": "mysql_global_status_ssl_server_not_after",
                    "type": "gauge",
                    "help": "TLS certificate expiration timestamp",
                    "unit": "seconds",
                },
                {
                    "name": "mysqld_exporter_config_last_reload_successful",
                    "type": "gauge",
                    "help": "Whether the last exporter reload succeeded",
                    "unit": "",
                },
                {
                    "name": "traefik_connections_open",
                    "type": "gauge",
                    "help": "Open proxy connections",
                    "unit": "connections",
                },
            ],
        }),
        query_range=AsyncMock(side_effect=query_range),
    )
    incident = IncidentContext(
        "inc_traefik",
        "Traefik Service High Latency",
        started_at="2026-11-24T06:51:00Z",
        resolved_at="2026-11-24T06:52:00Z",
        affected_services=["edge-api"],
        events=[{"condition_ref": {"labels": {"opaque_scope": "edge-api"}}}],
    )
    recovery = QueryRecovery(SimpleNamespace(_prometheus_adapter=adapter), incident, 100)

    await recovery.recover_related_prometheus()

    adapter.query_range.assert_awaited_once()
    query_call = next(call for call in recovery.calls if call.tool_name == "query_prometheus")
    assert query_call.result["target_coverage"]["validated"] is True
    assert query_call.result["signal_role"] == "related"
    audit = next(
        call for call in recovery.calls if call.tool_name == "select_prometheus_candidates"
    )
    rejected = {
        item["name"]
        for item in audit.result["_candidate_selection_audit"]["rejected"]
    }
    assert rejected == {
        "argocd_cluster_cache_age_seconds",
        "kube_pod_service_account",
        "mysql_global_status_ssl_server_not_after",
        "mysqld_exporter_config_last_reload_successful",
    }
    assert audit.result["_private"] is True


@pytest.mark.asyncio
async def test_loki_coverage_maps_alert_pod_to_provider_specific_label_names(investigator):
    """The alert says `pod`; the provider may say `kubernetes_pod_name`."""
    start = "2026-12-01T06:29:40+00:00"
    adapter = SimpleNamespace(
        query_labels=AsyncMock(return_value={
            "status": "success",
            "data": ["kubernetes_pod_name", "kubernetes_namespace_name", "cluster"],
        }),
        query_label_values=AsyncMock(return_value={
            "status": "success", "data": ["postgres-0"],
        }),
        query_range=AsyncMock(),
    )
    context = IncidentContext(
        "inc_pg", "PostgreSQL Slow Query", started_at=start, resolved_at=start,
        affected_services=["postgres-0"],
        condition_ref=ConditionReference(
            1, "grafana", "managed_alerting", "alert_rule", "slow_query", "fp",
            labels={
                "pod": "postgres-0", "namespace": "db", "cluster": "kube_cluster",
                "instance": "postgres-0", "job": "postgres",
            },
        ),
    )

    coverage = await loki_target_coverage(adapter, context)

    assert coverage["validated"] is True
    assert coverage["label"] == "kubernetes_pod_name"
    assert coverage["selector"] == (
        '{kubernetes_pod_name="postgres-0",'
        'kubernetes_namespace_name="db",cluster="kube_cluster"}'
    )
    assert adapter.query_label_values.await_args.kwargs["selector"] == (
        '{kubernetes_namespace_name="db",cluster="kube_cluster"}'
    )
    timestamp = str(int(datetime.fromisoformat(start).timestamp()) * 1_000_000_000)
    stream = {"stream": coverage["stream_scope"], "values": [[timestamp, "query timed out"]]}
    adapter.query_range.return_value = {"status": "success", "data": {"result": [stream]}}
    investigator.tools._loki_adapter = adapter
    args = {"logql": coverage["selector"], "start": coverage["start"], "end": coverage["end"]}
    result, _, _ = await investigator._execute_tool("query_loki", dict(args), context=context)
    assert result["status"] == "success"

    stream["stream"] = {**stream["stream"], "kubernetes_namespace_name": "unrelated"}
    result, _, _ = await investigator._execute_tool("query_loki", dict(args), context=context)
    assert result["reason"] == "loki_result_outside_validated_target"


@pytest.mark.asyncio
@pytest.mark.parametrize(("reply", "reason"), [
    ({"status": "success", "data": ["some-other-pod"]}, "no_stream_for_subject"),
    ({"status": "unavailable", "reason_code": "circuit_breaker_open"}, "live_probe_unavailable"),
])
async def test_loki_coverage_distinguishes_absence_from_probe_failure(reply, reason):
    start = "2026-12-01T06:29:40+00:00"
    adapter = SimpleNamespace(
        query_labels=AsyncMock(return_value={
            "status": "success",
            "data": ["kubernetes_pod_name", "kubernetes_namespace_name", "cluster"],
        }),
        query_label_values=AsyncMock(return_value=reply),
        query_range=AsyncMock(return_value={"status": "success", "data": {"result": []}}),
    )
    context = IncidentContext(
        "inc_oom", "Kubernetes Container OOMKilled", started_at=start, resolved_at=start,
        affected_services=["ecoguardian"],
        condition_ref=ConditionReference(
            1, "grafana", "managed_alerting", "alert_rule", "oom", "fp",
            labels={
                "pod": "ecoguardian-544df9bcf9-rnsn4", "namespace": "services",
                "container": "ecoguardian", "cluster": "kube_cluster",
            },
        ),
    )

    coverage = await loki_target_coverage(adapter, context)

    assert coverage["validated"] is False
    assert coverage["reason"] == reason


@pytest.mark.asyncio
async def test_node_alert_finds_logs_stored_under_the_node_label():
    """An alert's `instance` and the journal's `node` can name the same host.

    Real case: `Linux Node High CPU` carries `instance=kube-3`; Loki's
    `kube_node_logs` streams carry `node=kube-3` and no `instance` at all. The
    identity probe tried only `{instance="kube-3"}`, found nothing, and reported
    a coverage gap while the logs were present under another label.
    """
    async def label_values(label, **_scope):
        values = {
            "instance": [],                       # no instance streams for a node
            "node": ["armbian-1", "kube-2", "kube-3"],
            "job": ["kube_node_logs"],
        }
        return {"status": "success", "data": values[label]}

    adapter = SimpleNamespace(
        query_labels=AsyncMock(return_value={
            "status": "success",
            "data": ["cluster", "instance", "job", "node", "service_name"],
        }),
        query_label_values=AsyncMock(side_effect=label_values),
        query_range=AsyncMock(),
    )
    incident = IncidentContext(
        "inc_node", "Linux Node High CPU",
        started_at="2026-12-13T14:30:00Z", resolved_at="2026-12-13T14:43:00Z",
        affected_services=["kube-3", "linux-node"],
        events=[{"labels": {
            "instance": "kube-3", "job": "kube_node",
            "cluster": "kube_cluster", "component": "linux-node",
        }}],
    )
    recovery = QueryRecovery(SimpleNamespace(_loki_adapter=adapter), incident, 100)

    await recovery.recover_loki()

    coverage = incident.loki_target_coverage
    assert coverage["validated"] is True, coverage
    assert coverage["label"] == "node"
    assert coverage["value"] == "kube-3"
    adapter.query_range.assert_awaited()


@pytest.mark.asyncio
async def test_value_probe_does_not_invent_a_label_from_an_unrelated_dimension():
    """A value present under a non-subject label must not validate coverage."""
    async def label_values(label, **_scope):
        values = {
            "instance": [],
            "filename": ["kube-3"],   # a value match, but not a subject identity
        }
        return {"status": "success", "data": values.get(label, [])}

    adapter = SimpleNamespace(
        query_labels=AsyncMock(return_value={
            "status": "success", "data": ["cluster", "filename", "instance"],
        }),
        query_label_values=AsyncMock(side_effect=label_values),
        query_range=AsyncMock(),
    )
    incident = IncidentContext(
        "inc_x", "Linux Node High CPU",
        started_at="2026-12-13T14:30:00Z", resolved_at="2026-12-13T14:43:00Z",
        affected_services=["kube-3"],
        events=[{"labels": {"instance": "kube-3", "cluster": "kube_cluster"}}],
    )
    recovery = QueryRecovery(SimpleNamespace(_loki_adapter=adapter), incident, 100)

    await recovery.recover_loki()

    assert incident.loki_target_coverage.get("validated") is not True
    adapter.query_range.assert_not_awaited()


@pytest.mark.asyncio
async def test_proxmox_resource_id_tail_is_probed_before_affected_service_budget_runs_out():
    """Proxmox alert `id=node/pve` names the host `pve`, not the service `proxmox`."""
    async def label_values(label, **kwargs):
        if kwargs.get("selector") == '{host="pve"}':
            return {"status": "success", "data": ["pve"]}
        return {"status": "success", "data": []}

    adapter = SimpleNamespace(
        query_labels=AsyncMock(return_value={
            "status": "success",
            "data": [
                "cluster", "component", "container", "host", "instance",
                "job", "node", "ceph_daemon", "service_name",
            ],
        }),
        query_label_values=AsyncMock(side_effect=label_values),
        query_range=AsyncMock(return_value={"status": "success", "data": {"result": []}}),
    )
    incident = IncidentContext(
        "inc_proxmox", "Proxmox Host High Memory",
        started_at="2026-12-26T23:12:40Z", resolved_at="2026-12-27T00:02:40Z",
        affected_services=["proxmox"],
        condition_ref=ConditionReference(
            1, "grafana", "managed_alerting", "alert_rule",
            "proxmox_host_memory_high", "16119900200a49e2",
            labels={
                "id": "node/pve", "alertname": "Proxmox Host High Memory",
                "cluster": "proxmox_cluster", "component": "proxmox",
                "severity": "warning", "owner": "platform",
            },
        ),
    )

    coverage = await loki_target_coverage(adapter, incident)

    assert coverage["validated"] is True
    assert coverage["method"] == "subject_value_probe"
    assert coverage["label"] == "host"
    assert coverage["value"] == "pve"
    assert coverage["probes"] <= 6
