import json
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest

from models import (
    ConditionReference,
    EvidenceSource,
    EvidenceType,
    IncidentContext,
    InvestigationState,
    ToolResult,
)
from service.evidence_summary import metric_observations
from service.investigator import (
    _finalize_findings,
    _logs_from_tool_calls,
    _metrics_from_tool_calls,
)
from service.persistence import InvestigationPersistence
from service.telemetry_observations import (
    MAX_OBSERVATION_BYTES,
    OBSERVATION_VERSION,
    admitted_observations,
)

_START = "2026-11-23T11:30:00Z"
_END = "2026-11-23T11:45:00Z"
_SAMPLE = 1795433700


def _incident(title, labels, metrics, **kwargs):
    return IncidentContext(
        "inc_telemetry", title, started_at="2026-11-23T11:35:00Z", resolved_at=_END,
        telemetry_catalog_revision_id="tcr_test",
        telemetry_catalog={"prometheus": metrics},
        condition_ref=ConditionReference(
            1, "grafana", "grafana", "alert_rule", "source-rule", "source-instance",
            labels=labels,
        ),
        **kwargs,
    )


async def _query(investigator, context, expression):
    result, _, _ = await investigator._execute_tool(
        "query_prometheus", {"promql": expression, "start": _START, "end": _END}, context=context,
    )
    return result


@pytest.mark.asyncio
async def test_postgresql_rejects_mysql_even_with_exact_postgresql_matchers(investigator):
    scope = {"instance": "last-labs", "job": "postgres", "datname": "app", "queryid": "42"}
    expr = 'pg_stat_query_seconds{instance="last-labs",job="postgres",datname="app",queryid="42"}'
    context = _incident(
        "PostgreSQL Slow Database Query", {**scope, "component": "postgresql"},
        {"mysql_global_status_query_time": {"help": "Database query time"}},
        affected_services=["last-labs"],
        events=[
            {"expression": expr, "labels": scope},
            {
                "expression": 'mysql_global_status_query_time{instance="last-labs",job="mysql"}',
                "labels": {**scope, "job": "mysql"},
            },
        ],
    )
    adapter = investigator.tools._prometheus_adapter
    adapter.query_range = AsyncMock(return_value={
        "status": "success", "data": {"result": [
            {"metric": {**scope, "__name__": "pg_stat_query_seconds"}, "values": [[_SAMPLE, "2"]]},
            {"metric": {**scope, "queryid": "99"}, "values": [[_SAMPLE, "3000"]]},
        ]},
    })

    for proposed in (
        'mysql_global_status_query_time{instance="last-labs"}',
        expr.replace("pg_stat_query_seconds", "mysql_global_status_query_time"),
    ):
        result = await _query(investigator, context, proposed)
        assert result["reason"] == "prometheus_metric_outside_incident_domain"
    assert (await _query(
        investigator, context, 'pg_stat_query_seconds{instance="last-labs",job="postgres"}',
    ))["reason"] == "prometheus_selector_outside_source_instance"
    adapter.query_range.assert_not_awaited()

    result = await _query(investigator, context, expr)
    assert [row["values"] for row in result["data"]["result"]] == [[[_SAMPLE, "2.0"]]]


@pytest.mark.asyncio
async def test_ceph_requires_the_exact_osd_and_cluster_in_every_branch(investigator):
    labels = {"ceph_daemon": "osd.4", "cluster": "storage-a"}
    context = _incident(
        "Ceph OSD High Latency", labels,
        {"ceph_osd_apply_latency_ms": {}, "ceph_osd_commit_latency_ms": {}},
        affected_services=["ceph"],
    )
    left = 'ceph_osd_apply_latency_ms{ceph_daemon="osd.4",cluster="storage-a"}'
    right = 'ceph_osd_commit_latency_ms{ceph_daemon="osd.4",cluster="storage-a"}'
    adapter = investigator.tools._prometheus_adapter
    adapter.query_range = AsyncMock(return_value={
        "status": "success", "data": {"result": [{"metric": {}, "values": [[_SAMPLE, "12"]]}]},
    })

    for invalid in (
        right.replace('"osd.4"', '"osd.7"'), right.replace('cluster="storage-a"', 'cluster=~".*"'),
        "ceph_osd_commit_latency_ms", right.replace('"osd.4"', '"osd.4"} @ 1795433700 {'),
        'vector(1)', right.replace('ceph_daemon="osd.4"', 'ceph_daemon=~"osd.4|osd.7"'),
    ):
        result = await _query(investigator, context, f"sum({left} or {invalid})")
        assert result["status"] == "error"
    adapter.query_range.assert_not_awaited()

    assert (await _query(investigator, context, f"sum({left} or {right})"))["status"] == "success"
    assert (await _query(investigator, context, left))["status"] == "empty"


@pytest.mark.asyncio
async def test_prometheus_rejects_counter_functions_on_gauges(investigator):
    gauge = 'ceph_osd_apply_latency_ms{scope="osd.2"}'
    counter = 'ceph_osd_operations_total{scope="osd.2"}'
    context = _incident(
        "Ceph OSD High Latency", {"scope": "osd.2"},
        {
            "ceph_osd_apply_latency_ms": {"type": "gauge", "unit": "ms"},
            "ceph_osd_operations_total": {"type": "counter"},
        },
        affected_services=["osd.2"],
    )
    adapter = investigator.tools._prometheus_adapter
    adapter.query_range = AsyncMock(return_value={
        "status": "success", "data": {"result": [{
            "metric": {"scope": "osd.2"}, "values": [[_SAMPLE, "796"]],
        }]},
    })
    for function in ("rate", "irate", "increase", "resets"):
        result = await _query(investigator, context, f"max({function}({gauge}[5m]))")
        assert result["reason"] == "prometheus_counter_function_on_gauge"
    adapter.query_range.assert_not_awaited()

    result = await _query(investigator, context, f"max({gauge})")
    assert "796 ms" in metric_observations(result, str, f"max({gauge})", context)
    assert (await _query(
        investigator, context, f"rate({counter}[5m]) / {gauge}",
    ))["status"] == "success"
    assert adapter.query_range.await_count == 2


def test_checkpoint_gauge_rate_cannot_supply_evidence(investigator):
    expression = 'rate(ceph_osd_apply_latency_ms{scope="osd.2"}[5m])'
    result = {
        "status": "success",
        "observation_version": OBSERVATION_VERSION,
        "metric_metadata": {"name": "ceph_osd_apply_latency_ms", "type": "gauge", "unit": "ms"},
        "data": {"result": [{"metric": {"scope": "osd.2"}, "values": [[_SAMPLE, "9.73"]]}]},
    }
    restored = investigator._checkpoint_result("query_prometheus", {"promql": expression}, result)
    assert restored == {
        "status": "unavailable", "reason": "prometheus_counter_function_on_gauge", "_private": True,
    }
    assert metric_observations(result, str, expression) == ""


@pytest.mark.asyncio
async def test_grafana_fact_excludes_healthy_replicas_and_nonincident_samples(
    investigator, monkeypatch,
):
    cutoff = datetime(2026, 11, 23, 11, 40, 26, 123456, tzinfo=UTC)
    monkeypatch.setattr(
        "service.telemetry_queries.datetime", MagicMock(now=MagicMock(return_value=cutoff)),
    )
    labels = {
        "job": "grafana", "instance": "10.41.79.158:3000", "pod": "grafana-58dff966cc-h9sc5",
    }
    context = _incident("Prometheus Target Down", labels, {"up": {}}, affected_services=["grafana"])
    adapter = investigator.tools._prometheus_adapter
    adapter.query_range = AsyncMock(return_value={
        "status": "success", "data": {"result": [
            {"metric": {**labels, "pod": "healthy"}, "values": [[_SAMPLE, "1"]]},
            {"metric": {**labels, "instance": "10.41.79.159:3000"}, "values": [[_SAMPLE, "1"]]},
            {"metric": labels, "values": [
                [_SAMPLE - 301, "80"],
                [_SAMPLE, "0"],
                [cutoff.timestamp() + 1, "90"],
            ]},
        ]},
    })
    arguments = {
        "promql": 'up{job="grafana",instance="10.41.79.158:3000",pod="grafana-58dff966cc-h9sc5"}',
        "start": "2026-11-23T11:00:00Z", "end": _END,
    }

    result, _, _ = await investigator._execute_tool("query_prometheus", arguments, context=context)
    calls = [ToolResult("query_prometheus", arguments, result, 1)]
    findings = _finalize_findings([], calls, context, context.incident_id, False)

    assert arguments["start"] == "2026-11-23T11:30:00+00:00"
    assert arguments["end"] == cutoff.isoformat()
    adapter.query_range.assert_awaited_once_with(
        arguments["promql"], arguments["start"], arguments["end"],
    )
    assert [metric.value for metric in _metrics_from_tool_calls(calls)] == [0]
    fact = next(finding for finding in findings if finding.source is EvidenceSource.PROMETHEUS)
    assert fact.type is EvidenceType.FACT
    assert "Latest sample was failed (up=0)" in fact.content


@pytest.mark.asyncio
async def test_telemetry_replays_facts_units_and_links_after_checkpoint_round_trip(
    investigator, cursor, monkeypatch,
):
    cutoff = datetime(2026, 11, 23, 11, 40, 26, 123456, tzinfo=UTC)
    monkeypatch.setattr(
        "service.telemetry_queries.datetime", MagicMock(now=MagicMock(return_value=cutoff)),
    )
    context = _incident(
        "Worker Queue Saturation", {"scope": "worker-a"},
        {"queue_wait_seconds": {"type": "gauge", "unit": "seconds"}},
        affected_services=["worker-a"],
        loki_target_coverage={
            "validated": True, "label": "scope", "value": "worker-a",
            "selector": '{scope="worker-a"}', "start": _START, "end": _END,
        },
    )
    investigator.tools._prometheus_adapter.query_range = AsyncMock(return_value={
        "status": "success", "data": {"result": [{
            "metric": {"scope": "worker-a"}, "values": [[_SAMPLE, "3"], [_SAMPLE + 60, "5"]],
        }]},
    })
    investigator.tools._loki_adapter.query_range = AsyncMock(return_value={
        "status": "success", "data": {"result": [{
            "stream": {"scope": "worker-a"}, "values": [
                ["1795433701000000000", "worker restarted after queue timeout"],
                ["1795434026123456001", "Future error after cutoff"],
            ],
        }]},
    })
    connection = MagicMock()
    connection.cursor.return_value = cursor
    persistence = InvestigationPersistence(database_url="")
    monkeypatch.setattr(persistence, "_get_connection", lambda: connection)
    monkeypatch.setattr(persistence, "_put_connection", lambda _: None)
    investigator.persistence = persistence
    calls = []
    stored_tools = []
    for provider, argument in (
        ("query_prometheus", {"promql": 'queue_wait_seconds{scope="worker-a"}'}),
        ("query_loki", {"logql": '{scope="worker-a"}'}),
    ):
        arguments = {**argument, "start": _START, "end": _END}
        result, _, _ = await investigator._execute_tool(provider, arguments, context=context)
        calls.append(ToolResult(provider, arguments, result, 7))
        persistence.insert_tool_execution(
            "irun_replay", len(stored_tools), provider, arguments, result, "success", 7,
        )
        _, _, sequence, tool, args_json, result_json, _, _, duration, _ = (
            cursor.execute.call_args.args[1]
        )
        assert "<max-depth>" not in result_json
        stored_tools.append((
            sequence, tool, json.loads(args_json), json.loads(result_json), duration,
        ))

    cursor.fetchone.return_value = (
        "irun_replay", "running", "investigation", "tcr_test", 10, "2",
        {"submit_attempts": 1, "repeated_calls": 3, "repeated_queries": 2},
    )
    cursor.fetchall.side_effect = [stored_tools, []]
    state = InvestigationState(
        incident_id=context.incident_id, request_key_hash="replay", findings=[], tool_calls=[],
    )
    assert investigator._hydrate_state_from_checkpoint(state, "investigation") == "running"
    assert (state.submit_attempts, state.repeated_calls, state.repeated_queries) == (1, 3, 2)

    live = _finalize_findings([], calls, context, context.incident_id, False)
    replay = _finalize_findings([], state.tool_calls, context, context.incident_id, False)
    assert [finding.to_dict() for finding in replay] == [finding.to_dict() for finding in live]
    assert any("5 seconds" in finding.content for finding in replay)
    assert any("Worker restarted after queue timeout" in finding.content for finding in replay)
    assert len(_logs_from_tool_calls(state.tool_calls)) == 1
    verdict = next(finding for finding in replay if finding.type is EvidenceType.UNKNOWN)
    assert verdict.supports_evidence == [0, 1]


def test_checkpoint_budget_preserves_whole_sample_pairs():
    result = admitted_observations(
        {"status": "success", "data": {"result": [
            {"metric": {"scope": f"worker-{index}"}, "values": [
                [_SAMPLE + tick, "3"] for tick in range(50)
            ]}
            for index in range(100)
        ]}},
        "prometheus", (_SAMPLE, _SAMPLE + 49), lambda _: True,
    )
    summary = InvestigationPersistence(database_url="")._summarize_result(result)
    assert len(json.dumps(summary).encode()) <= MAX_OBSERVATION_BYTES
    assert summary["observations_omitted"] > 0
    for row in summary["data"]["result"]:
        assert row["values"][0] == [_SAMPLE, "3.0"]
        assert row["values"][-1] == [_SAMPLE + 49, "3.0"]


def _fmt(iso: str) -> str:
    return iso.replace("T", " ")[:19]


def _series(values):
    return {"metric": {}, "values": [[1795400620, values[0]],
                                     [1795400680, values[-1]]]}


def _observation(result, expression):
    return metric_observations(result, _fmt, expression, None)


def test_metric_unit_resolves_name_derived_units_without_catalog_data():
    """The live catalog declares `"unit": ""` for all 4852 metrics.

    A unit the exporter never published still has a defensible answer when the
    metric family name carries it. An unattributable name must keep reporting
    `(unit unknown)` rather than inventing one.
    """
    from service.evidence_summary import metric_unit

    name_units = {
        "ceph_osd_up": "OSDs",
        "ceph_osd_in": "OSDs",
        "kubelet_active_pods": "pods",
        "ceph_disk_occupation": "disks",
        "node_memory_MemTotal_bytes": "bytes",
        "custom_utilization_expression": "",
    }
    for name, want in name_units.items():
        got = metric_unit(name, {"name": name, "type": "unknown", "unit": ""}, {})
        assert got == want, (name, got, want)

    # A declared unit still outranks the name convention.
    declared = {"name": "ceph_osd_apply_latency_ms", "unit": "ms"}
    assert metric_unit("ceph_osd_apply_latency_ms", declared, {}) == "ms"


def test_duplicate_series_are_rendered_once():
    """Two series with identical retained values are one phenomenon.

    The stored corpus carried observations like "peaked at 92.13% at 10:43:40;
    ... peaked at 92.13% at 10:43:40" where a query returned the same device
    under two label sets.
    """
    points = [[1795400620, "0.9213"], [1795400680, "0.9212"]]
    result = {
        "metric_metadata": {"name": "node_memory_MemTotal_bytes", "type": "gauge"},
        "data": {"result": [
            {"metric": {"instance": "10.1.1.3"}, "values": points},
            {"metric": {"instance": "10.1.1.4"}, "values": points},
        ]},
    }
    out = _observation(result, "node_memory_MemTotal_bytes")
    assert out.count("peaked at") == 1, out
    assert out.count("10.1.1.3") + out.count("10.1.1.4") == 1, out


def test_distinct_series_are_both_kept():
    result = {
        "metric_metadata": {"name": "ceph_osd_apply_latency_ms", "type": "gauge", "unit": "ms"},
        "data": {"result": [
            {"metric": {"ceph_daemon": "osd.0"},
             "values": [[1795400620, "300"], [1795400680, "410"]]},
            {"metric": {"ceph_daemon": "osd.2"},
             "values": [[1795400620, "40"], [1795400680, "55"]]},
        ]},
    }
    out = _observation(result, "ceph_osd_apply_latency_ms")
    assert "osd.0" in out and "osd.2" in out, out
    assert "410 ms" in out and "55 ms" in out, out


def test_flat_zero_series_is_not_rendered_as_evidence():
    name = "cloudflared_proxy_connect_streams_errors_total"
    result = {
        "metric_metadata": {"name": name, "type": "counter", "unit": ""},
        "data": {"result": [{"metric": {}, "values": [[1795400620, "0"], [1795400680, "0"]]}]},
    }
    assert _observation(result, name) == ""


def test_up_zero_is_still_evidence():
    """`up=0` is the finding, not an absence of one, even when it never moves."""
    result = {
        "metric_metadata": {"name": "up", "type": "gauge", "unit": ""},
        "data": {"result": [
            {"metric": {"instance": "a:2000"}, "values": [[1795400620, "0"]]},
        ]},
    }
    out = _observation(result, "up")
    assert "failed" in out and "up=0" in out, out


def test_raw_counter_reports_increase_not_lifetime_peak():
    """A counter's peak is its lifetime total, not an incident measurement.

    Stored evidence read "Cloudflared tunnel total requests peaked at 3,685",
    which describes the process uptime rather than anything that happened.
    """
    name = "cloudflared_tunnel_requests_total"
    result = {
        "metric_metadata": {"name": name, "type": "counter", "unit": ""},
        "data": {"result": [_series(["3600", "3685"])]},
    }
    out = _observation(result, name)
    assert "increased by 85" in out, out
    assert "peaked" not in out, out

    # A rate over the same counter still reports a per-second quantity.
    rate = _observation(result, f"rate({name}[5m])")
    assert "peaked" in rate, rate


def test_peak_equal_to_last_value_is_stated_once():
    result = {
        "metric_metadata": {"name": "ceph_osd_apply_latency_ms", "type": "gauge", "unit": "ms"},
        "data": {"result": [_series(["300", "410"])]},
    }
    out = _observation(result, "ceph_osd_apply_latency_ms")
    assert out.count("410") == 1, out


def test_caption_does_not_repeat_the_unit():
    result = {
        "metric_metadata": {"name": "ceph_osd_apply_latency_ms", "type": "gauge", "unit": "ms"},
        "data": {"result": [_series(["300", "410"])]},
    }
    out = _observation(result, "ceph_osd_apply_latency_ms")
    assert "latency ms peaked at 410 ms" not in out, out
    assert "latency peaked at 410 ms" in out, out


def test_numeric_metric_suffix_is_not_part_of_the_caption():
    result = {
        "metric_metadata": {"name": "node_load1", "type": "gauge", "unit": ""},
        "data": {"result": [_series(["2.1", "9.8"])]},
    }
    out = _observation(result, "node_load1")
    assert "Node peaked" in out, out
    assert "load1" not in out.lower(), out


def test_error_codes_are_rendered_as_changes_not_peaks():
    """An errno is a code: it has no peak and no unit.

    The MySQL replica card read "last io errno peaked at 2,003 (unit unknown)".
    Both the shape and the label were wrong; 2003 means "can't connect to
    server", which is the finding.
    """
    result = {
        "metric_metadata": {
            "name": "mysql_global_status_last_io_errno", "type": "gauge", "unit": "",
        },
        "data": {"result": [{
            "metric": {},
            "values": [[1795400620, "2003"], [1795400680, "0"]],
        }]},
    }
    out = _observation(result, "mysql_global_status_last_io_errno")
    assert "peaked" not in out, out
    assert "2003" in out, out
    assert "can't connect to server" in out, out
    assert "unit unknown" not in out, out


def test_state_metrics_render_a_transition_not_a_peak():
    result = {
        "metric_metadata": {
            "name": "node_systemd_unit_state", "type": "gauge", "unit": "",
        },
        "data": {"result": [{
            "metric": {"name": "NetworkManager-wait-online.service"},
            "values": [[1795400620, "1"], [1795400680, "0"]],
        }]},
    }
    out = _observation(result, "node_systemd_unit_state")
    assert "peaked" not in out, out
    assert "changed from" in out, out
    assert "unit unknown" not in out, out


def test_histogram_buckets_and_counts_are_dimensionless():
    """A bucket value is a count of observations, not seconds.

    `traefik_..._seconds_bucket` was rendered as "peaked at 20,611 (unit
    unknown)". The unit note was wrong and the base unit would have been worse.
    """
    result = {
        "metric_metadata": {
            "name": "traefik_service_request_duration_seconds_bucket",
            "type": "histogram", "unit": "",
        },
        "data": {"result": [{
            "metric": {},
            "values": [[1795400620, "19000"], [1795400680, "20611"]],
        }]},
    }
    out = _observation(result, "traefik_service_request_duration_seconds_bucket")
    assert "unit unknown" not in out, out
    assert "20,611" in out, out


def test_mysql_status_families_are_dimensionless_counts():
    result = {
        "metric_metadata": {
            "name": "mysql_global_status_connect_retry", "type": "gauge", "unit": "",
        },
        "data": {"result": [{
            "metric": {},
            "values": [[1795400620, "60"], [1795400680, "60"]],
        }]},
    }
    out = _observation(result, "mysql_global_status_connect_retry")
    assert "unit unknown" not in out, out
    assert "peaked at 60" in out, out


def test_metric_kind_distinguishes_histogram_components():
    from service.evidence_summary import MetricKind, metric_kind

    assert metric_kind(
        "traefik_request_duration_seconds_bucket",
        {"name": "traefik_request_duration_seconds_bucket", "type": "histogram"},
    ) is MetricKind.COUNT
    assert metric_kind(
        "traefik_request_duration_seconds_sum",
        {"name": "traefik_request_duration_seconds_sum", "type": "histogram"},
    ) is MetricKind.MEASURE
    assert metric_kind(
        "mysql_global_status_last_io_errno",
        {"name": "mysql_global_status_last_io_errno", "type": "gauge"},
    ) is MetricKind.CODE
    assert metric_kind(
        "node_systemd_unit_state",
        {"name": "node_systemd_unit_state", "type": "gauge"},
    ) is MetricKind.STATE
