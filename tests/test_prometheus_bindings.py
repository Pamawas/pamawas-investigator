"""Exercise the investigation entry point with bounded provider fixtures."""

import json
import re
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from adapters import ConditionEvaluation, PrometheusAdapter, PrometheusConfig
from models import ConditionReference, EvidenceSource, EvidenceType, IncidentContext
from service.prometheus_admission import PrometheusAdmissionError, admit_prometheus_query
from tests.test_service import response, tool_call

_START = "2026-12-06T03:00:00Z"
_END = "2026-12-06T03:10:00Z"


def _context(title: str, labels: dict[str, str]) -> IncidentContext:
    return IncidentContext(
        "inc", title, status="resolved", started_at=_START, resolved_at=_END,
        telemetry_catalog_revision_id="catalog",
        telemetry_catalog={"prometheus": {
            "mysql_global_variables_container_aware": {"help": "container memory variables"},
        }},
        condition_ref=ConditionReference(
            1, "grafana", "managed_alerting", "alert_rule", "rule", "condition", labels=labels,
        ),
    )


class PrometheusFixture:
    def __init__(self, metrics: dict[str, dict[str, str] | list[dict[str, str]]]):
        self.metrics = {
            name: [labels] if isinstance(labels, dict) else labels
            for name, labels in metrics.items()
        }
        self.series_matches: list[str] = []
        self.range_queries: list[str] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        request_path = request.url.path
        if request_path == "/api/v1/labels":
            data = sorted({
                key for series in self.metrics.values() for row in series for key in row
            })
        elif request_path == "/api/v1/series":
            selectors = request.url.params.get_list("match[]")
            self.series_matches.extend(selectors)
            assert all(request.url.params.get(key) for key in ("start", "end", "limit"))
            data = self._matching_series(selectors)
        else:
            assert request_path == "/api/v1/query_range"
            expression = request.url.params["query"]
            self.range_queries.append(expression)
            selector = re.search(r"[a-zA-Z_][a-zA-Z0-9_]*\{[^}]+\}", expression)[0]
            samples = [[
                int(datetime.fromisoformat(request.url.params[key]).timestamp()), value,
            ] for key, value in (("start", "10"), ("end", "8"))]
            samples.insert(1, [int(datetime.fromisoformat(_START).timestamp()), "2"])
            data = {"resultType": "matrix", "result": [
                {"metric": labels, "values": samples}
                for labels in self._matching_series([selector])
            ]}
        return httpx.Response(200, json={"status": "success", "data": data})

    def _matching_series(self, selectors: list[str]) -> list[dict[str, str]]:
        matches = []
        for selector in selectors:
            name, _ = selector.split("{", 1)
            required = [
                (key, op, json.loads(value))
                for key, op, value in re.findall(r'(\w+)(=~|=)("(?:[^"\\]|\\.)*")', selector)
            ]
            names = [name] if name else self.metrics
            for metric in names:
                for labels in self.metrics.get(metric, []):
                    row = {"__name__": metric, **labels}
                    if all(
                        row.get(key) == value if op == "="
                        else re.fullmatch(value, row.get(key, ""))
                        for key, op, value in required
                    ) and row not in matches:
                        matches.append(row)
        return matches


async def _investigate(
    investigator, context: IncidentContext, provider: PrometheusFixture, searches,
):
    base_url = "http://fixture.invalid"
    adapter = PrometheusAdapter(PrometheusConfig(base_url))
    steps = iter(enumerate(searches))
    pending = None
    discoveries = []

    def choose_next_query(*, messages, tools, **kwargs):
        nonlocal pending
        if pending is not None:
            index, scope, expected = pending
            reply = next(item for item in reversed(messages)
                         if item.get("tool_call_id") == f"search-{index}")
            discovery = json.loads(reply["content"])
            discoveries.append(discovery)
            pending = None
            by_name = {item["name"]: item for item in discovery["data"]}
            if expected:
                return response(tool_calls=[
                    tool_call("query_prometheus", {
                        "promql": (
                            f"rate({by_name[name]['promql']}[5m])" if name.endswith("_total")
                            else by_name[name]["promql"]
                        ),
                        "start": "2026-12-06T02:55:00Z",
                        "end": "2026-12-06T03:15:00Z",
                    }, f"measure-{index}-{name}") for name in expected
                ])
            assert discovery["status"] == "empty"
        if (step := next(steps, None)) is not None:
            index, (scope, text, expected) = step
            if index == 0:
                assert provider.range_queries == []
            assert any(tool["function"]["name"] == "find_prometheus_metrics" for tool in tools)
            pending = index, scope, expected
            return response(tool_calls=[
                tool_call(
                    "find_prometheus_metrics", {"scope": scope, "query": text}, f"search-{index}",
                )
            ])
        return response('{"cause":null,"confidence":0}')

    async with httpx.AsyncClient(
        base_url=base_url, transport=httpx.MockTransport(provider.handle),
    ) as client:
        adapter._client = client
        investigator.config.max_tool_calls = 16
        investigator.config.truncation_limit = 8192
        investigator.tools._prometheus_adapter = adapter
        investigator.tools._loki_adapter = None
        context.loki_target_coverage = {"validated": False, "reason": "no_stream_for_subject"}
        investigator._get_incident_context = MagicMock(return_value=context)
        investigator._evaluate_condition = AsyncMock(return_value=ConditionEvaluation.unknown(
            None, "unavailable", "Fixture condition unavailable",
        ))
        investigator.llm.chat_completion = MagicMock(
            side_effect=choose_next_query,
        )
        return await investigator.investigate_async(context.incident_id), discoveries


@pytest.mark.asyncio
async def test_node_memory_binds_the_host_across_exporters(investigator):
    host = {"cluster": "virtualization", "id": "node/compute-1"}
    context = _context("Host High Memory", host)
    scrapes = [
        {**host, "instance": instance, "job": "pve"}
        for instance in ("192.0.2.1", "192.0.2.2", "192.0.2.3")
    ]
    scrapes.extend([{**scrapes[0], "cluster": "elsewhere"}, {**scrapes[0], "id": "qemu/100"}])
    metrics = ("pve_memory_usage_bytes", "pve_memory_size_bytes")
    provider = PrometheusFixture(dict.fromkeys(metrics, scrapes))

    findings, _ = await _investigate(
        investigator, context, provider, [("subject", "memory", metrics)],
    )

    assert context.prometheus_scopes["subject"] == [host]
    assert provider.range_queries == [
        metric + '{cluster="virtualization",id="node/compute-1"}' for metric in metrics
    ]
    facts = [
        f for f in findings if f.source is EvidenceSource.PROMETHEUS and f.type is EvidenceType.FACT
    ]
    assert len(facts) == 2
    for scope in ('id="node/compute-1"', 'cluster="elsewhere",id="node/compute-1"'):
        with pytest.raises(PrometheusAdmissionError, match="outside_incident_scope"):
            admit_prometheus_query(f"{metrics[0]}{{{scope}}}", context)


@pytest.mark.asyncio
async def test_oom_queries_container_and_its_node(investigator):
    context = _context("Container OOMKilled", {
        "pod": "worker-123", "namespace": "jobs", "container": "runner", "cluster": "workloads",
        "job": "kube_state_metrics", "instance": "state-metrics:8080",
    })
    pod = {"kubernetes_pod_name": "worker-123", "kubernetes_namespace_name": "jobs",
           "cluster": "workloads"}
    container = {**pod, "container": "runner", "job": "cadvisor", "instance": "worker-a"}
    node_exporter = {"instance": "192.0.2.9:9100", "job": "nodes", "cluster": "workloads"}
    provider = PrometheusFixture({
        "kube_pod_info": {**pod, "node": "worker-a"},
        "node_uname_info": {**node_exporter, "nodename": "worker-a"},
        "node_memory_MemAvailable_bytes": node_exporter,
        "node_pressure_memory_stalled_seconds_total": node_exporter,
        "container_memory_working_set_bytes": container,
        "container_spec_memory_limit_bytes": container,
        "kube_pod_container_status_restarts_total": container,
    })

    findings, _ = await _investigate(investigator, context, provider, [
        ("subject", "container memory", (
            "container_memory_working_set_bytes", "container_spec_memory_limit_bytes",
        )),
        ("node", "memory", (
            "node_memory_MemAvailable_bytes", "node_pressure_memory_stalled_seconds_total",
        )),
    ])

    assert len(provider.range_queries) == 4
    assert any('kubernetes_pod_name="worker-123"' in query for query in provider.range_queries)
    assert any('instance="192.0.2.9:9100"' in query for query in provider.range_queries)
    assert all("mysql" not in query for query in provider.range_queries)
    assert any(f.type is EvidenceType.FACT and "related node (worker-a)" in f.content
               for f in findings)
    assert any("last sample before onset" in f.content and "lowest sample during" in f.content
               for f in findings if f.type is EvidenceType.FACT)
    with pytest.raises(PrometheusAdmissionError):
        admit_prometheus_query('node_memory_MemAvailable_bytes{instance="other-node"}', context,
                               scope="node")


@pytest.mark.asyncio
async def test_ceph_queries_the_osd_host_and_cluster_with_a_disk_io_gap(investigator):
    context = _context("Ceph OSD High Latency", {"ceph_daemon": "osd.7", "cluster": "storage"})
    osd = {"ceph_daemon": "osd.7", "cluster": "storage", "job": "ceph"}
    host = {
        "id": "node/hypervisor-a", "instance": "pve:9221", "job": "pve", "cluster": "hypervisors",
    }
    provider = PrometheusFixture({
        "ceph_osd_metadata": {**osd, "hostname": "hypervisor-a"},
        "ceph_osd_apply_latency_ms": osd,
        "ceph_osd_op_wip": osd,
        "ceph_pg_recovering": {"cluster": "storage", "job": "ceph"},
        "pve_node_info": host,
        "pve_cpu_usage_ratio": host,
        "pve_memory_usage_bytes": host,
    })

    findings, discoveries = await _investigate(investigator, context, provider, [
        ("subject", "osd latency", ("ceph_osd_apply_latency_ms",)),
        ("node", "cpu", ("pve_cpu_usage_ratio",)),
        ("cluster", "recovering", ("ceph_pg_recovering",)),
        ("node", "disk queue", ()),
    ])

    assert len(provider.range_queries) == 3
    assert any('id="node/hypervisor-a"' in query for query in provider.range_queries)
    assert any("related node (hypervisor-a)" in f.content for f in findings)
    assert any("within the incident's cluster" in f.content for f in findings)
    assert discoveries[-1]["reason"] == "no_matching_metrics_in_scope"


@pytest.mark.asyncio
async def test_postgres_discovers_exporter_metrics_missing_from_metadata(investigator):
    context = _context("PostgreSQL Slow Query", {
        "datname": "app", "pod": "postgres-0", "namespace": "db",
        "instance": "alert-exporter:9090", "job": "rules",
    })
    server = {"instance": "postgres-0", "job": "postgres", "namespace": "db"}
    database = {**server, "datname": "app"}
    provider = PrometheusFixture({
        "pg_stat_statements_seconds_total": database,
        "pg_stat_statements_calls_total": database,
        "pg_stat_activity_count": database,
        "pg_locks_count": database,
        "pg_settings_max_connections": server,
    })

    findings, _ = await _investigate(investigator, context, provider, [
        ("subject", "sessions", ()),
        ("subject", "statements activity", (
            "pg_stat_statements_seconds_total", "pg_stat_activity_count",
        )),
    ])

    assert len(provider.range_queries) == 2
    assert all('instance="postgres-0"' in query for query in provider.range_queries)
    assert any(query.startswith("rate(pg_stat_statements_seconds_total")
               for query in provider.range_queries)
    assert any(
        finding.source is EvidenceSource.PROMETHEUS and finding.type is EvidenceType.FACT
        for finding in findings
    )


@pytest.mark.asyncio
async def test_model_discovers_unfamiliar_metrics_by_metadata_and_series_name(investigator):
    target = {"asset_code": "machine-5", "cluster": "line-a"}
    context = _context("Packaging machine stopped", target)
    context.telemetry_catalog["prometheus"]["custom_7"] = {"help": "Widgets backlogged at infeed"}
    provider = PrometheusFixture({
        "custom_7": [target, {**target, "asset_code": "machine-6"}],
        "drive_motor_current_amperes": target,
        "unrelated_motor_current_amperes": {**target, "cluster": "line-b"},
    })

    findings, discoveries = await _investigate(investigator, context, provider, [
        ("subject", "backlogged widgets", ("custom_7",)),
        ("subject", "motor current", ("drive_motor_current_amperes",)),
    ])

    selector = '{asset_code="machine-5",cluster="line-a"}'
    targets = ["custom_7", "drive_motor_current_amperes"]
    assert provider.range_queries == [name + selector for name in targets]
    assert [[item["name"] for item in result["data"]] for result in discoveries] == [
        [name] for name in targets
    ]
    assert len([finding for finding in findings if finding.source is EvidenceSource.PROMETHEUS
                and finding.type is EvidenceType.FACT]) == 2
    for expression in (
        'drive_motor_current_amperes{cluster="line-a"}',
        'drive_motor_current_amperes{asset_code="machine-6",cluster="line-a"}',
    ):
        with pytest.raises(PrometheusAdmissionError, match="outside_incident_scope"):
            admit_prometheus_query(expression, context, scope="subject")
    with pytest.raises(PrometheusAdmissionError, match="outside_incident_scope"):
        admit_prometheus_query(
            'drive_motor_current_amperes{asset_code="machine-6",cluster="line-a"}', context,
        )


@pytest.mark.asyncio
async def test_cluster_aggregate_alert_can_discover_its_members(investigator):
    context = _context("Pod Stuck Pending", {"cluster": "workloads"})
    provider = PrometheusFixture({
        "kube_pod_status_phase": {
            "cluster": "workloads", "namespace": "apps", "pod": "worker-1", "phase": "Pending",
        },
    })

    findings, _ = await _investigate(investigator, context, provider, [
        ("cluster", "pod phase", ("kube_pod_status_phase",)),
    ])

    assert context.prometheus_scopes == {"cluster": [{"cluster": "workloads"}]}
    assert provider.range_queries == ['kube_pod_status_phase{cluster="workloads"}']
    assert any(f.source is EvidenceSource.PROMETHEUS and f.type is EvidenceType.FACT
               for f in findings)
