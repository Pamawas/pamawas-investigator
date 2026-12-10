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
from tests.test_service import response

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
    def __init__(self, metrics: dict[str, dict[str, str]]):
        self.metrics = metrics
        self.series_matches: list[str] = []
        self.range_queries: list[str] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        request_path = request.url.path
        if request_path == "/api/v1/labels":
            data = sorted({key for labels in self.metrics.values() for key in labels})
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
            labels = self.metrics.get(name)
            if labels is None:
                continue
            required = re.findall(r'(\w+)=("(?:[^"\\]|\\.)*")', selector)
            if all(labels.get(key) == json.loads(value) for key, value in required):
                row = {"__name__": name, **labels}
                if row not in matches:
                    matches.append(row)
        return matches


async def _investigate(investigator, context: IncidentContext, provider: PrometheusFixture):
    base_url = "http://fixture.invalid"
    adapter = PrometheusAdapter(PrometheusConfig(base_url))
    async with httpx.AsyncClient(
        base_url=base_url, transport=httpx.MockTransport(provider.handle),
    ) as client:
        adapter._client = client
        investigator.config.max_tool_calls = 9
        investigator.config.truncation_limit = 8192
        investigator.tools._prometheus_adapter = adapter
        investigator.tools._loki_adapter = None
        investigator._get_incident_context = MagicMock(return_value=context)
        investigator._evaluate_condition = AsyncMock(return_value=ConditionEvaluation.unknown(
            None, "unavailable", "Fixture condition unavailable",
        ))
        investigator.llm.chat_completion = MagicMock(
            return_value=response('{"cause":null,"confidence":0}'),
        )
        return await investigator.investigate_async(context.incident_id)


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

    findings = await _investigate(investigator, context, provider)

    assert len(provider.range_queries) == 5
    assert any('job="cadvisor"' in query for query in provider.range_queries)
    assert any('instance="192.0.2.9:9100"' in query for query in provider.range_queries)
    assert all("mysql" not in query for query in provider.series_matches + provider.range_queries)
    assert any(f.type is EvidenceType.FACT and "node running the pod (worker-a)" in f.content
               for f in findings)
    assert any("last sample before onset" in f.content and "lowest sample during" in f.content
               for f in findings if f.type is EvidenceType.FACT)
    with pytest.raises(PrometheusAdmissionError):
        admit_prometheus_query('node_memory_MemAvailable_bytes{instance="other-node"}', context)


@pytest.mark.asyncio
async def test_ceph_queries_the_osd_host_and_cluster_with_a_disk_io_gap(investigator):
    context = _context("Ceph OSD High Latency", {"ceph_daemon": "osd.7", "cluster": "storage"})
    osd = {"ceph_daemon": "osd.7", "cluster": "storage", "job": "ceph"}
    host = {"id": "node/hypervisor-a", "instance": "pve:9221", "job": "pve"}
    provider = PrometheusFixture({
        "ceph_osd_metadata": {**osd, "hostname": "hypervisor-a"},
        "ceph_osd_apply_latency_ms": osd,
        "ceph_osd_op_wip": osd,
        "ceph_pg_recovering": {"cluster": "storage", "job": "ceph"},
        "pve_cpu_usage_ratio": host,
        "pve_memory_usage_bytes": host,
    })

    findings = await _investigate(investigator, context, provider)

    assert len(provider.range_queries) == 5
    assert any('id="node/hypervisor-a"' in query for query in provider.range_queries)
    assert any("host running the OSD (hypervisor-a)" in f.content for f in findings)
    assert any("across the OSD's Ceph cluster" in f.content for f in findings)
    assert any(
        finding.type is EvidenceType.UNKNOWN and "OSD host disk I/O" in finding.content
        for finding in findings
    )


@pytest.mark.asyncio
async def test_postgres_discovers_exporter_metrics_missing_from_metadata(investigator):
    context = _context("PostgreSQL Slow Query", {
        "datname": "app", "pod": "postgres-0", "namespace": "db",
        "instance": "alert-exporter:9090", "job": "rules",
    })
    server = {"instance": "postgres-0", "job": "postgres"}
    database = {**server, "datname": "app"}
    provider = PrometheusFixture({
        "pg_stat_statements_seconds_total": database,
        "pg_stat_statements_calls_total": database,
        "pg_stat_activity_count": database,
        "pg_locks_count": database,
        "pg_settings_max_connections": server,
    })

    findings = await _investigate(investigator, context, provider)

    assert len(provider.range_queries) == 5
    assert all('instance="postgres-0"' in query for query in provider.range_queries)
    assert any(query.startswith("rate(pg_stat_statements_seconds_total")
               for query in provider.range_queries)
    assert any(
        finding.source is EvidenceSource.PROMETHEUS and finding.type is EvidenceType.FACT
        for finding in findings
    )
