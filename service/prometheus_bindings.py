"""Resolve the resources that can supply telemetry for one incident."""

import asyncio
from datetime import UTC, datetime
from itertools import islice, product

from adapters import PrometheusError
from models import IncidentContext
from service.prometheus_admission import source_prometheus_scope
from service.provider_schema import (
    ROLE_ALIASES,
    SUBJECT_ROLES,
    RoleBinding,
    alert_labels_from_context,
    exact_selector,
    resolve_roles,
)
from service.telemetry_observations import incident_window

_PARTITIONS = ("cluster", "namespace", "prometheus")
_NODE_LABELS = (*ROLE_ALIASES["node"], "hostname")
_MAX_SELECTORS = 6


def _role_selectors(
    roles: dict[str, RoleBinding], available: set[str], wanted: tuple[str, ...]
) -> list[dict[str, str]]:
    keys = [key for key in wanted if key in roles]
    choices = [
        [(alias, roles[key].value) for alias in ROLE_ALIASES[key] if alias in available]
        for key in keys
    ]
    return [dict(items) for items in islice(product(*choices), _MAX_SELECTORS)] if keys else []


def _subject_roles(roles: dict[str, RoleBinding]) -> tuple[str, ...]:
    if "pod" in roles:
        return ("pod", "container", "database")
    if "ceph_daemon" in roles:
        return ("ceph_daemon",)
    if "database" in roles:
        return ("database", "master_host", "instance")
    return (*SUBJECT_ROLES, "service", "router", "entrypoint")


def _subject_selectors(
    context: IncidentContext, roles: dict[str, RoleBinding], available: set[str]
) -> list[dict[str, str]]:
    identity = tuple(key for key in _subject_roles(roles) if key in roles)
    source = source_prometheus_scope(context)
    if not identity:
        return [source] if source and source.keys() <= available else []
    resource = roles.get("id")
    if resource and resource.value.startswith("node/") and "cluster" not in roles:
        return []
    # Keep explicit dimensions such as a query ID on the subject.
    role_labels = {alias for aliases in ROLE_ALIASES.values() for alias in aliases}
    extra = {key: value for key, value in source.items() if key not in role_labels}
    selectors = _role_selectors(roles, available, (*identity, *_PARTITIONS))
    # Some database exporters use the workload's name as their instance label.
    if {"pod", "database"} <= roles.keys() and "instance" in available:
        alternatives = _role_selectors(roles, available, ("database", *_PARTITIONS))
        selectors.extend({"instance": roles["pod"].value, **scope} for scope in alternatives[:1])
    return [{**scope, **extra} for scope in selectors[:_MAX_SELECTORS]]


async def _series(
    adapter, metric: str, selectors: list[dict[str, str]], window: tuple[str, str]
) -> list[dict]:
    if not selectors:
        return []
    try:
        rows = await adapter.query_series([metric + exact_selector(scope) for scope in selectors],
                                          *window)
    except PrometheusError:
        return []
    return [
        row for row in rows if isinstance(row, dict) and row.get("__name__") == metric
        and any(all(row.get(key) == value for key, value in scope.items()) for scope in selectors)
    ]


async def _node_exporter(
    adapter, host: str, partition: dict[str, str], available: set[str], window: tuple[str, str]
) -> dict[str, str]:
    selectors = [{**partition, key: host} for key in _NODE_LABELS if key in available]
    rows = await _series(adapter, "node_uname_info", selectors, window)
    targets = {
        tuple((key, row[key]) for key in ("cluster", "prometheus", "instance", "job")
              if isinstance(row.get(key), str) and 0 < len(row[key]) <= 512)
        for row in rows if row.get("instance") and row.get("job")
    }
    return dict(next(iter(targets))) if len(targets) == 1 else {}


async def _pod_node(adapter, roles, available, window) -> tuple[str, str] | None:
    scopes = _role_selectors(roles, available, ("pod", *_PARTITIONS))
    hosts = {
        (roles["cluster"].value, row["node"])
        for row in await _series(adapter, "kube_pod_info", scopes, window)
        if isinstance(row.get("node"), str) and 0 < len(row["node"]) <= 512
    } if {"cluster", "pod"} <= roles.keys() else set()
    return next(iter(hosts)) if len(hosts) == 1 else None


async def _ceph_host(adapter, roles, available, window) -> str | None:
    if not {"ceph_daemon", "cluster"} <= roles.keys():
        return None
    scopes = _role_selectors(roles, available, ("ceph_daemon", "cluster", "prometheus"))
    hosts = {
        row["hostname"] for row in await _series(adapter, "ceph_osd_metadata", scopes, window)
        if isinstance(row.get("hostname"), str) and 0 < len(row["hostname"]) <= 512
    }
    return next(iter(hosts)) if len(hosts) == 1 else None


async def _ceph_host_selectors(adapter, host, available, window) -> list[dict[str, str]]:
    selectors = []
    node_id = f"node/{host}"
    if {"id", "cluster"} <= available:
        rows = await _series(adapter, "pve_node_info", [{"id": node_id}], window)
        clusters = {row["cluster"] for row in rows if isinstance(row.get("cluster"), str)
                    and 0 < len(row["cluster"]) <= 512}
        if len(clusters) == 1 and all(row.get("cluster") in clusters for row in rows):
            selectors.append({"cluster": next(iter(clusters)), "id": node_id})
    if exporter := await _node_exporter(adapter, host, {}, available, window):
        selectors.append(exporter)
    return selectors


async def _related_node(adapter, context, roles, available, window):
    node = await _pod_node(adapter, roles, available, window)
    correlated = {(link.cluster, link.node) for link in context.node_correlations}
    if node is None and len(correlated) == 1:
        cluster, name = next(iter(correlated))
        if "cluster" not in roles or roles["cluster"].value == cluster:
            node = cluster, name
    if node is not None:
        cluster, name = node
        partition = {"cluster": cluster}
        scopes = [{**partition, label: name} for label in _NODE_LABELS if label in available]
        if exporter := await _node_exporter(adapter, name, partition, available, window):
            scopes.append(exporter)
        return name, scopes[:_MAX_SELECTORS]
    if host := await _ceph_host(adapter, roles, available, window):
        return host, await _ceph_host_selectors(adapter, host, available, window)
    return None, []


async def _discover_scopes(adapter, context: IncidentContext) -> None:
    labels = alert_labels_from_context(
        context.condition_ref.labels if context.condition_ref else None,
        (event["labels"] for event in context.events if isinstance(event.get("labels"), dict)),
    )
    response = await adapter.query_labels()
    if response.get("status") != "success" or not isinstance(response.get("data"), list):
        return
    available = {label for label in response["data"] if isinstance(label, str)}
    roles = resolve_roles(labels, labels)
    scopes = context.prometheus_scopes
    if subject := _subject_selectors(context, roles, available):
        scopes["subject"] = subject
    if "subject" in scopes and "cluster" in roles and "cluster" in available:
        scopes["cluster"] = [{"cluster": roles["cluster"].value}]
    start, end = incident_window(context, datetime.now(UTC))
    window = start.isoformat(), end.isoformat()
    host, node = await _related_node(adapter, context, roles, available, window)
    if node:
        context.prometheus_related_host = host
        scopes["node"] = node


async def discover_prometheus_scopes(adapter, context: IncidentContext, timeout: float) -> None:
    """Prepare exact subject and topology selectors independently of alert type."""
    source = source_prometheus_scope(context)
    if source.get("id", "").startswith("node/") and "cluster" not in source:
        source = {}
    context.prometheus_scopes = {"subject": [source]} if source else {}
    if adapter is None or not context.started_at or timeout <= 0:
        return
    try:
        async with asyncio.timeout(timeout):
            await _discover_scopes(adapter, context)
    except (TimeoutError, PrometheusError, AttributeError, ValueError):
        return
