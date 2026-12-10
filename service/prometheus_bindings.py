"""Prove an incident's Prometheus bindings against the provider's series index."""

import asyncio
from datetime import UTC, datetime

from adapters import PrometheusError
from models import IncidentContext
from service.playbooks import Signal, playbook_for
from service.provider_schema import (
    RoleBinding,
    alert_labels_from_context,
    exact_selector,
    resolve_roles,
)
from service.telemetry_observations import incident_window

_PARTITIONS = ("cluster", "namespace", "prometheus")
_SOURCE_LABELS = (*_PARTITIONS, "instance", "job")


def _matchers(roles: dict[str, RoleBinding], *keys: str) -> dict[str, str]:
    return {roles[key].provider_label: roles[key].value for key in keys if key in roles}


def _pod_selectors(
    alert: dict[str, RoleBinding],
    roles: dict[str, RoleBinding],
    *,
    container: bool = False,
) -> list[dict[str, str]]:
    required = {"pod"} | ({"namespace"} & alert.keys())
    if container:
        required |= {"container"} & alert.keys()
    if not required <= roles.keys():
        return []
    return [_matchers(roles, *required)]


def _database_selectors(
    alert: dict[str, RoleBinding],
    roles: dict[str, RoleBinding],
    available: set[str],
    require_database: bool,
) -> list[dict[str, str]]:
    if require_database and "database" in alert and "database" not in roles:
        return []
    qualifiers = _matchers(roles, "database") if require_database else {}
    candidates = _pod_selectors(alert, roles)
    if "instance" in available and "pod" in alert:
        candidates.append({"instance": alert["pod"].value})
    if source := _matchers(roles, "instance"):
        candidates.append(source)
    if primary := _matchers(roles, "master_host"):
        candidates.append(primary)
    return [{**candidate, **qualifiers} for candidate in candidates]


def _subject_selectors(
    signal: Signal,
    alert: dict[str, RoleBinding],
    roles: dict[str, RoleBinding],
    available: set[str],
    host: str | None,
    host_source: dict[str, str],
) -> list[dict[str, str]]:
    match signal.scope:
        case "container":
            return _pod_selectors(alert, roles, container=True)
        case "osd":
            # Daemon IDs can repeat across Ceph clusters.
            if "ceph_daemon" in roles and ("cluster" in roles or "cluster" not in alert):
                return [_matchers(roles, "ceph_daemon", "cluster")]
        case "ceph_cluster":
            scope = _matchers(roles, "cluster")
            return [scope] if scope else []
        case "osd_host" | "pod_node" if host:
            keys = (
                ("id", "node", "hostname", "name", "instance")
                if signal.scope == "osd_host"
                else (
                    "node",
                    "hostname",
                    "instance",
                )
            )
            direct = [
                {key: f"node/{host}" if key == "id" else host} for key in keys if key in available
            ]
            return [*direct, *([host_source] if host_source else [])]
        case "database" | "database_server":
            return _database_selectors(alert, roles, available, signal.scope == "database")
        case "node":
            return [matchers for key in ("node", "instance") if (matchers := _matchers(roles, key))]
        case "route":
            route_keys = ("service", "router", "entrypoint")
            keys = route_keys if any(key in alert for key in route_keys) else ("instance",)
            return [matchers for key in keys if (matchers := _matchers(roles, key))]
    return []


def _matches(row: dict, selector: dict[str, str]) -> bool:
    return all(row.get(key) == value for key, value in selector.items())


def _bound_matchers(row: dict, selector: dict[str, str]) -> dict[str, str]:
    return {
        **selector,
        **{
            key: row[key]
            for key in _SOURCE_LABELS
            if isinstance(row.get(key), str) and 0 < len(row[key]) <= 512
        },
    }


def _unique_binding(
    rows: list[dict],
    probes: list[dict[str, str]],
    existing_source: dict[str, str],
) -> dict[str, str] | None:
    for probe in probes:
        bindings = {
            tuple(sorted(_bound_matchers(row, probe).items()))
            for row in rows
            if _matches(row, probe)
        }
        if len(bindings) == 1:
            return dict(next(iter(bindings)))
        if existing_source:
            preferred = [
                binding for binding in bindings if _matches(dict(binding), existing_source)
            ]
            if len(preferred) == 1:
                return dict(preferred[0])
    return None


async def _series(
    adapter, metric: str, probes: list[dict[str, str]], window: tuple[str, str]
) -> list[dict]:
    matches = list(dict.fromkeys(metric + exact_selector(probe) for probe in probes))
    if not matches:
        return []
    rows = await adapter.query_series(matches, *window)
    return [row for row in rows if isinstance(row, dict) and row.get("__name__") == metric]


async def _related_host(
    adapter,
    anchor: str,
    probes: list[dict[str, str]],
    window: tuple[str, str],
    partitions: dict[str, str],
) -> str | None:
    if not probes:
        return None
    try:
        rows = await _series(adapter, anchor, probes, window)
    except PrometheusError:
        return None
    hosts = {
        host
        for row in rows
        if any(_matches(row, probe) for probe in probes)
        if all(row.get(key, value) == value for key, value in partitions.items())
        if isinstance(host := row.get("node") or row.get("hostname"), str) and 0 < len(host) <= 512
    }
    return next(iter(hosts)) if len(hosts) == 1 else None


async def _host_exporter(
    adapter,
    host: str | None,
    available: set[str],
    window: tuple[str, str],
    partitions: dict[str, str],
) -> dict[str, str]:
    """Link a host name to a node exporter's scrape address."""
    if not host:
        return {}
    probes = [{key: host} for key in ("nodename", "node", "hostname") if key in available]
    try:
        rows = await _series(adapter, "node_uname_info", probes, window)
    except PrometheusError:
        return {}
    candidates = [
        row
        for row in rows
        if all(row.get(key, value) == value for key, value in partitions.items())
    ]
    binding = _unique_binding(candidates, probes, {}) or {}
    if "instance" not in binding:
        return {}
    return {
        key: binding[key] for key in ("instance", "job", "cluster", "prometheus") if key in binding
    }


async def _discover_signal(
    adapter,
    signal: Signal,
    probes: list[dict[str, str]],
    window: tuple[str, str],
    partitions: dict[str, str],
    existing_source: dict[str, str],
) -> tuple[str, dict[str, str]] | str:
    if not probes:
        return "subject_identity_unavailable"
    probes = [{**probe, **dict(signal.filters)} for probe in probes]
    try:
        for metric in signal.metrics:
            rows = await _series(adapter, metric, probes, window)
            scoped_rows = [
                row
                for row in rows
                if all(row.get(key, value) == value for key, value in partitions.items())
            ]
            if binding := _unique_binding(scoped_rows, probes, existing_source):
                return metric, binding
    except PrometheusError:
        return "prometheus_series_unavailable"
    return "no_series_for_subject"


async def discover_prometheus_bindings(adapter, context: IncidentContext, timeout: float) -> None:
    """Populate exact matchers and signal gaps before the run pins its context."""
    playbook = playbook_for(context)
    if not playbook or not context.started_at or adapter is None or timeout <= 0:
        return
    context.prometheus_signal_gaps = {
        signal.name: "prometheus_series_discovery_timeout" for signal in playbook
    }
    try:
        async with asyncio.timeout(timeout):
            await _discover_playbook(adapter, context, playbook)
    except TimeoutError:
        pass
    except PrometheusError, AttributeError, ValueError:
        context.prometheus_signal_gaps = {
            signal.name: "provider_label_catalog_unavailable" for signal in playbook
        }


async def _discover_playbook(
    adapter, context: IncidentContext, playbook: tuple[Signal, ...]
) -> None:
    response = await adapter.query_labels()
    if response.get("status") != "success" or not isinstance(response.get("data"), list):
        raise PrometheusError("Prometheus label schema unavailable")
    available = {label for label in response["data"] if isinstance(label, str)}
    condition = context.condition_ref
    labels = alert_labels_from_context(
        condition.labels if condition else None,
        (event["labels"] for event in context.events if isinstance(event.get("labels"), dict)),
    )
    alert = resolve_roles(labels, labels)
    roles = resolve_roles(labels, available)
    start, end = incident_window(context, datetime.now(UTC))
    window = (start.isoformat(), end.isoformat())
    sections = _matchers(roles, *_PARTITIONS)
    scopes = {signal.scope for signal in playbook}
    host = None
    if "osd_host" in scopes:
        ceph = _matchers(roles, "ceph_daemon", "cluster")
        if "ceph_daemon" in roles and ("cluster" in roles or "cluster" not in alert):
            host = await _related_host(adapter, "ceph_osd_metadata", [ceph], window, sections)
    elif "pod_node" in scopes:
        host = await _related_host(
            adapter, "kube_pod_info", _pod_selectors(alert, roles), window, sections
        )
    context.prometheus_related_host = host
    host_partitions = _matchers(roles, "cluster", "prometheus") if "pod_node" in scopes else {}
    host_source = await _host_exporter(adapter, host, available, window, host_partitions)
    preferred = _matchers(roles, "instance", "job")
    concurrency = asyncio.Semaphore(3)

    async def resolve(signal: Signal) -> None:
        partitions = {"osd_host": {}, "pod_node": host_partitions}.get(signal.scope, sections)
        async with concurrency:
            outcome = await _discover_signal(
                adapter,
                signal,
                _subject_selectors(signal, alert, roles, available, host, host_source),
                window,
                partitions,
                preferred,
            )
        if isinstance(outcome, tuple):
            metric, binding = outcome
            context.prometheus_bindings[metric] = binding
            context.prometheus_signal_gaps.pop(signal.name)
        else:
            context.prometheus_signal_gaps[signal.name] = outcome

    await asyncio.gather(*(resolve(signal) for signal in playbook))
