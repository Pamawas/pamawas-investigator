"""Signals used to investigate known alert families."""

from collections.abc import Iterator
from dataclasses import dataclass

from models import IncidentContext
from service.alert_family import alert_family


@dataclass(frozen=True)
class Signal:
    name: str
    scope: str
    metrics: tuple[str, ...]
    counter: bool = False
    filters: tuple[tuple[str, str], ...] = ()


_RESTARTS = Signal(
    "Container restarts", "container", ("kube_pod_container_status_restarts_total",), counter=True
)
_MEMORY_WORKING_SET = Signal(
    "Container memory", "container", ("container_memory_working_set_bytes",)
)
_POD_NODE_MEMORY = Signal(
    "Pod node available memory", "pod_node", ("node_memory_MemAvailable_bytes",)
)
_POD_NODE_PRESSURE = Signal(
    "Pod node memory pressure",
    "pod_node",
    ("node_pressure_memory_stalled_seconds_total", "node_vmstat_pgmajfault"),
    counter=True,
)
_PG_SESSIONS = Signal("PostgreSQL sessions by state", "database", ("pg_stat_activity_count",))
_TRAEFIK_ERRORS = Signal(
    "Requests by response code",
    "route",
    (
        "traefik_service_requests_total",
        "traefik_router_requests_total",
        "traefik_entrypoint_requests_total",
    ),
    counter=True,
)
_TRAEFIK_DURATION = Signal(
    "Request duration",
    "route",
    (
        "traefik_service_request_duration_seconds_sum",
        "traefik_router_request_duration_seconds_sum",
        "traefik_entrypoint_request_duration_seconds_sum",
    ),
    counter=True,
)

_PLAYBOOKS = {
    "pod_oom": (
        _MEMORY_WORKING_SET,
        Signal("Container memory limit", "container", ("container_spec_memory_limit_bytes",)),
        Signal(
            "OOM terminations",
            "container",
            ("kube_pod_container_status_last_terminated_reason",),
            filters=(("reason", "OOMKilled"),),
        ),
        _RESTARTS,
        _POD_NODE_MEMORY,
        _POD_NODE_PRESSURE,
    ),
    "pod_crash": (
        _RESTARTS,
        Signal(
            "Last termination reason",
            "container",
            ("kube_pod_container_status_last_terminated_reason",),
        ),
        Signal("Container readiness", "container", ("kube_pod_container_status_ready",)),
        _MEMORY_WORKING_SET,
        _POD_NODE_PRESSURE,
    ),
    "ceph_osd_latency": (
        Signal("OSD latency", "osd", ("ceph_osd_apply_latency_ms", "ceph_osd_commit_latency_ms")),
        Signal("OSD operations or health", "osd", ("ceph_osd_op_wip", "ceph_osd_up")),
        Signal(
            "Cluster placement group recovery",
            "ceph_cluster",
            ("ceph_pg_recovering", "ceph_pg_degraded"),
        ),
        Signal("OSD host CPU", "osd_host", ("pve_cpu_usage_ratio",)),
        Signal("OSD host memory", "osd_host", ("pve_memory_usage_bytes",)),
        Signal(
            "OSD host disk I/O",
            "osd_host",
            ("node_disk_io_time_weighted_seconds_total", "node_disk_io_time_seconds_total"),
            counter=True,
        ),
    ),
    "postgres_slow_query": (
        Signal(
            "Statement execution time",
            "database",
            ("pg_stat_statements_seconds_total",),
            counter=True,
        ),
        Signal("Statement calls", "database", ("pg_stat_statements_calls_total",), counter=True),
        _PG_SESSIONS,
        Signal(
            "PostgreSQL locks", "database", ("pg_locks_count", "pg_stat_activity_waiting_count")
        ),
        Signal("Block read time", "database", ("pg_stat_database_blk_read_time",), counter=True),
        Signal("Server connection limit", "database_server", ("pg_settings_max_connections",)),
    ),
    "postgres_connections": (
        _PG_SESSIONS,
        Signal("Maximum connections", "database_server", ("pg_settings_max_connections",)),
        Signal("Transactions", "database", ("pg_stat_database_xact_commit",), counter=True),
        Signal(
            "PostgreSQL locks", "database", ("pg_locks_count", "pg_stat_activity_waiting_count")
        ),
    ),
    "node_cpu": (
        Signal("CPU time by mode", "node", ("node_cpu_seconds_total",), counter=True),
        Signal("Runnable tasks", "node", ("node_procs_running", "node_load1")),
        Signal("CPU pressure", "node", ("node_pressure_cpu_waiting_seconds_total",), counter=True),
    ),
    "node_memory": (
        Signal("Available memory", "node", ("node_memory_MemAvailable_bytes",)),
        Signal("Total memory", "node", ("node_memory_MemTotal_bytes",)),
        Signal(
            "Swap or reclaim activity",
            "node",
            ("node_vmstat_pswpout", "node_vmstat_pgmajfault"),
            counter=True,
        ),
        Signal(
            "Memory pressure", "node", ("node_pressure_memory_stalled_seconds_total",), counter=True
        ),
    ),
    "traefik_latency": (
        _TRAEFIK_DURATION,
        _TRAEFIK_ERRORS,
        Signal(
            "Open connections",
            "route",
            ("traefik_service_open_connections", "traefik_entrypoint_open_connections"),
        ),
    ),
    "traefik_errors": (
        _TRAEFIK_ERRORS,
        _TRAEFIK_DURATION,
        Signal("Backend health", "route", ("traefik_service_server_up",)),
    ),
    "database_replication": (
        Signal(
            "Replication lag",
            "database_server",
            ("pg_replication_lag", "mysql_slave_status_seconds_behind_master"),
        ),
        Signal(
            "Replica replay position",
            "database_server",
            ("pg_stat_replication_replay_lsn", "mysql_slave_status_relay_log_pos"),
        ),
        Signal(
            "Replica receiver state",
            "database_server",
            ("pg_stat_wal_receiver_status", "mysql_slave_status_slave_io_running"),
        ),
    ),
}

_RELATIONSHIPS = {
    "pod_node": "on the node running the pod",
    "osd_host": "on the host running the OSD",
    "ceph_cluster": "across the OSD's Ceph cluster",
    "database_server": "on the database server associated with the alert",
    "route": "at the ingress route or upstream associated with the alert",
}


def playbook_for(context: IncidentContext) -> tuple[Signal, ...]:
    return _PLAYBOOKS.get(alert_family(context), ())


def bound_signals(context: IncidentContext) -> Iterator[tuple[Signal, str]]:
    """Yield admitted metric candidates in the order of the family's signals."""
    for signal in playbook_for(context):
        for metric in signal.metrics:
            if metric in context.prometheus_bindings:
                yield signal, metric
                break


def signal_descriptor(context: IncidentContext, signal: Signal, name: str) -> dict:
    metadata = context.telemetry_catalog.get("prometheus", {}).get(name, {})
    kind = metadata.get("type")
    if kind in (None, "", "unknown", "untyped"):
        kind = "counter" if signal.counter else "gauge"
    relationship = _RELATIONSHIPS.get(signal.scope, "")
    if context.prometheus_related_host and signal.scope in {"pod_node", "osd_host"}:
        relationship += f" ({context.prometheus_related_host})"
    return {
        **metadata,
        "name": name,
        "type": kind,
        "signal": signal.name,
        "relationship": relationship,
    }
