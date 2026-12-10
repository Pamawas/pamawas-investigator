"""Recognize alert families without turning rule names into metric labels."""

import re

from models import IncidentContext
from service.provider_schema import alert_labels_from_context

_FAMILIES = (
    ("datasource_error", r"\bdatasource\W*error\b"),
    ("ceph_osd_latency", r"(?=.*\bceph\b)(?=.*\bosd\b)(?=.*\b(?:latency|slow)\b)"),
    ("database_replication", r"(?=.*\b(?:postgres|postgre\s*sql|mysql|mariadb|database|db)\b)"
     r"(?=.*\b(?:replica|replication)\b)"),
    ("postgres_connections", r"(?=.*\b(?:postgres|postgre\s*sql)\b)(?=.*\bconnections?\b)"),
    ("postgres_slow_query", r"(?=.*\b(?:postgres|postgre\s*sql)\b)(?=.*\bslow\b)(?=.*\bquery\b)"),
    ("traefik_latency", r"(?=.*\btraefik\b)(?=.*\b(?:latency|slow|duration)\b)"),
    ("traefik_errors", r"(?=.*\btraefik\b)(?=.*\b(?:errors?|failure|5xx)\b)"),
    ("pod_oom", r"(?=.*\b(?:kubernetes|pod|container)\b)(?=.*\b(?:oom(?:\W*killed)?|"
     r"out\W*of\W*memory)\b)"),
    ("pod_crash", r"(?=.*\b(?:kubernetes|pod|container)\b)(?=.*\b(?:restarts?|"
     r"crash(?:\W*loop(?:\W*back\W*off)?)?)\b)"),
    ("node_cpu", r"(?=.*\b(?:node|host)\b)(?=.*\b(?:cpu|load)\b)"),
    ("node_memory", r"(?=.*\b(?:node|host)\b)(?=.*\b(?:memory|ram)\b)"),
)
ALERT_FAMILIES = (*[family for family, _ in _FAMILIES], "other")


def alert_family(context: IncidentContext | None) -> str:
    if context is None:
        return "other"
    labels = alert_labels_from_context(
        context.condition_ref.labels if context.condition_ref else {},
        (
            event["labels"] for event in context.events or []
            if isinstance(event.get("labels"), dict)
        ),
    )
    text = " ".join((
        context.title,
        *(labels.get(key, "") for key in ("alertname", "rule_uid", "component", "domain")),
        *(role for role in ("pod", "node") if labels.get(role)),
    ))
    text = re.sub(r"([A-Z])([A-Z][a-z])", r"\1 \2", text)
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    text = " ".join(re.findall(r"[a-z0-9]+", text.lower()))
    return next((family for family, pattern in _FAMILIES if re.search(pattern, text)), "other")


NEXT_CHECKS = {
    "ceph_osd_latency": "Check OSD slow operations and placement group recovery at the onset.",
    "pod_oom": "Compare the container's working set with its memory limit before the OOM.",
    "pod_crash": "Inspect the container's prior termination reason and logs at its first restart.",
    "postgres_slow_query": "Compare statement execution time with lock waits during the slowdown.",
    "postgres_connections": "Compare active and idle connections with the connection limit.",
    "node_cpu": "Compare CPU utilization, I/O wait, and runnable tasks at the onset.",
    "node_memory": "Compare available memory and swap or reclaim activity at the onset.",
    "traefik_latency": "Compare upstream latency and request volume for the route at the onset.",
    "traefik_errors": "Break down failed requests by upstream and response code at the onset.",
    "database_replication": "Check the replica receiver and replay positions during the lag.",
    "datasource_error": "Inspect the source rule evaluation for its datasource error at the onset.",
}
