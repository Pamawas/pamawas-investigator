#!/usr/bin/env python3.14
"""PoC: discover provider bindings from an alert's labels.

This is the deterministic discovery the plan asks for. It never assumes this
cluster's label names or values:

- Provider label schemas are read from Prometheus `/api/v1/labels` and Loki
  `/loki/api/v1/labels`.
- Semantic roles (`pod`, `namespace`, `container`, `node`, ...) are resolved
  against the label names each provider actually exposes, and against whichever
  spelling the alert happens to use.
- Metric sources are discovered by querying `/api/v1/series` with selectors
  built from the alert's own label values.
- Loki coverage is only declared valid when a returned stream carries the
  alert's own subject value.

No host names, node names, instance addresses, namespaces or label spellings
are hardcoded.

Usage:
    PROMETHEUS_URL=http://localhost:19090 \
    LOKI_URL=http://localhost:13100 \
    python3.14 scripts/discover_provider_bindings.py \
        --labels '{"pod":"...","namespace":"...","container":"..."}'
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.parse
import urllib.request
from collections.abc import Iterable

# Semantic roles -> plausible provider label spellings. The alias list is
# intentionally semantic, not cluster-specific. Whether a spelling exists is
# resolved from the provider's own /labels response and from the alert labels.
ROLE_ALIASES: dict[str, tuple[str, ...]] = {
    "pod": ("pod", "kubernetes_pod_name", "k8s_pod_name", "pod_name"),
    "namespace": (
        "namespace", "kubernetes_namespace_name", "k8s_namespace_name", "namespace_name",
    ),
    "container": (
        "container", "kubernetes_container_name", "k8s_container_name", "container_name",
    ),
    "node": ("node", "kubernetes_node_name", "k8s_node_name", "nodename"),
    "instance": ("instance", "host", "endpoint", "address"),
    "job": ("job",),
    "cluster": ("cluster",),
    "ceph_daemon": ("ceph_daemon",),
    "database": ("datname", "database", "db"),
    "host": ("hostname", "node", "host", "name"),
}

# Metrics used to prove a binding for each subject kind. These are semantic
# anchors, not exhaustive playbooks.
ANCHOR_METRICS: dict[str, tuple[str, ...]] = {
    "pod": ("kube_pod_info", "container_memory_working_set_bytes"),
    "ceph_daemon": ("ceph_osd_metadata", "ceph_osd_apply_latency_ms"),
    "database": ("pg_stat_statements_seconds_total", "pg_stat_activity_count"),
    "node": ("node_cpu_seconds_total", "node_load1"),
}

HOST_METRICS: tuple[str, ...] = (
    "pve_node_info", "pve_cpu_usage_ratio", "pve_memory_usage_bytes",
    "pve_disk_usage_bytes", "pve_disk_read_bytes", "pve_disk_write_bytes",
)

SUBJECT_ROLES: tuple[str, ...] = ("pod", "container", "ceph_daemon")


class ProviderError(RuntimeError):
    pass


def _get_json(base: str, path: str, params: dict[str, str] | None = None) -> dict:
    query = f"?{urllib.parse.urlencode(params, doseq=True)}" if params else ""
    url = base.rstrip("/") + path + query
    try:
        with urllib.request.urlopen(url, timeout=15) as response:
            payload = json.load(response)
    except Exception as exc:
        raise ProviderError(f"{url}: {exc}") from exc
    if payload.get("status") not in (None, "success"):
        raise ProviderError(f"{url}: {payload.get('status')} {payload.get('error')}")
    return payload


def prometheus_label_names(base: str) -> list[str]:
    payload = _get_json(base, "/api/v1/labels")
    return sorted(str(name) for name in payload.get("data") or [])


def loki_label_names(base: str) -> list[str]:
    payload = _get_json(base, "/loki/api/v1/labels")
    return sorted(str(name) for name in payload.get("data") or [])


def resolve_roles(
    alert_labels: dict[str, str], names: Iterable[str]
) -> dict[str, dict[str, str]]:
    """Resolve each semantic role to the provider label and the alert's value.

    The two sides may use different spellings: the alert says `pod`, Loki says
    `kubernetes_pod_name`; the alert says `datname`, Prometheus says `datname`
    too. Each side is resolved independently through the alias list, so the
    mapping is discovered from the schemas rather than assumed.
    """
    available = set(names)
    roles: dict[str, dict[str, str]] = {}
    for role, aliases in ROLE_ALIASES.items():
        provider_label = next((alias for alias in aliases if alias in available), None)
        alert_key = next((alias for alias in aliases if alias in alert_labels), None)
        if provider_label and alert_key:
            roles[role] = {
                "label": provider_label,
                "value": alert_labels[alert_key],
                "alert_key": alert_key,
            }
    return roles


def selector(roles: dict[str, dict[str, str]], wanted: Iterable[str]) -> str:
    parts = []
    for role in wanted:
        entry = roles.get(role)
        if entry and entry["value"]:
            parts.append(f'{entry["label"]}={json.dumps(entry["value"])}')
    return "{" + ",".join(parts) + "}" if parts else "{}"


def prometheus_series(base: str, match: str) -> list[dict[str, str]]:
    payload = _get_json(base, "/api/v1/series", {"match[]": match})
    return [dict(item) for item in payload.get("data") or []]


def _binding(labels: dict[str, str]) -> dict[str, str]:
    keep = (
        "job", "instance", "cluster", "namespace", "pod", "container",
        "node", "hostname", "id", "name", "database", "datname", "service",
    )
    return {key: labels[key] for key in keep if labels.get(key)}


def _unique_bindings(series: list[dict[str, str]]) -> list[dict[str, str]]:
    return [dict(item) for item in sorted(
        {tuple(sorted(_binding(row).items())) for row in series}
    )]


def subject_selector_roles(subject: str) -> tuple[str, ...]:
    """Roles that identify one subject, excluding labels not shared by its metrics."""
    return {
        "pod": ("pod", "namespace", "cluster"),
        "ceph_daemon": ("ceph_daemon", "cluster"),
        "database": ("database", "instance", "job", "cluster"),
        "node": ("node", "instance", "job", "cluster"),
    }.get(subject, (subject,))


def discover_prometheus(  # noqa: C901 - a linear discovery walk, kept readable
    alert_labels: dict[str, str], base: str
) -> dict[str, object]:
    names = prometheus_label_names(base)
    roles = resolve_roles(alert_labels, names)
    subjects = [role for role in ("pod", "ceph_daemon", "database", "node") if role in roles]

    bindings: dict[str, list[dict[str, str]]] = {}
    for subject in subjects:
        match_roles = subject_selector_roles(subject)
        for metric in ANCHOR_METRICS[subject]:
            match = metric + selector(roles, match_roles)
            unique = _unique_bindings(prometheus_series(base, match))
            if unique:
                bindings[metric] = unique

    # Topology hop: a metadata series can name a host whose metrics live under a
    # different exporter. The host value is read from the discovered series, and
    # the host selector is read back from the host metadata series itself.
    hosts: list[str] = []
    for metric in ("ceph_osd_metadata", "kube_pod_info"):
        for binding in bindings.get(metric, []):
            for key in ("hostname", "node"):
                value = binding.get(key)
                if value and value not in hosts:
                    hosts.append(value)

    for host in hosts:
        node_series: list[dict[str, str]] = []
        for hop_label in ("name", "id", "hostname", "node"):
            if hop_label not in names:
                continue
            hop_value = f"node/{host}" if hop_label == "id" else host
            node_series = prometheus_series(
                base, f'pve_node_info{{{hop_label}={json.dumps(hop_value)}}}'
            )
            if node_series:
                bindings[f"pve_node_info[{hop_label}={json.dumps(hop_value)}]"] = (
                    _unique_bindings(node_series)
                )
                break
        if not node_series:
            continue

        # The metadata row names the exact selector its sibling metrics use
        # (e.g. `id=node/<host>`). Try each label singly; a metric may not carry
        # every label the metadata row carries.
        host_series = node_series[0]
        host_candidates = [
            {key: host_series[key]}
            for key in ("id", "name", "node", "hostname")
            if host_series.get(key)
        ] or [{next(iter(host_series)): next(iter(host_series.values()))}]
        for metric in HOST_METRICS:
            for candidate in host_candidates:
                match = metric + "{" + ",".join(
                    f"{key}={json.dumps(value)}"
                    for key, value in sorted(candidate.items())
                ) + "}"
                unique = _unique_bindings(prometheus_series(base, match))
                if unique:
                    bindings[match] = unique
                    break

    return {
        "provider": "prometheus",
        "label_names_checked": len(names),
        "roles": roles,
        "bindings": bindings,
        "host_hops": hosts,
    }


def _stream_matches_subject(
    stream: dict[str, str], roles: dict[str, dict[str, str]]
) -> bool:
    """A stream covers the subject only when it carries the subject's own value."""
    evidence_roles = [role for role in SUBJECT_ROLES if role in roles]
    if not evidence_roles:
        return False
    return all(
        stream.get(roles[role]["label"]) == roles[role]["value"]
        for role in evidence_roles
    )


def discover_loki(alert_labels: dict[str, str], base: str) -> dict[str, object]:
    names = loki_label_names(base)
    roles = resolve_roles(alert_labels, names)

    # Try increasingly broader selectors. A match only validates coverage when
    # the returned stream carries the alert's own subject value; a namespace
    # match against another pod is recorded as partial context, not coverage.
    candidates: list[str] = []
    if len({"pod", "namespace"} & roles.keys()) == 2:
        candidates.append(selector(roles, ("pod", "namespace")))
    for combo in (("pod",), ("container",), ("node",), ("namespace",), ("cluster",)):
        if combo[0] in roles:
            candidates.append(selector(roles, combo))
    candidates = list(dict.fromkeys(c for c in candidates if c != "{}"))

    probes: list[dict[str, object]] = []
    partial: list[dict[str, object]] = []
    for candidate in candidates:
        try:
            payload = _get_json(base, "/loki/api/v1/series", {"match[]": candidate})
            streams = [dict(item) for item in payload.get("data") or []]
        except ProviderError as exc:
            probes.append({"selector": candidate, "error": str(exc)})
            continue
        matched = [stream for stream in streams if _stream_matches_subject(stream, roles)]
        probe = {
            "selector": candidate,
            "streams": len(streams),
            "subject_streams": len(matched),
            "sample": matched[0] if matched else (streams[0] if streams else None),
        }
        probes.append(probe)
        if matched:
            return {
                "provider": "loki",
                "label_names_checked": len(names),
                "roles": roles,
                "validated": True,
                "selector": candidate,
                "probes": probes,
            }
        if streams:
            partial.append(probe)

    return {
        "provider": "loki",
        "label_names_checked": len(names),
        "roles": roles,
        "validated": False,
        "reason": "no_stream_for_subject",
        "partial_coverage": partial,
        "probes": probes,
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", required=True, help="alert labels as JSON")
    parser.add_argument(
        "--prometheus-url",
        default=os.getenv("PROMETHEUS_URL", "http://prometheus:9090"),
    )
    parser.add_argument(
        "--loki-url", default=os.getenv("LOKI_URL", "http://loki:3100"),
    )
    args = parser.parse_args(argv)

    try:
        alert_labels = json.loads(args.labels)
    except json.JSONDecodeError as exc:
        print(f"invalid --labels JSON: {exc}", file=sys.stderr)
        return 1
    if not isinstance(alert_labels, dict) or not all(
        isinstance(key, str) and isinstance(value, str)
        for key, value in alert_labels.items()
    ):
        print("--labels must be a JSON object of string values", file=sys.stderr)
        return 1

    try:
        output = {
            "alert_labels": dict(sorted(alert_labels.items())),
            "prometheus": discover_prometheus(alert_labels, args.prometheus_url),
            "loki": discover_loki(alert_labels, args.loki_url),
        }
    except ProviderError as exc:
        print(f"provider error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
