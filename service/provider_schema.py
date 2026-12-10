"""Resolve provider label schemas into semantic roles.

Deployments spell the same concept differently: an alert says `pod`, Loki says
`kubernetes_pod_name`; an alert says `datname`, Prometheus says `datname`. This
module resolves each role from the provider's own label schema and from the
alert's labels independently, so no cluster-specific label name is assumed.

The mapping is intentionally small and semantic. Unknown provider labels still
pass through unchanged; this module only answers the roles the investigator
needs to scope a query to the subject it is investigating.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

# Semantic role -> plausible spellings. The value is an alias, not a promise:
# whether a spelling exists is resolved from the provider's /labels response.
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
    "service": ("service", "service_name"),
    "router": ("router", "router_name"),
    "entrypoint": ("entrypoint", "entry_point"),
    "master_host": ("master_host",),
    "horizontalpodautoscaler": ("horizontalpodautoscaler", "hpa"),
    "deployment": ("deployment",),
    "image": ("image",),
    "name": ("name",),
    "filepath": ("filepath",),
    "pool_id": ("pool_id",),
    "id": ("id",),
}

# Roles that name the thing an alert is about. Producer roles (`instance`,
# `job`) are omitted: they may name an exporter rather than the subject.
SUBJECT_ROLES: tuple[str, ...] = (
    "pod", "container", "ceph_daemon", "database", "master_host",
    "horizontalpodautoscaler", "deployment", "image", "name", "filepath",
    "pool_id", "id", "node",
)
# Roles strong enough to admit a Prometheus query even when the alert's
# instance/job point at an exporter. `node` is included because a node-level
# metric scoped by node is a real subject; `namespace` alone is not.
STRONG_SUBJECT_ROLES: tuple[str, ...] = (
    "pod", "container", "ceph_daemon", "database", "master_host",
    "horizontalpodautoscaler", "deployment", "image", "name", "filepath",
    "pool_id", "id", "node",
)


@dataclass(frozen=True)
class RoleBinding:
    """One semantic role resolved on both sides of the provider boundary."""

    role: str
    provider_label: str
    alert_key: str
    value: str

    def selector(self) -> str:
        return f"{self.provider_label}={json.dumps(self.value)}"


def resolve_roles(
    alert_labels: Mapping[str, str], provider_labels: Iterable[str]
) -> dict[str, RoleBinding]:
    """Resolve each role to a provider label and the alert's value.

    The provider label and the alert key may be different spellings of the same
    role. Both sides are resolved through :data:`ROLE_ALIASES`, so a cluster
    that uses `kubernetes_pod_name` in Loki and `pod` in the alert still maps.
    """
    available = set(provider_labels)
    roles: dict[str, RoleBinding] = {}
    for role, aliases in ROLE_ALIASES.items():
        provider_label = next((alias for alias in aliases if alias in available), None)
        alert_key = next((alias for alias in aliases if alias in alert_labels), None)
        if provider_label is None or alert_key is None:
            continue
        value = str(alert_labels[alert_key])
        if value:
            roles[role] = RoleBinding(role, provider_label, alert_key, value)
    return roles


def subject_bindings(roles: Mapping[str, RoleBinding]) -> list[RoleBinding]:
    return [roles[role] for role in SUBJECT_ROLES if role in roles]


def has_strong_subject(roles: Mapping[str, RoleBinding]) -> bool:
    return any(role in roles for role in STRONG_SUBJECT_ROLES)


def selector_for(
    roles: Mapping[str, RoleBinding], wanted: Iterable[str]
) -> str:
    parts = [roles[role].selector() for role in wanted if role in roles]
    return "{" + ",".join(parts) + "}" if parts else "{}"


def exact_selector(labels: Mapping[str, str]) -> str:
    matchers = ",".join(f"{key}={json.dumps(value)}" for key, value in sorted(labels.items()))
    return "{" + matchers + "}"


def alert_labels_from_context(
    condition_labels: Mapping[str, str] | None,
    event_labels: Iterable[Mapping[str, str]] = (),
) -> dict[str, str]:
    """Return one stable value per label, condition labels first.

    Later events only fill keys the condition reference did not carry; a
    changing event value must not rewrite the subject identity mid-run.
    """
    resolved: dict[str, str] = {}
    for key, value in (condition_labels or {}).items():
        text = str(value or "").strip()
        if text:
            resolved[str(key)] = text
    for labels in event_labels:
        for key, value in labels.items():
            text = str(value or "").strip()
            if text and str(key) not in resolved:
                resolved[str(key)] = text
    return resolved
