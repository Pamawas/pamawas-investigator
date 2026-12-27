"""Bounded query planning from each provider's discovered schema."""

import asyncio
import json
import logging
import math
import re
import time
from datetime import UTC, datetime, timedelta
from itertools import islice
from typing import Any

from adapters import LokiError, PrometheusError
from models import IncidentContext, ToolResult
from service.metric_semantics import metric_semantic_terms
from service.prometheus_admission import (
    scoped_alert_expression,
    scoped_metric_expression,
    source_prometheus_scope,
)
from service.provider_schema import (
    ROLE_ALIASES,
    SUBJECT_ROLES,
    alert_labels_from_context,
    resolve_roles,
    selector_for,
)
from service.telemetry_observations import incident_window
from service.telemetry_queries import (
    prometheus_query_key,
    query_loki_observations,
    query_prometheus_observations,
)

logger = logging.getLogger(__name__)
_METRIC_SELECTOR = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^{}]*\})?$")
_METRIC_REFERENCE = re.compile(r"([a-zA-Z_:][a-zA-Z0-9_:]*)\s*\{")
_TOKEN = re.compile(r"[a-z0-9]+")
_RELATED_QUERY_ATTEMPT_LIMIT = 6
_MAX_RELATED_SIGNALS = 2
_MAX_SIGNATURE_SIMILARITY = 0.6
_SELECTOR_LABEL_PROBE_LIMIT = 32
_LOKI_PROBE_LIMIT = 6
_LOKI_PROBE_TIMEOUT_SECONDS = 8
_LOKI_PROBE_WINDOW = timedelta(hours=6)
_LOKI_LABEL = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]{0,127}")
_EMITTER_LABELS = frozenset({"app", "application", "component", "container", "job", "process"})
_SUBJECT_LABEL_KEYS = frozenset(
    alias
    for role, aliases in ROLE_ALIASES.items()
    if role in SUBJECT_ROLES
    for alias in aliases
)

# Provider labels that can hold the identity of the thing an alert is about.
#
# Used only by the value-first probe: a value the provider actually returns for
# one of these labels is a verified subject match, not an inferred one. Kept to
# identity-shaped labels so a probe cannot latch onto an unrelated dimension.
SUBJECT_VALUE_LABELS: tuple[str, ...] = (
    "pod", "kubernetes_pod_name", "k8s_pod_name", "pod_name",
    "container", "kubernetes_container_name", "k8s_container_name", "container_name",
    "node", "kubernetes_node_name", "k8s_node_name", "nodename",
    "instance", "host", "endpoint", "address",
    "ceph_daemon", "datname", "database", "db",
    "service", "service_name", "job",
)
_CANDIDATE_AUDIT_LIMIT = 12
_EXACT_LABEL_MATCHER = re.compile(
    r'([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*"((?:\\.|[^"\\])*)"'
)


def _tokens(value: Any) -> set[str]:
    return set(_TOKEN.findall(str(value or "").lower().replace("_", " ")))


def _semantic_tokens(value: Any) -> set[str]:
    return set(metric_semantic_terms(value))


def _context_terms(context: IncidentContext) -> tuple[set[str], set[str]]:
    """Return primary-alert and target-scope terms without assuming a metric schema."""
    primary = _semantic_tokens(context.title)
    scope: set[str] = set()
    for target in context.affected_services or []:
        scope.update(_tokens(target))
    return primary, scope


def _descriptor_tokens(descriptor: dict[str, Any]) -> set[str]:
    return _semantic_tokens(
        f"{descriptor.get('name', '')} {descriptor.get('help', '')}"
    )


def _canonical_metric_catalog(catalog: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Resolve duplicate metadata rows independently of provider response order."""
    selected: dict[str, dict[str, Any]] = {}
    for descriptor in catalog:
        if not isinstance(descriptor, dict):
            continue
        name = str(descriptor.get("name") or "")
        if not name:
            continue
        candidate_key = (
            int(bool(descriptor.get("unit"))),
            int(bool(descriptor.get("help"))),
            int(bool(descriptor.get("type"))),
            json.dumps(descriptor, sort_keys=True, default=str),
        )
        current = selected.get(name)
        current_key = (
            int(bool(current.get("unit"))),
            int(bool(current.get("help"))),
            int(bool(current.get("type"))),
            json.dumps(current, sort_keys=True, default=str),
        ) if current is not None else None
        if current_key is None or candidate_key > current_key:
            selected[name] = descriptor
    return [selected[name] for name in sorted(selected)]


def _common_catalog_terms(catalog: list[dict[str, Any]]) -> set[str]:
    """Derive generic vocabulary from this catalog instead of a built-in taxonomy."""
    if not catalog:
        return set()
    counts: dict[str, int] = {}
    for descriptor in catalog:
        for token in _descriptor_tokens(descriptor):
            counts[token] = counts.get(token, 0) + 1
    threshold = max(5, (len(catalog) + 9) // 10)
    return {token for token, count in counts.items() if count >= threshold}


def _signature(
    descriptor: dict[str, Any], scope_terms: set[str], common_terms: set[str]
) -> set[str]:
    return _descriptor_tokens(descriptor) - scope_terms - common_terms


def _similarity(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left.intersection(right)) / len(left.union(right))


def _related_metric_plan(
    catalog: list[dict[str, Any]],
    context: IncidentContext,
    excluded_names: set[str],
) -> tuple[list[tuple[dict[str, Any], set[str]]], dict[str, Any]]:
    """Require incident-domain overlap before ranking related metrics."""
    primary_terms, scope_terms = _context_terms(context)
    common_terms = _common_catalog_terms(catalog)
    primary_signature = primary_terms - common_terms - scope_terms
    ranked = []
    rejected = []
    rejected_total = 0
    for descriptor in catalog:
        name = str(descriptor.get("name") or "")
        if not name or name in excluded_names:
            continue
        signature = _signature(descriptor, scope_terms, common_terms)
        overlap = signature.intersection(primary_signature)
        if not overlap:
            rejected_total += 1
            if len(rejected) < _CANDIDATE_AUDIT_LIMIT:
                rejected.append({
                    "name": name,
                    "reason": "no_incident_domain_overlap",
                })
            continue
        similarity = _similarity(signature, primary_signature)
        score = (
            len(overlap),
            int(similarity * 1000),
            int(bool(descriptor.get("unit"))),
            int(bool(descriptor.get("help"))),
        )
        ranked.append((score, name, descriptor, signature, sorted(overlap)))
    ranked.sort(key=lambda item: (*tuple(-part for part in item[0]), item[1]))
    candidates = [
        (descriptor, signature)
        for _, _, descriptor, signature, _ in ranked
    ]
    audit = {
        "policy_version": 1,
        "stage": "related_metric_recovery",
        "catalog_revision_id": context.telemetry_catalog_revision_id,
        "catalog_content_hash": context.telemetry_catalog_content_hash,
        "primary_terms": sorted(primary_signature),
        "accepted": [
            {
                "name": name,
                "domain_overlap": overlap,
                "score": {
                    "domain_overlap": score[0],
                    "semantic_similarity_milli": score[1],
                    "has_unit": score[2],
                    "has_help": score[3],
                },
            }
            for score, name, _, _, overlap in ranked[:_CANDIDATE_AUDIT_LIMIT]
        ],
        "accepted_total": len(ranked),
        "rejected": rejected,
        "rejected_total": rejected_total,
    }
    return candidates, audit


def _related_metric_candidates(
    catalog: list[dict[str, Any]],
    context: IncidentContext,
    excluded_names: set[str],
) -> list[tuple[dict[str, Any], set[str]]]:
    """Compatibility wrapper returning only admitted related candidates."""
    return _related_metric_plan(catalog, context, excluded_names)[0]


def _has_series(result: dict[str, Any]) -> bool:
    return (
        result.get("status") == "success"
        and isinstance(result.get("data"), dict)
        and bool(result["data"].get("result"))
    )


def _has_time_variation(result: dict[str, Any]) -> bool:
    """Related evidence must change in-window, not merely exist as static metadata."""
    if not _has_series(result):
        return False
    for series in result["data"].get("result", []):
        points = series.get("values") if isinstance(series, dict) else None
        if not isinstance(points, list):
            continue
        values = []
        for point in points:
            if not isinstance(point, list) or len(point) < 2:
                continue
            try:
                value = float(point[1])
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                values.append(value)
        if len(values) >= 2:
            spread = max(values) - min(values)
            tolerance = max(1e-12, max(abs(value) for value in values) * 1e-9)
            if spread > tolerance:
                return True
    return False


def _incident_label_values(context: IncidentContext) -> dict[str, list[str]]:
    """Return stable, de-duplicated label values from the incident lifecycle."""
    values_by_key: dict[str, list[str]] = {
        key: [value] for key, value in context.condition_ref.labels.items()
    } if context.condition_ref is not None else {}
    events = sorted(
        context.events or [],
        key=lambda event: (
            str(event.get("timestamp") or ""),
            str(event.get("id") or ""),
            json.dumps(event.get("labels") or {}, sort_keys=True, default=str),
        ),
    )
    for event in events:
        reference = event.get("condition_ref")
        reference_labels = (
            reference.get("labels")
            if isinstance(reference, dict)
            else getattr(reference, "labels", None)
        )
        for labels in (event.get("labels"), reference_labels):
            if not isinstance(labels, dict):
                continue
            for key, value in labels.items():
                normalized_key = str(key)
                normalized_value = str(value)
                values = values_by_key.setdefault(normalized_key, [])
                if normalized_value not in values:
                    values.append(normalized_value)
    return values_by_key


def _selector_keys(
    available: set[str], values_by_key: dict[str, list[str]], identities: list[str]
) -> list[str]:
    keys = sorted(
        available,
        key=lambda key: (
            key not in values_by_key,
            not any(value in identities for value in values_by_key.get(key, [])),
            key,
        ),
    )
    direct = [key for key in keys if key in values_by_key]
    # When the provider exposes incident-carried keys, a mismatch means it has
    # no coverage for this target. Probing unrelated dimensions would turn a
    # source gap into an inferred mapping. Only inspect the bounded provider
    # schema when there are no shared keys at all.
    return direct or keys


def _matched_target_value(
    response: dict[str, Any],
    identities: list[str],
) -> str | None:
    if response.get("status") != "success" or not isinstance(response.get("data"), list):
        return None
    available_values = {str(value) for value in response["data"]}
    return next((value for value in identities if value in available_values), None)


def _expression_target_coverage(
    expression: str, context: IncidentContext
) -> dict[str, Any] | None:
    """Validate one exact PromQL matcher against an affected target identity."""
    identities = {
        str(value).strip()
        for value in context.affected_services or []
        if str(value).strip()
    }
    for key, encoded in _EXACT_LABEL_MATCHER.findall(expression):
        try:
            value = json.loads(f'"{encoded}"')
        except json.JSONDecodeError:
            continue
        if value in identities:
            return {
                "validated": True,
                "method": "exact_incident_identity",
                "label": key,
                "value": value,
            }
    return None


def investigation_window(context: IncidentContext) -> tuple[str, str]:
    """Use the incident's historical window, including a short baseline and tail."""
    start, end = incident_window(context, datetime.now(UTC))
    return start.isoformat(), end.isoformat()


def _loki_target_pairs(
    context: IncidentContext, catalog: list[str]
) -> list[tuple[str, str]]:
    available = {label for label in catalog if _LOKI_LABEL.fullmatch(label)}
    values_by_key = _incident_label_values(context)
    identities = list(dict.fromkeys(
        value.strip() for value in context.affected_services or []
        if isinstance(value, str) and 0 < len(value.strip()) <= 512
    ))
    keys = _selector_keys(available, values_by_key, identities)
    pairs = (
        (key, value) for key in keys for value in identities
        if key not in values_by_key or value in values_by_key[key]
    )
    return list(islice(pairs, _LOKI_PROBE_LIMIT))


def _role_loki_probes(
    context: IncidentContext, catalog: list[str]
) -> list[tuple[str, str, str, str, dict[str, str]]]:
    """Return (label, value, probe selector, log selector) for semantic roles.

    The alert and the provider may spell a role differently. Both sides are
    resolved through :mod:`service.provider_schema`; the returned selectors use
    the provider's labels, never the alert's spelling.
    """
    available = {label for label in catalog if _LOKI_LABEL.fullmatch(label)}
    alert_labels = alert_labels_from_context(
        context.condition_ref.labels if context.condition_ref else {},
        (event.get("labels") or {} for event in context.events or []),
    )
    roles = resolve_roles(alert_labels, available)

    pod_is_subject = "pod" in resolve_roles(alert_labels, alert_labels)
    probes: list[tuple[str, str, str, str, dict[str, str]]] = []
    for role, context_roles in (
        ("pod", ("namespace", "cluster")),
        ("container", ("namespace", "cluster")),
        ("ceph_daemon", ("cluster",)),
        ("node", ("cluster",)),
    ):
        binding = roles.get(role)
        if binding is None or (role == "container" and pod_is_subject):
            continue
        chosen_roles = (role, *context_roles)
        probe_selector = selector_for(roles, context_roles)
        log_selector = selector_for(roles, chosen_roles)
        scope = {
            roles[key].provider_label: roles[key].value for key in chosen_roles if key in roles
        }
        probes.append((
            binding.provider_label,
            binding.value,
            probe_selector,
            log_selector,
            scope,
        ))
    return probes


async def _structured_loki_coverage(
    adapter, context: IncidentContext, labels: list[str], start: str, end: str, budget: int,
) -> dict:
    """Scope a log-field search to an emitter in the alert's source labels."""
    reference = context.condition_ref
    if reference is None or budget <= 0:
        return {"validated": False, "probes": 0}
    source = reference.labels
    target_labels = {
        key: value for key, value in source.items()
        if value in context.affected_services and 0 < len(value) <= 512
    }
    if len(set(target_labels.values())) != 1:
        return {"validated": False, "probes": 0}
    target = next(iter(target_labels.values()))
    emitter_values = sorted({
        source[key] for key in _EMITTER_LABELS & source.keys()
        if source[key] and source[key] != target
    })
    scope_labels = sorted(
        label for label in labels if _LOKI_LABEL.fullmatch(label)
        and _tokens(label) & _EMITTER_LABELS
    )
    alert_labels = alert_labels_from_context(
        source, (event.get("labels") or {} for event in context.events or []),
    )
    roles = resolve_roles(alert_labels, labels)
    partitions = {
        roles[role].provider_label: roles[role].value
        for role in ("cluster", "namespace")
        if role in roles
    }
    pairs = ((label, value) for label in scope_labels for value in emitter_values)
    attempt = 0
    for attempt, (label, value) in enumerate(islice(pairs, budget), 1):
        scope = {**partitions, label: value}
        selector = "{" + ",".join(
            f"{key}={json.dumps(value, ensure_ascii=False)}" for key, value in sorted(scope.items())
        ) + "}"
        if not await _loki_probe_matches(adapter, label, value, selector, start, end):
            continue
        return {
            "validated": True, "method": "structured_log_target", "label": label, "value": value,
            "stream_scope": scope, "target_labels": sorted(target_labels), "target_value": target,
            "selector": selector + " |= " + json.dumps(target, ensure_ascii=False),
            "start": start, "end": end, "probes": attempt,
        }
    return {"validated": False, "probes": attempt}


def _subject_value_candidates(context: IncidentContext, identities: list[str]) -> list[str]:
    """Extend subject identities with the alert-label values that can name them.

    A resource id names its subject after the slash: `node/pve` is the host
    `pve`, and that is what a log shipper running on the host labels its own
    records with. Subject-role label values (and resource-id tails) come first,
    ahead of affected services and unrelated alert metadata, so a bounded probe
    budget reaches the specific subject identity before it runs out.
    """
    if context.condition_ref is None:
        return identities
    prioritized: list[str] = []
    deferred: list[str] = []
    for key, raw in context.condition_ref.labels.items():
        text = str(raw).strip()
        if not (0 < len(text) <= 512):
            continue
        if str(key) in _SUBJECT_LABEL_KEYS:
            if "/" in text:
                tail = text.rsplit("/", 1)[-1].strip()
                if tail:
                    prioritized.append(tail)
            prioritized.append(text)
        else:
            deferred.append(text)

    candidates: list[str] = []
    for value in (*prioritized, *identities, *deferred):
        if value and value not in candidates:
            candidates.append(value)
    return candidates


async def _probe_subject_value_loki(
    adapter, context: IncidentContext, labels: list[str], start: str, end: str, budget: int,
) -> tuple[dict[str, Any] | None, int]:
    """Probe the incident's subject value across subject-capable provider labels.

    The alert says `instance=kube-3`; Loki stores that node's journal under
    `node=kube-3` and has no `instance` label on those streams. Resolving roles
    by label name cannot bridge that: `instance` is a shared key, so the
    identity probe tries only `{instance="kube-3"}`, fails, and reports a
    coverage gap while the logs are present under another label.

    Enumerating every label pair is not the alternative — provider vocabularies
    are exporter-defined and unbounded. Instead the *value* is probed against
    the labels that can legitimately hold a subject identity, and a match is
    accepted only when the provider returns that exact value. Nothing is
    inferred: a wrong label returns no value and is discarded.
    """
    if budget <= 0:
        return None, 0
    available = {label for label in labels if _LOKI_LABEL.fullmatch(label)}
    candidates = [label for label in SUBJECT_VALUE_LABELS if label in available]
    if not candidates:
        return None, 0

    identities = list(dict.fromkeys(
        value.strip() for value in (context.affected_services or [])
        if isinstance(value, str) and 0 < len(value.strip()) <= 512
    ))
    identities = _subject_value_candidates(context, identities)

    attempted = 0
    for identity in identities:
        for label in candidates:
            if attempted >= budget:
                return None, attempted
            attempted += 1
            selector = "{" + label + "=" + json.dumps(identity, ensure_ascii=False) + "}"
            if await _loki_probe_matches(adapter, label, identity, selector, start, end):
                return {
                    "validated": True, "method": "subject_value_probe",
                    "label": label, "value": identity, "selector": selector,
                    "start": start, "end": end, "probes": attempted,
                }, attempted
    return None, attempted


async def _loki_probe_matches(
    adapter, label: str, value: str, selector: str, start: str, end: str,
) -> bool:
    response = await adapter.query_label_values(label, start=start, end=end, selector=selector)
    if response.get("status") != "success" or not isinstance(response.get("data"), list):
        raise LokiError("Loki subject coverage probe failed")
    return _matched_target_value(response, [value]) == value


async def _probe_role_loki(
    adapter, context: IncidentContext, labels: list[str], start: str, end: str
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], int]:
    """Probe semantic roles. Returns (validated, probe results, attempts)."""
    probes = _role_loki_probes(context, labels)
    results: list[dict[str, Any]] = []
    for attempt, (label, identity, probe_selector, log_selector, scope) in enumerate(
        probes[:_LOKI_PROBE_LIMIT], 1
    ):
        matched = await _loki_probe_matches(adapter, label, identity, probe_selector, start, end)
        results.append({
            "label": label, "value": identity,
            "selector": probe_selector, "matched": matched,
        })
        if matched:
            return {
                "validated": True, "method": "role_subject", "label": label,
                "value": identity, "selector": log_selector,
                "stream_scope": scope,
                "start": start, "end": end, "probes": attempt,
                "role_probes": results,
            }, results, attempt
    return None, results, len(results)


async def _probe_identity_loki(
    adapter, context: IncidentContext, labels: list[str], start: str, end: str
) -> tuple[dict[str, Any] | None, int]:
    """Fallback identity probe for provider shapes without a known role."""
    attempted = 0
    for label, identity in _loki_target_pairs(context, labels):
        selector = "{" + label + "=" + json.dumps(identity, ensure_ascii=False) + "}"
        attempted += 1
        if await _loki_probe_matches(adapter, label, identity, selector, start, end):
            return {
                "validated": True, "method": "exact_incident_identity", "label": label,
                "value": identity, "selector": selector, "start": start, "end": end,
                "probes": attempted,
            }, attempted
    return None, attempted


async def _probe_loki_coverage(adapter, context: IncidentContext) -> dict[str, Any]:
    if not context.affected_services or not context.started_at:
        return {"validated": False, "reason": "incident_target_or_window_missing"}
    start, end = investigation_window(context)
    window_end = datetime.fromisoformat(end)
    start = max(datetime.fromisoformat(start), window_end - _LOKI_PROBE_WINDOW).isoformat()
    pinned = (context.telemetry_catalog or {}).get("loki", {})
    if context.telemetry_catalog_revision_id:
        labels = list(pinned)
    else:
        response = await adapter.query_labels()
        if response.get("status") != "success" or not isinstance(response.get("data"), list):
            return {"validated": False, "reason": "provider_label_catalog_unavailable"}
        labels = [label for label in response["data"] if isinstance(label, str)]

    # Semantic-role probes come first: the alert and the provider may spell the
    # same role differently (`pod` vs `kubernetes_pod_name`). Only a value the
    # provider actually returns for that role validates coverage.
    role_result, role_results, attempted = await _probe_role_loki(
        adapter, context, labels, start, end
    )
    if role_result is not None:
        return role_result
    if role_results:
        coverage = await _structured_loki_coverage(
            adapter, context, labels, start, end, _LOKI_PROBE_LIMIT - attempted,
        )
        coverage["probes"] += attempted
        if coverage["validated"]:
            coverage["role_probes"] = role_results
            return coverage
        # A role resolved by label name can still point at the wrong label: the
        # alert says `instance` and the logs carry `node`. Before declaring a
        # coverage gap, probe the subject value itself.
        return await _finish_loki_coverage(
            adapter, context, labels, start, end, coverage,
            extra={"role_probes": role_results},
        )

    # No semantic role matched the provider schema: fall back to the existing
    # identity-label discovery for shapes this module does not know.
    identity_result, attempted = await _probe_identity_loki(
        adapter, context, labels, start, end
    )
    if identity_result is not None:
        return identity_result
    coverage = await _structured_loki_coverage(
        adapter, context, labels, start, end, _LOKI_PROBE_LIMIT - attempted,
    )
    coverage["probes"] += attempted
    if coverage["validated"]:
        return coverage
    return await _finish_loki_coverage(adapter, context, labels, start, end, coverage)


async def _finish_loki_coverage(
    adapter, context, labels, start, end, coverage: dict, extra: dict | None = None,
) -> dict[str, Any]:
    """Try the value-first probe, then report the coverage outcome."""
    value_result, value_attempts = await _probe_subject_value_loki(
        adapter, context, labels, start, end, _LOKI_PROBE_LIMIT - coverage["probes"],
    )
    coverage["probes"] += value_attempts
    if value_result is not None:
        return {**value_result, **(extra or {})}
    return {**coverage, "reason": "no_stream_for_subject", **(extra or {})}


async def loki_target_coverage(adapter, context: IncidentContext) -> dict[str, Any]:
    """Cache one bounded incident-window lookup. Retain only the incident's own value."""
    if context.loki_target_coverage is None:
        try:
            async with asyncio.timeout(_LOKI_PROBE_TIMEOUT_SECONDS):
                context.loki_target_coverage = await _probe_loki_coverage(adapter, context)
        except (LokiError, TimeoutError, AttributeError, ValueError):
            context.loki_target_coverage = {"validated": False, "reason": "live_probe_unavailable"}
    return context.loki_target_coverage


class QueryRecovery:
    """Record discovery and data calls so recovery evidence remains auditable."""

    def __init__(self, tools, context: IncidentContext, max_logs: int, prior_calls=()):
        self.tools = tools
        self.context = context
        self.max_logs = max_logs
        self.calls: list[ToolResult] = []
        self.counter_metric = False
        self._prometheus_selector_checked = False
        self._prometheus_selector: str | None = None
        self._target_coverage: dict[str, dict[str, Any]] = {}
        self._metric_catalog: list[dict[str, Any]] | None = None
        self._prometheus_results = {
            key: call.result
            for call in prior_calls
            if call.tool_name == "query_prometheus"
            and (key := prometheus_query_key(call.arguments))
        }

    async def call(self, name: str, arguments: dict, method, *args) -> dict[str, Any]:
        started = time.monotonic()
        try:
            result = await method(*args)
        except (LokiError, PrometheusError, TimeoutError) as exc:
            result = {"status": "error", "error": str(exc)}
        self.calls.append(
            ToolResult(name, arguments, result, (time.monotonic() - started) * 1000)
        )
        return result

    async def prometheus_selector(self) -> str | None:
        """Match incident identities against Prometheus's returned keys and values."""
        provider = "prometheus"
        if self._prometheus_selector_checked:
            return self._prometheus_selector
        if self.context.telemetry_catalog_revision_id and (
            binding := source_prometheus_scope(self.context)
        ):
            self._prometheus_selector_checked = True
            matchers = ",".join(
                f"{key}={json.dumps(value)}" for key, value in sorted(binding.items())
            )
            self._prometheus_selector = "{" + matchers + "}"
            return self._prometheus_selector
        adapter = self.tools._prometheus_adapter
        catalog = await self.call("get_prometheus_labels", {}, adapter.query_labels)
        self._prometheus_selector_checked = True
        if catalog.get("status") != "success" or not isinstance(catalog.get("data"), list):
            coverage = {
                "validated": False,
                "reason": "provider_label_catalog_unavailable",
            }
            self._target_coverage[provider] = coverage
            catalog["target_coverage"] = coverage
            return None
        available = {str(key) for key in catalog["data"]}
        incident_label_values = _incident_label_values(self.context)
        identities = [
            value
            for value in dict.fromkeys(
                str(item).strip() for item in self.context.affected_services or []
            )
            if value
        ]
        if not identities:
            coverage = {
                "validated": False,
                "reason": "incident_has_no_target_identity",
            }
            self._target_coverage[provider] = coverage
            catalog["target_coverage"] = coverage
            return None
        # Prefer incident-carried keys. Probe the bounded provider schema only
        # when it shares no keys with the incident; no label vocabulary is baked in.
        candidate_keys = _selector_keys(available, incident_label_values, identities)
        for key in candidate_keys[:_SELECTOR_LABEL_PROBE_LIMIT]:
            response = await self.call(
                "get_prometheus_labels", {"label": key}, adapter.query_label_values, key
            )
            matched = _matched_target_value(response, identities)
            if matched is None:
                continue
            selector = "{" + key + "=" + json.dumps(matched) + "}"
            coverage = {
                "validated": True,
                "method": "exact_incident_identity",
                "label": key,
                "value": matched,
            }
            self._target_coverage[provider] = coverage
            catalog["target_coverage"] = coverage
            self._prometheus_selector = selector
            return selector
        coverage = {
            "validated": False,
            "reason": "no_exact_target_label_match",
        }
        self._target_coverage[provider] = coverage
        catalog["target_coverage"] = coverage
        return None

    @property
    def target_coverage(self) -> dict[str, dict[str, Any]]:
        """Return the bounded coverage decision for recovery model context and audit."""
        return {
            provider: dict(coverage)
            for provider, coverage in self._target_coverage.items()
        }

    async def metric_catalog(self) -> list[dict[str, Any]]:
        if self._metric_catalog is not None:
            return self._metric_catalog
        if self.context.telemetry_catalog_revision_id:
            catalog = (self.context.telemetry_catalog or {}).get("prometheus", {})
            data = list(catalog.values()) if isinstance(catalog, dict) else []
        else:
            adapter = self.tools._prometheus_adapter
            response = await self.call(
                "get_prometheus_metadata", {}, adapter.query_metric_catalog
            )
            raw_data = response.get("data")
            data = raw_data if isinstance(raw_data, list) else []
        self._metric_catalog = _canonical_metric_catalog(data)
        return self._metric_catalog

    async def _query_metric(
        self,
        descriptor: dict[str, Any],
        expression: str,
        start: str,
        end: str,
        role: str,
    ) -> dict[str, Any]:
        result = await self._call_prometheus(expression, start, end, descriptor)
        result["signal_role"] = role
        result.setdefault("target_coverage", self._target_coverage.get(
            "prometheus", {"validated": False, "reason": "selector_not_validated"}
        ))
        return result

    async def _call_prometheus(
        self, expression: str, start: str, end: str, metadata: dict | None = None,
    ) -> dict:
        arguments = {"promql": expression, "start": start, "end": end}
        key = prometheus_query_key(arguments, self.context, now=datetime.now(UTC))
        if key in self._prometheus_results:
            return dict(self._prometheus_results[key])
        result = await self.call(
            "query_prometheus", arguments, query_prometheus_observations,
            self.tools._prometheus_adapter, arguments, self.context, metadata,
        )
        if key := prometheus_query_key(arguments):
            self._prometheus_results[key] = result
        if result.get("status") == "success" and "target_coverage" in result:
            self._target_coverage["prometheus"] = result["target_coverage"]
        return result

    async def replay_alert_expression(self) -> None:
        if self.tools._prometheus_adapter is None:
            return
        expression = scoped_alert_expression(self.context)
        if expression is None:
            return
        start, end = investigation_window(self.context)
        result = await self._call_prometheus(expression, start, end)
        result["signal_role"] = "alert_expression"

    async def collect_initial(self, budget: int) -> None:
        """Collect the alert signal and a few scoped observations before synthesis."""
        if budget <= 0:
            return
        await self.replay_alert_expression()
        remaining = budget - len(self.calls)
        if remaining > 0 and self.tools._loki_adapter is not None:
            before = len(self.calls)
            await self.recover_loki()
            remaining -= sum(call.tool_name == "query_loki" for call in self.calls[before:])
        if remaining <= 0 or self.tools._prometheus_adapter is None:
            return
        if self.context.prometheus_scopes is not None:
            return
        expression = scoped_alert_expression(self.context) or ""
        await self.recover_related_prometheus(
            primary_expression=expression, attempt_limit=min(2, remaining),
            primary_needed=not any(_has_series(call.result) for call in self.calls
                                   if call.tool_name == "query_prometheus"),
        )

    async def recover_loki(self) -> None:
        coverage = await loki_target_coverage(self.tools._loki_adapter, self.context)
        self._target_coverage["loki"] = coverage
        self.calls.append(ToolResult(
            "get_loki_labels", {}, {"target_coverage": coverage, "_private": True}, 0.0
        ))
        selector = coverage.get("selector")
        if selector is None:
            return
        start, end = coverage["start"], coverage["end"]
        arguments = {"logql": selector, "start": start, "end": end, "limit": self.max_logs}
        result = await self.call(
            "query_loki", arguments, query_loki_observations, self.tools._loki_adapter,
            arguments, self.context, coverage,
        )
        result["signal_role"] = "recovered_target"
        result["target_coverage"] = coverage

    async def recover_prometheus(self, candidates: list[dict]) -> None:
        if self.context.prometheus_scopes is not None:
            return
        selector = await self.prometheus_selector()
        if selector is None:
            return
        start, end = investigation_window(self.context)
        excluded_names = set()
        attempts = 0
        for descriptor in candidates:
            name = str(descriptor.get("name") or "")
            expression = scoped_metric_expression(name, descriptor, self.context, selector)
            if expression is None:
                continue
            attempts += 1
            excluded_names.add(name)
            result = await self._query_metric(
                descriptor, expression, start, end, "recovered_primary"
            )
            if _has_series(result) or attempts >= 3:
                break
        await self.recover_related_prometheus(selector, excluded_names)

    async def _related_prometheus_selector(self, selector: str | None) -> str | None:
        """Resolve a selector and validate supplied scope for runs without a pinned catalog."""
        if selector is None:
            return await self.prometheus_selector()
        if not self.context.telemetry_catalog_revision_id:
            coverage = _expression_target_coverage(selector, self.context)
            if coverage is None:
                return None
            self._target_coverage["prometheus"] = coverage
        return selector

    async def recover_related_prometheus(
        self,
        selector: str | None = None,
        excluded_names: set[str] | None = None,
        primary_expression: str = "",
        attempt_limit: int = _RELATED_QUERY_ATTEMPT_LIMIT,
        primary_needed: bool = False,
    ) -> None:
        """Query up to two changing, semantically distinct target signals."""
        if self.context.prometheus_scopes is not None:
            return
        selector = await self._related_prometheus_selector(selector)
        if selector is None:
            return
        excluded = set(excluded_names or ())
        excluded.update(_METRIC_REFERENCE.findall(primary_expression))
        catalog = await self.metric_catalog()
        start, end = investigation_window(self.context)
        selected_signatures: list[set[str]] = []
        attempts = 0
        candidates, audit = _related_metric_plan(catalog, self.context, excluded)
        self.calls.append(
            ToolResult(
                "select_prometheus_candidates",
                {"stage": "related_metric_recovery"},
                {
                    "status": "success",
                    "_private": True,
                    "_candidate_selection_audit": audit,
                },
                0.0,
            )
        )
        for descriptor, signature in candidates:
            if attempts >= attempt_limit:
                return
            if any(
                _similarity(signature, selected) > _MAX_SIGNATURE_SIMILARITY
                for selected in selected_signatures
            ):
                continue
            expression = scoped_metric_expression(
                str(descriptor.get("name") or ""), descriptor, self.context, selector,
            )
            if expression is None:
                continue
            attempts += 1
            result = await self._query_metric(
                descriptor, expression, start, end,
                "recovered_primary" if primary_needed else "related_candidate",
            )
            if primary_needed and _has_series(result):
                primary_needed = False
                selected_signatures.append(signature)
                continue
            if not _has_time_variation(result):
                continue
            result["signal_role"] = "related"
            selected_signatures.append(signature)
            if len(selected_signatures) >= _MAX_RELATED_SIGNALS:
                return

    async def counter_rate(self, arguments: dict) -> None:
        match = _METRIC_SELECTOR.fullmatch(str(arguments.get("promql", "")))
        if match is None:
            return
        target_coverage = _expression_target_coverage(
            str(arguments.get("promql", "")), self.context
        )
        if target_coverage is None and not self.context.telemetry_catalog_revision_id:
            return
        catalog = await self.metric_catalog()
        metadata = next(
            (item for item in catalog if item.get("name") == match.group(1)),
            None,
        )
        if not metadata or metadata.get("type") != "counter":
            return
        self.counter_metric = True
        start, end = investigation_window(self.context)
        expression = f"rate({arguments['promql']}[5m])"
        result = await self._call_prometheus(expression, start, end, metadata)
        result["signal_role"] = "recovered_primary"
        if target_coverage is not None:
            result.setdefault("target_coverage", target_coverage)
