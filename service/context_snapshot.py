"""Freeze the typed inputs shared by the prompt and the investigation harness."""

import hashlib
import json
from dataclasses import replace
from datetime import datetime
from typing import Any

from models import ConditionReference, Finding, IncidentContext, NodeCorrelation
from service.evidence_policy import EVIDENCE_POLICY
from service.incident_prompt_context import (
    CONTEXT_SCHEMA,
    build_prompt_context,
    prompt_data_bytes,
    render_snapshot_incident,
)
from service.prompt_context import catalog_prompt

SNAPSHOT_SCHEMA = "pamawas-context-snapshot-v4"
SELECTION_POLICY_VERSION = 2
MAX_SNAPSHOT_BYTES = 256 * 1024


class ContextBudgetError(RuntimeError):
    """The mandatory typed context cannot fit within its budget."""


def _canonical_numbers(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _canonical_numbers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_canonical_numbers(item) for item in value]
    # PostgreSQL JSONB can change the spelling of an integral float or -0.0.
    return int(value) if isinstance(value, float) and value.is_integer() else value


def _snapshot_bytes(document: dict[str, Any]) -> bytes:
    return prompt_data_bytes(_canonical_numbers(document))


def build_context_snapshot(
    context: IncidentContext, condition: Finding, *, prompt_version: str,
    incident_budget: int, checkpoint_budget: int,
) -> dict[str, Any]:
    """Capture bounded data and selected candidates before the first model turn."""
    if context.evaluated_at is None or not context.telemetry_catalog_revision_id:
        raise RuntimeError("Context snapshot requires an evaluation time and catalog pin")
    typed = _canonical_numbers(build_prompt_context(context).to_dict())
    rendered = render_snapshot_incident(typed, incident_budget)
    if rendered is None:
        raise ContextBudgetError("Mandatory incident context exceeds its prompt budget")

    # Keep typed measurements and exact bounded label fields for the harness
    # even if the model's smaller section budget omits some events or labels.
    scope_events = [
        {key: value for key, value in event.items() if key != "untrusted_annotations"}
        for event in typed["events"]
    ]
    coverage = context.loki_target_coverage or {
        "validated": False, "reason": "provider_label_catalog_unavailable",
    }
    targets = typed["incident"]["affected_services"]
    original_targets = {
        value.strip() for value in (context.affected_services or [])
        if isinstance(value, str) and value.strip()
    }
    # A structured-log target matches the emitter value (`value`, e.g. the
    # container) while the incident subject is `target_value` (e.g. the
    # Traefik service). Comparing the emitter against affected_services
    # discarded every validated Traefik Loki target; prefer the subject value.
    # Only a value that was an affected service and got dropped by prompt
    # truncation is a real context-limit omission; role-validated targets
    # (`ceph_daemon=osd.1`, host `pve`) are never listed as services.
    subject_value = coverage.get("target_value") or coverage.get("value")
    if (
        coverage.get("validated")
        and subject_value in original_targets
        and subject_value not in targets
    ):
        coverage = {"validated": False, "reason": "validated_target_omitted_by_context_limits"}
    catalog, decisions = catalog_prompt(replace(context, loki_target_coverage=coverage), rendered)
    reference = context.condition_ref
    # ConditionReference already bounds its labels. Keep the full source
    # binding for admission even when the model's context omits some labels.
    reference_data = reference.to_dict() if reference else None
    document = {
        "versions": {
            "snapshot": SNAPSHOT_SCHEMA,
            "incident": CONTEXT_SCHEMA,
            "selection": SELECTION_POLICY_VERSION,
            "prompt_builder": prompt_version,
            "evidence": EVIDENCE_POLICY.version,
        },
        "evaluation_time": context.evaluated_at.isoformat(),
        "catalog_revision_id": context.telemetry_catalog_revision_id,
        "catalog_content_hash": context.telemetry_catalog_content_hash,
        "incident": json.loads(rendered),
        "catalog_candidates": json.loads(catalog) if catalog else None,
        "candidate_decisions": decisions,
        "scope_events": scope_events,
        "condition_reference": reference_data,
        "condition_evidence": condition.to_dict(),
        "loki_target_coverage": coverage,
        "prometheus_scopes": context.prometheus_scopes,
        "prometheus_related_host": context.prometheus_related_host,
        "node_correlations": typed.get("node_correlations", []),
        "recommendation_policy_versions": sorted(
            [policy.id, policy.version] for policy in context.investigation_policies
        ),
        "incident_budget_bytes": incident_budget,
        "checkpoint_budget_bytes": checkpoint_budget,
    }
    encoded = _snapshot_bytes(document)
    if len(encoded) > MAX_SNAPSHOT_BYTES:
        raise ContextBudgetError("Typed context exceeds the snapshot storage budget")
    return {"context_hash": hashlib.sha256(encoded).hexdigest(), "context": document}


def restore_context_snapshot(
    snapshot: dict[str, Any], catalog_context: IncidentContext, prompt_version: str
) -> tuple[IncidentContext, Finding]:
    """Restore the immutable context using the current builder and schema versions."""
    document = snapshot["context"]
    expected_versions = {
        "snapshot": SNAPSHOT_SCHEMA,
        "incident": CONTEXT_SCHEMA,
        "selection": SELECTION_POLICY_VERSION,
        "prompt_builder": prompt_version,
        "evidence": EVIDENCE_POLICY.version,
    }
    if document["versions"] != expected_versions:
        raise RuntimeError("Unsupported investigation context snapshot versions")
    if snapshot["context_hash"] != hashlib.sha256(_snapshot_bytes(document)).hexdigest():
        raise RuntimeError("Investigation context snapshot failed its integrity check")
    incident = document["incident"]["incident"]
    if (
        incident["id"] != catalog_context.incident_id
        or document["catalog_revision_id"] != catalog_context.telemetry_catalog_revision_id
        or document["catalog_content_hash"] != catalog_context.telemetry_catalog_content_hash
    ):
        raise RuntimeError("Investigation context does not match its incident or catalog pin")

    reference = document["condition_reference"]
    condition = document["incident"].get("authoritative_condition") or {}
    return replace(
        catalog_context,
        title=incident.get("title", ""),
        started_at=incident["started_at"],
        resolved_at=incident["resolved_at"],
        status=incident["status"],
        severity=incident["severity"],
        affected_services=list(incident["affected_services"]),
        events=[
            {**event, "timestamp": event.get("occurred_at")}
            for event in document["scope_events"]
        ],
        evaluated_at=datetime.fromisoformat(document["evaluation_time"]),
        condition_ref=ConditionReference.from_dict(reference) if reference is not None else None,
        condition_ref_error=None,
        condition_state=condition.get("state"),
        condition_state_reason=condition.get("state_reason"),
        loki_target_coverage=dict(document["loki_target_coverage"]),
        prometheus_scopes=document["prometheus_scopes"],
        prometheus_related_host=document["prometheus_related_host"],
        node_correlations=tuple(NodeCorrelation(**link) for link in document["node_correlations"]),
    ), Finding.from_dict(document["condition_evidence"])
