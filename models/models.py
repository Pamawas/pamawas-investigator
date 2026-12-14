"""Data models for the Pamawas Investigator."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any


class EvidenceType(StrEnum):
    """Evidence classification types.

    FACT/LIKELY_CAUSE/HYPOTHESIS/UNKNOWN describe what the investigation found.
    RECOMMENDATION is a different kind of output: the concrete action an
    operator should take, derived from the finding. It is kept separate so the
    report can present actions as actions rather than mixing them into the
    evidence list, where they read as more claims about the incident.
    """

    FACT = "fact"
    LIKELY_CAUSE = "likely_cause"
    HYPOTHESIS = "hypothesis"
    UNKNOWN = "unknown"
    RECOMMENDATION = "recommendation"


class EvidenceSource(StrEnum):
    """Which system a finding's evidence came from.

    This is a closed set so the report can say, per finding, whether it rests on
    metrics, logs, history, or the model's own reasoning — and so the sources
    can be counted. It used to be free text, which produced dozens of one-off
    strings ('Prometheus up metric', 'Loki logs query', ...) that answered
    nothing and could not be aggregated.
    """

    PROMETHEUS = "prometheus"
    LOKI = "loki"
    ALERT = "alert"
    INCIDENTS = "incidents"
    # The model's own synthesis across the above (correlations, inferences).
    LLM = "llm"
    # The investigator harness itself (timeout, internal error).
    SYSTEM = "system"


def _bounded_condition_string(
    data: dict[str, Any], name: str, maximum: int, *, required: bool = True
) -> str | None:
    value = data.get(name)
    if value is None and not required:
        return None
    if not isinstance(value, str):
        raise ValueError(f"condition_ref.{name} must be a string")
    rendered = value.strip()
    if (required and not rendered) or len(rendered) > maximum:
        raise ValueError(f"condition_ref.{name} must be a bounded string")
    if any(ord(char) < 32 or ord(char) == 127 for char in rendered):
        raise ValueError(f"condition_ref.{name} contains control characters")
    return rendered or None


def _condition_labels(data: dict[str, Any]) -> dict[str, str]:
    raw_labels = data.get("labels")
    if not isinstance(raw_labels, dict) or len(raw_labels) > 64:
        raise ValueError("condition_ref.labels must be an object with at most 64 entries")
    labels: dict[str, str] = {}
    for key, value in raw_labels.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValueError("condition_ref.labels must contain string keys and values")
        clean_key = key.strip()
        if not clean_key or len(clean_key) > 128 or len(value) > 512:
            raise ValueError("condition_ref.labels contains an invalid bounded label")
        if any(ord(char) < 32 or ord(char) == 127 for char in clean_key + value):
            raise ValueError("condition_ref.labels contains control characters")
        labels[clean_key] = value
    return labels


@dataclass(frozen=True)
class ConditionReference:
    """Bounded identity for one condition owned by an external evaluator."""

    version: int
    source: str
    evaluator: str
    resource_type: str
    resource_id: str
    instance_id: str
    tenant_id: str | None = None
    labels: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Any) -> ConditionReference:
        if not isinstance(data, dict):
            raise ValueError("condition_ref must be an object")
        unknown = set(data) - {
            "version",
            "source",
            "evaluator",
            "resource_type",
            "resource_id",
            "instance_id",
            "tenant_id",
            "labels",
        }
        if unknown:
            raise ValueError("condition_ref contains unsupported fields")
        version = data.get("version")
        if isinstance(version, bool) or version != 1:
            raise ValueError("condition_ref.version must equal 1")

        return cls(
            version=version,
            source=_bounded_condition_string(data, "source", 128) or "",
            evaluator=_bounded_condition_string(data, "evaluator", 128) or "",
            resource_type=_bounded_condition_string(data, "resource_type", 128) or "",
            resource_id=_bounded_condition_string(data, "resource_id", 256) or "",
            instance_id=_bounded_condition_string(data, "instance_id", 256) or "",
            tenant_id=_bounded_condition_string(data, "tenant_id", 128, required=False),
            labels=_condition_labels(data),
        )

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "version": self.version,
            "source": self.source,
            "evaluator": self.evaluator,
            "resource_type": self.resource_type,
            "resource_id": self.resource_id,
            "instance_id": self.instance_id,
            "labels": dict(self.labels),
        }
        if self.tenant_id is not None:
            result["tenant_id"] = self.tenant_id
        return result


@dataclass
class Finding:
    """Represents a piece of evidence or finding from the investigation."""

    type: EvidenceType
    content: str
    source: EvidenceSource
    confidence: float  # 0.0 to 1.0
    # Exact query, stream selector, or incident identifier the finding rests on.
    # The source alone says which system answered; this says what was asked.
    source_detail: str = ""
    # Zero-based indexes into the final validated finding list. Persistence
    # resolves these indexes to durable evidence IDs after IDs are allocated.
    supports_evidence: list[int] = field(default_factory=list)
    contradicts_evidence: list[int] = field(default_factory=list)
    recommendation_policy: tuple[str, int] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "type": self.type.value,
            "content": self.content,
            "source": self.source.value,
            "source_detail": self.source_detail,
            "confidence": self.confidence,
            "supports_evidence": self.supports_evidence,
            "contradicts_evidence": self.contradicts_evidence,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Finding:
        """Create Finding from dictionary."""
        return cls(
            type=EvidenceType(data["type"]),
            content=data["content"],
            source=EvidenceSource(data["source"]),
            confidence=data["confidence"],
            source_detail=data.get("source_detail", ""),
            supports_evidence=list(data.get("supports_evidence") or []),
            contradicts_evidence=list(data.get("contradicts_evidence") or []),
        )


@dataclass(frozen=True)
class InvestigationPolicy:
    """One reviewed version of a deterministic recommendation policy."""

    id: str
    version: int
    priority: int
    labels: dict[str, str]
    provider: str
    metric_type: str | None
    metric_unit: str | None
    minimum_observations: int
    recommendation: str
    runbook_reference: str | None


@dataclass(frozen=True)
class NodeCorrelation:
    """An observed overlap between distinct incidents on a shared node."""

    incident_id: str
    title: str
    cluster: str
    node: str
    overlap_started_at: str
    overlap_ended_at: str | None


@dataclass
class IncidentContext:
    """Incident context loaded from database."""

    incident_id: str
    title: str
    status: str = ""
    started_at: str = ""
    resolved_at: str | None = None
    severity: str = ""
    affected_services: list[str] | None = None
    events: list[dict[str, Any]] | None = None
    # One immutable snapshot of the provider schemas discovered from the live
    # Prometheus/Loki instances and persisted by the investigator.
    telemetry_catalog: dict[str, dict[str, Any]] | None = None
    telemetry_catalog_revision_id: str | None = None
    telemetry_catalog_content_hash: str | None = None
    loki_target_coverage: dict[str, Any] | None = None
    # Alternatives within a scope name identify the same incident resource.
    prometheus_scopes: dict[str, list[dict[str, str]]] | None = None
    prometheus_related_host: str | None = None
    node_correlations: tuple[NodeCorrelation, ...] = ()
    investigation_policies: tuple[InvestigationPolicy, ...] = ()
    # Stable source identity used by an adapter to query exact current state.
    condition_ref: ConditionReference | None = None
    condition_ref_error: str | None = None
    condition_state: str | None = None
    condition_state_reason: str | None = None
    error: str | None = None
    evaluated_at: datetime | None = None

    def __post_init__(self):
        if self.affected_services is None:
            self.affected_services = []
        if self.events is None:
            self.events = []
        if self.telemetry_catalog is None:
            self.telemetry_catalog = {}


@dataclass
class ToolResult:
    """Result of a tool call."""

    tool_name: str
    arguments: dict[str, Any]
    result: dict[str, Any]
    duration_ms: float
    timestamp: datetime = None

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now(tz=UTC)


@dataclass
class InvestigationState:
    """State of an ongoing investigation."""

    incident_id: str
    findings: list[Finding]
    tool_calls: list[ToolResult]
    tool_call_count: int = 0
    # LLM turns consumed. Bounded by max_tool_calls: a turn is one LLM call,
    # which may issue zero or many tool calls. The loop is bounded on turns so
    # a model that replies with prose (no tool calls) cannot spin forever —
    # previously only tool calls advanced the counter, so text-only turns
    # looped until the wall-clock deadline and the run ended with a
    # synthesized UNKNOWN.
    turn_count: int = 0
    max_tool_calls: int = 100
    # Consecutive turns that produced no tool call. A model that stops calling
    # tools is done investigating but forgets to submit; without this the loop
    # burns its whole turn budget (up to 100 LLM calls) and then the wall-clock
    # deadline, ending with a null result a human could have had in one turn.
    consecutive_text_turns: int = 0
    # Consecutive turns where all tool calls were repeats served from cache.
    # A model that repeats the same query over and over is stuck in a loop.
    consecutive_repeated_turns: int = 0
    # Set when the harness must force real data queries instead of allowing
    # more discovery, prose, or submission attempts. Discovery calls never
    # satisfy this gate.
    required_query_enforcement: bool = False
    # Consecutive forced-query turns that failed to produce a successful data
    # query. This bounds endpoints that ignore tool_choice or keep emitting
    # invalid calls.
    required_query_failures: int = 0
    # Provider attempts are bounded per run; an exhausted provider must not
    # prevent a write-up of evidence returned by the other provider.
    exhausted_data_tools: set[str] = field(default_factory=set)
    recovered_data_tools: set[str] = field(default_factory=set)
    context: IncidentContext | None = None
    context_snapshot: dict[str, Any] | None = None
    prompt_context_audit: dict[str, Any] = field(default_factory=dict)
    prompt_prefix_messages: int = 0
    prompt_messages_omitted: int = 0
    completed: bool = False
    # Results already produced in this run, keyed by (tool, arguments). A model
    # that asks the same question again is answered from here instead of paying
    # for it twice.
    #
    # Production runs showed why this matters: one investigation issued eleven
    # identical `get_loki_labels {}` calls, got the same fifteen label names
    # every time, and hit the tool limit having learned nothing after the second
    # call. Every run that exhausted its budget had this shape. The prompt asks
    # the model not to repeat itself, but a prompt is a preference and this is
    # a guarantee.
    seen_calls: dict[str, str] = field(default_factory=dict)
    seen_call_counts: dict[str, int] = field(default_factory=dict)
    error: str | None = None
    request_key_hash: str | None = None
    run_id: str | None = None
    run_kind: str = "investigation"
    catalog_revision_id: str | None = None
    resumed_from_checkpoint: bool = False
    submit_attempts: int = 0
    repeated_calls: int = 0
    repeated_queries: int = 0
    # Discovery calls (metric/label search). The model spent a quarter of one
    # run re-searching the same metric family; once the budget is spent it must
    # query data, not search again.
    discovery_calls: int = 0
    # One corrective turn is allowed when the model submitted a causal finding
    # that the evidence policy rejected, so the rejection can be explained back
    # to it instead of silently becoming UNKNOWN.
    corrective_turns: int = 0
    # Distilled observations worth putting in front of the model on the next
    # turn (the decisive log line, a status-code transition). Raw tool results
    # already carry them, but a model that has made 20 calls does not re-read.
    salient_notes: list[str] = field(default_factory=list)
    salient_seen: set[str] = field(default_factory=set)
    # Legacy affected-target hint retained for request compatibility. It is not
    # mapped onto any Prometheus or Loki label without schema validation.
    service: str | None = None


@dataclass
class Metric:
    """Represents a single Prometheus metric sample."""

    name: str
    value: float
    labels: dict[str, str]
    at: datetime

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "name": self.name,
            "value": self.value,
            "labels": self.labels,
            "at": self.at.isoformat() if isinstance(self.at, datetime) else self.at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Metric:
        """Create Metric from dictionary."""
        at = data.get("at")
        if isinstance(at, str):
            try:
                at = datetime.fromisoformat(at.replace("Z", "+00:00"))
            except ValueError:
                at = datetime.now(tz=UTC)
        elif at is None:
            at = datetime.now(tz=UTC)
        return cls(
            name=data["name"],
            value=data["value"],
            labels=data.get("labels", {}),
            at=at,
        )


@dataclass
class LogEntry:
    """Represents a single Loki log line."""

    timestamp: datetime
    stream: str
    line: str

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        ts = self.timestamp
        return {
            "timestamp": ts.isoformat() if isinstance(ts, datetime) else ts,
            "stream": self.stream,
            "line": self.line,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LogEntry:
        """Create LogEntry from dictionary."""
        ts = data.get("timestamp")
        if isinstance(ts, str):
            try:
                ts = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            except ValueError:
                ts = datetime.now(tz=UTC)
        elif ts is None:
            ts = datetime.now(tz=UTC)
        return cls(
            timestamp=ts,
            stream=data.get("stream", ""),
            line=data.get("line", ""),
        )


@dataclass
class Evidence:
    """Evidence created during investigation."""

    id: str
    incident_id: str
    run_id: str
    type: str
    content: str
    source: str
    confidence: float
    supports_evidence: list[str] = None
    contradicts_evidence: list[str] = None
    ordinal: int = 0
    created_at: datetime = None
    version: int = 1
    updated_at: datetime = None
    metrics: list[Metric] = None
    logs: list[LogEntry] = None

    def __post_init__(self):
        if self.supports_evidence is None:
            self.supports_evidence = []
        if self.contradicts_evidence is None:
            self.contradicts_evidence = []
        if self.metrics is None:
            self.metrics = []
        if self.logs is None:
            self.logs = []
        if self.created_at is None:
            self.created_at = datetime.now(tz=UTC)
        if self.updated_at is None:
            self.updated_at = datetime.now(tz=UTC)
