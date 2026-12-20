"""Deterministic, provider-neutral causal evidence policy."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from models import EvidenceSource, EvidenceType, Finding, IncidentContext
from service.prometheus_admission import prometheus_metric_names

_TERM = re.compile(r"[a-z0-9]+")
_QUERY_WINDOW = re.compile(r"\s+\[[^\[\]]+\s+to\s+[^\[\]]+\]\s*$")
_GENERIC_TERMS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "being",
        "by",
        "cause",
        "caused",
        "causing",
        "component",
        "condition",
        "could",
        "data",
        "during",
        "event",
        "events",
        "fact",
        "facts",
        "for",
        "from",
        "had",
        "has",
        "have",
        "hour",
        "hours",
        "hypothesis",
        "in",
        "incident",
        "is",
        "it",
        "its",
        "last",
        "latest",
        "likely",
        "line",
        "lines",
        "log",
        "logs",
        "may",
        "mechanism",
        "metric",
        "metrics",
        "might",
        "minute",
        "minutes",
        "observation",
        "observations",
        "of",
        "on",
        "or",
        "peaked",
        "plausible",
        "possibly",
        "query",
        "reported",
        "result",
        "results",
        "second",
        "seconds",
        "service",
        "signal",
        "signals",
        "system",
        "target",
        "than",
        "that",
        "the",
        "their",
        "this",
        "time",
        "timestamp",
        "to",
        "unit",
        "units",
        "value",
        "values",
        "was",
        "were",
        "window",
        "with",
        "without",
        "would",
    }
)
_NON_DIRECT_OBSERVATION_SOURCES = frozenset(
    {
        EvidenceSource.ALERT,
        EvidenceSource.INCIDENTS,
        EvidenceSource.LLM,
        EvidenceSource.SYSTEM,
    }
)
_REPORTING_TERMS = frozenset({
    "across", "alarm", "alert", "cluster", "firing", "measured", "node", "nodes",
    "notification", "scope", "sustained", "threshold", "triggering", "within",
    "wib", "utc", "gmt", "timezone", "fired",
})


def _term_key(term: str) -> str:
    """Collapse common inflections without a deployment vocabulary."""
    if term.endswith("ies") and len(term) > 5:
        term = f"{term[:-3]}y"
    elif term.endswith("s") and not term.endswith("ss") and len(term) > 5:
        term = term[:-1]
    # Prefix keys align forms such as saturation/saturated while retaining
    # short, meaningful terms such as cpu, oom, queue, and error unchanged.
    return term[:6] if len(term) > 7 else term


def _meaningful_terms(text: str) -> set[str]:
    return {
        _term_key(term)
        for term in _TERM.findall((text or "").lower())
        if len(term) >= 3 and not term.isdigit() and term not in _GENERIC_TERMS | _REPORTING_TERMS
    }


# Short conceptual stems that name the same mechanism across paraphrases
# ("utilization" / "usage", "exhaustion" / "exhausted", "memory pressure").
# One canonical key per group replaces the raw term key so a model saying
# "memory exhaustion due to high memory usage" matches a fact saying
# "memory usage peaked at 93.8%". Stems are kept to unambiguous roots so
# unrelated terms never collide.
_CONCEPT_GROUPS: tuple[tuple[str, ...], ...] = (
    ("utiliz", "usage", "used", "consum", "consume", "exhaus", "exhaust", "pressure", "starved"),
    ("reach", "reached", "increas", "increase", "rise", "risen", "grew"),
    ("avail", "available", "free", "headroom", "remain", "remaining"),
    ("satur", "saturation", "saturated", "contention", "pressure"),
    ("spike", "spiked", "surge", "jump", "surged"),
    ("delay", "delayed", "latency", "slow", "slowness"),
    ("fail", "failed", "failure", "error", "errors", "unavailable"),
    ("stop", "stopped", "halt", "terminated", "deactiv", "deactivated"),
    ("drop", "dropped", "decreas", "decrease", "declined", "fall", "fell"),
    ("boot", "booted", "reboot", "rebooted", "restart", "restarted"),
    ("iowait", "io_wait", "wait", "waiting", "blocked"),
)
_CONCEPT_STEM: dict[str, str] = {
    stem: group[0]
    for group in _CONCEPT_GROUPS
    for stem in group
}


def _concept_key(term_key: str) -> str:
    for length in (len(term_key), 7, 6, 5):
        if length <= 0:
            continue
        candidate = term_key[:length]
        if candidate in _CONCEPT_STEM:
            return _CONCEPT_STEM[candidate]
    return term_key


def _concept_terms(terms: set[str]) -> set[str]:
    return {_concept_key(term) for term in terms}


def _premise_terms(context: IncidentContext | None) -> set[str]:
    if context is None:
        return set()
    terms = _concept_terms(_meaningful_terms(context.title))
    terms.update(
        {
        term
        for target in context.affected_services or []
        for term in _concept_terms(_meaningful_terms(str(target)))
        }
    )
    return terms


def _observation_identity(finding: Finding) -> tuple[str, str]:
    detail = _QUERY_WINDOW.sub("", " ".join((finding.source_detail or "").split()))
    return finding.source.value, (detail or " ".join(finding.content.split())).lower()


_SUPPORT_CLAUSE = re.compile(
    r"\b(?:as evidenced by|as shown by|as indicated by|supported by|while|during)\b"
)
_CAUSE_FOLLOWS = re.compile(r"\b(?:caused by|due to|because of|resulted from|attributed to)\b")
_EFFECT_FOLLOWS = re.compile(
    r"(?<=\w)[,\s]+(?:caused|triggered|led to|resulted in|increased|reduced|prevented|"
    r"causing|triggering|leading to|resulting in)\b"
)
_ALERT_EFFECT = re.compile(r"\b(?:alert|alarm|notification)\b")
_TIME_TERMS = frozenset({"wib", "utc", "gmt", "timezone"})


def _causal_terms(content: str, premise: set[str]) -> tuple[set[str], set[str]]:
    proposition = _SUPPORT_CLAUSE.split(content.lower(), maxsplit=1)[0]
    parts = _CAUSE_FOLLOWS.split(proposition, maxsplit=1)
    if len(parts) == 2:
        effect, mechanism = parts
    else:
        parts = _EFFECT_FOLLOWS.split(proposition, maxsplit=1)
        mechanism, effect = parts if len(parts) == 2 else (proposition, "")
    effect_terms = _meaningful_terms(effect)
    effect_concepts = _concept_terms(effect_terms)
    if _ALERT_EFFECT.search(effect) and not (effect_concepts - premise):
        return set(), set()
    # "X caused the high latency alert firing at 12:00" has an alert-only
    # effect, but timezone/time tokens survive premise stripping; without
    # this the alert guard never fires and the restatement is accepted.
    if _ALERT_EFFECT.search(effect) and not (effect_concepts - premise - _TIME_TERMS):
        return set(), set()
    mechanism = _concept_terms(_meaningful_terms(mechanism)) - premise
    effect = effect_concepts - premise
    return mechanism - effect, effect


def _prometheus_operands(identity: tuple[str, str]) -> frozenset[str]:
    source, detail = identity
    if source == "prometheus" and detail.startswith(("query_prometheus: ", "query: ")):
        return prometheus_metric_names(detail.split(": ", 1)[1])
    return frozenset()


@dataclass(frozen=True)
class CausalSupport:
    """Relevant, materially distinct observations supporting one mechanism."""

    fact_indexes: tuple[int, ...]
    dimensions: frozenset[str]


@dataclass(frozen=True)
class EvidencePolicy:
    """One causal contract shared by prompt generation and final validation."""

    # v3: a likely cause needs one verified observation rather than two, and one
    # shared mechanism term rather than two. The v2 thresholds were rejecting
    # 95 of 103 stored investigations; replaying the corpus at v3 confirms the
    # deduplication rules, not the fact count, were doing the real work. Bumped
    # because the enforced contract changed: stored snapshots labeled v2 were
    # judged by different numbers.
    version: str = "causal-evidence-v3"
    likely_cause_min_facts: int = 1
    likely_cause_min_dimensions: int = 1
    hypothesis_min_facts: int = 1
    likely_cause_min_confidence: float = 0.7
    likely_cause_confidence_cap: float = 0.75
    hypothesis_confidence_cap: float = 0.6
    downgraded_confidence_cap: float = 0.55

    def prompt_contract(self) -> str:
        """Render the exact causal rules enforced by :meth:`validate`."""
        facts_rule = (
            f"at least {self.likely_cause_min_facts} materially distinct relevant fact"
            if self.likely_cause_min_facts == 1
            else f"at least {self.likely_cause_min_facts} materially distinct relevant facts"
        )
        dimensions_rule = (
            "evidence for the named mechanism"
            if self.likely_cause_min_dimensions <= 1
            else "evidence for multiple parts of the named mechanism"
        )
        return (
            f"- CAUSAL POLICY {self.version}: the deterministic validator is authoritative.\n"
            f"- LIKELY_CAUSE requires {facts_rule}, {dimensions_rule}, "
            f"and confidence of at least {self.likely_cause_min_confidence:.1f}. The facts "
            "may come from the same provider or different providers; provider count is not "
            "evidence independence.\n"
            f"- HYPOTHESIS requires at least {self.hypothesis_min_facts} relevant fact that "
            "supports a named plausible mechanism but lacks confirmation for LIKELY_CAUSE.\n"
            "- UNKNOWN is required when no collected fact supports a named mechanism. "
            "Recovery, temporal overlap, an empty query, or provider availability alone is "
            "not a mechanism.\n"
            "- A cause can be supported by one provider. Cite the observed signal terms that "
            "connect each supporting fact to the mechanism; the incident title and target "
            "identity are premise/scope, not causal support. Explain the underlying change. "
            "An alert firing or another calculation of the same metric adds no support.\n"
        )

    def support(
        self,
        candidate: Finding,
        facts: list[Finding],
        context: IncidentContext | None = None,
    ) -> CausalSupport:
        """Return distinct facts semantically connected to the candidate mechanism."""
        ignored = _premise_terms(context)
        mechanism_terms, effect_terms = _causal_terms(candidate.content, ignored)
        if not mechanism_terms:
            return CausalSupport((), frozenset())

        indexes: list[int] = []
        dimensions: set[str] = set()
        identities: set[tuple[str, str]] = set()
        metrics: set[str] = set()
        claim_terms = mechanism_terms | effect_terms
        mechanism_concepts = mechanism_terms
        effect_concepts = effect_terms
        observed_mechanism = False
        observed_effect = not effect_terms
        for index, fact in enumerate(facts):
            if (
                fact.type is not EvidenceType.FACT
                or fact.source in _NON_DIRECT_OBSERVATION_SOURCES
            ):
                continue
            identity = _observation_identity(fact)
            if identity in identities:
                continue
            observation = fact.content.partition(" This was measured ")[0]
            observed = _concept_terms(_meaningful_terms(observation))
            shared = claim_terms.intersection(observed)
            operands = _prometheus_operands(identity)
            if not shared or metrics.intersection(operands):
                continue
            identities.add(identity)
            metrics.update(operands)
            indexes.append(index)
            dimensions.update(shared)
            observed_mechanism |= bool(mechanism_concepts.intersection(observed))
            observed_effect |= bool(effect_concepts.intersection(observed))
        if not observed_mechanism or not observed_effect:
            return CausalSupport((), frozenset())
        return CausalSupport(tuple(indexes), frozenset(dimensions))

    def validate(
        self,
        candidate: Finding,
        facts: list[Finding],
        context: IncidentContext | None = None,
    ) -> Finding | None:
        """Classify one model mechanism using the same rules shown in the prompt."""
        support = self.support(candidate, facts, context)
        supported = len(support.fact_indexes)
        links = list(support.fact_indexes)
        candidate = _with_support_provenance(candidate, facts, links)

        if candidate.type is EvidenceType.LIKELY_CAUSE:
            confirmed = (
                supported >= self.likely_cause_min_facts
                and len(support.dimensions) >= self.likely_cause_min_dimensions
                and float(candidate.confidence) >= self.likely_cause_min_confidence
            )
            if confirmed:
                return replace(
                    candidate,
                    confidence=min(
                        float(candidate.confidence), self.likely_cause_confidence_cap
                    ),
                    supports_evidence=links,
                )
            if supported >= self.hypothesis_min_facts:
                return replace(
                    candidate,
                    type=EvidenceType.HYPOTHESIS,
                    confidence=min(
                        float(candidate.confidence), self.downgraded_confidence_cap
                    ),
                    supports_evidence=links,
                )
            return None

        if candidate.type is EvidenceType.HYPOTHESIS:
            if supported < self.hypothesis_min_facts:
                return None
            return replace(
                candidate,
                confidence=min(float(candidate.confidence), self.hypothesis_confidence_cap),
                supports_evidence=links,
            )
        return None


def _with_support_provenance(candidate: Finding, facts: list[Finding], links: list[int]) -> Finding:
    if not candidate.source_detail.startswith("synthesis from "):
        return candidate
    details = [facts[index].source_detail for index in links if facts[index].source_detail]
    return replace(candidate, source_detail="synthesis from " + "; ".join(details))


EVIDENCE_POLICY = EvidencePolicy()
