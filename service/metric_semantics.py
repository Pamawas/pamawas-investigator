"""Provider-neutral signal vocabulary used during discovery and admission."""

import re
from typing import Any

_TOKEN = re.compile(r"[a-z0-9]+")

# Provider-neutral words that describe alert severity, metric encoding, or
# measurement units rather than an incident domain. They must not be enough to
# make two otherwise unrelated metrics "relevant" to each other.
_SEMANTIC_STOP_TERMS = frozenset(
    {
        "alert",
        "absent",
        "after",
        "age",
        "average",
        "avg",
        "before",
        "bucket",
        "byte",
        "bytes",
        "count",
        "counter",
        "critical",
        "cluster",
        "current",
        "duration",
        "error",
        "errors",
        "failed",
        "failure",
        "failures",
        "gauge",
        "health",
        "healthy",
        "high",
        "histogram",
        "incident",
        "info",
        "instance",
        "job",
        "last",
        "latency",
        "low",
        "maximum",
        "max",
        "minimum",
        "min",
        "missing",
        "namespace",
        "normal",
        "not",
        "percent",
        "percentage",
        "production",
        "quantile",
        "ratio",
        "rate",
        "request",
        "requests",
        "response",
        "responses",
        "second",
        "seconds",
        "service",
        "slow",
        "status",
        "success",
        "successful",
        "sum",
        "saturation",
        "target",
        "threshold",
        "timeout",
        "timeouts",
        "total",
        "unit",
        "unhealthy",
        "usage",
        "utilization",
        "value",
        "values",
        "warning",
    }
)

def metric_semantic_terms(value: Any) -> list[str]:
    """Return ordered domain terms without metric-format or severity noise."""
    terms = []
    for token in _TOKEN.findall(str(value or "").lower().replace("_", " ")):
        normalized = token[:-1] if len(token) > 3 and token.endswith("s") else token
        if (
            len(normalized) < 2
            or normalized.isdigit()
            or re.fullmatch(r"[pq]\d{1,3}", normalized)
            or normalized in _SEMANTIC_STOP_TERMS
        ):
            continue
        terms.append(normalized)
    return terms

