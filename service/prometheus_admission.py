"""Admit only PromQL selectors with positive domain and exact incident scope."""

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import pairwise

from models import IncidentContext
from service.metric_semantics import metric_semantic_terms
from service.provider_schema import alert_labels_from_context, exact_selector

_NAME_PATTERN = r"[A-Za-z_:][A-Za-z0-9_:]*"
_NAME = re.compile(_NAME_PATTERN)
_LABEL = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_DURATION = r"(?:\d+(?:ms|s|m|h|d|w|y))+"
_RANGE = rf"\[\s*{_DURATION}(?:\s*:\s*(?:{_DURATION})?)?\s*\]"
_NUMBER = re.compile(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
_TOKEN = re.compile(
    rf'[ \t\r\n]+|\#[^\n]*|"(?:[^"\\\r\n]|\\.)*"|\'(?:[^\'\\\r\n]|\\.)*\'|`[^`]*`'
    rf"|{_RANGE}|{_NUMBER.pattern}|{_NAME_PATTERN}|=~|!~|!=|==|>=|<=|[{{}}(),+*/%^=<>-]"
)
_GROUPING = frozenset({"by", "without", "on", "ignoring", "group_left", "group_right"})
_BINARY_WORDS = frozenset({"and", "or", "unless", "atan2"})
_COMPARISONS = frozenset({"<", ">", "<=", ">=", "==", "!="})
_FORBIDDEN_FUNCTIONS = frozenset({
    "info", "label_join", "label_replace", "label_values", "scalar", "time", "vector",
})
_COUNTER_FUNCTIONS = frozenset({"increase", "irate", "rate", "resets"})
COUNTER_FUNCTION_ON_GAUGE = "prometheus_counter_function_on_gauge"
_AGGREGATIONS = frozenset({
    "sum", "count", "min", "max", "avg", "group", "quantile", "stddev", "stdvar",
    "count_values", "topk", "bottomk", "limitk", "limit_ratio",
})

# Alert routing/ownership metadata describes the alert itself. These labels do
# not bind a telemetry source to an alert instance.
_ALERT_METADATA = frozenset({
    "actionable", "alert", "alertname", "component", "domain", "grafana_folder", "owner",
    "datasource_uid", "grafana_fingerprint", "ref_id", "receiver", "rule", "rulename", "rule_uid",
    "severity", "team",
})
_QUALIFIERS = frozenset({
    "cluster", "environment", "env", "job", "namespace", "node", "platform",
    "prometheus", "reason", "region", "zone",
})
_PARTITIONS = frozenset({"cluster", "namespace", "prometheus"})
_GENERIC_DOMAIN = frozenset({
    "database", "db", "down", "exporter", "failed", "metric", "operation", "query", "unavailable",
})


class PrometheusAdmissionError(ValueError):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class _Selector:
    metric: str
    exact: dict[str, str]
    discovered: bool = False


def _tokens(expression: str) -> list[str]:
    if not isinstance(expression, str) or not expression or len(expression) > 10_000:
        raise PrometheusAdmissionError("invalid_promql")
    result = []
    offset = 0
    for match in _TOKEN.finditer(expression):
        if match.start() != offset:
            raise PrometheusAdmissionError("unsupported_promql_syntax")
        token = match.group()
        if not token.isspace() and not token.startswith("#"):
            result.append(token)
        offset = match.end()
    if offset != len(expression):
        raise PrometheusAdmissionError("unsupported_promql_syntax")
    return result


def normalized_promql(expression: str) -> str:
    """Reuse calls that differ only in formatting outside string literals."""
    try:
        return " ".join(_tokens(expression))
    except PrometheusAdmissionError:
        return expression


def _matcher_value(token: str) -> str:
    if token.startswith("`"):
        if "\r" in token:
            raise PrometheusAdmissionError("unsupported_promql_label_literal")
        value = token[1:-1]
    else:
        value = _quoted_matcher_value(token)
    if not isinstance(value, str) or "\x00" in value:
        raise PrometheusAdmissionError("invalid_promql_selector")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise PrometheusAdmissionError("unsupported_promql_label_literal") from exc
    return value


def _quoted_matcher_value(token: str) -> str:
    if token.startswith("'"):
        # Transform each escape once, including backslashes before a quote.
        contents = re.sub(r'\\.|"', lambda match: {
            r"\'": "'", '"': r'\"',
        }.get(match.group(), match.group()), token[1:-1])
        token = f'"{contents}"'
    try:
        return json.loads(token)
    except (ValueError, TypeError) as exc:
        raise PrometheusAdmissionError("unsupported_promql_label_literal") from exc


def _selector(name: str, tokens: list[str]) -> _Selector:
    exact = {}
    for offset in range(0, len(tokens), 4):
        part = tokens[offset:offset + 4]
        if len(part) < 3 or (len(part) > 3 and part[3] != ","):
            raise PrometheusAdmissionError("invalid_promql_selector")
        key, operator, literal = part[:3]
        if not _LABEL.fullmatch(key) or operator not in ("=", "!=", "=~", "!~"):
            raise PrometheusAdmissionError("invalid_promql_selector")
        value = _matcher_value(literal)
        if operator == "=":
            if exact.setdefault(key, value) != value:
                raise PrometheusAdmissionError("conflicting_promql_matchers")
    metric = name or exact.get("__name__", "")
    if not metric or exact.get("__name__", metric) != metric:
        raise PrometheusAdmissionError("prometheus_metric_name_required")
    return _Selector(metric, exact)


def _group_end(tokens: list[str], opening: int) -> int:
    end = tokens.index(")", opening + 1)
    labels = tokens[opening + 1:end]
    if any((token != "," if i % 2 else not _LABEL.fullmatch(token))
           for i, token in enumerate(labels)):
        raise PrometheusAdmissionError("invalid_promql_grouping")
    return end + 1


def _syntax_word(token: str, previous: str, following: str) -> bool:
    if following == "(" and token not in _FORBIDDEN_FUNCTIONS:
        return True
    if token in _BINARY_WORDS:
        return previous in ("}", ")") or previous.startswith("[")
    return token == "bool" and previous in _COMPARISONS


def _selectors(tokens: list[str], *, allow_bare: bool = False) -> list[_Selector]:
    selectors = []
    pos = 0
    while pos < len(tokens):
        token = tokens[pos]
        next_token = tokens[pos + 1] if pos + 1 < len(tokens) else ""
        previous = tokens[pos - 1] if pos else ""
        if token == "{" or (_NAME.fullmatch(token) and next_token == "{"):
            opening = pos if token == "{" else pos + 1
            end = tokens.index("}", opening + 1)
            selectors.append(_selector("" if token == "{" else token, tokens[opening + 1:end]))
            pos = end + 1
            continue
        if token in _GROUPING and next_token == "(":
            pos = _group_end(tokens, pos + 1)
            continue
        if _NAME.fullmatch(token) and not _syntax_word(token, previous, next_token):
            if not allow_bare or next_token == "(" or token == "offset":
                raise PrometheusAdmissionError("prometheus_exact_selector_required")
            selectors.append(_Selector(token, {}))
        if token == "}":
            raise PrometheusAdmissionError("invalid_promql_selector")
        pos += 1
    return selectors


def prometheus_metric_names(expression: str) -> frozenset[str]:
    """Identify the source metrics used by a recorded query."""
    try:
        return frozenset(
            selector.metric for selector in _selectors(_tokens(expression), allow_bare=True)
        )
    except ValueError:
        return frozenset()


def _counter_function_metrics(tokens: list[str]) -> Iterator[str]:
    """Find selectors inside counter function calls, including nested expressions."""
    depth = start = 0
    for pos, token in enumerate(tokens):
        if token == "(":
            if depth == 0:
                if pos == 0 or tokens[pos - 1] not in _COUNTER_FUNCTIONS:
                    continue
                start = pos + 1
            depth += 1
        elif token == ")" and depth:
            depth -= 1
            if depth == 0:
                yield from (selector.metric for selector in _selectors(
                    tokens[start:pos], allow_bare=True,
                ))


def _is_gauge(metadata: dict | None) -> bool:
    return isinstance(metadata, dict) and str(metadata.get("type") or "").lower() in {
        "gauge", "gaugehistogram", "gauge_histogram",
    }


def counter_function_uses_gauge(expression: str, metadata: dict | None) -> bool:
    """Check a query against the metadata carried with a single-metric result."""
    if not _is_gauge(metadata):
        return False
    try:
        tokens = _tokens(expression)
        operands = set(_counter_function_metrics(tokens))
        if name := (metadata or {}).get("name"):
            return name in operands
        metrics = {selector.metric for selector in _selectors(tokens, allow_bare=True)}
        return len(metrics) == 1 and metrics == operands
    except ValueError:
        return False


def _alert_reference_metrics(context: IncidentContext) -> set[str]:
    metrics = set()
    scope = source_prometheus_scope(context)
    for event in context.events or []:
        expression = event.get("expression")
        if not isinstance(expression, str):
            continue
        labels = event.get("labels") or {}
        if scope and not all(labels.get(key) == value for key, value in scope.items()):
            continue
        try:
            metrics.update(selector.metric for selector in _selectors(
                _tokens(expression), allow_bare=True
            ))
        except ValueError:
            continue
    return metrics


def scoped_alert_expression(context: IncidentContext) -> str | None:
    """Return a source expression that can be replayed with exact instance scope."""
    scope = source_prometheus_scope(context)
    for event in reversed(context.events or []):
        expression = event.get("expression")
        labels = event.get("labels") or {}
        if not isinstance(expression, str) or any(
            labels.get(key) != value for key, value in scope.items()
        ):
            continue
        try:
            admit_prometheus_query(expression, context)
            return expression
        except PrometheusAdmissionError:
            if not scope or not _NAME.fullmatch(expression):
                continue
        matchers = ",".join(f"{key}={json.dumps(value)}" for key, value in sorted(scope.items()))
        candidate = f"{expression}{{{matchers}}}"
        try:
            admit_prometheus_query(candidate, context)
            return candidate
        except PrometheusAdmissionError:
            continue
    return None


def source_prometheus_scope(context: IncidentContext) -> dict[str, str]:
    """Select the source's narrow labels, using its exporter identity when present."""
    source = (
        context.condition_ref.labels if context.condition_ref else alert_labels_from_context(
            None,
            (event["labels"] for event in context.events if isinstance(event.get("labels"), dict)),
        )
    )
    bindings = {
        key: value for key, value in source.items()
        if value and _LABEL.fullmatch(key) and key not in _ALERT_METADATA | _QUALIFIERS
        and not key.startswith(("__", "app_kubernetes_io_"))
    }
    if bindings:
        bindings.update({key: value for key, value in source.items()
                         if value and key in _PARTITIONS | {"job"}})
    return bindings


def prometheus_metric_descriptor(context: IncidentContext, metric: str) -> dict:
    return context.telemetry_catalog.get("prometheus", {}).get(metric, {})


def scoped_metric_expression(
    name: str, descriptor: dict, context: IncidentContext, selector: str | None = None,
) -> str | None:
    """Bind a catalog metric to an admitted instance before suggesting it."""
    if not _NAME.fullmatch(name):
        return None
    if selector is None:
        scope = source_prometheus_scope(context)
        if not scope:
            return None
        selector = exact_selector(scope)
    expression = name + selector
    if str(descriptor.get("type") or "").lower() == "counter":
        expression = f"rate({expression}[5m])"
    if context.telemetry_catalog_revision_id:
        try:
            admit_prometheus_query(expression, context)
        except PrometheusAdmissionError:
            return None
    return expression


def _require_selector_scope(selector: _Selector, context: IncidentContext) -> None:
    exact = selector.exact
    source = source_prometheus_scope(context)
    if source:
        if any(exact.get(key) != value for key, value in source.items()):
            raise PrometheusAdmissionError("prometheus_selector_outside_source_instance")
        return
    targets = {str(value).strip() for value in context.affected_services or []}
    selected = {key: value for key, value in exact.items() if value in targets and value
                and key not in _ALERT_METADATA | _QUALIFIERS and not key.startswith("__")}
    if not selected:
        raise PrometheusAdmissionError("prometheus_selector_missing_incident_target")


def _domain_matches(metric: str, descriptor: dict, context: IncidentContext) -> bool:
    ref = context.condition_ref
    source = (ref.labels if ref else {})
    domain = f"{context.title} {ref.resource_id if ref else ''} {source.get('component', '')}"
    if metric == "up":
        return bool(re.search(
            r"\b(down|unavailable|unreachable|scrape)\b", domain.replace("_", " "), re.IGNORECASE
        ))
    terms = set(metric_semantic_terms(domain + f" {source.get('job', '')}")) - _GENERIC_DOMAIN
    signal = set(metric_semantic_terms(f"{metric} {descriptor.get('help', '')}")) - _GENERIC_DOMAIN
    return bool(terms.intersection(signal))


@dataclass(frozen=True)
class PrometheusAdmission:
    selectors: tuple[_Selector, ...]
    qualifiers: dict[str, str]
    allow_aggregate: bool
    scope: str | None = None
    unregistered: tuple[_Selector, ...] = ()

    @property
    def metrics(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(selector.metric for selector in self.selectors))

    def matches_series(self, labels: dict) -> bool:
        matches_source = all(
            labels.get(key, value) == value for key, value in self.qualifiers.items()
        )
        return any(
            (selector.discovered or matches_source)
            and labels.get("__name__", selector.metric) == selector.metric
            and all(labels.get(key, "") == value or (self.allow_aggregate and key not in labels)
                    for key, value in selector.exact.items() if key != "__name__")
            for selector in self.selectors
        )

    def coverage(self) -> dict:
        coverage = {
            "validated": True, "method": "admitted_promql",
            "selectors": [
                {"metric": item.metric, "matchers": item.exact, "discovered": item.discovered}
                for item in self.selectors
            ],
        }
        if self.scope is not None:
            coverage["scope"] = self.scope
        return coverage


def _admit_selector(
    selector: _Selector,
    context: IncidentContext,
    catalog: dict,
    references: set[str],
    qualifiers: dict[str, str],
) -> _Selector:
    """Validate one selector's metric, qualifiers and subject scope."""
    metric = selector.metric
    # Prometheus generates up itself, so exporter metadata may omit it.
    if metric not in references and metric not in catalog and metric != "up":
        raise PrometheusAdmissionError("prometheus_metric_outside_pinned_catalog")
    if metric not in references and not _domain_matches(
        metric, catalog.get(metric, {}), context
    ):
        raise PrometheusAdmissionError("prometheus_metric_outside_incident_domain")
    _require_selector_scope(selector, context)
    if any(key in qualifiers and value != qualifiers[key] for key, value in selector.exact.items()):
        raise PrometheusAdmissionError("prometheus_selector_conflicts_with_source_labels")
    return selector


def _matches_scope(selectors: list[_Selector], alternatives: list[dict[str, str]]) -> bool:
    return all(
        any(all(selector.exact.get(key) == value for key, value in matchers.items())
            for matchers in alternatives)
        for selector in selectors
    )


def _infer_scope(selectors: list[_Selector], scopes: dict[str, list[dict[str, str]]]) -> str:
    for name in ("subject", "node"):
        if _matches_scope(selectors, scopes.get(name, [])):
            return name
    cluster = scopes.get("cluster", [])
    if _matches_scope(selectors, cluster) and (
        not (scopes.get("subject") or scopes.get("node"))
        or all(selector.exact.keys() - {"__name__"} == matchers.keys()
               for selector in selectors for matchers in cluster)
    ):
        return "cluster"
    raise PrometheusAdmissionError("prometheus_selector_outside_incident_scope")


def _admit_scoped_selectors(
    selectors: list[_Selector], context: IncidentContext, scope: str | None,
) -> tuple[tuple[_Selector, ...], str]:
    scopes = context.prometheus_scopes or {}
    if not scopes or (scope is not None and (not isinstance(scope, str) or scope not in scopes)):
        raise PrometheusAdmissionError("prometheus_scope_unavailable")
    resolved = _infer_scope(selectors, scopes) if scope is None else scope
    if not _matches_scope(selectors, scopes[resolved]):
        raise PrometheusAdmissionError("prometheus_selector_outside_incident_scope")
    return tuple(replace(selector, discovered=True) for selector in selectors), resolved


def admit_prometheus_query(
    expression: str, context: IncidentContext, scope: str | None = None,
) -> PrometheusAdmission:
    tokens = _tokens(expression)
    try:
        selectors = _selectors(tokens)
    except PrometheusAdmissionError:
        raise
    except ValueError as exc:
        raise PrometheusAdmissionError("invalid_promql_selector") from exc
    if not selectors:
        raise PrometheusAdmissionError("prometheus_metric_selector_required")
    catalog = (context.telemetry_catalog or {}).get("prometheus", {})
    references = _alert_reference_metrics(context)
    ref = context.condition_ref
    qualifiers = {
        key: value for key, value in (ref.labels.items() if ref else ())
        if key not in _ALERT_METADATA and not key.startswith("__")
    }
    if context.prometheus_scopes is not None:
        admitted, scope = _admit_scoped_selectors(selectors, context, scope)
    else:
        admitted = tuple(_admit_selector(selector, context, catalog, references, qualifiers)
                         for selector in selectors)
        scope = None
    if any(
        _is_gauge(prometheus_metric_descriptor(context, metric))
        for metric in _counter_function_metrics(tokens)
    ):
        raise PrometheusAdmissionError(COUNTER_FUNCTION_ON_GAUGE)
    return PrometheusAdmission(
        admitted,
        qualifiers,
        any(token in _AGGREGATIONS and following in {"(", "by", "without"}
            for token, following in pairwise(tokens)),
        scope=scope,
        unregistered=tuple(
            selector for selector in admitted
            if scope is not None and selector.metric not in catalog
            and selector.metric not in references
        ),
    )
