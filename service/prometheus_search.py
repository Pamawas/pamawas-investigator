"""Search real metric names within a verified incident scope."""

import asyncio
import json
import re
from datetime import UTC, datetime

from adapters import PrometheusError
from models import IncidentContext
from service.metric_semantics import metric_semantic_terms
from service.provider_schema import exact_selector
from service.telemetry_observations import incident_window

_METRIC = re.compile(r"[A-Za-z_:][A-Za-z0-9_:]{0,159}")
_WORD = re.compile(r"[a-z0-9]{2,}")
_CATALOG_LIMIT = 24
_RESULT_LIMIT = 6


def _score(name: str, descriptor: dict, text: str, terms: set[str]) -> tuple[int, int, int]:
    words = set(metric_semantic_terms(f"{name} {descriptor.get('help', '')}"))
    return (
        int(text.lower() == name.lower()),
        len(terms.intersection(words)),
        sum(term in name.lower() for term in terms),
    )


def _metric_pattern(text: str, terms: set[str], catalog: dict) -> str:
    ranked = [
        (_score(name, descriptor, text, terms), name)
        for name, descriptor in catalog.items()
        if isinstance(descriptor, dict) and _METRIC.fullmatch(name)
    ]
    ranked.sort(key=lambda item: (*(-score for score in item[0]), item[1]))
    names = [re.escape(name) for score, name in ranked[:_CATALOG_LIMIT] if any(score)]
    return "(?i:" + "|".join([*names, *(f".*{word}.*" for word in sorted(terms))]) + ")"


def _matched_metrics(rows: list, selectors: list[dict[str, str]], pattern: str) -> dict:
    found = {}
    for matchers in selectors:
        for row in rows:
            name = row.get("__name__", "") if isinstance(row, dict) else ""
            if (
                isinstance(name, str) and _METRIC.fullmatch(name) and re.fullmatch(pattern, name)
                and all(row.get(key) == value for key, value in matchers.items())
            ):
                found.setdefault(name, matchers)
    return found


async def search_prometheus_metrics(
    adapter, context: IncidentContext, text: str, scope: str, result_limit: int,
) -> dict:
    """Return a bounded, ranked list of selectors present in the incident window."""
    selectors = (context.prometheus_scopes or {}).get(scope)
    if not selectors:
        return {"status": "error", "reason": "prometheus_scope_unavailable", "scope": scope}
    terms = set(metric_semantic_terms(text)) or set(_WORD.findall(text.lower()))
    if not terms:
        return {"status": "error", "reason": "metric_search_keywords_required", "scope": scope}
    terms = set(sorted(terms)[:8])
    catalog = context.telemetry_catalog.get("prometheus", {})
    pattern = _metric_pattern(text, terms, catalog)
    probes = ['{__name__=~' + json.dumps(pattern) + "," + exact_selector(labels)[1:]
              for labels in selectors]
    start, end = incident_window(context, datetime.now(UTC))
    try:
        async with asyncio.timeout(6):
            rows = await adapter.query_series(probes, start.isoformat(), end.isoformat())
    except (PrometheusError, TimeoutError):
        return {"status": "error", "reason": "prometheus_series_unavailable", "scope": scope}
    matches = _matched_metrics(rows, selectors, pattern)
    ranked = sorted(matches, key=lambda name: (
        *(-score for score in _score(name, catalog.get(name, {}), text, terms)), name,
    ))
    result = {"status": "success", "scope": scope, "data": []}
    if not ranked:
        return {**result, "status": "empty", "reason": "no_matching_metrics_in_scope"}
    for name in ranked[:_RESULT_LIMIT]:
        descriptor = catalog.get(name, {})
        result["data"].append({
            "name": name, "promql": name + exact_selector(matches[name]),
            "type": str(descriptor.get("type") or "unknown")[:32],
            "unit": str(descriptor.get("unit") or "")[:32],
            "help": str(descriptor.get("help") or "")[:140],
        })
        if len(json.dumps(result)) > result_limit:
            result["data"].pop()
            break
    if not result["data"]:
        return {**result, "status": "error", "reason": "metric_search_result_too_large"}
    return result
