"""Readable observations built from telemetry, before evidence is persisted."""

import json
import math
import re
from collections import Counter
from datetime import UTC, datetime
from enum import Enum
from typing import Any

from models import IncidentContext
from service.prometheus_admission import counter_function_uses_gauge
from service.telemetry_observations import incident_window, parse_time

_TIMESTAMP_PREFIX = re.compile(r"^\s*\d{4}-\d{2}-\d{2}T\S+\s+")
_LEVEL_PREFIX = re.compile(r"^(?:WARN|ERRO|ERROR|INFO|DEBUG|TRACE|FATAL)\s+", re.IGNORECASE)
_CODE_PREFIX = re.compile(r"^(?:\[[^\]]+\]\s*)?[\w./-]+\.[a-zA-Z]+:\d+:?\s*")
_METRIC_NAME = re.compile(r"([a-zA-Z_:][a-zA-Z0-9_:]*)\s*\{")
_METRIC_REFERENCE = re.compile(
    r"(?<![a-zA-Z0-9_:])([a-zA-Z_:][a-zA-Z0-9_:]*)\s*(?=\{|\[)"
)
_PROMQL_MATCHER = re.compile(
    r'([a-zA-Z_][a-zA-Z0-9_]*)\s*(=|=~)\s*"((?:\\.|[^"\\])*)"'
)
_LEVELS = {"warn", "warning", "error", "erro", "info", "debug", "trace", "unknown"}
_ANNOTATION_MEASUREMENT = re.compile(
    r"^\s*(?P<number>[-+]?\d[\d,]*(?:\.\d+)?)"
    r"\s*(?P<unit>[%A-Za-zµ°][%A-Za-z0-9µ°/._ -]*)?\s*$"
)
_MEASUREMENT_KEYS = ("value", "current_value", "metric_value", "current")

# How many series one query may contribute to a reader-facing observation.
#
# Two was simultaneously too many and too few: the observation was a single
# space-joined sentence, so the second series read as a continuation of the
# first, and when both were copies of one device the sentence repeated itself.
# One series is now one sentence; a second is included only when it is a
# genuinely different series.
MAX_SERIES_PER_QUERY = 2


def numeric_points(series: Any) -> list[tuple[float, float]]:
    if not isinstance(series, dict):
        return []
    points = series.get("values")
    if not isinstance(points, list):
        points = [series.get("value")]
    parsed: list[tuple[float, float]] = []
    for point in points:
        if not isinstance(point, list) or len(point) < 2:
            continue
        try:
            at, value = float(point[0]), float(point[1])
        except (ValueError, TypeError):
            continue
        if math.isfinite(at) and math.isfinite(value):
            parsed.append((at, value))
    return sorted(parsed)


def incident_bounds(context: IncidentContext | None) -> tuple[float, float] | None:
    if context is None or not context.started_at:
        return None
    try:
        start, end = incident_window(context, datetime.now(UTC))
    except ValueError:
        return None
    return start.timestamp(), end.timestamp()


def short_time(timestamp: float, format_timestamp) -> str:
    rendered = format_timestamp(datetime.fromtimestamp(timestamp, UTC).isoformat())
    return rendered.split(" ", 1)[-1] if " " in rendered else rendered


def human_number(value: float, unit: str = "") -> str:
    if unit == "bytes" or unit.startswith("bytes "):
        suffix = unit.removeprefix("bytes")
        for label in ("B", "KiB", "MiB", "GiB", "TiB"):
            if abs(value) < 1024 or label == "TiB":
                return f"{value:,.2f} {label}{suffix}"
            value /= 1024
    precision = 2
    if 0 < abs(value) < 0.01:
        precision = min(12, max(6, math.ceil(-math.log10(abs(value))) + 2))
    number = f"{value:,.{precision}f}".rstrip("0").rstrip(".")
    return number + ("%" if unit == "%" else f" {unit}" if unit else "")


def _payload_annotation_maps(raw_payload: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_payload, dict):
        return []
    annotation_maps: list[dict[str, Any]] = []
    for key in ("annotations", "commonAnnotations", "common_annotations"):
        value = raw_payload.get(key)
        if isinstance(value, dict):
            annotation_maps.append(value)
    alerts = raw_payload.get("alerts")
    if isinstance(alerts, list):
        for alert in alerts:
            if not isinstance(alert, dict):
                continue
            annotations = alert.get("annotations")
            if isinstance(annotations, dict):
                annotation_maps.append(annotations)
    return annotation_maps


def _parse_annotation_measurement(value: Any) -> tuple[float, str] | None:
    if not isinstance(value, (str, int, float)) or isinstance(value, bool):
        return None
    match = _ANNOTATION_MEASUREMENT.fullmatch(str(value))
    if match is None:
        return None
    try:
        number = float(match.group("number").replace(",", ""))
    except ValueError:
        return None
    if not math.isfinite(number):
        return None
    unit = (match.group("unit") or "").strip()
    if unit.lower() in {"percent", "percentage", "pct"}:
        unit = "%"
    return number, unit


def annotation_measurement(raw_payload: Any) -> tuple[float, str] | None:
    """Extract one explicit measurement without interpreting alert-specific fields."""
    candidates: list[tuple[int, str, str, tuple[float, str]]] = []
    priority = {key: index for index, key in enumerate(_MEASUREMENT_KEYS)}
    for annotations in _payload_annotation_maps(raw_payload):
        canonical_map = json.dumps(annotations, sort_keys=True, default=str)
        for key in sorted(annotations):
            measurement = _parse_annotation_measurement(annotations.get(key))
            if measurement is not None:
                candidates.append((
                    priority.get(key, len(priority)),
                    key,
                    canonical_map,
                    measurement,
                ))
    return min(candidates)[-1] if candidates else None


def _event_measurement(event: dict) -> tuple[float, str] | None:
    measurement = event.get("measurement")
    if isinstance(measurement, dict) and isinstance(measurement.get("value"), (int, float)):
        return measurement["value"], str(measurement.get("unit") or "")
    return annotation_measurement(event.get("raw_payload"))


def alert_observation(
    context: IncidentContext | None, format_timestamp
) -> tuple[str, str]:
    """Summarize explicit firing/resolution measurements from alert payloads."""
    if context is None:
        return "", ""
    observations = []
    events = sorted(
        context.events or [],
        key=lambda event: (
            str(event.get("timestamp") or ""),
            str(event.get("id") or ""),
            json.dumps(event.get("raw_payload") or {}, sort_keys=True, default=str),
        ),
    )
    for event in events:
        measurement = _event_measurement(event)
        if measurement is None:
            continue
        value, unit = measurement
        timestamp = format_timestamp(event.get("timestamp"))
        short_timestamp = timestamp.split(" ", 1)[-1] if " " in timestamp else timestamp
        observations.append(
            {
                "event_id": str(event.get("id") or "unknown"),
                "status": str(event.get("status") or "observed").lower(),
                "timestamp": short_timestamp,
                "measurement": human_number(value, unit),
            }
        )
    if not observations:
        labels = context.condition_ref.labels if context.condition_ref else {}
        if all(labels.get(key) for key in ("namespace", "pod", "container", "reason")):
            detail = "alert condition labels"
            return (
                f"Alert reported {labels['reason']} for container {labels['container']} "
                f"in pod {labels['namespace']}/{labels['pod']}.",
                detail,
            )
        return "", ""

    first = observations[0]
    last = observations[-1]
    title = context.title or "The alert measurement"
    if len(observations) == 1:
        content = (
            f"Alert payload reported {title} at {first['measurement']} when "
            f"{first['status']} at {first['timestamp']}."
        )
    else:
        content = (
            f"Alert payload reported {title} at {first['measurement']} when "
            f"{first['status']} at {first['timestamp']}; it reported "
            f"{last['measurement']} when {last['status']} at {last['timestamp']}."
        )
    detail = "alert events: " + ", ".join(
        dict.fromkeys(item["event_id"] for item in observations)
    )
    return content, detail


def metric_caption(expression: str, metadata: dict) -> str:
    """Name the metric from provider metadata or the executed expression.

    Incident titles are symptoms, not metric metadata. Reusing a title after a
    generic word overlap made unrelated values look like the alert's primary
    measurement (for example, rendering Ceph used bytes as latency).
    """
    operands = list(dict.fromkeys(_METRIC_REFERENCE.findall(expression)))
    if len(operands) > 1:
        code = _strip_outer_parentheses(expression)
        subtraction = _top_level_operator_positions(code, "-")
        if len(subtraction) == 1 and len(operands) == 2:
            split = subtraction[0]
            expressions = code[:split], code[split + 1:]
            if not any(_has_top_level_arithmetic(part) for part in expressions):
                left, right = [metric_caption(name, {}) for name in operands]
                return f"{left} minus {right.lower()}"
        return "Calculated metric"
    name = metadata.get("name")
    if not name:
        names = _METRIC_NAME.findall(expression)
        name = (
            names[0] if names
            else expression if re.fullmatch(r"[\w:]+", expression) else "Metric"
        )
    # Prometheus distinguishes families by a numeric suffix: node_load1,
    # node_load5, node_load15 are one-second, five-minute and fifteen-minute
    # load. Leaving the digit in the caption produced "Node load1", which reads
    # as a typo rather than a window.
    return str(name).replace("_", " ").removesuffix(" total").rstrip("0123456789").capitalize()


def _unquoted_promql_characters(expression: str):
    """Yield code characters while hiding matcher string contents."""
    quoted = False
    escaped = False
    for index, char in enumerate(expression):
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        else:
            yield index, char


def _outer_parentheses_wrap_complete_expression(expression: str) -> bool:
    if not expression.startswith("(") or not expression.endswith(")"):
        return False
    depth = 0
    for index, char in _unquoted_promql_characters(expression):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return index == len(expression) - 1
    return False


def _strip_outer_parentheses(expression: str) -> str:
    """Remove parentheses only when they wrap the complete PromQL expression."""
    stripped = expression.strip()
    while _outer_parentheses_wrap_complete_expression(stripped):
        stripped = stripped[1:-1].strip()
    return stripped


def _top_level_operator_positions(expression: str, operator: str) -> list[int]:
    """Find arithmetic operators outside strings, selectors, ranges, and calls."""
    positions = []
    depths = {"(": 0, "{": 0, "[": 0}
    closing = {")": "(", "}": "{", "]": "["}
    for index, char in _unquoted_promql_characters(expression):
        if char in depths:
            depths[char] += 1
        elif char in closing:
            opening = closing[char]
            depths[opening] = max(0, depths[opening] - 1)
        elif char == operator and not any(depths.values()):
            positions.append(index)
    return positions


def _is_hundred_literal(expression: str) -> bool:
    return re.fullmatch(r"100(?:\.0+)?", expression.strip()) is not None


def _percent_ratio_metrics(expression: str) -> tuple[str, str] | None:
    """Recognize a conservative ratio-to-percent PromQL transformation.

    Provider metadata describes source metrics, not the final value of a
    composite expression. A ratio of the same metric family has an explicit
    denominator and cancels the source unit; multiplying that complete ratio by
    100 therefore has deterministic percent semantics. Ambiguous expressions
    remain unitless rather than being guessed from names or alert titles.
    """
    expression = _strip_outer_parentheses(expression)
    multiplications = _top_level_operator_positions(expression, "*")
    if not multiplications:
        return None

    ratio_expression = ""
    first = multiplications[0]
    last = multiplications[-1]
    if _is_hundred_literal(expression[last + 1:]):
        ratio_expression = expression[:last]
    elif _is_hundred_literal(expression[:first]):
        ratio_expression = expression[first + 1:]
    if not ratio_expression:
        return None

    ratio_expression = _strip_outer_parentheses(ratio_expression)
    divisions = _top_level_operator_positions(ratio_expression, "/")
    if len(divisions) != 1:
        return None
    division = divisions[-1]
    numerator = _strip_outer_parentheses(ratio_expression[:division])
    denominator = _strip_outer_parentheses(ratio_expression[division + 1:])
    if any(_has_top_level_arithmetic(part) for part in (numerator, denominator)):
        return None
    left = set(_METRIC_REFERENCE.findall(numerator))
    right = set(_METRIC_REFERENCE.findall(denominator))
    if len(left) == len(right) == 1:
        return next(iter(left)), next(iter(right))
    return None


def _has_top_level_arithmetic(expression: str) -> bool:
    expression = _strip_outer_parentheses(expression)
    return any(
        _top_level_operator_positions(expression, operator)
        for operator in "+-*/%^"
    )


def _metric_native_unit(name: str, descriptor: dict) -> str:
    unit = str(descriptor.get("unit") or "").strip()
    if unit:
        return unit
    canonical_name = name.removesuffix("_total").lower()
    for suffix, known_unit in _UNIT_SUFFIXES:
        if canonical_name.endswith(suffix):
            return known_unit
    return ""


# Name-derived units for Prometheus metric families whose exporter does not
# publish a unit. Keyed on the metric name with its unit suffix already
# stripped, so `_total` counters collapse onto their base name.
#
# This is a naming convention, not a guess: the Prometheus ecosystem names the
# family after the quantity it reports, in these units. Applying it is what
# turns 125 stored observations from "Ceph osd up peaked at 14 (unit unknown)"
# into "14 OSDs". An unknown name still renders `(unit unknown)`, which stays
# the honest answer for a metric nobody can attribute.
_NATIVE_UNITS = {
    "ceph_osd_up": "OSDs",
    "ceph_osd_in": "OSDs",
    "ceph_osd_weight": "weight units",
    "ceph_daemon_weight": "weight units",
    "ceph_osd_metadata": "OSDs",
    "ceph_disk_occupation": "disks",
    "ceph_pool_rd": "bytes",
    "ceph_pool_wr": "bytes",
    "ceph_pool_stored": "bytes",
    "kubelet_active_pods": "pods",
    "kubelet_running_pods": "pods",
    "kubelet_running_pod_count": "pods",
    "kube_pod_status_phase": "pods",
    "kube_pod_container_status_restarts": "restarts",
    "kube_pod_container_status_restarts_total": "restarts",
    "node_load1": "load",
    "node_load5": "load",
    "node_load15": "load",
    "node_filefd_allocated": "file descriptors",
    "node_procs_running": "processes",
    "node_procs_blocked": "processes",
    "node_netstat_Tcp_CurrEstab": "connections",
    "node_nf_conntrack_entries": "entries",
    "node_context_switches": "context switches",
    "node_interrupts": "interrupts",
    "process_open_fds": "file descriptors",
    "process_max_fds": "file descriptors",
    "prometheus_tsdb_head_series": "series",
    "up": "",
}

# Metric families whose name already ends in a unit word, so the generic
# suffix check must not run twice. Longer suffixes must come first.
_UNIT_SUFFIXES = (
    ("_milliseconds", "ms"),
    ("_microseconds", "µs"),
    ("_nanoseconds", "ns"),
    ("_seconds", "seconds"),
    ("_bytes", "bytes"),
    ("_celsius", "°C"),
    ("_millisecond", "ms"),
    ("_second", "seconds"),
    ("_byte", "bytes"),
    ("_ms", "ms"),
    ("_ratio", "ratio"),
)


class MetricKind(Enum):
    """What a series' numbers mean, which decides how it is rendered.

    A unit alone is not enough. "Mysql last io errno peaked at 2,003" is wrong
    on two counts: an errno has no peak (it is a code), and it has no unit. The
    kind selects the sentence shape: a measure peaks, a counter moves, a state
    flips, a code changes value.
    """

    MEASURE = "measure"
    COUNTER = "counter"
    STATE = "state"
    CODE = "code"
    COUNT = "count"      # dimensionless count: histogram buckets, status counters
    UNKNOWN = "unknown"


# Families that report a state (0/1 or an enum), not a measurable quantity.
_STATE_FAMILY = re.compile(
    r"_(?:state|status|running|up|in|enabled|ready|healthy)$", re.IGNORECASE
)
# Families that report an error/exit code. A code has no peak and no unit.
_CODE_FAMILY = re.compile(
    r"_(?:errno|error_code|exit_code|last_errno)$", re.IGNORECASE
)
# Exporters that publish every status as a dimensionless gauge; naming them one
# by one is a losing game, so the family prefix is the classification.
_DIMENSIONLESS_PREFIXES = ("mysql_global_status_",)

# Small, honest translation table for the codes we have actually seen. Anything
# absent stays a bare number rather than an invented meaning.
_ERRNO_MEANINGS = {
    2002: "can't connect via socket",
    2003: "can't connect to server",
    2005: "unknown host",
    2006: "server gone away",
    2013: "lost connection during query",
    1045: "access denied",
    1032: "record not found",
}


def _histogram_component(name: str) -> str | None:
    """Return the OpenMetrics histogram suffix a family carries, if any.

    `_bucket` and `_count` are cumulative counts of observations, not values in
    the family's base unit. Reporting a `..._seconds_bucket` as seconds is the
    mistake this prevents.
    """
    for suffix in ("_created", "_bucket", "_count", "_sum"):
        if name.endswith(suffix):
            return suffix[1:]
    return None


def _declared_or_name_unit(name: str, descriptor: dict) -> str:
    return _metric_native_unit(name, descriptor) or _name_units(name)


def metric_kind(
    expression: str, metadata: dict, catalog: dict | None = None
) -> MetricKind:
    """Classify what the series reports, so the renderer can shape the sentence."""
    if is_raw_counter(expression, metadata):
        return MetricKind.COUNTER

    names = _METRIC_REFERENCE.findall(expression)
    name = str(metadata.get("name") or (next(iter(set(names))) if len(set(names)) == 1 else ""))
    component = _histogram_component(name) if name else None
    if component in ("bucket", "count"):
        return MetricKind.COUNT
    if component == "created":
        return MetricKind.CODE
    if component == "sum":
        return MetricKind.MEASURE
    if _CODE_FAMILY.search(name):
        return MetricKind.CODE
    if _STATE_FAMILY.search(name):
        return MetricKind.STATE
    if name.startswith(_DIMENSIONLESS_PREFIXES):
        return MetricKind.COUNT
    if _declared_or_name_unit(name, metadata):
        return MetricKind.MEASURE
    return MetricKind.MEASURE if metric_unit(expression, metadata, catalog) else MetricKind.UNKNOWN


def _name_units(name: str) -> str:
    """Derive a unit from a metric name when the exporter declares none."""
    canonical = name.removesuffix("_total")
    if canonical in _NATIVE_UNITS:
        return _NATIVE_UNITS[canonical]
    lowered = canonical.lower()
    if lowered in _NATIVE_UNITS:
        return _NATIVE_UNITS[lowered]
    for suffix, known_unit in _UNIT_SUFFIXES:
        if canonical.endswith(suffix):
            return known_unit
    return ""


def _percent_ratio(expression: str, catalog: dict) -> tuple[str, str] | None:
    ratio = _percent_ratio_metrics(expression)
    if ratio is None:
        return None
    left, right = ratio
    left_unit = _metric_native_unit(left, catalog.get(left) or {})
    right_unit = _metric_native_unit(right, catalog.get(right) or {})
    if left == right or (left_unit and left_unit == right_unit):
        return ratio
    return None


def metric_unit(expression: str, metadata: dict, catalog: dict | None = None) -> str:
    unit = str(
        metadata.get("result_unit")
        or metadata.get("expression_unit")
        or ""
    ).strip()
    if unit.lower() in ("percent", "percentage"):
        return "%"
    if unit:
        return unit
    if _percent_ratio(expression, catalog or {}):
        return "%"
    declared_unit = str(metadata.get("unit") or "").strip()
    if declared_unit.lower() in ("percent", "percentage", "%"):
        return "%"
    if _has_top_level_arithmetic(expression):
        return ""
    names = set(_METRIC_REFERENCE.findall(expression))
    name = str(metadata.get("name") or (next(iter(names)) if len(names) == 1 else ""))
    # An exporter that declares a real unit outranks the name convention; an
    # empty declaration does not, which is the case for every metric in the
    # live catalog (4852 entries, all with `"unit": ""`).
    unit = _metric_native_unit(name, metadata) or _name_units(name)
    if unit.lower() in ("percent", "percentage"):
        return "%"
    if (
        metadata.get("type") == "counter"
        and re.search(r"\b(?:i?rate)\s*\(", expression)
        and not _has_top_level_arithmetic(expression)
    ):
        return f"{unit or 'units'} per second"
    return unit


def is_raw_counter(expression: str, metadata: dict) -> bool:
    """Report whether a query returns a monotonically increasing counter.

    The peak of a counter is meaningless: it is whatever the process had
    accumulated since it started, so "requests peaked at 3,685" reads as an
    incident measurement when it is really a lifetime total. Only rate-shaped
    expressions over a counter describe a quantity a reader can reason about.
    """
    if metadata.get("type") != "counter":
        return False
    return not re.search(r"\b(?:i?rate|increase|delta|resets)\s*\(", expression)


def counter_change(points) -> tuple[float, float] | None:
    """Return (increase, seconds) across the retained counter samples.

    A counter's movement is its last value minus its first, which is the only
    figure with meaning when no rate function was applied. Resets (a restart)
    make an otherwise-valid subtraction nonsense, so a decrease is treated as
    no usable change rather than reported as a negative increase.
    """
    if len(points) < 2:
        return None
    elapsed = points[-1][0] - points[0][0]
    if elapsed <= 0:
        return None
    increase = points[-1][1] - points[0][1]
    if increase < 0:
        return None
    return increase, elapsed


def _selector_scope_score(labels: dict[str, str], expression: str) -> int:
    score = 0
    for key, operator, raw_value in _PROMQL_MATCHER.findall(expression or ""):
        if operator != "=":
            continue
        try:
            value = str(json.loads(f'"{raw_value}"')).lower()
        except (json.JSONDecodeError, TypeError):
            value = raw_value.lower()
        if labels.get(key.lower()) == value:
            score += 6
    return score


def _context_scope_score(
    labels: dict[str, str], context: IncidentContext | None
) -> int:
    if context is None:
        return 0
    values = list(labels.values())
    score = 0

    for target in context.affected_services or []:
        normalized = str(target).strip().lower()
        if normalized and any(
            normalized == value or normalized in value or value in normalized
            for value in values
        ):
            score += 5

    # Only use title tokens that contain an explicit identifier. Descriptive
    # alert words must not scope a returned series.
    identities = {
        token.lower()
        for token in re.findall(r"[a-zA-Z][a-zA-Z0-9_.-]*\d+[a-zA-Z0-9_.-]*", context.title or "")
    }
    if any(identity in value for identity in identities for value in values):
        score += 4
    return score


def _series_scope_score(
    item: dict, expression: str, context: IncidentContext | None
) -> int:
    """Score whether a returned series belongs to the incident target.

    Prometheus can legitimately return several devices or daemons for a broad
    query. Choosing the two most volatile series then promoted neighbouring
    components into another target's report. Explicit query selectors and stable
    target identifiers therefore outrank volatility; when no series can be scoped, the
    caller conservatively falls back to the provider result rather than hiding
    all telemetry.
    """
    raw_labels = item.get("metric", {}) if isinstance(item, dict) else {}
    labels = {str(key).lower(): str(value).lower() for key, value in raw_labels.items()}
    return _selector_scope_score(labels, expression) + _context_scope_score(
        labels, context
    )


def _series_observation(
    name, points, unit, direct_up, format_timestamp, raw_counter=False,
    kind: MetricKind = MetricKind.MEASURE,
) -> str:
    latest_at, latest = points[-1]
    latest_time = short_time(latest_at, format_timestamp)
    if direct_up and all(value in (0, 1) for _, value in points):
        failures = [at for at, value in points if value == 0]
        failed = (
            f"{len(failures)} of {len(points)} retained samples failed (up=0), last at "
            f"{short_time(failures[-1], format_timestamp)}"
            if failures else f"all {len(points)} retained samples succeeded"
        )
        state = "healthy (up=1)" if latest else "failed (up=0)"
        return f"Prometheus scrape: {failed}. Latest sample was {state} at {latest_time}."
    if raw_counter or kind is MetricKind.COUNTER:
        # A counter's peak is its lifetime total, not an incident measurement.
        # Report what actually moved during the window instead.
        change = counter_change(points)
        if change is not None:
            increase, seconds = change
            span = f"{seconds:.0f}s"
            return (
                f"{name} increased by {human_number(increase, unit)} over {span} "
                f"to {human_number(latest, unit)} at {latest_time}."
            )
        return (
            f"{name} was {human_number(latest, unit)} at {latest_time}; "
            f"the samples show no net increase to measure against."
        )
    if kind is MetricKind.CODE:
        # An error code has no peak: it is a value that changes. Stating the
        # latest code (with its meaning when known) is the useful sentence.
        first_at, first = points[0]
        latest_text = _code_text(latest)
        if first == latest:
            return f"{name} was {latest_text} at {latest_time}."
        return (
            f"{name} changed from {_code_text(first)} to {latest_text} at {latest_time} "
            f"(was {_code_text(first)} at {short_time(first_at, format_timestamp)})."
        )
    if kind is MetricKind.STATE:
        first_at, first = points[0]
        latest_text = human_number(latest, unit)
        if first == latest:
            return f"{name} was {latest_text} at {latest_time}."
        return (
            f"{name} changed from {human_number(first, unit)} to {latest_text} "
            f"at {latest_time} (first sample {short_time(first_at, format_timestamp)})."
        )
    peak_at, peak = max(points, key=lambda point: point[1])
    # A count or a unitless family is dimensionless by nature; only a family we
    # genuinely cannot attribute is labelled "unit unknown".
    unit_note = " (unit unknown)" if kind is MetricKind.UNKNOWN and not unit else ""
    peak_text = human_number(peak, unit)
    latest_text = human_number(latest, unit)
    if peak_at == latest_at or peak_text == latest_text:
        # The window's peak is its last sample, or rounds to the same rendered
        # number. Saying it twice — "peaked at 410 ms at 02:24:40; the last
        # queried value was 410 ms at 02:24:40" — is the shape most of the
        # corpus had, and it is one fact.
        return f"{name} peaked at {peak_text}{unit_note} at {latest_time}."
    return (
        f"{name} peaked at {peak_text}{unit_note} "
        f"at {short_time(peak_at, format_timestamp)}; "
        f"the last queried value was {latest_text} at {latest_time}."
    )


def _code_text(value: float) -> str:
    """Render a status/error code, translating only codes we actually know."""
    code = int(value) if float(value).is_integer() else value
    meaning = _ERRNO_MEANINGS.get(code) if isinstance(code, int) else None
    return f"{code} ({meaning})" if meaning else str(code)


def _scoped_interval(result, context, query_bounds) -> tuple[float, float] | None:
    if not query_bounds or not context or not context.started_at:
        return None
    if result.get("signal_role") != "scoped":
        return None
    end = parse_time(context.resolved_at).timestamp() if context.resolved_at else query_bounds[1]
    return parse_time(context.started_at).timestamp(), end


def _scoped_timeline(points, unit, bounds: tuple[float, float] | None, format_timestamp) -> str:
    if bounds is None:
        return ""
    onset, end = bounds
    before = next((point for point in reversed(points) if point[0] < onset), None)
    during = [point for point in points if onset <= point[0] <= end]
    details = []
    if before:
        at, value = before
        details.append(
            f"The last sample before onset was {human_number(value, unit)} "
            f"at {short_time(at, format_timestamp)}."
        )
    if during:
        at, value = min(during, key=lambda point: point[1])
        details.append(
            f"The lowest sample during the incident was {human_number(value, unit)} "
            f"at {short_time(at, format_timestamp)}."
        )
    else:
        details.append("The retained samples did not cover the reported incident interval.")
    return " " + " ".join(details)


def metric_observations(
    result: dict, format_timestamp, expression: str = "",
    context: IncidentContext | None = None,
) -> str:
    metadata = result.get("metric_metadata", {})
    series = result.get("data", {}).get("result", [])
    bounds = incident_bounds(context)
    candidates = []
    for item in series:
        points = numeric_points(item)
        if bounds:
            points = [(at, value) for at, value in points if bounds[0] <= at <= bounds[1]]
        if points:
            candidates.append((item, points))
    if not candidates or counter_function_uses_gauge(expression, metadata):
        return ""
    all_candidates = candidates
    scoped = [
        pair
        for pair in candidates
        if _series_scope_score(pair[0], expression, context) > 0
    ]
    if scoped:
        candidates = scoped
    candidates.sort(key=lambda pair: (
        -(max(value for _, value in pair[1]) - min(value for _, value in pair[1])),
        json.dumps(pair[0].get("metric", {}), sort_keys=True, default=str),
    ))
    label_values: dict[str, set[str]] = {}
    # Use the original result set to retain the label that distinguished a
    # selected target from neighbouring series. After scoping to one OSD, for
    # example, ceph_daemon is still important reader context.
    for item, _ in all_candidates:
        for key, value in item.get("metric", {}).items():
            label_values.setdefault(str(key), set()).add(str(value))
    varying = [key for key, values in sorted(label_values.items()) if len(values) > 1]
    catalog = (context.telemetry_catalog or {}).get("prometheus", {}) if context else {}
    ratio = _percent_ratio(expression, catalog)
    caption = metric_caption(expression, metadata)
    if ratio and ratio[0] != ratio[1]:
        operands = [
            name.removesuffix("_bytes").replace("MemTotal", "total").replace("_", " ")
            for name in ratio
        ]
        caption = f"{operands[0].capitalize()} as a share of {operands[1].lower()}"
    unit = metric_unit(expression, metadata, catalog)
    kind = metric_kind(expression, metadata, catalog)
    direct_up = re.fullmatch(r"up\s*(?:\{[^{}]*\})?", expression.strip()) is not None
    raw_counter = is_raw_counter(expression, metadata)
    timeline = _scoped_interval(result, context, bounds)
    return " ".join(_render_series(
        candidates, _with_unit(caption, unit), varying, unit,
        direct_up, raw_counter, timeline, format_timestamp, kind,
    ))


def _render_series(
    candidates, caption, varying, unit, direct_up, raw_counter, timeline, format_timestamp,
    kind: MetricKind = MetricKind.MEASURE,
) -> list[str]:
    """Render at most MAX_SERIES_PER_QUERY distinct series, one sentence each."""
    observations: list[str] = []
    seen_values: set[tuple[float, ...]] = set()
    for item, points in candidates:
        if len(observations) >= MAX_SERIES_PER_QUERY:
            break
        # Two series with the same retained values are the same phenomenon
        # reported twice; the second sentence adds nothing.
        value_shape = tuple(round(value, 6) for _, value in points)
        if value_shape in seen_values:
            continue
        labels = item.get("metric", {})
        dimension = ", ".join(f"{key}={labels[key]}" for key in varying[:2] if key in labels)
        name = f"{caption} ({dimension})" if dimension else caption
        rendered = _distinct_series_observation(
            name, points, unit, direct_up, format_timestamp, raw_counter, kind,
        )
        if not rendered:
            continue
        seen_values.add(value_shape)
        observations.append(
            rendered + _scoped_timeline(points, unit, timeline, format_timestamp)
        )
    return observations


def _with_unit(name: str, unit: str) -> str:
    """Fold a unit suffix into a metric caption, so it is said once.

    The caption is the metric name with underscores expanded: "Ceph osd apply
    latency ms". Rendered with its unit it read "Ceph osd apply latency ms
    peaked at 410 ms" — the unit twice, in two spellings.
    """
    if not unit:
        return name
    lowered = name.lower()
    for suffix in (unit.lower(), unit.lower().replace(" ", "")):
        if suffix and lowered.endswith(" " + suffix):
            return name[: -len(suffix) - 1]
    return name


def _distinct_series_observation(
    name, points, unit, direct_up, format_timestamp, raw_counter=False,
    kind: MetricKind = MetricKind.MEASURE,
) -> str:
    """Render one series, or an empty string when it adds nothing.

    A query that returns several series often returns several *copies*: the
    same device, daemon or instance reported under slightly different label
    sets. Joining two of them into one observation produced the duplicated
    half-sentences seen in stored evidence — "peaked at 92.13% at 10:43:40;
    ... peaked at 92.13% at 10:43:40" — where every value was identical and the
    reader learned nothing from the second half.
    """
    if is_flat_zero_series(points) and not direct_up:
        # A series that never left its floor explains nothing about an incident.
        # `up` is the exception: a zero there is the finding, not the absence of
        # one, and a target that failed for a single retained sample is exactly
        # what the reader needs to see.
        return ""
    return _series_observation(
        name, points, unit, direct_up, format_timestamp, raw_counter, kind,
    )


def is_flat_zero_series(points) -> bool:
    """Report whether every retained sample is exactly zero."""
    return bool(points) and all(value == 0 for _, value in points)


def log_identity(stream: dict, excluded: set[str]) -> str:
    """Select a useful returned identifier without assuming a label key."""
    values = Counter(str(value) for value in stream.values())
    candidates = [
        value for value in values
        if value not in excluded and value.lower() not in _LEVELS
        and re.search(r"[a-zA-Z]", value)
    ]
    if not candidates:
        return "Logs"
    return max(
        candidates,
        key=lambda value: (values[value], "-" in value, len(value), value),
    )


def readable_log_line(line: str) -> str:
    try:
        structured = json.loads(line)
    except (json.JSONDecodeError, TypeError):
        structured = None
    if isinstance(structured, dict):
        # Locate prose by its value, without assuming a message/body field name.
        prose = [value for value in structured.values()
                 if isinstance(value, str) and len(value.split()) >= 3]
        if prose:
            line = max(prose, key=lambda value: len(value.split()))
        else:
            return ""
    message = _TIMESTAMP_PREFIX.sub("", line)
    message = _LEVEL_PREFIX.sub("", message)
    message = _CODE_PREFIX.sub("", message)
    message = re.sub(
        r"rpc error:\s*code\s*=\s*(\w+)\s+desc\s*=\s*", r"\1: ", message
    )
    message = " ".join(message.split())
    if len(message) > 180:
        message = message[:120].rsplit(" ", 1)[0] + " … " + message[-50:]
    return message[:1].upper() + message[1:]


def log_observations(
    streams: list, format_timestamp, context: IncidentContext | None = None,
    expression: str = "",
) -> str:
    bounds = incident_bounds(context)
    excluded = set(context.affected_services or []) if context else set()
    excluded.update(re.findall(r'"([^"\\]+)"', expression))
    events = []
    for stream in streams:
        if not isinstance(stream, dict):
            continue
        for point in stream.get("values", []):
            if not isinstance(point, list) or len(point) < 2:
                continue
            try:
                seconds = float(point[0])
                if abs(seconds) > 1e12:
                    seconds /= 1e9
                short_time(seconds, format_timestamp)
            except (OverflowError, OSError, TypeError, ValueError):
                continue
            if bounds and not bounds[0] <= seconds <= bounds[1]:
                continue
            message = readable_log_line(str(point[1]))
            if not message:
                continue
            severity = sum(word in message.lower() for word in ("error", "failed", "disconnect"))
            identity = log_identity(stream.get("stream", {}), excluded)
            events.append((severity, seconds, identity, message))
    selected = sorted(events, reverse=True)[:2]
    selected.sort(key=lambda event: event[1])
    return " ".join(
        f"{identity} at {short_time(seconds, format_timestamp)}: {message.rstrip('.')}."
        for _, seconds, identity, message in selected
    )


def select_metric_queries(calls: list, context: IncidentContext | None, limit: int) -> list:
    """Keep one primary signal plus bounded, explicitly planned related signals."""
    if not calls:
        return []
    if context is None:
        return calls[:limit]
    words = {word for word in re.findall(r"[a-z0-9]+", context.title.lower()) if len(word) >= 3}
    primary = [
        call for call in calls
        if call.result.get("signal_role") != "related"
        if words.intersection(re.findall(
            r"[a-z0-9]+", str(call.arguments.get("promql", "")).lower()
        ))
    ]
    if not primary:
        primary = [call for call in calls if call.result.get("signal_role") != "related"][:1]
    related = [call for call in calls if call.result.get("signal_role") == "related"]
    selected = [*primary[:1], *related]
    return selected[:limit]
