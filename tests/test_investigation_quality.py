"""Investigation-quality guards: discovery budget, salience, policy feedback."""

from types import SimpleNamespace

import pytest

from models import (
    EvidenceSource,
    EvidenceType,
    Finding,
    InvestigationState,
)
from service.investigator import (
    DISCOVERY_CALL_LIMIT,
    _salient_notes_from_result,
)
from tests.test_prometheus_bindings import _context


def test_salient_notes_surface_the_fault_log_line():
    result = {
        "data": {"result": [{
            "stream": {"pod": "postgres-replica"},
            "values": [
                [1, "2026-12-14 08:34:16 FATAL: streaming replication receiver "
                    '"walreceiver" could not connect ... No route to host'],
                [2, "2026-12-14 08:34:20 INFO healthy"],
            ],
        }]},
    }
    notes = _salient_notes_from_result("query_loki", result)
    assert len(notes) == 1
    assert "No route to host" in notes[0]


def test_salient_notes_ignore_ordinary_log_lines():
    result = {"data": {"result": [{
        "stream": {},
        "values": [[1, "request served in 3ms"], [2, "cache warmed"]],
    }]}}
    assert _salient_notes_from_result("query_loki", result) == []


def test_salient_notes_surface_a_code_transition():
    result = {
        "metric_metadata": {
            "name": "mysql_global_status_last_io_errno", "type": "gauge",
        },
        "data": {"result": [{
            "metric": {"__name__": "mysql_global_status_last_io_errno"},
            "values": [[1, "2003"], [2, "0"]],
        }]},
    }
    notes = _salient_notes_from_result("query_prometheus", result)
    assert notes == ["mysql_global_status_last_io_errno changed from 2003 to 0 during the window"]


def test_discovery_budget_blocks_further_metric_searches(investigator):
    state = InvestigationState("inc_quality", [], [])
    messages: list[dict] = []
    tool_call = SimpleNamespace(id="call_1")

    for _ in range(DISCOVERY_CALL_LIMIT):
        assert investigator._block_exhausted_discovery(
            tool_call, "find_prometheus_metrics", state, messages, False,
        ) is False

    assert investigator._block_exhausted_discovery(
        tool_call, "find_prometheus_metrics", state, messages, False,
    ) is True
    assert messages[-1]["role"] == "tool"
    assert "discovery_budget_spent" in messages[-1]["content"]

    # Data queries are never blocked by the discovery budget.
    assert investigator._block_exhausted_discovery(
        tool_call, "query_prometheus", state, messages, False,
    ) is False


@pytest.mark.asyncio
async def test_rejected_causal_submission_gets_one_corrective_turn(investigator):
    """A policy rejection is explained back to the model instead of vanishing."""
    state = InvestigationState(
        "inc_quality",
        findings=[
            Finding(
                EvidenceType.FACT,
                "Node load peaked at 3.2.",
                EvidenceSource.PROMETHEUS,
                1.0,
            ),
        ],
        tool_calls=[],
    )
    messages: list[dict] = []
    submitted = [
        Finding(
            EvidenceType.HYPOTHESIS,
            "Kernel scheduler starvation caused the latency.",
            EvidenceSource.LLM,
            0.5,
        ),
    ]

    accepted = await investigator._handle_submit_findings(
        submitted,
        "inc_quality",
        "request-key",
        state,
        messages=messages,
    )

    assert accepted is False
    assert state.corrective_turns == 1
    assert messages[-1]["role"] == "user"
    assert "no causal finding" in messages[-1]["content"]
    # A second rejection must not loop forever.
    assert await investigator._handle_submit_findings(
        submitted, "inc_quality", "request-key", state, messages=messages,
    ) is True


def test_scope_rejection_tells_the_model_which_matchers_to_add():
    from service.telemetry_queries import _prometheus_admission

    context = _context("MySQL Replication Lag", {"instance": "10.0.0.9", "job": "mysql"})
    result = _prometheus_admission(
        'node_load1{instance="other-node"}', context, {"name": "node_load1"}, None,
    )

    assert result["status"] == "error"
    assert result["required_matchers"]
    assert "Add these exact matchers" in result["error"]
    assert 'job="mysql"' in result["error"]
