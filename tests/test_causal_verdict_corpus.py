"""Replay a small labelled corpus through the causal verdict contract.

This is the investigator counterpart to the reporter's corpus measurement: a
prompt or policy change is judged on a fixed set of representative runs, not on
the one incident that motivated it. The labelled case is the 2026-12-14 MySQL
replica incident, where the observation that explains the incident was present
but no causal finding was submitted.
"""

from models import EvidenceSource, EvidenceType, Finding
from service.investigator import _ensure_causal_verdict


def fact(content: str, source: EvidenceSource = EvidenceSource.PROMETHEUS) -> Finding:
    return Finding(EvidenceType.FACT, content, source, 1.0)


def candidate(content: str, kind=EvidenceType.HYPOTHESIS, confidence=0.55) -> Finding:
    return Finding(kind, content, EvidenceSource.LLM, confidence)


CASES = {
    "errno_plus_walreceiver": {
        "facts": [
            fact("Mysql slave status last io errno changed from 2003 to 0 at 15:35:00 WIB."),
            fact(
                'postgres-replica: streaming replication receiver "walreceiver" could not '
                "connect to 10.1.1.57, no route to host.",
                EvidenceSource.LOKI,
            ),
            fact(
                "Mysql slave status replica io running was 0 at 15:37:00 WIB; the replica "
                "io thread was stopped."
            ),
        ],
        "candidate": candidate(
            "The replica I/O thread stopped because the walreceiver could not connect to "
            "its source (No route to host)."
        ),
        "want_causal": True,
    },
    "supported_likely_cause": {
        "facts": [
            fact("Node memory pressure stalled the node for 40 seconds at 10:00:00 WIB."),
        ],
        "candidate": candidate(
            "Memory pressure stalled the node.", EvidenceType.LIKELY_CAUSE, 0.9,
        ),
        "want_causal": True,
    },
    "unsupported_mechanism": {
        "facts": [fact("Node load peaked at 3.2 at 09:00:00 WIB.")],
        "candidate": candidate("Kernel scheduler starvation caused the latency."),
        "want_causal": False,
        "want_reason": "rejected_unsupported",
    },
    "no_candidate": {
        "facts": [fact("Node load peaked at 3.2 at 09:00:00 WIB.")],
        "candidate": None,
        "want_causal": False,
        "want_reason": "no_candidate",
    },
}


def _run(case):
    findings = list(case["facts"])
    if case["candidate"] is not None:
        findings.append(case["candidate"])
    return _ensure_causal_verdict(findings, [], None)


def test_corpus_cause_rate_and_rejection_reasons():
    causal = 0
    for name, case in CASES.items():
        out = _run(case)
        verdict = out[-1]
        has_cause = verdict.type in (EvidenceType.LIKELY_CAUSE, EvidenceType.HYPOTHESIS)
        assert has_cause is case["want_causal"], (name, verdict)
        if has_cause:
            causal += 1
        else:
            assert verdict.type is EvidenceType.UNKNOWN, (name, verdict)
            if "want_reason" in case:
                assert verdict.source_detail.endswith(f":{case['want_reason']}"), (name, verdict)

    # The labelled corpus is small, but it pins that the explained pattern is
    # accepted and the unexplained ones are recorded with a reason.
    assert causal == 2
