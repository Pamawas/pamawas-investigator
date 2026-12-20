from models import ConditionReference, EvidenceSource, EvidenceType, Finding, IncidentContext
from service.evidence_policy import EVIDENCE_POLICY


def fact(content: str, source: EvidenceSource, detail: str) -> Finding:
    return Finding(EvidenceType.FACT, content, source, 1.0, detail)


def test_repeated_windows_of_one_signal_are_not_independent_support():
    facts = [
        fact(
            "Vendor request latency increased.",
            EvidenceSource.PROMETHEUS,
            "query_prometheus: vendor_request_latency [10:00 to 10:10]",
        ),
        fact(
            "Vendor request latency remained elevated.",
            EvidenceSource.PROMETHEUS,
            "query_prometheus: vendor_request_latency [10:05 to 10:15]",
        ),
    ]
    candidate = Finding(
        EvidenceType.LIKELY_CAUSE,
        "Vendor request latency caused the condition.",
        EvidenceSource.LLM,
        0.9,
    )

    validated = EVIDENCE_POLICY.validate(candidate, facts)

    assert validated is not None
    # The invariant is the support count, not the classification: two query
    # windows of one metric are one observation, so they must not be counted as
    # independent support. Whether that single observation is enough to confirm
    # a likely cause is the threshold's decision (EVIDENCE_POLICY
    # .likely_cause_min_facts), not this deduplication rule's.
    assert validated.supports_evidence == [0]


def test_target_identity_alone_is_scope_not_mechanism_support():
    context = IncidentContext(
        "inc_generic",
        "Vendor request latency",
        affected_services=["alpha-target"],
    )
    facts = [
        fact(
            "Alpha target nightly backup completed successfully.",
            EvidenceSource.LOKI,
            'query_loki: {scope="alpha-target"}',
        )
    ]
    candidate = Finding(
        EvidenceType.HYPOTHESIS,
        "Alpha target worker saturation may have caused request latency.",
        EvidenceSource.LLM,
        0.6,
    )

    assert EVIDENCE_POLICY.validate(candidate, facts, context) is None


def test_incident_title_terms_alone_are_not_mechanism_support():
    context = IncidentContext(
        "inc_generic",
        "Vendor service request latency",
        affected_services=["alpha-target"],
    )
    facts = [
        fact(
            "Vendor service request latency reached five seconds.",
            EvidenceSource.PROMETHEUS,
            "query: vendor_request_latency",
        ),
        fact(
            "Vendor service request bytes changed during the incident.",
            EvidenceSource.PROMETHEUS,
            "query: vendor_request_bytes",
        ),
    ]
    candidate = Finding(
        EvidenceType.LIKELY_CAUSE,
        "A traffic spike overwhelmed the vendor service and caused request latency.",
        EvidenceSource.LLM,
        0.9,
    )

    assert EVIDENCE_POLICY.validate(candidate, facts, context) is None


def test_descriptive_condition_labels_do_not_erase_mechanism_terms():
    context = IncidentContext(
        "inc_generic",
        "Vendor request latency",
        affected_services=["alpha-target"],
        condition_ref=ConditionReference(
            version=1,
            source="generic-alerting",
            evaluator="managed-rules",
            resource_type="rule",
            resource_id="rule-1",
            instance_id="instance-1",
            labels={
                "scope": "alpha-target",
                "rule_name": "Vendor Request Latency",
            },
        ),
    )
    facts = [
        fact(
            "Vendor request bytes increased before request latency.",
            EvidenceSource.PROMETHEUS,
            "query: vendor_request_bytes",
        ),
        fact(
            "Vendor request volume increased during the same interval.",
            EvidenceSource.PROMETHEUS,
            "query: vendor_request_volume",
        ),
    ]
    candidate = Finding(
        EvidenceType.LIKELY_CAUSE,
        "Increased vendor request volume and bytes caused request latency.",
        EvidenceSource.LLM,
        0.9,
    )

    validated = EVIDENCE_POLICY.validate(candidate, facts, context)

    assert validated is not None
    assert validated.type is EvidenceType.LIKELY_CAUSE
    assert validated.supports_evidence == [0, 1]


def test_prompt_contract_is_rendered_from_enforced_policy_values():
    contract = EVIDENCE_POLICY.prompt_contract()

    assert EVIDENCE_POLICY.version in contract
    assert f"at least {EVIDENCE_POLICY.likely_cause_min_facts}" in contract
    assert "same provider or different providers" in contract
    assert "incident title and target identity" in contract


def test_alert_trigger_is_not_a_causal_mechanism():
    context = IncidentContext("inc", "Ceph OSD High Latency")
    observation = fact(
        "Ceph OSD apply latency peaked at 382 ms.", EvidenceSource.PROMETHEUS,
        'query_prometheus: ceph_osd_apply_latency_ms{ceph_daemon="osd.2"}',
    )
    proposed = Finding(
        EvidenceType.HYPOTHESIS,
        "Ceph OSD apply latency spike to 382 ms preceded and likely caused the high latency "
        "alert condition.",
        EvidenceSource.LLM, 0.55,
    )

    assert EVIDENCE_POLICY.validate(proposed, [observation], context) is None


def test_scope_description_does_not_support_a_memory_cause():
    context = IncidentContext("inc", "Proxmox Host High Memory")
    observations = [
        fact("Memory usage peaked at 94.48%.", EvidenceSource.PROMETHEUS,
             "query_prometheus: memory_usage"),
        fact("Memory usage peaked at 37 GiB. This was measured within the incident's cluster.",
             EvidenceSource.PROMETHEUS, 'query_prometheus: memory_usage{cluster="storage"}'),
    ]
    proposed = Finding(
        EvidenceType.LIKELY_CAUSE,
        "Proxmox host memory usage reached critical levels due to sustained high memory "
        "consumption across cluster nodes, triggering the high memory alert.",
        EvidenceSource.LLM, 0.75,
    )

    assert EVIDENCE_POLICY.validate(proposed, observations, context) is None


def test_derived_metric_cannot_reuse_an_operand_as_independent_support():
    context = IncidentContext("inc", "Request latency")
    observations = [
        fact("Worker saturation reached 94%.", EvidenceSource.PROMETHEUS,
             'query_prometheus: worker_busy{service="api"}'),
        fact("Worker saturation reached 94%.", EvidenceSource.PROMETHEUS,
             'query_prometheus: worker_busy{service="api"} / worker_total{service="api"} * 100'),
    ]
    proposed = Finding(
        EvidenceType.LIKELY_CAUSE, "Worker saturation caused request latency.", EvidenceSource.LLM,
        0.9,
    )

    validated = EVIDENCE_POLICY.validate(proposed, observations, context)
    # A derived metric that reuses an operand is not a second, independent
    # observation. Only the first identity supports the claim.
    assert validated.supports_evidence == [0]


def test_an_error_does_not_support_an_unobserved_effect():
    context = IncidentContext("inc", "Kubernetes Node Pod Capacity High")
    observations = [
        fact("Kubelet active pods reached 18 with a limit of 20.", EvidenceSource.PROMETHEUS,
             'query_prometheus: kubelet_active_pods{node="worker-a"}'),
        fact("Kubelet DeleteContainer returned error: container not found.", EvidenceSource.LOKI,
             'query_loki: {node="worker-a"}'),
    ]
    proposed = Finding(
        EvidenceType.HYPOTHESIS,
        "Node kubelet pod deletion failure caused pod capacity exhaustion.",
        EvidenceSource.LLM, 0.55,
    )

    assert EVIDENCE_POLICY.validate(proposed, observations, context) is None


def test_alert_restating_tautology_is_rejected():
    context = IncidentContext(
        "inc", "Proxmox Host High Memory", affected_services=["proxmox"],
    )
    observation = fact(
        "Pve memory usage as a share of pve memory size (instance=10.1.1.2) "
        "peaked at 91.82% at 06:44:00 WIB.",
        EvidenceSource.PROMETHEUS,
        "query_prometheus: pve_memory_usage",
    )
    for content in (
        "Proxmox host memory usage reached 91.28% of total memory, triggering the "
        "high memory alert.",
        "Ceph OSD apply latency spike from 76 ms to 337 ms at 23:15:20 WIB caused "
        "the high latency alert firing at 23:22:04 WIB.",
    ):
        proposed = Finding(EvidenceType.LIKELY_CAUSE, content, EvidenceSource.LLM, 0.9)
        assert EVIDENCE_POLICY.validate(proposed, [observation], context) is None
