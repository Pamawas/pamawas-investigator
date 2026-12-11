import pytest

from models import ConditionReference, IncidentContext
from service.prometheus_admission import (
    PrometheusAdmissionError,
    admit_prometheus_query,
)


def _oom_context() -> IncidentContext:
    pod = "ecoguardian-544df9bcf9-rnsn4"
    labels = {
        "alertname": "Kubernetes Container OOMKilled",
        "pod": pod,
        "namespace": "services",
        "container": "ecoguardian",
        "instance": "10.41.79.188:8080",
        "job": "kube_state_metrics",
        "cluster": "kube_cluster",
        "component": "workload",
        "domain": "kubernetes",
        "owner": "platform",
        "actionable": "true",
    }
    expression = (
        f'container_memory_working_set_bytes{{pod="{pod}",'
        'namespace="services",container="ecoguardian"}'
    )
    return IncidentContext(
        "inc_oom",
        "Kubernetes Container OOMKilled",
        affected_services=["services/ecoguardian-544df9bcf9-rnsn4/ecoguardian"],
        condition_ref=ConditionReference(
            1, "grafana", "managed_alerting", "alert_rule", "pod_oom_killed",
            "fingerprint", labels=labels,
        ),
        telemetry_catalog_revision_id="tcr_test",
        telemetry_catalog={
            "prometheus": {
                "container_memory_working_set_bytes": {
                    "name": "container_memory_working_set_bytes",
                    "type": "gauge",
                }
            }
        },
        events=[{
            "expression": expression,
            "labels": {
                "pod": pod, "namespace": "services", "container": "ecoguardian",
                "cluster": "kube_cluster",
                "instance": "10.41.79.188:8080", "job": "kube_state_metrics",
            },
        }],
    )


def test_discovered_subject_binding_authorizes_the_cadvisor_source():
    context = _oom_context()
    pod = "ecoguardian-544df9bcf9-rnsn4"
    expression = (
        'container_memory_working_set_bytes{'
        f'pod="{pod}",namespace="services",container="ecoguardian",'
        'instance="kube-3",job="kube_cadvisor",cluster="kube_cluster"}'
    )
    with pytest.raises(PrometheusAdmissionError, match="outside_source_instance"):
        admit_prometheus_query(expression, context)

    labels = {
        "pod": pod, "namespace": "services", "container": "ecoguardian",
        "instance": "kube-3", "job": "kube_cadvisor", "cluster": "kube_cluster",
    }
    context.prometheus_scopes = {"subject": [
        {key: labels[key] for key in ("cluster", "pod", "namespace", "container")},
    ]}
    admitted = admit_prometheus_query(expression, context)

    assert admitted.metrics == ("container_memory_working_set_bytes",)
    assert admitted.matches_series(labels)
    assert not admitted.matches_series({**labels, "instance": "other-worker"})


def test_subject_scope_does_not_relax_other_source_labels():
    context = _oom_context()
    pod = "ecoguardian-544df9bcf9-rnsn4"

    with pytest.raises(PrometheusAdmissionError, match="outside_source_instance"):
        admit_prometheus_query(
            'container_memory_working_set_bytes{'
            f'pod="{pod}",namespace="services",container="ecoguardian",'
            'cluster=~".*"}',
            context,
        )


def test_query_without_a_subject_or_matching_producer_is_rejected():
    context = _oom_context()

    with pytest.raises(PrometheusAdmissionError):
        admit_prometheus_query(
            'container_memory_working_set_bytes{instance="kube-3"}',
            context,
        )
