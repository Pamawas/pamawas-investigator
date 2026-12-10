from service.provider_schema import (
    alert_labels_from_context,
    resolve_roles,
    selector_for,
    subject_bindings,
)


def test_roles_resolve_when_alert_and_provider_spell_them_differently():
    alert = {
        "pod": "postgres-0",
        "namespace": "db",
        "datname": "postgres",
        "instance": "postgres-0",
        "job": "postgres",
        "cluster": "kube_cluster",
    }
    roles = resolve_roles(
        alert,
        [
            "kubernetes_pod_name",
            "kubernetes_namespace_name",
            "cluster",
            "instance",
            "job",
            "datname",
        ],
    )

    assert roles["pod"].provider_label == "kubernetes_pod_name"
    assert roles["pod"].alert_key == "pod"
    assert roles["pod"].value == "postgres-0"
    assert roles["namespace"].provider_label == "kubernetes_namespace_name"
    assert roles["database"].provider_label == "datname"
    assert selector_for(roles, ("pod", "namespace", "cluster")) == (
        '{kubernetes_pod_name="postgres-0",'
        'kubernetes_namespace_name="db",cluster="kube_cluster"}'
    )


def test_roles_ignore_unknown_provider_labels_without_inventing_matches():
    roles = resolve_roles(
        {"ceph_daemon": "osd.0", "cluster": "ceph_cluster"},
        ["cluster", "instance", "job", "kubernetes_pod_name"],
    )

    assert "ceph_daemon" not in roles
    assert roles["cluster"].provider_label == "cluster"
    assert subject_bindings(roles) == []


def test_alert_labels_prefer_the_condition_reference_over_changing_events():
    labels = alert_labels_from_context(
        {"pod": "api-1", "namespace": "prod"},
        [{"pod": "api-2", "namespace": "prod", "node": "worker-1"}],
    )

    assert labels["pod"] == "api-1"
    assert labels["node"] == "worker-1"
