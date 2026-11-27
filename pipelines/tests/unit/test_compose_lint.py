"""Each rule of the compose lint: a compliant service passes, a planted violation is named.

Fixtures copy the shape `docker compose config --format json` emits (ports in long form,
`mem_limit` in bytes as a string, `restart: "no"` spelled out).
"""

import io
import json

import pytest

from devtools.compose_lint import ONE_SHOT_LABEL, lint, main


def compliant_service(**overrides):
    service = {
        "image": "registry.example/db:17.2",
        "restart": "unless-stopped",
        "mem_limit": "1073741824",
        "logging": {"driver": "json-file", "options": {"max-file": "3", "max-size": "10m"}},
        "healthcheck": {"test": ["CMD", "true"], "interval": "10s"},
        "ports": [{"mode": "ingress", "host_ip": "127.0.0.1", "target": 5432, "published": "5432"}],
    }
    service.update(overrides)
    return {key: value for key, value in service.items() if value is not None}


def rules_reported(**overrides):
    findings = lint({"services": {"db": compliant_service(**overrides)}})
    return [(finding.service, finding.rule) for finding in findings]


def test_lint_with_compliant_service_reports_nothing():
    assert rules_reported() == []


@pytest.mark.parametrize(
    "image",
    [
        "registry.example/db:17.2",
        "localhost:5000/db:v1.4.0",
        "store:RELEASE.2026-01-31T00-00-00Z",
        "registry.example/db@sha256:" + "a" * 64,
    ],
)
def test_lint_with_exact_image_reference_reports_nothing(image):
    assert rules_reported(image=image) == []


@pytest.mark.parametrize(
    "image",
    ["registry.example/db", "localhost:5000/db", "db:latest", "db:17", "db:pg17", "db:stable"],
)
def test_lint_with_untagged_latest_or_floating_image_reports_image_tag(image):
    assert rules_reported(image=image) == [("db", "image-tag")]


def test_lint_with_build_and_no_image_skips_image_tag():
    assert rules_reported(image=None, build={"context": "."}) == []


def test_lint_with_neither_image_nor_build_reports_image_tag():
    assert rules_reported(image=None) == [("db", "image-tag")]


def test_lint_with_missing_healthcheck_reports_healthcheck():
    assert rules_reported(healthcheck=None) == [("db", "healthcheck")]


@pytest.mark.parametrize("healthcheck", [{"disable": True}, {"test": ["NONE"]}])
def test_lint_with_disabled_healthcheck_reports_healthcheck(healthcheck):
    assert rules_reported(healthcheck=healthcheck) == [("db", "healthcheck")]


def one_shot_model(restart, condition):
    init = compliant_service(healthcheck=None, ports=None, restart=restart)
    app = compliant_service(depends_on={"init": {"condition": condition, "required": True}})
    return {"services": {"init": init, "app": app}}


def test_lint_with_awaited_one_shot_without_healthcheck_reports_nothing():
    assert lint(one_shot_model("no", "service_completed_successfully")) == []


def test_lint_with_one_shot_missing_restart_key_reports_nothing():
    assert lint(one_shot_model(None, "service_completed_successfully")) == []


def test_lint_with_restarting_service_awaited_for_completion_reports_healthcheck():
    findings = lint(one_shot_model("unless-stopped", "service_completed_successfully"))

    assert [(f.service, f.rule) for f in findings] == [("init", "healthcheck")]


def test_lint_with_one_shot_only_awaited_as_healthy_reports_healthcheck():
    findings = lint(one_shot_model("no", "service_healthy"))

    assert [(f.service, f.rule) for f in findings] == [("init", "healthcheck")]


def test_lint_with_labelled_one_shot_nothing_depends_on_reports_nothing():
    labels = {ONE_SHOT_LABEL: "true"}

    assert rules_reported(healthcheck=None, restart="no", labels=labels) == []


def test_lint_with_one_shot_label_on_restarting_service_reports_healthcheck():
    labels = {ONE_SHOT_LABEL: "true"}

    assert rules_reported(healthcheck=None, labels=labels) == [("db", "healthcheck")]


@pytest.mark.parametrize(
    "port",
    [
        {"mode": "ingress", "target": 5432, "published": "5432"},
        {"mode": "ingress", "host_ip": "0.0.0.0", "target": 5432, "published": "5432"},
        {"mode": "ingress", "target": 5432},
    ],
)
def test_lint_with_port_not_bound_to_loopback_reports_port_bind(port):
    assert rules_reported(ports=[port]) == [("db", "port-bind")]


def test_lint_with_no_published_port_reports_nothing():
    assert rules_reported(ports=None) == []


@pytest.mark.parametrize(
    "logging",
    [None, {"driver": "json-file"}, {"options": {"max-file": "3"}}],
)
def test_lint_with_unrotated_logging_reports_log_rotation(logging):
    assert rules_reported(logging=logging) == [("db", "log-rotation")]


def test_lint_with_self_rotating_log_driver_reports_nothing():
    assert rules_reported(logging={"driver": "local"}) == []


def test_lint_with_no_memory_limit_reports_memory_limit():
    assert rules_reported(mem_limit=None) == [("db", "memory-limit")]


def test_lint_with_deploy_memory_limit_reports_nothing():
    deploy = {"resources": {"limits": {"memory": "1073741824"}}}

    assert rules_reported(mem_limit=None, deploy=deploy) == []


def test_lint_with_gpu_reservation_but_no_memory_limit_reports_memory_limit():
    deploy = {"resources": {"reservations": {"devices": [{"capabilities": ["gpu"]}]}}}

    assert rules_reported(mem_limit=None, deploy=deploy) == [("db", "memory-limit")]


def run_main(monkeypatch, stdin_text):
    monkeypatch.setattr("sys.stdin", io.StringIO(stdin_text))
    return main()


def test_main_with_compliant_model_exits_zero(monkeypatch):
    model = {"services": {"db": compliant_service()}}

    assert run_main(monkeypatch, json.dumps(model)) == 0


def test_main_with_violation_exits_one_and_names_service_and_rule(monkeypatch, capsys):
    model = {"services": {"db": compliant_service(image="db:latest")}}

    exit_code = run_main(monkeypatch, json.dumps(model))

    assert exit_code == 1
    assert "db: image-tag: 'db:latest' uses latest" in capsys.readouterr().out


@pytest.mark.parametrize("stdin_text", ["services:\n  db: {}\n", "{}", '{"services": {}}', "[]"])
def test_main_with_input_that_is_not_a_compose_model_exits_two(monkeypatch, stdin_text):
    assert run_main(monkeypatch, stdin_text) == 2
