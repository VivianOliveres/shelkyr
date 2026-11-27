#!/usr/bin/env python3
"""compose lint: every service in the resolved Compose model follows the local-stack rules.

Reads the output of `docker compose config --format json` on stdin, so anchors, profiles and
variables are already resolved and no YAML parser is needed.

Findings, printed as `<service>: <rule>: <detail>`:

  image-tag     no tag, `latest`, or a floating tag (`17`, `pg17`, `stable`). An exact tag
                carries at least major.minor or a date; a `@sha256:` digest is also exact.
                A service that only has `build:` is not checked.
  healthcheck   no healthcheck, or a disabled one. A one-shot is exempt: `restart: "no"` and
                either another service waits for it with
                `condition: service_completed_successfully`, or it carries the label
                `compose-lint.one-shot: "true"`.
  port-bind     a published port whose host IP is not 127.0.0.1 (no host IP = every interface).
  log-rotation  no `logging`, or the json-file driver without `max-size`. Other drivers
                rotate by themselves or ship the logs elsewhere.
  memory-limit  neither `mem_limit` nor `deploy.resources.limits.memory`.

Run:  docker compose -f infra-local/docker-compose.yml --profile '*' config --format json \\
        | python pipelines/src/devtools/compose_lint.py
Exit 1 on any finding, 2 when stdin is not a Compose model.
"""

import json
import re
import sys
from typing import Any, NamedTuple

ONE_SHOT_LABEL = "compose-lint.one-shot"
LOOPBACK = "127.0.0.1"
COMPLETED = "service_completed_successfully"
# major.minor, or a date as 2026-01-31 or 20260131.
EXACT_TAG = re.compile(r"\d+\.\d+|\d{4}-\d{2}-\d{2}|\d{8}")

Service = dict[str, Any]


class Finding(NamedTuple):
    service: str
    rule: str
    detail: str

    def __str__(self) -> str:
        return f"{self.service}: {self.rule}: {self.detail}"


def image_tag_problem(image: str) -> str | None:
    if "@sha256:" in image:
        return None
    last_segment = image.rsplit("/", 1)[-1]  # a registry host may carry a `:port`
    if ":" not in last_segment:
        return f"'{image}' has no tag"
    tag = last_segment.split(":", 1)[1]
    if tag == "latest":
        return f"'{image}' uses latest"
    if not EXACT_TAG.search(tag):
        return f"'{image}' uses a floating tag"
    return None


def check_image(service: Service) -> list[tuple[str, str]]:
    image = service.get("image")
    if not image:
        return [] if service.get("build") else [("image-tag", "no image")]
    problem = image_tag_problem(image)
    return [("image-tag", problem)] if problem else []


def completed_dependencies(services: dict[str, Service]) -> set[str]:
    """Names some other service waits for with `service_completed_successfully`."""
    return {
        dependency
        for service in services.values()
        for dependency, spec in (service.get("depends_on") or {}).items()
        if spec.get("condition") == COMPLETED
    }


def is_one_shot(name: str, service: Service, awaited: set[str]) -> bool:
    if service.get("restart", "no") != "no":
        return False
    labelled = (service.get("labels") or {}).get(ONE_SHOT_LABEL) == "true"
    return labelled or name in awaited


def check_healthcheck(service: Service) -> list[tuple[str, str]]:
    healthcheck = service.get("healthcheck")
    if not healthcheck:
        return [("healthcheck", "no healthcheck")]
    if healthcheck.get("disable") or healthcheck.get("test") == ["NONE"]:
        return [("healthcheck", "healthcheck is disabled")]
    return []


def check_ports(service: Service) -> list[tuple[str, str]]:
    return [
        ("port-bind", f"port {port.get('published', port.get('target'))} is not bound to 127.0.0.1")
        for port in service.get("ports") or []
        if port.get("host_ip") != LOOPBACK
    ]


def check_logging(service: Service) -> list[tuple[str, str]]:
    logging = service.get("logging")
    if not logging:
        return [("log-rotation", "no logging block: the daemon default may never rotate")]
    is_json_file = logging.get("driver", "json-file") == "json-file"
    if is_json_file and not (logging.get("options") or {}).get("max-size"):
        return [("log-rotation", "json-file driver without max-size")]
    return []


def check_memory(service: Service) -> list[tuple[str, str]]:
    limits = ((service.get("deploy") or {}).get("resources") or {}).get("limits") or {}
    if service.get("mem_limit") or limits.get("memory"):
        return []
    return [("memory-limit", "no mem_limit and no deploy.resources.limits.memory")]


def lint(model: dict[str, Any]) -> list[Finding]:
    services: dict[str, Service] = model.get("services") or {}
    awaited = completed_dependencies(services)
    findings: list[Finding] = []
    for name, service in sorted(services.items()):
        problems = check_image(service) + check_ports(service)
        problems += check_logging(service) + check_memory(service)
        if not is_one_shot(name, service, awaited):
            problems += check_healthcheck(service)
        findings += [Finding(name, rule, detail) for rule, detail in problems]
    return findings


def main() -> int:
    try:
        model = json.load(sys.stdin)
    except json.JSONDecodeError as error:
        print(
            f"compose-lint: stdin is not JSON ({error}). Pipe in "
            "`docker compose config --format json`.",
            file=sys.stderr,
        )
        return 2
    if not isinstance(model, dict) or not model.get("services"):
        print("compose-lint: no services in the model: was a profile enabled?", file=sys.stderr)
        return 2
    findings = lint(model)
    for finding in findings:
        print(finding)
    if findings:
        print(f"compose-lint: {len(findings)} finding(s)", file=sys.stderr)
        return 1
    print(f"compose-lint: {len(model['services'])} service(s) OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
