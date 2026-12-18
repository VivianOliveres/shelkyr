"""The rules explainer (`explainer.rules`): each line of its rule table, the two splitters, the
ranking and the two designs on evidence as the calibration gives it (components of the closed
list, families of `explainer.families`, p and excess); then end to end on bronze rows of
production shape, through the evidence reader, where a row after the read limit must change
nothing."""

import tomllib
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from replayer_bronze import D04, REPO, at, container, log, write_bronze

import explainer.rules as rules_module
from explainer.calibration import P_ABNORMAL, Calibration, calibration_of, scoring_values
from explainer.families import COUNTERS_SCHEMA
from explainer.rules import (
    CPU,
    DEFAULT_REASONS,
    DISK_IO,
    DISK_SPACE,
    JVM_CPU,
    LATENCY,
    LOOKBACK,
    LOSS,
    MEMORY,
    OOM,
    ComponentEvidence,
    Design,
    DetectorEvidence,
    RulesExplainer,
    Source,
    candidate_pairs,
    component_evidence,
    detector_decisions,
    history_needed,
    ranked,
    reason_of,
    rule_levels,
)
from explainer.telemetry import APACHE_ACCESS, TIME, Telemetry
from ml.rule_features import DetectorRules
from scoring.root_cause import CANDIDATES, COMPONENTS, REASONS
from storage.datasets import build_frame
from storage.s3_client import S3Client

ABNORMAL = P_ABNORMAL  # at the level: abnormal
USUAL = 0.5


def evidence(component: str, rules: set[str] = frozenset(), **p: float) -> ComponentEvidence:
    return ComponentEvidence(component, frozenset(rules), p, {f: 1.0 for f in p})


# --- The rule table ------------------------------------------------------------------------


def test_reason_of_a_disk_rise_is_its_disk_first_whatever_else_decided():
    space = evidence("Tomcat03", {"disk_space_rise", "jvm_cpu_high", "cpu_high"})
    io = evidence("Mysql02", {"disk_io_rise", "memory_rise"})

    assert reason_of(space, False) == (DISK_SPACE, DISK_IO)
    assert reason_of(io, False) == (DISK_IO, DISK_SPACE)


def test_reason_of_a_jvm_cpu_load_is_jvm_cpu_without_heap_signs():
    assert reason_of(evidence("MG01", {"jvm_cpu_high"}, heap=USUAL), False) == (JVM_CPU, OOM)


@pytest.mark.parametrize(
    "signs",
    [
        {"rules": {"nonheap_rise"}},
        {"p": {"heap": ABNORMAL}},
        {"p": {"gc_log": ABNORMAL}},
        {"p": {"oom_log": ABNORMAL}},
    ],
)
def test_reason_of_a_jvm_cpu_load_with_a_heap_sign_is_an_oom(signs):
    found = evidence("IG01", {"jvm_cpu_high", *signs.get("rules", set())}, **signs.get("p", {}))

    assert reason_of(found, False) == (OOM, JVM_CPU)


def test_reason_of_a_jvm_cpu_load_with_a_heap_just_over_the_level_is_jvm_cpu():
    found = evidence("MG02", {"jvm_cpu_high"}, heap=np.nextafter(P_ABNORMAL, 1))

    assert reason_of(found, False) == (JVM_CPU, OOM)


def test_reason_of_a_nonheap_rise_alone_is_an_oom_then_memory():
    assert reason_of(evidence("MG02", {"nonheap_rise"}), False) == (OOM, MEMORY)


@pytest.mark.parametrize(
    ("component", "p", "expected"),
    [
        ("Tomcat02", {"gc_log": ABNORMAL}, (OOM, MEMORY)),
        ("Tomcat02", {"oom_log": ABNORMAL}, (OOM, MEMORY)),
        ("Tomcat02", {"gc_log": USUAL}, (MEMORY, OOM)),
        ("MG01", {"gc_log": ABNORMAL}, (MEMORY, OOM)),  # GC logs are the Tomcats'
        ("IG02", {}, (MEMORY, OOM)),
        ("Mysql02", {}, (MEMORY, CPU)),
        ("Redis01", {}, (MEMORY, CPU)),
    ],
)
def test_reason_of_a_memory_rise_is_memory_but_an_oom_on_a_tomcat_with_gc_or_oom_logs(
    component, p, expected
):
    assert reason_of(evidence(component, {"memory_rise"}, **p), False) == expected


@pytest.mark.parametrize(
    ("component", "rule", "expected"),
    [
        ("IG01", "user_cpu_high", (CPU, JVM_CPU)),
        ("MG02", "cpu_high", (CPU, JVM_CPU)),
        ("Tomcat04", "cpu_high", (CPU, MEMORY)),
        ("Redis02", "cpu_high", (CPU, MEMORY)),
        ("apache01", "cpu_high", (CPU, MEMORY)),
    ],
)
def test_reason_of_a_cpu_rule_is_cpu_then_jvm_cpu_on_a_jvm_with_a_load_series(
    component, rule, expected
):
    assert reason_of(evidence(component, {rule}), False) == expected


@pytest.mark.parametrize("rule", ["inbound_gap_high", "tier_share_low", "log_share_drop"])
def test_reason_of_a_network_rule_is_latency_or_loss_by_the_apache_errors(rule):
    found = evidence("Tomcat01", {rule})

    assert reason_of(found, False) == (LATENCY, LOSS)
    assert reason_of(found, True) == (LOSS, LATENCY)


@pytest.mark.parametrize(
    ("component", "family", "expected"),
    [
        ("MG01", "jvm_cpu", (JVM_CPU, OOM)),
        ("Tomcat01", "heap", (OOM, MEMORY)),
        ("Tomcat01", "gc_log", (OOM, MEMORY)),
        ("Tomcat01", "oom_log", (OOM, MEMORY)),
        ("MG02", "jvm_restart", (OOM, MEMORY)),
        ("Mysql01", "memory", (MEMORY, CPU)),
        ("IG01", "memory", (MEMORY, OOM)),
        ("Tomcat02", "disk_space", (DISK_SPACE, DISK_IO)),
        ("Mysql02", "disk_io", (DISK_IO, DISK_SPACE)),
        ("Tomcat03", "trace_gap", (LATENCY, LOSS)),
        ("MG01", "trace_share", (LATENCY, LOSS)),
        ("apache02", "log_share", (LATENCY, LOSS)),
        ("Redis02", "net_kpi", (LATENCY, LOSS)),
        ("Redis01", "app_kpi", DEFAULT_REASONS),
        ("Mysql01", "mysql_log", DEFAULT_REASONS),
        ("Tomcat04", "catalina_log", DEFAULT_REASONS),
        ("Tomcat04", "cpu", DEFAULT_REASONS),
    ],
)
def test_reason_of_a_component_without_rule_is_the_line_of_its_rarest_family(
    component, family, expected
):
    found = evidence(component, **{family: 0.002, "app_kpi": 0.3})

    assert reason_of(found, False) == expected


def test_reason_of_a_component_without_evidence_is_the_most_frequent_reason():
    assert reason_of(evidence("Redis01"), True) == DEFAULT_REASONS == (CPU, MEMORY)


def test_reason_of_a_heap_sign_turns_the_rarest_jvm_cpu_family_into_an_oom():
    found = evidence("MG02", jvm_cpu=0.002, heap=0.004)

    assert reason_of(found, False) == (OOM, JVM_CPU)


def test_rarest_family_is_the_lowest_p_then_the_largest_excess_then_the_name():
    tied = ComponentEvidence(
        "Tomcat01",
        p={"memory": 0.01, "disk_io": 0.01, "cpu": 0.01},
        excess={"memory": 3.0, "disk_io": 5.0, "cpu": 5.0},
    )

    assert tied.top_family == "cpu"
    assert evidence("Tomcat01", memory=0.002, cpu=0.01).top_family == "memory"


# --- The ranking and the candidates --------------------------------------------------------


def test_ranked_puts_rules_first_then_the_lowest_p_the_largest_excess_and_the_name():
    with_rule = ComponentEvidence("Tomcat04", frozenset({"cpu_high"}), {"cpu": 0.9}, {})
    rare = ComponentEvidence("MG01", p={"heap": 0.002}, excess={"heap": 2.0})
    rarer_excess = ComponentEvidence("MG02", p={"heap": 0.002}, excess={"heap": 9.0})
    tie_a = ComponentEvidence("IG01", p={"cpu": 0.5}, excess={"cpu": 1.0})
    tie_b = ComponentEvidence("IG02", p={"cpu": 0.5}, excess={"cpu": 1.0})

    order = ranked([tie_b, rare, tie_a, rarer_excess, with_rule])

    assert [e.component for e in order] == ["Tomcat04", "MG02", "MG01", "IG01", "IG02"]


def all_components(**given: ComponentEvidence) -> list[ComponentEvidence]:
    return [given.get(c, ComponentEvidence(c)) for c in COMPONENTS]


def test_candidate_pairs_d1_give_the_first_component_twice_then_the_second():
    first = evidence("Tomcat02", {"memory_rise"})
    second = evidence("Mysql02", disk_io=0.002)

    pairs = candidate_pairs(all_components(Tomcat02=first, Mysql02=second), False, Design.D1)

    assert pairs == [("Tomcat02", MEMORY), ("Tomcat02", OOM), ("Mysql02", DISK_IO)]


def test_candidate_pairs_d2_give_the_first_three_components_with_their_likeliest():
    given = {
        "Tomcat02": evidence("Tomcat02", {"memory_rise"}),
        "Mysql02": evidence("Mysql02", disk_io=0.002),
        "MG01": evidence("MG01", trace_gap=0.004),
    }

    pairs = candidate_pairs(all_components(**given), True, Design.D2)

    assert pairs == [("Tomcat02", MEMORY), ("Mysql02", DISK_IO), ("MG01", LOSS)]
    assert len(pairs) == CANDIDATES


def judged(rows: list[tuple[str, str, float]]) -> pl.DataFrame:
    return pl.DataFrame(
        [(c, f, 1.0, p, 2.0) for c, f, p in rows],
        schema={
            "component": pl.String,
            "family": pl.String,
            "score": pl.Float64,
            "p": pl.Float64,
            "excess": pl.Float64,
        },
        orient="row",
    )


def test_component_evidence_keeps_cause_families_and_reads_the_apache_errors_as_the_splitter():
    rows = [
        ("apache02", "log_errors", ABNORMAL),
        ("Tomcat01", "cpu", 0.2),
        ("dockerA1", "cpu", 0.002),  # off the closed list
    ]

    found, apache_errors = component_evidence(judged(rows), {"MG01": frozenset({"cpu_high"})})

    by_name = {e.component: e for e in found}
    assert [e.component for e in found] == list(COMPONENTS)
    assert apache_errors
    assert by_name["apache02"].p == {}  # a symptom never ranks its component
    assert by_name["Tomcat01"].p == {"cpu": 0.2}
    assert by_name["MG01"].rules == {"cpu_high"}


def test_component_evidence_with_apache_errors_over_the_level_is_no_splitter():
    _found, apache_errors = component_evidence(
        judged([("apache01", "log_errors", np.nextafter(P_ABNORMAL, 1))]), {}
    )

    assert not apache_errors


def test_the_reasons_of_the_table_are_the_closed_list():
    assert {CPU, MEMORY, DISK_IO, DISK_SPACE, JVM_CPU, OOM, LATENCY, LOSS} == set(REASONS)


# --- End to end ---------------------------------------------------------------------------

FS = "OSLinux-OSLinux_FILESYSTEM_-tomcat_FSCapacity"
T = at(4, 12)  # the trigger
WAIT = timedelta(seconds=300)


def v4_rules() -> DetectorRules:
    text = (REPO / "experiments" / "rule-levels-v4.toml").read_text(encoding="utf-8")
    return DetectorRules.of_section(tomllib.loads(text)["detector"])


def detector(rules: DetectorRules | None = None) -> DetectorEvidence:
    rows = [
        (
            "Tomcat01",
            "OSLinux-CPU_CPU_CPUCpuUtil",
            "rule_level.v1",
            {"rule": "cpu_high", "level": 80.0, "quantile": 0.999, "points": 100},
        )
    ]
    return DetectorEvidence(
        "rule-levels-v4", "0123456789abcdef", rules or v4_rules(), rule_levels(rows), (D04,)
    )


def a_calibration(controls: dict[tuple[str, str, int], list[float]]) -> Calibration:
    return Calibration(
        "cal-v1",
        (D04,),
        {k: np.array(sorted(v)) for k, v in controls.items()},
        pl.DataFrame(schema=COUNTERS_SCHEMA),
    )


def fs_rows(component: str, values: list[tuple[float, float]]) -> list[dict]:
    """`component`'s disk space at (seconds after T, value)."""
    return [
        {**container(T + timedelta(seconds=s), FS), "cmdb_id": component, "value": v}
        for s, v in values
    ]


def flat_hour(component: str) -> list[tuple[float, float]]:
    """A disk at 40 % each minute of the hour before T."""
    return [(-60 * m, 40.0) for m in range(60, 0, -1)]


def telemetry(rows: list[dict], end) -> Telemetry:
    return Telemetry(
        T - LOOKBACK,
        end,
        build_frame("bronze_bank_metric_container", rows),
        build_frame("bronze_bank_trace_span", []),
        build_frame("bronze_bank_log_service", []),
    )


CONTROLS = {
    ("Tomcat02", "disk_space", 300): [0.0] * 99,
    ("Tomcat03", "disk_space", 300): [0.0] * 99,
}


def test_explain_read_names_the_component_of_a_disk_space_rise_with_its_reason():
    rows = fs_rows("Tomcat03", [*flat_hour("Tomcat03"), (60, 47.0)])
    explainer = RulesExplainer(None, a_calibration(CONTROLS), detector())  # type: ignore[arg-type]

    found = explainer.explain_read(telemetry(rows, T + WAIT), T)

    assert [(c.component, c.reason) for c in found] == [
        ("Tomcat03", DISK_SPACE),
        ("Tomcat03", DISK_IO),
        ("IG01", CPU),
    ]
    assert {c.time for c in found} == {T}


def test_explain_read_of_the_families_source_ranks_by_the_calibrated_family_alone():
    # A rise of 2 points: no rule decides; the family is still rarer than every control.
    rows = fs_rows("Tomcat02", [*flat_hour("Tomcat02"), (60, 42.0)])
    for source in Source:
        explainer = RulesExplainer(
            None,
            a_calibration(CONTROLS),
            detector(),
            source,  # type: ignore[arg-type]
            Design.D2,
        )

        found = explainer.explain_read(telemetry(rows, T + WAIT), T)

        assert (found[0].component, found[0].reason) == ("Tomcat02", DISK_SPACE)


def test_explain_reads_nothing_after_the_read_limit(tmp_path):
    # A disk space rise on Tomcat02 1 ms after the limit: read, it would be the first candidate.
    s3 = S3Client.for_directory(tmp_path)
    late = T + WAIT + timedelta(milliseconds=1)
    rows = fs_rows("Tomcat02", flat_hour("Tomcat02")) + [
        {**container(late, FS), "cmdb_id": "Tomcat02", "value": 90.0}
    ]
    write_bronze(s3, "metric_container", D04, rows)
    write_bronze(s3, "trace_span", D04, [])
    write_bronze(s3, "log_service", D04, [])
    explainer = RulesExplainer(
        s3, a_calibration({**CONTROLS, ("Tomcat02", "disk_space", 301): [0.0]}), detector()
    )

    at_limit = explainer.explain(T, T + WAIT)
    past_limit = explainer.explain(T, late - timedelta(milliseconds=1) + timedelta(seconds=1))

    assert at_limit[0].component != "Tomcat02"
    assert (past_limit[0].component, past_limit[0].reason) == ("Tomcat02", DISK_SPACE)


def test_explain_read_at_a_wait_not_calibrated_raises():
    explainer = RulesExplainer(None, a_calibration(CONTROLS), detector())  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Wait 600 s"):
        explainer.explain_read(telemetry([], T + timedelta(seconds=600)), T)


def test_detector_decisions_hold_the_table_the_rises_and_the_log_share_drop():
    rows = fs_rows("Tomcat03", [(0, 40.0), (60, 47.0)]) + [
        {**container(T + timedelta(minutes=m), "OSLinux-CPU_CPU_CPUCpuUtil"), "value": 95.0}
        for m in range(3)
    ]

    found = detector_decisions(telemetry(rows, T + WAIT), detector().levels, v4_rules())

    assert sorted(set(found.select("rule", "component").rows())) == [
        ("cpu_high", "Tomcat01"),
        ("disk_space_rise", "Tomcat03"),
    ]


def test_history_needed_is_the_longest_history_after_the_trigger_lead():
    rules = v4_rules()

    # The reference hour and the 60-minute restart silence, after the 1-minute lead.
    assert history_needed(rules) == timedelta(minutes=61)
    assert history_needed(
        DetectorRules(rules.normal_state, rules.settings.__class__(), (), None)
    ) == timedelta(minutes=61)


def test_rules_explainer_with_a_history_longer_than_the_lookback_raises():
    rules = v4_rules()
    long_silence = rules.settings.__class__(restart_silence_minutes=180)
    longer = DetectorRules(rules.normal_state, long_silence, rules.rises, rules.log_share_drop)

    with pytest.raises(ValueError, match="Lookback"):
        RulesExplainer(None, a_calibration(CONTROLS), detector(longer))  # type: ignore[arg-type]


def test_rules_explainer_params_name_its_variant_normal_states_and_hand_values():
    rows = [
        (
            "Tomcat01",
            "cpu@300s",
            "family_controls.v1",
            {
                "family": "cpu",
                "wait_s": 300,
                "scores": [1.0],
                "scoring": __import__("explainer.calibration").calibration.scoring_values(),
            },
        )
    ]
    calibration = calibration_of("cal-v1", [date(2021, 3, 5)], rows)
    explainer = RulesExplainer(None, calibration, detector(), Source.FAMILIES, Design.D2)  # type: ignore[arg-type]

    params = explainer.params()

    assert params["explainer.name"] == "rules-v1"
    assert (params["explainer.source"], params["explainer.design"]) == ("families", "D2")
    assert params["explainer.calibration_version"] == "cal-v1"
    assert params["explainer.rule_levels_version"] == "rule-levels-train-v4"
    assert params["explainer.detector_experiment_id"] == "0123456789abcdef"
    assert params["explainer.fitted_on_days"] == "2021-03-04,2021-03-05"
    assert params["explainer.hand.p_abnormal"] == P_ABNORMAL
    assert explainer.title == "rules-v1 families D2"
    assert "cal-v1" in explainer.describe() and "rule decisions" not in explainer.describe()


def test_component_evidence_reads_errors_of_the_apaches_only_as_the_splitter():
    _found, apache_errors = component_evidence(judged([("Tomcat01", "log_errors", 0.001)]), {})

    assert not apache_errors


def test_explain_read_counts_no_rule_that_decided_before_the_trigger_lead():
    # A rise at T - 61 s: before (T - 60 s, R]; the family's window starts after it too.
    rows = fs_rows("Tomcat03", [*flat_hour("Tomcat03")[:-1], (-61, 47.0)])
    explainer = RulesExplainer(None, a_calibration(CONTROLS), detector())  # type: ignore[arg-type]

    found = explainer.explain_read(telemetry(rows, T + WAIT), T)

    assert found[0].component != "Tomcat03"


def test_explain_read_counts_no_evidence_stamped_after_the_read_limit():
    # What a reading of the last, partial minute is: stamped after the limit. Given rows past
    # the end of the telemetry, the explainer reads none of them.
    rows = fs_rows("Tomcat03", [*flat_hour("Tomcat03"), (60, 40.0), (300.001, 90.0)])
    explainer = RulesExplainer(None, a_calibration(CONTROLS), detector())  # type: ignore[arg-type]

    found = explainer.explain_read(telemetry(rows, T + WAIT), T)

    assert found[0].component != "Tomcat03"


# --- Added after reading the mutation report -----------------------------------------------


def test_candidate_pairs_d1_split_the_network_reasons_of_both_components_by_the_apache_errors():
    given = {
        "Tomcat01": evidence("Tomcat01", {"inbound_gap_high"}),
        "MG01": evidence("MG01", trace_share=0.002),
    }

    pairs = candidate_pairs(all_components(**given), True, Design.D1)

    assert pairs == [("Tomcat01", LOSS), ("Tomcat01", LATENCY), ("MG01", LOSS)]


def test_component_evidence_keeps_the_splitter_once_one_apache_errors_is_abnormal():
    rows = [("apache01", "log_errors", ABNORMAL), ("apache02", "log_errors", 0.5)]

    _found, apache_errors = component_evidence(judged(rows), {})

    assert apache_errors


def test_component_evidence_keeps_the_excess_of_each_cause_family():
    found, _ = component_evidence(judged([("Tomcat01", "cpu", 0.2)]), {})

    assert next(e for e in found if e.component == "Tomcat01").excess == {"cpu": 2.0}


def test_history_needed_counts_the_log_share_drop_prior_with_its_readings():
    rules = v4_rules()
    drop = rules.log_share_drop
    assert drop is not None
    long_prior = DetectorRules(
        rules.normal_state,
        rules.settings,
        rules.rises,
        drop.__class__(**{**drop.__dict__, "prior_minutes": 100}),
    )

    assert history_needed(long_prior) == timedelta(minutes=1 + 100 + drop.hold_readings)


def test_rules_explainer_with_a_history_exactly_the_lookback_is_built():
    rules = v4_rules()
    silence = rules.settings.__class__(restart_silence_minutes=119)  # + the 1-minute lead
    exact = DetectorRules(rules.normal_state, silence, rules.rises, rules.log_share_drop)

    assert history_needed(exact) == LOOKBACK
    RulesExplainer(None, a_calibration(CONTROLS), detector(exact))  # type: ignore[arg-type]


def rise_at(component: str, seconds: float) -> list[dict]:
    """A disk space rise of 7 points on `component`, decided `seconds` after T."""
    return fs_rows(component, [(seconds - 60, 40.0), (seconds, 47.0)])


@pytest.mark.parametrize(
    ("seconds", "counted"),
    [(-60, False), (-59.999, True), (-30, True), (300, True), (300.001, False)],
)
def test_explain_read_counts_a_rule_decided_after_the_lead_up_to_the_read_limit_included(
    seconds, counted
):
    explainer = RulesExplainer(None, a_calibration(CONTROLS), detector())  # type: ignore[arg-type]
    telemetry_ = telemetry(rise_at("Tomcat04", seconds), T + WAIT)

    fired = explainer._fired(telemetry_, T)

    assert ("disk_space_rise" in fired.get("Tomcat04", frozenset())) is counted


def test_fired_gives_each_component_its_own_rules_and_none_for_the_families_source():
    rows = (
        rise_at("Tomcat04", 60)
        + rise_at("Mysql01", 120)
        + [
            {**container(T + timedelta(minutes=m), "OSLinux-CPU_CPU_CPUCpuUtil"), "value": 95.0}
            for m in range(3)
        ]
    )
    rules = RulesExplainer(None, a_calibration(CONTROLS), detector())  # type: ignore[arg-type]
    families = RulesExplainer(None, a_calibration(CONTROLS), detector(), Source.FAMILIES)  # type: ignore[arg-type]

    assert rules._fired(telemetry(rows, T + WAIT), T) == {
        "Tomcat04": {"disk_space_rise"},
        "Mysql01": {"disk_space_rise"},
        "Tomcat01": {"cpu_high"},
    }
    assert families._fired(telemetry(rows, T + WAIT), T) == {}


MEMORY_KPI = "OSLinux-OSLinux_MEMORY_MEMORY_NoCacheMemPerc"


@pytest.mark.parametrize("restarted", [False, True])
def test_detector_decisions_silence_a_memory_rise_after_a_restart_of_its_component(restarted):
    uptime = "JVM-Operating System_7779_JVM_JVM_Uptime"
    restart = [
        {**container(T - timedelta(minutes=m), uptime), "value": v}
        for m, v in ((3, 5000.0), (2, 10.0))
    ]
    memory = [
        {**container(T + timedelta(minutes=m), MEMORY_KPI), "value": v}
        for m, v in ((-1, 40.0), (1, 60.0))
    ]
    levels = pl.concat(
        [
            detector().levels,
            pl.DataFrame({"component": ["Tomcat01"], "series": [MEMORY_KPI], "level": [5.0]}),
        ]
    )

    found = detector_decisions(
        telemetry((restart if restarted else []) + memory, T + WAIT), levels, v4_rules()
    )

    assert ("memory_rise" in found["rule"].to_list()) is not restarted


def test_detector_decisions_hold_the_log_share_drop_decisions(monkeypatch):
    rules = v4_rules()
    seen = []
    decided = pl.DataFrame(
        {"rule": ["log_share_drop"], "component": ["apache01"], "at": [T]},
        schema={"rule": pl.String, "component": pl.String, "at": TIME},
    )

    def drop_decisions(readings, drop):
        seen.append(drop)
        return decided.with_columns(pl.lit(1.0).alias("share"))

    monkeypatch.setattr(rules_module, "log_share_decisions", drop_decisions)

    found = detector_decisions(telemetry([], T + WAIT), detector().levels, rules)

    assert seen == [rules.log_share_drop]
    assert found.rows() == decided.rows()


def test_explain_read_d2_names_three_components_each_with_its_likeliest_reason():
    # Two disk space rises: D2 names both components, then the first of the others.
    rows = rise_at("Tomcat04", 60) + rise_at("Mysql01", 120)
    calibration = a_calibration(CONTROLS)
    explainer = RulesExplainer(None, calibration, detector(), Source.RULES, Design.D2)  # type: ignore[arg-type]
    telemetry_ = telemetry(rows, T + WAIT)

    found = explainer.explain_read(telemetry_, T)

    assert [(c.component, c.reason) for c in found] == [
        ("Mysql01", DISK_SPACE),
        ("Tomcat04", DISK_SPACE),
        ("IG01", CPU),
    ]


def test_rules_explainer_params_record_the_days_the_detector_lookback_and_telemetry():
    rows = [
        (
            "Tomcat01",
            "cpu@300s",
            "family_controls.v1",
            {"family": "cpu", "wait_s": 300, "scores": [1.0], "scoring": scoring_values()},
        )
    ]
    calibration = calibration_of("cal-v1", [date(2021, 3, 5)], rows)
    explainer = RulesExplainer(None, calibration, detector())  # type: ignore[arg-type]

    params = explainer.params()

    assert params["explainer.calibration_days"] == "2021-03-05"
    assert params["explainer.detector_experiment"] == "rule-levels-v4"
    assert params["explainer.rule_levels_days"] == "2021-03-04"
    assert params["explainer.lookback_s"] == 7200.0
    assert params["explainer.reads_telemetry"] is True


def test_rules_explainer_describe_names_the_rules_of_the_rules_source_and_the_lookback():
    described = RulesExplainer(None, a_calibration(CONTROLS), detector()).describe()  # type: ignore[arg-type]

    assert described == (
        "Explainer rules-v1, source rules, design D1: the rule decisions of rule-levels-v4 "
        "(rule-levels-train-v4) then the cause families calibrated by cal-v1 (fitted on "
        "2021-03-04); reads the telemetry from 120 min before the trigger to its read limit"
    )


APACHE_502 = '10.0.0.1 "POST /api HTTP/1.1" 502 253 "-" "k6/0.29.0 (api_url 65428 0'


@pytest.mark.parametrize(("errors", "expected"), [(0, (LATENCY, LOSS)), (5, (LOSS, LATENCY))])
def test_explain_read_splits_a_network_rule_by_the_apache_errors_of_the_window(
    errors, expected, monkeypatch
):
    lines = [
        {
            **log(T + timedelta(seconds=30), f"e{i}"),
            "cmdb_id": "apache02",
            "log_name": APACHE_ACCESS,
            "value": APACHE_502,
        }
        for i in range(errors)
    ]
    telemetry_ = Telemetry(
        T - LOOKBACK,
        T + WAIT,
        build_frame("bronze_bank_metric_container", []),
        build_frame("bronze_bank_trace_span", []),
        build_frame("bronze_bank_log_service", lines),
    )
    controls = {("apache02", "log_errors", 300): [0.0] * 99}
    explainer = RulesExplainer(None, a_calibration(controls), detector())  # type: ignore[arg-type]
    monkeypatch.setattr(
        RulesExplainer, "_fired", lambda self, t, at: {"Tomcat04": frozenset({"inbound_gap_high"})}
    )

    found = explainer.explain_read(telemetry_, T)

    assert [(c.component, c.reason) for c in found][:2] == [("Tomcat04", r) for r in expected]


# --- The log count drop of the frozen detector ----------------------------------------------


def apache_lines(minutes: range, lines: int, components=("apache01", "apache02")) -> list[dict]:
    """Access-log lines of `components`, `lines` a minute from T - 30 min on."""
    return [
        {
            **log(T - timedelta(minutes=30 - m, seconds=-1, milliseconds=-100 * i), f"{c}-{m}-{i}"),
            "cmdb_id": c,
            "log_name": APACHE_ACCESS,
        }
        for m in minutes
        for c in components
        for i in range(lines)
    ]


def test_detector_decisions_hold_the_log_count_drop_of_the_frozen_detector():
    # 30 minutes of 120 lines a minute, then apache01 silent from T on: decided at the end of
    # its first silent minute.
    logs = apache_lines(range(30), 120) + apache_lines(range(30, 36), 120, ("apache02",))
    telemetry_ = Telemetry(
        T - timedelta(minutes=30),
        T + WAIT,
        build_frame("bronze_bank_metric_container", []),
        build_frame("bronze_bank_trace_span", []),
        build_frame("bronze_bank_log_service", logs),
    )

    found = detector_decisions(telemetry_, detector().levels, v4_rules())

    drops = found.filter(pl.col("rule") == "log_count_drop")
    assert drops.select("component", "at").rows()[0] == ("apache01", T + timedelta(minutes=1))
    assert set(drops["component"]) == {"apache01"}


def test_history_needed_counts_the_log_count_drop_window_and_its_minute():
    rules = v4_rules()
    count = rules.log_count_drop
    assert count is not None
    longer = DetectorRules(
        rules.normal_state,
        rules.settings,
        rules.rises,
        rules.log_share_drop,
        count.__class__(**{**count.__dict__, "window_minutes": 100, "min_points": 10}),
    )

    assert history_needed(longer) == timedelta(minutes=1 + 100 + 1)


def test_reason_of_a_log_count_drop_is_the_network_line():
    found = evidence("apache01", {"log_count_drop"})

    assert reason_of(found, False) == (LATENCY, LOSS)
    assert reason_of(found, True) == (LOSS, LATENCY)


def test_rule_reasons_name_each_rule_the_frozen_detector_decides_once():
    from ml.rule_features import LOG_COUNT_DROP, LOG_SHARE_DROP, RULES

    rules = v4_rules()
    decided = {rule.name for rule in RULES} | {rise.name for rise in rules.rises}
    decided |= {LOG_SHARE_DROP, LOG_COUNT_DROP}
    named = [name for names, _rule in rules_module.RULE_REASONS for name in names]

    assert sorted(named) == sorted(decided)


def test_jvm_cpu_types_are_those_of_the_jvm_cpu_rule():
    from ml.rule_features import RULE_BY_NAME

    assert rules_module.JVM_CPU_TYPES == RULE_BY_NAME["jvm_cpu_high"].types


def test_the_reader_keeps_every_log_the_frozen_rules_read():
    from explainer.telemetry import LOG_NAMES

    rules = v4_rules()
    count, share = rules.log_count_drop, rules.log_share_drop
    assert count is not None and count.gate is not None and share is not None

    assert {count.log_name, count.gate.log_name, share.log_name} <= set(LOG_NAMES)
