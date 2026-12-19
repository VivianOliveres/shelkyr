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
from replayer_bronze import D04, REPO, at, container, log, span, write_bronze

import explainer.rules as rules_module
from explainer.calibration import P_ABNORMAL, Calibration, calibration_of, scoring_values
from explainer.families import COUNTERS_SCHEMA
from explainer.rules import (
    CPU,
    DECIDED,
    DEFAULT_REASONS,
    DISK_IO,
    DISK_SPACE,
    JVM_CPU,
    LATENCY,
    LOOKBACK,
    LOSS,
    MEMORY,
    OOM,
    V1,
    V2,
    V3,
    VERSIONS,
    ComponentEvidence,
    Design,
    DetectorEvidence,
    Holding,
    LossSplit,
    RulesExplainer,
    Source,
    Version,
    candidate_pairs,
    component_evidence,
    decision_readings,
    detector_decisions,
    history_needed,
    holding,
    loss_signs,
    ranked,
    reason_of,
    rule_levels,
    rule_onset,
    slow_call_spreads,
    standing_rules,
)
from explainer.telemetry import APACHE_ACCESS, TIME, Telemetry
from ml.rule_features import READINGS_SCHEMA, DetectorRules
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

    pairs = candidate_pairs(all_components(Tomcat02=first, Mysql02=second), False, Design.D1, V1)

    assert pairs == [("Tomcat02", MEMORY), ("Tomcat02", OOM), ("Mysql02", DISK_IO)]


def test_candidate_pairs_d2_give_the_first_three_components_with_their_likeliest():
    given = {
        "Tomcat02": evidence("Tomcat02", {"memory_rise"}),
        "Mysql02": evidence("Mysql02", disk_io=0.002),
        "MG01": evidence("MG01", trace_gap=0.004),
    }

    pairs = candidate_pairs(all_components(**given), True, Design.D2, V1)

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

    found, apache_errors = component_evidence(judged(rows), {"MG01": frozenset({"cpu_high"})}, {})

    by_name = {e.component: e for e in found}
    assert [e.component for e in found] == list(COMPONENTS)
    assert apache_errors
    assert by_name["apache02"].p == {}  # a symptom never ranks its component
    assert by_name["Tomcat01"].p == {"cpu": 0.2}
    assert by_name["MG01"].rules == {"cpu_high"}


def test_component_evidence_with_apache_errors_over_the_level_is_no_splitter():
    _found, apache_errors = component_evidence(
        judged([("apache01", "log_errors", np.nextafter(P_ABNORMAL, 1))]), {}, {}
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
        "rule-levels-v4",
        "0123456789abcdef",
        rules or v4_rules(),
        rule_levels(rows),
        (D04,),
        timedelta(minutes=15),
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
    _found, apache_errors = component_evidence(judged([("Tomcat01", "log_errors", 0.001)]), {}, {})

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

    pairs = candidate_pairs(all_components(**given), True, Design.D1, V1)

    assert pairs == [("Tomcat01", LOSS), ("Tomcat01", LATENCY), ("MG01", LOSS)]


def test_component_evidence_keeps_the_splitter_once_one_apache_errors_is_abnormal():
    rows = [("apache01", "log_errors", ABNORMAL), ("apache02", "log_errors", 0.5)]

    _found, apache_errors = component_evidence(judged(rows), {}, {})

    assert apache_errors


def test_component_evidence_keeps_the_excess_of_each_cause_family():
    found, _ = component_evidence(judged([("Tomcat01", "cpu", 0.2)]), {}, {})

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
        {
            "rule": ["log_share_drop"],
            "component": ["apache01"],
            "series": ["log_share:apache_access_log"],
            "at": [T],
        },
        schema={"rule": pl.String, "component": pl.String, "series": pl.String, "at": TIME},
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


# --- rules-v2: the two changes, each against rules-v1 on the same evidence -----------------


def test_versions_are_v1_unchanged_and_v2_with_its_two_rules():
    # Every value of a version, written out: a later version cannot change rules-v2 silently.
    assert {name: VERSIONS[name] for name in ("rules-v1", "rules-v2")} == {
        "rules-v1": V1,
        "rules-v2": V2,
    }
    assert V1 == Version("rules-v1", None, None, tuning_in_view=False)
    assert V2 == Version(
        "rules-v2",
        timedelta(minutes=15),
        LossSplit(slow_gap_ms=1000.0, min_slow_calls=5, spread=3.0),
        tuning_in_view=True,
    )


def _v2_values() -> tuple[timedelta, LossSplit]:
    assert V2.standing_after is not None and V2.loss_split is not None
    return V2.standing_after, V2.loss_split


STANDING_AFTER, SPLIT = _v2_values()
SLOW_GAP_MS, MIN_SLOW_CALLS, LOSS_SPREAD = SPLIT.slow_gap_ms, SPLIT.min_slow_calls, SPLIT.spread


def decided(rows: list[tuple[str, str, float]]) -> pl.DataFrame:
    """Rule decisions (rule, component, minutes after T)."""
    return pl.DataFrame(
        [(r, c, T + timedelta(minutes=m)) for r, c, m in rows],
        schema={"rule": pl.String, "component": pl.String, "at": TIME},
        orient="row",
    )


QUIET = timedelta(minutes=15)


def test_standing_rules_name_a_rule_whose_run_started_over_the_standing_age_before_the_trigger():
    rows = [
        # Raised every 2 minutes since T - 40: one run, started 40 minutes before.
        *(("tier_share_low", "Tomcat02", m) for m in range(-40, 3, 2)),
        ("inbound_gap_high", "Tomcat02", 1),  # a fresh rule of the same component
        ("inbound_gap_high", "Tomcat01", 2),
        ("cpu_high", "MG01", -14),  # started 14 minutes before: under the standing age
        ("cpu_high", "MG01", -1),
        ("cpu_high", "MG01", 1),
        ("memory_rise", "IG01", -30),  # nothing in the window: not a rule that decided
        # Raised until 2 minutes before, then 1 ms after the read limit: none in the window.
        *(("cpu_high", "IG02", m) for m in range(-30, -1, 2)),
        ("cpu_high", "IG02", 5 + 1 / 60_000),
    ]

    found = standing_rules(decided(rows), (T, T + WAIT), QUIET, STANDING_AFTER)

    assert found == {("Tomcat02", "tier_share_low")}


@pytest.mark.parametrize(
    ("before", "standing"),
    [
        # An onset at the standing age before the trigger is not over it; 1 ms earlier is.
        ([-15.0, -5.0], False),
        ([-15.0 - 1 / 60_000, -5.0], True),
        # Gaps under the quiet period chain one run; a gap of the quiet period starts another,
        # as the detector opens a new episode (`service-anomaly-detector/src/grouping.rs`).
        ([-20.0, -5.0 - 1 / 60_000], True),
        ([-20.0, -5.0], False),
    ],
)
def test_standing_rules_chain_a_run_up_to_the_quiet_period_and_judge_its_onset(before, standing):
    rows = [*(("cpu_high", "MG01", m) for m in before), ("cpu_high", "MG01", 1)]

    found = standing_rules(decided(rows), (T, T + WAIT), QUIET, STANDING_AFTER)

    assert (("MG01", "cpu_high") in found) is standing


def test_standing_rules_read_the_decisions_in_any_order():
    rows = [*(("tier_share_low", "Tomcat02", m) for m in range(-40, 3, 2))]
    rows += [("cpu_high", "MG01", -30), ("cpu_high", "MG01", 1)]  # 31 minutes apart: fresh

    found = standing_rules(decided(rows[::-1]), (T, T + WAIT), QUIET, STANDING_AFTER)

    assert found == {("Tomcat02", "tier_share_low")}


def test_standing_rules_read_the_window_after_the_lead_up_to_the_read_limit_included():
    rows = [
        # A standing run whose last decision is at the lead: not in the window.
        *(("memory_rise", "Redis01", m) for m in range(-40, -1, 2)),
        ("memory_rise", "Redis01", -1),
        # A standing run whose one decision in the window is at the read limit: in it.
        *(("memory_rise", "Redis02", m) for m in range(-40, -1, 2)),
        ("memory_rise", "Redis02", WAIT.total_seconds() / 60),
    ]

    found = standing_rules(decided(rows), (T, T + WAIT), QUIET, STANDING_AFTER)

    assert found == {("Redis02", "memory_rise")}


def test_fired_of_v2_drops_a_standing_rule_and_v1_keeps_it(monkeypatch):
    rows = [*(("tier_share_low", "Tomcat02", m) for m in range(-40, 3, 2))]
    rows.append(("inbound_gap_high", "Tomcat01", 2))
    # Decided 40 minutes before, then quiet for longer than the detector's quiet period: fresh.
    rows += [("inbound_gap_high", "Tomcat03", -40), ("inbound_gap_high", "Tomcat03", 2)]
    # Started 20 minutes before, chained by gaps of 14 and 7 minutes: standing.
    rows += [("cpu_high", "Tomcat04", m) for m in (-20, -6, 1)]
    monkeypatch.setattr(rules_module, "detector_decisions", lambda t, levels, rules: decided(rows))
    v1 = RulesExplainer(None, a_calibration(CONTROLS), detector())  # type: ignore[arg-type]
    v2 = RulesExplainer(None, a_calibration(CONTROLS), detector(), version=V2)  # type: ignore[arg-type]

    assert v1._fired(telemetry([], T + WAIT), T) == {
        "Tomcat02": {"tier_share_low"},
        "Tomcat01": {"inbound_gap_high"},
        "Tomcat03": {"inbound_gap_high"},
        "Tomcat04": {"cpu_high"},
    }
    assert v2._fired(telemetry([], T + WAIT), T) == {
        "Tomcat01": {"inbound_gap_high"},
        "Tomcat03": {"inbound_gap_high"},
    }


STANDING_ON_TOMCAT02 = [*(("tier_share_low", "Tomcat02", m) for m in range(-40, 3, 2))]


def test_explain_read_of_v2_ranks_a_standing_rule_below_a_component_of_its_families(monkeypatch):
    # A rise of 2 points on Tomcat03: no rule; its family rarer than every control.
    rows = fs_rows("Tomcat03", [*flat_hour("Tomcat03"), (60, 42.0)])
    monkeypatch.setattr(
        rules_module, "detector_decisions", lambda t, levels, r: decided(STANDING_ON_TOMCAT02)
    )
    found = {
        version.name: RulesExplainer(
            None,
            a_calibration(CONTROLS),
            detector(),
            version=version,  # type: ignore[arg-type]
        ).explain_read(telemetry(rows, T + WAIT), T)[0]
        for version in (V1, V2)
    }

    assert (found["rules-v1"].component, found["rules-v1"].reason) == ("Tomcat02", LATENCY)
    assert (found["rules-v2"].component, found["rules-v2"].reason) == ("Tomcat03", DISK_SPACE)


def test_explain_read_of_v2_still_nominates_a_standing_component_by_its_families(monkeypatch):
    rows = fs_rows("Tomcat02", [*flat_hour("Tomcat02"), (60, 42.0)])
    monkeypatch.setattr(
        rules_module, "detector_decisions", lambda t, levels, r: decided(STANDING_ON_TOMCAT02)
    )
    explainer = RulesExplainer(None, a_calibration(CONTROLS), detector(), version=V2)  # type: ignore[arg-type]

    found = explainer.explain_read(telemetry(rows, T + WAIT), T)

    # Named by its disk space family, not by the network line of the standing rule.
    assert (found[0].component, found[0].reason) == ("Tomcat02", DISK_SPACE)


def a_call_to(callee: str, n: int, seconds: float, gap: float) -> list[dict]:
    """A client span of Tomcat01 and the server span of `callee` it parents, both ending
    `seconds` after T, the client `gap` ms longer."""
    end = T + timedelta(seconds=seconds)
    client = {**span(end, f"c{n}", int(100 + gap)), "parent_id": f"{n}0"}
    server = {**span(end, f"{n}1", 100), "cmdb_id": callee, "parent_id": f"c{n}"}
    return [client, server]


def calls_to(callee: str, gaps: list[float], seconds: float = 60.0, first: int = 1) -> list[dict]:
    return [
        row for i, gap in enumerate(gaps) for row in a_call_to(callee, first + i, seconds + i, gap)
    ]


def test_slow_call_spreads_give_q90_over_q10_of_the_slow_calls_of_each_callee():
    rows = (
        calls_to("MG01", [1500, 3000, 6000, 12000, 24000])
        # Not slow, the 1 s included; two of them, or the q10 of seven would not show one.
        + calls_to("MG01", [2, 3, SLOW_GAP_MS, SLOW_GAP_MS], first=10)
        + calls_to("Tomcat04", [13000, 13100, 13200, 13300, 13400], first=20)
        + calls_to("Tomcat03", [5000] * (MIN_SLOW_CALLS - 1), first=30)  # too few
        + calls_to("Mysql01", [5000, 9000, 20000, 40000, 80000], first=40)  # not a callee type
    )

    found = slow_call_spreads(spans_of(rows), T, T + WAIT, SPLIT)

    assert found.keys() == {"MG01", "Tomcat04"}
    assert found["MG01"] == pytest.approx(24000 / 1500)
    assert found["Tomcat04"] == pytest.approx(13400 / 13000)


def test_slow_call_spreads_read_calls_after_the_trigger_lead_up_to_the_read_limit():
    # Four slow calls inside the window, others on each bound: those at the lead are not
    # inside, the one at the read limit is. Two at the lead and two after the limit: read, each
    # pair would lower the q10 of the calls.
    inside = calls_to("MG01", [2000, 2000, 2000, 2000], seconds=10)
    at_lead = a_call_to("MG01", 10, -60, 1500) + a_call_to("MG01", 13, -60, 1500)
    at_limit = a_call_to("MG01", 11, WAIT.total_seconds(), 40000)
    late = WAIT.total_seconds() + 0.001
    after = a_call_to("MG01", 12, late, 1200) + a_call_to("MG01", 14, late, 1200)

    found = slow_call_spreads(spans_of(inside + at_lead + at_limit + after), T, T + WAIT, SPLIT)

    assert found == {"MG01": pytest.approx(40000 / 2000)}


def spans_of(rows: list[dict]) -> pl.DataFrame:
    return build_frame("bronze_bank_trace_span", rows)


@pytest.mark.parametrize(
    ("spread", "apache_errors", "v1", "v2"),
    [
        (None, True, True, True),  # no slow calls: the Apache errors, as in v1
        (None, False, False, False),
        (LOSS_SPREAD, False, False, True),  # at the level: a loss
        (float(np.nextafter(LOSS_SPREAD, 0)), True, True, False),  # tight slow calls: a delay
    ],
)
def test_loss_signs_of_v2_are_the_slow_call_spread_else_the_apache_errors(
    spread, apache_errors, v1, v2
):
    found = ComponentEvidence("Tomcat01", frozenset({"inbound_gap_high"}), slow_call_spread=spread)

    assert loss_signs(found, apache_errors, V1) is v1
    assert loss_signs(found, apache_errors, V2) is v2


def test_candidate_pairs_of_v2_split_each_component_by_its_own_slow_calls():
    given = {
        "Tomcat01": ComponentEvidence(
            "Tomcat01", frozenset({"inbound_gap_high"}), slow_call_spread=1.01
        ),
        "MG01": ComponentEvidence("MG01", p={"trace_share": 0.002}, slow_call_spread=12.0),
    }

    assert candidate_pairs(all_components(**given), True, Design.D1, V2) == [
        ("Tomcat01", LATENCY),
        ("Tomcat01", LOSS),
        ("MG01", LOSS),
    ]
    assert candidate_pairs(all_components(**given), True, Design.D1, V1) == [
        ("Tomcat01", LOSS),
        ("Tomcat01", LATENCY),
        ("MG01", LOSS),
    ]


def test_component_evidence_gives_each_component_its_slow_call_spread():
    found, _ = component_evidence(judged([]), {}, {"Tomcat04": 9.5, "dockerA1": 2.0})

    by_name = {e.component: e for e in found}
    assert by_name["Tomcat04"].slow_call_spread == 9.5
    assert by_name["Tomcat01"].slow_call_spread is None


@pytest.mark.parametrize(
    ("gaps", "v1", "v2"),
    [
        ([13000, 13100, 13200, 13300, 13400], LOSS, LATENCY),  # tight: a delay
        ([2000, 5000, 7000, 61000, 67000], LOSS, LOSS),  # spread: retransmissions
    ],
)
def test_explain_read_of_v2_splits_a_network_rule_by_the_slow_calls_of_the_nominee(
    gaps, v1, v2, monkeypatch
):
    lines = [
        {
            **log(T + timedelta(seconds=30), f"e{i}"),
            "cmdb_id": "apache02",
            "log_name": APACHE_ACCESS,
            "value": APACHE_502,
        }
        for i in range(5)
    ]
    telemetry_ = Telemetry(
        T - LOOKBACK,
        T + WAIT,
        build_frame("bronze_bank_metric_container", []),
        spans_of(calls_to("Tomcat04", gaps)),
        build_frame("bronze_bank_log_service", lines),
    )
    controls = {("apache02", "log_errors", 300): [0.0] * 99}
    monkeypatch.setattr(
        RulesExplainer, "_fired", lambda self, t, at: {"Tomcat04": frozenset({"inbound_gap_high"})}
    )
    found = {
        version.name: RulesExplainer(
            None,
            a_calibration(controls),
            detector(),
            version=version,  # type: ignore[arg-type]
        ).explain_read(telemetry_, T)[0]
        for version in (V1, V2)
    }

    assert (found["rules-v1"].component, found["rules-v1"].reason) == ("Tomcat04", v1)
    assert (found["rules-v2"].component, found["rules-v2"].reason) == ("Tomcat04", v2)


def test_rules_explainer_v2_needs_the_standing_age_and_a_quiet_period_inside_the_lookback():
    rules = v4_rules()
    # A history of 1 + 60 minutes: v1 reads it; v2 needs 15 + 15 minutes more, inside 120.
    fits = rules.settings.__class__(restart_silence_minutes=89)
    longer = rules.settings.__class__(restart_silence_minutes=90)
    of = lambda settings: DetectorRules(  # noqa: E731
        rules.normal_state, settings, rules.rises, rules.log_share_drop
    )

    RulesExplainer(None, a_calibration(CONTROLS), detector(of(fits)), version=V2)  # type: ignore[arg-type]
    RulesExplainer(None, a_calibration(CONTROLS), detector(of(longer)), version=V1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Lookback 2:00:00: expected at least 2:01:00"):
        RulesExplainer(None, a_calibration(CONTROLS), detector(of(longer)), version=V2)  # type: ignore[arg-type]


def test_rules_explainer_v2_params_add_its_values_and_v1_none_of_them():
    v1 = RulesExplainer(None, a_calibration(CONTROLS), detector()).params()  # type: ignore[arg-type]
    v2 = RulesExplainer(None, a_calibration(CONTROLS), detector(), version=V2).params()  # type: ignore[arg-type]

    added = {
        "explainer.standing_after_s": STANDING_AFTER.total_seconds(),
        "explainer.run_quiet_s": 900.0,
        "explainer.slow_gap_ms": SLOW_GAP_MS,
        "explainer.min_slow_calls": MIN_SLOW_CALLS,
        "explainer.loss_spread": LOSS_SPREAD,
    }
    assert v2 == {**v1, "explainer.name": "rules-v2", **added}
    assert not set(added) & set(v1)


def test_rules_explainer_v2_names_and_describes_its_two_rules():
    explainer = RulesExplainer(None, a_calibration(CONTROLS), detector(), version=V2)  # type: ignore[arg-type]

    assert explainer.name == explainer.version.name == "rules-v2"
    assert explainer.title == "rules-v2 rules D1"
    assert explainer.describe().endswith(
        "; a rule run that started over 15 min before the trigger ranks nothing; packet loss "
        "against latency by the q90/q10 of the inbound calls slower than 1000 ms (5 or more; "
        "a loss at 3.0 or over), else by the Apache errors"
    )


# --- rules-v3: the onset estimate and the windows placed from it ---------------------------


def test_versions_are_v1_v2_unchanged_and_v3_is_v2_with_the_onset_estimate():
    # Every value of rules-v3, written out: a later version cannot change it silently.
    assert VERSIONS == {"rules-v1": V1, "rules-v2": V2, "rules-v3": V3}
    assert V3 == Version(
        "rules-v3",
        timedelta(minutes=15),
        LossSplit(slow_gap_ms=1000.0, min_slow_calls=5, spread=3.0),
        tuning_in_view=True,
        onset_within=timedelta(minutes=15),
    )
    assert V1.onset_within is None and V2.onset_within is None


MINUTE = timedelta(minutes=1)


def minutes(*offsets: float) -> list:
    return [T + m * MINUTE for m in offsets]


def flat(times: list) -> list[tuple]:
    """Readings of a held rule at `times`: their value is not read."""
    return [(time, 0.0) for time in times]


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        # A KPI rule decides at the third reading held: the first of the three is the onset.
        (Holding(3, None, minute_end=False), T),
        # A trace reading stands at the end of the minute it counts: that minute's start.
        (Holding(3, None, minute_end=True), T - MINUTE),
    ],
)
def test_rule_onset_of_a_held_rule_is_the_first_held_reading(kind, expected):
    times = minutes(-2, -1, 0, 1, 2, 3)
    decided = set(minutes(2, 3))

    assert rule_onset(kind, flat(times), decided, T + 2 * MINUTE) == expected


def test_rule_onset_walks_back_a_streak_that_started_before_the_window():
    # The first decision in the window at +3; +1 and +2 decided too, in a row: from +1.
    times = minutes(-2, -1, 0, 1, 2, 3)
    decided = set(minutes(1, 2, 3))

    assert rule_onset(Holding(3, None, False), flat(times), decided, T + 3 * MINUTE) == (T - MINUTE)


def test_rule_onset_stops_the_streak_at_a_reading_that_did_not_decide():
    times = minutes(-3, -2, -1, 0, 1, 2)
    decided = set(minutes(-3, 1, 2))  # -2 to 0 decided nothing

    assert rule_onset(Holding(3, None, False), flat(times), decided, T + MINUTE) == T - MINUTE


def test_rule_onset_of_a_held_rule_holds_its_number_of_readings():
    times = minutes(-4, -3, -2, -1, 0)
    decided = {T}

    assert rule_onset(Holding(5, None, False), flat(times), decided, T) == T - 4 * MINUTE


def test_rule_onset_of_a_rise_is_the_reading_after_the_latest_lowest_point():
    # Decides at 0 (52 - 39) and at -1 (45 - 39): the streak from -1, whose window
    # [-6, -1) holds 39 twice: the latest, -2, then -1 rose from it.
    times = minutes(-6, -5, -4, -3, -2, -1, 0)
    values = [41.0, 41.0, 39.0, 40.0, 39.0, 45.0, 52.0]
    decided = set(minutes(-1, 0))

    assert (
        rule_onset(Holding(1, 5 * MINUTE, False), list(zip(times, values, strict=True)), decided, T)
        == T - MINUTE
    )


def test_rule_onset_of_a_rise_reads_its_lowest_point_within_its_window_only():
    # 30 at -6 is out of the window [-5, 0) of the decision at 0: 40 at -2 is the lowest.
    times = minutes(-6, -5, -2, -1, 0)
    values = [30.0, 42.0, 40.0, 41.0, 50.0]

    assert (
        rule_onset(Holding(1, 5 * MINUTE, False), list(zip(times, values, strict=True)), {T}, T)
        == T - MINUTE
    )


def test_rule_onset_of_a_rise_whose_streak_starts_the_readings_is_its_first_reading():
    # Decided from the first reading on (and at the last): no point before the streak, so
    # the run starts at its first reading; the last reading's decision is another streak.
    times = minutes(-3, -2, -1, 0)
    values = [40.0, 45.0, 50.0, 55.0]
    decided = set(minutes(-3, -2, -1, 0))

    assert (
        rule_onset(
            Holding(1, 5 * MINUTE, False),
            list(zip(times, values, strict=True)),
            decided,
            T - MINUTE,
        )
        == T - 3 * MINUTE
    )


def test_rule_onset_of_a_rise_reads_the_first_instant_of_its_window():
    # The window of the decision at 0 is [-5, 0): its lowest point, 30, is at -5 itself.
    times = minutes(-5, -3, -1, 0)
    values = [30.0, 40.0, 41.0, 50.0]

    assert (
        rule_onset(Holding(1, 5 * MINUTE, False), list(zip(times, values, strict=True)), {T}, T)
        == T - 3 * MINUTE
    )


def test_holding_of_each_rule_of_the_frozen_detector():
    rules = v4_rules()
    drop = rules.log_share_drop
    assert drop is not None

    assert holding("cpu_high", rules) == Holding(3, None, False)
    assert holding("inbound_gap_high", rules) == Holding(3, None, True)
    assert holding("tier_share_low", rules) == Holding(3, None, True)
    assert holding("memory_rise", rules) == Holding(1, 5 * MINUTE, False)
    assert holding("disk_io_rise", rules) == Holding(1, 5 * MINUTE, False)
    assert holding("log_share_drop", rules) == Holding(drop.hold_readings, None, True)
    assert holding("log_count_drop", rules) == Holding(1, None, True)
    with pytest.raises(ValueError, match="Rule 'cpu_rise'"):
        holding("cpu_rise", rules)


def test_holding_of_a_rise_reads_its_own_window():
    rules = v4_rules()
    longer = [rise.__class__(rise.family, rise.suffix, rise.rise_min, 9) for rise in rules.rises]
    of = DetectorRules(rules.normal_state, rules.settings, tuple(longer), rules.log_share_drop)

    assert holding("disk_space_rise", of) == Holding(1, 9 * MINUTE, False)


def test_decision_readings_give_every_reading_a_rule_decides_at():
    rows = fs_rows("Tomcat03", [(0, 40.0), (60, 47.0)]) + [
        {**container(T + timedelta(minutes=m), "OSLinux-CPU_CPU_CPUCpuUtil"), "value": 95.0}
        for m in range(3)
    ]
    found = decision_readings(telemetry(rows, T + WAIT), v4_rules())

    assert found.columns == ["rule", "component", "series", "at", "value"]
    space = found.filter(pl.col("rule") == "disk_space_rise")
    assert space.select("component", "series", "value").rows() == [
        ("Tomcat03", FS, 40.0),
        ("Tomcat03", FS, 47.0),
    ]
    assert found.filter(pl.col("rule") == "cpu_high").height == 3


def test_decision_readings_give_each_judged_minute_end_of_the_log_count_drop():
    telemetry_ = telemetry([], T + WAIT)
    count = v4_rules().log_count_drop
    assert count is not None

    found = decision_readings(telemetry_, v4_rules()).filter(pl.col("rule") == "log_count_drop")
    decided = detector_decisions(telemetry_, detector().levels, v4_rules())

    assert set(found["component"]) == set(count.components)
    ends = found.filter(pl.col("component") == count.components[0])["at"].to_list()
    assert ends[-1] == T + WAIT and ends[1] - ends[0] == MINUTE
    assert decided.columns == ["rule", "component", "series", "at"]


def test_decision_readings_give_the_log_share_readings_and_the_log_count_series(monkeypatch):
    rules = v4_rules()
    drop, count = rules.log_share_drop, rules.log_count_drop
    assert drop is not None and count is not None
    share = pl.DataFrame(
        [("log_share_drop", "apache01", drop.series, T, 0.4)],
        schema=READINGS_SCHEMA,
        orient="row",
    )
    monkeypatch.setattr(rules_module, "log_share_readings", lambda logs, of: share)

    found = decision_readings(telemetry([], T + WAIT), rules)

    assert found.filter(pl.col("rule") == "log_share_drop").rows() == share.rows()
    counted = found.filter(pl.col("rule") == "log_count_drop")
    assert set(counted["series"]) == {count.series}
    assert set(counted["value"]) == {0.0}


def test_detector_decisions_name_the_series_of_each_decision():
    rows = fs_rows("Tomcat03", [(0, 40.0), (60, 47.0)])

    found = detector_decisions(telemetry(rows, T + WAIT), detector().levels, v4_rules())

    assert found.filter(pl.col("rule") == "disk_space_rise").select("series").rows() == [(FS,)]


def test_every_detector_decision_is_at_a_decision_reading_of_its_rule_component_and_series():
    # Read the production way: Tomcat01's CPU over its level from T (cpu_high, at the third
    # reading); Tomcat03's disk space rising at T + 1 (disk_space_rise); apache01 falling from
    # 120 to 10 lines a minute at T while apache02 keeps 120 (log_share_drop, log_count_drop).
    cpu = [
        {**container(T + timedelta(minutes=m), "OSLinux-CPU_CPU_CPUCpuUtil"), "value": 95.0}
        for m in range(4)
    ]
    logs = apache_lines(range(30), 120) + apache_lines(range(30, 36), 120, ("apache02",))
    logs += apache_lines(range(30, 36), 10, ("apache01",))
    telemetry_ = Telemetry(
        T - timedelta(minutes=30),
        T + WAIT,
        build_frame(
            "bronze_bank_metric_container", cpu + fs_rows("Tomcat03", [(0, 40.0), (60, 47.0)])
        ),
        build_frame("bronze_bank_trace_span", []),
        build_frame("bronze_bank_log_service", logs),
    )

    decided = detector_decisions(telemetry_, detector().levels, v4_rules())
    readings = set(decision_readings(telemetry_, v4_rules()).select(DECIDED).rows())

    rules = {"cpu_high", "disk_space_rise", "log_share_drop", "log_count_drop"}
    assert rules <= set(decided["rule"])
    assert [row for row in decided.rows() if row not in readings] == []


def decided_series(rows: list[tuple[str, str, str, float]]) -> pl.DataFrame:
    """Rule decisions (rule, component, series, minutes after T)."""
    return pl.DataFrame(
        [(r, c, s, T + timedelta(minutes=m)) for r, c, s, m in rows],
        schema={"rule": pl.String, "component": pl.String, "series": pl.String, "at": TIME},
        orient="row",
    )


def readings_of(rows: list[tuple[str, str, str, float, float]]) -> pl.DataFrame:
    """Readings (rule, component, series, minutes after T, value)."""
    return pl.DataFrame(
        [(r, c, s, T + timedelta(minutes=m), v) for r, c, s, m, v in rows],
        schema={
            "rule": pl.String,
            "component": pl.String,
            "series": pl.String,
            "at": TIME,
            "value": pl.Float64,
        },
        orient="row",
    )


GAP = "trace:inbound_gap"


def onset_case(monkeypatch, decisions: list, readings: list) -> None:
    monkeypatch.setattr(
        rules_module, "detector_decisions", lambda t, levels, r: decided_series(decisions)
    )
    monkeypatch.setattr(rules_module, "decision_readings", lambda t, r: readings_of(readings))


# Tomcat04's inbound gap held from the reading at T - 3 (its minute from T - 4), decided at
# T - 1, at T and at T + 1: a detection at T. Its onset: T - 4 minutes.
HELD_GAP = [("inbound_gap_high", "Tomcat04", GAP, m, 900.0) for m in range(-8, 6)]
GAP_DECIDED = [("inbound_gap_high", "Tomcat04", GAP, m) for m in (-1, 0, 1)]
ONSET = T - 4 * MINUTE


def test_explain_read_of_v3_states_the_onset_of_the_first_component_as_the_time(monkeypatch):
    onset_case(monkeypatch, GAP_DECIDED, HELD_GAP)
    found = {
        version.name: RulesExplainer(
            None,
            a_calibration(CONTROLS),
            detector(),
            version=version,  # type: ignore[arg-type]
        ).explain_read(telemetry([], T + WAIT), T)
        for version in (V2, V3)
    }

    assert [c.component for c in found["rules-v3"]] == [c.component for c in found["rules-v2"]]
    assert found["rules-v3"][0].component == "Tomcat04"
    assert {c.time for c in found["rules-v2"]} == {T}
    assert {c.time for c in found["rules-v3"]} == {ONSET}


def test_explain_read_of_v3_places_every_window_from_the_onset_up_to_onset_plus_wait(monkeypatch):
    onset_case(monkeypatch, GAP_DECIDED, HELD_GAP)
    calls: dict[str, list] = {"scores": [], "spreads": [], "standing": []}
    scores, spreads, standing = (
        rules_module.window_scores,
        rules_module.slow_call_spreads,
        rules_module.standing_rules,
    )

    def scores_at(points, anchor, end):
        calls["scores"].append((anchor, end))
        return scores(points, anchor, end)

    def spreads_at(spans, anchor, end, split):
        calls["spreads"].append((anchor, end))
        return spreads(spans, anchor, end, split)

    def standing_at(decided, read, quiet, after):
        calls["standing"].append(read)
        return standing(decided, read, quiet, after)

    monkeypatch.setattr(rules_module, "window_scores", scores_at)
    monkeypatch.setattr(rules_module, "slow_call_spreads", spreads_at)
    monkeypatch.setattr(rules_module, "standing_rules", standing_at)
    explainer = RulesExplainer(None, a_calibration(CONTROLS), detector(), version=V3)  # type: ignore[arg-type]

    explainer.explain_read(telemetry([], T + WAIT), T)

    # First at the trigger, as rules-v2 reads, for the first component; then from the onset.
    first, then = (T, T + WAIT), (ONSET, ONSET + WAIT)
    assert calls == {"scores": [first, then], "spreads": [first, then], "standing": [first, then]}


def test_explain_read_of_v3_splits_the_network_line_on_the_calls_before_onset_plus_wait(
    monkeypatch,
):
    # Tight slow calls from the onset (a delay), then widely spread ones after onset + wait
    # and up to the read limit, as a recovery gives: read, they would name a packet loss.
    delay = calls_to("Tomcat04", [13000, 13100, 13200, 13300, 13400], seconds=-200)
    recovery = calls_to("Tomcat04", [1500, 3000, 9000, 30000, 60000], seconds=100, first=20)
    onset_case(monkeypatch, GAP_DECIDED, HELD_GAP)
    telemetry_ = Telemetry(
        T - LOOKBACK,
        T + WAIT,
        build_frame("bronze_bank_metric_container", []),
        spans_of(delay + recovery),
        build_frame("bronze_bank_log_service", []),
    )
    found = {
        version.name: RulesExplainer(
            None,
            a_calibration(CONTROLS),
            detector(),
            version=version,  # type: ignore[arg-type]
        ).explain_read(telemetry_, T)[0]
        for version in (V2, V3)
    }

    assert (found["rules-v2"].component, found["rules-v2"].reason) == ("Tomcat04", LOSS)
    assert (found["rules-v3"].component, found["rules-v3"].reason) == ("Tomcat04", LATENCY)


def test_explain_read_of_v3_never_places_the_onset_after_the_trigger(monkeypatch):
    # At a trigger at t0, a rule held from T + 1 and deciding at T + 3: the onset stays T.
    readings = [("cpu_high", "Tomcat01", "cpu", m, 95.0) for m in range(-5, 6)]
    onset_case(monkeypatch, [("cpu_high", "Tomcat01", "cpu", 3)], readings)
    explainer = RulesExplainer(None, a_calibration(CONTROLS), detector(), version=V3)  # type: ignore[arg-type]

    found = explainer.explain_read(telemetry([], T + WAIT), T)

    assert found[0].component == "Tomcat01"
    assert {c.time for c in found} == {T}


def test_explain_read_of_v3_places_the_onset_at_most_its_reach_before_the_trigger(monkeypatch):
    # Readings 14 minutes apart: the third, at T, decides; its held run starts at T - 28.
    readings = [("cpu_high", "Tomcat01", "cpu", m, 95.0) for m in (-28, -14, 0)]
    onset_case(monkeypatch, [("cpu_high", "Tomcat01", "cpu", 0)], readings)
    explainer = RulesExplainer(None, a_calibration(CONTROLS), detector(), version=V3)  # type: ignore[arg-type]

    found = explainer.explain_read(telemetry([], T + WAIT), T)

    assert {c.time for c in found} == {T - timedelta(minutes=15)}


COUNT = "log_count:apache_access_log"


def test_explain_read_of_v3_takes_the_earliest_onset_of_the_first_component_rules(monkeypatch):
    # Tomcat04's gap from T - 4; its CPU, decided from T - 3 to T, held from T - 5: T - 5.
    cpu = [("cpu_high", "Tomcat04", "cpu", m, 95.0) for m in range(-8, 6)]
    decisions = [*GAP_DECIDED, *(("cpu_high", "Tomcat04", "cpu", m) for m in (-3, -2, -1, 0))]
    # apache01's log count drop, from T - 11: a rule, but apache01 ranks after Tomcat04.
    count = [("log_count_drop", "apache01", COUNT, m, 0.0) for m in range(-12, 6)]
    decisions += [("log_count_drop", "apache01", COUNT, m) for m in range(-10, 1)]
    onset_case(monkeypatch, decisions, HELD_GAP + cpu + count)
    explainer = RulesExplainer(None, a_calibration(CONTROLS), detector(), version=V3)  # type: ignore[arg-type]

    found = explainer.explain_read(telemetry([], T + WAIT), T)

    assert [c.component for c in found] == ["Tomcat04", "Tomcat04", "apache01"]
    assert {c.time for c in found} == {T - 5 * MINUTE}


def test_explain_read_of_v3_reads_the_onset_on_the_first_component_readings_only(monkeypatch):
    # Mysql01's CPU readings, on the same rule and series, come first in the readings (sorted
    # by component) and one is at T too: read with them, the onset would be T - 10.
    other = [("cpu_high", "Mysql01", "cpu", m, 95.0) for m in (-10, -9, 0)]
    mine = [("cpu_high", "Tomcat01", "cpu", m, 95.0) for m in (-2, -1, 0)]
    onset_case(monkeypatch, [("cpu_high", "Tomcat01", "cpu", 0)], other + mine)
    explainer = RulesExplainer(None, a_calibration(CONTROLS), detector(), version=V3)  # type: ignore[arg-type]

    found = explainer.explain_read(telemetry([], T + WAIT), T)

    assert found[0].component == "Tomcat01"
    assert {c.time for c in found} == {T - 2 * MINUTE}


def test_explain_read_of_v3_reads_the_onset_of_the_first_candidate_component(monkeypatch):
    # Under D2, one candidate per component: Tomcat01's CPU held from T - 2 ranks first,
    # apache01's log count drop, from T - 11, second. The onset is Tomcat01's.
    cpu = [("cpu_high", "Tomcat01", "cpu", m, 95.0) for m in (-2, -1, 0)]
    count = [("log_count_drop", "apache01", COUNT, m, 0.0) for m in range(-12, 6)]
    decisions = [("cpu_high", "Tomcat01", "cpu", 0)]
    decisions += [("log_count_drop", "apache01", COUNT, m) for m in range(-10, 1)]
    onset_case(monkeypatch, decisions, count + cpu)
    explainer = RulesExplainer(
        None,
        a_calibration(CONTROLS),
        detector(),  # type: ignore[arg-type]
        Source.RULES,
        Design.D2,
        version=V3,
    )

    found = explainer.explain_read(telemetry([], T + WAIT), T)

    assert found[0].component == "Tomcat01"
    assert found[1].component != "Tomcat01"
    assert {c.time for c in found} == {T - 2 * MINUTE}


def test_explain_read_of_v3_without_a_rule_on_the_first_component_keeps_the_trigger(
    monkeypatch,
):
    # A rise of 2 points on Tomcat02: no rule; its family rarer than every control.
    rows = fs_rows("Tomcat02", [*flat_hour("Tomcat02"), (60, 42.0)])
    onset_case(monkeypatch, [], [])
    explainer = RulesExplainer(None, a_calibration(CONTROLS), detector(), version=V3)  # type: ignore[arg-type]

    found = explainer.explain_read(telemetry(rows, T + WAIT), T)

    assert (found[0].component, found[0].reason) == ("Tomcat02", DISK_SPACE)
    assert {c.time for c in found} == {T}


def test_explain_of_v3_reads_the_onset_of_a_rise_from_bronze_up_to_the_read_limit(tmp_path):
    # A disk space rise on Tomcat03 decides at T + 1 from its low point at T - 3 (onset T - 2);
    # a rise on Tomcat02 1 ms after the read limit would rank first if it were read.
    s3 = S3Client.for_directory(tmp_path)
    late = T + WAIT + timedelta(milliseconds=1)
    rows = (
        fs_rows("Tomcat03", [*flat_hour("Tomcat03")[:-3], (-180, 39.0), (-120, 41.0), (60, 47.0)])
        + fs_rows("Tomcat02", flat_hour("Tomcat02"))
        + [{**container(late, FS), "cmdb_id": "Tomcat02", "value": 90.0}]
    )
    write_bronze(s3, "metric_container", D04, rows)
    write_bronze(s3, "trace_span", D04, [])
    write_bronze(s3, "log_service", D04, [])
    explainer = RulesExplainer(s3, a_calibration(CONTROLS), detector(), version=V3)

    found = explainer.explain(T, T + WAIT)

    assert (found[0].component, found[0].reason) == ("Tomcat03", DISK_SPACE)
    assert {c.time for c in found} == {T - 2 * MINUTE}


def test_explain_read_of_v3_with_the_families_source_keeps_the_trigger():
    rows = fs_rows("Tomcat02", [*flat_hour("Tomcat02"), (60, 42.0)])
    explainer = RulesExplainer(
        None,
        a_calibration(CONTROLS),
        detector(),
        Source.FAMILIES,
        version=V3,  # type: ignore[arg-type]
    )

    found = explainer.explain_read(telemetry(rows, T + WAIT), T)

    assert {c.time for c in found} == {T}


def test_rules_explainer_v3_needs_the_onset_reach_inside_the_lookback():
    rules = v4_rules()
    # v2 needs 1 + 60 + 15 + 15 minutes; v3 15 more for the onset's reach, inside 120.
    fits = rules.settings.__class__(restart_silence_minutes=74)
    longer = rules.settings.__class__(restart_silence_minutes=75)
    of = lambda settings: DetectorRules(  # noqa: E731
        rules.normal_state, settings, rules.rises, rules.log_share_drop
    )

    RulesExplainer(None, a_calibration(CONTROLS), detector(of(fits)), version=V3)  # type: ignore[arg-type]
    RulesExplainer(None, a_calibration(CONTROLS), detector(of(longer)), version=V2)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Lookback 2:00:00: expected at least 2:01:00"):
        RulesExplainer(None, a_calibration(CONTROLS), detector(of(longer)), version=V3)  # type: ignore[arg-type]


def test_rules_explainer_v3_params_are_v2_with_its_onset_reach():
    v2 = RulesExplainer(None, a_calibration(CONTROLS), detector(), version=V2).params()  # type: ignore[arg-type]
    v3 = RulesExplainer(None, a_calibration(CONTROLS), detector(), version=V3).params()  # type: ignore[arg-type]

    assert v3 == {**v2, "explainer.name": "rules-v3", "explainer.onset_within_s": 900.0}


def test_rules_explainer_v3_names_and_describes_its_onset():
    explainer = RulesExplainer(None, a_calibration(CONTROLS), detector(), version=V3)  # type: ignore[arg-type]
    v2 = RulesExplainer(None, a_calibration(CONTROLS), detector(), version=V2)  # type: ignore[arg-type]

    assert explainer.title == "rules-v3 rules D1"
    assert explainer.estimates_onset and not v2.estimates_onset
    assert explainer.describe() == v2.describe().replace("rules-v2", "rules-v3") + (
        "; the time is the onset, the first held reading of the first component's rules (a "
        "rise: the first reading over its lowest point), at most the trigger and at most 15 min "
        "before it; the windows are placed from the onset, the judged one up to the onset plus "
        "the wait"
    )
