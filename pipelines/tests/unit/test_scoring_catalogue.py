"""The scenario catalogue file: rendering, reading back, refusing a malformed one, and the
committed file parsing into valid scenarios."""

from datetime import UTC, date

import pytest
from replayer_bronze import at

from scoring import catalogue
from scoring.catalogue import (
    CATALOGUE_FILE,
    DAY_SCENARIOS,
    CatalogueError,
    catalogue_path,
    find_scenario,
    read_catalogue,
    render,
    select_scenarios,
)
from scoring.day_roles import DAY_ROLES, EVAL_DAYS_FLAG, DayRole
from scoring.detection import Incident
from scoring.scenarios import (
    SCENARIO_LEAD,
    SCENARIO_TAIL,
    Scenario,
    ScenarioKind,
    derive_scenarios,
)

DAYS = [date(2021, 3, 4), date(2021, 3, 5)]


def derived() -> list[Scenario]:
    """Built on call: a derivation at import would turn a broken one into a collection error."""
    return derive_scenarios(
        [
            Incident(at(4, 10), "Tomcat01", "high CPU usage"),
            Incident(at(4, 23, 53), "Mysql02", "network latency"),
        ],
        DAYS,
    )


ENTRY = """
[[scenario]]
name = "2021-03-04-01"
kind = "incident"
day = 2021-03-04
start = 2021-03-04T09:30:00+08:00
end = 2021-03-04T10:20:00+08:00
expected_incidents = 1
lead_shortened = false
"""


def write(tmp_path, text: str):
    path = tmp_path / "bank.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_render_then_read_gives_the_same_scenarios(tmp_path):
    path = write(tmp_path, render(derived()))

    assert list(read_catalogue(path).values()) == derived()


def test_render_writes_a_header_then_one_table_per_scenario_at_utc_plus_8():
    text = render([derived()[1]])

    assert text.startswith("# Replay scenarios of the Bank dataset")
    assert "lead 30 min, tail 20 min; detection window [t0 - 1 min, t0 + 15 min]." in text
    assert text.endswith(ENTRY)


def test_render_marks_a_shortened_lead_and_a_crossing_scenario_keeps_its_day():
    crossing = next(s for s in derived() if s.name == "2021-03-04-02")
    shortened = Scenario(
        "x", ScenarioKind.INCIDENT, date(2021, 3, 23), at(23, 0), at(23, 0, 23), 1, True
    )

    text = render([crossing, shortened])

    assert (
        "day = 2021-03-04\nstart = 2021-03-04T23:23:00+08:00\nend = 2021-03-05T00:13:00+08:00"
        in text
    )
    assert "lead_shortened = true" in text


def test_find_scenario_returns_the_one_named(tmp_path):
    path = write(tmp_path, render(derived()))

    assert find_scenario("2021-03-05-day", path) == derived()[-1]


def test_find_scenario_unknown_raises_naming_the_names_of_its_day(tmp_path):
    path = write(tmp_path, render(derived()))

    with pytest.raises(CatalogueError, match=r"No scenario '2021-03-05-07'") as raised:
        find_scenario("2021-03-05-07", path)

    assert "such as ['2021-03-05-day']" in str(raised.value)


def test_find_scenario_of_an_unknown_day_names_the_first_ones(tmp_path):
    path = write(tmp_path, render(derived()))

    with pytest.raises(
        CatalogueError, match=r"such as \['2021-03-04-01', '2021-03-04-02', '2021-03-04-day'\]$"
    ):
        find_scenario("2021-04-01-01", path)


def test_render_writes_instants_given_in_utc_at_utc_plus_8():
    scenario = derived()[1]
    in_utc = Scenario(
        scenario.name,
        scenario.kind,
        scenario.day,
        scenario.start.astimezone(UTC),
        scenario.end.astimezone(UTC),
        scenario.expected_incidents,
        scenario.lead_shortened,
    )

    assert render([in_utc]).endswith(ENTRY)


def test_read_catalogue_of_a_missing_file_raises_naming_it(tmp_path):
    with pytest.raises(CatalogueError, match="absent.toml"):
        read_catalogue(tmp_path / "absent.toml")


def test_read_catalogue_of_a_file_that_is_not_toml_raises(tmp_path):
    with pytest.raises(CatalogueError, match="Cannot read"):
        read_catalogue(write(tmp_path, "[[scenario]\n"))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (("expected_incidents = 1\n", ""), "has fields"),
        (("lead_shortened = false\n", "lead_shortened = false\nextra = 1\n"), "has fields"),
        (("expected_incidents = 1", 'expected_incidents = "1"'), r"\['expected_incidents'\]"),
        (("day = 2021-03-04", 'day = "2021-03-04"'), r"\['day'\]"),
        (("start = 2021-03-04T09:30:00+08:00", "start = 2021-03-04T09:30:00"), r"\['start'\]"),
        (("lead_shortened = false", "lead_shortened = 0"), r"\['lead_shortened'\]"),
        (('kind = "incident"', 'kind = "week"'), "kind 'week', expected one of"),
    ],
)
def test_read_catalogue_with_a_malformed_scenario_raises(tmp_path, change, message):
    with pytest.raises(CatalogueError, match=message) as raised:
        read_catalogue(write(tmp_path, ENTRY.replace(*change)))

    assert str(raised.value).startswith(f"{tmp_path / 'bank.toml'}: scenario ")
    assert "2021-03-04-01" in str(raised.value)


def test_read_catalogue_with_a_repeated_name_raises(tmp_path):
    with pytest.raises(CatalogueError, match=r"\['2021-03-04-01'\] repeated"):
        read_catalogue(write(tmp_path, ENTRY + ENTRY))


def test_catalogue_path_is_the_file_at_the_repository_root():
    path = catalogue_path()

    assert path.parts[-2:] == CATALOGUE_FILE.parts
    assert (path.parents[1] / "justfile").is_file()


def test_the_committed_catalogue_holds_valid_scenarios_tiling_its_days():
    scenarios = list(read_catalogue(catalogue_path()).values())

    days = [s for s in scenarios if s.kind is ScenarioKind.DAY]
    assert days and all(s.window.start < s.window.end for s in scenarios)
    # Within a run of consecutive days, each day scenario starts where the previous ends.
    for previous, following in zip(days, days[1:], strict=False):
        if (following.day - previous.day).days == 1:
            assert previous.end == following.start
    for scenario in scenarios:
        container = next(d for d in days if d.day == scenario.day)
        assert container.start <= scenario.start and scenario.end <= container.end


def test_read_catalogue_with_no_scenario_is_empty(tmp_path):
    assert read_catalogue(write(tmp_path, "# a header only\n")) == {}


def test_catalogue_path_outside_a_repository_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(catalogue, "__file__", str(tmp_path / "scoring" / "catalogue.py"))

    with pytest.raises(CatalogueError, match="No repository root \\(a justfile\\) above"):
        catalogue_path()


def test_the_committed_catalogue_was_written_with_the_current_parameters():
    # The header states the detection window and the scenario parameters it was derived
    # with: a constant changed since makes `--scenario` replay a stale window.
    header = render([]).splitlines()

    committed = catalogue_path().read_text(encoding="utf-8").splitlines()

    assert committed[: len(header)] == header, "Regenerate it with `just scenarios`"


def test_the_committed_single_incident_scenarios_span_the_current_lead_and_tail():
    scenarios = read_catalogue(catalogue_path()).values()
    single = [
        s
        for s in scenarios
        if s.kind is ScenarioKind.INCIDENT and s.expected_incidents == 1 and not s.lead_shortened
    ]

    assert single
    assert {s.end - s.start for s in single} == {SCENARIO_LEAD + SCENARIO_TAIL}


def test_the_committed_catalogue_counts_every_incident_once_in_each_kind():
    scenarios = read_catalogue(catalogue_path()).values()

    by_kind = {
        kind: sum(s.expected_incidents for s in scenarios if s.kind is kind)
        for kind in ScenarioKind
    }

    assert by_kind[ScenarioKind.DAY] == by_kind[ScenarioKind.INCIDENT] > 0


def by_name() -> dict[str, Scenario]:
    """The derived scenarios, the day scenarios last and in reverse: `days` sorts them."""
    scenarios = derived()
    ordered = [s for s in scenarios if s.kind is ScenarioKind.INCIDENT] + [
        s for s in reversed(scenarios) if s.kind is ScenarioKind.DAY
    ]
    return {scenario.name: scenario for scenario in ordered}


def test_select_scenarios_returns_the_named_ones_in_the_order_given():
    selected = select_scenarios(["2021-03-04-02", "2021-03-04-01"], by_name())

    assert [s.name for s in selected] == ["2021-03-04-02", "2021-03-04-01"]


def test_select_scenarios_days_gives_every_day_scenario_by_day():
    selected = select_scenarios([DAY_SCENARIOS], by_name())

    assert DAY_SCENARIOS == "days"
    assert [s.name for s in selected] == ["2021-03-04-day", "2021-03-05-day"]


def test_select_scenarios_mixes_names_and_days_in_the_order_given():
    selected = select_scenarios(["2021-03-04-01", DAY_SCENARIOS], by_name())

    assert [s.name for s in selected] == ["2021-03-04-01", "2021-03-04-day", "2021-03-05-day"]


def test_select_scenarios_with_an_unknown_name_raises_naming_it_and_its_day():
    with pytest.raises(
        CatalogueError,
        match=r"^No scenario '2021-03-05-07' in the catalogue\. Expected a name such as "
        r"\['2021-03-05-day'\], or one of \['days', 'train', 'tuning'\]$",
    ):
        select_scenarios(["2021-03-04-01", "2021-03-05-07"], by_name())


@pytest.mark.parametrize(
    ("tokens", "twice"),
    [
        (["2021-03-04-01", "2021-03-04-01"], "2021-03-04-01"),
        (["2021-03-05-day", "days"], "2021-03-05-day"),
    ],
)
def test_select_scenarios_naming_a_scenario_twice_raises_naming_it(tokens, twice):
    with pytest.raises(CatalogueError) as raised:
        select_scenarios(tokens, by_name())

    assert str(raised.value) == f"Scenario(s) ['{twice}'] named twice. Expected each scenario once"


def test_select_scenarios_of_an_empty_list_raises():
    with pytest.raises(CatalogueError, match="^No scenario given"):
        select_scenarios([], by_name())


@pytest.fixture
def committed_like(tmp_path, monkeypatch):
    path = write(tmp_path, render(derived()))
    monkeypatch.setattr(catalogue, "catalogue_path", lambda: path)
    return path


def test_main_prints_the_names_a_list_resolves_to_one_per_line(committed_like, capsys):
    assert catalogue.main(["2021-03-04-02", DAY_SCENARIOS]) == 0

    captured = capsys.readouterr()
    assert captured.out == "2021-03-04-02\n2021-03-04-day\n2021-03-05-day\n"
    assert captured.err == ""


def test_main_with_an_unknown_name_exits_2_printing_nothing_to_stdout(committed_like, capsys):
    assert catalogue.main(["2021-03-04-02", "nope"]) == 2

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("scoring.catalogue: No scenario 'nope' in the catalogue.")


def test_main_without_arguments_reads_the_command_line(committed_like, capsys, monkeypatch):
    monkeypatch.setattr(catalogue.sys, "argv", ["scoring.catalogue", "2021-03-04-01"])

    assert catalogue.main() == 0
    assert capsys.readouterr().out == "2021-03-04-01\n"


def day_names(role: DayRole) -> list[str]:
    return [f"{day}-day" for day, of in sorted(DAY_ROLES.items()) if of is role]


@pytest.mark.parametrize("role", [DayRole.TRAIN, DayRole.TUNING])
def test_select_scenarios_of_a_role_gives_its_day_scenarios_by_day(role):
    selected = select_scenarios([role.value], read_catalogue(catalogue_path()))

    assert [s.name for s in selected] == day_names(role)


def test_select_scenarios_of_the_eval_role_is_no_word_of_a_list():
    with pytest.raises(CatalogueError, match="^No scenario 'eval' in the catalogue"):
        select_scenarios(["eval"], read_catalogue(catalogue_path()))


def test_select_scenarios_days_gives_every_dataset_day_eval_days_included():
    selected = select_scenarios([DAY_SCENARIOS], read_catalogue(catalogue_path()))

    assert [s.name for s in selected] == [f"{day}-day" for day in sorted(DAY_ROLES)]


@pytest.fixture
def with_eval_day(tmp_path, monkeypatch):
    """A catalogue of the train day 2021-03-04 and the eval day 2021-03-23."""
    incidents = [Incident(at(4, 10), "Tomcat01", "high CPU usage")]
    scenarios = derive_scenarios(incidents, [date(2021, 3, 4), date(2021, 3, 23)])
    path = write(tmp_path, render(scenarios))
    monkeypatch.setattr(catalogue, "catalogue_path", lambda: path)
    return path


def test_main_with_an_eval_scenario_exits_1_naming_it_printing_nothing(with_eval_day, capsys):
    assert catalogue.main(["2021-03-04-01", "days"]) == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        "scoring.catalogue: refused by EvalDaysNotGrantedError: 2021-03-23-day: scenario(s) of "
        "an eval day. Scoring the eval days is the owner's decision, each time: expected no "
        f"eval scenario, or {EVAL_DAYS_FLAG} when the owner granted this scoring\n"
    )


def test_main_with_an_eval_scenario_granted_prints_the_names_without_the_flag(
    with_eval_day, capsys
):
    assert catalogue.main([EVAL_DAYS_FLAG, "days"]) == 0

    assert capsys.readouterr().out == "2021-03-04-day\n2021-03-23-day\n"


def test_main_of_a_train_list_needs_no_flag(with_eval_day, capsys):
    assert catalogue.main(["train"]) == 0

    assert capsys.readouterr().out == "2021-03-04-day\n"
