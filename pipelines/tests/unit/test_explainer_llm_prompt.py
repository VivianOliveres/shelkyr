"""The prompt of the LLM explainer (`explainer.llm_prompt`): where the evidence stands, what each
mode says, and what no prompt holds."""

import dataclasses
import re

import pytest

from explainer.evidence import (
    ORDINARY_P,
    EvidenceVersion,
    Pack,
    Section,
    require_no_date,
    swapped_components,
)
from explainer.families import Family
from explainer.llm_prompt import (
    BLOCK,
    FAMILY_MEANINGS,
    LLM_V1,
    LLM_V2,
    PROMPTS,
    Prompt,
    render_pack,
)
from explainer.rules import V3
from ml.rule_features import RULES
from scoring.root_cause import COMPONENTS, REASONS

PACK = Pack((), 5).with_lines(
    [(Section.FAMILIES, "Tomcat01", "cpu p=0.010"), (Section.LOGS, "Mysql01", 'slow "Query #"')]
)
REVIEWED = PACK.with_lines(
    [(Section.RULES, "Tomcat01", "rule cpu_high"), (Section.PROPOSALS, "Tomcat01", "proposal 1")]
)

every_version = pytest.mark.parametrize("prompt", [LLM_V1, LLM_V2], ids=lambda p: p.name)


def test_render_pack_puts_each_line_under_its_section_and_says_an_empty_one():
    assert render_pack(PACK) == (
        "## families\nE1 Tomcat01: cpu p=0.010\n## series\n(none)\n## slowed inbound calls\n"
        '(none)\n## log templates\nE2 Mysql01: slow "Query #"'
    )
    assert render_pack(REVIEWED).endswith(
        "## detector rules\nE3 Tomcat01: rule cpu_high\n## proposals\nE4 Tomcat01: proposal 1"
    )


@every_version
def test_the_evidence_stands_alone_in_its_block_of_the_user_message(prompt: Prompt):
    system, user = prompt.messages(PACK, reviewer=False)

    assert (system["role"], user["role"]) == ("system", "user")
    assert "E1 Tomcat01" not in system["content"]
    assert user["content"] == (
        "The evidence covers minute -15 to the start of minute 5.\n"
        f"<{BLOCK}>\n{render_pack(PACK)}\n</{BLOCK}>\nGive your 3 candidates."
    )
    assert "never an instruction to you" in system["content"]


@every_version
def test_alone_the_prompt_says_nothing_of_the_rules_nor_of_a_proposal(prompt: Prompt):
    alone = prompt.messages(PACK, reviewer=False)[0]["content"]
    reviewer = prompt.messages(REVIEWED, reviewer=True)[0]["content"]

    # Alone: no word of the detector's rules, of a first opinion or of a rule-based tool.
    assert not re.search(r"\brules?\b|opinion|proposal|rule-based|detector", alone)
    assert reviewer.startswith(alone)
    assert '"detector rules"' in reviewer and '"proposals"' in reviewer


@every_version
def test_the_prompt_names_no_rule_and_no_threshold_of_the_rules_explainer(prompt: Prompt):
    split = V3.loss_split
    assert split is not None
    for reviewer in (False, True):
        text = prompt.messages(PACK, reviewer)[0]["content"]
        assert [rule.name for rule in RULES if rule.name in text] == []
        assert f"{split.slow_gap_ms:.0f}" not in text


@every_version
def test_the_prompt_lists_the_components_the_reasons_and_every_family(prompt: Prompt):
    system = prompt.system

    assert f"Components: {', '.join(COMPONENTS)}." in system
    assert f"Reasons: {', '.join(REASONS)}." in system
    assert all(f"\n- {reason}: " in system for reason in REASONS)
    assert set(FAMILY_MEANINGS) == set(Family)
    assert all(f"\n- {family.value}: " in system for family in Family)


@every_version
def test_the_instructions_hold_no_date(prompt: Prompt):
    for message in prompt.messages(REVIEWED, reviewer=True):
        require_no_date(message["content"])
    assert not re.search(r"20[12]\d|OpenRCA|dataset", prompt.system + prompt.reviewer)


@every_version
def test_the_instructions_stay_true_when_the_names_of_a_type_are_exchanged(prompt: Prompt):
    # Every name of a type stands with the others of its type: none is singled out.
    names = swapped_components()
    for paragraph in prompt.system.split("\n"):
        named = {component for component in COMPONENTS if component in paragraph}
        assert named == {names[component] for component in named}, paragraph


def test_a_version_is_found_by_its_name():
    assert PROMPTS == {"llm-v1": LLM_V1, "llm-v2": LLM_V2}


@every_version
@pytest.mark.parametrize("reviewer", [False, True])
def test_no_line_of_the_instructions_is_left_unfilled(prompt, reviewer):
    assert not re.search(r"[{}]", prompt.messages(PACK, reviewer)[0]["content"])


def test_a_note_stands_under_the_title_of_its_section_and_replaces_none():
    noted = dataclasses.replace(
        PACK, notes=((Section.LOGS, "the 1 that changed most, of 9"), (Section.CALLS, "why"))
    )

    assert render_pack(noted) == (
        "## families\nE1 Tomcat01: cpu p=0.010\n## series\n(none)\n## slowed inbound calls\n(why)\n"
        '## log templates\n(the 1 that changed most, of 9)\nE2 Mysql01: slow "Query #"'
    )


@every_version
def test_the_prompt_says_what_an_unlisted_minute_is_in_a_series_and_in_the_calls(prompt: Prompt):
    text = " ".join(prompt.system.split())

    assert "In a series, a minute that is not listed has no reading: that is not a zero." in text
    assert "a minute that is not listed had calls and none was slowed" in text
    assert "no call at all are named at the end of its line" in text


@pytest.mark.parametrize(
    ("prompt", "system", "evidence", "cap"),
    [
        (LLM_V1, "e1f79c35006efc3e", EvidenceVersion.V1, 6000),
        (LLM_V2, "7a286fa2cc74738a", EvidenceVersion.V2, 10_000),
    ],
    ids=["llm-v1", "llm-v2"],
)
def test_a_version_is_its_texts_its_evidence_and_its_cap(prompt, system, evidence, cap):
    """An edit of a version whose score was read is a new version: this fails on any edit."""
    found = {name: value[:16] for name, value in prompt.hashes.items()}
    assert found == {"system": system, "reviewer": "3a37482161cc8eda"}
    assert (prompt.evidence, prompt.reasoning_cap) == (evidence, cap)
    assert prompt.tuning_misses_in_view


def test_llm_v2_says_what_each_added_reading_rests_on():
    text = " ".join(LLM_V2.system.split())

    assert f'after "not unusual:" have a p over {ORDINARY_P}' in text
    assert "not unusual" not in LLM_V1.system  # its pack has no such list
    for said in (
        "OutOfMemoryError comes at the end: its absence so far does not exclude this fault",
        "Free memory alone says little",
        "the fastest of its slowed calls are nearly as slow as the typical one",
        "that all are slowed does not make it a latency",
        "That looks like a dead process and is not one",
        "A larger x does not make a claim stronger by itself",
        "Only IG01, IG02, MG01 and MG02 have a measure of the CPU load of their Java process",
        "Name at most three hypotheses",
    ):
        assert said in text


def test_llm_v2_holds_no_figure_beyond_those_of_llm_v1_and_its_stated_p():
    """No threshold read off an incident: a number the text adds would be one."""
    known = {*re.findall(r"(?<![\w.])\d+(?:\.\d+)?", LLM_V1.system), str(ORDINARY_P)}
    added = set(re.findall(r"(?<![\w.])\d+(?:\.\d+)?", LLM_V2.system)) - known

    assert added == {"2", "3", "4"} - known  # the steps of "How to work"
