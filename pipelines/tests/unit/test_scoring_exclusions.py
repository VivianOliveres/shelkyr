"""The exclusion file (`scoring.exclusions`): the committed file as it is read, each refusal of
an invalid one naming the offending value, and who never reads it."""

import subprocess
from pathlib import Path

import pytest
from replayer_bronze import at

from scoring.catalogue import repository_root
from scoring.detection import Exclusion, ExclusionCategory
from scoring.exclusions import (
    EXCLUSIONS_FILE,
    ExclusionFileError,
    exclusions_path,
    read_exclusions,
)
from scoring.user_episodes import RULES

ENTRY = """
[[exclusion]]
name = "2021-03-05-2102"
category = "strict"
first_wrong = 2021-03-05T21:02:00+08:00
back_at_level = 2021-03-05T21:08:00+08:00
why = "every service at the 60 s timeout"
"""


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "exclusions.toml"
    path.write_text(text, encoding="utf-8")
    return path


def entry(**changes: str) -> str:
    """ENTRY with some lines replaced: `key="new value as TOML"`, or None to drop the key."""
    lines = []
    for line in ENTRY.strip().splitlines():
        key = line.split(" = ")[0]
        if key in changes:
            if changes[key] is not None:
                lines.append(f"{key} = {changes[key]}")
            continue
        lines.append(line)
    return "\n".join(lines) + "\n"


def test_the_committed_file_holds_the_17_approved_windows():
    exclusions = read_exclusions(exclusions_path())

    assert len(exclusions) == 17
    categories = [exclusion.category for exclusion in exclusions]
    assert (
        categories.count(ExclusionCategory.STRICT),
        categories.count(ExclusionCategory.LOOSE),
    ) == (
        10,
        7,
    )
    by_name = {exclusion.name: exclusion for exclusion in exclusions}
    # The two choices the owner made by name: 03-04 from the telemetry, the 03-09 morning whole.
    assert by_name["2021-03-04-1010"].window_start == at(4, 9, 55)
    morning = by_name["2021-03-09-morning"]
    assert (morning.window_start, morning.window_end) == (at(8, 23, 58), at(9, 10, 45))
    assert exclusions == tuple(sorted(exclusions))


def test_the_categories_are_the_names_of_the_episode_rules():
    assert {category.value for category in ExclusionCategory} == {rule.name for rule in RULES}


def test_read_exclusions_of_a_valid_entry_derives_nothing_but_the_values(tmp_path):
    (exclusion,) = read_exclusions(write(tmp_path, ENTRY))

    assert exclusion == Exclusion(
        at(5, 21, 2), at(5, 21, 8), "2021-03-05-2102", ExclusionCategory.STRICT
    )


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (entry(category='"medium"'), r"category 'medium'\. Expected one of \['strict', 'loose'\]"),
        (
            entry(back_at_level="2021-03-05T21:02:00+08:00"),
            r"back_at_level 2021-03-05T21:02:00\+08:00 is not after first_wrong",
        ),
        (
            entry(back_at_level="2021-03-05T21:01:00+08:00"),
            r"back_at_level 2021-03-05T21:01:00\+08:00 is not after first_wrong",
        ),
        (
            entry(
                first_wrong="2021-03-14T10:00:00+08:00", back_at_level="2021-03-14T10:05:00+08:00"
            ),
            r"first_wrong 2021-03-14T10:00:00\+08:00 .* not both on a dataset day",
        ),
        (
            entry(first_wrong="2021-03-02T23:00:00+08:00"),
            r"first_wrong 2021-03-02T23:00:00\+08:00 .* not both on a dataset day",
        ),
        (
            entry(back_at_level="2021-03-08T10:05:00+08:00"),
            r"back_at_level 2021-03-08T10:05:00\+08:00 .* not both on a dataset day",
        ),
        (entry(first_wrong="2021-03-05T21:02:00"), r"first_wrong datetime\.datetime\(2021, 3, 5"),
        (entry(why='""'), r"why ''\. Expected a non-empty text"),
        (entry(name="7"), r"name 7\. Expected a non-empty text"),
        (entry(why=None), r"missing \['why'\], unknown \[\]"),
        (entry() + "day = 2021-03-05\n", r"missing \[\], unknown \['day'\]"),
        (ENTRY + ENTRY.replace("21:02", "22:02").replace("21:08", "22:08"), r"given twice"),
        ("version = 1\n" + ENTRY, r"unknown key\(s\) \['version'\]"),
        ("[[exclusion]\n", r"Cannot read the exclusions"),
    ],
)
def test_read_exclusions_refuses_an_invalid_file_naming_the_value(tmp_path, text, message):
    with pytest.raises(ExclusionFileError, match=message):
        read_exclusions(write(tmp_path, text))


def test_read_exclusions_refuses_two_windows_that_overlap_naming_both(tmp_path):
    # 21:02 to 21:08 ends at 21:23; 21:24 starts its window at 21:23: they share it.
    later = ENTRY.replace("2021-03-05-2102", "2021-03-05-2124").replace("21:02", "21:24")
    later = later.replace("21:08", "21:30")

    with pytest.raises(ExclusionFileError, match="2021-03-05-2102 .* and 2021-03-05-2124 .*"):
        read_exclusions(write(tmp_path, ENTRY + later))
    apart = later.replace("21:24", "21:25")
    assert len(read_exclusions(write(tmp_path, ENTRY + apart))) == 2


def test_read_exclusions_accepts_a_failure_starting_the_evening_before_a_dataset_day(tmp_path):
    text = entry(first_wrong="2021-03-08T23:59:00+08:00", back_at_level="2021-03-09T00:10:00+08:00")

    assert len(read_exclusions(write(tmp_path, text))) == 1


def test_read_exclusions_of_a_missing_file_names_it(tmp_path):
    with pytest.raises(ExclusionFileError, match="absent.toml"):
        read_exclusions(tmp_path / "absent.toml")


def test_no_rust_service_names_the_exclusion_file():
    root = repository_root()
    tracked = subprocess.run(
        ["git", "ls-files", "--", "service-*"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert any(name.endswith(".rs") for name in tracked)  # the check is not vacuous
    readers = [
        name
        for name in tracked
        if EXCLUSIONS_FILE.stem in (root / name).read_text(encoding="utf-8", errors="ignore")
    ]

    assert readers == []


def test_read_exclusions_of_a_file_without_entries_gives_none(tmp_path):
    assert read_exclusions(write(tmp_path, "# no unlabelled failure yet\n")) == ()


def test_a_refusal_names_the_file_and_the_entry(tmp_path):
    path = write(tmp_path, entry(category='"medium"'))

    with pytest.raises(ExclusionFileError) as refused:
        read_exclusions(path)

    assert str(refused.value).startswith(f"{path}, exclusion '2021-03-05-2102': category")
