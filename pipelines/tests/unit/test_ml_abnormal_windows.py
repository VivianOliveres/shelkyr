"""The fit-only list of abnormal windows (`ml.abnormal_windows`,
`scenarios/bank-fit-abnormal.toml`): the committed file, each refusal naming the offending
value, and that no Rust service names the file. That no scoring or publishing module reaches
the reader is held by `test_replayer_labels_guard.py`."""

import hashlib
import subprocess
from datetime import UTC, date, datetime

import pytest

from ml.abnormal_windows import (
    ABNORMAL_WINDOWS_FILE,
    AbnormalWindowFileError,
    abnormal_windows_path,
    abnormal_windows_sha256,
    read_abnormal_windows,
)
from scoring.catalogue import repository_root
from scoring.day_roles import DAY_ROLES, DayRole
from storage.paths import partition_date


def entry(**changes: str) -> str:
    """One `[[window]]`, its values TOML literals, with `changes` applied (a key given as
    `None` is left out)."""
    values = {
        "id": '"ig02-2021-03-05-0354"',
        "component": '"IG02"',
        "start": "2021-03-05T03:54:00+08:00",
        "end": "2021-03-05T04:07:00+08:00",
        "reason": '"JVM CPU load then CPU at 100 %"',
        **changes,
    }
    return "[[window]]\n" + "".join(
        f"{key} = {value}\n" for key, value in values.items() if value != "None"
    )


def write(tmp_path, text: str):
    path = tmp_path / "abnormal.toml"
    path.write_text(text, encoding="utf-8")
    return path


# --- The committed file -------------------------------------------------------------------


def test_committed_file_lists_the_three_ig02_cpu_episodes_of_the_train_days():
    windows = read_abnormal_windows(abnormal_windows_path())

    assert [(w.component, w.start.astimezone(UTC), w.end.astimezone(UTC)) for w in windows] == [
        ("IG02", datetime(2021, 3, 4, 19, 54, tzinfo=UTC), datetime(2021, 3, 4, 20, 7, tzinfo=UTC)),
        ("IG02", datetime(2021, 3, 5, 2, 1, tzinfo=UTC), datetime(2021, 3, 5, 2, 14, tzinfo=UTC)),
        (
            "IG02",
            datetime(2021, 3, 5, 11, 24, tzinfo=UTC),
            datetime(2021, 3, 5, 11, 30, tzinfo=UTC),
        ),
    ]
    assert {DAY_ROLES[partition_date(w.start)] for w in windows} == {DayRole.TRAIN}


def test_committed_file_says_who_reads_it_and_that_it_is_not_the_exclusion_list():
    header = abnormal_windows_path().read_text(encoding="utf-8")

    assert "fit step only" in header
    assert "never read by the scoring" in header
    assert "stays a false positive" in header
    assert "not the exclusion list" in header


# --- A valid file -------------------------------------------------------------------------


def test_read_abnormal_windows_gives_each_window_earliest_first(tmp_path):
    later = entry(id='"later"', start="2021-03-05T10:01:00+08:00", end="2021-03-05T10:14:00+08:00")

    windows = read_abnormal_windows(write(tmp_path, later + entry()))

    assert [w.id for w in windows] == ["ig02-2021-03-05-0354", "later"]
    first = windows[0]
    assert (first.component, first.reason) == ("IG02", "JVM CPU load then CPU at 100 %")
    assert first.start == datetime(2021, 3, 4, 19, 54, tzinfo=UTC)
    assert first.end == datetime(2021, 3, 4, 20, 7, tzinfo=UTC)


def test_read_abnormal_windows_of_a_file_without_windows_gives_none(tmp_path):
    assert read_abnormal_windows(write(tmp_path, "# nothing abnormal listed\n")) == ()


def test_abnormal_windows_sha256_is_the_hash_of_the_file_bytes(tmp_path):
    path = write(tmp_path, entry())

    assert abnormal_windows_sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()


# --- The refusals -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("changes", "named"),
    [
        ({"component": '"dockerA1"'}, "'dockerA1'"),  # a host the rules do not read
        ({"component": '"IG"'}, "'IG'"),  # a type, not a component
        ({"component": "2"}, "2"),
        ({"start": "2021-03-05T03:54:00"}, ": start datetime"),  # no offset
        ({"end": '"2021-03-05T04:07:00+08:00"'}, ": end '2021"),  # a string, not a time
        ({"end": "2021-03-05T03:54:00+08:00"}, "not after start"),
        ({"reason": '" "'}, "reason"),
        ({"id": '""'}, "id ''"),
        ({"reason": "None"}, r"missing \['reason'\]"),
        ({"note": '"x"'}, r"unknown \['note'\]"),
    ],
)
def test_read_abnormal_windows_refuses_an_invalid_window_naming_the_value(tmp_path, changes, named):
    with pytest.raises(AbnormalWindowFileError, match=named):
        read_abnormal_windows(write(tmp_path, entry(**changes)))


@pytest.mark.parametrize(
    ("start", "end", "named"),
    [
        ("2021-03-09T10:00:00+08:00", "2021-03-09T10:10:00+08:00", "2021-03-09 \\(tuning\\)"),
        ("2021-03-23T10:00:00+08:00", "2021-03-23T10:10:00+08:00", "2021-03-23 \\(eval\\)"),
        ("2021-03-07T23:55:00+08:00", "2021-03-08T00:05:00+08:00", "2021-03-08 \\(no role\\)"),
        ("2021-03-08T10:00:00+08:00", "2021-03-08T10:10:00+08:00", "2021-03-08 \\(no role\\)"),
    ],
)
def test_read_abnormal_windows_refuses_a_window_off_the_train_days_naming_the_day(
    tmp_path, start, end, named
):
    with pytest.raises(AbnormalWindowFileError, match=named):
        read_abnormal_windows(write(tmp_path, entry(start=start, end=end)))


@pytest.mark.parametrize(
    "changes",
    [
        {"component": '"dockerA1"'},
        {"start": "2021-03-05T03:54:00"},
        {"end": "2021-03-05T04:07:00"},
        {"end": "2021-03-05T03:50:00+08:00"},
        {"start": "2021-03-09T10:00:00+08:00", "end": "2021-03-09T10:10:00+08:00"},
    ],
)
def test_a_refusal_names_the_file_and_the_window(tmp_path, changes):
    path = write(tmp_path, entry(**changes))

    with pytest.raises(AbnormalWindowFileError) as refused:
        read_abnormal_windows(path)

    assert str(refused.value).startswith(f"{path}, window 'ig02-2021-03-05-0354': ")


def test_read_abnormal_windows_refuses_an_id_given_twice(tmp_path):
    with pytest.raises(AbnormalWindowFileError, match="'ig02-2021-03-05-0354'"):
        read_abnormal_windows(write(tmp_path, entry() + entry()))


def test_read_abnormal_windows_refuses_another_top_level_key(tmp_path):
    with pytest.raises(AbnormalWindowFileError, match="unknown key\\(s\\) \\['exclusion'\\]"):
        read_abnormal_windows(write(tmp_path, "[[exclusion]]\nname = 'x'\n"))


def test_read_abnormal_windows_refuses_window_that_is_not_an_array_of_tables(tmp_path):
    with pytest.raises(AbnormalWindowFileError, match="Expected an array of \\[\\[window\\]\\]"):
        read_abnormal_windows(write(tmp_path, "window = 3\n"))


def test_read_abnormal_windows_of_a_missing_file_names_it(tmp_path):
    with pytest.raises(AbnormalWindowFileError, match="absent.toml"):
        read_abnormal_windows(tmp_path / "absent.toml")


def test_read_abnormal_windows_of_malformed_toml_names_the_file(tmp_path):
    with pytest.raises(AbnormalWindowFileError, match="abnormal.toml"):
        read_abnormal_windows(write(tmp_path, "[[window]\n"))


def test_a_train_day_window_is_accepted_on_every_train_day(tmp_path):
    train = [day for day, role in DAY_ROLES.items() if role is DayRole.TRAIN]
    text = "".join(
        entry(id=f'"w{d.day}"', start=f"{d}T10:00:00+08:00", end=f"{d}T10:10:00+08:00")
        for d in train
    )

    windows = read_abnormal_windows(write(tmp_path, text))

    assert [partition_date(w.start) for w in windows] == train
    assert date(2021, 3, 4) in train


# --- Who reads it -------------------------------------------------------------------------


def test_no_rust_service_names_the_abnormal_window_file():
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
        if ABNORMAL_WINDOWS_FILE.stem in (root / name).read_text(encoding="utf-8", errors="ignore")
    ]

    assert readers == []
