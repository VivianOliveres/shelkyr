"""Evidence for the exclusion windows of the unlabelled user-facing episodes,
`just episode-evidence [<day> ...] [--output DIR]`.

The owner decided (`.claude/decisions/evaluation.md`, 2026-12-02, "A detection during an
unlabelled user-facing failure is left out of the score") that every episode of the rules of
`scoring.user_episodes` the labels do not explain gets an exclusion window, set by hand, on all
ten days; reading the tuning and eval days' business KPIs and telemetry for it is granted
there. No score is computed. The cases and their definitions are `scoring.episode_cases`; this
module writes them, with a mechanical first proposal each, for the windows to be set by hand
and reviewed before any file is committed.

Writes under `--output` (`DEFAULT_OUTPUT`): `cases.csv`, `minutes.csv`, `telemetry.csv`,
`incidents.csv`, `silences.csv` and `evidence.md`; nothing to the object store, Postgres or
MLflow. A re-run on the same data writes the same files. Times are UTC+8 wall time, as the
dataset writes them.

Exit codes: 0, the files are written; 1, a refusal raised on purpose (`EXPECTED_ERRORS`).
"""

import argparse
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from config import get_config
from replayer.isolation import ForeignEndpointError, require_shelkyr_endpoints
from scoring.day_roles import DAY_ROLES
from scoring.episode_cases import (
    ALLOWANCE,
    DAYS,
    LEVEL_FACTOR,
    MIN_REFERENCE_MINUTES,
    MINUTE,
    NEIGHBOUR,
    REFERENCE,
    SCAN,
    SPAN_MAX_HOLE,
    SR_DROP,
    START_MARGIN,
    TELEMETRY,
    TELEMETRY_MAX_HOLE,
    Case,
    Interval,
    day_cases,
    within,
)
from scoring.labels import read_dataset_incidents
from scoring.train_profile_report import local, markdown_table
from scoring.user_episodes import RULES, Episode
from storage.paths import partition_timezone
from storage.s3_client import MissingPartitionError, S3Client
from utils.logging import get_logger

logger = get_logger(__name__)

DEFAULT_OUTPUT = Path("~/.local/state/shelkyr/user-episodes")
EXIT_FAILED = 1
# The per-minute table of a section: this long around the wider span; a longer case shows
# only this long on each side of its onset and of its recovery.
TABLE_MARGIN = timedelta(minutes=15)
TABLE_MAX_ROWS = 120
TABLE_EDGE = timedelta(minutes=20)
# A telemetry series off in more of its reference minutes than this is noise: its lead is not
# reported in the summary (it stays in the tables).
NOISY_SHARE = 0.1
# The telemetry columns of the per-minute table (every series is in `minutes.csv`).
TABLE_SERIES = (
    "spans",
    "span_p90_ms",
    "tomcat_busy_threads",
    "mysql01_row_lock_time",
    "mysql02_threads_running",
    "access_log_lines",
    "tomcat_service_log_lines",
)
_MINUTE = timedelta(minutes=1)


class UnknownDayError(ValueError):
    """A day that is not a dataset day was asked for."""


EXPECTED_ERRORS: tuple[type[Exception], ...] = (
    UnknownDayError,
    ForeignEndpointError,
    MissingPartitionError,
)


def require_dataset_days(days: Sequence[date]) -> list[date]:
    """`days` sorted, each once. Raises `UnknownDayError` naming a day that is not a dataset day."""
    unknown = sorted({day for day in days if day not in DAY_ROLES})
    if unknown:
        raise UnknownDayError(
            f"{[str(day) for day in unknown]}: not a dataset day. "
            f"Expected days of {[str(day) for day in DAYS]}"
        )
    return sorted(set(days))


def _at(moment: datetime | None) -> str:
    return "" if moment is None else local(moment)


def _interval(interval: Interval | None) -> str:
    if interval is None:
        return ""
    return f"{local(interval[0])} to {local(interval[1])[-5:]}"


def _minutes(interval: Interval) -> float:
    return (interval[1] - interval[0]) / _MINUTE


def _incident_text(row: dict) -> str:
    incident = row["incident"]
    return f"{local(incident.t0)} {incident.component} {incident.reason}"


def labels_text(case: Case) -> str:
    """The labelled windows that overlap the rule span or the wider span, with the overlap."""
    parts = []
    for row in case.neighbours:
        overlap = row["span_overlap"]
        if overlap is not None:
            parts.append(f"{_incident_text(row)} ({_minutes(overlap):.0f} min)")
    return "; ".join(parts)


def first_lead(case: Case) -> str:
    """The telemetry series whose span starts first before the KPIs' wider span, if any, among
    those off in at most `NOISY_SHARE` of their reference minutes."""
    leading = [
        row
        for row in case.telemetry_spans
        if (row["lead_min"] or 0) > 0 and (row["reference_off_share"] or 0) <= NOISY_SHARE
    ]
    if not leading:
        return ""
    first = max(leading, key=lambda row: row["lead_min"])
    return f"{first['series']} {first['lead_min']:.0f} min"


def rule_span_minutes(case: Case) -> pl.DataFrame:
    return case.kpi.minutes.filter(within((case.kpi.start, case.kpi.end)))


def case_row(case: Case) -> dict[str, Any]:
    """One row of `cases.csv`."""
    kpi, inside = case.kpi, rule_span_minutes(case)
    traffic = inside.select(
        pl.col("services").median(), (pl.col("cnt") / pl.col("services")).median()
    ).row(0)
    row: dict[str, Any] = {
        "case": case.name,
        "day": str(case.day),
        "role": DAY_ROLES[case.day].value,
        "category": kpi.category,
        "explained_by_labels": case.explained,
    }
    for rule in RULES:
        bounds = kpi.rule_bounds(rule.name)
        row[f"{rule.name}_start"] = _at(bounds[0] if bounds else None)
        row[f"{rule.name}_end"] = _at(bounds[1] if bounds else None)
    return row | {
        "episodes": len(kpi.episodes),
        "span_start": local(kpi.span[0]),
        "span_end": local(kpi.span[1]),
        "onset_min": (kpi.start - kpi.span[0]) / _MINUTE,
        "tail_min": (kpi.span[1] - kpi.end) / _MINUTE,
        "span_capped": kpi.span[0] == kpi.scan[0] or kpi.span[1] == kpi.scan[1],
        "reference_minutes": kpi.level.minutes,
        "reference_cnt": kpi.level.cnt,
        "reference_mrt": kpi.level.mrt,
        "services_median": traffic[0],
        "requests_per_service_minute": traffic[1],
        "proposal_start": local(case.proposal[0]),
        "proposal_end": local(case.proposal[1]),
        "pieces": "; ".join(_interval(piece) for piece in case.pieces),
        "labelled_overlap": labels_text(case),
        "telemetry_lead": first_lead(case),
    }


def episode_row(episode: Episode) -> list[Any]:
    return [
        episode.rule,
        local(episode.start),
        local(episode.end),
        episode.qualifying_minutes,
        episode.max_services,
        episode.worst_sr,
        episode.max_mrt,
        episode.request_ratio,
    ]


def neighbour_rows(case: Case) -> list[dict[str, Any]]:
    """Rows of `incidents.csv` for one case."""
    rows = []
    for row in case.neighbours:
        incident = row["incident"]
        rows.append(
            {
                "case": case.name,
                "t0": local(incident.t0),
                "component": incident.component,
                "reason": incident.reason,
                "window": _interval((incident.window_start, incident.window_end)),
                "rule_overlap": _interval(row["rule_overlap"]),
                "rule_overlap_min": _minutes(row["rule_overlap"]) if row["rule_overlap"] else 0.0,
                "span_overlap": _interval(row["span_overlap"]),
                "span_overlap_min": _minutes(row["span_overlap"]) if row["span_overlap"] else 0.0,
                "window_ends_before_span_min": row["gap_before_min"],
                "window_starts_after_span_min": row["gap_after_min"],
            }
        )
    return rows


def telemetry_rows(case: Case) -> list[dict[str, Any]]:
    return [
        {
            "case": case.name,
            **row,
            "onset": _at(row["onset"]),
            "recovery": _at(row["recovery"]),
        }
        for row in case.telemetry_spans
    ]


def minute_frame(case: Case) -> pl.DataFrame:
    """The case's minutes: KPIs and telemetry, in UTC+8 wall time."""
    joined = case.kpi.minutes.join(case.telemetry, on=MINUTE, how="left", validate="1:1")
    return joined.select(
        pl.lit(case.name).alias("case"),
        pl.col(MINUTE).map_batches(_local_minutes, return_dtype=pl.String).alias("minute_utc8"),
        pl.exclude(MINUTE),
    )


def _local_minutes(minutes: pl.Series) -> pl.Series:
    return minutes.dt.convert_time_zone(str(partition_timezone())).dt.strftime("%Y-%m-%d %H:%M")


def table_minutes(case: Case) -> pl.DataFrame:
    """The minutes shown in a section: around the wider span, its edges only when long."""
    lo, hi = case.kpi.span
    shown = case.kpi.minutes.filter(within((lo - TABLE_MARGIN, hi + TABLE_MARGIN)))
    if shown.height > TABLE_MAX_ROWS:
        onset = within((lo - TABLE_MARGIN, lo + TABLE_EDGE))
        shown = shown.filter(onset | within((hi - TABLE_EDGE, hi + TABLE_MARGIN)))
    return shown.join(case.telemetry, on=MINUTE, how="left", validate="1:1").sort(MINUTE)


def minute_table(case: Case) -> str:
    frame = table_minutes(case)
    columns = [
        "services", "cnt", "sr_min", "sr_median", "mrt_median", "strict_failing",
        "loose_failing", "sr_drop_services", "mrt_ratio", "cnt_ratio", "off", *TABLE_SERIES,
    ]  # fmt: skip
    rows, previous = [], None
    for row in frame.iter_rows(named=True):
        if previous is not None and row[MINUTE] - previous > _MINUTE:
            rows.append(["..."] + [""] * len(columns))
        rows.append([local(row[MINUTE])[-5:], *(_short(row[c]) for c in columns)])
        previous = row[MINUTE]
    header = ["minute", *columns]
    return markdown_table(header, rows)


def _short(value: Any) -> Any:
    if isinstance(value, bool):
        return "OFF" if value else ""
    if isinstance(value, float):
        return f"{value:.2f}" if abs(value) < 10 else f"{value:.0f}"
    return value


EPISODE_HEADER = (
    "rule", "start", "end", "qualifying min", "max services", "worst sr", "max mrt",
    "request ratio",
)  # fmt: skip
TELEMETRY_HEADER = (
    "series", "reference median", "reference off share", "off before", "inside", "after",
    "onset", "recovery", "lead min", "lag min",
)  # fmt: skip


def facts(case: Case) -> list[str]:
    """The bullet lines of a section: spans, reference, traffic, mechanical proposal."""
    kpi, row = case.kpi, case_row(case)
    rule = (kpi.start, kpi.end)
    reference = "none (too few minutes): only the absolute test applies"
    if kpi.level.mrt is not None and kpi.level.cnt is not None:
        reference = (
            f"{kpi.level.minutes} min, system mrt median {kpi.level.mrt:.0f} ms, "
            f"cnt {kpi.level.cnt:.0f}"
        )
    capped = " (capped at the scan)" if row["span_capped"] else ""
    return [
        f"- Rule span: {_interval(rule)} ({_minutes(rule):.0f} min). Wider span (a KPI off): "
        f"{_interval(kpi.span)}: onset {row['onset_min']:.0f} min before, tail "
        f"{row['tail_min']:.0f} min after{capped}.",
        f"- Reference {_interval((kpi.scan[0] - REFERENCE, kpi.scan[0]))}: {reference}.",
        f"- Traffic in the rule span: median {row['services_median']} services with a row, "
        f"{_short(row['requests_per_service_minute'])} requests per service-minute.",
        f"- Mechanical proposal: {_interval(case.proposal)}; outside the labelled windows: "
        f"{row['pieces'] or 'nothing'}.",
    ]


def telemetry_table(case: Case) -> str:
    rows = [
        [
            r["series"], r["reference_median"], r["reference_off_share"], r["off_before"],
            r["off_inside"], r["off_after"], _at(r["onset"])[-5:], _at(r["recovery"])[-5:],
            r["lead_min"], r["lag_min"],
        ]
        for r in case.telemetry_spans
    ]  # fmt: skip
    return markdown_table(TELEMETRY_HEADER, rows)


def case_section(case: Case) -> str:
    kpi = case.kpi
    return "\n".join(
        [
            f"## {case.name}: {kpi.category}, {case.day} ({DAY_ROLES[case.day].value})",
            "",
            markdown_table(EPISODE_HEADER, [episode_row(episode) for episode in kpi.episodes]),
            *facts(case),
            "",
            f"Labelled incidents within {NEIGHBOUR}:",
            "",
            _neighbour_table(case),
            f"Telemetry (off: x{LEVEL_FACTOR:g} or /{LEVEL_FACTOR:g} of its reference median, "
            "+1 on both):",
            "",
            telemetry_table(case),
            "Per minute (UTC+8):",
            "",
            minute_table(case),
        ]
    )


def _neighbour_table(case: Case) -> str:
    rows = neighbour_rows(case)
    if not rows:
        return "None.\n"
    header = ["t0", "component", "reason", "window", "overlap with rule span", "with wider span"]
    return markdown_table(
        header,
        [
            [r["t0"], r["component"], r["reason"], r["window"],
             f"{r['rule_overlap']} ({r['rule_overlap_min']:.0f} min)" if r["rule_overlap"] else "",
             f"{r['span_overlap']} ({r['span_overlap_min']:.0f} min)" if r["span_overlap"] else ""]
            for r in rows
        ],
    )  # fmt: skip


def summary_rows(cases: Sequence[Case]) -> list[list[Any]]:
    keys = ["case", "role", "category", "span_start", "span_end", "proposal_start",
            "proposal_end", "pieces", "labelled_overlap", "telemetry_lead"]  # fmt: skip
    rows = []
    for case in cases:
        row = case_row(case)
        rule = _interval((case.kpi.start, case.kpi.end))
        rows.append([row["case"], row["role"], row["category"], rule, *(row[k] for k in keys[3:])])
    return rows


def definitions() -> str:
    return "\n".join(
        [
            "## Definitions (`scoring.episode_cases`)",
            "",
            f"- Scan: {SCAN} before the first episode of a case and after its last. Reference: "
            f"the {REFERENCE} before the scan, labelled windows and episodes taken out; at "
            f"least {MIN_REFERENCE_MINUTES} minutes, else only the absolute test applies.",
            f"- A minute is off (OFF) when a service fails the loose per-service test, or a "
            f"service's sr is {SR_DROP:g} points or more under its reference median, or the "
            f"system's median mrt or total cnt is x{LEVEL_FACTOR:g} or /{LEVEL_FACTOR:g} of "
            "its reference. A minute without a row is never off.",
            f"- Wider span: the rule span extended through off minutes, holes of at most "
            f"{SPAN_MAX_HOLE} minute, within the scan. Telemetry spans the same way, holes of "
            f"at most {TELEMETRY_MAX_HOLE} minutes; lead: minutes before the wider span.",
            f"- Mechanical proposal: {START_MARGIN} before the wider span to {ALLOWANCE} after "
            "it, minus every labelled detection window. Labelled incidents listed within "
            f"{NEIGHBOUR} of the wider span.",
            f"- Telemetry series: {', '.join(series.name for series in TELEMETRY)}.",
            "",
        ]
    )


def render(cases: Sequence[Case], gaps: dict[date, list[Interval]]) -> str:
    """`evidence.md`: the summary, the unexplained cases one section each, the explained apart."""
    open_cases = [case for case in cases if not case.explained]
    explained = [case for case in cases if case.explained]
    header = ["case", "role", "category", "rule span", "wider start", "wider end",
              "proposal start", "proposal end", "outside labelled windows", "labelled overlap",
              "first telemetry lead"]  # fmt: skip
    silent = [
        [str(day), _interval(gap), f"{_minutes(gap):.0f}"] for day in gaps for gap in gaps[day]
    ]
    parts = [
        f"Day roles: train, tuning and eval ({', '.join(str(day) for day in gaps)}). The tuning "
        "and eval days' business KPIs and telemetry read under the owner's grant "
        "(.claude/decisions/evaluation.md, 2026-12-02); nothing scored. Times UTC+8.",
        "",
        "# Unlabelled user-facing episodes: evidence for their exclusion windows",
        "",
        definitions(),
        "## Cases not explained by the labels",
        "",
        markdown_table(header, summary_rows(open_cases)),
        "## Cases inside labelled windows (no exclusion)",
        "",
        markdown_table(header, summary_rows(explained)),
        "## Silences (no business KPI row from any service), apart",
        "",
        markdown_table(["day", "silence", "minutes"], silent),
        *(case_section(case) for case in open_cases),
    ]
    return "\n".join(parts)


def write_report(
    output: Path, cases: Sequence[Case], gaps: dict[date, list[Interval]]
) -> list[Path]:
    """Write the CSV files and `evidence.md` under `output`; returns the paths written."""
    output.mkdir(parents=True, exist_ok=True)
    frames = {
        "cases.csv": pl.DataFrame([case_row(case) for case in cases], infer_schema_length=None),
        "minutes.csv": pl.concat([minute_frame(case) for case in cases], how="diagonal_relaxed")
        if cases
        else pl.DataFrame(),
        "telemetry.csv": pl.DataFrame(
            [row for case in cases for row in telemetry_rows(case)], infer_schema_length=None
        ),
        "incidents.csv": pl.DataFrame(
            [row for case in cases for row in neighbour_rows(case)], infer_schema_length=None
        ),
        "silences.csv": pl.DataFrame(
            [
                {"day": str(d), "start": local(g[0]), "end": local(g[1])}
                for d in gaps
                for g in gaps[d]
            ],
            schema={"day": pl.String, "start": pl.String, "end": pl.String},
        ),
    }
    written = []
    for name, frame in frames.items():
        frame.write_csv(output / name)
        written.append(output / name)
    (output / "evidence.md").write_text(render(cases, gaps), encoding="utf-8")
    return [*written, output / "evidence.md"]


def run(s3: S3Client, days: Sequence[date], output: Path) -> list[Path]:
    """Every case of `days`, one day at a time, written under `output`."""
    incidents = sorted(read_dataset_incidents(s3, list(DAYS)))
    cases: list[Case] = []
    gaps: dict[date, list[Interval]] = {}
    for day in days:
        found, gaps[day] = day_cases(s3, day, incidents)
        cases += found
    paths = write_report(output, cases, gaps)
    for path in paths:
        logger.info("Wrote %s", path)
    return paths


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evidence for the exclusion windows of the unlabelled user-facing episodes"
    )
    parser.add_argument(
        "days", nargs="*", type=date.fromisoformat, help="Dataset days (default: all ten)"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Directory of the CSV and Markdown files",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    config = get_config()
    try:
        days = require_dataset_days(args.days or DAYS)
        require_shelkyr_endpoints(config)
        run(S3Client.from_config(config), days, args.output.expanduser())
    except EXPECTED_ERRORS as error:
        logger.error("Episode evidence refused by %s: %s", type(error).__name__, error)
        return EXIT_FAILED
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
