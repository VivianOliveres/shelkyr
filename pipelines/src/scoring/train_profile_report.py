"""The files of the train-day profile (`scoring.train_profile`): the tables computed from its
windows and episodes, as CSV and one Markdown page.

Every rate is printed with its counts; the visible rate of the incidents with a percentile
bootstrap interval resampled by incident, and so is its difference with the control rate
(each incident against its own control windows). The delay quantiles are the scoring
module's. The first line of the page names the day role it describes.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ml.evaluation import bootstrap_ci
from scoring.detection import (
    BOOTSTRAP_CONFIDENCE,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    DELAY_QUANTILE_METHOD,
    DELAY_QUANTILES,
    Incident,
)
from scoring.user_episodes import RULES, Episode, covered, nearest_incidents
from scoring.visibility import (
    CONTROL_MARGIN,
    CONTROLS_PER_INCIDENT,
    MIN_REFERENCE_POINTS,
    REASON_KPI_PATTERNS,
    REFERENCE_SPAN,
    Z_THRESHOLDS,
    Interval,
)
from storage.paths import partition_bounds, partition_date, partition_timezone

VIEWS = {
    "any": "any series of the component",
    "reason": "the series the reason names",
    "app": "the business KPIs, any service",
}
_MINUTE = timedelta(minutes=1)


@dataclass(frozen=True)
class EpisodeRecord:
    episode: Episode
    overlap: tuple[Incident, ...]  # the incidents whose detection window it overlaps


@dataclass(frozen=True)
class Profile:
    days: list[date]
    incidents: list[Incident]
    windows: pl.DataFrame  # one row per incident or control window (`train_profile.window_row`)
    episodes: list[EpisodeRecord]
    silences: list[Interval]
    examined: list[tuple[str, Episode]]
    components: pl.DataFrame  # one row per (examined episode, component)
    kpi_names: pl.DataFrame  # `cmdb_id`, `kpi_name`: every container series read


def local(moment: datetime) -> str:
    """UTC+8 wall time, as the dataset writes it."""
    return moment.astimezone(partition_timezone()).strftime("%Y-%m-%d %H:%M")


def visible_column(view: str, threshold: float) -> str:
    return f"{view}_z{threshold:g}"


def _mean(_labels: Any, scores: Any) -> float:
    return float(np.mean(scores))


def mean_interval(values: Sequence[float]) -> tuple[float, float] | None:
    """The percentile bootstrap interval of the mean of `values`, one value per incident."""
    if not values:
        return None
    return bootstrap_ci(
        _mean,
        np.ones(len(values)),
        np.asarray(values, dtype=float),
        n_resamples=BOOTSTRAP_RESAMPLES,
        seed=BOOTSTRAP_SEED,
        confidence=BOOTSTRAP_CONFIDENCE,
    )


def rate_text(visible: int, scored: int) -> str:
    """`k/n (p%)`; `0/0` when nothing could be scored."""
    if not scored:
        return "0/0"
    return f"{visible}/{scored} ({100 * visible / scored:.0f}%)"


def interval_text(interval: tuple[float, float] | None) -> str:
    return "" if interval is None else f"[{100 * interval[0]:.0f}, {100 * interval[1]:.0f}]"


def counts(frame: pl.DataFrame, column: str) -> tuple[int, int]:
    """(visible, scored) of `column`: null is a window where no series could be scored."""
    scored = frame.filter(pl.col(column).is_not_null())
    return int(scored[column].sum()), scored.height


def incident_differences(windows: pl.DataFrame, column: str) -> list[float]:
    """Per scored incident with a scored control, in the order of their ids: visible (0 or 1)
    minus the visible rate of its own control windows."""
    controls = (
        windows.filter(pl.col("kind") == "control", pl.col(column).is_not_null())
        .group_by("incident")
        .agg(pl.col(column).cast(pl.Float64).mean().alias("control"))
    )
    incidents = windows.filter(pl.col("kind") == "incident", pl.col(column).is_not_null())
    paired = incidents.join(controls, on="incident", how="inner", validate="1:1").sort("incident")
    return (paired[column].cast(pl.Float64) - paired["control"]).to_list()


def headline_rows(windows: pl.DataFrame) -> list[list[str]]:
    """One row per (view, threshold): incidents and controls, visible over scored."""
    incident = windows.filter(pl.col("kind") == "incident")
    control = windows.filter(pl.col("kind") == "control")
    quiet = control.filter(~pl.col("in_unlabelled_episode"))
    rows = []
    for view in VIEWS:
        for threshold in Z_THRESHOLDS:
            column = visible_column(view, threshold)
            seen, scored = counts(incident, column)
            values = incident.filter(pl.col(column).is_not_null())[column].cast(pl.Float64)
            differences = incident_differences(windows, column)
            rows.append(
                [
                    view,
                    f"{threshold:g}",
                    rate_text(seen, scored),
                    interval_text(mean_interval(values.to_list())),
                    rate_text(*counts(control, column)),
                    rate_text(*counts(quiet, column)),
                    f"{100 * float(np.mean(differences)):+.0f}" if differences else "",
                    interval_text(mean_interval(differences)),
                ]
            )
    return rows


def delay_rows(windows: pl.DataFrame) -> list[list[str]]:
    """Per (view, threshold): the delay from t0 to the first deviating point of the visible
    incidents, in minutes, by the scoring module's quantiles."""
    incident = windows.filter(pl.col("kind") == "incident")
    rows = []
    for view in VIEWS:
        for threshold in Z_THRESHOLDS:
            delays = incident[f"{visible_column(view, threshold)}_delay_min"].drop_nulls().to_list()
            if delays:
                quantiles = np.quantile(
                    delays, list(DELAY_QUANTILES.values()), method=DELAY_QUANTILE_METHOD
                )
                shown = [f"{value:+.1f}" for value in quantiles]
            else:
                shown = [""] * len(DELAY_QUANTILES)
            rows.append([view, f"{threshold:g}", str(len(delays)), *shown])
    return rows


def group_rows(windows: pl.DataFrame, group: str, threshold: float) -> list[list[str]]:
    """Per value of `group`: the incidents, then per view the incidents' and the controls'
    visible over scored."""
    rows = []
    for value in sorted(windows[group].unique().to_list()):
        part = windows.filter(pl.col(group) == value)
        incident = part.filter(pl.col("kind") == "incident")
        control = part.filter(pl.col("kind") == "control")
        row = [str(value), str(incident.height)]
        for view in VIEWS:
            column = visible_column(view, threshold)
            row += [rate_text(*counts(incident, column)), rate_text(*counts(control, column))]
        rows.append(row)
    return rows


def testability_rows(windows: pl.DataFrame) -> list[list[str]]:
    """Per view and kind of window: windows with no scored series, the median number of
    series and of scored series, and the windows where a constant series changed level."""
    rows = []
    for view in VIEWS:
        for kind in ("incident", "control"):
            part = windows.filter(pl.col("kind") == kind)
            unscored = part.filter(pl.col(f"{view}_scored") == 0).height
            changed = int(part[f"{view}_level_change"].sum())
            rows.append(
                [
                    view,
                    kind,
                    str(part.height),
                    str(unscored),
                    f"{part[f'{view}_series'].median():.0f}",
                    f"{part[f'{view}_scored'].median():.0f}",
                    rate_text(changed, part.height),
                ]
            )
    return rows


def mapping_frame(kpi_names: pl.DataFrame) -> pl.DataFrame:
    """Per (reason, component kind): how many KPI names the reason's patterns match."""
    kinds = (
        kpi_names.with_columns(pl.col("cmdb_id").str.replace(r"\d+$", "").alias("component_kind"))
        .select("component_kind", "kpi_name")
        .unique()
    )
    rows = []
    for reason, patterns in REASON_KPI_PATTERNS.items():
        matched = kinds.filter(pl.col("kpi_name").str.contains_any(list(patterns)))
        for kind in sorted(kinds["component_kind"].unique().to_list()):
            names = sorted(matched.filter(pl.col("component_kind") == kind)["kpi_name"].to_list())
            rows.append(
                {
                    "reason": reason,
                    "patterns": " | ".join(patterns),
                    "component_kind": kind,
                    "kpi_names": len(names),
                    "examples": "; ".join(names[:4]),
                }
            )
    return pl.DataFrame(rows)


def episode_frame(records: Sequence[EpisodeRecord], incidents: Sequence[Incident]) -> pl.DataFrame:
    """One row per episode of each rule, in UTC+8 wall time."""
    rows = []
    for record in records:
        episode = record.episode
        before, after = nearest_incidents(episode.start, episode.end, incidents)
        ratio = episode.request_ratio
        rows.append(
            {
                "rule": episode.rule,
                "day": str(partition_date(episode.start)),
                "start": local(episode.start),
                "end": local(episode.end),
                "minutes": episode.minutes,
                "qualifying_minutes": episode.qualifying_minutes,
                "max_services": episode.max_services,
                "services": episode.services,
                "worst_sr": episode.worst_sr,
                "max_mrt": episode.max_mrt,
                "requests": episode.requests,
                "expected_requests": episode.expected_requests,
                "request_ratio": ratio,
                "labelled": bool(record.overlap),
                "overlapping": "; ".join(_incident_text(i) for i in record.overlap),
                "after_incident_min": _gap(before.t0, episode.start) if before else None,
                "incident_before": _incident_text(before) if before else "",
                "before_incident_min": _gap(episode.end, after.t0) if after else None,
                "incident_after": _incident_text(after) if after else "",
            }
        )
    return pl.DataFrame(rows, infer_schema_length=None)


def _gap(earlier: datetime, later: datetime) -> float:
    return (later - earlier) / _MINUTE


def _incident_text(incident: Incident) -> str:
    return f"{local(incident.t0)} {incident.component} {incident.reason}"


def totals_rows(profile: Profile) -> list[list[str]]:
    """Per rule and day: unlabelled episodes, their minutes, the day's normal period and the
    share of it they cover; and the day's silences."""
    windows = [(i.window_start, i.window_end) for i in profile.incidents]
    rows = []
    for day in profile.days:
        bounds = partition_bounds(day)
        normal = (bounds[1] - bounds[0] - covered(bounds, windows)) / _MINUTE
        silent = covered(bounds, profile.silences) / _MINUTE
        for rule in RULES:
            mine = [
                r.episode
                for r in profile.episodes
                if r.episode.rule == rule.name
                and not r.overlap
                and partition_date(r.episode.start) == day
            ]
            minutes = covered(bounds, [(e.start, e.end) for e in mine]) / _MINUTE
            rows.append(
                [
                    str(day),
                    rule.name,
                    str(len(mine)),
                    f"{minutes:.0f}",
                    f"{normal:.0f}",
                    f"{100 * minutes / normal:.1f}%",
                    f"{silent:.0f}",
                ]
            )
    return rows


def markdown_table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(_cell(value) for value in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.1f}"
    return str(value).replace("|", "\\|")


def _section(title: str, *parts: str) -> str:
    return "\n".join([f"## {title}", "", *parts, ""])


def _definitions(profile: Profile) -> str:
    return _section(
        "Definitions (fixed before any result was read)",
        f"- Window: the detection window of the scoring module around t0. Reference: the "
        f"{REFERENCE_SPAN} before it, every labelled detection window taken out; at least "
        f"{MIN_REFERENCE_POINTS} points, else the series is sparse and not scored.",
        "- Robust z: |value - median| / (1.4826 MAD); MAD 0: 1.2533 x mean absolute "
        "deviation; both 0: constant, not scored, level change reported apart.",
        f"- Thresholds {', '.join(f'{t:g}' for t in Z_THRESHOLDS)}, all reported; none chosen.",
        f"- Controls: {CONTROLS_PER_INCIDENT} per incident, same component and UTC+8 day, "
        f"windows at least {CONTROL_MARGIN} from every labelled window, seeded.",
        f"- Incidents on the days profiled: {_profiled(profile)}.",
    )


def _profiled(profile: Profile) -> int:
    return sum(1 for incident in profile.incidents if partition_date(incident.t0) in profile.days)


def _visibility(profile: Profile) -> str:
    windows = profile.windows
    parts = [
        markdown_table(
            [
                "view",
                "z",
                "incidents visible",
                "95% CI (%)",
                "controls visible",
                "controls outside unlabelled episodes",
                "difference (pts)",
                "95% CI (pts)",
            ],
            headline_rows(windows),
        ),
        "Views: " + "; ".join(f"`{k}` {v}" for k, v in VIEWS.items()) + ".",
        "",
        "Not testable and level changes:",
        "",
        markdown_table(
            [
                "view",
                "window",
                "windows",
                "no scored series",
                "series (median)",
                "scored (median)",
                "constant series changed",
            ],
            testability_rows(windows),
        ),
        "Delay from t0 to the first deviating point of the visible incidents (minutes):",
        "",
        markdown_table(["view", "z", "visible", *DELAY_QUANTILES], delay_rows(windows)),
    ]
    return _section("Measurement 1: incident visibility", *parts)


def _breakdowns(profile: Profile) -> str:
    header = ["", "incidents"] + [f"{v} {k}" for v in VIEWS for k in ("incidents", "controls")]
    parts = []
    for group, title in (("reason", "By reason"), ("component_kind", "By component kind")):
        for threshold in Z_THRESHOLDS:
            parts += [
                f"{title}, z >= {threshold:g}:",
                "",
                markdown_table([group, *header[1:]], group_rows(profile.windows, group, threshold)),
            ]
    return _section("Breakdowns (counts are small)", *parts)


def _incident_list(profile: Profile) -> str:
    incident = profile.windows.filter(pl.col("kind") == "incident").sort("t0")
    rows = [
        [
            row["incident"],
            local(row["t0"]),
            row["component"],
            row["reason"],
            *[row[visible_column(view, 10.0)] for view in VIEWS],
            *[row[f"{view}_max_z"] for view in VIEWS],
        ]
        for row in incident.iter_rows(named=True)
    ]
    header = ["id", "t0 (UTC+8)", "component", "reason"]
    header += [f"{v} z>=10" for v in VIEWS] + [f"{v} max z" for v in VIEWS]
    return _section("Every incident (z >= 10; empty: not testable)", markdown_table(header, rows))


def _episodes(profile: Profile, episodes: pl.DataFrame) -> str:
    shown = episodes.select(
        "rule", "start", "end", "minutes", "max_services", "worst_sr", "max_mrt",
        "request_ratio", "labelled", "after_incident_min", "before_incident_min",
    )  # fmt: skip
    silences = [[local(lo), local(hi), f"{(hi - lo) / _MINUTE:.0f}"] for lo, hi in profile.silences]
    header = ["day", "rule", "unlabelled", "minutes", "normal minutes", "share", "silent minutes"]
    parts = [
        markdown_table(shown.columns, shown.rows()),
        "Totals of the unlabelled episodes:",
        "",
        markdown_table(header, totals_rows(profile)),
        "Silences (no business KPI row from any service), apart:",
        "",
        markdown_table(["start", "end", "minutes"], silences),
    ]
    return _section("Measurement 2: user-facing episodes (UTC+8)", *parts)


def _components(profile: Profile) -> str:
    parts = []
    for name, episode in profile.examined:
        part = profile.components.filter(pl.col("episode") == name).sort(
            "deviating_z10", descending=True
        )
        parts += [
            f"{name}: {local(episode.start)} to {local(episode.end)}, window of its start:",
            "",
            markdown_table(part.drop("episode").columns, part.drop("episode").rows()),
        ]
    return _section("Components moving with the largest unlabelled episodes", *parts)


def write_report(output: Path, profile: Profile) -> list[Path]:
    """Write the CSV files and `report.md` under `output`; returns the paths written."""
    output.mkdir(parents=True, exist_ok=True)
    episodes = episode_frame(profile.episodes, profile.incidents)
    windows = profile.windows.with_columns(
        pl.col("t0").dt.convert_time_zone(str(partition_timezone()))
    )
    frames: dict[str, pl.DataFrame] = {
        "windows.csv": windows,
        "episodes.csv": episodes,
        "episode_components.csv": profile.components,
        "reason_series.csv": mapping_frame(profile.kpi_names),
        "silences.csv": pl.DataFrame(
            {
                "start": [local(lo) for lo, _ in profile.silences],
                "end": [local(hi) for _, hi in profile.silences],
                "minutes": [(hi - lo) / _MINUTE for lo, hi in profile.silences],
            }
        ),
    }
    written = []
    for name, frame in frames.items():
        frame.write_csv(output / name)
        written.append(output / name)
    page = _render(profile, episodes)
    (output / "report.md").write_text(page, encoding="utf-8")
    return [*written, output / "report.md"]


def _render(profile: Profile, episodes: pl.DataFrame) -> str:
    sections = [
        _definitions(profile),
        _visibility(profile),
        _breakdowns(profile),
        _incident_list(profile),
        _episodes(profile, episodes),
        _components(profile),
    ]
    first = (
        f"Day roles: train only. Days profiled: {', '.join(str(d) for d in profile.days)}. "
        "No tuning or eval day was read.\n"
    )
    return "\n".join([first, "# Train-day profile", "", *sections])
