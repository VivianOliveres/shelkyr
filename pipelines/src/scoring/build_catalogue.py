"""Write the catalogue of replay scenarios from the labels: `just scenarios`.

The dataset's days are the telemetry directories of the raw copy; the incidents are the
labels of bronze. The file is rewritten whole and deterministically: a run on unchanged labels
leaves `git diff` empty. It is committed with the change that made it differ.
"""

from collections import Counter

from config import get_config
from replayer.isolation import require_shelkyr_endpoints
from scoring.catalogue import catalogue_path, render
from scoring.labels import dataset_days, read_dataset_incidents
from scoring.scenarios import Scenario, ScenarioKind, derive_scenarios
from storage.s3_client import S3Client
from utils.logging import get_logger

logger = get_logger(__name__)


def build(s3: S3Client) -> list[Scenario]:
    """The scenarios the labels and the dataset's days give now."""
    days = dataset_days(s3)
    return derive_scenarios(read_dataset_incidents(s3, days), days)


def main() -> int:
    config = get_config()
    require_shelkyr_endpoints(config)
    scenarios = build(S3Client.from_config(config))
    path = catalogue_path()
    path.parent.mkdir(exist_ok=True)
    # Explicit: the default is the locale encoding, UTF-8 on this machine only.
    path.write_text(render(scenarios), encoding="utf-8")  # pragma: no mutate - the default here
    kinds = Counter(scenario.kind for scenario in scenarios)
    logger.info(
        "Wrote %s: %d incident scenario(s), %d day scenario(s), %d with a shortened lead",
        path,
        kinds[ScenarioKind.INCIDENT],
        kinds[ScenarioKind.DAY],
        sum(scenario.lead_shortened for scenario in scenarios),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
