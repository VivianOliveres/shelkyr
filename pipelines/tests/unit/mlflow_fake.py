"""A fake of the `mlflow` module calls a result makes, for the scoring tests: what is logged is
read back from it."""

from dataclasses import dataclass, field
from types import SimpleNamespace


class FakeRun:
    def __init__(self, mlflow: "FakeMlflow") -> None:
        self.mlflow = mlflow
        self.info = SimpleNamespace(run_id="result-run")

    def __enter__(self) -> "FakeRun":
        return self

    def __exit__(self, kind: type | None, *_: object) -> None:
        self.mlflow.ended = "FAILED" if kind else "FINISHED"


@dataclass
class FakeMlflow:
    """The calls of the `mlflow` module the result makes."""

    experiment: str | None = None
    run_name: str | None = None
    tags: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    artifacts: dict = field(default_factory=dict)
    ended: str | None = None
    nested: bool = False

    def set_experiment(self, name: str) -> None:
        self.experiment = name

    def start_run(self, run_name: str, tags: dict | None = None, nested: bool = False) -> FakeRun:
        self.run_name, self.tags, self.nested = run_name, dict(tags or {}), nested
        return FakeRun(self)

    def log_params(self, params: dict) -> None:
        self.params |= params

    def log_metrics(self, metrics: dict) -> None:
        self.metrics |= metrics

    def set_tags(self, tags: dict) -> None:
        self.tags |= tags

    def log_text(self, text: str, path: str) -> None:
        self.artifacts[path] = text

    def log_dict(self, dictionary: dict, path: str) -> None:
        self.artifacts[path] = dictionary

    def log_provenance(self, dataset_version: str) -> dict:
        """Stands for ml.reproducibility.log_run_provenance, which logs through mlflow."""
        self.params["dataset_version"] = dataset_version
        return {"dataset_version": dataset_version}
