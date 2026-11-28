"""The single IO door: all object-store parquet IO goes through `S3Client`."""

import csv
import io
from collections.abc import Generator, Iterable, Sequence
from contextlib import contextmanager
from datetime import date
from pathlib import Path

import fsspec
import polars as pl
from fsspec.spec import AbstractFileSystem

from config import Config
from storage.datasets import DatasetContractError, get_spec, validate_frame
from storage.paths import backup_key, success_marker
from utils.logging import get_logger

logger = get_logger(__name__)


class MissingPartitionError(RuntimeError):
    """A day of the requested window was never written: not the same thing as an empty day."""


class S3Client:
    """Reads and writes registered datasets under one root (a bucket, or a local directory)."""

    def __init__(
        self,
        fs: AbstractFileSystem,
        root: str,
        *,
        uri_prefix: str = "",
        storage_options: dict[str, str] | None = None,
    ) -> None:
        self._fs = fs
        self._root = root.rstrip("/")
        self._uri_prefix = uri_prefix
        self._storage_options = storage_options
        self._written: list[str] | None = None  # keys written inside backup_and_rollback

    @classmethod
    def from_config(cls, config: Config) -> "S3Client":
        if not config.s3_access_key_id or not config.s3_secret_access_key:
            raise RuntimeError(
                "Object-store credentials missing: set SHELKYR_S3_ACCESS_KEY_ID and "
                "SHELKYR_S3_SECRET_ACCESS_KEY"
            )
        fs = fsspec.filesystem(
            "s3",
            key=config.s3_access_key_id,
            secret=config.s3_secret_access_key,
            endpoint_url=config.s3_endpoint_url,
            client_kwargs={"region_name": config.s3_region},
        )
        storage_options = {
            "aws_endpoint_url": config.s3_endpoint_url,
            "aws_access_key_id": config.s3_access_key_id,
            "aws_secret_access_key": config.s3_secret_access_key,
            "aws_region": config.s3_region,
            "aws_allow_http": str(config.s3_endpoint_url.startswith("http://")).lower(),
        }
        return cls(fs, config.s3_bucket, uri_prefix="s3://", storage_options=storage_options)

    @classmethod
    def for_directory(cls, directory: Path) -> "S3Client":
        """The same door over a local directory: unit tests and offline runs."""
        # auto_mkdir: an object store has no directories to create, a local one does.
        return cls(fsspec.filesystem("file", auto_mkdir=True), str(directory.resolve()))

    def _path(self, key: str) -> str:
        return f"{self._root}/{key}"

    def _uris(self, keys: Sequence[str]) -> list[str]:
        return [f"{self._uri_prefix}{self._path(key)}" for key in keys]

    def glob(self, pattern: str) -> list[str]:
        """Keys matching a pattern from the path builder, sorted."""
        prefix = f"{self._root}/"
        return sorted(str(path).removeprefix(prefix) for path in self._fs.glob(self._path(pattern)))

    def exists(self, key: str) -> bool:
        return self._fs.exists(self._path(key))

    def rm(self, keys: Sequence[str]) -> None:
        if keys:
            self._fs.rm([self._path(key) for key in keys])

    def read_parquet(self, keys: Sequence[str], *, dataset: str) -> pl.DataFrame:
        return self.scan_parquet(keys, dataset=dataset).collect()

    def scan_parquet(self, keys: Sequence[str], *, dataset: str) -> pl.LazyFrame:
        """Lazy read of named parquet files; no key gives an empty frame of the dataset."""
        spec = get_spec(dataset)
        _require_parquet_keys(keys)
        if not keys:
            return pl.LazyFrame(schema=spec.schema)
        lazy = pl.scan_parquet(self._uris(keys), storage_options=self._storage_options)
        found = lazy.collect_schema()
        if found != spec.schema:
            raise DatasetContractError(
                f"{dataset}: files do not match the registry. "
                f"Read {dict(found)}, registered {dict(spec.schema)}"
            )
        return lazy

    def write_parquet(self, df: pl.DataFrame, key: str, *, dataset: str) -> None:
        """Validate against the registry, sort by the spec's sort key, write one file."""
        _require_parquet_keys([key])
        if df.is_empty():
            raise DatasetContractError(f"{dataset}: refusing to write an empty frame to {key}")
        validate_frame(dataset, df)
        # Row order after a join or a group-by is not guaranteed: without a sort, two runs on
        # the same input can write different files and "identical on re-run" cannot be checked.
        ordered = df.sort(get_spec(dataset).sort_key)
        self._track(key)
        buffer = io.BytesIO()
        ordered.write_parquet(buffer, compression="snappy")
        self._fs.pipe_file(self._path(key), buffer.getvalue())  # one PUT: no partial object
        logger.info(
            "Wrote %d rows to %s",  # pragma: no mutate - log wording
            len(ordered),
            key,
        )

    def scan_csv(self, key: str, *, schema: pl.Schema) -> pl.LazyFrame:
        """Lazy read of one CSV object with an explicit schema: nothing is inferred.

        The header must name the schema's columns in its order: `schema=` assigns types by
        position, so a reordered file would otherwise be read with the wrong types.
        """
        if not key.endswith(".csv") or "*" in key:
            raise ValueError(f"Not a CSV object key: {key!r}. Expected one key ending in .csv")
        with self._fs.open(
            self._path(key),
            "rt",
            # Explicit: the default is the locale encoding, UTF-8 on this machine only.
            encoding="utf-8",  # pragma: no mutate - equal to the default here
        ) as handle:
            header_line = str(handle.readline())
        header = next(csv.reader([header_line]))  # one line in, one row out, even if empty
        if header != list(schema):
            raise DatasetContractError(f"{key}: header {header}, expected {list(schema)}")
        return pl.scan_csv(
            self._uris([key])[0], schema=schema, storage_options=self._storage_options
        )

    def write_marker(self, key: str) -> None:
        """An empty object, written last by a step: 'this partition is complete'."""
        self._track(key)
        self._fs.pipe_file(self._path(key), b"")

    def partition_keys(self, dataset: str, days: Iterable[date]) -> dict[date, list[str]]:
        """The parquet files of each day partition, for a lazy reader. A missing day raises.

        A day with a success marker and no file is complete and empty: its list is empty.
        """
        keys, missing = self._day_keys(dataset, days)
        if missing:
            raise MissingPartitionError(_missing_message(dataset, missing))
        return keys

    def read_days(
        self, dataset: str, days: Iterable[date], *, allow_missing: bool = False
    ) -> tuple[pl.DataFrame, list[date]]:
        """Read a window of day partitions. Returns the rows and the missing days.

        A day with no parquet file and no success marker is MISSING, not empty: it raises,
        or with `allow_missing` it is reported for the caller to act on.
        """
        keys, missing = self._day_keys(dataset, days)
        if missing and not allow_missing:
            raise MissingPartitionError(_missing_message(dataset, missing))
        if missing:
            logger.warning(
                "%s: reading without %d missing partition(s)",  # pragma: no mutate - log wording
                dataset,
                len(missing),
            )
        all_keys = [key for day_keys in keys.values() for key in day_keys]
        return self.read_parquet(all_keys, dataset=dataset), missing

    def _day_keys(
        self, dataset: str, days: Iterable[date]
    ) -> tuple[dict[date, list[str]], list[date]]:
        spec = get_spec(dataset)
        keys: dict[date, list[str]] = {}
        missing: list[date] = []
        for day in days:
            day_keys = self.glob(spec.glob(day))
            if not day_keys and not self.exists(success_marker(spec.prefix(day))):
                missing.append(day)
            else:
                keys[day] = day_keys
        return keys, missing

    @contextmanager
    def backup_and_rollback(self, keys: Sequence[str]) -> Generator[None]:
        """Restore `keys` and remove what the body wrote if the body raises.

        The store has no atomic rename, so this is copy-aside then copy-back. A killed
        process (no exception) leaves the copies under the backup root for a manual restore.
        """
        if self._written is not None:
            raise RuntimeError("backup_and_rollback does not nest")
        backups = {key: backup_key(key) for key in keys}
        for key, backup in backups.items():
            self._fs.copy(self._path(key), self._path(backup))
        self._written = written = []
        try:
            yield
        except BaseException:
            logger.error(
                "Rolling back: removing %d written file(s), restoring %d", len(written), len(keys)
            )
            self.rm([key for key in written if self.exists(key)])
            for key, backup in backups.items():
                self._fs.copy(self._path(backup), self._path(key))
            self.rm(list(backups.values()))
            raise
        finally:
            self._written = None
        # Not in the finally: if the restore itself fails, the copies are all that is left.
        self.rm(list(backups.values()))

    def _track(self, key: str) -> None:
        if self._written is not None:
            self._written.append(key)


def _missing_message(dataset: str, missing: list[date]) -> str:
    return f"{dataset}: {len(missing)} partition(s) missing: {[str(d) for d in missing]}"


def _require_parquet_keys(keys: Sequence[str]) -> None:
    # A bare directory read breaks on the first non-parquet object in the prefix.
    bad = [key for key in keys if not key.endswith(".parquet") or "*" in key]
    if bad:
        raise ValueError(
            f"Not parquet file keys: {bad}. Resolve a glob from the path builder with "
            "S3Client.glob() and pass the resulting keys"
        )
