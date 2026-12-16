"""Shared doubles of the tests of the steps that fit a normal state: a database connection
that answers one row, and a client no code may open before a refusal."""


class Answers:
    """A database connection whose every query answers `row`; records the statements."""

    def __init__(self, row: tuple | None) -> None:
        self.row = row
        self.statements: list[tuple[str, tuple]] = []

    def execute(self, statement: str, params: tuple = ()) -> "Answers":
        self.statements.append((statement, params))
        return self

    def fetchone(self) -> tuple | None:
        return self.row


class Connection:
    """`psycopg.connect(...)` as a context manager around `db`."""

    def __init__(self, db: Answers) -> None:
        self.db = db

    def __enter__(self) -> Answers:
        return self.db

    def __exit__(self, *exc) -> None:
        return None


class Forbidden:
    """Stands for a client no code may open: the refusal must come first."""

    def __init__(self, what: str) -> None:
        self.what = what

    def __call__(self, *args, **kwargs):
        raise AssertionError(f"{self.what} was opened before the refusal")
