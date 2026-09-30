"""Read the repository's ``.env`` when running outside Docker.

``.env`` is consumed by ``docker-compose.yml``, which injects the variables
into the containers it starts. A Python process launched from a shell gets
none of them, so ``PostgresSettings.from_env()`` would silently fall back to
its defaults and try to connect as ``postgres`` rather than the configured
user — which fails with a password error that points nowhere useful.

This loader closes that gap without adding a dependency: ``python-dotenv`` is
not in the environment and ``requirements.txt`` is a shared file. The parser
handles what this project's ``.env`` actually contains — ``KEY=value`` lines,
comments and blanks — and deliberately does not implement variable expansion
or multi-line values.

Real environment variables always win, so exporting ``POSTGRES_HOST`` before
running still overrides the file.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

ENV_FILENAME = ".env"

#: How far up to look for the repository root before giving up.
_MAX_PARENTS = 6


def find_env_file(start: Path | None = None) -> Path | None:
    """Walk up from ``start`` looking for a ``.env`` file."""
    current = (start or Path(__file__).resolve()).parent
    for _ in range(_MAX_PARENTS):
        candidate = current / ENV_FILENAME
        if candidate.is_file():
            return candidate
        if current.parent == current:
            break
        current = current.parent
    return None


def parse_env_file(text: str) -> dict[str, str]:
    """Parse ``KEY=value`` lines, ignoring comments and blanks."""
    values: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, separator, value = line.partition("=")
        if not separator:
            continue
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key] = value
    return values


@lru_cache(maxsize=1)
def _cached_file_values(path_text: str) -> dict[str, str]:
    return parse_env_file(Path(path_text).read_text(encoding="utf-8"))


def load_env(
    overrides: dict[str, str] | None = None,
    *,
    env_file: Path | None = None,
) -> dict[str, str]:
    """Return the effective configuration mapping.

    Precedence, highest first: ``overrides`` (what a caller passed in),
    ``os.environ``, then ``.env``. That order means a developer who exports a
    variable for one run is never overruled by the checked-in file.
    """
    if overrides is not None:
        return dict(overrides)

    path = env_file or find_env_file()
    merged: dict[str, str] = {}
    if path is not None:
        try:
            merged.update(_cached_file_values(str(path)))
        except OSError:
            # An unreadable .env is not worth failing over; the defaults and
            # the real environment still apply.
            pass
    merged.update(os.environ)
    return merged


def reset_cache() -> None:
    """Forget the parsed file. For tests."""
    _cached_file_values.cache_clear()


__all__ = [
    "ENV_FILENAME",
    "find_env_file",
    "load_env",
    "parse_env_file",
    "reset_cache",
]
