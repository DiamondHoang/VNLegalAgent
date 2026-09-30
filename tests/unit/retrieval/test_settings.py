"""Settings resolve from .env, the environment and their defaults.

The bug these pin down: ``.env`` belongs to docker-compose, so a process
started from a shell sees none of its variables. Before the loader existed,
``PostgresSettings.from_env()`` fell back to user ``postgres`` and failed with
a password error that gave no hint about the real cause.
"""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from vnlegalagent.infrastructure import env_file
from vnlegalagent.infrastructure.postgres.connection import (
    DEFAULT_DATABASE,
    PostgresSettings,
)
from vnlegalagent.infrastructure.qdrant.client import (
    DEFAULT_COLLECTION,
    QdrantSettings,
)

REPO_ROOT = Path(__file__).resolve().parents[3]

SAMPLE = """\
# a comment
POSTGRES_DB=vnlegal
POSTGRES_USER=dev
POSTGRES_PASSWORD=abc@123
POSTGRES_PORT=5432

export QDRANT_COLLECTION="document_chunks"
EMPTY_VALUE=
NOT_A_PAIR
"""


class ParserTests(unittest.TestCase):
    def test_pairs_comments_and_blanks(self) -> None:
        values = env_file.parse_env_file(SAMPLE)
        self.assertEqual(values["POSTGRES_USER"], "dev")
        self.assertEqual(values["POSTGRES_PASSWORD"], "abc@123")
        self.assertEqual(values["EMPTY_VALUE"], "")
        self.assertNotIn("NOT_A_PAIR", values)
        self.assertNotIn("# a comment", values)

    def test_export_prefix_and_quotes_are_stripped(self) -> None:
        values = env_file.parse_env_file(SAMPLE)
        self.assertEqual(values["QDRANT_COLLECTION"], "document_chunks")

    def test_repository_env_file_is_found(self) -> None:
        found = env_file.find_env_file()
        self.assertIsNotNone(found, "the repository .env should be discoverable")
        self.assertEqual(found.name, ".env")

    def test_missing_file_is_tolerated(self) -> None:
        with TemporaryDirectory() as directory:
            self.assertIsNone(env_file.find_env_file(Path(directory) / "x.py"))


class PrecedenceTests(unittest.TestCase):
    def setUp(self) -> None:
        env_file.reset_cache()
        self.addCleanup(env_file.reset_cache)
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / ".env"
        self.path.write_text(SAMPLE, encoding="utf-8")

    def test_file_supplies_values_absent_from_the_environment(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            values = env_file.load_env(env_file=self.path)
        self.assertEqual(values["POSTGRES_USER"], "dev")

    def test_real_environment_overrides_the_file(self) -> None:
        with mock.patch.dict(os.environ, {"POSTGRES_USER": "ci"}, clear=True):
            values = env_file.load_env(env_file=self.path)
        self.assertEqual(values["POSTGRES_USER"], "ci")

    def test_explicit_mapping_bypasses_both(self) -> None:
        with mock.patch.dict(os.environ, {"POSTGRES_USER": "ci"}, clear=True):
            values = env_file.load_env({"POSTGRES_USER": "explicit"})
        self.assertEqual(values, {"POSTGRES_USER": "explicit"})


class PostgresSettingsTests(unittest.TestCase):
    def setUp(self) -> None:
        env_file.reset_cache()
        self.addCleanup(env_file.reset_cache)

    def test_dsn_is_built_from_the_checked_in_env(self) -> None:
        # The regression: without the file loader this produced
        # postgresql://postgres@127.0.0.1:5432/vnlegal and the connection was
        # refused.
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = PostgresSettings.from_env()
        self.assertIn("dev", settings.dsn)
        self.assertNotIn("//postgres@", settings.dsn)

    def test_password_with_an_at_sign_is_encoded(self) -> None:
        settings = PostgresSettings.from_env(
            {"POSTGRES_USER": "dev", "POSTGRES_PASSWORD": "abc@123",
             "POSTGRES_DB": "vnlegal"}
        )
        self.assertEqual(
            settings.dsn, "postgresql://dev:abc%40123@127.0.0.1:5432/vnlegal"
        )

    def test_explicit_dsn_wins(self) -> None:
        settings = PostgresSettings.from_env(
            {"POSTGRES_DSN": "postgresql://u:p@example:5555/db", "POSTGRES_USER": "x"}
        )
        self.assertEqual(settings.dsn, "postgresql://u:p@example:5555/db")

    def test_defaults_when_nothing_is_configured(self) -> None:
        settings = PostgresSettings.from_env({})
        self.assertIn(DEFAULT_DATABASE, settings.dsn)
        self.assertEqual(settings.min_pool_size, 1)
        self.assertEqual(settings.max_pool_size, 10)


class QdrantSettingsTests(unittest.TestCase):
    def setUp(self) -> None:
        env_file.reset_cache()
        self.addCleanup(env_file.reset_cache)

    def test_url_is_assembled_from_host_and_port(self) -> None:
        settings = QdrantSettings.from_env(
            {"QDRANT_HOST": "10.0.0.5", "QDRANT_HTTP_PORT": "7000"}
        )
        self.assertEqual(settings.url, "http://10.0.0.5:7000")

    def test_explicit_url_wins(self) -> None:
        settings = QdrantSettings.from_env({"QDRANT_URL": "http://vector:6333"})
        self.assertEqual(settings.url, "http://vector:6333")

    def test_defaults_match_docker_compose(self) -> None:
        # .env defines no QDRANT_* variables; compose falls back to 6333.
        settings = QdrantSettings.from_env({})
        self.assertEqual(settings.url, "http://127.0.0.1:6333")
        self.assertEqual(settings.collection_name, DEFAULT_COLLECTION)


if __name__ == "__main__":
    unittest.main()
