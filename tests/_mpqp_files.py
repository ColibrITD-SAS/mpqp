"""Disposable MPQP configuration and storage for tests."""

import os
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest

STORAGE_SEED = pytest.StashKey[Path]()


@contextmanager
def isolated_mpqp_files(database: Path | None = None) -> Generator[Path, None, None]:
    """Use a fresh home and optionally copy a seeded database into it."""
    import mpqp.environment as mpqp_environment
    from mpqp.environment import env_manager
    from mpqp.execution.connection import qlm_connection

    with TemporaryDirectory(prefix="mpqp-test-") as directory:
        home = Path(directory).resolve()
        config = home / ".mpqp" / ".env"
        config.parent.mkdir()
        config.touch()
        # Keep interpreter and system settings that local test subprocesses need.
        inherited = (
            "PATH",
            "SYSTEMROOT",
            "WINDIR",
            "COMSPEC",
            "PATHEXT",
            "VIRTUAL_ENV",
            "PYTHONPATH",
            "PYTHONNOUSERSITE",
            "PYTHONDONTWRITEBYTECODE",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD",
            "LANG",
            "LC_ALL",
            "MPLBACKEND",
        )
        environment = {key: os.environ[key] for key in inherited if key in os.environ}
        environment.update(
            HOME=str(home),
            USERPROFILE=str(home),
            XDG_CONFIG_HOME=str(home / ".config"),
            XDG_CACHE_HOME=str(home / ".cache"),
            XDG_DATA_HOME=str(home / ".local" / "share"),
            AWS_EC2_METADATA_DISABLED="true",
        )
        with (
            patch.dict(os.environ, environment, clear=True),
            patch.object(mpqp_environment, "MPQP_ENV", config),
            patch.object(env_manager, "MPQP_ENV", config),
            patch.object(qlm_connection, "MPQP_ENV", config),
        ):
            if database is not None:
                test_database = config.parent / "result_storage.db"
                copyfile(database, test_database)
                env_manager.save_env_variable("DB_PATH", str(test_database))
            yield home
