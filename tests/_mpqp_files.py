"""Disposable MPQP configuration and storage for tests."""

import os
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from unittest.mock import patch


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
        with ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, environment, clear=True))
            stack.enter_context(patch.object(mpqp_environment, "MPQP_ENV", config))
            stack.enter_context(patch.object(env_manager, "MPQP_ENV", config))
            stack.enter_context(patch.object(qlm_connection, "MPQP_ENV", config))
            session_env = getattr(env_manager, "_session_env", None)
            if session_env is not None:
                stack.enter_context(patch.dict(session_env, clear=True))
            if database is not None:
                test_database = config.parent / "result_storage.db"
                copyfile(database, test_database)
                env_manager.save_env_variable("DB_PATH", str(test_database))
            yield home


def snapshot_files(root: Path) -> dict[str, bytes]:
    """Map every file below ``root`` to its content."""
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }
