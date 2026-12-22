import os
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing, nullcontext
from pathlib import Path

import pytest

import mpqp.environment as mpqp_environment
from mpqp.environment import env_manager
from mpqp.execution.connection import qlm_connection
from tests._mpqp_files import isolated_mpqp_files


@pytest.mark.parametrize("error", [None, RuntimeError, KeyboardInterrupt])
def test_isolated_mpqp_files_restore_config_and_storage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[BaseException] | None
):
    personal_home = tmp_path / "personal"
    personal_config = personal_home / ".mpqp" / ".env"
    personal_config.parent.mkdir(parents=True)
    original_config = b"IBM_TOKEN=fake-personal-token\n"
    personal_config.write_bytes(original_config)
    personal_database = personal_config.with_name("results.db")
    personal_database.write_bytes(b"personal database sentinel")
    monkeypatch.setenv("HOME", str(personal_home))
    monkeypatch.setenv("USERPROFILE", str(personal_home))
    monkeypatch.setenv("IBM_TOKEN", "fake-process-token")
    monkeypatch.setenv("DB_PATH", str(personal_database))
    monkeypatch.setattr(mpqp_environment, "MPQP_ENV", personal_config)
    monkeypatch.setattr(env_manager, "MPQP_ENV", personal_config)
    monkeypatch.setattr(qlm_connection, "MPQP_ENV", personal_config)

    seed = tmp_path / "seed.db"
    with closing(sqlite3.connect(seed)) as connection, connection:
        connection.execute("CREATE TABLE sample (value TEXT)")
        connection.execute("INSERT INTO sample VALUES ('seed')")
    original_seed = seed.read_bytes()

    with pytest.raises(error) if error is not None else nullcontext():
        with isolated_mpqp_files(seed) as home:
            from mpqp.environment import MPQP_ENV

            config = home / ".mpqp" / ".env"
            assert Path.home() == home
            assert MPQP_ENV == env_manager.MPQP_ENV == qlm_connection.MPQP_ENV == config
            assert env_manager.get_env_variable("IBM_TOKEN") == ""
            env_manager.save_env_variable("IBM_TOKEN", "temporary-token")
            database = Path(env_manager.get_env_variable("DB_PATH"))
            assert database == config.with_name("result_storage.db")
            with closing(sqlite3.connect(database)) as connection, connection:
                assert connection.execute("SELECT value FROM sample").fetchall() == [
                    ("seed",)
                ]
                connection.execute("DELETE FROM sample")
            assert personal_config.read_bytes() == original_config
            if error is not None:
                raise error()

    assert not home.exists()
    assert personal_config.read_bytes() == original_config
    assert personal_database.read_bytes() == b"personal database sentinel"
    assert seed.read_bytes() == original_seed
    assert Path.home() == personal_home
    assert mpqp_environment.MPQP_ENV == personal_config
    assert env_manager.MPQP_ENV == qlm_connection.MPQP_ENV == personal_config
    assert os.environ["IBM_TOKEN"] == "fake-process-token"
    assert os.environ["DB_PATH"] == str(personal_database)


@pytest.mark.parametrize("providers", [None, "qiskit", "quantinuum"])
def test_local_pytest_uses_temporary_files(tmp_path: Path, providers: str | None):
    root = Path(__file__).resolve().parents[1]
    shutil.copyfile(root / "conftest.py", tmp_path / "conftest.py")
    personal_home = tmp_path / "personal"
    personal_config = personal_home / ".mpqp" / ".env"
    personal_config.parent.mkdir(parents=True)
    original_config = b"IBM_TOKEN=fake-personal-token\n"
    personal_config.write_bytes(original_config)
    checkout_database = tmp_path / "tests" / "local_storage" / "test_local_storage.db"
    checkout_database.parent.mkdir(parents=True)
    checkout_database.write_bytes(b"checkout database sentinel")
    active_home_file = tmp_path / "active_home.txt"
    active_seed_file = tmp_path / "active_seed.txt"
    (tmp_path / "test_probe.py").write_text(
        """from pathlib import Path

from mpqp.environment import env_manager
from tests.local_storage import test_local_storage


original_seed = test_local_storage.create_test_local_storage
seeded = []


def track_seed(database, providers):
    seeded.append(database)
    original_seed(database, providers)


test_local_storage.create_test_local_storage = track_seed


def test_seed_is_lazy():
    assert seeded == []


def test_probe(request):
    home = Path.home()
    assert home != Path.cwd() / "personal"
    assert env_manager.MPQP_ENV == home / ".mpqp" / ".env"
    assert env_manager.get_env_variable("IBM_TOKEN") == ""
    env_manager.save_env_variable("IBM_TOKEN", "temporary-token")
    Path("active_home.txt").write_text(str(home), encoding="utf-8")
    if not request.config.getoption("--long-local"):
        aer_seed = request.config.pluginmanager.get_plugin("mpqp-aer-seed")
        test_stream = aer_seed.random.getstate()
        seed = request.getfixturevalue("storage_seed")
        assert seed.is_file()
        assert seeded == [seed]
        assert aer_seed.random.getstate() == test_stream
        Path("active_seed.txt").write_text(str(seed), encoding="utf-8")
""",
        encoding="utf-8",
    )
    command = [sys.executable, "-m", "pytest", "-q", "test_probe.py"]
    if providers is not None:
        command.extend(["--long-local", "--seed", "351", "--providers", providers])
    run = subprocess.run(
        command,
        cwd=tmp_path,
        env=dict(
            os.environ,
            HOME=str(personal_home),
            USERPROFILE=str(personal_home),
            IBM_TOKEN="fake-process-token",
            PYTHONPATH=str(root),
            PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        ),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert not Path(active_home_file.read_text(encoding="utf-8")).exists()
    assert personal_config.read_bytes() == original_config
    assert list(personal_config.parent.iterdir()) == [personal_config]
    assert checkout_database.read_bytes() == b"checkout database sentinel"
    if providers is not None:
        assert not Path(active_seed_file.read_text(encoding="utf-8")).exists()
