import os
from pathlib import Path

import pytest

from mpqp.environment import env_manager


def test_remove_env_variable_clears_unsaved_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    config_file = tmp_path / ".env"
    config_file.touch()
    monkeypatch.setattr(env_manager, "MPQP_ENV", config_file)
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")

    assert env_manager.remove_env_variable("AWS_DEFAULT_REGION")
    assert "AWS_DEFAULT_REGION" not in os.environ


def _config_file(home: Path) -> Path:
    return home / ".mpqp" / ".env"


def _remove_config(home: Path) -> None:
    _config_file(home).unlink()
    _config_file(home).parent.rmdir()


def test_get_env_variable_does_not_create_config_file(mpqp_home: Path):
    _remove_config(mpqp_home)

    assert env_manager.get_env_variable("X") == ""
    assert not _config_file(mpqp_home).parent.exists()


def test_remove_env_variable_does_not_create_config_file(mpqp_home: Path):
    _remove_config(mpqp_home)

    env_manager.remove_env_variable("X")

    assert not _config_file(mpqp_home).parent.exists()


def test_file_value_has_priority_over_process_environment(
    mpqp_home: Path, monkeypatch: pytest.MonkeyPatch
):
    _config_file(mpqp_home).write_text("MPQP_KEY='from-file'\n")
    monkeypatch.setenv("MPQP_KEY", "from-process")

    assert env_manager.get_env_variable("MPQP_KEY") == "from-file"


@pytest.mark.parametrize("session_value", ["from-session", ""], ids=["set", "empty"])
def test_session_value_has_priority_over_file_and_process(
    mpqp_home: Path, monkeypatch: pytest.MonkeyPatch, session_value: str
):
    original = "MPQP_KEY='from-file'\n"
    _config_file(mpqp_home).write_text(original)
    monkeypatch.setenv("MPQP_KEY", "from-process")

    env_manager.set_session_env_variable("MPQP_KEY", session_value)

    assert env_manager.is_session_env_variable("MPQP_KEY")
    assert env_manager.get_env_variable("MPQP_KEY") == session_value
    assert _config_file(mpqp_home).read_text() == original


def test_removing_session_value_falls_back_to_file(mpqp_home: Path):
    _config_file(mpqp_home).write_text("MPQP_KEY='from-file'\n")
    env_manager.set_session_env_variable("MPQP_KEY", "from-session")

    env_manager.remove_session_env_variable("MPQP_KEY")

    assert not env_manager.is_session_env_variable("MPQP_KEY")
    assert env_manager.get_env_variable("MPQP_KEY") == "from-file"


def test_save_env_variable_replaces_session_value(mpqp_home: Path):
    env_manager.set_session_env_variable("MPQP_KEY", "from-session")

    env_manager.save_env_variable("MPQP_KEY", "saved")

    assert not env_manager.is_session_env_variable("MPQP_KEY")
    assert env_manager.get_env_variable("MPQP_KEY") == "saved"


def test_remove_env_variable_drops_session_value(mpqp_home: Path):
    env_manager.set_session_env_variable("MPQP_KEY", "from-session")

    env_manager.remove_env_variable("MPQP_KEY")

    assert not env_manager.is_session_env_variable("MPQP_KEY")
    assert env_manager.get_env_variable("MPQP_KEY") == ""


def test_load_env_variables_keeps_process_value_of_session_key(
    mpqp_home: Path, monkeypatch: pytest.MonkeyPatch
):
    _config_file(mpqp_home).write_text(
        "AWS_DEFAULT_REGION='us-east-1'\nOTHER_KEY='loaded'\n"
    )
    monkeypatch.setenv("AWS_DEFAULT_REGION", "eu-west-3")
    env_manager.set_session_env_variable("AWS_DEFAULT_REGION", "eu-west-3")

    env_manager.load_env_variables()

    assert os.environ["AWS_DEFAULT_REGION"] == "eu-west-3"
    assert os.environ["OTHER_KEY"] == "loaded"
