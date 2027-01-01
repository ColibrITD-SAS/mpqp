import os
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from dotenv import dotenv_values

import mpqp.execution.connection.qlm_connection as qlm_connection
from mpqp.environment import env_manager
from mpqp.tools.errors import QLMRemoteExecutionError
from tests._mpqp_files import snapshot_files

pytestmark = pytest.mark.provider("myqlm")


@pytest.fixture
def qlmaas_connection() -> Iterator[Mock]:
    import qat.qlmaas

    connection = Mock()
    with patch.object(qat.qlmaas, "QLMaaSConnection", connection, create=True):
        yield connection


def _save_previous_account() -> None:
    env_manager.save_env_variable("QLM_CONFIGURED", "True")
    env_manager.save_env_variable("QLM_USER", "old-user")
    env_manager.save_env_variable("QLM_PASSWD", "old-password")


def test_config_qlm_account_saves_account(mpqp_home: Path, qlmaas_connection: Mock):
    qlm_connection.config_qlm_account("alice", "qlm-password", check=False)

    qlmaas_connection.assert_not_called()
    values = dotenv_values(mpqp_home / ".mpqp" / ".env")
    assert values["QLM_USER"] == "alice"
    assert values["QLM_PASSWD"] == "qlm-password"
    assert values["QLM_CONFIGURED"] == "True"
    assert not (mpqp_home / ".netrc").exists()


def test_config_qlm_account_in_memory_is_not_supported(
    mpqp_home: Path, qlmaas_connection: Mock
):
    _save_previous_account()
    before = snapshot_files(mpqp_home)

    with pytest.raises(NotImplementedError):
        qlm_connection.config_qlm_account(
            "alice", "qlm-password", persist=False, check=False
        )

    assert snapshot_files(mpqp_home) == before
    assert env_manager.get_env_variable("QLM_USER") == "old-user"


@pytest.mark.parametrize("global_config", [False, True])
def test_failed_check_keeps_previous_account(
    mpqp_home: Path, qlmaas_connection: Mock, global_config: bool
):
    _save_previous_account()
    (mpqp_home / ".netrc").write_text("machine other\nlogin bob\npassword pw\n")
    before = snapshot_files(mpqp_home)
    qlmaas_connection.return_value.create_config.side_effect = Exception(
        "Invalid credential"
    )

    with (
        patch("builtins.input", return_value="n") as prompt,
        pytest.raises(QLMRemoteExecutionError),
    ):
        qlm_connection.config_qlm_account("alice", "wrong", global_config)

    assert snapshot_files(mpqp_home) == before
    prompt.assert_not_called()


def test_config_qlm_account_refuses_to_overwrite(
    mpqp_home: Path, qlmaas_connection: Mock
):
    _save_previous_account()
    before = snapshot_files(mpqp_home)

    with pytest.raises(QLMRemoteExecutionError):
        qlm_connection.config_qlm_account(
            "alice", "qlm-password", overwrite=False, check=False
        )

    assert snapshot_files(mpqp_home) == before


@pytest.mark.parametrize("remove_netrc", [False, True])
def test_delete_qlm_account_handles_netrc_without_question(
    mpqp_home: Path, remove_netrc: bool
):
    _save_previous_account()
    netrc = mpqp_home / ".netrc"
    netrc.write_text("machine qlm35e.neasqc.eu\nlogin old-user\npassword pw\n")

    with patch("builtins.input", side_effect=AssertionError("prompted")):
        qlm_connection.delete_qlm_account(remove_netrc=remove_netrc)

    assert netrc.exists() is not remove_netrc
    assert env_manager.get_env_variable("QLM_CONFIGURED") != "True"
    assert env_manager.get_env_variable("QLM_PASSWD") == ""


def test_delete_qlm_account_without_configuration(mpqp_home: Path):
    (mpqp_home / ".mpqp" / ".env").unlink()
    (mpqp_home / ".mpqp").rmdir()

    with patch("builtins.input", side_effect=AssertionError("prompted")):
        qlm_connection.delete_qlm_account()

    assert snapshot_files(mpqp_home) == {}


def test_check_uses_new_credentials(mpqp_home: Path, qlmaas_connection: Mock):
    _save_previous_account()
    seen: dict[str, str | None] = {}

    def record_environment() -> None:
        seen["user"] = os.environ.get("QLM_USER")
        seen["password"] = os.environ.get("QLM_PASSWD")

    qlmaas_connection.return_value.create_config.side_effect = record_environment

    qlm_connection.config_qlm_account("alice", "new-password")

    assert seen == {"user": "alice", "password": "new-password"}
    values = dotenv_values(mpqp_home / ".mpqp" / ".env")
    assert values["QLM_USER"] == "alice"
    assert values["QLM_PASSWD"] == "new-password"


def test_failed_check_restores_process_credentials(
    mpqp_home: Path, qlmaas_connection: Mock
):
    _save_previous_account()
    qlmaas_connection.return_value.create_config.side_effect = Exception("refused")

    with pytest.raises(QLMRemoteExecutionError):
        qlm_connection.config_qlm_account("alice", "wrong")

    assert os.environ.get("QLM_USER") == "old-user"
    assert os.environ.get("QLM_PASSWD") == "old-password"


def test_global_config_does_not_leave_password_in_process_environment(
    mpqp_home: Path, qlmaas_connection: Mock, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("QLM_PASSWD", raising=False)

    qlm_connection.config_qlm_account("alice", "new-password", global_config=True)

    assert os.environ.get("QLM_PASSWD") != "new-password"
    assert "new-password" in (mpqp_home / ".netrc").read_text()


@pytest.mark.parametrize(
    "username, password",
    [("bob\nmachine evil.example\nlogin x", "pw"), ("bob", "pw\rlogin x")],
)
def test_global_config_refuses_line_breaks(
    mpqp_home: Path, qlmaas_connection: Mock, username: str, password: str
):
    before = snapshot_files(mpqp_home)

    with pytest.raises(QLMRemoteExecutionError, match="line break"):
        qlm_connection.config_qlm_account(
            username, password, global_config=True, check=False
        )

    assert snapshot_files(mpqp_home) == before


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_global_netrc_is_created_private(
    mpqp_home: Path, qlmaas_connection: Mock, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(qlm_connection.os, "chmod", lambda *_: None)

    qlm_connection.config_qlm_account("alice", "pw", global_config=True, check=False)

    assert (mpqp_home / ".netrc").stat().st_mode & 0o777 == 0o600
