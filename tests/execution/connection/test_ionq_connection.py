import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

import pytest
from dotenv import dotenv_values

import mpqp.execution.connection.ionq_connection as ionq_connection
import mpqp.tools.errors as errors
from mpqp.environment import env_manager
from tests._mpqp_files import snapshot_files


class _IonQException(Exception):
    pass


@pytest.fixture
def ionq_service(monkeypatch: pytest.MonkeyPatch) -> Mock:
    service = Mock()
    package = ModuleType("cirq_ionq")
    exceptions = ModuleType("cirq_ionq.ionq_exceptions")
    setattr(package, "Service", service)
    setattr(package, "ionq_exceptions", exceptions)
    setattr(exceptions, "IonQException", _IonQException)
    monkeypatch.setitem(sys.modules, "cirq_ionq", package)
    monkeypatch.setitem(sys.modules, "cirq_ionq.ionq_exceptions", exceptions)
    return service


def _save_previous_account() -> None:
    env_manager.save_env_variable("IONQ_CONFIGURED", "True")
    env_manager.save_env_variable("IONQ_TOKEN", "old-token")


def test_config_ionq_account_checks_and_saves_token(
    mpqp_home: Path, ionq_service: Mock
):
    ionq_connection.config_ionq_account("new-token")

    assert ionq_service.call_args.kwargs["api_key"] == "new-token"
    values = dotenv_values(mpqp_home / ".mpqp" / ".env")
    assert values["IONQ_TOKEN"] == "new-token"
    assert values["IONQ_CONFIGURED"] == "True"


def test_config_ionq_account_without_check(mpqp_home: Path, ionq_service: Mock):
    ionq_connection.config_ionq_account("new-token", check=False)

    ionq_service.assert_not_called()
    values = dotenv_values(mpqp_home / ".mpqp" / ".env")
    assert values["IONQ_TOKEN"] == "new-token"
    assert values["IONQ_CONFIGURED"] == "True"


def test_config_ionq_account_in_memory(mpqp_home: Path, ionq_service: Mock):
    _save_previous_account()
    before = snapshot_files(mpqp_home)

    ionq_connection.config_ionq_account("session-token", persist=False, check=False)

    assert snapshot_files(mpqp_home) == before
    assert env_manager.get_env_variable("IONQ_TOKEN") == "session-token"
    ionq_service.return_value.list_jobs.return_value = []
    ionq_connection.get_ionq_job_ids()
    assert ionq_service.call_args.kwargs["api_key"] == "session-token"


@pytest.mark.parametrize("persist", [True, False])
def test_failed_check_keeps_previous_account(
    mpqp_home: Path, ionq_service: Mock, persist: bool
):
    _save_previous_account()
    before = snapshot_files(mpqp_home)
    ionq_service.return_value.list_jobs.side_effect = _IonQException("Unauthorized")

    with pytest.raises(errors.IonQRemoteExecutionError):
        ionq_connection.config_ionq_account("wrong-token", persist=persist)

    assert snapshot_files(mpqp_home) == before
    assert env_manager.get_env_variable("IONQ_TOKEN") == "old-token"


def test_config_ionq_account_refuses_to_overwrite(mpqp_home: Path, ionq_service: Mock):
    _save_previous_account()
    before = snapshot_files(mpqp_home)

    with pytest.raises(errors.IonQRemoteExecutionError):
        ionq_connection.config_ionq_account("new-token", overwrite=False, check=False)

    assert snapshot_files(mpqp_home) == before


def test_delete_ionq_account_without_configuration(mpqp_home: Path):
    (mpqp_home / ".mpqp" / ".env").unlink()
    (mpqp_home / ".mpqp").rmdir()

    with patch("builtins.input", side_effect=AssertionError("prompted")):
        ionq_connection.delete_ionq_account()

    assert snapshot_files(mpqp_home) == {}
