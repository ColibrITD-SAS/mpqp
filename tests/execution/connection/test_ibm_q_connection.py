# pyright: reportPrivateUsage=false

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from dotenv import dotenv_values

import mpqp.execution.connection.ibm_connection as ibm_connection
from mpqp.environment import env_manager
from mpqp.tools.errors import IBMRemoteExecutionError
from tests._mpqp_files import snapshot_files

pytestmark = pytest.mark.provider("qiskit")


@pytest.fixture
def runtime_service(monkeypatch: pytest.MonkeyPatch) -> Iterator[Mock]:
    import qiskit_ibm_runtime

    monkeypatch.setattr(ibm_connection, "Runtime_Service", {})
    service = Mock()
    with patch.object(qiskit_ibm_runtime, "QiskitRuntimeService", service):
        yield service


def _refuse_login(service: Mock) -> None:
    from qiskit_ibm_runtime.exceptions import IBMNotAuthorizedError

    service.side_effect = IBMNotAuthorizedError("Login failed")


def _save_previous_account() -> None:
    env_manager.save_env_variable("IBM_CONFIGURED", "True")
    env_manager.save_env_variable("IBM_TOKEN", "old-token")
    env_manager.save_env_variable("IBM_CHANNEL", "ibm_cloud")


def test_config_ibm_account_saves_account(mpqp_home: Path, runtime_service: Mock):
    ibm_connection.config_ibm_account(
        "new-token", "ibm_cloud", "crn:instance", check=False
    )

    runtime_service.save_account.assert_called_once()
    saved = runtime_service.save_account.call_args.kwargs
    assert (saved["token"], saved["channel"], saved["instance"]) == (
        "new-token",
        "ibm_cloud",
        "crn:instance",
    )
    values = dotenv_values(mpqp_home / ".mpqp" / ".env")
    assert values["IBM_CONFIGURED"] == "True"
    assert values["IBM_TOKEN"] == "new-token"
    assert values["IBM_CHANNEL"] == "ibm_cloud"
    assert values["IBM_INSTANCE"] == "crn:instance"


def test_config_ibm_account_clears_shared_service_cache(
    mpqp_home: Path, runtime_service: Mock
):
    services = ibm_connection.Runtime_Service
    services[None] = Mock()

    ibm_connection.config_ibm_account("new-token", "ibm_quantum_platform")

    assert ibm_connection.Runtime_Service is services
    assert services == {}


def test_config_ibm_account_in_memory(mpqp_home: Path, runtime_service: Mock):
    _save_previous_account()
    before = snapshot_files(mpqp_home)

    ibm_connection.config_ibm_account(
        "session-token",
        "ibm_quantum_platform",
        "crn:session",
        persist=False,
        check=False,
    )

    assert snapshot_files(mpqp_home) == before
    runtime_service.save_account.assert_not_called()
    assert env_manager.get_env_variable("IBM_TOKEN") == "session-token"
    assert env_manager.get_env_variable("IBM_CHANNEL") == "ibm_quantum_platform"
    assert env_manager.get_env_variable("IBM_INSTANCE") == "crn:session"
    assert env_manager.get_env_variable("IBM_CONFIGURED") == "True"

    service = ibm_connection.get_QiskitRuntimeService("crn:session")

    assert service is runtime_service.return_value
    created = runtime_service.call_args.kwargs
    assert created["token"] == "session-token"
    assert created["channel"] == "ibm_quantum_platform"
    assert created["instance"] == "crn:session"


@pytest.mark.parametrize("persist", [True, False])
def test_failed_check_keeps_previous_account(
    mpqp_home: Path, runtime_service: Mock, persist: bool
):
    _save_previous_account()
    before = snapshot_files(mpqp_home)
    _refuse_login(runtime_service)

    with pytest.raises(IBMRemoteExecutionError):
        ibm_connection.config_ibm_account(
            "wrong-token", "ibm_quantum_platform", persist=persist
        )

    assert snapshot_files(mpqp_home) == before
    runtime_service.save_account.assert_not_called()
    assert env_manager.get_env_variable("IBM_TOKEN") == "old-token"


def test_config_ibm_account_refuses_to_overwrite(
    mpqp_home: Path, runtime_service: Mock
):
    _save_previous_account()
    before = snapshot_files(mpqp_home)

    with pytest.raises(IBMRemoteExecutionError):
        ibm_connection.config_ibm_account(
            "new-token", "ibm_cloud", overwrite=False, check=False
        )

    assert snapshot_files(mpqp_home) == before
    runtime_service.save_account.assert_not_called()


def test_delete_ibm_account_without_configuration(
    mpqp_home: Path, runtime_service: Mock
):
    (mpqp_home / ".mpqp" / ".env").unlink()
    (mpqp_home / ".mpqp").rmdir()

    with patch("builtins.input", side_effect=AssertionError("prompted")):
        ibm_connection.delete_ibm_account()

    assert snapshot_files(mpqp_home) == {}
    assert not (mpqp_home / ".mpqp").exists()
