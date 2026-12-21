from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from dotenv import dotenv_values

import mpqp.execution.connection.azure_connection as azure_connection
import mpqp.tools.errors as errors
from mpqp.environment import env_manager
from tests._mpqp_files import snapshot_files

pytestmark = pytest.mark.provider("azure")

_RESOURCE_ID = (
    "/subscriptions/0000/resourceGroups/rg/providers/Microsoft.Quantum/Workspaces/ws"
)


@pytest.fixture
def workspace() -> Iterator[Mock]:
    import azure.quantum
    import azure.quantum.qiskit

    workspace = Mock()
    with (
        patch.object(azure.quantum, "Workspace", workspace),
        patch.object(azure.quantum.qiskit, "AzureQuantumProvider", Mock()),
    ):
        yield workspace


def _save_previous_account() -> None:
    env_manager.save_env_variable("AZURE_CONFIGURED", "True")
    env_manager.save_env_variable("AZURE_RESOURCE_ID", "/subscriptions/old")
    env_manager.save_env_variable("AZURE_LOCATION", "eastus")


def test_config_azure_account_saves_configured_flag(mpqp_home: Path, workspace: Mock):
    azure_connection.config_azure_account(_RESOURCE_ID, "westeurope", check=False)

    values = dotenv_values(mpqp_home / ".mpqp" / ".env")
    assert values["AZURE_CONFIGURED"] == "True"
    assert "AZURe_CONFIGURED" not in values
    assert values["AZURE_RESOURCE_ID"] == _RESOURCE_ID
    assert values["AZURE_LOCATION"] == "westeurope"
    workspace.assert_not_called()


def test_setup_azure_account_saves_answers(mpqp_home: Path, workspace: Mock):
    def answer(prompt: str = "") -> str:
        return "westeurope" if "location" in prompt.lower() else _RESOURCE_ID

    with (
        patch("builtins.input", side_effect=answer),
        patch.object(azure_connection, "getpass", side_effect=answer, create=True),
    ):
        azure_connection.setup_azure_account()

    values = dotenv_values(mpqp_home / ".mpqp" / ".env")
    assert values["AZURE_CONFIGURED"] == "True"
    assert values["AZURE_RESOURCE_ID"] == _RESOURCE_ID
    assert values["AZURE_LOCATION"] == "westeurope"


def test_config_azure_account_in_memory(mpqp_home: Path, workspace: Mock):
    _save_previous_account()
    before = snapshot_files(mpqp_home)

    azure_connection.config_azure_account(
        _RESOURCE_ID, "westeurope", persist=False, check=False
    )

    assert snapshot_files(mpqp_home) == before
    assert env_manager.get_env_variable("AZURE_CONFIGURED") == "True"
    azure_connection.get_azure_workspace()
    workspace.assert_called_once_with(resource_id=_RESOURCE_ID, location="westeurope")


@pytest.mark.parametrize("persist", [True, False])
def test_failed_check_keeps_previous_account(
    mpqp_home: Path, workspace: Mock, persist: bool
):
    _save_previous_account()
    before = snapshot_files(mpqp_home)
    workspace.side_effect = ValueError("workspace not found")

    with pytest.raises(errors.AzureRemoteExecutionError):
        azure_connection.config_azure_account(
            _RESOURCE_ID, "westeurope", persist=persist
        )

    assert snapshot_files(mpqp_home) == before
    assert env_manager.get_env_variable("AZURE_RESOURCE_ID") == "/subscriptions/old"


def test_config_azure_account_refuses_to_overwrite(mpqp_home: Path, workspace: Mock):
    _save_previous_account()
    before = snapshot_files(mpqp_home)

    with pytest.raises(errors.AzureRemoteExecutionError):
        azure_connection.config_azure_account(
            _RESOURCE_ID, "westeurope", overwrite=False, check=False
        )

    assert snapshot_files(mpqp_home) == before


def test_delete_azure_account_without_configuration(mpqp_home: Path):
    (mpqp_home / ".mpqp" / ".env").unlink()
    (mpqp_home / ".mpqp").rmdir()

    with patch("builtins.input", side_effect=AssertionError("prompted")):
        azure_connection.delete_azure_account()

    assert snapshot_files(mpqp_home) == {}


def test_azure_remote_execution_error_is_remote_error():
    assert issubclass(errors.AzureRemoteExecutionError, errors.RemoteExecutionError)
    assert issubclass(errors.IonQRemoteExecutionError, errors.RemoteExecutionError)
