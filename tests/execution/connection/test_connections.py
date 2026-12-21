from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest

import mpqp.execution.connection.aws_connection as aws_connection
import mpqp.execution.connection.azure_connection as azure_connection
import mpqp.execution.connection.connections as connections
import mpqp.execution.connection.ibm_connection as ibm_connection
import mpqp.execution.connection.ionq_connection as ionq_connection
import mpqp.execution.connection.qlm_connection as qlm_connection
from mpqp.environment import env_manager
from mpqp.execution.connection.connections import (
    Provider,
    config_connection,
    delete_connection,
    get_connections_info,
)

_PROVIDER_VALUES = ("ibm", "qlm", "aws_braket", "ionq", "azure")


def _patch_function(
    monkeypatch: pytest.MonkeyPatch, module: ModuleType, name: str
) -> Mock:
    function = Mock(return_value=None)
    monkeypatch.setattr(module, name, function, raising=False)
    monkeypatch.setattr(connections, name, function, raising=False)
    return function


def test_provider_values():
    assert {provider.name: provider.value for provider in Provider} == {
        "IBM": "ibm",
        "QLM": "qlm",
        "AWS_BRAKET": "aws_braket",
        "IONQ": "ionq",
        "AZURE": "azure",
    }


def test_mpqp_execution_exports_connection_api():
    import mpqp.execution as execution

    assert execution.Provider is Provider
    assert execution.config_connection is config_connection
    assert execution.delete_connection is delete_connection
    assert execution.get_connections_info is get_connections_info


@pytest.mark.parametrize(
    "provider, credentials, module, function_name",
    [
        (
            Provider.IBM,
            {"token": "ibm-token", "channel": "ibm_cloud", "instance": "crn:1"},
            ibm_connection,
            "config_ibm_account",
        ),
        (
            Provider.QLM,
            {"username": "alice", "password": "qlm-password", "persist": True},
            qlm_connection,
            "config_qlm_account",
        ),
        (
            Provider.AWS_BRAKET,
            {
                "access_key_id": "AKIAKEY",
                "secret_access_key": "aws-secret",
                "region": "eu-west-3",
                "check": False,
            },
            aws_connection,
            "config_aws_braket_account",
        ),
        (
            Provider.AWS_BRAKET,
            {"profile_name": "team", "persist": False},
            aws_connection,
            "config_aws_braket_profile",
        ),
        (
            Provider.IONQ,
            {"token": "ionq-token"},
            ionq_connection,
            "config_ionq_account",
        ),
        (
            Provider.AZURE,
            {"resource_id": "/subscriptions/1", "location": "westeurope"},
            azure_connection,
            "config_azure_account",
        ),
    ],
    ids=["ibm", "qlm", "aws-keys", "aws-profile", "ionq", "azure"],
)
def test_config_connection_dispatches_credentials(
    monkeypatch: pytest.MonkeyPatch,
    provider: Provider,
    credentials: dict[str, object],
    module: ModuleType,
    function_name: str,
):
    names = [
        "config_ibm_account",
        "config_qlm_account",
        "config_aws_braket_account",
        "config_aws_braket_profile",
        "config_ionq_account",
        "config_azure_account",
    ]
    modules = [
        ibm_connection,
        qlm_connection,
        aws_connection,
        aws_connection,
        ionq_connection,
        azure_connection,
    ]
    functions = {
        name: _patch_function(monkeypatch, owner, name)
        for name, owner in zip(names, modules, strict=True)
    }

    assert config_connection(provider, **credentials) is None

    functions.pop(function_name).assert_called_once_with(**credentials)
    for other in functions.values():
        other.assert_not_called()


@pytest.mark.parametrize(
    "name, expected",
    [(" IBM ", "config_ibm_account"), ("Aws_Braket", "config_aws_braket_account")],
)
def test_config_connection_accepts_provider_names(
    monkeypatch: pytest.MonkeyPatch, name: str, expected: str
):
    owner = ibm_connection if expected == "config_ibm_account" else aws_connection
    function = _patch_function(monkeypatch, owner, expected)

    config_connection(name, token="t")

    function.assert_called_once_with(token="t")


@pytest.mark.parametrize(
    "provider, module, function_name",
    [
        (Provider.IBM, ibm_connection, "delete_ibm_account"),
        (Provider.QLM, qlm_connection, "delete_qlm_account"),
        (Provider.AWS_BRAKET, aws_connection, "delete_aws_braket_account"),
        (Provider.IONQ, ionq_connection, "delete_ionq_account"),
        (Provider.AZURE, azure_connection, "delete_azure_account"),
        ("azure", azure_connection, "delete_azure_account"),
    ],
    ids=["ibm", "qlm", "aws", "ionq", "azure", "azure-name"],
)
def test_delete_connection_dispatches(
    monkeypatch: pytest.MonkeyPatch,
    provider: Provider | str,
    module: ModuleType,
    function_name: str,
):
    function = _patch_function(monkeypatch, module, function_name)
    monkeypatch.setattr("builtins.input", Mock(side_effect=AssertionError("prompted")))

    delete_connection(provider)

    function.assert_called_once()


@pytest.mark.parametrize("function", [config_connection, delete_connection])
def test_unknown_provider_name_lists_valid_values(function: Callable[..., object]):
    with pytest.raises(ValueError, match="ibm") as error:
        function("dwave")

    for value in _PROVIDER_VALUES:
        assert value in str(error.value)


def _configure_all(monkeypatch: pytest.MonkeyPatch) -> None:
    values = {
        "IBM_CONFIGURED": "True",
        "IBM_TOKEN": "ibmPrefixToken-ibm9",
        "IBM_CHANNEL": "ibm_cloud",
        "IBM_INSTANCE": "crn:instance",
        "QLM_CONFIGURED": "True",
        "QLM_USER": "alice",
        "QLM_PASSWD": "qlm-password-secret",
        "BRAKET_CONFIGURED": "True",
        "BRAKET_AUTH_METHOD": "ENVIRONMENT",
        "BRAKET_PROFILE": "",
        "IONQ_CONFIGURED": "True",
        "IONQ_TOKEN": "ionq5678",
        "AZURE_CONFIGURED": "True",
        "AZURE_RESOURCE_ID": "/subscriptions/azure-resource-0042",
        "AZURE_LOCATION": "westeurope",
    }
    for key, value in values.items():
        env_manager.save_env_variable(key, value)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAPREFIXKEY1234")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-secret-access-key")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "eu-west-3")


def test_get_connections_info_masks_secrets(
    mpqp_home: Path, no_network: None, monkeypatch: pytest.MonkeyPatch
):
    _configure_all(monkeypatch)

    info = get_connections_info()

    assert set(info) == set(Provider)
    assert info[Provider.IBM] == {
        "configured": True,
        "channel": "ibm_cloud",
        "instance": "crn:instance",
        "token": "****ibm9",
    }
    assert info[Provider.QLM] == {"configured": True, "username": "alice"}
    assert info[Provider.AWS_BRAKET] == {
        "configured": True,
        "auth_method": "ENVIRONMENT",
        "profile": "",
        "region": "eu-west-3",
        "access_key_id": "****1234",
    }
    assert info[Provider.IONQ] == {"configured": True, "token": "****"}
    assert set(info[Provider.AZURE]) == {"configured", "resource_id", "location"}
    assert info[Provider.AZURE]["location"] == "westeurope"


def test_get_connections_info_repr_has_no_secret(
    mpqp_home: Path, no_network: None, monkeypatch: pytest.MonkeyPatch
):
    _configure_all(monkeypatch)

    text = repr(get_connections_info())

    for secret in (
        "ibmPrefixToken",
        "qlm-password-secret",
        "AKIAPREFIX",
        "aws-secret-access-key",
        "ionq5678",
    ):
        assert secret not in text


def test_get_connections_info_without_configuration(mpqp_home: Path, no_network: None):
    info = get_connections_info()

    assert info[Provider.IBM]["configured"] is False
    assert info[Provider.IBM]["token"] == ""
    assert info[Provider.IONQ]["token"] == ""
    assert info[Provider.AWS_BRAKET]["access_key_id"] == ""
