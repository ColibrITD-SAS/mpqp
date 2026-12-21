"""Programmatic entry points to configure, delete and inspect the connections
to the remote providers, without any interactive prompt."""

from enum import Enum
from typing import Any, Callable

from mpqp.environment.env_manager import get_env_variable
from mpqp.execution.connection.aws_connection import (
    config_aws_braket_account,
    config_aws_braket_profile,
    delete_aws_braket_account,
)
from mpqp.execution.connection.azure_connection import (
    config_azure_account,
    delete_azure_account,
)
from mpqp.execution.connection.ibm_connection import (
    config_ibm_account,
    delete_ibm_account,
)
from mpqp.execution.connection.ionq_connection import (
    config_ionq_account,
    delete_ionq_account,
)
from mpqp.execution.connection.qlm_connection import (
    config_qlm_account,
    delete_qlm_account,
)


class Provider(Enum):
    """Remote providers for which a connection can be configured."""

    IBM = "ibm"
    QLM = "qlm"
    AWS_BRAKET = "aws_braket"
    IONQ = "ionq"
    AZURE = "azure"


def _to_provider(provider: "Provider | str") -> Provider:
    if isinstance(provider, Provider):
        return provider
    try:
        return Provider(provider.strip().lower())
    except ValueError:
        raise ValueError(
            f"Unknown provider {provider!r}. Expected one of: "
            + ", ".join(p.value for p in Provider)
        ) from None


def config_connection(provider: "Provider | str", **credentials: Any) -> None:
    """Configures the connection to a remote provider.

    Args:
        provider: A :class:`Provider` or its name (e.g. ``"ibm"``).
        credentials: Arguments of the provider's configuration function
            (``config_ibm_account``, ``config_qlm_account``,
            ``config_aws_braket_account``, ``config_ionq_account`` or
            ``config_azure_account``), including ``persist``, ``check`` and
            ``overwrite``. For Amazon Braket, giving ``profile_name`` selects
            an existing AWS profile (``config_aws_braket_profile``).

    Raises:
        ValueError: If the provider is unknown.

    Example:
        >>> config_connection("ibm", token="my-api-key", persist=False)
        >>> config_connection(
        ...     Provider.AWS_BRAKET,
        ...     access_key_id="AKIA...",
        ...     secret_access_key="...",
        ...     region="eu-west-3",
        ...     persist=False,
        ... )
    """
    provider = _to_provider(provider)
    configurators: dict[Provider, Callable[..., None]] = {
        Provider.IBM: config_ibm_account,
        Provider.QLM: config_qlm_account,
        Provider.AWS_BRAKET: (
            config_aws_braket_profile
            if "profile_name" in credentials
            else config_aws_braket_account
        ),
        Provider.IONQ: config_ionq_account,
        Provider.AZURE: config_azure_account,
    }
    configurators[provider](**credentials)


def delete_connection(provider: "Provider | str") -> None:
    """Deletes the configuration of a remote provider. Does nothing if it is not
    configured.

    Args:
        provider: A :class:`Provider` or its name (e.g. ``"ibm"``).

    Raises:
        ValueError: If the provider is unknown.

    Example:
        >>> delete_connection("ionq")
    """
    provider = _to_provider(provider)
    deleters: dict[Provider, Callable[[], Any]] = {
        Provider.IBM: delete_ibm_account,
        Provider.QLM: delete_qlm_account,
        Provider.AWS_BRAKET: delete_aws_braket_account,
        Provider.IONQ: delete_ionq_account,
        Provider.AZURE: delete_azure_account,
    }
    deleters[provider]()


def _mask(secret: str) -> str:
    if secret == "":
        return ""
    return "****" + secret[-4:] if len(secret) > 8 else "****"


def get_connections_info() -> dict[Provider, dict[str, object]]:
    """Returns the stored configuration of each provider, without any network
    access. Secrets are masked.

    Example:
        >>> get_connections_info()[Provider.IONQ]
        {'configured': True, 'token': '****9999'}
    """

    def configured(variable: str) -> bool:
        return get_env_variable(variable) == "True"

    return {
        Provider.IBM: {
            "configured": configured("IBM_CONFIGURED"),
            "channel": get_env_variable("IBM_CHANNEL"),
            "instance": get_env_variable("IBM_INSTANCE"),
            "token": _mask(get_env_variable("IBM_TOKEN")),
        },
        Provider.QLM: {
            "configured": configured("QLM_CONFIGURED"),
            "username": get_env_variable("QLM_USER"),
        },
        Provider.AWS_BRAKET: {
            "configured": configured("BRAKET_CONFIGURED"),
            "auth_method": get_env_variable("BRAKET_AUTH_METHOD"),
            "profile": get_env_variable("BRAKET_PROFILE"),
            "region": get_env_variable("AWS_DEFAULT_REGION"),
            "access_key_id": _mask(get_env_variable("AWS_ACCESS_KEY_ID")),
        },
        Provider.IONQ: {
            "configured": configured("IONQ_CONFIGURED"),
            "token": _mask(get_env_variable("IONQ_TOKEN")),
        },
        Provider.AZURE: {
            "configured": configured("AZURE_CONFIGURED"),
            "resource_id": _mask(get_env_variable("AZURE_RESOURCE_ID")),
            "location": get_env_variable("AZURE_LOCATION"),
        },
    }
