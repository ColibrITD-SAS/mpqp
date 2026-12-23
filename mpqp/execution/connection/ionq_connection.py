from getpass import getpass
from typing import Any, Optional

from termcolor import colored

from mpqp.environment.env_manager import (
    get_env_variable,
    remove_session_env_variable,
    save_env_variable,
    set_session_env_variable,
)
from mpqp.tools.errors import IonQRemoteExecutionError


def config_ionq_account(
    token: str,
    *,
    persist: bool = True,
    check: bool = True,
    overwrite: bool = True,
) -> None:
    """Configure the IonQ account by setting the API token.

    Args:
        token: The IonQ API token.
        persist: If ``False``, nothing is written on disk and the token is
            only valid for the current Python session.
        check: If ``True``, the token is tested before anything is written, and
            the configuration is left untouched if it is refused.
        overwrite: If ``False``, an already configured account is not replaced.

    Raises:
        IonQRemoteExecutionError: If the account is already configured and
            ``overwrite`` is ``False``, or if the token is refused.

    Example:
        >>> config_ionq_account("my-api-key", persist=False)
    """
    if not overwrite and get_env_variable("IONQ_CONFIGURED") == "True":
        raise IonQRemoteExecutionError(
            "An IonQ account is already configured and overwrite is disabled."
        )
    if check and not test_ionq_connection(token):
        raise IonQRemoteExecutionError("The IonQ API token was refused.")

    if persist:
        save_env_variable("IONQ_TOKEN", token)
        save_env_variable("IONQ_CONFIGURED", "True")
    else:
        set_session_env_variable("IONQ_TOKEN", token)
        set_session_env_variable("IONQ_CONFIGURED", "True")


def setup_ionq_account():
    """Ask for the IonQ API token, and configure the account.

    Returns:
        tuple: A message indicating the result of the configuration and an empty
        list (used to conform to the protocol needed by the functions calling
        this one).
    """
    if get_env_variable("IONQ_CONFIGURED") == "True":
        decision = input(
            "IONQ key is already configured. Do you want to update it? [y/N]"
        )
        if decision.lower().strip() != "y":
            return "Canceled.", []

    token = getpass("Enter your IONQ token (hidden): ")
    if token == "":
        print(colored("Empty credentials", "red"))
        getpass("Press 'Enter' to continue")
        return "", []
    try:
        config_ionq_account(token)
    except IonQRemoteExecutionError as err:
        print(colored(str(err), "red"))
        getpass("Press 'Enter' to continue")
        return "", []
    return "IONQ key correctly configured", []


def test_ionq_connection(key: Optional[str] = None) -> bool:
    """Test the connection to the IonQ service.

    Args:
        key: The API key for authenticating with the IonQ service.

    Returns:
        bool: True if the connection is successful, False otherwise.
    """
    import cirq_ionq as ionq
    from cirq_ionq.ionq_exceptions import IonQException

    service = ionq.Service(api_key=key, default_target="simulator")
    try:
        service.list_jobs()
        return True
    except IonQException:
        print(colored("Wrong credentials", "red"))
        return False


def delete_ionq_account() -> tuple[str, list[Any]]:
    """Delete the IonQ API key configuration, locally stored or in memory. Does
    nothing if no account is configured."""
    if get_env_variable("IONQ_CONFIGURED") != "True":
        return "IonQ account is not configured.", []

    remove_session_env_variable("IONQ_TOKEN")
    remove_session_env_variable("IONQ_CONFIGURED")
    if get_env_variable("IONQ_CONFIGURED") == "True":
        save_env_variable("IONQ_TOKEN", "")
        save_env_variable("IONQ_CONFIGURED", "False")
    return "IonQ account deleted.", []


def get_ionq_account_info() -> str:
    """Get the IonQ API key from the environment variables.

    Returns:
        str: A string containing the IonQ API key.
    """
    IONQ_TOKEN = get_env_variable("IONQ_TOKEN")
    if IONQ_TOKEN == "":
        return "Account not configured"
    else:
        display = IONQ_TOKEN[:5] + "*****"

    return "   IONQ_TOKEN: " + display


def get_ionq_job_ids() -> list[str]:
    """Retrieves ionq job IDs associated with IonQ jobs.

    Returns:
        A list of job IDs.
    """
    ionq_job_ids = []
    if get_env_variable("IONQ_CONFIGURED") == "True":
        import cirq_ionq as ionq

        service = ionq.Service(api_key=get_env_variable("IONQ_TOKEN") or None)
        ionq_job_ids = [job.job_id() for job in service.list_jobs()]
    return ionq_job_ids
