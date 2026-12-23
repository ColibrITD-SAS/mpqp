from __future__ import annotations

import os
from getpass import getpass
from typing import Any

from termcolor import colored

from mpqp.environment.env_manager import (
    MPQP_ENV,
    get_env_variable,
    load_env_variables,
    save_env_variable,
)
from mpqp.tools.errors import QLMRemoteExecutionError

QLM_connection = None


def config_qlm_account(
    username: str,
    password: str,
    global_config: bool = False,
    backup_netrc: bool = True,
    *,
    persist: bool = True,
    check: bool = True,
    overwrite: bool = True,
) -> None:
    """Configures and saves locally QLM account's information.

    Args:
        username: QLM username.
        password: QLM password.
        global_config: If True, this QLM account will be configured to work even
            outside MPQP.
        backup_netrc: If True and the account is not global, an existing
            ``~/.netrc`` is renamed to ``~/.netrc_back``, since it would
            override the configuration.
        persist: Only ``True`` is supported for QLM.
        check: If ``True``, the credentials are tested, and the previous
            configuration is restored if they are refused.
        overwrite: If ``False``, an already configured account is not replaced.

    Raises:
        NotImplementedError: If ``persist`` is ``False``.
        QLMRemoteExecutionError: If the account is already configured and
            ``overwrite`` is ``False``, if the credentials are refused, or if
            the account could not be saved.

    Example:
        >>> config_qlm_account("alice", "my-password")
    """
    if not persist:
        raise NotImplementedError(
            "QLM accounts can only be saved (persist=True), not kept in memory."
        )
    if not overwrite and get_env_variable("QLM_CONFIGURED") == "True":
        raise QLMRemoteExecutionError(
            "A QLM account is already configured and overwrite is disabled."
        )

    if global_config and any(c in username + password for c in "\r\n"):
        raise QLMRemoteExecutionError(
            "QLM username and password cannot contain a line break."
        )

    file_content = None
    netrc_path = os.path.expanduser("~") + "/.netrc"
    renamed = False
    previous_process_env = {
        key: os.environ.get(key) for key in ("QLM_USER", "QLM_PASSWD")
    }
    if global_config:
        try:
            with open(netrc_path, "r") as file:
                file_content = file.read()
        except Exception:
            pass

    try:
        if global_config:
            fd = os.open(netrc_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w") as file:
                file.write(f"""\
machine qlm35e.neasqc.eu
login {username}
password {password}""")
            os.chmod(netrc_path, 0o600)
        elif backup_netrc and os.path.exists(netrc_path):
            os.rename(netrc_path, netrc_path + "_back")
            renamed = True

        if check:
            from qat.qlmaas import (
                QLMaaSConnection,  # pyright: ignore[reportAttributeAccessIssue]
            )

            # QLMaaSConnection reads the credentials from the environment first.
            os.environ["QLM_USER"] = username
            os.environ["QLM_PASSWD"] = password
            c = QLMaaSConnection(
                hostname="qlm35e.neasqc.eu",
                port=443,
                authentication="password",
                timeout=2500,
            )
            c.create_config()

    except Exception as err:
        if global_config:
            if file_content is None:
                try:
                    os.remove(netrc_path)
                except FileNotFoundError:
                    pass
            else:
                with open(netrc_path, "w") as file:
                    file.write(file_content)
        elif renamed:
            os.rename(netrc_path + "_back", netrc_path)
        raise QLMRemoteExecutionError(
            "Error when saving the account.\nTrace: " + str(err)
        )
    finally:
        for key, value in previous_process_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    save_env_variable("QLM_USER", username)
    if not global_config:
        save_env_variable("QLM_PASSWD", password)
    save_env_variable("QLM_CONFIGURED", "True")


def setup_qlm_account() -> tuple[str, list[Any]]:
    """Setups the QLM account, by looking at the existing configuration, asking
    for username/password and updating the current account."""
    already_configured = get_env_variable("QLM_CONFIGURED") == "True"

    if already_configured:
        decision = input(
            "An QLM account is already configured. Do you want to update it? [y/N] "
        )
        if decision.lower().strip() != "y":
            return "Canceled.", []

    username = input("Enter your QLM username: ")
    password = getpass("Enter your QLM password (hidden): ")
    global_decision = input(
        "Do you want to configure this account only for MPQP? [y/N] "
    )
    global_config = True if global_decision.lower().strip() != "y" else False

    backup_netrc = True
    if not global_config and os.path.exists(os.path.expanduser("~") + "/.netrc"):
        rename_decision = input(
            "'~/.netrc' already exists and will override the configuration. "
            "Do you want to rename it in '~/.netrc_back'? [Y/n]"
        )
        backup_netrc = rename_decision.lower().strip() in ("", "y", "yes")

    try:
        config_qlm_account(username, password, global_config, backup_netrc)
    except QLMRemoteExecutionError as err:
        print(colored(str(err), "red"))
        getpass("Press 'Enter' to continue")
        return "", []
    return "QLM account correctly configured", []


def get_all_job_ids() -> list[str]:
    """Retrieves from the remote QLM all the job-ids associated with this account.

    Returns:
        List of all job-ids associated with this account.

    Example:
        >>> get_all_job_ids()
        ['Job144361', 'Job144360', 'Job144359', 'Job144358', 'Job144357', 'Job143334', 'Job143333', 'Job143332',
        'Job141862', 'Job141861', 'Job141722', 'Job141720', 'Job141716', 'Job141715', 'Job141712', 'Job19341']

    """

    if get_env_variable("QLM_CONFIGURED") == "True":
        connection = get_QLMaaSConnection()
        return [job_info.id for job_info in connection.get_jobs_info()]
    return []


def delete_qlm_account(remove_netrc: bool = False) -> tuple[str, list[Any]]:
    """Deletes the locally stored QLM account configuration. Does nothing if no
    account is configured.

    Args:
        remove_netrc: If True, ``~/.netrc`` is also removed.

    Example:
        >>> delete_qlm_account(remove_netrc=True)
    """
    global QLM_connection

    if get_env_variable("QLM_CONFIGURED") != "True":
        return "QLM account is not configured.", []

    netrc_path = os.path.expanduser("~") + "/.netrc"
    if remove_netrc and os.path.exists(netrc_path):
        try:
            os.remove(netrc_path)
        except Exception as err:
            print(colored(f"Could not remove ~/.netrc: {err}", "red"))

    save_env_variable("QLM_USER", "")
    save_env_variable("QLM_PASSWD", "")
    save_env_variable("QLM_CONFIGURED", "False")

    QLM_connection = None
    return "QLM account deleted", []


def get_QLMaaSConnection():
    """Connects to the QLM and returns the QLMaaSConnection. If the connection
    was already established, we only return the one stored in global variable,
    otherwise we instantiate a new QLMaaSConnection."""

    global QLM_connection
    if QLM_connection is None:
        loaded = load_env_variables()
        if not loaded:
            raise IOError(
                "Could not load environment variables from the configuration "
                f"file: {MPQP_ENV}"
            )

        if get_env_variable("QLM_CONFIGURED") == "False":
            raise QLMRemoteExecutionError(
                "Error when instantiating QLMaaSConnection. No QLM account configured."
            )

        from qat.qlmaas.connection import QLMaaSConnection

        QLM_connection = QLMaaSConnection(
            hostname="qlm35e.neasqc.eu",
            port=443,
            authentication="password",
            timeout=2500,
        )
    return QLM_connection
