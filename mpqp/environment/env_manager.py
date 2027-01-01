"""This module takes care of saving and loading the configuration of supported
providers in our configuration file, located at ``~/.mpqp/.env``."""

import os
from pathlib import Path

from dotenv import dotenv_values, set_key, unset_key

MPQP_ENV = Path("~/.mpqp/.env").expanduser()

_session_env: dict[str, str] = {}
"""In-memory values, with priority over the configuration file and the process
environment. They are never written to disk."""


def _create_config_if_needed():
    """If configuration file does not exist we create it."""
    # convert from old format to new one
    if MPQP_ENV.parent.is_file():
        os.rename(MPQP_ENV.parent, MPQP_ENV.parent.with_suffix(".tmp"))
        MPQP_ENV.parent.mkdir(parents=True, exist_ok=True)
        os.rename(MPQP_ENV.parent.with_suffix(".tmp"), MPQP_ENV)
        return

    if not MPQP_ENV.exists():
        MPQP_ENV.parent.mkdir(parents=True, exist_ok=True)
        MPQP_ENV.touch()


def get_existing_config_str() -> str:
    """Gets the content of the configuration file.

    Returns:
        The content of the configuration file.

    Example:
        >>> save_env_variable('QLM_USER', 'hjaffali')
        True
        >>> save_env_variable('QLM_PASSWD', '****************')
        True
        >>> save_env_variable('QLM_CONFIGURED', 'True')
        True
        >>> save_env_variable('BRAKET_CONFIGURED', 'True')
        True
        >>> print(get_existing_config_str()) # doctest: +NORMALIZE_WHITESPACE
        QLM_USER='hjaffali'
        QLM_PASSWD='****************'
        QLM_CONFIGURED='True'
        BRAKET_CONFIGURED='True'

    """
    if not MPQP_ENV.exists():
        return ""
    with MPQP_ENV.open("r") as env:
        file_str = env.read()
    return file_str


def set_session_env_variable(key: str, value: str) -> None:
    """Sets a variable in memory only, without touching the configuration file.

    Args:
        key: Name of the variable.
        value: Value of the variable (can be empty).
    """
    _session_env[key] = value


def remove_session_env_variable(key: str) -> None:
    """Removes a variable set with :func:`set_session_env_variable`, if any."""
    _session_env.pop(key, None)


def is_session_env_variable(key: str) -> bool:
    """Whether ``key`` was set in memory with :func:`set_session_env_variable`."""
    return key in _session_env


def load_env_variables() -> bool:
    """Loads the variables stored in the configuration file.

    Keys set in memory are left untouched.

    Returns:
        ``True`` if the variables are loaded correctly.

    Example:
        >>> os.getenv("IBM_CONFIGURED")  # doctest: +SKIP
        >>> open(os.path.expanduser("~") + "/.mpqp/.env", "w").write("IBM_CONFIGURED='True'\\n")
        22
        >>> os.getenv("IBM_CONFIGURED")  # doctest: +SKIP
        >>> load_env_variables()
        True
        >>> os.getenv("IBM_CONFIGURED")
        'True'

    """
    values = {
        k: v
        for k, v in dotenv_values(MPQP_ENV).items()
        if v is not None and k not in _session_env
    }
    os.environ.update(values)
    return bool(values)


def get_env_variable(key: str) -> str:
    """Returns the value associated with the key in parameter, looked up in
    memory, then in the configuration file, then in the process environment. If
    the variable does not exist, an empty string is returned.

    Args:
        key: The key for which we want to get the value.

    Example:
        >>> save_env_variable("BRAKET_CONFIGURED", 'True')
        True
        >>> get_env_variable("BRAKET_CONFIGURED")
        'True'
        >>> get_env_variable("RaNdOM")
        ''

    """
    if key in _session_env:
        return _session_env[key]
    load_env_variables()
    return os.getenv(key, "")


def save_env_variable(key: str, value: str) -> bool:
    """Adds or updates the ``key`` environment variable in the configuration file.

    Args:
        key: Name of the environment variable.
        value: Value of the environment variable.

    Returns:
        ``True`` if the save was successful.

    Examples:
        >>> get_env_variable("RaNdOM")
        ''
        >>> save_env_variable("RaNdOM", "azertyuiop")
        True
        >>> get_env_variable("RaNdOM")
        'azertyuiop'

    """
    _create_config_if_needed()
    remove_session_env_variable(key)

    try:
        a, _, _ = set_key(MPQP_ENV, key, value)
        if a is None:
            raise SystemError(
                "Something went wrong when trying to modify the MPQP "
                "connections configuration."
            )
        load_env_variables()
    except ValueError as e:
        print(e)
        return False

    return a


def remove_env_variable(key: str) -> bool:
    """Remove a variable from MPQP's configuration and current environment.

    Args:
        key: Name of the environment variable to remove.

    Returns:
        ``True`` when the variable was removed or was already absent.

    Example:
        >>> save_env_variable("RaNdOM", "azertyuiop")
        True
        >>> remove_env_variable("RaNdOM")
        True
        >>> get_env_variable("RaNdOM")
        ''
    """
    remove_session_env_variable(key)
    removed = True
    if MPQP_ENV.exists() and key in dotenv_values(MPQP_ENV):
        unset, _ = unset_key(MPQP_ENV, key)
        removed = unset is not False
    os.environ.pop(key, None)
    return removed
