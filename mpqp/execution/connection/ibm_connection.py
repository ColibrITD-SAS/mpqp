from getpass import getpass
from typing import TYPE_CHECKING, Any, Optional

from termcolor import colored

from mpqp.environment.env_manager import (
    get_env_variable,
    is_session_env_variable,
    remove_session_env_variable,
    save_env_variable,
    set_session_env_variable,
)
from mpqp.execution.devices import IBMDevice
from mpqp.tools.errors import IBMRemoteExecutionError

if TYPE_CHECKING:
    from qiskit.providers.backend import BackendV2
    from qiskit_ibm_runtime import QiskitRuntimeService, Session


_IBMSessionKey = tuple[object, Optional[str], str]
_ibm_sessions: dict[_IBMSessionKey, "Session"] = {}
Runtime_Service: dict[Optional[str], "QiskitRuntimeService"] = {}
"""Dictionary regrouping QiskitRuntimeServices related to specific instances (key)."""


def config_ibm_account(
    token: str,
    channel: str = "ibm_quantum_platform",
    instance: Optional[str] = None,
    *,
    persist: bool = True,
    check: bool = True,
    overwrite: bool = True,
) -> None:
    """Configure IBM Quantum account's information, saved locally or kept in
    memory only.

    Args:
        token: IBM Quantum API token (API key).
        channel: The channel to use for the account (default is "ibm_quantum_platform").
        instance: This is an optional parameter to specify the CRN  or service name.
                If set, it will define a default instance for service instantiation,
                if not set, the service will fetch all instances accessible within the account.
        persist: If ``False``, nothing is written on disk and the account is
            only valid for the current Python session.
        check: If ``True``, the credentials are tested before anything is
            written, and the configuration is left untouched if they are refused.
        overwrite: If ``False``, an already configured account is not replaced.

    Raises:
        IBMRemoteExecutionError: If the account is already configured and
            ``overwrite`` is ``False``, if the credentials are refused, or if the
            account could not be saved.

    Example:
        >>> config_ibm_account("my-api-key", persist=False)
    """
    from qiskit_ibm_runtime import QiskitRuntimeService

    token = token.strip()
    channel = channel.strip()
    if not overwrite and get_env_variable("IBM_CONFIGURED") == "True":
        raise IBMRemoteExecutionError(
            "An IBM account is already configured and overwrite is disabled."
        )

    service = None
    if check:
        try:
            service = QiskitRuntimeService(
                channel=channel,  # pyright: ignore[reportArgumentType]
                token=token,
                instance=instance,
            )
        except Exception as err:
            raise IBMRemoteExecutionError(
                "Error when checking the account.\nTrace: " + str(err)
            )

    keys = {
        "IBM_TOKEN": token,
        "IBM_CHANNEL": channel,
        "IBM_INSTANCE": instance if instance is not None else "",
        "IBM_CONFIGURED": "True",
    }
    Runtime_Service.clear()
    if persist:
        for key in keys:
            remove_session_env_variable(key)
        try:
            QiskitRuntimeService.save_account(
                channel=channel,  # pyright: ignore[reportArgumentType]
                token=token,
                instance=instance,
                overwrite=True,
                set_as_default=True,
            )
        except Exception as err:
            raise IBMRemoteExecutionError(
                "Error when saving the account.\nTrace: " + str(err)
            )
        for key, value in keys.items():
            save_env_variable(key, value)
    else:
        for key, value in keys.items():
            set_session_env_variable(key, value)
        if service is not None:
            Runtime_Service[None] = service


def setup_ibm_account():
    """Set up and update the IBM Quantum account using the existing
    configuration (or by asking for the token if not already configured).

    Note:
      - The credential you enter here is an IBM Cloud API key.
      - The same IBM Cloud API key is used for both channels:
        ``ibm_quantum_platform``
        ``ibm_cloud``

    """
    was_configured = get_env_variable("IBM_CONFIGURED") == "True"

    if was_configured:
        decision = input(
            "An IBMQ account is already configured. Do you want to update it? [y/N]"
        )
        if decision.lower().strip() != "y":
            return "Canceled.", []

    DEFAULT_CHANNEL = "ibm_quantum_platform"
    OTHER_CHANNELS = {"ibm_cloud"}
    channel = input(
        f"Enter the channel ({colored(DEFAULT_CHANNEL, attrs=['underline'])}, "
        f"{', '.join(OTHER_CHANNELS)}): "
    ).strip()
    if channel == "":
        channel = DEFAULT_CHANNEL
        print(colored(f"channel set to {DEFAULT_CHANNEL}", "yellow"))

    if channel not in OTHER_CHANNELS.union({DEFAULT_CHANNEL}):
        print(
            colored(
                f"Invalid channel. Use one of {OTHER_CHANNELS.union({DEFAULT_CHANNEL})}.",
                "red",
            )
        )
        getpass("Press 'Enter' to continue")
        return "", []

    token = getpass("Enter your IBM Cloud API key (hidden): ").strip()
    if token == "":
        print(colored("Empty credentials", "red"))
        getpass("Press 'Enter' to continue")
        return "", []

    instance = input(
        f"Enter the default instance CRN (optional, if not set service will fetch all instances"
        "accessible by this account) :"
    ).strip()
    if instance == "":
        instance = None

    try:
        config_ibm_account(token, channel, instance)
    except IBMRemoteExecutionError as err:
        print(colored(str(err), "red"))
        getpass("Press 'Enter' to continue")
        return "", []
    return "IBMQ account correctly configured", []


def test_connection() -> bool:
    """Test if the connection to the provider works.

    Returns:
        ``False`` if login failed.
    """
    from qiskit_ibm_runtime import QiskitRuntimeService
    from qiskit_ibm_runtime.exceptions import IBMNotAuthorizedError

    try:
        Runtime_Service[None] = QiskitRuntimeService()
    except IBMNotAuthorizedError as err:
        if "Login failed" in str(err):
            print(colored("Wrong credentials", "red"))
            return False
        else:
            raise err
    return True


def get_QiskitRuntimeService(instance: Optional[str] = None) -> "QiskitRuntimeService":
    """Return the QiskitRuntimeService needed for remote connection and
    execution.

    Args:
        instance: IBM Quantum instance used to instantiate the QiskitRuntime service.

    Raises:
        IBMRemoteExecutionError: When the ``qiskit`` runtime is not configured
            or the configuration cannot be retrieved.

    Example:
        >>> service = get_QiskitRuntimeService()
        >>> service.jobs()
        [<RuntimeJob('cmdj3b4nktricigarn8g', 'estimator')>,
         <RuntimeJob('cmdj3a74mi97k7j7ujv0', 'sampler')>,
         <RuntimeJob('cmama29054sir2cq94og', 'estimator')>,
         <RuntimeJob('cmama14pduldih1q4ktg', 'sampler')>,
         <RuntimeJob('cm7vds4pduldih1k1mq0', 'sampler')>]

    """
    from qiskit_ibm_runtime import QiskitRuntimeService

    if instance not in Runtime_Service:
        if get_env_variable("IBM_CONFIGURED") == "False":
            raise IBMRemoteExecutionError(
                "Error when instantiating QiskitRuntimeService. No IBM account configured."
            )
        try:
            if is_session_env_variable("IBM_TOKEN"):
                Runtime_Service[instance] = QiskitRuntimeService(
                    channel=get_env_variable(  # pyright: ignore[reportArgumentType]
                        "IBM_CHANNEL"
                    ),
                    token=get_env_variable("IBM_TOKEN"),
                    instance=instance or get_env_variable("IBM_INSTANCE") or None,
                )
            else:
                Runtime_Service[instance] = QiskitRuntimeService(instance=instance)
        except Exception as err:
            raise IBMRemoteExecutionError(
                "Error when instantiating QiskitRuntimeService (probably wrong token saved "
                "in the account).\nTrace: " + str(err)
            )
    return Runtime_Service[instance]


def get_active_account_info() -> str:
    """Return the information concerning the active IBM Quantum account.

    Returns:
        The description containing the account information.

    Example:
        >>> print(get_active_account_info())
            Channel: ibm_quantum
            Instance: ibm-q-startup/colibritd/default
            Token: bf5e5*****
            URL: https://auth.quantum-computing.ibm.com/api
            Verify: True

    """
    service = get_QiskitRuntimeService()
    account = service.active_account()
    if account is None:
        return "Account not configured"
    return f"""    Channel: {account["channel"]}
    Instance: {account["instance"]}:
    Token: {account["token"][:5]}*****
    URL: {account["url"]}
    Verify: {account["verify"]}"""


def delete_ibm_account() -> tuple[str, list[Any]]:
    """Delete the IBM Quantum account configuration, locally stored or in
    memory. Does nothing if no account is configured."""
    from qiskit_ibm_runtime import QiskitRuntimeService

    if get_env_variable("IBM_CONFIGURED") != "True":
        return "IBM account is not configured.", []

    keys = ("IBM_TOKEN", "IBM_CHANNEL", "IBM_INSTANCE", "IBM_CONFIGURED")
    for key in keys:
        remove_session_env_variable(key)
    Runtime_Service.clear()

    if get_env_variable("IBM_CONFIGURED") == "True":
        try:
            QiskitRuntimeService.delete_account()
        except Exception:
            pass
        save_env_variable("IBM_CONFIGURED", "False")
        for key in keys[:3]:
            save_env_variable(key, "")
    return "IBM account deleted", []


def get_backend(device: IBMDevice, instance: Optional[str] = None) -> "BackendV2":
    """Retrieve the corresponding ``qiskit`` remote device.

    Args:
        device: The device to get from the qiskit Runtime service.
        instance: IBM Quantum instance used to retrieve the backend.

    Returns:
        The requested backend.

    Raises:
        ValueError: If the required backend is a local simulator.
        IBMRemoteExecutionError: If the device was not found.

    Example:
        >>> brisbane = get_backend(IBMDevice.IBM_BRISBANE)
        >>> brisbane.properties().gates[0].parameters
        [Nduv(datetime.datetime(2024, 1, 9, 11, 3, 18, tzinfo=tzlocal()), gate_error, , 0.00045619997922344296),
         Nduv(datetime.datetime(2024, 1, 9, 15, 41, 39, tzinfo=tzlocal()), gate_length, ns, 60)]

    """
    if not device.is_remote():
        raise ValueError("Expected a remote IBM device but got a local simulator.")
    from qiskit.providers.exceptions import QiskitBackendNotFoundError

    service = get_QiskitRuntimeService(instance)

    try:
        if device == IBMDevice.IBM_LEAST_BUSY:
            return service.least_busy(operational=True, instance=instance)
        return service.backend(device.value, instance=instance)
    except QiskitBackendNotFoundError as err:
        raise IBMRemoteExecutionError(
            f"Requested device {device} not found. Verify if your instances "
            "allows to access this machine, or the device's name.\n"
            f"Trace: {err}"
        )


def get_all_job_ids() -> list[str]:
    """Retrieve all the job ids of this account.

    Returns:
        The list of job ids.

    Example:
        >>> get_all_job_ids()
        ['cm6pp7e879ps6bbo7m30', 'cm6ou0q70abqioeudkd0', 'cm6opgcpduldih1hq7j0', 'cm01vp4pduldih0uoi2g',
        'cnvw8z3b08x0008y3e4g', 'cnvw7qyb08x0008y3e0g', 'cnvw7fdvn4c0008a6ztg', 'cnvw79dvn4c0008a6zt0',
        'cnvw64rb08x0008y3dx0', 'cnvw5z7wsx00008wybcg', 'cmdj3b4nktricigarn8g', 'cmdj3a74mi97k7j7ujv0',
        'cmama29054sir2cq94og', 'cmama14pduldih1q4ktg', 'cm80qmi70abqiof0o170', 'cm80qlkpduldih1k4png',
        'cm80pb1054sir2ck9i3g', 'cm80pa6879ps6bbqg2pg', 'cm7vdugiidfp3m8rg02g', 'cm7vds4pduldih1k1mq0']

    """
    if get_env_variable("IBM_CONFIGURED") == "True":
        return [job.job_id() for job in get_QiskitRuntimeService().jobs(limit=None)]
    return []


def _ibm_session_key(backend: "BackendV2") -> _IBMSessionKey:
    # Runtime binds a session to its service and backend-specific instance.
    return (
        getattr(backend, "service", backend),
        getattr(backend, "_instance", None),
        backend.name,
    )


def get_or_create_ibm_session(
    backend: "BackendV2", max_time: Optional[int] = None
) -> "Session":
    """Reuse an accepting session for the same service, instance and backend.

    Args:
        backend: Backend identifying the execution context.
        max_time: Maximum duration in seconds when creating a new session.
            Reused sessions retain their original duration.

    Returns:
        An existing session that accepts jobs, or a newly created session.
    """
    from qiskit_ibm_runtime import Session
    from qiskit_ibm_runtime.exceptions import IBMNotAuthorizedError, IBMRuntimeError

    key = _ibm_session_key(backend)
    if key in _ibm_sessions:
        session = _ibm_sessions[key]
        try:
            status = session.status()
        except (IBMNotAuthorizedError, IBMRuntimeError):
            status = "Closed"

        if status in ("Pending", "In progress, accepting new jobs"):
            return session

    new_session = Session(backend=backend, max_time=max_time)
    _ibm_sessions[key] = new_session
    return new_session


def close_ibm_session(backend: "BackendV2") -> None:
    """Close the cached session for this service, instance and backend.

    Args:
        backend: Backend identifying the execution context to close.

    Raises:
        IBMRemoteExecutionError: If closing fails. The session is retained so
            closing can be retried.
    """

    from qiskit_ibm_runtime.exceptions import IBMNotAuthorizedError, IBMRuntimeError

    key = _ibm_session_key(backend)
    if key not in _ibm_sessions:
        return

    session = _ibm_sessions[key]
    try:
        session.close()
    except (IBMNotAuthorizedError, IBMRuntimeError) as err:
        raise IBMRemoteExecutionError(
            f"Failed to close IBM session for backend '{backend.name}'. "
            "Session was not removed; you can retry.\nTrace: " + str(err)
        )
    else:
        del _ibm_sessions[key]
