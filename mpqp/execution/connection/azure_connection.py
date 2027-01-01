from getpass import getpass
from typing import TYPE_CHECKING, Any

from termcolor import colored

from mpqp.environment.env_manager import (
    get_env_variable,
    remove_session_env_variable,
    save_env_variable,
    set_session_env_variable,
)
from mpqp.tools.errors import AzureRemoteExecutionError

if TYPE_CHECKING:
    from azure.quantum import Workspace
    from azure.quantum.qiskit import AzureQuantumProvider


def config_azure_account(
    resource_id: str,
    location: str,
    *,
    persist: bool = True,
    check: bool = True,
    overwrite: bool = True,
) -> None:
    """Configure the Azure account by setting the resource ID and location.

    Args:
        resource_id: The Azure resource ID.
        location: The Azure resource location.
        persist: If ``False``, nothing is written on disk and the account is
            only valid for the current Python session.
        check: If ``True``, the connection is tested before anything is
            written, and the configuration is left untouched if it fails.
        overwrite: If ``False``, an already configured account is not replaced.

    Raises:
        AzureRemoteExecutionError: If the account is already configured and
            ``overwrite`` is ``False``, or if the connection check fails.

    Example:
        >>> config_azure_account("/subscriptions/...", "East US", persist=False)
    """
    if not overwrite and get_env_variable("AZURE_CONFIGURED") == "True":
        raise AzureRemoteExecutionError(
            "An Azure account is already configured and overwrite is disabled."
        )
    if check and not test_connection(resource_id, location):
        raise AzureRemoteExecutionError(
            "Could not connect to Azure Quantum with these resource ID and location."
        )

    values = {
        "AZURE_RESOURCE_ID": resource_id,
        "AZURE_LOCATION": location,
        "AZURE_CONFIGURED": "True",
    }
    for key, value in values.items():
        if persist:
            save_env_variable(key, value)
        else:
            set_session_env_variable(key, value)


def setup_azure_account():
    """Ask for the Azure resource ID and location, and configure the account.

    If the account is already configured, the user is given the option to
    update the configuration.

    Returns:
        A tuple containing a message indicating the result of the configuration
        and an empty list. If the configuration is successful, the message
        indicates the success, otherwise, it indicates a failure or
        cancellation.

    """
    was_configured = get_env_variable(f"AZURE_CONFIGURED") == "True"

    if was_configured:
        decision = input(
            f"AZURE account is already configured. Do you want to update it? [y/N]"
        )
        if decision.lower().strip() != "y":
            return "Canceled.", []

    resource_id = getpass(f"Enter your AZURE resource_id (hidden): ")
    if resource_id == "":
        print(colored("Empty credentials", "red"))
        getpass("Press 'Enter' to continue")
        return "", []
    Location = input(f"Enter your AZURE Location: ")
    if Location == "":
        print(colored("Empty Location", "red"))
        getpass("Press 'Enter' to continue")
        return "", []
    try:
        config_azure_account(resource_id, Location)
    except AzureRemoteExecutionError as err:
        print(colored(str(err), "red"))
        getpass("Press 'Enter' to continue")
        return "", []
    return f"AZURE account correctly configured", []


def get_azure_account_info() -> str:
    """Retrieve Azure resource ID and location information from the environment
    variables and format them in a way to be displayed to the user.

    Returns:
        The resource id and location in a displayable format.

    Example:
        >>> get_azure_account_info()
        AZURE_RESOURCE_ID: /subs*****
        AZURE_LOCATION: East US

    """
    azure_resource_id = get_env_variable("AZURE_RESOURCE_ID")
    if azure_resource_id == "":
        return "Account not configured"
    else:
        display = azure_resource_id[:5] + "*****"
    azure_location = get_env_variable("AZURE_LOCATION")

    return "   AZURE_RESOURCE_ID: " + display + "\n   AZURE_LOCATION: " + azure_location


def delete_azure_account() -> tuple[str, list[Any]]:
    """Deletes the Azure Quantum account configuration, locally stored or in
    memory. Does nothing if no account is configured."""
    if get_env_variable("AZURE_CONFIGURED") != "True":
        return "Azure account is not configured.", []

    keys = ("AZURE_RESOURCE_ID", "AZURE_LOCATION", "AZURE_CONFIGURED")
    for key in keys:
        remove_session_env_variable(key)
    if get_env_variable("AZURE_CONFIGURED") == "True":
        save_env_variable("AZURE_RESOURCE_ID", "")
        save_env_variable("AZURE_LOCATION", "")
        save_env_variable("AZURE_CONFIGURED", "False")
    return "Azure account deleted.", []


def test_connection(resource_id: str, Location: str) -> bool:
    """Test the connection to Azure service.

    Args:
        resource_id: The Azure resource ID.
        location: The Azure resource location.

    Returns:
        ``True`` if the connection is successful.

    Example:
        >>> resource_id = "/subscriptions/ac1e2d6a-6adf-acad-b795-eaa8bfe45cbc/resourceGroups/MyGroup/providers/Microsoft.Quantum/Workspaces/myworkspace"
        >>> test_connection(resource_id, "East US")
        True

    """
    from azure.quantum import Workspace
    from azure.quantum.qiskit import AzureQuantumProvider

    try:
        workspace = Workspace(
            resource_id=resource_id,
            location=Location,
        )
        AzureQuantumProvider(workspace)
        return True
    except:
        print(colored("Wrong credentials", "red"))
        return False


def get_azure_workspace() -> "Workspace":
    """Retrieve the Azure Quantum Workspace instance.

    Returns:
        Workspace: An instance of the Azure Quantum Workspace configured with the
        resource ID and location from the environment variables.

    Example:
        >>> workspace = get_azure_workspace()
        <azure.quantum.workspace.Workspace object at 0x000000000000>

    """
    from azure.quantum import Workspace

    return Workspace(
        resource_id=get_env_variable(f"AZURE_RESOURCE_ID"),
        location=get_env_variable(f"AZURE_LOCATION"),
    )


def get_azure_provider() -> "AzureQuantumProvider":
    """Retrieve the Azure Quantum Provider.

    Returns:
        An instance of Azure Quantum Provider linked to the Azure Quantum
        Workspace.

    Example:
        >>> provider = get_azure_provider()
        <azure.quantum.qiskit.provider.AzureQuantumProvider object at 0x000000000000>

    """
    from azure.quantum.qiskit import AzureQuantumProvider

    return AzureQuantumProvider(get_azure_workspace())


def get_all_job_ids():
    """Retrieve the job IDs associated with the current Azure account/group.

    Returns:
        All job IDs of your tasks saved in Azure Quantum Workspace.

    Example:
        >>> get_all_jobs_ids()
        ['6a46ae9a-d02f-4a23-b46f-eae43471bc22',
         '11db7e68-2b17-4b00-a4ec-20f662fd4876',
         '292d329f-727c-4b92-83e1-7d4bedd4b243',
         '4b94c703-2ce8-480b-b3f3-ecb2580dbb82',
         'edc094aa-23e8-4a8c-87be-f2e09281d79d',
         'af9e623a-dd1c-4ecb-9db6-dbbd1af08110']

    """
    workspace = get_azure_workspace()
    return [job.id for job in workspace.list_jobs()]


def get_jobs_by_id(job_id: str):
    """Retrieve a specific Azure Quantum job by its ID.

    Args:
        job_id: The ID of the job to retrieve.

    Returns:
        The Azure Quantum job object.

    Example:
        >>> job = get_jobs_by_id('6a46ae9a-d02f-4a23-b46f-eae43471bc22')
        <azure.quantum.job.job.Job object at 0x0000000000000>

    """
    workspace = get_azure_workspace()
    return workspace.get_job(job_id)
