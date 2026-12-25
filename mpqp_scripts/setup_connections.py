#! /usr/bin/env python3
"""The ``setup_connections`` script guides you through configuring connections
to the remote providers supported by MPQP.

Run it from a terminal and follow the prompts. Before starting, make sure you
have the account information or credentials required by the selected provider.

MPQP stores connection configuration in ``~/.mpqp/.env``. Credential storage
depends on the provider; Amazon Braket uses the standard shared AWS config and
credentials files. Consult each provider's connection documentation for details.
"""

import os

os.environ["FOR_DISABLE_CONSOLE_CTRL_HANDLER"] = "1"


def print_config_info():
    """Displays the information stored for each provider."""
    import mpqp.environment.env_manager as env_m
    import mpqp.execution.connection.aws_connection as awsc
    import mpqp.execution.connection.azure_connection as azuc
    import mpqp.execution.connection.ibm_connection as ibmqc
    import mpqp.execution.connection.ionq_connection as ionqc
    import mpqp.execution.connection.mimiq_connection as mimiqc
    import mpqp.execution.connection.quantinuum_connection as quantc
    from mpqp.tools.errors import IBMRemoteExecutionError

    """Prints the info concerning each provider's registered account."""
    print("===== IBM Quantum info : ===== ")
    try:
        print(ibmqc.get_active_account_info())
    except ModuleNotFoundError:
        print("IBM Runtime SDK unavailable")
    except IBMRemoteExecutionError as err:
        if "Unable to find account" in str(err) or "No IBM account configured" in str(
            err
        ):
            print("Account not configured")
        else:
            print(f"{err}")

    print("===== Qaptiva QLMaaS info : ===== ")
    user_name = env_m.get_env_variable("QLM_USER")
    if user_name == "":
        print("Account not configured")
    else:
        print("Current user: ", env_m.get_env_variable("QLM_USER"))
    print("===== AWS Braket info : ===== ")
    try:
        print(awsc.get_aws_braket_account_info())
    except Exception as err:
        if "No AWS Braket account configured" in str(err):
            print("Account not configured")
        else:
            print("Error occurred when getting AWS account info.")
    print("===== IonQ info : ===== ")
    try:
        print(ionqc.get_ionq_account_info())
    except Exception as err:
        print("Error occurred when getting IonQ account info.")
    print("===== Azure info : ===== ")
    try:
        print(azuc.get_azure_account_info())
    except Exception as err:
        print("Error occurred when getting Azure account info.")
    print("===== Quantinuum Nexus info : ===== ")
    try:
        print(quantc.get_quantinuum_account_info())
    except Exception as err:
        print("Error occurred when getting Quantinuum account info: " f"{err}")
    print("===== MIMIQ info : ===== ")
    print(mimiqc.get_mimiq_account_info())
    input("Press 'Enter' to continue")
    return "", []


def delete_config():
    """Delete stored credentials for a selected provider."""
    from mpqp.environment.env_manager import get_env_variable
    from mpqp.execution.connection.aws_connection import delete_aws_braket_account
    from mpqp.execution.connection.azure_connection import delete_azure_account
    from mpqp.execution.connection.ibm_connection import delete_ibm_account
    from mpqp.execution.connection.ionq_connection import delete_ionq_account
    from mpqp.execution.connection.mimiq_connection import delete_mimiq_account
    from mpqp.execution.connection.qlm_connection import delete_qlm_account
    from mpqp.execution.connection.quantinuum_connection import (
        delete_quantinuum_account,
    )
    from mpqp.tools.choice_tree import AnswerNode, QuestionNode, run_choice_tree

    def delete_all():
        if get_env_variable("IBM_CONFIGURED") == "True":
            delete_ibm_account()
        if get_env_variable("QLM_CONFIGURED") == "True":
            delete_qlm_account()
        if get_env_variable("BRAKET_CONFIGURED") == "True":
            delete_aws_braket_account()
        if get_env_variable("IONQ_CONFIGURED") == "True":
            delete_ionq_account()
        if get_env_variable("AZURE_CONFIGURED") == "True":
            delete_azure_account()
        if get_env_variable("QUANTINUUM_CONFIGURED") == "True":
            delete_quantinuum_account()

        if get_env_variable("MIMIQ_CONFIGURED") == "True":
            delete_mimiq_account()

        return "All accounts deleted", []

    delete_tree = QuestionNode(
        "Select provider configuration to delete:",
        [
            AnswerNode("IBM", delete_ibm_account),
            AnswerNode("QLM", delete_qlm_account),
            AnswerNode("Braket", delete_aws_braket_account),
            AnswerNode("IonQ", delete_ionq_account),
            AnswerNode("Azure", delete_azure_account),
            AnswerNode("Quantinuum Nexus", delete_quantinuum_account),
            AnswerNode("MIMIQ", delete_mimiq_account),
            AnswerNode("All", delete_all),
        ],
        leaf_loop_to_here=True,
    )

    run_choice_tree(delete_tree)
    return "", []


def main_setup():
    """Main function of the script, triggering the choice selection, and guiding
    you through the steps needed to configure each provider access. This
    function has to be executed from a terminal like environment, allowing you
    to type tokens and alike."""
    from mpqp.execution.connection.aws_connection import setup_aws_braket_account
    from mpqp.execution.connection.azure_connection import config_azure_account
    from mpqp.execution.connection.ibm_connection import setup_ibm_account
    from mpqp.execution.connection.ionq_connection import config_ionq_key
    from mpqp.execution.connection.mimiq_connection import config_mimiq_account
    from mpqp.execution.connection.qlm_connection import setup_qlm_account
    from mpqp.execution.connection.quantinuum_connection import (
        setup_quantinuum_account,
    )
    from mpqp.tools.choice_tree import AnswerNode, QuestionNode, run_choice_tree

    setup_tree = QuestionNode(
        "~~~~~ MPQP REMOTE CONFIGURATION ~~~~~",
        [
            AnswerNode("IBM", setup_ibm_account),
            AnswerNode("QLM", setup_qlm_account),
            AnswerNode("Amazon Braket", setup_aws_braket_account),
            AnswerNode("IonQ", config_ionq_key),
            AnswerNode("Azure", config_azure_account),
            AnswerNode("Quantinuum Nexus", setup_quantinuum_account),
            AnswerNode("MIMIQ", config_mimiq_account),
            AnswerNode("Recap", print_config_info),
            AnswerNode("Delete a configuration", delete_config),
        ],
        leaf_loop_to_here=True,
    )

    run_choice_tree(setup_tree)


if __name__ == "__main__":
    try:
        main_setup()
    except KeyboardInterrupt:
        exit()
