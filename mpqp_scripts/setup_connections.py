#! /usr/bin/env python3
"""The ``setup_connections`` script guides you through configuring connections
to the remote providers supported by MPQP.

Run it from a terminal and follow the prompts. Before starting, make sure you
have the account information or credentials required by the selected provider.

MPQP stores provider connection information in ``~/.mpqp/.env``. Amazon Braket
profiles and credentials are stored separately in the standard shared AWS config
and credentials files.
"""

import os

os.environ["FOR_DISABLE_CONSOLE_CTRL_HANDLER"] = "1"


def print_config_info():
    """Prints the stored information of each provider's registered account
    (secrets are masked)."""
    import mpqp.execution.connection.quantinuum_connection as quantc
    from mpqp.execution.connection.connections import Provider, get_connections_info

    titles = {
        Provider.IBM: "IBM Quantum",
        Provider.QLM: "Qaptiva QLMaaS",
        Provider.AWS_BRAKET: "AWS Braket",
        Provider.IONQ: "IonQ",
        Provider.AZURE: "Azure",
    }
    for provider, info in get_connections_info().items():
        print(f"===== {titles[provider]} info : ===== ")
        if not info["configured"]:
            print("Account not configured")
            continue
        for key, value in info.items():
            if key != "configured":
                print(f"   {key}: {value}")
    print("===== Quantinuum Nexus info : ===== ")
    try:
        print(quantc.get_quantinuum_account_info())
    except Exception as err:
        print("Error occurred when getting Quantinuum account info: " f"{err}")
    input("Press 'Enter' to continue")
    return "", []


def delete_config():
    """Delete stored credentials for a selected provider."""
    from mpqp.environment.env_manager import get_env_variable
    from mpqp.execution.connection.aws_connection import delete_aws_braket_account
    from mpqp.execution.connection.azure_connection import delete_azure_account
    from mpqp.execution.connection.ibm_connection import delete_ibm_account
    from mpqp.execution.connection.ionq_connection import delete_ionq_account
    from mpqp.execution.connection.qlm_connection import delete_qlm_account
    from mpqp.execution.connection.quantinuum_connection import (
        delete_quantinuum_account,
    )
    from mpqp.tools.choice_tree import AnswerNode, QuestionNode, run_choice_tree

    def confirmed(description: str) -> bool:
        decision = input(f"This will delete {description}. Continue? [y/N] ")
        return decision.lower().strip() == "y"

    def delete_ibm():
        if not confirmed("the local IBM Quantum configuration"):
            return "Canceled.", []
        return delete_ibm_account()

    def delete_qlm():
        if not confirmed("the local QLM account configuration"):
            return "Canceled.", []
        remove_netrc = False
        if os.path.exists(os.path.expanduser("~") + "/.netrc"):
            remove_netrc = input("'~/.netrc' exists. Do you want to remove it? [y/N] ")
            remove_netrc = remove_netrc.lower().strip() == "y"
        return delete_qlm_account(remove_netrc=remove_netrc)

    def delete_braket():
        if not confirmed("the Amazon Braket configuration saved in MPQP"):
            return "Canceled.", []
        return delete_aws_braket_account()

    def delete_ionq():
        if not confirmed("the local IonQ API key configuration"):
            return "Canceled.", []
        return delete_ionq_account()

    def delete_azure():
        if not confirmed("the local Azure Quantum configuration"):
            return "Canceled.", []
        return delete_azure_account()

    def delete_all():
        if get_env_variable("IBM_CONFIGURED") == "True":
            delete_ibm()
        if get_env_variable("QLM_CONFIGURED") == "True":
            delete_qlm()
        if get_env_variable("BRAKET_CONFIGURED") == "True":
            delete_braket()
        if get_env_variable("IONQ_CONFIGURED") == "True":
            delete_ionq()
        if get_env_variable("AZURE_CONFIGURED") == "True":
            delete_azure()
        if get_env_variable("QUANTINUUM_CONFIGURED") == "True":
            delete_quantinuum_account()

        return "All accounts deleted", []

    delete_tree = QuestionNode(
        "Select provider configuration to delete:",
        [
            AnswerNode("IBM", delete_ibm),
            AnswerNode("QLM", delete_qlm),
            AnswerNode("Braket", delete_braket),
            AnswerNode("IonQ", delete_ionq),
            AnswerNode("Azure", delete_azure),
            AnswerNode("Quantinuum Nexus", delete_quantinuum_account),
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
    from mpqp.execution.connection.azure_connection import setup_azure_account
    from mpqp.execution.connection.ibm_connection import setup_ibm_account
    from mpqp.execution.connection.ionq_connection import setup_ionq_account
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
            AnswerNode("IonQ", setup_ionq_account),
            AnswerNode("Azure", setup_azure_account),
            AnswerNode("Quantinuum Nexus", setup_quantinuum_account),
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
