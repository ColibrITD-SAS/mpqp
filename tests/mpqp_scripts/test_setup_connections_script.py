from pathlib import Path
from unittest.mock import Mock, patch

import pytest

import mpqp.execution.connection.azure_connection as azure_connection
import mpqp.execution.connection.ibm_connection as ibm_connection
import mpqp.execution.connection.ionq_connection as ionq_connection
from mpqp.environment import env_manager
from mpqp_scripts.setup_connections import main_setup, print_config_info

_IBM_TOKEN = "ibmSecretPrefix-tail"
_IONQ_TOKEN = "ionqSecretPrefix-9999"
_QLM_PASSWORD = "qlmSecretPassword"
_AWS_KEY = "AKIAPRIVATEKEY0001"
_AWS_SECRET = "awsSecretAccessKey"


@pytest.mark.provider("qiskit")
def test_print_config_info_hides_secrets(
    mpqp_home: Path,
    no_network: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    import qiskit_ibm_runtime

    for key, value in {
        "IBM_CONFIGURED": "True",
        "IBM_TOKEN": _IBM_TOKEN,
        "IBM_CHANNEL": "ibm_cloud",
        "QLM_CONFIGURED": "True",
        "QLM_USER": "alice",
        "QLM_PASSWD": _QLM_PASSWORD,
        "BRAKET_CONFIGURED": "True",
        "BRAKET_AUTH_METHOD": "ENVIRONMENT",
        "IONQ_CONFIGURED": "True",
        "IONQ_TOKEN": _IONQ_TOKEN,
    }.items():
        env_manager.save_env_variable(key, value)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", _AWS_KEY)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", _AWS_SECRET)
    monkeypatch.setattr(ibm_connection, "Runtime_Service", {})
    service = Mock()
    service.return_value.active_account.return_value = {
        "channel": "ibm_cloud",
        "instance": "",
        "token": _IBM_TOKEN,
        "url": "",
        "verify": True,
    }

    with (
        patch.object(qiskit_ibm_runtime, "QiskitRuntimeService", service),
        patch("builtins.input", return_value=""),
    ):
        print_config_info()

    output = capsys.readouterr().out
    assert "alice" in output
    for secret in (_IBM_TOKEN, _IONQ_TOKEN, _QLM_PASSWORD, _AWS_KEY, _AWS_SECRET):
        assert secret[:5] not in output


def test_main_setup_menu_uses_setup_functions():
    with patch("mpqp.tools.choice_tree.run_choice_tree") as run_choice_tree:
        main_setup()

    tree = run_choice_tree.call_args.args[0]
    assert [answer.label for answer in tree.answers] == [
        "IBM",
        "QLM",
        "Amazon Braket",
        "IonQ",
        "Azure",
        "Quantinuum Nexus",
        "Recap",
        "Delete a configuration",
    ]
    actions = {answer.label: answer.action for answer in tree.answers}
    assert actions["IonQ"] is ionq_connection.setup_ionq_account
    assert actions["Azure"] is azure_connection.setup_azure_account


def test_delete_all_asks_before_deleting(monkeypatch: pytest.MonkeyPatch):
    import mpqp.execution.connection.aws_connection as aws_connection
    import mpqp.execution.connection.qlm_connection as qlm_connection
    import mpqp.execution.connection.quantinuum_connection as quantinuum_connection
    from mpqp_scripts.setup_connections import delete_config

    deleted: list[str] = []
    for module, name in (
        (ibm_connection, "delete_ibm_account"),
        (qlm_connection, "delete_qlm_account"),
        (aws_connection, "delete_aws_braket_account"),
        (ionq_connection, "delete_ionq_account"),
        (azure_connection, "delete_azure_account"),
        (quantinuum_connection, "delete_quantinuum_account"),
    ):
        monkeypatch.setattr(
            module, name, lambda *_, _n=name, **__: deleted.append(_n) or ("", [])
        )
    for flag in ("IBM", "QLM", "BRAKET", "IONQ", "AZURE"):
        env_manager.set_session_env_variable(f"{flag}_CONFIGURED", "True")

    with patch("mpqp.tools.choice_tree.run_choice_tree") as run_choice_tree:
        delete_config()
    tree = run_choice_tree.call_args.args[0]
    delete_all = {answer.label: answer.action for answer in tree.answers}["All"]

    with patch("builtins.input", return_value="n"):
        delete_all()

    assert deleted == []


def test_print_config_info_uses_readable_titles(
    mpqp_home: Path, no_network: None, capsys: pytest.CaptureFixture[str]
):
    env_manager.save_env_variable("BRAKET_CONFIGURED", "True")
    env_manager.save_env_variable("BRAKET_AUTH_METHOD", "PROFILE")

    with (
        patch(
            "mpqp.execution.connection.quantinuum_connection"
            ".get_quantinuum_account_info",
            return_value="",
        ),
        patch("builtins.input", return_value=""),
    ):
        print_config_info()

    output = capsys.readouterr().out
    for title in ("IBM Quantum", "Qaptiva QLMaaS", "AWS Braket", "IonQ", "Azure"):
        assert f"===== {title} info : =====" in output
    assert "PROFILE" in output
