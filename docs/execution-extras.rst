=======================
Remote devices handling
=======================

In order to facilitate the handling of remote QPUs, helper functions were
implemented. Most of them are aimed at internal usage even though you can
absolutely use them yourself. As a user, the elements of this page of interest
for you are most likely:

- IBM's :func:`~mpqp.execution.connection.ibm_connection.get_all_job_ids`;
- Eviden's :func:`~mpqp.execution.connection.qlm_connection.get_all_job_ids`;
- AWS's :func:`~mpqp.execution.connection.aws_connection.get_all_task_ids`;
- IonQ's :func:`~mpqp.execution.connection.ionq_connection.get_ionq_job_ids`;
- Azure's :func:`~mpqp.execution.connection.azure_connection.get_all_job_ids`;
- Quantinuum's :func:`~mpqp.execution.connection.quantinuum_connection.get_all_job_ids`;
- The :ref:`con-setup` section.

To setup your access to remote QPUs, see the :ref:`Remote setup` section.

Provider specifics
------------------

Even though most of our interfaces use abstractions such that you do not need to
know on which provider's QPU your code is running, we need at some point to
tackle the specifics of each providers. Most (hopefully all soon) of it is
tackled in these modules.

To see which devices are available, see :ref:`Devices`.

IBM
^^^

Connection
__________

.. automodule:: mpqp.execution.connection.ibm_connection

Execution
__________

.. automodule:: mpqp.execution.providers.ibm

Catalog functions
_________________

IBM Catalog functions provide managed extensions to Qiskit Runtime, such as
Q-CTRL Performance Management, that can be loaded and used for remote execution.

.. autofunction:: mpqp.tools.qiskit.get_qiskit_function

Atos/Eviden
^^^^^^^^^^^

Connection
__________

.. automodule:: mpqp.execution.connection.qlm_connection

Execution
__________

.. automodule:: mpqp.execution.providers.atos

AWS
^^^

Connection
__________

.. automodule:: mpqp.execution.connection.aws_connection

Execution
__________

.. automodule:: mpqp.execution.providers.aws

Google
^^^^^^

Connection
__________

.. automodule:: mpqp.execution.connection.google_connection

.. _cirq-exec:

Execution
__________

.. automodule:: mpqp.execution.providers.google

IonQ
^^^^

Connection
__________

.. automodule:: mpqp.execution.connection.ionq_connection

Azure
^^^^^

Connection
__________

.. automodule:: mpqp.execution.connection.azure_connection

Execution
__________

IonQ's hardware is accessible through cirq, so see Circ's :ref:`cirq-exec` 
section for the functions used for IonQ's hardware.

Quantinuum
^^^^^^^^^^

Connection
__________

.. automodule:: mpqp.execution.connection.quantinuum_connection

Execution
_________

.. automodule:: mpqp.execution.providers.quantinuum

MIMIQ
^^^^^

Execution
_________

.. automodule:: mpqp.execution.providers.mimiq

.. _con-setup:

Connection setup
----------------

Connection setup script 
^^^^^^^^^^^^^^^^^^^^^^^

.. automodule:: mpqp_scripts.setup_connections

The details on how to get these information can be found in the section 
:ref:`Remote setup`.

Configure connections programmatically
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Connections can also be configured from Python, without any prompt, with
:func:`~mpqp.execution.connection.connections.config_connection`. By default the
credentials are checked against the provider, then saved in ``~/.mpqp/.env``;
with ``persist=False``, nothing is written on disk and the configuration only
lasts for the current Python session. For Amazon Braket, ``persist=False`` sets
the keys in ``os.environ``: ``AWS_*`` variables already set in your shell are
replaced, then removed by a later persisted configuration or a deletion.

.. code-block:: python

    from mpqp.execution import Provider, config_connection, get_connections_info

    config_connection("ibm", token="my-api-key", persist=False)

Each provider can also be configured with its own function, which accepts the
same keyword arguments ``persist``, ``check`` (test the credentials before
writing anything) and ``overwrite`` (``False`` refuses to replace an existing
configuration):

.. code-block:: python

    from mpqp.execution.connection.aws_connection import (
        config_aws_braket_account,
        config_aws_braket_profile,
    )
    from mpqp.execution.connection.azure_connection import config_azure_account
    from mpqp.execution.connection.ibm_connection import config_ibm_account
    from mpqp.execution.connection.ionq_connection import config_ionq_account
    from mpqp.execution.connection.qlm_connection import config_qlm_account

    config_ibm_account("my-api-key", channel="ibm_cloud", instance="crn:...")
    config_qlm_account("username", "password", global_config=False)  # persist only
    config_aws_braket_account("AKIA...", "secret", "eu-west-3", persist=False)
    config_aws_braket_profile("my-profile")
    config_ionq_account("my-api-key", check=False)
    config_azure_account("/subscriptions/...", "westeurope")

``config_connection("aws_braket", profile_name="my-profile")`` selects an
existing AWS profile, and ``config_connection("aws_braket", access_key_id=...,
secret_access_key=..., region=...)`` uses access keys. A failed check raises the
provider's remote execution error and leaves the previous configuration
untouched.

:func:`~mpqp.execution.connection.connections.delete_connection` removes a
configuration, and
:func:`~mpqp.execution.connection.connections.get_connections_info` returns what
is configured for each :class:`~mpqp.execution.connection.connections.Provider`
without contacting any provider; secrets are masked.

.. automodule:: mpqp.execution.connection.connections

Provider-specific parameters
----------------------------

Some providers accept additional runtime parameters that cannot be represented
by MPQP's provider-independent interface. These parameters can be supplied
through the ``provider_params`` argument of
:func:`~mpqp.execution.runner.run`.

.. automodule:: mpqp.execution.providers.providers_params
