![license badge](https://img.shields.io/github/license/ColibrITD-SAS/mpqp?logo=openaccess&logoColor=white&color=97CA00)
![test status badge](https://img.shields.io/github/actions/workflow/status/ColibrITD-SAS/mpqp/tests.yml?branch=dev&label=tests&logo=pytest&logoColor=white)
![doc status badge](https://img.shields.io/github/actions/workflow/status/ColibrITD-SAS/mpqp/doc.yml?label=doc&logo=read-the-docs&logoColor=white)
![PyPI deployment status badge](https://img.shields.io/github/actions/workflow/status/ColibrITD-SAS/mpqp/pipy.yml?label=pypi&logo=pypi&logoColor=white)
![release badge](https://img.shields.io/github/release/ColibrITD-SAS/mpqp?logo=github&color=blue)
![GitHub stars badge](https://img.shields.io/github/stars/ColibrITD-SAS/mpqp?logo=github)
![Python versions badge](https://img.shields.io/pypi/pyversions/mpqp?label=python&color=blue)

![MPQP logo](resources/dark-logo.svg)

# The MPQP library

MPQP, Multi-Platform Quantum Programming, is a Python library for building
quantum circuits and running them on simulators and quantum hardware from
multiple providers through one consistent API.

![MPQP quick-start demo](resources/mpqp-usage.gif)

On this page, you will find:

1. how to [install](#installation) the library;
2. how to [start using](#usage) it;
3. and the current active [contributors](#contributors).

## Installation

MPQP supports Python 3.11 through 3.13 on Windows, Linux, and macOS. Additional
platform requirements depend on the optional provider SDKs installed.

The preferred installation method is with the `pipy` repo. Install MPQP with
its built-in Qiskit Aer simulation support:

```console
pip install mpqp
```

Provider integrations are available as optional extras:

| Provider integration | Install command                  |
| -------------------- | -------------------------------- |
| IBM Quantum and IonQ | `pip install "mpqp[qiskit]"`     |
| Amazon Braket        | `pip install "mpqp[braket]"`     |
| Google Cirq          | `pip install "mpqp[cirq]"`       |
| Azure Quantum        | `pip install "mpqp[azure]"`      |
| Eviden myQLM/Qaptiva | `pip install "mpqp[myqlm]"`      |
| Quantinuum Nexus     | `pip install "mpqp[quantinuum]"` |
| MIMIQ                | `pip install "mpqp[mimiq]"`      |
| All providers        | `pip install "mpqp[all]"`        |

The `mimiq` extra includes Exaqt for offline sampling and
statevectors on Windows x86-64, Linux x86-64, and macOS Apple Silicon. It is
included in `all`. Use `MIMIQDevice.LOCAL_STATEVECTOR` for local execution
without an account.

Extras can be combined, for example:

```console
pip install "mpqp[braket,cirq]"
```

<details>
<summary><strong>Provider SDK versions</strong></summary>

MPQP currently targets the following primary SDK versions. The linked
requirement files are the source of truth for all transitive dependencies and
Python-version-specific constraints.

| Provider integration | Primary SDK versions                                            | Requirements                                                            |
| -------------------- | --------------------------------------------------------------- | ----------------------------------------------------------------------- |
| Qiskit               | Qiskit 2.3.1, Qiskit Aer 0.17.2, IBM Runtime 0.51.0, IonQ 1.0.2 | [core](requirements.txt), [provider](requirements_providers/qiskit.txt) |
| Amazon Braket        | SDK 1.128.1, local simulator 1.32.0                             | [provider](requirements_providers/braket.txt)                           |
| Cirq                 | 1.7.0                                                           | [provider](requirements_providers/cirq.txt)                             |
| Azure Quantum        | 3.6.1                                                           | [provider](requirements_providers/azure.txt)                            |
| myQLM/Qaptiva        | 1.12.4                                                          | [provider](requirements_providers/myqlm.txt)                            |
| Quantinuum Nexus     | QNexus 0.49.0, pytket-qiskit 0.77.0                             | [provider](requirements_providers/quantinuum.txt)                       |
| MIMIQ                | MimiqCircuits 0.32.0, Exaqt 0.6.0                               | [provider](requirements_providers/mimiq.txt)                            |

</details>

You can also clone this repo and install from source, for instance if you need
to modify something. In that case, we advise you to have a look at our
[contribution guide](CONTRIBUTING.md).

## Usage

To get started with MPQP, you can create a quantum circuit with a few gates, and
run it against the backend of your choice:

```python
from mpqp import CNOT, H, IBMDevice, QCircuit, Rx, Y, run

circuit = QCircuit([H(0), H(1), Rx(0, 0), CNOT(1, 2), Y(2)])
print(circuit)
#      ┌───┐┌───────┐
# q_0: ┤ H ├┤ Rx(0) ├─────
#      ├───┤└───────┘
# q_1: ┤ H ├────■─────────
#      └───┘  ┌─┴─┐  ┌───┐
# q_2: ───────┤ X ├──┤ Y ├
#             └───┘  └───┘
print(run(circuit, IBMDevice.AER_SIMULATOR_STATEVECTOR))
# Result: IBMDevice, AER_SIMULATOR_STATEVECTOR
#   State vector: [0, 0.5j, -0.5j, 0, 0, 0.5j, -0.5j, 0]
#   Probabilities: [0, 0.25, 0.25, 0, 0, 0.25, 0.25, 0]
#   Number of qubits: 3
```

The same circuit can be sent to several installed providers in one call:

```python
from mpqp import AWSDevice, GOOGLEDevice

results = run(
    circuit,
    [
        IBMDevice.AER_SIMULATOR,
        AWSDevice.BRAKET_LOCAL_SIMULATOR,
        GOOGLEDevice.CIRQ_LOCAL_SIMULATOR,
    ],
)
print(results)
```

The second example requires the Braket and Cirq extras. Remote devices use the
same execution interface after their credentials have been configured with
`setup_connections`.

Explore the [documentation](https://mpqpdoc.colibri-quantum.com/) and the
[example notebooks](examples/notebooks) for circuits, observables, noise
models, variational algorithms, and multi-provider execution.

## Contributors

Thanks to everyone who has helped build MPQP ! You can also view the complete
[contribution history](https://github.com/ColibrITD-SAS/mpqp/graphs/contributors).

<table>
<tr>
<td align="center"><a href="https://github.com/Henri-ColibrITD"><img src="https://github.com/Henri-ColibrITD.png" width="60px" alt="Henri de Boutray"/><br/><sub>Henri de Boutray</sub></a></td>
<td align="center"><a href="https://github.com/hJaffaliColibritd"><img src="https://github.com/hJaffaliColibritd.png" width="60px" alt="Hamza Jaffali"/><br/><sub>Hamza Jaffali</sub></a></td>
<td align="center"><a href="https://github.com/MoHermes"><img src="https://github.com/MoHermes.png" width="60px" alt="Muhammad Attallah"/><br/><sub>Muhammad Attallah</sub></a></td>
<td align="center"><a href="https://github.com/JulienCalistoTD"><img src="https://github.com/JulienCalistoTD.png" width="60px" alt="Julien Calisto"/><br/><sub>Julien Calisto</sub></a></td>
<td align="center"><a href="https://github.com/MathieuG-Colibri"><img src="https://github.com/MathieuG-Colibri.png" width="60px" alt="Mathieu Gras"/><br/><sub>Mathieu Gras</sub></a></td>
</tr>
<tr>
<td align="center"><a href="https://github.com/ThomasB-Colibri"><img src="https://github.com/ThomasB-Colibri.png" width="60px" alt="Thomas Benzino"/><br/><sub>Thomas Benzino</sub></a></td>
<td align="center"><a href="https://github.com/ah4dev"><img src="https://github.com/ah4dev.png" width="60px" alt="Ahmed Bejaoui"/><br/><sub>Ahmed Bejaoui</sub></a></td>
<td align="center"><a href="https://github.com/aoife-boyle"><img src="https://github.com/aoife-boyle.png" width="60px" alt="Aoife Boyle"/><br/><sub>Aoife Boyle</sub></a></td>
<td align="center"><a href="https://github.com/nm727"><img src="https://github.com/nm727.png" width="60px" alt="Nour Mustapha"/><br/><sub>Nour Mustapha</sub></a></td>
</tr>
</table>
