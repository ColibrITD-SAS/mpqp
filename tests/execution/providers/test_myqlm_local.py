"""Exercise local simulators through normal interpreter shutdown."""

import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest


@pytest.mark.provider("myqlm")
@pytest.mark.parametrize("backend", ["pylinalg", "clinalg"])
@pytest.mark.parametrize("scipy_first", [True, False])
def test_local_myqlm_shutdown(backend: str, scipy_first: bool):
    # Native teardown failures happen after pytest assertions have finished.
    # Keep execution in a child and inspect its actual process exit status.
    script = dedent(
        """
        import ctypes
        import importlib
        import sys

        if sys.platform == "win32":
            ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)
            ctypes.windll.kernel32.WerSetFlags(0x0020)

        backend, scipy_first = sys.argv[1:]
        qpu_module = "qat.pylinalg" if backend == "pylinalg" else "qat.clinalg.qpu"
        modules = ["scipy.optimize", qpu_module]
        for module in modules if scipy_first == "True" else reversed(modules):
            importlib.import_module(module)

        import numpy as np
        from mpqp import (
            ATOSDevice, BasisMeasure, CNOT, ExpectationMeasure, H, Observable,
            QCircuit, Ry, X, run,
        )

        device = getattr(ATOSDevice, f"MYQLM_{backend.upper()}")
        bell = run(QCircuit([H(0), CNOT(0, 1)]), device)
        np.testing.assert_allclose(
            bell.amplitudes, np.array([1, 0, 0, 1]) / np.sqrt(2), atol=1e-12
        )
        observable = run(
            QCircuit([Ry(0.3, 0), ExpectationMeasure(Observable(np.diag([1, -1])))]),
            device,
        )
        np.testing.assert_allclose(observable.expectation_values, np.cos(0.3))
        samples = run(QCircuit([X(0), BasisMeasure(shots=32)]), device)
        assert samples.counts == [0, 32], samples.counts

        if backend == "pylinalg":
            assert not any(
                name.startswith(("qat.clinalg", "qat.myqlm_clinalg"))
                for name in sys.modules
            ), "PyLinalg loaded the native CLinalg backend"
        print("Simulation assertions passed", flush=True)
        """
    )
    process = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c", script, backend, str(scipy_first)],
        cwd=Path(__file__).resolve().parents[3],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    assert "Simulation assertions passed" in process.stdout
