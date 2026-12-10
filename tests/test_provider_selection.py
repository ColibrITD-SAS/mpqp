"""Provider requirements are enforced through the public pytest selection option."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    'providers, passed, skipped',
    [(['all'], 4, 0), (['qiskit'], 1, 3), (['qiskit', 'braket'], 3, 1), ([], 0, 4)],
)
def test_provider_markers_require_every_declared_provider(
    tmp_path: Path, providers: list[str], passed: int, skipped: int
):
    root = Path(__file__).resolve().parents[1]
    shutil.copy2(root / 'conftest.py', tmp_path / 'conftest.py')
    (tmp_path / 'test_probe.py').write_text(
        """import pytest
@pytest.mark.provider('qiskit')
def test_qiskit():
    pass
@pytest.mark.provider('qiskit', 'braket')
def test_multiple_arguments():
    pass
@pytest.mark.provider('qiskit')
@pytest.mark.provider('braket')
def test_multiple_markers():
    pass
@pytest.mark.provider('cirq')
def test_cirq():
    pass
""",
        encoding='utf-8',
    )
    environment = os.environ.copy()
    environment['PYTEST_DISABLE_PLUGIN_AUTOLOAD'] = '1'
    environment['PYTHONPATH'] = os.pathsep.join(
        [str(root), environment.get('PYTHONPATH', '')]
    )
    result = subprocess.run(
        [
            sys.executable,
            '-m',
            'pytest',
            'test_probe.py',
            '-q',
            '--providers',
            *providers,
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    if passed:
        assert f'{passed} passed' in result.stdout
    if skipped:
        assert f'{skipped} skipped' in result.stdout


def test_mpqp_import_does_not_load_optional_mimiq_sdks():
    script = """
import builtins
original_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name.split('.')[0] in {'mimiqcircuits', 'exaqt'}:
        raise RuntimeError('Optional SDK imported while loading MPQP: ' + name)
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
from mpqp import H, Language, QCircuit
assert H(0) == H(0)
assert H(0).to_dict()["targets"] == [0]
assert Language.MIMIQ.name == 'MIMIQ'
"""
    subprocess.run(
        [sys.executable, '-c', script], check=True, capture_output=True, timeout=30
    )


@pytest.mark.parametrize('installed', [False, True], ids=['absent', 'no-fake-provider'])
def test_ibm_runtime_detection_defers_import(tmp_path: Path, installed: bool):
    if installed:
        package = tmp_path / 'qiskit_ibm_runtime'
        package.mkdir()
        (package / '__init__.py').touch()

    script = """
import sys

installed = sys.argv[1] == 'True'
runtime = 'qiskit_ibm_runtime'
if installed:
    sys.path.insert(0, sys.argv[2])
else:
    sys.modules[runtime] = None

from mpqp import IBMSimulatedDevice
from mpqp.environment.var_cache import InstalledProviders, installed_providers

assert (InstalledProviders.QISKIT_IBM_RUNTIME in installed_providers()) == installed
assert sys.modules.get(runtime) is None
assert list(IBMSimulatedDevice) == []
if installed:
    assert runtime in sys.modules
"""
    subprocess.run(
        [sys.executable, '-X', 'utf8', '-c', script, str(installed), str(tmp_path)],
        check=True,
        capture_output=True,
        timeout=30,
    )
