import os
from contextlib import ExitStack, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Iterator

import pytest
from numpy.random import randint

from tests._aer_seed import AerSeedPlugin, configure_aer_seed
from tests._mpqp_files import isolated_mpqp_files
from tests._numpy_seed import rng_with_fallback

if "CODEX_SESSION_ID" in os.environ:
    _CODEX_TEST_CACHE = Path(__file__).resolve().parent / "build" / "codex-cache"
    _CODEX_NUMBA_CACHE = _CODEX_TEST_CACHE / "numba"
    _CODEX_NUMBA_CACHE.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("NUMBA_CACHE_DIR", str(_CODEX_NUMBA_CACHE))
    try:
        from numba import config as _numba_config
    except ModuleNotFoundError:
        pass
    else:
        setattr(_numba_config, "CACHE_DIR", str(_CODEX_NUMBA_CACHE))


def pytest_addoption(parser: pytest.Parser):
    parser.addoption("--long", action="store_false", help="If set, long tests will run")
    parser.addoption(
        "--long-costly",
        action="store_false",
        help="If set, long tests that cost credit will run",
    )
    parser.addoption(
        "--long-local",
        action="store_false",
        help="If set, only local long tests will run",
    )
    parser.addoption(
        "--seed",
        action="store",
        default=None,
        type=int,
        help="Seed NumPy test generators and per-test Aer runs (default: random).",
    )
    parser.addoption(
        "--providers",
        action="store",
        nargs="*",
        type=str,
        help="List of providers to enable (e.g. --providers cirq qiskit azure)",
    )


def pytest_configure(config: Any):
    """
    Allows plugins and conftest files to perform initial configuration.
    This hook is called for every plugin and initial conftest
    file after command line options have been parsed.
    """
    files = ExitStack()
    config.add_cleanup(files.close)
    if config.getoption("--long") and config.getoption("--long-costly"):
        files.enter_context(isolated_mpqp_files())

    configure_aer_seed(config)


@pytest.fixture(scope="session")
def storage_seed(pytestconfig: pytest.Config) -> Iterator[Path]:
    """Create a seed database only when a test needs one."""
    from tests.local_storage.test_local_storage import create_test_local_storage

    providers = pytestconfig.getoption("--providers")
    aer_seed = pytestconfig.pluginmanager.get_plugin("mpqp-aer-seed")
    seed_scope = (
        aer_seed.database_setup()
        if isinstance(aer_seed, AerSeedPlugin)
        else nullcontext()
    )
    with TemporaryDirectory(prefix="mpqp-storage-seed-") as seed_directory:
        database = Path(seed_directory) / "results.db"
        with seed_scope:
            create_test_local_storage(database, providers)
        yield database


@pytest.fixture(autouse=True)
def mock_random(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest):
    seed = request.config.getoption("--seed")
    if TYPE_CHECKING:
        assert isinstance(seed, int) or isinstance(seed, type(None))
    if seed is None:
        seed = randint(0, 1024)
    print(f"Using seed {seed}")

    monkeypatch.setattr('numpy.random.default_rng', rng_with_fallback(seed))


def pytest_runtest_setup(item: pytest.Function):

    providers = item.config.getoption("--providers")
    if TYPE_CHECKING:
        assert isinstance(providers, list) or isinstance(providers, type(None))
    if providers is None:
        providers = ["all"]
    elif not providers:
        providers = []

    if "all" in providers:
        return
    for marker in item.iter_markers("provider"):
        for required in marker.args:
            if required not in providers:
                pytest.skip(f"Skipping test: provider '{required}' not active")
