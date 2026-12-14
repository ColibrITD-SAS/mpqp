from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

import pytest
from numpy.random import default_rng, randint

from tests._aer_seed import configure_aer_seed
from tests._mpqp_files import STORAGE_SEED, isolated_mpqp_files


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

    if (
        not config.getoption("--long")
        or not config.getoption("--long-costly")
        or not config.getoption("--long-local")
    ):
        from tests.local_storage.test_local_storage import create_test_local_storage

        providers = config.getoption("--providers")
        if TYPE_CHECKING:
            assert isinstance(providers, list) or isinstance(providers, type(None))
        if providers is None:
            providers = ["all"]
        elif not providers:
            providers = []

        print("Creating local storage for tests")
        seed_directory = files.enter_context(
            TemporaryDirectory(prefix="mpqp-storage-seed-")
        )
        database = Path(seed_directory) / "results.db"
        create_test_local_storage(database, providers)
        config.stash[STORAGE_SEED] = database


@pytest.fixture(autouse=True)
def mock_random(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest):
    seed = request.config.getoption("--seed")
    if TYPE_CHECKING:
        assert isinstance(seed, int) or isinstance(seed, type(None))
    if seed is None:
        seed = randint(0, 1024)
    print(f"Using seed {seed}")

    def stable_random(*args: Any, **kwargs: Any):
        user_seed = args[0] if len(args) != 0 else None
        return default_rng(user_seed or seed)

    monkeypatch.setattr('numpy.random.default_rng', stable_random)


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
