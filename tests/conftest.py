from collections.abc import Iterator
from pathlib import Path

import pytest

from tests._mpqp_files import isolated_mpqp_files


@pytest.fixture
def mpqp_home() -> Iterator[Path]:
    """Fresh home with an empty ``~/.mpqp/.env`` and no in-memory MPQP values."""
    with isolated_mpqp_files() as home:
        yield home


@pytest.fixture
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    import socket

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
