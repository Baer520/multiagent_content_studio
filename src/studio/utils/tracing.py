from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Iterator


@contextmanager
def trace_step(name: str) -> Iterator[None]:
    _ = name
    yield

