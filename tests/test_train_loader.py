"""Loader safety: the first-batch timeout must fire instead of hanging forever."""

from __future__ import annotations

import time

from ednupscale.train.run import first_batch


class SlowIterator:
    def __init__(self, delay: float, value: object = "batch") -> None:
        self.delay = delay
        self.value = value

    def __iter__(self) -> "SlowIterator":
        return self

    def __next__(self) -> object:
        time.sleep(self.delay)
        return self.value


def test_first_batch_returns_the_batch_when_fast() -> None:
    assert first_batch(SlowIterator(0.0), timeout=2.0) == "batch"


def test_first_batch_times_out_instead_of_hanging() -> None:
    started = time.time()
    assert first_batch(SlowIterator(5.0), timeout=0.2) is None
    assert time.time() - started < 2.0
