"""Live mode: each verdict has to end up on the word it was made for."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))

predict = pytest.importorskip("predict")

from stream import SAMPLE_RATE, Session  # noqa: E402


def test_the_closing_pass_puts_every_verdict_on_its_own_word(monkeypatch):
    """The index was taken from a cursor the same loop was moving, so from
    the second word on each verdict landed further along than its word."""
    words = [{"text": t, "ref": f"1:1:{i}", "phonemes": p} for i, (t, p) in
             enumerate([("qul", "q u l"), ("huwa", "h u w a"),
                        ("lam", "l a m"), ("rab", "r a b")])]
    heard = " ".join(w["phonemes"] for w in words)
    times = [0.1 * i for i in range(len(heard.split()))]
    monkeypatch.setattr(predict, "transcribe_timed",
                        lambda *a, **k: (heard, times))
    session = Session(words, None, None, None, "cpu")
    session.feed(np.zeros(2 * SAMPLE_RATE, dtype=np.float32))
    session.finish()
    assert {i: w["text"] for i, w in session.decided.items()} == {
        i: w["text"] for i, w in enumerate(words)}
    assert all(w["verdict"] == "ok" for w in session.verdicts)
