"""The phone hears what training heard, from the Zipformer too."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))

torch = pytest.importorskip("torch")

from student import FRAME, ctc  # noqa: E402
from zipformer_student import Config, ZipStudent, optimiser  # noqa: E402

SMALL = Config(layers=(1,) * 6, width=(48,) * 6, unmasked=(32,) * 6,
               feed=(64,) * 6)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return ZipStudent(SMALL).eval()


@pytest.mark.parametrize("frames", [8, 61, 80, 131])
def test_chunk_by_chunk_is_the_same_as_all_at_once(model, frames):
    wave = torch.randn(frames * FRAME) * 0.1
    with torch.no_grad():
        whole = model(wave[None])[0]
    ear = model.begin()
    heard = torch.cat([ear.hear(w) for w in wave.split(ear.needs)]
                      + [ear.end()])
    assert heard.shape == whole.shape == (frames, 73)
    assert torch.allclose(heard, whole, atol=2e-4)


def test_what_comes_later_changes_only_the_last_chunk_answered(model):
    a = torch.randn(1, 64 * FRAME) * 0.1
    b = a.clone()
    b[:, 34 * FRAME:] = 0.5                       # 80 ms past a chunk's end
    with torch.no_grad():
        x, y = model(a), model(b)
    assert torch.allclose(x[:, :32], y[:, :32], atol=1e-4)
    assert not torch.allclose(x[:, 40:], y[:, 40:], atol=1e-3)


def test_padding_a_batch_changes_nothing(model):
    wave = torch.randn(1, 40 * FRAME) * 0.1
    padded = torch.cat([wave, torch.zeros(1, 32 * FRAME)], 1)
    with torch.no_grad():
        alone = model(wave)
        among = model(padded, torch.tensor([40 * FRAME]))[:, :40]
    assert torch.allclose(alone, among, atol=2e-4)


def test_it_can_learn_a_clip():
    torch.manual_seed(0)
    m = ZipStudent(SMALL)
    wave = torch.randn(2, 24 * FRAME) * 0.1
    labels = torch.tensor([[3, 7, 3, 9], [5, 2, 8, 1]])
    n, sizes = torch.tensor([24, 24]), torch.tensor([4, 4])
    adam, eden = optimiser(m)
    for step in range(450):
        m.progress(4000 + 50 * step)
        eden.step_batch(step)
        loss = ctc(m(wave), labels, n, sizes) * int(sizes.sum())
        adam.zero_grad(); loss.backward(); adam.step()
    with torch.no_grad():
        ids = torch.unique_consecutive(m.eval()(wave)[0].argmax(-1))
    assert [int(i) for i in ids if i] == [3, 7, 3, 9]
