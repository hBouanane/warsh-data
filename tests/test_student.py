"""The phone hears what training heard."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))

torch = pytest.importorskip("torch")

from student import FRAME, Config, Student, ctc, teach  # noqa: E402

SMALL = Config(width=32, layers=3, heads=2, dropout=0.0)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = Student(SMALL).eval()
    with torch.no_grad():
        for b in m.blocks:
            b.attend.bias.normal_()
    return m


@pytest.mark.parametrize("frames", [8, 61, 80])
def test_chunk_by_chunk_is_the_same_as_all_at_once(model, frames):
    wave = torch.randn(frames * FRAME) * 0.1
    whole = model(wave[None])[0]
    ear = model.begin()
    heard = torch.cat([ear.hear(w) for w in wave.split(ear.needs)])
    assert heard.shape == whole.shape
    assert torch.allclose(heard, whole, atol=1e-4)


def test_what_comes_later_changes_nothing_already_answered(model):
    a = torch.randn(1, 64 * FRAME) * 0.1
    b = a.clone()
    b[:, 32 * FRAME:] = 0.5
    x, y = model(a), model(b)
    assert torch.allclose(x[:, :32], y[:, :32], atol=1e-5)
    assert not torch.allclose(x[:, 32:], y[:, 32:], atol=1e-3)


def test_what_was_long_ago_is_forgotten(model):
    reach = SMALL.layers * (SMALL.left + SMALL.chunk + SMALL.kernel) + 4
    a = torch.randn(1, (reach + 40) * FRAME) * 0.1
    b = a.clone()
    b[:, :8 * FRAME] = 0.5
    assert torch.allclose(model(a)[:, reach + 16:], model(b)[:, reach + 16:],
                          atol=1e-4)


def test_padding_a_batch_changes_nothing(model):
    wave = torch.randn(1, 40 * FRAME) * 0.1
    padded = torch.cat([wave, torch.zeros(1, 30 * FRAME)], 1)
    sizes = torch.tensor([40 * FRAME])
    assert int(Student.frames(sizes)) == 40
    assert torch.allclose(model(wave)[:, :40], model(padded, sizes)[:, :40],
                          atol=1e-4)


def spikes(at, t=40, v=5):
    p = torch.full((1, t, v), 1e-4)
    p[..., 0] = 1.0
    for frame, token in at:
        p[0, frame] = 1e-4
        p[0, frame, token] = 1.0
    return p / p.sum(-1, keepdim=True)


def test_answering_a_little_late_costs_nothing_and_wrongly_does():
    target = spikes([(5, 1), (12, 2), (20, 3)])
    late = spikes([(8, 1), (15, 2), (23, 3)]).log()
    wrong = spikes([(8, 1), (15, 4), (23, 3)]).log()
    n, has = torch.tensor([40]), torch.tensor([True])
    assert teach(late, target, n, has) < 0.01
    assert teach(late, target, n, has, late=0) > 0.5
    assert teach(wrong, target, n, has) > 0.5
    assert teach(late, target, n, torch.tensor([False])) == 0


def test_it_can_learn_a_clip():
    torch.manual_seed(0)
    m = Student(SMALL)
    wave = torch.randn(1, 50 * FRAME) * 0.1
    labels, n = torch.tensor([[3, 7, 3, 9]]), torch.tensor([50])
    opt = torch.optim.AdamW(m.parameters(), 3e-3)
    for _ in range(450):
        loss = ctc(m(wave), labels, n, torch.tensor([4]))
        opt.zero_grad(); loss.backward(); opt.step()
    ids = torch.unique_consecutive(m.eval()(wave)[0].argmax(-1))
    assert [int(i) for i in ids if i] == [3, 7, 3, 9]
