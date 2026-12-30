"""The phone hears what training heard, from the Zipformer too."""

import dataclasses
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))

torch = pytest.importorskip("torch")

from student import FRAME, ctc  # noqa: E402
from zipformer_student import (Config, ZipStudent, begin_from,  # noqa: E402
                               optimiser)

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


def test_a_model_that_hears_as_icefall_does_also_streams():
    import dataclasses

    torch.manual_seed(1)
    m = ZipStudent(dataclasses.replace(SMALL, sound="kaldi")).eval()
    wave = torch.randn(61 * FRAME) * 0.1
    with torch.no_grad():
        whole = m(wave[None])[0]
    ear = m.begin()
    heard = torch.cat([ear.hear(w) for w in wave.split(ear.needs)]
                      + [ear.end()])
    assert torch.allclose(heard, whole, atol=2e-4)


def test_its_mels_are_kaldis():
    kaldi = pytest.importorskip("torchaudio.compliance.kaldi")
    from student import KaldiFeatures

    torch.manual_seed(0)
    wave = torch.randn(1, 16000) * 0.1
    theirs = kaldi.fbank(wave, num_mel_bins=80, high_freq=-400.0, dither=0.0)
    ours = KaldiFeatures()(wave, first=False)[0]
    assert ours.shape == theirs.shape
    assert torch.allclose(ours, theirs, atol=2e-3)


def test_it_begins_with_anothers_ears_and_its_own_last_layer(tmp_path):
    torch.manual_seed(2)
    other = ZipStudent(SMALL)
    state = {k.replace("embed.", "encoder_embed.", 1)
             if k.startswith("embed.") else k: v
             for k, v in other.state_dict().items()
             if not k.startswith("head.")}
    state["ctc_output.1.weight"] = torch.zeros(500, 48)
    torch.save({"model": state}, tmp_path / "a.pt")
    mine = ZipStudent(SMALL)
    head = mine.head[1].weight.clone()
    begin_from(mine, tmp_path / "a.pt")
    for k, v in mine.state_dict().items():
        if not k.startswith("head."):
            assert torch.equal(v, other.state_dict()[k]), k
    assert torch.equal(mine.head[1].weight, head)
    adam, _ = optimiser(mine, 0.004, head=0.045)
    assert sorted(g["lr"] for g in adam.param_groups) == [0.004, 0.045]
    assert (sum(len(g["params"]) for g in adam.param_groups)
            == len(list(mine.parameters())))

    state.pop("encoder_embed.out.weight")
    torch.save({"model": state}, tmp_path / "b.pt")
    with pytest.raises(ValueError):
        begin_from(ZipStudent(SMALL), tmp_path / "b.pt")


def test_both_last_layers_stream_and_an_old_model_has_one():
    torch.manual_seed(0)
    two = ZipStudent(dataclasses.replace(SMALL, simple=9)).eval()
    wave = torch.randn(1, 40 * FRAME) * 0.1
    with torch.no_grad():
        rules, letters = two(wave, both=True)
        assert torch.equal(rules, two(wave))
    for simple, whole in ((False, rules), (True, letters)):
        ear = two.begin(simple)
        got = torch.cat([*(ear.hear(p) for p in wave[0].split(ear.needs)),
                         ear.end()])
        assert torch.allclose(got, whole[0], atol=1e-3)
    assert not any(k.startswith("letters.")
                   for k in ZipStudent(SMALL).state_dict())
