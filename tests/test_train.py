"""The parts of the trainer that are logic rather than GPU."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))

train_ctc = pytest.importorskip("train_ctc")
Vocab = train_ctc.Vocab
per = train_ctc.per


# -------------------------------------------------------------- vocabulary


def test_blank_is_reserved_and_is_not_a_phoneme():
    """CTC needs a symbol meaning "nothing here", and it cannot be one the
    model might legitimately emit."""
    v = Vocab(["a", "b"])
    assert len(v) == 3
    assert 0 not in v.ids.values()
    assert v.encode("a b") == [1, 2]


def test_unknown_symbols_are_dropped_rather_than_crashing():
    """A label holding a phoneme absent from the vocabulary means the
    vocabulary was built from a different run; losing the symbol is recoverable
    and loud in the metrics, while raising would stop a long training job."""
    assert Vocab(["a"]).encode("a zzz a") == [1, 1]


def test_decoding_collapses_repeats_before_dropping_blanks():
    """The order is the CTC rule and it is not interchangeable. A label with
    the same phoneme twice in a row is separated by a blank in the alignment,
    so dropping blanks first would merge the pair into one."""
    v = Vocab(["a", "b"])
    assert v.decode([1, 1, 1, 0, 2, 2]) == "a b"
    assert v.decode([1, 0, 1]) == "a a", "a blank keeps a real repeat apart"
    assert v.decode([0, 0, 0]) == ""


def test_round_trip_through_encode_and_decode():
    v = Vocab(["a", "a:", "ll", "rˤ"])
    assert v.decode(v.encode("a ll rˤ a:")) == "a ll rˤ a:"


def test_vocab_loads_from_the_file_the_builder_writes(tmp_path):
    path = tmp_path / "vocab.json"
    path.write_text(json.dumps(["a", "b"], ensure_ascii=False), encoding="utf-8")
    assert Vocab.load(path).tokens == ["a", "b"]


# ------------------------------------------------------------------ metric


def test_phoneme_error_rate_counts_phonemes_not_characters():
    """Character distance would score ``rˤrˤ`` as four errors where it is one
    phoneme wrong, making a geminate look worse than a plain letter for no
    reason."""
    assert per("a rˤrˤ b", "a rˤrˤ b") == 0.0
    assert per("a rˤrˤ b", "a l b") == pytest.approx(1 / 3)
    assert per("a b c", "") == 1.0
    assert per("", "") == 0.0
    assert per("", "a") == 1.0


def test_insertions_and_deletions_both_count():
    assert per("a b", "a b c") == pytest.approx(0.5)
    assert per("a b c", "a c") == pytest.approx(1 / 3)


# --------------------------------------------------------------- scrambling


def test_scrambling_permutes_audio_and_label_together():
    """A model that memorises the text predicts the next word from the
    previous one, which is exactly the behaviour that hides a memorisation
    slip. Scrambling removes the sequence prior -- but only if both sides move
    together, or the label stops describing the audio."""
    wave = np.arange(16000 * 2, dtype=np.float32)
    phonemes = " ".join(f"p{i}" for i in range(20))

    scrambled_wave, scrambled_text = train_ctc._scramble(
        wave, phonemes, random.Random(3))

    assert sorted(scrambled_text.split()) == sorted(phonemes.split()), (
        "every phoneme must survive, only the order changes")
    assert scrambled_text != phonemes, "something should have moved"
    assert abs(scrambled_wave.size - wave.size) <= 4, "audio must not be lost"


def test_scrambling_leaves_short_clips_alone():
    """Cutting a two-phoneme clip into pieces produces fragments too short to
    carry their labels."""
    wave = np.zeros(16000, dtype=np.float32)
    out_wave, out_text = train_ctc._scramble(wave, "a b", random.Random(0))
    assert out_text == "a b"
    assert out_wave is wave


def test_scrambling_is_reproducible():
    wave = np.arange(32000, dtype=np.float32)
    text = " ".join(f"p{i}" for i in range(30))
    a = train_ctc._scramble(wave, text, random.Random(11))
    b = train_ctc._scramble(wave, text, random.Random(11))
    assert a[1] == b[1]
    assert np.array_equal(a[0], b[0])


# -------------------------------------------------------------- reading data


def test_examples_without_phonemes_or_too_long_are_skipped(tmp_path):
    path = tmp_path / "train.jsonl"
    rows = [
        {"example_id": "ok", "segment_ids": ["a"], "source_id": "r/1",
         "reciter_slug": "r", "seconds": 8.0, "phonemes": "a b"},
        {"example_id": "nolabel", "segment_ids": ["b"], "source_id": "r/1",
         "reciter_slug": "r", "seconds": 8.0, "phonemes": ""},
        {"example_id": "toolong", "segment_ids": ["c"], "source_id": "r/1",
         "reciter_slug": "r", "seconds": 99.0, "phonemes": "a"},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    clips = train_ctc.read_examples(path, max_seconds=30.0)
    assert [c.example_id for c in clips] == ["ok"]


def test_a_joined_example_keeps_its_parts_in_order(tmp_path):
    """The audio is stitched from them at load time, so the order is the
    label's order and must survive the round trip."""
    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps({
        "example_id": "a+b", "segment_ids": ["a", "b"], "source_id": "r/1",
        "reciter_slug": "r", "seconds": 12.0, "phonemes": "x y"}),
        encoding="utf-8")
    assert train_ctc.read_examples(path)[0].segment_ids == ["a", "b"]


# ------------------------------------------------------- the early head's loss


def test_the_early_head_derives_its_lengths_from_the_mask():
    """Taking the padded width as every item's input length hands a short clip
    in a mixed-length batch a stretch of padding to align into -- alignment
    space the audio does not have. The main head's loss, computed inside the
    model, uses the mask; this one has to agree with it or the two heads are
    optimising different problems.
    """
    torch = pytest.importorskip("torch")

    logits = torch.randn(2, 100, 6)
    labels = torch.tensor([[1, 2, -100, -100], [1, 2, 3, 4]])
    mask = torch.ones(2, 400)
    mask[0, 200:] = 0                      # the first item is half padding

    with_mask = float(train_ctc._ctc_loss(logits, labels, mask))
    ignoring = float(train_ctc._ctc_loss(logits, labels, None))
    assert abs(with_mask - ignoring) > 1e-3, "the mask must change the answer"
    assert with_mask > 0 and ignoring > 0


def test_the_early_head_length_is_scaled_not_copied():
    """It reads an encoder layer while the main head reads the adapter's
    output, so the two run at different frame rates whenever the adapter
    downsamples. A copied length would be wrong by that factor."""
    torch = pytest.importorskip("torch")

    labels = torch.tensor([[1, 2]])
    mask = torch.ones(1, 400)
    # Same mask, two different head resolutions: both must be finite.
    for frames in (50, 100, 400):
        loss = float(train_ctc._ctc_loss(torch.randn(1, frames, 6), labels, mask))
        assert loss == loss and loss != float("inf"), frames


def test_a_label_longer_than_the_audio_does_not_explode():
    """zero_infinity, because a clip can be too short to hold its label once
    an adapter has downsampled it, and one such clip must not take the run
    down with an infinite loss."""
    torch = pytest.importorskip("torch")

    logits = torch.randn(1, 3, 6)
    labels = torch.tensor([[1, 2, 3, 4, 1, 2, 3, 4]])
    loss = float(train_ctc._ctc_loss(logits, labels, torch.ones(1, 12)))
    assert loss != float("inf")


# ------------------------------------------------------------- checkpoints


class FakeModel:
    """Enough of a model to exercise saving, without a GPU or a download."""

    def __init__(self):
        self.saved = []

    def save_pretrained(self, path, **kw):
        from pathlib import Path

        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "model.safetensors").write_bytes(b"weights")
        self.saved.append(Path(path))


def test_only_the_best_few_are_kept(tmp_path):
    """The last weights are routinely worse than something from the middle:
    validation rises again once a run starts overfitting. Keeping several
    means a rollback is possible when the best turns out to be a fluke of a
    small validation slice."""
    vocab = Vocab(["a", "b"])
    keeper = train_ctc.Checkpoints(tmp_path, keep=3)
    model = FakeModel()

    for step, score in enumerate([0.50, 0.40, 0.45, 0.30, 0.60, 0.35], 1):
        keeper.save(model, vocab, step * 100, score)

    kept = sorted(s for s, _step, _p in keeper.best)
    assert kept == [0.30, 0.35, 0.40]
    assert keeper.best_score == 0.30
    on_disk = sorted(p.name for p in tmp_path.glob("checkpoint-*"))
    assert len(on_disk) == 3, on_disk


def test_a_worse_score_is_not_written_at_all(tmp_path):
    keeper = train_ctc.Checkpoints(tmp_path, keep=2)
    model, vocab = FakeModel(), Vocab(["a"])
    keeper.save(model, vocab, 100, 0.20)
    keeper.save(model, vocab, 200, 0.25)
    assert keeper.save(model, vocab, 300, 0.90) is None
    assert len(list(tmp_path.glob("checkpoint-*"))) == 2


def test_a_resumed_run_remembers_what_it_already_beat(tmp_path):
    """Rebuilt from disk, or a resumed run starts with an empty list, treats
    a mediocre score as the best so far, and deletes good checkpoints to make
    room for it."""
    vocab = Vocab(["a"])
    first = train_ctc.Checkpoints(tmp_path, keep=3)
    model = FakeModel()
    for step, score in enumerate([0.30, 0.40, 0.50], 1):
        first.save(model, vocab, step * 100, score)

    second = train_ctc.Checkpoints(tmp_path, keep=3)
    assert second.best_score == 0.30
    assert len(second.best) == 3
    assert second.save(model, vocab, 400, 0.80) is None, "0.80 beats nothing"


def test_the_best_is_recorded_under_a_stable_name(tmp_path):
    """The directory name moves with the step, so something has to say which
    one is current without globbing and parsing."""
    keeper = train_ctc.Checkpoints(tmp_path, keep=2)
    keeper.save(FakeModel(), Vocab(["a"]), 500, 0.22)
    marker = json.loads((tmp_path / "best.json").read_text(encoding="utf-8"))
    assert marker["per"] == 0.22
    assert marker["path"] == "checkpoint-0000500"
    assert (tmp_path / marker["path"]).is_dir()


def test_resume_state_is_written_beside_the_weights_not_inside_them(tmp_path):
    """Optimiser moments are needed to resume and useless to anyone
    downloading the model, so they are a separate file the push can skip."""
    torch = pytest.importorskip("torch")

    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(2))], lr=1e-4)
    keeper = train_ctc.Checkpoints(tmp_path, keep=1)
    path = keeper.save(FakeModel(), Vocab(["a"]), 100, 0.3, optimizer=optimizer)

    assert (path / "trainer_state.pt").exists()
    assert (path / "model.safetensors").exists()
    state = torch.load(path / "trainer_state.pt", weights_only=False)
    assert state["step"] == 100 and "optimizer" in state


def test_latest_finds_the_newest_by_step_not_by_score(tmp_path):
    keeper = train_ctc.Checkpoints(tmp_path, keep=3)
    model, vocab = FakeModel(), Vocab(["a"])
    keeper.save(model, vocab, 100, 0.20)
    keeper.save(model, vocab, 900, 0.25)
    assert keeper.latest().name == "checkpoint-0000900"


def test_nothing_is_pushed_without_a_repo(tmp_path):
    keeper = train_ctc.Checkpoints(tmp_path, keep=1)
    keeper.save(FakeModel(), Vocab(["a"]), 100, 0.3)
    assert keeper.push(Vocab(["a"])) is None


def test_out_of_memory_guidance_names_the_flags_to_change(tmp_path):
    """A run that dies on one oversized batch has wasted every hour before
    it, and on a session that ends on its own schedule those hours are not
    reliably available again. The message has to say what to lower, since the
    traceback alone does not."""
    import inspect

    from ctc import trainer

    source = inspect.getsource(trainer)
    assert "OutOfMemoryError" in source, "OOM must be caught, not fatal"
    assert "--batch-size" in source and "--grad-checkpointing" in source, (
        "the error should name the flags that fix it")


def test_the_same_directory_is_never_kept_twice(tmp_path):
    """The end-of-epoch evaluation can land on the step the periodic one just
    used. Appending blindly put one checkpoint in the list twice and cost a
    slot out of three, so a genuinely good earlier checkpoint got pruned to
    make room for a duplicate."""
    keeper = train_ctc.Checkpoints(tmp_path, keep=3)
    model, vocab = FakeModel(), Vocab(["a"])
    keeper.save(model, vocab, 100, 0.50)
    keeper.save(model, vocab, 200, 0.40)
    keeper.save(model, vocab, 200, 0.35)      # same step, better score

    paths = [p.name for _s, _st, p in keeper.best]
    assert len(paths) == len(set(paths)), f"duplicate entries: {paths}"
    assert keeper.best_score == 0.35
    assert len(keeper.best) == 2


def test_bf16_is_chosen_only_where_it_is_native():
    """is_bf16_supported() answers True on pre-Ampere cards on the strength of
    emulated bf16, which runs and is slower than fp16. The segmenter in this
    repo already decides it by compute capability; the trainer must agree."""
    import inspect

    source = inspect.getsource(train_ctc._autocast_dtype)
    assert "including_emulation=False" in source
    assert "get_device_capability" in source, "needs a fallback on old torch"
    assert train_ctc._autocast_dtype("cpu") is None


def test_the_grad_scaler_follows_the_dtype():
    """A scaler exists for fp16's narrow exponent range. Under bf16 it only
    costs skipped steps."""
    import inspect

    from ctc import trainer

    source = inspect.getsource(trainer)
    assert "enabled=amp_dtype is torch.float16" in source


# ------------------------------------------------------------------ tracking


def test_tracking_is_a_no_op_without_a_project():
    from tracking import Tracker

    t = Tracker().start()
    assert not t.enabled
    t.log({"loss": 1.0}, step=1)          # must not raise
    t.summary({"best": 0.1})
    t.finish()


def test_a_missing_wandb_does_not_stop_training(monkeypatch, capsys):
    """A run that dies because its logging backend is absent has lost hours of
    GPU time to something that was never the point."""
    import builtins

    from tracking import Tracker

    real_import = builtins.__import__

    def no_wandb(name, *args, **kwargs):
        if name == "wandb":
            raise ImportError("no wandb")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_wandb)
    t = Tracker(project="warsh").start()
    assert not t.enabled
    assert "wandb not installed" in capsys.readouterr().out


def test_a_failing_log_disables_tracking_rather_than_raising(capsys):
    """One failed network call must not become an exception inside the loop,
    where it would take the run down a thousand steps later."""
    from tracking import Tracker

    class Exploding:
        def log(self, *a, **k):
            raise RuntimeError("service down")

    t = Tracker(project="x", enabled=True, _run=Exploding())
    t.log({"loss": 1.0})
    assert not t.enabled
    assert "continuing without it" in capsys.readouterr().out
    t.log({"loss": 1.0})                  # still silent afterwards


def test_eight_bit_adam_falls_back_when_unavailable(monkeypatch, capsys):
    """bitsandbytes is the difference between fitting a T4 and not, but its
    absence is a slower run, not a failed one."""
    import builtins

    torch = pytest.importorskip("torch")
    real_import = builtins.__import__

    def no_bnb(name, *args, **kwargs):
        if name == "bitsandbytes":
            raise ImportError("no bitsandbytes")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_bnb)
    model = torch.nn.Linear(4, 4)
    opt = train_ctc.build_optimizer(model, 1e-4, adam8bit=True)
    assert isinstance(opt, torch.optim.AdamW)
    assert "bitsandbytes not installed" in capsys.readouterr().out


def test_precision_can_be_forced(monkeypatch):
    """`auto` is right most of the time, but a T4 has no native bf16 and fp16
    can return a non-finite loss on a large fraction of batches. fp32 costs
    memory and speed and is the fallback that always works, so it has to be
    reachable without editing the script."""
    torch = pytest.importorskip("torch")

    assert train_ctc._autocast_dtype("cuda", "fp32") is None
    assert train_ctc._autocast_dtype("cuda", "fp16") is torch.float16
    assert train_ctc._autocast_dtype("cuda", "bf16") is torch.bfloat16
    assert train_ctc._autocast_dtype("cpu", "bf16") is None, "cpu has no autocast here"


def test_a_high_nan_rate_is_announced_not_just_counted(capsys):
    """A few non-finite losses are fp16 being fp16. A large fraction means the
    gradient is computed on whichever batches happened not to overflow -- a
    biased subset, not merely a slower run -- and the loss curve still
    descends, so nothing else will say so."""
    torch = pytest.importorskip("torch")

    warned = []
    train_ctc._warn_if_unstable(500, 250, torch.float16, warned)
    out = capsys.readouterr().out
    assert "--precision fp32" in out
    assert warned, "should latch so it is said once, not every log line"

    train_ctc._warn_if_unstable(600, 300, torch.float16, warned)
    assert capsys.readouterr().out == "", "must not repeat"


def test_no_warning_when_fp16_is_behaving_or_unused(capsys):
    torch = pytest.importorskip("torch")

    train_ctc._warn_if_unstable(500, 5, torch.float16, [])
    train_ctc._warn_if_unstable(500, 400, torch.bfloat16, [])
    train_ctc._warn_if_unstable(500, 400, None, [])
    train_ctc._warn_if_unstable(50, 40, torch.float16, [])   # too early to tell
    assert capsys.readouterr().out == ""


def test_a_resumed_epoch_skips_what_it_already_saw():
    """Resuming at the start of the epoch it died in repeats everything done
    so far. With a twelve-hour epoch and a VM stopped between runs to save
    money, that is most of a day redone per stop."""
    lengths = [float(i % 20 + 1) for i in range(400)]
    sampler = train_ctc.LengthBucketSampler(lengths, batch_size=8, seed=1)
    sampler.epoch = 3

    full = list(iter(sampler))
    sampler.epoch = 3
    sampler.skip = 10
    resumed = list(iter(sampler))

    assert len(resumed) == len(full) - 10
    assert resumed == full[10:], "the order must be the same, just shorter"


def test_the_skip_applies_to_one_epoch_only():
    """It describes where a particular epoch was interrupted. Left set, every
    later epoch would silently lose its first batches."""
    sampler = train_ctc.LengthBucketSampler([1.0] * 200, batch_size=8, seed=1)
    sampler.skip = 5
    first = list(iter(sampler))
    assert sampler.skip == 0
    second = list(iter(sampler))
    assert len(second) == len(first) + 5


def test_the_batch_index_is_written_into_the_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")

    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(2))], lr=1e-4)
    keeper = train_ctc.Checkpoints(tmp_path, keep=1)
    path = keeper.save(FakeModel(), Vocab(["a"]), 500, 0.3,
                       optimizer=optimizer, epoch=2, batch=137)
    state = torch.load(path / "trainer_state.pt", weights_only=False)
    assert state["epoch"] == 2 and state["batch"] == 137


def test_the_checkpoint_carries_its_feature_extractor(tmp_path):
    """A checkpoint without one cannot be run. The encoder was trained on
    features computed a particular way, and the checkpoint's own config
    points at the checkpoint directory rather than at the base model -- so
    after the training machine is gone there is nothing to recover it from.
    Anyone downloading the pushed model hits the same wall.
    """
    class FakeExtractor:
        def __init__(self):
            self.saved_to = None

        def save_pretrained(self, path):
            self.saved_to = path
            (Path(path) / "preprocessor_config.json").write_text("{}")

    from pathlib import Path

    extractor = FakeExtractor()
    keeper = train_ctc.Checkpoints(tmp_path, keep=1)
    path = keeper.save(FakeModel(), Vocab(["a"]), 100, 0.3,
                       extractor=extractor, base_model="facebook/w2v-bert-2.0")

    assert (path / "preprocessor_config.json").exists()
    meta = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
    assert meta["base_model"] == "facebook/w2v-bert-2.0", (
        "recorded so an older checkpoint can still be recovered")


def test_a_failing_extractor_save_does_not_lose_the_checkpoint(tmp_path, capsys):
    class Broken:
        def save_pretrained(self, path):
            raise OSError("disk full")

    keeper = train_ctc.Checkpoints(tmp_path, keep=1)
    path = keeper.save(FakeModel(), Vocab(["a"]), 100, 0.3, extractor=Broken())
    assert path is not None and (path / "model.safetensors").exists()
    assert "could not save the feature extractor" in capsys.readouterr().out


# ------------------------------------------- memory-driven batch splitting
# Duet's work on the VM arrived without its tests. The gradient arithmetic
# here is the part that fails silently: a wrong weighting still trains, just
# to a different objective than the one intended.


def test_a_split_batch_gives_the_same_gradient_as_the_whole_one():
    """Halving an out-of-memory batch is only safe if it changes the
    arithmetic not at all. Each part is weighted by its share of clips, so
    the two halves must sum to what the whole batch would have contributed."""
    torch = pytest.importorskip("torch")

    weight = torch.nn.Parameter(torch.ones(4))
    batch_size, accum = 8, 4
    clip_weight = 1.0 / (batch_size * accum)
    values = torch.arange(1.0, 9.0)

    def run(groups):
        if weight.grad is not None:
            weight.grad = None
        for group in groups:
            loss = (weight.sum() * values[group].sum()) * clip_weight * 1.0
            loss.backward()
        return weight.grad.clone()

    whole = run([list(range(8))])
    halves = run([list(range(4)), list(range(4, 8))])
    assert torch.allclose(whole, halves), (whole, halves)


def test_splitting_trims_the_padding_it_was_meant_to_free():
    """Batches are length-sorted, so the shorter half is padded out to the
    longer half's width. Not trimming gives back none of the memory that was
    the reason for splitting."""
    torch = pytest.importorskip("torch")

    mask = torch.zeros(4, 100, dtype=torch.long)
    mask[:2, :20] = 1          # two short clips
    mask[2:, :100] = 1         # two long ones
    features = {"input_features": torch.randn(4, 100, 80),
                "attention_mask": mask,
                "labels": torch.full((4, 30), -100)}
    features["labels"][:2, :5] = 1
    features["labels"][2:, :30] = 1

    short = train_ctc.split_rows(features, 0, 2)
    assert short["input_features"].shape == (2, 20, 80), (
        short["input_features"].shape)
    assert short["labels"].shape[1] == 5

    long = train_ctc.split_rows(features, 2, 4)
    assert long["input_features"].shape == (2, 100, 80), (
        "the long half keeps its width")


def test_splitting_without_a_mask_trims_nothing():
    """Without a mask there is no telling padding from silence, and trimming
    on a guess would cut audio the label still describes."""
    torch = pytest.importorskip("torch")

    features = {"input_values": torch.randn(4, 100)}
    part = train_ctc.split_rows(features, 0, 2)
    assert part["input_values"].shape == (2, 100)


def test_checkpointing_turns_itself_on_for_a_small_card():
    """A 15 GB T4 cannot hold this model's activations; an 80 GB card does not
    need to pay the recompute. The flag wins when it is given."""
    assert train_ctc.wants_checkpointing(None, "cuda", total_gb=15.0) is True
    assert train_ctc.wants_checkpointing(None, "cuda", total_gb=80.0) is False
    assert train_ctc.wants_checkpointing(False, "cuda", total_gb=15.0) is False
    assert train_ctc.wants_checkpointing(True, "cuda", total_gb=80.0) is True
    assert train_ctc.wants_checkpointing(None, "cpu") is False


def test_a_spliced_pause_leaves_no_step_to_click_on():
    """Speech concatenated to silence is a step, twice per gap, and a click at
    the one place the label says "stop" is the cheapest cue in the data."""
    import numpy as np

    tone = (np.sin(2 * np.pi * 220 * np.arange(16000) / 16000)
            * 0.5).astype(np.float32)

    class Clip:
        reciter_slug = "whoever"

    out = train_ctc._stitch([tone, tone], Clip(), np.random.default_rng(3))
    # A 220 Hz tone at 0.5 moves 0.043 a sample at its steepest, so anything
    # near that is the signal's own slope and anything far above it is an edit.
    assert float(np.abs(np.diff(out)).max()) < 0.05


def test_the_pause_length_comes_from_that_reciters_own_pauses():
    """A flat 0.35-1.60 s was longer than every pause Deban takes and shorter
    than most of Hussary's -- ninefold apart, measured."""
    import numpy as np

    tone = np.zeros(16000, dtype=np.float32)
    gaps = {"quick": [0.2, 0.22, 0.25], "slow": [1.6, 1.8, 2.0]}

    class Clip:
        reciter_slug = "quick"

    quick = [train_ctc._stitch([tone, tone], Clip(), np.random.default_rng(s), gaps).size
             for s in range(20)]
    Clip.reciter_slug = "slow"
    slow = [train_ctc._stitch([tone, tone], Clip(), np.random.default_rng(s), gaps).size
            for s in range(20)]
    assert max(quick) < min(slow)
    assert all((n - 32000) / train_ctc.SAMPLE_RATE <= 0.26 for n in quick)


def test_a_join_is_cut_from_the_recording_as_one_span(tmp_path):
    """The pause in the middle is then the one the reciter took, breath and
    all, instead of a silence invented at load time."""
    import numpy as np
    import soundfile as sf

    seconds = 12
    tone = (np.sin(2 * np.pi * 220 * np.arange(seconds * 16000) / 16000)
            * 0.4).astype(np.float32)
    (tmp_path / "someone").mkdir()
    sf.write(tmp_path / "someone" / "001.flac", tone, 16000)

    clip = train_ctc.Clip("a+b", ["a", "b"], "someone/001", "someone", 8.0, "x")
    store = train_ctc.ClipStore(
        "repo", sources=tmp_path,
        spans={"a": (1000, 4000), "b": (5000, 9000)})
    got = store.from_source(clip)
    # 1.0 s to 9.0 s of the recording: both parts and the real gap between.
    assert got is not None
    assert abs(got.size / 16000 - 8.0) < 0.01


def test_a_hole_in_the_tape_is_not_treated_as_a_pause(tmp_path):
    """Adjacent segments are 0.74 s apart in the median and 96 s apart at the
    worst -- holes in Al-Hussary's radio tapes. Cutting across one would hand
    the model a minute of audio no label accounts for."""
    import numpy as np
    import soundfile as sf

    (tmp_path / "someone").mkdir()
    sf.write(tmp_path / "someone" / "001.flac",
             np.zeros(120 * 16000, dtype=np.float32), 16000)

    clip = train_ctc.Clip("a+b", ["a", "b"], "someone/001", "someone", 8.0, "x")
    store = train_ctc.ClipStore(
        "repo", sources=tmp_path,
        spans={"a": (1000, 4000), "b": (70000, 74000)})
    assert store.from_source(clip) is None


def test_a_recording_that_is_not_there_falls_back(tmp_path):
    clip = train_ctc.Clip("a", ["a"], "someone/001", "someone", 4.0, "x")
    store = train_ctc.ClipStore("repo", sources=tmp_path,
                                spans={"a": (0, 4000)})
    assert store.from_source(clip) is None


def test_a_cut_clip_is_shortened_and_may_end_in_silence(tmp_path):
    """Two different events from the same audio: with silence after it the
    clip is a person stopping -- and stopping on a sounded ending, which is
    the learner's mistake the corpus holds no other example of. Without, it is
    a window that ran out."""
    import numpy as np
    import soundfile as sf

    tone = (np.sin(2 * np.pi * 220 * np.arange(10 * 16000) / 16000)
            * 0.4).astype(np.float32)
    (tmp_path / "someone").mkdir()
    sf.write(tmp_path / "someone" / "001.flac", tone, 16000)
    store = train_ctc.ClipStore("repo", sources=tmp_path,
                                spans={"a": (0, 10000)})

    ran_out = train_ctc.Clip("a__cut", ["a"], "someone/001", "someone", 4.0,
                             "x y", cut_seconds=4.0)
    stopped = train_ctc.Clip("a__cut", ["a"], "someone/001", "someone", 4.5,
                             "x y |", cut_seconds=4.0, tail_seconds=0.5)

    short = store.waveform(ran_out)
    assert abs(short.size / 16000 - 4.0) < 0.01
    assert float(np.abs(short[-1600:]).max()) > 0.1     # ends on speech

    long = store.waveform(stopped)
    assert abs(long.size / 16000 - 4.5) < 0.01
    assert float(np.abs(long[-1600:]).max()) < 0.01     # ends in silence


def test_a_cut_clip_stops_somewhere_different_each_epoch():
    """The alignment that finds one safe word end finds them all -- 6.2 a clip
    -- so the loader draws one per epoch instead of repeating a single cut.
    Same GPU hour, several times the variety."""
    import random

    clip = train_ctc.Clip("x__cut", ["a"], "r/1", "r", 8.0, "a b c d e f |",
                          cut_options=[(2.0, 2), (4.0, 4), (6.0, 6)])
    seen = set()
    for i in range(30):
        got = train_ctc._choose_cut(clip, random.Random(i))
        seen.add((got.cut_seconds, got.phonemes))
        # The label is the words up to the cut, and the stop token only where
        # silence follows -- with it the clip is a person stopping on a
        # sounded ending, without it a window that ran out.
        assert got.phonemes.endswith("|") == (got.tail_seconds > 0)
        assert got.cut_options == []
    assert len(seen) >= 5


def test_the_encoder_is_held_still_then_let_go():
    """A reinitialised head's first gradients are nearly random, and applied
    to a trained encoder at a rate that suits the head they warp the
    features it already has. So it is frozen until the head is worth
    fine-tuning against."""
    import torch

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = torch.nn.Linear(4, 4)
            self.lm_head = torch.nn.Linear(4, 3)
            self.early_head = torch.nn.Linear(4, 3)

    model = Tiny()
    train_ctc.freeze_encoder(model, True)
    frozen = {n: p.requires_grad for n, p in model.named_parameters()}
    assert frozen["lm_head.weight"] and frozen["early_head.weight"]
    assert not frozen["encoder.weight"] and not frozen["encoder.bias"]

    moved = train_ctc.freeze_encoder(model, False)
    assert moved == 2                       # only the two encoder tensors
    assert all(p.requires_grad for p in model.parameters())


def test_one_rate_for_everything():
    """The discriminative split is gone: linear probing then fine-tuning is
    two phases at one rate each, and the schedule is where that lives."""
    import torch

    opt = train_ctc.build_optimizer(torch.nn.Linear(4, 4), lr=5e-5,
                                    adam8bit=False)
    assert len(opt.param_groups) == 1


def _rates(schedule, opt, steps):
    out = []
    for _ in range(steps):
        out.append(opt.param_groups[0]["lr"])
        schedule.step()
    return out


def test_the_probe_runs_hot_and_the_finetune_runs_cold():
    """5e-5 on the head while the encoder is frozen, 8e-6 on everything
    afterwards -- and a short ramp at the handover, because a frozen
    parameter holds no Adam moments and its first step would otherwise land
    at nearly the full rate whatever the gradient is."""
    import torch

    opt = train_ctc.build_optimizer(torch.nn.Linear(4, 4), lr=5e-5,
                                    adam8bit=False)
    schedule = train_ctc.build_schedule(
        opt, warmup=500, steps=9000, probe_steps=1500,
        finetune_scale=8e-6 / 5e-5, release_warmup=200)
    lr = _rates(schedule, opt, 9000)

    assert lr[0] == pytest.approx(0.0)
    assert lr[500] == pytest.approx(5e-5)          # probe at full rate
    assert lr[1000] == pytest.approx(5e-5)         # and held there
    assert lr[1500] == pytest.approx(0.0, abs=1e-9)   # release, ramping
    assert lr[1700] == pytest.approx(8e-6)         # ramp done
    assert lr[2500] == pytest.approx(8e-6)         # holding
    # ...then decaying, to a floor rather than to nothing.
    assert lr[-1] < 8e-6
    assert lr[-1] == pytest.approx(8e-6 * 0.05, rel=0.2)
    assert min(lr[1700:]) > 0


def test_without_freezing_it_is_a_plain_warmup_and_decay():
    import torch

    opt = train_ctc.build_optimizer(torch.nn.Linear(4, 4), lr=1e-4,
                                    adam8bit=False)
    schedule = train_ctc.build_schedule(opt, warmup=100, steps=1000)
    lr = _rates(schedule, opt, 1000)
    assert lr[0] == pytest.approx(0.0)
    assert lr[100] == pytest.approx(1e-4)
    assert lr[-1] < 1e-4


def test_copies_of_a_cut_clip_cut_at_different_words():
    """--cut-repeats must spend different stored cut points, not re-roll the
    same one by chance."""
    import dataclasses
    import random

    clip = train_ctc.Clip(
        example_id="x", segment_ids=["x"], source_id="s", reciter_slug="r",
        seconds=4.0, phonemes="a b c d e f g h",
        cut_options=[(1.0, 2), (2.0, 4), (3.0, 6)])

    picked = set()
    for i in range(3):
        copy = dataclasses.replace(clip, cut_pick=i)
        out = train_ctc._choose_cut(copy, random.Random(0))
        picked.add(out.cut_seconds)
    assert picked == {1.0, 2.0, 3.0}

    # More copies than cut points wrap rather than crash.
    extra = dataclasses.replace(clip, cut_pick=4)
    assert train_ctc._choose_cut(extra, random.Random(0)).cut_seconds == 2.0

    # Unpinned still draws at random, as it does for a one-epoch-per-clip run.
    assert train_ctc._choose_cut(clip, random.Random(1)).cut_seconds in (
        1.0, 2.0, 3.0)


def test_a_run_whose_score_never_improves_still_keeps_its_last_weights(tmp_path):
    """The failure this guards against cost a real run.

    Validation PER drifted upward from step 1000 of 8924 -- the cut clips end
    abruptly with no stop token while every validation clip ends with one, so
    the metric moved against the model for reasons unrelated to the goal.
    Once three checkpoints sat below the current score, ``save`` returned None
    at every later evaluation and the run was on course to finish nineteen
    hours in holding hour two. ``save_last`` writes regardless of rank, so the
    weights the run actually ended on survive.
    """
    vocab = Vocab(["a", "b"])
    keeper = train_ctc.Checkpoints(tmp_path, keep=3)
    model = FakeModel()

    for step, score in enumerate([0.026, 0.025, 0.0255], 1):
        keeper.save(model, vocab, step * 500, score)
    assert keeper.best_score == 0.025

    # Every later evaluation is worse than all three, as it was on the VM.
    for step, score in enumerate([0.0275, 0.0280, 0.0290, 0.0310], 4):
        assert keeper.save(model, vocab, step * 500, score) is None
        keeper.save_last(model, vocab, step * 500, score)

    ranked = sorted(p.name for p in tmp_path.glob("checkpoint-*"))
    assert ranked == ["checkpoint-0000500", "checkpoint-0001000",
                      "checkpoint-0001500"]
    # ...and the weights from step 3500 are still on disk, unranked.
    assert (tmp_path / "last" / "model.safetensors").exists()
    assert json.loads((tmp_path / "last" / "metrics.json").read_text())["step"] == 3500


def test_resume_prefers_the_last_weights_over_the_best_ones(tmp_path):
    """Resuming from the best would silently discard every step since it,
    which is the whole point of keeping the last ones."""
    vocab = Vocab(["a"])
    keeper = train_ctc.Checkpoints(tmp_path, keep=3)
    model = FakeModel()

    keeper.save(model, vocab, 1000, 0.025)
    assert keeper.latest().name == "checkpoint-0001000"

    keeper.save_last(model, vocab, 4500, 0.031)
    assert keeper.latest().name == "last"
    assert keeper._step_of(tmp_path / "last") == 4500
    assert keeper._step_of(tmp_path / "checkpoint-0001000") == 1000


def test_last_is_overwritten_not_accumulated(tmp_path):
    """One directory, however long the run: the point is the newest weights,
    and 2.4 GB a copy would fill the disk by morning."""
    vocab = Vocab(["a"])
    keeper = train_ctc.Checkpoints(tmp_path, keep=1)
    model = FakeModel()

    for step in (500, 1000, 1500):
        keeper.save_last(model, vocab, step, 0.5)

    assert [p.name for p in tmp_path.iterdir() if p.is_dir()] == ["last"]
    assert json.loads((tmp_path / "last" / "metrics.json").read_text())["step"] == 1500


class _Lengths:
    """Stands in for the model, which is only asked how long its output is."""

    def __init__(self, divisor=1):
        self.divisor = divisor

    def _get_feat_extract_output_lengths(self, lengths):
        return lengths // self.divisor


def test_the_per_clip_losses_average_to_the_one_the_model_computes():
    """The whole masking scheme rests on this: with nothing dropped, the
    mean of the per-clip losses is exactly the reduction the model applies,
    so a batch with no suspects trains as it did before."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(0)
    logits = torch.randn(4, 30, 7)
    labels = torch.full((4, 6), -100, dtype=torch.long)
    for i, n in enumerate((6, 5, 4, 3)):
        labels[i, :n] = torch.randint(1, 7, (n,))
    mask = torch.ones(4, 30, dtype=torch.long)

    mine = train_ctc.ctc_per_clip(_Lengths(), logits, labels, mask)

    log_probs = F.log_softmax(logits, dim=-1, dtype=torch.float32).transpose(0, 1)
    keep = labels >= 0
    theirs = F.ctc_loss(log_probs, labels.masked_select(keep),
                        torch.full((4,), 30), keep.sum(-1),
                        blank=0, reduction="mean", zero_infinity=True)
    assert float(mine.mean()) == pytest.approx(float(theirs), rel=1e-5)


def test_dropping_a_clip_removes_only_its_gradient():
    """A suspect arrives in a batch with seven clips that should train."""
    import torch

    torch.manual_seed(0)
    logits = torch.randn(3, 30, 7, requires_grad=True)
    labels = torch.full((3, 4), -100, dtype=torch.long)
    labels[:, :4] = torch.randint(1, 7, (3, 4))
    mask = torch.ones(3, 30, dtype=torch.long)

    per = train_ctc.ctc_per_clip(_Lengths(), logits, labels, mask)
    keep = torch.tensor([True, False, True])
    per[keep].mean().backward()

    grad = logits.grad.abs().sum(dim=(1, 2))
    assert float(grad[1]) == 0.0           # the dropped clip contributed none
    assert float(grad[0]) > 0 and float(grad[2]) > 0


def test_heard_length_counts_a_greedy_decode():
    """Collapse the repeats, drop the blanks, count what is left -- the
    length of the transcript without building it."""
    import torch

    # blank=0. Rows: "a a blank a" -> 2,  all blank -> 0,  "b b b" -> 1
    ids = torch.tensor([[1, 1, 0, 1], [0, 0, 0, 0], [2, 2, 2, 0]])
    logits = torch.nn.functional.one_hot(ids, num_classes=4).float() * 10
    lengths = torch.tensor([4, 4, 4])
    assert train_ctc.heard_lengths(logits, lengths).tolist() == [2, 0, 1]


def test_padding_frames_do_not_count_as_things_heard():
    """They decode to something, and whatever it is was not recited."""
    import torch

    ids = torch.tensor([[1, 2, 3, 4]])
    logits = torch.nn.functional.one_hot(ids, num_classes=5).float() * 10
    assert train_ctc.heard_lengths(logits, torch.tensor([4])).tolist() == [4]
    assert train_ctc.heard_lengths(logits, torch.tensor([2])).tolist() == [2]


def test_a_settled_model_emitting_blanks_cannot_trip_the_detector():
    """Once a CTC has collapsed to blanks it hears *less* than the label,
    never more, so the check is silent rather than wrong."""
    import torch

    blanks = torch.zeros(2, 50, dtype=torch.long)
    logits = torch.nn.functional.one_hot(blanks, num_classes=6).float() * 10
    heard = train_ctc.heard_lengths(logits, torch.tensor([50, 50]))
    assert ((heard - torch.tensor([20, 30])) < 0).all()


def test_a_freshly_reinitialised_head_trips_it_on_everything():
    """Which is why --detect-from exists, and why it has to clear the
    collapse.

    Measured on the VM: with the check on from step 2, a warm start whose
    lm_head is still noise reported clips heard 119, 123, 144 and 162
    tokens beyond their label at step 10. A random head's argmax changes
    almost every frame, so the collapsed count approaches the frame count
    -- the opposite of the blank-emitting model above. Left unguarded the
    mask would have dropped most of the opening batches.
    """
    import torch

    torch.manual_seed(0)
    # A head with no structure yet: near-uniform logits over the vocabulary.
    logits = torch.randn(2, 200, 73) * 0.01
    heard = train_ctc.heard_lengths(logits, torch.tensor([200, 200]))
    label_len = torch.tensor([30, 30])
    assert (heard - label_len > 8).all(), (
        "a random head should look like it hears far more than the label; "
        "if this stops being true, --detect-from may no longer be needed")


def test_a_broken_recording_falls_back_to_the_stored_clips(tmp_path, capsys):
    """One truncated file used to end the run with a NameError, raised by the
    very line that reports it."""
    (tmp_path / "someone").mkdir()
    (tmp_path / "someone" / "001.flac").write_bytes(b"not audio")
    store = train_ctc.ClipStore("repo", sources=tmp_path,
                                spans={"a": (0, 1000)})
    clip = train_ctc.Clip("a", ["a"], "someone/001", "someone", 1.0, "x")
    assert store.from_source(clip) is None
    assert store.from_source(clip) is None
    assert capsys.readouterr().out.count("using the stored clips") == 1


def test_the_last_doubtful_clips_are_written_too(tmp_path):
    from ctc.trainer import Suspects

    suspects = Suspects(tmp_path / "out" / "suspects.jsonl")
    assert suspects.flush() == 0 and not suspects.path.exists()
    suspects.add("a", 1, 5)
    assert suspects.flush() == 1
    suspects.add("b", 2, 6)
    assert suspects.flush() == 1
    rows = [json.loads(x) for x in suspects.path.read_text().splitlines()]
    assert [r["id"] for r in rows] == ["a", "b"]
