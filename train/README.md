# Training the large model

> Written for the first model, v1, on a Colab T4. What v2 and the phone model
> were really trained with is in [docs/MODELS.md](../docs/MODELS.md).

A CTC phoneme recogniser for Warsh recitation, as the first half of an
error detector: the model writes down what was *said*, the reference says what
*should* have been said, and the difference is the mistake.

The large model starts from `train_ctc.py`; its code is in `ctc/`, a file to each
part, listed in `ctc/__init__.py`. The phone model starts from `train_student.py`.

## Why CTC

A transducer or an encoder-decoder has a decoder, and a decoder is a language
model. Trained on hundreds of hours of correct Qur'an it memorises the text —
so when a reciter says the wrong word it emits the right one and the error
disappears before anything can detect it.

CTC classifies each frame independently. It stays faithful to the acoustics,
which is the whole basis for catching an error the model was never trained on.

The same reasoning applies *inside* the encoder, which is why there is a second
CTC head partway up (`--early-head-layer`). Deep layers learn the text well
enough to start repairing what they hear; an early layer has not. Where the two
heads disagree is where a checker should look.

## Memory: fitting a Colab T4

A T4 gives about **15 GB**. `facebook/w2v-bert-2.0` is 580M parameters, and
plain fp32 AdamW wants roughly:

| | |
|---|---|
| weights | 2.3 GB |
| gradients | 2.3 GB |
| AdamW moments | 4.6 GB |
| **before any activations** | **9.2 GB** |

That leaves under 6 GB for activations, which 30-second clips will exceed. Two
flags fix it:

```bash
--adam8bit              # moments 4.6 GB -> ~1.2 GB
--grad-checkpointing    # recompute activations instead of storing them
```

`--adam8bit` needs `pip install bitsandbytes`; without it the script says so
and carries on in fp32.

A T4 is also **pre-Ampere (sm_75), so it has no native bfloat16** and will
autocast in fp16. That is not a detail. Measured here on `wav2vec2-base`,
96 clips:

| precision | adapter | non-finite batches |
|---|---|---|
| fp16 | `--add-adapter` | 61 of 96 (64%) |
| fp16 | none | 42 of 96 (44%) |
| **fp32** | none | **0** |

Those batches are skipped by the grad scaler, so the run finishes and the loss
curve still descends — it has simply done far less work than it looks like.
Worse, if the batches that overflow are systematically the longer or louder
ones, the gradient is computed on a filtered subset of your data.

The script prints the count, and says so loudly if the share passes 20%.
If it does:

```bash
--precision fp32 --adam8bit --grad-checkpointing --resume
```

fp32 costs memory and speed, but 44% of batches discarded costs about as much
and biases what remains.

**Do not pass `--add-adapter` on a T4.** Neither checkpoint ships one, so the
flag bolts randomly initialised convolutions onto a trained encoder — a third
of the instability above. Its only benefit is halving the frame rate, and at
50 Hz against roughly five phonemes a second CTC already has ten frames per
phoneme.

Caveat: those numbers are `wav2vec2-base`. `w2v-bert-2.0` was trained in
bfloat16 and may behave differently — watch your own NaN count on the first
real run rather than assuming either way.

To check the pipeline on a smaller card, run any smaller CTC checkpoint — the
script takes `--model`, not a fixed architecture:

```bash
python train/train_ctc.py --data out/dataset --model facebook/wav2vec2-base \
    --limit 64 --epochs 1 --batch-size 2 --max-seconds 12 --out out/smoke
```

## Tracking

```bash
--wandb warsh-ctc --run-name w2v-bert-baseline
```

Logs loss, learning rate, validation PER, best PER, peak GPU memory, and the
NaN and OOM counts. Optional in every sense: a missing `wandb`, no API key or
a service outage each cost a warning rather than the run.

## In Colab

```bash
!git clone -q https://github.com/hBouanane/warsh-data.git
```

```bash
!cd warsh-data && pip install -q -e ".[hub]" pyarrow quranic-phonemizer transformers
```

```bash
!huggingface-cli login --token YOUR_HF_TOKEN
```

Build the manifest and the training set (about 25 minutes in total, most of it
the manifest):

```bash
!cd warsh-data && warsh-data manifest Haitam03/warsh-v3 -o full.jsonl
```

```bash
!cd warsh-data && warsh-data phoneme-index -o out/phoneme_index.json
```

```bash
!cd warsh-data && warsh-data build-dataset --min-match 0.90 --workers 8 -o out/dataset
```

Then train:

```bash
!cd warsh-data && python train/train_ctc.py --data out/dataset --repo Haitam03/warsh-v3 \
    --batch-size 4 --accum 8 --epochs 5 \
    --adam8bit --grad-checkpointing \
    --wandb warsh-ctc --push Haitam03/warsh-ctc-v1 --resume
```

### Pull the audio first if you can

Training streams each clip's shard from the Hub on first use and caches a
handful. On a fast Colab connection that is tolerable; on anything else, pull
the reciters you are training on and point at them:

```bash
!cd warsh-data && warsh-data pull Haitam03/warsh-v3 -o corpus
```

```bash
!cd warsh-data && python train/train_ctc.py --data out/dataset --local corpus
```

The whole corpus is ~21 GB. One reciter is ~1.4 GB.

## Checkpoints, resume and publishing

A Colab session ends on its own schedule. Three things follow from that, and
all of them are on by default or one flag away.

**Keep the best few, not the last.** Validation PER rises again once a run
starts overfitting, so the final weights are routinely worse than something
from the middle. `--keep 3` (the default) holds the three best by validation
PER and prunes the rest. `best.json` always names the current best, since the
directory name moves with the step.

**Resume properly.** `--resume` picks up the latest checkpoint in `--out` and
restores:

| | |
|---|---|
| model weights | and the early head's |
| AdamW moments | the per-parameter momentum and variance |
| scheduler position | **which is the learning rate** |
| AMP grad scaler | its loss scale |
| epoch **and batch** | so a long epoch is not repeated |

Dropping the moments and the schedule restarts the learning rate and the
momentum from nothing, which makes a resumed run quietly worse than an
uninterrupted one — the loss recovers after a while, and nothing says why it
dipped.

The batch index matters once an epoch takes hours: resuming at the start of
the epoch it died in repeats everything done so far. The sampler is seeded by
`(seed, epoch)`, so an epoch's batch order is reproducible and the prefix is
dropped at the sampler rather than skipped inside the loop — a batch skipped
in the loop still fetches its audio, which on a streamed corpus is most of
the cost of running it for real.

```bash
!cd warsh-data && python train/train_ctc.py --data out/dataset --out out/model --resume
```

**Push as you go.** `--push` publishes the best checkpoint to a model repo
with a card carrying the metric and the step, so the result outlives the
machine. The optimiser state is deliberately excluded — it is for resuming
here, not for anyone downloading the model.

```bash
!cd warsh-data && python train/train_ctc.py --data out/dataset \
    --out out/model --push Haitam03/warsh-ctc-v1 --resume
```

## Never rebuild the dataset twice

The splits take about 30 minutes to produce and are pure text — 103 MB. Push
them and a restart costs a download instead:

```bash
!cd warsh-data && warsh-data build-dataset -o out/dataset --push Haitam03/warsh-phonemes
```

```bash
!cd warsh-data && warsh-data pull-dataset Haitam03/warsh-phonemes -o out/dataset
```

`--push` on the build itself, rather than a separate step, because the step
you have to remember after a long job is the step that gets skipped.

## What the flags are for

| flag | why it exists |
|---|---|
| `--scramble 0.20` | Reorders words in a fifth of clips, audio and label together. Without it the model predicts the next word from the previous one — exactly the behaviour that hides a memorisation slip. |
| `--early-head-layer 8` | The second, more literal CTC head. `0` disables it. |
| `--no-augment` | Turns off phone-mic, codec, reverb, noise, speed and silence padding. Only for debugging; the augmentation is where robustness on real phones comes from. |
| `--max-seconds 30` | The input window. Clips longer than this are skipped. |
| `--limit N` | Use N training clips, for a smoke test. |
| `--keep 3` | How many best-scoring checkpoints to retain. |
| `--push REPO` | Publish the best checkpoint to a HF model repo as it improves. |
| `--resume` | Continue from the latest checkpoint, optimiser state included. |
| `--adam8bit` | 8-bit AdamW; ~3.4 GB less optimiser state on a 580M model. |
| `--grad-checkpointing` | Recompute activations rather than store them. |
| `--freeze-feature-encoder` | Skip fine-tuning the convolutional front end. |
| `--wandb PROJECT` | Log metrics to Weights & Biases. |
| `--max-oom 50` | Batches to skip for memory before giving up. |
| `--precision` | `auto` (bf16 where native, else fp16), or force `fp32`/`fp16`/`bf16`. |
| `--add-adapter` | Halve the frame rate with a fresh adapter. Off by default; costs stability in fp16. |

## Evaluating

Validation reports **PER** — phoneme error rate, edit distance over phonemes
rather than characters, so `rˤrˤ` counts as one symbol wrong rather than four.

Validation and test hold out **whole reciters**, never random segments. A
random split puts the same voice on both sides, so the score measures
memorising fifteen voices and says nothing about the sixteenth — which is the
one the product meets.

**PER on held-out reciters is not the product metric.** It measures
transcription of *correct* recitation. Nothing in this corpus contains a
mistake, so no number computed from it says whether errors are detected. That
needs a separate set of recordings with deliberate errors, annotated with what
was intended and what went wrong — a few dozen clips is enough, and it should
exist before training rather than after.
