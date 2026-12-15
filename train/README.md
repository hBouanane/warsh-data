# Training

A CTC phoneme recogniser for Warsh recitation, as the first half of an
error detector: the model writes down what was *said*, the reference says what
*should* have been said, and the difference is the mistake.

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

## Memory

`facebook/w2v-bert-2.0` is 580M parameters: roughly 2.3 GB of weights plus
about 4.6 GB of AdamW state, before activations. **It will not train on a card
smaller than ~16 GB.** A Colab T4 is enough; a 4 GB laptop GPU is not.

To check the pipeline on a small card, run any smaller CTC checkpoint — the
script takes `--model`, not a fixed architecture:

```bash
python train/train_ctc.py --data out/dataset --model facebook/wav2vec2-base \
    --limit 40 --epochs 1 --batch-size 2 --eval-every 8 --out out/smoke
```

`--grad-checkpointing` trades compute for memory if you are close to the limit.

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
!cd warsh-data && python train/train_ctc.py --data out/dataset --repo Haitam03/warsh-v3 --batch-size 8 --accum 4 --epochs 5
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

## What the flags are for

| flag | why it exists |
|---|---|
| `--scramble 0.20` | Reorders words in a fifth of clips, audio and label together. Without it the model predicts the next word from the previous one — exactly the behaviour that hides a memorisation slip. |
| `--early-head-layer 8` | The second, more literal CTC head. `0` disables it. |
| `--no-augment` | Turns off phone-mic, codec, reverb, noise, speed and silence padding. Only for debugging; the augmentation is where robustness on real phones comes from. |
| `--max-seconds 30` | The input window. Clips longer than this are skipped. |
| `--limit N` | Use N training clips, for a smoke test. |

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
