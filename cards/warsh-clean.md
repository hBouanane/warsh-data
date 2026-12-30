---
pretty_name: Warsh recitation, clean
license: cc-by-nc-4.0
language:
  - ar
task_categories:
  - automatic-speech-recognition
tags:
  - quran
  - warsh
  - phonemes
  - tajweed
size_categories:
  - 100K<n<1M
configs:
{{CONFIGS}}
---

# Warsh recitation, clean

Professional Quran recitation in the riwayah of Warsh from Nafi', cut where the
reciter stops, with the sounds that were said. Clips whose label does not match
their audio have been taken out.

{{DRAFT}}
{{KEPT}}

The same recitation is in all three kinds, so their hours do not add up.

## Three kinds of clip

- **`single`**: one breath, from where the reciter began to where he stopped.
- **`joined`**: two or three of those in a row, cut from the recording in one
  piece, with the real silence between them. They teach a model that a stop can
  come in the middle. `pauses` says where each silence is.
- **`cut`**: a single that may end in the middle of a phrase. `cuts` lists the
  places where it is safe to end it, each with its label. They teach a model
  that the end of the audio is not always a stop.

## The sound is not here

Each row has its times, and the audio is in
[warsh-segments-v3](https://huggingface.co/datasets/Haitam03/warsh-segments-v3).
Cut from `start` to `end` in `raw/<recording>.mp3`. A `single` is also a row of
that dataset, under the same `segment_id`.

```python
from datasets import load_dataset
from huggingface_hub import hf_hub_download
import librosa

row = load_dataset("Haitam03/warsh-clean", "joined", split="validation")[0]
path = hf_hub_download("Haitam03/warsh-segments-v3",
                       f"raw/{row['recording']}.mp3", repo_type="dataset")
wave, rate = librosa.load(path, sr=16000, offset=row["start"],
                          duration=row["seconds"])
```

## Columns

| column | what |
|---|---|
| `id` | name of the clip |
| `reciter`, `surah`, `recording` | who, which surah, and the recording |
| `start`, `end`, `seconds` | where the clip lies in the recording |
| `text` | the words, in Warsh spelling |
| `phonemes` | the sounds, separated by spaces; a stop is `|` (a bar) |
| `segment_ids` | the single clips it is made of |
| `word_start`, `word_end` | its words, counted from the start of the surah |
| `pauses` | `joined` only: each silence, in seconds from the start |
| `cuts` | `cut` only: `seconds` to keep, and the `phonemes` said by then |
| `checked` | whether the large model heard every part of it |

There are 72 sounds, listed in `vocab.json`. The length of a madd is not
written: `a:` is the same whether held for two counts or six.

## What was taken out

{{REMOVED}}

- **label does not match**: a [large recogniser](https://huggingface.co/Haitam03/warsh-ctc-v2)
  heard 4 or more sounds that differ from the label. It is mostly a word said
  that the label lacks.
- **made from a bad clip**: a join or a cut of one of those.
- **long silence**: the parts are more than 3 seconds apart.
- **voice in the silence**: something is recited between the parts that the
  label does not have.

Each one is named in `removed.jsonl` with its reason. The spelling of a few
words the phonemiser got wrong in Warsh was also corrected, such as وَاليْلِ.

## Splits

No recording is in two splits. The twelve reciters in `train` are in no other
split. **One reciter, Ahmad Deban, is in both `validation` and `test`**, with
different surahs in each, so those two are not fully independent.

## Limits

- **All of it is correct recitation by professionals.** A low error rate here
  does not show that a model notices mistakes. In our tests, large models
  learned the text by heart and wrote the right word when a wrong one was said.
- The labels come from the text and were checked by a model, not by a teacher
  of recitation. The large model learned from an earlier version of these
  labels, so a mistake they share can still be here.
- Some reciters say the imala (`ɛ:`) very lightly, and its label may not
  always match what is heard.
- There are few voices, and none of them women or children.

## Source and use

The recordings are from [mp3quran.net](https://mp3quran.net) and belong to
their reciters and publishers. The licence covers the labels, times and
choice of clips, and gives no rights over the recitations.

Cut with [recitation-segmenter-v2](https://huggingface.co/obadx/recitation-segmenter-v2)
and labelled with [quranic-phonemizer](https://github.com/QUD-Technologies/quranic-phonemizer),
both MIT. Built with [warsh-data](https://github.com/hBouanane/warsh-data),
`train/build_clean.py`.
