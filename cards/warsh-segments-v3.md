---
pretty_name: Warsh recitation cut at stops
license: cc-by-nc-4.0
task_categories:
  - automatic-speech-recognition
language:
  - ar
tags:
  - quran
  - warsh
configs:
  - config_name: default
    data_files:
      - split: train
        path: data/*/*.parquet
---

# Warsh recitation, cut at stops

371 hours of professional recitation in the riwayah of Warsh, by 15 reciters:
1,494 recordings cut into 141,646 clips where the reciter stopped, with the
Warsh text of each.

> **For training, start from [warsh-clean](https://huggingface.co/datasets/Haitam03/warsh-clean).**
> This is the raw corpus: about 9% of its clips match their text poorly, and it
> is not split into train and test. The clean set takes its audio from here.

## Files

| path | what |
|---|---|
| `data/<reciter>/<surah>.parquet` | the clips of one recording, 16 kHz mono FLAC |
| `raw/<reciter>/<surah>.mp3` | the recording itself |
| `segment_params.json` | the settings it was cut with |

```python
from datasets import load_dataset
ds = load_dataset("Haitam03/warsh-segments-v3", split="train", streaming=True)
```

## Main columns

| column | what |
|---|---|
| `segment_id` | `<reciter>__<surah>__<number>` |
| `label` | the Warsh text at the place that was found |
| `asr` | what a speech recogniser heard |
| `align_distance` | how far those two are apart, 0 to 1 |
| `align_ok` | whether a place in the text was found |
| `is_formula`, `is_repeat` | the opening formulas, and words said again |

## Known faults

- `align_distance` compares two texts. **It misses words that the recogniser
  did not write**, so a clip can hold more than its label says even at 0.
- Many openings with a basmala lack it in the label.
- `rachid-belalya/094` is 19 minutes long, so it holds more than surah 94.
- Clips past 30 seconds were not transcribed, and have no text.

## Source and use

The recordings are from [mp3quran.net](https://mp3quran.net) and belong to
their reciters and publishers. The licence covers the cutting and the labels.
Check the source's terms before you share the audio.

Cut with [recitation-segmenter-v2](https://huggingface.co/obadx/recitation-segmenter-v2).
Built with [warsh-data](https://github.com/hBouanane/warsh-data).
