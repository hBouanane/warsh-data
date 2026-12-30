---
pretty_name: Warsh phoneme labels v3
license: cc-by-nc-4.0
task_categories:
  - automatic-speech-recognition
language:
  - ar
configs:
  - config_name: default
    data_files:
      - split: train
        path: data/train.parquet
      - split: validation
        path: data/val.parquet
      - split: test
        path: data/test.parquet
---

# Warsh phoneme labels v3

> **Replaced by [warsh-clean](https://huggingface.co/datasets/Haitam03/warsh-clean)**,
> which takes out the clips with wrong labels. Kept because
> [warsh-ctc-v2](https://huggingface.co/Haitam03/warsh-ctc-v2) was trained on it.

The sounds of each clip, without audio. `segment_ids` name clips of
[warsh-segments-v3](https://huggingface.co/datasets/Haitam03/warsh-segments-v3).

| split | clips |
|---|---|
| train | 212,931 |
| validation | 9,802 |
| test | 20,924 |

Single and joined clips are mixed: a joined one has several `segment_ids`.
`spans.jsonl` has the time of every clip in its recording, and `gaps.json` has
silences measured for each reciter.

Known faults: a few per cent of the clips hold words their label lacks, and
وَاليْلِ is spelt wrong in sounds. One reciter, Ahmad Deban, is in both
validation and test, with different recordings.
