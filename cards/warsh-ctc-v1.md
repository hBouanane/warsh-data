---
license: cc-by-nc-4.0
language:
  - ar
base_model: facebook/w2v-bert-2.0
tags:
  - ctc
  - quran
  - warsh
  - phoneme-recognition
datasets:
  - Haitam03/warsh-phonemes
---

# Warsh phoneme recogniser v1

> **Replaced by [warsh-ctc-v2](https://huggingface.co/Haitam03/warsh-ctc-v2).**
> Kept because v2 went on from it.

Wav2Vec2-BERT with CTC, trained on professional Warsh recitation. Step 12,000,
0.83% error on held-out reciters. That was measured on other clips than v2's
score, so the two do not compare.

Known faults, all put right in v2:

- it does not write stops
- it leaves out a basmala said before a surah, because its labels lacked it
- in joined clips, the word before a stop was labelled as if read on
