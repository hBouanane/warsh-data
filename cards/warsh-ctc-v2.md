---
license: cc-by-nc-4.0
language:
  - ar
base_model: Haitam03/warsh-ctc-v1
pipeline_tag: automatic-speech-recognition
tags:
  - ctc
  - quran
  - warsh
  - phoneme-recognition
datasets:
  - Haitam03/warsh-phonemes-v3
  - Haitam03/warsh-segments-v3
---

# Warsh phoneme recogniser v2

Writes down the sounds of a Warsh recitation: 72 sounds and the stop, `|`.
Wav2Vec2-BERT with CTC, 606 million parameters. It is the teacher of the small
model in [Mutqin](https://mutqin.quran-warsh.workers.dev), and it checked the
labels of [warsh-clean](https://huggingface.co/datasets/Haitam03/warsh-clean).

| step | where | error on held-out reciters |
|---|---|---|
| **5,500** | the root of this repository | **0.27%** |
| 6,000 | `last/` at revision `98bcfa3c96` | 0.27% |

**The small model learned from step 6,000**, not from the one at the root. The
error is on 2,022 short clips by two reciters it never heard, after clips with
wrong labels were taken out.

## What the 0.27% does not say

It is measured on correct recitation, and **this model partly knows the Quran
by heart**:

- One person read 52 deliberate mistakes. It wrote 33 as said, and wrote the
  *correct* text for 18.
- On Hafs recitation, it wrote Warsh's imala in 95 of 110 places where the
  reciter said a plain *aa*.

Do not use it alone to decide whether somebody made a mistake.

## Other limits

- It needs the whole clip, so it does not work live.
- Madd length is not written: `a:` is the same for two counts or six.
- It has only learned from professionals.

## Training

Went on from [v1](https://huggingface.co/Haitam03/warsh-ctc-v1) with the stop as
a new sound, on joined and cut clips as well as single ones. The output layer
was trained alone for 1,500 steps at 5e-5, then everything at 8e-6. Code:
[warsh-data](https://github.com/hBouanane/warsh-data), `train/train_ctc.py`.

Labels by [quranic-phonemizer](https://github.com/QUD-Technologies/quranic-phonemizer)
(MIT). Recitations from [mp3quran.net](https://mp3quran.net).

## Use and credit

هذا العمل لوجه الله تعالى، مجاني للجميع، ولا يُسمح حاليًا باستعماله لأغراض
تجارية. وإن استعملتموه في عملكم، فنرجو ذكر النموذج ورابطه حيث تنشرونه.

This work is for the sake of Allah and free for everyone. Commercial use is not
allowed for now (CC BY-NC 4.0). If it helped you make a dataset, a model or
an app, please name it and link to it on the page where you publish that work.

The data it learned from, under the same terms:
[warsh-segments-v3](https://huggingface.co/datasets/Haitam03/warsh-segments-v3)
(the clips) and
[warsh-phonemes-v3](https://huggingface.co/datasets/Haitam03/warsh-phonemes-v3)
(their sounds). The recitations themselves belong to their reciters and
publishers.

```bibtex
@misc{bouanane_warsh_ctc_v2_2026,
  title        = {warsh-ctc-v2: A Phoneme Recogniser for Warsh Recitation},
  author       = {Bouanane, Haitam},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/Haitam03/warsh-ctc-v2}}
}
```
