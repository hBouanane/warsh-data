---
license: cc-by-nc-4.0
language:
  - ar
base_model: openai/whisper-small
pipeline_tag: automatic-speech-recognition
library_name: transformers
tags:
  - whisper
  - quran
  - warsh
datasets:
  - Haitam03/warsh-segments
---

# Whisper small, Warsh (first try, May 2026)

> **Replaced by [warsh-ctc-v2](https://huggingface.co/Haitam03/warsh-ctc-v2).**
> Kept as a record of the first version. Do not use it to check a recitation.

[Whisper small](https://huggingface.co/openai/whisper-small) fine-tuned to write
Warsh recitation as Arabic text with its vowels, in the spelling of the Warsh
mushaf. Uploaded on
[23 May 2026](https://huggingface.co/Haitam03/whisper-warsh-small/commit/5452922967cdb93bda0073a5d09ebefbdb1e26bf),
from a dataset uploaded on
[18 April 2026](https://huggingface.co/datasets/Haitam03/warsh-segments/commit/c8f062c6103c84a005a174e6b1a621dee730a354).

## Results

None to give. The training log was not kept, and it was never measured on
reciters it had not heard. In use it did badly on an ordinary person's voice.

## Why it fell short

The likely reasons, none of them tested one by one:

- **Six voices, all professional.** It never heard an ordinary person or a
  phone's microphone.
- **Its test could not show this.** The clips were divided at random, so the
  same six reciters were in training and in the test.
- **Whisper has a decoder**, which also learns which word usually comes next.
  When somebody makes a mistake, it can write the correct text instead. This is
  why the later models use CTC.
- **Some labels were wrong.** The text was matched to the sound automatically,
  and only matches of 87% or less were left out.
- **Some labels were cut short.** The step that writes the last word as it is
  said at a stop dropped its ending when it closed on letters such as ـنَا or
  ـهَا with a madd, or on ى and أ. Checked later on similar clips: about 0.7%.
- **The added noise was made once** and reused in every epoch.

The order of the clips is not on this list: the training notebook does shuffle
them, so the reciters were mixed.

## Training

| | |
|---|---|
| data | [warsh-segments](https://huggingface.co/datasets/Haitam03/warsh-segments), 61,319 clips cut at stops |
| reciters | Benkirane, Al-Hussary, Al-Dosari, Al-Koshi, Sayed, Al-Qaria Yassen |
| division | 80 / 10 / 10 at random, inside each reciter |
| learning rate | 1e-5, 500 steps of warmup |
| steps | at most 8,000 |
| batch | 16, gathered over 2 |
| changes to the sound | loudness, noise, speed ±15%, silence at the ends |
| SpecAugment | on |

These are the settings in the notebook,
[`first/train-whisper.ipynb`](https://github.com/hBouanane/warsh-data/blob/main/first/train-whisper.ipynb).
The step that was uploaded is not recorded.

## How to run it

```python
from transformers import pipeline

asr = pipeline("automatic-speech-recognition", model="Haitam03/whisper-warsh-small")
print(asr("clip.wav", generate_kwargs={"language": "arabic", "task": "transcribe"})["text"])
```

It learned from clips of about ten seconds, each ending at a stop.

## Use and credit

هذا العمل لوجه الله تعالى، مجاني للجميع، ولا يُسمح حاليًا باستعماله لأغراض
تجارية.

This work is for the sake of Allah and free for everyone. Commercial use is not
allowed for now (CC BY-NC 4.0). Whisper small itself is by OpenAI, under Apache
2.0. The recitations come from [mp3quran.net](https://mp3quran.net) and belong
to their reciters and publishers.
