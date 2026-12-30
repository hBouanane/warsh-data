---
license: cc-by-nc-4.0
language:
  - ar
pipeline_tag: automatic-speech-recognition
tags:
  - quran
  - warsh
  - phonemes
  - streaming
  - zipformer
  - on-device
datasets:
  - Haitam03/warsh-clean
  - tarteel-ai/tlog
---

# Mutqin: Warsh recitation on a phone

مُتقِن: نموذج صغير يكتب ما تنطقه من تلاوتك برواية ورش، على هاتفك ودون إنترنت.

It writes down the sounds of a Warsh recitation as they are said. Comparing
them with the text shows where the reciter slipped. It is the model inside
[Mutqin](https://mutqin.quran-warsh.workers.dev).

| | |
|---|---|
| type | streaming Zipformer with CTC, 22.4 million parameters |
| size | about 27 MB in 8 bits (ONNX) |
| input | 16 kHz mono |
| answers | every 320 ms, one output for each 40 ms |
| outputs | two lists: 65 simple sounds, and all 72 Warsh sounds |

## Results

| test | result |
|---|---|
| professional reciters it never heard | 1.5% of sounds wrong |
| ordinary people, 732 recordings it never heard | 5.4% of sounds wrong |
| deliberate mistakes, one voice | 39 of 56 caught |
| words said correctly, same voice | 5 of 371 marked wrong |

The mistake test is **one person**, so take it as a hint. It also depends on
the judging rules in the app and not on the model alone.

## Use

`example.py` reads a file as the app does, 320 ms at a time:

```bash
pip install onnxruntime soundfile numpy
python example.py recitation.wav
```

| file | what |
|---|---|
| `onnx/` | what the phone runs: 8 bits, with the sound features inside |
| `model.pt`, `config.json` | the weights as trained, for going on from |
| `vocab.json` | the 72 sounds; 0 is the CTC blank, so the first is 1 |

`model.pt` is read by `train/zipformer_student.py` in
[warsh-data](https://github.com/hBouanane/warsh-data).

## Two outputs

- **Simple sounds**: letters, short and long vowels, shadda and stops. This is
  what the app uses.
- **All sounds**: also heavy and light letters, ikhfa and the other rules. It
  is weaker, and has learned less from ordinary people.

## How it was trained

It started from [zipformer-small-streaming](https://huggingface.co/pkufool/zipformer-small-streaming),
which had heard about 200,000 hours of English and Chinese. It then learned
from labels and from the guesses of [warsh-ctc-v2](https://huggingface.co/Haitam03/warsh-ctc-v2):

| data | hours |
|---|---|
| twelve professional Warsh reciters | 281 |
| ordinary people reciting Hafs, from [Tarteel's open recordings](https://huggingface.co/datasets/tarteel-ai/tlog) | 134 |
| six professional Hafs reciters | 6 |

12,000 steps on one L4 card. The sound was changed during training with real
rooms and noises, other voices, and letters exchanged for others by the same
reciter. We could not show that the exchanged letters help with real mistakes.

## Limits

- **It can still write what the text says and not what was said.** That is the
  main weakness of any model trained on correct recitation.
- It is weakest on the imala, and on close letters such as ص and س.
- Madd length is not measured.
- It does not replace a teacher.

## Licence

CC BY-NC 4.0: free to use and change with credit, not for commercial use.
للاستعمال التجاري، تواصل معنا.

Built on Zipformer (Apache 2.0), Tarteel's recordings (CC BY 4.0),
quranic-phonemizer (MIT) and w2v-BERT 2.0 (MIT). The recitations it learned
from belong to their reciters.
