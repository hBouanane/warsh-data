# The models

## In use

| model | what for | files |
|---|---|---|
| **clean-12000** | the phone | this PC `out/models/clean-12000`, cloud disk `/opt/warsh/student/ordinary-clean/kept/12000`, and in the app as `shared/model-beginner` |
| **step 6,000** | teacher, and checks labels | `Haitam03/warsh-ctc-v2`, revision `98bcfa3c96`, folder `last`; this PC `out/models/step6000` |

clean-12000 is also at `Haitam03/mutqin-warsh-streaming`, private for now, with
an example and the phone's files. md5 of `model.pt`:
`08f99e0e53f7f251a525174cb97dade8`.

Private storage on Hugging Face was full in December 2026. On the 30th,
`warsh-ctc-v1-checkpoints` was deleted: 25 GB of v1's training states. Its step
12,000 is the public `warsh-ctc-v1`. v1's training can no longer be resumed.

It also follows Hafs: 1.0% and 2.3% of errors on two masters it was trained on,
5.4% on ordinary people it was not; see
`HISTORY.md`, 1 January.

## The first ones, April and May

| model | made with | result |
|---|---|---|
| wav2vec2, 547 letter and vowel pairs | `first/train-wav2vec2.ipynb` | 8.7% of words, 1.5% of characters, on reciters it knew; weights not found |
| `whisper-warsh-small` | `first/train-whisper.ipynb` | no log kept; bad on an ordinary voice |

## Large models

Wav2Vec2-BERT with CTC, 606 M parameters. One answer every 40 ms (the adapter
halves the usual 20; code that assumed 20 blanked the wrong words once).

| model | held-out error | notes |
|---|---|---|
| `warsh-ctc-v1` | 0.83% | no stops; deletes the basmala; older clips, not comparable |
| v2, first run | 2.51%, then rising | bad validation labels hid what was going on |
| **v2, step 5,500 / 6,000** | **0.27%** | output layer alone for 1,500 steps, then all at 8e-6 |
| `teacher-fix-1000` | 0.24% | taught Hafs too: made-up imala 48% to 9%, but no better on real mistakes, so not used |

It partly knows the text by heart. Of 52 deliberate mistakes it wrote 33 as
said, 18 as the text has them and 1 as something else.

## Phone models

Zipformer, icefall's small one, streaming: 22.4 M parameters, 320 ms at a time,
looking back 1.28 s. Error on held-out professionals:

| model | began from | error | notes |
|---|---|---|---|
| Conformer, 15 M | zero | - | first try; the code is kept |
| 4,000-step trials | zero | 7.7 to 8.9% | with real rooms 7.7%, without swaps 8.4%, with the first swaps 8.9% |
| `student-zip-full` | zero | 4.2% at 16,000 | writes the text by heart more as it trains longer |
| `student-full-hafs` | zero | 3.8% at 12,000 | with Hafs reciters |
| `student-full-start-500` | general speech | 1.9% at 9,000 | 6.2% after only 500 steps, against 55% from zero |
| `two-small-full` | general speech | - | first with two outputs and ordinary people |
| **`clean-12000`** | general speech | **1.5%** | all of the above, on cleaned data |

On ordinary people and on the test voice, with the judging rules of the time:

| model | ordinary people, 732 clips | mistakes caught of 56 | wrong marks of 371 |
|---|---|---|---|
| `two-small-full` | 7.1% | 48 | 11 |
| **`clean-12000`** | **5.3%** | 39 | **5** |
| step 6,000 | 3.0%, flattering: it helped to choose the clips | 37 | 8 |

(The training log says 5.4% for clean-12000. It averages in another way.)

Chosen for fewer wrong marks: somebody marked wrong twice while right closes
the app.

Which writes what was said? The same 73 mistakes of letters and vowels, one
voice, both read plainly with no rules after (`train/tradeoff.py`):

| wrote | step 6,000 | `clean-12000` |
|---|---|---|
| the mistake as said | 51 | **59** |
| the correct text | 20 | 14 |
| something else | 2 | 0 |

Of 23 mistakes of imala the large one wrote 1 as said and the small one 18, but
the small one is weak in imala anyway, so that proves little.

The large model on every clean single clip of reciters it never trained on
(from `out/heard`, after the 2,829 clips with wrong labels were removed):
**0.26%** on validation (4,862 clips, 11.1 h) and **0.21%** on test (10,977
clips, 26.6 h). The 0.27% above is on 2,022 of the validation clips.

## How clean-12000 was made

`cloud/train-final.sh 12000 ordinary-clean`

- start: `pkufool/zipformer-small-streaming` (Apache 2.0), a new output layer
- two outputs (`--heads small-full`): 65 simple sounds, and all 72
- learning rate 0.0045; the loss is the labels and the teacher's guesses
- 281 h Warsh, 134 h ordinary people (5 times), 6 h Hafs reciters (3 times)
- letters exchanged in some clips (`swaps-30k.jsonl`: 33,626 of them)
- real rooms and noises (OpenSLR 28), other voices
- about 3 h on one L4, about $3

To the phone: `tools/export_onnx.py` in the app repository, 8 bits, 27 MB.

## Before the next training

- Build on the fully checked `warsh-clean`.
- Compare with and without exchanged letters. It was never shown that they help
  with real mistakes.
- Weak points: ص in صراط, the imala, close letters.
- Judge on recorded mistakes from **several** people. One voice is not enough.
- Save every 500 steps, and end on a low learning rate.
