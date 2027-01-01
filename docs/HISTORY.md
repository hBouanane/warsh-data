# What was done, and why

The goal: *listen to me recite my hizb from memory, and show me only where my
memory slipped.* Offline, on a phone, in the riwayah of Warsh. Everything below
is 2026.

## April and May: the first version

- 18 April: `Haitam03/warsh-segments` on Hugging Face, 62,572 clips, each with
  its Warsh text, what the ASR heard and an alignment score.
- 22 April: wav2vec2 with CTC. At step 5,500 it had 8.7% of words and 1.5% of
  characters wrong, on clips of the same six reciters it trained on.
- 23 May: `Haitam03/whisper-warsh-small`. It did badly on an ordinary voice.
  The clips *were* shuffled. The likely causes are six professional voices, a
  test with the same six, and a decoder that writes the text it expects. See
  `cards/whisper-warsh-small.md`.
- The notebooks are in `first/`.
- The code in this repository began on 24 August; `warsh-segments-v3` on the 27th.

## August to 6 November: the corpus

- Cut at **stops** and not at ayat. A reciter who stops, goes back and repeats
  gives two clips, and each still matches its text.
- `audit` compares a surah's length between reciters. It found a 19 minute
  recording of a 38 second surah.
- Result: 141,646 clips, 371 hours, 15 reciters.

## 15 to 19 December: the first large model

- CTC and no decoder, because a decoder is a language model, and it writes the
  right word when the wrong one was said.
- v1 deleted the basmala. Its labels lacked it, and so did the transcript they
  were checked with, so the two agreed.

## 19 to 21 December: stops

- Every clip ended with a stop, so the model learned that *the end* is a stop.
- Answer: joins (a stop in the middle) and cuts (an end with no stop).
- Joins are cut from the recording, not glued.
- A cut 80 ms late still held the next word's first sound. It was only heard by
  ear, because the model that set the margin had the same blind spot. It is now
  100 ms early.

## 21 to 22 December: labels that lacked words

- The validation error rose while the training loss fell. The cause was 82
  clips whose label left out words that were said.
- Training now counts what the model hears beyond the label and leaves those
  clips out. After that, the error was 0.27%.
- Tests on real mistakes showed the large model writes from memory. A low error
  on correct recitation says nothing about hearing a mistake.

## 22 to 24 December: a model for the phone

- Conformer first, then Zipformer, taught by the large model.
- **Exchanged letters**: a real letter of the same reciter put in place of
  another. First at random: the join could be heard, and a model can learn the
  join. Then by nearest match, with half of the exchanges to the *same* letter
  so that a join tells nothing. Better on made mistakes, no clear gain on real
  ones (35 of 52 against 32).
- **Hafs reciters** for the words Warsh says another way.
- From zero it reached 1.9% on known voices and 5.1% on new ones: it lacked
  voices. Starting from a model that had heard 200,000 hours of other languages
  gave 6.2% after 500 steps, against 55%.

## 24 to 25 December: ordinary people

- Tarteel's open recordings, relabelled by our large model.
- Correcting the large model with Hafs worked on its own test and changed
  nothing on real mistakes. The step 6,000 one stayed the teacher.
- Two outputs, one of simple sounds, so that weak tajweed does not spoil the
  letters. The rules are off in the app for now.
- An audit of all data found doubtful words blanked at half their real time,
  2,048 repeats, 799 silent clips and 38 joins with speech in the silence. The
  run was restarted on clean data, and gave `clean-12000`. The cleaning itself
  hardly moved the scores.

## How a word is judged

`train/whole.py`: compare how well the sound fits the word with how well it
fits the same word with one likely mistake. That is better than comparing
letters one by one. The app has a port in Dart, with its own later rules.

`train/again.py`: going back is not a mistake; the last reading counts.

## 30 December: the training code in parts

- `train/train_ctc.py` was 2,225 lines in one file. It is now `train/ctc/`, a
  file to each part, and the same command starts it.
- Checked by training a tiny model with the old code and the new: the same
  weights, bit for bit, on the processor, on the card, and after resuming.
- Two faults put right: a broken recording ended the run instead of falling
  back to the stored clips, and the last doubtful clips of a run were not
  written down.
- It stays in this repository. Training uses the labels and the changes to the
  sound from `src/warshdata`, so two repositories would have to change together.

## 1 January: the phone model on Hafs

clean-12000 was trained on Warsh, with ordinary people and a few masters in
Hafs beside it. Against the Hafs text it makes **1.0%** of errors on al-Husary
and **2.3%** on Abdulbasit (Murattal). Followed by the app as Hafs, 200 clips
with 902 words of masters gave no wrong mark. **Both voices were in the
training** (`train/hafs.py`), though none of the 200 clips, so these numbers flatter. The fair one is the 732 clips of ordinary people held out, all Hafs:
5.4% in the training log. Since 0.25.0 the app has Hafs beside Warsh, with the same model.

**How many mistakes it tells in Hafs.** Recitations are never altered, so real
mistakes were found another way: real Warsh masters, followed by the app as if
they recited Hafs. A word that Warsh says with another letter, hamza or vowel is
then a mistake that is known in advance.

| | told |
|---|---|
| Another letter | 15 of 15 |
| A hamza more or less | 67 of 73 |
| Another vowel | 0 of 1 |
| Together | **82 of 89** |
| Wrong marks, masters of Hafs | 0 in 902 words |
| Wrong marks, ordinary people | 4 in 160 words (36 clips; the one real slip was told) |

Before, 2 of 6 letters and 9 of 15 hamzas were told on 93 of these clips. The app
now knows what the other riwayah says at each word and listens for it. This
was worked out on the other 214 clips. On the 93: letters 6 of 6, hamzas 12 of 15.
What this does not show: the vowels (one case only), and mistakes of memory by
ordinary people in Hafs, of which there are no recordings. The samples are small.

**The text in the app, 1 January.** Both riwayat are now the King Fahd Complex's
own files, character for character: Hafs 3.0 (`UthmanicHafs-v-3.0.docx`) and
Warsh 2.1 (`warshData_v2-1.json`). Before, 57 words of Warsh were written a
little differently (openings without vowels, signs of sajdah, a few forms of
hamza). No letter that is recited changed, so the labels here stay as they are.

## Tried and left

| idea | why |
|---|---|
| Sounds per second to find bad labels | flagged mostly good clips |
| Smoothing the joins of exchanged letters | made them easier to hear |
| Changing a vowel into imala by filtering | kept out of training: not real speech |
| Telling imala by measuring the vowel | 98% on one voice, 74% on professionals |
| 8-bit Adam, SpecAugment | not used |
| Training for longer | less error on paper, more writing from memory |
| Learning a person's limits from correct reciting | made as many wrong marks as it saved |

## The licence

Under discussion: CC BY-NC 4.0 for models and data, MIT for the code. The
recitations belong to their reciters and to mp3quran.net, who have not been
asked yet.
