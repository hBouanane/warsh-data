# Warsh segments

Recitation of the Qur'an in the riwayah of Warsh, cut where the reciter stops,
each clip with its text from the Warsh mushaf.

It is a step towards a free app that helps people memorise the Qur'an, with
models that run on the phone: no cloud, and nobody's voice sent anywhere. I
first shared it in
[this post](https://www.linkedin.com/posts/haitam-bouanane-656783221_haitam03warsh-segments-datasets-at-hugging-share-7451397296832962561-DdOl/).

> There is a larger and cleaner version:
> [warsh-segments-v3](https://huggingface.co/datasets/Haitam03/warsh-segments-v3),
> with 15 reciters. Use that one for new work.

- 62,572 clips, 172 hours and 45 minutes
- 6 reciters, the whole Qur'an from each
- text with its vowels, in the spelling of the Warsh mushaf

| reciter | `reciter_slug` | clips, about |
|---|---|---|
| Abdelmoujib Benkirane | `A-Benkirane` | 10,900 |
| Al-Qaria Yassen | `qari` | 10,900 |
| Ibrahim Al-Dosari | `ibrahim_dosri` | 10,900 |
| Mahmoud Khalil Al-Hussary | `husr` | 10,500 |
| Aloyoon Al-Koshi | `koshi` | 10,200 |
| Mohammad Sayed | `m_sayed` | 9,200 |

## Why cut at stops

Reciters do not always stop at the end of an ayah. They stop where their breath
ends, and sometimes go back a few words. Cutting at the stops keeps each clip
whole, and its text is what was recited in it, not the ayah it came from.

## How it was made

1. The surahs come from [mp3quran.net](https://mp3quran.net).
2. Each was cut with
   [recitation-segmenter-v2](https://huggingface.co/obadx/recitation-segmenter-v2).
   The space left at each end was set for each reciter by listening.
3. NVIDIA's
   [Arabic FastConformer](https://huggingface.co/nvidia/stt_ar_fastconformer_hybrid_large_pcd_v1.0)
   wrote down what it heard.
4. That was searched for in the surah, near the end of the clip before, without
   the vowels. The words found were taken from the mushaf.
5. Some wrong cuts were made again by hand.

The code is in
[warsh-data](https://github.com/hBouanane/warsh-data/tree/main/first).

## The two splits

| split | clips | what it holds |
|---|---|---|
| `train` | 61,319 | the text matched by more than 87% |
| `validation` | 1,253 | the rest, the doubtful ones |

So `validation` is **not** a fair test. Make your own, and keep whole reciters
out of training: with the same voices on both sides, a score says little about
a new voice.

## Columns

| column | |
|---|---|
| `audio` | the clip, mp3 |
| `text_warsh` | its text from the mushaf |
| `asr` | what the recogniser heard |
| `alignment_score` | how well the two match, 0 to 1 |
| `surah_number`, `segment_index`, `segments_total` | where the clip comes in the surah |
| `word_start`, `word_end` | its words, counted in the surah; a ta'awwudh or basmala said first is counted too |
| `start_seconds`, `end_seconds`, `duration_seconds` | its place in the recording |
| `reciter_name`, `reciter_slug`, `reciter_id`, `moshaf_name`, `moshaf_id` | as mp3quran.net has them |

`ayah_start`, `ayah_end`, `word_timestamps`, `phoneme_sequence` and
`tajweed_errors` are empty.

```python
from datasets import load_dataset

ds = load_dataset("Haitam03/warsh-segments", split="train", streaming=True)
print(next(iter(ds))["text_warsh"])
```

## Good to know

- **Some labels are wrong.** They were made automatically, and a match over 87%
  can still miss a word. The recogniser was also trained on ordinary Arabic, so
  it can miss what Warsh says differently.
- The clips are stored one reciter after another. Shuffle them before training.
- All six are professionals in good recordings. A model trained only on them
  does badly on an ordinary person with a phone.

## Use and credit

هذا العمل لوجه الله تعالى، مجاني للجميع، ولا يُسمح حاليًا باستعماله لأغراض
تجارية. وإن استعملتموه في عملكم، فنرجو ذكره ورابطه حيث تنشرونه.

This work is for the sake of Allah and free for everyone. Commercial use is not
allowed for now (CC BY-NC 4.0). If it helped you, please name it and link to it
where you publish your work. The recitations themselves belong to their reciters
and publishers.
