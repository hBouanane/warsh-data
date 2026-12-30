# The first version, April and May 2026

The notebooks behind `warsh-segments` and the first models, as they were run on
Lightning. Kept as a record: nothing here is used any more. Outputs and keys
were taken out. When each part was made, with links to check it: [DATES.md](DATES.md).

| notebook | what it does |
|---|---|
| `make-segments.ipynb` | makes [warsh-segments](https://huggingface.co/datasets/Haitam03/warsh-segments): 6 reciters, 62,572 clips |
| `train-wav2vec2.ipynb` | the first model, wav2vec2 with CTC over 547 pairs of a letter and its vowel |
| `whisper-clips.ipynb` | joined and changed clips for Whisper (saved to disk, which we no longer do) |
| `train-whisper.ipynb` | [whisper-warsh-small](https://huggingface.co/Haitam03/whisper-warsh-small) |

## How the clips were made

1. Download each surah from mp3quran.net.
2. Cut it at stops with `obadx/recitation-segmenter-v2`. The padding at each
   end was chosen by ear for each reciter, 40 to 155 ms.
3. Write what is heard with NVIDIA's Arabic FastConformer.
4. Find that text in the surah, near where the last clip ended, ignoring vowels.
5. Take the words from the Warsh mushaf. Matches over 87% went to `train`
   (61,319), the rest to `validation` (1,253). So that `validation` is the
   doubtful clips, not a fair test.

Some wrong stops were cut again by hand.

`src/warshdata/` does all of this now, for 15 reciters and with checks.
