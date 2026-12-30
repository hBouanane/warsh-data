# The data

## From recordings to the clean set

| step | made by | result |
|---|---|---|
| 1. Recordings from mp3quran.net | `warsh-data fetch` | 1,494 surahs, 15 reciters, 371 h |
| 2. Cut at each stop | `warsh-data segment` | 141,646 clips |
| 3. Transcribe, and find the place in the text | `--asr --align` | `warsh-segments-v3` |
| 4. Keep a match of 0.90 or more | `warsh-data build-dataset` | 128,964 clips |
| 5. Sounds, stops, joins, splits | `warsh-data build-dataset` | `out/dataset5` = `warsh-phonemes-v3` |
| 6. Places to cut in mid-phrase | `train/build_cuts.py` | 20,004 clips |
| 7. The large model hears every clip | `train/teach.py` | `student/teacher/part-*.npz` |
| 8. Take out what is bad | `train/build_clean.py` | `out/clean` = `warsh-clean` |

One of the fifteen comes under the way of al-Asbahani on some lists. Those
recordings are left out by default (`--include-variant-tariq`).

## Labels

- 72 sounds from quranic-phonemizer (riwayah `warsh`), and `|` for a stop. `|`
  is last in the list, so adding it moved no other number.
- **Every clip ends with a stop**, since that is where it was cut. In a join,
  each part is spelt as stopped on, with `|` between.
- A cut has no `|`: the sound ran out and nobody stopped. When training puts a
  silence after it, the label gets one, because that is what stopping with the
  vowel still said sounds like.
- Never cut where ikhfa, iqlab or idgham reaches into the next word.
- Madd length is not written.
- Basmala: heard and marked by hand for the openings that have one (275). Those
  hand marks win over every automatic rule.
- A stop sign inside a label: for `rachid-belalya` it is taken as a real stop.
  For `abdelaziz-sheim`, `hicham-lharraz` and `ahmad-deban` the clip is dropped.

## Joins

The two clips are not glued. The recording is cut from the start of the first
to the end of the last, with its real silence. Joins are 73,353 pairs and
45,611 triples.

## Splits

| split | reciters |
|---|---|
| train | benkirane, abdulbasit, yassen, koshi, aldosari, hussary, airawy, saayed, qazabri, belalya, ifrad, souilass |
| validation | sheim, and half of deban's surahs |
| test | lharraz, and the other half of deban's |

Ahmad Deban is in both, by decision. No recording is in two splits.

## Bad clips

**The fault that mattered most.** A clip's label came from matching the text to
a transcript. If the transcript missed words, so did the label, and the match
was still 1.0. On the validation clips, 82 of 2,104 (3.9%) carried 83.5% of all
the error. Nothing that compares transcript and label can see this. Sounds per
second did not find them either (7% of what it flagged was bad).

**What finds them:** let the large model listen, and count the sounds that
differ from the label. Four or more is bad. `train_student.py --drop-over 4`
does this while loading, and `build_clean.py --heard` does it for the dataset.

There are two lists. Use the first:

| list | covers | where |
|---|---|---|
| `heard/*.npz` | every single clip of all three splits: 124,693, of them 2,829 bad (2.3%) | `out/heard/` here, and the cloud disk |
| `suspects-run3.jsonl` | only what one training run happened to meet | `out/vm-backup/`, no longer needed |

`out/clean` is **final**, built on 30 December 2026 with `cloud/finish-clean.sh`
on the machine that holds every recording. `report.json` says `fully_checked`,
and all 21,054 silences of the joins were listened to. The bad clips took with
them 5,954 joined and 469 cut clips that were made from them.

Also taken out: joins with over 3 s between parts, joins with recitation in the
silence, and repeats. The spelling of وَاليْلِ and of four words in surahs 87 and
92 is corrected (`forms.mend`, `prepare_student.respell`).

## Rebuild the clean set

    python train/build_clean.py --heard out/heard \
        --cuts out/vm-backup/cuts.jsonl out/vm-backup/cuts-val.jsonl \
        out/vm-backup/cuts-test.jsonl --flac D:/projects/warsh-flac

`out/heard` holds, for each single clip, how many sounds the large model heard
differently. To make it again: `teach.py` with all three splits. This PC lacks
the recordings of `rasheed-ifrad`, `younes-souilass` and nearly all of
`rachid-belalya`, so here the silences of their joins are only counted. For a
final set, run `cloud/finish-clean.sh` on the cloud machine (20 minutes, about
$0.50).

## Ordinary people

`train/ordinary.py`, from the open `tarteel-ai/tlog` (CC BY 4.0). They recite
**Hafs**, so they teach the simple sounds only.

- Its own labels were right about half the time, so they are not used. The large
  model listens, the place is found in the whole Quran, and the text there is
  the label. Doubtful words are passed over.
- Checked by ear: 2 words wrong of 153.
- `train/clean_ordinary.py` then took out 2,048 repeats and 799 silent clips.
- Result: **60,784 clips, 134.4 h**, and 732 held out for testing. On the cloud
  disk only: `/opt/warsh/student/folk6`.

## Hafs reciters

`train/hafs.py` and `train/hafs_ayat.json`: 3,200 ayat by six reciters, for the
words Warsh says another way. They show the model a plain *aa* where Warsh has
imala. The licence of these recordings has not been checked.

## Test recordings

Kept on one PC, never uploaded and never trained on: 56 deliberate mistakes,
232 phrases read right and 139 words of normal reciting, all by one person.

## Not settled

- `rachid-belalya`, `younes-souilass` and `rasheed-ifrad` hardly lean the vowel
  where the label says imala. By ear they still have to be judged.
- `rachid-belalya/094` is 19 minutes long, so it is not only surah 94. Two of
  its clips are in the data, and their words are of surah 94.
- The terms of mp3quran.net were not found, and nobody has been asked yet.
