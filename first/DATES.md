# When each part was made

All 2026. The dates in the first table were set by Hugging Face and GitHub when
the files arrived, and anybody can open the links and check them.

| date (UTC) | what | record |
|---|---|---|
| 18 April, 22:10 | first Warsh dataset, 62,572 clips cut at stops, with their text | [warsh-segments](https://huggingface.co/datasets/Haitam03/warsh-segments/commit/c8f062c6103c84a005a174e6b1a621dee730a354) |
| 23 May, 11:31 | first Warsh model on Hugging Face, from Whisper small | [whisper-warsh-small](https://huggingface.co/Haitam03/whisper-warsh-small/commit/5452922967cdb93bda0073a5d09ebefbdb1e26bf) |
| 24 August | this repository | [warsh-data](https://github.com/hBouanane/warsh-data) |
| 27 August | the larger dataset, 15 reciters | [warsh-segments-v3](https://huggingface.co/datasets/Haitam03/warsh-segments-v3/commit/af07c8ec281b7823e5798436bd03ba7d7869961e) |
| 17 December | first model that writes sounds | [warsh-ctc-v1](https://huggingface.co/Haitam03/warsh-ctc-v1/commit/03b9e0c2b65fe1653f0427a7f17154fbbe4d9895) |
| 21 December | the second one | [warsh-ctc-v2](https://huggingface.co/Haitam03/warsh-ctc-v2/commit/5d4d7611527a020fb38d141923ba4acc1479e99d) |

## The notebooks

They were added to this repository on 30 December 2026, from the author's
computer. The dates below are those of the files there (Morocco time), so they
are weaker than the table above. The copies here have no outputs and no keys.
The untouched originals are kept, and these fingerprints identify them.

| file date | original | SHA-256 |
|---|---|---|
| 11 April | `waqf_pipeline.ipynb` | `be424d14a9c93a406c4702862f5d9f37f18bbd5ada7f3c3bf19f46839e229ee4` |
| 17 April | `warsh_segment_alignment.ipynb` | `8a3173df38527c639fe8bf3dbd9e1e04f3754bac961c9cac5271bcc4b74c8915` |
| 22 April | `warsh_asr_training.ipynb` | `986859d35c7e0dda2cd36b248b0d92599049e38461a47a19edba08372bd2e21c` |
| 25 April | `warsh_whisper_training.ipynb` | `74aef36089715308b749c876e42d76dad65ab28032c5bc084259009d0d73c93d` |
| 26 April | `whisper_dataset (1).ipynb`, here `whisper-clips.ipynb` | `f577df39625b1c9dbaf1bda3579228e7fdcf5306b48ebe93ef4ec40d4a2dfcb6` |
| 23 May | `waqf_pipeline (2).ipynb`, here `make-segments.ipynb` | `dfd6aa3fbb62cdd4ab526995ae3f08152bf7f4b76cf5007557dd5227f50b5070` |
| 23 May | `warsh_asr_training (2).ipynb`, here `train-wav2vec2.ipynb` | `b05166c687d9f26fad533fa040a8817105d53aaefc80d4e74cd2585a8cbc35b9` |
| 23 May | `whisper_warsh_training.ipynb`, here `train-whisper.ipynb` | `9bad354f83b3db4a0bbcef490f6a1362fe417e855f91a63b570778aad2952d62` |

The log saved inside `waqf_pipeline (2).ipynb` shows it writing down the clips
on 18 April from 11:35, the day the dataset was uploaded.

**Do not delete, recreate or squash the repositories in the first table.** Their
history holds the dates. Adding a card is safe.
