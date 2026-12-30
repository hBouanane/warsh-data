# How it went

I started in April 2026 with one question: can a model listen to Warsh and tell
me where my memory slipped? There was no Warsh dataset I could use, so I began
with that.

**April.** I took six reciters from mp3quran.net, cut their recordings at the
stops, and matched each clip to its text. That became
[warsh-segments](https://huggingface.co/datasets/Haitam03/warsh-segments), about
62,000 clips, on the 18th. A few days later I trained a first wav2vec2 on it.

**May.** I tried Whisper, and uploaded
[whisper-warsh-small](https://huggingface.co/Haitam03/whisper-warsh-small) on
the 23rd. It did badly on my own voice: it had only heard six professionals, and
Whisper likes to write the text it expects.

**August.** I started again with cleaner code, which is this repository, and
more reciters:
[warsh-segments-v3](https://huggingface.co/datasets/Haitam03/warsh-segments-v3).

**December.** I moved to models that write the sounds they hear and not the
words: [warsh-ctc-v1](https://huggingface.co/Haitam03/warsh-ctc-v1), then
[warsh-ctc-v2](https://huggingface.co/Haitam03/warsh-ctc-v2), then a small one
that runs on a phone, for Mutqin.

The notebooks from April and May are in this folder. They are messy, but they
are where it began. The rest of the story is in
[docs/HISTORY.md](../docs/HISTORY.md).
