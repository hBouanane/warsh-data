# warsh-data

The data and the training behind Mutqin, a Warsh recitation app that runs on a
phone. The app itself is another repository.

**Read these before you answer a question or change anything:**

- `docs/HISTORY.md`: what was tried, what it gave, and what was decided
- `docs/DATA.md`: every dataset, how it was made and cleaned, and how to rebuild it
- `docs/MODELS.md`: every model, its scores, and where its files are

**Keep them true.** After a training run, a cleaning, a new dataset or a
decision, add it there in the same piece of work. A result that is only in a
chat is lost.

## Rules

- This repository is public. Never commit `wandb.key`, `args.txt`, tokens, or
  anybody's voice.
- Changed sound (noise, exchanged letters) is made while training and never
  saved.
- The recordings of test voices are for testing only. Never train on them.
- Compare a model with what was really said, not only with another model.
- Ask before anything that costs money, uploads or deletes.
- Hugging Face pages are written in `cards/`.

## Common commands

    python -m pytest tests/test_build_clean.py     # one file; the whole suite is slow
    python train/build_clean.py --help             # the clean dataset
    bash cloud/train-final.sh 12000 NAME           # on the cloud machine only
