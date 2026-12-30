"""The training of the large CTC model, in parts.

    clips.py        the sounds, and the clips with their labels
    audio.py        the sound of a clip, cut from its recording
    batches.py      cutting, scrambling, augmenting and padding
    model.py        the encoder and its two output layers
    loss.py         the CTC loss, clip by clip
    optim.py        optimiser, learning rate, precision
    memory.py       halving a batch until it fits the card
    score.py        the phoneme error rate
    checkpoints.py  keeping the best and the last, resuming, publishing
    options.py      every command line option
    trainer.py      the run itself

Start it with ``python train/train_ctc.py``.
"""

import os

# Before numpy, which reads it once when it loads OpenBLAS. Every data-loader
# worker is a copy of this process, and numpy's BLAS otherwise starts a thread
# per core in each: six workers on eight cores ran 50 threads, spent their
# time waiting on each other, and left the GPU idle. The main process does no
# numpy work worth threading; torch's own threads are unaffected.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
