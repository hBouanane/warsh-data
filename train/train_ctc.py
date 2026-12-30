"""Fine-tune a CTC phoneme recogniser on the Warsh corpus.

Why CTC and not a transducer or an encoder-decoder: this model's job is to
write down what was *said*, not what should have been said.  A decoder is a
language model, and one trained on 350 hours of correct Qur'an memorises it --
so when a reciter says the wrong word it emits the right one and the mistake
disappears.  CTC classifies each frame on its own, so it stays faithful to the
acoustics, which is the whole basis for detecting an error the model was never
trained on.

The same reasoning applies *within* the encoder, which is why there is a
second CTC head partway up.  Deep layers begin to know the text and quietly
correct what they hear; an early layer has not yet learned enough to do that,
so it is the more literal of the two.  Where the two heads disagree is where a
checker should look.

The target is IPA from ``quranic-phonemizer``, not Arabic script. A third of
the marks in the mushaf are not sounds, and madd length is deliberately not in
the inventory: ``a:`` is ``a:`` whether held two counts or six.  That is a
duration, and encoding it by repeating symbols is what taught a published
model to drop them, since CTC cannot emit two identical tokens in a row
without a blank between.  It belongs in a timing head, later.

The code is in ``train/ctc``, a file to each part; its ``__init__`` lists them.

Run:
    python train/train_ctc.py --data out/dataset --repo Haitam03/warsh-v3
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Everything other scripts and the tests take from here.
from ctc.audio import (GAP_SPLICE, GAPS_FILE, MAX_GAP, ClipStore,  # noqa: E402,F401
                       _stitch, _taper)
from ctc.batches import (CorpusDataset, LengthBucketSampler,  # noqa: E402,F401
                         _choose_cut, _scramble, collate, worker_init)
from ctc.checkpoints import Checkpoints, _model_card, _resume  # noqa: E402,F401
from ctc.clips import (PAUSE, SAMPLE_RATE, Clip, Vocab,  # noqa: E402,F401
                       read_examples)
from ctc.loss import (_ctc_loss, _frame_lengths, _ratio_lengths,  # noqa: E402,F401
                      ctc_per_clip, heard_lengths)
from ctc.memory import (BatchOutcome, fit_batch, has_gradient,  # noqa: E402,F401
                        split_rows)
from ctc.model import (CHECKPOINT_BELOW_GB, DEFAULT_MODEL,  # noqa: E402,F401
                       HEAD_PREFIXES, _attach_early_head, _encoder_layers,
                       _forget_capture, build_model, freeze_encoder,
                       head_and_encoder, wants_checkpointing)
from ctc.optim import (_autocast_dtype, _warn_if_unstable,  # noqa: E402,F401
                       build_optimizer, build_schedule)
from ctc.options import build_parser  # noqa: E402
from ctc.score import evaluate, per  # noqa: E402,F401


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser(__doc__).parse_args(argv)
    from ctc.trainer import Trainer

    return Trainer(args).run()


if __name__ == "__main__":
    sys.exit(main())
