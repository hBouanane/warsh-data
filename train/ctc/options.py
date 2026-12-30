"""Every option of a training run."""

from __future__ import annotations

import argparse

from .model import DEFAULT_MODEL


def build_parser(description: str = "") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data", default="out/dataset",
                        help="directory holding train/val/test.jsonl and vocab.json")
    parser.add_argument("--repo", default="Haitam03/warsh-v3")
    parser.add_argument("--local", help="pulled shards, to avoid the network")
    parser.add_argument("--sources", metavar="DIR",
                        help="source recordings as 16 kHz flac, laid out as "
                             "<reciter>/<name>.flac. A joined clip is then cut "
                             "from the recording as one span, with the pause "
                             "the reciter took, instead of being assembled "
                             "from the stored pieces")
    parser.add_argument("--spans", metavar="PATH", default="out/spans.jsonl",
                        help="where each segment sits in its recording "
                             "(default: out/spans.jsonl); needed with --sources")
    parser.add_argument("--gaps", metavar="PATH", default="out/gaps.json",
                        help="measured pause lengths per reciter, for the "
                             "joins that cannot be cut from the recording")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", default="out/model")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--cut-repeats", type=int, default=1,
                        help="copies of each cut clip per epoch, each pinned "
                             "to a different stored word end. Default 1, one "
                             "cut point a clip an epoch")
    parser.add_argument("--freeze-encoder-steps", type=int, default=0,
                        help="hold everything but the output layers still for "
                             "this many steps, so the reinitialised head is "
                             "fitted before the pretrained features are "
                             "allowed to move. 0 trains everything from the "
                             "first step")
    parser.add_argument("--finetune-lr", type=float, default=None,
                        help="the rate for every weight once the encoder is "
                             "released. Lower than --lr, which applies to the "
                             "head alone while it is frozen. Default: --lr")
    parser.add_argument("--detect-from", type=int, default=0,
                        help="step at which to start comparing what the model "
                             "hears against the label's length. 0 is off. "
                             "Early on a CTC emits almost nothing, so it "
                             "cannot hear more than the label holds and the "
                             "check is silent rather than wrong -- but there "
                             "is no sense paying for it")
    parser.add_argument("--detect-extra", type=int, default=4,
                        help="tokens heard beyond the label before a clip is "
                             "written to the suspect list")
    parser.add_argument("--detect-mask-extra", type=int, default=8,
                        help="tokens heard beyond the label before the clip "
                             "is also dropped from the loss. Wider than "
                             "--detect-extra: recording a clip wrongly costs "
                             "a line in a file, dropping one costs the data")
    parser.add_argument("--suspects", metavar="PATH",
                        help="where to write the clips whose label looks "
                             "shorter than their audio (default: alongside "
                             "--out)")
    parser.add_argument("--release-warmup", type=int, default=200,
                        help="warmup after the encoder is released. A frozen "
                             "parameter holds no Adam moments, so its first "
                             "step lands at nearly the full rate whatever the "
                             "gradient")
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-seconds", type=float, default=30.0,
                        help="leave out clips longer than this")
    parser.add_argument("--max-batch-seconds", type=float, default=0.0,
                        help="cap a batch's padded audio (clips x longest) "
                             "as well as its count, so long clips come fewer "
                             "at a time; 0 for a fixed count")
    parser.add_argument("--scramble", type=float, default=0.20,
                        help="share of clips whose order is scrambled")
    parser.add_argument("--early-head-layer", type=int, default=8,
                        help="0 disables the early CTC head")
    parser.add_argument("--early-head-weight", type=float, default=0.3)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--grad-checkpointing",
                        action=argparse.BooleanOptionalAction, default=None,
                        help="trade compute for memory; on by default for a "
                             "card under 40 GB")
    parser.add_argument("--precision", default="auto",
                        choices=("auto", "fp32", "fp16", "bf16"),
                        help="auto picks bf16 where native, else fp16; fp32 "
                             "is the fallback when the nan count is high")
    parser.add_argument("--add-adapter", action="store_true",
                        help="halve the frame rate with a fresh adapter; "
                             "costs stability in fp16")
    parser.add_argument("--adam8bit", action="store_true",
                        help="8-bit AdamW; ~3.4 GB less state on a 580M model")
    parser.add_argument("--freeze-feature-encoder", action="store_true",
                        help="do not fine-tune the convolutional front end")
    parser.add_argument("--wandb", metavar="PROJECT",
                        help="log to Weights & Biases under this project")
    parser.add_argument("--run-name", help="name for the wandb run")
    parser.add_argument("--sort-by-length", action="store_true", default=True,
                        help="batch similar lengths together, capping peak memory")
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--eval-clips", type=int, default=2000,
                        help="clips per validation pass (default: 2000). Was "
                             "400, which is too few to tell a real change from "
                             "noise: at a phone error around 1%%, 400 clips of "
                             "roughly 60 phonemes hold a few hundred errors, "
                             "and the run would chase their sampling noise")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--limit", type=int, default=0,
                        help="use only N training clips, for a smoke test")
    parser.add_argument("--keep", type=int, default=3,
                        help="how many best checkpoints to keep (default: 3)")
    parser.add_argument("--push", metavar="REPO",
                        help="publish the best checkpoint to this HF model repo")
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--max-oom", type=int, default=50,
                        help="give up after this many clips too long to fit "
                             "even one at a time (default: 50)")
    parser.add_argument("--resume", nargs="?", const="auto", default=None,
                        help="resume from a checkpoint; bare --resume finds "
                             "the latest in --out")
    return parser
