"""Record from the microphone and run a checkpoint on it.

The quickest honest test of a training run: say something into the machine
and read back what the model heard.

    python train/listen.py                       # 12 seconds, best checkpoint
    python train/listen.py --seconds 20
    python train/listen.py --ref 112:1-112:4     # and score it against the text

With ``--ref`` the transcript is lined up against the phonemes the text calls
for, which is the whole error detector in miniature. Without one you get the
transcript alone -- all anyone can say about audio whose text was not named.

Recording goes through ffmpeg rather than a Python audio package, because
ffmpeg is already a dependency of the augmentation and one fewer wheel to
install is one fewer thing to break on a machine that is only being borrowed
to listen to a model.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import predict  # noqa: E402
from train_ctc import SAMPLE_RATE  # noqa: E402

#: The model to reach for when none is named: the published best, not a local
#: path, so this works on a machine that has never trained anything.
DEFAULT_MODEL = "Haitam03/warsh-ctc-v2"


def _decode(raw: bytes) -> str:
    """ffmpeg's own bytes, in the encoding Windows actually gave them.

    A name decoded wrongly is a name ffmpeg will not match, and recording
    then fails with a device-not-found that reads like a missing microphone.
    Subprocess arguments go out as UTF-16 on Windows, so a correctly decoded
    name round-trips unchanged.

    UTF-8 is tried first and strictly, because the single-byte codepages
    cannot fail: cp1252 maps almost every byte to something, so offering it
    first means it always wins and silently turns "Reseau" into "RÃ©seau" --
    which is how this was wrong the first time. Valid UTF-8 is a strong
    enough signal to trust; only when the strict decode raises is the
    machine's own codepage the better guess.
    """
    import locale

    for encoding in ("utf-8", locale.getpreferredencoding(False), "mbcs"):
        try:
            return raw.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue
    return raw.decode("utf-8", errors="replace")


def microphones() -> List[str]:
    """Every capture device ffmpeg can see, in its own words.

    The names are taken verbatim from ffmpeg and handed back to it verbatim.
    They are localised -- a French Windows calls the array "Reseau de
    microphones" -- so anything that tried to recognise them by name would
    work on one machine and not the next.
    """
    probe = subprocess.run(
        ["ffmpeg", "-hide_banner", "-list_devices", "true", "-f", "dshow",
         "-i", "dummy"],
        capture_output=True)
    found = []
    for line in _decode(probe.stderr).splitlines():
        if "(audio)" not in line:
            continue
        name = re.search(r'"([^"]+)"', line)
        if name:
            found.append(name.group(1))
    return found


def record(path: Path, seconds: float, device: Optional[str] = None) -> Path:
    """Capture mono 16 kHz audio, the rate the feature extractor expects."""
    if device is None:
        available = microphones()
        if not available:
            raise SystemExit(
                "no microphone found. `ffmpeg -list_devices true -f dshow "
                "-i dummy` shows what ffmpeg can see; pass one with --device.")
        device = available[0]

    print(f"recording {seconds:g}s from {device!r} -- recite now", flush=True)
    done = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-f", "dshow", "-i", f"audio={device}",
         "-t", str(seconds),
         "-ar", str(SAMPLE_RATE), "-ac", "1", str(path)],
        capture_output=True)
    if done.returncode != 0 or not path.exists():
        raise SystemExit(f"recording failed:\n{_decode(done.stderr).strip()}")
    print(f"recorded {path}", flush=True)
    return path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"checkpoint directory or Hub repo id "
                             f"(default: {DEFAULT_MODEL})")
    parser.add_argument("--seconds", type=float, default=12.0,
                        help="how long to record (default: 12)")
    parser.add_argument("--ref", help="the span it should be, e.g. 112:1-112:4")
    parser.add_argument("--device", help="microphone name, if not the first")
    parser.add_argument("--keep", metavar="PATH",
                        help="where to leave the recording, to try it again "
                             "against another checkpoint without re-reciting")
    parser.add_argument("--list-devices", action="store_true",
                        help="print the microphones ffmpeg can see and stop")
    args = parser.parse_args(argv)
    predict._printable_output()

    if args.list_devices:
        for name in microphones():
            print(name)
        return 0

    if args.keep:
        wav = Path(args.keep)
        wav.parent.mkdir(parents=True, exist_ok=True)
        record(wav, args.seconds, args.device)
        return predict.main(["--model", args.model, "--audio", str(wav)]
                            + (["--ref", args.ref] if args.ref else []))

    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "voice.wav"
        record(wav, args.seconds, args.device)
        return predict.main(["--model", args.model, "--audio", str(wav)]
                            + (["--ref", args.ref] if args.ref else []))


if __name__ == "__main__":
    sys.exit(main())
