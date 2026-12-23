"""Did a trial go well enough to spend the night on? Exit code 0 if so.

    python train/good_enough.py out/trial/last/metrics.json --per 0.12
"""

import argparse
import json
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics")
    parser.add_argument("--per", type=float, default=0.12,
                        help="most of the sounds that may be wrong")
    args = parser.parse_args(argv)
    try:
        scores = json.loads(Path(args.metrics).read_text())["scores"]
        good = scores["per"] <= args.per
    except (OSError, ValueError, KeyError) as exc:
        print(f"no scores to judge by: {exc!r}")
        return 1
    print(f"trial: per {scores['per']:.3f} (at most {args.per}): "
          + ("good enough" if good else "NOT good enough"))
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())
