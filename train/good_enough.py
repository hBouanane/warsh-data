"""Did a trial go well enough to spend the night on? Exit code 0 if so.

    python train/good_enough.py out/trial/last/metrics.json --per 0.28 --listens 0.5
"""

import argparse
import json
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics")
    parser.add_argument("--per", type=float, default=0.28,
                        help="most of the sounds that may be wrong")
    parser.add_argument("--listens", type=float, default=0.5,
                        help="least of the exchanged sounds to be written")
    args = parser.parse_args(argv)
    try:
        scores = json.loads(Path(args.metrics).read_text())["scores"]
        good = (scores["per"] <= args.per
                and scores["listens"] >= args.listens)
    except (OSError, ValueError, KeyError) as exc:
        print(f"no scores to judge by: {exc!r}")
        return 1
    print(f"trial: per {scores['per']:.3f} (at most {args.per}), listens "
          f"{scores['listens']:.3f} (at least {args.listens}): "
          + ("good enough" if good else "NOT good enough"))
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())
