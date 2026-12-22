"""Write the prompts to be read aloud: the first set, and then the second.

    python train/make_prompts.py --out out/errorset/prompts.json
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import beginner  # noqa: E402
import drills  # noqa: E402
from forms import _analyse, word_forms  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="out/errorset/prompts.json")
    args = parser.parse_args()
    import quranic_phonemizer as qp

    warsh, hafs = qp.Phonemizer(riwayah="warsh"), qp.Phonemizer(riwayah="hafs")
    cache = {}

    def words(ref):
        if ref not in cache:
            cache[ref] = word_forms(warsh, ref)
        return cache[ref]

    def as_hafs(ws):
        """``(text, sounds)`` of each word in Hafs, by the same matching."""
        said = beginner.hafs_forms(hafs, ws, reach=2)
        s, a = (int(x) for x in ws[0]["ref"].split(":")[:2])
        text = {}
        for ayah in range(max(1, a - 2), a + 3):
            try:
                for _, t, p in _analyse(hafs, f"{s}:{ayah}"):
                    text.setdefault(p, t)
            except ValueError:
                break
        return [(text[" ".join(f[0])], f[0]) if f and " ".join(f[0]) in text
                else None for f in said]

    first = drills.build(words)
    pool = [(s, a) for s in range(18, 115) for a in range(1, 60)]
    second = drills.build(words, seed=11, todo=drills.MORE, ayat=pool,
                          skip={d["ref"] for d in first}, hafs=as_hafs)
    for d in second:
        d["blind"] = True
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(first + second, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(len(first), "+", len(second), "of", len(drills.MORE))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
