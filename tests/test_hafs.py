import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))

import hafs  # noqa: E402
from teach import Heard, write_part  # noqa: E402

H = [["h", "a", "d", "a:"], ["ʔ", "i", "ð", "a:"]]
W = [["h", "a", "d", "ɛ:"], ["i", "ð", "a:"]]
CODE = {t: n + 1 for n, t in enumerate(["h", "a", "d", "a:", "ɛ:", "ʔ", "i",
                                        "ð", "|"])}


def test_words_written_as_warsh_are_found():
    assert hafs.written_as(H, W, "h a d ɛ: ʔ i ð a:".split()) == (
        [True, False], 0)
    assert hafs.written_as(H, W, "h a d a: i ð a:".split()) == (
        [False, True], 0)
    assert hafs.written_as(H, W, "h a d a: ʔ i d a:".split()) == (
        [False, False], 1)


def _guesses(label, at, frames=40):
    ids, probs = np.zeros((frames, 6), int), np.zeros((frames, 6))
    ids[:, 1:] = np.arange(20, 25)
    probs[:, 0] = 1
    for t, f in zip(label, at):
        ids[f, 0], probs[f, 0] = CODE[t], 0.9
    return ids, probs


def _read(ids, probs):
    names = {n: t for t, n in CODE.items()}
    top = ids[np.arange(len(ids)), probs.argmax(1)]
    return [names[t] for t in top if t]


def test_the_guesses_are_put_back_to_hafs():
    label = "h a d ɛ: ʔ i ð a: |".split()
    at = [2, 5, 8, 11, 15, 18, 21, 24, 30]
    ids, probs, when = hafs.put_back(*_guesses(label, at), at, H, W,
                                     [True, False], CODE)
    assert _read(ids, probs) == "h a d a: ʔ i ð a: |".split()
    assert when == at and np.allclose(probs.sum(1), 1, atol=0.11)


def test_a_sound_warsh_leaves_out_is_given_room():
    label = "h a d a: i ð a: |".split()
    at = [2, 5, 8, 11, 15, 18, 24, 30]
    ids, probs, when = hafs.put_back(*_guesses(label, at), at, H, W,
                                     [False, True], CODE)
    assert _read(ids, probs) == "h a d a: ʔ i ð a: |".split()
    assert len(when) == 9 and when == sorted(set(when))


def test_every_reciter_reads_the_tilted_ayat_and_none_kept_out():
    rows = [{"surah": 1, "ayah": a, "hafs": H, "warsh": W}
            for a in range(1, 7)]
    rows += [{"surah": 2, "ayah": a, "hafs": H, "warsh": H}
             for a in range(1, 41)]
    names = list(hafs.RECITERS)[:2]
    took = hafs.choose(rows, {(1, 3), (2, 4)}, 10, set(CODE), names=names)
    by = {n: {(r["surah"], r["ayah"]) for r in took if r["reciter"] == n}
          for n in names}
    one, two = by.values()
    assert len(one) == len(two) == 10 and len(took) == 20
    assert one & two == {(1, a) for a in (1, 2, 4, 5, 6)}
    assert (2, 4) not in one | two


def test_tilted_ayat_are_shared_out_when_there_are_enough():
    rows = [{"surah": s, "ayah": a, "hafs": H, "warsh": W if s == 1 else H}
            for s in (1, 2) for a in range(1, 21)]
    long = {"surah": 3, "ayah": 1, "hafs": H * 9, "warsh": W * 9}
    took = hafs.choose(rows + [long], set(), 8, set(CODE), longest=20,
                       names=["hafs-basfar", "hafs-ayyoub"], share=0.5)
    assert len(took) == 16 and sum(map(bool, map(hafs.tilted, took))) == 8
    assert len({(r["surah"], r["ayah"]) for r in took}) == 16
    assert {r["reciter"] for r in took} == {"hafs-basfar", "hafs-ayyoub"}


def test_guesses_of_two_folders_are_read_together(tmp_path):
    for n, name in enumerate(("one", "two")):
        write_part(tmp_path / name, [{
            "name": name, "ids": np.full((3 + n, 6), n, np.uint8),
            "probs": np.zeros((3 + n, 6), np.float16),
            "at": np.array([1], np.int16), "over": 0}])
    heard = Heard(tmp_path / "one", tmp_path / "two")
    assert "one" in heard and heard.guesses("two")[0].tolist() == [[1] * 6] * 4


def test_a_file_cut_short_is_asked_for_again(tmp_path, monkeypatch):
    import subprocess
    from pathlib import Path

    import hafs

    asked = []

    def run(command, input=None, **_):
        if command[0] == "ffmpeg":
            Path(command[-1]).write_bytes(b"flac")
            return subprocess.CompletedProcess(command, 0)
        said = ""
        for line in input.splitlines():
            if line.startswith("output"):
                to = line.split('"')[1]
                asked.append(Path(to).stem)
                Path(to).write_bytes(b"mp3")
                short = to.endswith("001002.mp3") and asked.count("001002") < 2
                said += f"{28 if short else 0} {to}\n"
        return subprocess.CompletedProcess(command, 0, stdout=said)

    monkeypatch.setattr(hafs.subprocess, "run", run)
    rows = [{"reciter": "hafs-husary", "surah": 1, "ayah": n}
            for n in (1, 2, 3)]
    hafs.download(rows, tmp_path, rest=0)
    assert asked == ["001001", "001002", "001003", "001002"]
    assert all((tmp_path / "hafs-husary" / f"00100{n}.flac").exists()
               for n in (1, 2, 3))
    hafs.download(rows, tmp_path, rest=0)          # and nothing twice
    assert len(asked) == 4
