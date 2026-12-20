"""Phoneme labels, from the reference text the aligner already chose.

The dataset's labels are Arabic script, which is the wrong target for an
acoustic model.  A third of the marks in it are not sounds at all -- stop
signs, rub' markers, the Warsh rounded hamza -- and the ones that are sounds
are spread across several spellings of the same thing.  ``quranic-phonemizer``
(MIT) turns a span of the Qur'an into IPA for a named riwayah, applying the
tajweed that changes which sound comes out: ikhfa as ``ŋ``, idgham's ghunna as
``ñ``, tafkheem as ``rˤ``, and Warsh's own taqlil as ``ɛ:``.

Two things it does that are worth the dependency on their own:

*It takes a span, not a sentence.*  ``analyse("55:1:3-55:2:7")`` phonemises
exactly those words, and applies pausal form at the end and ibtida at the
start.  Every segment in this corpus ends where a reciter actually stopped,
which is rarely a marked stop sign, so a pausal rule keyed to the mushaf's
signs would be wrong most of the time.  A span asks for the stop to be *here*.

*It knows the khilaf.*  57 permissible Warsh variants, each a named choice
rather than a silent default.

What it does not encode is madd length: ``a:`` is ``a:`` whether the reciter
held it two counts or six.  That is a duration, not an identity, and it
belongs in a separate head later rather than in the symbol inventory --
encoding it by repeating symbols is what taught one published model to drop
them, since CTC cannot emit two identical tokens without a blank between.

The joining problem
-------------------

The phonemiser carries its own copy of the Qur'an, numbered by a different
Warsh tradition from ours: it starts al-Fatiha at ``الحمد`` where we count the
basmala as 1:1, and merges ``الم`` with ``ذلك الكتاب`` where we keep them
apart.  Al-Baqarah is 285 verses to our 286.  So **ayah numbers cannot be used
to join the two**.

The word *sequences*, though, agree almost exactly -- 6116 of 6117 in
al-Baqarah.  So the join is made on words, by aligning the two skeletons once
per surah and keeping the map.  The leftovers are few and specific: the
basmala we count and they do not, a handful of words one side writes joined
(``وَمَالِيَ``) and the other apart, and a rare hamza spelling.
"""

from __future__ import annotations

import difflib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = ["SurahMap", "build_surah_map", "PhonemeIndex",
           "formula_phonemes", "ISTIADHA_PHONEMES", "BASMALA_PHONEMES",
           "BASMALA_JOINED",
           "CLOSING_PHONEMES", "phonemize_spans"]

#: Said before reciting and not part of the text, so the phonemiser has no span
#: for it.  Both are fixed, and both were read off the phonemiser rather than
#: written by hand: the basmala from 27:30, which contains it verbatim, and the
#: istiadha's words from 16:98 (``بالله من الشيطان الرجيم``) with ``أعوذ``
#: taken from the same hamza-ayn pattern as ``أعلم``.  Hand-writing them got
#: the shadda in ``الشيطان`` wrong -- ``ʃ ʃ`` as two tokens where this
#: inventory has one, ``ʃʃ`` -- which is exactly the distinction CTC needs kept.
ISTIADHA_PHONEMES = (
    "ʔ a ʕ u: ð u b i ll a: h i m i n a ʃʃ a j tˤ aˤ: n i rˤrˤ a ʒ i: m"
)
BASMALA_PHONEMES = (
    "b i s m i ll a: h i rˤrˤ a ħ m a: n i rˤrˤ a ħ i: m"
)
#: The same, read on into the verse instead of stopped on. ``ar-rahim`` is
#: majrur, so its kasra is sounded when the reciter does not stop -- the only
#: difference between a basmala he paused after and one he joined. Which of
#: the two a clip gets is annotated, not inferred: the judging pass recorded
#: both whether the basmala was recited and whether a stop followed it.
BASMALA_JOINED = BASMALA_PHONEMES + " i"
#: Said after finishing, and likewise absent from the text.  Read off 3:95 for
#: ``صدق الله`` -- note ``lˤlˤ aˤ:``, the heavy lam of the divine name after a
#: fatha -- and off the close of ayat al-kursi for ``العظيم`` at a stop.
CLOSING_PHONEMES = "sˤ a d a q a lˤlˤ aˤ: h u l ʕ a ðˤ i: m"

#: Formula segments carry the formula as their label, so they are matched on
#: it.  Normalised to bare letters first, since the corpus writes the basmala
#: in Warsh orthography and the istiadha in plain spelling.
_FORMULA_PHONEMES = {
    "بسم الله الرحمن الرحيم": BASMALA_PHONEMES,
    "اعوذ بالله من الشيطان الرجيم": ISTIADHA_PHONEMES,
    "صدق الله العظيم": CLOSING_PHONEMES,
}


def formula_phonemes(label: str) -> Optional[str]:
    """Phonemes for a segment whose label is an opening formula, else None.

    Only a whole formula is recognised. Around twenty segments in the corpus
    hold a fragment of one -- a reciter cut mid-basmala -- and a fragment
    cannot be matched to a fixed string without guessing where it was cut.
    """
    if not label:
        return None
    from warshlab import text as T

    key = " ".join(T.words(T.to_skeleton(label)))
    return _FORMULA_PHONEMES.get(key)


def _skeleton(word: str) -> str:
    from warshlab import text as T

    return T.to_skeleton(word)


@dataclass
class SurahMap:
    """How our word indices line up with the phonemiser's word references."""

    surah: int
    #: ``refs[i]`` is the phonemiser's ``"s:a:w"`` for our word ``i``, or None
    #: where we have a word it does not (the basmala, a different word split).
    refs: List[Optional[str]]
    #: Per-word phonemes in *continuous* form, for inspection and for the
    #: concatenation case.  The authoritative label for a segment comes from a
    #: span query, which also applies the stop.
    words: List[str]

    @property
    def coverage(self) -> float:
        return sum(1 for r in self.refs if r) / len(self.refs) if self.refs else 0.0

    def span(self, start: Optional[int], end: Optional[int]) -> Optional[str]:
        """The phonemiser span query for our word range, or None if unmapped.

        A missing bound is rejected rather than defaulted. ``refs[None:None]``
        is the whole surah in Python, so a segment with no reference range --
        an opening formula, or one the aligner placed nowhere -- would quietly
        be labelled with every word of its surah.
        """
        if start is None or end is None or end <= start:
            return None
        if start >= len(self.refs) or end > len(self.refs):
            return None

        # Both ends must be mapped, or the span silently covers less audio
        # than the clip does.  A gap *inside* the range is harmless -- the
        # span brackets it, and their text holds the same words, merely
        # written joined where ours writes them apart.  A gap at an end is
        # not: the range contracts to the first word that could be mapped,
        # and the label then describes part of the clip.  Measured, this had
        # a basmala segment joined to the verse after it come out labelled
        # with the verse alone, six seconds of recitation unaccounted for.
        if not self.refs[start] or not self.refs[end - 1]:
            return None

        mapped = [r for r in self.refs[start:end] if r]
        if not mapped:
            return None
        return f"{mapped[0]}-{mapped[-1]}" if len(mapped) > 1 else mapped[0]


def _phonemizer_words(phonemizer, surah: int) -> List[Tuple[str, str]]:
    """Every word of a surah as ``(ref, text)``, in order."""
    out: List[Tuple[str, str]] = []
    ayah = 1
    while True:
        try:
            result = phonemizer.analyse(f"{surah}:{ayah}")
        except Exception:
            break
        for word in result.words:
            out.append((word.ref, word.text))
        ayah += 1
        if ayah > 300:                       # no surah is longer
            break
    return out


def build_surah_map(phonemizer, surah, our_words: Sequence[str]) -> SurahMap:
    """Align our word list to the phonemiser's and keep the correspondence.

    ``difflib`` rather than this package's own aligner: the two sequences are
    the same text in the same order, differing in a handful of places, so the
    problem is a diff and not a search.  The aligner exists for the hard case
    of placing a noisy transcript inside a surah, which this is not.
    """
    theirs = _phonemizer_words(phonemizer, surah if isinstance(surah, int) else surah)
    ours_skel = [_skeleton(w) for w in our_words]
    theirs_skel = [_skeleton(t) for _, t in theirs]

    refs: List[Optional[str]] = [None] * len(our_words)
    matcher = difflib.SequenceMatcher(a=ours_skel, b=theirs_skel, autojunk=False)
    for ours_i, theirs_i, size in matcher.get_matching_blocks():
        for k in range(size):
            refs[ours_i + k] = theirs[theirs_i + k][0]

    return SurahMap(surah=surah if isinstance(surah, int) else 0, refs=refs,
                    words=[t for _, t in theirs])


@dataclass
class PhonemeIndex:
    """Surah maps plus a cache of span queries, built once and reused."""

    riwayah: str = "warsh"
    maps: Dict[int, SurahMap] = None
    _cache: Dict[str, str] = None

    def __post_init__(self) -> None:
        self.maps = self.maps or {}
        self._cache = self._cache or {}
        self._phonemizer = None

    @property
    def phonemizer(self):
        if self._phonemizer is None:
            import quranic_phonemizer as qp

            self._phonemizer = qp.Phonemizer(riwayah=self.riwayah)
        return self._phonemizer

    def build(self, text, surahs: Optional[Sequence[int]] = None,
              on_each=None) -> "PhonemeIndex":
        """Map every surah of ``text`` (a warshdata.quran reference index)."""
        numbers = list(surahs) if surahs else sorted(text.surahs)
        for n in numbers:
            self.maps[n] = build_surah_map(self.phonemizer, n, text[n].raw_words)
            if on_each is not None:
                on_each(n, self.maps[n])
        return self

    def phonemes(self, surah: Optional[int], start: Optional[int],
                 end: Optional[int]) -> Optional[str]:
        """Phonemes for our word range, with the stop applied at ``end``.

        Returns None when the range maps to nothing -- a span made only of the
        basmala, say, which the phonemiser's text does not contain.
        """
        if surah is None:
            return None
        smap = self.maps.get(surah)
        if smap is None:
            return None
        span = smap.span(start, end)
        if span is None:
            return None
        if span in self._cache:
            return self._cache[span]

        import collections

        try:
            result = self.phonemizer.analyse(span)
        except Exception:
            self._cache[span] = ""
            return None
        by_word = collections.defaultdict(list)
        for sound in result.sounds:
            by_word[sound.word_id.value].append(sound.token)
        tokens = [t for w in result.words for t in by_word[w.id.value]]
        out = " ".join(tokens)
        self._cache[span] = out
        return out or None

    def prime(self, mapping: Dict[str, str]) -> "PhonemeIndex":
        """Seed the span cache from a parallel run, so lookups never block."""
        self._cache.update(mapping)
        return self

    def spans_for(self, surah, start, end) -> Optional[str]:
        smap = self.maps.get(surah) if surah is not None else None
        return smap.span(start, end) if smap else None

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "riwayah": self.riwayah,
            "maps": {str(n): {"refs": m.refs, "words": m.words}
                     for n, m in self.maps.items()},
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "PhonemeIndex":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        index = cls(riwayah=payload.get("riwayah", "warsh"))
        for n, m in payload["maps"].items():
            index.maps[int(n)] = SurahMap(surah=int(n), refs=m["refs"],
                                          words=m["words"])
        return index

def _phonemize_one(args):
    """Worker body: one span, in a process that keeps its own phonemiser.

    The phonemiser loads a corpus and a rule set on first use, so it is held
    in a module global rather than rebuilt per span -- a process pool that
    reconstructed it each time would spend all its time on that.
    """
    global _WORKER
    riwayah, span = args
    try:
        phonemizer = _WORKER
    except NameError:
        phonemizer = None
    if phonemizer is None or phonemizer.riwayah != riwayah:
        import quranic_phonemizer as qp

        phonemizer = _WORKER = qp.Phonemizer(riwayah=riwayah)

    import collections

    try:
        result = phonemizer.analyse(span)
    except Exception:
        return span, ""
    by_word = collections.defaultdict(list)
    for sound in result.sounds:
        by_word[sound.word_id.value].append(sound.token)
    return span, " ".join(t for w in result.words for t in by_word[w.id.value])


_WORKER = None


def phonemize_spans(spans, riwayah: str = "warsh", workers: int = 8,
                    on_progress=None) -> Dict[str, str]:
    """Phonemise many spans at once, in parallel, de-duplicated.

    The corpus is fifteen reciters reading the same text, so the same word
    range recurs across them: 128,964 segments resolve to 27,527 distinct
    spans.  De-duplicating before the work is a larger saving than the
    parallelism is.
    """
    import concurrent.futures as futures

    unique = sorted({s for s in spans if s})
    out: Dict[str, str] = {}
    if not unique:
        return out

    if workers <= 1:
        for n, span in enumerate(unique, 1):
            key, value = _phonemize_one((riwayah, span))
            out[key] = value
            if on_progress is not None:
                on_progress(n, len(unique))
        return out

    with futures.ProcessPoolExecutor(max_workers=workers) as pool:
        work = [(riwayah, s) for s in unique]
        for n, (key, value) in enumerate(
                pool.map(_phonemize_one, work, chunksize=32), 1):
            out[key] = value
            if on_progress is not None:
                on_progress(n, len(unique))
    return out
