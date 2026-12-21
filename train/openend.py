"""Clips that stop in the middle of a phrase.

Every clip in the corpus ends at a waqf, because that is where the segmenter
cut. So the model has never heard audio that stops anywhere else -- and a
mid-phrase stop is what every streaming window is. Sliding a window over a
recording puts the model out of distribution at the edge of every window,
which no amount of window tuning repairs.

These clips are the repair: the same audio, cut at a chosen sound, labelled
with what was said up to that sound and with no stop token at the end.

Three things make this safe to do, and each one was nearly a trap.

**Forced alignment, not the model's transcript.** The label is known; only
its timing is inferred. Cutting where the model *says* a word was would be
pseudo-labelling, and its mistakes would compound into the next model.

**The cut goes at a sound, not at a word.** My first version cut at word
boundaries, which breaks on full idgham -- the final n of one word is
absorbed into the next word's geminate, so the seam falls inside a single
long consonant. Cutting at a phoneme boundary instead makes the problem
disappear, because a geminate is already one token in this inventory
(``rˤrˤ``, ``ll``, ``ʃʃ``), kept that way so CTC cannot collapse it. There
is nothing to split.

**The prefix of a label is already in continuous form.** A span query
applies the pausal form only at its end, so every token before the last
word is the connected reading -- the tanween sounded, the assimilation
made. Truncating the token list is therefore enough; nothing needs
re-phonemising. The one rule is to stay clear of the final word, whose
ending is pausal and would be a lie in the middle of a phrase.
"""

from __future__ import annotations

import functools
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_ctc import SAMPLE_RATE, Vocab  # noqa: E402
from warshdata.augment import SILENCE_FLOOR  # noqa: E402

PAUSE = "|"

VOWELS = {"a", "i", "u", "a:", "i:", "u:", "aˤ:", "ɛ:"}

IGNORED = VOWELS | {"Q"}
"""Not letters, for the purpose of asking whether a letter went missing.

``Q`` is the qalqala release and exists only at a stop: `al-hamdu` read alone
ends `... d Q`, and in the middle of a phrase it is `... d u`. Comparing it
as a consonant made every qalqala letter look like a changed ending.
"""

ANTICIPATES = {
    "ikhfaa", "ikhfaa_shafawi", "iqlab",
    "idgham_bi_ghunnah", "idgham_bila_ghunnah", "idgham_shafawi",
    "idgham_mutamathilayn", "idgham_mutaqaribayn",
    "idgham_mutajanisayn_kamil", "idgham_mutajanisayn_naqis",
}
"""Rules whose sound is shaped by a letter that has not been said yet.

The phonemiser's own summaries are the test. Ikhfa is "hidden as a hum held
at the following letter's place" -- the hum is velar before a qaf because the
tongue is already where the qaf will be. Iqlab "becomes a hummed meem before
baa". Every idgham merges into the letter after it. In all of them the
retained audio carries the articulation of a word that is about to be cut
away, which is what makes the clip end on something audibly unfinished.

Not here, and deliberately: tafkheem and tarqeeq, which are properties of the
letter and its own vowel; the madds, where only the *length* depends on what
follows and the length is wholly inside the retained audio; lam shamsiyyah,
which happens inside a word; and the waqf rules, which only apply at a stop.
Checking "does this word end differently than it would alone" instead refused
31% of word ends, most of them for a heavy or light raa -- a difference that
is entirely in the audio we keep.
"""


_PLAIN = {"rˤ": "r", "rˤrˤ": "rr", "lˤ": "l", "lˤlˤ": "ll",
          "ñ": "n", "ŋ": "n", "m̃": "m", "w̃": "w", "j̃": "j"}
"""Heaviness and nasal place folded away before comparing.

Tafkheem and tarqeeq decide whether a raa or a laam is said heavy or light,
and they are properties of the letter and its own vowel -- the whole of it is
in the audio being kept. An earlier version compared the sounds as they came
and refused 31% of word ends, most for a raa that is heavy in context and
light alone.
"""


@functools.lru_cache(maxsize=4)
def _phonemizer(riwayah: str):
    """One phonemiser per riwayah, built once.

    Building it is most of the cost of using it: reading a word takes 6 ms
    and constructing the object around it took 400. A version of this that
    constructed one per call made a single clip cost five seconds, which
    looked like the lookup being too slow to run over the corpus at all.
    """
    from quranic_phonemizer import Phonemizer

    return Phonemizer(riwayah=riwayah)


@functools.lru_cache(maxsize=200_000)
def _alone(riwayah: str, ref: str) -> tuple:
    """One word read by itself, where a span query applies the pausal form.

    Cached by word: the question is asked of every word end of every clip,
    and the corpus says the same words many thousands of times.
    """
    try:
        return tuple(_phonemizer(riwayah).analyse(ref).phonemes())
    except Exception:
        return ()


def _keeps_its_letters(riwayah: str, ref: str,
                       in_context: Sequence[str]) -> bool:
    """Whether the word ends as it would if read alone.

    The question a merged boundary raises is what the word gave up. Reading it
    alone answers that without going near the orthography -- a span query of
    one word applies the pausal form at its end, which is the reading a person
    stopping there would use:

        hudan      in context  h u d a      alone  h u d ɛ:
        min        in context  m̃ i          alone  m i n

    `hudan` keeps both its consonants and differs only in the final vowel,
    which is the tanween it would drop at a stop in any case. `min` has lost
    its n into the next word, and `min` at a stop is `min`, never `mi` -- so
    its label would describe a word nobody says.

    A lost consonant is not the only way the next word reaches back, though.
    Ikhfa leaves the noon in place but moves it: before a qaf it is ``ŋ``,
    velar, shaped by a consonant that has not been said yet. Iqlab turns it
    into ``m``. The count is unchanged and the boundary is still spoken into
    the word being removed, so the final consonant's identity is checked too.

    How many consonants, not which ones. Comparing identities refused a word
    ending in taa marbuta -- ``as-salata`` is ``... t a`` read on and ``... h``
    stopped on, the same letter said two ways, and the pausal rule looked like
    a missing one. The identity question is already answered by ANTICIPATES,
    which names the rules that reach into the next word; what is left for this
    check is whether a letter is simply gone.

    A leading prosthetic hamza is discounted. It falls silent when the word is
    joined to what came before -- ``allah`` is ``lˤlˤ aˤ: h i`` in context
    against ``ʔ a lˤlˤ aˤ: h`` alone -- and counting it refused a fifth of all
    word ends.

    Written against the orthography first, and that failed: this text writes
    an assimilating tanween as a single inverted damma (U+0657) rather than
    any tanween mark, so looking for one found nothing.
    """
    alone = _alone(riwayah, ref)
    if not alone:
        return False
    want = [_PLAIN.get(t, t) for t in alone if t not in IGNORED]
    got = [_PLAIN.get(t, t) for t in in_context if t not in IGNORED]
    if not want or not got:
        return False
    if want[0] == "ʔ" and got[0] != "ʔ":
        want = want[1:]
    return len(got) >= len(want)

MARGIN = -0.10
"""Where to cut, relative to the next sound's aligned start, in seconds.

Negative: the seam goes *before* that start, because a CTC peak sits late and
the aligned start is already past the real onset.

This was first measured with the model as judge -- scoring 20 word-end cuts
by whether it still read the last labelled sound -- and that measurement said
+80 ms. It was wrong, and wrong in an instructive way: the model's weakness
is dropping sounds at the end of audio, so feeding it more of the *next*
sound compensated for the weakness and scored well. A number that pleases the
model and offends the ear. Listening to four takes per clip at -100, -60, -30
and 0 ms, -100 was clean on all six and +80 audibly carried the next word's
hamza.

The lesson generalises past this constant: the model cannot be the judge of
anything its own known failure would flatter.
"""

TAIL = (0.25, 0.9)
"""Seconds of silence left after the seam.

A file that simply stops is not what stopping sounds like: when somebody
breaks off mid-phrase the microphone keeps running.

At SILENCE_FLOOR, the same level as every other silence in the clip. It was
briefly the clip's own measured room tone, which is louder, and that was the
mistake: tone that appears only after the cut *is* the cue -- the model would
learn that hiss means the audio stopped. Any silence this pipeline adds has to
be indistinguishable from the silence already around it, and a clip that
should sound like a real room gets that from augmentation, over all of it.

Adding it is not cosmetic: silence after the sound makes the clip a person
stopping, and the label then carries a stop -- after a word that kept its
vowel, which is the learner's mistake the corpus contains no other example of.
See cut_at.
"""

FADE = 0.005
"""Seconds of fade at the seam.

Without it every clip ends mid-cycle at a tenth of full scale or more, which
is a step discontinuity and an audible click. A model offered a click at the
end of every open clip would learn the click, not the speech -- the cheapest
possible cue, and one that exists nowhere in real audio. Five milliseconds is
below the scale of any phoneme, so it removes the step without shortening
anything that was said.
"""

#: A plosive's closure is a natural seam: there is a real silence in the
#: signal before the burst, so a cut landing a frame early or late falls in
#: a gap rather than through a sound.
PLOSIVES = {"b", "bb", "t", "tt", "d", "dd", "k", "kk", "q", "qq",
            "tˤ", "tˤtˤ", "dˤ", "dˤdˤ", "ʔ"}

#: Long vowels, where a cut truncates a madd. Harmless for the label -- the
#: inventory does not record madd length, so ``a:`` is ``a:`` at two counts
#: or six -- but it does leave a vowel audibly shorter than the reciter made
#: it, so these are not preferred.
LONG = {"a:", "i:", "u:", "aˤ:", "ɛ:"}


def log_probs(model, extractor, wave: np.ndarray, device: str = "cpu"):
    """``(log_probs, seconds_per_frame)`` for one clip.

    The frame rate is measured, not assumed: this encoder stacks features and
    then strides, and the product of the two is easy to get wrong by a factor
    of two. The clip's own length divided by the frames it produced cannot be.
    """
    import torch

    features = extractor([wave], sampling_rate=SAMPLE_RATE, return_tensors="pt")
    features = {k: v.to(device) for k, v in features.items()}
    with torch.no_grad():
        logits = model(**features).logits[0]
        logp = torch.log_softmax(logits.float(), dim=-1).cpu().numpy()
    return logp, (wave.size / SAMPLE_RATE) / max(len(logp), 1)


def log_probs_batch(model, extractor, waves: Sequence[np.ndarray],
                    device: str = "cpu"):
    """``[(log_probs, seconds_per_frame)]`` for several clips at once.

    Whether this is faster depends on the card, and on a small one it is not.
    Measured on a 4 GB Quadro T2000 with this model, against one clip at a
    time in fp32:

        one at a time   1,010 ms a clip
        batch of 4      1,622 ms
        batch of 8      1,631 ms
        batch of 16     1,890 ms

    A 580M-parameter encoder saturates that card with a single clip, so a
    batch only adds the cost of padding every clip to the longest in it, and
    attention is quadratic in length. Written for a card with headroom; on a
    small one, call log_probs and accept the rate.

    Each clip's own frame count comes from the model's own downsampling
    arithmetic, so no clip is aligned against another's padding.
    """
    import torch

    features = extractor([np.asarray(w, dtype=np.float32) for w in waves],
                         sampling_rate=SAMPLE_RATE, return_tensors="pt",
                         padding=True)
    moved = {k: v.to(device) for k, v in features.items()}
    with torch.no_grad():
        if device != "cpu":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(**moved).logits
        else:
            logits = model(**moved).logits
        logp = torch.log_softmax(logits.float(), dim=-1).cpu().numpy()

    mask = features.get("attention_mask")
    if mask is not None:
        kept = model._get_feat_extract_output_lengths(
            mask.sum(-1)).cpu().numpy().tolist()
    else:
        kept = [logp.shape[1]] * len(waves)

    out = []
    for i, wave in enumerate(waves):
        frames = max(1, min(int(kept[i]), logp.shape[1]))
        out.append((logp[i, :frames],
                    (wave.size / SAMPLE_RATE) / frames))
    return out


def forced_align(logp: np.ndarray, ids: Sequence[int],
                 blank: int = 0) -> List[Tuple[int, int]]:
    """Frames each label token owns, by Viterbi over the CTC label graph.

    The graph is the label with a blank between every pair and at both ends;
    a path may stay where it is, step on by one, or skip a blank to reach the
    next token when that token differs from the one before it. The best path
    through it is the alignment, and it is the *label's* alignment rather than
    the model's opinion of what was said.

    Returns ``(first_frame, last_frame)`` per token, both inclusive. An empty
    list if the clip has fewer frames than the label needs.
    """
    if not len(ids):
        return []
    ext = [blank]
    for token in ids:
        ext += [int(token), blank]
    frames, states = len(logp), len(ext)
    if frames < states // 2:
        return []

    neg = -1e30
    score = np.full((frames, states), neg, dtype=np.float64)
    back = np.zeros((frames, states), dtype=np.int8)
    score[0, 0] = logp[0, ext[0]]
    if states > 1:
        score[0, 1] = logp[0, ext[1]]

    for t in range(1, frames):
        stay = score[t - 1]
        step = np.concatenate(([neg], score[t - 1, :-1]))
        # A skip may only land on a non-blank whose predecessor token differs:
        # two of the same phoneme in a row need the blank between them, which
        # is the rule that keeps a geminate from collapsing.
        skip = np.full(states, neg)
        for s in range(2, states):
            if ext[s] != blank and ext[s] != ext[s - 2]:
                skip[s] = score[t - 1, s - 2]
        best = np.vstack([stay, step, skip])
        choice = best.argmax(axis=0)
        score[t] = best[choice, np.arange(states)] + logp[t, ext]
        back[t] = choice

    state = states - 1 if score[-1, states - 1] >= score[-1, states - 2] \
        else states - 2
    walk = [0] * frames
    for t in range(frames - 1, -1, -1):
        walk[t] = state
        state -= int(back[t, state])

    out: List[Tuple[int, int]] = []
    for i in range(len(ids)):
        s = 2 * i + 1
        owned = [t for t in range(frames) if walk[t] == s]
        if not owned:
            # The path never dwelt on it; place it where the walk passed by.
            later = [t for t in range(frames) if walk[t] > s]
            at = later[0] if later else frames - 1
            out.append((at, at))
        else:
            out.append((owned[0], owned[-1]))
    return out


def token_spans(model, vocab: Vocab, extractor, wave: np.ndarray,
                phonemes: str, device: str = "cpu"
                ) -> List[Tuple[str, float, float]]:
    """``(token, start, end)`` in seconds for each phoneme of the label."""
    tokens = [t for t in phonemes.split() if t != PAUSE]
    ids = [vocab.ids[t] for t in tokens if t in vocab.ids]
    if len(ids) != len(tokens):          # a token this checkpoint never had
        tokens = [t for t in tokens if t in vocab.ids]
    logp, spf = log_probs(model, extractor, wave, device)
    frames = forced_align(logp, ids)
    if not frames:
        return []
    return [(tok, round(a * spf, 3), round((b + 1) * spf, 3))
            for tok, (a, b) in zip(tokens, frames)]


def token_spans_batch(model, vocab: Vocab, extractor,
                      waves: Sequence[np.ndarray], labels: Sequence[str],
                      device: str = "cpu") -> List[List[Tuple[str, float, float]]]:
    """``token_spans`` for several clips in one forward pass.

    Group clips of similar length before calling this: a batch is padded to
    its longest member and attention is quadratic in length, so mixing a
    two-second clip with a thirty-second one pays for the thirty twice over.
    """
    tokens = [[t for t in label.split() if t != PAUSE] for label in labels]
    ids = [[vocab.ids[t] for t in row if t in vocab.ids] for row in tokens]
    tokens = [[t for t in row if t in vocab.ids] for row in tokens]

    out: List[List[Tuple[str, float, float]]] = []
    for row_tokens, row_ids, (logp, spf) in zip(
            tokens, ids, log_probs_batch(model, extractor, waves, device)):
        frames = forced_align(logp, row_ids)
        out.append([] if not frames else
                   [(tok, round(a * spf, 3), round((b + 1) * spf, 3))
                    for tok, (a, b) in zip(row_tokens, frames)])
    return out


def cut_at(wave: np.ndarray, spans: Sequence[Tuple[str, float, float]],
           index: int, margin: float = MARGIN,
           fade: float = FADE, tail: float = 0.0,
           rng: Optional[np.random.Generator] = None,
           pause: str = PAUSE) -> Tuple[np.ndarray, str]:
    """Audio up to the end of token ``index``, and the label for it.

    **The silence decides the label.** With no tail the clip is a window that
    ran out: the sound simply stops mid-phrase, nothing followed it, and no
    stop was made -- the final word's vowel is not merely undropped but
    articulated *into* a word that is no longer there, with the tanween
    sounded for the liaison and an idgham already assimilating towards a
    consonant that never arrives. A stop token over that asserts something the
    performance contradicts, so there is none.

    Add silence after it and the same audio becomes a different event. Sound,
    then nothing: that is a person stopping. And they stopped with the ending
    still pronounced, which is waqf with the vowel sounded -- incorrect
    reading, since a stop takes the pausal form. So the label says exactly
    that: the word with its vowel, then the stop.

    Which makes these clips the only examples in the corpus of a *wrong* stop.
    Every other stop in the data is a professional's, taken correctly in the
    pausal form, so the model has no way to recognise the mistake a learner
    actually makes. These give it one, correctly labelled, and the label is
    true either way -- what changes is not the audio of the recitation but
    whether a stop happened after it.

    The seam is taken from where the *next* sound starts, not from where this
    one is said to end. A CTC peak is late and its frames are a token's
    ownership of the path rather than its acoustic extent, so the end of a
    token underruns the sound -- which showed up on listening as clips whose
    last labelled phoneme is not audibly there. A label naming a sound the
    audio does not contain is the hallucination failure, and a cutter that
    manufactures it is worse than no cutter.

    ``margin`` is added on top and was measured, not guessed; see MARGIN.
    """
    end = (spans[index + 1][1] if index + 1 < len(spans) else spans[index][2])
    cut = min(wave.size, int((end + margin) * SAMPLE_RATE))
    out = wave[:cut].copy()
    taper = min(int(fade * SAMPLE_RATE), out.size)
    if taper > 1:
        ramp = 0.5 * (1 + np.cos(np.linspace(0, np.pi, taper)))
        out[-taper:] = (out[-taper:] * ramp).astype(out.dtype)
    if tail > 0:
        gen = rng or np.random.default_rng()
        hush = gen.standard_normal(int(tail * SAMPLE_RATE)).astype(np.float32)
        out = np.concatenate([out, hush * SILENCE_FLOOR])
    label = " ".join(tok for tok, _, _ in spans[: index + 1])
    return out, (f"{label} {pause}" if tail > 0 else label)


def word_boundaries(span_ref: str, riwayah: str = "warsh"):
    """``(every word-end token index, the ends an assimilation runs through)``.

    The phonemiser numbers every sound and tells you which word it belongs
    to, and its sound list is exactly our token list -- verified equal for a
    real segment, 74 tokens to 74 sounds. So a word boundary in the label is
    a lookup rather than a guess.

    It also records its mergers, and some of those are boundaries that must
    not be cut. I had said a geminate cannot be split because it is a single
    token, and concluded the idgham case was handled; that was the wrong
    boundary. Take 2:4 at Hussary:

        w2  hudan      h u d a
        w3  min        m̃ i
        w4  rabbihim   rˤrˤ a bb i h i m

    ``min`` is ``m̃ i`` -- no n at all. The n is gone into the next word's
    doubled ra, which is idgham kamil without ghunna, and the m̃ carries the
    previous word's tanween in. That word is made entirely of its neighbours:
    cut after it and the clip ends on a short vowel whose consonant is in the
    word just removed, and the gemination audibly begins before the token
    boundary. Listening caught it as "a bit of r" at the end of the clip.

    But not every merger spoils a cut, and refusing them all was too blunt --
    2:4 has two, and listening said only one was wrong:

        hudan -> min        idgham bi-ghunnah      sounds right
        min -> rabbihim     idgham bila-ghunnah    the audible ra

    What separates them is not the rule but what the retained word loses. The
    first gives up its **tanween**, and a tanween drops at a stop anyway, so
    the clip ends in correct Arabic. The second gives up a **letter** of the
    word itself: `min` at a stop is `min`, never `mi`, so the label describes
    a word nobody says.

    So a merged boundary is refused only when the word before it has given up
    a consonant -- see _keeps_its_letters.
    """
    result = _phonemizer(riwayah).analyse(span_ref)
    last: dict = {}
    order: List = []
    for i, sound in enumerate(result.sounds):
        if sound.word_id not in last:
            order.append(sound.word_id)
        last[sound.word_id] = i
    ends = [last[word_id] for word_id in order]
    sounds = result.phonemes()
    starts = {}
    for i, sound in enumerate(result.sounds):
        starts.setdefault(sound.word_id, i)

    # Every word end, not only the merged ones. Ikhfa is not a merger -- the
    # noon stays where it is and only changes place -- so going by the merger
    # list missed it entirely, and `min` before a qaf came out cuttable.
    # Sounds carrying a rule that reaches into the next word.
    anticipating = {sound_id.value
                    for occurrence in result.rule_occurrences
                    if occurrence.rule_id.value in ANTICIPATES
                    for sound_id in occurrence.sound_ids}

    fused = set()
    for where, word_id in enumerate(order):
        end = last[word_id]
        ref = result.words[where].ref if where < len(result.words) else None
        here = sounds[starts[word_id]: end + 1]
        if end in anticipating:
            fused.add(end)
        elif not ref or not _keeps_its_letters(riwayah, ref, here):
            fused.add(end)
    return ends, fused


def explain(span_ref: str, riwayah: str = "warsh") -> List[dict]:
    """Every word of a span with the verdict on cutting after it, and why.

    The same decision word_boundaries makes, with its reason attached, so it
    can be read rather than trusted.
    """
    result = _phonemizer(riwayah).analyse(span_ref)
    sounds = result.phonemes()
    first, last, order = {}, {}, []
    for i, sound in enumerate(result.sounds):
        if sound.word_id not in last:
            first[sound.word_id] = i
            order.append(sound.word_id)
        last[sound.word_id] = i

    named = {}
    for occurrence in result.rule_occurrences:
        if occurrence.rule_id.value in ANTICIPATES:
            for sound_id in occurrence.sound_ids:
                named[sound_id.value] = occurrence.rule_id.value

    out = []
    for where, word_id in enumerate(order):
        end = last[word_id]
        here = list(sounds[first[word_id]: end + 1])
        ref = result.words[where].ref if where < len(result.words) else None
        alone = list(_alone(riwayah, ref)) if ref else []
        if end in named:
            verdict, why = False, named[end].replace("_", " ")
        elif not ref or not _keeps_its_letters(riwayah, ref, here):
            verdict, why = False, "lost its final letter"
        else:
            verdict, why = True, ""
        out.append({"word": result.words[where].text if where < len(result.words) else "",
                    "ref": ref, "token": end, "here": here, "alone": alone,
                    "cut": verdict, "why": why})
    return out


def word_ends(span_ref: str, riwayah: str = "warsh") -> List[int]:
    """Word ends it is safe to cut after: every one, less the fused ones.

    A word end is the cut to prefer. A mid-word cut is arguably the more
    honest simulation, since a streaming window knows nothing about words,
    but it asks a person checking the clip by ear to judge half a word, and
    it is the harder case to be sure we labelled correctly. Words first,
    then sounds for the edge cases.
    """
    ends, fused = word_boundaries(span_ref, riwayah)
    return [i for i in ends if i not in fused]


def candidates(spans: Sequence[Tuple[str, float, float]],
               keep_last_words: int = 1,
               min_seconds: float = 1.5,
               min_tail: float = 0.5,
               ends: Optional[Sequence[int]] = None) -> List[int]:
    """Token indices it is sensible to cut after, best first.

    Rejected outright: anything in the final stretch of the clip, whose
    ending is in pausal form and would be a lie mid-phrase; anything so early
    the clip is not worth training on; anything so late there is nothing left
    to cut off.

    Preferred, in order: a cut before a plosive, where the closure gives a
    real silence to land in; then anything that is not a long vowel; then the
    rest.
    """
    if not spans:
        return []
    total = spans[-1][2]
    usable = [i for i in range(len(spans) - 1)
              if spans[i][2] >= min_seconds
              and total - spans[i][2] >= min_tail]
    # Keep clear of the last word. Word boundaries are not in the token list,
    # so this approximates one: the tail of the clip, in seconds.
    if keep_last_words:
        usable = [i for i in usable if total - spans[i][2] >= 0.6]

    at_word_end = set(ends or ())

    def rank(i: int) -> tuple:
        nxt = spans[i + 1][0]
        return (0 if i in at_word_end else 1,
                0 if nxt in PLOSIVES else 1 if spans[i][0] not in LONG else 2,
                -(spans[i][2]))

    return sorted(usable, key=rank)
