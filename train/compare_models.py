"""The same recording read by several checkpoints, both heads of each.

A checkpoint's score says how well it writes down correct recitation. Whether
it *hears* a mistake is a different question, and the final head can fail it
while scoring perfectly: it has only ever met these words said correctly, so
it repairs what it is given. The early head reads layer 8, which has seen less
of the text and repairs less -- it is the rougher transcriber and the more
honest witness, so it is asked one narrow question: did it clearly hear a
different sound from the one the final head wrote down?
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from predict import SAMPLE_RATE
from verdict import ALLOPHONES, LENGTH, PAUSE, VOWELS, judge_words

EARLY_LAYER = 8

SURE = 0.9
"""How sure the early head must be. Set on five recordings with known mistakes
(0.91-0.97 on the mistakes it heard) against seven correct clips (nothing over
0.85), so it is a starting point and not a measurement."""


def _sound(token: str) -> str:
    """The sound to compare: length and tajweed colouring set aside, but the
    imala of ``ɛ:`` kept -- it is a vowel of its own, not a longer ``a``.

    Shadda is length too, and the early head is a poor judge of length: it
    wrote a single letter for a doubled one on a correct reading.
    """
    token = ALLOPHONES.get(token, token) or ""
    half = len(token) // 2
    if half and token[:half] == token[half:]:
        token = token[:half]
    return token if token == "ɛ:" else LENGTH.get(token, token)


def _cost(a: str, b: str) -> float:
    a, b = _sound(a), _sound(b)
    if a == b:
        return 0.0
    if not a or not b or PAUSE in (a, b) or (a in VOWELS) != (b in VOWELS):
        return 2.5
    return 0.7 if a in VOWELS else 1.4


def _cannot_tell(wrote: str, heard: str) -> bool:
    """``ɛ:`` heard as ``a:`` says nothing when it is the early head's word.

    On 133 correct ``ɛ:`` from reciters it never trained on, it was 90% sure of
    ``a:`` in 23 and 80% sure in 37, and weighing in the final head did not
    part them from real mistakes. Every other sound: 3 in 5,381 at 90%.
    """
    return (wrote, _sound(heard)) == ("ɛ:", "a")


def early_flags(judged: Sequence[Dict[str, object]], early: Sequence[str],
                sure: Sequence[float]) -> List[Dict[str, object]]:
    """Sounds the early head clearly heard otherwise, by word.

    Only substitutions count. The early head drops sounds freely, so one that
    is missing from it says nothing.
    """
    final = [(t, n) for n, w in enumerate(judged)
             for t in str(w["heard"]).split()]
    rows, cols = len(final), len(early)
    table = np.zeros((rows + 1, cols + 1))
    table[:, 0], table[0, :] = np.arange(rows + 1), np.arange(cols + 1)
    for i in range(1, rows + 1):
        for j in range(1, cols + 1):
            table[i, j] = min(
                table[i - 1, j] + 1, table[i, j - 1] + 1,
                table[i - 1, j - 1] + _cost(final[i - 1][0], early[j - 1]))
    out, i, j = [], rows, cols
    while i and j:
        token, word = final[i - 1]
        if abs(table[i, j] - table[i - 1, j - 1]
               - _cost(token, early[j - 1])) < 1e-9:
            if (_sound(token) != _sound(early[j - 1])
                    and sure[j - 1] >= SURE
                    and not _cannot_tell(token, early[j - 1])):
                out.append({"word": word, "wrote": token,
                            "heard": early[j - 1],
                            "sure": round(float(sure[j - 1]), 2)})
            i, j = i - 1, j - 1
        elif abs(table[i, j] - table[i - 1, j] - 1) < 1e-9:
            i -= 1
        else:
            j -= 1
    return out[::-1]


def second_opinion(judged: Sequence[Dict[str, object]], early: Sequence[str],
                   sure: Sequence[float]) -> List[Dict[str, object]]:
    """The final head's verdicts, with what the early head is sure it missed.

    The final head follows the text and is right about nearly everything it
    objects to, so its objections stand. What it cannot be trusted on is
    silence: it repairs familiar words. There the early head may speak.
    """
    out = [dict(w) for w in judged]
    for flag in early_flags(judged, early, sure):
        word = out[flag["word"]]
        if word["verdict"] == "wrong":
            continue
        wrote, heard = str(flag["wrote"]), str(flag["heard"])
        percent = f"{100 * float(flag['sure']):.0f}% sure"
        if "ɛ:" in (wrote, heard):
            verdict, detail = "minor", (
                f"check your ɛ: here: it sounded like {heard}"
                if wrote == "ɛ:" else f"sounded like ɛ:, not {wrote}")
        elif _sound(wrote) in VOWELS:
            verdict, detail = "wrong", f"wrong vowel: {heard} instead of {wrote}"
        else:
            verdict, detail = "wrong", f"sounded like {heard}, not {wrote}"
        word.update(verdict=verdict, detail=f"{detail} ({percent})",
                    by="early")
    return out


def _decode(probs, vocab) -> Tuple[List[str], List[float], List[float]]:
    """``(tokens, how sure, how far through the clip each began)``."""
    tokens, sure, at, previous = [], [], [], 0
    top = probs.max(-1)
    for frame, (i, p) in enumerate(zip(top.indices.tolist(),
                                       top.values.tolist())):
        if i and i != previous:
            tokens.append(vocab.tokens[i - 1])
            sure.append(p)
            at.append(frame / len(probs))
        elif i:
            sure[-1] = max(sure[-1], p)
        previous = i
    return tokens, sure, at


def _tensors(path: Path, device: str, half: bool):
    """Each tensor of a safetensors file, read and moved one at a time.

    Not the library's loader: on Windows that reserves the whole file against
    the page file for as long as it is mapped, and four checkpoints of 2.4 GB
    left a 16 GB laptop with nothing. This never holds more than one tensor.
    """
    import torch

    kinds = {"F32": torch.float32, "F16": torch.float16,
             "BF16": torch.bfloat16, "I64": torch.int64}
    with open(path, "rb") as f:
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))
        header.pop("__metadata__", None)
        for name, info in sorted(header.items(),
                                 key=lambda kv: kv[1]["data_offsets"][0]):
            lo, hi = info["data_offsets"]
            f.seek(8 + size + lo)
            data = torch.frombuffer(bytearray(f.read(hi - lo)),
                                    dtype=kinds[info["dtype"]])
            data = data.reshape(info["shape"]).to(device)
            yield name, (data.half() if half and data.is_floating_point()
                         else data)


class Reader:
    """One checkpoint. Its weights stay on disk except while it is reading.

    ``loaded`` is a model already in memory for another purpose, which is
    used as it is and left where it is.
    """

    def __init__(self, source: str, loaded=None):
        self.source, self.resident = source, loaded is not None
        self.path = self._file("model.safetensors")
        self.name = self._name()
        self.model = None
        if loaded:
            self.model, self.vocab, self.extractor = loaded
            self.early = {n: t.float() for n, t in self._early_only()}
            self._watch(self.model)
        else:
            from train_ctc import Vocab

            self.vocab = Vocab(json.loads(
                self._file("vocab.json").read_text(encoding="utf-8")))
            self.extractor = None        # borrowed; see compare()
            self.early = {}
        self._hidden = None

    def _file(self, name: str) -> Path:
        if Path(self.source).is_dir():
            return Path(self.source) / name
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(self.source, name))

    def _name(self) -> str:
        if not Path(self.source).is_dir():
            return self.source.split("/")[-1].replace("warsh-ctc-", "")
        try:
            step = json.loads(self._file("metrics.json").read_text(
                encoding="utf-8"))["step"]
            return f"step {step}"
        except (OSError, KeyError, ValueError):
            return Path(self.source).name

    def _early_only(self):
        """The trainer saves the early head beside the model, which does not
        load it."""
        return ((n, t) for n, t in _tensors(self.path, "cpu", False)
                if n.startswith("early_head."))

    def _watch(self, model) -> None:
        def keep(_module, _inputs, output):
            self._hidden = output[0] if isinstance(output, tuple) else output

        model.wav2vec2_bert.encoder.layers[
            EARLY_LAYER].register_forward_hook(keep)

    def _load(self, device: str):
        import torch
        from transformers import AutoConfig, AutoModelForCTC

        config = AutoConfig.from_pretrained(self._file("config.json").parent)
        with torch.device("meta"):
            model = AutoModelForCTC.from_config(config)
        weights = dict(_tensors(self.path, device, half=device != "cpu"))
        self.early = {n: weights.pop(n).float().cpu() for n in list(weights)
                      if n.startswith("early_head.")}
        model.load_state_dict(weights, strict=False, assign=True)
        body = model.wav2vec2_bert
        if getattr(body, "masked_spec_embed", None) is not None:
            # Only ever used to train, and not every checkpoint has it.
            body.masked_spec_embed = torch.nn.Parameter(
                torch.zeros(config.hidden_size, device=device))
        unset = [n for n, t in (*model.named_parameters(),
                                *model.named_buffers()) if t.is_meta]
        if unset:
            raise ValueError(f"{self.name} lacks {unset[:3]}")
        model.eval()
        self._watch(model)
        return model

    def _run(self, model, wave):
        import torch

        features = self.extractor([wave], sampling_rate=SAMPLE_RATE,
                                  return_tensors="pt")
        like = next(model.parameters())
        moved = {k: v.to(like.device, like.dtype) if v.is_floating_point()
                 else v.to(like.device) for k, v in features.items()}
        with torch.no_grad():
            final = model(**moved).logits[0].float().softmax(-1).cpu()
        early = None
        if self.early:
            hidden = self._hidden[0].float().cpu()
            early = (hidden @ self.early["early_head.weight"].T
                     + self.early["early_head.bias"]).softmax(-1)
        self._hidden = None
        return final, early

    def read(self, wave) -> Dict[str, object]:
        import torch

        devices = ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]
        final = None
        if self.resident:
            try:
                final, early = self._run(self.model, wave)
            except torch.cuda.OutOfMemoryError:
                devices = ["cpu"]        # read a copy there instead
        for device in devices if final is None else ():
            model = None
            try:
                model = self._load(device)
                final, early = self._run(model, wave)
                break
            except torch.cuda.OutOfMemoryError:
                continue
            finally:
                self._hidden = None
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        tokens, _, at = _decode(final, self.vocab)
        # Only the final head's timing is kept. The early head has the sounds
        # in order but not in place: it bunches them at the ends of the clip.
        out = {"heard": " ".join(tokens), "at": at}
        if early is not None:
            out["early"], out["sure"], _ = _decode(early, self.vocab)
        return out


def compare(readers: Sequence[Reader], wave,
            words: Sequence[Dict[str, object]],
            always: Sequence[str] = ()) -> Dict[str, object]:
    """Every reader on one recording, lined up by word.

    Only words somebody flagged get a row; the rest every head agreed on.
    ``always`` names words to show regardless: where a mistake is known to be,
    every model missing it is the thing to see.
    """
    extractor = next((r.extractor for r in readers
                      if getattr(r, "extractor", None)), None)
    models, cells = [], []
    for reader in readers:
        if getattr(reader, "extractor", None) is None:
            reader.extractor = extractor
        said = reader.read(wave)
        judged = judge_words(words, said["heard"])
        early = (early_flags(judged, said["early"], said["sure"])
                 if "early" in said else [])
        row = {}
        for n, w in enumerate(judged):
            mine = [e for e in early if e["word"] == n]
            if (w["verdict"] != "ok" or mine
                    or words[n].get("ref") in always):
                row[n] = {"verdict": w["verdict"], "detail": w["detail"],
                          "heard": w["heard"], "expected": w["expected"],
                          "early": mine}
        cells.append(row)
        models.append({"name": reader.name, "heard": said["heard"],
                       "early": " ".join(said.get("early", [])),
                       "main_flags": sum(c["verdict"] != "ok"
                                         for c in row.values()),
                       "early_flags": sum(bool(c["early"])
                                          for c in row.values())})
    flagged = sorted({n for row in cells for n in row})
    return {"models": models, "total": len(words), "rows": [
        {"text": words[n]["text"], "ref": words[n].get("ref"),
         "cells": [row.get(n) for row in cells]} for n in flagged]}
