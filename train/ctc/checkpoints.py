"""Keeping the best and the last, resuming from them, and publishing."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import List, Optional

from .clips import Vocab


class Checkpoints:
    """Keep the best few by score, and enough state to resume.

    Three things that a single ``save_pretrained`` at the end does not give:

    *The best is not the last.* Validation PER rises again once a run starts
    overfitting, so the final weights are routinely worse than something from
    the middle of training. Keeping the top few by score means the good one
    survives, and keeping more than one means a rollback is possible when the
    best turns out to be a fluke of a small validation slice.

    *A run that dies is not a run lost.* A Colab session ends on its own
    schedule, and a trainer that saves only weights cannot resume: the
    optimiser's moments and the schedule's position are state, and dropping
    them restarts the learning rate and the momentum from nothing.

    *An artefact nobody can fetch is not finished.* Pushing the best to the
    Hub as it improves means the result outlives the machine.
    """

    def __init__(self, out_dir: Path, keep: int = 3,
                 repo_id: Optional[str] = None, private: bool = False) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.keep = keep
        self.repo_id = repo_id
        self.private = private
        #: (score, step, directory), lowest score first -- PER, so less is
        #: better. Rebuilt from disk so a resumed run does not forget what it
        #: already beat and start deleting good checkpoints.
        self.best: List[tuple] = self._existing()

    def _existing(self) -> List[tuple]:
        found = []
        for path in sorted(self.out_dir.glob("checkpoint-*")):
            meta = path / "metrics.json"
            if meta.exists():
                try:
                    data = json.loads(meta.read_text(encoding="utf-8"))
                    found.append((data["per"], data["step"], path))
                except Exception:
                    continue
        return sorted(found)[: self.keep]

    @property
    def best_score(self) -> float:
        return self.best[0][0] if self.best else math.inf

    def save(self, model, vocab: Vocab, step: int, score: float,
             optimizer=None, schedule=None, scaler=None,
             epoch: int = 0, batch: int = 0,
             extra: Optional[dict] = None, extractor=None,
             base_model: str = "") -> Optional[Path]:
        """Write a checkpoint if it earns a place; prune the rest."""
        if len(self.best) >= self.keep and score >= self.best[-1][0]:
            return None

        path = self.out_dir / f"checkpoint-{step:07d}"
        self._write(path, model, vocab, step, score, optimizer, schedule,
                    scaler, epoch, batch, extra, extractor, base_model)

        # Keyed by directory, because the end-of-epoch evaluation can land on
        # the same step the periodic one just used. Appending blindly put the
        # same checkpoint in the list twice and cost a slot out of three.
        kept = [entry for entry in self.best if entry[2] != path]
        self.best = sorted(kept + [(score, step, path)])
        for _score, _step, stale in self.best[self.keep:]:
            shutil.rmtree(stale, ignore_errors=True)
        self.best = self.best[: self.keep]

        if path in [b[2] for b in self.best]:
            self._link_best()
        return path

    def save_last(self, model, vocab: Vocab, step: int, score: float,
                  optimizer=None, schedule=None, scaler=None,
                  epoch: int = 0, batch: int = 0,
                  extra: Optional[dict] = None, extractor=None,
                  base_model: str = "") -> Path:
        """Overwrite ``last/`` with where the run actually is, always.

        ``save`` keeps the best three by validation PER and drops everything
        else, which is wrong on its own for a run whose PER is measuring
        something other than the goal. Here the cut clips end abruptly with no
        stop token while every validation clip ends with one, so PER can drift
        upward while the model is getting better at the task; once three
        checkpoints sit below the current score, nothing is ever written
        again and a nineteen-hour run ends holding hour two. The last weights
        are the one checkpoint you cannot reconstruct afterwards, so they are
        kept unconditionally and separately from the ranking.
        """
        path = self.out_dir / "last"
        self._write(path, model, vocab, step, score, optimizer, schedule,
                    scaler, epoch, batch, extra, extractor, base_model)
        return path

    def _write(self, path: Path, model, vocab: Vocab, step: int, score: float,
               optimizer=None, schedule=None, scaler=None,
               epoch: int = 0, batch: int = 0,
               extra: Optional[dict] = None, extractor=None,
               base_model: str = "") -> None:
        """The bytes of one checkpoint, wherever it is going."""
        import torch

        path.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(path, safe_serialization=True)
        (path / "vocab.json").write_text(
            json.dumps(vocab.tokens, ensure_ascii=False), encoding="utf-8")
        (path / "metrics.json").write_text(
            json.dumps({"per": score, "step": step, "epoch": epoch,
                        "base_model": base_model}, indent=1),
            encoding="utf-8")

        # The feature extractor goes in with the weights. It is not part of
        # the model, but a checkpoint without it cannot be run: the encoder
        # was trained on features computed one particular way, and the
        # checkpoint's own config points at itself rather than at the base
        # model, so there is nothing left to recover it from afterwards.
        # Anyone downloading the pushed model hits the same wall.
        if extractor is not None:
            try:
                extractor.save_pretrained(path)
            except Exception as exc:
                print(f"  (could not save the feature extractor: {exc})")

        # Separate from the weights: resuming needs it, inference does not,
        # and it is several times the size of the model.
        if optimizer is not None:
            torch.save({
                "optimizer": optimizer.state_dict(),
                "schedule": schedule.state_dict() if schedule else None,
                "scaler": scaler.state_dict() if scaler else None,
                "step": step, "epoch": epoch, "batch": batch, "per": score,
                "early_head": getattr(model, "early_head", None) and
                              model.early_head.state_dict(),
                **(extra or {}),
            }, path / "trainer_state.pt")

    def _link_best(self) -> None:
        """A stable path to the best, since the directory name moves."""
        marker = self.out_dir / "best.json"
        score, step, path = self.best[0]
        marker.write_text(json.dumps(
            {"per": score, "step": step, "path": path.name}, indent=1),
            encoding="utf-8")

    def latest(self) -> Optional[Path]:
        """The furthest-along checkpoint, for resuming.

        ``last/`` wins when it is ahead, which it almost always is: it is
        written at every evaluation while ``checkpoint-*`` only appears when
        the score improves. Resuming from the best rather than the last would
        silently throw away every step since, which is the whole thing
        ``save_last`` exists to prevent.
        """
        candidates = [(self._step_of(p), p)
                      for p in sorted(self.out_dir.glob("checkpoint-*"))]
        tail = self.out_dir / "last"
        if (tail / "model.safetensors").exists():
            candidates.append((self._step_of(tail), tail))
        if not candidates:
            return None
        # Ties go to the ranked checkpoint: both hold the same step, and that
        # one carries the score the ranking was built from.
        return max(candidates, key=lambda pair: (pair[0], pair[1].name != "last"))[1]

    def _step_of(self, path: Path) -> int:
        """The step a checkpoint directory stopped at, from its own record.

        ``metrics.json`` before ``trainer_state.pt`` because it is always
        written and costs nothing to read, where the state file is optional
        and several gigabytes. The directory name is the last resort, and
        ``last`` has no number in it at all.
        """
        metrics = path / "metrics.json"
        if metrics.exists():
            try:
                return int(json.loads(metrics.read_text(encoding="utf-8"))
                           .get("step", 0))
            except Exception:
                pass
        state = path / "trainer_state.pt"
        if state.exists():
            try:
                import torch

                return int(torch.load(state, map_location="cpu",
                                      weights_only=False).get("step", 0))
            except Exception:
                pass
        digits = "".join(c for c in path.name if c.isdigit())
        return int(digits) if digits else 0

    def push(self, vocab: Vocab, notes: str = "",
             all_kept: bool = True) -> Optional[str]:
        """Publish the kept checkpoints: the best at the root, the rest beside it.

        All of them, not only the best, because the best by validation PER is
        not reliably the best to use -- PER on held-out reciters said 0.0083
        while the join labels were wrong and a leading basmala was being
        deleted. Having the runners-up means a later judgement can be made on
        something other than the one number this run optimised.

        Called after every improvement rather than at the end. A run on a
        machine that can vanish -- a spot VM, a stockout on restart, a crash
        at hour forty -- otherwise ends with nothing published at all, and the
        docstring at the top of cloud/startup.sh claimed the opposite.
        """
        if not self.repo_id or not self.best:
            return None
        from huggingface_hub import HfApi

        score, step, path = self.best[0]
        api = HfApi()
        api.create_repo(self.repo_id, private=self.private, exist_ok=True)
        api.upload_file(
            path_or_fileobj=_model_card(self.repo_id, score, step, vocab,
                                        notes).encode("utf-8"),
            path_in_repo="README.md", repo_id=self.repo_id,
            commit_message=f"Model card (PER {score:.4f})")
        api.upload_folder(
            folder_path=str(path), repo_id=self.repo_id,
            # The optimiser state is for resuming on the machine that made
            # it, not for anyone downloading the model.
            ignore_patterns=["trainer_state.pt"],
            commit_message=f"step {step}, val PER {score:.4f}")
        for other_score, other_step, other_path in (self.best[1:] if all_kept else []):
            api.upload_folder(
                folder_path=str(other_path), repo_id=self.repo_id,
                path_in_repo=f"runner-up/step-{other_step}",
                ignore_patterns=["trainer_state.pt"],
                commit_message=f"runner-up: step {other_step}, "
                               f"val PER {other_score:.4f}")
        # The last weights go up too, under their own path. They are not a
        # runner-up -- they are not ranked at all -- and on a run whose PER
        # drifts for reasons that have nothing to do with the goal they are
        # the ones worth trying first.
        tail = self.out_dir / "last"
        if (tail / "model.safetensors").exists():
            api.upload_folder(
                folder_path=str(tail), repo_id=self.repo_id,
                path_in_repo="last",
                ignore_patterns=["trainer_state.pt"],
                commit_message=f"last: step {self._step_of(tail)}")
        return f"https://huggingface.co/{self.repo_id}"


def _resume(model, optimizer, schedule, scaler, path: Path, device,
            batching: Optional[dict] = None):
    """Restore weights and the optimiser's state, not just the weights.

    Dropping the optimiser moments and the schedule position restarts the
    learning rate and the momentum from nothing, which makes a resumed run
    measurably worse than an uninterrupted one -- and silently so, since the
    loss recovers after a while and nothing says why it dipped.
    """
    import torch
    from safetensors.torch import load_file

    weights = path / "model.safetensors"
    if weights.exists():
        model.load_state_dict(load_file(str(weights)), strict=False)

    state = torch.load(path / "trainer_state.pt", map_location=device,
                       weights_only=False)
    optimizer.load_state_dict(state["optimizer"])
    if state.get("schedule") and schedule is not None:
        schedule.load_state_dict(state["schedule"])
    if state.get("scaler") and scaler is not None:
        scaler.load_state_dict(state["scaler"])
    if state.get("early_head") and hasattr(model, "early_head"):
        model.early_head.load_state_dict(state["early_head"])
    batch = state.get("batch", 0)
    saved = state.get("batching")
    if batch and batching and saved and saved != batching:
        # The skip counts batches, and other settings cut the epoch into
        # other batches: skipping the same number would land somewhere else.
        print(f"  batching changed since the checkpoint ({saved} -> "
              f"{batching}); restarting epoch {state.get('epoch', 0)} from "
              f"its first batch rather than skipping to the wrong place",
              flush=True)
        batch = 0
    return (state.get("step", 0), state.get("epoch", 0), batch)


def _model_card(repo_id: str, score: float, step: int, vocab: Vocab,
                notes: str) -> str:
    return f"""---
license: cc-by-nc-4.0
language:
  - ar
tags:
  - automatic-speech-recognition
  - ctc
  - quran
  - warsh
  - phoneme-recognition
---

# {repo_id}

A CTC phoneme recogniser for Warsh recitation. It writes down what was *said*;
comparing that with the expected text is what detects a mistake.

| | |
|---|---|
| validation PER | **{score:.4f}** |
| step | {step} |
| phonemes | {len(vocab.tokens)} (+ CTC blank) |

Trained on [Haitam03/warsh-v3](https://huggingface.co/datasets/Haitam03/warsh-v3),
labelled with [quranic-phonemizer](https://github.com/QUD-Technologies/quranic-phonemizer)
(MIT). Validation holds out **whole reciters**, so the score is on voices the
model never heard.

## What it does not do

Madd length is not in the inventory: `a:` is `a:` whether held two counts or
six. That is a duration, and it needs a separate head.

It is CTC on purpose. A decoder would memorise the text and emit the correct
word when a reciter says the wrong one, which destroys the thing this is for.

**PER measures transcription of correct recitation.** It does not say whether
errors are detected; that needs recordings containing deliberate mistakes.

{notes}

Built with [warsh-data](https://github.com/hBouanane/warsh-data).
"""
