"""How the weights move: the optimiser, the learning rate, the precision."""

from __future__ import annotations


def build_optimizer(model, lr: float, adam8bit: bool):
    """AdamW, in 8 bits where asked for and available.

    AdamW keeps two fp32 moments per parameter, so a 580M-parameter encoder
    costs about 4.6 GB of optimiser state on top of 2.3 GB of weights and
    2.3 GB of gradients -- 9.2 GB before a single activation, against the
    ~15 GB a Colab T4 actually offers. Quantising the moments to 8 bits takes
    that 4.6 GB to about 1.2 and changes the result very little.

    One group, one rate. An earlier version gave the encoder its own slower
    rate and closed the gap over a long ramp; that is not what the papers
    do, and it did not work. Linear probing then fine-tuning is two phases
    at one rate each -- the head alone while the encoder is frozen, then
    everything together at a rate small enough not to spoil it -- and the
    schedule, not the parameter groups, is where that lives.
    """
    import torch

    groups = model.parameters()
    if adam8bit:
        try:
            import bitsandbytes as bnb

            return bnb.optim.AdamW8bit(groups, lr=lr, weight_decay=0.01)
        except ImportError:
            print("  (bitsandbytes not installed; using the 32-bit optimiser)")
    return torch.optim.AdamW(groups, lr=lr, weight_decay=0.01)


def build_schedule(optimizer, warmup: int, steps: int,
                   probe_steps: int = 0, finetune_scale: float = 1.0,
                   release_warmup: int = 200, hold: float = 0.4,
                   final_scale: float = 0.05):
    """Probe the head, then fine-tune everything slower.

    Two phases, because they are two different jobs. While the encoder is
    frozen only the head trains, and a fresh head wants a large rate; once
    the encoder is released, every weight moves together at a rate small
    enough to leave the pretrained features intact. ``finetune_scale`` is
    the second rate as a fraction of the first.

    The release has its own short warmup. A frozen parameter accumulates no
    Adam moments, so the first step after unfreezing divides by a zero
    second moment and lands at nearly the full rate whatever the gradient
    is -- a jolt into exactly the features the probe phase existed to
    protect.

    After that it holds before decaying, which is what fairseq's tri_stage
    does and ours did not: warmup straight into decay spends most of a run
    at a rate chosen for its end. The floor is ``final_scale`` of the peak
    rather than zero, for the same reason.
    """
    import torch

    # With no probe phase there is no handover to ease, so the ordinary
    # warmup is the only ramp there is. Leaving release_warmup in charge
    # here made --warmup silently do nothing.
    if not probe_steps:
        release_warmup = warmup

    def scale(step: int) -> float:
        if step < probe_steps:
            # The head alone, warming up and then held.
            return min(1.0, step / max(1, warmup))

        after = step - probe_steps
        left = max(1, steps - probe_steps)
        if after < release_warmup:
            return finetune_scale * (after / max(1, release_warmup))

        held = release_warmup + hold * left
        if after < held:
            return finetune_scale
        decaying = (after - held) / max(1.0, left - held)
        return finetune_scale * max(final_scale,
                                    1.0 - (1.0 - final_scale) * decaying)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def _autocast_dtype(device: str, precision: str = "auto"):
    """bfloat16 where the card has it, float16 otherwise, None on CPU.

    fp16's exponent range is narrow enough that a transformer's attention can
    overflow to inf and then NaN; the grad scaler skips those steps, so the
    run survives but the work is thrown away. bf16 has float32's range and
    does not.

    ``torch.cuda.is_bf16_supported()`` alone will not do: on pre-Ampere cards
    it answers True on the strength of *emulated* bf16, which runs and is far
    slower than fp16. The compute capability is the honest test, and this
    repo already decides it the same way in the segmenter.
    """
    import torch

    if device != "cuda" or precision == "fp32":
        return None
    if precision == "fp16":
        return torch.float16
    if precision == "bf16":
        return torch.bfloat16
    try:
        if torch.cuda.is_bf16_supported(including_emulation=False):
            return torch.bfloat16
    except TypeError:
        major, _minor = torch.cuda.get_device_capability()
        if major >= 8:
            return torch.bfloat16
    return torch.float16


def _warn_if_unstable(step: int, nan_losses: int, amp_dtype, warned: list,
                      threshold: float = 0.2) -> None:
    """Say it loudly when fp16 is discarding a large share of the work.

    A few non-finite losses are fp16 being fp16. A large fraction is a
    different thing, and it is worse than slow: the grad scaler skips those
    steps, so if the batches that overflow are systematically the longer or
    louder ones, the gradient is computed on a filtered subset of the data.
    The run still finishes and the loss curve still descends, which is why
    this needs saying rather than counting.

    Measured here on wav2vec2: fp16 discarded 44% of batches where fp32
    discarded none.
    """
    import torch

    if warned or amp_dtype is not torch.float16 or step < 100:
        return
    share = nan_losses / max(1, step)
    if share < threshold:
        return
    warned.append(True)
    print("", flush=True)
    print(f"  !! {share:.0%} of steps have given a non-finite loss and were "
          f"skipped.", flush=True)
    print(f"  !! fp16 is discarding much of this run, and if the batches that "
          f"overflow", flush=True)
    print(f"  !! are the longer ones the gradient is biased, not merely "
          f"slower.", flush=True)
    print(f"  !! Restart with --precision fp32 --resume (add --adam8bit "
          f"--grad-checkpointing", flush=True)
    print(f"  !! if memory is tight). This card has no native bf16 to fall "
          f"back on.", flush=True)
    print("", flush=True)
