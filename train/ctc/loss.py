"""The CTC loss, clip by clip, and how much the model heard."""

from __future__ import annotations


def _frame_lengths(model, logits, attention_mask):
    """How many of each row's frames are audio rather than padding."""
    import torch

    frames = logits.shape[1]
    if attention_mask is None:
        return torch.full((logits.shape[0],), frames, dtype=torch.long,
                          device=logits.device)
    lengths = model._get_feat_extract_output_lengths(attention_mask.sum(-1))
    return lengths.to(torch.long).clamp(min=1, max=frames)


def _ratio_lengths(logits, attention_mask):
    """Frame lengths for a head that reads an encoder layer directly.

    The early head sits below the adapter, so the model's own length
    function -- which accounts for the adapter's downsampling -- is the
    wrong answer for it. Scaling by the mask's filled share is the right
    one at whatever rate this layer runs.
    """
    import torch

    frames = logits.shape[1]
    if attention_mask is None:
        return torch.full((logits.shape[0],), frames, dtype=torch.long,
                          device=logits.device)
    ratio = attention_mask.sum(-1).float() / attention_mask.shape[-1]
    return (ratio * frames).long().clamp(min=1, max=frames)


def ctc_per_clip(model, logits, labels, attention_mask=None,
                 input_lengths=None):
    """One CTC loss per clip, divided by its label length.

    This is the quantity the "mean" reduction averages -- PyTorch divides
    each clip by its target length before taking the batch mean -- so the
    mean of what comes back here is the loss the model computes internally,
    and a batch with nothing masked trains exactly as it did before.

    Per clip rather than reduced because a clip whose label does not cover
    its audio should contribute no gradient, and it arrives in a batch with
    seven others that should.
    """
    import torch
    import torch.nn.functional as F

    log_probs = F.log_softmax(logits, dim=-1, dtype=torch.float32).transpose(0, 1)
    if input_lengths is None:
        input_lengths = _frame_lengths(model, logits, attention_mask)
    mask = labels >= 0
    target_lengths = mask.sum(-1)
    targets = labels.masked_select(mask)
    with torch.backends.cudnn.flags(enabled=False):
        raw = F.ctc_loss(log_probs, targets, input_lengths.cpu(),
                         target_lengths.cpu(), blank=0, reduction="none",
                         zero_infinity=True)
    return raw / target_lengths.clamp(min=1).to(raw.dtype)


def heard_lengths(logits, input_lengths):
    """Tokens a greedy CTC decode would emit for each clip.

    Collapse the repeats, drop the blanks, count what is left -- the length
    of the transcript without building it. Padding frames are excluded: they
    decode to something, and whatever it is was not recited.
    """
    import torch

    ids = logits.argmax(-1)
    changed = torch.ones_like(ids, dtype=torch.bool)
    changed[:, 1:] = ids[:, 1:] != ids[:, :-1]
    live = (torch.arange(ids.shape[1], device=ids.device)[None, :]
            < input_lengths[:, None])
    return (changed & (ids != 0) & live).sum(-1)


def _ctc_loss(logits, labels, attention_mask=None):
    """CTC for the early head, matching the main head's conventions.

    ``attention_mask`` is not optional in practice.  Taking the padded width
    as every item's input length hands a short clip in a mixed-length batch a
    long stretch of padding to align into, which is alignment space the audio
    does not have; the loss then stops reflecting what the model heard.  The
    main head's loss, computed inside the model, derives its lengths from the
    mask, and this one has to agree with it.

    The length is scaled by the ratio rather than copied, because this head
    reads an encoder layer while the main head reads the adapter's output --
    the two run at different frame rates whenever an adapter downsamples.
    """
    import torch
    import torch.nn.functional as F

    log_probs = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
    frames = logits.shape[1]
    if attention_mask is not None:
        ratio = attention_mask.sum(-1).float() / attention_mask.shape[-1]
        input_lengths = (ratio * frames).long().clamp(min=1, max=frames)
    else:
        input_lengths = torch.full((logits.shape[0],), frames,
                                   dtype=torch.long, device=logits.device)

    mask = labels >= 0
    target_lengths = mask.sum(-1)
    targets = labels.masked_select(mask)
    with torch.backends.cudnn.flags(enabled=False):
        return F.ctc_loss(log_probs, targets, input_lengths.cpu(),
                          target_lengths.cpu(), blank=0, reduction="mean",
                          zero_infinity=True)
