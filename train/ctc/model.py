"""The encoder, its two output layers, and what is held still."""

from __future__ import annotations

from typing import Optional

from .clips import Vocab

#: w2v-BERT 2.0 is the encoder a comparable system used as its teacher before
#: distilling to something phone-sized.  Starting from it rather than from
#: scratch is worth several points: their ablation puts Arabic pre-training at
#: 2.80% against 3.02% with an English start, and 3.82% against 4.52% when
#: trained from nothing at all.
DEFAULT_MODEL = "facebook/w2v-bert-2.0"

#: The output layers, which a warm start reinitialises. Everything else --
#: encoder, adapter, feature extractor -- comes from the checkpoint already
#: trained.
HEAD_PREFIXES = ("lm_head", "early_head")


def build_model(vocab: Vocab, model_id: str, early_head_layer: int,
                gradient_checkpointing: bool = False,
                freeze_feature_encoder: bool = False,
                add_adapter: bool = False):
    """Any CTC checkpoint, not one architecture.

    ``AutoModelForCTC`` rather than a named class so the same script can run
    the 580M-parameter encoder this is meant for and a small one for a smoke
    test -- the large model needs about 7 GB for weights and optimiser state
    alone, so a machine that cannot hold it would otherwise be unable to
    exercise any of this code.
    """
    from transformers import AutoConfig, AutoModelForCTC

    config = AutoConfig.from_pretrained(model_id)
    config.vocab_size = len(vocab)
    config.ctc_loss_reduction = "mean"
    # A clip can be too short to hold its label once the encoder has
    # downsampled it; without this one such clip returns an infinite loss and
    # takes the whole run with it.
    config.ctc_zero_infinity = True
    # Off by default. An adapter halves the frame rate, which saves memory,
    # but neither checkpoint ships one -- so turning it on bolts randomly
    # initialised convolutions onto a trained encoder, and in fp16 those
    # produced a non-finite loss on most batches. At 50 Hz against roughly
    # five phonemes a second there are ten frames per phoneme already, which
    # is ample for CTC.
    if add_adapter and hasattr(config, "add_adapter"):
        config.add_adapter = True
    model = AutoModelForCTC.from_pretrained(
        model_id, config=config, ignore_mismatched_sizes=True)
    model.config.mask_time_prob = 0.0  # SpecAugment off, like Muaalem

    if gradient_checkpointing:
        # Non-reentrant, not the default of transformers 4. There the layer's
        # hooks run inside a reentrant checkpoint, which runs the forward
        # with autograd off, so the early head's hook captured a tensor with
        # no history: its loss trained the head's own weights and nothing
        # beneath it. transformers 5 keeps hooks outside the checkpoint;
        # non-reentrant is right under both.
        if hasattr(model, "activation_checkpointing_enable"):
            # transformers 5 renamed it and deprecated the old name.
            model.activation_checkpointing_enable(
                activation_checkpointing_kwargs={"use_reentrant": False})
        else:
            try:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:      # transformers < 4.35
                model.gradient_checkpointing_enable()
    if freeze_feature_encoder:
        # The convolutional front end learns low-level acoustics that transfer
        # unchanged; fine-tuning it is the standard thing to skip, and it
        # removes its gradients and optimiser state from the budget.
        for attr in ("freeze_feature_encoder", "freeze_feature_extractor"):
            if hasattr(model, attr):
                getattr(model, attr)()
                print(f"froze the feature encoder ({attr})")
                break
    if early_head_layer:
        _attach_early_head(model, vocab, early_head_layer)
    return model


def _encoder_layers(model):
    """The transformer layer list, whatever the checkpoint calls its trunk."""
    base = getattr(model, model.base_model_prefix, None) or model.base_model
    encoder = getattr(base, "encoder", None)
    layers = getattr(encoder, "layers", None) if encoder is not None else None
    if layers is None:
        raise AttributeError(
            f"cannot find encoder layers on {type(model).__name__}; "
            f"pass --early-head-layer 0 to disable the early head")
    return layers


def _attach_early_head(model, vocab: Vocab, layer: int) -> None:
    """A second CTC head reading an intermediate layer.

    Trained with the same loss, it gives a more literal reading than the final
    head: the deep layers learn the text well enough to repair what they hear,
    and a reader that cannot do that is the one to trust when a mistake is
    suspected. Disagreement between the two is itself the signal.
    """
    import torch

    layers = _encoder_layers(model)
    if layer >= len(layers):
        # Proportional rather than an error: the flag's default suits a deep
        # encoder, and a smaller one should still get an early head somewhere
        # sensible instead of refusing to start.
        layer = max(0, len(layers) // 3)

    model.early_head = torch.nn.Linear(model.config.hidden_size, len(vocab))
    model.early_head_layer = layer
    captured = {}

    def hook(_module, _inputs, output):
        captured["hidden"] = output[0] if isinstance(output, tuple) else output

    layers[layer].register_forward_hook(hook)
    model._captured = captured


def _forget_capture(model) -> None:
    """Drop the early head's captured activation.

    Left in place it outlives its batch, and from a forward that failed it
    still holds the graph of every layer beneath it -- which the next batch
    then has to fit around, so one out-of-memory batch made the next more
    likely to fail too.
    """
    captured = getattr(model, "_captured", None)
    if captured is not None:
        captured.clear()


def head_and_encoder(model):
    """Split the parameters into the new output layers and the rest."""
    head, encoder = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        target = head if name.startswith(HEAD_PREFIXES) else encoder
        target.append(param)
    return head, encoder


def freeze_encoder(model, frozen: bool) -> int:
    """Hold everything but the output layers still, or let it move again.

    A reinitialised head begins as noise, and its opening gradients are
    nearly random. Applied to a trained encoder at a rate that suits the
    head, they warp the features the encoder already has -- the failure
    Kumar et al. name, where fine-tuning beats linear probing in
    distribution and loses to it badly outside one. Our validation is two
    reciters the model never hears in training, so it is the out-of-
    distribution case exactly.

    So the encoder is held still until the head is worth fine-tuning
    against, which is what fairseq's freeze_finetune_updates does too. The
    parameters stay in the optimiser throughout: a parameter with no
    gradient is skipped, so freezing costs nothing and releasing needs no
    surgery on the optimiser's groups.
    """
    moved = 0
    for name, param in model.named_parameters():
        wanted = not frozen or name.startswith(HEAD_PREFIXES)
        if param.requires_grad != wanted:
            param.requires_grad = wanted
            moved += 1
    return moved

#: Cards below this get gradient checkpointing unless told otherwise. The
#: 580M encoder without it keeps every layer's attention for the backward
#: pass, which at 30-second clips is more than an L4's 23 GB holds at any
#: batch size worth training with; an 80 GB card holds it and runs faster
#: without the recomputation.
CHECKPOINT_BELOW_GB = 40.0


def wants_checkpointing(choice: Optional[bool], device: str,
                        total_gb: Optional[float] = None) -> bool:
    """The flag if one was given, otherwise on for a card under 40 GB."""
    if choice is not None:
        return choice
    if device != "cuda":
        return False
    if total_gb is None:
        import torch

        # CUDA_VISIBLE_DEVICES="" leaves is_available() true with no device
        # behind it, so asking for device 0 raises rather than returning
        # nothing -- which is how a cpu smoke test died here.
        if not torch.cuda.device_count():
            return False
        total_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    return total_gb < CHECKPOINT_BELOW_GB
