"""The four functions of k2 that Zipformer uses, in plain PyTorch.

k2 keeps the slope in eight bits to save memory; this keeps the input and
works the slope out again, which is exact.
"""

import torch
import torch.nn.functional as F


def _value(x, shift, drop):
    x = x.float()
    return F.softplus(x - shift) - 0.08 * x - drop


def _slope(x, shift):
    return torch.sigmoid(x.float() - shift) - 0.08


class _Swoosh(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, shift, drop):
        ctx.save_for_backward(x)
        ctx.shift = shift
        return _value(x, shift, drop)

    @staticmethod
    def backward(ctx, grad):
        x, = ctx.saved_tensors
        return (grad * _slope(x, ctx.shift)).to(x.dtype), None, None


L, R = (4.0, 0.035), (1.0, 0.313261687)


def swoosh_l(x):
    return _Swoosh.apply(x, *L)


def swoosh_r(x):
    return _Swoosh.apply(x, *R)


def swoosh_l_forward(x):
    return _value(x, *L)


def swoosh_r_forward(x):
    return _value(x, *R)


def swoosh_l_forward_and_deriv(x):
    return _value(x, *L), _slope(x, L[0])


def swoosh_r_forward_and_deriv(x):
    return _value(x, *R), _slope(x, R[0])
