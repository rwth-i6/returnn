"""
2-D convolution on contiguous (batch, height, width, channel) buffers, as opaque ops.

Such a buffer is a channels-last tensor under the view ``permute(0, 3, 1, 2)``,
so cuDNN runs on it without converting the layout.
The ops keep that layout in a compiled step as well,
where the compiler picks the layout of every buffer it creates itself.

Needs :func:`torch.library.custom_op`, i.e. torch >= 2.4.
"""

from __future__ import annotations

from typing import List, Tuple

import torch

from returnn.torch.util.custom_op import custom_op

__all__ = ["conv2d_channels_last"]


def conv2d_channels_last(x: torch.Tensor, w: torch.Tensor, *, strides: List[int], padding: List[int]) -> torch.Tensor:
    """
    :param x: (batch, height, width, in_channels)
    :param w: (out_channels, in_channels, filter_height, filter_width), in the dtype of x
    :param strides: per spatial dim
    :param padding: zero padding on both sides, per spatial dim
    :return: (batch, out_height, out_width, out_channels), contiguous, in the dtype of x
    """
    assert x.ndim == 4 and w.ndim == 4 and x.shape[3] == w.shape[1], (x.shape, w.shape)
    assert x.dtype == w.dtype, (x.dtype, w.dtype)
    assert len(strides) == len(padding) == 2, (strides, padding)
    return torch.ops.returnn.conv2d_channels_last_fwd(x, w, list(strides), list(padding))


def _channels_last_view(x: torch.Tensor) -> torch.Tensor:
    # Inductor passes any stride on a dim of size 1, and torch then picks the layout of the filter for the view
    return x.contiguous().reshape(-1).view(x.shape).permute(0, 3, 1, 2)


@custom_op("returnn::conv2d_channels_last_fwd", mutates_args=())
def _lib_fwd(x: torch.Tensor, w: torch.Tensor, strides: List[int], padding: List[int]) -> torch.Tensor:
    out = torch.nn.functional.conv2d(_channels_last_view(x), w, None, stride=strides, padding=padding)
    return out.permute(0, 2, 3, 1).contiguous()


@_lib_fwd.register_fake
def _lib_fwd_fake(x, w, strides, padding):
    out_sizes = [(x.shape[1 + i] + 2 * padding[i] - w.shape[2 + i]) // strides[i] + 1 for i in range(2)]
    return x.new_empty((x.shape[0], out_sizes[0], out_sizes[1], w.shape[0]))


@custom_op("returnn::conv2d_channels_last_bwd", mutates_args=())
def _lib_bwd(
    x: torch.Tensor,
    w: torch.Tensor,
    d_out: torch.Tensor,
    strides: List[int],
    padding: List[int],
    need_dx: bool,
    need_dw: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    dx, dw, _ = torch.ops.aten.convolution_backward(
        _channels_last_view(d_out),
        _channels_last_view(x),
        w,
        None,
        strides,
        padding,
        [1, 1],
        False,
        [0, 0],
        1,
        [need_dx, need_dw, False],
    )
    dx = dx.permute(0, 2, 3, 1).contiguous() if need_dx else x.new_empty(0)
    dw = dw.contiguous() if need_dw else w.new_empty(0)
    return dx, dw


@_lib_bwd.register_fake
def _lib_bwd_fake(x, w, d_out, strides, padding, need_dx, need_dw):
    del d_out, strides, padding
    return x.new_empty(tuple(x.shape) if need_dx else 0), w.new_empty(tuple(w.shape) if need_dw else 0)


def _lib_setup_context(ctx, inputs, output):
    del output
    x, w, strides, padding = inputs
    ctx.save_for_backward(x, w)
    ctx.strides = strides
    ctx.padding = padding


def _lib_backward(ctx, d_out):
    x, w = ctx.saved_tensors
    need_dx, need_dw = ctx.needs_input_grad[:2]
    dx, dw = torch.ops.returnn.conv2d_channels_last_bwd(x, w, d_out, ctx.strides, ctx.padding, need_dx, need_dw)
    return dx if need_dx else None, dw if need_dw else None, None, None


torch.library.register_autograd("returnn::conv2d_channels_last_fwd", _lib_backward, setup_context=_lib_setup_context)
