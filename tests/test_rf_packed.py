"""
Tests for returnn.frontend._packed_backend (packed / ragged tensor storage).

Each test compares the packed path against the same computation on padded storage,
on all non-padded frames.
"""

from __future__ import annotations

import _setup_test_env  # noqa
import sys
import unittest
from typing import Sequence, Tuple

import numpy
import pytest
import torch

# noinspection PyProtectedMember
from torch.utils._python_dispatch import TorchDispatchMode

from returnn.util import better_exchook
from returnn.tensor import Tensor, Dim
import returnn.frontend as rf
from returnn.frontend import _packed_backend as packed


def _make_input(*, batch_size: int = 2, seq_lens=(5, 3), feat: int = 4, seed: int = 42) -> Tuple[Tensor, Dim, Dim, Dim]:
    batch_dim = Dim(batch_size, name="batch")
    time_dim = Dim(
        Tensor("time", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor(list(seq_lens), dtype=torch.int32))
    )
    feat_dim = Dim(feat, name="feat")
    x = Tensor("x", dims=[batch_dim, time_dim, feat_dim], dtype="float32")
    raw = torch.randn(batch_size, max(seq_lens), feat, generator=torch.Generator().manual_seed(seed))
    x.raw_tensor = raw
    return x, batch_dim, time_dim, feat_dim


def _flex_attention_usable() -> bool:
    # FlexAttention exists since torch 2.5, usable CPU (eager) support only later; we validated 2.7.
    # torch 2.12 REMOVED FlexAttention backward on CPU (NotImplementedError), and every use here
    # runs backward on CPU, so probe exactly that (version checks alone cannot express it).
    global _flex_attention_usable_cache
    if _flex_attention_usable_cache is not None:
        return _flex_attention_usable_cache
    _flex_attention_usable_cache = False
    if tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]) < (2, 7):
        return False
    try:
        from torch.nn.attention.flex_attention import flex_attention  # noqa
    except ImportError:
        return False
    try:
        q, k, v = (torch.randn(1, 1, 4, 8, requires_grad=True) for _ in range(3))
        flex_attention(q, k, v).sum().backward()
    except (NotImplementedError, RuntimeError):
        return False
    _flex_attention_usable_cache = True
    return True


_flex_attention_usable_cache = None


def _assert_equal_non_padded(actual: Tensor, expected: Tensor, batch_dim: Dim, time_dim: Dim, **kwargs):
    """
    compare on all non-padded frames. actual can have packed storage.

    The two sides can have different padded widths:
    under static tracing the packed side unpacks to the real max length,
    while the padded reference keeps its capacity-derived width.
    So slice each seq against its own storage, instead of one shared mask.
    """
    actual = packed.unpack(actual)
    order = [batch_dim, time_dim] + [d for d in expected.dims if d not in (batch_dim, time_dim)]
    a = actual.copy_transpose(order).raw_tensor.detach().cpu().numpy()
    e = expected.copy_transpose(order).raw_tensor.detach().cpu().numpy()
    opts = {"rtol": 1e-5, "atol": 1e-6, **kwargs}
    if time_dim.dyn_size_ext is None:
        numpy.testing.assert_allclose(a, e, **opts)
        return
    lens = time_dim.dyn_size_ext.copy_compatible_to_dims([batch_dim]).raw_tensor.cpu().numpy()
    assert len(lens) == a.shape[0] == e.shape[0], f"batch {len(lens)} vs {a.shape[0]} vs {e.shape[0]}"
    for b, n in enumerate(lens):
        numpy.testing.assert_allclose(a[b, :n], e[b, :n], err_msg=f"seq {b}", **opts)


def test_pack_auto_dims():
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input()
    xp = packed.pack(x)  # no dims given: auto = (batch, time)
    assert packed.is_packed(xp)
    assert xp.dims == x.dims
    raw = xp.raw_tensor
    assert raw.orig_dims == (batch_dim, time_dim)
    assert raw.inner.dims[0] == raw.packed_dim
    assert raw.packed_dim.get_dim_value() == sum([5, 3])
    _assert_equal_non_padded(xp, x, batch_dim, time_dim)


def test_elementwise():
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input()
    xp = packed.pack(x)
    out_p = rf.relu(xp) * 2.0 + 1.0
    assert packed.is_packed(out_p)
    _assert_equal_non_padded(out_p, rf.relu(x) * 2.0 + 1.0, batch_dim, time_dim)


def test_linear():
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input()
    out_dim = Dim(3, name="out")
    layer = rf.Linear(feat_dim, out_dim)  # with bias: also covers packed + plain combine
    xp = packed.pack(x)
    out_p = layer(xp)
    assert packed.is_packed(out_p)  # matmul over feat + bias add must stay packed
    _assert_equal_non_padded(out_p, layer(x), batch_dim, time_dim)


def test_layer_norm():
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input()
    layer = rf.LayerNorm(feat_dim)
    xp = packed.pack(x)
    out_p = layer(xp)
    assert packed.is_packed(out_p)  # statistics are over feat only, must stay packed
    _assert_equal_non_padded(out_p, layer(x), batch_dim, time_dim)


def test_output_block_log_softmax():
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input()
    vocab_dim = Dim(11, name="vocab")
    layer = rf.Linear(feat_dim, vocab_dim)
    xp = packed.pack(x)
    out_p = rf.log_softmax(layer(xp), axis=vocab_dim)
    assert packed.is_packed(out_p)  # softmax over vocab must stay packed
    _assert_equal_non_padded(out_p, rf.log_softmax(layer(x), axis=vocab_dim), batch_dim, time_dim)


def test_reduce_mean_over_packed_dims():
    # e.g. the mean loss over (batch, time): reduces the packed dim directly, no masking needed.
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input()
    xp = packed.pack(x)
    out_p = rf.reduce_mean(xp, axis=[batch_dim, time_dim])
    assert not packed.is_packed(out_p)  # packed dims fully reduced
    out_ref = rf.reduce_mean(x, axis=[batch_dim, time_dim])  # masked mean on padded storage
    numpy.testing.assert_allclose(
        out_p.raw_tensor.detach().numpy(), out_ref.raw_tensor.detach().numpy(), rtol=1e-5, atol=1e-6
    )


def test_reduce_over_time_segment():
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input()
    xp = packed.pack(x)
    out_p = rf.reduce_max(xp, axis=time_dim)  # partial packed reduce: segment reduce via rf.scatter
    # time is reduced away: the result has no packed dims left, so it is a plain tensor
    assert not packed.is_packed(out_p)
    out_ref = rf.reduce_max(x, axis=time_dim)
    out_p = out_p.copy_compatible_to_dims(out_ref.dims)
    numpy.testing.assert_allclose(
        out_p.raw_tensor.detach().numpy(), out_ref.raw_tensor.detach().numpy(), rtol=1e-5, atol=1e-6
    )


def test_window_over_packed_time():
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input(batch_size=3, seq_lens=(7, 5, 4))
    win_dim = Dim(3, name="win")
    out, out_spatial_dim = rf.window(x, spatial_dim=time_dim, window_dim=win_dim, stride=2)
    xp = packed.pack(x)
    out_p, out_spatial_dim_p = rf.window(xp, spatial_dim=time_dim, window_dim=win_dim, stride=2)
    assert out_spatial_dim_p == out_spatial_dim
    assert packed.is_packed(out_p)  # the window re-lays out the packing, it does not fall back to padded
    raw = out_p.raw_tensor
    assert raw.orig_dims == (batch_dim, out_spatial_dim)
    _assert_equal_non_padded(out_p, out, batch_dim, out_spatial_dim)


def _assert_equal_per_seq(actual: Tensor, expected: Tensor, batch_dim: Dim, a_dim: Dim, e_dim: Dim, *rest: Dim):
    """compare two tensors whose spatial dims are separate Dim objects (e.g. an int vs a Tensor stride)"""
    actual = packed.unpack(actual)
    a = actual.copy_transpose([batch_dim, a_dim, *rest]).raw_tensor.detach().cpu().numpy()
    e = expected.copy_transpose([batch_dim, e_dim, *rest]).raw_tensor.detach().cpu().numpy()
    a_lens = a_dim.dyn_size_ext.copy_compatible_to_dims([batch_dim]).raw_tensor.cpu().numpy()
    e_lens = e_dim.dyn_size_ext.copy_compatible_to_dims([batch_dim]).raw_tensor.cpu().numpy()
    numpy.testing.assert_equal(a_lens, e_lens)
    for b, n in enumerate(e_lens):
        numpy.testing.assert_allclose(a[b, :n], e[b, :n], rtol=1e-5, atol=1e-6, err_msg=f"seq {b}")


def test_window_tensor_stride():
    # a device-valued stride, which a static graph needs: same result as the int stride,
    # but the out spatial dim gets its sizes from a device computation
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input(batch_size=3, seq_lens=(7, 5, 4))
    win_dim = Dim(3, name="win")
    ref, ref_dim = rf.window(x, spatial_dim=time_dim, window_dim=win_dim, stride=2)
    stride = rf.convert_to_tensor(2, dtype="int32")
    out, out_dim = rf.window(x, spatial_dim=time_dim, window_dim=win_dim, stride=stride)
    _assert_equal_per_seq(out, ref, batch_dim, out_dim, ref_dim, win_dim, feat_dim)
    out_p, out_p_dim = rf.window(packed.pack(x), spatial_dim=time_dim, window_dim=win_dim, stride=stride)
    assert packed.is_packed(out_p)
    _assert_equal_per_seq(out_p, ref, batch_dim, out_p_dim, ref_dim, win_dim, feat_dim)


def test_window_over_packed_time_static_traceable():
    # the captured regime:
    # the window buffer must be a static size,
    # and one captured graph has to cover every batch, so nothing may depend on the actual lens
    rf.select_backend_torch()
    n_seq_cap, buf, cap = 8, 200, 20
    live = [12, 5, 20]
    lens = live + [0] * (n_seq_cap - len(live))
    b_dim = Dim(n_seq_cap, name="batch")
    sd = Dim(Tensor("len", dims=[b_dim], dtype="int32", raw_tensor=torch.tensor(lens, dtype=torch.int32)), name="time")
    sd.capacity = cap
    packed_dim = Dim(buf, name="packed")
    flat = Tensor("flat", dims=[packed_dim], dtype="float32", raw_tensor=torch.arange(buf, dtype=torch.float32))
    x = packed.pack_import(flat, batch_dim=b_dim, spatial_dim=sd, packed_dim=packed_dim)
    win_dim = Dim(3, name="win")
    with rf.set_static_traceable_ctx():
        out, out_dim = rf.window(x, spatial_dim=sd, window_dim=win_dim, stride=2)
    assert packed.is_packed(out)
    raw = out.raw_tensor
    assert raw.orig_dims == (b_dim, out_dim)
    out_lens = out_dim.dyn_size_ext.copy_compatible_to_dims([b_dim]).raw_tensor
    # the buffer must be a static size that holds every sequence at capacity
    # (what one capture has to cover),
    # while still staying under the padded seqs-times-capacity product
    worst_case = n_seq_cap * -(-(cap + win_dim.dimension - 1) // 2)
    assert worst_case <= raw.packed_dim.dimension < n_seq_cap * cap, f"buffer {raw.packed_dim}"
    assert out_lens[: len(live)].tolist() == [-(-n // 2) for n in live], out_lens[: len(live)].tolist()
    assert int(out_lens[len(live)]) == 0, "padding seq must stay empty"


def test_window_dynamic_window_dim():
    # a window whose width is drawn per step:
    # the buffer follows the declared capacity and the drawn width only masks,
    # so every draw gives the same shapes, which is what one capture needs
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input(batch_size=3, seq_lens=(9, 5, 4))
    max_win, stride = 6, 2
    shapes = set()
    for drawn in (6, 4, 2):
        win_dim = Dim(rf.convert_to_tensor(drawn, dtype="int32"), name="win")
        win_dim.capacity = max_win
        out, out_dim = rf.window(
            packed.pack(x),
            spatial_dim=time_dim,
            window_dim=win_dim,
            window_left=0,
            stride=rf.convert_to_tensor(stride, dtype="int32"),
            pad_value=0.0,
        )
        assert packed.is_packed(out)
        raw = out.raw_tensor
        shapes.add((raw.packed_dim.dimension, tuple(raw.inner.raw_tensor.shape)))

        ref_win = Dim(drawn, name="ref_win")
        ref, ref_dim = rf.window(
            x, spatial_dim=time_dim, window_dim=ref_win, window_left=0, stride=stride, pad_value=0.0
        )
        a = packed.unpack(out).copy_transpose([batch_dim, out_dim, win_dim, feat_dim])
        a = a.raw_tensor.detach().cpu().numpy()[:, :, :drawn]
        e = ref.copy_transpose([batch_dim, ref_dim, ref_win, feat_dim]).raw_tensor.detach().cpu().numpy()
        lens = ref_dim.dyn_size_ext.copy_compatible_to_dims([batch_dim]).raw_tensor.cpu().numpy()
        numpy.testing.assert_equal(out_dim.dyn_size_ext.copy_compatible_to_dims([batch_dim]).raw_tensor.numpy(), lens)
        for b, n in enumerate(lens):
            numpy.testing.assert_allclose(a[b, :n], e[b, :n], rtol=1e-5, atol=1e-6, err_msg=f"draw {drawn} seq {b}")
    assert len(shapes) == 1, f"shapes vary across draws: {shapes}"


def test_slice_packed_time_shift():
    # the pad-then-slice pattern that builds chunk history: both stay packed re-layouts
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input(batch_size=3, seq_lens=(7, 5, 4))
    xp = packed.pack(x)
    padded, (pad_dim,) = rf.pad(xp, axes=[time_dim], padding=[(2, 0)], value=0.0)
    out_p, _ = rf.slice(padded, axis=pad_dim, size=time_dim, out_dim=time_dim)
    assert packed.is_packed(out_p)
    ref = rf.shift_right(x, axis=time_dim, pad_value=0.0)
    ref = rf.shift_right(ref, axis=time_dim, pad_value=0.0)
    _assert_equal_non_padded(out_p, ref, batch_dim, time_dim)


def test_merge_dims_packed_with_static():
    # un-chunking: merge the innermost packed dim with a static inner dim back to one time axis
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input(batch_size=3, seq_lens=(6, 4, 2))
    s_dim = Dim(3, name="s")
    y = rf.expand_dim(x, dim=s_dim) + rf.range_over_dim(s_dim, dtype=x.dtype)
    ref, ref_dim = rf.merge_dims(y, dims=(time_dim, s_dim))
    yp = rf.expand_dim(packed.pack(x), dim=s_dim) + rf.range_over_dim(s_dim, dtype=x.dtype)
    out_p, out_dim = rf.merge_dims(yp, dims=(time_dim, s_dim))
    assert packed.is_packed(out_p)
    _assert_equal_per_seq(out_p, ref, batch_dim, out_dim, ref_dim, feat_dim)


def test_matmul_packed_both_operands():
    # both operands packed over the same seqs (e.g. chunk-local attention scores):
    # the packed dims are batch dims of the matmul, it runs on the inners
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input(batch_size=3, seq_lens=(5, 3, 2))
    y = x * 0.5 + 1.0  # same dims, different content
    ref = rf.matmul(x, y, reduce=feat_dim, use_mask=False)  # per-frame dot product
    xp = packed.pack(x)
    yp = packed.pack(y, out_dim=xp.raw_tensor.packed_dim)
    out_p = rf.matmul(xp, yp, reduce=feat_dim, use_mask=False)
    assert packed.is_packed(out_p)
    _assert_equal_non_padded(out_p, ref, batch_dim, time_dim)


def test_gather_packed_plain_axis():
    # gather along a plain (non-packed) axis with per-frame indices: elementwise on the inner buffer
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input(batch_size=3, seq_lens=(5, 3, 2))
    s_dim = Dim(4, name="s")
    y = rf.expand_dim(x, dim=s_dim) + rf.range_over_dim(s_dim, dtype=x.dtype)
    idx = rf.cast(rf.range_over_dim(time_dim) % s_dim.dimension, "int32")
    idx.sparse_dim = s_dim
    ref = rf.gather(y, indices=idx, axis=s_dim)
    yp = rf.expand_dim(packed.pack(x), dim=s_dim) + rf.range_over_dim(s_dim, dtype=x.dtype)
    out_p = rf.gather(yp, indices=idx, axis=s_dim)
    assert packed.is_packed(out_p)
    _assert_equal_non_padded(out_p, ref, batch_dim, time_dim)


def test_cumsum_over_packed_time():
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input()
    xp = packed.pack(x)
    out_p = rf.cumsum(xp, spatial_dim=time_dim)  # segment scan over the flat buffer
    assert packed.is_packed(out_p)
    _assert_equal_non_padded(out_p, rf.cumsum(x, spatial_dim=time_dim), batch_dim, time_dim)


def test_cumsum_over_packed_time_gap():
    # gap/align frames carry junk, and a total_bound buffer has a junk tail;
    # neither may leak into a sequence's running sum.
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input(batch_size=3, seq_lens=(5, 1, 4))
    xp = packed.pack(x, gap=2, align=4, total_bound=64)
    out_p = rf.cumsum(xp, spatial_dim=time_dim)
    assert packed.is_packed(out_p)
    _assert_equal_non_padded(out_p, rf.cumsum(x, spatial_dim=time_dim), batch_dim, time_dim)


def test_cumsum_over_non_packed_dim():
    # feature is not packed, so this is a plain scan on the flat buffer, storage untouched
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input()
    xp = packed.pack(x)
    out_p = rf.cumsum(xp, spatial_dim=feat_dim)
    assert packed.is_packed(out_p)
    _assert_equal_non_padded(out_p, rf.cumsum(x, spatial_dim=feat_dim), batch_dim, time_dim)


def _repeat_case(seq_lens, dur_rows, **repeat_kwargs):
    """padded vs packed repeat on the same durations, compared on the real frames"""
    x, batch_dim, time_dim, feat_dim = _make_input(batch_size=len(seq_lens), seq_lens=seq_lens)
    dur = Tensor("dur", dims=[batch_dim, time_dim], dtype="int32", raw_tensor=torch.tensor(dur_rows, dtype=torch.int32))
    out_ref, out_dim = rf.repeat(x, in_spatial_dim=time_dim, repeats=dur, **repeat_kwargs)
    xp = packed.pack(x)
    # share the input packing, so the durations need no relayout
    durp = packed.pack(dur, dims=(batch_dim, time_dim), out_dim=xp.raw_tensor.packed_dim)
    out_p, out_dim_p = rf.repeat(xp, in_spatial_dim=time_dim, repeats=durp, out_spatial_dim=out_dim, **repeat_kwargs)
    assert packed.is_packed(out_p)
    assert out_dim_p == out_dim
    _assert_equal_non_padded(out_p, out_ref, batch_dim, out_dim)


def test_repeat_packed():
    rf.select_backend_torch()
    # includes a 0 duration (element dropped) and a one-element sequence
    _repeat_case((5, 1, 4), [[2, 1, 3, 0, 2], [4, 0, 0, 0, 0], [1, 1, 1, 5, 0]])


def test_repeat_packed_max_len_factor():
    rf.select_backend_torch()
    # row 0 expands 3.6x and gets scaled down, row 1 stays; the two sides must agree either way
    _repeat_case((5, 3), [[9, 3, 3, 2, 1], [1, 2, 1, 0, 0]], max_len_factor=2)


def test_repeat_padded_repeats():
    # repeats from creation ops (rf.random_uniform/rf.constant) come padded;
    # repeat must pack them onto the values' packing, like combine does for mixed operands
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input(batch_size=3, seq_lens=(5, 1, 4))
    dur_rows = [[2, 1, 3, 0, 2], [4, 0, 0, 0, 0], [1, 1, 1, 5, 0]]
    dur = Tensor("dur", dims=[batch_dim, time_dim], dtype="int32", raw_tensor=torch.tensor(dur_rows, dtype=torch.int32))
    out_ref, out_dim = rf.repeat(x, in_spatial_dim=time_dim, repeats=dur)
    xp = packed.pack(x)
    out_p, out_dim_p = rf.repeat(xp, in_spatial_dim=time_dim, repeats=dur, out_spatial_dim=out_dim)
    assert packed.is_packed(out_p)
    assert out_dim_p == out_dim
    _assert_equal_non_padded(out_p, out_ref, batch_dim, out_dim)


def test_gather_packed_shift_within_seq():
    # successor lookup: index is a position inside the sequence, so it must not read the next one
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input(batch_size=3, seq_lens=(5, 1, 4))
    idx = rf.range_over_dim(time_dim) + 1
    out_ref = rf.gather(x, indices=idx, axis=time_dim, clip_to_valid=True)
    xp = packed.pack(x)
    out_p = rf.gather(xp, indices=idx, axis=time_dim, clip_to_valid=True)
    assert packed.is_packed(out_p)
    _assert_equal_non_padded(out_p, out_ref, batch_dim, time_dim)


def test_gather_packed_per_seq_index_drops_the_time_dim():
    """indices without the gathered time dim select frames per sequence, so the result has no time dim"""
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input(batch_size=4, seq_lens=(7, 5, 0, 4))
    k_dim = Dim(2, name="k")
    idx_b = Tensor("idx", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor([6, 0, 0, 3], dtype=torch.int32))
    idx_bk = Tensor("idx", dims=[batch_dim, k_dim], dtype="int32")
    idx_bk.raw_tensor = torch.tensor([[6, 1], [0, 4], [0, 0], [3, 2]], dtype=torch.int32)
    beyond = Tensor("idx", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor([9, 5, 2, -1], dtype=torch.int32))
    # the sequence without frames has no row to read, its result is zero, where the padded gather reads padding
    has_frames = torch.tensor([True, True, False, True])
    for gap in (0, 2):
        xp = packed.pack(x, gap=gap)
        for idx, clip_to_valid in ((idx_b, False), (idx_bk, False), (beyond, True)):
            ref = rf.gather(x, indices=idx, axis=time_dim, clip_to_valid=clip_to_valid)
            packed._warned_fallback_ops.clear()
            out = rf.gather(xp, indices=idx, axis=time_dim, clip_to_valid=clip_to_valid)
            assert not packed._warned_fallback_ops, packed._warned_fallback_ops
            assert out.dims_set == ref.dims_set, (gap, idx.dims, out.dims)
            out = out.copy_compatible_to_dims(ref.dims).raw_tensor
            numpy.testing.assert_allclose(out[has_frames].numpy(), ref.raw_tensor[has_frames].numpy(), rtol=1e-6)
            assert not out[~has_frames].any(), (gap, idx.dims, out[~has_frames])

    # the sparse dim of the virtual tensor counts, assigned or cleared after the packing
    vocab = Dim(9, name="vocab")
    codes = Tensor("codes", dims=[batch_dim, time_dim], dtype="int32")
    codes.raw_tensor = torch.arange(28, dtype=torch.int32).reshape(4, 7) % 9
    out = rf.gather(rf.set_sparse_dim(packed.pack(codes, gap=2), vocab), indices=idx_b, axis=time_dim)
    assert out.sparse_dim == vocab, out
    codes.sparse_dim = vocab
    out = rf.gather(rf.set_sparse_dim(packed.pack(codes, gap=2), None), indices=idx_b, axis=time_dim)
    assert out.sparse_dim is None, out


def test_gather_from_a_plain_source_with_packed_indices():
    """
    indices packed over their own time dim read a plain (padded) source of the same sequences,
    e.g. padded keys at the positions the cells of a packed lattice attend:
    the indices are not unpacked, and the result takes their packing
    """
    rf.select_backend_torch()
    x, batch_dim, label_dim, feat_dim = _make_input(batch_size=3, seq_lens=(4, 2, 3))
    frame_dim = Dim(
        Tensor("frames", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor([6, 7, 3], dtype=torch.int32)),
        name="frames",
    )
    idx = Tensor("idx", dims=[batch_dim, frame_dim], dtype="int32", sparse_dim=label_dim)
    idx.raw_tensor = torch.tensor(
        [[0, 0, 1, 2, 3, 3, 0], [0, 0, 0, 1, 1, 1, 1], [2, 1, 0, 0, 0, 0, 0]], dtype=torch.int32
    )
    beyond = Tensor("idx_beyond", dims=[batch_dim, frame_dim], dtype="int32", sparse_dim=label_dim)
    beyond.raw_tensor = idx.raw_tensor + 2
    # a static number of positions per frame, e.g. the keys of the group a query attends
    group_dim = Dim(2, name="group")
    runs = rf.combine_bc(idx, "+", rf.range_over_dim(group_dim))
    runs.sparse_dim = label_dim
    for index_gap in (0, 3):
        for indices, clip_to_valid in ((idx, False), (beyond, True), (runs, True)):
            indices_p = packed.pack(indices, dims=[batch_dim, frame_dim], gap=index_gap)
            ref = rf.gather(x, indices=indices, axis=label_dim, clip_to_valid=clip_to_valid)
            packed._warned_fallback_ops.clear()
            out = rf.gather(x, indices=indices_p, axis=label_dim, clip_to_valid=clip_to_valid)
            assert not packed._warned_fallback_ops, packed._warned_fallback_ops
            assert packed.is_packed(out), out
            assert out.raw_tensor.packed_dim is indices_p.raw_tensor.packed_dim
            assert out.dims_set == ref.dims_set, (out.dims, ref.dims)
            _assert_equal_non_padded(out, ref, batch_dim, frame_dim)

    # the captured regime: bound-sized indices, the result keeps their bound
    label_dim.capacity, frame_dim.capacity = 4, 7
    indices_p = packed.pack(beyond, total_bound=24)
    with rf.set_static_traceable_ctx():
        out = rf.gather(x, indices=indices_p, axis=label_dim, clip_to_valid=True)
    assert out.raw_tensor.packed_dim.dimension == 24, out.raw_tensor
    ref = rf.gather(x, indices=beyond, axis=label_dim, clip_to_valid=True)
    _assert_equal_non_padded(out, ref, batch_dim, frame_dim)

    # the gradient reaches the source rows the valid frames read, the padded frames of the reference are masked out
    x.raw_tensor.requires_grad_(True)
    valid = (torch.arange(7)[None, :] < frame_dim.dyn_size_ext.raw_tensor[:, None])[:, :, None]
    ref = rf.gather(x, indices=idx, axis=label_dim)
    (grad_ref,) = torch.autograd.grad(((ref.raw_tensor * valid) ** 2).sum(), x.raw_tensor)
    out = packed.unpack(rf.gather(x, indices=packed.pack(idx), axis=label_dim))
    out_raw = out.copy_compatible_to_dims(ref.dims).raw_tensor
    (grad,) = torch.autograd.grad(((out_raw * valid) ** 2).sum(), x.raw_tensor)
    numpy.testing.assert_allclose(grad.numpy(), grad_ref.numpy(), rtol=1e-6)


def test_gather_packed_keeps_sparse_dim():
    # a sparse dim assigned on the virtual tensor does not reach the inner buffer,
    # so an op rewrapping from the inner must not restore the old one
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input(batch_size=2, seq_lens=(4, 2))
    vocab = Dim(7, name="vocab")
    labels = Tensor(
        "labels",
        dims=[batch_dim, time_dim],
        dtype="int32",
        raw_tensor=torch.randint(0, 7, (2, 4), dtype=torch.int32),
        sparse_dim=vocab,
    )
    lp = packed.pack(labels, dims=(batch_dim, time_dim))
    wider = Dim(8, name="vocab+1")
    lp = lp.copy()
    lp.sparse_dim = wider
    out = rf.gather(lp, indices=rf.range_over_dim(time_dim) + 1, axis=time_dim, clip_to_valid=True)
    assert out.sparse_dim == wider, f"sparse dim lost: {out.sparse_dim}"


def test_repeat_packed_static_traceable():
    # the captured regime: batch_size_bound makes the batch dim static, so the repeat buffer
    # must be a static size derived from the declared expansion factor
    rf.select_backend_torch()
    n_seq_cap, buf, cap, factor = 8, 200, 20, 4
    live = [12, 5, 20]
    lens = live + [0] * (n_seq_cap - len(live))
    b_dim = Dim(n_seq_cap, name="batch")
    sd = Dim(Tensor("len", dims=[b_dim], dtype="int32", raw_tensor=torch.tensor(lens, dtype=torch.int32)), name="time")
    sd.capacity = cap
    packed_dim = Dim(buf, name="packed")
    flat = Tensor("flat", dims=[packed_dim], dtype="int32", raw_tensor=torch.arange(buf, dtype=torch.int32))
    x = packed.pack_import(flat, batch_dim=b_dim, spatial_dim=sd, packed_dim=packed_dim)
    dur_flat = Tensor("dur", dims=[packed_dim], dtype="int32", raw_tensor=torch.ones((buf,), dtype=torch.int32) * 3)
    dur = packed.pack_import(dur_flat, batch_dim=b_dim, spatial_dim=sd, packed_dim=packed_dim)
    with rf.set_static_traceable_ctx():
        out, out_dim = rf.repeat(x, in_spatial_dim=sd, repeats=dur, max_len_factor=factor)
    raw = out.raw_tensor
    assert raw.packed_dim.dimension == buf * factor, f"buffer {raw.packed_dim} != {buf * factor}"
    out_lens = out_dim.dyn_size_ext.raw_tensor
    assert out_lens[: len(live)].tolist() == [3 * n for n in live], out_lens[: len(live)].tolist()
    assert int(out_lens[len(live)]) == 0, "padding seq must stay empty"


def test_concat_packed_separate_packings():
    # joining two streams that live in different buffers, e.g. audio + pseudo speech
    rf.select_backend_torch()
    a, batch_dim, a_dim, feat_dim = _make_input(batch_size=3, seq_lens=(5, 1, 4), seed=1)
    b_dim = Dim(
        Tensor("b_len", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor([2, 3, 0], dtype=torch.int32)),
        name="b_time",
    )
    b = Tensor(
        "b",
        dims=[batch_dim, b_dim, feat_dim],
        dtype="float32",
        raw_tensor=torch.randn(3, 3, 4, generator=torch.Generator().manual_seed(7)),
    )
    ref, out_dim = rf.concat((a, a_dim), (b, b_dim), handle_dynamic_dims=True)
    ap, bp = packed.pack(a), packed.pack(b)  # deliberately separate packings
    assert ap.raw_tensor.packed_dim != bp.raw_tensor.packed_dim
    out_p, out_dim_p = rf.concat((ap, a_dim), (bp, b_dim), handle_dynamic_dims=True, out_dim=out_dim)
    assert packed.is_packed(out_p)
    _assert_equal_non_padded(out_p, ref, batch_dim, out_dim)


def test_concat_packed_empty_source():
    # eval feeds no text stream, so one source is empty and its packed buffer has zero rows.
    # such a buffer has no last row to clip indices to, and it contributes no frames at all.
    rf.select_backend_torch()
    a, batch_dim, a_dim, feat_dim = _make_input(batch_size=3, seq_lens=(5, 1, 4), seed=1)
    b_dim = Dim(
        Tensor("b_len", dims=[batch_dim], dtype="int32", raw_tensor=torch.zeros(3, dtype=torch.int32)),
        name="b_time",
    )
    b = Tensor("b", dims=[batch_dim, b_dim, feat_dim], dtype="float32", raw_tensor=torch.zeros(3, 0, 4))
    ref, out_dim = rf.concat((a, a_dim), (b, b_dim), handle_dynamic_dims=True)
    ap, bp = packed.pack(a), packed.pack(b)
    out_p, _ = rf.concat((ap, a_dim), (bp, b_dim), handle_dynamic_dims=True, out_dim=out_dim)
    assert packed.is_packed(out_p)
    _assert_equal_non_padded(out_p, ref, batch_dim, out_dim)


def test_concat_packed_static_traceable():
    # captured regime: static batch dim and static per-stream buffers,
    # so the concat buffer must be a static size derived from the sources' content bounds
    rf.select_backend_torch()
    n_seq_cap, feat = 6, 4
    live_a, live_b = [4, 2, 5], [3, 1, 0]
    buf_a, buf_b = 40, 20
    b_dim = Dim(n_seq_cap, name="batch")
    f_dim = Dim(feat, name="feat")  # shared: a per-source dim would differ

    def mk(lens, buf, name):
        d = Dim(
            Tensor(
                f"{name}_len",
                dims=[b_dim],
                dtype="int32",
                raw_tensor=torch.tensor(lens + [0] * (n_seq_cap - len(lens)), dtype=torch.int32),
            ),
            name=name,
        )
        d.capacity = buf
        pd = Dim(buf, name=f"packed_{name}")
        flat = Tensor("flat", dims=[pd, f_dim], dtype="float32", raw_tensor=torch.randn(buf, feat))
        return packed.pack_import(flat, batch_dim=b_dim, spatial_dim=d, packed_dim=pd, feature_dim=f_dim), d

    ap, a_dim = mk(live_a, buf_a, "a")
    bp, b_sp = mk(live_b, buf_b, "b")
    with rf.set_static_traceable_ctx():
        out, out_dim = rf.concat((ap, a_dim), (bp, b_sp), handle_dynamic_dims=True)
    assert packed.is_packed(out)
    raw = out.raw_tensor
    assert raw.packed_dim.dimension == buf_a + buf_b, f"buffer {raw.packed_dim} != {buf_a + buf_b}"
    lens = out_dim.dyn_size_ext.raw_tensor
    assert lens[: len(live_a)].tolist() == [x + y for x, y in zip(live_a, live_b)], lens[:3].tolist()


def test_conformer():
    """
    The goal test: a full Conformer forward pass on packed input matches the padded path.

    Currently most of the Conformer internals (conv subsampling, attention) go through
    the unpack fallback and decay to padded storage --
    this test establishes end-to-end correctness first;
    packed attention (flash-varlen) and packed conv come incrementally.
    """
    rf.select_backend_torch()
    from returnn.frontend.encoder.conformer import ConformerEncoder, ConformerConvSubsample

    x, batch_dim, time_dim, in_dim = _make_input(batch_size=2, seq_lens=(11, 7), feat=7, seed=3)
    with rf.set_default_device_ctx("cpu"):
        rf.set_random_seed(17)
        model = ConformerEncoder(
            in_dim,
            Dim(14, name="enc"),
            ff_dim=Dim(17, name="ff"),
            input_layer=ConformerConvSubsample(
                in_dim,
                out_dims=[Dim(8, name="conv1"), Dim(8, name="conv2")],
                filter_sizes=[(3, 3), (3, 3)],
                pool_sizes=[(2, 1), (2, 1)],
            ),
            num_heads=2,
            num_layers=2,
        )
        out_ref, out_spatial_dim = model(x, in_spatial_dim=time_dim)
        # layout derived by hand for this model:
        # align 4 = total downsampling (two stride-2 pools);
        # gap 64 -> after the two stages exactly 16 left, as needed by the depthwise conv kernel 32
        # (each stage: pad consumes 1, pool divides by 2).
        xp = packed.pack(x, gap=64, align=4)
        warned_before = set(packed._warned_fallback_ops)  # isolate the warn-once bookkeeping
        packed._warned_fallback_ops.clear()
        out_p, out_spatial_dim_p = model(xp, in_spatial_dim=time_dim)
        warned_here = set(packed._warned_fallback_ops)
        packed._warned_fallback_ops.update(warned_before)
        # the whole subsample chain + depthwise convs must have run packed (no fallback warnings)
        assert "conv" not in warned_here
        assert "pad" not in warned_here
        assert "pool" not in warned_here
        if _flex_attention_usable():
            # the rel-pos self-attention must have run via the FlexAttention fast path
            assert "rel_pos_self_attention" not in warned_here
    assert out_spatial_dim == out_spatial_dim_p
    # fallbacks repack, so the encoder output must still be packed (over (batch, subsampled time))
    assert packed.is_packed(out_p)
    assert out_p.raw_tensor.orig_dims == (batch_dim, out_spatial_dim_p)
    _assert_equal_non_padded(packed.unpack(out_p), out_ref, batch_dim, out_spatial_dim, rtol=1e-4, atol=1e-5)


def test_seq_starts_cu_seqlens():
    # the layout descriptor: per-seq start offsets + flash-varlen-style cu_seqlens
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input()  # lens (5, 3)
    raw = packed.pack(x).raw_tensor
    starts, seqs_dim = raw.seq_starts()
    assert seqs_dim == batch_dim
    assert starts.raw_tensor.tolist() == [0, 5]
    cu, cu_dim = raw.cu_seqlens()
    assert cu.dtype == "int32"
    assert cu.raw_tensor.tolist() == [0, 5, 8]
    assert cu_dim.get_dim_value() == 3


def test_cu_seqlens_with_padding_seqs():
    """
    a batch dim with the real batch size as dyn size and a capacity, filled up with empty padding seqs:
    one offset per seq slot of the buffer, then the content total
    """
    rf.select_backend_torch()
    batch_size = Tensor("batch_size", dims=(), dtype="int32", raw_tensor=torch.tensor(2, dtype=torch.int32))
    batch_dim = Dim(batch_size, name="batch", kind=Dim.Types.Batch, capacity=4)
    lens = Tensor("lens", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor([5, 3, 0, 0], dtype=torch.int32))
    time_dim = Dim(lens, name="time", capacity=5)
    x = Tensor("x", dims=[batch_dim, time_dim], dtype="float32", raw_tensor=torch.zeros(4, 5))
    with rf.set_static_traceable_ctx():
        cu, _ = packed.pack(x, dims=[batch_dim, time_dim], total_bound=12).raw_tensor.cu_seqlens()
    assert cu.raw_tensor.tolist() == [0, 5, 8, 8, 8], cu.raw_tensor


def test_pack_gap_roundtrip():
    # gapped layout: gap zero-frames between the sequences in the packed buffer
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input()  # lens (5, 3)
    xp = packed.pack(x, gap=2)
    raw = xp.raw_tensor
    assert raw.gap == 2
    assert raw.packed_dim.get_dim_value() == 8 + 2 * 2
    starts, _ = raw.seq_starts()
    assert starts.raw_tensor.tolist() == [0, 7]  # 5 + gap 2
    _assert_equal_non_padded(xp, x, batch_dim, time_dim)
    # aligned layout: footprints roundup(len + gap, align), all starts multiples of align
    xa = packed.pack(x, gap=2, align=4)
    raw = xa.raw_tensor
    assert raw.packed_dim.get_dim_value() == 16  # roundup(5+2,4) + roundup(3+2,4) = 8 + 8
    starts, _ = raw.seq_starts()
    assert starts.raw_tensor.tolist() == [0, 8]
    _assert_equal_non_padded(xa, x, batch_dim, time_dim)
    # regap: cheap re-layout back to dense
    xd = packed.regap(xa, 0, align=1)
    assert xd.raw_tensor.packed_dim.get_dim_value() == 8
    _assert_equal_non_padded(xd, x, batch_dim, time_dim)


def test_conv_packed_gap():
    # packed conv: runs directly over the gapped packed buffer; layout (and packed dim) unchanged
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input()
    with rf.set_default_device_ctx("cpu"):
        rf.set_random_seed(7)
        conv = rf.Conv1d(feat_dim, Dim(6, name="out"), filter_size=3, padding="same")
        out_ref, _ = conv(x, in_spatial_dim=time_dim)
        xp = packed.pack(x, gap=1)  # required for kernel 3: ((3-1)*1+1)//2 = 1
        out_p, out_sp = conv(xp, in_spatial_dim=time_dim)
        assert out_sp == time_dim
        assert packed.is_packed(out_p)
        assert out_p.raw_tensor.packed_dim == xp.raw_tensor.packed_dim
        _assert_equal_non_padded(out_p, out_ref, batch_dim, time_dim)
        # dense (gap 0): must warn and fall back, but still be correct
        out_d, _ = conv(packed.pack(x), in_spatial_dim=time_dim)
        _assert_equal_non_padded(out_d, out_ref, batch_dim, time_dim)


def test_conv_packed_valid_dense():
    # padding "valid": every kept output window lies fully inside its own sequence
    # (windows never extend beyond the frames they are computed from),
    # so the packed conv needs NO input gap; boundary-crossing junk windows
    # land exactly in the output's gap slots (out gap = window span).
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input()
    with rf.set_default_device_ctx("cpu"):
        rf.set_random_seed(9)
        conv = rf.Conv1d(feat_dim, Dim(6, name="out"), filter_size=3, padding="valid")
        out_ref, out_time_ref = conv(x, in_spatial_dim=time_dim)
        out_p, out_time = conv(packed.pack(x), in_spatial_dim=time_dim)
        assert packed.is_packed(out_p)
        # out gap == span proves the packed fast path ran (a fallback repack would keep gap 0)
        assert out_p.raw_tensor.gap == 2
        assert out_time == out_time_ref
        _assert_equal_non_padded(out_p, out_ref, batch_dim, out_time_ref)


def test_conv_packed_gap_junk_robust():
    # "same" windows DO read into the gap, so the conv must zero the gap frames beforehand
    # (rf.where(frame_mask, x, 0)); junk in the gaps (e.g. from a previous bias add) must not leak.
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input()
    with rf.set_default_device_ctx("cpu"):
        rf.set_random_seed(11)
        conv = rf.Conv1d(feat_dim, Dim(6, name="out"), filter_size=3, padding="same")
        out_ref, _ = conv(x + 123.0, in_spatial_dim=time_dim)
        xp = packed.pack(x, gap=1) + 123.0  # elementwise also hits the gap frames: gaps now hold 123
        out_p, _ = conv(xp, in_spatial_dim=time_dim)
        assert packed.is_packed(out_p)
        assert out_p.raw_tensor.packed_dim == xp.raw_tensor.packed_dim  # fast path, layout unchanged
        _assert_equal_non_padded(out_p, out_ref, batch_dim, time_dim)


def test_conv_packed_depthwise_same_no_gap():
    """on CUDA a depthwise "same" conv masks its taps by the sequence of every frame: no gap, every layout kept"""
    if not torch.cuda.is_available():
        raise unittest.SkipTest("needs CUDA")
    if torch.__version__ < (2, 4):
        raise unittest.SkipTest("the Triton path needs torch >= 2.4")
    try:
        import triton  # noqa
    except ImportError as exc:
        raise unittest.SkipTest(f"triton not available ({exc})")
    from unittest import mock

    rf.select_backend_torch()
    lens, cap = [29, 0, 3, 17], 32
    batch_dim, feat_dim = Dim(4, name="batch"), Dim(6, name="feat")
    seq_mask = (torch.arange(cap)[None, :] < torch.tensor(lens)[:, None]).cuda()
    with rf.set_default_device_ctx("cuda"):
        rf.set_random_seed(3)
        conv = rf.Conv1d(feat_dim, feat_dim, filter_size=8, groups=feat_dim.dimension, padding="same")
    for static, opts in [
        (True, dict(total_bound=96)),  # the layout of the trainings: dense, bound buffer, lens on the device
        (True, dict(gap=2, align=4, total_bound=128)),
        (False, dict()),
        (False, dict(gap=5)),
    ]:
        sizes = Tensor("time", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor(lens, dtype=torch.int32).cuda())
        time_dim = Dim(sizes, capacity=cap)
        x_raw = torch.randn(4, cap, 6, generator=torch.Generator().manual_seed(17)).cuda().requires_grad_(True)
        x = Tensor("x", dims=[batch_dim, time_dim, feat_dim], dtype="float32", raw_tensor=x_raw)
        leaves = [x_raw, conv.filter.raw_tensor, conv.bias.raw_tensor]
        with rf.set_default_device_ctx("cuda"):
            ref, _ = conv(x + 1.0, in_spatial_dim=time_dim)
        ref_raw = ref.copy_transpose([batch_dim, time_dim, feat_dim]).raw_tensor
        ref_grads = torch.autograd.grad(ref_raw[seq_mask].square().sum(), leaves)
        # the second reference: torch conv1d on every sequence alone
        seqs_torch = {
            b: torch.nn.functional.conv1d(
                (x_raw[b, :n] + 1.0).T[None], *leaves[1:], padding="same", groups=feat_dim.dimension
            )[0].T
            for b, n in enumerate(lens)
            if n
        }
        torch_grads = torch.autograd.grad(sum(seq.square().sum() for seq in seqs_torch.values()), leaves)
        with rf.set_default_device_ctx("cuda"), rf.set_static_traceable_ctx(static):
            xp = packed.pack(x, **opts) + 1.0  # also puts junk into the frames outside the sequences
            with mock.patch.object(packed, "regap", side_effect=AssertionError("re-layout")), mock.patch.object(
                torch.nn.functional, "conv1d", side_effect=AssertionError("torch conv1d fallback")
            ):
                out_p, out_time = conv(xp, in_spatial_dim=time_dim)
        out_raw = out_p.raw_tensor
        assert out_time == time_dim and out_raw.same_packing(xp.raw_tensor), (static, opts)
        _assert_equal_non_padded(out_p, ref, batch_dim, time_dim)
        out_unpacked = packed.unpack(out_p).copy_transpose([batch_dim, time_dim, feat_dim]).raw_tensor
        for b, seq in seqs_torch.items():
            torch.testing.assert_close(out_unpacked[b, : lens[b]], seq, rtol=1e-5, atol=1e-5)
        out_inner = out_raw.inner.copy_transpose([out_raw.packed_dim, feat_dim]).raw_tensor
        frame_mask = packed._frame_mask(out_raw)
        if frame_mask is not None:
            assert not out_inner[~frame_mask.raw_tensor].any(), (static, opts)
        grads = torch.autograd.grad(out_inner.square().sum(), leaves)
        for g, g_ref, g_torch in zip(grads, ref_grads, torch_grads):
            torch.testing.assert_close(g, g_ref, rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(g, g_torch, rtol=1e-4, atol=1e-5)


def test_regap_bound_from_declared_total():
    # A static-traceable regap (the packed conv widening a too-small gap) derives its bound from the
    # total bound DECLARED at pack() time, plus the gap it adds.
    # The per-seq capacity product would instead put EVERY seq at its full capacity at once,
    # which the declared total already rules out (for loq that was 68_400 frames instead of 20_667,
    # and every downstream op inherits the regapped static shape).
    rf.select_backend_torch()
    batch_dim = Dim(2, name="batch")
    time_dim = Dim(
        Tensor("time", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor([5, 3], dtype=torch.int32)),
        capacity=8,  # static tracing needs a declared capacity
    )
    feat_dim = Dim(4, name="feat")
    x = Tensor("x", dims=[batch_dim, time_dim, feat_dim], dtype="float32")
    x.raw_tensor = torch.randn(2, 8, 4, generator=torch.Generator().manual_seed(23))  # padded to capacity
    with rf.set_default_device_ctx("cpu"):
        rf.set_random_seed(23)
        conv = rf.Conv1d(feat_dim, Dim(6, name="out"), filter_size=7, padding="same")  # span 6 -> needs gap 3
        out_ref, _ = conv(x, in_spatial_dim=time_dim)
        with rf.set_static_traceable_ctx():
            xp = packed.pack(x, gap=1, total_bound=12)
            assert xp.raw_tensor.packed_dim.dimension == 12
            out_p, _ = conv(xp, in_spatial_dim=time_dim)
            # the same packing, re-laid-out a second time: the base is the DECLARED bound,
            # never the one derived a step earlier, so the result does not depend on the path
            out_p2 = packed.regap(out_p, 3)
        assert packed.is_packed(out_p)
        # 12 + 2 seqs * ceil((3 - 1) / align 1) = 16.
        # (the per-seq capacity product would have been 2 * (8 + 3) = 22)
        assert out_p.raw_tensor.packed_dim.dimension == 16
        assert out_p.raw_tensor.gap == 3
        assert out_p2.raw_tensor.packed_dim.dimension == 16  # idempotent, not 16 + 2 * 2
        # and 16 really holds the content: footprints (5 + 3) + (3 + 3) = 14
        _assert_equal_non_padded(out_p, out_ref, batch_dim, time_dim)


def test_regap_gap_roundtrip_keeps_bound():
    # The varlen attention path densifies to gap 0 for the nested/jagged offsets and restores the
    # original layout afterwards (see _torch_sdpa_varlen_attention).
    # The bound must therefore be a function of the gap, not just grow:
    # with a one-sided delta each round trip added n_seqs frames, and after the decoder's
    # attention calls the result no longer matched a tensor that had not been through one.
    rf.select_backend_torch()
    batch_dim = Dim(2, name="batch")
    time_dim = Dim(
        Tensor("time", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor([5, 3], dtype=torch.int32)),
        capacity=8,
    )
    feat_dim = Dim(4, name="feat")
    x = Tensor("x", dims=[batch_dim, time_dim, feat_dim], dtype="float32")
    x.raw_tensor = torch.randn(2, 8, 4, generator=torch.Generator().manual_seed(5))
    with rf.set_default_device_ctx("cpu"):
        with rf.set_static_traceable_ctx():
            xp = packed.pack(x, gap=1, total_bound=14)
            assert xp.raw_tensor.packed_dim.dimension == 14
            dense = packed.regap(xp, 0)
            # a smaller gap needs less buffer: 14 - 2 seqs * 1
            assert dense.raw_tensor.packed_dim.dimension == 12
            back = packed.regap(dense, 1)
            assert back.raw_tensor.packed_dim.dimension == 14  # exactly where we started
            # and again, to catch a per-round-trip drift
            for _ in range(3):
                back = packed.regap(packed.regap(back, 0), 1)
            assert back.raw_tensor.packed_dim.dimension == 14
        _assert_equal_non_padded(back, x, batch_dim, time_dim)


def test_static_traceable_requires_static_packed_dim():
    rf.select_backend_torch()
    batch_dim = Dim(2, name="batch")
    time_dim = Dim(
        Tensor("time", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor([3, 2], dtype=torch.int32)),
        capacity=4,
    )
    feat_dim = Dim(3, name="feat")
    x = Tensor("x", dims=[batch_dim, time_dim, feat_dim], dtype="float32")
    x.raw_tensor = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3)
    layout_lens = Tensor("layout_lens", dims=[batch_dim], dtype="int32")
    layout_lens.raw_tensor = torch.tensor([4, 3], dtype=torch.int32)
    with rf.set_default_device_ctx("cpu"):
        ref = x + x
        xp = packed.pack(x, total_bound=8)
        unbound = packed.regap(xp, 1, align=1, layout_lens=layout_lens)
        assert unbound.raw_tensor.packed_dim.dimension is None
        bound = packed.regap(xp, 1, align=1, layout_lens=layout_lens, total_bound=9)
        assert bound.raw_tensor.packed_dim.dimension == 9
        for a, b in [(unbound, xp), (xp, unbound)]:
            _assert_equal_non_padded(a + b, ref, batch_dim, time_dim)
        with rf.set_static_traceable_ctx():
            for a, b in [(unbound, xp), (xp, unbound)]:
                with pytest.raises(AssertionError, match="requires a static packed dim"):
                    _ = a + b
            with pytest.raises(AssertionError, match="requires total_bound with layout_lens"):
                packed.regap(xp, 1, align=1, layout_lens=layout_lens)
            for a, b in [(bound, xp), (xp, bound)]:
                out = a + b
                assert out.raw_tensor.packed_dim == a.raw_tensor.packed_dim
                _assert_equal_non_padded(out, ref, batch_dim, time_dim)


def test_flat_content_shared_out_dim_other_bound():
    # E.g. pack_padded of the logits, then of the targets with out_dim = the flat dim of the logits:
    # the same content, but packed with another bound, so the buffer sizes differ under static tracing.
    rf.select_backend_torch()
    batch_dim = Dim(3, name="batch")
    seq_lens = torch.tensor([3, 1, 0], dtype=torch.int32)
    time_dim = Dim(Tensor("time", dims=[batch_dim], dtype="int32", raw_tensor=seq_lens), capacity=8)
    feat_dim = Dim(5, name="feat")
    mask = torch.arange(8)[None, :] < seq_lens[:, None]
    num_frames = int(seq_lens.sum())
    gen = torch.Generator().manual_seed(7)
    for opts_a, opts_b, flat_size in [
        (dict(total_bound=16), dict(total_bound=24), 16),
        (dict(total_bound=24), dict(total_bound=16), 24),
        (dict(total_bound=16), dict(total_bound=16), 16),
        (dict(gap=2, align=4, total_bound=40), dict(total_bound=16), 34),  # regap to gap 0 frees 3 * 2
    ]:
        a_raw = torch.randn(3, 8, 5, generator=gen, requires_grad=True)
        b_raw = torch.randn(3, 8, generator=gen, requires_grad=True)
        a = Tensor("a", dims=[batch_dim, time_dim, feat_dim], dtype="float32", raw_tensor=a_raw)
        b = Tensor("b", dims=[batch_dim, time_dim], dtype="float32", raw_tensor=b_raw)
        with rf.set_default_device_ctx("cpu"), rf.set_static_traceable_ctx():
            a_flat, flat_dim = rf.pack_padded(packed.pack(a, **opts_a), dims=[batch_dim, time_dim])
            b_flat, _ = rf.pack_padded(packed.pack(b, **opts_b), dims=[batch_dim, time_dim], out_dim=flat_dim)
        a_flat_raw = a_flat.copy_compatible_to_dims_raw([flat_dim, feat_dim])
        b_flat_raw = b_flat.copy_compatible_to_dims_raw([flat_dim])
        assert a_flat_raw.shape == (flat_size, 5) and b_flat_raw.shape == (flat_size,)
        torch.testing.assert_close(a_flat_raw[:num_frames], a_raw[mask])
        torch.testing.assert_close(b_flat_raw[:num_frames], b_raw[mask])
        assert not a_flat_raw[num_frames:].any() and not b_flat_raw[num_frames:].any()
        (a_flat_raw * b_flat_raw[:, None]).sum().backward()
        torch.testing.assert_close(a_raw.grad, torch.where(mask[:, :, None], b_raw[:, :, None], 0.0).expand(3, 8, 5))
        torch.testing.assert_close(b_raw.grad, torch.where(mask, a_raw.sum(dim=-1), 0.0))


def test_flat_content_bound_eager():
    # Eager: the flat dim has the content total as its size, so a bound buffer (pack total_bound) is cut to it,
    # also when the flat dim is shared with another packing or with pack_padded of a padded tensor.
    rf.select_backend_torch()
    batch_dim = Dim(3, name="batch")
    seq_lens = torch.tensor([3, 1, 0], dtype=torch.int32)
    time_dim = Dim(Tensor("time", dims=[batch_dim], dtype="int32", raw_tensor=seq_lens), capacity=8)
    feat_dim = Dim(5, name="feat")
    mask = torch.arange(8)[None, :] < seq_lens[:, None]
    gen = torch.Generator().manual_seed(7)
    for opts_a, opts_b in [  # None: the padded tensor itself
        (dict(total_bound=16), dict(total_bound=24)),
        (dict(gap=2, align=4, total_bound=40), dict()),
        (dict(total_bound=16), None),
        (None, dict(total_bound=24)),
    ]:
        a_raw = torch.randn(3, 8, 5, generator=gen, requires_grad=True)
        b_raw = torch.randn(3, 8, generator=gen, requires_grad=True)
        a = Tensor("a", dims=[batch_dim, time_dim, feat_dim], dtype="float32", raw_tensor=a_raw)
        b = Tensor("b", dims=[batch_dim, time_dim], dtype="float32", raw_tensor=b_raw)
        with rf.set_default_device_ctx("cpu"):
            a_in = a if opts_a is None else packed.pack(a, **opts_a)
            b_in = b if opts_b is None else packed.pack(b, **opts_b)
            a_flat, flat_dim = rf.pack_padded(a_in, dims=[batch_dim, time_dim])
            b_flat, _ = rf.pack_padded(b_in, dims=[batch_dim, time_dim], out_dim=flat_dim)
        a_flat_raw = a_flat.copy_compatible_to_dims_raw([flat_dim, feat_dim])
        b_flat_raw = b_flat.copy_compatible_to_dims_raw([flat_dim])
        torch.testing.assert_close(a_flat_raw, a_raw[mask])
        torch.testing.assert_close(b_flat_raw, b_raw[mask])
        (a_flat_raw * b_flat_raw[:, None]).sum().backward()
        torch.testing.assert_close(a_raw.grad, torch.where(mask[:, :, None], b_raw[:, :, None], 0.0).expand(3, 8, 5))
        torch.testing.assert_close(b_raw.grad, torch.where(mask, a_raw.sum(dim=-1), 0.0))


def _relayout_frames_cuda_graph_replay(*, compiled: bool, deterministic: bool):
    from functorch.compile import aot_function
    from returnn.torch.util.graph_capture import inductor_fw_compiler

    rf.select_backend_torch()
    n_out = 5
    # repeated slots, the dump slot (== n_out), unwritten slots; the first one is captured
    pos_seqs = [[0, 3, 3, n_out, 1, n_out, 0], [4] * 7, [n_out] * 7, [2, n_out, 0, 1, 4, 3, n_out]]
    in_dim = Dim(len(pos_seqs[0]), name="in")
    out_dim = Dim(n_out, name="out")

    def relayout(values_raw_, pos_raw_):
        values = Tensor("values", dims=[in_dim], dtype="float32", raw_tensor=values_raw_)
        pos = Tensor("pos", dims=[in_dim], dtype="int64", raw_tensor=pos_raw_)
        return packed._torch_relayout_frames(values, pos, packed_dim=in_dim, out_dim=out_dim).raw_tensor

    deterministic_prev = torch.are_deterministic_algorithms_enabled()
    warn_only_prev = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(deterministic)
    try:
        func = aot_function(relayout, fw_compiler=inductor_fw_compiler()) if compiled else relayout
        # all ones: the output is exactly the validity mask
        values_raw = torch.ones(in_dim.dimension, device="cuda")
        pos_raw = torch.tensor(pos_seqs[0], device="cuda")
        func(values_raw, pos_raw)  # warmup
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_raw = func(values_raw, pos_raw)
        for pos_seq in pos_seqs:
            pos_raw.copy_(torch.tensor(pos_seq, device="cuda"))
            graph.replay()
            mask = [slot in pos_seq for slot in range(n_out)]
            assert out_raw.tolist() == [float(v) for v in mask], f"pos {pos_seq}: got {out_raw.tolist()}"
    finally:
        torch.use_deterministic_algorithms(deterministic_prev, warn_only=warn_only_prev)


def test_relayout_frames_cuda_graph_replay():
    # CUDA graph capture of the relayout, replayed with other positions (same storage).
    # Eager, the validity mask via slot_valid[pos] = True copies a CPU scalar to the device, which fails the capture
    # ("Cannot copy between CPU and CUDA tensors during CUDA graph capture unless the CPU tensor is pinned").
    if not torch.cuda.is_available():
        raise unittest.SkipTest("needs CUDA")
    for deterministic in [False, True]:
        _relayout_frames_cuda_graph_replay(compiled=False, deterministic=deterministic)


def test_relayout_frames_cuda_graph_replay_compiled():
    # Inductor-compiled as in the torch_cuda_graph train step.
    # With deterministic algorithms, Inductor can keep the aten index_put_ of the validity mask
    # (seen with torch 2.12), with the CPU scalar as its value, which fails the capture in the same way.
    if not torch.cuda.is_available():
        raise unittest.SkipTest("needs CUDA")
    for deterministic in [False, True]:
        _relayout_frames_cuda_graph_replay(compiled=True, deterministic=deterministic)


def test_regap_grad_cuda_graph_replay_compiled_deterministic():
    # A packed forward/backward step through the regap relayout,
    # Inductor-compiled and CUDA graph captured with deterministic algorithms,
    # replayed on other lens and content, against the eager step.
    if not torch.cuda.is_available():
        raise unittest.SkipTest("needs CUDA")
    if torch.__version__ < (2, 12):
        # torch 2.7: Inductor keeps an aten scatter_reduce_ here with deterministic algorithms, not capturable
        raise unittest.SkipTest("verified with torch 2.12, another op fails the capture with torch 2.7")
    from functorch.compile import aot_function
    from returnn.torch.util.graph_capture import inductor_fw_compiler

    rf.select_backend_torch()
    n_batch, t_cap = 3, 8
    feat_dim = Dim(4, name="feat")

    def step(x_raw_, lens_raw_, w_raw_):
        batch_dim = Dim(n_batch, name="batch")
        time_dim = Dim(Tensor("time", dims=[batch_dim], dtype="int32", raw_tensor=lens_raw_), capacity=t_cap)
        x = Tensor("x", dims=[batch_dim, time_dim, feat_dim], dtype="float32", raw_tensor=x_raw_)
        w = Tensor("w", dims=[feat_dim], dtype="float32", raw_tensor=w_raw_)
        with rf.set_static_traceable_ctx():
            xp = packed.pack(x, gap=1, total_bound=n_batch * (t_cap + 1))
            y = packed.regap(xp, 3) * w
            loss = rf.reduce_sum(y * y, axis=list(y.dims))
        grads = torch.autograd.grad(loss.raw_tensor, [x_raw_, w_raw_])
        return tuple(t.detach() for t in [loss.raw_tensor, *grads])

    gen = torch.Generator().manual_seed(17)
    x_raw = torch.randn(n_batch, t_cap, feat_dim.dimension, generator=gen).to("cuda").requires_grad_()
    lens_raw = torch.tensor([8, 5, 3], dtype=torch.int32, device="cuda")
    w_raw = torch.randn(feat_dim.dimension, generator=gen).to("cuda").requires_grad_()

    deterministic_prev = torch.are_deterministic_algorithms_enabled()
    warn_only_prev = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        compiled = aot_function(step, fw_compiler=inductor_fw_compiler())
        compiled(x_raw, lens_raw, w_raw)  # warmup
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = compiled(x_raw, lens_raw, w_raw)
        for seq_lens in [[8, 5, 3], [2, 8, 6], [1, 1, 8]]:
            with torch.no_grad():
                x_raw.copy_(torch.randn(x_raw.shape, generator=gen))
            lens_raw.copy_(torch.tensor(seq_lens, dtype=torch.int32))
            graph.replay()
            expected = step(x_raw, lens_raw, w_raw)
            for name, e, a in zip(["loss", "grad x", "grad w"], expected, actual):
                numpy.testing.assert_allclose(
                    a.cpu().numpy(), e.cpu().numpy(), rtol=1e-5, atol=1e-6, err_msg=f"lens {seq_lens}, {name}"
                )
    finally:
        torch.use_deterministic_algorithms(deterministic_prev, warn_only=warn_only_prev)


def test_pack_static_traceable_requires_total_bound():
    # Without a declared bound there is nothing sound to derive a static buffer from,
    # so pack must say so instead of silently inventing the capacity product.
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input()
    with rf.set_default_device_ctx("cpu"):
        with rf.set_static_traceable_ctx():
            try:
                packed.pack(x, gap=1)
            except AssertionError as exc:
                assert "total_bound" in str(exc)
            else:
                raise Exception("pack should require total_bound under static tracing")


def test_conv_packed_strided():
    # strided packed conv: stride | align and align | gap; out layout = (lens', gap/st, align/st)
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input()  # lens (5, 3)
    with rf.set_default_device_ctx("cpu"):
        rf.set_random_seed(13)
        conv = rf.Conv1d(feat_dim, Dim(6, name="out"), filter_size=3, padding="same", strides=2)
        out_ref, out_time_ref = conv(x, in_spatial_dim=time_dim)
        xp = packed.pack(x, gap=2, align=2)
        out_p, out_time = conv(xp, in_spatial_dim=time_dim)
        assert out_time == out_time_ref
        assert packed.is_packed(out_p)
        raw = out_p.raw_tensor
        assert raw.gap == 1 and raw.align == 1  # (gap 2, align 2) / stride 2
        _assert_equal_non_padded(out_p, out_ref, batch_dim, out_time_ref)


def test_pad_packed_inplace():
    # right-pad of the packed time dim: in-place, the new frames come out of the gap
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input()
    xp = packed.pack(x, gap=2)
    padded_p, (out_time,) = rf.pad(xp, axes=[time_dim], padding=[(0, 1)], value=0.0)
    assert packed.is_packed(padded_p)
    raw = padded_p.raw_tensor
    assert raw.packed_dim == xp.raw_tensor.packed_dim  # same buffer, in place
    assert raw.gap == 1
    ref, _ = rf.pad(x, axes=[time_dim], padding=[(0, 1)], value=0.0)
    _assert_equal_non_padded(padded_p, ref, batch_dim, out_time)


def test_softmax_over_packed_time():
    # segment softmax: normalizing over the packed spatial dim runs directly on packed data,
    # no masking involved (padded frames do not exist in packed storage).
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input()
    xp = packed.pack(x)
    out_p = rf.softmax(xp, axis=time_dim)
    assert packed.is_packed(out_p)
    _assert_equal_non_padded(out_p, rf.softmax(x, axis=time_dim), batch_dim, time_dim)
    out_p = rf.log_softmax(xp, axis=time_dim)
    assert packed.is_packed(out_p)
    _assert_equal_non_padded(out_p, rf.log_softmax(x, axis=time_dim), batch_dim, time_dim)


def test_transformer_aed():
    """
    Standard Transformer AED: encoder + decoder + cross-attention.

    Two different packings are involved:
    the encoder side is packed over (batch, enc_time),
    the decoder side over (batch, dec_time),
    and the cross-attention mixes them.
    """
    rf.select_backend_torch()
    from returnn.frontend.encoder.transformer import TransformerEncoder
    from returnn.frontend.decoder.transformer import TransformerDecoder

    # torch/device limits can leave NO packed sdpa fast path (e.g. torch<2.5 on cpu:
    # no flash, no NJT-cpu sdpa, no flex) -- allow the gated unpack fallback;
    # this test checks correctness, the fast paths are asserted by the benches.
    packed.set_allowed_fallbacks({"scaled_dot_product_attention"})

    batch_dim = Dim(2, name="batch")
    enc_time = Dim(
        Tensor("enc_time", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor([7, 5], dtype=torch.int32))
    )
    dec_time = Dim(
        Tensor("dec_time", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor([5, 3], dtype=torch.int32))
    )
    src_vocab = Dim(13, name="src_vocab")
    tgt_vocab = Dim(11, name="tgt_vocab")
    gen = torch.Generator().manual_seed(5)
    src = Tensor("src", dims=[batch_dim, enc_time], dtype="int32", sparse_dim=src_vocab)
    src.raw_tensor = torch.randint(0, 13, (2, 7), dtype=torch.int32, generator=gen)
    tgt = Tensor("tgt", dims=[batch_dim, dec_time], dtype="int32", sparse_dim=tgt_vocab)
    tgt.raw_tensor = torch.randint(0, 11, (2, 5), dtype=torch.int32, generator=gen)

    with rf.set_default_device_ctx("cpu"):
        rf.set_random_seed(23)
        model_dim = Dim(12, name="model")
        encoder = TransformerEncoder(src_vocab, model_dim, num_layers=2, num_heads=2, dropout=0.0, att_dropout=0.0)
        decoder = TransformerDecoder(
            model_dim,
            tgt_vocab,
            model_dim,
            ff_dim=Dim(19, name="dec-ff"),
            num_layers=2,
            num_heads=2,
            dropout=0.0,
            att_dropout=0.0,
        )

        def _fwd(src_t, tgt_t):
            enc_out = encoder(src_t, spatial_dim=enc_time)
            enc_state = decoder.transform_encoder(enc_out, axis=enc_time)
            logits, _ = decoder(
                tgt_t,
                spatial_dim=dec_time,
                state=decoder.default_initial_state(batch_dims=[batch_dim]),
                encoder=enc_state,
            )
            return logits

        logits_ref = _fwd(src, tgt)
        logits_p = _fwd(packed.pack(src), packed.pack(tgt))
        # gapped encoder: the cross-attention K/V then carries gap frames
        # -- the realistic conv-subsampled Conformer encoder feeding a Transformer decoder.
        # The varlen path must strip them and build separate query / kv offsets.
        logits_pg = _fwd(packed.pack(src, gap=8, align=2), packed.pack(tgt))
    assert packed.is_packed(logits_p)  # output side follows the decoder packing
    assert logits_p.raw_tensor.orig_dims == (batch_dim, dec_time)
    _assert_equal_non_padded(logits_p, logits_ref, batch_dim, dec_time, rtol=1e-4, atol=1e-5)
    assert packed.is_packed(logits_pg)
    _assert_equal_non_padded(logits_pg, logits_ref, batch_dim, dec_time, rtol=1e-4, atol=1e-5)
    packed.set_allowed_fallbacks(None)


def test_batch_norm_packed_gapped_train():
    # batch_norm statistics must ignore gap frames: on a gapped layout in training,
    # the packed impl re-layouts to dense internally (see _DENSE_ONLY_INNER_OPS).
    # Compare against the dense packed run, which is the known-correct masked behavior
    # (note: the padded path with use_mask=False would include padding frames in the statistics).
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input(seq_lens=(5, 3), feat=4, seed=8)
    with rf.set_default_device_ctx("cpu"):
        rf.set_random_seed(3)
        bn_dense = rf.BatchNorm(feat_dim, use_mask=False)
        bn_gapped = rf.BatchNorm(feat_dim, use_mask=False)
        with rf.get_run_ctx().train_flag_ctx(True):
            out_dense = bn_dense(packed.pack(x))
            out_gapped = bn_gapped(packed.pack(x, gap=3, align=2))
        assert packed.is_packed(out_dense)
        assert packed.is_packed(out_gapped)
    _assert_equal_non_padded(out_gapped, packed.unpack(out_dense), batch_dim, time_dim)
    for p_dense, p_gapped in [
        (bn_dense.running_mean, bn_gapped.running_mean),
        (bn_dense.running_variance, bn_gapped.running_variance),
    ]:
        numpy.testing.assert_allclose(
            p_dense.raw_tensor.detach().numpy(), p_gapped.raw_tensor.detach().numpy(), rtol=1e-5, atol=1e-6
        )


def test_batch_norm_packed_gapped_half_stats():
    """the batch norm statistics of a half precision packed input sum in float32, like torch's reference"""
    rf.select_backend_torch()
    batch_dim = Dim(2, name="batch")
    lens = torch.tensor([40960, 40960], dtype=torch.int32)
    time_dim = Dim(Tensor("time", dims=[batch_dim], dtype="int32", raw_tensor=lens))
    feat_dim = Dim(2, name="feat")
    raw = torch.randn(2, 40960, 2, generator=torch.Generator().manual_seed(5)).to(torch.float16)
    x = Tensor("x", dims=[batch_dim, time_dim, feat_dim], dtype="float16", raw_tensor=raw)
    with rf.set_default_device_ctx("cpu"):
        bn = rf.BatchNorm(feat_dim, use_mask=False)
        with rf.get_run_ctx().train_flag_ctx(True):
            out = bn(packed.pack(x, gap=2))
    assert bool(torch.isfinite(bn.running_mean.raw_tensor).all()), bn.running_mean.raw_tensor
    assert bool(torch.isfinite(bn.running_variance.raw_tensor).all()), bn.running_variance.raw_tensor
    ref = torch.nn.functional.batch_norm(
        raw.float().reshape(-1, 2), None, None, bn.gamma.raw_tensor, bn.beta.raw_tensor, training=True, eps=bn.eps
    )
    expected = Tensor("ref", dims=x.dims, dtype="float32", raw_tensor=ref.reshape(2, 40960, 2))
    _assert_equal_non_padded(out, expected, batch_dim, time_dim, rtol=1e-2, atol=1e-2)
    assert out.dtype == "float16"


def test_batch_norm_packed_gapped_float64():
    """float64 input keeps float64 statistics, like torch's reference"""
    rf.select_backend_torch()
    batch_dim = Dim(2, name="batch")
    lens = torch.tensor([300, 200], dtype=torch.int32)
    time_dim = Dim(Tensor("time", dims=[batch_dim], dtype="int32", raw_tensor=lens))
    feat_dim = Dim(3, name="feat")
    # a small spread on a large offset, not resolvable in float32
    raw = torch.randn(2, 300, 3, generator=torch.Generator().manual_seed(1), dtype=torch.float64) * 1e-3 + 1e4
    x = Tensor("x", dims=[batch_dim, time_dim, feat_dim], dtype="float64", raw_tensor=raw)
    with rf.set_default_device_ctx("cpu"):
        bn = rf.BatchNorm(feat_dim, use_mask=False, affine=False)
        with rf.get_run_ctx().train_flag_ctx(True):
            out = bn(packed.pack(x, gap=2))
    ref = torch.zeros_like(raw)
    valid = torch.cat([raw[0, :300], raw[1, :200]])
    ref_valid = torch.nn.functional.batch_norm(valid, None, None, training=True, eps=bn.eps)
    ref[0, :300], ref[1, :200] = ref_valid[:300], ref_valid[300:]
    expected = Tensor("ref", dims=x.dims, dtype="float64", raw_tensor=ref)
    _assert_equal_non_padded(out, expected, batch_dim, time_dim, rtol=1e-6, atol=1e-6)
    assert out.dtype == "float64"


def test_conformer_mixed_parity_lens():
    # Real-data case: seq lens NOT multiples of the total subsample factor.
    # The strided pool output layout is then not expressible in the (lens, gap, align) form;
    # it gets re-layouted into the closed form (one extra gather) and must STAY packed.
    rf.select_backend_torch()
    from returnn.frontend.encoder.conformer import ConformerEncoder, ConformerConvSubsample

    x, batch_dim, time_dim, in_dim = _make_input(batch_size=3, seq_lens=(11, 10, 7), feat=7, seed=4)
    with rf.set_default_device_ctx("cpu"):
        rf.set_random_seed(17)
        model = ConformerEncoder(
            in_dim,
            Dim(14, name="enc"),
            ff_dim=Dim(17, name="ff"),
            input_layer=ConformerConvSubsample(
                in_dim,
                out_dims=[Dim(8, name="conv1"), Dim(8, name="conv2")],
                filter_sizes=[(3, 3), (3, 3)],
                pool_sizes=[(2, 1), (2, 1)],
            ),
            num_heads=2,
            num_layers=2,
        )
        out_ref, out_spatial_dim = model(x, in_spatial_dim=time_dim)
        xp = packed.pack(x, gap=64, align=4)
        out_p, out_spatial_dim_p = model(xp, in_spatial_dim=time_dim)
    assert out_spatial_dim == out_spatial_dim_p
    assert packed.is_packed(out_p)
    _assert_equal_non_padded(out_p, out_ref, batch_dim, out_spatial_dim)


def test_mixed_operand_order():
    # plain-first mixed binary ops (plain * packed):
    # the base Backend.combine/compare re-dispatch to the higher-priority backend
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input()
    plain = Tensor("y", dims=[feat_dim], dtype="float32")
    plain.raw_tensor = torch.randn(feat_dim.dimension, generator=torch.Generator().manual_seed(7))
    xp = packed.pack(x)
    for out_p, out_ref in [
        (plain * xp, plain * x),
        (plain + xp, plain + x),
        (1.0 - xp, 1.0 - x),
        (plain < xp, plain < x),
    ]:
        assert packed.is_packed(out_p)
        _assert_equal_non_padded(out_p, out_ref, batch_dim, time_dim)


def test_compare_packs_a_plain_operand_over_the_packed_dims():
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input(batch_size=3, seq_lens=(7, 5, 4))
    gen = torch.Generator().manual_seed(7)
    targets = Tensor("targets", dims=[batch_dim, time_dim], dtype="int32", sparse_dim=feat_dim)
    targets.raw_tensor = torch.randint(0, feat_dim.dimension, (3, 7), dtype=torch.int32, generator=gen)
    per_seq = Tensor("per_seq", dims=[batch_dim], dtype="int32")
    per_seq.raw_tensor = torch.randint(0, feat_dim.dimension, (3,), dtype=torch.int32, generator=gen)
    argmax = rf.reduce_argmax(x, axis=feat_dim)
    argmax_p = rf.reduce_argmax(packed.pack(x), axis=feat_dim)
    packed._warned_fallback_ops.clear()
    for out_p, out_ref in [
        (argmax_p != targets, argmax != targets),
        (per_seq < argmax_p, per_seq < argmax),
    ]:
        assert packed.is_packed(out_p)
        _assert_equal_non_padded(out_p, out_ref, batch_dim, time_dim)
    assert not packed._warned_fallback_ops


def test_plain_operand_over_the_packed_dims_is_packed_alike():
    # a plain tensor arg over the packed dims is data over frames:
    # it is packed alike, and the op runs on the packed data, without the unpack fallback
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input(batch_size=3, seq_lens=(7, 5, 4))
    gen = torch.Generator().manual_seed(7)
    k_dim = Dim(2, name="k")
    targets = Tensor("targets", dims=[batch_dim, time_dim], dtype="int32", sparse_dim=feat_dim)
    targets.raw_tensor = torch.randint(0, feat_dim.dimension, (3, 7), dtype=torch.int32, generator=gen)
    per_seq = Tensor("per_seq", dims=[batch_dim], dtype="int32")
    per_seq.raw_tensor = torch.randint(0, feat_dim.dimension, (3,), dtype=torch.int32, generator=gen)
    scale = Tensor("scale", dims=[batch_dim, time_dim], dtype="float32")
    scale.raw_tensor = torch.rand(3, 7, generator=gen)
    table = Tensor("table", dims=[batch_dim, feat_dim], dtype="float32")
    table.raw_tensor = torch.randn(3, feat_dim.dimension, generator=gen)
    block = Tensor("block", dims=[batch_dim, k_dim], dtype="float32")
    block.raw_tensor = torch.randn(3, 2, generator=gen)

    def _ops(x_: Tensor):
        argmax = rf.reduce_argmax(x_, axis=feat_dim)
        return {
            "compare": argmax != targets,
            "compare, plain first": targets != argmax,
            "compare, per seq": per_seq < argmax,
            "combine": x_ * scale,
            "where": rf.where(scale > 0.5, x_, scale),
            "cross_entropy": rf.cross_entropy(estimated=x_, target=targets, axis=feat_dim, estimated_type="logits"),
            "concat": rf.concat((x_, feat_dim), (block, k_dim), allow_broadcast=True)[0],
            "gather, per seq table": rf.gather(table, indices=argmax, axis=feat_dim, clip_to_valid=True),
            "gather, plain source": rf.gather(x, indices=argmax, axis=feat_dim),
            "stack": rf.stack([argmax, targets], out_dim=k_dim)[0],
        }

    refs = _ops(x)
    for opts in [dict(), dict(gap=2, align=4), dict(total_bound=24)]:
        packed._warned_fallback_ops.clear()
        outs = _ops(packed.pack(x, **opts))
        for name, out_ref in refs.items():
            assert packed.is_packed(outs[name]), name
            _assert_equal_non_padded(outs[name], out_ref, batch_dim, time_dim)
        assert not packed._warned_fallback_ops


def test_rel_pos_self_attention_packed():
    # Conformer-style rel-pos self-attention: on packed input this runs via the FlexAttention fast path
    # (document block mask + rel-pos score_mod over the flat packed buffer).
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input(seq_lens=(9, 6), feat=8, seed=11)
    with rf.set_default_device_ctx("cpu"):
        rf.set_random_seed(23)
        att = rf.RelPosSelfAttention(
            feat_dim,
            proj_dim=feat_dim,
            key_dim_total=Dim(8, name="key_tot"),
            value_dim_total=Dim(8, name="val_tot"),
            num_heads=2,
            att_dropout=0.0,
        )
        out_ref = att(x, axis=time_dim)
        xp = packed.pack(x, gap=4)  # some gap, to also cover the regap inside the fast path
        warned_before = set(packed._warned_fallback_ops)  # isolate the warn-once bookkeeping
        packed._warned_fallback_ops.clear()
        out_p = att(xp, axis=time_dim)
        warned_here = set(packed._warned_fallback_ops)
        packed._warned_fallback_ops.update(warned_before)
        assert packed.is_packed(out_p)
        if _flex_attention_usable():
            # must have taken the FlexAttention fast path (works eagerly on CPU too)
            assert "rel_pos_self_attention" not in warned_here
    _assert_equal_non_padded(out_p, out_ref, batch_dim, time_dim)


def test_aed_aux_ctc_stripped_real_model():
    """
    Stripped-down version of a real AED training setup:
    Conformer with strided subsampling (1,1)/(3,1)/(2,1) -- total time downsampling 6 --
    relu_square FF without bias,
    Transformer decoder with RMSNorm + rotary causal self-attention + gated FF,
    aux CTC on the encoder output,
    and seq lens NOT multiples of the downsampling factor (per-seq strided re-layout).

    Covers the integration issues found with the real model:
    per-spatial-dim padding lists in the strided subsampling convs,
    ctc_loss routing (unpack fallback),
    log_softmax feature_dim preservation (the CTC loss checks it),
    plain-first matmul operand order,
    and dtype handling under autocast (smoke).
    (The CUDA flash-varlen specifics, e.g. the contiguous-last-dim guard,
    are covered by the benchmark job's attention-path assert instead.)

    The known-missing packed impls are tracked as warnings, and the exact set is asserted:
    nothing else may fall back.
    """
    rf.select_backend_torch()
    from returnn.frontend.encoder.conformer import (
        ConformerEncoder,
        ConformerEncoderLayer,
        ConformerConvSubsample,
        ConformerPositionwiseFeedForward,
    )
    from returnn.frontend.decoder.transformer import TransformerDecoder, FeedForwardGated

    if not _flex_attention_usable():
        # then no packed sdpa fast path at all (e.g. torch<2.5 cpu): gated unpack fallback
        packed.set_allowed_fallbacks({"scaled_dot_product_attention"})

    # seq lens with distinct residues mod 6 (the total downsampling): per-seq strided re-layout
    x, batch_dim, time_dim, in_dim = _make_input(batch_size=3, seq_lens=(29, 22, 15), feat=8, seed=6)
    vocab_dim = Dim(11, name="vocab")
    wb_vocab_dim = Dim(12, name="vocab_wb")  # + blank
    tgt_time = Dim(
        Tensor("tgt_time", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor([3, 2, 2], dtype=torch.int32))
    )
    targets = Tensor("targets", dims=[batch_dim, tgt_time], dtype="int32", sparse_dim=vocab_dim)
    targets.raw_tensor = torch.randint(0, 11, (3, 3), dtype=torch.int32, generator=torch.Generator().manual_seed(8))

    with rf.set_default_device_ctx("cpu"):
        rf.set_random_seed(31)
        enc_dim = Dim(16, name="enc")
        encoder = ConformerEncoder(
            in_dim,
            enc_dim,
            ff_dim=Dim(24, name="enc-ff"),
            input_layer=ConformerConvSubsample(
                in_dim,
                out_dims=[Dim(4, name="conv1"), Dim(4, name="conv2"), Dim(4, name="conv3")],
                filter_sizes=[(3, 3), (3, 3), (3, 3)],
                pool_sizes=[(1, 2)],
                strides=[(1, 1), (3, 1), (2, 1)],  # total time downsampling 6
            ),
            encoder_layer=rf.build_dict(
                ConformerEncoderLayer,
                ff=rf.build_dict(
                    ConformerPositionwiseFeedForward, activation=rf.build_dict(rf.relu_square), with_bias=False
                ),
                num_heads=2,
            ),
            num_layers=2,
        )
        decoder = TransformerDecoder(
            enc_dim,
            vocab_dim,
            Dim(16, name="dec"),
            num_layers=2,
            num_heads=2,
            norm=rf.build_dict(rf.RMSNorm),
            ff=rf.build_dict(FeedForwardGated),
            layer_opts=dict(self_att=rf.build_dict(rf.RotaryPosCausalSelfAttention, with_bias=False)),
            dropout=0.0,
            att_dropout=0.0,
        )
        aux_logits = rf.Linear(enc_dim, wb_vocab_dim)

        def _losses(feats_t, targets_t):
            enc_out, enc_spatial = encoder(feats_t, in_spatial_dim=time_dim)
            log_probs = rf.log_softmax(aux_logits(enc_out), axis=wb_vocab_dim)
            # log_softmax must preserve the feature dim (the CTC loss checks it)
            assert log_probs.feature_dim == wb_vocab_dim
            ctc = rf.ctc_loss(
                logits=log_probs,
                logits_normalized=True,
                targets=targets,  # stays plain, the loss unpacks anyway
                input_spatial_dim=enc_spatial,
                targets_spatial_dim=tgt_time,
                blank_index=wb_vocab_dim.dimension - 1,
            )
            ctc_sum = rf.reduce_sum(ctc, axis=list(ctc.dims))
            enc_state = decoder.transform_encoder(enc_out, axis=enc_spatial)
            logits, _ = decoder(
                targets_t,
                spatial_dim=tgt_time,
                state=decoder.default_initial_state(batch_dims=[batch_dim]),
                encoder=enc_state,
            )
            ce = rf.cross_entropy(estimated=logits, target=targets_t, axis=vocab_dim, estimated_type="logits")
            ce_sum = rf.reduce_sum(ce, axis=list(ce.dims))
            return ctc_sum, ce_sum

        ctc_ref, ce_ref = _losses(x, targets)

        # isolate this test's fallback warnings (the warn-once bookkeeping is global)
        warned_before = set(packed._warned_fallback_ops)
        packed._warned_fallback_ops.clear()
        packed.attention_path_counts.clear()
        # align 6 = total downsampling; gap 96 -> 16 at the subsampled rate, as the depthwise conv kernel 32 needs
        ctc_p, ce_p = _losses(packed.pack(x, gap=96, align=6), packed.pack(targets))
        warned_here = set(packed._warned_fallback_ops)
        packed._warned_fallback_ops.update(warned_before)

        for name, ref_t, p_t in [("ctc", ctc_ref, ctc_p), ("ce", ce_ref, ce_p)]:
            ref_v, p_v = float(ref_t.raw_tensor), float(p_t.raw_tensor)
            assert abs(ref_v - p_v) / max(abs(ref_v), 1e-6) < 1e-4, f"{name} loss: padded {ref_v} vs packed {p_v}"

        # NOTHING may fall back or even re-layout:
        # strided-conv outputs use per-seq layout lens (no strided-out gather),
        # and ctc_loss runs natively packed (FastBaumWelchPackedOp).
        expected = set()
        if _flex_attention_usable():
            assert warned_here == expected, f"unexpected fallbacks: {warned_here}"
            # 2 enc layers rel-pos flex; 2 dec layers x (self + cross) flex with document mask
            assert dict(packed.attention_path_counts) == {"rel_pos_flex": 2, "flex_doc": 4}
        else:
            assert expected <= warned_here, f"missing expected fallbacks: {expected - warned_here}"

        # plain-first matmul (plain a x packed b): must dispatch to the packed backend and stay packed
        w = Tensor("w", dims=[in_dim], dtype="float32")
        w.raw_tensor = torch.randn(in_dim.dimension, generator=torch.Generator().manual_seed(9))
        mm_p = rf.matmul(w, packed.pack(x), reduce=in_dim)
        assert packed.is_packed(mm_p)
        _assert_equal_non_padded(mm_p, rf.matmul(w, x, reduce=in_dim), batch_dim, time_dim)

        # autocast smoke: dtype handling, e.g. activations on the fp32 autocast list (relu_square -> pow)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            ctc_a, ce_a = _losses(packed.pack(x, gap=96, align=6), packed.pack(targets))
        assert numpy.isfinite(float(ctc_a.raw_tensor)) and numpy.isfinite(float(ce_a.raw_tensor))
    packed.set_allowed_fallbacks(None)


def test_ctc_loss_packed_native():
    # Packed CTC via the native packed fast-baum-welch op (FastBaumWelchPackedOp):
    # loss and logits grads must match the padded path (torch F.ctc_loss).
    rf.select_backend_torch()
    batch_dim = Dim(3, name="batch")
    time_dim = Dim(
        Tensor("time", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor([9, 7, 4], dtype=torch.int32))
    )
    vocab_dim = Dim(6, name="vocab")
    blank_index = 5
    tgt_time = Dim(
        Tensor("tgt_time", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor([4, 3, 2], dtype=torch.int32))
    )
    targets = Tensor("targets", dims=[batch_dim, tgt_time], dtype="int32", sparse_dim=vocab_dim)
    targets.raw_tensor = torch.randint(0, 5, (3, 4), dtype=torch.int32, generator=torch.Generator().manual_seed(3))
    logits_raw = torch.randn(3, 9, 6, generator=torch.Generator().manual_seed(12))

    def _loss(raw_leaf, pack_gap=None, targets_=targets, targets_spatial_dim=tgt_time):
        logits = Tensor("logits", dims=[batch_dim, time_dim, vocab_dim], dtype="float32", feature_dim_axis=2)
        logits.raw_tensor = raw_leaf
        if pack_gap is not None:
            logits = packed.pack(logits, gap=pack_gap)
        return rf.ctc_loss(
            logits=logits,
            targets=targets_,
            input_spatial_dim=time_dim,
            targets_spatial_dim=targets_spatial_dim,
            blank_index=blank_index,
        )

    leaf_ref = logits_raw.clone().requires_grad_(True)
    loss_ref = _loss(leaf_ref)  # padded: torch F.ctc_loss
    rf.reduce_sum(loss_ref, axis=batch_dim).raw_tensor.backward()

    warned_before = set(packed._warned_fallback_ops)
    packed._warned_fallback_ops.clear()
    leaf_p = logits_raw.clone().requires_grad_(True)
    loss_p = _loss(leaf_p, pack_gap=0)
    assert "ctc_loss" not in packed._warned_fallback_ops  # must have taken the native packed path
    packed._warned_fallback_ops.update(warned_before)
    assert not packed.is_packed(loss_p) and loss_p.dims == (batch_dim,)
    rf.reduce_sum(loss_p, axis=batch_dim).raw_tensor.backward()

    numpy.testing.assert_allclose(
        loss_p.raw_tensor.detach().numpy(), loss_ref.raw_tensor.detach().numpy(), rtol=1e-4, atol=1e-5
    )
    mask = rf.sequence_mask([batch_dim, time_dim]).copy_compatible_to_dims([batch_dim, time_dim]).raw_tensor.numpy()
    numpy.testing.assert_allclose(leaf_p.grad.numpy()[mask], leaf_ref.grad.numpy()[mask], rtol=1e-4, atol=1e-5)

    # gapped packing: the native op reads each seq at its start offset (no regap) -> same loss + grads
    packed._warned_fallback_ops.clear()
    leaf_pg = logits_raw.clone().requires_grad_(True)
    loss_pg = _loss(leaf_pg, pack_gap=3)
    assert "ctc_loss" not in packed._warned_fallback_ops  # native packed path, no unpack fallback
    packed._warned_fallback_ops.update(warned_before)
    rf.reduce_sum(loss_pg, axis=batch_dim).raw_tensor.backward()
    numpy.testing.assert_allclose(
        loss_pg.raw_tensor.detach().numpy(), loss_ref.raw_tensor.detach().numpy(), rtol=1e-4, atol=1e-5
    )
    numpy.testing.assert_allclose(leaf_pg.grad.numpy()[mask], leaf_ref.grad.numpy()[mask], rtol=1e-4, atol=1e-5)

    # gapped input: re-layouted to dense internally, the loss must be the same
    loss_g = _loss(logits_raw.clone(), pack_gap=3)
    numpy.testing.assert_allclose(
        loss_g.raw_tensor.detach().numpy(), loss_ref.raw_tensor.detach().numpy(), rtol=1e-4, atol=1e-5
    )

    # a target length shared by all sequences has no batch dim, it holds for every sequence all the same
    tgt_shared = Dim(Tensor("tgt_shared", dims=[], dtype="int32", raw_tensor=torch.tensor(2, dtype=torch.int32)))
    targets_shared = Tensor("targets", dims=[batch_dim, tgt_shared], dtype="int32", sparse_dim=vocab_dim)
    targets_shared.raw_tensor = targets.raw_tensor[:, :2]
    shared = dict(targets_=targets_shared, targets_spatial_dim=tgt_shared)
    loss_ref = _loss(logits_raw.clone(), **shared)
    loss_s = _loss(logits_raw.clone(), pack_gap=0, **shared)
    numpy.testing.assert_allclose(
        loss_s.raw_tensor.detach().numpy(), loss_ref.raw_tensor.detach().numpy(), rtol=1e-4, atol=1e-5
    )


def test_ctc_best_path_packed_native():
    """the path of packed logits comes back in their packing, with blank on the frames outside the sequences"""
    rf.select_backend_torch()
    batch_dim = Dim(3, name="batch")
    lens = torch.tensor([9, 7, 4], dtype=torch.int32)
    time_dim = Dim(Tensor("time", dims=[batch_dim], dtype="int32", raw_tensor=lens))
    vocab_dim = Dim(6, name="vocab")
    blank_index = 5
    tgt_time = Dim(
        Tensor("tgt_time", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor([4, 3, 2], dtype=torch.int32))
    )
    targets = Tensor("targets", dims=[batch_dim, tgt_time], dtype="int32", sparse_dim=vocab_dim)
    targets.raw_tensor = torch.randint(0, 5, (3, 4), dtype=torch.int32, generator=torch.Generator().manual_seed(3))
    logits = Tensor("logits", dims=[batch_dim, time_dim, vocab_dim], dtype="float32", feature_dim_axis=2)
    logits.raw_tensor = torch.randn(3, 9, 6, generator=torch.Generator().manual_seed(12))

    def _path(logits_, targets_, targets_spatial_dim=tgt_time):
        return rf.ctc_best_path(
            logits=logits_,
            targets=targets_,
            input_spatial_dim=time_dim,
            targets_spatial_dim=targets_spatial_dim,
            blank_index=blank_index,
        )

    ref = _path(logits, targets).copy_compatible_to_dims_raw([batch_dim, time_dim])
    mask = rf.sequence_mask([batch_dim, time_dim]).copy_compatible_to_dims_raw([batch_dim, time_dim])
    warned_before = set(packed._warned_fallback_ops)
    for gap, pack_targets in ((0, False), (3, True)):
        packed._warned_fallback_ops.clear()
        logits_p = packed.pack(logits, gap=gap)
        path = _path(logits_p, packed.pack(targets, gap=1) if pack_targets else targets)
        assert "ctc_best_path" not in packed._warned_fallback_ops
        assert packed.is_packed(path) and path.raw_tensor.packed_dim is logits_p.raw_tensor.packed_dim, path
        assert path.dims_set == {batch_dim, time_dim} and path.sparse_dim == vocab_dim, path
        out = packed.unpack(path).copy_compatible_to_dims_raw([batch_dim, time_dim])
        torch.testing.assert_close(out[mask], ref[mask])
        # the gap frames hold blank
        buffer = path.raw_tensor.inner.raw_tensor
        starts = path.raw_tensor.seq_starts()[0].raw_tensor
        content = torch.zeros(buffer.shape[0], dtype=torch.bool)
        for b in range(3):
            content[starts[b] : starts[b] + lens[b]] = True
        assert (buffer[~content] == blank_index).all(), buffer
    packed._warned_fallback_ops.update(warned_before)

    # a target length shared by all sequences has no batch dim, it holds for every sequence all the same
    tgt_shared = Dim(Tensor("tgt_shared", dims=[], dtype="int32", raw_tensor=torch.tensor(2, dtype=torch.int32)))
    targets_shared = Tensor("targets", dims=[batch_dim, tgt_shared], dtype="int32", sparse_dim=vocab_dim)
    targets_shared.raw_tensor = targets.raw_tensor[:, :2]
    ref = _path(logits, targets_shared, tgt_shared).copy_compatible_to_dims_raw([batch_dim, time_dim])
    out = packed.unpack(_path(packed.pack(logits), targets_shared, tgt_shared))
    torch.testing.assert_close(out.copy_compatible_to_dims_raw([batch_dim, time_dim])[mask], ref[mask])


def test_rel_pos_self_attention_per_seq_grad():
    # The per-seq CPU path (the train-mode dropout case, where flex bails):
    # called directly with att_dropout=0 for determinism, it must match the padded
    # reference exactly -- outputs AND grads (q/k/v inputs, pos_emb, biases).
    rf.select_backend_torch()
    batch_dim = Dim(3, name="batch")
    time_dim = Dim(
        Tensor("time", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor([9, 6, 4], dtype=torch.int32))
    )
    # kv over its own (copied) spatial dim with the same lens, like the attention module does
    kv_time = Dim(
        Tensor("time_kv", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor([9, 6, 4], dtype=torch.int32))
    )
    heads_dim = Dim(2, name="heads")
    qk_feat = Dim(4, name="qk_feat")
    v_feat = Dim(4, name="v_feat")
    pos_dim = Dim(2 * 9 - 1, name="pos")
    gen = torch.Generator().manual_seed(21)
    raws = {name: torch.randn(3, 9, 2, 4, generator=gen) for name in ("q", "k", "v")}
    pos_raw = torch.randn(2 * 9 - 1, 4, generator=gen)
    bias_u_raw = torch.randn(2, 4, generator=gen)
    bias_v_raw = torch.randn(2, 4, generator=gen)

    def _run(pack_gap=None):
        leaves = {name: raw.clone().requires_grad_(True) for name, raw in raws.items()}
        pos_leaf = pos_raw.clone().requires_grad_(True)
        bias_u_leaf, bias_v_leaf = bias_u_raw.clone().requires_grad_(True), bias_v_raw.clone().requires_grad_(True)
        qkv = {}
        for name, leaf in leaves.items():
            t = Tensor(
                name,
                dims=[
                    batch_dim,
                    time_dim if name == "q" else kv_time,
                    heads_dim,
                    qk_feat if name != "v" else v_feat,
                ],
                dtype="float32",
            )
            t.raw_tensor = leaf
            qkv[name] = t
        pos_emb = Tensor("pos_emb", dims=[pos_dim, qk_feat], dtype="float32")
        pos_emb.raw_tensor = pos_leaf
        bias_u = Tensor("bias_u", dims=[heads_dim, qk_feat], dtype="float32")
        bias_u.raw_tensor = bias_u_leaf
        bias_v = Tensor("bias_v", dims=[heads_dim, qk_feat], dtype="float32")
        bias_v.raw_tensor = bias_v_leaf
        kwargs = dict(
            pos_bias_u=bias_u,
            pos_bias_v=bias_v,
            att_dropout=0.0,
            att_dropout_broadcast=False,
            v_feat_dim=v_feat,
            qk_feat_dim=qk_feat,
            kv_spatial_dim=kv_time,
            query_spatial_dim=time_dim,
            pos_emb_spatial_dim=pos_dim,
        )
        if pack_gap is None:
            out = packed.Backend.rel_pos_self_attention(qkv["q"], qkv["k"], qkv["v"], pos_emb, **kwargs)
        else:
            out = packed._rel_pos_attention_per_seq(
                packed.pack(qkv["q"], gap=pack_gap),
                packed.pack(qkv["k"], gap=pack_gap),
                packed.pack(qkv["v"], gap=pack_gap),
                pos_emb,
                **kwargs,
            )
            assert out is not None and packed.is_packed(out)
            assert out.raw_tensor.gap == pack_gap  # layout restored
        loss = rf.reduce_sum(out, axis=list(out.dims))
        loss.raw_tensor.backward()
        return out, leaves, pos_leaf, bias_u_leaf, bias_v_leaf

    out_ref, leaves_ref, pos_g_ref, bu_g_ref, bv_g_ref = _run()
    packed.attention_path_counts.clear()
    out_p, leaves_p, pos_g_p, bu_g_p, bv_g_p = _run(pack_gap=0)
    assert packed.attention_path_counts.get("rel_pos_per_seq") == 1
    _assert_equal_non_padded(out_p, out_ref, batch_dim, time_dim, rtol=1e-4, atol=1e-5)
    mask = rf.sequence_mask([batch_dim, time_dim]).copy_compatible_to_dims([batch_dim, time_dim]).raw_tensor.numpy()
    for name in ("q", "k", "v"):
        numpy.testing.assert_allclose(
            leaves_p[name].grad.numpy()[mask], leaves_ref[name].grad.numpy()[mask], rtol=1e-4, atol=1e-5
        )
    numpy.testing.assert_allclose(pos_g_p.grad.numpy(), pos_g_ref.grad.numpy(), rtol=1e-4, atol=1e-5)
    numpy.testing.assert_allclose(bu_g_p.grad.numpy(), bu_g_ref.grad.numpy(), rtol=1e-4, atol=1e-5)
    numpy.testing.assert_allclose(bv_g_p.grad.numpy(), bv_g_ref.grad.numpy(), rtol=1e-4, atol=1e-5)
    # gapped layout roundtrip too
    out_g = _run(pack_gap=3)[0]
    _assert_equal_non_padded(out_g, out_ref, batch_dim, time_dim, rtol=1e-4, atol=1e-5)


def test_rel_pos_self_attention_per_seq_keeps_the_query_packing():
    """the per-sequence path returns its result in the packing of the query, here a bound-sized buffer"""
    rf.select_backend_torch()
    batch_dim = Dim(3, name="batch")
    lens = torch.tensor([9, 6, 4], dtype=torch.int32)
    time_dim = Dim(Tensor("time", dims=[batch_dim], dtype="int32", raw_tensor=lens))
    # kv over its own spatial dim with the same lens, like the attention module does
    kv_time = Dim(Tensor("time_kv", dims=[batch_dim], dtype="int32", raw_tensor=lens.clone()))
    heads_dim, feat_dim, pos_dim = Dim(2, name="heads"), Dim(4, name="feat"), Dim(2 * 9 - 1, name="pos")
    gen = torch.Generator().manual_seed(21)
    q, k, v = (
        Tensor(name, dims=[batch_dim, dim, heads_dim, feat_dim], dtype="float32")
        for name, dim in (("q", time_dim), ("k", kv_time), ("v", kv_time))
    )
    for x in (q, k, v):
        x.raw_tensor = torch.randn(3, 9, 2, 4, generator=gen)
    pos_emb = Tensor("pos_emb", dims=[pos_dim, feat_dim], dtype="float32")
    pos_emb.raw_tensor = torch.randn(2 * 9 - 1, 4, generator=gen)
    kwargs = dict(
        pos_bias_u=None,
        pos_bias_v=None,
        att_dropout=0.0,
        att_dropout_broadcast=False,
        v_feat_dim=feat_dim,
        qk_feat_dim=feat_dim,
        kv_spatial_dim=kv_time,
        query_spatial_dim=time_dim,
        pos_emb_spatial_dim=pos_dim,
    )
    ref = packed.Backend.rel_pos_self_attention(q, k, v, pos_emb, **kwargs) + q
    q_p, k_p, v_p = (packed.pack(x, gap=4, align=2, total_bound=64) for x in (q, k, v))
    out = packed._rel_pos_attention_per_seq(q_p, k_p, v_p, pos_emb, **kwargs)
    assert out is not None and out.raw_tensor.same_packing(q_p.raw_tensor)
    # the residual sum as the encoder layers write it, the attention output first
    _assert_equal_non_padded(out + q_p, ref, batch_dim, time_dim, rtol=1e-4, atol=1e-5)


def test_sdpa_varlen_attention_keeps_the_query_packing():
    """the varlen attention returns its result in the packing of the query, also under static tracing"""
    if not torch.cuda.is_available():
        raise unittest.SkipTest("needs CUDA")
    rf.select_backend_torch()
    lens, gen = [9, 6, 4], torch.Generator().manual_seed(21)
    xq, xk, xv = (torch.randn(3, 9, 2, 16, generator=gen) for _ in range(3))
    # the padded reference, keys past the sequence end masked out
    key_mask = torch.arange(9)[None, :] < torch.tensor(lens)[:, None]
    energy = torch.einsum("bqhd,bkhd->bhqk", xq, xk) * 16**-0.5
    weights = energy.masked_fill(~key_mask[:, None, None, :], float("-inf")).softmax(dim=-1)
    ref_raw = torch.einsum("bhqk,bkhd->bqhd", weights, xv)
    batch_dim, heads_dim, feat_dim = Dim(3, name="batch"), Dim(2, name="heads"), Dim(16, name="feat")
    v_feat, kv_feat = Dim(16, name="v_feat"), Dim(32, name="kv_feat")

    def _sizes(name, values):
        raw = torch.tensor(values, dtype=torch.int32, device="cuda")
        return Tensor(name, dims=[batch_dim], dtype="int32", raw_tensor=raw)

    for static in (True, False):
        # lens on the device of the data plus a capacity, the regime of a bound-sized buffer
        time_dim, kv_time = Dim(_sizes("time", lens), capacity=9), Dim(_sizes("time_kv", lens), capacity=9)
        layout_lens = _sizes("layout_lens", [10, 6, 6])

        def _packed(raw, dims):
            x = Tensor("x", dims=dims, dtype="bfloat16", raw_tensor=raw.to("cuda", torch.bfloat16))
            x = packed.pack(x, dims=dims[:2], gap=2, align=2, total_bound=64)
            # per-seq layout lens, as a strided conv leaves them
            return packed.regap(x, 2, align=2, layout_lens=layout_lens, total_bound=64)

        with rf.set_default_device_ctx("cuda"), rf.set_static_traceable_ctx(static):
            q = _packed(xq, [batch_dim, time_dim, heads_dim, feat_dim])
            kv = _packed(torch.cat([xk, xv], dim=-1), [batch_dim, kv_time, heads_dim, kv_feat])
            k, v = rf.split(kv, axis=kv_feat, out_dims=[feat_dim, v_feat])
            out = packed._torch_sdpa_varlen_attention(
                q, k, v, qk_feat_dim=feat_dim, v_feat_dim=v_feat, kv_spatial_dim=kv_time, is_causal=False, scale=None
            )
            assert out is not None and out.raw_tensor.same_packing(q.raw_tensor), f"static {static}"
        ref = Tensor("ref", dims=[batch_dim, time_dim, heads_dim, v_feat], dtype="float32", raw_tensor=ref_raw)
        # bfloat16 against float32
        _assert_equal_non_padded(rf.cast(out, "float32"), ref, batch_dim, time_dim, rtol=5e-2, atol=5e-2)


def test_sdpa_fallback_keeps_the_query_packing():
    """the unpack fallback returns its result in the packing of the query, here with per-seq layout lens"""
    from returnn.config import Config, global_config_ctx

    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input()
    # per-seq layout lens, as a strided conv leaves them
    layout_lens = Tensor("layout_lens", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor([5, 4]).int())
    kwargs = dict(key_dim=feat_dim, axis=time_dim, causal_query_spatial_dim=time_dim)
    ref = rf.dot_attention(x, x, x, **kwargs) + x
    packed.set_allowed_fallbacks(["scaled_dot_product_attention"])
    try:
        # without the fast paths the attention takes the unpack fallback
        with global_config_ctx(Config({"rf_packed_att_fast_paths": False})):
            xp = packed.regap(packed.pack(x, gap=1), 1, layout_lens=layout_lens)
            out = rf.dot_attention(xp, xp, xp, **kwargs)
    finally:
        packed.set_allowed_fallbacks(None)
    assert out.raw_tensor.same_packing(xp.raw_tensor)
    # the residual sum as the layers write it, the attention output first
    _assert_equal_non_padded(out + xp, ref, batch_dim, time_dim)
def test_sdpa_varlen_restores_layout_lens_static_traceable():
    # The varlen attention densifies to gap 0 for the jagged offsets and restores the original layout afterwards,
    # incl. per-seq layout lens (e.g. after a strided conv). Under static tracing, a regap to layout lens
    # has no derivable size, so the restore must use the original buffer size.
    # The real NJT SDPA runs; on CPU, only the MATH kernel takes nested tensors, and it refuses causal,
    # so allow MATH in addition to the fused kernels and attend non-causally.
    # MATH also needs the dense buffer without bound slack, so pack with the tight bound (5 + 3 frames).
    if not hasattr(torch.nested, "nested_tensor_from_jagged"):
        raise unittest.SkipTest("needs torch.nested.nested_tensor_from_jagged (torch too old)")
    import functools
    from unittest import mock
    from torch.nn.attention import sdpa_kernel, SDPBackend

    @functools.wraps(sdpa_kernel)  # torch._dynamo, imported lazily by NJT, reads sdpa_kernel.__wrapped__
    def _sdpa_kernel_with_math(backends, *args, **kwargs):
        return sdpa_kernel([*backends, SDPBackend.MATH], *args, **kwargs)

    rf.select_backend_torch()
    batch_dim = Dim(2, name="batch")
    time_dim = Dim(
        Tensor("time", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor([5, 3], dtype=torch.int32)),
        capacity=8,
    )
    heads_dim = Dim(2, name="heads")
    feat_dim = Dim(4, name="feat")
    x = Tensor("x", dims=[batch_dim, time_dim, heads_dim, feat_dim], dtype="float32")
    x.raw_tensor = torch.randn(2, 8, 2, 4, generator=torch.Generator().manual_seed(3))
    layout_lens = Tensor("layout_lens", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor([6, 4]).int())
    x_raw = x.raw_tensor.transpose(1, 2)  # [B, H, T, F]
    key_mask = (torch.arange(8)[None, :] < time_dim.dyn_size_ext.raw_tensor[:, None])[:, None, None, :]
    ref = Tensor("ref", dims=x.dims, dtype="float32")
    ref.raw_tensor = torch.nn.functional.scaled_dot_product_attention(
        x_raw, x_raw, x_raw, attn_mask=key_mask
    ).transpose(1, 2)

    packed.attention_path_counts.clear()
    with mock.patch.object(packed, "_njt_sdpa_env_broken", False), mock.patch(
        "torch.nn.attention.sdpa_kernel", _sdpa_kernel_with_math
    ), rf.set_default_device_ctx("cpu"), rf.set_static_traceable_ctx():
        xp = packed.regap(packed.pack(x, total_bound=8), 1, layout_lens=layout_lens, total_bound=12)
        out = packed._torch_sdpa_varlen_attention(
            xp,
            xp,
            xp,
            qk_feat_dim=feat_dim,
            v_feat_dim=feat_dim,
            kv_spatial_dim=time_dim,
            is_causal=False,
            scale=None,
        )
    assert out is not None, "varlen attention not applicable"
    assert packed.attention_path_counts.get("njt_eager") == 1
    raw = out.raw_tensor
    assert raw.layout_lens is layout_lens and (raw.gap, raw.align) == (1, 1)
    assert raw.packed_dim.dimension == 12  # the original buffer
    _assert_equal_non_padded(out, ref, batch_dim, time_dim)


def test_rel_pos_self_attention_dropout_train_packed():
    # att_dropout > 0 under the train flag: on CPU the per-seq path must be taken
    # (real weight dropout, no unpack); output packed, finite, and (per dropout)
    # equal to the no-dropout output in expectation -- here just sanity-bounded.
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input(batch_size=3, seq_lens=(9, 6, 4), feat=8, seed=23)
    with rf.set_default_device_ctx("cpu"):
        rf.set_random_seed(31)
        att = rf.RelPosSelfAttention(
            feat_dim,
            proj_dim=feat_dim,
            key_dim_total=Dim(8, name="key_tot"),
            value_dim_total=Dim(8, name="val_tot"),
            num_heads=2,
            att_dropout=0.5,
        )
        packed.attention_path_counts.clear()
        warned_before = set(packed._warned_fallback_ops)  # isolate the warn-once bookkeeping
        with rf.get_run_ctx().train_flag_ctx(True):
            out = att(packed.pack(x), axis=time_dim)
        packed._warned_fallback_ops.clear()
        packed._warned_fallback_ops.update(warned_before)
        assert packed.is_packed(out)
        assert packed.attention_path_counts.get("rel_pos_per_seq") == 1
        assert bool(numpy.isfinite(packed.unpack(out).raw_tensor.detach().numpy()).all())


def test_rel_pos_self_attention_band_packed():
    # The band of a streaming encoder over packed frames: a packed path has to serve it
    # (on cpu the per-seq one), nothing may unpack, and the result must match the padded run.
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input(seq_lens=(9, 6), feat=8, seed=11)
    with rf.set_default_device_ctx("cpu"):
        rf.set_random_seed(23)
        att = rf.RelPosSelfAttention(
            feat_dim,
            proj_dim=feat_dim,
            key_dim_total=Dim(8, name="key_tot"),
            value_dim_total=Dim(8, name="val_tot"),
            num_heads=2,
            att_dropout=0.0,
            left_context=3,
            lookahead=0,
        )
        out_ref = att(x, axis=time_dim)
        packed.attention_path_counts.clear()
        out_p = att(packed.pack(x, gap=4), axis=time_dim)
        assert packed.is_packed(out_p)
        assert packed.attention_path_counts.get("rel_pos_per_seq") == 1, packed.attention_path_counts
    _assert_equal_non_padded(out_p, out_ref, batch_dim, time_dim)


def test_rel_pos_att_triton_kernel_grad():
    # The Triton varlen rel-pos kernel (CUDA; the train-mode dropout fast path):
    # fwd + ALL grads (q, k, v, bd) vs autograd through an eager per-seq reference,
    # at dropout 0 (exact) and dropout > 0 with the kernel's own extracted mask (exact).
    rf.select_backend_torch()
    import torch as _torch

    if not _torch.cuda.is_available():
        raise unittest.SkipTest("needs CUDA")
    try:
        from returnn.torch.util import rel_pos_att_triton as m
    except ImportError as exc:
        raise unittest.SkipTest(f"triton not available ({exc})")

    dev = "cuda"
    lens = [33, 21, 9]
    max_len = max(lens)
    total, n_heads, d = sum(lens), 2, 32
    r = 2 * max_len - 1
    starts = torch.tensor([0, 33, 54], dtype=torch.int32, device=dev)
    lens_t = torch.tensor(lens, dtype=torch.int32, device=dev)
    scale = 1.0 / (d**0.5)
    gen = torch.Generator(device="cpu").manual_seed(13)

    def _reference(q, k, v, bd, keep_mask, dropout_p):
        outs = []
        center = max_len - 1
        for b, ln in enumerate(lens):
            s0 = int(starts[b])
            qb, kb, vb, bdb = q[s0 : s0 + ln], k[s0 : s0 + ln], v[s0 : s0 + ln], bd[s0 : s0 + ln]
            s = torch.einsum("ihd,jhd->hij", qb, kb) * scale
            idx = center + torch.arange(ln, device=dev)[None, :] - torch.arange(ln, device=dev)[:, None]
            s = s + bdb.permute(1, 0, 2).gather(2, idx.unsqueeze(0).expand(s.shape[0], -1, -1))
            w = torch.softmax(s, dim=-1)
            if keep_mask is not None:
                w = w * keep_mask[s0 : s0 + ln, :, :ln].permute(1, 0, 2).float() / (1.0 - dropout_p)
            outs.append(torch.einsum("hij,jhd->ihd", w, vb))
        return torch.cat(outs, 0)

    for dropout_p, seed in [(0.0, 0), (0.3, 999)]:
        leaves = [torch.randn(total, n_heads, d, generator=gen).to(dev).requires_grad_(True) for _ in range(3)]
        bd_leaf = (torch.randn(total, n_heads, r, generator=gen) * 0.5).to(dev).requires_grad_(True)
        out = m.rel_pos_att_varlen(
            *leaves, bd_leaf, starts, lens_t, max_len, dropout_p=dropout_p, seed=seed, scale=scale
        )
        d_out = torch.randn(total, n_heads, d, generator=gen).to(dev)
        out.backward(d_out)
        grads_kernel = [t.grad.clone() for t in leaves] + [bd_leaf.grad.clone()]
        for t in leaves + [bd_leaf]:
            t.grad = None
        keep = None
        if dropout_p:
            keep = m.dump_mask(total, n_heads, max_len, r, dropout_p=dropout_p, seed=seed, device=dev)
        ref = _reference(*leaves, bd_leaf, keep, dropout_p)
        numpy.testing.assert_allclose(out.detach().cpu().numpy(), ref.detach().cpu().numpy(), rtol=1e-4, atol=1e-5)
        ref.backward(d_out)
        for g_kernel, t in zip(grads_kernel, leaves + [bd_leaf]):
            numpy.testing.assert_allclose(g_kernel.cpu().numpy(), t.grad.cpu().numpy(), rtol=1e-4, atol=1e-4)


def test_rel_pos_band_under_cuda_graph_capture():
    """
    the regime of a captured train step: a bound-sized packed buffer, the lens on the device,
    and one graph over forward and backward for every batch. The band has to reach the Triton kernel
    and replay correctly when the lengths change, an empty sequence included.
    """
    if not torch.cuda.is_available():
        raise unittest.SkipTest("cuda only: real graph capture")
    rf.select_backend_torch()
    dev = "cuda"
    n_seqs, cap, bound, n_feat = 3, 5, 17, 32
    batch_dim = Dim(n_seqs, name="batch")
    feat_dim = Dim(n_feat, name="feat")
    lens_buf = torch.zeros(n_seqs, dtype=torch.int32, device=dev)
    time_dim = Dim(Tensor("time", dims=[batch_dim], dtype="int32", raw_tensor=lens_buf), name="time", capacity=cap)
    packed_dim = Dim(bound, name="packed")
    x_buf = torch.zeros(bound, n_feat, device=dev, requires_grad=True)
    with rf.set_default_device_ctx(dev):
        rf.set_random_seed(29)
        att = rf.RelPosSelfAttention(
            feat_dim,
            proj_dim=feat_dim,
            key_dim_total=Dim(64, name="key_tot"),
            value_dim_total=Dim(64, name="val_tot"),
            num_heads=2,
            att_dropout=0.0,
            left_context=3,
            lookahead=0,
        )
    weight = torch.randn(n_feat, generator=torch.Generator().manual_seed(9)).to(dev)

    def _step():
        """one traced step over the static buffers, as the engine builds it"""
        time_dim.reset_eager()
        time_dim.dyn_size_ext.raw_tensor = lens_buf
        flat = Tensor("x", dims=[packed_dim, feat_dim], dtype="float32", raw_tensor=x_buf)
        x = packed.pack_import(flat, batch_dim=batch_dim, spatial_dim=time_dim, packed_dim=packed_dim)
        # outside the engine the index tensors of the position encoding land on cpu without this
        with rf.set_default_device_ctx(dev), rf.set_static_traceable_ctx():
            out = att(x, axis=time_dim)
        assert packed.is_packed(out) and out.raw_tensor.packed_dim.dimension is not None, out.raw_tensor
        rows = out.raw_tensor.inner.copy_transpose([out.raw_tensor.packed_dim, feat_dim]).raw_tensor
        in_seq = torch.arange(rows.shape[0], device=dev) < lens_buf.sum()
        total = (rows * weight * in_seq[:, None]).sum()
        total.backward()
        return total

    def _load(lens, seed):
        """writes one batch densely into the static buffers, and returns its padded form"""
        pad = torch.randn(n_seqs, cap, n_feat, generator=torch.Generator().manual_seed(seed))
        with torch.no_grad():
            x_buf.zero_()
            x_buf[: sum(lens)] = torch.cat([pad[b, :n] for b, n in enumerate(lens)]).to(dev)
            lens_buf.copy_(torch.tensor(lens, dtype=torch.int32))
        return pad

    def _reference(pad, lens):
        """
        the same attention per sequence, each at its own length, so no query sees a band of
        padding alone, which has no defined result
        """
        totals, grads = [], []
        for b, ln in enumerate(lens):
            if not ln:
                continue
            raw = pad[b, :ln].clone().to(dev).requires_grad_(True)
            time_ref = Dim(ln, name="t_ref")
            x = Tensor("x", dims=[time_ref, feat_dim], dtype="float32", raw_tensor=raw)
            with rf.set_default_device_ctx(dev):
                out = att(x, axis=time_ref).copy_transpose([time_ref, feat_dim]).raw_tensor
            total = (out * weight).sum()
            totals.append(total.detach())
            grads.append(torch.autograd.grad(total, raw)[0])
        return sum(totals), torch.cat(grads)

    batches = [((5, 2, 4), 1), ((1, 5, 5), 2), ((3, 0, 2), 3), ((5, 5, 5), 4)]
    _load(*batches[0])
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        _step()
    torch.cuda.current_stream().wait_stream(side)
    x_buf.grad = None
    packed.attention_path_counts.clear()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        total = _step()
    assert packed.attention_path_counts == {"rel_pos_triton": 1}, packed.attention_path_counts
    for lens, seed in batches:
        pad = _load(lens, seed)
        with torch.no_grad():
            x_buf.grad.zero_()
        graph.replay()
        torch.cuda.synchronize()
        want_total, want_grad = _reference(pad, lens)
        numpy.testing.assert_allclose(
            float(total.detach()), float(want_total), rtol=1e-4, atol=1e-4, err_msg=f"lens {lens}"
        )
        numpy.testing.assert_allclose(
            x_buf.grad[: sum(lens)].cpu().numpy(), want_grad.cpu().numpy(), rtol=1e-3, atol=1e-4, err_msg=f"lens {lens}"
        )


def test_rel_pos_att_triton_kernel_band_grad():
    # The same kernel with a band: a query row attends only [i - left_context, i + lookahead] of its
    # sequence, the mask of a streaming encoder, and the keys outside it never enter the softmax.
    # fwd + all grads vs the masked per-seq reference, over band shapes which cross the block borders,
    # at dropout 0 and at dropout > 0 with the kernel's own extracted mask.
    rf.select_backend_torch()
    import torch as _torch

    if not _torch.cuda.is_available():
        raise unittest.SkipTest("needs CUDA")
    try:
        from returnn.torch.util import rel_pos_att_triton as m
    except ImportError as exc:
        raise unittest.SkipTest(f"triton not available ({exc})")

    dev = "cuda"
    lens = [33, 21, 9]
    max_len = max(lens)
    total, n_heads, d = sum(lens), 2, 32
    r = 2 * max_len - 1
    starts = torch.tensor([0, 33, 54], dtype=torch.int32, device=dev)
    lens_t = torch.tensor(lens, dtype=torch.int32, device=dev)
    scale = 1.0 / (d**0.5)
    gen = torch.Generator(device="cpu").manual_seed(19)

    def _reference(q, k, v, bd, keep_mask, dropout_p, left, ahead):
        outs = []
        center = max_len - 1
        for b, ln in enumerate(lens):
            s0 = int(starts[b])
            qb, kb, vb, bdb = q[s0 : s0 + ln], k[s0 : s0 + ln], v[s0 : s0 + ln], bd[s0 : s0 + ln]
            s = torch.einsum("ihd,jhd->hij", qb, kb) * scale
            rel = torch.arange(ln, device=dev)[None, :] - torch.arange(ln, device=dev)[:, None]
            s = s + bdb.permute(1, 0, 2).gather(2, (center + rel).unsqueeze(0).expand(s.shape[0], -1, -1))
            allowed = _torch.ones_like(rel, dtype=_torch.bool) if ahead is None else rel <= ahead
            if left is not None:
                allowed = allowed & (rel >= -left)
            s = torch.where(allowed[None], s, torch.full_like(s, float("-inf")))
            w = torch.softmax(s, dim=-1)
            if keep_mask is not None:
                w = w * keep_mask[s0 : s0 + ln, :, :ln].permute(1, 0, 2).float() / (1.0 - dropout_p)
            outs.append(torch.einsum("hij,jhd->ihd", w, vb))
        return torch.cat(outs, 0)

    bands = [(None, 0), (8, 0), (None, 4), (12, 3)]
    for (left, ahead), (dropout_p, seed) in zip(bands, [(0.0, 0), (0.3, 999), (0.0, 0), (0.3, 7)]):
        leaves = [torch.randn(total, n_heads, d, generator=gen).to(dev).requires_grad_(True) for _ in range(3)]
        bd_leaf = (torch.randn(total, n_heads, r, generator=gen) * 0.5).to(dev).requires_grad_(True)
        out = m.rel_pos_att_varlen(
            *leaves,
            bd_leaf,
            starts,
            lens_t,
            max_len,
            dropout_p=dropout_p,
            seed=seed,
            scale=scale,
            left_context=left,
            lookahead=ahead,
        )
        d_out = torch.randn(total, n_heads, d, generator=gen).to(dev)
        out.backward(d_out)
        grads_kernel = [t.grad.clone() for t in leaves] + [bd_leaf.grad.clone()]
        for t in leaves + [bd_leaf]:
            t.grad = None
        keep = (
            m.dump_mask(total, n_heads, max_len, r, dropout_p=dropout_p, seed=seed, device=dev) if dropout_p else None
        )
        ref = _reference(*leaves, bd_leaf, keep, dropout_p, left, ahead)
        msg = f"band {left} {ahead} dropout {dropout_p}"
        numpy.testing.assert_allclose(
            out.detach().cpu().numpy(), ref.detach().cpu().numpy(), rtol=1e-4, atol=1e-5, err_msg=msg
        )
        ref.backward(d_out)
        for g_kernel, t in zip(grads_kernel, leaves + [bd_leaf]):
            numpy.testing.assert_allclose(
                g_kernel.cpu().numpy(), t.grad.cpu().numpy(), rtol=1e-4, atol=1e-4, err_msg=msg
            )


def test_chunked_rel_pos_att_triton_kernel_grad():
    # The chunked variant (chunk of S rows over its own rows and the first C rows of MEM previous
    # chunks, zero keys before the first chunk): fwd + all grads vs an explicit per-row reference,
    # at dropout 0 and at dropout > 0 with the kernel's own extracted mask.
    rf.select_backend_torch()
    import torch as _torch

    if not _torch.cuda.is_available():
        raise unittest.SkipTest("needs CUDA")
    try:
        from returnn.torch.util import chunked_rel_pos_att_triton as m
    except ImportError as exc:
        raise unittest.SkipTest(f"triton not available ({exc})")

    dev = "cuda"
    s_rows, c_rows, mem = 4, 2, 2
    chunks = [5, 3, 4]
    lens = [n * s_rows for n in chunks]
    starts = [0, 20, 32]
    total, n_heads, d = 48, 2, 32
    r = mem * c_rows + 2 * s_rows - 1
    center = mem * c_rows + s_rows - 1
    starts_t = torch.tensor(starts, dtype=torch.int32, device=dev)
    lens_t = torch.tensor(lens, dtype=torch.int32, device=dev)
    scale = 1.0 / (d**0.5)
    gen = torch.Generator(device="cpu").manual_seed(17)

    def _reference(q, k, v, bd, keep_mask, dropout_p):
        outs = []
        for b, n_chunks in enumerate(chunks):
            s0 = starts[b]
            rows = n_chunks * s_rows
            kb = k[s0 : s0 + rows].view(n_chunks, s_rows, n_heads, d)
            vb = v[s0 : s0 + rows].view(n_chunks, s_rows, n_heads, d)
            for c in range(n_chunks):
                keys = [(kc, kp) for kc in range(c - mem, c) for kp in range(c_rows)] + [
                    (c, kp) for kp in range(s_rows)
                ]
                zero = torch.zeros(n_heads, d, device=dev)
                kvec = torch.stack([kb[kc, kp] if kc >= 0 else zero for kc, kp in keys])
                vvec = torch.stack([vb[kc, kp] if kc >= 0 else zero for kc, kp in keys])
                for i in range(s_rows):
                    row = s0 + c * s_rows + i
                    idx = torch.tensor([center + (kc - c) * c_rows + kp - i for kc, kp in keys], device=dev)
                    sc = torch.einsum("hd,lhd->hl", q[row], kvec) * scale + bd[row][:, idx]
                    w = torch.softmax(sc, dim=-1)
                    if keep_mask is not None:
                        w = w * keep_mask[row][:, idx].float() / (1.0 - dropout_p)
                    outs.append(torch.einsum("hl,lhd->hd", w, vvec))
        return torch.stack(outs)

    for dropout_p, seed in [(0.0, 0), (0.3, 999)]:
        leaves = [torch.randn(total, n_heads, d, generator=gen).to(dev).requires_grad_(True) for _ in range(3)]
        bd_leaf = (torch.randn(total, n_heads, r, generator=gen) * 0.5).to(dev).requires_grad_(True)
        out = m.chunked_rel_pos_att(
            *leaves,
            bd_leaf,
            starts_t,
            lens_t,
            max(lens),
            chunk_size=s_rows,
            kept_rows=c_rows,
            history=mem,
            dropout_p=dropout_p,
            seed=seed,
            scale=scale,
        )
        d_out = torch.randn(total, n_heads, d, generator=gen).to(dev)
        out.backward(d_out)
        grads_kernel = [t.grad.clone() for t in leaves] + [bd_leaf.grad.clone()]
        for t in leaves + [bd_leaf]:
            t.grad = None
        keep = None
        if dropout_p:
            keep = m.dump_keep_mask(total, n_heads, r, dropout_p=dropout_p, seed=seed, device=dev)
        ref = _reference(*leaves, bd_leaf, keep, dropout_p)
        numpy.testing.assert_allclose(out.detach().cpu().numpy(), ref.detach().cpu().numpy(), rtol=1e-4, atol=1e-5)
        ref.backward(d_out)
        for g_kernel, t in zip(grads_kernel, leaves + [bd_leaf]):
            numpy.testing.assert_allclose(g_kernel.cpu().numpy(), t.grad.cpu().numpy(), rtol=1e-4, atol=1e-4)

    # The op traces under AOT autograd (fake tensors), as the compiled step of torch_cuda_graph does it.
    from functorch.compile import aot_function, nop

    def _loss(q_, k_, v_, bd_, starts_, lens_):
        out_ = m.chunked_rel_pos_att(
            q_, k_, v_, bd_, starts_, lens_, max(lens), chunk_size=s_rows, kept_rows=c_rows, history=mem, scale=scale
        )
        return out_.square().sum()

    leaves = [torch.randn(total, n_heads, d, generator=gen).to(dev).requires_grad_(True) for _ in range(3)]
    leaves.append((torch.randn(total, n_heads, r, generator=gen) * 0.5).to(dev).requires_grad_(True))
    traced = aot_function(_loss, fw_compiler=nop, bw_compiler=nop)
    grads = torch.autograd.grad(traced(*leaves, starts_t, lens_t), leaves)
    for g, g_ref in zip(grads, torch.autograd.grad(_loss(*leaves, starts_t, lens_t), leaves)):
        torch.testing.assert_close(g, g_ref)


def test_chunked_rel_pos_self_attention_matches_an_explicit_reference():
    """
    the chunked attention of the chunked Conformer as a frontend op, where every chunk attends over its
    own rows and the first kept rows of the MEM previous chunks, with zero keys before the first chunk.
    Padded and packed storage both give the values of an explicit per-row reference,
    and the packed run never leaves the packed layout
    """
    rf.select_backend_torch()
    # the head dim is one the kernel covers, and the last sequence holds no chunk at all,
    # as the tail of a bounded buffer does
    s_rows, c_rows, mem, n_heads, d = 4, 2, 2, 2, 32
    chunks = [5, 3, 4, 0]
    batch_dim = Dim(len(chunks), name="batch")
    chunked_time_dim = Dim(
        Tensor("chunk_lens", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor(chunks, dtype=torch.int32)),
        name="chunked_time",
    )
    chunk_dim, end_chunk_dim = Dim(s_rows, name="chunk"), Dim(c_rows, name="end_chunk")
    heads_dim, key_dim, value_dim = Dim(n_heads, name="heads"), Dim(d, name="key"), Dim(d, name="value")
    hist_dim = Dim(mem * c_rows + s_rows, name="hist")
    pos_dim = Dim(mem * c_rows + 2 * s_rows - 1, name="pos")
    gen = torch.Generator().manual_seed(11)

    def _tensor(name, dims) -> Tensor:
        raw = torch.randn(*[dim.get_dim_value() for dim in dims], generator=gen)
        return Tensor(name, dims=dims, dtype="float32", raw_tensor=raw)

    lead = [batch_dim, chunked_time_dim, chunk_dim, heads_dim]
    query, key = _tensor("q", lead + [key_dim]), _tensor("k", lead + [key_dim])
    value = _tensor("v", lead + [value_dim])
    pos_emb = _tensor("pos_emb", [pos_dim, heads_dim, key_dim])
    pos_bias_u, pos_bias_v = _tensor("bias_u", [heads_dim, key_dim]), _tensor("bias_v", [heads_dim, key_dim])

    center, scale = mem * c_rows + s_rows - 1, d**-0.5
    q_raw = query.copy_compatible_to_dims_raw(lead + [key_dim])
    k_raw = key.copy_compatible_to_dims_raw(lead + [key_dim])
    v_raw = value.copy_compatible_to_dims_raw(lead + [value_dim])
    pos_raw = pos_emb.copy_compatible_to_dims_raw([pos_dim, heads_dim, key_dim])
    u_raw = pos_bias_u.copy_compatible_to_dims_raw([heads_dim, key_dim])
    v_bias_raw = pos_bias_v.copy_compatible_to_dims_raw([heads_dim, key_dim])
    want, zero = torch.zeros_like(v_raw), torch.zeros(n_heads, d)
    for b, n_chunks in enumerate(chunks):
        for c in range(n_chunks):
            keys = [(kc, kp) for kc in range(c - mem, c) for kp in range(c_rows)]
            keys += [(c, kp) for kp in range(s_rows)]
            k_sel = torch.stack([k_raw[b, kc, kp] if kc >= 0 else zero for kc, kp in keys])
            v_sel = torch.stack([v_raw[b, kc, kp] if kc >= 0 else zero for kc, kp in keys])
            for i in range(s_rows):
                idx = torch.tensor([center + (kc - c) * c_rows + kp - i for kc, kp in keys])
                matrix_bd = torch.einsum("hd,rhd->hr", q_raw[b, c, i] + v_bias_raw, pos_raw)
                scores = (torch.einsum("hd,lhd->hl", q_raw[b, c, i] + u_raw, k_sel) + matrix_bd[:, idx]) * scale
                want[b, c, i] = torch.einsum("hl,lhd->hd", torch.softmax(scores, dim=-1), v_sel)

    kernel = None
    if torch.cuda.is_available():
        from returnn.torch.util import chunked_rel_pos_att_triton as kernel

    packing = {
        "packed": {},
        # the bounded gapped buffer of a captured step, where the kernel reads per-seq starts and lens
        "packed bounded": {"gap": 1, "align": 1, "total_bound": len(chunks) * max(chunks) + len(chunks)},
    }
    for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        on_device = [rf.copy_to_device(t, device) for t in (query, key, value, pos_emb, pos_bias_u, pos_bias_v)]
        for layout in ("padded", "packed", "packed bounded"):
            sources = on_device[:3]
            if layout != "padded":
                # one packing for all three, as the qkv projection of one packed source gives them
                first = packed.pack(sources[0], dims=[batch_dim, chunked_time_dim], **packing[layout])
                sources = [first] + [packed._pack_plain_like(t, first.raw_tensor) for t in sources[1:]]
            packed._warned_fallback_ops.clear()
            kernel_calls = []
            if kernel is not None:
                inner = kernel.chunked_rel_pos_att_autocast
                kernel.chunked_rel_pos_att_autocast = lambda *a, **kw: (
                    kernel_calls.append(a[0].shape) or inner(*a, **kw)
                )
            try:
                out = rf.chunked_rel_pos_self_attention(
                    *sources,
                    on_device[3],
                    pos_bias_u=on_device[4],
                    pos_bias_v=on_device[5],
                    att_dropout=0.0,
                    att_dropout_broadcast=False,
                    v_feat_dim=value_dim,
                    qk_feat_dim=key_dim,
                    chunk_dim=chunk_dim,
                    chunked_time_dim=chunked_time_dim,
                    hist_dim=hist_dim,
                    pos_emb_spatial_dim=pos_dim,
                    chunk_history=mem,
                    end_chunk_size_dim=end_chunk_dim,
                )
            finally:
                if kernel is not None:
                    kernel.chunked_rel_pos_att_autocast = inner
            case = f"{device} {layout}"
            # the kernel serves every case on cuda, and none on cpu, where the composition runs
            assert len(kernel_calls) == (1 if device == "cuda" else 0), (case, kernel_calls)
            assert not packed._warned_fallback_ops, (case, sorted(packed._warned_fallback_ops))
            got = packed.unpack(out) if packed.is_packed(out) else out
            got = got.copy_compatible_to_dims_raw(lead + [value_dim]).cpu()
            for b, n_chunks in enumerate(chunks):
                torch.testing.assert_close(got[b, :n_chunks], want[b, :n_chunks], rtol=1e-4, atol=1e-5, msg=case)


def test_key_range_att_triton_kernel_grad():
    # The kernel where every query row attends one range of key rows: fwd + all grads vs masked energies,
    # at dropout 0 and at dropout > 0 with the kernel's own extracted mask, in f32, bf16 and f16.
    # The ranges overlap, repeat, come in any order, cross block borders, cover all attended keys or nothing,
    # and the head dims are no powers of 2.
    # The rows which take no part (keys nobody attends, queries without keys and their gradient) hold NaN,
    # as gap rows or the tail of a bound-sized packed buffer may: nothing of them may reach the other rows.
    rf.select_backend_torch()
    if not torch.cuda.is_available():
        raise unittest.SkipTest("needs CUDA")
    try:
        from returnn.torch.util import key_range_att_triton as m
    except ImportError as exc:
        raise unittest.SkipTest(f"triton not available ({exc})")

    dev = "cuda"
    n_q, n_k, n_attended, n_heads = 150, 170, 150, 2
    gen = torch.Generator(device="cpu").manual_seed(21)
    lo = torch.randint(0, n_attended, (n_q,), generator=gen)
    hi = torch.clamp(lo + torch.randint(0, 90, (n_q,), generator=gen), max=n_attended)
    lo[:5], hi[:5] = 0, n_attended
    lo[5:10], hi[5:10] = 30, 30
    lo, hi = lo.to(dev), hi.to(dev)
    cols = torch.arange(n_k, device=dev)
    allowed = (cols[None, :] >= lo[:, None]) & (cols[None, :] < hi[:, None])
    empty_queries, unused_keys = ~allowed.any(1), ~allowed.any(0)
    tolerances = {  # rtol, atol of the output, atol of the grads
        torch.float32: (1e-4, 1e-5, 1e-4),
        torch.bfloat16: (5e-2, 5e-2, 5e-2),
        torch.float16: (5e-3, 5e-3, 5e-3),
    }

    def _reference(q, k, v, keep_mask, dropout_p, scale):
        s = torch.einsum("ihd,jhd->hij", q, k) * scale
        s = torch.where(allowed[None], s, float("-inf"))
        s = torch.where(allowed.any(-1)[None, :, None], s, 0.0)
        w = torch.where(allowed[None], torch.softmax(s, dim=-1), 0.0)
        if keep_mask is not None:
            w = w * keep_mask.permute(1, 0, 2).float() / (1.0 - dropout_p)
        return torch.einsum("hij,jhd->ihd", w, v)

    f32, bf16, f16 = torch.float32, torch.bfloat16, torch.float16
    for d, d_v, dropout_p, seed, dtype in [
        (32, 32, 0.0, 0, f32),
        (32, 32, 0.3, 999, f32),
        (24, 40, 0.0, 0, f32),
        (128, 128, 0.2, 7, f32),
        (32, 32, 0.2, 5, bf16),
        (128, 128, 0.0, 0, f16),
    ]:
        rtol, atol_out, atol_grad = tolerances[dtype]
        scale = d**-0.5
        clean = [
            torch.randn(n, n_heads, dim, generator=gen).to(dev, dtype) for n, dim in ((n_q, d), (n_k, d), (n_k, d_v))
        ]
        leaves = [
            torch.where(rows[:, None, None], float("nan"), x).requires_grad_(True)
            for x, rows in zip(clean, (empty_queries, unused_keys, unused_keys))
        ]
        out = m.key_range_att(*leaves, lo, hi, dropout_p=dropout_p, seed=seed, scale=scale)
        d_out = torch.randn(n_q, n_heads, d_v, generator=gen).to(dev, dtype)
        out.backward(torch.where(empty_queries[:, None, None], float("nan"), d_out))
        refs = [x.float().requires_grad_(True) for x in clean]
        keep = None
        if dropout_p:
            keep = m.dump_keep_mask(n_q, n_heads, n_k, dropout_p=dropout_p, seed=seed, device=dev)
        ref = _reference(*refs, keep, dropout_p, scale)
        where = f"d {d} d_v {d_v} dropout {dropout_p} {dtype}"
        numpy.testing.assert_allclose(
            out.detach().float().cpu().numpy(), ref.detach().cpu().numpy(), rtol=rtol, atol=atol_out, err_msg=where
        )
        ref.backward(d_out.float())
        for t, t_ref in zip(leaves, refs):
            numpy.testing.assert_allclose(
                t.grad.float().cpu().numpy(), t_ref.grad.cpu().numpy(), rtol=rtol, atol=atol_grad, err_msg=where
            )

    # The op traces under AOT autograd (fake tensors), as the compiled step of torch_cuda_graph does it.
    from functorch.compile import aot_function, nop

    def _loss(q_, k_, v_, lo_, hi_):
        return m.key_range_att(q_, k_, v_, lo_, hi_).square().sum()

    leaves = [torch.randn(n, n_heads, 32, generator=gen).to(dev).requires_grad_(True) for n in (n_q, n_k, n_k)]
    traced = aot_function(_loss, fw_compiler=nop, bw_compiler=nop)
    grads = torch.autograd.grad(traced(*leaves, lo, hi), leaves)
    for g, g_ref in zip(grads, torch.autograd.grad(_loss(*leaves, lo, hi), leaves)):
        torch.testing.assert_close(g, g_ref)

    # Under CUDA-graph capture, the default seed is drawn inside the graph, so every replay drops other weights.
    q, k, v = (torch.randn(n, n_heads, 32, generator=gen).to(dev) for n in (n_q, n_k, n_k))
    m.key_range_att(q, k, v, lo, hi, dropout_p=0.3)  # compiles the kernel, which a capture cannot
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = m.key_range_att(q, k, v, lo, hi, dropout_p=0.3)
    replays = []
    for _ in range(2):
        graph.replay()
        replays.append(out.clone())
    assert not torch.equal(replays[0], replays[1])

def test_rel_pos_att_triton_kernel_grad_low_precision():
    # bfloat16 and float16 grads of all inputs against the float32 kernel,
    # and the float32 kernel against a dense reference,
    # for seqs within one key block and over several, with and without the fused position term.
    m = _import_rel_pos_att_triton(min_free_bytes=2**30)
    dev = "cuda"

    def _kernel_grads(fused, dtype, inputs, d_out, starts, lens):
        leaves = [t.to(dev, dtype).requires_grad_(True) for t in inputs]
        func = m.rel_pos_att_varlen_fused_bd if fused else m.rel_pos_att_varlen
        out = func(*leaves, starts, lens, int(lens.max()), dropout_p=0.0, seed=999)
        assert out.dtype == dtype
        out.float().backward(d_out)
        return [t.grad.float() for t in leaves]

    def _dense_grads(fused, inputs, d_out, starts, lens):
        leaves = [t.to(dev, torch.float64).requires_grad_(True) for t in inputs]
        q, k, v = leaves[:3]
        n_heads, d = q.shape[1:]
        bd = torch.einsum("thd,rhd->thr", *leaves[3:]) * d**-0.5 if fused else leaves[3]
        max_len = int(lens.max())
        loss = 0.0
        for s0, ln in zip(starts.tolist(), lens.tolist()):
            rows = slice(s0, s0 + ln)
            idx = (max_len - 1) + torch.arange(ln, device=dev)[None, :] - torch.arange(ln, device=dev)[:, None]
            s = torch.einsum("ihd,jhd->hij", q[rows], k[rows]) * d**-0.5
            s = s + bd[rows].permute(1, 0, 2).gather(2, idx.expand(n_heads, -1, -1))
            out = torch.einsum("hij,jhd->ihd", torch.softmax(s, dim=-1), v[rows])
            loss = loss + (out * d_out[rows]).sum()
        loss.backward()
        return [t.grad.float() for t in leaves]

    def _assert_close(grads, ref_grads, max_rel_diff, info):
        for i, (grad, ref_grad) in enumerate(zip(grads, ref_grads)):
            rel_diff = float((grad - ref_grad).norm() / ref_grad.norm())
            assert rel_diff < max_rel_diff, f"{info}, input {i}: rel diff {rel_diff}, norm {float(grad.norm())}"

    gen = torch.Generator().manual_seed(23)
    cases = [
        (dims, lens_, fused)
        for dims in [(2, 32), (3, 64), (2, 128)]
        for lens_ in [(24, 20), (150, 71)]
        for fused in [False, True]
    ]
    for (n_heads, d), lens_, fused in cases:
        total, max_len = sum(lens_), max(lens_)
        starts = torch.tensor([0, lens_[0]], dtype=torch.int32, device=dev)
        lens = torch.tensor(lens_, dtype=torch.int32, device=dev)
        pos_shape = (2 * max_len - 1, n_heads, d) if fused else (total, n_heads, 2 * max_len - 1)
        shapes = [(total, n_heads, d)] * (4 if fused else 3) + [pos_shape]
        d_out = torch.randn(total, n_heads, d, generator=gen).to(dev)
        # bfloat16 values are exact in all three dtypes, so every kernel gets the same inputs
        inputs = [torch.randn(shape, generator=gen).to(torch.bfloat16).float() for shape in shapes]
        info = f"heads {n_heads}, dim {d}, lens {lens_}, fused {fused}"
        grads_f32 = _kernel_grads(fused, torch.float32, inputs, d_out, starts, lens)
        _assert_close(grads_f32, _dense_grads(fused, inputs, d_out, starts, lens), 1e-3, f"{info}, float32")
        for dtype in (torch.bfloat16, torch.float16):
            _assert_close(_kernel_grads(fused, dtype, inputs, d_out, starts, lens), grads_f32, 3e-2, f"{info}, {dtype}")


def test_rel_pos_att_triton_kernel_large_time_offset():
    # bd (total, H, R) contiguous, as the callers pass it,
    # with the element offsets of the last seq beyond 2^31 (row * stride_bt), fwd and all bwd kernels.
    m = _import_rel_pos_att_triton(min_free_bytes=16 * 2**30)
    dev = "cuda"
    n_heads, d, max_len = 2, 64, 2**14
    r = 2 * max_len - 1
    big_start = -(-(2**31) // (n_heads * r))
    starts = torch.tensor([0, big_start], dtype=torch.int32, device=dev)
    lens = torch.tensor([3, 2], dtype=torch.int32, device=dev)
    total = big_start + 2
    gen = torch.Generator(device=dev).manual_seed(17)
    q, k, v, d_out = [torch.randn(total, n_heads, d, generator=gen, device=dev, dtype=torch.bfloat16) for _ in range(4)]
    bd = torch.empty(total, n_heads, r, device=dev, dtype=torch.bfloat16)
    for s0, ln in zip(starts.tolist(), lens.tolist()):
        bd[s0 : s0 + ln] = torch.randn(ln, n_heads, r, generator=gen, device=dev, dtype=torch.bfloat16) * 0.5
    for dropout_p, seed in [(0.0, 0), (0.1, 999)]:
        out, lse = m.rel_pos_att_fwd(q, k, v, bd, starts, lens, max_len, dropout_p=dropout_p, seed=seed)
        dq, dk, dv, dbd = m.rel_pos_att_bwd(
            q, k, v, bd, starts, lens, max_len, out, lse, d_out, dropout_p=dropout_p, seed=seed
        )
        _check_rel_pos_att_triton_vs_ref(
            m, (q, k, v, bd, d_out), (out, lse, dq, dk, dv, dbd), starts, lens, max_len, dropout_p, seed
        )
        del out, lse, dq, dk, dv, dbd


def test_rel_pos_att_triton_kernel_large_head_offset():
    # bd with a head stride of 2^30, so h * stride_bh reaches 2^31 at the third head (fwd kernel).
    # Fwd only: the bwd addresses d_bd (allocated dense) with the strides of bd, so it needs a dense bd.
    m = _import_rel_pos_att_triton(min_free_bytes=6 * 2**30)
    dev = "cuda"
    n_heads, d, max_len = 3, 64, 2
    r = 2 * max_len - 1
    starts = torch.tensor([1], dtype=torch.int32, device=dev)
    lens = torch.tensor([2], dtype=torch.int32, device=dev)
    total = 3
    gen = torch.Generator(device=dev).manual_seed(19)
    q, k, v = [torch.randn(total, n_heads, d, generator=gen, device=dev, dtype=torch.bfloat16) for _ in range(3)]
    bd = torch.empty_strided((total, n_heads, r), (r, 2**30, 1), device=dev, dtype=torch.bfloat16)
    bd[1:] = torch.randn(2, n_heads, r, generator=gen, device=dev, dtype=torch.bfloat16) * 0.5
    for dropout_p, seed in [(0.0, 0), (0.1, 999)]:
        out, lse = m.rel_pos_att_fwd(q, k, v, bd, starts, lens, max_len, dropout_p=dropout_p, seed=seed)
        _check_rel_pos_att_triton_vs_ref(m, (q, k, v, bd), (out, lse), starts, lens, max_len, dropout_p, seed)


def _import_rel_pos_att_triton(*, min_free_bytes: int):
    rf.select_backend_torch()
    if not torch.cuda.is_available():
        raise unittest.SkipTest("needs CUDA")
    if torch.cuda.mem_get_info()[0] < min_free_bytes:
        raise unittest.SkipTest(f"needs {min_free_bytes / 2**30:.0f} GiB free GPU memory")
    try:
        from returnn.torch.util import rel_pos_att_triton
    except ImportError as exc:
        raise unittest.SkipTest(f"triton not available ({exc})")
    return rel_pos_att_triton


def _check_rel_pos_att_triton_vs_ref(m, inputs, results, starts, lens, max_len, dropout_p, seed):
    # kernel results on the valid rows vs autograd through a float32 eager reference;
    # inputs (q, k, v, bd[, d_out]), results (out, lse[, dq, dk, dv, dbd]), the bwd is checked when d_out is given
    q, k, v, bd = inputs[:4]
    total, n_heads, _ = q.shape
    r = bd.shape[-1]
    keep = None
    if dropout_p:
        keep = m.dump_mask(total, n_heads, max_len, r, dropout_p=dropout_p, seed=seed, device=q.device)
    for s0, ln in zip(starts.tolist(), lens.tolist()):
        rows = slice(s0, s0 + ln)
        q_, k_, v_, bd_ = [t[rows].float().requires_grad_(True) for t in (q, k, v, bd)]
        idx = (max_len - 1) + torch.arange(ln, device=q.device)[None, :] - torch.arange(ln, device=q.device)[:, None]
        s = torch.einsum("ihd,jhd->hij", q_, k_) / q.shape[-1] ** 0.5
        s = s + bd_.permute(1, 0, 2).gather(2, idx.expand(n_heads, -1, -1))
        w = torch.softmax(s, dim=-1)
        if keep is not None:
            w = w * keep[rows, :, :ln].permute(1, 0, 2).float() / (1.0 - dropout_p)
        out_ref = torch.einsum("hij,jhd->ihd", w, v_)
        expected = [out_ref, torch.logsumexp(s, dim=-1).T]
        if len(inputs) > 4:
            out_ref.backward(inputs[4][rows].float())
            expected += [q_.grad, k_.grad, v_.grad, bd_.grad]
        assert len(expected) == len(results)
        for res, ref in zip(results, expected):
            numpy.testing.assert_allclose(
                res[rows].float().cpu().numpy(), ref.detach().cpu().numpy(), rtol=2e-2, atol=2e-2
            )


def test_cast_packed():
    # rf.cast on packed data runs elementwise on the packed buffer (PackedBackend.cast_raw),
    # e.g. from the behavior_version>=27 keep-dtype path of LayerNorm/RMSNorm.
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input()
    xp = packed.pack(x)
    out_p = rf.cast(xp, "float64")
    assert packed.is_packed(out_p) and out_p.dtype == "float64"
    _assert_equal_non_padded(out_p, rf.cast(x, "float64"), batch_dim, time_dim)


def test_stft_packed():
    # stft on packed audio runs per-seq on the packed buffer (no unpack, no window crosses a seq),
    # bit-identical to the padded stft on the valid output frames.
    rf.select_backend_torch()
    batch_dim = Dim(3, name="batch")
    time_dim = Dim(
        Tensor("time", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor([400, 320, 240], dtype=torch.int32))
    )
    audio = Tensor("audio", dims=[batch_dim, time_dim], dtype="float32")
    audio.raw_tensor = torch.randn(3, 400, generator=torch.Generator().manual_seed(1))
    opts = dict(in_spatial_dim=time_dim, frame_step=80, frame_length=160, fft_length=256)

    out_ref, out_sp, out_feat = rf.stft(audio, **opts)
    warned_before = set(packed._warned_fallback_ops)
    packed._warned_fallback_ops.clear()
    # frame_step | align, so the single-call packed stft applies (like the strided conv)
    xp = packed.regap(packed.pack(audio), 80, align=80)
    out_p, out_sp_p, _ = rf.stft(xp, out_dim=out_feat, **opts)
    warned = set(packed._warned_fallback_ops)
    packed._warned_fallback_ops.update(warned_before)
    assert "stft" not in warned  # ran the single-call packed stft, no unpack fallback
    assert packed.is_packed(out_p) and out_sp_p == out_sp
    _assert_equal_non_padded(out_p, out_ref, batch_dim, out_sp, rtol=1e-4, atol=1e-4)


def _full_model_packed_vs_padded(
    dev: str, *, rtol: float, expected_att_paths: dict, amp: bool = False, atol: float = 1e-4
):
    """
    Full CTC+AED model, packed vs padded storage: losses, encoder output, and ALL parameter grads.

    The other tests here cover the ops in isolation.
    This one covers their composition, which is where a wrong per-seq index
    (a cu_seqlens total, a seq start) can hide:
    the forward still looks plausible while the backward credits the wrong sequence,
    so comparing the grads is the essential part of this test, not an extra.

    :param dev: "cpu" or "cuda". The attention fast paths are device-dependent
        (CPU takes FlexAttention, CUDA the Triton rel-pos kernel),
        so a CPU-only check leaves the kernels that real training runs untested.
    :param rtol: relative tolerance on losses and grads
    :param expected_att_paths: the attention paths the packed run must take.
        Asserted so a regression that silently reroutes to another path
        fails here, instead of passing on a path we did not mean to test.
    :param amp: run the model under autocast bfloat16, as the real trainings do.
        This is also the only way to reach the flash varlen attention path,
        which is gated on cuda + fp16/bf16 (see _torch_sdpa_varlen_attention),
        so an fp32-only test silently covers flex instead.
    :param atol: absolute tolerance for the encoder output comparison
    """
    import contextlib

    from returnn.frontend.encoder.conformer import (
        ConformerEncoder,
        ConformerEncoderLayer,
        ConformerConvSubsample,
        ConformerPositionwiseFeedForward,
    )
    from returnn.frontend.decoder.transformer import TransformerDecoder, FeedForwardGated

    rf.select_backend_torch()

    batch_dim = Dim(3, name="batch")
    seq_lens = [29, 22, 15]  # distinct residues mod 6 (the total downsampling)
    in_dim = Dim(8, name="feat")
    time_dim = Dim(
        Tensor("time", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor(seq_lens, dtype=torch.int32))
    )
    x = Tensor("x", dims=[batch_dim, time_dim, in_dim], dtype="float32")
    x.raw_tensor = torch.randn(3, max(seq_lens), 8, generator=torch.Generator().manual_seed(6)).to(dev)

    vocab_dim = Dim(11, name="vocab")
    wb_vocab_dim = Dim(12, name="vocab_wb")  # + blank
    tgt_time = Dim(
        Tensor("tgt_time", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor([3, 2, 2], dtype=torch.int32))
    )
    targets = Tensor("targets", dims=[batch_dim, tgt_time], dtype="int32", sparse_dim=vocab_dim)
    targets.raw_tensor = torch.randint(0, 11, (3, 3), dtype=torch.int32, generator=torch.Generator().manual_seed(8)).to(
        dev
    )

    with rf.set_default_device_ctx(dev):
        rf.set_random_seed(31)
        # per-head dim must be >= 16: the Triton rel-pos kernel's tl.dot has a 16x16x16 minimum,
        # so 2 heads need at least 32 model dim, else the CUDA path does not compile
        enc_dim = Dim(32, name="enc")
        encoder = ConformerEncoder(
            in_dim,
            enc_dim,
            ff_dim=Dim(24, name="enc-ff"),
            input_layer=ConformerConvSubsample(
                in_dim,
                out_dims=[Dim(4, name="conv1"), Dim(4, name="conv2"), Dim(4, name="conv3")],
                filter_sizes=[(3, 3), (3, 3), (3, 3)],
                pool_sizes=[(1, 2)],
                strides=[(1, 1), (3, 1), (2, 1)],  # total time downsampling 6
            ),
            encoder_layer=rf.build_dict(
                ConformerEncoderLayer,
                ff=rf.build_dict(
                    ConformerPositionwiseFeedForward, activation=rf.build_dict(rf.relu_square), with_bias=False
                ),
                num_heads=2,
                # pin the conv-block BatchNorm masking instead of inheriting the behavior-version
                # default, so this test isolates the packed ops and does not re-test that default.
                # Unmasked, the statistics run over the raw storage (padding frames vs gap frames),
                # so padded and packed cannot agree, see behavior version 29.
                conv_norm_opts={"use_mask": True},
            ),
            num_layers=2,
        )
        decoder = TransformerDecoder(
            enc_dim,
            vocab_dim,
            Dim(32, name="dec"),
            num_layers=2,
            num_heads=2,
            norm=rf.build_dict(rf.RMSNorm),
            ff=rf.build_dict(FeedForwardGated),
            layer_opts=dict(self_att=rf.build_dict(rf.RotaryPosCausalSelfAttention, with_bias=False)),
            dropout=0.0,
            att_dropout=0.0,
        )
        aux_logits = rf.Linear(enc_dim, wb_vocab_dim)

        params = {}
        for mod, prefix in [(encoder, "enc"), (decoder, "dec"), (aux_logits, "aux")]:
            for name, param in mod.named_parameters():
                params[f"{prefix}.{name}"] = param

        def _losses(feats_t, targets_t):
            enc_out, enc_spatial = encoder(feats_t, in_spatial_dim=time_dim)
            log_probs = rf.log_softmax(aux_logits(enc_out), axis=wb_vocab_dim)
            ctc = rf.ctc_loss(
                logits=log_probs,
                logits_normalized=True,
                targets=targets,
                input_spatial_dim=enc_spatial,
                targets_spatial_dim=tgt_time,
                blank_index=wb_vocab_dim.dimension - 1,
            )
            ctc_sum = rf.reduce_sum(ctc, axis=list(ctc.dims))
            enc_state = decoder.transform_encoder(enc_out, axis=enc_spatial)
            logits, _ = decoder(
                targets_t,
                spatial_dim=tgt_time,
                state=decoder.default_initial_state(batch_dims=[batch_dim]),
                encoder=enc_state,
            )
            ce = rf.cross_entropy(estimated=logits, target=targets_t, axis=vocab_dim, estimated_type="logits")
            ce_sum = rf.reduce_sum(ce, axis=list(ce.dims))
            return ctc_sum, ce_sum, enc_out, enc_spatial

        def _take_grads():
            grads = {}
            for name, param in params.items():
                g = param.raw_tensor.grad
                grads[name] = None if g is None else g.detach().float().cpu().clone()
                param.raw_tensor.grad = None
            return grads

        amp_ctx = torch.autocast(device_type=dev, dtype=torch.bfloat16) if amp else contextlib.nullcontext()

        for param in params.values():
            param.raw_tensor.grad = None
        with amp_ctx:
            ctc_ref, ce_ref, enc_ref, spatial_ref = _losses(x, targets)
        (ctc_ref.raw_tensor + ce_ref.raw_tensor).backward()
        grads_ref = _take_grads()

        # isolate this test's fallback bookkeeping (it is global and warn-once)
        warned_before = set(packed._warned_fallback_ops)
        packed._warned_fallback_ops.clear()
        packed.attention_path_counts.clear()
        # align 6 = total downsampling; gap 96 -> 16 at the subsampled rate, for the depthwise conv span
        with amp_ctx:
            ctc_p, ce_p, enc_p, spatial_p = _losses(packed.pack(x, gap=96, align=6), packed.pack(targets))
        (ctc_p.raw_tensor + ce_p.raw_tensor).backward()
        grads_p = _take_grads()
        warned_here = set(packed._warned_fallback_ops)
        packed._warned_fallback_ops.update(warned_before)

        assert not warned_here, f"unexpected unpack fallbacks: {warned_here}"
        assert dict(packed.attention_path_counts) == expected_att_paths, (
            f"attention paths {dict(packed.attention_path_counts)}, expected {expected_att_paths}"
        )

        for name, ref_t, p_t in [("ctc", ctc_ref, ctc_p), ("ce", ce_ref, ce_p)]:
            ref_v, p_v = float(ref_t.raw_tensor), float(p_t.raw_tensor)
            rel = abs(ref_v - p_v) / max(abs(ref_v), 1e-6)
            assert rel < rtol, f"{name} loss: padded {ref_v} vs packed {p_v} (rel {rel})"

        # encoder output, on the non-padded frames only
        actual = packed.unpack(enc_p).copy_transpose([batch_dim, spatial_p, enc_dim])
        expected = enc_ref.copy_transpose([batch_dim, spatial_ref, enc_dim])
        mask = (
            rf.sequence_mask([batch_dim, spatial_ref])
            .copy_compatible_to_dims([batch_dim, spatial_ref])
            .raw_tensor.cpu()
            .numpy()
        )
        numpy.testing.assert_allclose(
            actual.raw_tensor.detach().float().cpu().numpy()[mask],
            expected.raw_tensor.detach().float().cpu().numpy()[mask],
            rtol=rtol,
            atol=atol,
            err_msg="encoder output differs",
        )

        assert len(params) > 50, f"expected the whole model, got {len(params)} params"
        for name in sorted(params):
            g_ref, g_p = grads_ref[name], grads_p[name]
            assert (g_ref is None) == (g_p is None), f"grad {name}: padded {g_ref is None}, packed {g_p is None}"
            if g_ref is None:
                continue
            rel = float((g_ref - g_p).abs().max()) / max(float(g_ref.abs().max()), 1e-8)
            assert rel < rtol, f"grad {name}: max rel diff {rel}"


def test_full_model_packed_vs_padded_grads():
    # CPU: encoder rel-pos attention and the decoder both go through FlexAttention.
    # That needs a recent torch (CI also runs torch 2.0), and without it there is no packed
    # fast path for these attentions at all: the expected paths would not match, and the
    # gated unpack fallback would raise. Nothing to compare then, so skip.
    if not _flex_attention_usable():
        raise unittest.SkipTest("needs FlexAttention (torch >= 2.7)")
    _full_model_packed_vs_padded("cpu", rtol=1e-4, expected_att_paths={"rel_pos_flex": 2, "flex_doc": 4})


def test_full_model_packed_vs_padded_grads_gpu():
    # CUDA takes the Triton rel-pos kernel for the encoder, which the CPU test cannot reach.
    # That is the path real training runs, so a failure here is a training bug, not only a test bug.
    if not torch.cuda.is_available():
        raise unittest.SkipTest("needs CUDA")
    # TF32 would lose more precision than the packed-vs-padded difference we are testing for
    tf32_matmul, tf32_cudnn = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        _full_model_packed_vs_padded("cuda", rtol=1e-3, expected_att_paths={"rel_pos_triton": 2, "flex_doc": 4})
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32_matmul
        torch.backends.cudnn.allow_tf32 = tf32_cudnn


def test_full_model_packed_vs_padded_grads_gpu_bf16():
    # autocast bf16, as the real trainings run.
    # Only here does the decoder reach the flash varlen attention path:
    # it is gated on cuda + fp16/bf16, so the fp32 test above silently covers flex instead,
    # and the flash path is where a wrong cu_seqlens total would live.
    # The tolerance is bf16-wide, but the failure this guards against is not subtle:
    # attending across a sequence boundary moves grads by O(1), not by a few percent.
    if not torch.cuda.is_available():
        raise unittest.SkipTest("needs CUDA")
    _full_model_packed_vs_padded(
        "cuda", rtol=1e-1, atol=1e-1, amp=True, expected_att_paths={"rel_pos_triton": 2, "flash": 4}
    )


def _full_model_packed_traced_replay(dev: str, *, rtol: float, atol: float, allow_att_fallback: bool = False):
    # The graph-captured training regime traces the whole packed step ONCE
    # (aot_function under bound shapes)
    # and re-executes the traced aten program every step.
    # Anything wrongly baked static at trace time,
    # or an op whose backward differs under tracing
    # (found this way: FlexAttention silently drops the grads
    # of score_mod-captured tensors, see test below),
    # is invisible to the eager tests.
    # So: trace the packed step on one batch,
    # replay on batches with other lens and content,
    # and compare losses and every param grad against the non-traced packed run.
    # nop compiler = the traced graph runs with eager kernels:
    # this isolates the trace itself (no Inductor, no CUDA graphs).
    if allow_att_fallback:
        # unpack -> padded attention -> repack: traceable aten ops, numerically exact,
        # so the traced-replay coverage of everything else does not depend on flex/flash.
        # The fast paths must be gated OFF too (rf_packed_att_fast_paths):
        # allowing the fallback alone would not stop the fast paths from winning.
        from returnn.config import Config, global_config_ctx

        packed.set_allowed_fallbacks(["scaled_dot_product_attention", "rel_pos_self_attention"])
        try:
            with global_config_ctx(Config({"rf_packed_att_fast_paths": False})):
                _full_model_packed_traced_replay_impl(dev, rtol=rtol, atol=atol, allow_att_fallback=True)
        finally:
            packed.set_allowed_fallbacks(None)
        return
    # rel-pos self-att on CPU has no traceable grad-correct fast path
    # (Triton is CUDA-only, flex refuses traced grads, per-seq declines under tracing),
    # so its unpack fallback must be allowed;
    # the path assertions below verify CUDA really takes Triton and the decoder stays on flex
    packed.set_allowed_fallbacks(["rel_pos_self_attention"])
    try:
        _full_model_packed_traced_replay_impl(dev, rtol=rtol, atol=atol, allow_att_fallback=False)
    finally:
        packed.set_allowed_fallbacks(None)


def _full_model_packed_traced_replay_impl(dev: str, *, rtol: float, atol: float, allow_att_fallback: bool):
    from functorch.compile import aot_function, nop
    from returnn.frontend.encoder.conformer import (
        ConformerEncoder,
        ConformerEncoderLayer,
        ConformerConvSubsample,
        ConformerPositionwiseFeedForward,
    )
    from returnn.frontend.decoder.transformer import TransformerDecoder, FeedForwardGated

    rf.select_backend_torch()
    n_batch, t_cap, s_cap = 3, 32, 6
    in_dim = Dim(8, name="feat")
    vocab_dim = Dim(11, name="vocab")
    wb_vocab_dim = Dim(12, name="vocab_wb")
    with rf.set_default_device_ctx(dev):
        rf.set_random_seed(31)
        enc_dim = Dim(32, name="enc")
        encoder = ConformerEncoder(
            in_dim,
            enc_dim,
            ff_dim=Dim(24, name="enc-ff"),
            input_layer=ConformerConvSubsample(
                in_dim,
                out_dims=[Dim(4, name="conv1"), Dim(4, name="conv2"), Dim(4, name="conv3")],
                filter_sizes=[(3, 3), (3, 3), (3, 3)],
                pool_sizes=[(1, 2)],
                strides=[(1, 1), (3, 1), (2, 1)],
            ),
            encoder_layer=rf.build_dict(
                ConformerEncoderLayer,
                ff=rf.build_dict(
                    ConformerPositionwiseFeedForward, activation=rf.build_dict(rf.relu_square), with_bias=False
                ),
                num_heads=2,
                conv_norm_opts={"use_mask": True},
            ),
            num_layers=2,
            dropout=0.0,
            att_dropout=0.0,
        )
        decoder = TransformerDecoder(
            enc_dim,
            vocab_dim,
            Dim(32, name="dec"),
            num_layers=2,
            num_heads=2,
            norm=rf.build_dict(rf.RMSNorm),
            ff=rf.build_dict(FeedForwardGated),
            layer_opts=dict(self_att=rf.build_dict(rf.RotaryPosCausalSelfAttention, with_bias=False)),
            dropout=0.0,
            att_dropout=0.0,
        )
        aux_logits = rf.Linear(enc_dim, wb_vocab_dim)
        # params are explicit trace inputs, like the training capture does
        # (closure tensors would be baked as graph constants, then FakeTensor tracing rejects them)
        rf_params = []
        param_names = []
        for mod, prefix in [(encoder, "enc"), (decoder, "dec"), (aux_logits, "aux")]:
            for name, param in mod.named_parameters():
                rf_params.append(param)
                param_names.append(f"{prefix}.{name}")
        orig_raws = [p.raw_tensor for p in rf_params]
        trainable = [r.requires_grad for r in orig_raws]

        def step(raws):
            x_raw, lens_raw, tgt_raw, tgt_lens_raw = raws[:4]
            param_raws = raws[4:]
            for p_, t in zip(rf_params, param_raws):
                p_.raw_tensor = t
            try:
                return _step_inner(x_raw, lens_raw, tgt_raw, tgt_lens_raw, param_raws)
            finally:
                for p_, r0 in zip(rf_params, orig_raws):
                    p_.raw_tensor = r0

        def _step_inner(x_raw, lens_raw, tgt_raw, tgt_lens_raw, param_raws):
            batch_dim = Dim(n_batch, name="batch")
            time_dim = Dim(Tensor("time", dims=[batch_dim], dtype="int32", raw_tensor=lens_raw), capacity=t_cap)
            tgt_time = Dim(Tensor("tgt_time", dims=[batch_dim], dtype="int32", raw_tensor=tgt_lens_raw), capacity=s_cap)
            x = Tensor("x", dims=[batch_dim, time_dim, in_dim], dtype="float32", raw_tensor=x_raw)
            targets = Tensor(
                "targets", dims=[batch_dim, tgt_time], dtype="int32", sparse_dim=vocab_dim, raw_tensor=tgt_raw
            )
            with rf.set_static_traceable_ctx():
                # align 6 = total downsampling; gap 96 -> 16 at the subsampled rate
                xp = packed.pack(x, gap=96, align=6, total_bound=n_batch * (t_cap + 96))
                tp = packed.pack(targets, total_bound=n_batch * s_cap)
                enc_out, enc_spatial = encoder(xp, in_spatial_dim=time_dim)
                log_probs = rf.log_softmax(aux_logits(enc_out), axis=wb_vocab_dim)
                ctc = rf.ctc_loss(
                    logits=log_probs,
                    logits_normalized=True,
                    targets=tp,
                    input_spatial_dim=enc_spatial,
                    targets_spatial_dim=tgt_time,
                    blank_index=wb_vocab_dim.dimension - 1,
                )
                ctc_sum = rf.reduce_sum(ctc, axis=list(ctc.dims))
                enc_state = decoder.transform_encoder(enc_out, axis=enc_spatial)
                logits, _ = decoder(
                    tp,
                    spatial_dim=tgt_time,
                    state=decoder.default_initial_state(batch_dims=[batch_dim]),
                    encoder=enc_state,
                )
                ce = rf.cross_entropy(estimated=logits, target=tp, axis=vocab_dim, estimated_type="logits")
                ce_sum = rf.reduce_sum(ce, axis=list(ce.dims))
            loss = ctc_sum.raw_tensor + ce_sum.raw_tensor
            train_raws = [t for t, tr in zip(param_raws, trainable) if tr]
            grads = torch.autograd.grad(loss, train_raws, allow_unused=True)
            grads = [g if g is not None else torch.zeros_like(t) for g, t in zip(grads, train_raws)]
            return tuple(t.detach() for t in [ctc_sum.raw_tensor, ce_sum.raw_tensor, *grads])

        gen = torch.Generator().manual_seed(7)

        def make_batch(seq_lens, tgt_lens):
            # lens on the SAME device as the data: the device-lens regime the engine uses
            # (host-side lens would need host reads inside the trace, which is untraceable)
            x_raw = torch.randn(n_batch, t_cap, 8, generator=gen).to(dev)
            lens_raw = torch.tensor(seq_lens, dtype=torch.int32).to(dev)
            tgt_raw = torch.randint(0, 11, (n_batch, s_cap), dtype=torch.int32, generator=gen).to(dev)
            tgt_lens_raw = torch.tensor(tgt_lens, dtype=torch.int32).to(dev)
            return x_raw, lens_raw, tgt_raw, tgt_lens_raw

        # trace on the first batch; the later batches differ in lens (order too) and content,
        # so anything the trace froze from batch 0 fails the comparison there.
        # Every batch holds one capacity-length seq (audio and targets):
        # the CPU flex fast path sizes pos_emb from the capacity under static tracing
        # but checks applicability against the batch max len,
        # so a batch below capacity would reroute to the generic path mid-test.
        batches = [
            make_batch([32, 22, 15], [6, 2, 2]),
            make_batch([17, 32, 9], [1, 6, 2]),
            make_batch([12, 26, 32], [5, 1, 6]),
        ]
        n_train = sum(trainable)
        packed.attention_path_counts.clear()
        compiled = aot_function(step, fw_compiler=nop)
        for i, batch in enumerate(batches):
            raws = list(batch) + orig_raws
            expected = step(raws)
            actual = compiled(raws)
            assert len(expected) == len(actual) == 2 + n_train
            names = ["ctc", "ce"] + [f"grad {n}" for n, tr in zip(param_names, trainable) if tr]
            for name, e, a in zip(names, expected, actual):
                numpy.testing.assert_allclose(
                    a.detach().cpu().numpy(),
                    e.detach().cpu().numpy(),
                    rtol=rtol,
                    atol=atol,
                    err_msg=f"batch {i}, {name} differs between traced replay and eager",
                )

        # a silent reroute to another attention path would test something else -- assert what ran
        paths = dict(packed.attention_path_counts)
        if allow_att_fallback:
            assert not paths, f"expected only the unpack fallbacks, got fast paths {paths}"
        elif dev == "cuda":
            assert paths.get("rel_pos_triton"), f"expected the Triton rel-pos path, got {paths}"
        else:
            assert paths.get("flex_doc") and not paths.get("rel_pos_triton"), f"expected flex_doc only, got {paths}"


def test_full_model_packed_traced_program_replay():
    # CPU, CI-runnable; encoder rel-pos att via the allowed unpack fallback,
    # decoder self/cross att through flex_doc (see the path assertions in the helper).
    # This found the FlexAttention captured-grads drop:
    # the traced grads for linear_pos / pos_bias_v came out exactly zero,
    # so the rel-pos flex path now refuses traced training steps (see the gate in _packed_backend).
    # The Triton rel-pos kernel (the CUDA path real training captures) is unaffected,
    # verified on real checkpoints (the pos params train) and covered by the _gpu variant.
    if not _flex_attention_usable():
        raise unittest.SkipTest("needs FlexAttention (torch >= 2.7)")
    # torch 2.7 dynamo quirk: a REAL flex HOP compile earlier in the process
    # (e.g. test_conformer's eager rel-pos flex) poisons the next flex compile UNDER FAKE TRACING
    # (dynamo skip error on torch._library.utils.is_builtin inside can_auto_functionalize).
    # Resetting dynamo clears the stale compile state; graph_capture does the same before tracing.
    torch._dynamo.reset()
    # atol covers fp32 reassociation noise of the decomposed traced ops (observed ~2e-6)
    _full_model_packed_traced_replay("cpu", rtol=1e-4, atol=1e-5)


def test_full_model_packed_traced_program_replay_fallback_att():
    # No flex/flash dependency: the attentions take the (explicitly allowed) unpack fallback,
    # which is numerically exact and fully traceable,
    # so this variant runs on older torch, is immune to the flex dynamo quirk above,
    # and keeps the REAL model structure (rel-pos self-att) incl. its grads.
    # Everything else (pack/regap, conv relayouts, packed CTC, losses, all grads)
    # still gets the traced-replay coverage.
    _full_model_packed_traced_replay("cpu", rtol=1e-4, atol=1e-5, allow_att_fallback=True)


def test_full_model_packed_traced_program_replay_gpu():
    # CUDA: the encoder takes the Triton rel-pos kernel, i.e. the path real training captures.
    if not torch.cuda.is_available():
        raise unittest.SkipTest("needs CUDA")
    tf32_matmul, tf32_cudnn = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        _full_model_packed_traced_replay("cuda", rtol=1e-3, atol=1e-5)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32_matmul
        torch.backends.cudnn.allow_tf32 = tf32_cudnn


def test_conv_packed_auto_realign():
    # A stride-incompatible align is repaired like an insufficient gap:
    # the conv re-aligns and stays packed, instead of dropping to the unpack fallback.
    rf.select_backend_torch()
    x, batch_dim, time_dim, in_dim = _make_input(batch_size=3, seq_lens=(29, 22, 15), feat=8, seed=6)
    with rf.set_default_device_ctx("cpu"):
        rf.set_random_seed(31)
        conv = rf.Conv1d(in_dim, Dim(6, name="out"), filter_size=3, padding="same", strides=3)
        out_ref, sp_ref = conv(x, in_spatial_dim=time_dim)

        warned_before = set(packed._warned_fallback_ops)
        packed._warned_fallback_ops.clear()
        # align 1 does not divide stride 3
        out_p, sp_p = conv(packed.pack(x, gap=4, align=1), in_spatial_dim=time_dim)
        warned = set(packed._warned_fallback_ops)
        packed._warned_fallback_ops.update(warned_before)

        assert packed.is_packed(out_p), "conv left the packed representation"
        assert not warned, f"unexpected fallback: {warned}"
        # the out align is the realigned in align divided by the stride, so it is not checked here
        _assert_equal_non_padded(out_p, out_ref, batch_dim, sp_ref)


def test_conv_packed_auto_realign_static():
    # Same under static tracing, where the realign must also derive a new total bound
    # (the align change shifts every per-seq footprint).
    rf.select_backend_torch()
    batch_dim = Dim(3, name="batch")
    seq_lens = [29, 22, 15]
    cap = 36
    in_dim = Dim(8, name="feat")
    time_dim = Dim(
        Tensor("time", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor(seq_lens, dtype=torch.int32)),
        capacity=cap,
    )
    x = Tensor("x", dims=[batch_dim, time_dim, in_dim], dtype="float32")
    x.raw_tensor = torch.randn(3, cap, 8, generator=torch.Generator().manual_seed(6))

    with rf.set_default_device_ctx("cpu"):
        rf.set_random_seed(31)
        conv = rf.Conv1d(in_dim, Dim(6, name="out"), filter_size=3, padding="same", strides=3)
        out_ref, sp_ref = conv(x, in_spatial_dim=time_dim)

        warned_before = set(packed._warned_fallback_ops)
        packed._warned_fallback_ops.clear()
        with rf.set_static_traceable_ctx():
            xp = packed.pack(x, gap=4, align=1, total_bound=3 * (cap + 4))
            out_p, sp_p = conv(xp, in_spatial_dim=time_dim)
        warned = set(packed._warned_fallback_ops)
        packed._warned_fallback_ops.update(warned_before)

        assert packed.is_packed(out_p), "conv left the packed representation"
        assert not warned, f"unexpected fallback: {warned}"
        assert out_p.raw_tensor.packed_dim.dimension is not None, "lost the static bound"
        _assert_equal_non_padded(out_p, out_ref, batch_dim, sp_ref)


def test_shift_and_pad_with_a_per_seq_pad_value():
    """a pad value over the batch dim applies per sequence in the packed shift and pad"""
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input(batch_size=3, seq_lens=(7, 5, 4))
    xp = packed.pack(x, gap=2)
    pad = Tensor("pad", dims=[batch_dim], dtype="float32", raw_tensor=torch.tensor([100.0, 200.0, 300.0]))
    for shift, amount in ((rf.shift_right, 2), (rf.shift_left, 1)):
        ref = shift(x, axis=time_dim, pad_value=pad, amount=amount)
        out_p = shift(xp, axis=time_dim, pad_value=pad, amount=amount)
        assert packed.is_packed(out_p), shift.__name__
        _assert_equal_non_padded(out_p, ref, batch_dim, time_dim)
    ref, (padded_time,) = rf.pad(x, axes=[time_dim], padding=[(1, 0)], value=pad)
    out_p, _ = rf.pad(xp, axes=[time_dim], padding=[(1, 0)], out_dims=[padded_time], value=pad)
    assert packed.is_packed(out_p)
    _assert_equal_non_padded(out_p, ref, batch_dim, padded_time)


def test_shift_keeps_the_packing():
    """
    a packed shift (pad, then slice back to the same spatial dim) comes back in the packing it started from,
    dense, with a gap smaller and with one larger than the shift, and in a bound buffer under static tracing
    """
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input(batch_size=3, seq_lens=(7, 5, 4))
    for gap, traced in ((0, False), (1, False), (3, False), (0, True)):
        with rf.set_static_traceable_ctx() if traced else rf.set_default_device_ctx("cpu"):
            time_dim.capacity = 7 if traced else None
            xp = packed.pack(x, gap=gap, total_bound=24 if traced else None)
            for shift, amount in ((rf.shift_right, 2), (rf.shift_left, 1)):
                out_p = shift(xp, axis=time_dim, pad_value=0.0, amount=amount)
                assert out_p.raw_tensor.same_packing(xp.raw_tensor), (gap, traced, shift.__name__, out_p.raw_tensor)
                ref = shift(x, axis=time_dim, pad_value=0.0, amount=amount)
                _assert_equal_non_padded(out_p, ref, batch_dim, time_dim)
    time_dim.capacity = None


def test_shift_along_the_packed_dim_keeps_the_packing():
    """a shift along the innermost packed dim stays in the packed dim of its input, also with gap 0"""
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input(batch_size=3, seq_lens=(7, 5, 4))
    xp = packed.pack(x)
    for shift, amount in ((rf.shift_right, 2), (rf.shift_left, 1)):
        ref = shift(x, axis=time_dim, pad_value=7.0, amount=amount)
        packed._warned_fallback_ops.clear()
        out_p = shift(xp, axis=time_dim, pad_value=7.0, amount=amount)
        assert not packed._warned_fallback_ops, (shift.__name__, packed._warned_fallback_ops)
        assert out_p.raw_tensor.packed_dim is xp.raw_tensor.packed_dim, shift.__name__
        _assert_equal_non_padded(out_p, ref, batch_dim, time_dim)


def test_regap_of_entirely_empty_sequences():
    """a packing whose sequences are all empty can still be re-laid out"""
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input(seq_lens=(0, 0), feat=1)
    out = packed.regap(packed.pack(x), 2)
    assert packed.is_packed(out) and out.raw_tensor.gap == 2
    assert torch.equal(out.raw_tensor.inner.raw_tensor, torch.zeros(4, 1))  # 2 seqs, gap 2 each
    assert tuple(packed.unpack(out).copy_transpose([batch_dim, time_dim, feat_dim]).raw_tensor.shape) == (2, 0, 1)


def test_pack_dense_total_bound_static_buffer():
    """a dense pack with total_bound allocates the bound-sized static buffer, content first"""
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input(seq_lens=(4, 2))
    xp = packed.pack(x, total_bound=10)
    raw = xp.raw_tensor
    assert raw.packed_dim.dimension == 10 and raw.inner.raw_tensor.shape[0] == 10, raw
    assert raw.content_bound == 10, raw
    _assert_equal_non_padded(xp, x, batch_dim, time_dim)
    content = torch.cat([x.raw_tensor[0, :4], x.raw_tensor[1, :2]])
    numpy.testing.assert_allclose(raw.inner.raw_tensor[:6].detach().numpy(), content.numpy())


def test_moments_float32_statistics_in_every_layout():
    """
    with ``rf_moments_float32``, the statistics of a normalization must not depend on the storage.
    A bfloat16 reduction over a few thousand rows drifts by several ulps, and differently per layout,
    since the padded and the exact packed path take a direct mean where a bound buffer divides a masked
    sum by its count, so the moments are taken and returned in float32
    """
    from returnn.config import Config, global_config_ctx

    rf.select_backend_torch()
    lens = [997, 613, 421]
    batch_dim = Dim(len(lens), name="batch")
    time_dim = Dim(
        Tensor("lens", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor(lens, dtype=torch.int32)),
        name="time",
    )
    feat_dim = Dim(8, name="feat")
    gen = torch.Generator().manual_seed(4)
    raw = (torch.randn(len(lens), max(lens), feat_dim.dimension, generator=gen) * 0.1 + 3.0).to(torch.bfloat16)
    x = Tensor("x", dims=[batch_dim, time_dim, feat_dim], dtype="bfloat16", raw_tensor=raw, feature_dim=feat_dim)

    rows = torch.cat([raw[b, :n] for b, n in enumerate(lens)]).double()
    want = (rows.mean(dim=0).float(), rows.var(dim=0, correction=0).float())

    bound = packed.pack(x, dims=[batch_dim, time_dim], gap=3, align=1, total_bound=sum(lens) + 200)
    # junk past the content, which a wrong mask would pull into the statistics
    bound.raw_tensor.inner.raw_tensor[sum(lens) + 6 :] = 123.0
    layouts = (("padded", x), ("packed", packed.pack(x, dims=[batch_dim, time_dim])), ("bound packed", bound))
    with global_config_ctx(Config({"rf_moments_float32": True})):
        for name, source in layouts:
            mean, variance = rf.moments(source, axis=[batch_dim, time_dim])
            assert (mean.dtype, variance.dtype) == ("float32", "float32"), (name, mean.dtype, variance.dtype)
            for value, reference, what in ((mean, want[0], "mean"), (variance, want[1], "variance")):
                torch.testing.assert_close(
                    value.copy_compatible_to_dims_raw([feat_dim]), reference, rtol=1e-5, atol=0, msg=f"{name} {what}"
                )


def test_reduce_over_time_dense_bound_tail():
    """a dense bound-sized buffer has unused rows past the content, which no per-sequence op may count"""
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input(seq_lens=(4, 2))
    xp = packed.regap(packed.pack(x), 0, total_bound=10)
    assert xp.raw_tensor.packed_dim.dimension == 10
    for mode in ("mean", "sum", "logsumexp"):
        out_p = rf.reduce(xp, mode=mode, axis=time_dim)
        out_ref = rf.reduce(x, mode=mode, axis=time_dim)
        assert not packed.is_packed(out_p)
        out_p = out_p.copy_compatible_to_dims(out_ref.dims)
        numpy.testing.assert_allclose(
            out_p.raw_tensor.detach().numpy(), out_ref.raw_tensor.detach().numpy(), rtol=1e-5, atol=1e-6, err_msg=mode
        )
    for fn in (rf.softmax, rf.log_softmax):
        out_p = fn(xp, axis=time_dim)
        assert packed.is_packed(out_p), fn.__name__
        _assert_equal_non_padded(out_p, fn(x, axis=time_dim), batch_dim, time_dim)


def test_batch_norm_packed_dense_bound_train():
    """batch_norm statistics ignore the unused tail of a dense bound-sized buffer"""
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input(seq_lens=(5, 3), feat=4, seed=8)
    with rf.set_default_device_ctx("cpu"):
        rf.set_random_seed(3)
        bn_dense = rf.BatchNorm(feat_dim, use_mask=False)
        bn_bound = rf.BatchNorm(feat_dim, use_mask=False)
        with rf.get_run_ctx().train_flag_ctx(True):
            out_dense = bn_dense(packed.pack(x))
            out_bound = bn_bound(packed.regap(packed.pack(x), 0, total_bound=16))
        assert packed.is_packed(out_bound)
    _assert_equal_non_padded(out_bound, packed.unpack(out_dense), batch_dim, time_dim)
    for p_dense, p_bound in [
        (bn_dense.running_mean, bn_bound.running_mean),
        (bn_dense.running_variance, bn_bound.running_variance),
    ]:
        numpy.testing.assert_allclose(
            p_dense.raw_tensor.detach().numpy(), p_bound.raw_tensor.detach().numpy(), rtol=1e-5, atol=1e-6
        )


def test_batch_norm_packed_non_finite_junk_rows():
    """non-finite values in the junk rows (gap frames, bound tail) reach neither the valid outputs nor any gradient"""
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input(seq_lens=(5, 3), feat=4, seed=8)
    valid = (torch.arange(5)[None, :] < torch.tensor([5, 3])[:, None]).to(torch.float32)[..., None]
    weights = torch.randn(x.raw_tensor.shape, generator=torch.Generator().manual_seed(1)) * valid

    def _run(layout: str, junk: float):
        raw = x.raw_tensor.detach().clone().requires_grad_()
        xr = Tensor("x", dims=x.dims, dtype="float32", raw_tensor=raw)
        xp = packed.pack(xr, gap=2) if layout == "gapped" else packed.regap(packed.pack(xr), 0, total_bound=16)
        xp = xp.raw_tensor.rewrap(rf.where(packed._frame_mask(xp.raw_tensor), xp.raw_tensor.inner, junk))
        with rf.set_default_device_ctx("cpu"):
            bn = rf.BatchNorm(feat_dim, use_mask=False)
            with rf.get_run_ctx().train_flag_ctx(True):
                out = packed.unpack(bn(xp)).copy_compatible_to_dims(x.dims).raw_tensor
        (out * weights).sum().backward()
        return {"out": (out * valid).detach(), "x grad": raw.grad, "gamma grad": bn.gamma.raw_tensor.grad}

    for layout in ("gapped", "bound"):
        ref = _run(layout, 0.0)
        for junk in (float("nan"), float("inf")):
            res = _run(layout, junk)
            for key in ref:
                numpy.testing.assert_allclose(
                    res[key].numpy(), ref[key].numpy(), rtol=1e-6, atol=1e-6, err_msg=f"{layout}, {junk}, {key}"
                )


def test_gather_with_indices_packed_over_another_time_dim():
    """
    indices packed over their own time dim select frames of the source per sequence,
    so the result takes the packing of the indices, e.g. label states gathered onto the frames of an alignment
    """
    rf.select_backend_torch()
    x, batch_dim, label_dim, feat_dim = _make_input(batch_size=3, seq_lens=(4, 2, 3))
    frame_dim = Dim(
        Tensor("frames", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor([6, 7, 3], dtype=torch.int32)),
        name="frames",
    )
    idx = Tensor("idx", dims=[batch_dim, frame_dim], dtype="int32", sparse_dim=label_dim)
    idx.raw_tensor = torch.tensor(
        [[0, 0, 1, 2, 3, 3, 0], [0, 0, 0, 1, 1, 1, 1], [2, 1, 0, 0, 0, 0, 0]], dtype=torch.int32
    )
    beyond = Tensor("idx_beyond", dims=[batch_dim, frame_dim], dtype="int32", sparse_dim=label_dim)
    beyond.raw_tensor = idx.raw_tensor + 2
    for source_gap, index_gap in ((0, 0), (2, 0), (0, 3)):
        xp = packed.pack(x, gap=source_gap)
        for indices, clip_to_valid in ((idx, False), (beyond, True)):
            indices_p = packed.pack(indices, gap=index_gap)
            ref = rf.gather(x, indices=indices, axis=label_dim, clip_to_valid=clip_to_valid)
            packed._warned_fallback_ops.clear()
            out = rf.gather(xp, indices=indices_p, axis=label_dim, clip_to_valid=clip_to_valid)
            assert not packed._warned_fallback_ops, packed._warned_fallback_ops
            assert out.dims == ref.dims, (out.dims, ref.dims)
            assert out.raw_tensor.packed_dim is indices_p.raw_tensor.packed_dim
            _assert_equal_non_padded(out, ref, batch_dim, frame_dim)

    # the captured regime: bound-sized buffers on both sides, the result keeps the bound of the indices
    label_dim.capacity, frame_dim.capacity = 4, 7
    xp = packed.pack(x, total_bound=16)
    indices_p = packed.pack(beyond, total_bound=24)
    with rf.set_static_traceable_ctx():
        out = rf.gather(xp, indices=indices_p, axis=label_dim, clip_to_valid=True)
    assert out.raw_tensor.packed_dim.dimension == 24, out.raw_tensor
    ref = rf.gather(x, indices=beyond, axis=label_dim, clip_to_valid=True)
    _assert_equal_non_padded(out, ref, batch_dim, frame_dim)

    # the gradient reaches the source rows the valid frames read, the padded frames of the reference are masked out
    x.raw_tensor.requires_grad_(True)
    valid = (torch.arange(7)[None, :] < frame_dim.dyn_size_ext.raw_tensor[:, None])[:, :, None]
    ref = rf.gather(x, indices=idx, axis=label_dim)
    (grad_ref,) = torch.autograd.grad(((ref.raw_tensor * valid) ** 2).sum(), x.raw_tensor)
    out = packed.unpack(rf.gather(packed.pack(x), indices=packed.pack(idx), axis=label_dim))
    out_raw = out.copy_compatible_to_dims(ref.dims).raw_tensor
    (grad,) = torch.autograd.grad(((out_raw * valid) ** 2).sum(), x.raw_tensor)
    numpy.testing.assert_allclose(grad.numpy(), grad_ref.numpy(), rtol=1e-6)


def test_gather_into_the_indices_packing_with_nothing_to_read():
    """without any frame the indices can still have gap or bound rows, which an empty source buffer cannot serve"""
    rf.select_backend_torch()
    batch_dim = Dim(2, name="batch")
    feat_dim = Dim(3, name="feat")
    for label_lens in ([2, 1], [0, 0]):
        _, label_dim = _seqs("labels", batch_dim, label_lens, [[0] * n for n in label_lens])
        idx, frame_dim = _seqs("idx", batch_dim, [0, 0], [[], []], sparse_dim=label_dim)
        for dims in ([batch_dim, label_dim, frame_dim, feat_dim], [batch_dim, label_dim, feat_dim]):
            x = Tensor("x", dims=dims, dtype="float32", feature_dim=feat_dim)
            x.raw_tensor = torch.zeros([d.get_dim_value() for d in dims], requires_grad=True)
            ref = rf.gather(x, indices=idx, axis=label_dim)
            for layout in (dict(gap=2), dict(total_bound=8)):
                indices_p = packed.pack(idx, **layout)
                out = rf.gather(packed.pack(x, dims=[batch_dim, label_dim]), indices=indices_p, axis=label_dim)
                assert out.raw_tensor.packed_dim is indices_p.raw_tensor.packed_dim, (label_lens, dims, layout)
                assert out.dims_set == ref.dims_set and out.feature_dim == ref.feature_dim, (out, ref)
                out_raw = packed.unpack(out).copy_compatible_to_dims_raw(ref.dims)
                assert out_raw.shape == ref.raw_tensor.shape, (label_lens, dims, layout, out_raw.shape)
                (grad,) = torch.autograd.grad(out_raw.sum(), x.raw_tensor)
                assert not grad.any(), (label_lens, dims, layout)

    # a frame which does read from an empty source still fails, packed as padded
    _, label_dim = _seqs("labels", batch_dim, [0, 0], [[], []])
    idx, _ = _seqs("idx", batch_dim, [1, 0], [[0], []], sparse_dim=label_dim)
    x = Tensor("x", dims=[batch_dim, label_dim, feat_dim], dtype="float32", raw_tensor=torch.zeros(2, 0, 3))
    for source, indices in ((x, idx), (packed.pack(x), packed.pack(idx, gap=2))):
        with pytest.raises((RuntimeError, IndexError)):
            rf.gather(source, indices=indices, axis=label_dim)


def test_gather_into_the_indices_packing_from_a_source_which_carries_its_time_dim():
    """
    as test_gather_with_an_index_time_dim_which_the_source_carries_too, with the indices packed over the frames:
    frame t reads column t of its row, and the result takes the packing of the indices
    """
    rf.select_backend_torch()
    batch_dim = Dim(3, name="batch")
    label_dim, frame_dim = (
        Dim(Tensor(name, dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor(lens, dtype=torch.int32)), name=name)
        for name, lens in (("labels", [3, 2, 4]), ("frames", [4, 6, 3]))
    )
    feat_dim = Dim(2, name="feat")
    x = Tensor("x", dims=[batch_dim, label_dim, frame_dim, feat_dim], dtype="float32")
    x.raw_tensor = torch.randn(3, 4, 6, 2, generator=torch.Generator().manual_seed(1))
    idx = Tensor("idx", dims=[batch_dim, frame_dim], dtype="int32", sparse_dim=label_dim)
    idx.raw_tensor = torch.tensor([[0, 1, 2, 2, 0, 0], [0, 0, 1, 1, 1, 0], [3, 1, 0, 0, 0, 0]], dtype=torch.int32)
    beyond = Tensor("idx_beyond", dims=[batch_dim, frame_dim], dtype="int32", sparse_dim=label_dim)
    beyond.raw_tensor = idx.raw_tensor + 3
    for source_gap, index_gap in ((0, 0), (2, 3)):
        xp = packed.pack(x, dims=[batch_dim, label_dim], gap=source_gap)
        for plain, clip_to_valid in ((idx, False), (beyond, True)):
            ref = rf.gather(x, indices=plain, axis=label_dim, clip_to_valid=clip_to_valid)
            assert ref.dims_set == {batch_dim, frame_dim, feat_dim}
            indices = packed.pack(plain, dims=[batch_dim, frame_dim], gap=index_gap)
            packed._warned_fallback_ops.clear()
            out = rf.gather(xp, indices=indices, axis=label_dim, clip_to_valid=clip_to_valid)
            assert not packed._warned_fallback_ops, packed._warned_fallback_ops
            assert out.raw_tensor.packed_dim is indices.raw_tensor.packed_dim
            assert out.dims_set == ref.dims_set, (out.dims, ref.dims)
            _assert_equal_non_padded(out, ref, batch_dim, frame_dim)

    # the captured regime: bound-sized buffers, the columns come from the declared capacity
    label_dim.capacity, frame_dim.capacity = 4, 6
    xp = packed.pack(x, dims=[batch_dim, label_dim], total_bound=12)
    indices_p = packed.pack(idx, dims=[batch_dim, frame_dim], total_bound=20)
    with rf.set_static_traceable_ctx():
        out = rf.gather(xp, indices=indices_p, axis=label_dim)
    assert out.raw_tensor.packed_dim.dimension == 20, out.raw_tensor
    _assert_equal_non_padded(out, rf.gather(x, indices=idx, axis=label_dim), batch_dim, frame_dim)

    # the gradient reaches exactly the cells the valid frames read
    x.raw_tensor.requires_grad_(True)
    valid = (torch.arange(6)[None, :] < frame_dim.dyn_size_ext.raw_tensor[:, None])[:, :, None]
    ref = rf.gather(x, indices=idx, axis=label_dim)
    ref_raw = ref.copy_transpose([batch_dim, frame_dim, feat_dim]).raw_tensor
    (grad_ref,) = torch.autograd.grad(((ref_raw * valid) ** 2).sum(), x.raw_tensor)
    out = rf.gather(packed.pack(x, dims=[batch_dim, label_dim]), indices=packed.pack(idx), axis=label_dim)
    out_raw = packed.unpack(out).copy_transpose([batch_dim, frame_dim, feat_dim]).raw_tensor
    (grad,) = torch.autograd.grad(((out_raw * valid) ** 2).sum(), x.raw_tensor)
    numpy.testing.assert_allclose(grad.numpy(), grad_ref.numpy(), rtol=1e-6)


def test_scatter_along_the_packed_dim_into_another_time_dim():
    """
    the inverse of the re-laid-out gather: every frame of the packed source writes to a position of its own
    sequence along a new time dim, and the result is packed over that dim,
    e.g. audio frames written to their places in a longer stream which other frames fill up
    """
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input(batch_size=3, seq_lens=(4, 2, 3))
    out_dim = Dim(
        Tensor("out_lens", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor([7, 3, 6], dtype=torch.int32)),
        name="out",
    )
    idx = Tensor("idx", dims=[batch_dim, time_dim], dtype="int32", sparse_dim=out_dim)
    # the last sequence writes two frames to one position, the padded entries of the others point anywhere
    idx.raw_tensor = torch.tensor([[0, 2, 3, 6], [1, 2, 6, 6], [0, 0, 5, 1]], dtype=torch.int32)
    for gap in (0, 2):
        xp = packed.pack(x, gap=gap)
        for indices in (idx, packed.pack(idx, gap=gap)):
            for mode in ("sum", "max"):
                ref = rf.scatter(x, indices=idx, indices_dim=time_dim, out_dim=out_dim, mode=mode)
                packed._warned_fallback_ops.clear()
                out = rf.scatter(xp, indices=indices, indices_dim=time_dim, out_dim=out_dim, mode=mode)
                assert not packed._warned_fallback_ops, packed._warned_fallback_ops
                assert packed.is_packed(out) and out.raw_tensor.orig_dims == (batch_dim, out_dim), out
                assert out.dims_set == ref.dims_set, (out.dims, ref.dims)
                _assert_equal_non_padded(out, ref, batch_dim, out_dim)

    # the captured regime: a bound-sized source, the result gets a static buffer from the capacities
    time_dim.capacity, out_dim.capacity = 4, 7
    with rf.set_static_traceable_ctx():
        out = rf.scatter(packed.pack(x, total_bound=12), indices=idx, indices_dim=time_dim, out_dim=out_dim)
    assert out.raw_tensor.packed_dim.dimension is not None, out.raw_tensor
    _assert_equal_non_padded(out, rf.scatter(x, indices=idx, indices_dim=time_dim, out_dim=out_dim), batch_dim, out_dim)

    # the gradient of a written position goes back to the frames which wrote it
    x.raw_tensor.requires_grad_(True)
    weight = torch.randn(3, 7, 4, generator=torch.Generator().manual_seed(5))
    valid = (torch.arange(7)[None, :] < out_dim.dyn_size_ext.raw_tensor[:, None])[:, :, None]
    ref = rf.scatter(x, indices=idx, indices_dim=time_dim, out_dim=out_dim)
    ref_raw = ref.copy_transpose([batch_dim, out_dim, feat_dim]).raw_tensor
    (grad_ref,) = torch.autograd.grad((ref_raw * weight * valid).sum(), x.raw_tensor)
    out = rf.scatter(packed.pack(x), indices=idx, indices_dim=time_dim, out_dim=out_dim)
    out_raw = packed.unpack(out).copy_transpose([batch_dim, out_dim, feat_dim]).raw_tensor
    (grad,) = torch.autograd.grad((out_raw * weight * valid).sum(), x.raw_tensor)
    numpy.testing.assert_allclose(grad.numpy(), grad_ref.numpy(), rtol=1e-6)


def _seqs(name: str, batch_dim: Dim, lens, values, **kwargs) -> Tuple[Tensor, Dim]:
    """:return: a [batch, time] tensor with the given per-sequence values (rows padded with zeros), and its time dim"""
    time_dim = Dim(
        Tensor(f"{name}_lens", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor(lens, dtype=torch.int32)),
        name=f"{name}_time",
    )
    width = max(max(lens), 1)
    raw = torch.tensor([list(row) + [0] * (width - len(row)) for row in values])
    x = Tensor(name, dims=[batch_dim, time_dim], dtype="int32" if raw.dtype == torch.int64 else "float32", **kwargs)
    x.raw_tensor = raw.to(torch.int32 if raw.dtype == torch.int64 else torch.float32)[:, : max(lens)]
    return x, time_dim


def test_search_sorted_per_seq_encodes_within_the_range_of_its_numbers():
    """
    the search over all sequences at once puts the sequence index in front of every number, and the width it
    reserves per sequence has to follow the numbers, not their dtype: a width of the whole int32 range writes
    a constant past the largest int32 into the encoding, which a backend that indexes with int32 cannot hold
    """
    rf.select_backend_torch()
    batch_dim_ = Dim(2, name="batch")
    lens = torch.tensor([5, 3], dtype=torch.int32), torch.tensor([3, 2], dtype=torch.int32)
    kv_time = Dim(Tensor("kv_lens", [batch_dim_], dtype="int32", raw_tensor=lens[0]), name="kv")
    q_time = Dim(Tensor("q_lens", [batch_dim_], dtype="int32", raw_tensor=lens[1]), name="q")

    def _search(keys_raw, values_raw):
        """:return: (the positions per query, the widest number the encoding produced)"""
        keys = Tensor("keys", [batch_dim_, kv_time], dtype="int32", raw_tensor=keys_raw)
        values = Tensor("values", [batch_dim_, q_time], dtype="int32", raw_tensor=values_raw)
        widest = []
        orig = rf.search_sorted

        def _record(sorted_seq, values_, **kwargs):
            if not packed.is_packed(sorted_seq):  # the encoded buffer, not the packed operand handed in
                widest.append(int(sorted_seq.raw_tensor.abs().max()))
            return orig(sorted_seq, values_, **kwargs)

        rf.search_sorted = _record
        try:
            out = rf.search_sorted(
                packed.pack(keys), packed.pack(values), axis=kv_time, side="right", out_dtype="int32"
            )
        finally:
            rf.search_sorted = orig
        return packed.unpack(out).copy_transpose([batch_dim_, q_time]).raw_tensor, max(widest)

    small = torch.tensor([[0, 1, 1, 2, 3], [0, 2, 2, 0, 0]], dtype=torch.int32)
    found, widest = _search(small, torch.tensor([[1, 2, 0], [2, 0, 0]], dtype=torch.int32))
    numpy.testing.assert_array_equal(found[0, :3].numpy(), [3, 4, 1])
    numpy.testing.assert_array_equal(found[1, :2].numpy(), [3, 1])
    assert widest < 2**31, f"the encoding reserves more per sequence than its numbers need: {widest}"

    # the numbers may use the whole int32 range, negative ones included, and still not collide across sequences
    wide = torch.tensor([[-(2**31), -1, 0, 1, 2**31 - 1], [-(2**31), 0, 2**31 - 1, 0, 0]], dtype=torch.int32)
    found, _ = _search(wide, torch.tensor([[-1, 0, 2**31 - 1], [0, 2**31 - 1, 0]], dtype=torch.int32))
    numpy.testing.assert_array_equal(found[0, :3].numpy(), [2, 3, 5])
    numpy.testing.assert_array_equal(found[1, :2].numpy(), [2, 3])


def test_dot_attention_over_own_group_stays_packed():
    """
    a query which attends only the keys of its own group, e.g. a label over the encoder frames of its chunk.
    With max_group_size every query reads its own run of keys, which needs no lattice over (queries, keys),
    so packed keys are never unpacked, and the result is packed like the queries
    """
    from test_rf_attention import _grouped_attention_inputs

    rf.select_backend_torch()
    query, keys, values, query_group, key_group, dims = _grouped_attention_inputs()
    batch_dim, q_time, kv_time, heads, feat, v_feat = dims
    opts = dict(key_dim=feat, axis=kv_time, query_group=query_group, key_group=key_group, max_group_size=3)
    keys.raw_tensor.requires_grad_(True)
    weight = torch.randn(2, 4, 2, 6, generator=torch.Generator().manual_seed(6))
    valid = (torch.arange(4)[None, :] < q_time.dyn_size_ext.raw_tensor[:, None])[:, :, None, None]
    order = [batch_dim, q_time, heads, v_feat]

    ref = rf.dot_attention(query, keys, values, **opts)
    (ref_grad,) = torch.autograd.grad((ref.copy_transpose(order).raw_tensor * weight * valid).sum(), keys.raw_tensor)
    for gap in (0, 2):
        for q in (query, packed.pack(query, gap=gap)):
            packed._warned_fallback_ops.clear()
            out = rf.dot_attention(q, packed.pack(keys, gap=gap), packed.pack(values, gap=gap), **opts)
            assert not packed._warned_fallback_ops, (gap, packed._warned_fallback_ops)
            assert packed.is_packed(out) and out.raw_tensor.orig_dims == (batch_dim, q_time), out
            _assert_equal_non_padded(out, ref, batch_dim, q_time)
            out_raw = packed.unpack(out).copy_transpose(order).raw_tensor
            (grad,) = torch.autograd.grad((out_raw * weight * valid).sum(), keys.raw_tensor)
            numpy.testing.assert_allclose(grad.numpy(), ref_grad.numpy(), rtol=1e-5, atol=1e-6)

    # the groups themselves can be packed, of the queries (e.g. computed from packed labels), of the keys, or both
    key_group_batch = rf.expand_dim(key_group, dim=batch_dim)
    for gap in (0, 2):
        for q_group in (query_group, packed.pack(query_group, gap=gap)):
            for k_group in (key_group, key_group_batch, packed.pack(key_group_batch, gap=gap)):
                packed._warned_fallback_ops.clear()
                out = rf.dot_attention(
                    packed.pack(query, gap=gap),
                    packed.pack(keys, gap=gap),
                    packed.pack(values, gap=gap),
                    **{**opts, "query_group": q_group, "key_group": k_group},
                )
                assert not packed._warned_fallback_ops, (gap, q_group, k_group, packed._warned_fallback_ops)
                assert packed.is_packed(out), (gap, q_group, k_group)
                _assert_equal_non_padded(out, ref, batch_dim, q_time)

    # the captured regime: bound-sized keys, every shape comes from a capacity or a bound
    q_time.capacity, kv_time.capacity = 4, 7
    with rf.set_static_traceable_ctx():
        bound = dict(total_bound=16)
        out = rf.dot_attention(query, packed.pack(keys, **bound), packed.pack(values, **bound), **opts)
    assert packed.is_packed(out) and out.raw_tensor.packed_dim.dimension is not None, out.raw_tensor
    _assert_equal_non_padded(out, ref, batch_dim, q_time)


def test_dot_attention_group_ranges_stay_packed():
    """
    "less_equal", and "equal" without a group size, give every query one range of keys (the key groups are sorted),
    which the packed backend hands to the Triton kernel of key_range_att_triton on cuda,
    so packed keys are never unpacked, packed or plain queries and groups alike
    """
    if not torch.cuda.is_available():
        raise unittest.SkipTest("needs CUDA")
    from test_rf_attention import _grouped_attention_inputs

    rf.select_backend_torch()
    query, keys, values, query_group, key_group, dims = _grouped_attention_inputs("cuda")
    batch_dim, q_time, kv_time, heads, feat, v_feat = dims
    keys.raw_tensor.requires_grad_(True)
    weight = torch.randn(2, 4, 2, 6, generator=torch.Generator().manual_seed(6)).cuda()
    valid = (torch.arange(4)[None, :] < q_time.dyn_size_ext.raw_tensor[:, None])[:, :, None, None].cuda()
    order = [batch_dim, q_time, heads, v_feat]
    for mode in ("equal", "less_equal"):
        opts = dict(key_dim=feat, axis=kv_time, key_group=key_group, group_mode=mode)
        ref = rf.dot_attention(query, keys, values, query_group=query_group, **opts)
        ref_raw = ref.copy_transpose(order).raw_tensor
        (ref_grad,) = torch.autograd.grad((ref_raw * weight * valid).sum(), keys.raw_tensor)
        for gap in (0, 2):
            for q, q_group in ((query, query_group), (packed.pack(query, gap=gap), packed.pack(query_group, gap=gap))):
                packed._warned_fallback_ops.clear()
                packed.attention_path_counts.clear()
                out = rf.dot_attention(
                    q, packed.pack(keys, gap=gap), packed.pack(values, gap=gap), query_group=q_group, **opts
                )
                where = (mode, gap, packed.is_packed(q))
                assert not packed._warned_fallback_ops, (where, packed._warned_fallback_ops)
                assert packed.attention_path_counts == {"key_range_triton": 1}, (where, packed.attention_path_counts)
                assert packed.is_packed(out) and out.raw_tensor.orig_dims == (batch_dim, q_time), (where, out)
                _assert_equal_non_padded(out, ref, batch_dim, q_time)
                out_raw = packed.unpack(out).copy_transpose(order).raw_tensor
                (grad,) = torch.autograd.grad((out_raw * weight * valid).sum(), keys.raw_tensor)
                numpy.testing.assert_allclose(grad.cpu().numpy(), ref_grad.cpu().numpy(), rtol=1e-5, atol=1e-6)


def test_dot_attention_group_ranges_without_the_kernel():
    """
    where the kernel does not run (cpu), group ranges over packed operands take the attention fallback,
    once allowed, with the result of plain tensors
    """
    from test_rf_attention import _grouped_attention_inputs

    rf.select_backend_torch()
    query, keys, values, query_group, key_group, dims = _grouped_attention_inputs()
    batch_dim, q_time, kv_time, heads, feat, v_feat = dims
    packed.set_allowed_fallbacks(["scaled_dot_product_attention"])
    try:
        for mode in ("equal", "less_equal"):
            opts = dict(key_dim=feat, axis=kv_time, key_group=key_group, group_mode=mode)
            ref = rf.dot_attention(query, keys, values, query_group=query_group, **opts)
            q, k, v, q_group = (packed.pack(x) for x in (query, keys, values, query_group))
            out = rf.dot_attention(q, k, v, query_group=q_group, **opts)
            _assert_equal_non_padded(out, ref, batch_dim, q_time)
    finally:
        packed.set_allowed_fallbacks(None)


def test_dot_attention_over_own_group_with_device_lens():
    """
    the regime of a captured train step: static buffers, the lengths live on the device,
    and one graph over forward and backward has to serve every batch, an empty sequence included.
    Packed keys, the queries once plain (a padded decoder stream) and once packed.
    With a group size every query reads its own run of keys, without one (or with "less_equal")
    every query gets a range of keys, which only the cuda kernel serves packed.
    Without cuda the traced step runs per batch instead of being replayed.
    """
    rf.select_backend_torch()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    n_seqs, q_cap, kv_cap, n_heads, n_feat, n_v_feat, group_size = 3, 5, 7, 2, 4, 3, 3
    q_bound, kv_bound = 17, 23
    batch_dim = Dim(n_seqs, name="batch")
    heads, feat, v_feat = Dim(n_heads, name="heads"), Dim(n_feat, name="feat"), Dim(n_v_feat, name="v_feat")
    q_lens_buf, kv_lens_buf = (torch.zeros(n_seqs, dtype=torch.int32, device=dev) for _ in range(2))
    q_time, kv_time = (
        Dim(Tensor(name, dims=[batch_dim], dtype="int32", raw_tensor=buf), name=name, capacity=cap)
        for name, buf, cap in (("q_time", q_lens_buf, q_cap), ("kv_time", kv_lens_buf, kv_cap))
    )
    q_packed_dim, kv_packed_dim = Dim(q_bound, name="packed_q"), Dim(kv_bound, name="packed_kv")

    # the static buffers the graph reads, every batch is copied into them
    q_pad_buf = torch.zeros(n_seqs, q_cap, n_heads, n_feat, device=dev, requires_grad=True)
    q_buf = torch.zeros(q_bound, n_heads, n_feat, device=dev, requires_grad=True)
    k_buf = torch.zeros(kv_bound, n_heads, n_feat, device=dev, requires_grad=True)
    v_buf = torch.zeros(kv_bound, n_heads, n_v_feat, device=dev, requires_grad=True)
    group_buf = torch.zeros(n_seqs, q_cap, dtype=torch.int32, device=dev)
    group_flat_buf = torch.zeros(q_bound, dtype=torch.int32, device=dev)
    gen = torch.Generator().manual_seed(8)
    weight = torch.randn(n_heads, n_v_feat, generator=gen).to(dev)
    leaves = (q_pad_buf, q_buf, k_buf, v_buf)

    def _import(name, raw, packed_dim, spatial_dim, dims, dtype="float32"):
        flat = Tensor(name, dims=[packed_dim] + dims, dtype=dtype, raw_tensor=raw)
        return packed.pack_import(flat, batch_dim=batch_dim, spatial_dim=spatial_dim, packed_dim=packed_dim)

    def _total(out: Tensor) -> torch.Tensor:
        """a readout which needs no layout: the rows outside the sequences hold copies and must not count"""
        rows = out.raw_tensor.inner.copy_transpose([out.raw_tensor.packed_dim, heads, v_feat]).raw_tensor
        n_rows = q_lens_buf.sum()
        in_seq = torch.arange(rows.shape[0], device=dev) < n_rows
        return (rows * weight * in_seq[:, None, None]).sum()

    def _step(mode, max_group_size):
        # as the engine before every step, see returnn.torch.util.graph_capture
        for dim, lens_buf in ((q_time, q_lens_buf), (kv_time, kv_lens_buf)):
            dim.reset_eager()
            dim.dyn_size_ext.raw_tensor = lens_buf
        keys = _import("k", k_buf, kv_packed_dim, kv_time, [heads, feat])
        values = _import("v", v_buf, kv_packed_dim, kv_time, [heads, v_feat])
        q_plain = Tensor("q", dims=[batch_dim, q_time, heads, feat], dtype="float32", raw_tensor=q_pad_buf)
        query_group = Tensor("q_group", dims=[batch_dim, q_time], dtype="int32", raw_tensor=group_buf)
        # packed queries come with packed groups, as when both derive from packed labels
        q_packed = _import("q", q_buf, q_packed_dim, q_time, [heads, feat])
        query_group_packed = _import("q_group", group_flat_buf, q_packed_dim, q_time, [], dtype="int32")
        totals = []
        with rf.set_static_traceable_ctx():
            key_group = rf.range_over_dim(kv_time, device=dev) // group_size
            for query, group in ((q_plain, query_group), (q_packed, query_group_packed)):
                out = rf.dot_attention(
                    query,
                    keys,
                    values,
                    key_dim=feat,
                    axis=kv_time,
                    query_group=group,
                    key_group=key_group,
                    group_mode=mode,
                    max_group_size=max_group_size,
                )
                assert packed.is_packed(out) and out.raw_tensor.packed_dim.dimension is not None, out.raw_tensor
                totals.append(_total(out))
        (totals[0] + 2.0 * totals[1]).backward()
        return totals

    def _load(q_lens, kv_lens, seed):
        """:return: the padded data of this batch, after writing it densely packed into the static buffers"""
        g = torch.Generator().manual_seed(seed)
        q_pad = torch.randn(n_seqs, q_cap, n_heads, n_feat, generator=g)
        k_pad = torch.randn(n_seqs, kv_cap, n_heads, n_feat, generator=g)
        v_pad = torch.randn(n_seqs, kv_cap, n_heads, n_v_feat, generator=g)
        groups = torch.zeros(n_seqs, q_cap, dtype=torch.int32)
        for b, (n_q, n_kv) in enumerate(zip(q_lens, kv_lens)):
            if n_q:
                groups[b, :n_q] = torch.randint(0, -(-n_kv // group_size), (n_q,), generator=g, dtype=torch.int32)
        with torch.no_grad():
            for buf in (q_buf, k_buf, v_buf, group_flat_buf):
                buf.zero_()
            q_pad_buf.copy_(q_pad)
            group_buf.copy_(groups)
            group_flat_buf[: sum(q_lens)] = torch.cat([groups[b, :n] for b, n in enumerate(q_lens)]).to(dev)
            q_buf[: sum(q_lens)] = torch.cat([q_pad[b, :n] for b, n in enumerate(q_lens)]).to(dev)
            k_buf[: sum(kv_lens)] = torch.cat([k_pad[b, :n] for b, n in enumerate(kv_lens)]).to(dev)
            v_buf[: sum(kv_lens)] = torch.cat([v_pad[b, :n] for b, n in enumerate(kv_lens)]).to(dev)
            q_lens_buf.copy_(torch.tensor(q_lens, dtype=torch.int32))
            kv_lens_buf.copy_(torch.tensor(kv_lens, dtype=torch.int32))
        return q_pad, k_pad, v_pad, groups

    def _reference(q_pad, k_pad, v_pad, groups, q_lens, kv_lens, mode):
        """the same attention through masked energies, on plain padded tensors"""

        def _time(name, lens):
            lens = Tensor(name, dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor(lens, dtype=torch.int32))
            return Dim(lens, name=name)

        q_t, kv_t = _time("q_ref", q_lens), _time("kv_ref", kv_lens)
        n_q, n_kv = max(max(q_lens), 1), max(max(kv_lens), 1)
        raws = [x.clone().requires_grad_(True) for x in (q_pad[:, :n_q], k_pad[:, :n_kv], v_pad[:, :n_kv])]
        q, k, v = (
            Tensor(name, dims=dims, dtype="float32", raw_tensor=raw)
            for name, dims, raw in zip(
                "qkv",
                ([batch_dim, q_t, heads, feat], [batch_dim, kv_t, heads, feat], [batch_dim, kv_t, heads, v_feat]),
                raws,
            )
        )
        query_group = Tensor("q_group", dims=[batch_dim, q_t], dtype="int32", raw_tensor=groups[:, :n_q].clone())
        key_group = rf.range_over_dim(kv_t) // group_size
        out = rf.dot_attention(
            q, k, v, key_dim=feat, axis=kv_t, query_group=query_group, key_group=key_group, group_mode=mode
        )
        out_raw = out.copy_transpose([batch_dim, q_t, heads, v_feat]).raw_tensor
        valid = (torch.arange(n_q)[None, :] < torch.tensor(q_lens)[:, None])[:, :, None, None]
        total = torch.where(valid, out_raw * weight.cpu(), torch.zeros(())).sum()
        q_grad, k_grad, v_grad = torch.autograd.grad(total, raws)

        def _rows(grad, lens):
            return torch.cat([grad[b, :n] for b, n in enumerate(lens)])

        return total.detach(), q_grad * valid, _rows(q_grad, q_lens), _rows(k_grad, kv_lens), _rows(v_grad, kv_lens)

    # an empty last sequence is what the rows behind the content of a bound-sized buffer get mapped to
    batches = [
        ((5, 2, 4), (7, 3, 5), 1),
        ((1, 5, 5), (2, 7, 6), 2),
        ((3, 0, 2), (4, 0, 1), 3),
        ((3, 2, 0), (4, 1, 0), 4),
        ((5, 5, 5), (7, 7, 7), 5),
    ]
    settings = [("equal", group_size)] + ([("equal", None), ("less_equal", None)] if dev == "cuda" else [])
    for mode, max_group_size in settings:
        _load(*batches[0])
        if dev == "cuda":
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                _step(mode, max_group_size)
            torch.cuda.current_stream().wait_stream(side)
            for leaf in leaves:
                leaf.grad = None
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                totals_static = _step(mode, max_group_size)

        for q_lens, kv_lens, seed in batches:
            q_pad, k_pad, v_pad, groups = _load(q_lens, kv_lens, seed)
            if dev == "cuda":
                graph.replay()
                torch.cuda.synchronize()
                totals = totals_static
            else:
                for leaf in leaves:
                    leaf.grad = None
                totals = _step(mode, max_group_size)
            ref_total, ref_q_pad, ref_q, ref_k, ref_v = _reference(q_pad, k_pad, v_pad, groups, q_lens, kv_lens, mode)
            where = f"{mode} {max_group_size} lens {q_lens} {kv_lens}"
            for total in totals:
                numpy.testing.assert_allclose(total.detach().cpu(), ref_total, rtol=1e-5, err_msg=where)
            n_q, n_kv = sum(q_lens), sum(kv_lens)
            width = ref_q_pad.shape[1]
            q_pad_grad = q_pad_buf.grad[:, :width].cpu()
            numpy.testing.assert_allclose(q_pad_grad, ref_q_pad, rtol=1e-5, atol=1e-6, err_msg=where)
            numpy.testing.assert_allclose(q_buf.grad[:n_q].cpu(), 2.0 * ref_q, rtol=1e-5, atol=1e-6, err_msg=where)
            numpy.testing.assert_allclose(k_buf.grad[:n_kv].cpu(), 3.0 * ref_k, rtol=1e-5, atol=1e-6, err_msg=where)
            numpy.testing.assert_allclose(v_buf.grad[:n_kv].cpu(), 3.0 * ref_v, rtol=1e-5, atol=1e-6, err_msg=where)
            for leaf in leaves:
                assert torch.isfinite(leaf.grad).all(), where


def test_masked_select_static_buffer_follows_a_declared_capacity():
    """
    under static tracing a selection along the packed dim gets a static buffer.
    The content of the source bounds it, and so does a capacity declared on the result dim:
    it promises how much one sequence can select (the padded buffer relies on the same promise),
    e.g. the few labels among many frames
    """
    rf.select_backend_torch()
    batch_dim = Dim(2, name="batch")
    x, time_dim = _seqs("x", batch_dim, [5, 3], [[1.0, 2.0, 3.0, 4.0, 5.0], [6.0, 7.0, 8.0]])
    keep, _ = _seqs("keep", batch_dim, [5, 3], [[1, 0, 0, 1, 0], [0, 1, 0]])
    keep, _ = rf.replace_dim(keep, in_dim=keep.dims[1], out_dim=time_dim)
    time_dim.capacity = 5
    # without a capacity of its own the result takes the one of the source dim
    for capacity, rows in ((None, 2 * 5), (2, 2 * 2)):
        for mask in (keep > 0, packed.pack(keep > 0, total_bound=12)):
            out_dim = Dim(None, name="selected", capacity=capacity)
            with rf.set_static_traceable_ctx():
                out, _ = rf.masked_select(packed.pack(x, total_bound=12), mask=mask, dims=[time_dim], out_dim=out_dim)
            assert out.raw_tensor.packed_dim.dimension == out.raw_tensor.content_bound == rows, out.raw_tensor
            got = packed.unpack(out).copy_compatible_to_dims_raw([batch_dim, out_dim])
            assert got[0, :2].tolist() == [1.0, 4.0] and got[1, :1].tolist() == [7.0], got


def test_masked_select_eager_result_dim_adds_to_a_host_dim():
    """
    outside static tracing the sizes of a dim live on the host, those of the extern data do.
    The dim of a selection from a packed tensor on the GPU has to follow,
    else adding it to the dim it was selected from mixes devices
    (the stream of an interleaved step is such a sum, the frames plus the targets selected from them)
    """
    if not torch.cuda.is_available():
        raise unittest.SkipTest("needs CUDA")
    rf.select_backend_torch()
    batch_dim = Dim(2, name="batch")
    x, time_dim = _seqs("x", batch_dim, [5, 3], [[1.0, 2.0, 3.0, 4.0, 5.0], [6.0, 7.0, 8.0]])
    keep, _ = _seqs("keep", batch_dim, [5, 3], [[1, 0, 0, 1, 0], [0, 1, 0]])
    keep, _ = rf.replace_dim(keep, in_dim=keep.dims[1], out_dim=time_dim)
    x, keep = rf.copy_to_device(x, "cuda"), rf.copy_to_device(keep, "cuda")
    for mask in (keep > 0, packed.pack(keep > 0)):
        out, out_dim = rf.masked_select(packed.pack(x), mask=mask, dims=[time_dim])
        stream_dim = time_dim + out_dim
        assert stream_dim.dyn_size_ext.raw_tensor.tolist() == [5 + 2, 3 + 1], stream_dim.dyn_size_ext.raw_tensor
        got = packed.unpack(out).copy_compatible_to_dims_raw([batch_dim, out_dim])
        assert got[0, :2].tolist() == [1.0, 4.0] and got[1, :1].tolist() == [7.0], got


def test_scatter_relayout_static_buffer_holds_every_result():
    """
    under static tracing the result buffer has to hold any result the capacities allow:
    the lengths of the result are independent of those of the source, so the size of the source bounds nothing
    """
    rf.select_backend_torch()
    batch_dim = Dim(2, name="batch")
    x, time_dim = _seqs("x", batch_dim, [1, 1], [[10.0], [20.0]])
    out_dim = Dim(
        Tensor("out_lens", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor([6, 6], dtype=torch.int32)),
        name="out",
    )
    idx = Tensor("idx", dims=[batch_dim, time_dim], dtype="int32", sparse_dim=out_dim)
    idx.raw_tensor = torch.tensor([[5], [5]], dtype=torch.int32)
    time_dim.capacity, out_dim.capacity = 4, 6
    with rf.set_static_traceable_ctx():
        out = rf.scatter(packed.pack(x, total_bound=2), indices=idx, indices_dim=time_dim, out_dim=out_dim)
    assert out.raw_tensor.packed_dim.dimension >= 12, out.raw_tensor
    got = packed.unpack(out).copy_compatible_to_dims_raw([batch_dim, out_dim])
    assert got.tolist() == [[0, 0, 0, 0, 0, 10.0], [0, 0, 0, 0, 0, 20.0]], got

    # a result dim which is a sum containing the source dim is bounded by the source content plus the rest
    rest_dim = Dim(
        Tensor("rest_lens", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor([2, 1], dtype=torch.int32)),
        name="rest",
        capacity=3,
    )
    with rf.set_static_traceable_ctx():
        out = rf.scatter(
            packed.pack(x, total_bound=5),
            indices=rf.zeros_like(idx),
            indices_dim=time_dim,
            out_dim=time_dim + rest_dim,
        )
    assert out.raw_tensor.packed_dim.dimension == 5 + 2 * 3, out.raw_tensor


def test_scatter_into_a_sum_dim_bounds_both_parts_alike():
    """
    Two sources written into one stream (the frames and the labels of an interleaved step) have to land in
    the same layout, so that the parts can be added row by row.
    Every part of the result dim is bounded by the tighter of what a packing over it holds and what its
    capacity allows, which is the same number whichever source the scatter starts from.
    """
    rf.select_backend_torch()
    batch_dim = Dim(2, name="batch")

    def _wide(name, lens, capacity, rows, dtype="float32", sparse_dim=None):
        """a [batch, time] tensor as wide as the capacity, which static tracing demands"""
        dim = Dim(
            Tensor(f"{name}_lens", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor(lens, dtype=torch.int32)),
            name=f"{name}_time",
            capacity=capacity,
        )
        x = Tensor(name, dims=[batch_dim, dim], dtype=dtype, sparse_dim=sparse_dim)
        pad = torch.int32 if dtype == "int32" else torch.float32
        x.raw_tensor = torch.tensor([row + [0] * (capacity - len(row)) for row in rows]).to(pad)
        return x, dim

    a, a_dim = _wide("a", [2, 1], 5, [[1.0, 2.0], [3.0]])
    b, b_dim = _wide("b", [1, 1], 3, [[7.0], [8.0]])
    out_dim = a_dim + b_dim
    idx_a, _ = _wide("idx_a", [2, 1], 5, [[0, 1], [0]], dtype="int32", sparse_dim=out_dim)
    idx_a, _ = rf.replace_dim(idx_a, in_dim=idx_a.dims[1], out_dim=a_dim)
    idx_b, _ = _wide("idx_b", [1, 1], 3, [[2], [1]], dtype="int32", sparse_dim=out_dim)
    idx_b, _ = rf.replace_dim(idx_b, in_dim=idx_b.dims[1], out_dim=b_dim)
    with rf.set_static_traceable_ctx():
        # the content bound of a is loose (20 rows for at most 2 * 5), the one of b is tight
        a_packed, b_packed = packed.pack(a, total_bound=20), packed.pack(b, total_bound=4)
        part_a = rf.scatter(a_packed, indices=idx_a, indices_dim=a_dim, out_dim=out_dim)
        part_b = rf.scatter(b_packed, indices=idx_b, indices_dim=b_dim, out_dim=out_dim)
        both = part_a + part_b
    rows = 2 * 5 + 4  # a by its capacity, b by its content
    for name, part in (("a", part_a), ("b", part_b), ("sum", both)):
        assert part.raw_tensor.packed_dim.dimension == rows, (name, part.raw_tensor)
    raw_a, raw_b = packed._raw(part_a), packed._raw(part_b)
    assert (raw_a.orig_dims, raw_a.gap, raw_a.align) == (raw_b.orig_dims, raw_b.gap, raw_b.align), (raw_a, raw_b)
    assert raw_a.layout_lens is raw_b.layout_lens, (raw_a, raw_b)
    got = packed.unpack(both).copy_compatible_to_dims_raw([batch_dim, out_dim])
    assert got[:, :3].tolist() == [[1.0, 2.0, 7.0], [3.0, 8.0, 0.0]], got


def test_gather_relayout_static_buffer_takes_the_proven_bound_of_the_result_dim():
    """
    under static tracing a gather along the packed dim into another time dim gets a static buffer.
    Where a packing over the result dim already proves a bound on its total, that bound sizes it.
    The capacity ratio of the two dims only holds where the result lengths follow the source lengths
    (strides, windows), not e.g. for text codes read at the encoder frames, which are a few more per sequence:
    short sequences then need more rows than the ratio allows
    """
    rf.select_backend_torch()
    batch_dim = Dim(2, name="batch")

    def _wide(name, lens, capacity, rows, dtype="float32"):
        """a [batch, time] tensor as wide as the capacity, which static tracing demands"""
        dim = Dim(
            Tensor(f"{name}_lens", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor(lens, dtype=torch.int32)),
            name=f"{name}_time",
            capacity=capacity,
        )
        x = Tensor(name, dims=[batch_dim, dim], dtype=dtype)
        pad = torch.int32 if dtype == "int32" else torch.float32
        x.raw_tensor = torch.tensor([row + [0] * (capacity - len(row)) for row in rows]).to(pad)
        return x, dim

    codes, text_dim = _wide("codes", [1, 1], 5, [[7.0], [9.0]])
    frames, enc_dim = _wide("frames", [5, 4], 9, [[0.0] * 5, [0.0] * 4])
    with rf.set_static_traceable_ctx():
        frames_packed = packed.pack(frames, total_bound=11)
        idx = rf.range_over_dim(enc_dim)
        out = rf.gather(packed.pack(codes, total_bound=2), indices=idx, axis=text_dim, clip_to_valid=True)
        both = out + frames_packed
    # the ratio gives 2 * 9 / 5 plus a row per sequence = 6 rows, the frames need 5 + 4
    assert out.raw_tensor.packed_dim.dimension >= 5 + 4, out.raw_tensor
    got = packed.unpack(both).copy_compatible_to_dims_raw([batch_dim, enc_dim])
    assert got[0, :5].tolist() == [7.0] * 5 and got[1, :4].tolist() == [9.0] * 4, got


def test_scatter_relayout_only_valid_frames_write_into_their_own_sequence():
    rf.select_backend_torch()
    batch_dim = Dim(2, name="batch")

    # a position beyond the result length of its own sequence is padding, it must not reach the next sequence
    x, time_dim = _seqs("x", batch_dim, [2, 2], [[10.0, 30.0], [20.0, 40.0]])
    out_dim = Dim(
        Tensor("out_lens", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor([1, 2], dtype=torch.int32)),
        name="out",
    )
    idx, _ = _seqs("idx", batch_dim, [2, 2], [[0, 1], [0, 1]])
    idx, _ = rf.replace_dim(idx, in_dim=idx.dims[1], out_dim=time_dim)
    out = rf.scatter(packed.pack(x), indices=idx, indices_dim=time_dim, out_dim=out_dim)
    got = packed.unpack(out).copy_compatible_to_dims_raw([batch_dim, out_dim])
    assert got[0, :1].tolist() == [10.0] and got[1].tolist() == [20.0, 40.0], got

    # gap frames write nothing, so an explicit fill value survives at the untouched positions
    out_dim = Dim(
        Tensor("out_lens", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor([3, 3], dtype=torch.int32)),
        name="out",
    )
    for mode in ("sum", "max", "min"):
        ref = rf.scatter(x, indices=idx, indices_dim=time_dim, out_dim=out_dim, mode=mode, fill_value=7, use_mask=False)
        for indices in (idx, packed.pack(idx, gap=2)):
            out = rf.scatter(
                packed.pack(x, gap=2),
                indices=indices,
                indices_dim=time_dim,
                out_dim=out_dim,
                mode=mode,
                fill_value=7,
                use_mask=False,
            )
            got = packed.unpack(out).copy_compatible_to_dims_raw([batch_dim, out_dim])
            assert got.tolist() == ref.raw_tensor.tolist() == [[10.0, 30.0, 7.0], [20.0, 40.0, 7.0]], (mode, got)

    # an empty result, while the source still has gap or reserved rows which would write
    _, empty_time = _seqs("empty", batch_dim, [0, 0], [[], []])
    empty = Tensor("empty", dims=[batch_dim, empty_time], dtype="float32", raw_tensor=torch.zeros(2, 0))
    no_idx = Tensor("idx", dims=[batch_dim, empty_time], dtype="int32", raw_tensor=torch.zeros(2, 0, dtype=torch.int32))
    out_dim = Dim(
        Tensor("out_lens", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor([0, 0], dtype=torch.int32)),
        name="out",
    )
    for layout in (dict(gap=2), dict(total_bound=4)):
        for indices in (no_idx, packed.pack(no_idx, **layout)):
            out = rf.scatter(
                packed.pack(empty, **layout), indices=indices, indices_dim=empty_time, out_dim=out_dim, use_mask=False
            )
            assert packed.is_packed(out) and out.raw_tensor.inner.raw_tensor.shape[0] == 0, (layout, out.raw_tensor)

    # a plain empty source which follows packed indices is still what the result depends on
    empty.raw_tensor.requires_grad_(True)
    out = rf.scatter(
        empty, indices=packed.pack(no_idx, total_bound=4), indices_dim=empty_time, out_dim=out_dim, use_mask=False
    )
    (grad,) = torch.autograd.grad(out.raw_tensor.inner.raw_tensor.sum(), empty.raw_tensor)
    assert grad.shape == (2, 0), grad


def test_scatter_modes_which_the_frontend_composes_from_several_scatters():
    """
    mean, logsumexp, logmeanexp and the correction for an explicit fill value are compositions:
    they count the writes per position by scattering plain ones, which has to follow packed indices,
    and they ask where a maximum is -inf, which is elementwise
    """
    rf.select_backend_torch()
    batch_dim = Dim(2, name="batch")
    x, time_dim = _seqs("x", batch_dim, [3, 2], [[1.0, 2.0, 4.0], [8.0, 16.0]])
    idx, _ = _seqs("idx", batch_dim, [3, 2], [[0, 0, 2], [1, 1]])
    idx, _ = rf.replace_dim(idx, in_dim=idx.dims[1], out_dim=time_dim)
    out_dim = Dim(
        Tensor("out_lens", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor([3, 2], dtype=torch.int32)),
        name="out",
    )
    for kwargs in (
        dict(mode="mean"),
        dict(mode="logsumexp"),
        dict(mode="logmeanexp"),
        dict(mode="max", fill_value=7, use_mask=True),
        dict(mode="sum", fill_value=7, use_mask=True),
    ):
        ref = rf.scatter(x, indices=idx, indices_dim=time_dim, out_dim=out_dim, **kwargs)
        for indices in (idx, packed.pack(idx)):
            packed._warned_fallback_ops.clear()
            out = rf.scatter(packed.pack(x), indices=indices, indices_dim=time_dim, out_dim=out_dim, **kwargs)
            assert packed.is_packed(out) and not packed._warned_fallback_ops, (kwargs, packed._warned_fallback_ops)
            _assert_equal_non_padded(out, ref, batch_dim, out_dim)


def test_scatter_and_top_k_mask_fill_like_packed_indices():
    """the ones / trues which follow packed indices are filled directly in their packed storage"""
    # noinspection PyProtectedMember
    from torch.utils._python_dispatch import TorchDispatchMode

    class _FullShapes(TorchDispatchMode):
        """records the shapes of the filled tensors"""

        def __init__(self):
            super().__init__()
            self.shapes = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func.overloadpacket is torch.ops.aten.full:
                self.shapes.append(tuple(args[0]))
            return func(*args, **(kwargs or {}))

    rf.select_backend_torch()
    batch_dim = Dim(2, name="batch")
    x, time_dim = _seqs("x", batch_dim, [3, 2], [[1.0, 2.0, 4.0], [8.0, 16.0]])
    idx, _ = _seqs("idx", batch_dim, [3, 2], [[0, 0, 2], [1, 1]])
    idx, _ = rf.replace_dim(idx, in_dim=idx.dims[1], out_dim=time_dim)
    out_dim = Dim(
        Tensor("out_lens", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor([3, 2], dtype=torch.int32)),
        name="out",
    )
    padded = (2, 3)
    idx_p = packed.pack(idx)
    for name, create, create_ref in [
        (
            "scatter_count",
            lambda: rf.scatter_count(indices=idx_p, indices_dim=time_dim, out_dim=out_dim),
            lambda: rf.scatter_count(indices=idx, indices_dim=time_dim, out_dim=out_dim),
        ),
        (
            "scatter_fill_value",
            lambda: rf.scatter(
                packed.pack(x), indices=idx_p, indices_dim=time_dim, out_dim=out_dim, mode="sum", fill_value=7
            ),
            lambda: rf.scatter(x, indices=idx, indices_dim=time_dim, out_dim=out_dim, mode="sum", fill_value=7),
        ),
    ]:
        with _FullShapes() as full_shapes:
            out = create()
        assert padded not in full_shapes.shapes and (5,) in full_shapes.shapes, (name, full_shapes.shapes)
        _assert_equal_non_padded(out, create_ref(), batch_dim, out_dim)

    values, batch_dim, time_dim, vocab_dim = _make_input(batch_size=2, seq_lens=(4, 1), feat=5)
    values_p = packed.pack(values)
    with _FullShapes() as full_shapes:
        mask = rf.top_k_mask(values_p, axis=vocab_dim, k=2)
    assert packed.is_packed(mask) and (2, 4, 2) not in full_shapes.shapes, full_shapes.shapes
    _assert_equal_non_padded(
        rf.cast(mask, "float32"), rf.cast(rf.top_k_mask(values, axis=vocab_dim, k=2), "float32"), batch_dim, time_dim
    )


def test_scatter_relayout_rows_which_write_nothing_get_a_zero_gradient():
    """
    whatever a row outside the sequences holds must not come back through the discarded row:
    the backward of a max or min divides by the number of sources equal to the result, and nan equals nothing
    """
    rf.select_backend_torch()
    batch_dim = Dim(2, name="batch")
    idx, time_dim = _seqs("idx", batch_dim, [1, 1], [[0], [1]])
    out_dim = Dim(
        Tensor("out_lens", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor([2, 2], dtype=torch.int32)),
        name="out",
    )
    packed_dim = Dim(4, name="packed")
    buf = torch.tensor([1.0, 2.0, float("nan"), float("nan")], requires_grad=True)
    x = packed.pack_import(
        Tensor("x", dims=[packed_dim], dtype="float32", raw_tensor=buf),
        batch_dim=batch_dim,
        spatial_dim=time_dim,
        packed_dim=packed_dim,
    )
    for mode in ("sum", "max", "min"):
        for use_mask in (False, True):
            out = rf.scatter(x, indices=idx, indices_dim=time_dim, out_dim=out_dim, mode=mode, use_mask=use_mask)
            got = packed.unpack(out).copy_compatible_to_dims_raw([batch_dim, out_dim])
            assert (got[0, 0], got[1, 1]) == (1.0, 2.0), (mode, use_mask, got)
            (grad,) = torch.autograd.grad(got[0, 0] + got[1, 1], buf)
            assert grad.tolist() == [1.0, 1.0, 0.0, 0.0], (mode, use_mask, grad)


def test_gather_into_the_indices_packing_under_cuda_graph_capture():
    """
    one captured graph, forward and backward, has to serve every batch:
    the layout of both packings is recomputed from the device lens inside the graph,
    so a replay over other lengths reads the right rows (and columns, for a source carrying the frame dim)
    """
    if not torch.cuda.is_available():
        raise unittest.SkipTest("cuda only: real graph capture")
    rf.select_backend_torch()
    dev = "cuda"
    n_seqs, label_cap, frame_cap, feat, label_bound, frame_bound = 3, 4, 6, 2, 14, 20
    batch_dim = Dim(n_seqs, name="batch")
    label_lens, frame_lens = (
        Tensor(name, dims=[batch_dim], dtype="int32", raw_tensor=torch.zeros(n_seqs, dtype=torch.int32, device=dev))
        for name in ("label_lens", "frame_lens")
    )
    label_dim = Dim(label_lens, name="labels", capacity=label_cap)
    frame_dim = Dim(frame_lens, name="frames", capacity=frame_cap)
    label_packed, frame_packed = Dim(label_bound, name="packed_labels"), Dim(frame_bound, name="packed_frames")
    feat_dim = Dim(feat, name="feat")

    # the static buffers the graph reads, every batch is copied into them
    states_buf = torch.zeros(label_bound, feat, device=dev, requires_grad=True)
    lattice_buf = torch.zeros(label_bound, frame_cap, device=dev, requires_grad=True)
    idx_buf = torch.zeros(frame_bound, dtype=torch.int32, device=dev)
    valid_buf = torch.zeros(frame_bound, device=dev)

    def _import(name, raw, dims, spatial_dim, packed_dim, **kwargs):
        flat = Tensor(name, dims=dims, dtype=kwargs.pop("dtype", "float32"), raw_tensor=raw, **kwargs)
        return packed.pack_import(flat, batch_dim=batch_dim, spatial_dim=spatial_dim, packed_dim=packed_dim)

    states = _import("states", states_buf, [label_packed, feat_dim], label_dim, label_packed)
    lattice = _import("lattice", lattice_buf, [label_packed, frame_dim], label_dim, label_packed)
    idx = _import("idx", idx_buf, [frame_packed], frame_dim, frame_packed, dtype="int32", sparse_dim=label_dim)

    def _step():
        with rf.set_static_traceable_ctx():
            out = rf.gather(states, indices=idx, axis=label_dim, clip_to_valid=True)
            out_lattice = rf.gather(lattice, indices=idx, axis=label_dim, clip_to_valid=True)
        assert out.raw_tensor.packed_dim is frame_packed and out_lattice.raw_tensor.packed_dim is frame_packed
        out_raw = out.raw_tensor.inner.copy_transpose([frame_packed, feat_dim]).raw_tensor
        out_lattice_raw = out_lattice.raw_tensor.inner.raw_tensor
        ((out_raw * valid_buf[:, None]).sum() + (out_lattice_raw * valid_buf).sum()).backward()
        return out_raw, out_lattice_raw

    def _load(n_labels, n_frames, seed):
        """:return: the padded data of this batch, after writing it densely packed into the static buffers"""
        gen = torch.Generator().manual_seed(seed)
        states_pad = torch.randn(n_seqs, label_cap, feat, generator=gen)
        lattice_pad = torch.randn(n_seqs, label_cap, frame_cap, generator=gen)
        idx_pad = torch.randint(0, label_cap + 2, (n_seqs, frame_cap), generator=gen, dtype=torch.int32)
        with torch.no_grad():
            for buf in (states_buf, lattice_buf, idx_buf, valid_buf):
                buf.zero_()
            states_buf[: sum(n_labels)] = torch.cat([states_pad[b, :n] for b, n in enumerate(n_labels)]).to(dev)
            lattice_buf[: sum(n_labels)] = torch.cat([lattice_pad[b, :n] for b, n in enumerate(n_labels)]).to(dev)
            idx_buf[: sum(n_frames)] = torch.cat([idx_pad[b, :n] for b, n in enumerate(n_frames)]).to(dev)
            valid_buf[: sum(n_frames)] = 1.0
            label_lens.raw_tensor.copy_(torch.tensor(n_labels, dtype=torch.int32))
            frame_lens.raw_tensor.copy_(torch.tensor(n_frames, dtype=torch.int32))
        return states_pad, lattice_pad, idx_pad

    batches = [
        ((4, 2, 3), (6, 3, 5), 1),
        ((1, 4, 4), (2, 6, 6), 2),
        ((3, 0, 2), (4, 0, 1), 3),
        ((4, 4, 4), (6, 6, 6), 4),
    ]
    _load(*batches[0])
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        _step()
    torch.cuda.current_stream().wait_stream(side)
    states_buf.grad = lattice_buf.grad = None
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_static, out_lattice_static = _step()

    for n_labels, n_frames, seed in batches:
        states_pad, lattice_pad, idx_pad = _load(n_labels, n_frames, seed)
        graph.replay()
        torch.cuda.synchronize()
        out, out_lattice = out_static.detach().cpu(), out_lattice_static.detach().cpu()
        grad, grad_lattice = states_buf.grad.cpu(), lattice_buf.grad.cpu()
        ref_grad, ref_grad_lattice = torch.zeros_like(grad), torch.zeros_like(grad_lattice)
        frame_row = label_row = 0
        for b in range(n_seqs):
            for t in range(n_frames[b]):
                label = min(int(idx_pad[b, t]), n_labels[b] - 1)
                where = f"lens {n_labels} {n_frames} seq {b} frame {t}"
                numpy.testing.assert_allclose(out[frame_row + t], states_pad[b, label], rtol=1e-6, err_msg=where)
                numpy.testing.assert_allclose(
                    out_lattice[frame_row + t], lattice_pad[b, label, t], rtol=1e-6, err_msg=where
                )
                ref_grad[label_row + label] += 1.0
                ref_grad_lattice[label_row + label, t] += 1.0
            frame_row += n_frames[b]
            label_row += n_labels[b]
        numpy.testing.assert_allclose(grad, ref_grad, err_msg=f"lens {n_labels} {n_frames}")
        numpy.testing.assert_allclose(grad_lattice, ref_grad_lattice, err_msg=f"lens {n_labels} {n_frames}")


def test_scatter_relayout_under_cuda_graph_capture():
    """
    one captured graph, forward and backward, has to serve every batch:
    the result dim is a sum of the source dim and another one, as for a stream which other frames fill up,
    its layout is recomputed from the device lens inside the graph,
    and whatever must not be written (junk rows, positions outside the own result sequence) goes nowhere
    """
    if not torch.cuda.is_available():
        raise unittest.SkipTest("cuda only: real graph capture")
    rf.select_backend_torch()
    dev = "cuda"
    n_seqs, frame_cap, rest_cap, feat, frame_bound = 3, 4, 3, 2, 10
    batch_dim = Dim(n_seqs, name="batch")
    frame_lens_buf, rest_lens_buf = (torch.zeros(n_seqs, dtype=torch.int32, device=dev) for _ in range(2))
    frame_dim, rest_dim = (
        Dim(Tensor(name, dims=[batch_dim], dtype="int32", raw_tensor=buf), name=name, capacity=cap)
        for name, buf, cap in (("frames", frame_lens_buf, frame_cap), ("rest", rest_lens_buf, rest_cap))
    )
    frame_packed = Dim(frame_bound, name="packed_frames")
    feat_dim = Dim(feat, name="feat")

    # the static buffers the graph reads, every batch is copied into them
    x_buf = torch.zeros(frame_bound, feat, device=dev, requires_grad=True)
    idx_buf = torch.zeros(frame_bound, dtype=torch.int32, device=dev)
    idx_pad_buf = torch.zeros(n_seqs, frame_cap, dtype=torch.int32, device=dev)
    out_bound = frame_bound + n_seqs * rest_cap
    weight_buf = torch.randn(out_bound, feat, device=dev, generator=torch.Generator(dev).manual_seed(9))

    def _import(name, raw, dims, **kwargs):
        flat = Tensor(name, dims=dims, dtype=kwargs.pop("dtype", "float32"), raw_tensor=raw, **kwargs)
        return packed.pack_import(flat, batch_dim=batch_dim, spatial_dim=frame_dim, packed_dim=frame_packed)

    def _step():
        # as the engine before every step, since a dim derived from the lens memoizes its sizes when it is built
        for dim, lens_buf in ((frame_dim, frame_lens_buf), (rest_dim, rest_lens_buf)):
            dim.reset_eager()
            dim.dyn_size_ext.raw_tensor = lens_buf
        out_dim = frame_dim + rest_dim
        x = _import("x", x_buf, [frame_packed, feat_dim])
        idx_packed = _import("idx", idx_buf, [frame_packed], dtype="int32")
        idx_plain = Tensor("idx_plain", dims=[batch_dim, frame_dim], dtype="int32", raw_tensor=idx_pad_buf)
        outs = []
        with rf.set_static_traceable_ctx():
            for indices, use_mask in ((idx_packed, False), (idx_plain, True)):
                out = rf.scatter(x, indices=indices, indices_dim=frame_dim, out_dim=out_dim, use_mask=use_mask)
                assert out.raw_tensor.packed_dim.dimension == out_bound, out.raw_tensor
                outs.append(out.raw_tensor.inner.copy_transpose([out.raw_tensor.packed_dim, feat_dim]).raw_tensor)
        (outs[0] * weight_buf + 2.0 * outs[1] * weight_buf).sum().backward()
        return outs

    def _load(n_frames, n_rest, seed):
        """:return: the padded data of this batch, after writing it densely packed into the static buffers"""
        gen = torch.Generator().manual_seed(seed)
        x_pad = torch.randn(n_seqs, frame_cap, feat, generator=gen)
        # positions up to two beyond the longest possible result, so some frames must not write at all
        idx_pad = torch.randint(0, frame_cap + rest_cap + 2, (n_seqs, frame_cap), generator=gen, dtype=torch.int32)
        with torch.no_grad():
            for buf in (x_buf, idx_buf):
                buf.zero_()
            x_buf[: sum(n_frames)] = torch.cat([x_pad[b, :n] for b, n in enumerate(n_frames)]).to(dev)
            idx_buf[: sum(n_frames)] = torch.cat([idx_pad[b, :n] for b, n in enumerate(n_frames)]).to(dev)
            idx_pad_buf.copy_(idx_pad)
            frame_lens_buf.copy_(torch.tensor(n_frames, dtype=torch.int32))
            rest_lens_buf.copy_(torch.tensor(n_rest, dtype=torch.int32))
        return x_pad, idx_pad

    batches = [
        ((4, 2, 3), (2, 0, 3), 1),
        ((1, 4, 4), (3, 3, 1), 2),
        ((3, 0, 2), (1, 0, 0), 3),
        ((4, 4, 2), (3, 3, 3), 4),
    ]
    _load(*batches[0])
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        _step()
    torch.cuda.current_stream().wait_stream(side)
    x_buf.grad = None
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outs_static = _step()

    for n_frames, n_rest, seed in batches:
        x_pad, idx_pad = _load(n_frames, n_rest, seed)
        graph.replay()
        torch.cuda.synchronize()
        weight = weight_buf.cpu()
        ref = torch.zeros(out_bound, feat)
        ref_grad = torch.zeros(frame_bound, feat)
        frame_row = out_row = 0
        for b in range(n_seqs):
            out_len = n_frames[b] + n_rest[b]
            for t in range(n_frames[b]):
                pos = int(idx_pad[b, t])
                if pos < out_len:
                    ref[out_row + pos] += x_pad[b, t]
                    ref_grad[frame_row + t] = 3.0 * weight[out_row + pos]
            frame_row += n_frames[b]
            out_row += out_len
        for out_static in outs_static:
            numpy.testing.assert_allclose(
                out_static.detach().cpu(), ref, rtol=1e-6, atol=1e-6, err_msg=f"lens {n_frames} {n_rest}"
            )
        numpy.testing.assert_allclose(
            x_buf.grad.cpu(), ref_grad, rtol=1e-6, atol=1e-6, err_msg=f"lens {n_frames} {n_rest}"
        )


def test_softmax_over_a_single_packed_axis_with_a_bound():
    """a bound-sized packing of one axis normalizes over its content rows only"""
    rf.select_backend_torch()
    size_dim = Dim(Tensor("size", dims=[], dtype="int32", raw_tensor=torch.tensor(3, dtype=torch.int32)), name="size")
    x = Tensor("x", dims=[size_dim], dtype="float32", raw_tensor=torch.tensor([0.0, 1.0, 2.0]))
    xp = packed.pack(x, dims=[size_dim], total_bound=5)
    for fn in (rf.softmax, rf.log_softmax):
        out = fn(xp, axis=size_dim)
        assert packed.is_packed(out), fn.__name__
        numpy.testing.assert_allclose(
            out.raw_tensor.inner.raw_tensor.numpy()[:3],
            fn(x, axis=size_dim).raw_tensor.numpy(),
            rtol=1e-6,
            err_msg=fn.__name__,
        )


def test_cu_seqlens_with_host_lens_and_a_device_total():
    rf.select_backend_torch()
    # the bug is the host lens meeting a total on the data device, without a gpu the meta device is that
    # second device, it has no values, so only cuda checks the boundaries themselves
    for device in ["meta"] + (["cuda"] if torch.cuda.is_available() else []):
        batch_dim = Dim(2, name="batch")
        lens = Tensor("lens", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor([5, 3], dtype=torch.int32))
        time_dim = Dim(lens, name="time")
        total_raw = torch.tensor(8, dtype=torch.int32, device=device)
        total = Tensor("total", dims=(), dtype="int32", raw_tensor=total_raw)
        packed_dim = Dim(total, name="packed")
        inner = Tensor("inner", dims=[packed_dim], dtype="float32", raw_tensor=torch.zeros(8, device=device))
        raw = packed.PackedRawTensor(inner=inner, packed_dim=packed_dim, orig_dims=(batch_dim, time_dim))
        cu, _ = raw.cu_seqlens(device=device)
        assert cu.raw_tensor.device.type == device and tuple(cu.raw_tensor.shape) == (3,), cu.raw_tensor
        if device == "cuda":
            assert cu.raw_tensor.tolist() == [0, 5, 8]


def _bounded_batch(lens, *, capacity: int) -> Tuple[Dim, Dim]:
    """batch dim with the real batch size as dyn size and the bound as capacity, then padding seqs of len 0"""
    batch_size = Tensor("batch_size", dims=(), dtype="int32", raw_tensor=torch.tensor(len(lens), dtype=torch.int32))
    batch_dim = Dim(batch_size, name="batch", kind=Dim.Types.Batch, capacity=capacity)
    lens = list(lens) + [0] * (capacity - len(lens))
    time_dim = Dim(
        Tensor("lens", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor(lens, dtype=torch.int32)),
        name="time",
        capacity=max(lens),
    )
    return batch_dim, time_dim


def test_padding_seqs_of_a_bounded_batch_stay_empty():
    """
    appending EOS gives every real seq one more frame, the empty real seq included,
    while the padding seqs of the batch bound stay empty, dense and packed
    """
    rf.select_backend_torch()
    vocab_dim = Dim(6, name="vocab")
    for layout in ("dense", "packed"):
        batch_dim, time_dim = _bounded_batch([2, 0, 3], capacity=5)
        labels = Tensor(
            "labels",
            dims=[batch_dim, time_dim],
            sparse_dim=vocab_dim,
            dtype="int64",
            raw_tensor=torch.ones(5, 3, dtype=torch.int64),
        )
        with rf.set_static_traceable_ctx():
            if layout == "packed":
                labels = packed.pack(labels, dims=[batch_dim, time_dim], gap=1, total_bound=16)
            labels_eos, (time_eos_dim,) = rf.pad(labels, axes=[time_dim], padding=[(0, 1)], value=0)
            assert time_eos_dim.dyn_size_ext.raw_tensor.tolist() == [3, 1, 4, 0, 0], layout
            _, flat_dim = rf.pack_padded(labels_eos, dims=[batch_dim, time_eos_dim], enforce_sorted=False)
            assert int(flat_dim.get_size_tensor().raw_tensor) == 8, layout
            ones = rf.cast(rf.ones_like(labels_eos), "float32")
            ones.sparse_dim = None
            assert float(rf.reduce_sum(ones, axis=[batch_dim, time_eos_dim]).raw_tensor) == 8.0, layout


def test_batch_norm_packed_gapped_with_a_static_axis():
    """the masked batch norm statistics also cover a static axis next to the packed one"""
    rf.select_backend_torch()
    _, batch_dim, time_dim, feat_dim = _make_input(seq_lens=(3, 2), feat=2, seed=9)
    xk = Tensor("xk", dims=[batch_dim, time_dim, Dim(2, name="k"), feat_dim], dtype="float32")
    xk.raw_tensor = torch.arange(24, dtype=torch.float32).reshape(2, 3, 2, 2)
    # gapped, gapped bound, dense bound (unused tail only)
    for gap, total_bound in [(2, None), (2, 12), (0, 8)]:
        with rf.set_default_device_ctx("cpu"):
            rf.set_random_seed(3)
            bn_dense = rf.BatchNorm(feat_dim, use_mask=False)
            bn_gapped = rf.BatchNorm(feat_dim, use_mask=False)
            with rf.get_run_ctx().train_flag_ctx(True):
                out_dense = bn_dense(packed.pack(xk))
                out_gapped = bn_gapped(packed.pack(xk, gap=gap, total_bound=total_bound))
        assert packed.is_packed(out_gapped)
        _assert_equal_non_padded(out_gapped, packed.unpack(out_dense), batch_dim, time_dim)
        for p_dense, p_gapped in [
            (bn_dense.running_mean, bn_gapped.running_mean),
            (bn_dense.running_variance, bn_gapped.running_variance),
        ]:
            numpy.testing.assert_allclose(
                p_dense.raw_tensor.detach().numpy(), p_gapped.raw_tensor.detach().numpy(), rtol=1e-5, atol=1e-6
            )


def test_batch_norm_packed_gapped_unpacked_dim_of_the_seq_lens():
    """a static dim the seq lens depend on, left unpacked, is no extra stat axis: the masked path is not taken"""
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input(seq_lens=(3, 2), feat=2)
    for gap, total_bound in [(2, None), (2, 12), (0, 8)]:
        xp = packed.pack(x, dims=[time_dim], gap=gap, total_bound=total_bound)
        assert batch_dim in xp.raw_tensor.inner.dims
        assert packed._batch_norm_gapped(xp, {"in_dim": feat_dim}) is None, (gap, total_bound)


def test_batch_norm_packed_dense_relayout_fallback_keeps_the_packing():
    """the dense re-layout fallback restores the input packing, incl. layout lens and a bound buffer"""
    rf.select_backend_torch()
    batch_dim = Dim(2, name="batch")
    time_dim = Dim(Tensor("time", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor([5, 3], dtype=torch.int32)))
    extra_static_dim = Dim(3, name="extra_static")
    # no static size: _batch_norm_gapped does not apply, the dense re-layout fallback runs
    extra_dim = Dim(Tensor("extra", dims=[], dtype="int32", raw_tensor=torch.tensor(3, dtype=torch.int32)))
    feat_dim = Dim(4, name="feat")
    x = Tensor("x", dims=[batch_dim, time_dim, extra_static_dim, feat_dim], dtype="float32")
    x.raw_tensor = torch.randn(2, 5, 3, 4, generator=torch.Generator().manual_seed(8))
    layout_lens = Tensor("layout_lens", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor([6, 4]).int())

    def _with_extra_dim(xp):
        xp, _ = rf.replace_dim(xp, in_dim=extra_static_dim, out_dim=extra_dim)
        return xp

    packings = {
        "gap": lambda: packed.pack(x, gap=1),
        "gap, bound": lambda: packed.pack(x, gap=1, total_bound=16),
        "layout lens, bound": lambda: packed.regap(
            packed.pack(x, total_bound=16), 1, layout_lens=layout_lens, total_bound=16
        ),
        "layout lens": lambda: packed.regap(packed.pack(x), 1, layout_lens=layout_lens),
    }
    packed.set_allowed_fallbacks(["batch_norm"])
    try:
        with rf.set_default_device_ctx("cpu"), rf.get_run_ctx().train_flag_ctx(True):
            ref = packed.unpack(rf.BatchNorm(feat_dim, use_mask=False)(_with_extra_dim(packed.pack(x))))
            for name, make in packings.items():
                xp = _with_extra_dim(make())
                assert packed._batch_norm_gapped(xp, {"in_dim": feat_dim}) is None, name
                out = rf.BatchNorm(feat_dim, use_mask=False)(xp)
                assert out.raw_tensor.same_packing(xp.raw_tensor), name
                _assert_equal_non_padded(out, ref, batch_dim, time_dim)
    finally:
        packed.set_allowed_fallbacks(None)


def test_num_elements_of_shape_source():
    """
    with source, the count covers what a reduction of it covers:
    packed storage holds no padding on its packed dims, also with use_mask=False, padded storage does
    """
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input(seq_lens=(5, 3))

    def _values(n):
        return n.copy_compatible_to_dims_raw([batch_dim]).tolist() if batch_dim in n.dims else int(n.raw_tensor)

    for use_mask in (True, False):
        n = rf.num_elements_of_shape([batch_dim, time_dim, feat_dim], use_mask=use_mask, source=x)
        assert _values(n) == (8 if use_mask else 10) * feat_dim.dimension, use_mask
        for pack_opts in ({}, {"gap": 2}, {"gap": 2, "total_bound": 14}):
            xp = packed.pack(x, dims=[batch_dim, time_dim], **pack_opts)
            n = rf.num_elements_of_shape([batch_dim, time_dim, feat_dim], use_mask=use_mask, source=xp)
            assert _values(n) == 8 * feat_dim.dimension, (pack_opts, use_mask)
            n = rf.num_elements_of_shape(time_dim, use_mask=use_mask, source=xp)
            assert _values(n) == [5, 3], (pack_opts, use_mask)


def test_reduce_logmeanexp_packed_no_mask():
    """packed storage has no padding, so with use_mask=False the mean is over the sequence frames, as when masked"""
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input(seq_lens=(5, 3))
    want = rf.reduce_logmeanexp(x, axis=[batch_dim, time_dim], use_mask=True)
    for pack_opts in ({}, {"gap": 2}, {"gap": 2, "total_bound": 14}):
        xp = packed.pack(x, dims=[batch_dim, time_dim], **pack_opts)
        got = rf.reduce_logmeanexp(xp, axis=[batch_dim, time_dim], use_mask=False)
        numpy.testing.assert_allclose(
            got.copy_compatible_to_dims_raw([feat_dim]).numpy(),
            want.copy_compatible_to_dims_raw([feat_dim]).numpy(),
            rtol=1e-5,
            err_msg=str(pack_opts),
        )
    # as traced: static traceable, capacity-sized time dim, bound-sized buffer
    lens = Tensor("lens", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor([5, 3], dtype=torch.int32))
    cap_time_dim = Dim(lens, name="time", capacity=5)
    x_cap = Tensor("x", dims=[batch_dim, cap_time_dim, feat_dim], dtype="float32", raw_tensor=x.raw_tensor)
    with rf.set_static_traceable_ctx():
        xp = packed.pack(x_cap, dims=[batch_dim, cap_time_dim], total_bound=10)
        got = rf.reduce_logmeanexp(xp, axis=[batch_dim, cap_time_dim], use_mask=False)
    numpy.testing.assert_allclose(
        got.copy_compatible_to_dims_raw([feat_dim]).numpy(),
        want.copy_compatible_to_dims_raw([feat_dim]).numpy(),
        rtol=1e-5,
        err_msg="static traceable",
    )


def test_gather_with_an_index_time_dim_which_the_source_carries_too():
    """
    a dim shared by source and indices is a batch dim of the gather: frame t reads column t, not every column.
    Here the indices bring this dim as their own time dim, while the packed source carries it as a plain dim
    (e.g. a label by frame lattice read along an alignment), and the result is packed over the frames.
    """
    rf.select_backend_torch()
    batch_dim = Dim(3, name="batch")
    label_dim, frame_dim = (
        Dim(Tensor(name, dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor(lens, dtype=torch.int32)), name=name)
        for name, lens in (("labels", [3, 2, 4]), ("frames", [4, 6, 3]))
    )
    feat_dim = Dim(2, name="feat")
    x = Tensor("x", dims=[batch_dim, label_dim, frame_dim, feat_dim], dtype="float32")
    x.raw_tensor = torch.randn(3, 4, 6, 2, generator=torch.Generator().manual_seed(1))
    idx = Tensor("idx", dims=[batch_dim, frame_dim], dtype="int32", sparse_dim=label_dim)
    idx.raw_tensor = torch.tensor([[0, 1, 2, 2, 0, 0], [0, 0, 1, 1, 1, 0], [3, 1, 0, 0, 0, 0]], dtype=torch.int32)
    beyond = Tensor("idx_beyond", dims=[batch_dim, frame_dim], dtype="int32", sparse_dim=label_dim)
    beyond.raw_tensor = idx.raw_tensor + 3
    for gap in (0, 2):
        xp = packed.pack(x, dims=[batch_dim, label_dim], gap=gap)
        for indices, clip_to_valid in ((idx, False), (beyond, True)):
            ref = rf.gather(x, indices=indices, axis=label_dim, clip_to_valid=clip_to_valid)
            assert ref.dims_set == {batch_dim, frame_dim, feat_dim}
            packed._warned_fallback_ops.clear()
            out = rf.gather(xp, indices=indices, axis=label_dim, clip_to_valid=clip_to_valid)
            assert not packed._warned_fallback_ops, packed._warned_fallback_ops
            assert packed.is_packed(out) and out.raw_tensor.orig_dims == (batch_dim, frame_dim)
            assert out.dims_set == ref.dims_set, (out.dims, ref.dims)
            _assert_equal_non_padded(out, ref, batch_dim, frame_dim)

    # as traced: bound-sized source buffer, the columns come from the declared capacity
    label_dim.capacity, frame_dim.capacity = 4, 6
    xp = packed.pack(x, dims=[batch_dim, label_dim], total_bound=12)
    with rf.set_static_traceable_ctx():
        out = rf.gather(xp, indices=idx, axis=label_dim)
    _assert_equal_non_padded(out, rf.gather(x, indices=idx, axis=label_dim), batch_dim, frame_dim)

    # the gradient reaches exactly the cells the valid frames read
    x.raw_tensor.requires_grad_(True)
    valid = (torch.arange(6)[None, :] < frame_dim.dyn_size_ext.raw_tensor[:, None])[:, :, None]
    ref = rf.gather(x, indices=idx, axis=label_dim)
    ref_raw = ref.copy_transpose([batch_dim, frame_dim, feat_dim]).raw_tensor
    (grad_ref,) = torch.autograd.grad(((ref_raw * valid) ** 2).sum(), x.raw_tensor)
    out = rf.gather(packed.pack(x, dims=[batch_dim, label_dim]), indices=idx, axis=label_dim)
    out_raw = packed.unpack(out).copy_transpose([batch_dim, frame_dim, feat_dim]).raw_tensor
    (grad,) = torch.autograd.grad(((out_raw * valid) ** 2).sum(), x.raw_tensor)
    numpy.testing.assert_allclose(grad.numpy(), grad_ref.numpy(), rtol=1e-6)


def test_gather_with_indices_of_another_packing():
    """
    indices packed over another time dim have other rows than the source:
    along a plain axis this is the (time, labels) lattice, along the packed time dim frames read at label positions
    """
    rf.select_backend_torch()
    scores, batch_dim, time_dim, vocab_dim = _make_input(batch_size=2, seq_lens=(4, 3), feat=5)
    label_dim = Dim(
        Tensor("labels", dims=[batch_dim], dtype="int32", raw_tensor=torch.tensor([3, 2], dtype=torch.int32)),
        name="labels",
    )
    labels = Tensor("labels", dims=[batch_dim, label_dim], dtype="int32", sparse_dim=vocab_dim)
    labels.raw_tensor = torch.tensor([[1, 2, 3], [4, 0, 0]], dtype=torch.int32)
    positions = Tensor("positions", dims=[batch_dim, label_dim], dtype="int32", sparse_dim=time_dim)
    positions.raw_tensor = torch.tensor([[3, 0, 2], [2, 1, 0]], dtype=torch.int32)
    for indices, axis in ((labels, vocab_dim), (positions, time_dim)):
        ref = rf.gather(scores, indices=indices, axis=axis)
        packed.set_allowed_fallbacks(["gather"])
        try:
            out = rf.gather(packed.pack(scores), indices=packed.pack(indices), axis=axis)
        finally:
            packed.set_allowed_fallbacks(None)
        out = packed.unpack(out) if packed.is_packed(out) else out
        assert out.dims_set == ref.dims_set, (axis, out.dims, ref.dims)
        out_raw = out.copy_compatible_to_dims_raw(ref.dims)
        mask = rf.sequence_mask(ref.dims).copy_compatible_to_dims_raw(ref.dims)
        numpy.testing.assert_allclose(
            (out_raw * mask).numpy(), (ref.raw_tensor * mask).numpy(), rtol=1e-6, err_msg=str(axis)
        )


def test_pack_like_with_all_sequences_empty():
    """a plain operand without any sequence frame into a packing which still has rows (gap frames, bound tail)"""
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input(seq_lens=(0, 0))
    for layout in (dict(gap=2), dict(total_bound=4)):
        xp = packed.pack(x, **layout)
        for dims in ([batch_dim, time_dim], [time_dim, feat_dim]):
            raw = torch.zeros([d.get_dim_value() for d in dims], requires_grad=True)
            plain = Tensor("plain", dims=dims, dtype="float32", raw_tensor=raw)
            out = xp + plain
            assert packed.is_packed(out) and out.dims_set == x.dims_set, (layout, dims, out)
            (grad,) = torch.autograd.grad(out.raw_tensor.inner.raw_tensor.sum(), raw)
            assert grad.shape == raw.shape, (layout, dims, grad)


def test_random_mask_equals_the_per_mask_comparison_without_its_size():
    """
    random_mask has to give the mask of the per-mask comparison, every position against every drawn interval,
    from the same draws, but without ever holding masks times positions entries:
    at 200 sequences, 160 masks and 4000 frames that comparison is 128 MB of bools per kernel.
    Sequences shorter than the number of masks, and an empty one, draw intervals which cover nothing
    """
    from unittest import mock
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_flatten

    class _MaxNumel(TorchDispatchMode):
        value = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            for leaf in tree_flatten(out)[0]:
                if isinstance(leaf, torch.Tensor):
                    self.value = max(self.value, leaf.numel())
            return out

    rf.select_backend_torch()
    lens, capacity, min_num, max_num, max_amount = (40, 25, 3, 0), 48, 4, 6, 5
    for layout in ("padded", "packed", "packed static traceable"):
        x, batch_dim, time_dim, feat_dim = _make_input(batch_size=len(lens), seq_lens=lens, feat=2)
        x.raw_tensor = x.raw_tensor + 10.0  # no entry is zero, so a zero in the result is a masked entry
        source = x
        if layout == "packed static traceable":
            # a dim with a capacity is as wide as it, whatever the batch holds
            x.raw_tensor = torch.nn.functional.pad(x.raw_tensor, (0, 0, 0, capacity - max(lens)))
            time_dim.capacity = capacity
            source = packed.pack(x, total_bound=len(lens) * capacity)
        elif layout == "packed":
            source = packed.pack(x)

        draws, picked = [], []
        real_uniform, real_top_k = rf.random_uniform, rf.top_k

        def _uniform(*args, **kwargs):
            draws.append(real_uniform(*args, **kwargs))
            return draws[-1]

        def _top_k(*args, **kwargs):
            picked.append(real_top_k(*args, **kwargs))
            return picked[-1]

        with mock.patch.object(rf, "random_uniform", _uniform), mock.patch.object(rf, "top_k", _top_k):
            with rf.set_static_traceable_ctx(layout == "packed static traceable"), _MaxNumel() as max_numel:
                out = rf.audio.random_mask(
                    source,
                    mask_axis=time_dim,
                    broadcast_axis=feat_dim,
                    min_num=min_num,
                    max_num=max_num,
                    max_dims=max_amount,
                )

        (num, _scores, amount), ((_, indices, k_dim),) = draws, picked
        num = num.copy_compatible_to_dims_raw([batch_dim]).long()
        pos = indices.copy_compatible_to_dims_raw([batch_dim, k_dim]).long()
        amount = amount.copy_compatible_to_dims_raw([batch_dim, k_dim]).long()
        lens_ = torch.tensor(lens)
        pos2 = torch.minimum(pos + amount, lens_[:, None])
        width = max(lens)
        idx = torch.arange(width)
        masked = (
            (idx >= pos[..., None])
            & (idx < pos2[..., None])
            & (torch.arange(pos.shape[1])[None, :, None] < num[:, None, None])
        ).any(dim=1)
        assert masked[: len(lens) - 1].any(dim=1).all() and not masked[-1].any(), (layout, masked)
        want = torch.where(masked[..., None], 0.0, x.raw_tensor[:, :width])

        got = packed.unpack(out) if packed.is_packed(out) else out
        got = got.copy_compatible_to_dims_raw([batch_dim, time_dim, feat_dim])[:, :width]
        valid = (idx[None, :] < lens_[:, None])[..., None]
        torch.testing.assert_close(torch.where(valid, got, 0.0), torch.where(valid, want, 0.0), msg=layout)
        if layout == "padded":
            torch.testing.assert_close(got, want, msg="the padded frames stay as they are")

        rows = capacity if layout == "packed static traceable" else width
        assert max_numel.value < len(lens) * pos.shape[1] * rows, (layout, max_numel.value, pos.shape)


def test_creation_like_packed():
    # full / random with like=packed: packed alike, created directly in the packed storage
    rf.select_backend_torch()
    seq_lens = (5, 3, 0, 2)
    x, batch_dim, time_dim, feat_dim = _make_input(batch_size=4, seq_lens=seq_lens, feat=3)
    extra_dim = Dim(2, name="extra")
    creators = {
        "zeros_like": lambda x_: rf.zeros_like(x_),
        "ones_like": lambda x_: rf.ones_like(x_),
        "full": lambda x_: rf.full(dims=x_.dims, fill_value=2.5, like=x_),
        "full_extra": lambda x_: rf.full(dims=[extra_dim, *x_.dims], fill_value=2.5, like=x_),
        "random_uniform": lambda x_: rf.random_uniform(x_.dims, minval=1.0, maxval=2.0, like=x_),
        "random_normal": lambda x_: rf.random_normal(x_.dims, like=x_),
        "random_truncated_normal": lambda x_: rf.random_truncated_normal(x_.dims, like=x_),
    }
    expected = {"zeros_like": 0.0, "ones_like": 1.0, "full": 2.5, "full_extra": 2.5}
    for layout in (dict(), dict(gap=2, align=4), dict(total_bound=24)):
        xp = packed.pack(x, **layout)
        num_rows = xp.raw_tensor.inner.raw_tensor.shape[0]
        for name, create in creators.items():
            out = create(xp)
            assert packed.is_packed(out) and out.raw_tensor.same_packing(xp.raw_tensor), (layout, name, out)
            assert out.dims_set == create(x).dims_set, (layout, name, out)
            inner = out.raw_tensor.inner
            assert inner.raw_tensor.shape[0] == num_rows and inner.dims[0] == xp.raw_tensor.packed_dim, (layout, name)
            out_ = packed.unpack(out).copy_compatible_to_dims_raw([batch_dim, time_dim, *out.dims[2:]])
            for b, n in enumerate(seq_lens):
                if name in expected:
                    assert (out_[b, :n] == expected[name]).all(), (layout, name, b, out_[b])
                elif name == "random_uniform":
                    assert ((out_[b, :n] >= 1.0) & (out_[b, :n] < 2.0)).all(), (layout, name, b, out_[b])
            if name.startswith("random"):
                assert len(set(out_[0, :5].flatten().tolist())) == 5 * 3, (layout, name, out_[0])
        # not over all packed dims, or plain like: plain, as without like
        for out in (
            rf.full(dims=[time_dim, feat_dim], fill_value=1.0, like=xp),
            rf.random_uniform([time_dim, feat_dim], like=xp),
            rf.zeros_like(x),
        ):
            assert not packed.is_packed(out), (layout, out)
        # the device follows like, not the default device
        with rf.set_default_device_ctx("meta"):
            for name, create in creators.items():
                assert create(xp).device == "cpu" and create(x).device == "cpu", (layout, name)
        # the dtype follows like, unless given
        xp64 = rf.cast(xp, "float64")
        for out in (
            rf.zeros(xp.dims, like=xp64),
            rf.full(dims=xp.dims, fill_value=1, like=xp64),
            rf.random_uniform(xp.dims, like=xp64),
            rf.random_normal(xp.dims, like=xp64),
        ):
            assert out.dtype == "float64" and out.raw_tensor.inner.raw_tensor.dtype == torch.float64, (layout, out)
        assert rf.zeros(xp.dims, dtype="int32", like=xp64).dtype == "int32", layout


def test_tensor_layout():
    """get_tensor_layout: equal for tensors stored alike, and full / random like a layout as like the tensor"""
    import gc
    import weakref

    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input(batch_size=3, seq_lens=(5, 0, 3), feat=4)
    plain = rf.get_tensor_layout(x)
    assert plain == rf.get_tensor_layout(x * 2.0) and hash(plain) == hash(rf.get_tensor_layout(x * 2.0))
    # noinspection PyProtectedMember
    assert plain.backend is x._raw_backend and plain.device == "cpu" and plain.storage is None, plain
    xp = packed.pack(x, gap=2)
    layout = rf.get_tensor_layout(xp)
    assert layout == rf.get_tensor_layout(xp * 2.0) and hash(layout) == hash(rf.get_tensor_layout(xp * 2.0))
    assert layout != plain and layout != rf.get_tensor_layout(packed.pack(x, gap=1)), layout
    assert layout.device == "cpu", layout
    for out in (
        rf.zeros(xp.dims, like=layout),
        rf.full(dims=xp.dims, fill_value=1.0, like=layout),
        rf.random_uniform(xp.dims, like=layout),
    ):
        assert packed.is_packed(out) and out.raw_tensor.same_packing(xp.raw_tensor), out
        assert rf.get_tensor_layout(out) == layout, (out, layout)
    assert not packed.is_packed(rf.zeros([time_dim, feat_dim], like=layout))
    # the dtype comes from a like tensor only, a layout has none
    xp64 = rf.cast(xp, "float64")
    assert rf.zeros(xp.dims, like=xp64).dtype == "float64"
    assert rf.zeros(xp.dims, like=rf.get_tensor_layout(xp64)).dtype == rf.get_default_float_dtype()
    # a layout keeps no reference to the data
    data_ref = weakref.ref(xp.raw_tensor.inner.raw_tensor)
    del xp, xp64, out
    gc.collect()
    assert data_ref() is None and layout.storage.packed_dim is not None


def test_sequence_mask_like_packed():
    """the mask over the packed dims of a packed like is laid out like it, without the padded [batch, time] rectangle"""
    # noinspection PyProtectedMember
    from torch.utils._python_dispatch import TorchDispatchMode

    # noinspection PyProtectedMember
    from torch.utils._pytree import tree_flatten

    class _OutShapes(TorchDispatchMode):
        """records the shapes of all op outputs"""

        def __init__(self):
            super().__init__()
            self.shapes = set()

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            self.shapes.update(tuple(t.shape) for t in tree_flatten(out)[0] if isinstance(t, torch.Tensor))
            return out

    rf.select_backend_torch()
    seq_lens = (5, 3, 0, 2)
    x, batch_dim, time_dim, feat_dim = _make_input(batch_size=4, seq_lens=seq_lens, feat=3)
    ref = rf.cast(rf.sequence_mask([batch_dim, time_dim]), "float32")
    for layout in (dict(), dict(gap=2, align=4), dict(total_bound=24)):
        xp = packed.pack(x, **layout)
        # eager, the frame coords of a packing come from a padded int grid, once per packing (layout cache)
        for d in (batch_dim, time_dim):
            xp + rf.range_over_dim(d, dtype="float32")
        with _OutShapes() as out_shapes:
            masks = [rf.sequence_mask([batch_dim, time_dim, feat_dim], like=xp), time_dim.get_mask(like=xp)]
        assert (4, 5) not in out_shapes.shapes, (layout, out_shapes.shapes)
        for mask in masks:
            assert packed.is_packed(mask) and mask.raw_tensor.same_packing(xp.raw_tensor), (layout, mask)
            assert mask.dtype == "bool", (layout, mask)
            _assert_equal_non_padded(rf.cast(mask, "float32"), ref, batch_dim, time_dim)
            _assert_equal_non_padded(rf.where(mask, xp, -1.0), x, batch_dim, time_dim)
        # cached by the layout: the same mask for a tensor of the same layout, or the layout itself
        assert time_dim.get_mask(like=xp * 2.0) is masks[1], layout
        assert time_dim.get_mask(like=rf.get_tensor_layout(xp)) is masks[1], layout
        assert time_dim.get_mask(like=packed.pack(x, gap=3)) is not masks[1], layout
    # plain like: the same mask as without
    assert time_dim.get_mask(like=x).raw_tensor.tolist() == time_dim.get_mask().raw_tensor.tolist()
    # the device follows like
    with rf.set_default_device_ctx("meta"):
        assert time_dim.get_mask(like=xp).device == "cpu" and time_dim.get_mask(like=x).device == "cpu"

    # static traceable, bounded batch: the mask covers the packed buffer, whatever the batch capacity
    for capacity in (4, 40):
        batch_dim, time_dim = _bounded_batch([2, 0, 3], capacity=capacity)
        x = Tensor("x", dims=[batch_dim, time_dim, feat_dim], dtype="float32", raw_tensor=torch.ones(capacity, 3, 3))
        with rf.set_static_traceable_ctx():
            xp = packed.pack(x, dims=[batch_dim, time_dim], gap=1, total_bound=48)
            with _OutShapes() as out_shapes:
                mask = time_dim.get_mask(like=xp)
        assert packed.is_packed(mask) and tuple(mask.raw_tensor.inner.raw_tensor.shape) == (48,), (capacity, mask)
        assert (capacity, 3) not in out_shapes.shapes, (capacity, out_shapes.shapes)


def test_is_finite_infinite_neg_infinite():
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input(batch_size=2, seq_lens=(4, 3), feat=3)
    x.raw_tensor[0, 1, 0] = float("inf")
    x.raw_tensor[1, 2, 1] = float("-inf")
    x.raw_tensor[0, 3, 2] = float("nan")
    for fn in (rf.is_finite, rf.is_infinite, rf.is_neg_infinite):
        for layout in (dict(), dict(gap=2), dict(total_bound=12)):
            out = fn(packed.pack(x, **layout))
            assert packed.is_packed(out) and out.dtype == "bool", (fn.__name__, layout, out)
            _assert_equal_non_padded(rf.cast(out, "float32"), rf.cast(fn(x), "float32"), batch_dim, time_dim)


def _assert_states_equal(
    got: rf.LstmState, want: rf.LstmState, got_dims: Sequence[Dim], want_dims: Sequence[Dim], **kwargs
):
    """compare both parts of an LSTM state, each laid out over its own dims"""
    for got_t, want_t in ((got.h, want.h), (got.c, want.c)):
        numpy.testing.assert_allclose(
            got_t.copy_compatible_to_dims_raw(got_dims).detach().numpy(),
            want_t.copy_compatible_to_dims_raw(want_dims).detach().numpy(),
            rtol=1e-5,
            atol=1e-6,
            **kwargs,
        )


def test_lstm_packed_matches_padded():
    """the packed LSTM runs per sequence like the padded one, dense and gapped: outputs, final state and gradient"""
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input(seq_lens=(5, 3), feat=4, seed=11)
    out_dim = Dim(6, name="out")
    with rf.set_default_device_ctx("cpu"):
        rf.set_random_seed(5)
        lstm = rf.LSTM(feat_dim, out_dim)
        lstm.bias.initial = rf.init.Glorot()
        out_ref, state_ref = lstm(x, state=lstm.default_initial_state(batch_dims=[batch_dim]), spatial_dim=time_dim)
        (grad_ref,) = torch.autograd.grad(
            rf.reduce_sum(out_ref, axis=out_ref.dims).raw_tensor, lstm.ff_weight.raw_tensor
        )
        for layout in (dict(), dict(gap=2)):
            xp = packed.pack(x, **layout)
            out_p, state_p = lstm(xp, state=lstm.default_initial_state(batch_dims=[batch_dim]), spatial_dim=time_dim)
            assert packed.is_packed(out_p), layout
            assert out_p.raw_tensor.packed_dim == xp.raw_tensor.packed_dim, layout
            _assert_equal_non_padded(out_p, out_ref, batch_dim, time_dim)
            _assert_states_equal(state_p, state_ref, [batch_dim, out_dim], [batch_dim, out_dim], err_msg=str(layout))
            (grad_p,) = torch.autograd.grad(rf.reduce_sum(out_p, axis=out_p.dims).raw_tensor, lstm.ff_weight.raw_tensor)
            numpy.testing.assert_allclose(grad_p.numpy(), grad_ref.numpy(), rtol=1e-5, atol=1e-6, err_msg=str(layout))


def test_lstm_packed_static_traceable():
    """under static tracing the packed LSTM runs over the padded buffer, real frames exact, state after the buffer"""
    rf.select_backend_torch()
    feat_dim, out_dim = Dim(4, name="feat"), Dim(6, name="out")
    batch_dim, time_dim = _bounded_batch([5, 3], capacity=3)
    raw = torch.randn(3, 5, 4, generator=torch.Generator().manual_seed(13))
    raw[1, 3:] = 0.0
    raw[2] = 0.0
    x = Tensor("x", dims=[batch_dim, time_dim, feat_dim], dtype="float32", raw_tensor=raw)
    # the same frames as one static buffer, the padding is zero like the padded buffer under tracing
    ref_batch_dim, buffer_time_dim = Dim(3, name="ref_batch"), Dim(5, name="buffer_time")
    x_buffer = Tensor("x_buffer", dims=[ref_batch_dim, buffer_time_dim, feat_dim], dtype="float32", raw_tensor=raw)
    with rf.set_default_device_ctx("cpu"):
        rf.set_random_seed(5)
        lstm = rf.LSTM(feat_dim, out_dim)
        lstm.bias.initial = rf.init.Glorot()
        out_ref, state_ref = lstm(
            x_buffer, state=lstm.default_initial_state(batch_dims=[ref_batch_dim]), spatial_dim=buffer_time_dim
        )
        with rf.set_static_traceable_ctx():
            xp = packed.pack(x, dims=[batch_dim, time_dim], gap=1, total_bound=16)
            out_p, state_p = lstm(xp, state=lstm.default_initial_state(batch_dims=[batch_dim]), spatial_dim=time_dim)
            assert packed.is_packed(out_p)
            got = packed.unpack(out_p).copy_transpose([batch_dim, time_dim, out_dim]).raw_tensor.detach().numpy()
    want = out_ref.copy_transpose([ref_batch_dim, buffer_time_dim, out_dim]).raw_tensor.detach().numpy()
    for b, n in enumerate([5, 3, 0]):
        numpy.testing.assert_allclose(got[b, :n], want[b, :n], rtol=1e-5, atol=1e-6, err_msg=f"seq {b}")
    _assert_states_equal(state_p, state_ref, [batch_dim, out_dim], [ref_batch_dim, out_dim])


def test_lstm_packed_keeps_the_layout_of_its_input():
    """the output of the LSTM shares the packing of its input, also a strided layout with slots longer than the content"""
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input(seq_lens=(5, 3), feat=4, seed=17)
    conv_dim, out_dim = Dim(6, name="conv"), Dim(6, name="out")
    with rf.set_default_device_ctx("cpu"):
        rf.set_random_seed(3)
        conv = rf.Conv1d(feat_dim, conv_dim, filter_size=3, padding="same", strides=2)
        lstm = rf.LSTM(conv_dim, out_dim)
        lstm.bias.initial = rf.init.Glorot()
        conv_ref, conv_time = conv(x, in_spatial_dim=time_dim)
        out_ref, _ = lstm(conv_ref, state=lstm.default_initial_state(batch_dims=[batch_dim]), spatial_dim=conv_time)
        conv_p, _ = conv(packed.pack(x, gap=2, align=2, total_bound=16), in_spatial_dim=time_dim)
        out_p, _ = lstm(conv_p, state=lstm.default_initial_state(batch_dims=[batch_dim]), spatial_dim=conv_time)
    assert conv_p.raw_tensor.layout_lens is not None
    assert out_p.raw_tensor.same_packing(conv_p.raw_tensor), (out_p.raw_tensor, conv_p.raw_tensor)
    _assert_equal_non_padded(out_p, out_ref, batch_dim, conv_time)
    _assert_equal_non_padded(out_p + conv_p, out_ref + conv_ref, batch_dim, conv_time)


def test_lstm_packed_traces_as_one_op():
    """under static tracing the recurrence of the packed LSTM is one node of the traced graph, not one cell per frame"""
    if not hasattr(torch.library, "custom_op"):
        raise unittest.SkipTest("torch without torch.library.custom_op")
    from functorch.compile import aot_function, nop

    rf.select_backend_torch()
    feat_dim, out_dim = Dim(4, name="feat"), Dim(6, name="out")
    with rf.set_default_device_ctx("cpu"):
        rf.set_random_seed(5)
        lstm = rf.LSTM(feat_dim, out_dim)
        lstm.bias.initial = rf.init.Glorot()
    params = [lstm.ff_weight, lstm.rec_weight, lstm.bias]
    orig_raws = [p.raw_tensor for p in params]
    ops = []

    def _record(gm, _inputs):
        ops.extend(str(node.target) for node in gm.graph.nodes if node.op == "call_function")
        return gm

    def _total(x_raw, lens_raw, *param_raws):
        for param, raw in zip(params, param_raws):
            param.raw_tensor = raw
        try:
            batch_dim = Dim(3, name="batch")
            time_dim = Dim(Tensor("lens", dims=[batch_dim], dtype="int32", raw_tensor=lens_raw), capacity=5)
            x = Tensor("x", dims=[batch_dim, time_dim, feat_dim], dtype="float32", raw_tensor=x_raw)
            with rf.set_static_traceable_ctx():
                xp = packed.pack(x, dims=[batch_dim, time_dim], gap=1, total_bound=16)
                out, _ = lstm(xp, state=lstm.default_initial_state(batch_dims=[batch_dim]), spatial_dim=time_dim)
                return rf.reduce_sum(out, axis=out.dims).raw_tensor
        finally:
            for param, raw in zip(params, orig_raws):
                param.raw_tensor = raw

    x_raw = torch.randn(3, 5, 4, generator=torch.Generator().manual_seed(23))
    lens_raw = torch.tensor([5, 3, 0], dtype=torch.int32)
    inputs = [x_raw, lens_raw] + orig_raws
    eager = _total(*inputs)
    traced = aot_function(_total, fw_compiler=_record, bw_compiler=nop)(*inputs)
    assert ops.count("returnn.padded_lstm.default") == 1, ops
    assert not any("lstm_cell" in op for op in ops), ops
    torch.testing.assert_close(traced, eager)


class _RandomShapes(TorchDispatchMode):
    """records the shapes of the random ops"""

    def __init__(self):
        super().__init__()
        self.shapes = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func.overloadpacket in (torch.ops.aten.uniform_, torch.ops.aten.rand):
            self.shapes.append(tuple(args[0]) if func.overloadpacket is torch.ops.aten.rand else tuple(args[0].shape))
        return func(*args, **(kwargs or {}))


def test_dropout_packed_mask_drawn_in_packed_storage():
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input(batch_size=4, seq_lens=(5, 3, 0, 2), feat=7)
    x.raw_tensor.requires_grad_()
    keep = 0.5
    for layout in (dict(), dict(gap=2), dict(gap=2, align=4), dict(total_bound=24)):
        xp = packed.pack(x, **layout)
        assert rf.dropout(xp, 1 - keep, axis=False) is xp, layout  # not training
        rf.set_random_seed(1)
        with _RandomShapes() as rnd:
            y = rf.dropout(xp, 1 - keep, axis=False, on_forward=True)
        assert rnd.shapes == [tuple(xp.raw_tensor.inner.raw_tensor.shape)], (layout, rnd.shapes)
        assert packed.is_packed(y) and y.raw_tensor.same_packing(xp.raw_tensor), (layout, y)
        (grad,) = torch.autograd.grad(y.raw_tensor.inner.raw_tensor.sum(), x.raw_tensor)
        y_ = packed.unpack(y).copy_compatible_to_dims_raw([batch_dim, time_dim, feat_dim]).detach()
        for b, n in enumerate((5, 3, 0, 2)):
            torch.testing.assert_close(y_[b, :n], x.raw_tensor[b, :n].detach() * grad[b, :n], msg=f"{layout} seq {b}")
            assert set(grad[b, :n].flatten().tolist()) <= {0.0, 1 / keep}, (layout, b, grad[b])
            assert not grad[b, n:].any(), (layout, b, grad[b])
        num_dropped = int((grad == 0.0).sum()) - (4 * 5 - 10) * 7  # minus the padded frames
        assert 0 < num_dropped < 10 * 7, (layout, grad)
        rf.set_random_seed(1)
        y2 = rf.dropout(xp, 1 - keep, axis=False, on_forward=True)
        _assert_equal_non_padded(y2, packed.unpack(y), batch_dim, time_dim)


def test_dropout_packed_broadcast():
    rf.select_backend_torch()
    x, batch_dim, time_dim, feat_dim = _make_input(batch_size=3, seq_lens=(5, 0, 3), feat=11)
    x.raw_tensor = x.raw_tensor.abs() + 1.0
    for layout in (dict(), dict(gap=2, align=4)):
        xp = packed.pack(x, **layout)
        for axis in (feat_dim, [batch_dim, feat_dim]):
            y = rf.dropout(xp, 0.5, axis=axis, on_forward=True)
            assert packed.is_packed(y), (layout, axis, y)
            y_ = packed.unpack(y).copy_compatible_to_dims_raw([batch_dim, time_dim, feat_dim])
            mask = y_ != 0.0
            for b, n in enumerate((5, 0, 3)):
                ref = mask[0, 0] if axis is feat_dim else mask[b, 0]
                assert (mask[b, :n] == ref).all(), (layout, axis, b, mask[b])


def test_dropout_packed_mask_independent_of_batch_bound():
    # the elementwise mask covers the packed buffer, whatever the batch capacity
    rf.select_backend_torch()
    feat_dim = Dim(3, name="feat")
    for capacity in (4, 40):
        batch_dim, time_dim = _bounded_batch([2, 0, 3], capacity=capacity)
        x = Tensor("x", dims=[batch_dim, time_dim, feat_dim], dtype="float32", raw_tensor=torch.ones(capacity, 3, 3))
        with rf.set_static_traceable_ctx(), _RandomShapes() as rnd:
            xp = packed.pack(x, dims=[batch_dim, time_dim], gap=1, total_bound=48)
            rf.dropout(xp, 0.1, axis=False, on_forward=True)
        assert rnd.shapes == [(48, 3)], (capacity, rnd.shapes)


def test_dropout_packed_cuda_graph_replay_compiled():
    # Inductor-compiled and CUDA graph captured as in the torch_cuda_graph train step:
    # each replay draws a new mask, and the gradient is the mask of the forward.
    if not torch.cuda.is_available():
        raise unittest.SkipTest("needs CUDA")
    from functorch.compile import aot_function
    from returnn.torch.util import graph_capture

    rf.select_backend_torch()
    # noinspection PyProtectedMember
    graph_capture._apply_inductor_workarounds()
    n_batch, t_cap, keep = 3, 8, 0.5
    feat_dim = Dim(16, name="feat")

    def step(x_raw_, lens_raw_):
        batch_dim = Dim(n_batch, name="batch")
        time_dim = Dim(Tensor("time", dims=[batch_dim], dtype="int32", raw_tensor=lens_raw_), capacity=t_cap)
        x = Tensor("x", dims=[batch_dim, time_dim, feat_dim], dtype="float32", raw_tensor=x_raw_)
        with rf.set_static_traceable_ctx():
            xp = packed.pack(x, gap=1, total_bound=n_batch * (t_cap + 1))
            y = rf.dropout(xp, 1 - keep, axis=False, on_forward=True)
            loss = rf.reduce_sum(y, axis=list(y.dims))
        (grad,) = torch.autograd.grad(loss.raw_tensor, [x_raw_])
        return loss.raw_tensor.detach(), grad.detach()

    x_raw = torch.randn(n_batch, t_cap, feat_dim.dimension, device="cuda").requires_grad_()
    lens_raw = torch.tensor([8, 5, 0], dtype=torch.int32, device="cuda")
    compiled = aot_function(step, fw_compiler=graph_capture.inductor_fw_compiler())
    compiled(x_raw, lens_raw)  # warmup
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss, grad = compiled(x_raw, lens_raw)
    masks = []
    for seq_lens in [[8, 5, 0], [8, 5, 0], [2, 8, 6]]:
        lens_raw.copy_(torch.tensor(seq_lens, dtype=torch.int32))
        graph.replay()
        valid = torch.arange(t_cap, device="cuda")[None, :] < lens_raw[:, None]
        assert set(grad[valid].flatten().tolist()) <= {0.0, 1 / keep}, (seq_lens, grad)
        assert not grad[~valid].any(), (seq_lens, grad)
        torch.testing.assert_close(loss, (x_raw.detach() * grad).sum(), msg=f"lens {seq_lens}")
        masks.append(grad.clone())
    assert not torch.equal(masks[0], masks[1]), "same mask in two replays"


if __name__ == "__main__":
    better_exchook.install()
    if len(sys.argv) <= 1:
        for k, v in sorted(globals().items()):
            if k.startswith("test_"):
                print("-" * 40)
                print("Executing: %s" % k)
                try:
                    v()
                except unittest.SkipTest as exc:
                    print("SkipTest:", exc)
                print("-" * 40)
        print("Finished all tests.")
    else:
        assert len(sys.argv) >= 2
        for arg in sys.argv[1:]:
            print("Executing: %s" % arg)
            if arg in globals():
                globals()[arg]()  # assume function and execute
            else:
                eval(arg)  # assume Python code and execute
