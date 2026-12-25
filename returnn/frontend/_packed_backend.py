"""
Packed (ragged) tensor storage behind the normal RF Tensor/Dim API, as an opt-in backend.

A packed tensor stores data without padding:
e.g. dims [batch, time(dyn), feature] are stored as [packed, feature],
where packed = sum of seq lens.
The outer :class:`Tensor` keeps the original (virtual, unpacked) dims,
so model code does not change;
the packed storage and the packing relation live in the raw-tensor wrapper
(:class:`PackedRawTensor`).

Design (see https://github.com/rwth-i6/returnn/issues/1645 and #466):
transparent packed support inside every op was rejected
(per-op storage-type check = overhead also for the normal padded case).
Instead, the packed state is a raw-tensor *type*,
so the existing per-type backend dispatch (:func:`get_backend_by_raw_tensor_type`)
routes packed tensors to :class:`PackedBackend` --
zero overhead for normal tensors.

Three layers:

- Generic, inner-backend-agnostic:
  ops that do not touch the packed dims (elementwise, matmul over feature, softmax over vocab, ...)
  apply the inner backend op directly on the packed raw data.
  This is decided generically per call:
  if no Dim referenced by the call (explicit Dim args, dims of other Tensor args)
  is one of the packed dims, the op cannot see the packed structure,
  so it runs on the packed data as-is.
  Also reductions over *all* packed dims jointly (e.g. mean over (batch, time))
  run directly on the packed data, without any masking.
- Per-backend (torch) specializations, implemented here:
  attention via fused varlen kernels --
  compiled FlexAttention with a document block mask over the flat packed buffer
  (self-/cross-/causal attention, and rel-pos attention via a score_mod bias,
  see :func:`returnn.frontend.attention._rel_pos_self_attention`),
  or NJT (nested-jagged) SDPA where dropout is needed;
  conv/pool/pad directly on the (gapped) packed buffer;
  masked-stats batch_norm;
  segment softmax / reductions via :func:`rf.scatter`.
  Layout metadata (cu_seqlens, block masks, frame coords/masks)
  is cached per packing, see :data:`_layout_cache`.
- Fallback for ops needing the sequence structure: unpack, run the op on padded storage, repack.
  The result is repacked in the same format/order
  (sharing the packed dim if the packed dims are unchanged;
  following a replaced dim, e.g. the subsampled time dim of a strided conv, if the op created one),
  so downstream computation stays packed.
  Only if the new packing cannot be inferred does the result stay padded.
  The first fallback per op prints a warning (see :func:`_warn_fallback_once`),
  so slow paths are visible during development.

Known limitations (TODO):

- ``dim_order`` in :func:`combine` is ignored on the packed fast path.
- Strided conv/pool output layouts must have uniform per-seq residuals,
  in practice: seq lens multiple of the total stride
  (otherwise the output is extracted to padded storage and repacked, with a warning).
  Would need per-seq output footprints (a layout generalization).
- FlexAttention has no dropout support (torch 2.7 and 2.12):
  attention with att_dropout in training runs the eager NJT SDPA path
  (correct, flash kernels, but heavy per-call python --
  compiled NJT backward is broken in torch 2.7/2.12).

Status: complete for the Conformer (default rel-pos attention + BatchNorm)
and the Transformer AED (incl. cross-attention and the CE output block),
both verified against the padded reference (tests/test_rf_packed.py)
and running without any fallback.
Import this module explicitly to activate the dispatch registration.
"""

from __future__ import annotations
from typing import Any, Optional, Union, Sequence, Set, Tuple, Dict, List
import math
import numpy

from returnn.tensor import Tensor, Dim
import returnn.frontend as rf
from .types import RawTensorTypes
from ._backend import Backend, register_backend_by_tensor_type, global_backend
from ._cache import Cache

__all__ = [
    "PackedRawTensor",
    "PackedBackend",
    "pack",
    "pack_import",
    "unpack",
    "regap",
    "is_packed",
    "flat_content",
    "monotonic_rnnt_lattice",
]


# Layout metadata (cu_seqlens, flex document mask, frame coords/masks, ...)
# is identical for every tensor sharing a packing
# and constant over the lifetime of the dims,
# so it is computed once and cached, see :data:`_layout_cache`.
# rf._cache.Cache keys eager dyn dims by their size VALUES (see DimWrapper),
# so equal-length dims share the entry
# (e.g. the fresh kv dim which attention creates per layer via replace_dim),
# and it maps dims in cached outputs back to the queried dims.
_layout_cache = Cache(128)  # trace-boundary-safe, see rf._cache

# What a packing over a spatial dim proves about the total of its lengths (dim -> int),
# see :func:`_record_total_bound`. Keyed like every other layout entry, so what one traced step
# declares never reaches another one.
_total_bounds = Cache(128)


def _packing_cache_key(kind: str, raw: PackedRawTensor, device) -> Tuple[Any, ...]:
    """
    :param kind: metadata kind (part of the key)
    :param raw: the packing
    :param device: torch device (part of the key)
    :return: cache key for layout metadata of the packing.
        The dims go in directly (the Cache handles the value semantics, see above).
    """
    # packed_dim.dimension (the static buffer capacity)
    # distinguishes a bounded (over-allocated) packing from the exact one with the same orig layout
    # -- else their seq-id / block-mask caches collide.
    return (
        kind,
        raw.orig_dims,
        raw.packed_dim.dimension,
        raw.gap,
        raw.align,
        raw.layout_lens,  # keyed by identity (the Cache wraps tensors so, value-free)
        str(device),
    )


def _device_lens(raw: PackedRawTensor) -> Optional[Tensor]:
    """
    :return: the device-resident content seq-lens ([seqs] Tensor, one len per seq)
        if this packing is in the capture-safe device-lens regime, else None.
        The regime:
        static packed dim (an upper-bound buffer, see :func:`pack` total_bound),
        the seq lens live on the same device as the data,
        layout_lens either None or also device-resident,
        and the standard (seqs, frames) two-level packing.
        In this regime, the layout helpers recompute per call as pure device ops
        and skip the layout caches:
        async (no host sync),
        and CUDA-graph capture records the recompute,
        so one captured graph replays correctly across varying lengths (<= the bound).
    """
    # only a static packed dim is an upper-bound buffer (pack total_bound); dynamic = exact-sized
    if raw.packed_dim.dimension is None:
        return None
    if len(raw.orig_dims) != 2:
        return None
    last = raw.orig_dims[-1]
    lens = last.dyn_size_ext
    if lens is None or lens.raw_tensor is None:
        return None
    if lens.dims != (raw.orig_dims[0],):
        return None
    if raw.inner.raw_tensor is None:
        return None
    if raw.layout_lens is not None and raw.layout_lens.raw_tensor is None:
        return None
    dev = raw.inner.device
    # device None = the backend handles placement itself (base get_device):
    # the device conditions are assumed satisfied
    if dev is not None:
        if lens.device != dev:
            return None
        if raw.layout_lens is not None and raw.layout_lens.device != dev:
            return None
    return lens


def _seqs_over_raw_width(starts: Tensor, seqs_dim: Dim) -> Tuple[Tensor, Dim]:
    """
    :param starts: [seqs_dim], per-seq values of the buffer
    :param seqs_dim: the seqs dim, maybe dynamic, e.g. a batch dim with padding seqs up to its capacity
    :return: starts over a static dim of the raw width, i.e. one entry for every seq slot of the buffer
    """
    seqs_static = Dim(int(starts.raw_tensor.shape[0]), name="seqs_static")
    starts, _ = rf.replace_dim(starts, in_dim=seqs_dim, out_dim=seqs_static)
    return starts, seqs_static


def _dev_seq_local(template: PackedRawTensor) -> Tuple[Tensor, Tensor]:
    """
    Device-lens regime (see :func:`_device_lens`): for every buffer frame,
    the seq index and the local coordinate within the seq's slot,
    as pure device ops over the static bound buffer
    (no padded (seqs, max-frames) grid -- that grid's size would need a host read).

    :param template: the packing
    :return: (seq, local), both [packed_dim] (int); seq points into the seqs dim (sparse).
        Junk/gap frames get arbitrary in-range values, only meaningful on sequence frames.
    """
    seqs_dim = template.orig_dims[0]
    rows = rf.range_over_dim(template.packed_dim, device=template.inner.device)
    starts_rf, _ = _seq_starts_math(
        template.orig_dims,
        template.gap,
        template.align,
        layout_lens=template.layout_lens,
        device=template.inner.device,
    )
    if starts_rf is None:  # single seq
        seq = rf.zeros_like(rows)
        seq.sparse_dim = seqs_dim
        return seq, rows
    # search_sorted refuses a dynamic axis; here the buffer is sorted over its full raw width
    # (junk slots repeat the cumsum total)
    starts_static, seqs_static = _seqs_over_raw_width(starts_rf, seqs_dim)
    seq = rf.search_sorted(starts_static, rows, axis=seqs_static, side="right") - 1
    seq.sparse_dim = seqs_dim
    local = rows - rf.gather(starts_rf, indices=seq, axis=seqs_dim)
    return seq, local


class PackedRawTensor:
    """
    Raw-tensor wrapper marking packed storage.

    The wrapped :attr:`inner` is a normal RF :class:`Tensor` (of the inner backend)
    holding the packed data, dims = [packed_dim] + remaining (non-packed) dims.
    :attr:`orig_dims` are the dims packed into :attr:`packed_dim`, e.g. (batch, time);
    the seq lens live in the dyn dims dyn_size_ext as usual, nothing is duplicated here.
    """

    def __init__(
        self,
        *,
        inner: Tensor,
        packed_dim: Dim,
        orig_dims: Sequence[Dim],
        dims: Optional[Sequence[Dim]] = None,
        gap: int = 0,
        align: int = 1,
        layout_lens: Optional[Tensor] = None,
        content_bound: Optional[int] = None,
        unpadded: Optional[PackedRawTensor] = None,
    ):
        self.inner = inner
        self.packed_dim = packed_dim
        self.orig_dims = tuple(orig_dims)
        if dims is None:
            # canonical virtual order: packed dims first, then the remaining dims in inner order
            dims = self.orig_dims + tuple(d for d in inner.dims if d != packed_dim)
        # outer (virtual) dims order; can deviate from canonical after transpose (pure metadata)
        self.dims = tuple(dims)
        # align = per-seq footprint alignment: every seq occupies roundup(len + gap, align) frames,
        # so all seq starts are multiples of align -- required by strided ops (stride must divide align).
        # Convention: align should divide gap, then the layout params stay closed under stride division.
        # 1 = no alignment (the default layout).
        self.align = align
        # gap = extra frames between sequences in the packed buffer, uniform for all seqs.
        # Purpose (planned, packed conv/pool/pad): safety margin so a dense conv kernel
        # cannot mix sequences, and in-place space for pad -- e.g. gap >= dilation*(kernel-1).
        # Specified manually at pack() time for now (derive by hand for the model at hand).
        # Ops that need more gap than available must warn and fall back.
        # 0 = dense layout (the only layout produced so far).
        self.gap = gap
        # layout_lens = optional per-seq layout lens (dims like the seq lens, e.g. [batch]):
        # the footprint becomes roundup(layout_len + gap, align), layout_len >= content len,
        # decoupling the footprint from the content length per seq.
        # Produced by strided ops on mixed seq-len residuals (see _strided_out_wrapper),
        # where the out footprint old_footprint // stride is not a function of the out content length.
        # None = the footprint follows the content lens (the default closed form).
        self.layout_lens = layout_lens
        # content_bound = static upper bound on the packed CONTENT total (sum of seq lens),
        # carried under static tracing to derive re-layout buffer bounds ABSOLUTELY
        # (regap target = content_bound + capacity * (gap' + align' - 1), see _regap_total_bound):
        # the declared buffer bound mixes content room and layout slack, and deriving one
        # from the other is exactly what under-allocated buffers (shrink) or ratcheted them
        # (never-shrink). Unchanged by regap; divided by strides; grows with pad.
        # None = unknown (dynamic packings; regap bounds then fall back to conservative).
        self.content_bound = content_bound
        if content_bound is not None and self.orig_dims and rf.is_static_traceable():
            _record_total_bound(self.orig_dims[-1], content_bound)
        # unpadded = the packing a pad along the innermost packed dim started from:
        # a slice back to its spatial dim (the pad-then-slice of a shift) returns to that packing,
        # so the result shares the packed dim with the tensors before the pad.
        # None = not the result of such a pad.
        self.unpadded = unpadded

    def __repr__(self) -> str:
        # the asserts in pack()/regap() interpolate the raw tensor, and the layout is exactly
        # what one needs to see there; the default <object at 0x...> says nothing.
        parts = [
            f"packed_dim={self.packed_dim}",
            f"orig_dims={list(self.orig_dims)}",
            f"gap={self.gap}",
            f"align={self.align}",
        ]
        if self.layout_lens is not None:
            parts.append("layout_lens=set")
        if self.content_bound is not None:
            parts.append(f"content_bound={self.content_bound}")
        return f"<{type(self).__name__} {' '.join(parts)} inner={self.inner}>"

    @property
    def has_gap_frames(self) -> bool:
        """:return: whether the buffer has non-content frames (gap / alignment / footprint junk)"""
        return bool(self.gap) or self.align > 1 or self.layout_lens is not None

    @property
    def seq_lens(self) -> Tensor:
        """
        :return: frame count per sequence,
            over the packed dims except the innermost (e.g. [batch] for packing (batch, time))
        """
        last = self.orig_dims[-1]
        assert last.dyn_size_ext is not None, f"packed dim {last} needs dyn sizes"
        return last.dyn_size_ext

    def seq_starts(self, *, device: Optional[str] = None) -> Tuple[Tensor, Dim]:
        """
        :param device: where to put the starts;
            they derive from dim sizes, which live on the host,
            so a caller indexing data on the device must ask for it
        :return: (starts, seqs_dim):
            start offset of every sequence in the packed buffer,
            flattened row-major over the packed dims except the innermost (matching the packed layout),
            and the flat seqs dim.
            Dense layout: exclusive cumsum of the seq lens; the gap layout adds gap frames per preceding seq.
        """
        starts, seqs_dim = _seq_starts_math(self.orig_dims, self.gap, self.align, layout_lens=self.layout_lens)
        assert starts is not None, f"seq_starts: no outer packed dims in {self.orig_dims}"
        if device is not None:
            starts = rf.copy_to_device(starts, device)
        return starts, seqs_dim

    def cu_seqlens(self, *, device: Optional[str] = None) -> Tuple[Tensor, Dim]:
        """
        :return: (cu, cu_dim): cumulative sequence boundaries
            as used by varlen attention kernels (e.g. FlashAttention flash_attn_varlen_func):
            [seqs+1] int32, cu[i] = start of seq i, cu[-1] = total number of frames.
            Dense layout only (gap == 0), since the boundaries imply that seq i ends where seq i+1 starts.
        """
        assert self.gap == 0 and self.align == 1 and self.layout_lens is None, "cu_seqlens requires the dense layout"
        key = _packing_cache_key("cu_seqlens", self, device)
        hit = _layout_cache.get(key)
        if hit is not None:
            return hit
        starts, seqs_dim = self.seq_starts(device=device)
        if _device_lens(self) is not None:
            # the REAL content total (device scalar), NOT the bound.
            lens = self.orig_dims[-1].get_dyn_size_ext_for_device(self.inner.device)
            total = rf.cast(rf.reduce_sum(lens, axis=list(lens.dims)), starts.dtype)
        else:
            total = self.packed_dim.get_dim_value_tensor()
        if isinstance(total, Tensor):
            # the starts follow the seq lens (host side under the engine), the total follows the buffer
            # (a re-laid-out packing sizes its dim on the data device): bring both to one device
            total = rf.copy_to_device(rf.cast(total, starts.dtype), starts.device)
        else:
            # a static packed dim (e.g. built by the data pipeline) yields a python int, not a tensor
            total = rf.convert_to_tensor(total, dims=(), dtype=starts.dtype, device=starts.device)
        # one offset per seq slot of the buffer: a concat along a dynamic seqs dim would put the total after its size
        starts, seqs_dim = _seqs_over_raw_width(starts, seqs_dim)
        end_dim = Dim(1, name="cu_seqlens_end")
        cu, cu_dim = rf.concat((starts, seqs_dim), (rf.expand_dim(total, dim=end_dim), end_dim))
        cu = rf.cast(cu, "int32")
        _layout_cache.set(key, (cu, cu_dim))
        return cu, cu_dim

    @property
    def inner_backend(self):
        """:return: backend of the inner (packed data) tensor"""
        # noinspection PyProtectedMember
        return self.inner._raw_backend

    def same_packing(self, other: PackedRawTensor) -> bool:
        """:return: whether other uses the identical packing (shared packed dim)"""
        return (
            self.packed_dim == other.packed_dim
            and self.orig_dims == other.orig_dims
            and self.gap == other.gap
            and self.align == other.align
            # identity: all tensors of one lineage share the object (rewrap/regap propagate it)
            and self.layout_lens is other.layout_lens
        )

    def virtual_ndim(self) -> int:
        """:return: ndim of the virtual (unpacked) view, i.e. of the outer Tensor"""
        return len(self.dims)

    def virtual_dims(self, inner: Optional[Tensor] = None) -> Tuple[Dim, ...]:
        """:return: dims of the virtual (unpacked) view, for the given inner tensor (default: self.inner)"""
        if inner is None:
            inner = self.inner
        return tuple(self.orig_dims) + tuple(d for d in inner.dims if d != self.packed_dim)

    def rewrap(self, inner_out: Tensor, *, name: Optional[str] = None) -> Tensor:
        """
        :param inner_out: result of an op on :attr:`inner` which kept :attr:`packed_dim`
        :param name: name for the resulting outer Tensor
        :return: outer (virtual-dims) Tensor wrapping inner_out with the same packing relation
        """
        assert self.packed_dim in inner_out.dims
        opts = {}
        if inner_out.feature_dim is not None and inner_out.feature_dim != self.packed_dim:
            opts["feature_dim"] = inner_out.feature_dim
        # else: no explicit feature_dim, so the outer Tensor applies the usual default heuristic --
        # the inner tensor often loses the implicit feature dim (its heuristic fails without a batch dim),
        # while the virtual (unpacked) dims match what the padded op would produce.
        vdims = self.virtual_dims(inner_out)
        out = Tensor(
            name=name or inner_out.name,
            dims=vdims,
            dtype=inner_out.dtype,
            sparse_dim=inner_out.sparse_dim,
            **opts,
        )
        out.raw_tensor = PackedRawTensor(
            inner=inner_out,
            packed_dim=self.packed_dim,
            orig_dims=self.orig_dims,
            dims=vdims,
            gap=self.gap,
            align=self.align,
            layout_lens=self.layout_lens,
            content_bound=self.content_bound,
            unpadded=self.unpadded,
        )
        return out


def _raw(tensor: Tensor) -> PackedRawTensor:
    raw = tensor.raw_tensor
    assert isinstance(raw, PackedRawTensor)
    return raw


def _unpack_if_packed(x):
    if isinstance(x, Tensor) and isinstance(x.raw_tensor, PackedRawTensor):
        return unpack(x)
    return x


class _PackedStorage:
    """
    The backend-specific part of the :class:`TensorLayout` of a packed tensor:
    its packing, and the layout of the packed data
    """

    def __init__(self, raw: PackedRawTensor):
        self.packed_dim = raw.packed_dim
        self.orig_dims = raw.orig_dims
        self.gap = raw.gap
        self.align = raw.align
        self.layout_lens = raw.layout_lens
        self.content_bound = raw.content_bound
        self.inner = rf.get_tensor_layout(raw.inner)

    def __repr__(self):
        return f"_PackedStorage({self.orig_dims} -> {self.packed_dim}, gap={self.gap}, align={self.align})"

    def _key(self) -> Tuple[Any, ...]:
        # the packing as in PackedRawTensor.same_packing (layout lens by identity), and the layout of the packed data
        return self.packed_dim, self.orig_dims, self.gap, self.align, id(self.layout_lens), self.inner

    def __eq__(self, other):
        if isinstance(other, _PackedStorage):
            return self._key() == other._key()
        return False

    def __hash__(self):
        return hash(self._key())

    def storage_dims(self, dims: Sequence[Dim]) -> Optional[List[Dim]]:
        """
        :return: storage dims of a new tensor over ``dims`` with this packing,
            or None if ``dims`` do not cover the packed dims (then it is plain)
        """
        if not set(self.orig_dims).issubset(dims):
            return None
        return [self.packed_dim] + [d for d in dims if d not in self.orig_dims]

    def rewrap(self, inner_out: Tensor, *, name: str) -> Tensor:
        """
        :param inner_out: over the packed dim
        :param name: of the result
        :return: tensor with this packing over ``inner_out``
        """
        helper = PackedRawTensor(
            inner=inner_out,
            packed_dim=self.packed_dim,
            orig_dims=self.orig_dims,
            gap=self.gap,
            align=self.align,
            layout_lens=self.layout_lens,
            content_bound=self.content_bound,
        )
        return helper.rewrap(inner_out, name=name)


_warned_fallback_ops: Set[str] = set()

# Which attention implementation actually ran, by call count.
# Diagnosis / benchmarking: e.g. a silent fall-through from the direct-flash path
# to eager NJT is functionally correct but 10-20x slower per call,
# and NOT visible via _warned_fallback_ops (both are "fast paths") --
# it once went unnoticed exactly that way.
# Keys: "flash", "njt_compiled", "njt_eager", "flex_doc", "rel_pos_flex".
attention_path_counts: Dict[str, int] = {}


def _count_attention_path(name: str):
    attention_path_counts[name] = attention_path_counts.get(name, 0) + 1


def set_allowed_fallbacks(ops: Optional[Union[bool, Sequence[str]]]) -> None:
    """
    :param ops: which packed HARD fallbacks (unpack/dense re-layouts, see :func:`_warn_fallback_once`)
        are allowed: True = all (warning only, the previous default), a collection of op names,
        False = none (any hard fallback raises), None = read ``packed_fallback_allowed`` from the config.
        Default (None + no config entry): none allowed -- a hard fallback raises,
        so it can never be used accidentally.
    """
    global _allowed_fallback_ops
    _allowed_fallback_ops = ops if isinstance(ops, bool) or ops is None else set(ops)


_allowed_fallback_ops = None  # None = read the config lazily, see set_allowed_fallbacks


def _fallback_allowed(op_name: str) -> bool:
    allowed = _allowed_fallback_ops
    if allowed is None:
        from returnn.config import get_global_config

        config = get_global_config(raise_exception=False)
        opt = config.typed_value("packed_fallback_allowed", None) if config else None
        allowed = opt if isinstance(opt, bool) else set(opt) if opt else False
    if isinstance(allowed, bool):
        return allowed
    return op_name in allowed


def _warn_fallback_once(
    op_name: str,
    reason: str,
    *,
    action: str = "using slow unpack -> op -> repack fallback",
    hard: bool = True,
    is_regap: bool = False,
) -> None:
    """
    Print a warning on the first fallback / slow path per op, so these are visible.
    Hard fallbacks (unpack / dense re-layout, the expensive ones) additionally require
    explicit allowance (see :func:`set_allowed_fallbacks`), else they raise:
    a fallback silently eating the packed-backend gains must be a deliberate choice.
    """
    if hard and not _fallback_allowed(op_name):
        raise Exception(
            f"PackedBackend: op {op_name!r}: {reason}; the fallback ({action}) is NOT allowed by default."
            f" Fix the op usage to stay packed, or allow it explicitly:"
            f" config `packed_fallback_allowed = [{op_name!r}]`"
            f" (or returnn.frontend._packed_backend.set_allowed_fallbacks)."
        )
    if is_regap and not _warn_regap_enabled():
        # Auto re-layout keeps the op packed and usually costs nothing measurable.
        return
    if op_name in _warned_fallback_ops:
        return
    _warned_fallback_ops.add(op_name)
    print(f"PackedBackend warning: op {op_name!r}: {reason}, {action}. (Only warned once per op.)")


def _warn_regap_enabled() -> bool:
    """
    :return: whether to warn about soft re-layouts (regap / realign) that keep the op packed.

    Config option ``rf_packed_warn_regap``, default False.
    Hard fallbacks (unpack -> op -> repack) are unaffected: those always warn and, unless
    explicitly allowed, raise.
    """
    from returnn.config import get_global_config

    config = get_global_config(raise_exception=False)
    if config:
        if "rf_packed_warn_regap" in config.typed_dict:
            value = config.typed_dict["rf_packed_warn_regap"]
            assert value is None or isinstance(value, bool)
            if value is not None:
                return value
        elif "rf_packed_warn_regap" in config.dict:
            value = config.bool("rf_packed_warn_regap", None)
            if value is not None:
                return value
    return False


def _att_fast_paths_enabled(op_name: str) -> bool:
    """
    :param op_name: "rel_pos_self_attention", "chunked_rel_pos_self_attention"
        or "scaled_dot_product_attention"
    :return: whether this op's packed fast paths (Triton rel-pos, flash varlen, flex, NJT, per-seq)
        may be used.

    Config option ``rf_packed_att_fast_paths``, default True:
    True = all ops use their fast paths, False = none,
    or a collection of op names = only those ops use their fast paths.
    An op without its fast paths takes the unpack -> padded op -> repack fallback
    (which must then be allowed, see ``packed_fallback_allowed``):
    exact padded attention numerics while everything else stays packed.
    A diagnostic switch, e.g. to bisect a training difference down to one attention kernel.
    """
    from returnn.config import get_global_config

    config = get_global_config(raise_exception=False)
    if config:
        if "rf_packed_att_fast_paths" in config.typed_dict:
            value = config.typed_dict["rf_packed_att_fast_paths"]
            assert value is None or isinstance(value, (bool, list, tuple, set))
            if isinstance(value, (list, tuple, set)):
                return op_name in value
            if value is not None:
                return value
        elif "rf_packed_att_fast_paths" in config.dict:
            value = config.bool("rf_packed_att_fast_paths", None)
            if value is not None:
                return value
    return True


def _add_dim_with_size_deps(dims: Set[Dim], d: Dim):
    """add d and the dims its seq lens depend on (conservative: those matter for masking)"""
    dims.add(d)
    if d.dyn_size_ext is not None:
        dims.update(d.dyn_size_ext.dims)


def _collect_referenced_dims(*values, tensors: bool = True) -> Set[Dim]:
    """
    :param values: the call args
    :param tensors: whether the dims of the non-packed Tensor args count as well.
        False gives only the dims the call names itself, i.e. the dims the op acts along.
    :return: all Dims referenced by the given call args:
        explicit Dim args, and the dims of all non-packed Tensor args
        (packed Tensor args are excluded -- their packed dims are only storage, not a reference).
        For each dim, the dims its seq lens depend on are included as well
        (conservative: an op masking over such a dim needs the packed structure,
        e.g. softmax over the attention hist dim whose lens depend on batch).
    """
    dims = set()
    for v in values:
        if isinstance(v, Dim):
            _add_dim_with_size_deps(dims, v)
        elif isinstance(v, Tensor):
            if tensors and not isinstance(v.raw_tensor, PackedRawTensor):
                for d in v.dims:
                    _add_dim_with_size_deps(dims, d)
        elif isinstance(v, (list, tuple)):
            dims.update(_collect_referenced_dims(*v, tensors=tensors))
        elif isinstance(v, dict):
            dims.update(_collect_referenced_dims(*v.values(), tensors=tensors))
    return dims


def _dim_refs_packed(d: Dim, template: PackedRawTensor) -> bool:
    """:return: whether d is a packed dim, or its seq lens depend on one (so masking over d needs the structure)"""
    if d in template.orig_dims or d == template.packed_dim:
        return True
    if d.dyn_size_ext is not None and set(d.dyn_size_ext.dims) & set(template.orig_dims):
        return True
    return False


def _rewrap_result(out, template: PackedRawTensor):
    """rewrap Tensor results which kept the packed dim; pass through everything else (Dims, tuples, ...)"""
    if isinstance(out, Tensor):
        return template.rewrap(out) if template.packed_dim in out.dims else out
    if isinstance(out, tuple):
        return tuple(_rewrap_result(x, template) for x in out)
    return out


def _map_packed_to_inner(x):
    if isinstance(x, Tensor) and isinstance(x.raw_tensor, PackedRawTensor):
        return x.raw_tensor.inner
    if isinstance(x, (list, tuple)):
        return type(x)(_map_packed_to_inner(v) for v in x)
    return x


def _dim_derivation_bases(d: Dim) -> Set[Dim]:
    """:return: all dims that d is derived from via dim math (e.g. ceildiv, add), recursively, incl. d"""
    bases = set()
    stack = [d]
    while stack:
        x = stack.pop()
        if x in bases:
            continue
        bases.add(x)
        op = getattr(x, "derived_from_op", None)
        if op is not None:
            stack.extend(op.inputs)
        same_as = getattr(x, "same_as", None)
        if same_as is not None:
            stack.append(same_as)
    return bases


def _repack_result(out, template: PackedRawTensor, *, replacements: Optional[dict] = None):
    """
    Repack an unpack-fallback result in the same format/order as the template packing.

    If all packed dims are still present, the result shares the template's packed dim.
    If some packed dim was replaced (e.g. the subsampled time dim of a strided conv),
    the result is packed over the replacement (in the same order), with a new packed dim.
    Replacements come from the op itself where available
    (e.g. conv/pool in_spatial_dims -> returned out_spatial_dims, passed in as `replacements`),
    otherwise from the exact dim-math derivation (a result dim derived from the missing dim,
    e.g. time+1 from pad). Only an unambiguous derivation is trusted --
    a merely related dim (common ancestor) is NOT enough,
    since e.g. attention kv or rel-pos window dims also descend from time but mean something else.
    If the new packing cannot be inferred, the result stays padded.

    :param out: result of the padded op (Tensor, or tuple containing Tensors)
    :param template: the packing of the packed inputs
    :param replacements: explicit dim replacements from the op (in dim -> out dim)
    """
    if isinstance(out, tuple):
        return tuple(_repack_result(x, template, replacements=replacements) for x in out)
    if not isinstance(out, Tensor):
        return out
    missing = [d for d in template.orig_dims if d not in out.dims]
    if not missing:
        if template.layout_lens is not None:
            # into the packing of the template with its per-seq layout lens
            return _pack_plain_like(out, template)
        return pack(out, dims=template.orig_dims, out_dim=template.packed_dim, gap=template.gap, align=template.align)
    resolved = {}
    for m in missing:
        if replacements and m in replacements and replacements[m] in out.dims:
            resolved[m] = replacements[m]
            continue
        candidates = [
            d
            for d in out.dims
            if d not in template.orig_dims and d.dyn_size_ext is not None and m in _dim_derivation_bases(d)
        ]
        if not candidates:
            # nothing in the result derives from the packed dim:
            # the op reduced over it (e.g. ctc_loss -> [B] per-seq losses).
            # There is no packing to restore.
            return out
        if len(candidates) > 1:
            # ambiguous derivation; stays padded
            _warn_fallback_once(
                f"repack:{m.name}", f"result {out} has {len(candidates)} replacement candidates for packed dim {m}"
            )
            return out
        resolved[m] = candidates[0]
    dims = tuple(resolved.get(d, d) for d in template.orig_dims)
    return pack(out, dims=dims, gap=template.gap, align=template.align)


def _set_feature_dim_like_binop(out: Tensor, a, b):
    """
    Propagate feature_dim from the outer binop operands, like the padded path does
    (see _utils.res_feature_dim) --
    the operands' feature marking often lives only on the outer tensor
    (e.g. rf.Linear sets it on the matmul result before adding the bias),
    so rebuilding the outer from the inner would lose it.
    """
    if out.feature_dim is not None:
        return
    a_fd = a.feature_dim if isinstance(a, Tensor) else None
    b_fd = b.feature_dim if isinstance(b, Tensor) else None
    fd = None
    if a_fd and not b_fd:
        fd = a_fd
    elif b_fd and not a_fd:
        fd = b_fd
    elif a_fd and b_fd and a_fd == b_fd:
        fd = a_fd
    if fd is not None and fd in out.dims:
        out.feature_dim = fd


def _same_seq_lens(a: Dim, b: Dim) -> bool:
    """:return: whether a and b have identical seq lens (so packing over one is packing over the other)"""
    if a.dyn_size_ext is None and b.dyn_size_ext is None:
        return a.dimension == b.dimension
    if a.dyn_size_ext is None or b.dyn_size_ext is None:
        return False
    if a.dyn_size_ext is b.dyn_size_ext:
        return True
    if a.dyn_size_ext.dims != b.dyn_size_ext.dims:
        return False
    if a.dyn_size_ext.raw_tensor is b.dyn_size_ext.raw_tensor:
        return True
    if rf.is_static_traceable():
        # no value reads under static tracing (would bake the comparison / fail on fake tensors):
        # only identity of the size tensors (above) proves equality here
        return False
    a_sizes = a.get_dyn_size_ext_for_device("cpu")
    b_sizes = b.get_dyn_size_ext_for_device("cpu")
    return bool(rf.reduce_all(a_sizes == b_sizes, axis=list(a_sizes.dims)).raw_tensor)


def _seq_footprints(
    orig_dims: Sequence[Dim],
    gap: int,
    align: int,
    *,
    layout_lens: Optional[Tensor] = None,
    device: Optional[str] = None,
) -> Tuple[Optional[Tensor], Optional[Dim]]:
    """
    :param orig_dims:
    :param gap:
    :param align:
    :param layout_lens:
    :param device: target device of the result (the lens (small) get moved there)
    :return: (footprints, seqs_dim): frames occupied per sequence in the packed buffer,
        roundup(len + gap, align) with len = layout_lens (if given) or the content lens,
        flat row-major over the outer packed dims.
        (None, None) if there are no outer packed dims.
    """
    others = tuple(orig_dims[:-1])
    if not others:
        return None, None
    if layout_lens is not None:
        lens = layout_lens
        if device is not None and lens.device != device:
            lens = rf.copy_to_device(lens, device)
    else:
        last = orig_dims[-1]
        assert last.dyn_size_ext is not None, f"packed dim {last} needs dyn sizes"
        lens = last.get_dyn_size_ext_for_device(device) if device is not None else last.dyn_size_ext
    for d in others:
        if d not in lens.dims:
            lens = rf.expand_dim(lens, dim=d)
    if len(others) > 1:
        lens, seqs_dim = rf.merge_dims(lens, dims=others)
    else:
        (seqs_dim,) = others
    footprints = lens + gap
    if align > 1:
        footprints = (footprints + (align - 1)) // align * align
    return footprints, seqs_dim


def _seq_starts_math(
    orig_dims: Sequence[Dim],
    gap: int,
    align: int,
    *,
    layout_lens: Optional[Tensor] = None,
    device: Optional[str] = None,
) -> Tuple[Optional[Tensor], Optional[Dim]]:
    """
    :param orig_dims:
    :param gap:
    :param align:
    :param layout_lens:
    :param device: target device of the result, see :func:`_seq_footprints`
    :return: (starts, seqs_dim): see :func:`PackedRawTensor.seq_starts`:
        exclusive cumsum of the seq footprints.
        (None, None) if there are no outer packed dims (a single sequence; starts trivially at 0).
    """
    footprints, seqs_dim = _seq_footprints(orig_dims, gap, align, layout_lens=layout_lens, device=device)
    if footprints is None:
        return None, None
    cum = rf.cumsum(footprints, spatial_dim=seqs_dim)
    return cum - footprints, seqs_dim


def _padded_positions(
    orig_dims: Sequence[Dim],
    gap: int,
    align: int,
    *,
    layout_lens: Optional[Tensor] = None,
    device: Optional[str] = None,
) -> Tensor:
    """
    :param orig_dims:
    :param gap:
    :param align:
    :param layout_lens:
    :param device: target device of the result (default: the RF default device);
        only the per-seq starts (small) get moved there, never the full grid
    :return: [orig_dims...] (int): for every frame of the padded grid,
        its position in the packed buffer (only meaningful on the non-padded frames).
    """
    pos = rf.range_over_dim(orig_dims[-1], device=device)
    starts, seqs_dim = _seq_starts_math(orig_dims, gap, align, layout_lens=layout_lens, device=device)
    if starts is not None:
        others = tuple(orig_dims[:-1])
        if len(others) > 1:
            starts = rf.split_dims(starts, axis=seqs_dim, dims=others)
        if starts.device != pos.device:
            # starts derive from the dyn sizes (often cpu), pos is on the target device
            starts = rf.copy_to_device(starts, pos.device)
        pos = rf.combine_bc(starts, "add", pos)  # cross-dim (seqs x frames) broadcast
    return pos


def _clamped_padded_positions(
    orig_dims: Sequence[Dim],
    gap: int,
    align: int,
    *,
    out_dim: Dim,
    layout_lens: Optional[Tensor] = None,
    device: Optional[str] = None,
) -> Tensor:
    """
    :return: :func:`_padded_positions`, clamped into the out_dim buffer.
        Padding frames (padded grid beyond a seq len) can overshoot the buffer
        when the within-batch length spread exceeds the gap
        (e.g. length-descending laplace batches), or for tight packings.
        They are masked out of the scatter, so clamping keeps them in-bounds without effect.
    """
    pos = _padded_positions(orig_dims, gap, align, layout_lens=layout_lens, device=device)
    total = out_dim.get_dim_value_tensor()
    if isinstance(total, Tensor):
        # dyn sizes live on cpu; move to the coords device so the clamp does not mix devices
        total = rf.copy_to_device(rf.cast(total, pos.dtype), pos.device)
    return rf.minimum(pos, total - 1)


def _packed_total(orig_dims: Sequence[Dim], gap: int, align: int, *, layout_lens: Optional[Tensor] = None) -> Tensor:
    """:return: scalar (int32): total number of frames in the packed buffer (sum of footprints)"""
    footprints, _ = _seq_footprints(orig_dims, gap, align, layout_lens=layout_lens)
    if footprints is None:
        last = orig_dims[-1]
        assert last.dyn_size_ext is not None
        return rf.cast(last.dyn_size_ext, "int32")
    return rf.cast(rf.reduce_sum(footprints, axis=list(footprints.dims)), "int32")


def _capacity_n(orig_dims: Sequence[Dim]) -> Optional[int]:
    """:return: static product of the outer packed dims' sizes/capacities, None if unknown"""
    n = 1
    for d in orig_dims[:-1]:
        c = d.capacity if d.dimension is None else d.dimension
        if c is None:
            return None
        n *= c
    return n


def _content_bound_strided(raw: PackedRawTensor, st: int) -> Optional[int]:
    """
    :return: content bound of a stride-st output packing.
        Per seq the content maps len -> ceildiv(len - span, st) <= len/st + 1,
        so the sum is bounded by ceildiv(content_bound, st) + capacity.
    """
    if raw.content_bound is None or st == 1:
        return raw.content_bound
    n = _capacity_n(raw.orig_dims)
    if n is None:
        return None
    return -(-raw.content_bound // st) + n


def _regap_total_bound(raw: PackedRawTensor, gap: int, align: int) -> int:
    """
    :return: static packed-buffer bound for a re-layout of ``raw`` to the given gap/align

    Primary derivation: ABSOLUTE, from the carried content bound (see PackedRawTensor.content_bound):
    each seq occupies at most len + gap + align - 1 frames, so
    content_bound + capacity * (gap + align - 1) always suffices -- for growing AND shrinking,
    with exact gap -> 0 -> gap round trips (no ratchet, no under-allocation).
    The content bound is a property of the packing, so two tensors of the same packing
    always derive the SAME bound -- which ops rely on when they combine them.

    Fallback (no content bound carried): conservative, derived from the DECLARED buffer bound.
    Its decomposition into content room and layout slack is unknown, so a shrink must not
    subtract anything (a bound sized without capacity*gap slack -- e.g. a measured bound --
    would then under-allocate -> out-of-bounds scatter, a corrupted CUDA context).
    Deriving from the per-seq capacities instead would put every seq at its full length
    simultaneously, which the batch size already rules out
    (loq: 200 * 19.5s = 3900s of audio in a batch that holds 1000s).
    """
    n_seqs = _capacity_n(raw.orig_dims)
    assert n_seqs is not None, f"regap: packed dims {raw.orig_dims[:-1]} need a static size or capacity"
    if raw.content_bound is not None:
        return raw.content_bound + n_seqs * (gap + align - 1)
    cur_bound = raw.packed_dim.dimension
    assert cur_bound is not None, (
        f"regap: static traceable (rf.is_static_traceable) requires a static packed dim (pack total_bound), got {raw}"
    )
    if align != raw.align:
        # a new alignment shifts every per-seq footprint, so the signed delta below does not apply.
        # cur_bound >= sum(len), and each seq then needs at most len + gap + align.
        return cur_bound + n_seqs * (gap + align)
    # per seq, ceil((len + gap)/align) - ceil((len + raw.gap)/align) <= ceil((gap - raw.gap)/align).
    grow = -(-(gap - raw.gap) // align) * align
    if grow < 0:
        return cur_bound  # shrink: unknown decomposition, see the docstring
    return cur_bound + n_seqs * grow


def _frame_coords(template: PackedRawTensor, d: Dim) -> Tensor:
    """
    :param template: the packing
    :param d: one of the template's packed dims
    :return: [packed_dim] (int): for every packed frame, its coordinate in d
        (gap frames get 0 -- only meaningful on sequence frames).
        Cheap: only an int grid over the packed dims is scattered, no feature-sized data.
    """
    dev_lens = _device_lens(template)
    if dev_lens is not None:
        # device-lens regime (see _device_lens): pure device ops, capture-safe.
        # Cached in the layout cache (device dims key by identity, and under static traceable
        # entries are scoped to the step, see returnn.frontend._cache).
        # Directly over the static bound buffer, no padded (seqs, max-frames) grid.
        # Junk/gap frames get an arbitrary in-bounds coord (clamped into the seq),
        # only meaningful on sequence frames -- like the cached variant (0 there).
        key = _packing_cache_key("frame_coords_dev", template, template.inner.device) + (
            template.packed_dim,
            template.orig_dims.index(d),
        )
        hit = _layout_cache.get(key)
        if hit is not None:
            return hit
        seq, local = _dev_seq_local(template)
        if d == template.orig_dims[-1]:
            lens_at = rf.gather(dev_lens, indices=seq, axis=template.orig_dims[0])
            coord = rf.minimum(rf.relu(local), rf.relu(lens_at - 1))
        else:
            coord = seq
        out = rf.cast(coord, "int32")
        out.sparse_dim = d
        _layout_cache.set(key, out)
        return out
    # The result is Tensor over template.packed_dim,
    # so the key must include that dim (the Cache remaps it on equal-valued hits).
    # The full layout must be in the key too:
    # e.g. the packed pad changes (orig_dims, gap) but keeps the packed dim.
    key = (
        "frame_coords",
        template.packed_dim,
        template.orig_dims,
        template.gap,
        template.align,
        template.layout_lens,
        template.orig_dims.index(d),
        str(template.inner.device),
    )
    hit = _layout_cache.get(key)
    if hit is not None:
        return hit
    grid = rf.range_over_dim(d, device=template.inner.device)
    for o in template.orig_dims:
        if o not in grid.dims:
            grid = rf.expand_dim(grid, dim=o)  # broadcast view, ints only
    pos = _clamped_padded_positions(
        template.orig_dims,
        template.gap,
        template.align,
        out_dim=template.packed_dim,
        layout_lens=template.layout_lens,
        device=template.inner.device,
    )
    out = rf.scatter(
        grid, indices=pos, indices_dim=list(template.orig_dims), out_dim=template.packed_dim, use_mask=True
    )
    _layout_cache.set(key, out)
    return out


def _has_junk_rows(template: PackedRawTensor) -> bool:
    """
    :param template: a packing
    :return: whether the buffer can hold rows which belong to no sequence,
        gap frames or the unused tail of a bound-sized buffer, exactly when :func:`_frame_mask` is not None
    """
    return template.has_gap_frames or template.packed_dim.dimension is not None or template.packed_dim.need_masking()


def _frame_mask(template: PackedRawTensor) -> Optional[Tensor]:
    """
    :return: [packed_dim] (bool): True on sequence frames, False on gap frames.
        None for the dense exact-sized layout (all frames are sequence frames).
        NOT None for a STATIC packed dim: that is an upper-bound buffer
        (see :func:`pack` total_bound; need_masking would say no masking for it),
        so even a dense (gap-0) layout has a junk tail beyond the content.
        For a dynamic packed dim, need_masking decides
        (incl. the static-traceable rule, e.g. strided-path packed dims).
        Note the gap frames are always part of the packed dim's extent,
        so has_gap_frames cannot be folded into the dim either.
    """
    # static packed dim = upper-bound buffer with junk tail, which need_masking on the dim cannot see
    if not _has_junk_rows(template):
        return None
    dev_lens = _device_lens(template)
    if dev_lens is not None:
        # device-lens regime (see _device_lens): pure device ops, capture-safe.
        # Cached in the layout cache, see :func:`_frame_coords`.
        # Directly over the static bound buffer (search_sorted on the in-graph starts),
        # no padded (seqs, max-frames) grid -- that grid's size would need a host read.
        key = _packing_cache_key("frame_mask_dev", template, template.inner.device) + (template.packed_dim,)
        hit = _layout_cache.get(key)
        if hit is not None:
            return hit
        seq, local = _dev_seq_local(template)
        out = local < rf.gather(dev_lens, indices=seq, axis=template.orig_dims[0])
        _layout_cache.set(key, out)
        return out
    # full layout in the key, see _frame_coords
    key = (
        "frame_mask",
        template.packed_dim,
        template.orig_dims,
        template.gap,
        template.align,
        template.layout_lens,
        str(template.inner.device),
    )
    hit = _layout_cache.get(key)
    if hit is not None:
        return hit
    if len(template.orig_dims) == 1:
        rows = rf.range_over_dim(template.packed_dim, device=template.inner.device)
        n_content = template.orig_dims[0].get_size_tensor(device=template.inner.device)
        out = rf.compare_bc(rows, "<", rf.cast(n_content, rows.dtype))
        _layout_cache.set(key, out)
        return out
    ones = rf.cast(rf.sequence_mask(list(template.orig_dims), device=template.inner.device), "int32")
    pos = _clamped_padded_positions(
        template.orig_dims,
        template.gap,
        template.align,
        out_dim=template.packed_dim,
        layout_lens=template.layout_lens,
        device=template.inner.device,
    )
    counts = rf.scatter(
        ones, indices=pos, indices_dim=list(template.orig_dims), out_dim=template.packed_dim, use_mask=True
    )
    out = counts > 0
    _layout_cache.set(key, out)
    return out


def _frame_seq_bounds(template: PackedRawTensor) -> Tuple[Tensor, Tensor]:
    """
    :param template: a packing over (seqs, frames)
    :return: (lo, hi), both [packed_dim] (int32): for every packed frame the first frame
        and the end frame (exclusive) of the content of its sequence in the buffer,
        both 0 for a frame outside every sequence. Cached in the layout cache, see :func:`_frame_coords`.
    """
    seqs_dim, _ = template.orig_dims
    device = template.inner.device
    key = _packing_cache_key("frame_seq_bounds", template, device) + (template.packed_dim,)
    hit = _layout_cache.get(key)
    if hit is not None:
        return hit
    seq = _frame_coords(template, seqs_dim)
    starts, _ = _seq_starts_math(
        template.orig_dims, template.gap, template.align, layout_lens=template.layout_lens, device=device
    )
    lens, _ = _seq_footprints(template.orig_dims, 0, 1, device=device)
    lo = rf.gather(starts, indices=seq, axis=seqs_dim)
    hi = lo + rf.gather(lens, indices=seq, axis=seqs_dim)
    mask = _frame_mask(template)
    if mask is not None:
        lo, hi = rf.where(mask, lo, 0), rf.where(mask, hi, 0)
    out = rf.cast(lo, "int32"), rf.cast(hi, "int32")
    _layout_cache.set(key, out)
    return out


# noinspection PyShadowingBuiltins
def _torch_depthwise_conv_same(
    source: Tensor, *, in_dim: Dim, out_dim: Dim, filter: Tensor, filter_size: Dim, bias: Optional[Tensor]
) -> Optional[Tensor]:
    """
    Packed depthwise 1-D conv with padding "same" over the frames, stride 1, no dilation, on CUDA,
    with the taps masked by the sequence of every frame (see :func:`_frame_seq_bounds`):
    any layout as-is, the frames outside every sequence get zeros.
    None if not applicable, then the gap path of :func:`PackedBackend.conv` runs.
    """
    raw = source.raw_tensor
    if len(raw.orig_dims) != 2 or is_packed(filter) or (bias is not None and is_packed(bias)):
        return None
    if raw.inner_backend.name != "torch" or not str(raw.inner.device).startswith("cuda"):
        return None
    # noinspection PyProtectedMember
    from returnn.torch.frontend._backend import _conv_depthwise_1d_triton

    row_lo, row_hi = _frame_seq_bounds(raw)
    filter_in_dim = in_dim if in_dim.dimension == 1 else in_dim // in_dim.dimension
    out_inner = _conv_depthwise_1d_triton(
        raw.inner,
        in_dim=in_dim,
        out_dim=out_dim,
        in_spatial_dim=raw.packed_dim,
        out_spatial_dim=raw.packed_dim,
        filter=filter.copy_transpose((out_dim, filter_in_dim, filter_size)),
        padding="same",
        bias=bias,
        row_lo=row_lo,
        row_hi=row_hi,
    )
    if out_inner is None:
        return None
    return raw.rewrap(out_inner, name="conv")


def _pack_like(x: Tensor, template: PackedRawTensor) -> Tensor:
    """
    :param x: plain (non-packed) tensor over (some of) the packed dims
        (e.g. a seq mask over (batch, time), or a positional encoding over (time,) only)
    :param template: packing to follow
    :return: inner (packed-storage) tensor for x with the template's packing
    """
    in_dims = [d for d in template.orig_dims if d in x.dims]
    assert in_dims
    # noinspection PyProtectedMember
    raw_shape = x._raw_backend.get_shape_tuple_raw(x.raw_tensor)
    if any(isinstance(raw_shape[x.dims.index(d)], int) and raw_shape[x.dims.index(d)] == 0 for d in in_dims):
        # no sequence frames, but the template can still have junk rows, which a gather from nothing cannot serve
        out_dims = [template.packed_dim if d == in_dims[0] else d for d in x.dims if d not in in_dims[1:]]
        feature_dim = x.feature_dim if x.feature_dim in out_dims else None
        out = rf.zeros(out_dims, dtype=x.dtype, sparse_dim=x.sparse_dim, feature_dim=feature_dim, device=x.device)
        if rf.is_float_dtype(x.dtype):
            out = out + rf.reduce_sum(x, axis=in_dims, use_mask=False)  # zero, keeps the gradient path to x
            out.feature_dim = feature_dim
        return out
    # Gather via per-frame coordinates instead of broadcast + pack:
    # avoids materializing the full broadcast tensor
    # (e.g. a pos enc [time, feat] would blow up to [batch, time, feat] first).
    if len(in_dims) == 1:
        return rf.gather(x, indices=_frame_coords(template, in_dims[0]), axis=in_dims[0])
    x_flat, flat_dim = rf.merge_dims(x, dims=in_dims)
    idx = None
    for d in in_dims:
        coords = _frame_coords(template, d)
        if idx is not None:
            # stride from x's BACKED raw shape (no get_dim_value host read):
            # it must match the actual flat buffer layout,
            # and under CUDA-graph capture a dyn-size read would sync / go stale on replay.
            # get_shape_tuple_raw: an int where statically known (torch: always),
            # else a graph-side scalar (TF graph mode; also fine: stays in-graph, no host read).
            # noinspection PyProtectedMember
            stride = x._raw_backend.get_shape_tuple_raw(x.raw_tensor)[x.dims.index(d)]
            idx = idx * stride + coords
        else:
            idx = coords
    return rf.gather(x_flat, indices=idx, axis=flat_dim)


# Ops that reinterpret the raw buffer across their axes (flatten-reshape tricks, dim merging):
# after such an op involving a packed dim, that dim no longer indexes sequence frames,
# so the result must NOT be repacked over it
# (e.g. the rel-pos-encoding shift trick reshapes (T, 2T) -> (2T, T);
# repacking in between would zero-fill entries which still belong to valid frames).
# The result stays padded until an op with frame semantics combines it with a packed tensor again.
_NO_REPACK_OPS = {"merge_dims", "reshape", "split_dims"}

# Ops whose inner path implicitly reduces over the packed dim (statistics over "everything"):
# valid on the dense layout (packed = exactly the real frames), but not with gap frames.
_DENSE_ONLY_INNER_OPS = {"batch_norm"}


def _stats_active(name: str, kwargs) -> bool:
    """
    :param name: op from :data:`_DENSE_ONLY_INNER_OPS`
    :param kwargs: the call kwargs
    :return: whether the op will actually compute statistics over the packed dim in this call.
        E.g. batch_norm in eval mode with running stats is purely elementwise,
        then gap frames are harmless and the inner path is fine even on a gapped layout.
    """
    if name == "batch_norm":
        # mirrors the `training` condition in the torch backend batch_norm
        train_flag = rf.get_run_ctx().is_train_flag_enabled(func=rf.BatchNorm.__call__)
        return train_flag is not False or kwargs.get("running_mean") is None
    return True


def _segment_softmax(tensor: Tensor, *, axis: Dim, log: bool) -> Optional[Tensor]:
    """
    (log_)softmax over a packed dim, directly on the packed data -- no masking needed
    (padded frames do not exist in packed storage).

    A packed frame belongs to the segment given by its coordinates in the *other* packed dims
    (e.g. softmax over time with packing (batch, time): segment = batch entry).
    Implemented with generic RF ops: :func:`rf.scatter` mode "logsumexp" + :func:`rf.gather` --
    inner-backend-agnostic, no contiguity requirement on the segments,
    so this stays correct for future layout variants (e.g. gap padding for packed conv).

    :param tensor: packed, axis in orig_dims
    :param axis: packed dim to normalize over
    :param log: log_softmax instead of softmax
    """
    raw = _raw(tensor)
    inner = raw.inner
    other_packed = [d for d in raw.orig_dims if d != axis]
    if not other_packed:
        content = inner
        if _has_junk_rows(raw):
            content = rf.where(_frame_mask(raw), inner, float("-inf"))
        lse = rf.reduce_logsumexp(content, axis=raw.packed_dim, use_mask=False)
        out_inner = inner - lse
    else:
        # gap frames (if any) go to the dump segment and only affect other gap frames
        seg, scatter_dim, _ = _segment_index(raw, other_packed)
        lse = rf.scatter(
            inner, indices=seg, indices_dim=raw.packed_dim, mode="logsumexp", out_dim=scatter_dim, use_mask=False
        )
        out_inner = inner - rf.gather(lse, indices=seg, axis=scatter_dim)
    if not log:
        out_inner = rf.exp(out_inner)
    return raw.rewrap(out_inner, name="log_softmax" if log else "softmax")


def _segment_index(template: PackedRawTensor, seg_dims: Sequence[Dim]) -> Tuple[Tensor, Dim, Dim]:
    """
    :param template: the packing
    :param seg_dims: (some of) the template's packed dims defining the segments
    :return: (seg, scatter_dim, valid_dim): for every packed frame, its flat index over seg_dims
        (row-major, matching the merged-dims layout);
        the dim to scatter into; and the dim holding the valid segments.
        Dense layout: scatter_dim == valid_dim (the merged seg_dims).
        Gapped layout: gap frames are routed to an extra dump segment
        (scatter_dim = valid_dim + 1), so any segment reduction stays correct;
        slice the dump segment off (or simply never gather it).
    """
    if _device_lens(template) is None:
        # full layout in the key, see _frame_coords
        key = (
            "segment_index",
            template.packed_dim,
            template.orig_dims,
            template.gap,
            template.align,
            template.layout_lens,
            tuple(template.orig_dims.index(d) for d in seg_dims),
            str(template.inner.device),
        )
    else:
        # device-lens regime (see _device_lens): pure device ops, capture-safe;
        # cached in the layout cache, see :func:`_frame_coords`
        # (the _frame_coords/_frame_mask calls below take their device branches)
        key = _packing_cache_key("segment_index_dev", template, template.inner.device) + (
            template.packed_dim,
            tuple(template.orig_dims.index(d) for d in seg_dims),
        )
    hit = _layout_cache.get(key)
    if hit is not None:
        return hit
    seg = None
    merged = None
    for d in seg_dims:
        coords = _frame_coords(template, d)
        seg = coords if seg is None else seg * d.get_dim_value_tensor() + coords
        merged = d if merged is None else merged * d
    if _has_junk_rows(template):
        mask = _frame_mask(template)
        dump = merged.get_dim_value_tensor()
        if isinstance(dump, Tensor):
            dump = rf.cast(dump, seg.dtype)
        seg = rf.where(mask, seg, dump)
        out = (seg, merged + 1, merged)
    else:
        out = (seg, merged, merged)
    _layout_cache.set(key, out)
    return out


def _batch_norm_gapped(source: Tensor, kwargs) -> Optional[Tensor]:
    """
    batch_norm on a gapped packed layout in training,
    with the statistics over the valid frames only:
    masked mean/var directly on the packed buffer, no re-layout.
    Mirrors the torch backend batch_norm training semantics
    (biased var for the normalization;
    unbiased var + in-place no-grad update for the running stats, torch F.batch_norm convention).
    None if not applicable (then the dense re-layout path runs).

    :param source: packed, gapped
    :param kwargs: the batch_norm call kwargs, see :func:`Backend.batch_norm`
    :return: packed result (input packing kept), or None
    """
    raw = _raw(source)
    in_dim = kwargs.get("in_dim")
    running_mean, running_variance = kwargs.get("running_mean"), kwargs.get("running_variance")
    gamma, beta = kwargs.get("gamma"), kwargs.get("beta")
    epsilon, momentum, affine = kwargs.get("epsilon"), kwargs.get("momentum"), kwargs.get("affine")
    inner = raw.inner
    extra = [d for d in inner.dims if d not in (raw.packed_dim, in_dim)]
    if (
        not isinstance(in_dim, Dim)
        or in_dim not in inner.dims
        or raw.packed_dim not in inner.dims
        or any(d.dimension is None for d in extra)
        # an unpacked dim the seq lens depend on: the valid-frame count below would be per entry, not a scalar
        or any(d in raw.orig_dims[-1].dyn_size_ext.dims for d in extra)
    ):
        return None  # unusual layout, keep the generic path
    if raw.inner_backend.name != "torch":
        return None  # the in-place running-stat update below is raw torch
    mask = _frame_mask(raw)
    n_t = _packed_total(raw.orig_dims, 0, 1)  # valid-frame count (from the dyn sizes; used for running stats below)
    dev_lens = _device_lens(raw)
    if dev_lens is not None:
        # device-lens regime (see _device_lens): the count is already a device tensor, uncached
        n_dev = n_t
    else:
        # cache the on-device count (deterministic per packing) -> no per-step H2D sync (capture-safe)
        n_key = _packing_cache_key("bn_count", raw, inner.device)
        n_dev = _layout_cache.get(n_key)
        if n_dev is None:
            n_dev = rf.copy_to_device(n_t, inner.device)
            _layout_cache.set(n_key, n_dev)
    if inner.dtype not in ("float32", "float64"):
        # the statistics sum in float32, a half dtype overflows the count and the squared sums
        inner = rf.cast(inner, "float32")
    # the statistics run over the valid frames and every static axis next to the packed one
    n_extra = math.prod(d.dimension for d in extra)
    stat_axes = [raw.packed_dim] + extra
    n = rf.cast(n_dev, inner.dtype) * n_extra
    inner = rf.where(mask, inner, 0.0)
    mean = rf.reduce_sum(inner, axis=stat_axes, use_mask=False) / n
    diff = rf.where(mask, inner - mean, 0.0)
    var = rf.reduce_sum(diff * diff, axis=stat_axes, use_mask=False) / n
    if running_mean is not None:
        import torch

        with torch.no_grad():
            rm, rv = running_mean.raw_tensor, running_variance.raw_tensor
            if dev_lens is not None:
                # fully on device (no float(n) host read -> no sync, capture-safe)
                n_f_t = n_dev.raw_tensor.float() * n_extra
                unbiased_t = n_f_t / (n_f_t - 1.0).clamp(min=1.0)
                rm.mul_(1.0 - momentum).add_(mean.raw_tensor.detach().to(rm.dtype) * momentum)
                rv.mul_(1.0 - momentum).add_(var.raw_tensor.detach().to(rv.dtype) * unbiased_t.to(rv.dtype) * momentum)
            else:
                n_f = float(n_t.raw_tensor) * n_extra
                unbiased = n_f / max(n_f - 1.0, 1.0)
                rm.mul_(1.0 - momentum).add_(mean.raw_tensor.detach().to(rm.dtype), alpha=momentum)
                rv.mul_(1.0 - momentum).add_(var.raw_tensor.detach().to(rv.dtype) * unbiased, alpha=momentum)
    out_inner = (inner - mean) / rf.sqrt(var + epsilon)
    if affine:
        out_inner = out_inner * gamma + beta
    out_inner = rf.cast(out_inner, raw.inner.dtype)
    out_inner.feature_dim = in_dim
    return raw.rewrap(out_inner, name="batch_norm")


def _make_dim_aware_op(name: str):
    """
    Generic wrapper for backend ops without a dedicated packed implementation.

    If the call does not name any of the packed dims (checked over the explicit Dim args),
    the op cannot see the packed structure,
    so it runs directly on the packed data (packed args replaced by their inner tensors,
    plain Tensor args over all the packed dims packed alike)
    and the results are rewrapped.
    Otherwise: unpack fallback (with a one-time warning).
    """

    def _op(*args, **kwargs):
        return _dim_aware_call(name, args, kwargs)

    _op.__name__ = name
    _op.__qualname__ = f"PackedBackend.{name}"
    _op.__doc__ = (
        f"{name}: generic packed handling -- "
        f"runs on packed data if the call does not reference the packed dims, otherwise unpack fallback"
    )
    return staticmethod(_op)


def _conform_packing(x, target_raw: PackedRawTensor):
    """
    Conform x to target_raw's packing (nesting-aware).
    A packed tensor over the SAME sequences (same orig_dims) but a different layout
    (gap/align/layout_lens, or just a different packed dim object) is regapped to
    target_raw's layout and rewrapped onto its packed dim, so a multi-arg op can run
    on the packed data. Anything else (not packed, already same packing, or different
    sequences) is returned unchanged.
    """
    if isinstance(x, (list, tuple)):
        return type(x)(_conform_packing(e, target_raw) for e in x)
    if isinstance(x, Tensor) and is_packed(x):
        xr = x.raw_tensor
        if not target_raw.same_packing(xr) and xr.orig_dims == target_raw.orig_dims:
            _assert_static_packed_dim(target_raw)
            total = target_raw.packed_dim.get_dim_value()
            if not isinstance(total, int):
                # graph-mode build (TF), dynamic packed dim: int() would need a host read.
                # regap then derives the total itself -- the same layout formula the target
                # packing used, so the sizes agree and the replace_dim below rewraps cleanly.
                # (A static target dim -- tf_static_shapes / pack total_bound -- stays an int.)
                total = None
            else:
                total = int(total)
            y = regap(x, target_raw.gap, align=target_raw.align, layout_lens=target_raw.layout_lens, total_bound=total)
            yr = y.raw_tensor
            if yr.packed_dim != target_raw.packed_dim:
                inner, _ = rf.replace_dim(yr.inner, in_dim=yr.packed_dim, out_dim=target_raw.packed_dim)
                y = target_raw.rewrap(inner, name=x.name)
            return y
    return x


def _pack_plain_like(x, target_raw: PackedRawTensor, *, all_dims: bool = False):
    """
    Counterpart of :func:`_conform_packing` for a plain arg:
    a plain tensor over the packed dims is put into target_raw's packing (see :func:`_pack_like`).
    Anything else (packed, a plain tensor not over the packed dims, a scalar) is returned unchanged.
    Only values at sequence frames are read, so for any op which treats the packed dims as batch dims,
    this gives the same result at sequence frames as the padded op.

    :param x: call arg. Lists and tuples are handled elementwise.
    :param target_raw: packing to follow
    :param all_dims: only pack a tensor over all the packed dims.
        One over some of them (e.g. per seq) gets expanded to every frame,
        which only an op whose result has that size anyway should do (elementwise ops, concat).
    """
    if isinstance(x, (list, tuple)):
        return type(x)(_pack_plain_like(e, target_raw, all_dims=all_dims) for e in x)
    if isinstance(x, Tensor) and not is_packed(x):
        common = set(x.dims) & set(target_raw.orig_dims)
        if common and (not all_dims or len(common) == len(target_raw.orig_dims)):
            return target_raw.rewrap(_pack_like(x, target_raw), name=x.name)
    return x


def _elementwise_inner_operands(operands: Sequence[Any]) -> Tuple[PackedRawTensor, Optional[List[Any]]]:
    """
    For an elementwise op (combine, compare, where) with at least one packed operand:
    packed operands are conformed to the first one's packing,
    plain operands over the packed dims are packed alike,
    all others (scalars, plain tensors broadcasting over the frames) are kept.

    :return: packing of the first packed operand, and the operands to run the op on its packed data,
        or None for those if the packed operands are over different sequences
    """
    raw0 = next(x.raw_tensor for x in operands if isinstance(x, Tensor) and is_packed(x))
    inner_operands = []
    for x in operands:
        x = _pack_plain_like(_conform_packing(x, raw0), raw0)
        if isinstance(x, Tensor) and is_packed(x):
            if not raw0.same_packing(x.raw_tensor):
                return raw0, None
            x = x.raw_tensor.inner
        inner_operands.append(x)
    return raw0, inner_operands


def _dim_aware_call(name: str, args, kwargs):
    """see :func:`_make_dim_aware_op`"""
    all_values = list(args) + list(kwargs.values())
    packed_args = [x for x in _flatten(all_values) if isinstance(x, Tensor) and is_packed(x)]
    if not packed_args:
        # plain helper tensors while the packed backend is the globally selected one
        # (e.g. masks built next to packed data): their own backend handles the op unchanged
        tensors = [x for x in _flatten(all_values) if isinstance(x, Tensor)]
        assert tensors, f"PackedBackend.{name}: no tensor args"
        # noinspection PyProtectedMember
        return getattr(tensors[0]._raw_backend, name)(*args, **kwargs)
    raw0 = packed_args[0].raw_tensor
    # conform other packed args (same seqs, possibly a different layout) to raw0's packing,
    # so multi-arg ops (combine, compare, where, concat, ...) stay packed instead of unpacking.
    args = [_conform_packing(x, raw0) for x in args]
    kwargs = {k: _conform_packing(v, raw0) for k, v in kwargs.items()}
    packed_dims = set(raw0.orig_dims) | {raw0.packed_dim}
    if not _collect_referenced_dims(*args, *kwargs.values(), tensors=False) & packed_dims:
        # no packed dim named (an axis, an out dim), so the op takes the packed dims as batch dims:
        # a plain tensor arg over them is then just data over frames, and can be packed alike.
        args = [_pack_plain_like(x, raw0, all_dims=True) for x in args]
        kwargs = {k: _pack_plain_like(v, raw0, all_dims=True) for k, v in kwargs.items()}
    all_values = list(args) + list(kwargs.values())
    packed_args = [x for x in _flatten(all_values) if isinstance(x, Tensor) and is_packed(x)]
    referenced = _collect_referenced_dims(*all_values)
    if all(raw0.same_packing(x.raw_tensor) for x in packed_args[1:]):
        overlap = referenced & packed_dims
        if overlap:
            _warn_fallback_once(name, f"references packed dims {sorted(overlap, key=lambda d: d.name or '')}")
        elif name in _DENSE_ONLY_INNER_OPS and _has_junk_rows(raw0) and _stats_active(name, kwargs):
            # e.g. batch_norm: its statistics implicitly reduce over the packed dim,
            # and gap frames would pollute them.
            # Re-layout to dense, run there, restore the layout:
            # correct statistics by construction (incl. in-place running-stat updates),
            # no padded intermediate,
            # and the result keeps the original packing.
            src = packed_args[0] if len(packed_args) == 1 else None
            if name == "batch_norm" and src is not None:
                out = _batch_norm_gapped(src, kwargs)
                if out is not None:
                    return out
            if (
                src is not None
                and raw0.has_gap_frames
                and (any(x is src for x in args) or any(v is src for v in kwargs.values()))
            ):
                _warn_fallback_once(
                    name,
                    "implicitly reduces over the packed dim, gapped layout",
                    action=f"re-layouting to dense and back ({name} stays packed)",
                )
                dense = regap(src, 0, align=1)
                out = _dim_aware_call(
                    name,
                    [dense if x is src else x for x in args],
                    {k: (dense if v is src else v) for k, v in kwargs.items()},
                )
                return _conform_packing(out, raw0)
            _warn_fallback_once(name, "implicitly reduces over the packed dim, gapped layout")
        else:
            inner_args = [_map_packed_to_inner(x) for x in args]
            inner_kwargs = {k: _map_packed_to_inner(v) for k, v in kwargs.items()}
            out = getattr(raw0.inner_backend, name)(*inner_args, **inner_kwargs)
            return _rewrap_result(out, raw0)
    else:
        _warn_fallback_once(name, "packed args over different sequences")
    in_spatial = kwargs.get("in_spatial_dims", kwargs.get("in_spatial_dim"))
    args = [_unpack_if_packed(x) for x in args]
    kwargs = {k: _unpack_if_packed(v) for k, v in kwargs.items()}
    out = getattr(raw0.inner_backend, name)(*args, **kwargs)
    if name in _NO_REPACK_OPS:
        return out  # stays padded, see _NO_REPACK_OPS
    replacements = None
    if in_spatial is not None and isinstance(out, tuple):
        # ops like conv/pool return their out spatial dims: an explicit in -> out dim mapping
        in_list = [in_spatial] if isinstance(in_spatial, Dim) else list(in_spatial)
        for elem in out[1:]:
            out_list = [elem] if isinstance(elem, Dim) else elem if isinstance(elem, (list, tuple)) else None
            if out_list is not None and len(out_list) == len(in_list) and all(isinstance(d, Dim) for d in out_list):
                replacements = {i: o for i, o in zip(in_list, out_list) if i != o}
                break
    return _repack_result(out, raw0, replacements=replacements)


def _flatten(values):
    for v in values:
        if isinstance(v, (list, tuple)):
            yield from _flatten(v)
        else:
            yield v


# Set when NJT SDPA failed with an environment-level error (e.g. CUDA-built torch without a driver):
# then we skip further attempts (the construction cost + exception would repeat on every call).
# Shape-specific failures do not set this.
_njt_sdpa_env_broken = False


def _sdpa_no(reason: str) -> None:
    """warn once + None: the packed varlen SDPA is not applicable, the generic path runs.

    Returns None so callers can ``return _sdpa_no(...)`` from a ``-> Optional[Tensor]`` function.
    """
    _warn_fallback_once(
        "scaled_dot_product_attention",
        reason,
        action="using the generic implementation (with the packed matmul/softmax handling)",
        hard=False,
    )
    return None


def _sdpa_dropout_p(att_dropout: float, att_dropout_broadcast: bool) -> Optional[float]:
    """
    :param att_dropout: dropout on the attention weights
    :param att_dropout_broadcast: whether that dropout broadcasts over all but the kv spatial dim
    :return: the dropout probability a fused kernel applies elementwise to the attention weights
        (as rf.dropout does it, 1/(1-p) scaling, modulo the RNG realization), 0.0 when inactive,
        None when no such kernel can express it:
        legacy broadcast dropout (behavior <= 18, another mask shape)
        or a dynamic train flag (no static dropout probability).
    """
    if not att_dropout:
        return 0.0
    if att_dropout_broadcast:
        return None
    train_flag = rf.get_run_ctx().is_train_flag_enabled(func=rf.dropout)
    if not isinstance(train_flag, bool):
        return None
    return att_dropout if train_flag else 0.0


def _harmonize_qkv_dtypes(q_t, k_t, v_t):
    """
    Mixed q/k/v dtypes occur under autocast:
    e.g. value in bf16 straight from an autocast matmul,
    while query/key got promoted back to f32 (e.g. by the rotary sin/cos terms).
    F.scaled_dot_product_attention would cast all inputs under autocast,
    but the direct flex/flash/NJT calls validate equal dtypes, so do the same cast here.
    """
    import torch

    if q_t.dtype == k_t.dtype == v_t.dtype:
        return q_t, k_t, v_t
    # noinspection PyArgumentList
    if hasattr(torch, "get_autocast_dtype") and torch.is_autocast_enabled(q_t.device.type):  # torch >= 2.4
        dtype = torch.get_autocast_dtype(q_t.device.type)
    else:
        dtype = torch.promote_types(torch.promote_types(q_t.dtype, k_t.dtype), v_t.dtype)
    return q_t.to(dtype), k_t.to(dtype), v_t.to(dtype)


def _torch_njt_sdpa_raw(q_t, k_t, v_t, cu_q, cu_k, dropout_p: float, is_causal: bool, scale: float):
    """
    torch SDPA over nested (jagged) tensors built from the packed values + offsets.

    :param q_t: [total_q, H, D]
    :param k_t: [total_kv, H, D]
    :param v_t: [total_kv, H, Dv]
    :param cu_q: [n_seqs + 1] (int64), query seq boundaries
    :param cu_k: [n_seqs + 1] (int64), key/value seq boundaries
    :param dropout_p:
    :param is_causal:
    :param scale:
    :return: [total_q, H, Dv]
    """
    import torch

    # [B, T(jagged), H, D] -> [B, H, T(jagged), D]
    q_n = torch.nested.nested_tensor_from_jagged(q_t, offsets=cu_q).transpose(1, 2)
    k_n = torch.nested.nested_tensor_from_jagged(k_t, offsets=cu_k).transpose(1, 2)
    v_n = torch.nested.nested_tensor_from_jagged(v_t, offsets=cu_k).transpose(1, 2)
    # Restrict to the fused kernels (flash / mem-efficient / cudnn), exclude MATH:
    # F.sdpa would otherwise silently fall back to the unfused math path
    # (materialized energies) in unsupported cases; with the restriction it raises,
    # our caller warns visibly and uses the generic packed path instead.
    from torch.nn.attention import sdpa_kernel, SDPBackend

    backends = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
    if hasattr(SDPBackend, "CUDNN_ATTENTION"):
        backends.append(SDPBackend.CUDNN_ATTENTION)
    with sdpa_kernel(backends):
        out_n = torch.nn.functional.scaled_dot_product_attention(
            q_n, k_n, v_n, dropout_p=dropout_p, is_causal=is_causal, scale=scale
        )
    return out_n.transpose(1, 2).values()


_njt_sdpa_compiled = None
_njt_sdpa_compile_failed = False

_flash_varlen_fn = None
_flash_varlen_broken = False


def _get_flash_varlen_fn():
    """
    :return: autograd function
        (q, k, v, cu_q, cu_k, max_q, max_k, dropout_p, is_causal, scale) -> out,
        calling the aten flash varlen kernels directly
        (torch.ops.aten._flash_attention_forward/_backward):
        the same kernels NJT SDPA dispatches to,
        but without the per-op python subclass overhead,
        with native dropout (the rng state is saved for the backward),
        and with the flash backward
        (measured ~1.65x faster fwd+bwd than compiled flex, ~23x than eager NJT).
        Private aten API: the caller must handle signature drift across torch versions
        (catch TypeError etc. and set :data:`_flash_varlen_broken`).
    """
    global _flash_varlen_fn
    if _flash_varlen_fn is not None:
        return _flash_varlen_fn
    import torch

    # noinspection PyAbstractClass
    class _FlashVarlenAttention(torch.autograd.Function):
        """flash varlen attention, see :func:`_get_flash_varlen_fn`"""

        @staticmethod
        def forward(ctx, q, k, v, cu_q, cu_k, max_q, max_k, dropout_p, is_causal, scale):
            """forward"""
            # noinspection PyProtectedMember
            out, lse, rng0, rng1, _ = torch.ops.aten._flash_attention_forward(
                q, k, v, cu_q, cu_k, max_q, max_k, dropout_p, is_causal, False, scale=scale
            )
            ctx.save_for_backward(q, k, v, out, lse, cu_q, cu_k, rng0, rng1)
            ctx.max_q, ctx.max_k = max_q, max_k
            ctx.dropout_p, ctx.is_causal, ctx.scale = dropout_p, is_causal, scale
            return out

        # noinspection PyMethodOverriding
        @staticmethod
        def backward(ctx, grad_out):
            """backward"""
            q, k, v, out, lse, cu_q, cu_k, rng0, rng1 = ctx.saved_tensors
            # noinspection PyProtectedMember
            gq, gk, gv = torch.ops.aten._flash_attention_backward(
                grad_out.contiguous(),
                q,
                k,
                v,
                out,
                lse,
                cu_q,
                cu_k,
                ctx.max_q,
                ctx.max_k,
                ctx.dropout_p,
                ctx.is_causal,
                rng0,
                rng1,
                scale=ctx.scale,
            )
            return gq, gk, gv, None, None, None, None, None, None, None

    _flash_varlen_fn = _FlashVarlenAttention.apply
    return _flash_varlen_fn


def _get_njt_sdpa_fn(device_type: str, *, needs_grad: bool):
    """
    :param device_type: "cuda" / "cpu" / ...
    :param needs_grad: whether the call needs autograd.
        Compiled NJT backward is broken (torch 2.7: AOT autograd tangent meta assert),
        so we compile only the inference path;
        the training no-dropout case avoids NJT via :func:`_torch_flex_doc_attention` instead.
    :return: (fn to use, eager fn) for :func:`_torch_njt_sdpa_raw`.
        The eager NJT python-subclass dispatch has a large per-call overhead
        (profiled ~5x the whole padded step time for a Transformer AED);
        NJT is designed to run under torch.compile, which removes that entirely,
        so on CUDA we lazily compile (dynamic shapes, shared across calls).
    """
    global _njt_sdpa_compiled
    if needs_grad or device_type != "cuda" or _njt_sdpa_compile_failed:
        return _torch_njt_sdpa_raw, _torch_njt_sdpa_raw
    if _njt_sdpa_compiled is None:
        import torch

        _njt_sdpa_compiled = torch.compile(_torch_njt_sdpa_raw, dynamic=True)
    return _njt_sdpa_compiled, _torch_njt_sdpa_raw


def _torch_sdpa_varlen_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    qk_feat_dim: Dim,
    v_feat_dim: Dim,
    kv_spatial_dim: Dim,
    is_causal: bool,
    dropout_p: float = 0.0,
    scale: Optional[float],
    allow_njt: bool = True,
) -> Optional[Tensor]:
    """
    Varlen SDPA directly on the packed layout (values buffer + cu_seqlens offsets):
    no padding compute, no materialized energies -- pure torch, no external package.
    Preferred impl: the aten flash varlen kernels called directly
    (cuda + fp16/bf16, incl. native dropout, see :func:`_get_flash_varlen_fn`);
    otherwise torch SDPA over nested (jagged) tensors,
    unless ``allow_njt`` is False (then the caller falls back to flex instead --
    eager NJT has a large per-call python overhead).
    None if not applicable (then the flex / generic paths run).
    """
    global _njt_sdpa_env_broken, _njt_sdpa_compile_failed, _flash_varlen_broken

    if _njt_sdpa_env_broken:
        return None  # already warned once when it broke
    if not (is_packed(query) and is_packed(key) and is_packed(value)):
        return _sdpa_no("not all of query/key/value are packed")
    q_raw, k_raw, v_raw = query.raw_tensor, key.raw_tensor, value.raw_tensor
    if q_raw.inner_backend.name != "torch":
        return _sdpa_no("inner backend is not torch")
    if not k_raw.same_packing(v_raw):
        return _sdpa_no("key and value packings differ")
    if is_causal:
        # causal self-attention: query and key/value over the very same seqs
        if kv_spatial_dim != q_raw.orig_dims[-1] or not q_raw.same_packing(k_raw):
            return _sdpa_no("causal, but query and key/value packings differ")
    else:
        if kv_spatial_dim != k_raw.orig_dims[-1]:
            return _sdpa_no(f"kv axis {kv_spatial_dim} is not the innermost packed dim of key")
    if q_raw.orig_dims[:-1] != k_raw.orig_dims[:-1]:
        return _sdpa_no("query vs key/value outer packed dims differ")
    import torch

    if not hasattr(torch.nested, "nested_tensor_from_jagged"):
        return _sdpa_no("torch.nested.nested_tensor_from_jagged not available (torch too old)")
    # nested jagged needs the dense layout for the offsets; regap is cheap
    orig_q_raw = q_raw
    if q_raw.has_gap_frames:
        query = regap(query, 0, align=1)
        q_raw = query.raw_tensor
    if k_raw.has_gap_frames:
        key = regap(key, 0, align=1)
        value = regap(value, 0, align=1)
        k_raw, v_raw = key.raw_tensor, value.raw_tensor
    q_inner, k_inner, v_inner = q_raw.inner, k_raw.inner, v_raw.inner
    head_dims = [d for d in q_inner.dims if d not in (q_raw.packed_dim, qk_feat_dim)]
    if len(head_dims) != 1 or head_dims[0].dimension is None:
        return _sdpa_no("expect exactly the [packed, heads, qk_feat] layout for query")
    if set(v_inner.dims) != {v_raw.packed_dim, head_dims[0], v_feat_dim}:
        return _sdpa_no("unexpected value dims layout")
    if set(k_inner.dims) != {k_raw.packed_dim, head_dims[0], qk_feat_dim}:
        return _sdpa_no("unexpected key dims layout")
    try:
        q_t = q_inner.copy_transpose([q_raw.packed_dim, head_dims[0], qk_feat_dim]).raw_tensor
        k_t = k_inner.copy_transpose([k_raw.packed_dim, head_dims[0], qk_feat_dim]).raw_tensor
        v_t = v_inner.copy_transpose([v_raw.packed_dim, head_dims[0], v_feat_dim]).raw_tensor
        q_t, k_t, v_t = _harmonize_qkv_dtypes(q_t, k_t, v_t)
        cu_q_key = _packing_cache_key("cu", q_raw, query.device)
        cu_q = _layout_cache.get(cu_q_key)
        if cu_q is None:
            cu_raw = q_raw.cu_seqlens(device=query.device)[0].raw_tensor
            cu_q = (cu_raw.long(), cu_raw.to(torch.int32))
            _layout_cache.set(cu_q_key, cu_q)
        cu_k_key = _packing_cache_key("cu", k_raw, query.device)
        cu_k = _layout_cache.get(cu_k_key)
        if cu_k is None:
            cu_raw = k_raw.cu_seqlens(device=query.device)[0].raw_tensor
            cu_k = (cu_raw.long(), cu_raw.to(torch.int32))
            _layout_cache.set(cu_k_key, cu_k)
        scale_ = scale if scale is not None else qk_feat_dim.dimension**-0.5
        out_t = None
        # Preferred: the flash varlen kernels directly (see _get_flash_varlen_fn):
        # fast flash backward, native dropout, no NJT subclass overhead.
        q_f, k_f, v_f = q_t, k_t, v_t
        # noinspection PyArgumentList
        if (
            q_f.device.type == "cuda"
            and q_f.dtype not in (torch.float16, torch.bfloat16)
            and hasattr(torch, "get_autocast_dtype")  # torch >= 2.4
            and torch.is_autocast_enabled("cuda")
        ):
            # Could be float32.
            # F.scaled_dot_product_attention casts internally under autocast;
            # do the same here for the direct flash call.
            amp_dtype = torch.get_autocast_dtype("cuda")
            if amp_dtype in (torch.float16, torch.bfloat16):
                q_f, k_f, v_f = q_t.to(amp_dtype), k_t.to(amp_dtype), v_t.to(amp_dtype)
        if not _flash_varlen_broken and q_f.device.type == "cuda" and q_f.dtype in (torch.float16, torch.bfloat16):
            if not hasattr(torch.ops.aten, "_flash_attention_forward"):
                _flash_varlen_broken = True
            else:
                max_q = int(q_raw.orig_dims[-1].get_dim_value())
                max_k = int(k_raw.orig_dims[-1].get_dim_value())
                cu_q_flash, cu_k_flash = cu_q[1], cu_k[1]
                keep_q = None
                if rf.is_static_traceable():
                    # bound regime only (no fillers/slack otherwise; all of this is a no-op then)
                    if not is_causal:
                        # filler seqs have >= 1 query row (the BOS/EOS frame) but ZERO keys
                        # in cross-attention: flash gives such rows lse = -inf,
                        # and its backward computes exp(qk - -inf) -> NaN, sporadically
                        # (grad/dropout-value dependent) poisoning the layer's grads.
                        # The fillers are trailing: clamp the cu_q tail to the real q total
                        # -> their segments become zero-length.
                        n_real = torch.sum(cu_k_flash[1:] > cu_k_flash[:-1])
                        eff_total = cu_q_flash.gather(0, n_real.long())
                        cu_q_flash = torch.minimum(cu_q_flash, eff_total)

                    # Rows not covered by any segment (the bound-buffer slack beyond cu[-1],
                    # and the clamped filler rows above): flash leaves their out/grad rows
                    # UNWRITTEN in its internally allocated buffers (arbitrary garbage).
                    # Pre-mask q/k/v: the where backward then zeroes the uncovered grad rows,
                    # whatever flash leaves there; the out rows are zeroed after the call.
                    def _row_keep(t, total):
                        idx = torch.arange(t.shape[0], device=t.device)
                        return (idx < total.long()).view(-1, *([1] * (t.ndim - 1)))

                    keep_q = _row_keep(q_f, cu_q_flash[-1])
                    q_f = torch.where(keep_q, q_f, torch.zeros_like(q_f))
                    keep_k = _row_keep(k_f, cu_k_flash[-1])
                    k_f = torch.where(keep_k, k_f, torch.zeros_like(k_f))
                    v_f = torch.where(keep_k, v_f, torch.zeros_like(v_f))
                # flash requires a contiguous last dim (transposed views are not)
                q_f = q_f if q_f.stride(-1) == 1 else q_f.contiguous()
                k_f = k_f if k_f.stride(-1) == 1 else k_f.contiguous()
                v_f = v_f if v_f.stride(-1) == 1 else v_f.contiguous()
                try:
                    # noinspection PyArgumentList
                    out_t = _get_flash_varlen_fn()(
                        q_f, k_f, v_f, cu_q_flash, cu_k_flash, max_q, max_k, dropout_p, is_causal, scale_
                    )
                    if rf.is_static_traceable():
                        # Masked-lane NaNs in the flash output:
                        # eager discards them via the downstream masking (where picks the other branch),
                        # but Inductor fusions can rewrite where(mask, x, 0) into x * mask
                        # (0 * NaN = NaN) and leak them into the losses.
                        # Remove them at the source (pointwise, valid rows unaffected).
                        out_t = torch.nan_to_num(out_t, nan=0.0, posinf=0.0, neginf=0.0)
                    if keep_q is not None:
                        # rows not covered by any (clamped) segment stay UNWRITTEN in the
                        # flash-allocated out buffer -- arbitrary garbage, not just NaN: zero them
                        out_t = torch.where(keep_q, out_t, torch.zeros_like(out_t))
                    _count_attention_path("flash")
                except (RuntimeError, TypeError, NotImplementedError) as exc:
                    if "_NanTraceMode" in str(exc):
                        raise  # the debug tracer must not be swallowed by the fallback
                    # e.g. aten signature drift in another torch version, or head-dim limits
                    _flash_varlen_broken = True
                    _warn_fallback_once(
                        "scaled_dot_product_attention",
                        f"direct flash varlen failed ({type(exc).__name__}: {exc})",
                        action="using the NJT SDPA path",
                        hard=False,
                    )
        if out_t is None:
            if not allow_njt:
                return None  # caller prefers flex over eager NJT (no dropout needed)
            needs_grad = torch.is_grad_enabled() and (q_t.requires_grad or k_t.requires_grad or v_t.requires_grad)
            sdpa_fn, sdpa_eager = _get_njt_sdpa_fn(q_t.device.type, needs_grad=needs_grad)
            sdpa_args = (q_t, k_t, v_t, cu_q[0], cu_k[0], dropout_p, is_causal, scale_)
            try:
                out_t = sdpa_fn(*sdpa_args)
                _count_attention_path("njt_compiled" if sdpa_fn is not sdpa_eager else "njt_eager")
            except (RuntimeError, NotImplementedError):
                # incl. dynamo/inductor compile errors (TorchDynamoException subclasses RuntimeError)
                if sdpa_fn is sdpa_eager:
                    raise
                _njt_sdpa_compile_failed = True  # compiled NJT SDPA failed; stick to eager from now on
                out_t = sdpa_eager(*sdpa_args)
                _count_attention_path("njt_eager")
    except (RuntimeError, NotImplementedError) as exc:
        if isinstance(exc, RuntimeError) and "CUDA" in str(exc):
            # environment-level (e.g. CUDA-built torch without a driver): do not retry every call
            _njt_sdpa_env_broken = True
        return _sdpa_no(f"torch nested-jagged SDPA failed here ({type(exc).__name__}: {exc})")
    out_inner = Tensor(
        "sdpa_varlen",
        dims=[q_raw.packed_dim, head_dims[0], v_feat_dim],
        # dtype from the raw result: under autocast, SDPA computes in bf16 even for f32 inputs
        dtype=q_raw.inner_backend.get_dtype_name_raw(out_t),
        feature_dim=v_feat_dim,
    )
    out_inner.raw_tensor = out_t
    out = q_raw.rewrap(out_inner, name="sdpa_varlen")
    # back to the layout and the buffer of the query as it came in
    return _conform_packing(out, orig_q_raw)


_flex_env_broken = False
_flex_attention_compiled = None
_flex_compile_failed = False

# Triton kernel options for the rel-pos flex attention,
# tuned on H100 (scripts: tune_flex_relpos.py): ~13% faster fwd+bwd than the defaults.
_FLEX_REL_POS_KERNEL_OPTIONS = {"num_warps": 4, "num_stages": 2}


def _flex_no(reason: str):
    """warn once that the FlexAttention rel-pos fast path is not used, and return None"""
    _warn_fallback_once(
        "rel_pos_self_attention",
        f"FlexAttention fast path not applicable ({reason})",
        action="using the generic implementation (with the packed op handling)",
        hard=False,
    )
    return None


def _get_flex_attention_fn(device_type: str):
    """
    :param device_type: "cuda" / "cpu" / ...
    :return: (flex_attention fn to use, eager flex_attention fn).
        FlexAttention only gets fused kernels via torch.compile; eager is a slow reference impl,
        so on CUDA we lazily compile it (shared across calls).
    """
    global _flex_attention_compiled
    from torch.nn.attention.flex_attention import flex_attention

    if device_type != "cuda" or _flex_compile_failed:
        return flex_attention, flex_attention
    if _flex_attention_compiled is None:
        import torch

        _flex_attention_compiled = torch.compile(flex_attention)
    return _flex_attention_compiled, flex_attention


def _flex_seq_ids(raw: PackedRawTensor, spatial_dim: Dim, device) -> Optional[Tuple[Any, int]]:
    """
    :param raw: the packing
    :param spatial_dim: the innermost packed dim (carries the seq lens)
    :param device: torch device of the data
    :return: (seq_id, max_len):
        flat seq index per buffer frame ([total_buf] int64, on device),
        -1 on gap/alignment frames;
        and the max seq len.
        Cached per packing (see :data:`_layout_cache`). None if not derivable.
    """
    import torch

    key = _packing_cache_key("flex_seq_ids", raw, device)
    hit = _layout_cache.get(key)
    if hit is not None:
        return hit
    if spatial_dim.dyn_size_ext is None:
        return None
    lens_rf = spatial_dim.get_dyn_size_ext_for_device(str(device))
    for d in raw.orig_dims[:-1]:
        if d not in lens_rf.dims:
            lens_rf = rf.expand_dim(lens_rf, dim=d)
    if len(raw.orig_dims) > 2:
        lens_rf, _ = rf.merge_dims(lens_rf, dims=raw.orig_dims[:-1])
    # the value pos_emb is sized with: the capacity under static tracing, else the batch max
    # (max_len only feeds the pos_emb center/size check, so the sizing source is the right one)
    max_len = int(spatial_dim.get_dim_value())
    lens = lens_rf.raw_tensor.long().flatten()
    starts_rf, _ = _seq_starts_math(raw.orig_dims, raw.gap, raw.align, layout_lens=raw.layout_lens, device=str(device))
    if starts_rf is None:  # single seq
        starts = torch.zeros(1, dtype=torch.int64, device=device)
    else:
        starts = starts_rf.raw_tensor.long().flatten()
    total_buf = int(raw.packed_dim.get_dim_value())
    pos = torch.arange(total_buf, device=device)
    seq = torch.searchsorted(starts, pos, right=True) - 1
    local = pos - starts[seq]
    seq_id = torch.where(local < lens[seq], seq, torch.full_like(seq, -1))
    _layout_cache.set(key, (seq_id, max_len))
    return seq_id, max_len


def _flex_doc_block_mask(q_raw: PackedRawTensor, kv_raw: PackedRawTensor, q_ids, kv_ids, *, is_causal: bool, device):
    """
    :param q_raw: query packing (cache key part)
    :param kv_raw: key/value packing (cache key part)
    :param q_ids: seq_id per query buffer frame, see :func:`_flex_seq_ids`
    :param kv_ids: seq_id per key/value buffer frame
    :param is_causal: also mask kj > qi. Requires the same packing for q and kv
        (then the global buffer order equals the local order within a seq).
    :param device: torch device
    :return: flex BlockMask for the document mask
        (same-seq pairs only; gap/alignment frames fully masked out),
        cached per packing pair (see :data:`_layout_cache`).
    """
    q_key = _packing_cache_key("q", q_raw, device)
    kv_key = _packing_cache_key("kv", kv_raw, device)
    key = ("flex_doc_block_mask", q_key, kv_key, is_causal)
    hit = _layout_cache.get(key)
    if hit is not None:
        return hit
    from torch.nn.attention.flex_attention import create_block_mask

    def _mask_mod(_b, _h, qi, kj):
        ok = (kv_ids[kj] >= 0) & (q_ids[qi] == kv_ids[kj])
        if is_causal:
            ok = ok & (qi >= kj)
        return ok

    block_mask = create_block_mask(
        _mask_mod, B=None, H=None, Q_LEN=q_ids.numel(), KV_LEN=kv_ids.numel(), device=str(device)
    )
    _layout_cache.set(key, block_mask)
    return block_mask


def _torch_flex_doc_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    qk_feat_dim: Dim,
    v_feat_dim: Dim,
    kv_spatial_dim: Dim,
    query_spatial_dim: Dim,
    is_causal: bool,
    scale: Optional[float],
) -> Optional[Tensor]:
    """
    Plain (dot) attention over packed tensors via torch FlexAttention:
    one flat attention over the packed buffers with a document block mask
    (self-, cross- and causal attention; the gapped layout is used as-is).
    Preferred over the NJT SDPA path when there is no dropout:
    compiled flex has none of the eager NJT per-call overhead,
    and its autograd works under torch.compile
    (compiled NJT backward is broken in torch 2.7, AOT autograd tangent meta assert).
    None if not applicable (then the NJT / generic paths run).

    :param query: {..., query_spatial_dim, qk_feat_dim}. not yet scaled.
    :param key: {..., kv_spatial_dim, qk_feat_dim}
    :param value: {..., kv_spatial_dim, v_feat_dim}
    :param qk_feat_dim: embedding dimension of key and query
    :param v_feat_dim: embedding dimension of value
    :param kv_spatial_dim: spatial axis of key/value to attend over
    :param query_spatial_dim: spatial axis of query
    :param is_causal: causal masking (requires the same packing for q and kv)
    :param scale: scaling factor applied prior to softmax (default: qk_feat_dim**-0.5)
    :return: attention output (packed like query), or None
    """
    global _flex_env_broken, _flex_compile_failed

    if _flex_env_broken:
        return None
    if not (is_packed(query) and is_packed(key) and is_packed(value)):
        return None
    q_raw, k_raw, v_raw = query.raw_tensor, key.raw_tensor, value.raw_tensor
    if q_raw.inner_backend.name != "torch":
        return None
    if not k_raw.same_packing(v_raw):
        return None
    if kv_spatial_dim != k_raw.orig_dims[-1] or query_spatial_dim != q_raw.orig_dims[-1]:
        return None
    if q_raw.orig_dims[:-1] != k_raw.orig_dims[:-1]:
        return None
    if is_causal and not (q_raw.same_packing(k_raw) and _same_seq_lens(query_spatial_dim, kv_spatial_dim)):
        return None
    try:
        from torch.nn.attention.flex_attention import flex_attention  # noqa
    except ImportError:
        return None
    q_inner, k_inner, v_inner = q_raw.inner, k_raw.inner, v_raw.inner
    head_dims = [d for d in q_inner.dims if d not in (q_raw.packed_dim, qk_feat_dim)]
    if len(head_dims) != 1 or head_dims[0].dimension is None:
        return None
    heads_dim = head_dims[0]
    if set(k_inner.dims) != {k_raw.packed_dim, heads_dim, qk_feat_dim}:
        return None
    if set(v_inner.dims) != {v_raw.packed_dim, heads_dim, v_feat_dim}:
        return None

    try:
        q_t = q_inner.copy_transpose([q_raw.packed_dim, heads_dim, qk_feat_dim]).raw_tensor
        k_t = k_inner.copy_transpose([k_raw.packed_dim, heads_dim, qk_feat_dim]).raw_tensor
        v_t = v_inner.copy_transpose([v_raw.packed_dim, heads_dim, v_feat_dim]).raw_tensor
        q_t, k_t, v_t = _harmonize_qkv_dtypes(q_t, k_t, v_t)
        q_ids = _flex_seq_ids(q_raw, query_spatial_dim, q_t.device)
        kv_ids = _flex_seq_ids(k_raw, kv_spatial_dim, q_t.device)
        if q_ids is None or kv_ids is None:
            return None
        block_mask = _flex_doc_block_mask(q_raw, k_raw, q_ids[0], kv_ids[0], is_causal=is_causal, device=q_t.device)
        flex_fn, flex_eager = _get_flex_attention_fn(q_t.device.type)
        q_f = q_t.transpose(0, 1).unsqueeze(0)  # [1, H, total, D]
        k_f = k_t.transpose(0, 1).unsqueeze(0)
        v_f = v_t.transpose(0, 1).unsqueeze(0)
        flex_kwargs = dict(block_mask=block_mask, scale=scale if scale is not None else qk_feat_dim.dimension**-0.5)
        try:
            out_f = flex_fn(q_f, k_f, v_f, **flex_kwargs)
        except (RuntimeError, NotImplementedError):
            # incl. dynamo/inductor compile errors (TorchDynamoException subclasses RuntimeError)
            if flex_fn is flex_eager:
                raise
            _flex_compile_failed = True  # compiled FlexAttention failed; stick to eager from now on
            out_f = flex_eager(q_f, k_f, v_f, **flex_kwargs)
        out_t = out_f.squeeze(0).transpose(0, 1)  # [total, H, Dv]
    except (RuntimeError, NotImplementedError) as exc:
        if isinstance(exc, RuntimeError) and "CUDA" in str(exc):
            # environment-level (e.g. CUDA-built torch without a driver): do not retry every call
            _flex_env_broken = True
        return None
    out_inner = Tensor(
        "flex_doc_att",
        dims=[q_raw.packed_dim, heads_dim, v_feat_dim],
        # dtype from the raw result, see _torch_sdpa_varlen_attention
        dtype=q_raw.inner_backend.get_dtype_name_raw(out_t),
        feature_dim=v_feat_dim,
    )
    out_inner.raw_tensor = out_t.contiguous()
    _count_attention_path("flex_doc")
    return q_raw.rewrap(out_inner, name="flex_doc_att")


def _torch_flex_rel_pos_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    pos_emb: Tensor,
    *,
    pos_bias_u: Optional[Tensor],
    pos_bias_v: Optional[Tensor],
    v_feat_dim: Dim,
    qk_feat_dim: Dim,
    kv_spatial_dim: Dim,
    query_spatial_dim: Dim,
    pos_emb_spatial_dim: Dim,
) -> Optional[Tensor]:
    """
    Packed self-attention with relative positional encoding via torch FlexAttention:
    one flat attention over the packed buffer with a document block mask (seq membership)
    and a score_mod adding the (precomputed, packed) position-based term (matrix b+d),
    indexed by the relative position --
    within a seq the global offset equals the local one (the seq starts cancel),
    so no per-seq local positions are needed.
    Pure torch, no external package. None if not applicable (then the generic path runs).

    :param query: {..., query_spatial_dim, qk_feat_dim}. not yet scaled.
    :param key: {..., kv_spatial_dim, qk_feat_dim}
    :param value: {..., kv_spatial_dim, v_feat_dim}
    :param pos_emb: {..., pos_emb_spatial_dim, qk_feat_dim}, relative positional encoding (dense)
    :param pos_bias_u: {..., qk_feat_dim}, added to query for the content-based term (matrix a+c)
    :param pos_bias_v: {..., qk_feat_dim}, added to query for the position-based term (matrix b+d)
    :param v_feat_dim: embedding dimension of value
    :param qk_feat_dim: embedding dimension of key and query
    :param kv_spatial_dim: spatial axis of key/value to attend over
    :param query_spatial_dim: spatial axis of query
    :param pos_emb_spatial_dim: relative-position axis of pos_emb (must be 2*max_len-1, centered)
    :return: attention output (packed like query), or None
    """
    global _flex_env_broken, _flex_compile_failed

    if _flex_env_broken:
        return None  # already warned once when it broke
    if not (is_packed(query) and is_packed(key) and is_packed(value)):
        return _flex_no("not all of query/key/value are packed")
    if is_packed(pos_emb):
        return _flex_no("pos_emb is packed (expected dense)")
    q_raw, k_raw, v_raw = query.raw_tensor, key.raw_tensor, value.raw_tensor
    if q_raw.inner_backend.name != "torch":
        return _flex_no("inner backend is not torch")
    if not k_raw.same_packing(v_raw):
        return _flex_no("key and value packings differ")
    if kv_spatial_dim != k_raw.orig_dims[-1] or query_spatial_dim != q_raw.orig_dims[-1]:
        return _flex_no("spatial dims are not the innermost packed dims")
    if q_raw.orig_dims[:-1] != k_raw.orig_dims[:-1] or not _same_seq_lens(query_spatial_dim, kv_spatial_dim):
        return _flex_no("query vs key/value packings differ (not self-attention seqs)")
    try:
        from torch.nn.attention.flex_attention import flex_attention  # noqa  # only check availability
    except ImportError:
        return _flex_no("torch.nn.attention.flex_attention not available (torch too old)")

    import torch

    if rf.is_static_traceable() and torch.is_grad_enabled():
        # verified (test_full_model_packed_traced_program_replay):
        # aot tracing silently DROPS the grads of score_mod-captured tensors,
        # the position term (matrix b+d) gets exactly zero grads (pos_emb / pos_bias_v frozen),
        # while eager flex differentiates it correctly.
        # So flex must not be picked for a traced training step.
        needs_grad = pos_emb.raw_tensor.requires_grad or (
            pos_bias_v is not None and pos_bias_v.raw_tensor.requires_grad
        )
        if needs_grad:
            return _flex_no("static tracing drops the grads of the score_mod-captured position term")

    # The position-based term (matrix b+d, pre-shift), computed packed
    # (no packed-dim reduction, so these stay inner ops): {packed.., heads?, pos_emb_spatial}
    q_with_bias_u = (query + pos_bias_u) if pos_bias_u is not None else query
    q_with_bias_v = (query + pos_bias_v) if pos_bias_v is not None else query
    matrix_bd = rf.matmul(q_with_bias_v, pos_emb, reduce=qk_feat_dim)
    if not is_packed(q_with_bias_u) or not is_packed(matrix_bd):
        return _flex_no("query with bias / matrix b+d did not stay packed")
    if (q_raw.gap, q_raw.align) != (k_raw.gap, k_raw.align) or q_raw.layout_lens is not k_raw.layout_lens:
        return _flex_no("query vs key/value layout (gap/align/layout_lens) differs")
    qu_raw, bd_raw = q_with_bias_u.raw_tensor, matrix_bd.raw_tensor
    q_inner, k_inner, v_inner, bd_inner = qu_raw.inner, k_raw.inner, v_raw.inner, bd_raw.inner
    head_dims = [d for d in q_inner.dims if d not in (qu_raw.packed_dim, qk_feat_dim)]
    if len(head_dims) != 1 or head_dims[0].dimension is None:
        return _flex_no("expect exactly the [packed, heads, qk_feat] layout for query")
    heads_dim = head_dims[0]
    if set(k_inner.dims) != {k_raw.packed_dim, heads_dim, qk_feat_dim}:
        return _flex_no("unexpected key dims layout")
    if set(v_inner.dims) != {v_raw.packed_dim, heads_dim, v_feat_dim}:
        return _flex_no("unexpected value dims layout")
    if set(bd_inner.dims) - {heads_dim} != {bd_raw.packed_dim, pos_emb_spatial_dim}:
        return _flex_no("unexpected matrix b+d dims layout")

    try:
        q_t = q_inner.copy_transpose([qu_raw.packed_dim, heads_dim, qk_feat_dim]).raw_tensor
        k_t = k_inner.copy_transpose([k_raw.packed_dim, heads_dim, qk_feat_dim]).raw_tensor
        v_t = v_inner.copy_transpose([v_raw.packed_dim, heads_dim, v_feat_dim]).raw_tensor
        q_t, k_t, v_t = _harmonize_qkv_dtypes(q_t, k_t, v_t)
        # the (possibly gapped) layout is used as-is:
        # gap/alignment frames get seq_id -1 and are masked out, no re-layout needed
        ids = _flex_seq_ids(qu_raw, query_spatial_dim, q_t.device)
        if ids is None:
            return _flex_no("cannot derive the seq ids for the packing")
        seq_id, max_len = ids
        block_mask = _flex_doc_block_mask(qu_raw, qu_raw, seq_id, seq_id, is_causal=False, device=q_t.device)
        r_size = int(pos_emb_spatial_dim.get_dim_value())
        if r_size != 2 * max_len - 1:
            # only the standard centered layout (positions -(max_len-1)..(max_len-1)) is supported
            return _flex_no(f"pos_emb size {r_size} != 2*max_len-1 ({2 * max_len - 1})")
        center = max_len - 1
        if heads_dim in bd_inner.dims:
            bd_t = bd_inner.copy_transpose([bd_raw.packed_dim, heads_dim, pos_emb_spatial_dim]).raw_tensor
        else:
            bd_t = bd_inner.copy_transpose([bd_raw.packed_dim, pos_emb_spatial_dim]).raw_tensor
            bd_t = bd_t.unsqueeze(1).expand(-1, heads_dim.dimension, -1)
        # pre-scale the bias like the content-based term (flex applies its scale to q*k before score_mod)
        bd_t = (bd_t * qk_feat_dim.dimension**-0.5).contiguous()

        def _score_mod(score, _b, h, qi, kj):
            # Relative position of key w.r.t. query (kj - qi),
            # like the shift trick: bd[i, j] = bd_pre_shift[i, center + (j - i)].
            # Within a seq the global kj - qi equals the local j - i.
            # clamp: mask_mod-masked positions inside partial blocks may still evaluate this.
            rel = torch.clamp(kj - qi + center, 0, r_size - 1)
            return score + bd_t[qi, h, rel]

        flex_fn, flex_eager = _get_flex_attention_fn(q_t.device.type)
        q_f = q_t.transpose(0, 1).unsqueeze(0)  # [1, H, total, D]
        k_f = k_t.transpose(0, 1).unsqueeze(0)
        v_f = v_t.transpose(0, 1).unsqueeze(0)
        flex_kwargs = dict(score_mod=_score_mod, block_mask=block_mask)
        if q_t.device.type == "cuda":
            flex_kwargs["kernel_options"] = _FLEX_REL_POS_KERNEL_OPTIONS
        try:
            out_f = flex_fn(q_f, k_f, v_f, **flex_kwargs)
        except (RuntimeError, NotImplementedError):
            # incl. dynamo/inductor compile errors (TorchDynamoException subclasses RuntimeError)
            if flex_fn is flex_eager:
                raise
            _flex_compile_failed = True  # compiled FlexAttention failed; stick to eager from now on
            out_f = flex_eager(q_f, k_f, v_f, **flex_kwargs)
        out_t = out_f.squeeze(0).transpose(0, 1)  # [total, H, Dv]
    except (RuntimeError, NotImplementedError) as exc:
        if isinstance(exc, RuntimeError) and "CUDA" in str(exc):
            # environment-level (e.g. CUDA-built torch without a driver): do not retry every call
            _flex_env_broken = True
        return _flex_no(f"torch FlexAttention failed here ({type(exc).__name__}: {exc})")
    out_inner = Tensor(
        "rel_pos_att_flex",
        dims=[qu_raw.packed_dim, heads_dim, v_feat_dim],
        # dtype from the raw result, see _torch_sdpa_varlen_attention
        dtype=qu_raw.inner_backend.get_dtype_name_raw(out_t),
        feature_dim=v_feat_dim,
    )
    out_inner.raw_tensor = out_t.contiguous()
    _count_attention_path("rel_pos_flex")
    return qu_raw.rewrap(out_inner, name="rel_pos_att_flex")


def _torch_triton_rel_pos_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    pos_emb: Tensor,
    *,
    pos_bias_u: Optional[Tensor],
    pos_bias_v: Optional[Tensor],
    att_dropout: float,
    v_feat_dim: Dim,
    qk_feat_dim: Dim,
    kv_spatial_dim: Dim,
    query_spatial_dim: Dim,
    pos_emb_spatial_dim: Dim,
    left_context: Optional[int] = None,
    lookahead: Optional[int] = None,
) -> Optional[Tensor]:
    """
    Packed rel-pos self-attention with post-softmax weight dropout
    via :mod:`returnn.torch.util.rel_pos_att_triton`
    (flash: no bias; FlexAttention: no dropout).
    CUDA only; any layout as-is (explicit per-seq starts + lens).
    A band (``left_context`` / ``lookahead``) goes to the kernel, which then skips the key blocks
    outside it.
    None if not applicable (then the per-seq / once-unpack fallbacks run).
    """
    if not (is_packed(query) and is_packed(key) and is_packed(value)) or is_packed(pos_emb):
        return None
    q_raw, k_raw, v_raw = query.raw_tensor, key.raw_tensor, value.raw_tensor
    if q_raw.inner_backend.name != "torch" or query.device is None or not str(query.device).startswith("cuda"):
        return None
    try:
        from returnn.torch.util import rel_pos_att_triton
    except ImportError:
        return None
    if not rel_pos_att_triton.is_available():
        return None
    if not k_raw.same_packing(v_raw):
        return None
    if kv_spatial_dim != k_raw.orig_dims[-1] or query_spatial_dim != q_raw.orig_dims[-1]:
        return None
    if q_raw.orig_dims[:-1] != k_raw.orig_dims[:-1] or not _same_seq_lens(query_spatial_dim, kv_spatial_dim):
        return None
    if (q_raw.gap, q_raw.align) != (k_raw.gap, k_raw.align) or q_raw.layout_lens is not k_raw.layout_lens:
        return None
    if len(q_raw.orig_dims) != 2:
        return None
    # any layout as-is (per-seq starts + lens, junk frames never touched):
    # no re-layout, the output shares the input packing.
    q_with_bias_u = (query + pos_bias_u) if pos_bias_u is not None else query
    q_with_bias_v = (query + pos_bias_v) if pos_bias_v is not None else query
    if not is_packed(q_with_bias_u) or not is_packed(q_with_bias_v):
        return None
    qu_raw, qv_raw = q_with_bias_u.raw_tensor, q_with_bias_v.raw_tensor
    q_inner, k_inner, v_inner = qu_raw.inner, k_raw.inner, v_raw.inner
    head_dims = [d for d in q_inner.dims if d not in (qu_raw.packed_dim, qk_feat_dim)]
    if len(head_dims) != 1 or head_dims[0].dimension is None:
        return None
    heads_dim = head_dims[0]
    if set(k_inner.dims) != {k_raw.packed_dim, heads_dim, qk_feat_dim}:
        return None
    if set(v_inner.dims) != {v_raw.packed_dim, heads_dim, v_feat_dim}:
        return None
    if not {pos_emb_spatial_dim, qk_feat_dim} <= set(pos_emb.dims) <= {pos_emb_spatial_dim, heads_dim, qk_feat_dim}:
        return None
    q_t = q_inner.copy_transpose([qu_raw.packed_dim, heads_dim, qk_feat_dim]).raw_tensor
    k_t = k_inner.copy_transpose([k_raw.packed_dim, heads_dim, qk_feat_dim]).raw_tensor
    v_t = v_inner.copy_transpose([v_raw.packed_dim, heads_dim, v_feat_dim]).raw_tensor
    q_t, k_t, v_t = _harmonize_qkv_dtypes(q_t, k_t, v_t)
    import torch

    # noinspection PyArgumentList
    if (
        q_t.dtype not in (torch.float16, torch.bfloat16)
        and hasattr(torch, "get_autocast_dtype")  # torch >= 2.4
        and torch.is_autocast_enabled("cuda")
    ):
        # like the flash prep: run in the autocast dtype (the RF raws are often still f32)
        amp_dtype = torch.get_autocast_dtype("cuda")
        if amp_dtype in (torch.float16, torch.bfloat16):
            q_t, k_t, v_t = q_t.to(amp_dtype), k_t.to(amp_dtype), v_t.to(amp_dtype)
    bd_scale = qk_feat_dim.dimension**-0.5
    if rel_pos_att_triton.have_lib_ops():
        # fused position term (matrix b+d, pre-shift): (re)computed INSIDE the op boundary (fwd + bwd),
        # never a graph intermediate --
        # nothing retains one bound-sized (total, heads, 2T-1) buffer per layer for the backward
        qv_t = qv_raw.inner.copy_transpose([qv_raw.packed_dim, heads_dim, qk_feat_dim]).raw_tensor.to(q_t.dtype)
        pos_t = pos_emb.copy_compatible_to_dims_raw((pos_emb_spatial_dim, heads_dim, qk_feat_dim))
        if pos_t.shape[1] != heads_dim.dimension:
            pos_t = pos_t.expand(-1, heads_dim.dimension, -1)
        pos_t = pos_t.to(q_t.dtype)
        bd_t = None
        r_size = pos_t.shape[0]
    else:
        # torch < 2.4 (no torch.library.custom_op): the materialized position term, computed packed
        matrix_bd = rf.matmul(q_with_bias_v, pos_emb, reduce=qk_feat_dim)
        if not is_packed(matrix_bd):
            return None
        bd_raw = matrix_bd.raw_tensor
        bd_inner = bd_raw.inner
        if set(bd_inner.dims) - {heads_dim} != {bd_raw.packed_dim, pos_emb_spatial_dim}:
            return None
        if heads_dim in bd_inner.dims:
            bd_t = bd_inner.copy_transpose([bd_raw.packed_dim, heads_dim, pos_emb_spatial_dim]).raw_tensor
        else:
            bd_t = bd_inner.copy_transpose([bd_raw.packed_dim, pos_emb_spatial_dim]).raw_tensor
            bd_t = bd_t.unsqueeze(1).expand(-1, heads_dim.dimension, -1)
        # pre-scale the bias like the content-based term (the kernel scales only q k^T)
        bd_t = (bd_t * bd_scale).to(q_t.dtype)
        qv_t = pos_t = None
        r_size = bd_t.shape[-1]
    dev_lens = _device_lens(q_raw)
    if dev_lens is not None:
        # Device-lens regime (see _device_lens): recompute starts/lens as pure device ops on every call
        # (async, no host sync, no cache).
        # CUDA-graph capture then records the recompute,
        # so one captured graph replays correctly across varying lengths (<= the buffer bound):
        # the kernel reads starts/lens from device buffers and early-exits per block beyond a seq len.
        # max_len comes from the backed raw shape of the position term / pos_emb (host metadata, no sync);
        # pos_emb must be the centered 2*max_len-1 layout (the rel_pos_self_attention contract).
        if r_size % 2 != 1:
            return None
        max_len = (r_size + 1) // 2
        key = _packing_cache_key("triton_starts_lens_dev", q_raw, q_raw.inner.device)
        hit = _layout_cache.get(key)
        if hit is not None:
            starts, lens = hit
        else:
            starts_rf, _ = _seq_starts_math(q_raw.orig_dims, q_raw.gap, q_raw.align, layout_lens=q_raw.layout_lens)
            if starts_rf is None:
                return None
            starts = starts_rf.raw_tensor.int().flatten()
            lens = dev_lens.raw_tensor.int().flatten()
            _layout_cache.set(key, (starts, lens))
    else:
        # Host-side seq lens: starts/lens/max_len are cached together.
        # the host reads here (int(get_dim_value), copy_to_device) are per-call GPU syncs otherwise,
        # which break CUDA-graph capture;
        # computed once at warm-up, later calls hit the cache -- no sync.
        starts_key = _packing_cache_key("triton_starts_lens", q_raw, query.device)
        hit = _layout_cache.get(starts_key)
        if hit is not None:
            starts, lens, max_len = hit
        else:
            max_len = int(query_spatial_dim.get_dim_value())
            r_size = int(pos_emb_spatial_dim.get_dim_value())
            if r_size != 2 * max_len - 1:
                return None  # only the standard centered layout
            starts_rf, _ = _seq_starts_math(
                q_raw.orig_dims, q_raw.gap, q_raw.align, layout_lens=q_raw.layout_lens, device=query.device
            )
            if starts_rf is None:
                return None
            starts = starts_rf.raw_tensor.int().flatten()
            lens = query_spatial_dim.get_dyn_size_ext_for_device(query.device).raw_tensor.int().flatten()
            _layout_cache.set(starts_key, (starts, lens, max_len))
    try:
        if bd_t is None:
            out_t = rel_pos_att_triton.rel_pos_att_varlen_fused_bd(
                q_t,
                k_t,
                v_t,
                qv_t,
                pos_t,
                starts,
                lens,
                max_len,
                dropout_p=att_dropout,
                bd_scale=bd_scale,
                scale=qk_feat_dim.dimension**-0.5,
                left_context=left_context,
                lookahead=lookahead,
            )
        else:
            out_t = rel_pos_att_triton.rel_pos_att_varlen(
                q_t,
                k_t,
                v_t,
                bd_t,
                starts,
                lens,
                max_len,
                dropout_p=att_dropout,
                scale=qk_feat_dim.dimension**-0.5,
                left_context=left_context,
                lookahead=lookahead,
            )
    except (RuntimeError, NotImplementedError) as exc:
        _warn_fallback_once(
            "rel_pos_self_attention",
            f"Triton varlen kernel failed here ({type(exc).__name__}: {exc})",
            action="using the per-seq / once-unpack fallback",
        )
        return None
    out_inner = Tensor(
        "rel_pos_att_triton",
        dims=[qu_raw.packed_dim, heads_dim, v_feat_dim],
        dtype=qu_raw.inner_backend.get_dtype_name_raw(out_t),
        feature_dim=v_feat_dim,
    )
    out_inner.raw_tensor = out_t
    _count_attention_path("rel_pos_triton")
    return qu_raw.rewrap(out_inner, name="rel_pos_att_triton")


def _torch_triton_chunked_rel_pos_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    pos_emb: Tensor,
    *,
    pos_bias_u: Optional[Tensor],
    pos_bias_v: Optional[Tensor],
    att_dropout: float,
    v_feat_dim: Dim,
    qk_feat_dim: Dim,
    chunk_dim: Dim,
    chunked_time_dim: Dim,
    pos_emb_spatial_dim: Dim,
    chunk_history: int,
    end_chunk_size_dim: Dim,
) -> Optional[Tensor]:
    """
    Packed chunked rel-pos self-attention via :mod:`returnn.torch.util.chunked_rel_pos_att_triton`.
    The packed buffer holds the chunks of a sequence in order, so the kernel reads the history of a chunk
    from that buffer by index and no key or value is replicated per history slot.
    CUDA only, any layout as-is (explicit per-seq starts + lens, so a bounded buffer works too).
    None if not applicable (then the generic composition runs, which stays packed as well).

    :param query: packed over (batch, chunked_time_dim), {..., chunk_dim, heads, qk_feat_dim}, not yet scaled
    :param key: packed like query, {..., chunk_dim, heads, qk_feat_dim}
    :param value: packed like query, {..., chunk_dim, heads, v_feat_dim}
    :param pos_emb: {pos_emb_spatial_dim, [heads,] qk_feat_dim}, relative positional encoding
    :param pos_bias_u: added to query for the content-based term
    :param pos_bias_v: added to query for the position-based term
    :param att_dropout: dropout for attention weights, zero outside training
    :param v_feat_dim: embedding dimension of value
    :param qk_feat_dim: embedding dimension of key and query
    :param chunk_dim: rows of one chunk
    :param chunked_time_dim: the chunks
    :param pos_emb_spatial_dim: relative-position axis of pos_emb
    :param chunk_history: how many previous chunks every chunk attends over
    :param end_chunk_size_dim: rows a previous chunk contributes
    :return: attention output packed like query, or None
    """
    if not (is_packed(query) and is_packed(key) and is_packed(value)) or is_packed(pos_emb):
        return None
    q_raw, k_raw, v_raw = _raw(query), _raw(key), _raw(value)
    if q_raw.inner_backend.name != "torch" or query.device is None or not str(query.device).startswith("cuda"):
        return None
    try:
        from returnn.torch.util import chunked_rel_pos_att_triton as kernel
    except ImportError:
        return None
    if not kernel.supports_geometry(
        chunk_size=chunk_dim.dimension,
        kept_rows=end_chunk_size_dim.dimension,
        key_dim=qk_feat_dim.dimension,
        value_dim=v_feat_dim.dimension,
    ):
        return None
    if len(q_raw.orig_dims) != 2 or q_raw.orig_dims[-1] != chunked_time_dim:
        return None
    if not q_raw.same_packing(k_raw) or not q_raw.same_packing(v_raw):
        return None
    q_with_bias_u = (query + pos_bias_u) if pos_bias_u is not None else query
    q_with_bias_v = (query + pos_bias_v) if pos_bias_v is not None else query
    if not is_packed(q_with_bias_u) or not is_packed(q_with_bias_v):
        return None
    qu_raw = _raw(q_with_bias_u)
    head_dims = [d for d in qu_raw.inner.dims if d not in (qu_raw.packed_dim, chunk_dim, qk_feat_dim)]
    if len(head_dims) != 1 or head_dims[0].dimension is None:
        return None
    (heads_dim,) = head_dims
    if set(k_raw.inner.dims) != {k_raw.packed_dim, chunk_dim, heads_dim, qk_feat_dim}:
        return None
    if set(v_raw.inner.dims) != {v_raw.packed_dim, chunk_dim, heads_dim, v_feat_dim}:
        return None
    if not {pos_emb_spatial_dim, qk_feat_dim} <= set(pos_emb.dims) <= {pos_emb_spatial_dim, heads_dim, qk_feat_dim}:
        return None

    import torch

    scale = qk_feat_dim.dimension**-0.5
    # the kernel scales the content-based term itself, so the position term arrives pre-scaled
    matrix_bd = rf.matmul(q_with_bias_v, pos_emb, reduce=qk_feat_dim) * scale
    if not is_packed(matrix_bd) or not qu_raw.same_packing(_raw(matrix_bd)):
        return None
    n_heads, s_rows = heads_dim.dimension, chunk_dim.dimension

    def _rows(tensor: Tensor, last: Dim) -> torch.Tensor:
        t_raw = _raw(tensor)
        inner = t_raw.inner.copy_compatible_to_dims_raw([t_raw.packed_dim, chunk_dim, heads_dim, last])
        return inner.reshape(-1, n_heads, last.dimension)

    q_t, k_t, v_t = _rows(q_with_bias_u, qk_feat_dim), _rows(key, qk_feat_dim), _rows(value, v_feat_dim)
    bd_t = _rows(matrix_bd, pos_emb_spatial_dim)
    dev = qu_raw.inner.device
    starts_rf, _ = q_raw.seq_starts(device=dev)
    # one packed row is one chunk, so a sequence covers chunk-size kernel rows per packed row
    seq_starts = (starts_rf.raw_tensor.flatten() * s_rows).to(torch.int32)
    seq_lens = (rf.copy_to_device(q_raw.seq_lens, dev).raw_tensor.flatten() * s_rows).to(torch.int32)
    out_t = kernel.chunked_rel_pos_att_autocast(
        q_t,
        k_t,
        v_t,
        bd_t,
        seq_starts,
        seq_lens,
        int(chunked_time_dim.get_dim_value()) * s_rows,
        chunk_size=s_rows,
        kept_rows=end_chunk_size_dim.dimension,
        history=chunk_history,
        dropout_p=att_dropout,
        scale=scale,
    )
    out_inner = Tensor(
        "chunked_rel_pos_att",
        dims=[qu_raw.packed_dim, chunk_dim, heads_dim, v_feat_dim],
        dtype=qu_raw.inner_backend.get_dtype_name_raw(out_t),
        feature_dim=v_feat_dim,
    )
    out_inner.raw_tensor = out_t.reshape(-1, s_rows, n_heads, v_feat_dim.dimension)
    _count_attention_path("chunked_rel_pos_triton")
    return qu_raw.rewrap(out_inner, name="chunked_rel_pos_att")


def _torch_triton_key_range_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    key_start: Optional[Tensor],
    key_end: Tensor,
    dropout_p: float,
    v_feat_dim: Dim,
    qk_feat_dim: Dim,
    kv_spatial_dim: Dim,
    query_spatial_dim: Dim,
    scale: Optional[float],
) -> Optional[Tensor]:
    """
    Attention where every query attends one range of key positions,
    via :mod:`returnn.torch.util.key_range_att_triton` over the packed key buffer:
    only the keys of each range are read, with post-softmax weight dropout.
    Keys and values packed over (batch, kv_spatial_dim), any layout as-is.
    The query packed over (batch, query_spatial_dim), or plain, then it gets packed first
    (e.g. a padded decoder stream over the packed encoder frames).
    Rows of the query buffer outside the sequences attend nothing,
    so bound-sized buffers work (CUDA-graph capture).
    CUDA only. None if not applicable.

    :param query:
    :param key:
    :param value:
    :param key_start: see :func:`Backend.scaled_dot_product_attention_key_ranges`
    :param key_end: see :func:`Backend.scaled_dot_product_attention_key_ranges`
    :param dropout_p: resolved dropout probability, see :func:`_sdpa_dropout_p`
    :param v_feat_dim:
    :param qk_feat_dim:
    :param kv_spatial_dim:
    :param query_spatial_dim:
    :param scale:
    :return: the attention output, packed like the query
    """
    if not (is_packed(key) and is_packed(value)):
        return None
    k_raw = _raw(key)
    if k_raw.inner_backend.name != "torch" or key.device is None or not str(key.device).startswith("cuda"):
        return None
    try:
        from returnn.torch.util import key_range_att_triton
    except ImportError:
        return None
    if not key_range_att_triton.is_available():
        return None
    if len(k_raw.orig_dims) != 2 or k_raw.orig_dims[-1] != kv_spatial_dim:
        return None
    batch_dim = k_raw.orig_dims[0]
    head_dims = [d for d in query.dims if d not in (batch_dim, query_spatial_dim, qk_feat_dim)]
    if len(head_dims) != 1 or head_dims[0].dimension is None:
        return None
    heads_dim = head_dims[0]
    if key.dims_set != {batch_dim, kv_spatial_dim, heads_dim, qk_feat_dim}:
        return None
    if value.dims_set != {batch_dim, kv_spatial_dim, heads_dim, v_feat_dim}:
        return None
    value = _conform_packing(value, k_raw)
    v_raw = _raw(value)
    if not k_raw.same_packing(v_raw):
        return None
    if not is_packed(query):
        lens = query_spatial_dim.dyn_size_ext
        if batch_dim not in query.dims_set or lens is None or lens.dims != (batch_dim,):
            return None
        total_bound = None
        if rf.is_static_traceable():
            # a plain query holds every sequence at the capacity already, so this bound costs nothing extra
            n_seqs = _capacity_n([batch_dim, query_spatial_dim])
            if n_seqs is None or query_spatial_dim.capacity is None:
                return None
            total_bound = n_seqs * query_spatial_dim.capacity
        query = pack(query, dims=[batch_dim, query_spatial_dim], total_bound=total_bound)
    q_raw = _raw(query)
    if q_raw.orig_dims != (batch_dim, query_spatial_dim):
        return None
    ranges = []
    for x in (key_start, key_end):
        if x is not None:
            x = _pack_plain_like(_conform_packing(x, q_raw), q_raw)
            if not is_packed(x) or not q_raw.same_packing(_raw(x)) or _raw(x).inner.dims != (q_raw.packed_dim,):
                return None
            x = rf.cast(_raw(x).inner, "int32")
        ranges.append(x)
    start, end = ranges
    dev = q_raw.inner.device
    # key positions are within the sequence, the kernel takes rows of the key buffer
    seq = _frame_coords(q_raw, batch_dim)
    kv_starts, _ = _seq_starts_math(k_raw.orig_dims, k_raw.gap, k_raw.align, layout_lens=k_raw.layout_lens, device=dev)
    first_row = rf.gather(rf.cast(kv_starts, "int32"), indices=seq, axis=batch_dim)
    n_keys = rf.gather(rf.cast(kv_spatial_dim.get_dyn_size_ext_for_device(dev), "int32"), indices=seq, axis=batch_dim)
    hi = first_row + rf.minimum(rf.maximum(end, 0), n_keys)
    lo = first_row if start is None else first_row + rf.minimum(rf.maximum(start, 0), n_keys)
    mask = _frame_mask(q_raw)
    if mask is not None:
        # gap rows and the tail of a bound-sized buffer get an empty range: no work, zero output, no gradient
        lo, hi = rf.where(mask, lo, 0), rf.where(mask, hi, 0)
    q_t = q_raw.inner.copy_transpose([q_raw.packed_dim, heads_dim, qk_feat_dim]).raw_tensor
    k_t = k_raw.inner.copy_transpose([k_raw.packed_dim, heads_dim, qk_feat_dim]).raw_tensor
    v_t = v_raw.inner.copy_transpose([v_raw.packed_dim, heads_dim, v_feat_dim]).raw_tensor
    q_t, k_t, v_t = _harmonize_qkv_dtypes(q_t, k_t, v_t)
    import torch

    # noinspection PyArgumentList
    if (
        q_t.dtype not in (torch.float16, torch.bfloat16)
        and hasattr(torch, "get_autocast_dtype")  # torch >= 2.4
        and torch.is_autocast_enabled("cuda")
    ):
        # like the rel-pos kernel: run in the autocast dtype (the RF raws are often still f32)
        amp_dtype = torch.get_autocast_dtype("cuda")
        if amp_dtype in (torch.float16, torch.bfloat16):
            q_t, k_t, v_t = q_t.to(amp_dtype), k_t.to(amp_dtype), v_t.to(amp_dtype)
    if q_t.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return None
    try:
        out_t = key_range_att_triton.key_range_att(
            q_t,
            k_t,
            v_t,
            lo.raw_tensor,
            hi.raw_tensor,
            dropout_p=dropout_p,
            scale=qk_feat_dim.dimension**-0.5 if scale is None else scale,
        )
    except (RuntimeError, NotImplementedError) as exc:
        _warn_fallback_once(
            "scaled_dot_product_attention",
            f"Triton key range kernel failed here ({type(exc).__name__}: {exc})",
            action="using the mask and the unpack -> op -> repack fallback",
        )
        return None
    out_inner = Tensor(
        "key_range_att_triton",
        dims=[q_raw.packed_dim, heads_dim, v_feat_dim],
        dtype=q_raw.inner_backend.get_dtype_name_raw(out_t),
        feature_dim=v_feat_dim,
    )
    out_inner.raw_tensor = out_t
    _count_attention_path("key_range_triton")
    return q_raw.rewrap(out_inner, name="key_range_att_triton")


def _jax_triton_rel_pos_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    pos_emb: Tensor,
    *,
    pos_bias_u: Optional[Tensor],
    pos_bias_v: Optional[Tensor],
    att_dropout: float,
    v_feat_dim: Dim,
    qk_feat_dim: Dim,
    kv_spatial_dim: Dim,
    query_spatial_dim: Dim,
    pos_emb_spatial_dim: Dim,
) -> Optional[Tensor]:
    """
    Packed rel-pos self-attention under the JAX backend, on the same Triton kernels as torch.

    The kernels are framework-neutral; only their launcher differs
    (:mod:`returnn.jax.util.rel_pos_att_triton` wraps them in jax.custom_vjp).
    Verified bit-identical to the torch wrapper, forward and all four gradients.

    Materialized position term only -- torch's fused-bd variant is a torch.library custom op.
    None if not applicable, then the caller's fallbacks run.

    :param query:
    :param key:
    :param value:
    :param pos_emb:
    :param pos_bias_u:
    :param pos_bias_v:
    :param att_dropout:
    :param v_feat_dim:
    :param qk_feat_dim:
    :param kv_spatial_dim:
    :param query_spatial_dim:
    :param pos_emb_spatial_dim:
    :return: the attention output, packed like the query
    """
    if not (is_packed(query) and is_packed(key) and is_packed(value)) or is_packed(pos_emb):
        return None
    q_raw, k_raw, v_raw = query.raw_tensor, key.raw_tensor, value.raw_tensor
    if q_raw.inner_backend.name != "jax":
        return None
    # Not the tensor's device: under jit it is a tracer, which has none (see JaxBackend.get_device),
    # and that is exactly the case this path is for. The backend's default device decides.
    if query.device is not None and not str(query.device).startswith("cuda"):
        return None
    import jax

    if jax.devices()[0].platform != "gpu":
        return None
    try:
        from returnn.jax.util import rel_pos_att_triton as jax_rel_pos
    except ImportError:
        return None
    if not k_raw.same_packing(v_raw):
        return None
    if kv_spatial_dim != k_raw.orig_dims[-1] or query_spatial_dim != q_raw.orig_dims[-1]:
        return None
    if q_raw.orig_dims[:-1] != k_raw.orig_dims[:-1] or not _same_seq_lens(query_spatial_dim, kv_spatial_dim):
        return None
    if (q_raw.gap, q_raw.align) != (k_raw.gap, k_raw.align) or q_raw.layout_lens is not k_raw.layout_lens:
        return None
    if len(q_raw.orig_dims) != 2:
        return None

    import jax.numpy as jnp

    q_with_bias_u = (query + pos_bias_u) if pos_bias_u is not None else query
    q_with_bias_v = (query + pos_bias_v) if pos_bias_v is not None else query
    if not is_packed(q_with_bias_u) or not is_packed(q_with_bias_v):
        return None
    qu_raw = q_with_bias_u.raw_tensor
    q_inner, k_inner, v_inner = qu_raw.inner, k_raw.inner, v_raw.inner
    head_dims = [d for d in q_inner.dims if d not in (qu_raw.packed_dim, qk_feat_dim)]
    if len(head_dims) != 1 or head_dims[0].dimension is None:
        return None
    heads_dim = head_dims[0]
    if set(k_inner.dims) != {k_raw.packed_dim, heads_dim, qk_feat_dim}:
        return None
    if set(v_inner.dims) != {v_raw.packed_dim, heads_dim, v_feat_dim}:
        return None
    q_t = q_inner.copy_transpose([qu_raw.packed_dim, heads_dim, qk_feat_dim]).raw_tensor
    k_t = k_inner.copy_transpose([k_raw.packed_dim, heads_dim, qk_feat_dim]).raw_tensor
    v_t = v_inner.copy_transpose([v_raw.packed_dim, heads_dim, v_feat_dim]).raw_tensor

    bd_scale = qk_feat_dim.dimension**-0.5
    if not {pos_emb_spatial_dim, qk_feat_dim} <= set(pos_emb.dims) <= {pos_emb_spatial_dim, heads_dim, qk_feat_dim}:
        return None
    qv_raw = q_with_bias_v.raw_tensor
    if set(qv_raw.inner.dims) != {qv_raw.packed_dim, heads_dim, qk_feat_dim}:
        return None
    # q and qv are indexed by the same rows below, so they must share the packing.
    # The non-fused path got this for free: it derived bd from qv and checked bd's packed dim.
    if not qu_raw.same_packing(qv_raw):
        return None
    # Fused position term: bd is built inside the op, forward and backward,
    # so it never becomes a residual,
    # and nothing retains a (total, heads, 2T-1) buffer per layer.
    # The torch backend does the same, see rel_pos_att_varlen_fused_bd.
    qv_t = qv_raw.inner.copy_transpose([qv_raw.packed_dim, heads_dim, qk_feat_dim]).raw_tensor.astype(q_t.dtype)
    pos_t = pos_emb.copy_compatible_to_dims_raw((pos_emb_spatial_dim, heads_dim, qk_feat_dim))
    if pos_t.shape[1] != heads_dim.dimension:
        pos_t = jnp.broadcast_to(pos_t, (pos_t.shape[0], heads_dim.dimension, pos_t.shape[2]))
    pos_t = pos_t.astype(q_t.dtype)

    max_len = int(query_spatial_dim.get_dim_value())
    if int(pos_emb_spatial_dim.get_dim_value()) != 2 * max_len - 1:
        return None  # only the standard centered layout
    starts_rf, _ = _seq_starts_math(
        q_raw.orig_dims, q_raw.gap, q_raw.align, layout_lens=q_raw.layout_lens, device=query.device
    )
    if starts_rf is None:
        return None
    starts = starts_rf.raw_tensor.astype(jnp.int32).reshape(-1)
    lens = query_spatial_dim.get_dyn_size_ext_for_device(query.device).raw_tensor.astype(jnp.int32).reshape(-1)

    out_t = jax_rel_pos.rel_pos_att_varlen_fused_bd(
        q_t, k_t, v_t, qv_t, pos_t, starts, lens, max_len, att_dropout, 0, bd_scale, bd_scale
    )
    out_inner = Tensor(
        "rel_pos_att_triton",
        dims=[qu_raw.packed_dim, heads_dim, v_feat_dim],
        dtype=qu_raw.inner_backend.get_dtype_name_raw(out_t),
        feature_dim=v_feat_dim,
    )
    out_inner.raw_tensor = out_t
    _count_attention_path("rel_pos_triton_jax")
    return qu_raw.rewrap(out_inner, name="rel_pos_att_triton")


def _packed_sdpa_varlen(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    att_dropout: float,
    v_feat_dim: Dim,
    qk_feat_dim: Dim,
    kv_spatial_dim: Dim,
    query_spatial_dim: Dim,
    is_causal: bool,
    scale: Optional[float],
) -> Optional[Tensor]:
    """
    Packed attention through the backend's varlen kernel (:func:`Backend.sdpa_varlen_raw`),
    for a fully packed query and key/value,
    which may carry different packings (cross-attention).

    Everything here is backend-neutral RF/layout work.
    Only the kernel call goes to the backend,
    which returns None when it has none,
    so the caller falls through to its other paths.

    :param query: packed
    :param key: packed
    :param value: packed, same packing as key
    :param att_dropout:
    :param v_feat_dim:
    :param qk_feat_dim:
    :param kv_spatial_dim:
    :param query_spatial_dim:
    :param is_causal:
    :param scale: qk scale, 1/sqrt(qk_feat_dim) if not given
    :return: the attention output packed like the query, or None
    """
    if not (is_packed(query) and is_packed(key) and is_packed(value)):
        return None
    q_raw, k_raw, v_raw = query.raw_tensor, key.raw_tensor, value.raw_tensor
    if not k_raw.same_packing(v_raw):
        return None
    if kv_spatial_dim != k_raw.orig_dims[-1] or query_spatial_dim != q_raw.orig_dims[-1]:
        return None
    if q_raw.orig_dims[:-1] != k_raw.orig_dims[:-1] or len(q_raw.orig_dims) != 2:
        return None
    if is_causal and not q_raw.same_packing(k_raw):
        # causal needs one shared diagonal, i.e. self-attention
        return None
    q_inner, k_inner, v_inner = q_raw.inner, k_raw.inner, v_raw.inner
    head_dims = [d for d in q_inner.dims if d not in (q_raw.packed_dim, qk_feat_dim)]
    if len(head_dims) != 1 or head_dims[0].dimension is None:
        return None
    heads_dim = head_dims[0]
    if set(k_inner.dims) != {k_raw.packed_dim, heads_dim, qk_feat_dim}:
        return None
    if set(v_inner.dims) != {v_raw.packed_dim, heads_dim, v_feat_dim}:
        return None
    starts_q, lens_q = _packed_seq_starts_lens_raw(q_raw, query_spatial_dim, query.device)
    starts_kv, lens_kv = _packed_seq_starts_lens_raw(k_raw, kv_spatial_dim, query.device)
    if starts_q is None or starts_kv is None:
        return None
    out_t = q_raw.inner_backend.sdpa_varlen_raw(
        query=q_inner.copy_transpose([q_raw.packed_dim, heads_dim, qk_feat_dim]).raw_tensor,
        key=k_inner.copy_transpose([k_raw.packed_dim, heads_dim, qk_feat_dim]).raw_tensor,
        value=v_inner.copy_transpose([v_raw.packed_dim, heads_dim, v_feat_dim]).raw_tensor,
        seq_starts_q=starts_q,
        seq_lens_q=lens_q,
        seq_starts_kv=starts_kv,
        seq_lens_kv=lens_kv,
        max_len_q=int(query_spatial_dim.get_dim_value()),
        max_len_kv=int(kv_spatial_dim.get_dim_value()),
        is_causal=is_causal,
        dropout_p=att_dropout,
        scale=scale if scale is not None else qk_feat_dim.dimension**-0.5,
    )
    if out_t is None:
        return None
    out_inner = Tensor(
        "sdpa_varlen",
        dims=[q_raw.packed_dim, heads_dim, v_feat_dim],
        dtype=q_raw.inner_backend.get_dtype_name_raw(out_t),
        feature_dim=v_feat_dim,
    )
    out_inner.raw_tensor = out_t
    _count_attention_path("sdpa_varlen")
    return q_raw.rewrap(out_inner, name="sdpa_varlen")


def _packed_seq_starts_lens_raw(raw, spatial_dim: Dim, device: Optional[str]):
    """
    :param raw: the packed raw tensor
    :param spatial_dim: its (unpacked) spatial dim
    :param device:
    :return: (starts, lens) as flat int32 raw tensors, or (None, None)
    """
    starts_rf, _ = _seq_starts_math(raw.orig_dims, raw.gap, raw.align, layout_lens=raw.layout_lens, device=device)
    if starts_rf is None:
        return None, None
    batch_dim = raw.orig_dims[0]
    starts = rf.cast(starts_rf, "int32").copy_compatible_to_dims_raw([batch_dim])
    lens = rf.cast(rf.copy_to_device(spatial_dim.dyn_size_ext, device), "int32").copy_compatible_to_dims_raw(
        [batch_dim]
    )
    return starts, lens


def _rel_pos_attention_per_seq(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    pos_emb: Tensor,
    *,
    pos_bias_u: Optional[Tensor],
    pos_bias_v: Optional[Tensor],
    att_dropout: float,
    att_dropout_broadcast: bool,
    v_feat_dim: Dim,
    qk_feat_dim: Dim,
    kv_spatial_dim: Dim,
    query_spatial_dim: Dim,
    pos_emb_spatial_dim: Dim,
    left_context: Optional[int] = None,
    lookahead: Optional[int] = None,
) -> Optional[Tensor]:
    """
    Per-sequence rel-pos self-attention on the packed buffer, no unpack:
    every sequence is a contiguous slice of the dense packed buffer,
    so the standard attention runs per seq (static per-seq dims, incl. the centered
    pos_emb window of size 2*len-1) and the outputs are concatenated back.
    Exact semantics incl. real (weight) dropout; memory sum(len^2) instead of B*T_max^2.
    The simple CPU path -- the Triton kernel is the CUDA fast path (planned).
    None if not applicable (then the once-unpack fallback runs).
    """
    if not (is_packed(query) and is_packed(key) and is_packed(value)) or is_packed(pos_emb):
        return None
    q_raw, k_raw, v_raw = query.raw_tensor, key.raw_tensor, value.raw_tensor
    # query/key/value may each carry their own packed dim; equivalent layouts suffice
    # (one shared lineage in the attention module, but they can also be packed independently)
    if k_raw.orig_dims != v_raw.orig_dims or (k_raw.gap, k_raw.align) != (v_raw.gap, v_raw.align):
        return None
    if k_raw.layout_lens is not v_raw.layout_lens:
        return None
    if len(q_raw.orig_dims) != 2 or q_raw.orig_dims[-1] != query_spatial_dim:
        return None
    # kv is packed alike but over its own (copied) spatial dim, cf. _torch_flex_rel_pos_attention
    if kv_spatial_dim != k_raw.orig_dims[-1] or q_raw.orig_dims[:-1] != k_raw.orig_dims[:-1]:
        return None
    if not _same_seq_lens(query_spatial_dim, kv_spatial_dim):
        return None
    if (q_raw.gap, q_raw.align) != (k_raw.gap, k_raw.align) or q_raw.layout_lens is not k_raw.layout_lens:
        return None
    lens_t = query_spatial_dim.dyn_size_ext
    if lens_t is None or lens_t.dims != (q_raw.orig_dims[0],):
        return None
    orig_q_raw = q_raw
    if q_raw.has_gap_frames:
        query, key, value = regap(query, 0, align=1), regap(key, 0, align=1), regap(value, 0, align=1)
        q_raw = query.raw_tensor
    lens = [int(v) for v in lens_t.raw_tensor.flatten()]
    max_len = max(lens) if lens else 0
    if int(pos_emb_spatial_dim.get_dim_value()) != 2 * max_len - 1:
        return None  # only the standard centered layout is supported
    center = max_len - 1
    outs = []
    off = 0
    for seq_len in lens:
        q_b, q_time = rf.slice(q_raw.inner, axis=q_raw.packed_dim, start=off, end=off + seq_len)
        kv_packed = key.raw_tensor.packed_dim  # kv has its own packed dim (copied spatial dim)
        k_b, kv_time = rf.slice(key.raw_tensor.inner, axis=kv_packed, start=off, end=off + seq_len)
        v_b = rf.slice(
            value.raw_tensor.inner, axis=value.raw_tensor.packed_dim, start=off, end=off + seq_len, out_dim=kv_time
        )[0]
        pos_b, pos_dim = rf.slice(pos_emb, axis=pos_emb_spatial_dim, start=center - (seq_len - 1), end=center + seq_len)
        out_b = Backend.rel_pos_self_attention(
            q_b,
            k_b,
            v_b,
            pos_b,
            pos_bias_u=pos_bias_u,
            pos_bias_v=pos_bias_v,
            att_dropout=att_dropout,
            att_dropout_broadcast=att_dropout_broadcast,
            v_feat_dim=v_feat_dim,
            qk_feat_dim=qk_feat_dim,
            kv_spatial_dim=kv_time,
            query_spatial_dim=q_time,
            pos_emb_spatial_dim=pos_dim,
            left_context=left_context,
            lookahead=lookahead,
        )
        outs.append((out_b, q_time))
        off += seq_len
    inner_new, cat_dim = rf.concat(*outs)
    inner_new, _ = rf.replace_dim(inner_new, in_dim=cat_dim, out_dim=q_raw.packed_dim)
    helper = PackedRawTensor(
        inner=inner_new,
        packed_dim=q_raw.packed_dim,
        orig_dims=q_raw.orig_dims,
        gap=0,
        align=1,
        content_bound=q_raw.content_bound,
    )
    out = helper.rewrap(inner_new, name="rel_pos_att_per_seq")
    _count_attention_path("rel_pos_per_seq")
    # back to the layout and the buffer of the query as it came in
    return _conform_packing(out, orig_q_raw)


def _strided_out_wrapper(
    raw: PackedRawTensor, out_inner: Tensor, out_packed_dim: Dim, out_time: Dim, st: int
) -> Optional[Tensor]:
    """
    Build the outer wrapper for the output of a stride-st op over the packed dim.

    The actual per-seq output spacing is footprint/st (starts are starts/st, all exact by st | align).
    The closed form (out lens, gap', align/st) can express it iff the residual footprint/st - out_len
    is uniform over the seqs -- verified here at runtime (one small host sync),
    which is robust against out-length semantic variants. None if not expressible.
    """
    footprints, seqs_dim = _seq_footprints(raw.orig_dims, raw.gap, raw.align, layout_lens=raw.layout_lens)
    align_out = max(raw.align // st, 1)
    cb_out = _content_bound_strided(raw, st)
    if footprints is None:
        helper = PackedRawTensor(
            inner=out_inner,
            packed_dim=out_packed_dim,
            orig_dims=(out_time,),
            gap=0,
            align=align_out,
            content_bound=cb_out,
        )
        return helper.rewrap(out_inner, name="conv")
    gap_out = raw.gap // st
    if raw.align % st == 0 and _device_lens(raw) is not None:
        # device-lens regime (see _device_lens): skip the verdict entirely
        # (it reads per-batch values on the host -- a sync, and baked-wrong under varying-length replay)
        # and go straight to the always-exact per-seq layout lens, computed on device:
        # layout_len + gap_out = footprint // st (exact: st | align | footprint).
        out_orig_dims = tuple(raw.orig_dims[:-1]) + (out_time,)
        helper = PackedRawTensor(
            inner=out_inner,
            packed_dim=out_packed_dim,
            orig_dims=out_orig_dims,
            gap=gap_out,
            align=align_out,
            layout_lens=footprints // st - gap_out,
            content_bound=cb_out,
        )
        return helper.rewrap(out_inner, name="conv")
    # the closed-form verdict (uniform residual?) is deterministic per packing+stride -> cache it.
    # the check needs host syncs (int/bool of a device tensor), which also break CUDA-graph capture;
    # computed once, cache hits then skip the syncs (faster eager too, capture-safe).
    key = _packing_cache_key("strided_out", raw, out_inner.device) + (st,)
    verdict = _layout_cache.get(key)
    if verdict is None:
        # the verdict reads per-batch values on the host:
        # under static tracing that would bake ONE batch's layout into the trace
        # (or die with a DataDependentOutputException deep in fake tensors),
        # so fail loudly here instead; the device-lens regime above avoids the verdict
        assert not rf.is_static_traceable(), (
            "packed strided conv out: host-sync layout verdict under static tracing;"
            " use the device-lens regime (device-resident seq lens + pack total_bound)"
        )
        # noinspection PyProtectedMember
        if not out_inner._raw_backend.executing_eagerly():
            # graph-mode build (TF): the host reads below are impossible on symbolic tensors;
            # skip the closed-form verdict and take the always-correct explicit re-layout
            # instead (return None -> _extract_strided). Not cached: no data was inspected.
            return None
        lens_out = out_time.dyn_size_ext
        for d in raw.orig_dims[:-1]:
            if d not in lens_out.dims:
                lens_out = rf.expand_dim(lens_out, dim=d)
        if len(raw.orig_dims) > 2:
            lens_out, _ = rf.merge_dims(lens_out, dims=raw.orig_dims[:-1])
        residual = footprints // st - lens_out
        residual0 = int(residual.raw_tensor.flatten()[0])
        if residual0 >= 0 and bool(rf.reduce_all(residual == residual0, axis=list(residual.dims)).raw_tensor):
            verdict = ("uniform", residual0)
        elif len(raw.orig_dims) == 2 and bool(rf.reduce_all(residual >= gap_out, axis=list(residual.dims)).raw_tensor):
            verdict = ("perseq", 0)
        else:
            verdict = ("none", 0)
        _layout_cache.set(key, verdict)
    kind, residual0 = verdict
    if kind == "none":
        return None
    out_orig_dims = tuple(raw.orig_dims[:-1]) + (out_time,)
    if kind == "uniform":
        # uniform residual: expressible as the plain (lens, gap, align) form
        helper = PackedRawTensor(
            inner=out_inner,
            packed_dim=out_packed_dim,
            orig_dims=out_orig_dims,
            gap=residual0,
            align=align_out,
            content_bound=cb_out,
        )
    else:
        # non-uniform residuals (mixed seq-len residuals mod stride): exact via per-seq layout lens,
        # layout_len + gap_out = footprint // st. No re-layout needed.
        helper = PackedRawTensor(
            inner=out_inner,
            packed_dim=out_packed_dim,
            orig_dims=out_orig_dims,
            gap=gap_out,
            align=align_out,
            layout_lens=footprints // st - gap_out,
            content_bound=cb_out,
        )
    return helper.rewrap(out_inner, name="conv")


def _extract_strided(raw: PackedRawTensor, out_inner: Tensor, out_packed_dim: Dim, out_time: Dim, st: int) -> Tensor:
    """
    Re-layout the output of a stride-st op over the packed dim
    into the closed-form (out lens, gap // st, max(align // st, 1)) layout,
    for the case that the raw strided output is not expressible in the closed form
    (the per-seq residuals differ, e.g. mixed seq-len parities at stride 2;
    see :func:`_strided_out_wrapper`).
    The raw strided output has per-seq starts old_start_i // st;
    one gather over the frames moves it into the closed form
    (only int coordinate grids as intermediates, no padded feature-sized data),
    so the result STAYS PACKED and downstream computation continues packed.
    """
    out_orig = tuple(raw.orig_dims[:-1]) + (out_time,)
    others = tuple(out_orig[:-1])
    gap_out = raw.gap // st
    align_out = max(raw.align // st, 1)
    dev = out_inner.device
    new_dim = Dim(_packed_total(out_orig, gap_out, align_out), name="packed_strided")
    new_pos = _clamped_padded_positions(out_orig, gap_out, align_out, out_dim=new_dim, device=dev)
    # per new-buffer frame: its local time coord, and its (flat) seq index
    grid_t = rf.range_over_dim(out_time, device=dev)
    for d in others:
        if d not in grid_t.dims:
            grid_t = rf.expand_dim(grid_t, dim=d)  # broadcast view, ints only
    t_coords = rf.scatter(grid_t, indices=new_pos, indices_dim=list(out_orig), out_dim=new_dim, use_mask=True)
    src = t_coords
    old_starts, seqs_dim = _seq_starts_math(raw.orig_dims, raw.gap, raw.align, layout_lens=raw.layout_lens, device=dev)
    if old_starts is not None:
        seg_grid = None
        for d in others:
            coords = rf.range_over_dim(d, device=dev)
            for o in out_orig:
                if o not in coords.dims:
                    coords = rf.expand_dim(coords, dim=o)
            seg_grid = coords if seg_grid is None else seg_grid * d.get_dim_value_tensor() + coords
        seg = rf.scatter(seg_grid, indices=new_pos, indices_dim=list(out_orig), out_dim=new_dim, use_mask=True)
        old_starts = old_starts // st
        src = rf.gather(old_starts, indices=seg, axis=seqs_dim, clip_to_valid=True) + t_coords
    new_inner = rf.gather(out_inner, indices=src, axis=out_packed_dim, clip_to_valid=True)
    helper = PackedRawTensor(
        inner=new_inner,
        packed_dim=new_dim,
        orig_dims=out_orig,
        gap=gap_out,
        align=align_out,
        content_bound=_content_bound_strided(raw, st),
    )
    return helper.rewrap(new_inner, name="conv")


def _lstm_over_padded_buffer(
    source: Tensor,
    *,
    state_h: Tensor,
    state_c: Tensor,
    ff_weight: Tensor,
    rec_weight: Tensor,
    bias: Optional[Tensor],
    spatial_dim: Dim,
    in_dim: Dim,
    out_dim: Dim,
) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
    """
    Runs one LSTM layer over every frame of a padded buffer, the padded frames included, without a host read and
    as one op under tracing (:func:`returnn.torch.util.padded_lstm.padded_lstm`). Torch only, see
    :func:`PackedBackend.lstm`.

    :return: output [spatial_dim, batch dims..., out_dim] and the state after the last frame of the buffer
    """
    import torch
    from returnn.torch.util.padded_lstm import padded_lstm

    batch_dims = [d for d in source.dims if d not in (spatial_dim, in_dim)]
    source = source.copy_transpose([spatial_dim] + batch_dims + [in_dim])
    state_h = state_h.copy_transpose(batch_dims + [out_dim])
    state_c = state_c.copy_transpose(batch_dims + [out_dim])
    # noinspection PyProtectedMember
    backend = source._raw_backend
    frames, *batch_shape, in_size = backend.get_shape_tuple_raw(source.raw_tensor)
    out_size = out_dim.dimension
    batch_size = math.prod(batch_shape)
    source_raw = torch.reshape(source.raw_tensor, [frames, batch_size, in_size])
    h_raw = torch.reshape(state_h.raw_tensor, [1, batch_size, out_size])
    c_raw = torch.reshape(state_c.raw_tensor, [1, batch_size, out_size])
    bias_raw = None if bias is None else bias.raw_tensor
    out_raw, h_raw, c_raw = padded_lstm(source_raw, h_raw, c_raw, ff_weight.raw_tensor, rec_weight.raw_tensor, bias_raw)

    out = source.copy_template_replace_dim_tag(axis=-1, new_dim_tag=out_dim, name="lstm")
    out.feature_dim = out_dim
    out.dtype = backend.get_dtype_name_raw(out_raw)
    out.raw_tensor = torch.reshape(out_raw, [frames] + batch_shape + [out_size])
    new_h, new_c = state_h.copy_template(), state_c.copy_template()
    new_h.dtype = backend.get_dtype_name_raw(h_raw)
    new_h.raw_tensor = torch.reshape(h_raw, batch_shape + [out_size])
    new_c.dtype = backend.get_dtype_name_raw(c_raw)
    new_c.raw_tensor = torch.reshape(c_raw, batch_shape + [out_size])
    return out, (new_h, new_c)


# We do not expect to ever implement all methods of the Backend interface here --
# only what is profitable on packed data; the rest goes through the generic dim-aware wrapper below.
# noinspection PyAbstractClass
class PackedBackend(Backend[PackedRawTensor]):
    """
    Backend for packed tensors, wrapping any inner backend.

    Selected via the normal raw-tensor-type dispatch;
    the actual computation is delegated to the inner backend of the wrapped tensor.
    """

    name = "packed"
    RawTensorType = PackedRawTensor
    # Win mixed-backend dispatch (get_backend_from_tensors):
    # we can handle plain tensors of the inner backend, but not vice versa.
    dispatch_priority = 1

    @staticmethod
    def executing_eagerly() -> bool:
        """executing eagerly. all inner backends we compose with are eager."""
        return True

    @staticmethod
    def convert_to_tensor(value, *, dims, dtype, sparse_dim=None, feature_dim=None, device=None, name=None) -> Tensor:
        """
        Delegate to the inner backend: a converted constant (numpy array, scalar, raw tensor) is plain,
        not packed. Reached e.g. when a packed input resolves the backend to this one at a creation site,
        such as the mel filterbank matrix in :func:`rf.audio.mel_filterbank`.
        """
        return global_backend.convert_to_tensor(
            value, dims=dims, dtype=dtype, sparse_dim=sparse_dim, feature_dim=feature_dim, device=device, name=name
        )

    @staticmethod
    def get_dtype_name_raw(raw_tensor: PackedRawTensor) -> str:
        """:return: dtype of the packed data"""
        return raw_tensor.inner.dtype

    @staticmethod
    def get_ndim_raw(raw_tensor: PackedRawTensor) -> int:
        """:return: ndim of the virtual (unpacked) view, matching the outer Tensor dims"""
        return raw_tensor.virtual_ndim()

    @staticmethod
    def get_known_shape_raw(raw_tensor: PackedRawTensor) -> Tuple[Optional[int], ...]:
        """:return: shape of the virtual (unpacked) view; dynamic entries are None"""
        return tuple(d.dimension for d in raw_tensor.dims)

    @staticmethod
    def transpose_raw(raw_tensor: PackedRawTensor, perm: Sequence[int]) -> PackedRawTensor:
        """
        transpose. Pure metadata for packed storage:
        the outer dims are semantically unordered, the packed storage order stays canonical.
        No data movement. This makes e.g. copy_compatible_to_dims / copy_transpose work on packed tensors.
        """
        dims = tuple(raw_tensor.dims[i] for i in perm)
        return PackedRawTensor(
            inner=raw_tensor.inner,
            packed_dim=raw_tensor.packed_dim,
            orig_dims=raw_tensor.orig_dims,
            dims=dims,
            gap=raw_tensor.gap,
            align=raw_tensor.align,
            layout_lens=raw_tensor.layout_lens,
            content_bound=raw_tensor.content_bound,
        )

    @staticmethod
    def get_device(x: Tensor) -> Optional[str]:
        """:return: device of the packed data"""
        return _raw(x).inner.device

    @classmethod
    def get_tensor_layout(cls, x: Tensor) -> rf.TensorLayout:
        """:return: layout of ``x``: its packing, and the layout of its packed data"""
        storage = _PackedStorage(_raw(x))
        return rf.TensorLayout(backend=cls, device=storage.inner.device, storage=storage)

    @staticmethod
    def full(
        dims: Sequence[Dim],
        fill_value: Union[RawTensorTypes, Tensor],
        *,
        dtype: str,
        device: Optional[str] = None,
        sparse_dim: Optional[Dim] = None,
        feature_dim: Optional[Dim] = None,
        like: Optional[rf.TensorLayout] = None,
    ) -> Tensor:
        """full -- packed like ``like`` if ``dims`` cover its packed dims, otherwise plain"""
        storage = like.storage
        assert isinstance(storage, _PackedStorage), f"packed full: {like} is not a packed layout"
        storage_dims = storage.storage_dims(dims)
        out = rf.full(
            dims=dims if storage_dims is None else storage_dims,
            fill_value=fill_value,
            dtype=dtype,
            device=device,
            sparse_dim=sparse_dim,
            feature_dim=feature_dim,
            like=storage.inner,
        )
        return out if storage_dims is None else storage.rewrap(out, name="full")

    @staticmethod
    def random(
        *,
        dims: Sequence[Dim],
        dtype: str,
        device: Optional[str] = None,
        sparse_dim: Optional[Dim] = None,
        feature_dim: Optional[Dim] = None,
        distribution: str,
        mean: Optional[Union[int, float, Tensor]] = None,
        stddev: Optional[Union[int, float, Tensor]] = None,
        bound: Optional[Union[int, float, Tensor]] = None,
        minval: Optional[Union[int, float, Tensor]] = None,
        maxval: Optional[Union[int, float, Tensor]] = None,
        seed: Optional[Union[int, Sequence[int], numpy.ndarray]] = None,
        algorithm: Optional[str] = None,
        explicit_state: Optional[Tensor] = None,
        auto_update_state: Optional[bool] = None,
        static: Optional[bool] = None,
        out: Optional[Tensor] = None,
        like: Optional[rf.TensorLayout] = None,
    ) -> Tensor:
        """random -- drawn in the packed storage of ``like`` if ``dims`` cover its packed dims, otherwise plain"""
        assert out is None, "packed random: out not supported"
        storage = like.storage
        assert isinstance(storage, _PackedStorage), f"packed random: {like} is not a packed layout"
        storage_dims = storage.storage_dims(dims)
        res = rf.random(
            dims=dims if storage_dims is None else storage_dims,
            dtype=dtype,
            device=device,
            sparse_dim=sparse_dim,
            feature_dim=feature_dim,
            distribution=distribution,
            mean=mean,
            stddev=stddev,
            bound=bound,
            minval=minval,
            maxval=maxval,
            seed=seed,
            algorithm=algorithm,
            explicit_state=explicit_state,
            auto_update_state=auto_update_state,
            static=static,
            like=storage.inner,
        )
        return res if storage_dims is None else storage.rewrap(res, name=f"random_{distribution}")

    @staticmethod
    def replace_dim(source: Tensor, *, in_dim: Dim, out_dim: Dim) -> Tensor:
        """
        replace_dim. Pure metadata, but unlike the base implementation,
        the packing relation in the wrapper must be updated as well:
        e.g. attention replaces the kv time dim (a packed dim),
        and with a stale packing relation, a later unpack would silently misalign the data.
        """
        raw = _raw(source)
        if not out_dim.is_dim_known():
            out_dim.copy_from(in_dim)
        if (in_dim in raw.orig_dims or in_dim == raw.packed_dim) and not _same_seq_lens(in_dim, out_dim):
            # e.g. the causal-attention kv dim, whose lens are per-step (2D dyn sizes):
            # not the same packing anymore, the metadata replace would misdescribe the storage.
            _warn_fallback_once("replace_dim", f"replacement dim {out_dim} has different seq lens than {in_dim}")
            x = unpack(source)
            # noinspection PyProtectedMember
            return x._raw_backend.replace_dim(x, in_dim=in_dim, out_dim=out_dim)
        out = source.copy_template_replace_dim_tag(
            axis=source.get_axis_from_description(in_dim), new_dim_tag=out_dim, name="replace_dim"
        )
        layout_lens = raw.layout_lens
        if layout_lens is not None and in_dim in layout_lens.dims:
            layout_lens, _ = rf.replace_dim(layout_lens, in_dim=in_dim, out_dim=out_dim)
        if in_dim in raw.orig_dims or in_dim == raw.packed_dim:
            out.raw_tensor = PackedRawTensor(
                inner=raw.inner,
                packed_dim=raw.packed_dim,
                orig_dims=tuple(out_dim if d == in_dim else d for d in raw.orig_dims),
                dims=tuple(out_dim if d == in_dim else d for d in raw.dims),
                gap=raw.gap,
                align=raw.align,
                layout_lens=layout_lens,
                content_bound=raw.content_bound,
            )
        else:
            inner_out, _ = rf.replace_dim(raw.inner, in_dim=in_dim, out_dim=out_dim)
            out.raw_tensor = PackedRawTensor(
                inner=inner_out,
                packed_dim=raw.packed_dim,
                orig_dims=raw.orig_dims,
                dims=tuple(out_dim if d == in_dim else d for d in raw.dims),
                gap=raw.gap,
                align=raw.align,
                layout_lens=layout_lens,
                content_bound=raw.content_bound,
            )
        return out

    @staticmethod
    def stop_gradient(tensor: Tensor) -> Tensor:
        """stop gradient -- on the packed data"""
        raw = _raw(tensor)
        return raw.rewrap(rf.stop_gradient(raw.inner), name="stop_gradient")

    @staticmethod
    def is_finite(x: Tensor) -> Tensor:
        """is finite -- elementwise, on the packed data"""
        raw = _raw(x)
        return raw.rewrap(rf.is_finite(raw.inner), name="is_finite")

    @staticmethod
    def is_infinite(x: Tensor) -> Tensor:
        """is positive or negative infinite -- elementwise, on the packed data"""
        raw = _raw(x)
        return raw.rewrap(rf.is_infinite(raw.inner), name="is_infinite")

    @staticmethod
    def is_neg_infinite(x: Tensor) -> Tensor:
        """is negative infinite -- elementwise, on the packed data"""
        raw = _raw(x)
        return raw.rewrap(rf.is_neg_infinite(raw.inner), name="is_neg_infinite")

    @staticmethod
    def activation_raw(raw_tensor: PackedRawTensor, func: str) -> PackedRawTensor:
        """elementwise -- applied directly on the packed data"""
        inner_out = raw_tensor.inner.copy_template(name=func)
        out_raw = raw_tensor.inner_backend.activation_raw(raw_tensor.inner.raw_tensor, func)
        # dtype from the raw result: e.g. square (aten::pow) is on the autocast fp32 list
        inner_out.dtype = raw_tensor.inner_backend.get_dtype_name_raw(out_raw)
        inner_out.raw_tensor = out_raw
        return PackedRawTensor(
            inner=inner_out,
            packed_dim=raw_tensor.packed_dim,
            orig_dims=raw_tensor.orig_dims,
            gap=raw_tensor.gap,
            align=raw_tensor.align,
            layout_lens=raw_tensor.layout_lens,
            content_bound=raw_tensor.content_bound,
        )

    @staticmethod
    def stft(
        x: Tensor,
        *,
        in_spatial_dim: Dim,
        frame_step: int,
        frame_length: int,
        fft_length: int,
        window_use_frame_length: bool = True,
        align_window_left: bool = True,
        window_enforce_even: bool = True,
        out_spatial_dim: Dim,
        out_dim: Dim,
    ) -> Tensor:
        """
        stft on packed audio. Same idea as the packed conv (:func:`PackedBackend.conv`):
        one inner stft runs over the whole packed buffer as a single long sequence,
        then the strided output (stride = frame_step) is re-layouted into the packed form.
        The framing is valid (no cross-seq padding); every real window lies fully inside its
        own sequence, while the boundary-crossing windows are junk and land in the output gap
        slots (sliced off by the re-layout).
        Requires stride | align (frame_step divides the align, so the seq starts stay on the
        output grid), as for the strided conv. Falls back to the generic (unpack) handling otherwise.
        """
        raw = x.raw_tensor
        opts = dict(
            frame_step=frame_step,
            frame_length=frame_length,
            fft_length=fft_length,
            window_use_frame_length=window_use_frame_length,
            align_window_left=align_window_left,
            window_enforce_even=window_enforce_even,
        )
        st = frame_step
        if (
            isinstance(raw, PackedRawTensor)
            and len(raw.orig_dims) == 2
            and raw.orig_dims[-1] == in_spatial_dim
            and out_spatial_dim.dyn_size_ext is not None
        ):
            if raw.align % st != 0:
                # auto-realign, as in conv/pool: lcm keeps the old align a divisor,
                # the gap is rounded up for align | gap
                new_align = raw.align * st // math.gcd(raw.align, st)
                new_gap = -(-raw.gap // new_align) * new_align
                _warn_fallback_once(
                    "stft",
                    f"packed stft needs frame_step {st} | align (have align {raw.align})"
                    f" -- specify pack(..., align=...) to avoid the extra re-layout",
                    action=f"re-laying out to gap {new_gap} align {new_align} (stft stays packed)",
                    hard=False,
                    is_regap=True,
                )
                x = regap(x, new_gap, align=new_align)
                raw = x.raw_tensor
            out_inner, out_sp, _ = rf.stft(raw.inner, in_spatial_dim=raw.packed_dim, out_dim=out_dim, **opts)
            out = _strided_out_wrapper(raw, out_inner, out_sp, out_spatial_dim, st)
            if out is not None:
                return out
            _warn_fallback_once(
                "stft:strided-out",
                "strided stft output layout not expressible in the (lens, gap, align) form",
                action="re-layouting into the closed form, one extra gather (stft stays packed)",
                hard=False,
            )
            return _extract_strided(raw, out_inner, out_sp, out_spatial_dim, st)
        return _dim_aware_call(
            "stft", (x,), dict(in_spatial_dim=in_spatial_dim, out_spatial_dim=out_spatial_dim, out_dim=out_dim, **opts)
        )

    @staticmethod
    def cast_raw(raw_tensor: PackedRawTensor, dtype: str) -> PackedRawTensor:
        """cast -- on the packed data (elementwise)"""
        inner_out = raw_tensor.inner.copy_template(name="cast")
        inner_out.dtype = dtype
        inner_out.raw_tensor = raw_tensor.inner_backend.cast_raw(raw_tensor.inner.raw_tensor, dtype)
        return PackedRawTensor(
            inner=inner_out,
            packed_dim=raw_tensor.packed_dim,
            orig_dims=raw_tensor.orig_dims,
            gap=raw_tensor.gap,
            align=raw_tensor.align,
            layout_lens=raw_tensor.layout_lens,
            content_bound=raw_tensor.content_bound,
        )

    @classmethod
    def combine(
        cls,
        a: Union[Tensor, Any],
        kind: str,
        b: Union[Tensor, Any],
        *,
        allow_broadcast_all_sources: Optional[bool] = None,
        dim_order: Optional[Sequence[Dim]] = None,
    ) -> Tensor:
        """
        binary op, on the packed data (see :func:`_elementwise_inner_operands`),
        e.g. packed with packed, with a bias or scale, or with an additive mask over (batch, time).
        Packed operands over different sequences: unpack fallback.
        """
        template, inner_operands = _elementwise_inner_operands([a, b])
        if inner_operands is not None:
            a_, b_ = inner_operands
            out = template.rewrap(rf.combine(a_, kind, b_, allow_broadcast_all_sources=True), name=kind)
            _set_feature_dim_like_binop(out, a, b)
            return out
        _warn_fallback_once("combine", "packed operands over different sequences")
        opts = {}
        # note: the native tensor_combine does not accept None for these
        if allow_broadcast_all_sources is not None:
            opts["allow_broadcast_all_sources"] = allow_broadcast_all_sources
        if dim_order is not None:
            opts["dim_order"] = dim_order
        out = rf.combine(_unpack_if_packed(a), kind, _unpack_if_packed(b), **opts)
        return _repack_result(out, template)

    @classmethod
    def compare(
        cls,
        a: Union[Tensor, Any],
        kind: str,
        b: Union[Tensor, Any],
        *,
        allow_broadcast_all_sources: Optional[bool] = None,
        dim_order: Optional[Sequence[Dim]] = None,
    ) -> Tensor:
        """compare, like :func:`combine`"""
        if not any(isinstance(x, Tensor) and is_packed(x) for x in (a, b)):
            # plain helper tensors while the packed backend is the globally selected one
            return _dim_aware_call(
                "compare",
                (a, kind, b),
                dict(allow_broadcast_all_sources=allow_broadcast_all_sources, dim_order=dim_order),
            )
        template, inner_operands = _elementwise_inner_operands([a, b])
        if inner_operands is not None:
            a_, b_ = inner_operands
            out = template.rewrap(rf.compare(a_, kind, b_, allow_broadcast_all_sources=True), name=kind)
            _set_feature_dim_like_binop(out, a, b)
            return out
        _warn_fallback_once("compare", "packed operands over different sequences")
        opts = {}
        # note: the native tensor_compare does not accept None for these
        if allow_broadcast_all_sources is not None:
            opts["allow_broadcast_all_sources"] = allow_broadcast_all_sources
        if dim_order is not None:
            opts["dim_order"] = dim_order
        out = rf.compare(_unpack_if_packed(a), kind, _unpack_if_packed(b), **opts)
        return _repack_result(out, template)

    @staticmethod
    def clip_by_value(
        x: Tensor,
        clip_value_min: Union[Tensor, Any],
        clip_value_max: Union[Tensor, Any],
        *,
        allow_broadcast_all_sources: bool = False,
    ) -> Tensor:
        """clip by value"""
        x = rf.combine(x, "maximum", clip_value_min, allow_broadcast_all_sources=allow_broadcast_all_sources)
        return rf.combine(x, "minimum", clip_value_max, allow_broadcast_all_sources=allow_broadcast_all_sources)

    # noinspection PyShadowingBuiltins
    @staticmethod
    def conv(
        source: Tensor,
        *,
        in_dim: Dim,
        out_dim: Dim,
        in_spatial_dims: Sequence[Dim],
        out_spatial_dims: Optional[Sequence[Dim]] = None,
        filter: Tensor,
        filter_size: Sequence[Dim],
        padding: Union[str, int, Sequence[int]],
        strides: Optional[Union[int, Sequence[int]]] = None,
        dilation_rate: Optional[Union[int, Sequence[int]]] = None,
        groups: Optional[int] = None,
        bias: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Sequence[Dim]]:
        """
        conv. Packed fast path (spatial dim = innermost packed dim, padding "same"/"valid"/int):
        the conv runs directly over the packed buffer as one long sequence,
        using the inter-seq gap as the boundary safety margin (see PackedRawTensor.gap):
        the gap frames are zeroed first, so the windows crossing a sequence boundary
        see exactly the zero padding that the per-sequence conv would produce.
        Every sequence's outputs land exactly at its input start / stride
        (the global output index of window start w is (w + pad_left) / stride;
        for stride > 1 this needs stride-aligned starts, i.e. stride | align, and align | gap):
        "same" stride 1 keeps the layout unchanged; otherwise seq lens and gap change,
        with the resulting layout verified at runtime against the closed form
        (see :func:`_strided_out_wrapper`).
        A depthwise 1-D "same" stride 1 conv on CUDA needs no gap (see :func:`_torch_depthwise_conv_same`).
        """
        raw = source.raw_tensor
        assert isinstance(raw, PackedRawTensor)
        n = len(in_spatial_dims)
        strides_ = list(strides) if isinstance(strides, (list, tuple)) else [strides or 1] * n
        dils_ = list(dilation_rate) if isinstance(dilation_rate, (list, tuple)) else [dilation_rate or 1] * n
        span = (filter_size[0].dimension - 1) * (dils_[0] or 1)  # window span beyond its start, time axis
        st = strides_[0] or 1
        # padding can be a per-spatial-dim list; the time axis entry is the relevant one here
        padding_t = padding[0] if isinstance(padding, (list, tuple)) and padding else padding
        if padding_t == "same":
            pad_l, pad_r = span // 2, (span + 1) // 2
        elif padding_t == "valid":
            pad_l = pad_r = 0
        elif isinstance(padding_t, int):
            pad_l = pad_r = padding_t
        else:
            pad_l = pad_r = None  # unsupported spec
        required_gap = max(pad_l, pad_r) if pad_l is not None else None
        if (
            n == 1
            and st == 1
            and (dils_[0] or 1) == 1
            and padding_t == "same"
            and groups
            and groups == in_dim.dimension == out_dim.dimension
            and in_spatial_dims[0] == raw.orig_dims[-1]
            and not out_spatial_dims
        ):
            out = _torch_depthwise_conv_same(
                source, in_dim=in_dim, out_dim=out_dim, filter=filter, filter_size=filter_size[0], bias=bias
            )
            if out is not None:
                return out, list(in_spatial_dims)
        # note: gap % align == 0 is NOT required: starts stay stride-aligned via the footprints;
        # whether the out layout is expressible is verified at runtime (_strided_out_wrapper).
        if (
            pad_l is not None
            and (st > 1 or raw.gap + span - pad_l - pad_r >= 0)
            and in_spatial_dims[0] == raw.orig_dims[-1]
            and not any(_dim_refs_packed(d, raw) for d in in_spatial_dims[1:])
            and not out_spatial_dims
            and not is_packed(filter)
            and (bias is None or not is_packed(bias))
        ):
            # lcm keeps the old align a divisor; for strided, keep the align | gap convention.
            realign = raw.align % st != 0
            need_align = raw.align * st // math.gcd(raw.align, st) if realign else raw.align
            # max, not required_gap: a realign must not shrink a gap the caller asked for
            need_gap = max(raw.gap, required_gap)
            if st > 1:
                need_gap = -(-need_gap // need_align) * need_align
            if realign or raw.gap < required_gap:
                _warn_fallback_once(
                    "conv",
                    f"packed conv needs gap >= {required_gap} and stride {st} | align"
                    f" (have gap {raw.gap}, align {raw.align})"
                    f" -- specify pack(..., gap=..., align=...) to avoid the extra re-layout",
                    action=f"re-laying out to gap {need_gap} align {need_align} (conv stays packed)",
                    hard=False,
                    is_regap=True,
                )
                source = regap(source, need_gap, align=need_align)
                raw = source.raw_tensor
            inner = raw.inner
            mask = _frame_mask(raw)
            if mask is not None:
                inner = rf.where(mask, inner, 0.0)  # gaps may contain junk from previous elementwise ops
            out_inner, out_sp = rf.conv(
                inner,
                in_dim=in_dim,
                out_dim=out_dim,
                in_spatial_dims=[raw.packed_dim] + list(in_spatial_dims[1:]),
                filter=filter,
                filter_size=filter_size,
                padding=padding,
                strides=strides,
                dilation_rate=dilation_rate,
                groups=groups,
                bias=bias,
            )
            time_dim = in_spatial_dims[0]
            if st == 1 and out_sp[0] == raw.packed_dim:  # "same": layout unchanged
                out = raw.rewrap(out_inner, name="conv")
                return out, [time_dim] + list(out_sp[1:])
            (out_time,) = rf.make_conv_out_spatial_dims(
                [time_dim],
                filter_size=filter_size[0],
                strides=st,
                dilation_rate=dils_[0] or 1,
                # padding can be a per-spatial-dim list; this call is over the time dim only
                padding=padding[0] if isinstance(padding, (list, tuple)) else padding,
            )
            if st == 1:
                # "valid"/int: seq lens and gap change by a constant, starts stay in place.
                # Every seq keeps its slot, so the layout spans as many frames as before,
                # while the conv shortened the buffer by that same constant (it falls behind the
                # last seq). Restore the extent, else the next op meets two buffers of one layout
                # but different lengths.
                out_packed_dim = out_sp[0]
                delta = span - pad_l - pad_r
                if delta > 0:
                    out_inner, (out_packed_dim,) = rf.pad(
                        out_inner, axes=[out_packed_dim], padding=[(0, delta)], value=0.0
                    )
                elif delta < 0:
                    out_inner, out_packed_dim = rf.slice(out_inner, axis=out_packed_dim, start=0, end=delta)
                helper = PackedRawTensor(
                    inner=out_inner,
                    packed_dim=out_packed_dim,
                    orig_dims=tuple(raw.orig_dims[:-1]) + (out_time,),
                    gap=raw.gap + span - pad_l - pad_r,
                    align=raw.align,
                    # constant footprints: the layout lens shift by the same content-len delta
                    layout_lens=(raw.layout_lens + pad_l + pad_r - span) if raw.layout_lens is not None else None,
                    # content shrinks (or stays) per seq -> keeping the bound is a safe overestimate
                    content_bound=raw.content_bound,
                )
                out = helper.rewrap(out_inner, name="conv")
                return out, [out_time] + list(out_sp[1:])
            out = _strided_out_wrapper(raw, out_inner, out_sp[0], out_time, st)
            if out is not None:
                return out, [out_time] + list(out_sp[1:])
            # out layout not expressible in closed form (unusual out-len semantics): extract to padded
            _warn_fallback_once(
                "conv:strided-out",
                "strided conv output layout not expressible in the (lens, gap, align) form",
                action="re-layouting into the closed form, one extra gather (conv stays packed)",
                hard=False,
            )
            return (
                _extract_strided(raw, out_inner, out_sp[0], out_time, st),
                [out_time] + list(out_sp[1:]),
            )
        return _dim_aware_call(
            "conv",
            (source,),
            dict(
                in_dim=in_dim,
                out_dim=out_dim,
                in_spatial_dims=in_spatial_dims,
                out_spatial_dims=out_spatial_dims,
                filter=filter,
                filter_size=filter_size,
                padding=padding,
                strides=strides,
                dilation_rate=dilation_rate,
                groups=groups,
                bias=bias,
            ),
        )

    @classmethod
    def scaled_dot_product_attention(
        cls,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        *,
        attention_mask: Optional[Tensor] = None,
        att_dropout: float = 0.0,
        att_dropout_broadcast: bool,
        v_feat_dim: Dim,
        qk_feat_dim: Dim,
        kv_spatial_dim: Dim,
        query_spatial_dim: Dim,
        is_causal: bool = False,
        scale: Optional[float] = None,
    ):
        """
        Scaled dot-product attention. Torch specialization:
        torch SDPA over nested (jagged) tensors built directly from the packed layout
        (no external package, flash varlen internally), incl. is_causal;
        see :func:`_torch_sdpa_varlen_attention`.
        Generic fallback otherwise (which then uses the packed matmul/softmax handling).
        """
        dropout_p = _sdpa_dropout_p(att_dropout, att_dropout_broadcast)
        if is_packed(key) and is_packed(value) and not is_packed(query):
            # Keys which have a row per query, e.g. every query with the run of keys of its own group
            # (rf.dot_attention with max_group_size): a plain query follows their packing,
            # then this is the chunk-local case below.
            k_raw = _raw(key)
            att_dims = [kv_spatial_dim, query_spatial_dim, qk_feat_dim, v_feat_dim]
            if set(k_raw.orig_dims) <= query.dims_set and not any(
                _dim_refs_packed(d, k_raw) for d in att_dims if d is not None
            ):
                query = _pack_plain_like(query, k_raw)
        if is_packed(query) and is_packed(key) and is_packed(value):
            # Chunk-local attention: every attention axis (kv, query spatial, feat) is a plain dim,
            # the packed dims are pure batch dims (e.g. (batch, chunked time) with per-chunk axes).
            # The varlen/flex paths only handle attention along the packed axis, so they cannot
            # serve this; running on the inner buffers is exact and keeps everything packed.
            # The operands are conformed first: the mem-chunks re-layouts mint distinct
            # (but layout-equal) packings for k and v.
            q_raw = _raw(query)
            att_dims = [kv_spatial_dim, query_spatial_dim, qk_feat_dim, v_feat_dim]
            if not any(_dim_refs_packed(d, q_raw) for d in att_dims if d is not None):
                key = _conform_packing(key, q_raw)
                value = _conform_packing(value, q_raw)
                mask_ = attention_mask
                if isinstance(mask_, Tensor):
                    mask_ = _pack_plain_like(_conform_packing(mask_, q_raw), q_raw)
                k_raw, v_raw = _raw(key), _raw(value)
                if q_raw.same_packing(k_raw) and q_raw.same_packing(v_raw):
                    if isinstance(mask_, Tensor) and is_packed(mask_):
                        mask_ = _raw(mask_).inner
                    inner_out = q_raw.inner_backend.scaled_dot_product_attention(
                        q_raw.inner,
                        k_raw.inner,
                        v_raw.inner,
                        attention_mask=mask_,
                        att_dropout=att_dropout,
                        att_dropout_broadcast=att_dropout_broadcast,
                        v_feat_dim=v_feat_dim,
                        qk_feat_dim=qk_feat_dim,
                        kv_spatial_dim=kv_spatial_dim,
                        query_spatial_dim=query_spatial_dim,
                        is_causal=is_causal,
                        scale=scale,
                    )
                    return q_raw.rewrap(inner_out, name="scaled_dot_product_attention")
        if _att_fast_paths_enabled("scaled_dot_product_attention") and attention_mask is None and dropout_p is not None:
            if not is_packed(query) and is_packed(key) and is_packed(value) and not is_causal:
                k_raw = _raw(key)
                batch_dims = k_raw.orig_dims[:-1]
                if (
                    len(batch_dims) == 1
                    and query_spatial_dim in query.dims_set
                    and query_spatial_dim.dyn_size_ext is not None
                    and set(query_spatial_dim.dyn_size_ext.dims) == set(batch_dims)
                ):
                    # Mixed operands (e.g. cross-attention: padded queries over the packed encoder):
                    # pack the queries on the fly (one scatter), run the fully-packed varlen path,
                    # unpack the output -- instead of the generic path's per-layer
                    # unpack -> op -> repack of the KV side.
                    query_packed = pack(query, dims=list(batch_dims) + [query_spatial_dim])
                    out = cls.scaled_dot_product_attention(
                        query_packed,
                        key,
                        value,
                        attention_mask=None,
                        att_dropout=att_dropout,
                        att_dropout_broadcast=att_dropout_broadcast,
                        v_feat_dim=v_feat_dim,
                        qk_feat_dim=qk_feat_dim,
                        kv_spatial_dim=kv_spatial_dim,
                        query_spatial_dim=query_spatial_dim,
                        is_causal=is_causal,
                        scale=scale,
                    )
                    return unpack(out)
            # A backend varlen kernel, if it has one (jax: Triton; torch keeps its richer path
            # below, which also covers the non-CUDA and dtype cases this one does not).
            out = _packed_sdpa_varlen(
                query,
                key,
                value,
                att_dropout=dropout_p,
                v_feat_dim=v_feat_dim,
                qk_feat_dim=qk_feat_dim,
                kv_spatial_dim=kv_spatial_dim,
                query_spatial_dim=query_spatial_dim,
                is_causal=is_causal,
                scale=scale,
            )
            if out is not None:
                return out
            # Preferred: the direct flash varlen kernels (inside _torch_sdpa_varlen_attention;
            # 2x faster than flex at model level, native dropout).
            # Fallbacks: without dropout, flex over eager NJT
            # (allow_njt=False -> None when flash is not available);
            # with dropout, eager NJT (correct, flex has no dropout).
            out = _torch_sdpa_varlen_attention(
                query,
                key,
                value,
                qk_feat_dim=qk_feat_dim,
                v_feat_dim=v_feat_dim,
                kv_spatial_dim=kv_spatial_dim,
                is_causal=is_causal,
                dropout_p=dropout_p,
                scale=scale,
                allow_njt=bool(dropout_p),
            )
            if out is not None:
                return out
            if not dropout_p:
                out = _torch_flex_doc_attention(
                    query,
                    key,
                    value,
                    qk_feat_dim=qk_feat_dim,
                    v_feat_dim=v_feat_dim,
                    kv_spatial_dim=kv_spatial_dim,
                    query_spatial_dim=query_spatial_dim,
                    is_causal=is_causal,
                    scale=scale,
                )
                if out is not None:
                    return out
        else:
            _sdpa_no(
                "attention_mask given"
                if attention_mask is not None
                else "att_dropout with broadcast (legacy) or dynamic train flag"
            )
        if is_packed(query) or is_packed(key) or is_packed(value):
            # No packed fast path applies (flash varlen: cuda bf16/fp16 only;
            # NJT / flex: torch-version and device limits; or mask / legacy dropout).
            # The generic path's quadratic energy matmul is inherently un-packable,
            # so the ONLY correct route is unpack -> padded attention -> repack --
            # gated like every hard fallback (raises unless explicitly allowed).
            _warn_fallback_once(
                "scaled_dot_product_attention",
                "no packed fast path here (flash varlen: cuda bf16/fp16; NJT/flex: torch/device limits;"
                " or attention_mask / legacy broadcast dropout / dynamic train flag)",
            )
            q_raw = _raw(query) if is_packed(query) else None
            query_u = unpack(query) if is_packed(query) else query
            key_u = unpack(key) if is_packed(key) else key
            value_u = unpack(value) if is_packed(value) else value
            out = Backend.scaled_dot_product_attention(
                query_u,
                key_u,
                value_u,
                attention_mask=attention_mask,
                att_dropout=att_dropout,
                att_dropout_broadcast=att_dropout_broadcast,
                v_feat_dim=v_feat_dim,
                qk_feat_dim=qk_feat_dim,
                kv_spatial_dim=kv_spatial_dim,
                query_spatial_dim=query_spatial_dim,
                is_causal=is_causal,
                scale=scale,
            )
            if q_raw is not None:
                # the output follows the query packing
                out = _repack_result(out, q_raw)
            return out
        return Backend.scaled_dot_product_attention(
            query,
            key,
            value,
            attention_mask=attention_mask,
            att_dropout=att_dropout,
            att_dropout_broadcast=att_dropout_broadcast,
            v_feat_dim=v_feat_dim,
            qk_feat_dim=qk_feat_dim,
            kv_spatial_dim=kv_spatial_dim,
            query_spatial_dim=query_spatial_dim,
            is_causal=is_causal,
            scale=scale,
        )

    @classmethod
    def scaled_dot_product_attention_key_ranges(
        cls,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        *,
        key_start: Optional[Tensor],
        key_end: Tensor,
        att_dropout: float = 0.0,
        att_dropout_broadcast: bool,
        v_feat_dim: Dim,
        qk_feat_dim: Dim,
        kv_spatial_dim: Dim,
        query_spatial_dim: Dim,
        scale: Optional[float] = None,
    ):
        """
        Attention where every query attends one range of key positions.
        Packed specialization: the Triton kernel over the packed key buffer
        (:func:`_torch_triton_key_range_attention`), which reads only the keys of each range,
        has dropout and runs on bound-sized buffers (CUDA-graph capture).
        Otherwise the generic mask path, i.e. the attention with a mask,
        which has no packed fast path (see :func:`scaled_dot_product_attention`).
        """
        dropout_p = _sdpa_dropout_p(att_dropout, att_dropout_broadcast)
        if _att_fast_paths_enabled("scaled_dot_product_attention") and dropout_p is not None:
            out = _torch_triton_key_range_attention(
                query,
                key,
                value,
                key_start=key_start,
                key_end=key_end,
                dropout_p=dropout_p,
                v_feat_dim=v_feat_dim,
                qk_feat_dim=qk_feat_dim,
                kv_spatial_dim=kv_spatial_dim,
                query_spatial_dim=query_spatial_dim,
                scale=scale,
            )
            if out is not None:
                return out
        return super().scaled_dot_product_attention_key_ranges(
            query,
            key,
            value,
            # a plain mask over (queries, keys), the queries unpacked later if they are
            key_start=_unpack_if_packed(key_start),
            key_end=_unpack_if_packed(key_end),
            att_dropout=att_dropout,
            att_dropout_broadcast=att_dropout_broadcast,
            v_feat_dim=v_feat_dim,
            qk_feat_dim=qk_feat_dim,
            kv_spatial_dim=kv_spatial_dim,
            query_spatial_dim=query_spatial_dim,
            scale=scale,
        )

    @classmethod
    def rel_pos_self_attention(
        cls,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        pos_emb: Tensor,
        *,
        pos_bias_u: Optional[Tensor],
        pos_bias_v: Optional[Tensor],
        att_dropout: float = 0.0,
        att_dropout_broadcast: bool,
        v_feat_dim: Dim,
        qk_feat_dim: Dim,
        kv_spatial_dim: Dim,
        query_spatial_dim: Dim,
        pos_emb_spatial_dim: Dim,
        left_context: Optional[int] = None,
        lookahead: Optional[int] = None,
    ):
        """
        Self-attention with relative positional encoding.
        Packed specialization: prefer our Triton varlen kernel (:func:`_torch_triton_rel_pos_attention`)
        over the packed buffer.
        It indexes per-seq valid frames,
        so it also runs on a bounded (static) buffer for CUDA-graph capture.
        FlexAttention (:func:`_torch_flex_rel_pos_attention`, document block mask + matrix b+d as score_mod)
        is the fallback when the Triton kernel is unavailable/unsupported and dropout is inactive
        (Flex has no dropout support).
        Otherwise the per-seq / once-unpack path runs.
        """
        dropout_active = False
        if att_dropout:
            train_flag = rf.get_run_ctx().is_train_flag_enabled(func=rf.dropout)
            # for a dynamic (tensor) train flag, conservatively assume training
            dropout_active = train_flag if isinstance(train_flag, bool) else True
        # Prefer our own Triton varlen kernel:
        # fastest CUDA path,
        # and the only one that runs on a bounded (static, over-allocated) packed buffer
        # -- it indexes per-seq valid frames, so junk/gap frames are never read.
        # (FlexAttention instead sizes its block mask to the exact total,
        # which a fixed CUDA-graph buffer breaks.)
        # It expresses no-dropout and per-element (non-broadcast) dropout;
        # broadcast dropout it cannot, so only that case skips it.
        if _att_fast_paths_enabled("rel_pos_self_attention") and not (dropout_active and att_dropout_broadcast):
            out = _torch_triton_rel_pos_attention(
                query,
                key,
                value,
                pos_emb,
                pos_bias_u=pos_bias_u,
                pos_bias_v=pos_bias_v,
                att_dropout=att_dropout if dropout_active else 0.0,
                v_feat_dim=v_feat_dim,
                qk_feat_dim=qk_feat_dim,
                kv_spatial_dim=kv_spatial_dim,
                query_spatial_dim=query_spatial_dim,
                pos_emb_spatial_dim=pos_emb_spatial_dim,
                left_context=left_context,
                lookahead=lookahead,
            )
            if out is not None:
                return out
        band = left_context is not None or lookahead is not None
        # FlexAttention fallback (no dropout support), so only when dropout is inactive.
        # A band it cannot serve: its document block mask says seq membership only,
        # and it is unusable under graph capture anyway (block mask sized to the exact total).
        if _att_fast_paths_enabled("rel_pos_self_attention") and not dropout_active and not band:
            out = _torch_flex_rel_pos_attention(
                query,
                key,
                value,
                pos_emb,
                pos_bias_u=pos_bias_u,
                pos_bias_v=pos_bias_v,
                v_feat_dim=v_feat_dim,
                qk_feat_dim=qk_feat_dim,
                kv_spatial_dim=kv_spatial_dim,
                query_spatial_dim=query_spatial_dim,
                pos_emb_spatial_dim=pos_emb_spatial_dim,
            )
            if out is not None:
                return out
        else:
            _flex_no(
                "band given (FlexAttention has no band support here)"
                if band
                else "att_dropout active in training (FlexAttention has no dropout support)"
            )
        if _att_fast_paths_enabled("rel_pos_self_attention") and not band:
            # JAX: the same Triton kernels as the torch path above, via jax.custom_vjp
            out = _jax_triton_rel_pos_attention(
                query,
                key,
                value,
                pos_emb,
                pos_bias_u=pos_bias_u,
                pos_bias_v=pos_bias_v,
                att_dropout=att_dropout,
                v_feat_dim=v_feat_dim,
                qk_feat_dim=qk_feat_dim,
                kv_spatial_dim=kv_spatial_dim,
                query_spatial_dim=query_spatial_dim,
                pos_emb_spatial_dim=pos_emb_spatial_dim,
            )
            if out is not None:
                return out
        if (
            _att_fast_paths_enabled("rel_pos_self_attention")
            and not rf.is_static_traceable()
            and is_packed(query)
            and query.raw_tensor.inner.device == "cpu"
        ):
            # CPU: per-seq slice loop over the packed buffer, no unpack.
            # Not under static tracing: the per-seq loop reads data-dependent host values
            # (per-seq lens as Python ints), which cannot be traced
            # (the planned Triton kernel is the CUDA fast path)
            out = _rel_pos_attention_per_seq(
                query,
                key,
                value,
                pos_emb,
                pos_bias_u=pos_bias_u,
                pos_bias_v=pos_bias_v,
                att_dropout=att_dropout,
                att_dropout_broadcast=att_dropout_broadcast,
                v_feat_dim=v_feat_dim,
                qk_feat_dim=qk_feat_dim,
                kv_spatial_dim=kv_spatial_dim,
                query_spatial_dim=query_spatial_dim,
                pos_emb_spatial_dim=pos_emb_spatial_dim,
                left_context=left_context,
                lookahead=lookahead,
            )
            if out is not None:
                return out
        # Single unpack around the whole attention (instead of per-op unpack round trips inside):
        # the padded intermediates exist only within the attention block,
        # where the O(B * T^2) score matrix is materialized anyway.
        # Gated like every hard fallback (see scaled_dot_product_attention):
        # silently unpacking the whole attention would eat the packed gains.
        if is_packed(query) or is_packed(key) or is_packed(value):
            _warn_fallback_once(
                "rel_pos_self_attention",
                "no packed fast path here (Triton varlen: cuda; flex: torch/device limits; per-seq: cpu)",
            )
        template = query.raw_tensor if is_packed(query) else None
        out = Backend.rel_pos_self_attention(
            unpack(query),
            unpack(key),
            unpack(value),
            unpack(pos_emb),
            pos_bias_u=unpack(pos_bias_u) if pos_bias_u is not None else None,
            pos_bias_v=unpack(pos_bias_v) if pos_bias_v is not None else None,
            att_dropout=att_dropout,
            att_dropout_broadcast=att_dropout_broadcast,
            v_feat_dim=v_feat_dim,
            qk_feat_dim=qk_feat_dim,
            kv_spatial_dim=kv_spatial_dim,
            query_spatial_dim=query_spatial_dim,
            pos_emb_spatial_dim=pos_emb_spatial_dim,
            left_context=left_context,
            lookahead=lookahead,
        )
        return _repack_result(out, template) if template is not None else out

    @classmethod
    def chunked_rel_pos_self_attention(
        cls,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        pos_emb: Tensor,
        *,
        pos_bias_u: Optional[Tensor],
        pos_bias_v: Optional[Tensor],
        att_dropout: float = 0.0,
        att_dropout_broadcast: bool,
        v_feat_dim: Dim,
        qk_feat_dim: Dim,
        chunk_dim: Dim,
        chunked_time_dim: Dim,
        hist_dim: Dim,
        pos_emb_spatial_dim: Dim,
        chunk_history: int,
        end_chunk_size_dim: Dim,
    ):
        """
        Chunked self-attention with relative positional encoding.
        Packed specialization which prefers our Triton kernel
        (:func:`_torch_triton_chunked_rel_pos_attention`) over the packed chunk buffer, since it reads the
        history of a chunk from that buffer by index and runs on a bounded buffer for CUDA-graph capture.
        The generic composition is the fallback, which stays packed as well but materializes that history.
        """
        shared = dict(
            pos_bias_u=pos_bias_u,
            pos_bias_v=pos_bias_v,
            v_feat_dim=v_feat_dim,
            qk_feat_dim=qk_feat_dim,
            chunk_dim=chunk_dim,
            chunked_time_dim=chunked_time_dim,
            pos_emb_spatial_dim=pos_emb_spatial_dim,
            chunk_history=chunk_history,
            end_chunk_size_dim=end_chunk_size_dim,
        )
        generic = dict(shared, att_dropout=att_dropout, att_dropout_broadcast=att_dropout_broadcast, hist_dim=hist_dim)
        dropout_active = False
        if att_dropout:
            train_flag = rf.get_run_ctx().is_train_flag_enabled(func=rf.dropout)
            if not isinstance(train_flag, bool):
                # a dynamic train flag decides per call, which only the generic composition expresses
                return Backend.chunked_rel_pos_self_attention(query, key, value, pos_emb, **generic)
            dropout_active = train_flag
        # the kernel expresses no dropout and per-element dropout, broadcast dropout it cannot
        if _att_fast_paths_enabled("chunked_rel_pos_self_attention") and not (dropout_active and att_dropout_broadcast):
            out = _torch_triton_chunked_rel_pos_attention(
                query, key, value, pos_emb, att_dropout=att_dropout if dropout_active else 0.0, **shared
            )
            if out is not None:
                return out
        return Backend.chunked_rel_pos_self_attention(query, key, value, pos_emb, **generic)

    @staticmethod
    def pool(
        source: Tensor,
        *,
        mode: str,
        pool_size: Sequence[int],
        padding: Union[str, int, Sequence[int]] = "valid",
        dilation_rate: Union[Sequence[int], int] = 1,
        strides: Sequence[int],
        in_spatial_dims: Sequence[Dim],
        out_spatial_dims: Optional[Sequence[Dim]] = None,
    ) -> Tuple[Tensor, Sequence[Dim]]:
        """
        pool. Packed fast path, same machinery as :func:`PackedBackend.conv`:
        runs directly over the packed buffer; gap frames are filled with the pool-neutral value
        (-inf for max, 0 otherwise), so boundary windows behave like the per-sequence pool.
        """
        raw = source.raw_tensor
        assert isinstance(raw, PackedRawTensor)
        n = len(in_spatial_dims)
        strides_ = list(strides) if isinstance(strides, (list, tuple)) else [strides] * n
        dils_ = list(dilation_rate) if isinstance(dilation_rate, (list, tuple)) else [dilation_rate or 1] * n
        span = (pool_size[0] - 1) * (dils_[0] or 1)
        st = strides_[0] or 1
        # padding can be a per-spatial-dim list; the time axis entry is the relevant one here
        padding_t = padding[0] if isinstance(padding, (list, tuple)) and padding else padding
        if padding_t == "same":
            pad_l, pad_r = span // 2, (span + 1) // 2
        elif padding_t == "valid":
            pad_l = pad_r = 0
        elif isinstance(padding_t, int):
            pad_l = pad_r = padding_t
        else:
            pad_l = pad_r = None
        required_gap = max(pad_l, pad_r) if pad_l is not None else None
        if (
            pad_l is not None
            and (st > 1 or raw.gap + span - pad_l - pad_r >= 0)
            and in_spatial_dims[0] == raw.orig_dims[-1]
            and not any(_dim_refs_packed(d, raw) for d in in_spatial_dims[1:])
            and not out_spatial_dims
        ):
            # lcm keeps the old align a divisor; for strided, keep the align | gap convention.
            realign = raw.align % st != 0
            need_align = raw.align * st // math.gcd(raw.align, st) if realign else raw.align
            # max, not required_gap: a realign must not shrink a gap the caller asked for
            need_gap = max(raw.gap, required_gap)
            if st > 1:
                need_gap = -(-need_gap // need_align) * need_align
            if realign or raw.gap < required_gap:
                _warn_fallback_once(
                    "pool",
                    f"packed pool needs gap >= {required_gap} and stride {st} | align"
                    f" (have gap {raw.gap}, align {raw.align})"
                    f" -- specify pack(..., gap=..., align=...) to avoid the extra re-layout",
                    action=f"re-laying out to gap {need_gap} align {need_align} (pool stays packed)",
                    hard=False,
                    is_regap=True,
                )
                source = regap(source, need_gap, align=need_align)
                raw = source.raw_tensor
            inner = raw.inner
            if required_gap:
                # boundary windows read the gap: fill with the pool-neutral value
                mask = _frame_mask(raw)
                if mask is not None:
                    inner = rf.where(mask, inner, float("-inf") if mode == "max" else 0.0)
            out_inner, out_sp = raw.inner_backend.pool(
                inner,
                mode=mode,
                pool_size=pool_size,
                padding=padding,
                dilation_rate=dilation_rate,
                strides=strides,
                in_spatial_dims=[raw.packed_dim] + list(in_spatial_dims[1:]),
            )
            time_dim = in_spatial_dims[0]
            if st == 1 and out_sp[0] == raw.packed_dim:  # "same" stride 1: layout unchanged
                out = raw.rewrap(out_inner, name="pool")
                return out, [time_dim] + list(out_sp[1:])
            (out_time,) = rf.make_conv_out_spatial_dims(
                [time_dim],
                filter_size=pool_size[0],
                strides=st,
                dilation_rate=dils_[0] or 1,
                # padding can be a per-spatial-dim list; this call is over the time dim only
                padding=padding[0] if isinstance(padding, (list, tuple)) else padding,
            )
            if st == 1:
                helper = PackedRawTensor(
                    inner=out_inner,
                    packed_dim=out_sp[0],
                    orig_dims=tuple(raw.orig_dims[:-1]) + (out_time,),
                    gap=raw.gap + span - pad_l - pad_r,
                    align=raw.align,
                    # constant footprints: the layout lens shift by the same content-len delta
                    layout_lens=(raw.layout_lens + pad_l + pad_r - span) if raw.layout_lens is not None else None,
                    # content shrinks (or stays) per seq -> keeping the bound is a safe overestimate
                    content_bound=raw.content_bound,
                )
                out = helper.rewrap(out_inner, name="pool")
                return out, [out_time] + list(out_sp[1:])
            out = _strided_out_wrapper(raw, out_inner, out_sp[0], out_time, st)
            if out is not None:
                return out, [out_time] + list(out_sp[1:])
            _warn_fallback_once(
                "pool:strided-out",
                "strided pool output layout not expressible in the (lens, gap, align) form",
                action="re-layouting into the closed form, one extra gather (pool stays packed)",
                hard=False,
            )
            return (
                _extract_strided(raw, out_inner, out_sp[0], out_time, st),
                [out_time] + list(out_sp[1:]),
            )
        return _dim_aware_call(
            "pool",
            (source,),
            dict(
                mode=mode,
                pool_size=pool_size,
                padding=padding,
                dilation_rate=dilation_rate,
                strides=strides,
                in_spatial_dims=in_spatial_dims,
                out_spatial_dims=out_spatial_dims,
            ),
        )

    @staticmethod
    def pad(
        source: Tensor,
        *,
        axes: Sequence[Dim],
        padding: Sequence[Tuple[Union[Dim, int, Tensor], Union[Dim, int, Tensor]]],
        out_dims: Sequence[Dim],
        handle_dynamic_dims: bool,
        mode: str = "constant",
        value: Optional[Union[Any, Tensor]] = None,
    ) -> Tensor:
        """
        pad. Packed fast path for left/right-padding the innermost packed dim (constant mode):
        a layout change -- the new frames come out of the gap
        (footprints and seq starts unchanged: per-seq (len, gap) -> (len + p, gap - p)).
        Right pad: in-place, the pad value is written into the claimed slots
        (e.g. the consistent-"same" padding of strided pools).
        Left pad (e.g. the BOS shift of decoder inputs): the seq starts stay fixed,
        so the content of EVERY seq shifts by the same global offset
        -> one gather along the packed dim, stays packed.
        """
        raw = source.raw_tensor
        assert isinstance(raw, PackedRawTensor)
        time_dim = raw.orig_dims[-1]
        if time_dim in list(axes) and mode == "constant":
            i = list(axes).index(time_dim)
            pad_l, pad_r = padding[i]
            pad_l = pad_l.dimension if isinstance(pad_l, Dim) else pad_l
            pad_r = pad_r.dimension if isinstance(pad_r, Dim) else pad_r
            if (
                isinstance(pad_l, int)
                and pad_l >= 0
                and isinstance(pad_r, int)
                and pad_r >= 0
                and not any(_dim_refs_packed(d, raw) for j, d in enumerate(axes) if j != i)
            ):
                total_pad = pad_l + pad_r
                unpadded = raw
                if raw.gap < total_pad:
                    target_gap = total_pad if raw.align == 1 else -(-total_pad // raw.align) * raw.align
                    _warn_fallback_once(
                        "pad",
                        f"gap {raw.gap} < pad {total_pad} for the packed in-place pad"
                        f" -- specify pack(..., gap=...) to avoid the extra re-layout",
                        action="re-packing with the required gap (pad stays packed)",
                        hard=False,
                    )
                    source = regap(source, target_gap)
                    raw = source.raw_tensor
                inner = raw.inner
                rest_axes = [d for j, d in enumerate(axes) if j != i]
                if rest_axes:
                    inner = raw.inner_backend.pad(
                        inner,
                        axes=rest_axes,
                        padding=[p for j, p in enumerate(padding) if j != i],
                        out_dims=[d for j, d in enumerate(out_dims) if j != i],
                        handle_dynamic_dims=handle_dynamic_dims,
                        mode=mode,
                        value=value,
                    )
                out_time = out_dims[i]
                helper = PackedRawTensor(
                    inner=inner,
                    packed_dim=raw.packed_dim,
                    orig_dims=tuple(raw.orig_dims[:-1]) + (out_time,),
                    gap=raw.gap - total_pad,
                    align=raw.align,
                    # constant footprints: the pad frames come out of the gap
                    layout_lens=(raw.layout_lens + total_pad) if raw.layout_lens is not None else None,
                    # every seq's content grows by total_pad
                    content_bound=(
                        raw.content_bound + _capacity_n(raw.orig_dims) * total_pad
                        if raw.content_bound is not None and _capacity_n(raw.orig_dims) is not None
                        else None
                    ),
                    unpadded=unpadded,
                )
                if isinstance(value, Tensor) and set(value.dims) & set(helper.orig_dims):
                    value = _pack_like(value, helper)
                if pad_l:
                    # global shift by pad_l (seq starts stay fixed, see the docstring),
                    # then everything that is not shifted content gets the pad value
                    # (covers the left pads, the right claimed slots, and the junk gap frames)
                    old_mask = _frame_mask(raw)
                    assert old_mask is not None, "packed pad: left pad needs the layout lens"
                    idx = rf.range_over_dim(
                        raw.packed_dim, dtype=rf.get_default_array_index_dtype(), device=inner.device
                    )
                    src_idx = rf.relu(idx - pad_l)
                    shifted = rf.gather(inner, indices=src_idx, axis=raw.packed_dim)
                    content = rf.gather(old_mask, indices=src_idx, axis=raw.packed_dim)
                    content = rf.logical_and(content, rf.compare_bc(idx, ">=", pad_l))
                    inner = rf.where(content, shifted, value if value is not None else 0)
                    helper.inner = inner
                elif pad_r:
                    # write the pad value into the newly claimed slots (they may contain junk)
                    old_mask = _frame_mask(raw)
                    new_mask = _frame_mask(helper)
                    claimed = rf.logical_not(old_mask)
                    if new_mask is not None:
                        claimed = rf.logical_and(new_mask, claimed)
                    inner = rf.where(claimed, value if value is not None else 0, inner)
                    helper.inner = inner
                return helper.rewrap(inner, name="pad")
        return _dim_aware_call(
            "pad",
            (source,),
            dict(
                axes=axes,
                padding=padding,
                out_dims=out_dims,
                handle_dynamic_dims=handle_dynamic_dims,
                mode=mode,
                value=value,
            ),
        )

    @staticmethod
    def where(
        cond: Union[Tensor, Any],
        true_: Union[Tensor, Any],
        false_: Union[Tensor, Any],
        *,
        allow_broadcast_all_sources: bool = False,
    ) -> Tensor:
        """
        where, on the packed data (see :func:`_elementwise_inner_operands`),
        e.g. with a seq mask over (batch, time), as used for masking before conv.
        Packed operands over different sequences: unpack fallback.
        """
        assert any(isinstance(x, Tensor) and is_packed(x) for x in (cond, true_, false_)), (
            "PackedBackend.where: no packed operand"
        )
        raw0, inner_operands = _elementwise_inner_operands([cond, true_, false_])
        if inner_operands is not None:
            out = raw0.rewrap(rf.where(*inner_operands, allow_broadcast_all_sources=True), name="where")
            _set_feature_dim_like_binop(out, true_, false_)
            return out
        _warn_fallback_once("where", "packed operands over different sequences")
        out = rf.where(
            _unpack_if_packed(cond),
            _unpack_if_packed(true_),
            _unpack_if_packed(false_),
            allow_broadcast_all_sources=allow_broadcast_all_sources,
        )
        return _repack_result(out, raw0)

    @staticmethod
    def matmul(a: Tensor, b: Tensor, *, reduce: Union[Dim, Sequence[Dim]], use_mask: bool = True) -> Tensor:
        """
        matmul where a (or b) is packed.
        Profitable case: reduce and the other operand do not touch the packed dims
        (e.g. the Linear layer / vocab projection on [packed, F]) --
        then it runs directly on the packed data, saving all padding FLOPs.
        """
        if not is_packed(a) and is_packed(b):
            # matmul is symmetric up to the dim order, and RF dims are semantically unordered
            a, b = b, a
        a_raw = _raw(a)
        reduce_dims = [reduce] if isinstance(reduce, Dim) else list(reduce)
        b_raw = b.raw_tensor
        if (
            not isinstance(b_raw, PackedRawTensor)
            and not any(_dim_refs_packed(d, a_raw) for d in reduce_dims)
            and not any(d in b.dims for d in a_raw.orig_dims)
        ):
            inner_out = rf.matmul(a_raw.inner, b, reduce=reduce, use_mask=use_mask)
            return a_raw.rewrap(inner_out, name="matmul")
        if isinstance(b_raw, PackedRawTensor) and not any(_dim_refs_packed(d, a_raw) for d in reduce_dims):
            # both packed over the same seqs: the packed dims are batch dims of the matmul,
            # so it runs on the inners (per frame), e.g. chunk-local attention scores
            b = _conform_packing(b, a_raw)
            b_raw = b.raw_tensor
            if a_raw.same_packing(b_raw):
                inner_out = rf.matmul(a_raw.inner, b_raw.inner, reduce=reduce, use_mask=use_mask)
                return a_raw.rewrap(inner_out, name="matmul")
        _warn_fallback_once("matmul", "reduce dims or other operand reference the packed dims")
        out = rf.matmul(_unpack_if_packed(a), _unpack_if_packed(b), reduce=reduce, use_mask=use_mask)
        return _repack_result(out, a_raw)

    @staticmethod
    def softmax(tensor: Tensor, *, axis: Dim, use_mask: bool = True) -> Tensor:
        """
        softmax over a non-packed axis (e.g. vocab) -> on packed data.
        softmax over a packed dim (e.g. attention energies over time) -> segment softmax on packed data,
        which needs no masking at all.
        Otherwise: fallback.
        """
        raw = _raw(tensor)
        if not _dim_refs_packed(axis, raw):
            out = raw.rewrap(rf.softmax(raw.inner, axis=axis, use_mask=use_mask), name="softmax")
            if tensor.feature_dim is not None and out.feature_dim is None and tensor.feature_dim in out.dims:
                out.feature_dim = tensor.feature_dim  # the inner op may not have it set
            return out
        if axis in raw.orig_dims:
            # use_mask does not matter here: packed storage has no padded frames,
            # so the segment softmax is correct either way.
            out = _segment_softmax(tensor, axis=axis, log=False)
            if out is not None:
                return out
        _warn_fallback_once("softmax", f"axis {axis} (packed-related), no segment impl for this case")
        return _repack_result(rf.softmax(unpack(tensor), axis=axis, use_mask=use_mask), raw)

    @staticmethod
    def log_softmax(tensor: Tensor, *, axis: Dim, use_mask: bool = True) -> Tensor:
        """log_softmax, packed handling like :func:`softmax`."""
        raw = _raw(tensor)
        if not _dim_refs_packed(axis, raw):
            out = raw.rewrap(rf.log_softmax(raw.inner, axis=axis, use_mask=use_mask), name="log_softmax")
            if tensor.feature_dim is not None and out.feature_dim is None and tensor.feature_dim in out.dims:
                out.feature_dim = tensor.feature_dim  # the inner op may not have it set
            return out
        if axis in raw.orig_dims:
            # use_mask does not matter here, see softmax
            out = _segment_softmax(tensor, axis=axis, log=True)
            if out is not None:
                return out
        _warn_fallback_once("log_softmax", f"axis {axis} (packed-related), no segment impl for this case")
        return _repack_result(rf.log_softmax(unpack(tensor), axis=axis, use_mask=use_mask), raw)

    @staticmethod
    def softmax_cross_entropy_with_logits(*, logits: Tensor, targets: Tensor, axis: Dim):
        """
        CE over a non-packed axis (vocab), targets over the same sequences -> on packed data.
        logits [packed, vocab], targets [packed] (sparse).
        The targets are matched to the logits packing (regap, a no-op if layout AND capacity
        already agree, e.g. a different per-key gap), then rewrapped onto the logits packed dim.
        The capacity must be matched too, not just the layout:
        under graph capture the logits buffer is bound-sized while the targets buffer can be exact,
        and the rewrap only relabels the dim -- it cannot resize the raw tensor.
        Plain targets over the packed dims are packed alike first.
        Falls back if the axis is packed or the targets are over other sequences.
        """
        logits_raw = _raw(logits)
        if not _dim_refs_packed(axis, logits_raw):
            targets = _pack_plain_like(targets, logits_raw)
        targets_raw = targets.raw_tensor
        if (
            not _dim_refs_packed(axis, logits_raw)
            and isinstance(targets_raw, PackedRawTensor)
            and targets_raw.orig_dims == logits_raw.orig_dims
        ):
            targets = regap(
                targets,
                logits_raw.gap,
                align=logits_raw.align,
                layout_lens=logits_raw.layout_lens,
                # None for a dynamic logits dim = keep the exact total, the previous behavior
                total_bound=logits_raw.packed_dim.dimension,
            )
            targets_raw = targets.raw_tensor
            target_inner = targets_raw.inner
            if targets_raw.packed_dim != logits_raw.packed_dim:
                target_inner, _ = rf.replace_dim(
                    target_inner, in_dim=targets_raw.packed_dim, out_dim=logits_raw.packed_dim
                )
            inner_out = rf.cross_entropy(
                estimated=logits_raw.inner, target=target_inner, axis=axis, estimated_type="logits"
            )
            return logits_raw.rewrap(inner_out, name="cross_entropy")
        _warn_fallback_once("softmax_cross_entropy_with_logits", "axis packed or targets not over the same seqs")
        out = rf.cross_entropy(
            estimated=unpack(logits), target=_unpack_if_packed(targets), axis=axis, estimated_type="logits"
        )
        return _repack_result(out, logits_raw)

    @staticmethod
    def concat(*sources: Tuple[Tensor, Dim], allow_broadcast: bool = False, out_dim: Optional[Dim] = None) -> Tensor:
        """
        concat along a non-packed axis (e.g. the feature dim): on the packed data.
        Packed sources are conformed to the first one's layout,
        a plain source without the packed dims is broadcast (e.g. a constant block, needs allow_broadcast),
        a padded source over the packed sequences is packed onto that layout first.
        A concat axis touching the packed dims (or sources over other sequences) takes the generic route.
        """
        packed = [s for s, _ in sources if is_packed(s)]
        kwargs = dict(allow_broadcast=allow_broadcast, out_dim=out_dim)
        if not packed:
            return _dim_aware_call("concat", sources, kwargs)
        raw0 = _raw(packed[0])
        axes = [dim for _, dim in sources] + ([out_dim] if out_dim is not None else [])
        if any(_dim_refs_packed(dim, raw0) for dim in axes):
            return _dim_aware_call("concat", sources, kwargs)
        inner_sources = []
        for src, dim in sources:
            src = _pack_plain_like(src, raw0)
            if is_packed(src):
                src = _conform_packing(src, raw0)
                if not raw0.same_packing(src.raw_tensor):
                    return _dim_aware_call("concat", sources, kwargs)
                src = src.raw_tensor.inner
            inner_sources.append((src, dim))
        out, _ = rf.concat(*inner_sources, allow_broadcast=allow_broadcast, out_dim=out_dim, handle_dynamic_dims=False)
        res = raw0.rewrap(out, name="concat")
        if out_dim is not None and out_dim in res.dims:
            res.feature_dim = out_dim
        return res

    @staticmethod
    def concat_seq_wise(*sources: Tuple[Tensor, Dim], allow_broadcast: bool = False, out_dim: Dim) -> Tensor:
        """
        Per-sequence concat along the packed spatial dim of separately packed sources,
        e.g. joining an audio stream with a pseudo-speech stream.
        Each output frame lies in exactly one source's range,
        so it reads that source's buffer at its own sequence start plus the offset within it.
        No padded intermediate, so no mask-and-compact afterwards.

        :return: the concatenated packed tensor
        """
        raws = [_raw(s) if is_packed(s) else None for s, _ in sources]
        if not _concat_seq_wise_applicable(sources, raws, out_dim):
            return Backend.concat_seq_wise(*sources, allow_broadcast=allow_broadcast, out_dim=out_dim)
        batch = raws[0].orig_dims[0]

        dev = raws[0].inner.device
        out_packed_dim = _concat_out_packed_dim(raws, out_dim, batch, dev)
        helper = PackedRawTensor(
            inner=rf.zeros([out_packed_dim], dtype="int32", device=dev),
            packed_dim=out_packed_dim,
            orig_dims=(batch, out_dim),
            content_bound=out_packed_dim.dimension,
        )
        seq = _frame_coords(helper, batch)
        local = _frame_coords(helper, out_dim)

        out = None
        offset = None  # where this source's frames begin within the output sequence
        for (src, _), raw in zip(sources, raws):
            lens = raw.orig_dims[-1].get_size_tensor(device=dev)
            lens_at = rf.cast(rf.gather(lens, indices=seq, axis=batch), local.dtype)
            within = local if offset is None else local - offset
            # an empty source has no last row to clip to, so the gather would read nothing;
            # it contributes no frames either, so skip it and keep the running offset
            if not rf.is_static_traceable() and int(raw.packed_dim.get_dim_value()) == 0:
                offset = lens_at if offset is None else offset + lens_at
                continue
            starts, seqs_dim = raw.seq_starts(device=dev)
            rows = rf.cast(rf.gather(starts, indices=seq, axis=seqs_dim), local.dtype) + within
            rows = rf.clip_by_value(rows, 0, _last_row(raw.packed_dim, rows.dtype))
            vals = rf.gather(raw.inner, indices=rows, axis=raw.packed_dim)
            if out is None:
                out, offset = vals, lens_at
            else:
                out = rf.where((within >= 0) & (within < lens_at), vals, out)
                offset = offset + lens_at
        assert out is not None, "concat_seq_wise: every source empty"
        res = helper.rewrap(out, name="concat")
        if sources[0][0].feature_dim is not None and sources[0][0].feature_dim in res.dims:
            res.feature_dim = sources[0][0].feature_dim
        return res

    @staticmethod
    def gather(source: Tensor, *, indices, axis: Dim, clip_to_valid: bool = False) -> Tensor:
        """
        gather.
        Along the innermost packed dim the index is a position inside a sequence,
        so it only needs its sequence's start added to become a row in the flat buffer
        (this is what shifts like a successor or predecessor lookup do).
        Indices over the sequences but not over that dim select frames per sequence, and the result is plain.
        A plain source with packed indices gives a result in the packing of the indices.
        Packed indices either share the packing of the source, and the result keeps it,
        or they are packed over another spatial dim of the same sequences, and the result takes theirs
        (see :func:`_gather_into_indices_packing`).
        Anything else takes the generic dim-aware route.
        """
        kwargs = dict(indices=indices, axis=axis, clip_to_valid=clip_to_valid)
        if not is_packed(source) and isinstance(indices, Tensor) and is_packed(indices):
            out = _gather_plain_by_packed_indices(source, indices=indices, axis=axis, clip_to_valid=clip_to_valid)
            if out is not None:
                return out
            out = _gather_plain_into_indices_packing(source, indices=indices, axis=axis, clip_to_valid=clip_to_valid)
            if out is not None:
                return out
        if not is_packed(source) or not isinstance(indices, Tensor):
            return _dim_aware_call("gather", (source,), kwargs)
        raw = _raw(source)
        if axis != raw.orig_dims[-1] or len(raw.orig_dims) != 2:
            if axis not in raw.orig_dims and axis != raw.packed_dim and axis in source.dims:
                # gather along a plain axis with per-frame indices (e.g. a position drawn per frame):
                # elementwise on the inner buffer, the packing is untouched
                if is_packed(indices):
                    idx_raw = _raw(_conform_packing(indices, raw))
                    # indices packed over other dims have other rows
                    idx = idx_raw.inner if raw.same_packing(idx_raw) else None
                elif set(indices.dims) & set(raw.orig_dims):
                    idx = _pack_like(indices, raw)
                else:
                    idx = indices  # no packed dims involved at all
                if idx is not None:
                    out = raw.rewrap(
                        rf.gather(raw.inner, indices=idx, axis=axis, clip_to_valid=clip_to_valid), name="gather"
                    )
                    if source.sparse_dim is not None and source.sparse_dim in out.dims:
                        out.sparse_dim = source.sparse_dim
                    return out
            return _dim_aware_call("gather", (source,), kwargs)
        if is_packed(indices) and _raw(indices).orig_dims != raw.orig_dims:
            # indices over another spatial dim have their own rows, which must not be read as rows of the source
            out = _gather_into_indices_packing(source, raw, indices=indices, clip_to_valid=clip_to_valid)
            if out is not None:
                return out
            return _dim_aware_call("gather", (source,), kwargs)
        if is_packed(indices):
            idx_raw = _raw(_conform_packing(indices, raw))
            if not raw.same_packing(idx_raw):
                return _dim_aware_call("gather", (source,), kwargs)
            idx = idx_raw.inner
        elif axis in indices.dims and set(indices.dims).issubset(set(raw.orig_dims)):
            idx = _pack_like(indices, raw)
        else:
            out_spatial_dim = _gather_relayout_out_dim(indices, raw)
            if out_spatial_dim is None:
                out = _gather_per_seq(source, raw, indices=indices, clip_to_valid=clip_to_valid)
                if out is not None:
                    return out
                return _dim_aware_call("gather", (source,), kwargs)
            return _gather_relayout(
                source, raw, indices=indices, clip_to_valid=clip_to_valid, out_spatial_dim=out_spatial_dim
            )

        dev = raw.inner.device
        rows = rf.range_over_dim(raw.packed_dim, device=dev)
        local = _frame_coords(raw, axis)
        idx = rf.cast(idx, local.dtype)
        if clip_to_valid:
            idx = _clip_into_seqs(raw, idx, seq=_frame_coords(raw, raw.orig_dims[0]))
        # the sequence starts at this frame's own row minus its position within the sequence
        src = rows - local + idx
        src = rf.clip_by_value(src, 0, _last_row(raw.packed_dim, src.dtype))
        out = raw.rewrap(rf.gather(raw.inner, indices=src, axis=raw.packed_dim), name="gather")
        # a sparse dim assigned on the virtual tensor never reached the inner buffer
        if source.sparse_dim is not None:
            out.sparse_dim = source.sparse_dim
        return out

    @staticmethod
    def scatter(
        source: Tensor,
        *,
        indices: Tensor,
        indices_dim: Union[Dim, Sequence[Dim]],
        mode: str,
        fill_value: Union[int, float],
        out_dim: Union[Dim, Sequence[Dim]],
    ) -> Tensor:
        """
        scatter.
        Along the innermost packed dim into a new spatial dim with per-sequence lengths,
        every frame writes to the start of its own sequence in the result plus the position it holds,
        so the result is a fresh packing over that dim and nothing is unpacked
        (the inverse of the re-laid-out gather, see :func:`_scatter_relayout`).
        Anything else takes the generic dim-aware route.
        """
        kwargs = dict(indices=indices, indices_dim=indices_dim, mode=mode, fill_value=fill_value, out_dim=out_dim)
        if not is_packed(source) and is_packed(indices):
            # e.g. the ones which count the writes per position: a plain source follows the packing of the indices
            source = _pack_plain_like(source, _raw(indices))
        out = _scatter_relayout(source, **kwargs) if is_packed(source) else None
        if out is not None:
            return out
        return _dim_aware_call("scatter", (source,), kwargs)

    @staticmethod
    def search_sorted(
        sorted_seq: Tensor, values: Tensor, *, axis: Dim, side: str = "left", out_dtype: str = "int32"
    ) -> Tensor:
        """
        search_sorted.
        Along a time dim with a length per sequence all sequences are searched at once in the packed (or padded)
        buffer, see :func:`_search_sorted_per_seq`, and the result is stored like the values.
        Anything else takes the generic dim-aware route.
        """
        out = _search_sorted_per_seq(sorted_seq, values, axis=axis, side=side, out_dtype=out_dtype)
        if out is not None:
            return out
        return _dim_aware_call("search_sorted", (sorted_seq, values), dict(axis=axis, side=side, out_dtype=out_dtype))

    @staticmethod
    def scaled_gradient(tensor: Tensor, scale: Union[float, Tensor]) -> Tensor:
        """scaled_gradient: identity forward, gradient scaled; elementwise, runs on the inner buffer"""
        raw = _raw(tensor)
        if isinstance(scale, Tensor) and is_packed(scale):
            scale = _raw(_conform_packing(scale, raw)).inner
        return raw.rewrap(raw.inner_backend.scaled_gradient(raw.inner, scale), name="scaled_gradient")

    @staticmethod
    def scaled_gradient_ext(
        x: Tensor,
        *,
        scale: Union[float, Tensor] = 1.0,
        shift: Optional[Union[float, Tensor]] = None,
        scale_shift_by_sum_over_axis: Optional[Dim] = None,
    ):
        """
        scaled_gradient_ext: identity forward, gradient scaled/shifted
        (optionally by the sum over a plain axis, e.g. label smoothing over the vocab).
        Elementwise per frame, so it runs on the inner buffer; a packed reduction axis falls back.
        """
        raw = _raw(x)
        if scale_shift_by_sum_over_axis is None or not _dim_refs_packed(scale_shift_by_sum_over_axis, raw):
            inner_out = raw.inner_backend.scaled_gradient_ext(
                raw.inner, scale=scale, shift=shift, scale_shift_by_sum_over_axis=scale_shift_by_sum_over_axis
            )
            return raw.rewrap(inner_out, name="scaled_gradient_ext")
        return _dim_aware_call(
            "scaled_gradient_ext",
            (x,),
            dict(scale=scale, shift=shift, scale_shift_by_sum_over_axis=scale_shift_by_sum_over_axis),
        )

    @staticmethod
    def masked_select(
        tensor: Tensor, *, mask: Tensor, dims: Sequence[Dim], out_dim: Optional[Dim] = None
    ) -> Tuple[Tensor, Dim]:
        """masked select"""
        if not is_packed(tensor) or set(dims) == set(mask.dims):
            return _dim_aware_call("masked_select", (tensor,), dict(mask=mask, dims=dims, out_dim=out_dim))
        (dim,) = dims  # the frontend pre-merges multiple dims
        # noinspection PyProtectedMember
        from .array_ import _masked_select_subset

        if (
            dim != _raw(tensor).orig_dims[-1]
            or len(_raw(tensor).orig_dims) != 2
            or _raw(tensor).inner_backend.name != "torch"  # masked_select_bound + raw indexing are torch
        ):
            return _masked_select_subset(tensor, mask=mask, dim=dim, out_dim=out_dim)
        raw = _raw(tensor)
        from returnn.torch.util.array_ import masked_select_bound

        batch = raw.orig_dims[0]
        dev = raw.inner.device
        mask_p = _pack_plain_like(_conform_packing(mask, raw), raw)
        if not (is_packed(mask_p) and raw.same_packing(_raw(mask_p))):
            return _masked_select_subset(tensor, mask=mask, dim=dim, out_dim=out_dim)
        mask_inner = _raw(mask_p).inner
        fm = _frame_mask(raw)
        if fm is not None:  # junk/gap frames must never be selected
            mask_inner = mask_inner & fm
        # per-seq counts: sum the mask per sequence (one scatter-add over the seq coords)
        seq = _frame_coords(raw, batch)
        lens = rf.scatter(
            rf.cast(mask_inner, "int32"), indices=seq, indices_dim=raw.packed_dim, out_dim=batch, mode="sum"
        )
        if not rf.is_static_traceable():
            # outside tracing the sizes of a dim live on the host, like those of the extern data,
            # else dim math with such a dim (e.g. frames + selected) mixes devices
            lens = rf.copy_to_device(lens, "cpu")
        if out_dim is None:
            out_dim = Dim(lens, name="masked_select")
        elif out_dim.dyn_size_ext is None or out_dim.dyn_size_ext.raw_tensor is None:
            out_dim.dyn_size_ext = lens
        # bound: a selection never exceeds its input content
        if rf.is_static_traceable():
            assert raw.content_bound, f"packed masked_select: static traceable needs a content bound on {raw}"
            bound = raw.content_bound
            if out_dim.capacity is None and raw.orig_dims[-1].capacity is not None:
                out_dim.capacity = raw.orig_dims[-1].capacity
            # A capacity on the result dim promises how much one sequence selects, e.g. the few labels among
            # many frames. The padded buffer (seqs, capacity) relies on the same promise, so no more rows are needed.
            n_seqs = batch.get_dim_value_tensor()
            if out_dim.capacity is not None and isinstance(n_seqs, int):
                bound = min(bound, n_seqs * out_dim.capacity)
        else:
            bound = None
        if bound is not None:
            inner_out_raw, _ = masked_select_bound(raw.inner.raw_tensor, mask_inner.raw_tensor, bound=bound)
            out_packed_dim = Dim(bound, name="masked_select_packed")
        else:
            total = rf.copy_to_device(rf.reduce_sum(lens, axis=batch), dev)
            out_packed_dim = Dim(total, name="masked_select_packed")
            inner_out_raw = raw.inner.raw_tensor[mask_inner.raw_tensor.to(raw.inner.raw_tensor.device) != 0]
        rem_dims = [d for d in raw.inner.dims if d != raw.packed_dim]
        inner_out = Tensor(
            "masked_select", dims=[out_packed_dim] + rem_dims, dtype=tensor.dtype, raw_tensor=inner_out_raw
        )
        helper = PackedRawTensor(
            inner=inner_out,
            packed_dim=out_packed_dim,
            orig_dims=(batch, out_dim),
            content_bound=bound,
        )
        out = helper.rewrap(inner_out, name="masked_select")
        if tensor.sparse_dim is not None:
            out.sparse_dim = tensor.sparse_dim
        return out, out_dim

    @staticmethod
    def merge_dims(source: Tensor, *, dims: Sequence[Dim], out_dim: Dim) -> Tensor:
        """
        merge_dims.
        Merging the innermost packed dim with a static inner dim is a re-layout:
        output frame t of a sequence reads packed row start + t // s at inner position t % s
        (e.g. un-chunking (chunks, chunk_size) back to the time axis).
        Anything else takes the generic dim-aware route.
        """
        kwargs = dict(dims=dims, out_dim=out_dim)
        if is_packed(source):
            raw = _raw(source)
            if (
                len(raw.orig_dims) == 2
                and len(dims) == 2
                and dims[0] == raw.orig_dims[-1]
                and dims[1].dimension is not None
                and dims[1] in source.dims
                and out_dim.dyn_size_ext is not None
            ):
                s = dims[1].dimension
                batch = raw.orig_dims[0]
                dev = raw.inner.device
                out_lens = out_dim.get_size_tensor(device=dev)
                out_packed_dim = _gather_out_packed_dim(raw, out_dim, out_lens, batch, dev)
                helper = PackedRawTensor(
                    inner=rf.zeros([out_packed_dim], dtype="int32", device=dev),
                    packed_dim=out_packed_dim,
                    orig_dims=(batch, out_dim),
                    content_bound=out_packed_dim.dimension,
                )
                seq = _frame_coords(helper, batch)
                local = _frame_coords(helper, out_dim)
                starts, seqs_dim = raw.seq_starts(device=dev)
                rows = rf.cast(rf.gather(starts, indices=seq, axis=seqs_dim), local.dtype) + local // s
                rows = rf.clip_by_value(rows, 0, _last_row(raw.packed_dim, rows.dtype))
                picked = rf.gather(raw.inner, indices=rows, axis=raw.packed_dim)
                pos = local % s
                pos.sparse_dim = dims[1]
                picked = rf.gather(picked, indices=pos, axis=dims[1])
                out = helper.rewrap(picked, name="merge_dims")
                if source.feature_dim is not None and source.feature_dim in out.dims:
                    out.feature_dim = source.feature_dim
                return out
        return _dim_aware_call("merge_dims", (source,), kwargs)

    @staticmethod
    def slice(
        source: Tensor,
        *,
        axis: Dim,
        start=None,
        end=None,
        step=None,
        size=None,
        out_dim: Dim,
    ) -> Tensor:
        """
        slice.
        Along the innermost packed dim a plain truncation/shift is a re-layout gather:
        output frame i of a sequence reads input frame start + i of the same sequence
        (e.g. the pad-then-slice pattern that builds chunk history).
        A slice back to the spatial dim a pad started from (a shift) gathers into that pad's source packing,
        so the result shares the packed dim with the tensors before the shift.
        Anything else takes the generic dim-aware route.
        """
        kwargs = dict(axis=axis, start=start, end=end, step=step, size=size, out_dim=out_dim)
        if (
            is_packed(source)
            and axis == _raw(source).orig_dims[-1]
            and len(_raw(source).orig_dims) == 2
            and (start is None or isinstance(start, int))
            and end is None
            and step in (None, 1)
            and out_dim.dyn_size_ext is not None
        ):
            raw = _raw(source)
            unpadded = raw.unpadded
            if (
                unpadded is not None
                and unpadded.orig_dims[-1] == out_dim
                and unpadded.orig_dims[:-1] == raw.orig_dims[:-1]
            ):
                return _gather_into_packing(source, raw, unpadded, start=start or 0)
            indices = rf.range_over_dim(out_dim, device=raw.inner.device) + (start or 0)
            return _gather_relayout(source, raw, indices=indices, clip_to_valid=False, out_spatial_dim=out_dim)
        return _dim_aware_call("slice", (source,), kwargs)

    @staticmethod
    def shift_right(source: Tensor, *, axis: Dim, pad_value: Union[Tensor, Any], amount: int) -> Tensor:
        """
        shift_right, one gather along the innermost packed dim (:func:`_packed_shift`), else pad and slice.

        :param source:
        :param axis:
        :param pad_value: fills the first ``amount`` positions of every sequence
        :param amount:
        :return: source shifted right by amount along axis, same dims
        """
        if _shifts_along_the_packed_dim(source, axis):
            return _packed_shift(source, axis=axis, amount=amount, pad_value=pad_value)
        return Backend.shift_right(source, axis=axis, pad_value=pad_value, amount=amount)

    @staticmethod
    def shift_left(source: Tensor, *, axis: Dim, pad_value: Union[Tensor, Any], amount: int) -> Tensor:
        """
        shift_left, one gather along the innermost packed dim (:func:`_packed_shift`), else pad and slice.

        :param source:
        :param axis:
        :param pad_value: fills the last ``amount`` positions of every sequence
        :param amount:
        :return: source shifted left by amount along axis, same dims
        """
        if _shifts_along_the_packed_dim(source, axis):
            return _packed_shift(source, axis=axis, amount=-amount, pad_value=pad_value)
        return Backend.shift_left(source, axis=axis, pad_value=pad_value, amount=amount)

    @staticmethod
    def repeat(values: Tensor, *, in_spatial_dim: Dim, repeats: Tensor, out_spatial_dim: Dim) -> Tuple[Tensor, Dim]:
        """
        repeat (duration-based upsampling), packed-native.

        One global scan over the durations gives a monotone table over the whole buffer,
        so every output frame finds its source frame by a search,
        instead of by indexing along the packed dim,
        and the upsampling itself is a single gather.
        The output is a fresh dense packed buffer;
        any gap the model wants comes from a later regap.
        """
        in_raw = _raw(values)
        assert in_spatial_dim == in_raw.orig_dims[-1], (
            f"packed repeat: in_spatial_dim {in_spatial_dim} is not the innermost packed dim {in_raw.orig_dims[-1]}"
        )
        assert len(in_raw.orig_dims) == 2, f"packed repeat: expects (batch, spatial) packing, got {in_raw.orig_dims}"
        batch_dim_ = in_raw.orig_dims[0]
        dev = in_raw.inner.device

        # durations, in this buffer's layout, with gap and junk frames contributing nothing
        r_raw = _raw(_conform_packing(_pack_plain_like(repeats, in_raw), in_raw))
        r_inner = r_raw.inner
        r_mask = _frame_mask(r_raw)
        if r_mask is not None:
            r_inner = r_inner * rf.cast(r_mask, r_inner.dtype)
        # global (not per-seq) inclusive scan: source frame i covers output offsets [g[i-1], g[i])
        g = rf.cumsum(r_inner, spatial_dim=in_raw.packed_dim)

        # get_size_tensor defaults to CPU; ask for the data's device, since a host round trip
        # is a sync and illegal under capture
        out_lens = out_spatial_dim.get_size_tensor(device=dev)
        # output frames preceding each sequence, matching how the scan accumulates across sequences
        out_starts = rf.cumsum(out_lens, spatial_dim=batch_dim_) - out_lens

        out_packed_dim = _repeat_out_packed_dim(in_raw, out_spatial_dim, out_lens, batch_dim_, dev)
        helper = PackedRawTensor(
            inner=rf.zeros([out_packed_dim], dtype="int32", device=dev),
            packed_dim=out_packed_dim,
            orig_dims=(batch_dim_, out_spatial_dim),
            content_bound=out_packed_dim.dimension,
        )
        seq = _frame_coords(helper, batch_dim_)
        local = _frame_coords(helper, out_spatial_dim)
        target = rf.gather(out_starts, indices=seq, axis=batch_dim_) + local
        src = rf.search_sorted(g, target, axis=in_raw.packed_dim, side="right")
        # junk frames search past the content; clip so the gather stays inside the buffer
        src = rf.clip_by_value(src, 0, _last_row(in_raw.packed_dim, src.dtype))
        out_inner = rf.gather(in_raw.inner, indices=src, axis=in_raw.packed_dim)
        out = helper.rewrap(out_inner, name="repeat")
        # see the note in gather: the inner buffer keeps the pre-assignment sparse dim
        if values.sparse_dim is not None:
            out.sparse_dim = values.sparse_dim
        return out, out_spatial_dim

    @staticmethod
    def cumsum(source: Tensor, *, spatial_dim: Dim) -> Tensor:
        """
        cumsum.
        Over a packed dim this is a segment scan:
        one global scan over the flat buffer,
        then subtract each sequence's own starting offset,
        which makes the sequences independent.
        Gap and junk frames are zeroed first,
        so they add nothing and do not shift the sums.
        """
        raw = _raw(source)
        if not _dim_refs_packed(spatial_dim, raw):
            return raw.rewrap(rf.cumsum(raw.inner, spatial_dim=spatial_dim), name="cumsum")
        assert spatial_dim == raw.orig_dims[-1], (
            f"packed cumsum: only over the innermost packed dim {raw.orig_dims[-1]}, got {spatial_dim}"
        )
        inner = raw.inner
        mask = _frame_mask(raw)
        if mask is not None:
            inner = inner * rf.cast(mask, inner.dtype)
        total = rf.cumsum(inner, spatial_dim=raw.packed_dim)
        # the frame a sequence starts at: its own row minus its coordinate within the sequence
        rows = rf.range_over_dim(raw.packed_dim, device=inner.device)
        starts = rows - _frame_coords(raw, spatial_dim)
        prev = rf.gather(total, indices=rf.maximum(starts - 1, 0), axis=raw.packed_dim)
        # the first sequence has nothing before it, and its scan is already correct
        out = total - prev * rf.cast(starts > 0, prev.dtype)
        return raw.rewrap(out, name="cumsum")

    @staticmethod
    def reduce(source: Tensor, *, mode: str, axis: Union[Dim, Sequence[Dim]], use_mask: bool = True) -> Tensor:
        """
        reduce. fast paths:
        over non-packed dims only (e.g. layer-norm statistics over feature) -> on packed data;
        over all packed dims jointly (e.g. mean loss over (batch, time)) -> reduce the packed dim directly,
        which needs no masking at all (there are no padded frames in packed storage).
        Otherwise (partial, e.g. over time only): unpack fallback.
        """
        raw = _raw(source)
        axes = [axis] if isinstance(axis, Dim) else list(axis)
        if not any(_dim_refs_packed(d, raw) for d in axes):
            return raw.rewrap(rf.reduce(raw.inner, mode=mode, axis=axes, use_mask=use_mask), name=mode)
        extra_axes = [d for d in axes if d not in raw.orig_dims]
        if (
            set(raw.orig_dims) <= set(axes)
            and not mode.startswith("arg")
            and not any(_dim_refs_packed(d, raw) for d in extra_axes)
        ):
            inner = raw.inner
            mask = _frame_mask(raw)
            if mask is not None:
                # gap / alignment pad frames
                # -- or, under static traceable, the junk tail of the bound-sized buffer --
                # would contaminate the maskless reduce:
                # fill them with the mode-neutral value first (mean: sum, then / valid count)
                if mode == "mean":
                    inner = rf.where(mask, inner, 0.0)
                    total = rf.reduce(inner, mode="sum", axis=[raw.packed_dim] + extra_axes, use_mask=False)
                    n = rf.cast(_packed_total(raw.orig_dims, 0, 1), total.dtype)
                    n = rf.copy_to_device(n, total.device)
                    for d in extra_axes:
                        v = d.get_dim_value_tensor()  # int for static dims
                        n = n * (rf.cast(v, total.dtype) if isinstance(v, Tensor) else float(v))
                    return total / n
                neutral = {"sum": 0.0, "logsumexp": float("-inf"), "max": float("-inf"), "min": float("inf")}.get(mode)
                if neutral is None:
                    _warn_fallback_once("reduce", f"full reduce over gapped layout, mode {mode}")
                    return _repack_result(rf.reduce(unpack(source), mode=mode, axis=axes, use_mask=use_mask), raw)
                inner = rf.where(mask, inner, neutral)
            # use_mask=False: packed storage has no padded frames (gap frames neutralized above).
            return rf.reduce(inner, mode=mode, axis=[raw.packed_dim] + extra_axes, use_mask=False)
        packed_axes = [d for d in axes if d in raw.orig_dims]
        other = [d for d in raw.orig_dims if d not in packed_axes]
        if (
            packed_axes
            and other
            and mode in ("sum", "max", "min", "mean", "logsumexp")
            and not any(_dim_refs_packed(d, raw) for d in extra_axes)
        ):
            # partial reduce over packed dims (e.g. over time, keeping batch):
            # segment reduce via rf.scatter on packed data, maskless.
            # Gap frames (if any) go to the dump segment, which is sliced off.
            # The result has no packed dims left, so it is a normal (plain) tensor.
            seg, scatter_dim, valid_dim = _segment_index(raw, other)
            out = rf.scatter(
                raw.inner, indices=seg, indices_dim=raw.packed_dim, mode=mode, out_dim=scatter_dim, use_mask=False
            )
            if scatter_dim != valid_dim:
                out, _ = rf.slice(out, axis=scatter_dim, size=valid_dim)
            if len(other) > 1:
                out = rf.split_dims(out, axis=valid_dim, dims=other)
            if extra_axes:
                out = rf.reduce(out, mode=mode, axis=extra_axes, use_mask=use_mask)
            return out
        _warn_fallback_once("reduce", f"partial reduce over packed dims (axis {axes}, mode {mode})")
        return _repack_result(rf.reduce(unpack(source), mode=mode, axis=axes, use_mask=use_mask), raw)

    @staticmethod
    def num_elements_of_shape(
        source: Tensor, dims: Sequence[Dim], *, use_mask: bool, device: Optional[str]
    ) -> Union[int, Tensor]:
        """
        As :func:`reduce` covers it: no padding on the packed dims, whatever use_mask,
        and no gap or unused bound frames.
        """
        if use_mask:
            return rf.num_elements_of_shape(dims, use_mask=True, device=device)
        raw = _raw(source)
        # the unmasked count of the other dims is their full size, independent of the packed dims
        n = rf.num_elements_of_shape([d for d in dims if d in raw.orig_dims], use_mask=True, device=device)
        m = rf.num_elements_of_shape([d for d in dims if d not in raw.orig_dims], use_mask=False)
        if isinstance(m, Tensor) and isinstance(n, Tensor):
            # use_mask=False ignores the device, so bring it to n, which is on the requested device
            m = rf.cast(rf.copy_to_device(m, n.device), n.dtype)
        elif isinstance(m, Tensor) and device is not None:
            m = rf.copy_to_device(m, device)
        return n * m

    @staticmethod
    def ctc_loss(
        *,
        logits: Tensor,
        logits_normalized: bool = False,
        targets: Tensor,
        input_spatial_dim: Dim,
        targets_spatial_dim: Dim,
        blank_index: int,
        max_approx: bool = False,
        use_native_op: Optional[bool] = None,
        label_loop: bool = True,
    ) -> Tensor:
        """
        CTC loss on packed logits, via the packed native fast-baum-welch op
        (see :class:`returnn.native_op.FastBaumWelchPackedOp`):
        the (total, vocab) log-probs buffer is used as-is, no padded intermediate.
        Falls back to the generic (unpack) handling if not applicable.
        """
        targets_ = unpack(targets) if is_packed(targets) else targets
        raw = logits.raw_tensor if is_packed(logits) else None
        if (
            raw is not None
            and raw.inner_backend.name in ("torch", "jax", "tensorflow")
            and not max_approx
            and use_native_op is not False
            and len(raw.orig_dims) == 2
            and raw.orig_dims[-1] == input_spatial_dim
            and logits.feature_dim is not None
            and set(raw.inner.dims) == {raw.packed_dim, logits.feature_dim}
            and targets_.dims_set == {raw.orig_dims[0], targets_spatial_dim}
        ):
            batch_dim = raw.orig_dims[0]
            device = logits.device
            # float32: the native op is float32-only. Cast as a Tensor, so this is one code path
            # for every backend instead of a per-backend raw cast.
            logits_t = rf.cast(raw.inner.copy_transpose([raw.packed_dim, logits.feature_dim]), "float32").raw_tensor
            # per-seq start offsets into the packed buffer (gapped or dense): the native op reads each
            # seq at [start, start+len), so the gap frames are never touched -- no regap needed.
            starts_rf, _ = raw.seq_starts()
            # int32 at RF level: the native op wants int32 starts on every backend
            seq_starts = rf.cast(rf.copy_to_device(starts_rf, device), "int32").copy_compatible_to_dims_raw([batch_dim])
            in_lens = rf.copy_to_device(input_spatial_dim.dyn_size_ext, device).copy_compatible_to_dims_raw([batch_dim])
            targets_raw = rf.copy_to_device(targets_, device).copy_compatible_to_dims_raw(
                [batch_dim, targets_spatial_dim]
            )
            tgt_lens = rf.copy_to_device(targets_spatial_dim.dyn_size_ext, device)
            if batch_dim not in tgt_lens.dims:
                # a length shared by all sequences comes without the batch dim, the op reads one per sequence
                tgt_lens = rf.expand_dim(tgt_lens, batch_dim)
            tgt_lens = tgt_lens.copy_compatible_to_dims_raw([batch_dim])
            # Packed targets get the content-sized (packed) FSA edge layout, padded ones the
            # rectangular batch x capacity layout. Both are correct; the packed one is just
            # narrower. This is NOT a fallback (no unpack/re-layout happens), so it must not go
            # through _warn_fallback_once -- callers legitimately pass padded targets.
            edges_bound = None
            if is_packed(targets):
                # packed FSA edge layout: content-sized edge list (5*len+5 edges per seq).
                # Under the static bound regime this ties the edge count to the packed text
                # TOTAL bound instead of batch * capacity, which otherwise dominates the
                # per-frame cost of the BW kernels (they visit every edge every frame).
                # Eager: get_dim_value() is the actual total -> zero tail slack.
                edges_bound = 5 * int(targets.raw_tensor.packed_dim.get_dim_value()) + 5 * int(
                    batch_dim.get_dim_value()
                )
            loss_raw = raw.inner_backend.ctc_loss_packed_raw(
                logits=logits_t,
                seq_starts=seq_starts,
                logits_seq_lens=in_lens,
                max_seq_len=int(input_spatial_dim.get_dim_value()),
                targets=targets_raw,
                targets_seq_lens=tgt_lens,
                label_loop=label_loop,
                logits_normalize=not logits_normalized,
                blank_index=blank_index,
                edges_bound=edges_bound,
            )
            # zero-length seqs (e.g. bound-regime padding seqs): the op returns loss 0 for them
            loss = Tensor("ctc_loss", dims=[batch_dim], dtype="float32")
            loss.raw_tensor = loss_raw
            return loss
        return _dim_aware_call(
            "ctc_loss",
            (),
            dict(
                logits=logits,
                logits_normalized=logits_normalized,
                targets=targets,
                input_spatial_dim=input_spatial_dim,
                targets_spatial_dim=targets_spatial_dim,
                blank_index=blank_index,
                max_approx=max_approx,
                use_native_op=use_native_op,
                label_loop=label_loop,
            ),
        )

    @staticmethod
    def ctc_best_path(
        *,
        logits: Tensor,
        logits_normalized: bool = False,
        targets: Tensor,
        input_spatial_dim: Dim,
        targets_spatial_dim: Dim,
        blank_index: int,
        label_loop: bool = True,
    ) -> Tensor:
        """
        CTC best path on packed logits, via the packed native Viterbi op
        (see :class:`returnn.native_op.FastViterbiPackedOp`), the operands as for :func:`ctc_loss`.
        The path comes back in the packing of the logits, blank on their gap and bound frames.
        Falls back to the generic (unpack) handling if not applicable.
        """
        targets_ = unpack(targets) if is_packed(targets) else targets
        raw = logits.raw_tensor if is_packed(logits) else None
        if (
            raw is not None
            and raw.inner_backend.name == "torch"
            and len(raw.orig_dims) == 2
            and raw.orig_dims[-1] == input_spatial_dim
            and logits.feature_dim is not None
            and set(raw.inner.dims) == {raw.packed_dim, logits.feature_dim}
            and targets_.dims_set == {raw.orig_dims[0], targets_spatial_dim}
        ):
            batch_dim = raw.orig_dims[0]
            device = logits.device
            # the native op is float32-only
            logits_t = rf.cast(raw.inner.copy_transpose([raw.packed_dim, logits.feature_dim]), "float32").raw_tensor
            starts_rf, _ = raw.seq_starts()
            seq_starts = rf.cast(rf.copy_to_device(starts_rf, device), "int32").copy_compatible_to_dims_raw([batch_dim])
            in_lens = rf.copy_to_device(input_spatial_dim.dyn_size_ext, device).copy_compatible_to_dims_raw([batch_dim])
            targets_raw = rf.copy_to_device(targets_, device).copy_compatible_to_dims_raw(
                [batch_dim, targets_spatial_dim]
            )
            tgt_lens = rf.copy_to_device(targets_spatial_dim.dyn_size_ext, device).copy_compatible_to_dims_raw(
                [batch_dim]
            )
            # a length shared by all sequences comes without the batch dim, the op reads one per sequence
            tgt_lens = tgt_lens.expand(targets_raw.shape[0])
            # packed targets get the content-sized edge layout, see ctc_loss
            edges_bound = None
            if is_packed(targets):
                edges_bound = 5 * int(targets.raw_tensor.packed_dim.get_dim_value()) + 5 * int(
                    batch_dim.get_dim_value()
                )
            path_raw = raw.inner_backend.ctc_best_path_packed_raw(
                logits=logits_t,
                seq_starts=seq_starts,
                logits_seq_lens=in_lens,
                max_seq_len=int(input_spatial_dim.get_dim_value()),
                targets=targets_raw,
                targets_seq_lens=tgt_lens,
                label_loop=label_loop,
                logits_normalize=not logits_normalized,
                blank_index=blank_index,
                edges_bound=edges_bound,
            )
            path = Tensor("ctc_best_path", dims=[raw.packed_dim], dtype="int32", sparse_dim=logits.feature_dim)
            path.raw_tensor = path_raw
            return raw.rewrap(path, name="ctc_best_path")
        return _dim_aware_call(
            "ctc_best_path",
            (),
            dict(
                logits=logits,
                logits_normalized=logits_normalized,
                targets=targets,
                input_spatial_dim=input_spatial_dim,
                targets_spatial_dim=targets_spatial_dim,
                blank_index=blank_index,
                label_loop=label_loop,
            ),
        )

    @staticmethod
    def lstm(
        source: Tensor,
        *,
        state_h: Tensor,
        state_c: Tensor,
        ff_weight: Tensor,
        rec_weight: Tensor,
        bias: Optional[Tensor],
        spatial_dim: Dim,
        in_dim: Dim,
        out_dim: Dim,
    ) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        """
        LSTM over the packed frames. The recurrence runs per sequence and needs one row per sequence,
        so the source is unpacked, the inner backend runs the LSTM and the output takes the packing of the
        source again, its layout included.

        Under static tracing the recurrence runs over the whole padded buffer, since the inner backend reads
        the sequence lengths on the host to stop at the end of every sequence. The outputs of the real frames
        are the same, the recurrence is causal and the padding sits behind them, but the returned state is
        the one after the padded frames, not the one after the last frame of every sequence.
        """
        raw = source.raw_tensor
        assert isinstance(raw, PackedRawTensor)
        assert spatial_dim in raw.orig_dims, f"PackedBackend.lstm: spatial dim {spatial_dim} is not packed in {source}"
        kwargs = dict(
            state_h=state_h,
            state_c=state_c,
            ff_weight=ff_weight,
            rec_weight=rec_weight,
            bias=bias,
            spatial_dim=spatial_dim,
            in_dim=in_dim,
            out_dim=out_dim,
        )
        padded = unpack(source)
        if rf.is_static_traceable():
            out, state = _lstm_over_padded_buffer(padded, **kwargs)
        else:
            out, state = raw.inner_backend.lstm(padded, **kwargs)
        return _pack_plain_like(out, raw, all_dims=True), state


# All other structural ops go through the generic dim-aware wrapper:
# packed data directly if the call does not reference the packed dims, otherwise unpack fallback.
for _name in [
    "batch_norm",
    "expand_dim",
    "flip_no_mask",
    "masked_scatter",
    "reshape",
    "sort",
    "split",
    "split_dims",
    "squeeze",
    "stack",
    "top_k",
    "transposed_conv",
]:
    setattr(PackedBackend, _name, _make_dim_aware_op(_name))


def _last_row(packed_dim: Dim, dtype: str) -> Union[int, Tensor]:
    """
    :return: index of the last row of a packed buffer, to clip gather indices against.
        A static packed dim (the traced/captured regime) gives a plain int, a dynamic one a Tensor.
    """
    n = packed_dim.get_dim_value_tensor()
    return n - 1 if isinstance(n, int) else rf.cast(n - 1, dtype)


def _shifts_along_the_packed_dim(source: Tensor, axis: Dim) -> bool:
    """
    Tells whether a shift of the source along the axis can stay in the packing of the source.

    :param source:
    :param axis:
    :return: whether source is packed over (seqs, axis)
    """
    raw = source.raw_tensor
    return isinstance(raw, PackedRawTensor) and len(raw.orig_dims) == 2 and axis == raw.orig_dims[-1]


def _packed_shift(source: Tensor, *, axis: Dim, amount: int, pad_value: Union[Tensor, Any]) -> Tensor:
    """
    Shifts every sequence along the innermost packed dim by one gather over the packed buffer.

    :param source: packed over (seqs, axis)
    :param axis: the innermost packed dim
    :param amount: frames to shift by, positive to the right and negative to the left, the sequence starts stay
    :param pad_value: value of the frames from before the start (right shift) or beyond the length (left shift)
    :return: the shifted tensor in the same packing, gap and junk frames get arbitrary finite values
    """
    raw = _raw(source)
    dev = raw.inner.device
    if isinstance(pad_value, Tensor) and set(pad_value.dims) & set(raw.orig_dims):
        pad_value = _pack_like(pad_value, raw)
    rows = rf.range_over_dim(raw.packed_dim, device=dev)
    local = _frame_coords(raw, axis)
    if amount >= 0:
        valid = local >= amount
    else:
        seq = _frame_coords(raw, raw.orig_dims[0])
        lens = _device_lens(raw)
        if lens is None:
            lens = rf.copy_to_device(raw.seq_lens, dev)
        lens_at = rf.cast(rf.gather(lens, indices=seq, axis=raw.orig_dims[0]), local.dtype)
        valid = local - amount < lens_at
    src = rf.clip_by_value(rows - amount, 0, _last_row(raw.packed_dim, rows.dtype))
    inner = rf.gather(raw.inner, indices=src, axis=raw.packed_dim)
    inner = rf.where(valid, inner, pad_value)
    out = raw.rewrap(inner, name="shift")
    if source.sparse_dim is not None:
        out.sparse_dim = source.sparse_dim
    if source.feature_dim is not None and source.feature_dim in out.dims:
        out.feature_dim = source.feature_dim
    return out


def _concat_seq_wise_applicable(
    sources: Sequence[Tuple[Tensor, Dim]],
    raws: Sequence[Optional[PackedRawTensor]],
    out_dim: Dim,
) -> bool:
    """
    Whether the per-seq concat can serve these sources, i.e. every one of them is packed,
    is concatenated along its own packed spatial dim over a shared batch,
    and the output lens are known per seq.
    """
    if len(sources) < 2 or any(r is None for r in raws):
        return False
    if any(len(r.orig_dims) != 2 for r in raws):
        return False
    batch = raws[0].orig_dims[0]
    if any(r.orig_dims[0] != batch or d != r.orig_dims[-1] for (_, d), r in zip(sources, raws)):
        return False
    return out_dim.dyn_size_ext is not None


def _concat_out_packed_dim(raws: Sequence[PackedRawTensor], out_dim: Dim, batch: Dim, dev: str) -> Dim:
    """
    :return: the packed dim for a concat result: every source's content, end to end.
        Static when tracing, since a captured buffer size must not vary per batch.
    """
    if not rf.is_static_traceable():
        total = None
        for raw in raws:
            lens = raw.orig_dims[-1].get_size_tensor(device=dev)
            n = rf.reduce_sum(lens, axis=batch)
            total = n if total is None else total + n
        return Dim(total, name="packed_concat")
    bounds = [r.content_bound for r in raws]
    assert all(b is not None for b in bounds), (
        f"packed concat: static traceable needs a content bound on every source, got {bounds}."
        f" It comes from the packed buffer size (pack total_bound / packed_batch_size)."
    )
    del out_dim  # the bound is the sum of the sources', not derived from the concat dim
    return Dim(sum(bounds), name="packed_concat")


def _repeat_out_packed_dim(
    in_raw: PackedRawTensor, out_spatial_dim: Dim, out_lens: Tensor, batch_dim_: Dim, dev: str
) -> Dim:
    """
    :return: the packed dim for a repeat result. Static when tracing, since a captured buffer
        size must not vary per batch; the exact total otherwise.

        The static size is the input's content bound scaled by the declared expansion factor,
        which the caller put on out_spatial_dim.
        Bounding each sequence separately instead
        would assume every one of them at its full length at once, which is far looser.
    """
    if not rf.is_static_traceable():
        return Dim(rf.copy_to_device(rf.reduce_sum(out_lens, axis=batch_dim_), dev), name="repeat_packed")
    in_spatial_dim = in_raw.orig_dims[-1]
    # noinspection PyProtectedMember
    in_cap = in_spatial_dim.capacity or in_spatial_dim._derived_capacity()
    # noinspection PyProtectedMember
    out_cap = out_spatial_dim.capacity or out_spatial_dim._derived_capacity()
    assert in_cap and out_cap and in_raw.content_bound, (
        f"packed repeat: static traceable needs a bound on {out_spatial_dim}"
        f" (in cap {in_cap}, out cap {out_cap}, in content bound {in_raw.content_bound})."
        f" Pass max_len_factor to rf.repeat, which declares one."
    )
    factor = -(-out_cap // in_cap)
    return Dim(in_raw.content_bound * factor, name="repeat_packed")


def _gather_plain_by_packed_indices(
    source: Tensor, *, indices: Tensor, axis: Dim, clip_to_valid: bool
) -> Optional[Tensor]:
    """
    Gather along a plain axis from a plain source over (some of) the packed dims of the indices,
    e.g. from a per-seq table [batch, vocab].
    The coords of every frame are folded into its index,
    so the source is never expanded to the frames.

    :return: packed like the indices, or None if not applicable (then the generic route)
    """
    raw = _raw(indices)
    in_dims = [d for d in raw.orig_dims if d in source.dims]
    if not in_dims or axis not in source.dims or _dim_refs_packed(axis, raw):
        return None
    if axis.dyn_size_ext is not None and axis.dyn_size_ext.dims:
        return None
    # the raw shape, not the dim values, as in _pack_like
    # noinspection PyProtectedMember
    shape = source._raw_backend.get_shape_tuple_raw(source.raw_tensor)
    pos = rf.cast(raw.inner, "int64")
    if clip_to_valid:
        pos = rf.clip_by_value(pos, 0, shape[source.dims.index(axis)] - 1)
    idx = None
    for d in in_dims:
        coords = rf.cast(_frame_coords(raw, d), "int64")
        idx = coords if idx is None else idx * shape[source.dims.index(d)] + coords
    idx = idx * shape[source.dims.index(axis)] + pos
    source_flat, flat_dim = rf.merge_dims(source, dims=in_dims + [axis])
    return raw.rewrap(rf.gather(source_flat, indices=idx, axis=flat_dim), name="gather")


def _gather_per_seq(source: Tensor, raw: PackedRawTensor, *, indices: Tensor, clip_to_valid: bool) -> Optional[Tensor]:
    """
    Gather along the innermost packed dim with indices over the sequences but not over the gathered dim
    (one frame per sequence, or a static number of them):
    every sequence selects among its own frames and the packing is left behind,
    so the result is a plain tensor over the dims of the indices and the other dims of the source,
    as the padded gather produces. A sequence without frames has no row to read, its result is zero.

    :param source: packed over (seqs, frames)
    :param raw: its packing
    :param indices: over the seqs dim and otherwise static dims only
    :param clip_to_valid: clip every index into its sequence
    :return: the plain result, or None when the indices are over anything else
    """
    seqs_dim = raw.orig_dims[0]
    if seqs_dim not in indices.dims or not all(d == seqs_dim or d.dimension is not None for d in indices.dims):
        return None
    dev = raw.inner.device
    starts, starts_dim = raw.seq_starts(device=dev)
    assert starts_dim == seqs_dim, (starts_dim, seqs_dim)
    idx = rf.cast(rf.copy_to_device(indices, dev), starts.dtype)
    lens = raw.orig_dims[-1].get_size_tensor(device=dev)
    if clip_to_valid:
        idx = _clip_into_seqs(raw, idx, seq=rf.range_over_dim(seqs_dim, device=dev))
    rows = rf.combine_bc(starts, "+", idx)
    rows = rf.clip_by_value(rows, 0, _last_row(raw.packed_dim, rows.dtype))
    out = rf.gather(raw.inner, indices=rows, axis=raw.packed_dim)
    # the start of a sequence without frames is a row of another sequence or a gap frame
    out = rf.where(rf.compare_bc(lens, ">", 0), out, 0)
    # the metadata of the virtual tensor, not of the inner buffer, which keeps what it had at the packing
    out.sparse_dim = source.sparse_dim
    out.feature_dim = source.feature_dim if source.feature_dim in out.dims else None
    return out


def _gather_plain_into_indices_packing(
    source: Tensor, *, indices: Tensor, axis: Dim, clip_to_valid: bool
) -> Optional[Tensor]:
    """
    Gather from a plain (padded) source with indices which are packed over a spatial dim of the same sequences,
    e.g. padded keys read at the positions the cells of a packed lattice attend.

    Every frame of the indices reads the row of its own sequence in the source at the position it holds,
    through one flat index over (seqs, axis), so the indices are not unpacked.
    The result takes the packing of the indices as it is.

    :param source: plain, over the seqs dim of the packing of the indices and over axis
    :param indices: packed over (seqs, some spatial), positions along axis
    :param axis: the dim gathered along
    :param clip_to_valid: clip the positions into each sequence
    :return: packed like the indices, or None if the call has another shape and has to take the generic route
    """
    idx_raw = _raw(indices)
    if len(idx_raw.orig_dims) != 2:
        return None
    seqs_dim, frame_dim = idx_raw.orig_dims
    if axis == seqs_dim or seqs_dim not in source.dims or axis not in source.dims:
        return None
    if any(d in source.dims for d in idx_raw.inner.dims) or frame_dim in source.dims:
        # a dim shared with the indices is a batch dim of the gather, which the flat index does not express
        return None
    # noinspection PyProtectedMember
    shape = source._raw_backend.get_shape_tuple_raw(source.raw_tensor)
    n_seqs, width = shape[source.dims.index(seqs_dim)], shape[source.dims.index(axis)]
    if not isinstance(n_seqs, int) or not isinstance(width, int):
        return None
    lens = axis.dyn_size_ext
    if lens is not None and lens.dims not in ((), (seqs_dim,)):
        return None

    dev = source.device
    # the sequence of every frame of the indices, gap frames get an in-bounds one and their result is junk
    seq = rf.cast(rf.copy_to_device(_frame_coords(idx_raw, seqs_dim), dev), "int64")
    idx = rf.cast(rf.copy_to_device(idx_raw.inner, dev), "int64")
    if clip_to_valid:
        if lens is None:
            last = width - 1
        else:
            last = rf.cast(axis.get_size_tensor(device=dev), "int64") - 1
            if last.dims:
                last = rf.gather(last, indices=rf.cast(seq, "int32"), axis=seqs_dim)
        idx = rf.clip_by_value(idx, 0, rf.maximum(last, 0) if isinstance(last, Tensor) else last)
    # re-tag both dims static with their raw extents: merging the dynamic ones would derive dynamic sizes
    # and masks for the flat dim, while only the memory layout matters here
    rows_dim = Dim(n_seqs, name="plain_rows")
    cols_dim = Dim(width, name=f"{axis.name or 'axis'}_cols")
    flat, _ = rf.replace_dim(source, in_dim=seqs_dim, out_dim=rows_dim)
    flat, _ = rf.replace_dim(flat, in_dim=axis, out_dim=cols_dim)
    flat, flat_dim = rf.merge_dims(flat, dims=[rows_dim, cols_dim])
    flat_idx = rf.clip_by_value(rf.combine_bc(seq * width, "+", idx), 0, n_seqs * width - 1)
    flat_idx.sparse_dim = flat_dim
    out = idx_raw.rewrap(rf.gather(flat, indices=flat_idx, axis=flat_dim), name="gather")
    if source.sparse_dim is not None:
        out.sparse_dim = source.sparse_dim
    if source.feature_dim is not None and source.feature_dim in out.dims:
        out.feature_dim = source.feature_dim
    return out


def _gather_relayout_out_dim(indices: Tensor, raw: PackedRawTensor) -> Optional[Dim]:
    """
    :param indices: the gather indices
    :param raw: the packing gathered from
    :return: the innermost packed dim of the result, if the indices introduce one,
        i.e. they are over (new spatial, static...) with a per-sequence length, as :func:`rf.window` builds.
        None if they have any other shape, and the gather has to take the generic route.
    """
    batch = raw.orig_dims[0]
    out_spatial_dim = None
    for dim in indices.dims:
        if dim == batch:
            continue
        size = dim.dyn_size_ext
        if size is None or not size.dims:
            # static, or one size for every sequence
            # (a scalar-sized dynamic dim, e.g. a window whose width is drawn per step):
            # either way a per-frame axis of the result, not a layout
            continue
        if size.dims != (batch,):
            return None  # dynamic over something else: no packing over (batch, dim) describes it
        if out_spatial_dim is not None:
            return None  # two new spatial dims: same
        out_spatial_dim = dim
    if out_spatial_dim is not None and out_spatial_dim in raw.inner.dims:
        if _plain_extents(raw, out_spatial_dim) is None:
            return None  # the source carries it as a plain dim, see _read_rows_at_frames
    return out_spatial_dim


def _scatter_relayout(
    source: Tensor,
    *,
    indices: Tensor,
    indices_dim: Union[Dim, Sequence[Dim]],
    mode: str,
    fill_value: Union[int, float],
    out_dim: Union[Dim, Sequence[Dim]],
) -> Optional[Tensor]:
    """
    Scatter along the innermost packed dim into a new spatial dim which has a length per sequence,
    e.g. frames written to their places in a longer stream.
    The inverse of :func:`_gather_relayout`:
    every source frame writes to the start of its own sequence in the result plus the position it holds.
    The result is a fresh dense packed buffer over (batch, out dim), and the source is never unpacked.
    A frame writes only if it is a sequence frame and its position lies inside its own result sequence.
    Everything else (gap and junk frames, positions in the padding of the result) goes to one extra row
    behind the buffer, which is cut off again.
    A neutral value would not do instead: the reduction drops the fill value of a position once anything is
    written there.

    :param source: packed over (batch, indices dim)
    :param indices: positions within the result sequence, plain over the packed dims or packed like the source
    :param indices_dim: see :func:`rf.scatter`
    :param mode: see :func:`rf.scatter`
    :param fill_value: see :func:`rf.scatter`
    :param out_dim: see :func:`rf.scatter`
    :return: packed over (batch, out dim), or None if the call has another shape and has to take the generic route
    """
    raw = _raw(source)
    indices_dims = [indices_dim] if isinstance(indices_dim, Dim) else list(indices_dim)
    out_dims = [out_dim] if isinstance(out_dim, Dim) else list(out_dim)
    if len(raw.orig_dims) != 2 or indices_dims != [raw.orig_dims[-1]] or len(out_dims) != 1:
        return None
    batch, out_spatial_dim = raw.orig_dims[0], out_dims[0]
    out_size = out_spatial_dim.dyn_size_ext
    if out_size is None or out_size.dims != (batch,) or out_spatial_dim in raw.inner.dims:
        return None  # no packing over (batch, out dim) describes the result
    if is_packed(indices):
        idx_raw = _raw(_conform_packing(indices, raw))
        if not raw.same_packing(idx_raw):
            return None
        idx = idx_raw.inner
    elif set(indices.dims) <= set(raw.orig_dims):
        idx = _pack_like(indices, raw)
    else:
        return None

    dev = raw.inner.device
    out_lens = out_spatial_dim.get_size_tensor(device=dev)
    out_packed_dim = _scatter_out_packed_dim(raw, out_spatial_dim, out_lens, batch, dev)
    helper = PackedRawTensor(
        inner=rf.zeros([out_packed_dim], dtype="int32", device=dev),
        packed_dim=out_packed_dim,
        orig_dims=(batch, out_spatial_dim),
        content_bound=out_packed_dim.dimension,
    )
    seq = _frame_coords(raw, batch)
    starts, seqs_dim = helper.seq_starts(device=dev)
    idx = rf.cast(idx, seq.dtype)
    out_len_at = rf.cast(rf.gather(out_lens, indices=seq, axis=batch), idx.dtype)
    writes = rf.logical_and(idx >= 0, idx < out_len_at)
    frames = _frame_mask(raw)
    if frames is not None:
        writes = rf.logical_and(writes, frames)
    dest = rf.cast(rf.gather(starts, indices=seq, axis=seqs_dim), idx.dtype) + idx
    n_rows = out_packed_dim.get_dim_value_tensor()
    if isinstance(n_rows, Tensor):
        n_rows = rf.cast(rf.copy_to_device(n_rows, dev), dest.dtype)
    dest = rf.where(writes, dest, n_rows)
    dump_dim = out_packed_dim + 1
    values = raw.inner
    if mode != "sum":
        # a nan in a row which writes nothing would get a nan gradient from the backward of a max or min
        values = rf.where(writes, values, 0)
    out_inner = raw.inner_backend.scatter(
        values, indices=dest, indices_dim=[raw.packed_dim], mode=mode, fill_value=fill_value, out_dim=dump_dim
    )
    out_inner, _ = rf.slice(out_inner, axis=dump_dim, size=out_packed_dim, out_dim=out_packed_dim)
    out = helper.rewrap(out_inner, name="scatter")
    # a sparse dim assigned on the virtual tensor never reached the inner buffer
    if source.sparse_dim is not None:
        out.sparse_dim = source.sparse_dim
    return out


def _scatter_out_packed_dim(
    in_raw: PackedRawTensor, out_spatial_dim: Dim, out_lens: Tensor, batch: Dim, dev: str
) -> Dim:
    """
    :param in_raw: the packing scattered from
    :param out_spatial_dim: the innermost packed dim of the result
    :param out_lens: its per-sequence lengths, on the data device
    :param batch: the outer packed dim
    :param dev: the data device
    :return: the packed dim for a re-laid-out scatter.
        The exact total normally.
        Static when tracing, and then a proven bound (see :func:`_packed_total_bound`):
        unlike for a re-laid-out gather of windows or strides,
        the lengths of the result are independent of those of the source,
        so the capacity ratio bounds nothing here.
    """
    if not rf.is_static_traceable():
        return Dim(rf.copy_to_device(rf.reduce_sum(out_lens, axis=batch), dev), name="scatter_packed")
    # under tracing this resolves to the batch capacity (e.g. torch_cuda_graph batch_size_bound)
    n_seqs = batch.get_dim_value_tensor()
    assert isinstance(n_seqs, int), f"packed scatter: static traceable needs a bounded batch dim, got {batch}"
    bound = _packed_total_bound(out_spatial_dim, in_raw, n_seqs)
    assert bound is not None, f"packed scatter: static traceable needs a capacity on {out_spatial_dim}"
    return Dim(bound, name="scatter_packed")


def _record_total_bound(dim: Dim, bound: int) -> None:
    """
    Remembers what a packing over ``dim`` proves about the total of its lengths, so that a later op
    over that dim sees it even when it starts from another tensor
    (e.g. the two parts of one stream, each scattered from its own packing).

    Only under static tracing, where every buffer is bound-sized and its content bound therefore holds
    for every batch the traced program serves. Eager buffers hold one batch and prove nothing,
    and what one traced step declares says nothing about the next (the cache keys the step, see rf._cache).

    :param dim: the packed spatial dim
    :param bound: an upper bound on the sum of its lengths over all sequences
    """
    have = _total_bounds.get(dim)
    if have is None or bound < have:
        _total_bounds.set(dim, bound)


def _packed_total_bound(dim: Dim, in_raw: PackedRawTensor, n_seqs: int) -> Optional[int]:
    """
    :param dim: a spatial dim with a length per sequence
    :param in_raw: a packing whose innermost dim may have a known content bound
    :param n_seqs: the (bounded) number of sequences
    :return: a proven upper bound on the sum of the lengths of dim over all sequences, or None if there is none.
        Every source of one is an upper bound, so the tightest of them is taken:
        the number of sequences times the capacity (the size of the padded tensor),
        what a packing over the dim holds (which is what packing is about, see :func:`_record_total_bound`),
        and for a sum of dims the sum over its parts
        (e.g. a stream of frames and labels, each part by whatever is known about it).
    """
    bounds = []
    if dim == in_raw.orig_dims[-1] and in_raw.content_bound is not None:
        bounds.append(in_raw.content_bound)
    have = _total_bounds.get(dim)
    if have is not None:
        bounds.append(have)
    op = dim.derived_from_op
    if op is not None and op.kind == "add" and op.inputs:
        parts = [_packed_total_bound(part, in_raw, n_seqs) for part in op.inputs]
        if all(part is not None for part in parts):
            bounds.append(sum(parts))
    # noinspection PyProtectedMember
    capacity = dim.capacity or dim._derived_capacity()
    if capacity is not None:
        bounds.append(n_seqs * capacity)
    return min(bounds) if bounds else None


def _search_sorted_per_seq(
    sorted_seq: Tensor, values: Tensor, *, axis: Dim, side: str, out_dtype: str
) -> Optional[Tensor]:
    """
    search_sorted along a time dim with a length per sequence, where at least one operand is packed,
    e.g. the group of every key frame searched for the group of every query.
    All sequences are searched at once: every number gets its sequence index in front (seq * span + number),
    which makes the whole buffer one sorted sequence, rows outside the sequences count as the largest of their block,
    and the position found is taken relative to the start of its sequence.

    The span is the range the numbers really cover, read from them, not the range their dtype could hold.
    A span the size of the dtype would put a constant past the largest int32 into the encoding, and a backend
    that writes such an expression as an index (Inductor does) cannot hold it. The span is also a tensor, so
    no constant of that size reaches the generated code at all.

    :param sorted_seq: over (batch, axis) or only axis, packed over (batch, axis) or plain
    :param values: packed over (batch, some other time dim), or plain with the batch dim
    :param axis: the time dim searched along
    :param side: see :func:`rf.search_sorted`
    :param out_dtype: see :func:`rf.search_sorted`
    :return: the positions within every sequence, stored like values, or None if this does not apply
    """
    narrow_ints = ("int8", "uint8", "int16", "int32")
    if sorted_seq.dtype not in narrow_ints or values.dtype not in narrow_ints:
        return None
    packings = [_raw(x) for x in (sorted_seq, values) if is_packed(x)]
    if any(len(raw.orig_dims) != 2 for raw in packings):
        return None
    batch = packings[0].orig_dims[0]
    if any(raw.orig_dims[0] != batch for raw in packings) or axis.dyn_size_ext is None:
        return None
    if axis.dyn_size_ext.dims != (batch,):
        return None
    dev = packings[0].inner.device
    lens = rf.cast(axis.get_size_tensor(device=dev), "int64")

    # the sorted side as one flat buffer: for every row its number, its sequence and whether it belongs to one
    if is_packed(sorted_seq):
        sorted_raw = _raw(sorted_seq)
        if sorted_raw.orig_dims != (batch, axis) or sorted_raw.inner.dims != (sorted_raw.packed_dim,):
            return None
        flat, flat_dim = sorted_raw.inner, sorted_raw.packed_dim
        row_seq, row_local = _dev_seq_local(sorted_raw)
        starts, seqs_dim = sorted_raw.seq_starts(device=dev)
        if seqs_dim != batch:
            starts = rf.replace_dim_v2(starts, in_dim=seqs_dim, out_dim=batch)
        starts = rf.cast(starts, "int64")
    else:
        if not set(sorted_seq.dims) <= {batch, axis}:
            return None
        grid = sorted_seq if batch in sorted_seq.dims else rf.expand_dim(sorted_seq, dim=batch)
        flat, flat_dim = rf.merge_dims(grid.copy_transpose([batch, axis]), dims=[batch, axis])
        # noinspection PyProtectedMember
        width = grid._raw_backend.get_shape_tuple_raw(grid.raw_tensor)[grid.dims.index(axis)]
        rows = rf.range_over_dim(flat_dim, device=dev)
        row_seq, row_local = rows // width, rows % width
        row_seq.sparse_dim = batch
        starts = rf.cast(rf.range_over_dim(batch, device=dev), "int64") * width
    # noinspection PyProtectedMember
    n_rows = flat._raw_backend.get_shape_tuple_raw(flat.raw_tensor)[flat.dims.index(flat_dim)]
    if not isinstance(n_rows, int):
        return None
    in_seq = rf.cast(row_local, "int64") < rf.gather(lens, indices=row_seq, axis=batch)
    keys_i64 = rf.cast(flat, "int64")

    # the values, each with the sequence it belongs to
    if is_packed(values):
        values_raw = _raw(values)
        if axis in values_raw.orig_dims:
            return None
        values_inner = values_raw.inner
        values_seq = _frame_coords(values_raw, batch)
        values_valid = _frame_mask(values_raw)
    else:
        if batch not in values.dims or axis in values.dims:
            return None
        values_raw, values_inner, values_valid = None, values, None
        values_seq = rf.range_over_dim(batch, device=dev)
    values_seq = rf.cast(values_seq, "int64")
    values_i64 = rf.cast(values_inner, "int64")

    # the numbers a junk row holds are whatever its buffer held, so they must not widen the span
    keys_seen = rf.where(in_seq, keys_i64, 0)
    values_seen = rf.where(values_valid, values_i64, 0) if values_valid is not None else values_i64
    lo = rf.minimum(rf.reduce_min(keys_seen, axis=keys_seen.dims), rf.reduce_min(values_seen, axis=values_seen.dims))
    hi = rf.maximum(rf.reduce_max(keys_seen, axis=keys_seen.dims), rf.reduce_max(values_seen, axis=values_seen.dims))
    span = hi - lo + 2  # one slot above the largest number, where the rows outside a sequence go

    number = rf.where(in_seq, keys_i64 - lo, span - 1)
    flat_sorted = rf.cast(row_seq, "int64") * span + number
    # searched over the raw width of the buffer, which is sorted throughout, so no length applies to it
    rows_static = Dim(n_rows, name="search_sorted_rows")
    flat_sorted = rf.replace_dim_v2(flat_sorted, in_dim=flat_dim, out_dim=rows_static)
    wanted = rf.combine_bc(values_seq * span, "+", values_i64 - lo)

    found = rf.search_sorted(flat_sorted, wanted, axis=rows_static, side=side, out_dtype="int64")
    seq_start = rf.gather(starts, indices=rf.cast(values_seq, "int32"), axis=batch)
    seq_len = rf.gather(lens, indices=rf.cast(values_seq, "int32"), axis=batch)
    local = rf.minimum(rf.relu(rf.combine_bc(found, "-", seq_start)), seq_len)
    local = rf.cast(local, out_dtype)
    local.sparse_dim = axis
    if values_raw is None:
        return local
    out = values_raw.rewrap(local, name="search_sorted")
    out.sparse_dim = axis
    return out


def _plain_extents(raw: PackedRawTensor, dim: Dim) -> Optional[Tuple[int, int]]:
    """
    :param raw: a packing
    :param dim: a plain dim of its inner buffer
    :return: (rows, width), the raw extents of the packed dim and of dim (no host read on torch),
        or None if the backend does not know them as python ints
    """
    inner = raw.inner
    # noinspection PyProtectedMember
    shape = inner._raw_backend.get_shape_tuple_raw(inner.raw_tensor)
    rows, width = shape[inner.dims.index(raw.packed_dim)], shape[inner.dims.index(dim)]
    if not isinstance(rows, int) or not isinstance(width, int):
        return None
    return rows, width


def _read_rows_at_frames(raw: PackedRawTensor, *, rows: Tensor, frame: Tensor, frame_dim: Dim) -> Tensor:
    """
    Reads one row of the packed source buffer per output frame of a re-laid-out gather.

    A dim which the source shares with the indices is a batch dim of the gather.
    The spatial dim of the indices (frame_dim) is folded into the packed dim of the result,
    so when the source carries it as a plain dim (e.g. a label by frame lattice read along an alignment),
    frame t must read column t of its row, not the whole row.
    The buffer is then read through one flat index, row * width + frame, and never expanded per frame.

    :param raw: packing of the source
    :param rows: [result packed dim, ...], the row of the source buffer for every output frame
    :param frame: [result packed dim], the position of every output frame within its sequence
    :param frame_dim: the spatial dim of the indices
    :return: [result packed dim, ...] + the remaining dims of the source buffer
    """
    inner = raw.inner
    if frame_dim not in inner.dims:
        return rf.gather(inner, indices=rows, axis=raw.packed_dim)
    n_rows, width = _plain_extents(raw, frame_dim)
    # static dims of the raw extents: merging the dynamic ones would derive sizes and masks for the flat dim
    rows_dim = Dim(n_rows, name="packed_rows")
    cols_dim = Dim(width, name=f"{frame_dim.name or 'frame'}_cols")
    inner, _ = rf.replace_dim(inner, in_dim=raw.packed_dim, out_dim=rows_dim)
    inner, _ = rf.replace_dim(inner, in_dim=frame_dim, out_dim=cols_dim)
    flat, flat_dim = rf.merge_dims(inner, dims=[rows_dim, cols_dim])
    flat_idx = rf.cast(rows, "int64") * width + rf.cast(frame, "int64")  # int64: exceeds int32 for a big lattice
    flat_idx.sparse_dim = flat_dim
    return rf.gather(flat, indices=flat_idx, axis=flat_dim)


def _gather_relayout(
    source: Tensor, raw: PackedRawTensor, *, indices: Tensor, clip_to_valid: bool, out_spatial_dim: Dim
) -> Tensor:
    """
    Gather along the innermost packed dim with indices that bring their own spatial dim,
    e.g. :func:`rf.window`, which asks for [out spatial, window] positions per sequence.

    The result is a fresh dense packed buffer over (batch, out spatial):
    the strides of the source layout do not carry over, so gap and align start at 0 and 1,
    and any gap the model wants comes from a later regap.
    Every output frame reads its own sequence's start plus the position the indices give it,
    so the source is never unpacked.

    :param source: packed
    :param raw: its packing
    :param indices: positions within the sequence, see :func:`_gather_relayout_out_dim`
    :param clip_to_valid: clip the positions into each sequence
    :param out_spatial_dim: the innermost packed dim of the result
    :return: packed over (batch, out_spatial_dim)
    """
    batch = raw.orig_dims[0]
    dev = raw.inner.device
    out_lens = out_spatial_dim.get_size_tensor(device=dev)
    out_packed_dim = _gather_out_packed_dim(raw, out_spatial_dim, out_lens, batch, dev)
    helper = PackedRawTensor(
        inner=rf.zeros([out_packed_dim], dtype="int32", device=dev),
        packed_dim=out_packed_dim,
        orig_dims=(batch, out_spatial_dim),
        content_bound=out_packed_dim.dimension,
    )
    seq = _frame_coords(helper, batch)
    local = _frame_coords(helper, out_spatial_dim)

    # the indices for this frame; _frame_coords keeps the coords in bounds, so no clipping here
    idx = rf.gather(indices, indices=local, axis=out_spatial_dim)
    if batch in idx.dims:
        idx = rf.gather(idx, indices=seq, axis=batch)
    idx = rf.cast(idx, local.dtype)
    return _gather_at_positions(source, raw, helper, seq=seq, idx=idx, frame=local, clip_to_valid=clip_to_valid)


def _gather_into_indices_packing(
    source: Tensor, raw: PackedRawTensor, *, indices: Tensor, clip_to_valid: bool
) -> Optional[Tensor]:
    """
    Gather along the innermost packed dim with indices which are packed over another spatial dim
    of the same sequences, e.g. label states read at the label position every frame of an alignment holds.

    Every frame of the indices reads the start of its own sequence in the source plus the position it holds,
    so neither side is unpacked.
    The result takes the packing of the indices as it is (gap, align, layout lens and bound),
    thus no new buffer bound is needed under static tracing.

    :param source: packed over (seqs, source spatial)
    :param raw: its packing
    :param indices: packed over (seqs, another spatial), positions within the source sequence
    :param clip_to_valid: clip the positions into each sequence
    :return: packed like the indices, or None if the two packings do not share the seqs dim
    """
    idx_raw = _raw(indices)
    seqs_dim = raw.orig_dims[0]
    if len(idx_raw.orig_dims) != 2 or idx_raw.orig_dims[0] != seqs_dim:
        return None
    frame_dim = idx_raw.orig_dims[-1]
    if frame_dim in raw.inner.dims and _plain_extents(raw, frame_dim) is None:
        # the source carries the spatial dim of the indices as a plain dim, see _read_rows_at_frames
        return None
    inner, dev = raw.inner, raw.inner.device
    read_dims = [d for d in (raw.packed_dim, frame_dim) if d in inner.dims]
    raw_shape = raw.inner_backend.get_shape_tuple_raw(inner.raw_tensor)
    extents = [raw_shape[inner.dims.index(d)] for d in read_dims]
    empty = any(isinstance(n, int) and n == 0 for n in extents)
    lens = idx_raw.seq_lens
    # the lens are read from the host only once the source is empty
    if empty and not rf.is_static_traceable() and int(rf.reduce_sum(lens, axis=list(lens.dims)).raw_tensor) == 0:
        # no frame reads, but the indices can still have junk rows, which a gather from nothing cannot serve
        rest = [d for d in inner.dims if d not in read_dims and d not in idx_raw.inner.dims]
        dims = list(idx_raw.inner.dims) + rest
        feature_dim = inner.feature_dim if inner.feature_dim in dims else None
        out = rf.zeros(dims, dtype=source.dtype, sparse_dim=source.sparse_dim, feature_dim=feature_dim, device=dev)
        if rf.is_float_dtype(source.dtype):
            out = out + rf.reduce_sum(inner, axis=read_dims, use_mask=False)  # zero, keeps the gradient path
            out.feature_dim = feature_dim
        return idx_raw.rewrap(out, name="gather")
    # the sequence of every frame of the indices; gap frames get an in-bounds one, their result is junk
    seq = rf.copy_to_device(_frame_coords(idx_raw, seqs_dim), dev)
    idx = rf.cast(rf.copy_to_device(idx_raw.inner, dev), seq.dtype)
    frame = rf.copy_to_device(_frame_coords(idx_raw, frame_dim), dev)
    return _gather_at_positions(source, raw, idx_raw, seq=seq, idx=idx, frame=frame, clip_to_valid=clip_to_valid)


def _gather_at_positions(
    source: Tensor,
    raw: PackedRawTensor,
    out_raw: PackedRawTensor,
    *,
    seq: Tensor,
    idx: Tensor,
    frame: Tensor,
    clip_to_valid: bool,
) -> Tensor:
    """
    Every frame of the result reads the start of its own sequence in the source plus the position it holds.

    :param source: packed
    :param raw: its packing
    :param out_raw: packing of the result
    :param seq: [result packed dim], the sequence of every frame of the result
    :param idx: [result packed dim, ...], the position within the source sequence which it reads
    :param frame: [result packed dim], the position of every frame of the result within its sequence
    :param clip_to_valid: clip the positions into each sequence
    :return: packed like out_raw
    """
    if clip_to_valid:
        idx = _clip_into_seqs(raw, idx, seq=seq)
    starts, seqs_dim = raw.seq_starts(device=raw.inner.device)
    src = rf.cast(rf.gather(starts, indices=seq, axis=seqs_dim), idx.dtype) + idx
    src = rf.clip_by_value(src, 0, _last_row(raw.packed_dim, src.dtype))
    frame_dim = out_raw.orig_dims[-1]
    out = out_raw.rewrap(_read_rows_at_frames(raw, rows=src, frame=frame, frame_dim=frame_dim), name="gather")
    # a sparse dim assigned on the virtual tensor never reached the inner buffer
    if source.sparse_dim is not None:
        out.sparse_dim = source.sparse_dim
    return out


def _clip_into_seqs(raw: PackedRawTensor, idx: Tensor, *, seq: Tensor) -> Tensor:
    """
    :param raw: a packing
    :param idx: positions within its sequences
    :param seq: the sequence of every position
    :return: idx clipped into its sequence
    """
    lens = raw.orig_dims[-1].get_size_tensor(device=raw.inner.device)
    last = rf.cast(rf.gather(lens, indices=seq, axis=raw.orig_dims[0]), idx.dtype) - 1
    return rf.clip_by_value(idx, 0, last)


def _gather_into_packing(source: Tensor, raw: PackedRawTensor, target: PackedRawTensor, *, start: int) -> Tensor:
    """
    Slice along the innermost packed dim into an existing packing over the same sequences,
    e.g. back into the packing a pad started from, so the result shares its packed dim.
    Every frame of the target reads the source frame ``start`` positions further into its own sequence.

    :param source: packed
    :param raw: its packing
    :param target: the packing of the result, over the outer packed dims of the source and the sliced spatial dim
    :param start: where the slice starts within each sequence
    :return: packed like target
    """
    batch = raw.orig_dims[0]
    dev = raw.inner.device
    helper = PackedRawTensor(
        inner=rf.zeros([target.packed_dim], dtype="int32", device=dev),
        packed_dim=target.packed_dim,
        orig_dims=target.orig_dims,
        gap=target.gap,
        align=target.align,
        layout_lens=target.layout_lens,
        content_bound=target.content_bound,
        unpadded=target.unpadded,
    )
    seq = _frame_coords(helper, batch)
    local = _frame_coords(helper, target.orig_dims[-1])
    starts, seqs_dim = raw.seq_starts(device=dev)
    src = rf.cast(rf.gather(starts, indices=seq, axis=seqs_dim), local.dtype) + local + start
    src = rf.clip_by_value(src, 0, _last_row(raw.packed_dim, src.dtype))
    out = helper.rewrap(rf.gather(raw.inner, indices=src, axis=raw.packed_dim), name="gather")
    # a sparse dim assigned on the virtual tensor never reached the inner buffer
    if source.sparse_dim is not None:
        out.sparse_dim = source.sparse_dim
    return out


def _gather_out_packed_dim(
    in_raw: PackedRawTensor, out_spatial_dim: Dim, out_lens: Tensor, batch: Dim, dev: str
) -> Dim:
    """
    :param in_raw: the packing gathered from
    :param out_spatial_dim: the innermost packed dim of the result
    :param out_lens: its per-sequence lengths, on the data device
    :param batch: the outer packed dim
    :param dev: the data device
    :return: the packed dim for a re-laid-out gather.
        Static when tracing, since a captured buffer size must not vary per batch;
        the exact total otherwise.
        The static size is what a packing over the result dim already proves about its total
        (see :func:`_record_total_bound`), e.g. for text codes read at the encoder frames.
        Without one (a fresh dim of a stride or a window, whose lengths follow those of the source)
        it is the input content bound scaled by the capacity ratio,
        plus one frame per sequence for the per-sequence rounding up a stride can cost.
    """
    if not rf.is_static_traceable():
        return Dim(rf.copy_to_device(rf.reduce_sum(out_lens, axis=batch), dev), name="gather_packed")
    proven = _total_bounds.get(out_spatial_dim)
    if proven is not None:
        # the ratio below holds only where the result lengths follow the source lengths,
        # which a dim with a packing of its own does not promise
        return Dim(proven, name="gather_packed")
    in_spatial_dim = in_raw.orig_dims[-1]
    # noinspection PyProtectedMember
    in_cap = in_spatial_dim.capacity or in_spatial_dim._derived_capacity()
    # noinspection PyProtectedMember
    out_cap = out_spatial_dim.capacity or out_spatial_dim._derived_capacity()
    assert in_cap and out_cap and in_raw.content_bound, (
        f"packed gather: static traceable needs a bound on {out_spatial_dim}"
        f" (in cap {in_cap}, out cap {out_cap}, in content bound {in_raw.content_bound})."
        f" It comes from the packed buffer size (pack total_bound / packed_batch_size)."
    )
    # under tracing this resolves to the batch capacity (e.g. torch_cuda_graph batch_size_bound)
    n_seqs = batch.get_dim_value_tensor()
    assert isinstance(n_seqs, int), f"packed gather: static traceable needs a bounded batch dim, got {batch}"
    # the capacity ratio bounds the content,
    # plus a frame per sequence for the rounding up that a per-sequence ceildiv (a stride) can cost
    return Dim(-(-in_raw.content_bound * out_cap // in_cap) + n_seqs, name="gather_packed")


def is_packed(source: Tensor) -> bool:
    """:return: whether source has packed storage"""
    return isinstance(source.raw_tensor, PackedRawTensor)


def flat_content(source: Tensor, *, out_dim: Optional[Dim] = None) -> Tuple[Tensor, Dim]:
    """
    The packed content as a PLAIN tensor over one flat dim (dense gap-0 layout),
    i.e. exactly what :func:`returnn.frontend.pack_padded` over the packed (virtual) dims
    returns for a padded tensor -- but here without any select (a re-layout at most).

    :param source: packed tensor
    :param out_dim: the flat dim; created if not given
        (dyn size = total content, capacity bounded by the physical packed dim).
        The flat tensor is sized to it (to its capacity under static tracing).
    :return: (flat tensor, out_dim)
    """
    raw = source.raw_tensor
    assert isinstance(raw, PackedRawTensor)
    if raw.gap != 0 or raw.align != 1:
        source = regap(source, 0, align=1)
        raw = source.raw_tensor
    inner = raw.inner
    lens = raw.layout_lens
    if lens is None:
        # e.g. after pad/regap: take the per-seq lens from the virtual spatial dim
        lens = raw.orig_dims[-1].get_dyn_size_ext_for_device(inner.device)
    total = rf.reduce_sum(lens, axis=lens.dims)
    if out_dim is None:
        out_dim = Dim(total, name="packed", bounded_by=raw.packed_dim)
    elif out_dim.dyn_size_ext is None or out_dim.dyn_size_ext.raw_tensor is None:
        out_dim.dyn_size_ext = total
    # a bound buffer (pack total_bound) differs from out_dim in general; the content is a prefix of it
    out = rf.replace_dim_v2(inner, in_dim=raw.packed_dim, out_dim=out_dim)
    # the tail beyond the content is junk (stale buffer values) under bound shapes;
    # zero it: e.g. sparse (index) tensors would otherwise index out of bounds downstream,
    # independent of any masked reduction later
    mask = rf.sequence_mask([out_dim], device=out.device)
    out = rf.where(mask, out, 0)
    return out, out_dim


def _auto_pack_dims(source: Tensor) -> Tuple[Dim, ...]:
    """
    :return: all dyn dims of source, plus the dims their sizes depend on (typically batch).
        order: size dims (batch) first, then the dyn dims in source order.
    """
    dims = []
    for d in source.dims:
        if d.dyn_size_ext is not None:
            for size_dim in d.dyn_size_ext.dims:
                if size_dim not in dims:
                    dims.append(size_dim)
    for d in source.dims:
        if d.dyn_size_ext is not None and d not in dims:
            dims.append(d)
    return tuple(dims)


def pack_import(
    inner_flat: Tensor,
    *,
    batch_dim: Dim,
    spatial_dim: Dim,
    packed_dim: Dim,
    feature_dim: Optional[Dim] = None,
) -> Tensor:
    """
    Import an already-flat inner tensor into packed storage,
    i.e. the sequences are already concatenated along the packed dim, without padding.
    This is the entry point for the packed data pipeline (collate_batch),
    where the flat buffer never went through a padded intermediate.

    :param inner_flat: dims [packed_dim, feature...], the concatenated dense buffer
    :param batch_dim: virtual batch dim
    :param spatial_dim: virtual spatial (time) dim,
        must carry the per-seq sizes (dyn_size_ext over [batch_dim])
    :param packed_dim: the packed dim (total frames), must match inner_flat's first dim
    :param feature_dim: optional feature dim for the result
    :return: tensor with virtual dims [batch_dim, spatial_dim, feature...], packed (dense) storage
    """
    assert packed_dim in inner_flat.dims
    if feature_dim is not None and inner_flat.feature_dim is None:
        inner_flat.feature_dim = feature_dim
    helper = PackedRawTensor(
        inner=inner_flat,
        packed_dim=packed_dim,
        orig_dims=(batch_dim, spatial_dim),
        # dense flat storage: a static buffer bound is a content bound
        content_bound=packed_dim.dimension,
    )
    return helper.rewrap(inner_flat, name=inner_flat.name)


def _lattice_source(source: Tensor, spatial_dim: Dim, device) -> Tuple[Tensor, Tensor]:
    """
    The flat buffer of one lattice operand and where every sequence starts in it.

    :param source: [batch, spatial_dim, feature], packed or padded
    :param spatial_dim: the dim the lattice indexes into
    :param device: where the starts are needed
    :return: (the flat buffer [positions, feature], the start of every sequence in it)
    """
    if is_packed(source):
        raw = _raw(source)
        starts, _ = raw.seq_starts(device=device)
        return raw.inner, rf.cast(starts, "int64")
    batch = [d for d in source.dims if d not in (spatial_dim, source.feature_dim)]
    assert len(batch) == 1, f"lattice: expected one batch dim in {source}, got {batch}"
    flat, _ = rf.merge_dims(source, dims=[batch[0], spatial_dim])
    starts = rf.range_over_dim(batch[0], device=device) * spatial_dim.get_dim_value()
    return flat, rf.cast(starts, "int64")


def monotonic_rnnt_lattice(
    enc: Tensor,
    pred: Tensor,
    *,
    enc_spatial_dim: Dim,
    prefix_dim: Dim,
    cells_bound: Optional[int] = None,
) -> Tuple[Tensor, Tensor, Dim]:
    """
    Gathers the encoder frame and the predictor state meeting in every cell of the monotonic RNN-T lattice.

    A sequence's lattice is its frames times its prefixes, so a padded lattice would give every sequence
    the batch's worst case on both axes. This builds the packed form straight away, one entry per real
    cell, and never materializes the padded one.

    The layout is the same for the RNN-T lattice (:func:`returnn.frontend.rnnt_loss`), only the paths through it differ.

    :param enc: [batch, enc_spatial_dim, D_enc], packed or padded.
        It can also come without a feature dim, [batch, enc_spatial_dim], e.g. the index of every frame,
        for a joint that finds what it reads per cell by that index
    :param pred: [batch, prefix_dim, D_pred], packed or padded
    :param enc_spatial_dim: the encoder frames
    :param prefix_dim: the label prefixes of the predictor, one more than the labels
    :param cells_bound: cells the buffer holds, the batch's own sum by default, a static capacity
        under CUDA graph capture, where reading the sum would be a host read
    :return: (encoder frames per cell, predictor states per cell, the packed lattice dim), both packed
    """
    from returnn.torch.util.monotonic_rnnt import lattice_index

    device = enc.device
    frame_lens = enc_spatial_dim.get_dyn_size_ext_for_device(device)
    prefix_lens = prefix_dim.get_dyn_size_ext_for_device(device)
    batch = frame_lens.dims[0]
    cells_per_seq = rf.cast(frame_lens, "int32") * rf.cast(prefix_lens, "int32")
    if cells_bound is None:
        assert not rf.is_static_traceable(), (
            "monotonic_rnnt_lattice: a static traceable step needs cells_bound, reading the batch's own"
            " sum is a host read"
        )
        cells_bound = int(rf.reduce_sum(cells_per_seq, axis=list(cells_per_seq.dims)).raw_tensor)

    seq, frame, prefix = lattice_index(frame_lens.raw_tensor, prefix_lens.raw_tensor.long() - 1, cells_bound)
    lattice_time = Dim(cells_per_seq, name="lattice")
    cells_dim = Dim(cells_bound, name="lattice:packed")

    out = []
    for source, spatial, coord, name in (
        (enc, enc_spatial_dim, frame, "enc_cells"),
        (pred, prefix_dim, prefix, "pred_cells"),
    ):
        flat, starts = _lattice_source(source, spatial, device)
        flat_dim = [d for d in flat.dims if d != source.feature_dim][0]
        positions = starts.raw_tensor[seq] + coord
        raw = flat.raw_tensor[positions.clamp(max=flat.raw_tensor.shape[0] - 1)]
        feature_dims = [source.feature_dim] if source.feature_dim is not None else []
        inner = Tensor(
            name, dims=[cells_dim] + feature_dims, dtype=flat.dtype, sparse_dim=source.sparse_dim, raw_tensor=raw
        )
        del flat_dim
        out.append(
            pack_import(
                inner,
                batch_dim=batch,
                spatial_dim=lattice_time,
                packed_dim=cells_dim,
                feature_dim=source.feature_dim,
            )
        )
    return out[0], out[1], lattice_time


def pack(
    source: Tensor,
    *,
    dims: Optional[Sequence[Dim]] = None,
    out_dim: Optional[Dim] = None,
    gap: int = 0,
    align: int = 1,
    total_bound: Optional[int] = None,
) -> Tensor:
    """
    Pack the given dims of source into packed storage.

    Unlike :func:`pack_padded`, the returned Tensor keeps the *original* (virtual) dims,
    so downstream model code is unchanged;
    only the storage (raw tensor) is packed.

    :param source: e.g. [batch, time, feature]
    :param dims: dims to pack, e.g. (batch, time). the order defines the packed layout.
        If not given: all dyn dims of source plus the dims their sizes depend on (typically batch).
    :param out_dim: the packed dim, created if not given.
        Pass the packed dim of another packed tensor to share the packing (e.g. logits and targets).
    :param gap: extra frames between sequences in the packed buffer
        (see :class:`PackedRawTensor`; e.g. for packed conv, specify by hand what the model needs).
    :param align: per-seq footprint alignment (see :class:`PackedRawTensor`;
        for strided ops, use the total downsampling factor of the model, and gap a multiple of it).
    :param total_bound: if given, allocate a fixed (upper-bound) packed buffer of this many frames
        instead of the exact total,
        so the packed dim is static (e.g. for CUDA-graph capture, where the buffer size must not vary per batch).
        The real-length layout fills the first frames,
        the rest are gap/padding (masked out like any gap frames).
    :return: tensor with same dims as source, packed storage
    """
    if dims is None:
        dims = _auto_pack_dims(source)
        assert dims, f"pack: no dims with dynamic length found in {source}"
    content_bound = None  # set below in the gapped/aligned branch (dense path: see the ctor call)
    if gap or align > 1 or total_bound is not None or (out_dim is not None and out_dim.dimension is not None):
        # gapped/aligned layout: scatter frames to their positions, zeros in between the sequences
        last = dims[-1]
        assert last.dyn_size_ext is not None, f"pack: innermost packed dim {last} needs dyn sizes"
        if out_dim is None:
            # total_bound: allocate a fixed (upper-bound) buffer instead of the exact total,
            # so the packed dim is STATIC -> capturable in a CUDA graph.
            # The real-length layout fills the first frames,
            # the rest are gap/padding (masked out like any gap frames).
            assert not (total_bound is None and rf.is_static_traceable()), (
                f"pack: static traceable (rf.is_static_traceable) requires total_bound, got dims {list(dims)}."
                f" Deriving it from the per-seq capacities would assume every seq at its full length"
                f" at once, which the batch size already rules out."
            )
            out_dim = Dim(
                total_bound if total_bound is not None else _packed_total(dims, gap, align), name="packed_gap"
            )
        pos = _clamped_padded_positions(dims, gap, align, out_dim=out_dim, device=source.device)
        content_bound = None
        if out_dim.dimension is not None:
            n_cap = _capacity_n(dims)
            if n_cap is not None:
                # the content bound implied by the declared buffer bound and this layout,
                # carried on the packing so ALL later re-layout bounds derive absolutely from it.
                # Only the gap term is subtracted, because the batcher sums RAW CONTENT lens
                # (packed_batch_size, see pipeline.py) -- so this stays a valid bound on what a
                # batch may carry. Deliberately NOT also minus capacity*(align-1): that would be
                # tighter than the batcher's own budget and would reject batches it legitimately
                # forms. The consequence, once align > 1: this is a NECESSARY but not sufficient
                # condition, and the per-seq ends_max check right below is the one that actually
                # catches a layout that does not fit.
                # (An earlier version of this comment justified the same formula by claiming the
                # batcher fills with sum(roundup(len, align)). It does not -- it sums raw lens.)
                content_bound = out_dim.dimension - n_cap * gap
                assert content_bound > 0, (
                    f"pack: declared total_bound {out_dim.dimension} cannot hold ANY content"
                    f" for capacity {n_cap} seqs with gap {gap}"
                    f" (gap slack alone is {n_cap * gap}); raise total_bound"
                )
            # Verify the DECLARED bound EARLY, right at the pack entry.
            # Every seq's last content frame must lie inside the buffer; only trailing gap /
            # padding-slot slack may legitimately overhang (clamped + masked above). With a
            # mis-sized bound the clamp would silently fold REAL frames onto the last slot
            # -> data corruption far downstream; this turns it into a loud error in the eager
            # (warmup) steps. Device-side + async (no host sync); no-op under fake tracing.
            # The content-total check additionally validates the DERIVED content bound above,
            # which every later regap target depends on.
            starts, _ = _seq_starts_math(dims, gap, align, device=source.device)
            lens_flat, _ = _seq_footprints(dims, 0, 1, device=source.device)  # gap 0 align 1 = content lens
            if starts is not None and lens_flat is not None:
                ends = starts + rf.cast(lens_flat, starts.dtype)
                ends_max = rf.reduce_max(ends, axis=list(ends.dims))
                cond = ends_max <= out_dim.dimension
                if content_bound is not None:
                    total_len = rf.reduce_sum(lens_flat, axis=list(lens_flat.dims))
                    cond = cond & (total_len <= content_bound)
                rf.assert_(
                    cond,
                    f"pack: content overflows the declared total_bound {out_dim.dimension}"
                    f" (dims {list(dims)}, gap {gap}, align {align},"
                    f" implied content bound {content_bound}):"
                    f" the bound must hold every seq's content at its layout position"
                    f" AND the content total; raise total_bound (e.g. config packed_total_bound)",
                )
        inner = rf.scatter(source, indices=pos, indices_dim=list(dims), out_dim=out_dim, use_mask=True)
        packed_dim = out_dim
    else:
        inner, packed_dim = rf.pack_padded(source, dims=dims, out_dim=out_dim)
    if source.feature_dim is not None and inner.feature_dim is None and source.feature_dim in inner.dims:
        inner.feature_dim = source.feature_dim  # masked_select / scatter drop it
    # Note: the returned dims order is the canonical virtual order (packed dims first),
    # which can differ from source.dims order (dims are unordered semantically in RF).
    helper = PackedRawTensor(
        inner=inner,
        packed_dim=packed_dim,
        orig_dims=dims,
        gap=gap,
        align=align,
        # dense path (gap 0, align 1): the buffer bound IS a content bound
        content_bound=(content_bound if (gap or align > 1) else packed_dim.dimension),
    )
    return helper.rewrap(inner, name=(source.name or "packed") + "_packed")


def regap(
    source: Tensor,
    gap: int,
    *,
    align: Optional[int] = None,
    layout_lens: Optional[Tensor] = None,
    total_bound: Optional[int] = None,
    content_bound: Optional[int] = None,
) -> Tensor:
    """
    :param source: packed tensor
    :param gap: target gap (empty frames after each seq)
    :param align: target alignment, default: keep the current one
    :param layout_lens: optional target per-seq layout lens,
        e.g. to restore an exact strided-out layout
    :param total_bound: if given, allocate a fixed (upper-bound) buffer of this many frames
        for the re-layout, so the packed dim is static (see :func:`pack`).
    :param content_bound: if given, the result carries this as its content bound
        (static upper bound of the content total, see :class:`PackedRawTensor`)
        instead of the source's, and ``total_bound`` defaults to the buffer that holds it
        (``content_bound + capacity * (gap + align - 1)``).
        For a tighter bound than the derived one, e.g. a concat whose sources never fill up together;
        every later derived buffer follows it. Checked device-side (async) like :func:`pack`.
    :return: same content, packed with the given gap:
        a cheap packed -> packed re-layout (one scatter over the frames, no padded intermediate).
        Used e.g. by the packed conv when the tensor's gap is too small.
    """
    raw = _raw(source)
    if align is None:
        align = raw.align
    others = raw.orig_dims[:-1]
    if content_bound is not None and total_bound is None:
        n_cap = _capacity_n(raw.orig_dims)
        if n_cap is not None:
            total_bound = content_bound + n_cap * (gap + align - 1)
        else:
            # no static batch bound (e.g. an eval step at exact sizes): the exact total buffer,
            # the declared content bound is only carried
            assert not rf.is_static_traceable(), (
                f"regap: content_bound under static tracing needs a static size or capacity on {raw.orig_dims[:-1]}"
            )
    if raw.gap == gap and raw.align == align and raw.layout_lens is layout_lens:
        if (total_bound is None or raw.packed_dim.dimension == total_bound) and (
            content_bound is None or raw.content_bound == content_bound
        ):
            return source
    elif not others:
        return source
    _assert_static_packed_dim(raw)
    last = raw.orig_dims[-1]
    if total_bound is None and rf.is_static_traceable():
        assert layout_lens is None, (
            f"regap: static traceable (rf.is_static_traceable) requires total_bound with layout_lens, got {raw}"
        )
        # like pack(): a static target buffer, e.g. for the packed-conv regap under CUDA-graph capture
        total_bound = _regap_total_bound(raw, gap, align)
    new_dim = Dim(
        total_bound if total_bound is not None else _packed_total(raw.orig_dims, gap, align, layout_lens=layout_lens),
        name="packed_regap",
    )
    dev = raw.inner.device
    new_starts, seqs_dim = _seq_starts_math(raw.orig_dims, gap, align, layout_lens=layout_lens, device=dev)
    t_coords = _frame_coords(raw, last)
    seg, _, _ = _segment_index(raw, others)
    if _device_lens(raw) is not None:
        # device-lens regime (see _device_lens): recompute per call, uncached, capture-safe
        total_dev = new_dim.get_dim_value_tensor()  # static int with total_bound / capacity
    else:
        # cache the on-device starts + total (deterministic per target layout)
        # -> no per-step H2D sync (capture-safe)
        # new_dim.dimension (the TARGET total) must be in the key: it comes from the caller's
        # total_bound (or _regap_total_bound), so two calls with the same source layout and the
        # same target gap/align/layout_lens can still target DIFFERENT buffer sizes. Without it,
        # the second call reuses the first one's starts/total and scatters positions computed for
        # the larger layout into the smaller buffer -> out-of-bounds writes.
        dev_key = _packing_cache_key("regap_dev", raw, dev) + (gap, align, layout_lens, new_dim.dimension)
        hit = _layout_cache.get(dev_key)
        if hit is not None:
            new_starts, total_dev = hit
        else:
            total_dev = new_dim.get_dim_value_tensor()
            if isinstance(total_dev, Tensor) and total_dev.device != dev:
                # scalar; get_dim_value_tensor has no device notion
                total_dev = rf.copy_to_device(total_dev, dev)
            _layout_cache.set(dev_key, (new_starts, total_dev))
    # Clamp the within-seq offset to the TARGET slot, not just to the source seq len:
    # the source layout's lens and the target footprints can come from different derivations
    # (e.g. an explicit layout_lens with a gap vs the plain content lens), and then
    # start + offset could reach into the next seq's slot or past the buffer -- an out-of-bounds
    # scatter, which corrupts the CUDA context and resurfaces as an unrelated illegal access.
    new_footprints, _ = _seq_footprints(raw.orig_dims, gap, align, layout_lens=layout_lens, device=dev)
    starts_at = rf.gather(new_starts, indices=seg, axis=seqs_dim, clip_to_valid=True)
    if new_footprints is not None:
        slot_at = rf.gather(new_footprints, indices=seg, axis=seqs_dim, clip_to_valid=True)
        t_coords = rf.minimum(t_coords, rf.relu(rf.cast(slot_at, t_coords.dtype) - 1))
    pos = starts_at + t_coords
    mask = _frame_mask(raw)
    if mask is not None:
        # route old gap frames to the dump slot (== the new total), dropped in the re-layout
        pos = rf.where(mask, pos, total_dev if isinstance(total_dev, int) else rf.cast(total_dev, pos.dtype))
    if content_bound is not None:
        # a declared (tighter) content bound: verify it against the actual content total
        lens_flat, _ = _seq_footprints(raw.orig_dims, 0, 1, device=dev)  # gap 0 align 1 = content lens
        if lens_flat is not None:
            total_len = rf.reduce_sum(lens_flat, axis=list(lens_flat.dims))
            rf.assert_(
                total_len <= content_bound,
                f"regap: the content total overflows the declared content_bound {content_bound}"
                f" (dims {list(raw.orig_dims)}); raise content_bound",
            )
    inner_new = _torch_relayout_frames(raw.inner, pos, packed_dim=raw.packed_dim, out_dim=new_dim)
    if raw.inner.feature_dim is not None and inner_new.feature_dim is None:
        inner_new.feature_dim = raw.inner.feature_dim
    helper = PackedRawTensor(
        inner=inner_new,
        packed_dim=new_dim,
        orig_dims=raw.orig_dims,
        gap=gap,
        align=align,
        layout_lens=layout_lens,
        # a re-layout never changes the content; a declared bound replaces the carried one
        content_bound=content_bound if content_bound is not None else raw.content_bound,
    )
    out = helper.rewrap(inner_new, name="regap")
    if source.feature_dim is not None and out.feature_dim is None:
        out.feature_dim = source.feature_dim
    return out


def _assert_static_packed_dim(raw: PackedRawTensor):
    if not rf.is_static_traceable():
        return
    # noinspection PyProtectedMember
    assert raw.packed_dim.dimension is not None or raw.packed_dim._derived_capacity() is not None, (
        f"packed: static traceable (rf.is_static_traceable) requires a static packed dim, got {raw}."
        f" It needs a bound, e.g. total_bound of pack / packed_regap."
    )


def _torch_relayout_frames(inner: Tensor, pos: Tensor, *, packed_dim: Dim, out_dim: Dim) -> Tensor:
    """
    ``out[pos[i]] = inner[i]`` over the packed axis, unwritten slots zero,
    ``pos == out size`` = dropped (dump).
    Gather in BOTH directions
    (forward via the inverse coords, custom backward via ``pos``;
    see :func:`returnn.torch.util.array_.gather_relayout`):
    a value scatter/index_put would materialize its index broadcast over the feature dims
    under AOT/Inductor
    (a full int64 [frames, feature...] buffer plus full-size scatter buffers;
    several GB for vocab-sized features -- the Loquacious 500M OOM driver).

    :param inner: [packed_dim, feature...]
    :param pos: [packed_dim] int, target positions in [0..out_dim size]
    :param packed_dim:
    :param out_dim:
    :return: [out_dim, feature...]
    """
    axis = inner.get_axis_from_description(packed_dim)
    if axis != 0:
        inner = inner.copy_move_axis(axis, 0)
    # noinspection PyProtectedMember
    if inner._raw_backend.name != "torch":
        # Non-torch (e.g. the TF graph backend): a plain value scatter.
        # The gather-in-both-directions below exists to dodge AOT/Inductor's scatter-index
        # materialization and to give a capture-safe backward -- torch-only concerns.
        # The dump slot (pos == out size = dropped frames) scatters into one extra slot,
        # sliced off again (duplicate dump writes sum up there and are discarded).
        ext_dim = out_dim + 1
        out_ext = rf.scatter(inner, indices=pos, indices_dim=packed_dim, out_dim=ext_dim, use_mask=False)
        out, _ = rf.slice(out_ext, axis=ext_dim, size=out_dim)
        if inner.feature_dim is not None and inner.feature_dim in out.dims:
            out.feature_dim = inner.feature_dim
        return out

    import torch
    from returnn.torch.util.array_ import gather_relayout
    from returnn.torch.util.assert_ import assert_

    values = inner.raw_tensor
    assert isinstance(values, torch.Tensor), f"_torch_relayout_frames: torch only, got {type(values)}"
    pos_raw = pos.copy_compatible_to_dims_raw([packed_dim]).to(torch.int64)
    n_out = out_dim.get_dim_value()
    if isinstance(n_out, torch.Tensor):
        # dynamic total (eager, e.g. the dynamic warmup / eval path): host-read the scalar
        # (a sync, fine there; under static traceable the value is a static int, see below)
        n_out = int(n_out)
    assert isinstance(n_out, int)
    n_in = values.shape[0]
    if n_in == 0:
        out_raw = values.new_zeros((n_out,) + tuple(values.shape[1:]))
    else:
        # Loud, capture-safe bound check. Without it a too-small target buffer writes OUT OF BOUNDS
        # here (index_put with pos > n_out), which corrupts the CUDA context and then surfaces far
        # away as an unrelated "illegal memory access". The usual cause is a declared
        # packed_total_bound / regap total_bound that does not cover the per-seq gap+align slack
        # of the TARGET layout.
        assert_(
            pos_raw.max() <= n_out,
            f"packed relayout: target position beyond the buffer ({out_dim}, {n_out} frames + dump slot)."
            f" The target total is too small for this layout (per-seq gap/align slack not covered?).",
        )
        # small int scatters only (1-D, no feature dims involved)
        inv = torch.zeros((n_out + 1,), dtype=torch.int64, device=values.device)
        slot_valid = torch.zeros((n_out + 1,), dtype=torch.bool, device=values.device)
        inv[pos_raw] = torch.arange(n_in, dtype=torch.int64, device=values.device)
        # not slot_valid[pos_raw] = True: the CPU scalar value fails under CUDA graph capture
        slot_valid.index_fill_(0, pos_raw, True)
        out_raw = gather_relayout(values, inv=inv[:n_out], pos=pos_raw, slot_valid=slot_valid[:n_out])
    out = Tensor("regap", dims=(out_dim,) + inner.dims[1:], dtype=inner.dtype, raw_tensor=out_raw)
    if inner.sparse_dim is not None:
        out.sparse_dim = inner.sparse_dim
    if inner.feature_dim is not None and inner.feature_dim in out.dims:
        out.feature_dim = inner.feature_dim
    return out


def unpack(source: Tensor) -> Tensor:
    """
    :param source: tensor with packed storage. if not packed, returned as-is.
    :return: tensor with normal padded storage of the inner backend, same dims
    """
    raw = source.raw_tensor
    if not isinstance(raw, PackedRawTensor):
        return source
    if raw.has_gap_frames or rf.is_static_traceable():
        # also under static traceable for the dense layout:
        # the pad_packed path below uses masked_scatter,
        # whose BACKWARD host-syncs (illegal under CUDA-graph capture);
        # the gather path's backward is a capture-safe scatter-add
        pos = _padded_positions(raw.orig_dims, raw.gap, raw.align, layout_lens=raw.layout_lens, device=raw.inner.device)
        out = rf.gather(raw.inner, indices=pos, axis=raw.packed_dim, clip_to_valid=True)
        # zero the padded frames, like the dense masked_scatter does
        out = rf.where(rf.sequence_mask(list(raw.orig_dims), device=out.device), out, 0)
    else:
        out = rf.pad_packed(raw.inner, dims=raw.orig_dims, in_dim=raw.packed_dim)
    if source.feature_dim is not None and out.feature_dim is None and source.feature_dim in out.dims:
        out.feature_dim = source.feature_dim  # masked_scatter drops it
    return out


register_backend_by_tensor_type(PackedRawTensor, PackedBackend)
