"""
Attention
"""

from __future__ import annotations
from typing import Union, Optional, Sequence, Tuple, List
import logging
from returnn.tensor import Tensor, Dim, single_step_dim
import returnn.frontend as rf
from returnn.frontend._cache import Cache


__all__ = [
    "dot_attention",
    "SelfAttentionBase",
    "SelfAttention",
    "CausalSelfAttention",
    "CausalSelfAttentionState",
    "RotaryPosSelfAttention",
    "RotaryPosCausalSelfAttention",
    "RelPosSelfAttention",
    "RelPosCausalSelfAttention",
    "chunked_rel_pos_self_attention",
    "CrossAttention",
    "LearnedRelativePositionalEncoding",
    "relative_positional_encoding",
    "sinusoidal_positional_encoding",
    "sinusoidal_encoding",
]


def dot_attention(
    query: Tensor,
    keys: Tensor,
    values: Tensor,
    *,
    key_dim: Dim,
    axis: Dim,
    att_dropout: float = 0.0,
    att_dropout_broadcast: Optional[bool] = None,
    causal_query_spatial_dim: Optional[Dim] = None,
    scale: Optional[float] = None,
    attention_mask: Optional[Tensor] = None,
    query_group: Optional[Tensor] = None,
    key_group: Optional[Tensor] = None,
    group_mode: str = "equal",
    max_group_size: Optional[int] = None,
) -> Tensor:
    """
    Calculates attention over the given axis, for given key dim.
    Any other unrelated axes do not matter here.
    This can be used for multi-head or single head.
    The query can have other dimensions or not.

    :param query: {..., key_dim}. Any dim shared with `keys`/`values` acts as a batch dim --
        except for `axis` itself: that can only mean self-attention,
        and is handled as such (each query position attends over all kv positions,
        or causally with ``causal_query_spatial_dim=axis``).
    :param keys: {..., axis, key_dim}
    :param values: {..., axis}
    :param key_dim: dim in keys and query, to be reduced to calculate the attention energies.
    :param axis: in keys and values, to apply attention on. softmax will be over this axis, and then it will be reduced
    :param att_dropout: dropout for attention weights
    :param att_dropout_broadcast: whether to broadcast over all but ``axis``.
        normally not wanted. disabled by default since behavior version 19.
    :param causal_query_spatial_dim: if given, the attention is causal along this query spatial dim:
        query position i attends kv positions <= i, index-wise aligned with ``axis``
        (same per-sequence lengths).
        It can be a separate dim in the query (e.g. a :func:`replace_dim` copy of ``axis``),
        or ``axis`` itself, as in full-sequence causal self-attention:
        the kv side is internally rewritten to a separate masked hist dim,
        which makes that double use well-defined.
        This is never inferred: which query dim aligns causally with ``axis`` is real semantics,
        and extra query dims must never change behavior.
        Backends use this to select fused causal implementations.
    :param scale: scaling factor applied prior to softmax. default: ``key_dim ** -0.5``
    :param attention_mask: bool, over ``axis`` and (some of) the query dims: which keys every query attends,
        for a structure the groups cannot state, e.g. the nodes of a tree, each attending its ancestors and itself.
        Backends compute the energies of all keys and mask them.
        The keys need their own ``axis``, which the query does not have:
        for self-attention, :func:`replace_dim` the keys and values first.
        A query without any key it may attend has no defined result.
        Not together with ``causal_query_spatial_dim`` or the groups.
    :param query_group: int, over (some of) the query dims: the group every query belongs to.
        Together with ``key_group`` this restricts which keys a query attends,
        e.g. a label to the encoder frames of its chunk.
        It states the structure with one number per query and per key,
        so a backend with a kernel for it computes the energies of those keys only,
        where with ``attention_mask`` every backend computes the energies of all keys.
        A query without any key it may attend has no defined result.
        With ``max_group_size`` that result is finite (so padded rows are harmless),
        otherwise it depends on the backend.
    :param key_group: int, over ``axis`` (and maybe batch dims): the group of every key.
        It must be sorted along ``axis``, so that the keys a query attends are one run of consecutive keys,
        which backends can attend directly (see :func:`Backend.scaled_dot_product_attention_key_ranges`).
    :param group_mode: "equal": a query attends the keys of its own group.
        "less_equal": the keys of all groups up to its own (``key_group <= query_group``).
    :param max_group_size: for "equal": promises that no group has more keys than this.
        Then only those keys are read (a gather of that static size per query)
        and the energies of all other keys are never computed.
    :return: like values but with axis removed, and maybe any additional axes from query
    """
    if att_dropout_broadcast is None:
        att_dropout_broadcast = _att_dropout_broadcast_default()
    if attention_mask is not None:
        assert causal_query_spatial_dim is None and query_group is None and key_group is None, (
            "dot_attention: attention_mask together with causal or the groups is not supported"
        )
        assert attention_mask.dtype == "bool", f"dot_attention: attention_mask {attention_mask} must be bool"
        assert axis in attention_mask.dims_set, f"dot_attention: attention_mask {attention_mask} needs axis {axis}"
        assert axis not in query.dims_set, (
            f"dot_attention: with attention_mask, the keys need their own axis, not {axis} of the query {query}"
        )
    key_ranges = None
    if query_group is not None or key_group is not None:
        assert query_group is not None and key_group is not None, "dot_attention: query_group and key_group go together"
        assert causal_query_spatial_dim is None, "dot_attention: groups together with causal are not supported"
        assert group_mode in ("equal", "less_equal"), f"dot_attention: invalid group_mode {group_mode!r}"
        assert axis in key_group.dims_set, f"dot_attention: key_group {key_group} needs axis {axis}"
        if axis in query.dims_set:
            # Self-attention: query and keys share the time dim, and so do their groups.
            # The kv side gets its own dim first (as _dot_attention does it for the keys and values),
            # otherwise the groups are compared position by position, which allows everything.
            kv_dim = Dim(None, name=f"{axis.description}:kv")
            keys, _ = rf.replace_dim(keys, in_dim=axis, out_dim=kv_dim)
            values, _ = rf.replace_dim(values, in_dim=axis, out_dim=kv_dim)
            key_group, _ = rf.replace_dim(key_group, in_dim=axis, out_dim=kv_dim)
            axis = kv_dim
        if group_mode == "equal" and max_group_size is not None:
            return _dot_attention_over_own_group(
                query,
                keys,
                values,
                key_dim=key_dim,
                axis=axis,
                att_dropout=att_dropout,
                att_dropout_broadcast=att_dropout_broadcast,
                scale=scale,
                query_group=query_group,
                key_group=key_group,
                max_group_size=max_group_size,
            )
        key_ranges = _group_key_ranges(query_group, key_group, axis=axis, group_mode=group_mode)
    return _dot_attention(
        query,
        keys,
        values,
        key_dim=key_dim,
        axis=axis,
        att_dropout=att_dropout,
        att_dropout_broadcast=att_dropout_broadcast,
        causal_query_spatial_dim=causal_query_spatial_dim,
        scale=scale,
        attention_mask=attention_mask,
        key_ranges=key_ranges,
    )


def _group_key_ranges(
    query_group: Tensor, key_group: Tensor, *, axis: Dim, group_mode: str
) -> Tuple[Optional[Tensor], Tensor]:
    """
    The run of keys every query attends, found by a search in the sorted ``key_group``
    (which stops at the end of a sequence).

    :param query_group: see :func:`dot_attention`
    :param key_group: see :func:`dot_attention`, sorted along ``axis``
    :param axis: the key axis
    :param group_mode: see :func:`dot_attention`
    :return: (start, end) key positions over the query dims (and the other dims of ``key_group``),
        start None for "less_equal", where every run begins at the first key
    """
    for dim in key_group.dims:
        if dim != axis and dim not in query_group.dims_set:
            # e.g. queries without the batch dim of the keys: every sequence of keys is searched for them
            query_group = rf.expand_dim(query_group, dim=dim)
    end = rf.search_sorted(key_group, query_group, axis=axis, side="right")
    if group_mode == "less_equal":
        return None, end
    return rf.search_sorted(key_group, query_group, axis=axis, side="left"), end


def _dot_attention_over_own_group(
    query: Tensor,
    keys: Tensor,
    values: Tensor,
    *,
    key_dim: Dim,
    axis: Dim,
    att_dropout: float,
    att_dropout_broadcast: bool,
    scale: Optional[float],
    query_group: Tensor,
    key_group: Tensor,
    max_group_size: int,
) -> Tensor:
    """
    :func:`dot_attention` with ``group_mode="equal"`` and ``max_group_size``:
    every query reads the run of keys of its own group and attends over that static axis.
    The run is found by a search in the sorted ``key_group`` (which stops at the end of a sequence),
    and slots beyond the end of the run are masked.

    :return: see :func:`dot_attention`
    """
    device = keys.device
    group_dim = Dim(max_group_size, name="att_group")
    start, end = _group_key_ranges(query_group, key_group, axis=axis, group_mode="equal")
    first = rf.range_over_dim(group_dim, dtype=start.dtype, device=device)
    slots = rf.combine_bc(start, "+", first)
    # A query without any key attends its first slot: what the clipped read gives there is finite,
    # where a softmax over nothing is not, and its gradient would reach every parameter.
    # Such queries exist in every padded or bound-sized tensor, e.g. the rows of an empty sequence.
    in_group = rf.logical_or(rf.compare_bc(slots, "<", end), rf.combine_bc(end <= start, "logical_and", first == 0))
    slots.sparse_dim = axis
    return _dot_attention(
        query,
        rf.gather(keys, indices=slots, axis=axis, clip_to_valid=True),
        rf.gather(values, indices=slots, axis=axis, clip_to_valid=True),
        key_dim=key_dim,
        axis=group_dim,
        att_dropout=att_dropout,
        att_dropout_broadcast=att_dropout_broadcast,
        causal_query_spatial_dim=None,
        scale=scale,
        attention_mask=in_group,
    )


def _dot_attention(
    query: Tensor,
    keys: Tensor,
    values: Tensor,
    *,
    key_dim: Dim,
    axis: Dim,
    att_dropout: float,
    att_dropout_broadcast: bool,
    causal_query_spatial_dim: Optional[Dim],
    scale: Optional[float],
    attention_mask: Optional[Tensor],
    key_ranges: Optional[Tuple[Optional[Tensor], Tensor]] = None,
) -> Tensor:
    """
    :func:`dot_attention` with all defaults resolved.

    :param attention_mask: bool, over ``axis`` and (some of) the query dims, which keys a query attends
    :param key_ranges: (start, end) over (some of) the query dims, the one run of keys every query attends,
        see :func:`Backend.scaled_dot_product_attention_key_ranges`
    :return: see :func:`dot_attention`
    """
    from . import _utils

    if causal_query_spatial_dim is None:
        if axis in query.dims_set:
            # the axis in the query can only mean (full) self-attention:
            # as a shared batch dim it would give per-position diagonal energies, no attention semantics.
            # Rewrite the kv side to a separate dim, so each query position attends over all kv positions
            # (the causal path resolves the same double use via its masked hist dim instead).
            kv_dim = Dim(None, name=f"{axis.description}:kv")
            keys, _ = rf.replace_dim(keys, in_dim=axis, out_dim=kv_dim)
            values, _ = rf.replace_dim(values, in_dim=axis, out_dim=kv_dim)
            axis = kv_dim
        query, v_feat_dim, query_spatial, (added_dummy_spat_dim_to_query, merged_query_dims) = _infer_att_dims(
            query, keys, values, qk_feat_dim=key_dim, kv_spatial_dim=axis
        )
    else:
        assert causal_query_spatial_dim in query.dims_set, (
            f"dot_attention: causal_query_spatial_dim {causal_query_spatial_dim} not in query dims {query.dims}"
        )
        # only the static extents are cheaply checkable here;
        # backends check further where needed (e.g. the packed same-seq-lens gate)
        assert causal_query_spatial_dim.dimension == axis.dimension, (
            f"dot_attention: causal needs same-length query/kv spatial dims, got {causal_query_spatial_dim} vs {axis}"
        )
        query_spatial = causal_query_spatial_dim
        v_feat_dim = _infer_v_feat_dim(values, keys, key_dim)
        added_dummy_spat_dim_to_query = False
        merged_query_dims = None
    assert (attention_mask is None and key_ranges is None) or merged_query_dims is None, (
        f"dot_attention: a mask together with several query dims {merged_query_dims} is not supported"
    )
    if key_ranges is not None:
        key_start, key_end = key_ranges
        backend = _utils.get_backend_from_tensors(query, keys, values, key_start, key_end)
        att = backend.scaled_dot_product_attention_key_ranges(
            query,
            keys,
            values,
            key_start=key_start,
            key_end=key_end,
            att_dropout=att_dropout,
            att_dropout_broadcast=att_dropout_broadcast,
            v_feat_dim=v_feat_dim,
            qk_feat_dim=key_dim,
            kv_spatial_dim=axis,
            query_spatial_dim=query_spatial,
            scale=scale,
        )
    else:
        # Dispatch over all args (not just query), so that e.g. a packed key/value also selects
        # the specialized backend (deviation from PR #1798 which uses query._raw_backend).
        backend = _utils.get_backend_from_tensors(query, keys, values, attention_mask)
        att = backend.scaled_dot_product_attention(
            query,
            keys,
            values,
            attention_mask=attention_mask,
            att_dropout=att_dropout,
            att_dropout_broadcast=att_dropout_broadcast,
            v_feat_dim=v_feat_dim,
            qk_feat_dim=key_dim,
            kv_spatial_dim=axis,
            query_spatial_dim=query_spatial,
            is_causal=causal_query_spatial_dim is not None,
            scale=scale,
        )
    if added_dummy_spat_dim_to_query:
        att = rf.squeeze(att, axis=query_spatial)
    if merged_query_dims is not None:
        att = rf.split_dims(att, axis=query_spatial, dims=merged_query_dims)
    return att


def _infer_att_dims(
    query: Tensor, keys: Tensor, values: Tensor, *, qk_feat_dim: Dim, kv_spatial_dim: Dim
) -> Tuple[Tensor, Dim, Dim, Tuple[bool, Optional[List[Dim]]]]:
    if kv_spatial_dim not in keys.dims_set:
        raise ValueError(f"kv_spat_dim {kv_spatial_dim} not in keys.dims {keys.dims}")

    # infer query spatial dim, necessary for pytorch backend.
    # Only remove keys dims actually present in the query:
    # e.g. packed keys have their packed dim, which the (padded) query does not have
    # (the batch dim is still removed: it is in the packed keys' implicit dims).
    query_non_batch_dims = query.remaining_dims(keys.dims_set.intersection(query.dims_set) - {kv_spatial_dim})
    merged_query_dims = None
    if len(query_non_batch_dims) == 0:
        query_spatial = Dim(1, name="dot_att_query_spatial_dummy")
        query = rf.expand_dim(query, dim=query_spatial)
    elif len(query_non_batch_dims) == 1:
        query_spatial = query_non_batch_dims[0]
    else:
        # Multiple extra query dims (e.g. rescoring: [batch, beam, targets_spatial, ...]).
        query, query_spatial = rf.merge_dims(query, dims=query_non_batch_dims)
        merged_query_dims = query_non_batch_dims
    return (
        query,
        _infer_v_feat_dim(values, keys, qk_feat_dim),
        query_spatial,
        (
            len(query_non_batch_dims) == 0,
            merged_query_dims,
        ),
    )


def _infer_v_feat_dim(values: Tensor, keys: Tensor, qk_feat_dim: Dim) -> Dim:
    v_feat_dim = values.feature_dim
    if v_feat_dim is None:
        if qk_feat_dim in values.dims_set:
            v_feat_dim = qk_feat_dim
        else:
            possible_feat_dims = values.dims_set - keys.dims_set
            if len(possible_feat_dims) == 1:
                v_feat_dim = list(possible_feat_dims)[0]
            else:
                raise ValueError(f"Cannot infer v_feat_dim from values.dims={values.dims}, keys.dims={keys.dims}")
    return v_feat_dim


# noinspection PyAbstractClass
class SelfAttentionBase(rf.Module):
    """
    Shared base class for (non-causal) self attention (:class:`SelfAttention`)
    and causal self attention (:class:`CausalSelfAttention`).

    It uses :func:`dot_attention` for multi-headed dot-attention.
    """

    def __init__(
        self,
        in_dim: Dim,
        proj_dim: Optional[Dim],
        *,
        key_dim_total: Dim,
        value_dim_total: Dim,
        num_heads: Union[int, Dim],
        with_bias: bool = True,
        att_dropout: float = 0.1,
        att_dropout_broadcast: Optional[bool] = None,
    ):
        """
        :param in_dim: input dim
        :param proj_dim: if given, will add a final linear projection to this dim.
            otherwise no projection after the attention
        :param key_dim_total: total key dim. should be a multiple of num_heads
        :param value_dim_total: total value dim. should be a multiple of num_heads
        :param num_heads: number of heads
        :param with_bias: whether to add bias to qkv and proj linear projections.
            Was False in original Transformer, but many recent implementations use True by default.
            Also see: https://github.com/rwth-i6/returnn_common/issues/234.
        :param att_dropout: dropout for attention weights
        :param att_dropout_broadcast: whether to broadcast over all but ``axis``.
            normally not wanted. disabled by default since behavior version 19.
        """
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = proj_dim if proj_dim else value_dim_total
        if isinstance(num_heads, int):
            num_heads = Dim(num_heads, name="num_heads")
        self.key_dim_total = key_dim_total
        self.key_dim_per_head = key_dim_total.div_left(num_heads)
        self.value_dim_total = value_dim_total
        self.value_dim_per_head = value_dim_total.div_left(num_heads)
        self.num_heads = num_heads
        self.qkv_dim_total = 2 * key_dim_total + value_dim_total
        self.qkv_dim_per_head = 2 * self.key_dim_per_head + self.value_dim_per_head
        self.qkv = rf.Linear(in_dim, self.qkv_dim_total, with_bias=with_bias)
        # In Fairseq MultiheadAttention, they use:
        #   nn.init.xavier_uniform_(self.k_proj.weight, gain=1 / math.sqrt(2))  (same for q_proj, v_proj),
        # where xavier_uniform_ means:
        #   std = gain * math.sqrt(2.0 / float(fan_in + fan_out))
        #   a = math.sqrt(3.0) * std  # Calculate uniform bounds from standard deviation
        #   _no_grad_uniform_(tensor, -a, a)
        # Out nn.init.VarianceScaling with mode="fan_avg", distribution="uniform":
        #   scale = scale * 2.0 / float(fan_in + fan_out)
        #   limit = math.sqrt(3.0 * scale)
        #   nn.random(distribution="uniform", minval=-limit, maxval=limit, ...)
        # Our fan_out is 3 times larger than in Fairseq, because we concatenate q,k,v.
        # Assuming fan_in = fan_out, it means a factor 2 in the denominator.
        # So our default (Glorot, which is VarianceScaling with mode="fan_avg", distribution="uniform", scale=1.0)
        # is already the same as Fairseq.
        # The bias init is different, but not sure how important this is.
        if proj_dim:
            self.proj = rf.Linear(value_dim_total, proj_dim, with_bias=with_bias)
        else:
            self.proj = None
        self.att_dropout = att_dropout
        if att_dropout_broadcast is None:
            att_dropout_broadcast = _att_dropout_broadcast_default()
        self.att_dropout_broadcast = att_dropout_broadcast

    def forward_qkv(self, source: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """
        :return: q,k,v
        """
        qkv = self.qkv(source)
        qkv = rf.split_dims(qkv, axis=self.qkv_dim_total, dims=(self.num_heads, self.qkv_dim_per_head))
        q, k, v = rf.split(
            qkv,
            axis=self.qkv_dim_per_head,
            out_dims=(self.key_dim_per_head, self.key_dim_per_head, self.value_dim_per_head),
        )
        return q, k, v

    def attention(
        self, q: Tensor, k: Tensor, v: Tensor, *, kv_axis: Dim, attention_mask: Optional[Tensor] = None
    ) -> Tensor:
        """
        apply attention

        :param attention_mask: see :func:`dot_attention`
        """
        att = dot_attention(
            q,
            k,
            v,
            key_dim=self.key_dim_per_head,
            axis=kv_axis,
            att_dropout=self.att_dropout,
            att_dropout_broadcast=self.att_dropout_broadcast,
            attention_mask=attention_mask,
        )
        output, _ = rf.merge_dims(att, dims=(self.num_heads, self.value_dim_per_head), out_dim=self.value_dim_total)
        if self.proj:
            output = self.proj(output)
        return output


class SelfAttention(SelfAttentionBase):
    """
    Classic self attention on sequence level
    """

    def __call__(self, source: Tensor, *, axis: Dim) -> Tensor:
        """forward"""
        q, k, v = self.forward_qkv(source)
        # bounded_by: same extent as axis, so the capacity carries over (static tracing needs it)
        kv_axis = Dim(None, name=f"{axis.name}-kv", bounded_by=axis)
        k, _ = rf.replace_dim(k, in_dim=axis, out_dim=kv_axis)
        v, _ = rf.replace_dim(v, in_dim=axis, out_dim=kv_axis)
        return self.attention(q, k, v, kv_axis=kv_axis)


class CausalSelfAttention(SelfAttentionBase):
    """
    Classic causal self attention
    """

    def __call__(
        self,
        source: Tensor,
        axis: Dim,
        *,
        state: Optional[CausalSelfAttentionState] = None,
    ) -> Tuple[Tensor, CausalSelfAttentionState]:
        """forward"""
        q, k, v = self.forward_qkv(source)
        if axis != single_step_dim and (not state or state.accum_axis.dimension == 0):
            # Full sequence from scratch.
            # The generic path below expresses the causality via the masked hist_dim
            # (dyn sizes arange+1), which is mathematically equivalent,
            # but backends cannot cheaply recognize that as causal
            # (it would require inspecting the dyn size values),
            # so they cannot use fused implementations
            # (torch SDPA is_causal / flash attention / packed varlen SDPA).
            # Thus pass the explicit causal_query_spatial_dim to dot_attention here,
            # which lets backends select those fused implementations.
            # On generic backends this computes exactly the same as the path below.
            # The state keeps the original axis, see _causal_self_att_step (no-state case).
            new_state = CausalSelfAttentionState()
            new_state.k_accum = k
            new_state.v_accum = v
            new_state.accum_axis = axis
            att = dot_attention(
                q,
                k,
                v,
                key_dim=self.key_dim_per_head,
                axis=axis,
                att_dropout=self.att_dropout,
                att_dropout_broadcast=self.att_dropout_broadcast,
                causal_query_spatial_dim=axis,
            )
            output, _ = rf.merge_dims(att, dims=(self.num_heads, self.value_dim_per_head), out_dim=self.value_dim_total)
            if self.proj:
                output = self.proj(output)
            return output, new_state
        k, v, hist_dim, new_state = _causal_self_att_step(k, v, axis=axis, state=state, self=self)
        output = self.attention(q, k, v, kv_axis=hist_dim)
        return output, new_state

    def default_initial_state(
        self, *, batch_dims: Sequence[Dim], capacity: Optional[int] = None
    ) -> CausalSelfAttentionState:
        """
        For causal attention.

        :param batch_dims:
        :param capacity: max number of steps.
            Given, the history axis is bounded by it: the buffers are allocated at the capacity
            and the axis grows within them, which is what a graph loop can carry.
            Without it the buffers themselves grow.
        """
        if capacity is not None:
            # empty, but bounded: the buffers are allocated at the capacity,
            # and the dyn size grows per step
            hist_dim = Dim(rf.zeros((), dtype="int32"), name="self_att_hist", capacity=capacity)
            return CausalSelfAttentionState(
                k_accum=rf.zeros(list(batch_dims) + [hist_dim, self.num_heads, self.key_dim_per_head]),
                v_accum=rf.zeros(list(batch_dims) + [hist_dim, self.num_heads, self.value_dim_per_head]),
                accum_axis=hist_dim,
            )
        # Note: This dim tag is wrong. It should match to the expand_dim inside __call__.
        # So the dim tag itself should be part of the layer state, and we need to define the initial value of it here.
        # This is not really supported, in various ways, also including RETURNN.
        # We just keep this code in place to be prepared for that.
        # The reason it works right now is that we do an optimization where we replace zero init state by 0.
        expand_dim = Dim(0, name="self_att_expand_dim_init")
        return CausalSelfAttentionState(
            k_accum=rf.zeros(list(batch_dims) + [expand_dim, self.num_heads, self.key_dim_per_head]),
            v_accum=rf.zeros(list(batch_dims) + [expand_dim, self.num_heads, self.value_dim_per_head]),
            accum_axis=expand_dim,
        )


def _causal_self_att_step(
    k: Tensor,
    v: Tensor,
    *,
    axis: Dim,
    state: Optional[CausalSelfAttentionState],
    self: rf.Module,
) -> Tuple[Tensor, Tensor, Dim, CausalSelfAttentionState]:
    new_state = CausalSelfAttentionState()
    if axis == single_step_dim:
        assert state, f"{self}: need state for single step"
        if state.accum_axis.dimension is None and state.accum_axis.capacity is not None:
            # bounded cache: write past what is there, then let the axis grow by one
            pos = state.accum_axis.dyn_size_ext
            k = rf.slice_update(state.k_accum, k, axis=state.accum_axis, start=pos)
            v = rf.slice_update(state.v_accum, v, axis=state.accum_axis, start=pos)
            hist_dim = Dim(pos + 1, name="self_att_hist", capacity=state.accum_axis.capacity)
            k, _ = rf.replace_dim(k, in_dim=state.accum_axis, out_dim=hist_dim)
            v, _ = rf.replace_dim(v, in_dim=state.accum_axis, out_dim=hist_dim)
            new_state.k_accum = k
            new_state.v_accum = v
            new_state.accum_axis = hist_dim
            return k, v, hist_dim, new_state
        k, concat_dim = rf.cum_concat_step(k, prev_accum=state.k_accum, axis=state.accum_axis)
        v, _ = rf.cum_concat_step(v, prev_accum=state.v_accum, out_spatial_dim=concat_dim, axis=state.accum_axis)
        new_state.k_accum = k
        new_state.v_accum = v
        new_state.accum_axis = concat_dim
        hist_dim = concat_dim  # no need to replace dim
    elif state and state.accum_axis.dimension != 0:
        k, concat_dim = rf.concat((state.k_accum, state.accum_axis), (k, axis), handle_dynamic_dims=True)
        v, _ = rf.concat((state.v_accum, state.accum_axis), (v, axis), out_dim=concat_dim, handle_dynamic_dims=True)
        new_state.k_accum = k
        new_state.v_accum = v
        new_state.accum_axis = concat_dim
        hist_lens = rf.combine_bc(state.accum_axis.get_size_tensor(), "+", rf.range_over_dim(axis, device="cpu")) + 1
        hist_dim = Dim(hist_lens, name=f"{axis.description}:kv")
        k = rf.replace_dim_v2(k, in_dim=concat_dim, out_dim=hist_dim)
        v = rf.replace_dim_v2(v, in_dim=concat_dim, out_dim=hist_dim)
    else:  # no state
        # For further state usage with single_step_dim, keep using the original axis, not hist_dim,
        # because the masking via hist_dim is not necessary for future single steps.
        new_state.k_accum = k
        new_state.v_accum = v
        new_state.accum_axis = axis
        # See CumConcatLayer and https://github.com/rwth-i6/returnn/issues/391 for the idea.
        # bounded_by: the hist lens are 1..axis-size, so the axis bounds them
        # (under the bound-shape regime the axis capacity then bounds hist_dim too)
        hist_dim = Dim(rf.range_over_dim(axis, device="cpu") + 1, name=f"{axis.description}:kv", bounded_by=axis)
        k, _ = rf.replace_dim(k, in_dim=axis, out_dim=hist_dim)
        v, _ = rf.replace_dim(v, in_dim=axis, out_dim=hist_dim)
    return k, v, hist_dim, new_state


class CausalSelfAttentionState(rf.State):
    """
    State for :class:`StepwiseCausalSelfAttention`.
    """

    def __init__(self, *_args, k_accum: Tensor = None, v_accum: Tensor = None, accum_axis: Dim = None):
        """
        :param k_accum: accumulated keys
        :param v_accum: accumulated values
        :param accum_axis: the history axis. Bounded, i.e. dynamic with a capacity,
            when the state was built with one: then the buffers are allocated at the capacity
            and this axis says how much of them is written.
        """
        super().__init__(*_args)
        if not _args:
            self.k_accum = k_accum
            self.v_accum = v_accum
            self.accum_axis = accum_axis


class RotaryPosSelfAttention(SelfAttention):
    """
    Rotary positional encoding (RoPE)-based self attention
    """

    def __init__(self, *args, rope_base: float = 10_000.0, **kwargs):
        """
        :param rope_base: RoPE base (theta), e.g. 10_000 (Llama 2), 500_000 (Llama 3), 1_000_000 (Qwen2)
        """
        super().__init__(*args, **kwargs)
        self.rope_base = rope_base

    def __call__(self, source: Tensor, *, axis: Dim) -> Tensor:
        """forward"""
        q, k, v = self.forward_qkv(source)

        pos_enc = _rope_pos_enc(axis, self.key_dim_per_head, self.rope_base)  # [T,D]
        q = _apply_rope(q, pos_enc, self.key_dim_per_head)
        k = _apply_rope(k, pos_enc, self.key_dim_per_head)

        kv_axis = Dim(None, name=f"{axis.name}-kv")
        k, _ = rf.replace_dim(k, in_dim=axis, out_dim=kv_axis)
        v, _ = rf.replace_dim(v, in_dim=axis, out_dim=kv_axis)
        output = self.attention(q, k, v, kv_axis=kv_axis)
        return output


class RotaryPosCausalSelfAttention(CausalSelfAttention):
    """
    Rotary positional encoding (RoPE)-based causal self attention
    """

    def __init__(self, *args, rope_base: float = 10_000.0, **kwargs):
        """
        :param rope_base: RoPE base (theta), e.g. 10_000 (Llama 2), 500_000 (Llama 3), 1_000_000 (Qwen2)
        """
        super().__init__(*args, **kwargs)
        self.rope_base = rope_base

    def __call__(
        self,
        source: Tensor,
        axis: Dim,
        *,
        state: Optional[CausalSelfAttentionState] = None,
    ) -> Tuple[Tensor, CausalSelfAttentionState]:
        """forward"""
        q, k, v = self.forward_qkv(source)
        if axis != single_step_dim and (not state or state.accum_axis.dimension == 0):
            # Full sequence from scratch: use the explicit is_causal flag,
            # so that backends can use fused implementations --
            # see the same branch in CausalSelfAttention.__call__ for the full reasoning.
            # The state keeps the original axis and the pre-RoPE k/v,
            # see _causal_self_att_step (no-state case).
            new_state = CausalSelfAttentionState()
            new_state.k_accum = k
            new_state.v_accum = v
            new_state.accum_axis = axis
            pos_enc = _rope_pos_enc(axis, self.key_dim_per_head, self.rope_base)  # [T,D]
            q = _apply_rope(q, pos_enc, self.key_dim_per_head)
            k = _apply_rope(k, pos_enc, self.key_dim_per_head)
            att = dot_attention(
                q,
                k,
                v,
                key_dim=self.key_dim_per_head,
                axis=axis,
                att_dropout=self.att_dropout,
                att_dropout_broadcast=self.att_dropout_broadcast,
                causal_query_spatial_dim=axis,
            )
            output, _ = rf.merge_dims(att, dims=(self.num_heads, self.value_dim_per_head), out_dim=self.value_dim_total)
            if self.proj:
                output = self.proj(output)
            return output, new_state
        k, v, hist_dim, new_state = _causal_self_att_step(k, v, axis=axis, state=state, self=self)
        q, k = _rope_causal_step(
            q, k, axis=axis, hist_dim=hist_dim, state=state, feat_dim=self.key_dim_per_head, base=self.rope_base
        )
        output = self.attention(q, k, v, kv_axis=hist_dim)
        return output, new_state


def _rope_pos_enc(spatial_dim: Dim, feat_dim: Dim, base: float) -> Tensor:
    """
    :return: [T,D] RoPE pos enc for :func:`_apply_rope`, with the usual RoPE base (theta) semantics
    """
    # Note: base is a bit different in rf.sinusoidal_positional_encoding (like the original)
    # vs how it's commonly used for RoPE.
    # log(b) / (dim / 2 - 1) = log(base) * 2 / dim
    # <=> log(b) = log(base) * (dim / 2 - 1) * 2 / dim = log(base) * (1 - 2 / dim)
    # <=> b = base ** (1 - 2 / dim)
    return rf.sinusoidal_positional_encoding(
        spatial_dim=spatial_dim, feat_dim=feat_dim, base=base ** (1 - 2 / feat_dim.dimension)
    )


def _rope_causal_step(
    q: Tensor,
    k: Tensor,
    *,
    axis: Dim,
    hist_dim: Dim,
    state: Optional[CausalSelfAttentionState],
    feat_dim: Dim,
    base: float,
) -> Tuple[Tensor, Tensor]:
    """
    RoPE for the stepwise (or continued) causal self-attention, after :func:`_causal_self_att_step`.

    :param q: [...,axis,D] or [...,D] for single step
    :param k: [...,hist_dim,D], the accumulated (un-rotated) keys
    :return: rotated q, k
    """
    pos_enc = _rope_pos_enc(hist_dim, feat_dim, base)  # [T,D]
    q = _apply_rope(
        q,
        (
            rf.gather(pos_enc, axis=hist_dim, indices=rf.last_frame_position_of_dim(hist_dim))
            if axis == single_step_dim
            else rf.slice(
                pos_enc,
                axis=hist_dim,
                start=state.accum_axis.get_size_tensor_or_int(device=pos_enc.device) if state else 0,
                out_dim=axis,
            )[0]
        ),
        feat_dim,
    )
    k = _apply_rope(k, pos_enc, feat_dim)
    return q, k


def _apply_rope(x: Tensor, pos_enc: Tensor, feat_dim: Dim) -> Tensor:
    """
    Apply Rotary Position Embedding (RoPE) to *x* using *pos_enc*.

    :param x: [...,T,D] or [...,D]
    :param pos_enc: [T,D] or [D]; sin in the first D/2 entries, cos in the second half
    :param feat_dim: D, the feature dimension along which RoPE is applied
    :return: [...,T,D] or [...,D]
    """
    # noinspection PyProtectedMember
    return x._raw_backend.apply_rope(x, pos_enc, feat_dim)


def _apply_rope_real(x: Tensor, pos_enc: Tensor, feat_dim: Dim) -> Tensor:
    """
    Backend-agnostic (plain RF) RoPE implementation.

    Used as the default in :class:`returnn.frontend._backend.Backend`
    and as a reference implementation for testing backend overrides.

    :param x: see :func:`_apply_rope`
    :param pos_enc: see :func:`_apply_rope`
    :param feat_dim: see :func:`_apply_rope`
    :return: see :func:`_apply_rope`
    """
    feat_half_dim = feat_dim.div_left(2)
    pe_imag, pe_real = rf.split(pos_enc, axis=feat_dim, out_dims=[feat_half_dim] * 2)  # [T,D/2]
    # pe_imag = sin, pe_real = cos
    d2 = Dim(2, name="complex")
    x = rf.split_dims(x, axis=feat_dim, dims=(feat_half_dim, d2))  # [...,T,D/2,2]
    x_real, x_imag = rf.unstack(x, axis=d2)
    x_real_ = x_real * pe_real - x_imag * pe_imag
    x_imag_ = x_real * pe_imag + x_imag * pe_real
    x_, _ = rf.stack((x_real_, x_imag_), out_dim=d2)  # [...,T,D/2,2]
    x_, _ = rf.merge_dims(x_, dims=(feat_half_dim, d2), out_dim=feat_dim)  # [...,T,D]
    return x_


class RelPosSelfAttention(SelfAttentionBase):
    """
    Self-attention with relative positional encoding.
    This covers both Shawn et al. self-att rel pos 2018 (https://arxiv.org/abs/1803.02155),
    and Dai et al. Transformer-XL style 2019 (https://arxiv.org/abs/1901.02860).

    It uses :func:`relative_positional_encoding` or :class:`LearnedRelativePositionalEncoding`.

    To get Shawn et al. self-att rel pos 2018 / RETURNN SelfAttentionLayer + RelativePositionalEncodingLayer:
    - with_bias = False (at least that was the RETURNN behavior)
    - with_linear_pos = False
    - with_pos_bias = False
    - learnable_pos_emb = True
    - separate_pos_emb_per_head = False (at least that was the RETURNN default)

    To get Dai et al. Transformer-XL style 2019:
    - with_bias = False would be like the paper, however, in most implementations it is True (default)
    - with_linear_pos = True (default)
    - with_pos_bias = True (default)
    - learnable_pos_emb = True (default)
    - separate_pos_emb_per_head = True (default)

    Further details:
    https://github.com/rwth-i6/returnn_common/wiki/Relative-positional-encoding

    Code references, partly adapted from there:
    https://github.com/espnet/espnet/blob/4138010fb66ad27a43e8bee48a4932829a0847ae/espnet/nets/pytorch_backend/transformer/embedding.py#L260
    https://github.com/kimiyoung/transformer-xl/blob/44781ed21dbaec88b280f74d9ae2877f52b492a5/tf/model.py#L4
    """

    def __init__(
        self,
        in_dim: Dim,
        proj_dim: Optional[Dim],
        *,
        key_dim_total: Dim,
        value_dim_total: Dim,
        num_heads: Union[int, Dim],
        with_bias: bool = True,
        with_linear_pos: bool = True,
        with_pos_bias: bool = True,
        learnable_pos_emb: bool = False,
        learnable_pos_emb_clipping: int = 16,
        separate_pos_emb_per_head: bool = True,
        pos_emb_dropout: float = 0.0,
        att_dropout: float = 0.1,
        left_context: Optional[int] = None,
        lookahead: Optional[int] = None,
    ):
        """
        :param left_context: if given, a query attends only the keys at most this far in the past
        :param lookahead: if given, a query attends only the keys at most this far in the future,
            0 being causal. Together with ``left_context`` this is the band of a streaming encoder,
            see :func:`Backend.rel_pos_self_attention`.
        """
        super().__init__(
            in_dim=in_dim,
            proj_dim=proj_dim,
            key_dim_total=key_dim_total,
            value_dim_total=value_dim_total,
            num_heads=num_heads,
            with_bias=with_bias,
            att_dropout=att_dropout,
        )
        self.separate_pos_emb_per_head = separate_pos_emb_per_head
        if with_linear_pos:
            self.pos_emb_feat_dim = self.in_dim
        elif separate_pos_emb_per_head:
            self.pos_emb_feat_dim = self.key_dim_total
        else:
            self.pos_emb_feat_dim = self.key_dim_per_head
        # linear transformation for positional encoding
        self.linear_pos = None
        if with_linear_pos:
            self.linear_pos = rf.Linear(
                self.in_dim, self.key_dim_total if separate_pos_emb_per_head else self.key_dim_per_head, with_bias=False
            )
        self.learned_pos_emb = None
        if learnable_pos_emb:
            self.learned_pos_emb = LearnedRelativePositionalEncoding(
                self.pos_emb_feat_dim, clipping=learnable_pos_emb_clipping
            )
        # these two learnable bias are used in matrix c and matrix d
        # as described in https://arxiv.org/abs/1901.02860 Section 3.3
        self.pos_bias_u = None
        self.pos_bias_v = None
        if with_pos_bias:
            self.pos_bias_u = rf.Parameter((self.num_heads, self.key_dim_per_head))
            self.pos_bias_v = rf.Parameter((self.num_heads, self.key_dim_per_head))
            self.pos_bias_u.initial = rf.init.Glorot()
            self.pos_bias_v.initial = rf.init.Glorot()
        self.pos_emb_dropout = pos_emb_dropout
        assert lookahead is None or lookahead >= 0, f"invalid lookahead {lookahead}"
        assert left_context is None or left_context >= 0, f"invalid left_context {left_context}"
        self.left_context = left_context
        self.lookahead = lookahead

    def __call__(self, source: Tensor, *, axis: Dim, **_kwargs) -> Tensor:
        """forward"""
        if self.learned_pos_emb is not None:
            pos_emb, pos_emb_spatial_dim = self.learned_pos_emb(query_spatial_dim=axis, key_value_spatial_dim=axis)
        else:
            pos_emb, pos_emb_spatial_dim = relative_positional_encoding(
                query_spatial_dim=axis, key_value_spatial_dim=axis, feat_dim=self.pos_emb_feat_dim, device=source.device
            )
        if self.pos_emb_dropout:
            pos_emb = rf.dropout(pos_emb, self.pos_emb_dropout)
        if self.linear_pos is not None:
            pos_emb = self.linear_pos(pos_emb)
        if self.separate_pos_emb_per_head:
            pos_emb = rf.split_dims(pos_emb, axis=self.key_dim_total, dims=(self.num_heads, self.key_dim_per_head))
        # pos_emb: (head, 2*time1-1, d_k)

        q, k, v = self.forward_qkv(source)
        hist_dim = Dim(None, name=f"{axis.description}:kv")
        k, _ = rf.replace_dim(k, in_dim=axis, out_dim=hist_dim)
        v, _ = rf.replace_dim(v, in_dim=axis, out_dim=hist_dim)
        att = _rel_pos_self_attention(
            q,
            k,
            v,
            pos_emb,
            pos_bias_u=self.pos_bias_u,
            pos_bias_v=self.pos_bias_v,
            att_dropout=self.att_dropout,
            att_dropout_broadcast=self.att_dropout_broadcast,
            v_feat_dim=self.value_dim_per_head,
            qk_feat_dim=self.key_dim_per_head,
            kv_spatial_dim=hist_dim,
            query_spatial_dim=axis,
            pos_emb_spatial_dim=pos_emb_spatial_dim,
            left_context=self.left_context,
            lookahead=self.lookahead,
        )
        output, _ = rf.merge_dims(att, dims=(self.num_heads, self.value_dim_per_head), out_dim=self.value_dim_total)
        if self.proj:
            output = self.proj(output)
        return output

    # provide this func for compat with some existing code
    @staticmethod
    def _rel_shift(x: Tensor, axis: Dim, pos_emb_spatial_dim: Dim, hist_dim: Dim) -> Tensor:
        return _rel_pos_enc_shift(x, axis, pos_emb_spatial_dim, hist_dim)


def _rel_pos_self_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    pos_emb: Tensor,
    *,
    pos_bias_u: Optional[Tensor],
    pos_bias_v: Optional[Tensor],
    att_dropout: float = 0.0,
    att_dropout_broadcast: Optional[bool] = None,
    v_feat_dim: Dim,
    qk_feat_dim: Dim,
    kv_spatial_dim: Dim,
    query_spatial_dim: Dim,
    pos_emb_spatial_dim: Dim,
    left_context: Optional[int] = None,
    lookahead: Optional[int] = None,
):
    """
    Self-attention with relative positional encoding (Transformer-XL style),
    as used by :class:`RelPosSelfAttention`.

    :param query: {..., query_spatial_dim, qk_feat_dim}. not yet scaled.
    :param key: {..., kv_spatial_dim, qk_feat_dim}
    :param value: {..., kv_spatial_dim, v_feat_dim}
    :param pos_emb: {..., pos_emb_spatial_dim, qk_feat_dim}, relative positional encoding
    :param pos_bias_u: {..., qk_feat_dim}, added to query for the content-based term (matrix a+c)
    :param pos_bias_v: {..., qk_feat_dim}, added to query for the position-based term (matrix b+d)
    :param att_dropout: dropout for attention weights
    :param att_dropout_broadcast: whether to broadcast over all but ``kv_spatial_dim``.
        normally not wanted. disabled by default since behavior version 19.
    :param v_feat_dim: Embedding dimension of value
    :param qk_feat_dim: Embedding dimension of key and query
    :param kv_spatial_dim: Spatial axis of key/value to attend over
    :param query_spatial_dim: Spatial axis of query
    :param pos_emb_spatial_dim: Relative-position axis of pos_emb (usually 2*time1-1)
    :param left_context: see :func:`Backend.rel_pos_self_attention`
    :param lookahead: see :func:`Backend.rel_pos_self_attention`
    :return: attention output
    """
    from . import _utils

    if att_dropout_broadcast is None:
        att_dropout_broadcast = _att_dropout_broadcast_default()
    # Dispatch over all args (not just query), see :func:`dot_attention`.
    backend = _utils.get_backend_from_tensors(query, key, value, pos_emb)
    return backend.rel_pos_self_attention(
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


def _rel_pos_band_mask(
    *,
    query_spatial_dim: Dim,
    kv_spatial_dim: Dim,
    left_context: Optional[int],
    lookahead: Optional[int],
    device: Optional[str] = None,
) -> Optional[Tensor]:
    """
    Which keys a query attends in a band, i.e. the mask of a streaming encoder.

    :param query_spatial_dim: T
    :param kv_spatial_dim: T'
    :param left_context: see :func:`Backend.rel_pos_self_attention`
    :param lookahead: see :func:`Backend.rel_pos_self_attention`
    :param device: of the mask
    :return: bool [T,T'], True where query i attends key j, None without a band
    """
    if left_context is None and lookahead is None:
        return None
    rel = rf.combine_bc(
        rf.range_over_dim(kv_spatial_dim, device=device), "-", rf.range_over_dim(query_spatial_dim, device=device)
    )
    valid = None
    if lookahead is not None:
        valid = rel <= lookahead
    if left_context is not None:
        left = rel >= -left_context
        valid = left if valid is None else rf.logical_and(valid, left)
    return valid


def _rel_pos_enc_shift(x: Tensor, axis: Dim, pos_emb_spatial_dim: Dim, hist_dim: Dim) -> Tensor:
    """
    :param x: [B,H,T,T*2-1]
    :param axis: T
    :param pos_emb_spatial_dim: T*2-1
    :param hist_dim: T' (equal to T but separate dim)
    :return: [B,H,T,T']
    """
    if pos_emb_spatial_dim == hist_dim:  # happens for single_step_dim
        return x  # no shift needed
    batch_dims = x.remaining_dims((axis, pos_emb_spatial_dim))
    x_padded, (pos_emb_spatial_dim_,) = rf.pad(
        x, axes=[pos_emb_spatial_dim], padding=[(1, 0)], value=0.0
    )  # [B,H,T,T*2]

    # Reshape + slice trickery. You need to draw the 2D arrays on paper to understand this.
    # Also see similar trickery in :func:`window`.
    x_padded = rf.reshape(x_padded, (axis, pos_emb_spatial_dim_), (pos_emb_spatial_dim_, axis))  # [B,H,T*2,T]
    x_padded, pos_emb_spatial_dim_ = rf.slice(x_padded, axis=pos_emb_spatial_dim_, start=1)  # [B,H,T*2-1,T]
    x_padded = rf.reshape(x_padded, (pos_emb_spatial_dim_, axis), (axis, pos_emb_spatial_dim_))  # [B,H,T,T*2-1]
    x_padded, _ = rf.slice(x_padded, axis=pos_emb_spatial_dim_, size=hist_dim)  # [B,H,T,T']
    x_padded.verify_out_shape(set(batch_dims) | {axis, hist_dim})
    return x_padded


def chunked_rel_pos_self_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    pos_emb: Tensor,
    *,
    pos_bias_u: Optional[Tensor],
    pos_bias_v: Optional[Tensor],
    att_dropout: float = 0.0,
    att_dropout_broadcast: Optional[bool] = None,
    v_feat_dim: Dim,
    qk_feat_dim: Dim,
    chunk_dim: Dim,
    chunked_time_dim: Dim,
    hist_dim: Dim,
    pos_emb_spatial_dim: Dim,
    chunk_history: int,
    end_chunk_size_dim: Dim,
) -> Tensor:
    """
    Self-attention with relative positional encoding over a chunked encoder,
    where every chunk attends over its own rows and the first ``end_chunk_size_dim`` rows
    of each of the ``chunk_history`` previous chunks, with zero keys and values before the first chunk.

    Key and value stay on the chunk grid, so a backend which reads the history straight from the chunk
    buffer never replicates them per history slot, see :func:`Backend.chunked_rel_pos_self_attention`.

    :param query: {..., chunked_time_dim, chunk_dim, qk_feat_dim}, not yet scaled
    :param key: {..., chunked_time_dim, chunk_dim, qk_feat_dim}
    :param value: {..., chunked_time_dim, chunk_dim, v_feat_dim}
    :param pos_emb: {..., pos_emb_spatial_dim, qk_feat_dim}, relative positional encoding
    :param pos_bias_u: {..., qk_feat_dim}, added to query for the content-based term (matrix a+c)
    :param pos_bias_v: {..., qk_feat_dim}, added to query for the position-based term (matrix b+d)
    :param att_dropout: dropout for attention weights
    :param att_dropout_broadcast: whether to broadcast over all but ``hist_dim``.
        normally not wanted. disabled by default since behavior version 19.
    :param v_feat_dim: embedding dimension of value
    :param qk_feat_dim: embedding dimension of key and query
    :param chunk_dim: rows of one chunk, its center plus its right context
    :param chunked_time_dim: the chunks
    :param hist_dim: the keys one chunk attends over, ``chunk_history * end_chunk_size_dim + chunk_dim``
    :param pos_emb_spatial_dim: relative-position axis of pos_emb, ``chunk_dim + hist_dim - 1``
    :param chunk_history: how many previous chunks every chunk attends over
    :param end_chunk_size_dim: rows a previous chunk contributes, its center
    :return: attention output {..., chunked_time_dim, chunk_dim, v_feat_dim}
    """
    from . import _utils

    if att_dropout_broadcast is None:
        att_dropout_broadcast = _att_dropout_broadcast_default()
    assert hist_dim.dimension == chunk_history * end_chunk_size_dim.dimension + chunk_dim.dimension, (
        f"chunked_rel_pos_self_attention: history {hist_dim} does not hold"
        f" {chunk_history} times {end_chunk_size_dim} plus {chunk_dim}"
    )
    assert pos_emb_spatial_dim.dimension == chunk_dim.dimension + hist_dim.dimension - 1, (
        f"chunked_rel_pos_self_attention: position term {pos_emb_spatial_dim} does not hold"
        f" {chunk_dim} plus {hist_dim} minus one"
    )
    # Dispatch over all args (not just query), see :func:`dot_attention`.
    backend = _utils.get_backend_from_tensors(query, key, value, pos_emb)
    return backend.chunked_rel_pos_self_attention(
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
        chunk_dim=chunk_dim,
        chunked_time_dim=chunked_time_dim,
        hist_dim=hist_dim,
        pos_emb_spatial_dim=pos_emb_spatial_dim,
        chunk_history=chunk_history,
        end_chunk_size_dim=end_chunk_size_dim,
    )


def _chunked_att_history(
    source: Tensor,
    *,
    chunk_dim: Dim,
    chunked_time_dim: Dim,
    chunk_history: int,
    end_chunk_size_dim: Dim,
    out_dim: Dim,
) -> Tensor:
    """
    The keys or values one chunk attends over, the centers of the previous chunks in order
    followed by the chunk itself, zero where a previous chunk is before the first one.

    :param source: {..., chunked_time_dim, chunk_dim, feature}
    :param chunk_dim: rows of one chunk
    :param chunked_time_dim: the chunks
    :param chunk_history: how many previous chunks every chunk attends over
    :param end_chunk_size_dim: rows a previous chunk contributes
    :param out_dim: the history dim
    :return: {..., chunked_time_dim, out_dim, feature}
    """
    center, _ = rf.slice(source, axis=chunk_dim, size=end_chunk_size_dim)
    # chunk c reads the center of chunk c - shift (a gather, so packed storage needs no re-layout)
    chunks = rf.range_over_dim(chunked_time_dim, device=source.device)
    parts = []
    for shift in range(chunk_history, 0, -1):
        prev = rf.gather(center, indices=chunks - shift, axis=chunked_time_dim, clip_to_valid=True)
        parts.append((rf.where(chunks >= shift, prev, 0.0), end_chunk_size_dim))
    parts.append((source, chunk_dim))
    out, _ = rf.concat(*parts, out_dim=out_dim)
    return out


class RelPosCausalSelfAttention(CausalSelfAttention):
    """
    Self-attention with relative positional encoding.
    This covers both Shawn et al. self-att rel pos 2018 (https://arxiv.org/abs/1803.02155),
    and Dai et al. Transformer-XL style 2019 (https://arxiv.org/abs/1901.02860).

    It uses :func:`relative_positional_encoding` or :class:`LearnedRelativePositionalEncoding`.

    Same defaults as :class:`RelPosSelfAttention`, which is mostly Transformer-XL style.

    Further details:
    https://github.com/rwth-i6/returnn_common/wiki/Relative-positional-encoding

    Code references, partly adapted from there:
    https://github.com/espnet/espnet/blob/4138010fb66ad27a43e8bee48a4932829a0847ae/espnet/nets/pytorch_backend/transformer/embedding.py#L260
    https://github.com/kimiyoung/transformer-xl/blob/44781ed21dbaec88b280f74d9ae2877f52b492a5/tf/model.py#L4
    """

    def __init__(
        self,
        in_dim: Dim,
        proj_dim: Optional[Dim],
        *,
        key_dim_total: Dim,
        value_dim_total: Dim,
        num_heads: Union[int, Dim],
        with_bias: bool = True,
        with_linear_pos: bool = True,
        with_pos_bias: bool = True,
        learnable_pos_emb: bool = False,
        learnable_pos_emb_clipping: int = 16,
        separate_pos_emb_per_head: bool = True,
        pos_emb_dropout: float = 0.0,
        att_dropout: float = 0.1,
    ):
        super().__init__(
            in_dim=in_dim,
            proj_dim=proj_dim,
            key_dim_total=key_dim_total,
            value_dim_total=value_dim_total,
            num_heads=num_heads,
            with_bias=with_bias,
            att_dropout=att_dropout,
        )
        self.separate_pos_emb_per_head = separate_pos_emb_per_head
        if with_linear_pos:
            self.pos_emb_feat_dim = self.in_dim
        elif separate_pos_emb_per_head:
            self.pos_emb_feat_dim = self.key_dim_total
        else:
            self.pos_emb_feat_dim = self.key_dim_per_head
        # linear transformation for positional encoding
        self.linear_pos = None
        if with_linear_pos:
            self.linear_pos = rf.Linear(
                self.in_dim, self.key_dim_total if separate_pos_emb_per_head else self.key_dim_per_head, with_bias=False
            )
        self.learned_pos_emb = None
        if learnable_pos_emb:
            self.learned_pos_emb = LearnedRelativePositionalEncoding(
                self.pos_emb_feat_dim, clipping=learnable_pos_emb_clipping
            )
        # these two learnable bias are used in matrix c and matrix d
        # as described in https://arxiv.org/abs/1901.02860 Section 3.3
        self.pos_bias_u = None
        self.pos_bias_v = None
        if with_pos_bias:
            self.pos_bias_u = rf.Parameter((self.num_heads, self.key_dim_per_head))
            self.pos_bias_v = rf.Parameter((self.num_heads, self.key_dim_per_head))
            self.pos_bias_u.initial = rf.init.Glorot()
            self.pos_bias_v.initial = rf.init.Glorot()
        self.pos_emb_dropout = pos_emb_dropout

    def __call__(
        self, source: Tensor, *, axis: Dim, state: Optional[CausalSelfAttentionState] = None
    ) -> Tuple[Tensor, CausalSelfAttentionState]:
        """forward"""
        q, k, v = self.forward_qkv(source)
        k, v, hist_dim, new_state = _causal_self_att_step(k, v, axis=axis, state=state, self=self)

        if self.learned_pos_emb is not None:
            pos_emb, pos_emb_spatial_dim = self.learned_pos_emb(query_spatial_dim=axis, key_value_spatial_dim=hist_dim)
        else:
            pos_emb, pos_emb_spatial_dim = relative_positional_encoding(
                query_spatial_dim=axis,
                key_value_spatial_dim=hist_dim,
                feat_dim=self.pos_emb_feat_dim,
                device=source.device,
            )
        # pos_emb_spatial_dim is 2*time1-1 if axis!=single_step_dim, else time1
        if self.pos_emb_dropout:
            pos_emb = rf.dropout(pos_emb, self.pos_emb_dropout)
        if self.linear_pos is not None:
            pos_emb = self.linear_pos(pos_emb)
        if self.separate_pos_emb_per_head:
            pos_emb = rf.split_dims(pos_emb, axis=self.key_dim_total, dims=(self.num_heads, self.key_dim_per_head))
        # pos_emb: (head, 2*time1-1, d_k)

        att = _rel_pos_self_attention(
            q,
            k,
            v,
            pos_emb,
            pos_bias_u=self.pos_bias_u,
            pos_bias_v=self.pos_bias_v,
            att_dropout=self.att_dropout,
            att_dropout_broadcast=self.att_dropout_broadcast,
            v_feat_dim=self.value_dim_per_head,
            qk_feat_dim=self.key_dim_per_head,
            kv_spatial_dim=hist_dim,
            query_spatial_dim=axis,
            pos_emb_spatial_dim=pos_emb_spatial_dim,
        )
        output, _ = rf.merge_dims(att, dims=(self.num_heads, self.value_dim_per_head), out_dim=self.value_dim_total)
        if self.proj:
            output = self.proj(output)
        return output, new_state


class CrossAttention(rf.Module):
    """
    Cross attention

    It uses :func:`dot_attention` for multi-headed dot-attention.
    """

    def __init__(
        self,
        encoder_dim: Dim,
        query_in_dim: Dim,
        proj_dim: Optional[Dim],
        *,
        key_dim_total: Dim,
        value_dim_total: Dim,
        num_heads: Union[int, Dim],
        with_bias: bool = True,
        att_dropout: float = 0.1,
        att_dropout_broadcast: Optional[bool] = None,
    ):
        """
        :param encoder_dim: encoder output dim = input dim for key-value
        :param query_in_dim: input dim for query
        :param proj_dim: if given, will add a final linear projection to this dim.
            otherwise no projection after the attention
        :param key_dim_total: total key dim. should be a multiple of num_heads
        :param value_dim_total: total value dim. should be a multiple of num_heads
        :param num_heads: number of heads
        :param with_bias: whether to add bias to qkv and proj linear projections.
            Was False in original Transformer, but many recent implementations use True by default.
            Also see: https://github.com/rwth-i6/returnn_common/issues/234.
        :param att_dropout: dropout for attention weights
        :param att_dropout_broadcast: whether to broadcast over all but ``axis``.
            normally not wanted. disabled by default since behavior version 19.
        """
        super().__init__()
        self.encoder_dim = encoder_dim
        self.query_in_dim = query_in_dim
        self.out_dim = proj_dim if proj_dim else value_dim_total
        if isinstance(num_heads, int):
            num_heads = Dim(num_heads, name="num_heads")
        self.key_dim_total = key_dim_total
        self.key_dim_per_head = key_dim_total.div_left(num_heads)
        self.value_dim_total = value_dim_total
        self.value_dim_per_head = value_dim_total.div_left(num_heads)
        self.num_heads = num_heads
        self.kv_dim_total = key_dim_total + value_dim_total
        self.kv_dim_per_head = self.key_dim_per_head + self.value_dim_per_head
        self.kv = rf.Linear(encoder_dim, self.kv_dim_total, with_bias=with_bias)
        self.q = rf.Linear(query_in_dim, self.key_dim_total, with_bias=with_bias)
        # In Fairseq MultiheadAttention, they use:
        #   nn.init.xavier_uniform_(self.k_proj.weight, gain=1 / math.sqrt(2))  (same for q_proj, v_proj),
        # where (Xavier Glorot) xavier_uniform_ means:
        #   std = gain * math.sqrt(2.0 / float(fan_in + fan_out))
        #   a = math.sqrt(3.0) * std  # Calculate uniform bounds from standard deviation
        #   _no_grad_uniform_(tensor, -a, a)
        # Out nn.init.VarianceScaling with mode="fan_avg", distribution="uniform":
        #   scale = scale * 2.0 / float(fan_in + fan_out)
        #   limit = math.sqrt(3.0 * scale)
        #   nn.random(distribution="uniform", minval=-limit, maxval=limit, ...)
        # Xavier Glorot: VarianceScaling with mode="fan_avg", distribution="uniform", scale=1.0.
        self.kv.weight.initial = rf.init.Glorot(scale=3 / 4)
        self.q.weight.initial = rf.init.Glorot(scale=1 / 2)
        # The bias init is different, but not sure how important this is.
        if proj_dim:
            self.proj = rf.Linear(value_dim_total, proj_dim, with_bias=with_bias)
        else:
            self.proj = None
        self.att_dropout = att_dropout
        if att_dropout_broadcast is None:
            att_dropout_broadcast = _att_dropout_broadcast_default()
        self.att_dropout_broadcast = att_dropout_broadcast

    def transform_encoder(self, encoder: Tensor, *, axis: Dim) -> rf.State:
        """
        Transformer encoder output. This is intended as an initial API suggestion.
        """
        assert axis in encoder.dims
        k, v = self.forward_kv(encoder)
        return rf.State(k=k, v=v, kv_axis=axis)

    def forward_kv(self, source: Tensor) -> Tuple[Tensor, Tensor]:
        """
        This would be calculated once for the whole sequence (batch)
        and then always reused for :func:`attention`.

        :return: k,v
        """
        kv = self.kv(source)
        kv = rf.split_dims(kv, axis=self.kv_dim_total, dims=(self.num_heads, self.kv_dim_per_head))
        k, v = rf.split(
            kv,
            axis=self.kv_dim_per_head,
            out_dims=(self.key_dim_per_head, self.value_dim_per_head),
        )
        return k, v

    def forward_query(self, source: Tensor) -> Tensor:
        """
        This is calculated for every different query.

        :return: q
        """
        q = self.q(source)
        q = rf.split_dims(q, axis=self.key_dim_total, dims=(self.num_heads, self.key_dim_per_head))
        return q

    def __call__(self, q: Tensor, encoder: rf.State) -> Tensor:
        q = self.forward_query(q)
        return self.attention(q=q, **encoder)

    def attention(self, q: Tensor, k: Tensor, v: Tensor, *, kv_axis: Dim) -> Tensor:
        """apply attention"""
        att = dot_attention(
            q,
            k,
            v,
            key_dim=self.key_dim_per_head,
            axis=kv_axis,
            att_dropout=self.att_dropout,
            att_dropout_broadcast=self.att_dropout_broadcast,
        )
        output, _ = rf.merge_dims(att, dims=(self.num_heads, self.value_dim_per_head), out_dim=self.value_dim_total)
        if self.proj:
            output = self.proj(output)
        return output


class LearnedRelativePositionalEncoding(rf.Module):
    """
    Learnable relative positional encoding.

    E.g. as used in Shawn et al, 2018 (https://arxiv.org/abs/1803.02155).

    https://github.com/rwth-i6/returnn_common/wiki/Relative-positional-encoding
    """

    def __init__(self, feat_dim: Dim, *, clipping: int = 16, dtype: Optional[str] = None, causal: bool = False):
        """
        :param feat_dim: feature dim, for the emb matrix and output
        :param clipping: max distance to consider. emb matrix shape is [2 * clipping + 1, feat_dim] if not causal,
            else [clipping + 1, feat].
            The first and last frame will be the clipping frames.
        :param dtype: for the emb matrix and output
        """
        super(LearnedRelativePositionalEncoding, self).__init__()
        self.feat_dim = feat_dim
        self.clipping = clipping
        self.clipped_spatial_dim = Dim((1 if causal else 2) * clipping + 1, name="learned-rel-pos")
        self.causal = causal
        self.pos_emb = rf.Parameter((self.clipped_spatial_dim, self.feat_dim), dtype=dtype)

    def __call__(
        self,
        *,
        query_spatial_dim: Dim,
        key_value_spatial_dim: Dim,
        query_offset: Optional[Union[int, Tensor]] = None,
    ) -> Tuple[Tensor, Dim]:
        """
        same interface as :func:`relative_positional_encoding`

        :return: tensor of shape [spatial_dim * 2 - 1, feat_dim], and the out spatial dim (spatial_dim * 2 - 1).
            In the center is the rel pos i-j=0. All to the right are for i-j>0, all to the left for i-j<0.
        """
        indices, out_spatial_dim = _make_indices(
            query_spatial_dim, key_value_spatial_dim, query_offset, device=self.pos_emb.device
        )
        indices = rf.clip_by_value(indices, -self.clipping, 0 if self.causal else self.clipping)
        # Shift values to be >= 0. Each integer still uniquely identifies a relative position difference.
        indices = indices + self.clipping

        encoding = rf.gather(self.pos_emb, indices=indices, axis=self.clipped_spatial_dim)  # [out_spatial_dim,n_out]
        return encoding, out_spatial_dim

    def full_matrix(
        self,
        *,
        query_spatial_dim: Dim,
        key_value_spatial_dim: Dim,
        query_offset: Optional[Union[int, Tensor]] = None,
    ) -> Tensor:
        """
        :return: as full matrix [query_spatial_dim,key_value_spatial_dim,feat_dim].
            however, note that __call__ is usually to be preferred, as this gives a more efficient format.
        """
        # Very similar logic as in __call__, _make_indices.
        kv_pos_vec = rf.range_over_dim(key_value_spatial_dim)  # [kv_len]
        if query_spatial_dim == single_step_dim:
            assert query_offset is None  # not sure if any custom query offset makes sense?
            # Assume the kv are the accumulated history, and query is cur frame of it,
            # corresponding to the last frame of the kv.
            query_offset = key_value_spatial_dim.get_size_tensor() - 1
            indices = kv_pos_vec - query_offset  # [q_len,kv_len]
        else:
            q_pos_vec = rf.range_over_dim(query_spatial_dim)  # [q_len]
            indices = rf.combine_bc(kv_pos_vec, "-", q_pos_vec + query_offset)  # [q_len,kv_len]
        indices = rf.clip_by_value(indices, -self.clipping, 0 if self.causal else self.clipping)
        indices = indices + self.clipping
        encoding = rf.gather(self.pos_emb, indices=indices, axis=self.clipped_spatial_dim)  # [q_len,kv_len,n_out]
        return encoding


def _make_indices(
    query_spatial_dim: Dim,
    key_value_spatial_dim: Dim,
    query_offset: Optional[Union[int, Tensor]] = None,
    device: Optional[str] = None,
) -> Tuple[Tensor, Dim]:
    kv_pos_vec = rf.range_over_dim(key_value_spatial_dim, device=device)  # [kv_len]

    # See also RelativePositionalEncodingLayer
    if query_spatial_dim == single_step_dim:
        indices = kv_pos_vec
        out_spatial_dim = key_value_spatial_dim
        # not sure if any custom query offset makes sense?
        assert query_offset is None or (isinstance(query_offset, int) and query_offset == 0)
        # Assume the kv are the accumulated history, and query is cur frame of it,
        # corresponding to the last frame of the kv.
        query_offset = key_value_spatial_dim.get_size_tensor() - 1
    else:
        query_spatial_dim_m1 = query_spatial_dim - 1
        q_pos_vec = rf.range_over_dim(query_spatial_dim_m1, device=device)  # [q_len-1]

        # The masking in the output is quite custom (left+right masking), so our seq lens don't make sense,
        # and might even cause to fail some tests (that e.g. max(q_seq_len+k_seq_len-1) == shape).
        out_spatial_dim = Dim(
            query_spatial_dim_m1.get_dim_value_tensor() + key_value_spatial_dim.get_dim_value_tensor(),
            name=f"2*{query_spatial_dim.description}-1"
            if (query_spatial_dim == key_value_spatial_dim)
            else f"{query_spatial_dim.description}+{key_value_spatial_dim.description}-1",
        )

        # We want to have all distances as in rf.combine_bc(kv_pos_vec, "-", q_pos_vec) with shape [q_len,kv_len].
        # We want to store only non-duplicates.
        # The min value is with kv_pos=0, q_pos=q_len-1: -(q_len-1)
        # The max value is with kv_pos=kv_len-1, q_pos=0: k_len-1
        indices, _ = rf.concat(
            (q_pos_vec - query_spatial_dim_m1.get_dim_value_tensor(), query_spatial_dim_m1),
            (kv_pos_vec, key_value_spatial_dim),
            out_dim=out_spatial_dim,
            handle_dynamic_dims=False,
        )
    if query_offset is not None:
        indices = indices - query_offset

    return indices, out_spatial_dim


_relative_positional_encoding_cache = Cache(128)


def relative_positional_encoding(
    *,
    query_spatial_dim: Dim,
    key_value_spatial_dim: Dim,
    feat_dim: Dim,
    query_offset: int = 0,
    dtype: Optional[str] = None,
    device: Optional[str] = None,
) -> Tuple[Tensor, Dim]:
    """
    Implements relative positional encoding, Transformer-XL style (https://arxiv.org/abs/1901.02860),
    as used for example by :class:`RelPosSelfAttention`.

    Code references, partly adapted from there:
    https://github.com/espnet/espnet/blob/4138010fb66ad27a43e8bee48a4932829a0847ae/espnet/nets/pytorch_backend/transformer/embedding.py#L260
    https://github.com/kimiyoung/transformer-xl/blob/44781ed21dbaec88b280f74d9ae2877f52b492a5/tf/model.py#L4

    Note that this encoding is stored in a cache so that it is only calculated once.
    and then reused.

    Note that we could extend the implementation later to also buffer it
    even across mini-batches, like the ESPnet implementation does,
    e.g. by storing it in an auxiliary variable and increasing its size when needed.
    But this is not done yet, to keep the code simple.

    :return: tensor of shape [spatial_dim * 2 - 1, feat_dim], and the out spatial dim (spatial_dim * 2 - 1).
      In the center is the rel pos i-j=0. All to the right are for i-j>0, all to the left for i-j<0.
    """
    if not dtype:
        dtype = rf.get_default_float_dtype()
    if not device:
        device = rf.get_default_device()
    cache_key = (query_spatial_dim, key_value_spatial_dim, feat_dim, query_offset, dtype, device)
    cache_entry = _relative_positional_encoding_cache.get(cache_key)
    if cache_entry is not None:
        return cache_entry
    import math

    with rf.control_flow_ctx(None):
        # See also RelativePositionalEncodingLayer, LearnedRelativePositionalEncoding
        indices, out_spatial_dim = _make_indices(query_spatial_dim, key_value_spatial_dim, query_offset, device=device)

        feat2_dim = feat_dim.div_left(2)
        div_term = rf.exp(rf.range_over_dim(feat2_dim, dtype=dtype) * -(2.0 * math.log(1e4) / feat_dim.dimension))
        arg_sin = rf.combine_bc(rf.cast(indices, dtype), "*", div_term)
        arg_cos = arg_sin + math.pi / 2.0
        arg, feat_dim_ = rf.concat((arg_sin, feat2_dim), (arg_cos, feat2_dim))
        arg, feat_dim_ = rf.replace_dim(arg, in_dim=feat_dim_, out_dim=feat_dim)
        emb = rf.sin(arg)
        emb.verify_out_shape(
            {out_spatial_dim, feat_dim} if out_spatial_dim != single_step_dim else {feat_dim},
            allow_missing_implicit_dims=True,
        )
        emb.feature_dim = feat_dim
        _relative_positional_encoding_cache.set(cache_key, (emb, out_spatial_dim))
        return emb, out_spatial_dim


_sinusoidal_positional_encoding_cache = Cache(128)  # (spatial_dim, feat_dim) -> enc


def sinusoidal_positional_encoding(
    *,
    spatial_dim: Dim,
    feat_dim: Dim,
    offset: Optional[Union[int, Tensor]] = None,
    base: Union[int, float] = 1e4,
    dtype: Optional[str] = None,
    device: Optional[str] = None,
) -> Tensor:
    """
    Implements absolute sinusoidal positional encoding.

    Code adopted from :func:`relative_positional_encoding`
    and our TF util :func:`get_positional_encoding`.

    Note that this encoding is stored in a cache so that it is only calculated once
    and then reused, except under eager execution with a dynamic spatial dim,
    where caching would keep the per-batch dim and its attached state alive
    (memory leak), or with a Tensor offset, where the identity-keyed cache
    would never hit for fresh per-step offset tensors, so it is recomputed instead.

    Note that we could extend the implementation later to also buffer it
    even across mini-batches, like the ESPnet implementation does,
    e.g. by storing it in an auxiliary variable and increasing its size when needed.
    But this is not done yet, to keep the code simple.

    :return: tensor of shape [spatial_dim, feat_dim] if spatial_dim != single_step_dim else [feat_dim]
    """
    if not dtype:
        dtype = rf.get_default_float_dtype()
    if not device:
        device = rf.get_default_device()
    cache_key = (spatial_dim, feat_dim, offset, base, dtype, device)
    # Do not cache when, under eager execution, the result would carry a dynamic
    # (e.g. per-batch) spatial dim: the cached value holds that dim strongly, and the
    # dim drags its _extra state (seq masks, dim math caches), which accumulates across
    # steps (memory leak). A Tensor offset is also excluded: the cache keys tensors
    # by identity (and holds them only weakly), so fresh per-step offset tensors
    # would never hit and would only churn entries. Recomputing is cheap.
    # Graph-based backends are unaffected, their cache entries are run-ctx-scoped.
    # single_step_dim results carry no spatial dim and stay cacheable
    # (unless the offset is a Tensor, see above).
    unsafe_eager = rf.is_executing_eagerly() and (
        (spatial_dim != single_step_dim and spatial_dim.dimension is None) or isinstance(offset, Tensor)
    )
    use_cache = not unsafe_eager
    if use_cache:
        cache_entry = _sinusoidal_positional_encoding_cache.get(cache_key)
        if cache_entry is not None:
            return cache_entry

    with rf.control_flow_ctx(None):
        # See also RelativePositionalEncodingLayer, LearnedRelativePositionalEncoding
        if spatial_dim == single_step_dim:
            assert offset is not None
            indices = rf.convert_to_tensor(offset, device=device)  # scalar
        else:
            indices = rf.range_over_dim(spatial_dim, device=device)  # [len]
            if offset is not None:
                indices = indices + offset
        emb = sinusoidal_encoding(indices, base=base, feat_dim=feat_dim, dtype=dtype)
        emb.verify_out_shape(
            {feat_dim} | indices.dims_set | ({spatial_dim} if spatial_dim != single_step_dim else set()),
            allow_missing_implicit_dims=True,
        )
        if use_cache:
            _sinusoidal_positional_encoding_cache.set(cache_key, emb)
        return emb


def sinusoidal_encoding(
    indices: Tensor,
    *,
    feat_dim: Dim,
    base: Union[int, float] = 1e4,
    dtype: Optional[str] = None,
) -> Tensor:
    """

    :param indices: [...], to be encoded
    :param feat_dim:
    :param base: base for the angles
    :param dtype: data type
    :return: tensor of shape [..., feat_dim]
    """
    import math

    if not dtype:
        dtype = rf.get_default_float_dtype()

    device = indices.device
    feat2_dim = feat_dim.div_left(2)
    div_term = rf.exp(
        rf.range_over_dim(feat2_dim, dtype=dtype, device=device) * -(math.log(base) / (feat2_dim.dimension - 1))
    )
    arg_sin = rf.combine_bc(rf.cast(indices, dtype), "*", div_term)
    arg_cos = arg_sin + math.pi / 2.0
    arg, feat_dim_ = rf.concat((arg_sin, feat2_dim), (arg_cos, feat2_dim))
    arg, feat_dim_ = rf.replace_dim(arg, in_dim=feat_dim_, out_dim=feat_dim)
    emb = rf.sin(arg)
    emb.feature_dim = feat_dim
    return emb


_att_dropout_broadcast_shown_warning = False


def _att_dropout_broadcast_default() -> bool:
    from returnn.config import get_global_config
    from returnn.util.basic import BehaviorVersion

    config = get_global_config(raise_exception=False)
    if config:
        opt = config.bool("rf_att_dropout_broadcast", None)
        if opt is not None:
            return opt
        opts = config.bool("rf_dropout_broadcast", None)  # also see :func:`dropout_broadcast_default`
        if opts is not None:
            return opts

    if BehaviorVersion.get() <= 18:
        global _att_dropout_broadcast_shown_warning
        if not _att_dropout_broadcast_shown_warning:
            _att_dropout_broadcast_shown_warning = True
            logging.getLogger("returnn.frontend").warning(
                "Attention dropout uses broadcasting. This is old behavior and likely not what you want."
                " Set config option 'rf_att_dropout_broadcast' to False to disable this,"
                " or switch to a new behavior version >= 19."
                " (This warning is only printed once.)"
            )
        return True  # old default
    return False
