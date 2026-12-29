"""
PyTorch fused scaled dot-product attention (SDPA) helpers for unpacked RF tensors.

Dispatches :meth:`returnn.torch.frontend._backend.TorchBackend.scaled_dot_product_attention`
to either:
- direct ``aten::_flash_attention_forward`` / ``_backward`` varlen kernels on CUDA fp16/bf16
  (unpad valid tokens -> FlashAttention varlen -> repad, zero compute on padding), or
- :func:`torch.nn.functional.scaled_dot_product_attention` (cuDNN / mem-efficient / math SDPA)
  for fp32, CPU, explicit ``attention_mask``, or static-traceable capture.
"""

from __future__ import annotations

__all__ = ["sdpa_enabled_mode", "scaled_dot_product_attention"]

from collections import OrderedDict
from typing import Optional, Tuple, List
import weakref
import torch
import torch.nn.functional as F

from returnn.tensor import Tensor, Dim
import returnn.frontend as rf


_flash_varlen_fn = None
_flash_varlen_broken = False

# Bounded per-tensor cache for varlen unpad metadata (cu_seqlens, flat_idx, max_len, total).
# Keyed by (id(lens_tensor), T, device);
# entries verify weakref identity and tensor version to prevent stale hits.
_VARLEN_CACHE_MAX = 32
_varlen_cache: "OrderedDict[Tuple[int, int, str], Tuple[weakref.ref, int, torch.Tensor, Optional[torch.Tensor], int, int]]" = OrderedDict()


def sdpa_enabled_mode() -> Optional[str]:
    """
    Resolve the configured ``rf_torch_sdpa`` mode.

    Supported config values:
    - ``True`` (default) or ``"auto"`` or ``"flash_varlen"``:
      prefer FlashAttention varlen on CUDA fp16/bf16, fall back to ``F.scaled_dot_product_attention``.
    - ``"sdpa"``: always use ``F.scaled_dot_product_attention`` (skip FlashAttention varlen).
    - ``False`` or ``"off"``: disabled (caller falls back to generic ``Backend.scaled_dot_product_attention``).
    """
    from returnn.config import get_global_config

    config = get_global_config(return_empty_if_none=True)
    val = config.typed_value("rf_torch_sdpa", True)
    if val is False or val == "off" or val == "none":
        return None
    if val is True or val == "auto":
        return "auto"
    if val == "flash_varlen":
        return "flash_varlen"
    if val == "sdpa":
        return "sdpa"
    raise ValueError(f"invalid rf_torch_sdpa value {val!r}; expected bool, 'auto', 'flash_varlen', 'sdpa', or 'off'")


def _get_flash_varlen_fn():
    """
    Autograd wrapper around ``torch.ops.aten._flash_attention_forward`` and ``_backward``.
    """
    global _flash_varlen_fn
    if _flash_varlen_fn is not None:
        return _flash_varlen_fn

    # noinspection PyAbstractClass
    class _FlashVarlenAttention(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v, cu_q, cu_k, max_q, max_k, dropout_p, is_causal, scale):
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


def _varlen_layout_from_cpu_lens(
    lens_cpu: torch.Tensor,
    seq_len: int,
    device: torch.device,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], int, int]:
    """
    Build (and cache) ``(cu_seqlens_i32, flat_idx_i64_or_None, max_len, total_tokens)``
    on ``device`` from a 1-D CPU length tensor without any GPU-to-CPU synchronization.

    ``flat_idx`` is ``None`` when ``total_tokens == B * seq_len`` (no padding in the batch).
    """
    key = (id(lens_cpu), seq_len, str(device))
    ver = lens_cpu._version
    hit = _varlen_cache.get(key)
    if hit is not None:
        ref, cached_ver, cu_gpu, flat_idx, max_len, total = hit
        if ref() is lens_cpu and cached_ver == ver:
            _varlen_cache.move_to_end(key)
            return cu_gpu, flat_idx, max_len, total

    b = int(lens_cpu.shape[0])
    lens_i32 = lens_cpu.to(dtype=torch.int32).clamp(min=0, max=seq_len)
    max_len = int(lens_i32.max().item()) if b > 0 else 0
    cu_cpu = torch.zeros(b + 1, dtype=torch.int32)
    if b > 0:
        torch.cumsum(lens_i32, dim=0, out=cu_cpu[1:])
    total = int(cu_cpu[-1].item())
    cu_gpu = cu_cpu.to(device=device, non_blocking=True)

    if total == 0 or total == b * seq_len:
        flat_idx = None
    else:
        pos = torch.arange(total, device=device, dtype=torch.int32)
        seq = torch.searchsorted(cu_gpu[1:], pos, right=True)
        flat_idx = seq.long() * seq_len + (pos - cu_gpu[seq]).long()

    _varlen_cache[key] = (weakref.ref(lens_cpu), ver, cu_gpu, flat_idx, max_len, total)
    while len(_varlen_cache) > _VARLEN_CACHE_MAX:
        _varlen_cache.popitem(last=False)
    return cu_gpu, flat_idx, max_len, total


def _harmonize_dtypes(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dtype = torch.promote_types(torch.promote_types(q.dtype, k.dtype), v.dtype)
    if q.dtype != dtype:
        q = q.to(dtype)
    if k.dtype != dtype:
        k = k.to(dtype)
    if v.dtype != dtype:
        v = v.to(dtype)
    return q, k, v


def _try_flash_varlen(
    *,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    batch_dims: List[Dim],
    query_spatial_dim: Dim,
    kv_spatial_dim: Dim,
    qk_feat_dim: Dim,
    v_feat_dim: Dim,
    dropout_p: float,
    is_causal: bool,
    scale: float,
    force: bool = False,
) -> Optional[Tensor]:
    """
    Attempt direct FlashAttention varlen on unpacked CUDA fp16/bf16 tensors.

    Unpads valid tokens along ``(seq_batch_dim, spatial_dim)``,
    runs ``aten::_flash_attention_forward``,
    and scatters back to the padded layout.
    Returns ``None`` if not applicable (caller falls back to ``F.scaled_dot_product_attention``).
    """
    global _flash_varlen_broken

    if _flash_varlen_broken or rf.is_static_traceable():
        return None
    if query.raw_tensor.device.type != "cuda":
        return None
    if not hasattr(torch.ops.aten, "_flash_attention_forward"):
        _flash_varlen_broken = True
        return None
    if qk_feat_dim.dimension is None or v_feat_dim.dimension is None:
        return None
    if qk_feat_dim.dimension != v_feat_dim.dimension or qk_feat_dim.dimension > 256:
        return None

    # Determine effective dtype under CUDA autocast.
    q_dtype = query.raw_tensor.dtype
    k_dtype = key.raw_tensor.dtype
    v_dtype = value.raw_tensor.dtype
    eff_dtype = torch.promote_types(torch.promote_types(q_dtype, k_dtype), v_dtype)
    if (
        eff_dtype not in (torch.float16, torch.bfloat16)
        and hasattr(torch, "get_autocast_dtype")
        and torch.is_autocast_enabled("cuda")
    ):
        amp_dtype = torch.get_autocast_dtype("cuda")
        if amp_dtype in (torch.float16, torch.bfloat16):
            eff_dtype = amp_dtype
    if eff_dtype not in (torch.float16, torch.bfloat16):
        return None

    # Identify a single sequence batch dim governing dynamic lengths (if any).
    q_dyn = query_spatial_dim.dyn_size_ext
    k_dyn = kv_spatial_dim.dyn_size_ext
    seq_batch_dim: Optional[Dim] = None
    for dyn in (q_dyn, k_dyn):
        if dyn is None:
            continue
        if len(dyn.dims) != 1 or dyn.dims[0] not in batch_dims:
            return None
        if seq_batch_dim is None:
            seq_batch_dim = dyn.dims[0]
        elif seq_batch_dim != dyn.dims[0]:
            return None
        if dyn.raw_tensor is None or dyn.raw_tensor.device.type != "cpu":
            return None

    if seq_batch_dim is None:
        if not batch_dims:
            return None
        seq_batch_dim = batch_dims[0]
    other_batch_dims = [d for d in batch_dims if d != seq_batch_dim]

    # Materialize [B, T, *other_batch_dims, D] views (broadcasting missing batch dims if needed).
    q_dims = [seq_batch_dim, query_spatial_dim] + other_batch_dims + [qk_feat_dim]
    k_dims = [seq_batch_dim, kv_spatial_dim] + other_batch_dims + [qk_feat_dim]
    v_dims = [seq_batch_dim, kv_spatial_dim] + other_batch_dims + [v_feat_dim]
    q_raw = query.copy_compatible_to_dims_raw(q_dims)
    k_raw = key.copy_compatible_to_dims_raw(k_dims)
    v_raw = value.copy_compatible_to_dims_raw(v_dims)

    b_size = max(q_raw.shape[0], k_raw.shape[0], v_raw.shape[0])
    t_q = q_raw.shape[1]
    t_k = k_raw.shape[1]
    other_shape = [
        max(q_raw.shape[2 + i], k_raw.shape[2 + i], v_raw.shape[2 + i]) for i in range(len(other_batch_dims))
    ]
    h_eff = 1
    for s in other_shape:
        h_eff *= s
    d_head = qk_feat_dim.dimension

    q_raw = q_raw.expand(b_size, t_q, *other_shape, d_head).reshape(b_size, t_q, h_eff, d_head)
    k_raw = k_raw.expand(b_size, t_k, *other_shape, d_head).reshape(b_size, t_k, h_eff, d_head)
    v_raw = v_raw.expand(b_size, t_k, *other_shape, d_head).reshape(b_size, t_k, h_eff, d_head)
    if q_raw.dtype != eff_dtype:
        q_raw = q_raw.to(eff_dtype)
    if k_raw.dtype != eff_dtype:
        k_raw = k_raw.to(eff_dtype)
    if v_raw.dtype != eff_dtype:
        v_raw = v_raw.to(eff_dtype)

    device = q_raw.device

    # Resolve CPU length vectors; guard against zero-key sequences (avoid flash lse=-inf -> NaN in backward).
    if k_dyn is not None:
        k_lens_cpu = k_dyn.raw_tensor
    else:
        k_lens_cpu = torch.full((b_size,), t_k, dtype=torch.int32)
    if q_dyn is not None:
        q_lens_cpu = q_dyn.raw_tensor
    else:
        q_lens_cpu = torch.full((b_size,), t_q, dtype=torch.int32)

    if is_causal and (t_q != t_k or not torch.equal(q_lens_cpu.to(torch.int32), k_lens_cpu.to(torch.int32))):
        return None

    # Sequences with zero keys must emit zero output and never enter flash backward.
    has_zero_k = bool((k_lens_cpu <= 0).any().item()) if b_size > 0 else False
    if has_zero_k:
        eff_q_lens_cpu = torch.where(k_lens_cpu > 0, q_lens_cpu, torch.zeros_like(q_lens_cpu))
    else:
        eff_q_lens_cpu = q_lens_cpu

    cu_q, flat_q, max_q, total_q = _varlen_layout_from_cpu_lens(eff_q_lens_cpu, t_q, device)
    if eff_q_lens_cpu is k_lens_cpu and t_q == t_k:
        cu_k, flat_k, max_k, total_k = cu_q, flat_q, max_q, total_q
    else:
        cu_k, flat_k, max_k, total_k = _varlen_layout_from_cpu_lens(k_lens_cpu, t_k, device)

    # In auto mode, skip unpad/repad gather-scatter overhead for short, lightly-padded batches
    # where F.scaled_dot_product_attention is already faster.
    if not force and (flat_q is not None or flat_k is not None) and b_size > 0 and t_k > 0:
        pad_frac = 1.0 - (total_k / float(b_size * t_k))
        if max_k <= 192 and pad_frac < 0.15:
            return None

    out_dims = [seq_batch_dim, query_spatial_dim] + other_batch_dims + [v_feat_dim]
    if total_q == 0 or total_k == 0 or max_q == 0 or max_k == 0:
        out_raw = torch.zeros((b_size, t_q, *other_shape, d_head), dtype=eff_dtype, device=device)
        out = Tensor("scaled_dot_product_attention", dims=out_dims, dtype=rf.get_backend().get_dtype_name_raw(out_raw))
        out.raw_tensor = out_raw
        if value.feature_dim in out.dims:
            out.feature_dim = value.feature_dim
        return out

    # Unpad to [total, H, D] with contiguous last dim.
    if flat_q is None:
        q_u = q_raw.reshape(b_size * t_q, h_eff, d_head).contiguous()
    else:
        q_u = q_raw.reshape(b_size * t_q, h_eff, d_head).index_select(0, flat_q).contiguous()

    if flat_k is None:
        k_u = k_raw.reshape(b_size * t_k, h_eff, d_head).contiguous()
        v_u = v_raw.reshape(b_size * t_k, h_eff, d_head).contiguous()
    else:
        k_u = k_raw.reshape(b_size * t_k, h_eff, d_head).index_select(0, flat_k).contiguous()
        v_u = v_raw.reshape(b_size * t_k, h_eff, d_head).index_select(0, flat_k).contiguous()

    try:
        out_u = _get_flash_varlen_fn()(q_u, k_u, v_u, cu_q, cu_k, max_q, max_k, dropout_p, is_causal, scale)
    except (RuntimeError, TypeError, NotImplementedError):
        _flash_varlen_broken = True
        return None

    if flat_q is None:
        out_raw = out_u.reshape(b_size, t_q, *other_shape, d_head)
    else:
        out_flat = torch.zeros((b_size * t_q, h_eff, d_head), dtype=out_u.dtype, device=device)
        out_flat = out_flat.index_copy(0, flat_q, out_u)
        out_raw = out_flat.reshape(b_size, t_q, *other_shape, d_head)

    out = Tensor(
        "scaled_dot_product_attention",
        dims=out_dims,
        dtype=query._raw_backend.get_dtype_name_raw(out_raw),
    )
    out.raw_tensor = out_raw
    if value.feature_dim in out.dims:
        out.feature_dim = value.feature_dim
    return out


def scaled_dot_product_attention(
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
) -> Optional[Tensor]:
    """
    Fused PyTorch SDPA for unpacked RF tensors.

    Returns ``None`` if the call should fall back to generic ``Backend.scaled_dot_product_attention``.
    """
    mode = sdpa_enabled_mode()
    if mode is None:
        return None

    # Let generic Backend raise the standard errors for unsupported causal combinations.
    if is_causal and (attention_mask is not None or query_spatial_dim not in query.dims_set):
        return None
    if query_spatial_dim not in query.dims_set:
        return None
    if query.raw_tensor.is_complex() or key.raw_tensor.is_complex() or value.raw_tensor.is_complex():
        return None

    # Resolve dropout probability; legacy broadcast dropout has different mask semantics.
    if att_dropout:
        if att_dropout_broadcast:
            return None
        train_flag = rf.get_run_ctx().is_train_flag_enabled(func=rf.dropout)
        if not isinstance(train_flag, bool):
            return None
        dropout_p = float(att_dropout) if train_flag else 0.0
    else:
        dropout_p = 0.0

    scale_val = float(qk_feat_dim.dimension**-0.5) if scale is None else float(scale)

    # Collect ordered union of batch/head dims across query, key, value, and attention_mask.
    excluded = {query_spatial_dim, kv_spatial_dim, qk_feat_dim, v_feat_dim}
    batch_dims: List[Dim] = []
    sources = [query, key, value] + ([attention_mask] if attention_mask is not None else [])
    for src in sources:
        for d in src.dims:
            if d not in excluded and d not in batch_dims:
                batch_dims.append(d)

    # Fast path: unpad -> FlashAttention varlen -> repad on CUDA fp16/bf16.
    if mode in ("auto", "flash_varlen") and attention_mask is None:
        out = _try_flash_varlen(
            query=query,
            key=key,
            value=value,
            batch_dims=batch_dims,
            query_spatial_dim=query_spatial_dim,
            kv_spatial_dim=kv_spatial_dim,
            qk_feat_dim=qk_feat_dim,
            v_feat_dim=v_feat_dim,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale_val,
            force=(mode == "flash_varlen"),
        )
        if out is not None:
            return out

    # General fused path: torch.nn.functional.scaled_dot_product_attention (PyTorch >= 2.0).
    if not hasattr(F, "scaled_dot_product_attention"):
        return None
    # Layout: [*batch_dims, T, D] (expanded to matching batch dims so SDPA backends accept them).
    q_raw = query.copy_compatible_to_dims_raw(batch_dims + [query_spatial_dim, qk_feat_dim])
    k_raw = key.copy_compatible_to_dims_raw(batch_dims + [kv_spatial_dim, qk_feat_dim])
    v_raw = value.copy_compatible_to_dims_raw(batch_dims + [kv_spatial_dim, v_feat_dim])

    q_raw, k_raw, v_raw = _harmonize_dtypes(q_raw, k_raw, v_raw)
    device = q_raw.device

    batch_shape = [max(q_raw.shape[i], k_raw.shape[i], v_raw.shape[i]) for i in range(len(batch_dims))]
    if attention_mask is not None:
        mask_raw_init = attention_mask.copy_compatible_to_dims_raw(batch_dims + [query_spatial_dim, kv_spatial_dim])
        batch_shape = [max(batch_shape[i], mask_raw_init.shape[i]) for i in range(len(batch_dims))]
    else:
        mask_raw_init = None

    t_q = q_raw.shape[-2]
    t_k = k_raw.shape[-2]
    d_qk = q_raw.shape[-1]
    d_v = v_raw.shape[-1]

    q_exp = q_raw.expand(*batch_shape, t_q, d_qk)
    k_exp = k_raw.expand(*batch_shape, t_k, d_qk)
    v_exp = v_raw.expand(*batch_shape, t_k, d_v)

    # Reshape to 4-D [B_outer, H_inner, T, D] for SDPA (keeps mask compact when only batch_dims[0] varies).
    if len(batch_shape) == 0:
        b_outer, h_inner = 1, 1
    elif len(batch_shape) == 1:
        b_outer, h_inner = batch_shape[0], 1
    else:
        b_outer = batch_shape[0]
        h_inner = 1
        for s in batch_shape[1:]:
            h_inner *= s

    q_4d = q_exp.reshape(b_outer, h_inner, t_q, d_qk)
    k_4d = k_exp.reshape(b_outer, h_inner, t_k, d_qk)
    v_4d = v_exp.reshape(b_outer, h_inner, t_k, d_v)

    def _to_4d_mask(t: torch.Tensor) -> torch.Tensor:
        # t has shape [*batch_shape_bc, t_q_bc, t_k_bc];
        # keep singleton dims where possible for broadcast-friendly SDPA.
        if len(batch_shape) == 0:
            return t.reshape(1, 1, t.shape[-2], t.shape[-1])
        if len(batch_shape) == 1:
            return t.reshape(t.shape[0], 1, t.shape[-2], t.shape[-1])
        inner = 1
        for s in t.shape[1:-2]:
            inner *= s
        if inner == 1:
            return t.reshape(t.shape[0], 1, t.shape[-2], t.shape[-1])
        return t.expand(*batch_shape, t.shape[-2], t.shape[-1]).reshape(b_outer, h_inner, t.shape[-2], t.shape[-1])

    # Build key-padding mask from kv_spatial_dim.dyn_size_ext (if dynamic).
    kv_valid_4d: Optional[torch.Tensor] = None
    if kv_spatial_dim.dyn_size_ext is not None:
        kv_lens = kv_spatial_dim.dyn_size_ext.copy_compatible_to_dims_raw(batch_dims + [query_spatial_dim])
        kv_lens = kv_lens.to(device=device)
        kv_pos = torch.arange(t_k, device=device, dtype=kv_lens.dtype)
        kv_valid = kv_pos < kv_lens.unsqueeze(-1)  # [*batch_bc, t_q_bc, t_k]
        kv_valid_4d = _to_4d_mask(kv_valid)

    q_valid_4d: Optional[torch.Tensor] = None
    if query_spatial_dim.dyn_size_ext is not None:
        q_lens = query_spatial_dim.dyn_size_ext.copy_compatible_to_dims_raw(batch_dims)
        q_lens = q_lens.to(device=device)
        q_pos = torch.arange(t_q, device=device, dtype=q_lens.dtype)
        q_valid = q_pos < q_lens.unsqueeze(-1)  # [*batch_bc, t_q]
        q_valid_4d = _to_4d_mask(q_valid.unsqueeze(-1))  # [b_bc, h_bc, t_q, 1]

    # Causal attention: if query and kv share identical lengths,
    # native is_causal=True (no attn_mask) is exact for every valid query i < L_b
    # (since j <= i < L_b is never padded), and zeroing padded queries blocks backward grad leakage.
    sdpa_is_causal = False
    attn_mask_4d: Optional[torch.Tensor] = None
    all_masked_rows: Optional[torch.Tensor] = None

    if is_causal:
        same_lens = t_q == t_k and (
            (kv_spatial_dim.dyn_size_ext is None and query_spatial_dim.dyn_size_ext is None)
            or (
                kv_spatial_dim.dyn_size_ext is not None
                and query_spatial_dim.dyn_size_ext is not None
                and kv_spatial_dim.dyn_size_ext.dims == query_spatial_dim.dyn_size_ext.dims
                and kv_spatial_dim.dyn_size_ext.raw_tensor is query_spatial_dim.dyn_size_ext.raw_tensor
            )
        )
        if same_lens:
            sdpa_is_causal = True
        else:
            causal_2d = torch.tril(torch.ones((t_q, t_k), dtype=torch.bool, device=device)).reshape(1, 1, t_q, t_k)
            bool_mask = causal_2d if kv_valid_4d is None else (causal_2d & kv_valid_4d)
            all_masked_rows = ~bool_mask.any(dim=-1, keepdim=True)
            if t_k > 0:
                safe_col0 = torch.zeros_like(bool_mask)
                safe_col0[..., 0] = True
                bool_mask = torch.where(all_masked_rows, safe_col0, bool_mask)
            attn_mask_4d = bool_mask
    else:
        if mask_raw_init is not None:
            user_mask_4d = _to_4d_mask(mask_raw_init.to(device=device))
            if user_mask_4d.dtype == torch.bool:
                bool_mask = user_mask_4d if kv_valid_4d is None else (user_mask_4d & kv_valid_4d)
                all_masked_rows = ~bool_mask.any(dim=-1, keepdim=True)
                if t_k > 0:
                    safe_col0 = torch.zeros_like(bool_mask)
                    safe_col0[..., 0] = True
                    bool_mask = torch.where(all_masked_rows, safe_col0, bool_mask)
                attn_mask_4d = bool_mask
            else:
                # Additive float mask.
                eff_dtype = (
                    torch.get_autocast_dtype("cuda")
                    if device.type == "cuda"
                    and torch.is_autocast_enabled("cuda")
                    and hasattr(torch, "get_autocast_dtype")
                    else q_4d.dtype
                )
                float_mask = user_mask_4d.to(dtype=eff_dtype)
                if kv_valid_4d is not None:
                    all_masked_rows = ~kv_valid_4d.any(dim=-1, keepdim=True)
                    safe_kv = kv_valid_4d
                    if t_k > 0:
                        safe_col0 = torch.zeros_like(safe_kv)
                        safe_col0[..., 0] = True
                        safe_kv = torch.where(all_masked_rows, safe_col0, safe_kv)
                    float_mask = float_mask.masked_fill(~safe_kv, float("-inf"))
                attn_mask_4d = float_mask
        elif kv_valid_4d is not None:
            all_masked_rows = ~kv_valid_4d.any(dim=-1, keepdim=True)
            bool_mask = kv_valid_4d
            if t_k > 0:
                safe_col0 = torch.zeros_like(bool_mask)
                safe_col0[..., 0] = True
                bool_mask = torch.where(all_masked_rows, safe_col0, bool_mask)
            attn_mask_4d = bool_mask

    if t_k == 0 or t_q == 0:
        out_4d = torch.zeros((b_outer, h_inner, t_q, d_v), dtype=q_4d.dtype, device=device)
    else:
        out_4d = F.scaled_dot_product_attention(
            q_4d,
            k_4d,
            v_4d,
            attn_mask=attn_mask_4d,
            dropout_p=dropout_p,
            is_causal=sdpa_is_causal,
            scale=scale_val,
        )
        if all_masked_rows is not None:
            out_4d = torch.where(all_masked_rows, torch.zeros_like(out_4d), out_4d)
        if q_valid_4d is not None and (sdpa_is_causal or kv_valid_4d is not None):
            out_4d = torch.where(q_valid_4d, out_4d, torch.zeros_like(out_4d))

    out_raw = out_4d.reshape(*batch_shape, t_q, d_v)
    out = Tensor(
        "scaled_dot_product_attention",
        dims=batch_dims + [query_spatial_dim, v_feat_dim],
        dtype=query._raw_backend.get_dtype_name_raw(out_raw),
    )
    out.raw_tensor = out_raw
    if value.feature_dim in out.dims:
        out.feature_dim = value.feature_dim
    return out
