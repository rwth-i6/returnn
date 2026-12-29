"""
Tests for :mod:`returnn.torch.util.sdpa` /
:meth:`returnn.torch.frontend._backend.TorchBackend.scaled_dot_product_attention`.
"""

from __future__ import annotations

import torch
import _setup_test_env  # noqa
import returnn.frontend as rf
from returnn.config import Config, set_global_config
from returnn.tensor import Tensor, Dim


def _run_compare(
    *,
    device: str,
    b: int,
    t_q: int,
    t_k: int,
    h: int,
    d_qk: int,
    d_v: int,
    q_lens: list[int],
    k_lens: list[int],
    is_causal: bool = False,
    dtype: torch.dtype = torch.float32,
    mask_kind: str | None = None,
    att_dropout: float = 0.0,
    att_dropout_broadcast: bool = False,
    train_flag: bool = True,
    modes=("sdpa", "flash_varlen"),
    compare_to_ref: bool = True,
):
    rf.select_backend_torch()
    rf.set_default_device(device)
    dev = torch.device(device)
    torch.manual_seed(42)

    b_dim = Dim(b, name="batch")
    h_dim = Dim(h, name="heads")
    dqk_dim = Dim(d_qk, name="d_qk")
    dv_dim = Dim(d_v, name="d_v")
    q_len_t = Tensor("q_lens", [b_dim], dtype="int32", raw_tensor=torch.tensor(q_lens, dtype=torch.int32))
    k_len_t = Tensor("k_lens", [b_dim], dtype="int32", raw_tensor=torch.tensor(k_lens, dtype=torch.int32))
    q_sp = Dim(q_len_t, name="q_time")
    k_sp = q_sp if (is_causal and q_lens == k_lens and t_q == t_k) else Dim(k_len_t, name="k_time")

    q0 = torch.randn(b, h, t_q, d_qk, device=dev, dtype=dtype)
    k0 = torch.randn(b, h, t_k, d_qk, device=dev, dtype=dtype)
    v0 = torch.randn(b, h, t_k, d_v, device=dev, dtype=dtype)
    g0 = torch.randn(b, h, t_q, d_v, device=dev, dtype=dtype)
    q_valid = (torch.arange(t_q, device=dev)[None, :] < torch.tensor(q_lens, device=dev)[:, None])[:, None, :, None]
    k_valid = (torch.arange(t_k, device=dev)[None, :] < torch.tensor(k_lens, device=dev)[:, None])[:, None, :, None]
    g0_valid = g0 * q_valid

    amask_raw = None
    if mask_kind == "bool":
        amask_raw = torch.rand(b, t_q, t_k, device=dev) > 0.3
        amask_raw[..., 0] = True
    elif mask_kind == "float":
        amask_raw = torch.randn(b, t_q, t_k, device=dev, dtype=dtype) * 0.5

    all_modes = ((False,) if compare_to_ref else ()) + tuple(modes)
    results = {}
    dtype_name = str(dtype).split(".")[-1]
    for mode in all_modes:
        set_global_config(Config({"rf_torch_sdpa": mode, "rf_att_dropout_broadcast": att_dropout_broadcast}))
        rf.init_train_step_run_ctx(train_flag=train_flag)
        q = q0.clone().detach().requires_grad_(True)
        k = k0.clone().detach().requires_grad_(True)
        v = v0.clone().detach().requires_grad_(True)
        q_rf = Tensor("q", [b_dim, h_dim, q_sp, dqk_dim], dtype=dtype_name, raw_tensor=q)
        k_rf = Tensor("k", [b_dim, h_dim, k_sp, dqk_dim], dtype=dtype_name, raw_tensor=k)
        v_rf = Tensor("v", [b_dim, h_dim, k_sp, dv_dim], dtype=dtype_name, raw_tensor=v)
        amask_rf = None
        if amask_raw is not None:
            amask_rf = Tensor(
                "mask",
                [b_dim, q_sp, k_sp],
                dtype="bool" if mask_kind == "bool" else dtype_name,
                raw_tensor=amask_raw,
            )
        out_rf = q_rf._raw_backend.scaled_dot_product_attention(
            q_rf,
            k_rf,
            v_rf,
            attention_mask=amask_rf,
            att_dropout=att_dropout,
            att_dropout_broadcast=att_dropout_broadcast,
            v_feat_dim=dv_dim,
            qk_feat_dim=dqk_dim,
            kv_spatial_dim=k_sp,
            query_spatial_dim=q_sp,
            is_causal=is_causal,
        )
        out = out_rf.copy_transpose([b_dim, h_dim, q_sp, dv_dim]).raw_tensor
        loss = (out * g0_valid).sum()
        loss.backward()
        assert not torch.isnan(out).any(), f"NaN in out for mode={mode}"
        assert not torch.isnan(q.grad).any(), f"NaN in q.grad for mode={mode}"
        assert not torch.isnan(k.grad).any(), f"NaN in k.grad for mode={mode}"
        assert not torch.isnan(v.grad).any(), f"NaN in v.grad for mode={mode}"
        results[mode] = (out.detach() * q_valid, q.grad.detach() * q_valid, k.grad.detach(), v.grad.detach())

    if not compare_to_ref:
        return results

    ref_o, ref_gq, ref_gk, ref_gv = results[False]
    tol = 6e-2 if dtype == torch.bfloat16 else 2e-4
    for mode in modes:
        o, gq, gk, gv = results[mode]
        assert (o - ref_o).abs().max().item() < tol
        assert (gq - ref_gq).abs().max().item() < tol
        assert ((gk - ref_gk) * k_valid).abs().max().item() < tol
        assert ((gv - ref_gv) * k_valid).abs().max().item() < tol
        if (~k_valid).any():
            assert (gk * (~k_valid)).abs().max().item() == 0.0
            assert (gv * (~k_valid)).abs().max().item() == 0.0
    return results


def test_torch_sdpa_bidir_varlen_cpu():
    _run_compare(
        device="cpu",
        b=4,
        t_q=16,
        t_k=16,
        h=4,
        d_qk=16,
        d_v=16,
        q_lens=[16, 11, 5, 1],
        k_lens=[16, 11, 5, 1],
    )


def test_torch_sdpa_cross_att_varlen_cpu():
    _run_compare(
        device="cpu",
        b=4,
        t_q=12,
        t_k=20,
        h=4,
        d_qk=16,
        d_v=24,
        q_lens=[12, 7, 3, 1],
        k_lens=[20, 14, 6, 10],
    )


def test_torch_sdpa_causal_varlen_cpu():
    _run_compare(
        device="cpu",
        b=4,
        t_q=16,
        t_k=16,
        h=4,
        d_qk=16,
        d_v=16,
        q_lens=[16, 10, 5, 2],
        k_lens=[16, 10, 5, 2],
        is_causal=True,
    )


def test_torch_sdpa_explicit_masks_cpu():
    _run_compare(
        device="cpu",
        b=3,
        t_q=10,
        t_k=10,
        h=2,
        d_qk=16,
        d_v=16,
        q_lens=[10, 6, 4],
        k_lens=[10, 6, 4],
        mask_kind="bool",
    )
    _run_compare(
        device="cpu",
        b=3,
        t_q=10,
        t_k=10,
        h=2,
        d_qk=16,
        d_v=16,
        q_lens=[10, 6, 4],
        k_lens=[10, 6, 4],
        mask_kind="float",
    )


def test_torch_sdpa_zero_len_no_nan_cpu():
    res = _run_compare(
        device="cpu",
        b=4,
        t_q=10,
        t_k=10,
        h=2,
        d_qk=16,
        d_v=16,
        q_lens=[10, 6, 4, 0],
        k_lens=[10, 0, 4, 0],
        compare_to_ref=False,
    )
    o_sdpa = res["sdpa"][0]
    assert o_sdpa[1].abs().max().item() == 0.0
    assert o_sdpa[3].abs().max().item() == 0.0


def test_torch_sdpa_dropout_eval_matches_ref_cpu():
    _run_compare(
        device="cpu",
        b=3,
        t_q=12,
        t_k=12,
        h=2,
        d_qk=16,
        d_v=16,
        q_lens=[12, 8, 3],
        k_lens=[12, 8, 3],
        att_dropout=0.2,
        train_flag=False,
    )


def test_torch_sdpa_broadcast_dropout_fallback_cpu():
    # Legacy broadcast dropout must fall back cleanly to generic Backend without error.
    _run_compare(
        device="cpu",
        b=2,
        t_q=8,
        t_k=8,
        h=2,
        d_qk=8,
        d_v=8,
        q_lens=[8, 5],
        k_lens=[8, 5],
        att_dropout=0.1,
        att_dropout_broadcast=True,
        train_flag=True,
        compare_to_ref=False,
    )


def test_torch_sdpa_cuda_bf16_and_fp32():
    if not torch.cuda.is_available():
        return
    for dtype in (torch.bfloat16, torch.float32):
        _run_compare(
            device="cuda",
            b=6,
            t_q=32,
            t_k=32,
            h=8,
            d_qk=64,
            d_v=64,
            q_lens=[32, 21, 9, 32, 15, 1],
            k_lens=[32, 21, 9, 32, 15, 1],
            dtype=dtype,
        )
        _run_compare(
            device="cuda",
            b=4,
            t_q=32,
            t_k=32,
            h=4,
            d_qk=64,
            d_v=64,
            q_lens=[32, 18, 7, 32],
            k_lens=[32, 18, 7, 32],
            is_causal=True,
            dtype=dtype,
        )
    _run_compare(
        device="cuda",
        b=4,
        t_q=16,
        t_k=16,
        h=4,
        d_qk=64,
        d_v=64,
        q_lens=[16, 8, 4, 0],
        k_lens=[16, 0, 4, 0],
        dtype=torch.bfloat16,
        compare_to_ref=False,
    )


if __name__ == "__main__":
    for _name in sorted(globals()):
        if _name.startswith("test_"):
            print("RUN", _name)
            globals()[_name]()
    print("ALL TESTS PASSED")
