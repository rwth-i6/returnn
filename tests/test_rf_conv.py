"""
RETURNN frontend (returnn.frontend) tests
"""

from __future__ import annotations
from typing import Optional, Tuple
import numpy
import _setup_test_env  # noqa
import returnn.frontend as rf
from returnn.tensor import Tensor, Dim, TensorDict, batch_dim
from rf_utils import run_model


def test_conv1d():
    time_dim = Dim(Tensor("time", [batch_dim], dtype="int32"))
    in_dim = Dim(7, name="in")
    out_dim = Dim(13, name="out")
    extern_data = TensorDict(
        {
            "data": Tensor("data", [batch_dim, time_dim, in_dim], dtype="float32"),
        }
    )

    class _Net(rf.Module):
        def __init__(self):
            super().__init__()
            # Use some downsampling + valid padding to test dim tag math.
            self.conv = rf.Conv1d(in_dim, out_dim, 4, strides=3, padding="valid")

        def __call__(self, x: rf.Tensor) -> Tuple[Tensor, Dim]:
            return self.conv(x, in_spatial_dim=time_dim)

    # noinspection PyShadowingNames
    def _forward_step(*, model: _Net, extern_data: TensorDict):
        out, dim = model(extern_data["data"])
        out.mark_as_default_output(shape=(batch_dim, dim, out_dim))

    run_model(extern_data, lambda *, epoch, step: _Net(), _forward_step, test_single_batch_entry=True)


def test_functional_conv1d_same_padding():
    time_dim = Dim(Tensor("time", [batch_dim], dtype="int32"))
    in_dim = Dim(7, name="in")
    out_dim = Dim(13, name="out")
    extern_data = TensorDict(
        {
            "data": Tensor("data", [batch_dim, time_dim, in_dim], dtype="float32"),
        }
    )

    class _Net(rf.Module):
        def __call__(self, x: rf.Tensor) -> Tuple[Tensor, Dim]:
            filter_size = Dim(4, name="filter_size")
            filters = rf.ones((filter_size, in_dim, out_dim), dtype=x.dtype)
            y, (out_spatial_dim,) = rf.conv(
                x,
                filter=filters,
                in_dim=in_dim,
                out_dim=out_dim,
                in_spatial_dims=[time_dim],
                filter_size=[filter_size],
                strides=1,
                padding="same",
            )
            return y, out_spatial_dim

    # noinspection PyShadowingNames
    def _forward_step(*, model: _Net, extern_data: TensorDict):
        out, dim = model(extern_data["data"])
        out.mark_as_default_output(shape=(batch_dim, dim, out_dim))

    run_model(extern_data, lambda *, epoch, step: _Net(), _forward_step, test_single_batch_entry=True)


def test_conv1d_same_padding():
    time_dim = Dim(Tensor("time", [batch_dim], dtype="int32"))
    in_dim = Dim(7, name="in")
    out_dim = Dim(13, name="out")
    extern_data = TensorDict(
        {
            "data": Tensor("data", [batch_dim, time_dim, in_dim], dtype="float32"),
        }
    )

    class _Net(rf.Module):
        def __init__(self):
            super().__init__()
            self.conv = rf.Conv1d(in_dim, out_dim, 4, padding="same")

        def __call__(self, x: rf.Tensor) -> Tuple[Tensor, Dim]:
            return self.conv(x, in_spatial_dim=time_dim)

    # noinspection PyShadowingNames
    def _forward_step(*, model: _Net, extern_data: TensorDict):
        out, dim = model(extern_data["data"])
        out.mark_as_default_output(shape=(batch_dim, dim, out_dim))

    run_model(extern_data, lambda *, epoch, step: _Net(), _forward_step, test_single_batch_entry=True)


def test_functional_conv1d_stride_same_padding():
    time_dim = Dim(Tensor("time", [batch_dim], dtype="int32"))
    in_dim = Dim(1, name="in")
    out_dim = Dim(1, name="out")
    extern_data = TensorDict(
        {
            "data": Tensor("data", [batch_dim, time_dim, in_dim], dtype="float32"),
        }
    )

    class _Net(rf.Module):
        def __call__(self, x: rf.Tensor) -> Tuple[Tensor, Dim]:
            x = rf.ones(x.dims, dtype=x.dtype)
            filter_size = Dim(4, name="filter_size")
            filters = rf.ones((filter_size, in_dim, out_dim), dtype=x.dtype)
            y, (out_spatial_dim,) = rf.conv(
                x,
                filter=filters,
                in_dim=in_dim,
                out_dim=out_dim,
                in_spatial_dims=[time_dim],
                filter_size=[filter_size],
                strides=3,
                padding="same",
            )
            return y, out_spatial_dim

    # noinspection PyShadowingNames
    def _forward_step(*, model: _Net, extern_data: TensorDict):
        out, dim = model(extern_data["data"])
        out.mark_as_default_output(shape=(batch_dim, dim, out_dim))

    for t in [7, 8, 9]:
        run_model(
            extern_data,
            lambda *, epoch, step: _Net(),
            _forward_step,
            dyn_dim_max_sizes={time_dim: t},
            test_single_batch_entry=True,
        )


def test_conv1d_stride_same_padding():
    time_dim = Dim(Tensor("time", [batch_dim], dtype="int32"))
    in_dim = Dim(7, name="in")
    out_dim = Dim(13, name="out")
    extern_data = TensorDict(
        {
            "data": Tensor("data", [batch_dim, time_dim, in_dim], dtype="float32"),
        }
    )

    class _Net(rf.Module):
        def __init__(self):
            super().__init__()
            self.conv = rf.Conv1d(in_dim, out_dim, 4, strides=3, padding="same")

        def __call__(self, x: rf.Tensor) -> Tuple[Tensor, Dim]:
            return self.conv(x, in_spatial_dim=time_dim)

    # noinspection PyShadowingNames
    def _forward_step(*, model: _Net, extern_data: TensorDict):
        out, dim = model(extern_data["data"])
        out.mark_as_default_output(shape=(batch_dim, dim, out_dim))

    for t in [7, 9]:
        run_model(
            extern_data,
            lambda *, epoch, step: _Net(),
            _forward_step,
            dyn_dim_max_sizes={time_dim: t},
            test_single_batch_entry=True,
        )


def test_conv1d_same_out():
    time_dim = Dim(Tensor("time", [batch_dim], dtype="int32"))
    in_dim = Dim(7, name="in")
    extern_data = TensorDict(
        {
            "data": Tensor("data", [batch_dim, time_dim, in_dim], dtype="float32"),
        }
    )

    class _Net(rf.Module):
        def __init__(self):
            super().__init__()
            self.conv = rf.Conv1d(in_dim, in_dim, 4, padding="same")

        def __call__(self, x: rf.Tensor) -> Tensor:
            x, _ = self.conv(x, in_spatial_dim=time_dim)
            return x

    # noinspection PyShadowingNames
    def _forward_step(*, model: _Net, extern_data: TensorDict):
        out = model(extern_data["data"])
        out.mark_as_default_output(shape=(batch_dim, time_dim, in_dim))

    run_model(extern_data, lambda *, epoch, step: _Net(), _forward_step, test_single_batch_entry=True)


def test_conv1d_depthwise():
    time_dim = Dim(Tensor("time", [batch_dim], dtype="int32"))
    in_dim = Dim(7, name="in")
    out_dim = Dim(7 * 3, name="out")
    extern_data = TensorDict(
        {
            "data": Tensor("data", [batch_dim, time_dim, in_dim], dtype="float32"),
        }
    )

    class _Net(rf.Module):
        def __init__(self):
            super().__init__()
            # Use some downsampling + valid padding to test dim tag math.
            self.conv = rf.Conv1d(
                in_dim,
                out_dim,
                4,
                groups=in_dim.dimension,
                padding="valid",
            )

        def __call__(self, x: rf.Tensor) -> Tuple[Tensor, Dim]:
            x, dim = self.conv(x, in_spatial_dim=time_dim)
            return x, dim

    # noinspection PyShadowingNames
    def _forward_step(*, model: _Net, extern_data: TensorDict):
        out, spatial_dim = model(extern_data["data"])
        out.mark_as_default_output(shape=(batch_dim, spatial_dim, out_dim))

    run_model(extern_data, lambda *, epoch, step: _Net(), _forward_step, test_single_batch_entry=True)


def test_conv1d_depthwise_cuda_triton_path():
    """on CUDA the depthwise conv runs through the Triton kernel in the (batch, time, feat) layout, values as torch"""
    import unittest
    from unittest import mock
    import torch

    if not torch.cuda.is_available():
        raise unittest.SkipTest("needs CUDA")
    if torch.__version__ < (2, 4):
        raise unittest.SkipTest("the Triton path needs torch >= 2.4")
    try:
        import triton  # noqa
    except ImportError as exc:
        raise unittest.SkipTest(f"triton not available ({exc})")
    rf.select_backend_torch()
    batch, time, feat = Dim(2, name="batch"), Dim(23, name="time"), Dim(6, name="feat")
    gen = torch.Generator().manual_seed(5)
    for filter_size, padding in [(4, "same"), (5, "same"), (5, "valid")]:
        with rf.set_default_device_ctx("cuda"):
            rf.set_random_seed(3)
            conv = rf.Conv1d(feat, feat, filter_size=filter_size, groups=feat.dimension, padding=padding)
        x = Tensor("x", dims=[batch, time, feat], dtype="float32")
        x.raw_tensor = torch.randn(2, 23, 6, generator=gen).cuda()
        ref = torch.nn.functional.conv1d(
            x.raw_tensor.transpose(1, 2), conv.filter.raw_tensor, conv.bias.raw_tensor, padding=padding, groups=6
        ).transpose(1, 2)
        with mock.patch.object(torch.nn.functional, "conv1d", side_effect=AssertionError("torch conv1d fallback")):
            out, out_time = conv(x, in_spatial_dim=time)
        assert out.dims == (batch, out_time, feat), (filter_size, padding, out.dims)
        torch.testing.assert_close(out.raw_tensor, ref, rtol=1e-5, atol=1e-5)
    with rf.set_default_device_ctx("cuda"):
        conv = rf.Conv1d(feat, feat, filter_size=2, groups=feat.dimension, padding="same")
    with torch.no_grad():
        conv.filter.raw_tensor.copy_(torch.tensor([1.003, -1.0]).expand(6, 1, 2))
        conv.bias.raw_tensor.zero_()
    for dtype in ("float32", "bfloat16"):
        x_amp = Tensor("x", dims=[batch, time, feat], dtype=dtype)
        x_amp.raw_tensor = torch.ones(2, 23, 6).to("cuda", getattr(torch, dtype))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ref = torch.nn.functional.conv1d(
                x_amp.raw_tensor.transpose(1, 2), conv.filter.raw_tensor, conv.bias.raw_tensor, padding="same", groups=6
            ).transpose(1, 2)
            with mock.patch.object(torch.nn.functional, "conv1d", side_effect=AssertionError("torch conv1d fallback")):
                out, _ = conv(x_amp, in_spatial_dim=time)
        assert out.raw_tensor.dtype == ref.dtype == torch.bfloat16, (dtype, out.raw_tensor.dtype)
        assert float(out.raw_tensor[0, 0, 0]) == 0.0, "the autocast path rounds the filter to bfloat16"
        torch.testing.assert_close(out.raw_tensor, ref, rtol=0, atol=0)
    x_half = Tensor("x", dims=[batch, time, feat], dtype="bfloat16")
    x_half.raw_tensor = torch.ones(2, 23, 6, dtype=torch.bfloat16, device="cuda")
    x_float = Tensor("x", dims=[batch, time, feat], dtype="float32")
    x_float.raw_tensor = torch.ones(2, 23, 6, device="cuda")
    for mixed, amp, params_dtype in (
        (x_half, False, "float32"),
        (x_float, False, "float64"),
        (x_float, True, "float64"),
    ):
        for param in (conv.filter, conv.bias):
            param.raw_tensor.data = param.raw_tensor.data.to(getattr(torch, params_dtype))
            param.dtype = params_dtype
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                conv(mixed, in_spatial_dim=time)
        except RuntimeError:
            pass
        else:
            raise AssertionError(f"{mixed.dtype} input with {params_dtype} params, amp {amp}, must raise like torch")
    x_wide = Tensor("x", dims=[batch, time, feat], dtype="float64")
    x_wide.raw_tensor = torch.full((2, 23, 6), 1e50, dtype=torch.float64, device="cuda")
    for param in (conv.filter, conv.bias):
        param.raw_tensor.data = param.raw_tensor.data.double()
        param.dtype = "float64"
    out, out_time = conv(x_wide, in_spatial_dim=time)
    ref = torch.nn.functional.conv1d(
        x_wide.raw_tensor.transpose(1, 2), conv.filter.raw_tensor, conv.bias.raw_tensor, padding="same", groups=6
    ).transpose(1, 2)
    out_raw = out.copy_transpose([batch, out_time, feat]).raw_tensor
    assert out_raw.dtype == torch.float64
    torch.testing.assert_close(out_raw, ref)


def test_conv1d_depthwise_cuda_triton_path_traced():
    """
    a traced step keeps the Triton kernel as well (the compiled step of torch_cuda_graph traces on fake tensors,
    which a raw Triton launch cannot take), with the gradients of the eager path
    """
    import unittest
    from unittest import mock
    import torch

    if not torch.cuda.is_available():
        raise unittest.SkipTest("needs CUDA")
    if torch.__version__ < (2, 4):
        raise unittest.SkipTest("the Triton path needs torch >= 2.4")
    try:
        import triton  # noqa
    except ImportError as exc:
        raise unittest.SkipTest(f"triton not available ({exc})")
    from functorch.compile import aot_function, nop

    rf.select_backend_torch()
    batch, time, feat, width = Dim(2, name="batch"), Dim(23, name="time"), Dim(6, name="feat"), Dim(5, name="width")
    group_in = feat // feat.dimension
    gen = torch.Generator().manual_seed(5)

    def _loss(x_raw, filter_raw, bias_raw):
        x = Tensor("x", dims=[batch, time, feat], dtype="float32", raw_tensor=x_raw)
        filter_ = Tensor("filter", dims=[feat, group_in, width], dtype="float32", raw_tensor=filter_raw)
        bias = Tensor("bias", dims=[feat], dtype="float32", raw_tensor=bias_raw)
        out, _ = rf.conv(
            x,
            in_dim=feat,
            out_dim=feat,
            in_spatial_dims=[time],
            filter=filter_,
            filter_size=[width],
            padding="same",
            groups=feat.dimension,
            bias=bias,
        )
        return out.raw_tensor.square().sum()

    leaves = [torch.randn(shape, generator=gen).cuda().requires_grad_(True) for shape in ((2, 23, 6), (6, 1, 5), (6,))]
    ref_grads = torch.autograd.grad(_loss(*leaves), leaves)
    traced = aot_function(_loss, fw_compiler=nop, bw_compiler=nop)
    with mock.patch.object(torch.nn.functional, "conv1d", side_effect=AssertionError("torch conv1d fallback")):
        grads = torch.autograd.grad(traced(*leaves), leaves)
    for g, g_ref in zip(grads, ref_grads):
        torch.testing.assert_close(g, g_ref)


def _conv2d_torch_loss_and_grads(*, device, config_opts, traced=False, dtype="float32", amp=False, **conv_opts):
    """rf.conv 2-D on (batch, time, feat, in) with torch, returns the output and the grads of x, filter, bias"""
    import torch
    from returnn.config import Config, global_config_ctx

    rf.select_backend_torch()
    n_batch, n_in, n_out = conv_opts.pop("n_batch", 3), conv_opts.pop("n_in", 3), 6
    batch, time, feat = Dim(n_batch, name="batch"), Dim(23, name="time"), Dim(7, name="feat")
    in_dim, out_dim = Dim(n_in, name="in"), Dim(n_out, name="out")
    groups = conv_opts.get("groups") or 1
    filter_dims = [out_dim, in_dim // groups, Dim(3, name="filter_time"), Dim(3, name="filter_feat")]
    param_dtype = "float32" if amp else dtype
    gen = torch.Generator().manual_seed(5)
    leaves = [
        torch.randn(shape, generator=gen).to(device, getattr(torch, dtype_)).requires_grad_(True)
        for shape, dtype_ in (
            ((n_batch, 23, 7, n_in), dtype),
            ((n_out, n_in // groups, 3, 3), param_dtype),
            ((n_out,), param_dtype),
        )
    ]

    def _conv(x_raw, filter_raw, bias_raw):
        x = Tensor("x", dims=[batch, time, feat, in_dim], dtype=dtype, raw_tensor=x_raw)
        filter_ = Tensor("filter", dims=filter_dims, dtype=param_dtype, raw_tensor=filter_raw)
        bias = Tensor("bias", dims=[out_dim], dtype=param_dtype, raw_tensor=bias_raw)
        out, out_spatial_dims = rf.conv(
            x,
            in_dim=in_dim,
            out_dim=out_dim,
            in_spatial_dims=[time, feat],
            filter=filter_,
            filter_size=filter_dims[2:],
            bias=bias,
            **conv_opts,
        )
        return out.copy_transpose([batch] + list(out_spatial_dims) + [out_dim]).raw_tensor

    with global_config_ctx(Config(config_opts)), torch.autocast(torch.device(device).type, torch.bfloat16, enabled=amp):
        if traced:
            from functorch.compile import aot_function, nop

            out = aot_function(_conv, fw_compiler=nop, bw_compiler=nop)(*leaves)
        else:
            out = _conv(*leaves)
        grads = torch.autograd.grad(out.float().square().sum(), leaves)
    return out.detach(), grads


def test_conv2d_torch_channels_last_option_cpu():
    """the option only acts on CUDA, on other devices the conv is unchanged"""
    import torch

    opts = dict(device="cpu", padding="same", strides=[3, 1])
    out_ref, grads_ref = _conv2d_torch_loss_and_grads(config_opts={}, **opts)
    out, grads = _conv2d_torch_loss_and_grads(config_opts={"torch_conv2d_channels_last": True}, **opts)
    for value, ref in zip([out] + list(grads), [out_ref] + list(grads_ref)):
        assert torch.equal(value, ref)


def test_conv2d_torch_channels_last_cuda():
    """config option torch_conv2d_channels_last on CUDA: the op of conv2d_channels_last, values and grads as conv2d"""
    import unittest
    from unittest import mock
    import torch

    if not torch.cuda.is_available():
        raise unittest.SkipTest("needs CUDA")
    if torch.__version__ < (2, 4):
        raise unittest.SkipTest("needs torch.library.custom_op, torch >= 2.4")
    from returnn.torch.util import conv2d_channels_last

    on = {"torch_conv2d_channels_last": True}
    with mock.patch.object(
        conv2d_channels_last, "conv2d_channels_last", wraps=conv2d_channels_last.conv2d_channels_last
    ) as op:
        for conv_opts, uses_op in [
            (dict(padding="same", strides=[3, 1]), True),
            (dict(padding="same", strides=[3, 1], n_batch=1), True),
            (dict(padding="same", strides=[3, 1], n_batch=1, traced=True), True),
            (dict(padding="same", strides=[3, 1], n_batch=0), True),
            (dict(padding="same", strides=[2, 2], traced=True), True),
            (dict(padding="same"), True),
            (dict(padding="valid", strides=2), True),
            (dict(padding=[2, 0], strides=[1, 2]), True),
            (dict(padding="same", strides=[3, 1], dtype="bfloat16", amp=True), True),
            (dict(padding="same", strides=[3, 1], dtype="float32", amp=True, traced=True), True),
            (dict(padding="same", n_in=1), False),
            (dict(padding="same", n_in=4, groups=2), False),
            (dict(padding="valid", dilation_rate=2), False),
            (dict(padding="same", dtype="float64"), False),
        ]:
            ref_opts = dict(conv_opts, traced=False)
            out_ref, grads_ref = _conv2d_torch_loss_and_grads(device="cuda", config_opts={}, **ref_opts)
            assert op.call_count == 0, conv_opts
            out, grads = _conv2d_torch_loss_and_grads(device="cuda", config_opts=on, **conv_opts)
            # the tracing calls the function more than once
            assert bool(op.call_count) == uses_op and (op.call_count <= 1 or conv_opts.get("traced")), conv_opts
            op.reset_mock()
            assert out.dtype == out_ref.dtype and out.shape == out_ref.shape, conv_opts
            if conv_opts.get("amp"):
                # same cuDNN kernels for the output and the input gradient, maybe another one for the weight gradient
                assert torch.equal(out, out_ref), conv_opts
                assert torch.equal(grads[0], grads_ref[0]), conv_opts
                torch.testing.assert_close(
                    grads[1], grads_ref[1], rtol=0.05, atol=0.05 * float(grads_ref[1].abs().max())
                )
                torch.testing.assert_close(
                    grads[2], grads_ref[2], rtol=0.05, atol=0.05 * float(grads_ref[2].abs().max())
                )
            else:
                for value, ref in zip([out] + list(grads), [out_ref] + list(grads_ref)):
                    atol = 1e-4 * float(ref.abs().max()) if ref.numel() else 0.0
                    torch.testing.assert_close(value, ref, rtol=1e-4, atol=atol, msg=str(conv_opts))


def test_maxpool1d_padding_valid():
    time_dim = Dim(Tensor("time", [batch_dim], dtype="int32"))
    in_dim = Dim(7, name="in")
    extern_data = TensorDict(
        {
            "data": Tensor("data", [batch_dim, time_dim, in_dim], dtype="float32"),
        }
    )

    class _Net(rf.Module):
        def __call__(self, x: rf.Tensor, *, in_spatial_dim: Dim) -> Tuple[Tensor, Dim]:
            return rf.max_pool1d(x, pool_size=3, padding="valid", in_spatial_dim=in_spatial_dim)

    # noinspection PyShadowingNames
    def _forward_step(*, model: _Net, extern_data: TensorDict):
        out, out_spatial_dim = model(extern_data["data"], in_spatial_dim=time_dim)
        out.mark_as_default_output(shape=(batch_dim, out_spatial_dim, in_dim))

    run_model(extern_data, lambda *, epoch, step: _Net(), _forward_step, test_single_batch_entry=True)


def test_maxpool1d_padding_same():
    time_dim = Dim(Tensor("time", [batch_dim], dtype="int32"))
    in_dim = Dim(7, name="in")
    extern_data = TensorDict(
        {
            "data": Tensor("data", [batch_dim, time_dim, in_dim], dtype="float32"),
        }
    )

    class _Net(rf.Module):
        def __call__(self, x: rf.Tensor, *, in_spatial_dim: Dim) -> Tuple[Tensor, Dim]:
            return rf.max_pool1d(x, pool_size=3, padding="same", in_spatial_dim=in_spatial_dim)

    # noinspection PyShadowingNames
    def _forward_step(*, model: _Net, extern_data: TensorDict):
        out, out_spatial_dim = model(extern_data["data"], in_spatial_dim=time_dim)
        out.mark_as_default_output(shape=(batch_dim, out_spatial_dim, in_dim))

    for t in [7, 8, 9]:
        run_model(
            extern_data,
            lambda *, epoch, step: _Net(),
            _forward_step,
            dyn_dim_max_sizes={time_dim: t},
            test_single_batch_entry=True,
        )


def test_maxpool1d_stride_padding_same():
    from returnn.util.math import ceil_div

    time_dim = Dim(Tensor("time", [batch_dim], dtype="int32"))
    in_dim = Dim(7, name="in")
    pool_size = 4
    strides = 3
    extern_data = TensorDict({"data": Tensor("data", [batch_dim, time_dim, in_dim], dtype="float32")})

    # noinspection PyShadowingNames
    def _forward_step(*, extern_data: TensorDict, **_kwargs):
        x = extern_data["data"]
        out, out_spatial_dim = rf.max_pool1d(
            x, pool_size=pool_size, strides=strides, padding="same", in_spatial_dim=time_dim
        )
        out.mark_as_default_output(shape=(batch_dim, out_spatial_dim, in_dim))

    for t in [7, 8, 9]:
        out_d = run_model(
            extern_data,
            lambda **_kwargs: rf.Module(),
            _forward_step,
            dyn_dim_max_sizes={time_dim: t},
            test_single_batch_entry=True,
        )
        out = out_d["output"]
        out_spatial_dim = out.dims[1]
        assert out_spatial_dim.get_dim_value() == ceil_div(t, strides)


def test_maxpool1d_stride_border_cond():
    time_dim = Dim(Tensor("time", [batch_dim], dtype="int32"))
    in_dim = Dim(7, name="in")
    extern_data = TensorDict(
        {
            "data": Tensor("data", [batch_dim, time_dim, in_dim], dtype="float32"),
        }
    )

    class _Net(rf.Module):
        def __call__(self, x: rf.Tensor, *, in_spatial_dim: Dim) -> Tuple[Tensor, Dim]:
            return rf.max_pool1d(x, pool_size=6, strides=3, padding="valid", in_spatial_dim=in_spatial_dim)

    # noinspection PyShadowingNames
    def _forward_step(*, model: _Net, extern_data: TensorDict):
        out, out_spatial_dim = model(extern_data["data"], in_spatial_dim=time_dim)
        out.mark_as_default_output(shape=(batch_dim, out_spatial_dim, in_dim))

    out = run_model(
        extern_data,
        lambda *, epoch, step: _Net(),
        _forward_step,
        dyn_dim_max_sizes={time_dim: 9},
        # 2 means we get: ceildiv(2 - 6 + 1, 3) == -1.
        # So this checks that there is correctly a relu on the size.
        dyn_dim_min_sizes={time_dim: 2},
        # Note: Currently not the single batch test because there is another problem with RF PT pool,
        # which does not correctly handle this case. We get:
        #   RuntimeError: max_pool1d() Invalid computed output size: -1
        test_single_batch_entry=False,
    )
    out = out["output"]
    (out_spatial_dim,) = out.get_dyn_size_tags()
    assert isinstance(out_spatial_dim, Dim)
    out_sizes = out_spatial_dim.dyn_size_ext.raw_tensor
    print("out sizes:", out_sizes)
    assert isinstance(out_sizes, numpy.ndarray)
    assert min(out_sizes) != max(out_sizes)  # not all the same
    assert min(out_sizes) == 0


def test_maxpool1d_stride1_padding_same():
    time_dim = Dim(Tensor("time", [batch_dim], dtype="int32"))
    in_dim = Dim(7, name="in")
    extern_data = TensorDict(
        {
            "data": Tensor("data", [batch_dim, time_dim, in_dim], dtype="float32"),
        }
    )

    class _Net(rf.Module):
        def __call__(self, x: rf.Tensor, *, in_spatial_dim: Dim) -> Tuple[Tensor, Dim]:
            return rf.max_pool1d(x, pool_size=3, strides=1, padding="same", in_spatial_dim=in_spatial_dim)

    # noinspection PyShadowingNames
    def _forward_step(*, model: _Net, extern_data: TensorDict):
        out, out_spatial_dim = model(extern_data["data"], in_spatial_dim=time_dim)
        out.mark_as_default_output(shape=(batch_dim, out_spatial_dim, in_dim))

    for t in [7, 8, 9]:
        run_model(
            extern_data,
            lambda *, epoch, step: _Net(),
            _forward_step,
            dyn_dim_max_sizes={time_dim: t},
            test_single_batch_entry=True,
        )


def test_avgpool1d_stride1_padding_same():
    time_dim = Dim(10, name="time")
    extern_data = TensorDict(
        {
            "data": Tensor("data", [batch_dim, time_dim], dtype="float32"),
        }
    )

    class _Net(rf.Module):
        def __call__(self, x: rf.Tensor, *, in_spatial_dim: Dim) -> Tuple[Tensor, Dim]:
            return rf.pool1d(x, mode="avg", pool_size=3, strides=1, padding="same", in_spatial_dim=in_spatial_dim)

    # noinspection PyShadowingNames
    def _forward_step(*, model: _Net, extern_data: TensorDict):
        out, _ = model(extern_data["data"], in_spatial_dim=time_dim)
        out.mark_as_default_output(shape=[batch_dim, time_dim])

    run_model(extern_data, lambda *, epoch, step: _Net(), _forward_step, test_single_batch_entry=True)


def test_avgpool1d_stride_padding_same():
    time_dim = Dim(Tensor("time", [batch_dim], dtype="int32"))
    extern_data = TensorDict(
        {
            "data": Tensor("data", [batch_dim, time_dim], dtype="float32"),
        }
    )

    class _Net(rf.Module):
        def __call__(self, x: rf.Tensor, *, in_spatial_dim: Dim) -> Tuple[Tensor, Dim]:
            return rf.pool1d(x, mode="avg", pool_size=4, strides=3, padding="same", in_spatial_dim=in_spatial_dim)

    # noinspection PyShadowingNames
    def _forward_step(*, model: _Net, extern_data: TensorDict):
        out, out_spatial_dim = model(extern_data["data"], in_spatial_dim=time_dim)
        out.mark_as_default_output(shape=[batch_dim, out_spatial_dim])

    for t in [7, 8, 9]:
        run_model(
            extern_data,
            lambda *, epoch, step: _Net(),
            _forward_step,
            dyn_dim_max_sizes={time_dim: t},
            test_single_batch_entry=True,
        )


def test_make_conv_out_spatial_dims_after_pad():
    rf.select_backend_torch()
    batch_dim = Dim(3, name="batch")
    time1_dim = Dim(rf.convert_to_tensor([5, 6, 7], dims=[batch_dim], name="time1"))
    time2_dim = Dim(rf.convert_to_tensor([20, 21, 22], dims=[batch_dim], name="time2"))
    time3_dim = Dim(rf.convert_to_tensor([10, 11, 12], dims=[batch_dim], name="time3"))
    in_spatial_dim = time1_dim + time2_dim + time3_dim
    filter_size = 17
    (out_spatial_dim,) = rf.make_conv_out_spatial_dims(
        [in_spatial_dim], filter_size=filter_size, strides=1, padding="valid"
    )
    print("out_spatial_dim:", out_spatial_dim)
    sizes = out_spatial_dim.dyn_size.numpy().tolist()
    print("sizes:", sizes)
    expected_sizes = (time1_dim.dyn_size + time2_dim.dyn_size + time3_dim.dyn_size - (filter_size - 1)).numpy().tolist()
    print("expected_sizes:", expected_sizes)
    assert sizes == expected_sizes


def test_transposed_conv1d():
    time_dim = Dim(Tensor("time", [batch_dim], dtype="int32"))
    in_dim = Dim(7, name="in")
    out_dim = Dim(13, name="out")
    extern_data = TensorDict(
        {
            "data": Tensor("data", [batch_dim, time_dim, in_dim], dtype="float32"),
        }
    )

    class _Net(rf.Module):
        def __init__(self, filter_size: int, strides: Optional[int], padding: str):
            super().__init__()
            self.conv = rf.TransposedConv1d(in_dim, out_dim, filter_size, strides=strides, padding=padding)

        def __call__(self, x: rf.Tensor) -> Tuple[Tensor, Dim]:
            return self.conv(x, in_spatial_dim=time_dim)

    # noinspection PyShadowingNames
    def _forward_step(*, model: _Net, extern_data: TensorDict):
        out, dim = model(extern_data["data"])
        out.mark_as_default_output(shape=(batch_dim, dim, out_dim))

    for fs, s, p, ts in ((4, 3, "valid", [7, 8, 9]), (3, 3, "valid", [7, 8, 9]), (2, None, "valid", [7])):
        for t in ts:
            run_model(
                extern_data, lambda *, epoch, step: _Net(fs, s, p), _forward_step, dyn_dim_max_sizes={time_dim: t}
            )


def _conv1d_empty_time(conv: rf.Conv1d) -> Tuple[Tensor, Dim]:
    # a batch of empty sequences (max length 0), as an audio-only batch gives for a text input
    batch_dim_ = Dim(2, name="batch")
    time_dim = Dim(rf.convert_to_tensor([0, 0], dims=[batch_dim_], dtype="int32"), name="time")
    x = rf.zeros([batch_dim_, time_dim, conv.in_dim])
    assert tuple(x.raw_tensor.shape) == (2, 0, conv.in_dim.dimension)
    y, out_spatial_dim = conv(x, in_spatial_dim=time_dim)
    assert set(y.dims) == {batch_dim_, out_spatial_dim, conv.out_dim}
    assert out_spatial_dim.dyn_size_ext.raw_tensor.tolist() == [0, 0]
    y = y.copy_transpose([batch_dim_, out_spatial_dim, conv.out_dim])
    assert tuple(y.raw_tensor.shape) == (2, 0, conv.out_dim.dimension)
    return y, out_spatial_dim


def test_conv1d_same_padding_empty_time():
    rf.select_backend_torch()
    in_dim = Dim(7, name="in")
    out_dim = Dim(13, name="out")
    _conv1d_empty_time(rf.Conv1d(in_dim, out_dim, 5, padding="same"))


def test_conv1d_stride_valid_empty_time():
    rf.select_backend_torch()
    in_dim = Dim(7, name="in")
    out_dim = Dim(13, name="out")
    _conv1d_empty_time(rf.Conv1d(in_dim, out_dim, 4, strides=3, padding="valid"))


def _two_batch_dims_empty_time() -> Tuple[Tensor, Dim, Dim, Dim, Dim]:
    # two batch dims (as a packed tensor has): the backend merges them by a reshape, which must not use -1
    batch_dim_ = Dim(2, name="batch")
    beam_dim = Dim(3, name="beam")
    time_dim = Dim(rf.convert_to_tensor([0, 0], dims=[batch_dim_], dtype="int32"), name="time")
    in_dim = Dim(7, name="in")
    x = rf.zeros([batch_dim_, beam_dim, time_dim, in_dim])
    assert tuple(x.raw_tensor.shape) == (2, 3, 0, 7)
    return x, batch_dim_, beam_dim, time_dim, in_dim


def test_conv1d_two_batch_dims_empty_time():
    rf.select_backend_torch()
    x, batch_dim_, beam_dim, time_dim, in_dim = _two_batch_dims_empty_time()
    out_dim = Dim(13, name="out")
    conv = rf.Conv1d(in_dim, out_dim, 5, padding="same")
    y, out_spatial_dim = conv(x, in_spatial_dim=time_dim)
    assert out_spatial_dim.dyn_size_ext.raw_tensor.tolist() == [0, 0]
    y = y.copy_transpose([batch_dim_, beam_dim, out_spatial_dim, out_dim])
    assert tuple(y.raw_tensor.shape) == (2, 3, 0, 13)


def test_max_pool1d_two_batch_dims_empty_time():
    rf.select_backend_torch()
    x, batch_dim_, beam_dim, time_dim, in_dim = _two_batch_dims_empty_time()
    y, out_spatial_dim = rf.max_pool1d(x, pool_size=3, strides=2, padding="same", in_spatial_dim=time_dim)
    assert out_spatial_dim.dyn_size_ext.raw_tensor.tolist() == [0, 0]
    y = y.copy_transpose([batch_dim_, beam_dim, out_spatial_dim, in_dim])
    assert tuple(y.raw_tensor.shape) == (2, 3, 0, 7)
