"""
Test :mod:`returnn.torch.util`.
"""

from __future__ import annotations

import _setup_test_env  # noqa

from typing import Optional, Any, Tuple, List, Dict
import os
import sys
import unittest
import torch

from torch_utils import report_profile

from returnn.util import better_exchook


@unittest.skipIf(torch.__version__ < (2,), "gradient_checkpoint_scope needs PyTorch >= 2.0")
def test_gradient_checkpoint_scope():
    # https://github.com/rwth-i6/returnn/issues/1552
    from copy import deepcopy
    from torch.profiler import profile, record_function, ProfilerActivity
    from returnn.torch.util.gradient_checkpoint import gradient_checkpoint_scope

    shape = (101, 103)

    class _Model(torch.nn.Module):
        def __init__(self, *, use_grad_ckpt: bool = False):
            super().__init__()
            self.var = torch.nn.Parameter(torch.randn(shape))
            self.input_var = torch.nn.Parameter(torch.randn(shape))
            self.opt = torch.optim.SGD(self.parameters(), lr=0.1)  # not common to have this here but ok for the test
            self.use_grad_ckpt = use_grad_ckpt

        @staticmethod
        def get_var_noise() -> torch.Tensor:
            return torch.randn(shape)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if not self.use_grad_ckpt:
                return (self.var + self.get_var_noise()) * x

            with gradient_checkpoint_scope():
                v_ = self.var + self.get_var_noise()
            return v_ * x

        def demo_run(self):
            x = self.input_var
            y = self(x)
            loss = y.sum()  # dummy loss
            del x, y  # not needed anymore. makes test cleaner.
            loss.backward()
            del loss  # not needed anymore
            self.opt.step()
            self.opt.zero_grad()

    model = _Model(use_grad_ckpt=False)
    param_state = deepcopy(model.state_dict())
    rng_state = torch.get_rng_state()
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True, with_stack=True, record_shapes=True) as prof:
        with record_function("train_step_no_grad_ckpt"):
            model.demo_run()
    b = 4  # size single f32
    t = shape[0] * shape[1] * b  # size tensor
    r = rng_state.numel() * rng_state.element_size()
    report_profile(
        prof,
        [
            # ignore private calls
            # ignore torchop
            # ignore allocs/deallocs <=b
            ("pycall", {"callsite_name": "demo_run"}),
            ("pycall", {"callsite_name": "forward"}),
            ("pycall", {"callsite_name": "get_var_noise"}),
            ("alloc", {"name": "*/get_var_noise/aten::randn", "size": t, "total_alloc": t}),
            ("alloc", {"name": "*/forward/aten::add", "size": t, "total_alloc": t * 2}),
            ("dealloc", {"name": "*/get_var_noise/aten::randn", "size": -t, "total_alloc": t}),
            ("alloc", {"name": "*/forward/aten::mul", "size": t, "total_alloc": t * 2}),
            ("dealloc", {"name": "*/forward/aten::mul", "size": -t, "total_alloc": t}),
            ("pycall", {"callsite_name": "backward"}),
            ("alloc", {"name": "*/backward/*MulBackward0", "size": t, "total_alloc": t * 2}),
            ("alloc", {"name": "*/backward/*MulBackward0", "size": t, "total_alloc": t * 3}),
            ("dealloc", {"name": "*/forward/aten::add", "size": -t, "total_alloc": t * 2}),
            ("torchop", {"name": "Optimizer.step#SGD.step"}),
            ("torchop", {"name": "Optimizer.zero_grad#SGD.zero_grad"}),
            ("dealloc", {"name": "*/backward/*MulBackward0", "size": -t, "total_alloc": t}),
            ("dealloc", {"name": "*/backward/*MulBackward0", "size": -t, "total_alloc": 0}),
        ],
    )
    param_post_state = deepcopy(model.state_dict())

    print("**** now with grad chkpt ****")
    model = _Model(use_grad_ckpt=True)
    model.load_state_dict(param_state)
    torch.set_rng_state(rng_state)
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True, with_stack=True, record_shapes=True) as prof:
        with record_function("train_step_grad_ckpt"):
            model.demo_run()
    report_profile(
        prof,
        [
            ("pycall", {"callsite_name": "demo_run"}),
            ("pycall", {"callsite_name": "forward"}),
            ("pycall", {"callsite_name": "get_var_noise"}),
            ("pycall", {"callsite_name": "__torch_dispatch__"}),
            ("alloc", {"name": "*/get_rng_state", "size": r, "total_alloc": r}),
            ("alloc", {"name": "*/get_var_noise/aten::randn", "size": t, "total_alloc": t + r}),
            ("pycall", {"callsite_name": "record_op"}),
            ("alloc", {"name": "*/forward/aten::add", "size": t, "total_alloc": t * 2 + r}),
            ("pycall", {"callsite_name": "record_op"}),
            ("dealloc", {"name": "*/get_var_noise/aten::randn", "size": -t, "total_alloc": t + r}),
            ("pycall", {"callsite_name": "_pack_hook"}),
            ("alloc", {"name": "*/forward/aten::mul", "size": t, "total_alloc": t * 2 + r}),
            # Not sure that we can always rely on this order here in the test...
            ("pycall", {"callsite_name": "_tensor_del_hook"}),
            ("pycall", {"callsite_name": "exit_saved_tensors_hooks_scope"}),
            ("pycall", {"callsite_name": "_custom_saved_tensors_hooks_exit"}),
            ("pycall", {"callsite_name": "_unregister_custom_saved_tensors_hooks"}),
            ("dealloc", {"name": "*/forward/aten::add", "size": -t, "total_alloc": t + r}),  # !!
            ("dealloc", {"name": "*/forward/aten::mul", "size": -t, "total_alloc": r}),
            ("pycall", {"callsite_name": "backward"}),
            ("pycall", {"callsite_name": "_unpack_hook"}),
            ("pycall", {"callsite_name": "maybe_recompute"}),
            ("pycall", {"callsite_name": "get_rng_state"}),
            ("alloc", {"name": "*/get_rng_state", "size": r, "total_alloc": r * 2}),
            ("pycall", {"callsite_name": "set_rng_state"}),
            ("pycall", {"callsite_name": "recompute"}),
            (
                "alloc",
                {
                    "name": "*/backward/_unpack_hook/maybe_recompute/recompute/aten::randn",
                    "size": t,
                    "total_alloc": t + r * 2,
                },
            ),
            ("alloc", {"name": "*/backward/*/recompute/aten::add", "size": t, "total_alloc": t * 2 + r * 2}),
            ("dealloc", {"name": "*/recompute/aten::randn", "size": -t, "total_alloc": t + r * 2}),
            ("pycall", {"callsite_name": "set_rng_state"}),
            ("dealloc", {"name": "*/backward/*/get_rng_state", "size": -r, "total_alloc": t + r}),
            ("dealloc", {"name": "*/forward/*/get_rng_state", "size": -r, "total_alloc": t}),
            ("alloc", {"name": "*/backward/*MulBackward0", "size": t, "total_alloc": t * 2}),
            ("alloc", {"name": "*/backward/*MulBackward0", "size": t, "total_alloc": t * 3}),
            ("dealloc", {"name": "*/recompute/aten::add", "size": -t, "total_alloc": t * 2}),
            ("torchop", {"name": "Optimizer.step#SGD.step"}),
            ("torchop", {"name": "Optimizer.zero_grad#SGD.zero_grad"}),
            ("dealloc", {"name": "*/backward/*MulBackward0", "size": -t, "total_alloc": t}),
            ("dealloc", {"name": "*/backward/*MulBackward0", "size": -t, "total_alloc": 0}),
        ],
    )
    param_post_state_ = deepcopy(model.state_dict())
    assert set(param_post_state.keys()) == set(param_post_state_.keys())
    for k in param_post_state.keys():
        torch.testing.assert_allclose(param_post_state[k], param_post_state_[k])


@unittest.skipIf(torch.__version__ < (2,), "gradient_checkpoint_scope needs PyTorch >= 2.0")
def test_gradient_checkpoint_scope_twice():
    # https://github.com/rwth-i6/returnn/issues/1579

    from returnn.torch.util.gradient_checkpoint import gradient_checkpoint_scope

    shape = (101, 103)

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.var = torch.nn.Parameter(torch.randn(shape))
            self.input_var = torch.nn.Parameter(torch.randn(shape))
            self.opt = torch.optim.SGD(self.parameters(), lr=0.1)  # not common to have this here but ok for the test

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.get_var() * x

        def get_var(self) -> torch.Tensor:
            with gradient_checkpoint_scope():
                return self.var + torch.randn(shape)

        def get_input(self) -> torch.Tensor:
            x = self.input_var
            with gradient_checkpoint_scope():
                return x + torch.randn(shape)

        def demo_run(self):
            self.opt.zero_grad()
            y = self(self.get_input())
            loss = y.sum()  # dummy loss
            del y  # not needed anymore
            loss.backward()
            del loss  # not needed anymore
            self.opt.step()

    orig_gradient_checkpoint_scope_tensor_del_hook = gradient_checkpoint_scope._tensor_del_hook
    try:
        # Overwrite this here to trigger the case where the tensor del hook will not do the cleanup.
        gradient_checkpoint_scope._tensor_del_hook = lambda self: None

        model = _Model()
        model.demo_run()
        model.demo_run()

    finally:
        gradient_checkpoint_scope._tensor_del_hook = orig_gradient_checkpoint_scope_tensor_del_hook


@unittest.skipIf(torch.__version__ < (2,), "gradient_checkpoint_scope needs PyTorch >= 2.0")
def test_saved_tensors_hooks_gc_segfault():
    # https://github.com/rwth-i6/returnn/issues/1581
    # https://github.com/pytorch/pytorch/issues/130734

    # noinspection PyProtectedMember
    from returnn.torch.util.gradient_checkpoint import _can_exit_saved_tensors_hooks_inside_hooks

    if not _can_exit_saved_tensors_hooks_inside_hooks():
        raise unittest.SkipTest("Not yet fixed.")

    shape = (101, 103)
    for i in range(10):
        print("**** iter", i)
        v = torch.nn.Parameter(torch.randn(shape))

        class _Handler:
            def __init__(self):
                self.scope = torch.autograd.graph.saved_tensors_hooks(self._pack_hook, self._unpack_hook)
                self.scope.__enter__()
                self.exited = False

            def _pack_hook(self, x):
                print(f"*** _pack_hook {self}")
                return x

            def _unpack_hook(self, x):
                print(f"*** _unpack_hook {self}")
                if not self.exited:
                    self.exited = True
                    print(
                        f"*** exit {self.scope},"
                        f" pack_hook {hex(id(self.scope.pack_hook))},"
                        f" unpack_hook {hex(id(self.scope.unpack_hook))}"
                    )
                    self.scope.__exit__()
                return x

        with torch.autograd.graph.saved_tensors_hooks(lambda x: x, lambda x: x):
            handler = _Handler()  # keep ref...  # noqa
            x = v * torch.randn(shape)
            x.sum().backward()


def test_debug_inf_nan():
    param = torch.nn.Parameter(torch.tensor([0.5349, 0.8094, -100, 0, -0.9890, 1, 1.3221, 0.8172, -0.7658, -0.7506]))

    def func():
        x = torch.tensor([0.5349, 0, 1.1103, -1.6898, -0.9890, 1, 1.3221, 0.8172, -0.7658, -0.7506])
        x = mod1(x)
        x = mod2(x)
        x = mod3(x) * param
        x = mod4(x)
        x = mod1(x)
        x = mod2(x)
        x = mod2(x)
        x = mod5(x)
        return x.sum()

    def mod1(x: torch.Tensor) -> torch.Tensor:
        return x * 2

    def mod2(x: torch.Tensor) -> torch.Tensor:
        return x.exp()

    def mod3(x: torch.Tensor) -> torch.Tensor:
        return x - 2

    def mod4(x: torch.Tensor) -> torch.Tensor:
        x.subtract_(-3.5)
        return x

    def mod5(x: torch.Tensor) -> torch.Tensor:
        return x / x

    x = func()
    print(x)
    print("inf/nan:", torch.isinf(x).any().item(), torch.isnan(x).any().item())

    from returnn.torch.util.debug_inf_nan import debug_inf_nan

    # Run directly, to just test that it goes through without exception.
    # For some reason, the detect_anomaly does not print the forward op?
    debug_inf_nan(func, with_grad=True, stop_reporting_after_first_inf_nan=False)

    from io import StringIO

    out = StringIO()
    debug_inf_nan(func, file=out, stop_reporting_after_first_inf_nan=False)
    assert "inf in aten.exp" in out.getvalue()
    assert "nan in aten.div" in out.getvalue()
    assert "mod5" in out.getvalue()
    assert os.path.basename(__file__) in out.getvalue()


def test_padded_lstm_is_one_op_in_the_traced_graph():
    """the recurrence over a padded buffer is one node in the traced forward and one in the traced backward"""
    if not hasattr(torch.library, "custom_op"):
        raise unittest.SkipTest("torch without torch.library.custom_op")
    from functorch.compile import aot_function
    from returnn.torch.util.padded_lstm import padded_lstm

    frames, batch_size, in_size, out_size = 5, 3, 4, 6
    torch.manual_seed(1)
    source = torch.randn(frames, batch_size, in_size, requires_grad=True)
    ff_weight = torch.randn(4 * out_size, in_size, requires_grad=True)
    rec_weight = torch.randn(4 * out_size, out_size, requires_grad=True)
    bias = torch.randn(4 * out_size, requires_grad=True)
    for with_bias in (True, False):
        leaves = [source, ff_weight, rec_weight] + ([bias] if with_bias else [])

        def _reference(x, w_ih, w_hh, b=None):
            params = (w_ih, w_hh) if b is None else (w_ih, w_hh, b * 0.5, b * 0.5)
            zeros = torch.zeros(1, batch_size, out_size)
            out, hy, _cy = torch.lstm(x, (zeros, zeros), params, b is not None, 1, 0.0, True, False, False)
            return (out * out).sum() + hy.sum()

        def _loss(x, w_ih, w_hh, b=None):
            zeros = torch.zeros(1, batch_size, out_size)
            out, hy, _cy = padded_lstm(x, zeros, zeros, w_ih, w_hh, b)
            return (out * out).sum() + hy.sum()

        graphs = {}

        def _record(name):
            def compiler(gm, _inputs):
                graphs[name] = [str(node.target) for node in gm.graph.nodes if node.op == "call_function"]
                return gm

            return compiler

        traced = aot_function(_loss, fw_compiler=_record("fw"), bw_compiler=_record("bw"))
        loss = traced(*leaves)
        grads = torch.autograd.grad(loss, leaves)
        ref_loss = _reference(*leaves)
        ref_grads = torch.autograd.grad(ref_loss, leaves)

        assert "returnn.padded_lstm.default" in graphs["fw"], (with_bias, graphs["fw"])
        assert "returnn.padded_lstm_bwd.default" in graphs["bw"], (with_bias, graphs["bw"])
        assert not any("lstm_cell" in op for ops in graphs.values() for op in ops), (with_bias, graphs)
        torch.testing.assert_close(loss, ref_loss)
        for grad, ref_grad in zip(grads, ref_grads):
            torch.testing.assert_close(grad, ref_grad)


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


def test_smoothed_ce_bwd_inductor_pattern():
    """
    The Inductor rewrite of the grad-level label-smoothed sparse-CE backward
    (:func:`returnn.torch.util.graph_capture._register_smoothed_ce_bwd_pattern`):
    numerics vs eager, and the pattern must FIRE on the canonical RF chain --
    it matches the plain aten emission, so this guards against
    decomposition drift across torch upgrades.
    """
    import tempfile

    if not torch.cuda.is_available():
        raise unittest.SkipTest("need CUDA (the rewrite targets the compiled GPU step)")
    # fresh cache: stale generated modules would mask whether the pattern fired
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = tempfile.mkdtemp(prefix="ce-pattern-test-")

    import returnn.frontend as rf
    from returnn.tensor import Dim, Tensor
    from returnn.torch.util import graph_capture

    rf.select_backend_torch()
    graph_capture._register_smoothed_ce_bwd_pattern()
    frames, classes = 700, 133
    time_dim = Dim(frames, name="time")
    vocab = Dim(classes, name="vocab")

    def step(logits_r, targets_r):
        logits = Tensor("logits", [time_dim, vocab], dtype="float32", raw_tensor=logits_r)
        targets = Tensor("targets", [time_dim], dtype="int32", sparse_dim=vocab, raw_tensor=targets_r)
        lp = rf.log_softmax(logits, axis=vocab)
        lp = rf.label_smoothed_log_prob_gradient(lp, 0.1, axis=vocab)
        ce = rf.cross_entropy(estimated=lp, target=targets, axis=vocab, estimated_type="log-probs")
        return rf.reduce_sum(ce, axis=ce.dims).raw_tensor

    logits_raw = torch.randn(frames, classes, device="cuda", requires_grad=True)
    targets_raw = torch.randint(0, classes, (frames,), dtype=torch.int32, device="cuda")
    loss_e = step(logits_raw, targets_raw)
    (g_e,) = torch.autograd.grad(loss_e, logits_raw)

    from functorch.compile import aot_function

    # noinspection PyProtectedMember
    from torch._inductor.compile_fx import compile_fx

    count_before = graph_capture._smoothed_ce_bwd_match_count
    cstep = aot_function(step, fw_compiler=compile_fx)  # like graph_capture (dynamo cannot trace RF)
    loss_c = cstep(logits_raw, targets_raw)
    (g_c,) = torch.autograd.grad(loss_c, logits_raw)
    assert torch.allclose(loss_e, loss_c, atol=1e-4)
    assert torch.allclose(g_e, g_c, atol=1e-5)
    assert graph_capture._smoothed_ce_bwd_match_count > count_before, "CE bwd pattern did not fire"


@unittest.skipIf(torch.__version__ < (2, 5), "compile_fx under aot_function: torch 2.0 segfaults, 2.5 works")
def test_inductor_fw_compiler_backends():
    """
    :func:`returnn.torch.util.graph_capture.inductor_fw_compiler` as the compiled train step uses it
    (aot_function, one inference-style graph), CPU:
    with Inductor's compile_fx, and with the eager ``nop`` of torch_cuda_graph opts "debug_aot_eager",
    whose already boxed result must not get the torch >= 2.11 compile_fx call shim.
    """
    from functorch.compile import aot_function, nop
    from returnn.torch.util.graph_capture import inductor_fw_compiler

    def _f(x, y):
        return torch.sin(x) * y + 1.0

    x, y = torch.randn(5), torch.randn(5)
    for backend in (None, nop):
        f_compiled = aot_function(_f, fw_compiler=inductor_fw_compiler(backend))
        torch.testing.assert_close(f_compiled(x, y), _f(x, y))


def test_all_reduce_sum_traces():
    """
    the differentiable all-reduce (the synchronized BatchNorm statistics go through it) traces under AOT autograd:
    the compiled step of torch_cuda_graph runs on fake tensors, which a direct collective call cannot take
    """
    import torch.distributed as dist
    from functorch.compile import aot_function, nop
    from returnn.torch.util.distributed import all_reduce_sum

    own_group = not dist.is_initialized()
    if own_group:
        dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:

        def _loss(x_):
            return all_reduce_sum(x_ * 2.0).square().sum()

        x = torch.randn(5, requires_grad=True)
        (ref,) = torch.autograd.grad(_loss(x), x)
        traced = aot_function(_loss, fw_compiler=nop, bw_compiler=nop)
        (grad,) = torch.autograd.grad(traced(x), x)
        torch.testing.assert_close(grad, ref)
    finally:
        if own_group:
            dist.destroy_process_group()


def test_all_reduce_sum_eager_takes_the_custom_op():
    """
    on the default group an eager call goes through the same custom op as a traced step,
    forward and backward, so the tensor type does not decide between two implementations
    """
    import torch.distributed as dist
    from torch.utils._python_dispatch import TorchDispatchMode
    from returnn.torch.util.distributed import all_reduce_sum

    if not hasattr(torch.library, "custom_op"):
        raise unittest.SkipTest("torch without torch.library.custom_op")

    class _OpNames(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.names = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.names.append(str(func))
            return func(*args, **(kwargs or {}))

    own_group = not dist.is_initialized()
    if own_group:
        dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        x = torch.randn(5, requires_grad=True)
        with _OpNames() as ops:
            out = all_reduce_sum(x)
            (grad,) = torch.autograd.grad(out, x, grad_outputs=torch.ones(5))
        assert ops.names.count("returnn.all_reduce_sum.default") == 2, ops.names
        torch.testing.assert_close(out, x)
        torch.testing.assert_close(grad, torch.ones(5))
    finally:
        if own_group:
            dist.destroy_process_group()


def test_custom_op_string_annotations():
    """
    this module has ``from __future__ import annotations``, so the op signature below has string annotations,
    from which torch < 2.7 cannot infer the schema by itself
    """
    from returnn.torch.util.custom_op import custom_op

    if not hasattr(torch.library, "custom_op"):
        raise unittest.SkipTest("torch without torch.library.custom_op")

    @custom_op("returnn_test::scaled_sum_and_diff", mutates_args=())
    def _op(x: torch.Tensor, y: Optional[torch.Tensor], scale: float, n: int) -> Tuple[torch.Tensor, torch.Tensor]:
        y_ = y if y is not None else torch.zeros_like(x)
        return (x + y_) * scale * n, x - y_

    x, y = torch.tensor([1.0, 2.0]), torch.tensor([0.5, -1.0])
    out_sum, out_diff = _op(x, y, 2.0, 3)
    torch.testing.assert_close(out_sum, torch.tensor([9.0, 6.0]))
    torch.testing.assert_close(out_diff, torch.tensor([0.5, 3.0]))
    out_sum, out_diff = torch.ops.returnn_test.scaled_sum_and_diff(x, None, 1.0, 1)
    torch.testing.assert_close(out_sum, x)
    torch.testing.assert_close(out_diff, x)


def test_masked_select_bound():
    from returnn.torch.util.array_ import masked_select_bound

    generator = torch.Generator().manual_seed(7)
    x = torch.randn(3, 5, 4, generator=generator)
    mask = torch.rand(3, 5, generator=generator) > 0.5
    out, out_len = masked_select_bound(x, mask)
    num = int(mask.sum())
    assert int(out_len) == num
    assert out.shape == (15, 4)
    torch.testing.assert_close(out[:num], x[mask])
    assert (out[num:] == 0).all()
    # a tighter declared bound shrinks the output buffer
    out2, out_len2 = masked_select_bound(x, mask, bound=num)
    assert int(out_len2) == num
    assert out2.shape == (num, 4)
    torch.testing.assert_close(out2, x[mask])


def test_gpu_cpu_affinity_parse_cpulist():
    from returnn.torch.util.gpu_cpu_affinity import parse_cpulist

    assert parse_cpulist("0-11,24-35\n") == set(range(12)) | set(range(24, 36))
    assert parse_cpulist("72-143") == set(range(72, 144))
    assert parse_cpulist("3") == {3}
    assert parse_cpulist("") == set()


def test_gpu_cpu_affinity_sysfs_and_proc_lookup():
    """the local CPUs of a PCI device from sysfs, and the PCI id of a GPU by its UUID from the driver's proc dir"""
    import tempfile
    from returnn.torch.util.gpu_cpu_affinity import read_pci_device_local_cpus, find_pci_id_by_gpu_uuid

    with tempfile.TemporaryDirectory() as tmp:
        gpus = {
            "0000:1b:00.0": ("8ff8d0c7-8d30-8e55-0980-ac69fc03a6b8", "0-11"),
            "0001:01:00.0": ("0911978f", "72-143"),
        }
        for pci_id, (uuid, cpulist) in gpus.items():
            os.makedirs(os.path.join(tmp, "sys", pci_id))
            with open(os.path.join(tmp, "sys", pci_id, "local_cpulist"), "wt") as f:
                f.write(cpulist + "\n")
            os.makedirs(os.path.join(tmp, "proc", pci_id))
            with open(os.path.join(tmp, "proc", pci_id, "information"), "wt") as f:
                f.write(f"Model: \t\t NVIDIA H100\nGPU UUID: \t GPU-{uuid}\nBus Location: \t {pci_id}\n")
        assert read_pci_device_local_cpus("0001:01:00.0", sysfs_root=os.path.join(tmp, "sys")) == set(range(72, 144))
        proc = os.path.join(tmp, "proc")
        assert find_pci_id_by_gpu_uuid("8ff8d0c7-8d30-8e55-0980-ac69fc03a6b8", proc_root=proc) == "0000:1b:00.0"
        assert find_pci_id_by_gpu_uuid("GPU-0911978f", proc_root=proc) == "0001:01:00.0"
        try:
            find_pci_id_by_gpu_uuid("unknown", proc_root=proc)
        except RuntimeError as exc:
            assert "not found" in str(exc)
        else:
            raise AssertionError("unknown UUID must raise")


def test_gpu_cpu_affinity_select():
    """
    NUMA node when it covers the rank's share, else the socket, else nothing (unaligned cpuset);
    ranks sharing the set get disjoint slices when those still cover the share
    """
    from returnn.torch.util.gpu_cpu_affinity import select_gpu_local_cpus

    # GH200: 4 Grace CPUs of 72, one per GPU
    gh200 = [set(range(72 * i, 72 * (i + 1))) for i in range(4)]
    gh200_socket = {cpu: cpu // 72 for cpu in range(288)}.__getitem__
    for rank in range(4):
        assert select_gpu_local_cpus(gh200, rank, set(range(288)), cpu_socket=gh200_socket) == gh200[rank]

    # 2 sockets of 48 CPUs, 4 NUMA nodes of 12 each (NPS4), 2 GPUs per socket on nodes 0, 2, 4, 6
    socket = {cpu: cpu // 48 for cpu in range(96)}.__getitem__
    nodes = [set(range(12 * i, 12 * (i + 1))) for i in (0, 2, 4, 6)]
    all_cpus = set(range(96))
    # 4 ranks: share 24, a node has 12 -> socket (48), shared by 2 ranks -> slices of 24
    assert select_gpu_local_cpus(nodes, 0, all_cpus, cpu_socket=socket) == set(range(24))
    assert select_gpu_local_cpus(nodes, 1, all_cpus, cpu_socket=socket) == set(range(24, 48))
    assert select_gpu_local_cpus(nodes, 3, all_cpus, cpu_socket=socket) == set(range(72, 96))
    # 2 ranks on the same socket, whole node allowed: share 48, socket 0 is exactly that -> shared, no slices
    assert select_gpu_local_cpus(nodes[:2], 1, all_cpus, cpu_socket=socket) == set(range(48))
    # 8 ranks (2 per node): share 12, the node covers it, shared by 2 -> not sliceable (6 < 12), shared
    nodes8 = [n for n in nodes for _ in range(2)]
    assert select_gpu_local_cpus(nodes8, 3, all_cpus, cpu_socket=socket) == nodes[1]
    # a 24-CPU cpuset on the far socket: nothing local, nothing to pin
    assert select_gpu_local_cpus(nodes[:1], 0, set(range(48, 72)), cpu_socket=socket) is None
    # a 24-CPU cpuset half on each socket, 1 rank: share 24, the socket 0 part has 12 -> none
    assert select_gpu_local_cpus(nodes[:1], 0, set(range(36, 60)), cpu_socket=socket) is None
    # fewer allowed CPUs than ranks: the share is still one CPU, so never an empty set
    assert select_gpu_local_cpus(nodes, 0, {50, 51}, cpu_socket=socket) is None
    assert select_gpu_local_cpus(nodes, 2, {50, 51}, cpu_socket=socket) == {50, 51}
    # same cpuset, 2 ranks on different sockets: share 12, each socket part is exactly that
    assert select_gpu_local_cpus([nodes[0], nodes[2]], 0, set(range(36, 60)), cpu_socket=socket) == set(range(36, 48))
    assert select_gpu_local_cpus([nodes[0], nodes[2]], 1, set(range(36, 60)), cpu_socket=socket) == set(range(48, 60))


def test_gpu_cpu_affinity_from_config():
    """
    the startup glue: option off or a CPU device pins nothing;
    a single GPU pins its device index; distributed pins the local rank, sharing with the ranks on this host (here 1)
    """
    import socket
    from unittest import mock
    from returnn.config import Config
    import returnn.torch.distributed as dist_mod
    from returnn.torch.util.gpu_cpu_affinity import set_gpu_local_cpu_affinity_from_config

    assert "PT_DEVICE" not in os.environ
    with mock.patch("torch.cuda.is_available", return_value=True), mock.patch(
        "torch.cuda.current_device", return_value=0
    ), mock.patch("returnn.torch.util.gpu_cpu_affinity.set_gpu_local_cpu_affinity", return_value={0}) as set_affinity:
        set_gpu_local_cpu_affinity_from_config(Config({"device": "cuda", "gpu_local_cpu_affinity": False}))
        set_gpu_local_cpu_affinity_from_config(Config({"device": "cpu"}))
        set_affinity.assert_not_called()
        set_gpu_local_cpu_affinity_from_config(Config({"device": "cuda:1"}))
        set_affinity.assert_called_once_with(1, num_local_ranks=1)
        set_affinity.reset_mock()
        set_gpu_local_cpu_affinity_from_config(Config({"device": "gpu"}))  # bare cuda = the current device
        set_affinity.assert_called_once_with(0, num_local_ranks=1)
        set_affinity.reset_mock()

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        env = dict(
            MASTER_ADDR="127.0.0.1",
            MASTER_PORT=str(port),
            RANK="0",
            WORLD_SIZE="1",
            LOCAL_RANK="1",
            LOCAL_WORLD_SIZE="2",
        )
        init_info_key = "_RETURNN_TORCH_DISTRIBUTED_INIT_INFO"
        assert init_info_key not in os.environ and not dist_mod._is_set_up
        try:
            with mock.patch.dict(os.environ, env):
                set_gpu_local_cpu_affinity_from_config(
                    Config({"device": "cuda", "torch_distributed": {"backend": "gloo"}})
                )
            set_affinity.assert_called_once_with(1, num_local_ranks=1)
        finally:
            os.environ.pop(init_info_key, None)
            dist_mod._is_set_up, dist_mod._ctx = False, None
            if torch.distributed.is_initialized():
                torch.distributed.destroy_process_group()


def test_gpu_cpu_affinity_set():
    """the real thing on a GPU node: the affinity shrinks to CPUs local to the device, within the allowed set"""
    if not torch.cuda.is_available():
        raise unittest.SkipTest("needs CUDA")
    from returnn.torch.util.gpu_cpu_affinity import set_gpu_local_cpu_affinity, get_gpu_pci_id

    allowed = os.sched_getaffinity(0)
    try:
        pci_id = get_gpu_pci_id(0)
        assert os.path.isdir(f"/sys/bus/pci/devices/{pci_id}"), pci_id
        # as many ranks as visible GPUs, like a full-node job.
        # None only when even the socket is below the share (e.g. one visible GPU of a node, all CPUs allowed)
        n = torch.cuda.device_count()
        cpus = set_gpu_local_cpu_affinity(0, num_local_ranks=n)
        assert cpus is None or (cpus and cpus <= allowed)
        assert os.sched_getaffinity(0) == (cpus if cpus is not None else allowed)
        # the other ranks' sets are disjoint from this one or identical to it (shared), never overlapping otherwise
        for tid in os.listdir("/proc/self/task"):
            os.sched_setaffinity(int(tid), allowed)
        for rank in range(1, n):
            other = set_gpu_local_cpu_affinity(rank, num_local_ranks=n)
            assert other and cpus and (other == cpus or not (other & cpus)), (rank, cpus, other)
            for tid in os.listdir("/proc/self/task"):
                os.sched_setaffinity(int(tid), allowed)
        # the whole node for one rank: nothing local can cover that, so nothing is pinned
        for tid in os.listdir("/proc/self/task"):
            os.sched_setaffinity(int(tid), allowed)
        if cpus != allowed:
            assert set_gpu_local_cpu_affinity(0, num_local_ranks=1) is None
            assert os.sched_getaffinity(0) == allowed
        # more ranks than devices: nothing is pinned, no error
        assert set_gpu_local_cpu_affinity(0, num_local_ranks=n + 1) is None
        assert os.sched_getaffinity(0) == allowed
    finally:
        for tid in os.listdir("/proc/self/task"):
            os.sched_setaffinity(int(tid), allowed)


def test_depthwise_conv1d_triton_kernel_grad():
    """fwd and all grads of the Triton depthwise conv vs torch conv1d, small blocks force partial tiles"""
    if not torch.cuda.is_available():
        raise unittest.SkipTest("needs CUDA")
    try:
        from returnn.torch.util import depthwise_conv_triton as m
    except ImportError as exc:
        raise unittest.SkipTest(f"triton not available ({exc})")

    dev = "cuda"
    gen = torch.Generator(device="cpu").manual_seed(11)
    f32, bf16 = torch.float32, torch.bfloat16
    small, small_blocks = (3, 37, 70), (16, 32, 16, 32)
    cases = [
        (small, 5, 2, 2, f32, f32, small_blocks),
        (small, 32, 15, 16, f32, f32, small_blocks),
        (small, 4, 0, 0, f32, f32, small_blocks),
        (small, 7, 4, 4, f32, f32, small_blocks),
        (small, 32, 15, 16, bf16, f32, None),
        ((920, 24, 1024), 32, 15, 16, bf16, bf16, None),
        ((3, 20, 70), 32, 15, 16, f32, f32, small_blocks),
        ((3, 20, 70), 32, 0, 16, f32, f32, small_blocks),
        ((920, 24, 1024), 32, 0, 16, bf16, bf16, None),
        ((3, 1500, 300), 7, 3, 3, f32, f32, None),
        ((1, 4500, 300), 32, 15, 16, bf16, bf16, None),
    ]
    for shape, width, pad_l, pad_r, x_dtype, w_dtype, blocks in cases:
        n_batch, n_time, n_chan = shape
        x = torch.randn(shape, generator=gen).to(dev, x_dtype).requires_grad_(True)
        w = (torch.randn(n_chan, width, generator=gen) * 0.3).to(dev, w_dtype).requires_grad_(True)
        bias = torch.randn(2 * n_chan, generator=gen).to(dev)[::2].requires_grad_(True)
        n_time_out = n_time + pad_l + pad_r - width + 1
        opts = {"blocks": blocks} if blocks else {}
        out = m.depthwise_conv1d(x, w, bias, pad_l=pad_l, n_time_out=n_time_out, **opts)
        d_out = torch.randn(n_batch, n_time_out, n_chan, generator=gen).to(dev, x_dtype)
        out.backward(d_out)
        grads = [t.grad.clone() for t in (x, w, bias)]
        for t in (x, w, bias):
            t.grad = None
        x_ref = torch.nn.functional.pad(x.float().transpose(1, 2), (pad_l, pad_r))
        ref = torch.nn.functional.conv1d(x_ref, w.float()[:, None, :], bias, groups=n_chan).transpose(1, 2)
        tight = {"rtol": 1e-4, "atol": 1e-4}
        tol = tight if x_dtype == f32 else {"rtol": 2e-2, "atol": 2e-2}
        assert out.shape == ref.shape and out.dtype == x_dtype, (width, pad_l, out.shape, out.dtype)
        torch.testing.assert_close(out.float(), ref, **tol)
        ref.backward(d_out.float())
        for g, t, t_tol in zip(grads, (x, w, bias), (tol, tol, tight)):
            assert g.dtype == t.dtype, (width, g.dtype, t.dtype)
            torch.testing.assert_close(g.float(), t.grad.float(), **t_tol)


def test_depthwise_conv1d_triton_row_bounds():
    """
    with row bounds the sequences of a packed buffer are padded each on its own,
    bit-exact to the same sequences with zero frames between them, also traced
    """
    if not torch.cuda.is_available():
        raise unittest.SkipTest("needs CUDA")
    try:
        from returnn.torch.util import depthwise_conv_triton as m
    except ImportError as exc:
        raise unittest.SkipTest(f"triton not available ({exc})")
    from functorch.compile import aot_function, nop

    gen = torch.Generator(device="cpu").manual_seed(13)
    f32, bf16 = torch.float32, torch.bfloat16
    # the frames after every sequence: 3 frames between two slack runs, 20 and 1 without a frame between them
    lens, slack, n_chan, tail = [45, 0, 3, 20, 1, 33], [0, 2, 2, 0, 3, 0], 70, 37
    nan = float("nan")
    for width, dtype, blocks in [(32, bf16, None), (5, f32, (16, 32, 4, 32))]:
        pad_l, gap = (width - 1) // 2, width // 2
        gaps = [gap] * len(lens)
        opts = {"blocks": blocks} if blocks else {}

        def _buffer(seqs, gaps_, junk):
            parts = [part for seq, n in zip(seqs, gaps_) for part in (seq, seq.new_full((n, n_chan), junk))]
            return torch.cat(parts + [seqs[0].new_full((tail, n_chan), junk)]).to("cuda", dtype)[None]

        def _starts(gaps_):
            return [sum(lens[:i]) + sum(gaps_[:i]) for i in range(len(lens))]

        def _rows(gaps_):
            return torch.cat([torch.arange(s, s + n) for s, n in zip(_starts(gaps_), lens)]).cuda()

        x_seqs = [torch.randn(n, n_chan, generator=gen) for n in lens]
        d_seqs = [torch.randn(n, n_chan, generator=gen) for n in lens]
        w = (torch.randn(n_chan, width, generator=gen) * 0.3).to("cuda", dtype).requires_grad_(True)
        bias = torch.randn(n_chan, generator=gen).cuda().requires_grad_(True)
        # the reference: zero frames between the sequences and after them, as many as the filter reaches
        x_gap = _buffer(x_seqs, gaps, 0.0).requires_grad_(True)
        out_gap = m.depthwise_conv1d(x_gap, w, bias, pad_l=pad_l, n_time_out=x_gap.shape[1], **opts)
        grads_gap = torch.autograd.grad(out_gap, (x_gap, w, bias), _buffer(d_seqs, gaps, 0.0))
        # packed, with NaN in the frames outside the sequences, in the input and in the output gradient
        x = _buffer(x_seqs, slack, nan).requires_grad_(True)
        d_out = _buffer(d_seqs, slack, nan)
        n_time, rows, rows_gap, starts = x.shape[1], _rows(slack), _rows(gaps), _starts(slack)
        row_lo, row_hi = (torch.zeros(n_time, dtype=torch.int32, device="cuda") for _ in range(2))
        row_lo[rows] = torch.tensor([s for s, n in zip(starts, lens) for _ in range(n)]).int().cuda()
        row_hi[rows] = torch.tensor([s + n for s, n in zip(starts, lens) for _ in range(n)]).int().cuda()
        junk = torch.ones(n_time, dtype=torch.bool, device="cuda")
        junk[rows] = False

        def _conv(x_, w_, bias_, lo, hi):
            return m.depthwise_conv1d(x_, w_, bias_, pad_l=pad_l, n_time_out=n_time, row_lo=lo, row_hi=hi, **opts)

        def _loss(x_, w_, bias_, lo, hi, d_out_):
            return (_conv(x_, w_, bias_, lo, hi).float() * d_out_.float()).sum()

        out = _conv(x, w, bias, row_lo, row_hi)
        assert out.dtype == dtype and torch.equal(out[0, rows], out_gap[0, rows_gap]), (width, dtype)
        assert not out[0, junk].any(), (width, dtype)
        # the second reference: torch conv1d on every sequence alone
        seq_slices = [slice(s, s + n) for s, n in zip(starts, lens) if n]
        seqs_padded = [torch.nn.functional.pad(x[0, s].float().T[None], (pad_l, width - 1 - pad_l)) for s in seq_slices]
        w_torch = w.float()[:, None, :]
        ref = torch.cat([torch.nn.functional.conv1d(seq, w_torch, bias, groups=n_chan)[0].T for seq in seqs_padded])
        tight = {"rtol": 1e-4, "atol": 1e-4}
        tol = tight if dtype == f32 else {"rtol": 2e-2, "atol": 2e-2}
        torch.testing.assert_close(out[0, rows].float(), ref, **tol)
        grads_ref = torch.autograd.grad((ref * d_out[0, rows].float()).sum(), (x, w, bias))
        for loss in (_loss, aot_function(_loss, fw_compiler=nop, bw_compiler=nop)):
            gx, gw, gb = torch.autograd.grad(loss(x, w, bias, row_lo, row_hi, d_out), (x, w, bias))
            assert torch.equal(gx[0, rows], grads_gap[0][0, rows_gap]) and not gx[0, junk].any(), (width, dtype)
            for g, g_ref, g_tol in zip((gx, gw, gb), grads_ref, (tol, tol, tight)):
                torch.testing.assert_close(g.float(), g_ref.float(), **g_tol)
            # the row reduction is split by the buffer length, so the summation order differs
            torch.testing.assert_close(gw.float(), grads_gap[1].float(), rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(gb, grads_gap[2], rtol=1e-4, atol=1e-4)


def test_depthwise_conv1d_triton_guards():
    """a frozen filter skips the weight gradient kernel, second derivatives and invalid blocks or dtypes raise"""
    if not torch.cuda.is_available():
        raise unittest.SkipTest("needs CUDA")
    try:
        from returnn.torch.util import depthwise_conv_triton as m
    except ImportError as exc:
        raise unittest.SkipTest(f"triton not available ({exc})")
    from unittest import mock

    x = torch.randn(2, 9, 8, device="cuda", requires_grad=True)
    w = torch.randn(8, 3, device="cuda")
    with mock.patch.object(m.kernels, "dw_bwd_dw_window") as dw_kernel:
        m.depthwise_conv1d(x, w, None, pad_l=1, n_time_out=9).sum().backward()
    assert not dw_kernel.mock_calls and x.grad is not None, dw_kernel.mock_calls
    w.requires_grad_(True)
    out = m.depthwise_conv1d(x, w, None, pad_l=1, n_time_out=9)
    (gx,) = torch.autograd.grad(out.square().sum(), x, create_graph=True)
    try:
        (gx.square().sum() + w.sum()).backward()
    except RuntimeError as exc:
        assert "once_differentiable" in str(exc), exc
    else:
        raise AssertionError("a second derivative through the conv must raise")
    for args, opts in (((x.double(), w.double()), {}), ((x, w), {"blocks": (0, 32, 16, 32)})):
        try:
            m.depthwise_conv1d(*args, None, pad_l=1, n_time_out=9, **opts)
        except AssertionError:
            pass
        else:
            raise AssertionError(f"dtype {args[0].dtype} with {opts} must raise")


def test_depthwise_conv1d_triton_short_window_row_kernels():
    """a window no longer than the filter runs the row loops for the forward and the input gradient"""
    if not torch.cuda.is_available():
        raise unittest.SkipTest("needs CUDA")
    try:
        from returnn.torch.util import depthwise_conv_triton as m
    except ImportError as exc:
        raise unittest.SkipTest(f"triton not available ({exc})")
    from unittest import mock

    x = torch.randn(4, 24, 64, device="cuda", requires_grad=True)
    w = torch.randn(64, 32, device="cuda")
    with mock.patch.object(m.kernels, "dw_fwd_window") as fwd, mock.patch.object(m.kernels, "dw_bwd_dx_window") as dx:
        m.depthwise_conv1d(x, w, None, pad_l=0, n_time_out=9).sum().backward()
    assert not fwd.mock_calls and not dx.mock_calls, (fwd.mock_calls, dx.mock_calls)
    assert x.grad is not None


def test_depthwise_conv1d_triton_weight_grad_scratch_independent_of_rows():
    """the weight gradient sums over the rows inside each program, so its f32 scratch does not grow with the rows"""
    if not torch.cuda.is_available():
        raise unittest.SkipTest("needs CUDA")
    try:
        from returnn.torch.util import depthwise_conv_triton as m
    except ImportError as exc:
        raise unittest.SkipTest(f"triton not available ({exc})")

    import gc

    blocks = (m.kernels.BLOCK_R_WINDOW, m.kernels.BLOCK_C_WINDOW) * 2
    peaks = []
    for n_batch in (500, 2000):
        x = torch.randn(n_batch, 24, 256, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(256, 32, device="cuda", dtype=torch.bfloat16)
        d_out = torch.randn(n_batch, 24, 256, device="cuda", dtype=torch.bfloat16)
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_stats()["requested_bytes.all.current"]
        m._launch_bwd(x, w, d_out, has_bias=True, pad_l=15, blocks=blocks, need_dx=False, need_dw_db=True)
        torch.cuda.synchronize()
        peaks.append(torch.cuda.memory_stats()["requested_bytes.all.peak"] - base)
    assert peaks[0] == peaks[1], peaks


def test_ctc_fsa_cache_scoped_to_static_traceable_step():
    """
    The FSA cache serves the aux heads within one step, but never across static traceable steps:
    e.g. the warm run before the CUDA graph capture runs on the same targets buffer at the same version,
    and its FSA must not enter the graph.
    """
    import returnn.frontend as rf
    from returnn.torch.util import native_op

    targets = torch.tensor([[1, 2, 2, 3, 0], [2, 3, 0, 0, 0]], dtype=torch.int32)
    seq_lens = torch.tensor([4, 2], dtype=torch.int32)
    kwargs = dict(targets=targets, seq_lens=seq_lens, blank_idx=4)
    eager = native_op.get_ctc_fsa_fast_bw(**kwargs)
    assert native_op.get_ctc_fsa_fast_bw(**kwargs)[0] is eager[0], "eager: the heads share the FSA"
    steps = []
    for _ in range(2):  # e.g. the warm run, then the capture
        with rf.set_static_traceable_ctx():
            fsa = native_op.get_ctc_fsa_fast_bw(**kwargs)
            assert native_op.get_ctc_fsa_fast_bw(**kwargs)[0] is fsa[0], "within one step, the heads share the FSA"
        steps.append(fsa)
    assert steps[0][0] is not eager[0], "no eager FSA enters a step"
    assert steps[1][0] is not steps[0][0], "no FSA crosses steps"
    assert native_op.get_ctc_fsa_fast_bw(**kwargs)[0] is not steps[1][0], "no FSA leaks out of a step"


def test_ctc_fsa_cache_traced_step():
    """
    Like the compiled step of torch_cuda_graph: traced under static traceable,
    with the real targets buffer under an active fake mode.
    The heads share the trace-time FSA, and it never meets an eager FSA in either direction.
    """
    if not hasattr(torch.library, "register_fake"):
        raise unittest.SkipTest("torch.library.register_fake not available (torch < 2.4)")
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
    import returnn.frontend as rf
    from returnn.torch.util import native_op

    targets = torch.tensor([[1, 2, 2, 3, 0], [2, 3, 0, 0, 0]], dtype=torch.int32)
    seq_lens = torch.tensor([4, 2], dtype=torch.int32)
    kwargs = dict(targets=targets, seq_lens=seq_lens, blank_idx=4)
    eager = native_op.get_ctc_fsa_fast_bw(**kwargs)
    with rf.set_static_traceable_ctx(), FakeTensorMode(allow_non_fake_inputs=True):
        traced = native_op.get_ctc_fsa_fast_bw(**kwargs)
        assert isinstance(traced[0], FakeTensor), "no eager FSA enters the trace"
        assert native_op.get_ctc_fsa_fast_bw(**kwargs)[0] is traced[0], "within the trace, the heads share the FSA"
    after = native_op.get_ctc_fsa_fast_bw(**kwargs)
    assert not isinstance(after[0], FakeTensor), "no trace-time FSA leaks out"
    torch.testing.assert_close(after, eager)


def _graph_capture_looped_step(*, feat: int, graph_opts: Dict[str, Any]):
    """
    A shared block applied a variable number of times, as in mixed-depth training,
    with the number of passes from the step variant of torch_cuda_graph, 4 without variants.

    :return: the captured train step; the block weight and bias; the step variants the model saw
    """
    import returnn.frontend as rf
    from returnn.tensor import Tensor, TensorDict, Dim, batch_dim
    from returnn.torch.frontend.bridge import rf_module_to_pt_module
    from returnn.torch.util.graph_capture import GraphCapturedTrainStep, current_step_variant

    rf.select_backend_torch()
    time_dim = Dim(None, name="time")  # fresh per test: the capacity gets set on it
    feat_dim = Dim(feat, name="feat")
    variants_seen = []

    class _Model(rf.Module):
        def __init__(self):
            super().__init__()
            self.block = rf.Linear(feat_dim, feat_dim)

        def __call__(self, x: Tensor) -> Tensor:
            passes = current_step_variant()
            variants_seen.append(passes)
            if passes is None:
                passes = 4
            for _ in range(passes):
                x = x + rf.tanh(self.block(x))
            return x

    model = _Model()
    pt_model = rf_module_to_pt_module(model).to("cuda")

    def _run_step(extern_data: TensorDict, *, step: Tensor, epoch: Tensor, epoch_continuous: Tensor):
        rf.init_train_step_run_ctx(train_flag=True, step=step, epoch=epoch, epoch_continuous=epoch_continuous)
        with rf.set_default_device_ctx("cuda"):
            out = model(extern_data["data"])
            rf.reduce_sum(out * out, axis=out.dims).mark_as_loss("loss")

    step_ = GraphCapturedTrainStep(
        opts={"mask_padding_seqs": True, "compile": True, **graph_opts},
        extern_data_template=TensorDict(
            {"data": Tensor("data", dims=[batch_dim, time_dim, feat_dim], dtype="float32")}
        ),
        device="cuda",
        float_dtype=None,
        params=list(pt_model.parameters()),
        run_step=_run_step,
        rf_params=list(model.parameters()),
    )
    return step_, (model.block.weight.raw_tensor, model.block.bias.raw_tensor), variants_seen


def _graph_capture_looped_ref_loss(
    data: torch.Tensor, seq_lens: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, *, passes: int
) -> torch.Tensor:
    """plain torch reference of the step of :func:`_graph_capture_looped_step`, in the dtype of the weight"""
    x = data.to(weight)
    for _ in range(passes):
        x = x + torch.tanh(x @ weight + bias)
    mask = torch.arange(x.shape[1], device=x.device)[None, :] < seq_lens.to(x.device)[:, None]
    return (x.square() * mask[:, :, None]).sum()


def test_graph_capture_step_variants():
    """
    torch_cuda_graph "variants": every step replays the graph of the selected variant.
    Per step, loss and grads match a float64 reference with that number of passes, and a second replay exactly.
    The grads stay in the same buffers for all variants, so a captured optimizer step is captured only once,
    and the params after the mixed steps match an eager training over the same sequence of pass counts.
    """
    if not torch.cuda.is_available():
        raise unittest.SkipTest("needs CUDA")
    from returnn.torch.util.graph_capture import current_step_variant
    from returnn.torch.util.optimizer_step import OptimizerStep

    passes_per_step = [4, 1, 2, 2, 1, 4, 2, 1]
    seq_lens_per_step: List[List[int]] = [[11, 5, 8], [3, 9], [7, 7, 2], [10], [6, 11, 1], [4, 8], [9, 2, 5], [11, 3]]

    def _select(*, global_train_step: int, **_kwargs) -> int:
        return passes_per_step[global_train_step]

    step, params, variants_seen = _graph_capture_looped_step(
        feat=7,
        graph_opts={
            "batch_size_bound": 3,
            "dim_capacity": {"data": 11},
            "variants": {"values": [1, 2, 4], "select": _select},
        },
    )
    try:
        opt_step = OptimizerStep(optimizer=torch.optim.AdamW(params, lr=1e-3, capturable=True), opts={"compile": False})
        ref_params = [p.detach().clone().requires_grad_() for p in params]
        ref_opt = torch.optim.AdamW(ref_params, lr=1e-3, capturable=True)
        grad_ptrs = [p.grad.data_ptr() for p in params]
        rng = torch.Generator()
        rng.manual_seed(42)
        for i, (passes, seq_lens) in enumerate(zip(passes_per_step, seq_lens_per_step)):
            data = torch.randn(len(seq_lens), max(seq_lens), 7, generator=rng)
            seq_lens = torch.tensor(seq_lens, dtype=torch.int32)
            batch = {"data": data, "data:seq_len": seq_lens}
            res = []
            for _ in range(2):
                ctx = step.run_train_step(batch, global_train_step=i, epoch=1, epoch_continuous=None)
                res.append([ctx.losses["loss"].get_summed_loss().raw_tensor.clone()] + [p.grad.clone() for p in params])
            assert all(torch.equal(a, b) for a, b in zip(*res)), f"step {i}: replays differ"
            assert [p.grad.data_ptr() for p in params] == grad_ptrs
            assert current_step_variant() is None
            params64 = [p.detach().double().requires_grad_() for p in params]
            loss_ref = _graph_capture_looped_ref_loss(data.cuda(), seq_lens, *params64, passes=passes)
            refs = [loss_ref.detach()] + list(torch.autograd.grad(loss_ref, params64))
            for name, x, x_ref in zip(["loss", "weight", "bias"], res[0], refs):
                torch.testing.assert_close(
                    x,
                    x_ref.float(),
                    rtol=1e-4,
                    atol=1e-4 * float(x_ref.abs().max()),
                    msg=lambda m: f"step {i}, {passes} passes, {name}: {m}",
                )
            opt_step.step()
            ref_opt.zero_grad()
            _graph_capture_looped_ref_loss(data.cuda(), seq_lens, *ref_params, passes=passes).backward()
            ref_opt.step()
        assert set(variants_seen) == {1, 2, 4}, variants_seen
        assert opt_step._num_captures == 1
        for name, p, p_ref in zip(["weight", "bias"], params, ref_params):
            torch.testing.assert_close(p, p_ref, rtol=1e-4, atol=1e-4, msg=lambda m: f"{name}: {m}")
    finally:
        step.release()


@unittest.skipIf(torch.__version__ < (2, 12), "the compiled step is only cached with torch >= 2.12")
def test_graph_capture_step_variants_inductor_disk_cache():
    """
    torch_cuda_graph "variants": the second compile of the same variants is a hit in Inductor's on-disk cache
    for the program of every variant, and the cached programs give exactly the same loss and grads.
    """
    if not torch.cuda.is_available():
        raise unittest.SkipTest("needs CUDA")
    import tempfile
    from unittest import mock

    # noinspection PyProtectedMember
    from torch._dynamo.utils import counters

    values = [1, 2, 4]

    def _select(*, global_train_step: int, **_kwargs) -> int:
        return values[global_train_step]

    def _counters() -> Tuple[int, ...]:
        return tuple(
            counters["inductor"][f"fxgraph_cache_{kind}"] + counters["aot_autograd"][f"autograd_cache_{kind}"]
            for kind in ["miss", "hit", "bypass"]
        )

    rng = torch.Generator()
    rng.manual_seed(42)
    batch = {"data": torch.randn(3, 11, 7, generator=rng), "data:seq_len": torch.tensor([11, 5, 8], dtype=torch.int32)}
    init_params = None
    res = []
    stats = [_counters()]
    with tempfile.TemporaryDirectory(prefix="inductor-disk-cache-test-") as cache_dir:
        with mock.patch.dict(os.environ, {"TORCHINDUCTOR_CACHE_DIR": cache_dir}):
            for _ in range(2):
                step, params, _ = _graph_capture_looped_step(
                    feat=7,
                    graph_opts={
                        "batch_size_bound": 3,
                        "dim_capacity": {"data": 11},
                        "variants": {"values": values, "select": _select},
                    },
                )
                try:
                    with torch.no_grad():
                        if init_params is None:
                            init_params = [p.clone() for p in params]
                        for p, p_init in zip(params, init_params):
                            p.copy_(p_init)
                    res.append([])
                    for i in range(len(values)):
                        ctx = step.run_train_step(batch, global_train_step=i, epoch=1, epoch_continuous=None)
                        res[-1].append(ctx.losses["loss"].get_summed_loss().raw_tensor.clone())
                        res[-1] += [p.grad.clone() for p in params]
                finally:
                    step.release()
                stats.append(_counters())
    (miss0, hit0, bypass0), (miss1, hit1, _), (miss2, hit2, bypass2) = stats
    assert bypass2 == bypass0, stats
    assert miss1 - miss0 >= len(values) and hit1 == hit0, stats
    assert miss2 == miss1 and hit2 - hit1 >= len(values), stats
    assert all(torch.equal(a, b) for a, b in zip(*res)), "loss or grads differ with the cached programs"


def test_graph_capture_step_variants_shared_pool():
    """
    torch_cuda_graph "variants": the graphs of all variants share one pool,
    about as large as the pool of the largest variant alone, not the sum over the variants.
    """
    if not torch.cuda.is_available():
        raise unittest.SkipTest("needs CUDA")
    from returnn.torch.util.graph_capture import graph_pools_reserved

    def _select(*, global_train_step: int, **_kwargs) -> int:
        return 1 + global_train_step % 4

    batch = {"data": torch.randn(16, 1024, 256), "data:seq_len": torch.full([16], 1024, dtype=torch.int32)}
    pools = {}
    for name, opts in [("single", {}), ("variants", {"variants": {"values": [1, 2, 3, 4], "select": _select}})]:
        # the traced step with eager kernels, Inductor would only add compile time here
        step, _, _ = _graph_capture_looped_step(
            feat=256,
            graph_opts={"batch_size_bound": 16, "dim_capacity": {"data": 1024}, "debug_aot_eager": True, **opts},
        )
        try:
            step.run_train_step(batch, global_train_step=0, epoch=1, epoch_continuous=None)
            pools[name] = graph_pools_reserved()
        finally:
            step.release()
    assert 0 < pools["single"] and pools["variants"] < 1.25 * pools["single"], pools


def test_cuda_graph_capture_no_garbage_collection():
    """
    No automatic garbage collection inside a capture:
    it would run finalizers there, and a finalizer can make capture-unsafe CUDA calls
    (e.g. ``CompiledKernel.__del__`` of Triton >= 3.8 unloads the CUDA module), which invalidate the capture.
    The collector is back in its previous state after the capture, also when the capture raises.
    """
    import gc
    from returnn.torch.util.capture_lock import cuda_graph_capture

    if not torch.cuda.is_available():
        raise unittest.SkipTest("needs CUDA")
    state = {"capturing": False}
    finalized = []  # per finalizer: whether it ran during the capture

    class _Garbage:
        def __init__(self):
            self.cycle = self

        def __del__(self):
            finalized.append(state["capturing"])

    class _Error(Exception):
        pass

    x = torch.zeros(8, device="cuda")
    gc_was_enabled = gc.isenabled()
    try:
        for gc_enabled in [True, False]:
            (gc.enable if gc_enabled else gc.disable)()
            finalized.clear()
            x.zero_()
            graph = torch.cuda.CUDAGraph()
            with cuda_graph_capture(graph):
                state["capturing"] = True
                _Garbage()
                junk = [[i] for i in range(100_000)]  # enough container allocations for automatic collections
                x.add_(1)
                state["capturing"] = False
            assert gc.isenabled() == gc_enabled
            del junk
            gc.collect()
            assert finalized == [False], f"gc enabled {gc_enabled}: finalizer during the capture: {finalized}"
            graph.replay()
            assert torch.equal(x.cpu(), torch.ones(8))

            try:
                with cuda_graph_capture(torch.cuda.CUDAGraph()):
                    x.add_(1)
                    raise _Error()
            except _Error:
                pass
            assert gc.isenabled() == gc_enabled
    finally:
        (gc.enable if gc_was_enabled else gc.disable)()
