"""
Whole-train-step CUDA-graph capture for the torch engine ("graph replay training").

The whole train step -- extern data construction, the user train step function
(model forward incl e.g. SpecAugment), losses, and backward --
is captured once into a CUDA graph and then replayed per step,
eliminating all per-step Python/kernel-launch overhead of that region.
The optimizer step runs outside the graph on the static gradient buffers,
or in-graph with "capture_optimizer".

Config, e.g.::

    torch_cuda_graph = {
        "batch_size_bound": 200,        # max seqs per batch; smaller batches get zero-length padding seqs:
                                        # always filled up to it
        "mask_padding_seqs": True,      # the batch dim keeps the real batch size as dyn size (capacity = the bound),
                                        # so the padding seqs stay masked, also after e.g. appending EOS to targets
                                        # (default from behavior version 36 on)
        "dim_capacity": {"data": 3000, "classes": 300},  # bound of the dynamic (time) dim per data key
        "packed_total_bound": {"data": 500_000},  # optional: tighter bound of the packed (gapped) total per key
        "partitioned": True,  # optional: fw/bwd-partitioned compile (min-cut remat) instead of one whole-step graph
        "activation_memory_budget": 0.9,  # optional, with "partitioned": save-vs-recompute knob (1.0 = save all)
        "warmup_steps": 0,              # eager steps before capture (default 0: lazy state created directly)
        "capture_optimizer": True,      # grad clip + optimizer step in-graph (needs capturable optimizer)
        "compile": True,                # Inductor-codegen the whole step first, then capture that
        "capture": True,                # False (with compile): run the compiled step eagerly, no graph
        "segmented": True,              # optional: capture the first of train_step.graph_segments as a forward
                                        # and a backward graph, run the second eagerly in between at the batch's
                                        # own shapes (for a middle part whose sizes no static buffer should hold)
        "variants": {...},              # optional: several step programs, one selected per step, see below
    }

``batch_size_bound`` and ``dim_capacity`` default to the config options ``max_seqs`` and ``max_seq_length``
where those are set, see :func:`bounds_from_config`.

Step variants: a train step whose op sequence is chosen per step from a small set,
e.g. the number of passes through a shared block (mixed-depth training), cannot be one captured program.
With ``"variants": {"values": [1, 2, 3, 4], "select": select}``,
every value gets its own compiled program and its own CUDA graph.
``select(*, global_train_step: int, **_kwargs)`` returns the value of the given step,
and must only depend on the step, so that all ranks of a distributed training select the same.
The model reads the value via :func:`current_step_variant` (set while a program is traced), e.g.::

    passes = current_step_variant()
    if passes is None:  # no variants, e.g. eval
        passes = self.num_passes

The graphs share one memory pool, sized by the first captured one,
so the values must be in increasing order of the memory they need.
Requires "compile" and "capture", and excludes "partitioned", "capture_optimizer" and "warmup_steps" > 0.

Requirements (asserted):

- ``accum_grad_multiple_step == 1``, no grad scaler, no DDP, no hot reloading.
- The batch is filled up to ``batch_size_bound`` with zero-length padding seqs.
  With ``mask_padding_seqs``, the batch dim has the bound as capacity and the real batch size as dyn size,
  so the padding seqs are masked.
  Without, the batch dim is static (= ``batch_size_bound``),
  and the padding seqs are not distinguishable from real empty seqs:
  normalize by lengths, not by the batch-axis size (which counts the padding).
- No eval epochs in the same process yet
  (the declared capacities live on the global template dims).
- The train step must be static traceable: bounded shapes and control flow,
  no host reads of device values.
- Every batch must fit the declared bounds (asserted per step).

Mechanics: the only graph inputs are static buffers
(per key a capacity-padded data buffer and a device seq-lens buffer,
plus a step, an epoch and a continuous epoch scalar);
per step the batch is copied in and the graph replayed.
The extern data is rebuilt around these buffers with the template dims reset,
so the whole layout chain computes in-graph from the lens buffers
and one graph replays across varying batch sizes and lengths.
Details at the code: warmup/lazy state (:func:`_materialize_optimizer_state`),
stream discipline and grad buffers (:func:`run_train_step`).

Compile cache: with "compile" and torch >= 2.12, Inductor's on-disk cache stores the compiled step
(with "variants" the program of every variant, and also the compiled step of :mod:`.optimizer_step`),
so a later process with the same step skips the Inductor compile.
The default cache dir is in the temp dir, which is often per job on a cluster:
set the env var ``RETURNN_CACHE_DIR`` (or ``TORCHINDUCTOR_CACHE_DIR``) to a persistent dir
to reuse the compiled step across jobs.
"""

from __future__ import annotations
from typing import Optional, Union, Any, Callable, Dict, List, Tuple
from contextlib import contextmanager
import gc
import hashlib
import os
import numpy
import torch

from returnn.util.basic import CollectionReadCheckCovered, BehaviorVersion, get_fwd_compat_kwargs, get_cache_dir
from returnn.tensor import Tensor, TensorDict, Dim
import returnn.frontend as rf
from returnn.frontend.run_ctx import RunCtx, Loss

from .capture_lock import capture_lock, cuda_graph_capture

# noinspection PyProtectedMember
from ..data.extern_data import get_batch_dim_from_extern_data, _get_dyn_dims_from_extern_data

__all__ = ["GraphCapturedTrainStep", "graph_pools_reserved", "bounds_from_config", "inductor_fw_compiler"]


def bounds_from_config(opts: Dict[str, Any], *, config, extern_data_template: TensorDict) -> Dict[str, Any]:
    """
    Completes the bounds of the capture with what the batching options of the config already imply:
    ``max_seqs`` is the batch bound, ``max_seq_length`` (per key or one value for all)
    the capacity of every dynamic dim it covers. Explicit options win.

    :param opts: the ``torch_cuda_graph`` config dict
    :param config: the RETURNN config
    :param extern_data_template:
    :return: a completed copy of opts
    """
    opts = dict(opts)
    if "batch_size_bound" not in opts and config.int("max_seqs", -1) > 0:
        opts["batch_size_bound"] = config.int("max_seqs", -1)

    max_seq_length = config.typed_value("max_seq_length", None) or config.int("max_seq_length", None)
    dim_capacity = dict(opts.get("dim_capacity", {}))
    for k, data in extern_data_template.data.items():
        if k in dim_capacity or len(data.dims) < 2 or data.dims[1].dimension is not None:
            continue
        if isinstance(max_seq_length, dict):
            if k in max_seq_length:
                dim_capacity[k] = int(max_seq_length[k])
        elif isinstance(max_seq_length, (int, float)) and max_seq_length > 0:
            dim_capacity[k] = int(max_seq_length)
    if dim_capacity:
        opts["dim_capacity"] = dim_capacity
    return opts
__all__ = [
    "GraphCapturedTrainStep",
    "current_step_variant",
    "graph_pools_reserved",
    "inductor_fw_compiler",
    "inductor_disk_cache_ctx",
]

_current_step_variant = None


def current_step_variant() -> Any:
    """
    :return: with opts "variants" of ``torch_cuda_graph`` (see the module docstring),
        while the program of a variant is traced: the value of that variant.
        Otherwise None (no variants, eager training, eval).
    """
    return _current_step_variant


# bytes reserved by the current CUDA-graph private pool, set after capture,
# for the engine memory log (single active graph per engine; a recapture overwrites)
_graph_pools_reserved = 0


def graph_pools_reserved() -> int:
    """
    :return: bytes reserved by live CUDA-graph private pools:
        replay working memory, freed as tensors, thus invisible in (max_)memory_allocated
    """
    return _graph_pools_reserved


_inductor_workarounds_applied = False


def _patch_inductor_nan_asserts_nan_only() -> None:
    """
    Inductor's nan_asserts check isnan and isinf,
    but inf is legitimate here (mask fill values, -log 0 lattice scores):
    only NaN indicates a defect.
    Replace the two emitters (torch 2.7 internals) with NaN-only versions
    that also name the buffer in the assert message.
    """
    global _inductor_nan_asserts_patched
    if _inductor_nan_asserts_patched:
        return
    import sympy

    # noinspection PyProtectedMember
    from torch._inductor import ir

    # noinspection PyProtectedMember
    from torch._inductor.codegen.common import TensorArg

    # noinspection PyProtectedMember
    from torch._inductor.codegen.triton import TritonKernel

    # noinspection PyProtectedMember
    from torch._inductor.codegen.wrapper import PythonWrapperCodegen

    # noinspection PyProtectedMember
    from torch._inductor.virtualized import V

    def codegen_input_nan_asserts(self) -> None:
        """patched PythonWrapperCodegen method: nan-only input asserts (inf = legitimate mask values)"""
        self.prefix.writeline("# make sure graph inputs are not nan (inf is legitimate: mask values)")
        for name, buf in self.get_graph_inputs().items():
            if isinstance(buf, (sympy.Expr, ir.TorchBindObject)):
                continue
            self.prefix.writeline(f"assert not {name}.isnan().any().item(), {name!r}")

    def codegen_nan_check(self) -> None:
        """patched TritonKernel method: nan-only asserts, with the buffer name in the message"""
        wrapper = V.graph.wrapper_code
        _, call_args, arg_signatures, _ = self.args.python_argdefs()
        for arg, arg_signature in zip(call_args, arg_signatures):
            if isinstance(arg_signature, TensorArg):
                assert not V.graph.cpp_wrapper  # python wrapper only here
                if _nan_check_report_mode:
                    # report-only, no abort: the culprit is the buffer whose NaN pattern
                    # changes at the failing call (masked-lane NaNs stay constant)
                    wrapper.writeline(f"_n_ = {arg}.isnan().sum().item() if {arg}.is_floating_point() else 0")
                    wrapper.writeline(f"_n_ and print('NANREP', {arg!r}, _n_, flush=True)")
                    if arg in _nan_dump_buffer_names:
                        # overwritten every call: after a crash the file holds the failing call's value
                        wrapper.writeline(f"torch.save({arg}.clone(), 'nan-dump-{arg}.pt')")
                else:
                    wrapper.writeline(f"assert not {arg}.isnan().any().item(), {arg!r}")

    PythonWrapperCodegen.codegen_input_nan_asserts = codegen_input_nan_asserts
    TritonKernel.codegen_nan_check = codegen_nan_check
    _inductor_nan_asserts_patched = True


_inductor_nan_asserts_patched = False
_nan_check_report_mode = False
_nan_dump_buffer_names = ()


class _NanTraceMode:
    """
    TorchDispatchMode raising at the first aten op whose float output contains NaN
    (a host sync per op: one-step debug only).
    Flash varlen is allowlisted (filler rows are NaN by construction, cleaned after);
    -inf mask values are legal, so only NaN is checked.
    """

    def __new__(cls):
        # noinspection PyProtectedMember
        from torch.utils._python_dispatch import TorchDispatchMode

        class _Mode(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                del types  # required by __torch_dispatch__
                out = func(*args, **(kwargs or {}))
                fname = str(func)
                # allocations are uninitialized by design; flash filler/tail rows are
                # NaN by construction (cleaned right after, see the guard);
                # alias/copy ops cannot create NaN (detection moves to the first compute op)
                _skip = (
                    "flash_attention",
                    "empty",
                    "resize",
                    "detach",
                    "view",
                    "alias",
                    "transpose",
                    "permute",
                    "expand",
                    "clone",
                    "_to_copy",
                    "copy_",
                    "slice",
                    "select",
                    "squeeze",
                    "unsqueeze",
                    "reshape",
                    "contiguous",
                    "t.default",
                )
                if any(s in fname for s in _skip):
                    return out
                outs = out if isinstance(out, (tuple, list)) else [out]
                for t in outs:
                    if isinstance(t, torch.Tensor) and t.is_floating_point() and t.isnan().any():
                        shapes = [tuple(a.shape) for a in args if isinstance(a, torch.Tensor)]
                        raise RuntimeError(f"_NanTraceMode: NaN from {func} (arg shapes {shapes})")
                return out

        return _Mode()


def _patch_zero_init_generated_buffers() -> None:
    """
    Debug: zero-fill every generated-code allocation.
    Bound-regime buffers have garbage tails,
    and fusion can move a reduction across the masking;
    clean with zero-fill vs broken without = uninitialized read.
    Must be applied before compile/cache-load (``empty_strided_cuda`` binds at load).
    """
    global _zero_init_buffers_patched
    if _zero_init_buffers_patched:
        return
    # noinspection PyProtectedMember
    import torch._C._dynamo.guards as _guards

    # noinspection PyProtectedMember,PyUnresolvedReferences
    orig = _guards._empty_strided_cuda

    def _empty_strided_cuda_zeroed(*args, **kwargs) -> torch.Tensor:
        t = orig(*args, **kwargs)
        t.zero_()
        return t

    _guards._empty_strided_cuda = _empty_strided_cuda_zeroed
    _zero_init_buffers_patched = True


_zero_init_buffers_patched = False


def _apply_inductor_workarounds():
    """
    torch 2.7 Inductor issues hit by the compiled whole step:

    - aten.searchsorted lowers to an inline ops.bucketize;
      fused into a reduction's inner_fn its read is a StarDep -> LoweringException.
      Extern-kernel fallback instead.
    - Inductor's philox RNG derives per-call seeds host-side,
      which a capture would freeze (dropout masks repeated across replays).
      fallback_random routes RNG through the aten kernels,
      whose generator state the capture registers; each replay draws fresh.
    - The addmm fusion pattern checks shapes but not dtypes.
      Mixed dtypes are legal for the matched add (promotion, e.g. bf16 mm + f32 bias
      under AMP from RF Linear) but not for addmm -> RuntimeError at run time.
      Wrap the patterns' extra_check to require equal dtypes.
    - The flash varlen extern kernels need a contiguous last dim,
      and their sdpa_constraint misses the 3-dim (varlen, cu_seqlens) case:
      Inductor fuses away the contiguous clones of q/k -> RuntimeError at run time.
      Constrain to the fx strides, which were flash-legal.
    """
    global _inductor_workarounds_applied
    if _inductor_workarounds_applied:
        return

    # noinspection PyProtectedMember
    from torch._inductor import lowering, decomposition, config as inductor_config

    for overload in (torch.ops.aten.searchsorted.Tensor, torch.ops.aten.searchsorted.Scalar):
        lowering.lowerings.pop(overload, None)
        decomposition.decompositions.pop(overload, None)
        lowering.make_fallback(overload)
    inductor_config.fallback_random = True

    # noinspection PyProtectedMember
    for overload in (
        torch.ops.aten._flash_attention_forward.default,
        torch.ops.aten._flash_attention_backward.default,
    ):
        lowering.add_layout_constraint(overload, lowering.constrain_to_fx_strides)

    # noinspection PyProtectedMember
    import torch._inductor.fx_passes.post_grad as post_grad

    num_patched = 0
    for entries in post_grad.pass_patterns[2].patterns.values():
        for entry in entries:
            if getattr(getattr(entry, "handler", None), "__name__", None) != "addmm":
                continue
            orig_check = entry.extra_check

            def _addmm_equal_dtypes_check(match, _orig_check=orig_check):
                """the fused addmm requires equal dtypes, the matched add does not (promotion)"""
                mat1, mat2 = match.args
                nodes = [match.kwargs["inp"], mat1, mat2]
                vals = [n.meta.get("val") for n in nodes if isinstance(n, torch.fx.Node)]
                if len({v.dtype for v in vals if isinstance(v, torch.Tensor)}) > 1:
                    return False
                return _orig_check(match)

            entry.extra_check = _addmm_equal_dtypes_check
            num_patched += 1
    assert num_patched, "Inductor addmm fusion patterns not found (torch internals changed?)"

    _register_smoothed_ce_bwd_pattern()

    _inductor_workarounds_applied = True


def inductor_fw_compiler(backend: Optional[Callable] = None) -> Callable:
    """
    :param backend: the fw compiler for ``aot_function``, default Inductor's ``compile_fx``
    :return: the fw compiler, for an inference-style graph (no fw/bwd partitioning)

    torch >= 2.11: compile_fx's compat wrapper declares _boxed_call=True
    but re-wraps an already-boxed args list, so the generated runner sees [[args]];
    call it star-unpacked instead, while the shim stays boxed towards aot_function.
    Any other backend (e.g. the boxed ``nop`` of opts "debug_aot_eager") is returned as is.
    """
    # noinspection PyProtectedMember
    from torch._inductor.compile_fx import compile_fx

    if backend is None:
        backend = compile_fx
    if torch.__version__ < (2, 11) or backend is not compile_fx:
        return backend

    def _compile_fx_call_unboxed(gm, example_inputs):
        """compile via compile_fx, call the result star-unpacked"""
        compiled = backend(gm, example_inputs)

        def _call(args):
            return compiled(*args)

        _call._boxed_call = True
        return _call

    return _compile_fx_call_unboxed


def _register_smoothed_ce_bwd_pattern() -> None:
    """
    Rewrite the label-smoothed sparse-CE backward chain
    (gather backward -> :func:`scaled_gradient_ext` -> _log_softmax_backward_data)
    into its closed form: the accumulator has one nonzero per row,
    so its row reductions are analytic;
    no dense intermediates (~2 GiB f32 per CE head saved).
    No marker op; a guard test asserts the match survives torch upgrades.
    """
    # noinspection PyProtectedMember
    import torch._inductor.fx_passes.post_grad as post_grad

    # noinspection PyProtectedMember
    from torch._inductor.pattern_matcher import CallFunction, Ignored, KeywordArg, register_graph_pattern

    aten = torch.ops.aten
    # the post-grad aten emission of the chain (dumped ground truth, see the project notes);
    # hand-built pattern: the full() size list and the smoothing scalars are wildcards
    full = CallFunction(
        aten.full.default, Ignored(), 0, dtype=Ignored(), layout=Ignored(), device=Ignored(), pin_memory=Ignored()
    )
    unsq = CallFunction(aten.unsqueeze.default, KeywordArg("neg_up"), 1)
    scat = CallFunction(aten.scatter_add.default, full, 1, KeywordArg("idx"), unsq, _users=2)
    mul = CallFunction(aten.mul.Tensor, scat, KeywordArg("factor"))
    abs1 = CallFunction(aten.abs.default, scat)
    sum1 = CallFunction(aten.sum.dim_IntList, abs1, Ignored(), True)
    mul1 = CallFunction(aten.mul.Tensor, sum1, KeywordArg("shift"))
    add = CallFunction(aten.add.Tensor, mul, mul1, _users=2)
    sum2 = CallFunction(aten.sum.dim_IntList, add, Ignored(), True)
    mul2 = CallFunction(aten.mul.Tensor, KeywordArg("exp_lp"), sum2)
    pat = CallFunction(aten.sub.Tensor, add, mul2)

    @register_graph_pattern(pat, pass_dict=post_grad.pass_patterns[1])
    def _smoothed_ce_bwd_repl(match, *, neg_up, idx, factor, shift, exp_lp):
        def repl(neg_up_, idx_, exp_lp_):
            """the closed-form replacement (traced)"""
            absu = torch.abs(neg_up_)
            num_classes = exp_lp_.shape[-1]
            sum_g = factor * neg_up_ + num_classes * shift * absu  # row sum of the dense grad, analytic
            dense = (shift * absu).unsqueeze(1) - exp_lp_ * sum_g.unsqueeze(1)
            return dense.scatter_add(1, idx_, (factor * neg_up_).unsqueeze(1))

        global _smoothed_ce_bwd_match_count
        _smoothed_ce_bwd_match_count += 1
        match.replace_by_example(repl, [neg_up, idx, exp_lp])


# incremented per pattern match at compile time; the guard test asserts it (see tests)
_smoothed_ce_bwd_match_count = 0


@contextmanager
def _allow_non_fake_inputs():
    """
    The AOT dispatcher's strict FakeTensorMode rejects our closed-over static buffers;
    they are effectively runtime graph constants, so relax the mode,
    scoped around trace+compile (real inputs: fake ones crash runtime autotune).
    """
    # noinspection PyProtectedMember
    import torch._subclasses.fake_tensor as fake_tensor_mod

    orig_init = fake_tensor_mod.FakeTensorMode.__init__

    def permissive_init(self, *args, **kwargs):
        """FakeTensorMode.__init__ with allow_non_fake_inputs forced"""
        kwargs["allow_non_fake_inputs"] = True
        # noinspection PyArgumentList
        orig_init(self, *args, **kwargs)

    fake_tensor_mod.FakeTensorMode.__init__ = permissive_init
    try:
        yield
    finally:
        fake_tensor_mod.FakeTensorMode.__init__ = orig_init


class _ParamSlot:
    """
    One model parameter of the compiled step: a trace input,
    swapped in wherever the model reads the parameter from while the step is traced.
    An RF module reads it through its :class:`rf.Parameter`, a torch module through its attribute,
    and a tied parameter has several such places, all of which must see the traced tensor,
    else the others bake the real one as a constant and their share of the gradient is lost.
    """

    def __init__(self, raw: torch.Tensor):
        self.raw = raw
        self.rf_params: List[rf.Parameter] = []
        self.torch_attribs: List[Tuple[torch.nn.Module, str]] = []

    def set(self, raw: torch.Tensor):
        """let the model read this tensor as the parameter"""
        for param in self.rf_params:
            param.raw_tensor = raw
        for module, name in self.torch_attribs:
            # noinspection PyProtectedMember
            module._parameters[name] = raw


def _model_param_slots(
    *, rf_params: Optional[List[rf.Parameter]], pt_model: Optional[torch.nn.Module]
) -> List[_ParamSlot]:
    """
    :param rf_params: the parameters of an RF model
    :param pt_model: a torch module model, possibly with RF parts wrapped via :func:`rf_module_to_pt_module`
    :return: one slot per parameter tensor, with every place the model reads it from
    """
    from ..frontend.bridge import RFModuleAsPTModule

    slots: Dict[int, _ParamSlot] = {}

    def _slot(tensor: torch.Tensor) -> _ParamSlot:
        if id(tensor) not in slots:
            slots[id(tensor)] = _ParamSlot(tensor)
        return slots[id(tensor)]

    if rf_params is not None:
        for param in rf_params:
            _slot(param.raw_tensor).rf_params.append(param)
        return list(slots.values())
    assert pt_model is not None, "torch_cuda_graph compile: needs the model parameters (rf_params or pt_model)"
    for module in pt_model.modules():
        if isinstance(module, RFModuleAsPTModule):
            # the RF module computes on the raw tensors of its own parameters, not on the wrapper's attributes
            for _, param in module.rf_module.named_parameters(recurse=False):
                _slot(param.raw_tensor).rf_params.append(param)
        else:
            # noinspection PyProtectedMember
            for name, raw in module._parameters.items():
                if raw is not None:
                    _slot(raw).torch_attribs.append((module, name))
    return list(slots.values())


def _flatten_boundary(values: Dict[str, Any], *, batch_dim: Dim) -> Tuple[list, List[torch.Tensor]]:
    """
    Take the first segment's outputs apart into plain tensors, which cross the graph boundary,
    and a spec, from which :func:`_unflatten_boundary` builds them again around other tensors.

    A packed tensor crosses padded, so no packed layout state has to cross with it,
    and every dynamic dim crosses as its size tensor, on the device of the tensors.
    Static dims cross as themselves.

    :param values: what the first segment returned: RF tensors, dims and plain values by name
    :param batch_dim: the static batch dim of the captured step
    :return: (spec, tensors)
    """
    devices = [value.device for value in values.values() if isinstance(value, Tensor)]
    device = devices[0] if devices else None
    tensors: List[torch.Tensor] = []
    dim_entries: Dict[Dim, tuple] = {}

    def _dim_entry(dim: Dim) -> tuple:
        if dim in dim_entries:
            return dim_entries[dim]
        if dim == batch_dim:
            entry = ("batch",)
        elif dim.dimension is not None:
            entry = ("dim", dim)
        else:
            size = dim.get_dyn_size_ext_for_device(device)
            assert size.dims == (batch_dim,), f"boundary: dim {dim} needs one size per sequence, got {size}"
            entry = ("dyn", len(tensors), dim.name or "time")
            tensors.append(size.raw_tensor)
        dim_entries[dim] = entry
        return entry

    spec = []
    for key, value in values.items():
        if isinstance(value, Tensor):
            value = rf.unpack(value)
            dims = tuple(_dim_entry(d) for d in value.dims)
            sparse = _dim_entry(value.sparse_dim) if value.sparse_dim is not None else None
            feature = _dim_entry(value.feature_dim) if value.feature_dim is not None else None
            spec.append(("tensor", key, len(tensors), dims, value.dtype, sparse, feature))
            tensors.append(value.raw_tensor)
        elif isinstance(value, Dim):
            spec.append(("dim", key, _dim_entry(value)))
        else:
            spec.append(("value", key, value))
    return spec, tensors


def _unflatten_boundary(spec: list, tensors: List[torch.Tensor], *, batch_dim: Dim) -> Dict[str, Any]:
    """
    Build the first segment's outputs again around the given tensors, as an eager step sees them:
    every dynamic dim is a new dim sized by its tensor, and every tensor is cut along its dynamic dims
    to the longest sequence of the batch, since the captured buffers run to the capacity.
    The cut takes one host read, for all dims at once.

    :param spec: from :func:`_flatten_boundary`
    :param tensors: the boundary tensors to build the values around, one per spec index
    :param batch_dim: the static batch dim of the captured step
    :return: the first segment's outputs by name
    """
    dyn_indices = []
    for entry in spec:
        if entry[0] == "tensor":
            dim_entries = entry[3] + (entry[5], entry[6])
        elif entry[0] == "dim":
            dim_entries = (entry[2],)
        else:
            dim_entries = ()
        for dim_entry in dim_entries:
            if dim_entry is not None and dim_entry[0] == "dyn" and dim_entry[1] not in dyn_indices:
                dyn_indices.append(dim_entry[1])
    max_lens = {}
    if dyn_indices:
        max_lens = dict(zip(dyn_indices, torch.stack([tensors[i].max() for i in dyn_indices]).tolist()))
    dims: Dict[int, Dim] = {}

    def _dim(dim_spec: tuple) -> Dim:
        if dim_spec[0] == "batch":
            return batch_dim
        if dim_spec[0] == "dim":
            return dim_spec[1]
        _, size_index, name = dim_spec
        if size_index not in dims:
            size_dtype = str(tensors[size_index].dtype).split(".")[-1]
            size = Tensor(name + ":size", dims=[batch_dim], dtype=size_dtype, raw_tensor=tensors[size_index])
            dims[size_index] = Dim(size, name=name)
        return dims[size_index]

    values = {}
    for entry in spec:
        if entry[0] == "tensor":
            _, key, index, dim_entries, dtype, sparse, feature = entry
            cut = tuple(slice(0, max_lens[d[1]]) if d[0] == "dyn" else slice(None) for d in dim_entries)
            values[key] = Tensor(
                key,
                dims=[_dim(d) for d in dim_entries],
                dtype=dtype,
                sparse_dim=_dim(sparse) if sparse is not None else None,
                feature_dim=_dim(feature) if feature is not None else None,
                raw_tensor=tensors[index][cut],
            )
        elif entry[0] == "dim":
            values[entry[1]] = _dim(entry[2])
        else:
            values[entry[1]] = entry[2]
    return values


def run_segments(segments: Tuple[Callable, Callable], *, model: Any, extern_data: TensorDict, **kwargs) -> Any:
    """
    Run the two segments of a segmented train step without a graph, across the boundary a replayed step has
    between them: the second segment gets what the first returned, packed tensors padded and every tensor cut
    to the batch's longest sequence (see :func:`_flatten_boundary`), and its gradient flows back through it.
    The engine runs a train step with ``graph_segments`` this way outside a static traceable step
    (eager warmup steps, eval, training without ``torch_cuda_graph``).

    :param segments: the ``graph_segments`` of the train step, (captured, eager)
    :param model: the model
    :param extern_data: the batch
    :param kwargs: further keyword arguments for both segments
    :return: what the second segment returns
    """
    values = segments[0](model=model, extern_data=extern_data, **kwargs)
    batch_dim = get_batch_dim_from_extern_data(extern_data)
    spec, tensors = _flatten_boundary(values, batch_dim=batch_dim)
    return segments[1](
        model=model, extern_data=None, **_unflatten_boundary(spec, tensors, batch_dim=batch_dim), **kwargs
    )
@contextmanager
def inductor_disk_cache_ctx():
    """
    Scoped around trace+compile:
    Inductor's on-disk caches (FX graph cache, AOT autograd cache) store and reuse the compiled step,
    also across processes.
    Used for the model step here and for the optimizer step in :mod:`.optimizer_step`.

    - Those caches are bypassed without a shape env ("No shape env"),
      and a static-shape trace has none: provide one via a tracing context.
      The fake mode stays static, and all trace inputs are declared as params/buffers
      (``num_params_buffers`` in :func:`GraphCapturedTrainStep._make_compiled_step`),
      so no dim becomes symbolic.
    - The cache key does not cover our patches of Inductor, which are all in this module:
      the source of this module and the state of the codegen patches go into the key.
    - With env ``RETURNN_CACHE_DIR``, the cache dir is located like the other RETURNN caches,
      unless ``TORCHINDUCTOR_CACHE_DIR`` is set.
    """
    if torch.__version__ < (2, 12):
        # the default mode bakes the closed-over buffers as graph constants: a cached graph would hold copies of them
        yield
        return

    import torch.compiler.config as compiler_config
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    # noinspection PyProtectedMember
    from torch._guards import TracingContext, tracing

    # noinspection PyProtectedMember
    from torch._subclasses.fake_tensor import FakeTensorMode

    # noinspection PyProtectedMember
    from torch._inductor.codecache import default_cache_dir

    if "RETURNN_CACHE_DIR" in os.environ:
        # Inductor itself puts its default into the env at its first use
        if os.environ.get("TORCHINDUCTOR_CACHE_DIR") in (None, default_cache_dir()):
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{get_cache_dir()}/returnn_torch_inductor"
    with open(__file__, "rb") as f:
        module_hash = hashlib.sha256(f.read()).hexdigest()[:16]
    patch_state = (_inductor_nan_asserts_patched, _nan_check_report_mode, tuple(_nan_dump_buffer_names))
    orig_tag = compiler_config.cache_key_tag
    compiler_config.cache_key_tag = f"{orig_tag}:returnn-graph-capture:{module_hash}:{patch_state}"
    fake_mode = FakeTensorMode(shape_env=ShapeEnv(), static_shapes=True, allow_non_fake_inputs=True)
    try:
        with tracing(TracingContext(fake_mode)):
            yield
    finally:
        compiler_config.cache_key_tag = orig_tag


class GraphCapturedTrainStep:
    """
    Orchestrates eager warmup steps, the one-time capture, and per-step replay.
    See the module docstring.
    """

    def __init__(
        self,
        *,
        opts: Dict[str, Any],
        extern_data_template: TensorDict,
        device: Union[str, torch.device],
        float_dtype: Optional[torch.dtype],
        params: List[torch.nn.Parameter],
        run_step: Callable[..., None],
        post_step: Optional[Callable[[], None]] = None,
        get_optimizer: Optional[Callable[[], torch.optim.Optimizer]] = None,
        get_buffers: Optional[Callable[[], List[torch.Tensor]]] = None,
        rf_params: Optional[List[rf.Parameter]] = None,
        pt_model: Optional[torch.nn.Module] = None,
        packed_batch_size: Optional[Dict[str, int]] = None,
        train_step_segments: Optional[Tuple[Callable, Callable]] = None,
    ):
        """
        :param opts: the ``torch_cuda_graph`` config dict, see the module docstring
        :param extern_data_template:
        :param device:
        :param float_dtype:
        :param params: all model parameters; .grad becomes static buffers, zeroed in-graph
        :param run_step: ``run_step(extern_data, step=step_tensor, epoch=epoch_tensor,
            epoch_continuous=epoch_continuous_tensor, func=None, **func_kwargs)``,
            runs the user train step function (or ``func`` in its place, with the extra kwargs)
            under a train run ctx and returns what it returns
        :param post_step: grad clip + optimizer step, captured in-graph
            with opts "capture_optimizer"; must be capture-safe
        :param get_buffers: the model's buffers (running statistics etc.),
            put back after the warm runs, see :func:`_training_state_preserved`
        :param rf_params: RF-level model params of an RF model, for opts "compile"
        :param pt_model: the model as torch module, for opts "compile" with a model which is no RF module
            (a torch module, possibly around RF parts), see :func:`_model_param_slots`
        :param packed_batch_size: the config option, when statically known;
            only to infer a missing "packed_total_bound", see :func:`_get_data_buf`
        :param train_step_segments: for opts "segmented", the two segments of the train step
            (its ``graph_segments`` attribute), see :func:`_capture_segmented`
        """
        assert str(device).startswith("cuda"), f"torch_cuda_graph requires a cuda device, got {device!r}"
        opts = CollectionReadCheckCovered(opts)  # catch unknown (e.g. typo'd) option keys, see below
        self.batch_size_bound = int(opts["batch_size_bound"])
        self._mask_padding_seqs: Optional[bool] = opts.get("mask_padding_seqs", None)
        if self._mask_padding_seqs is None:
            self._mask_padding_seqs = BehaviorVersion.get() >= 36
        self.dim_capacity: Dict[str, int] = dict(opts["dim_capacity"])
        # optional tighter bound of the packed (gapped) total per packed-collate key
        # (e.g. batch size + per-seq gap slack); the default -- every seq at full capacity --
        # can be far larger and the activations scale with it
        self.packed_total_bound: Dict[str, int] = dict(opts.get("packed_total_bound", {}))
        # only for inferring a missing packed_total_bound entry, see _get_data_buf
        self._packed_batch_size: Dict[str, int] = dict(packed_batch_size) if isinstance(packed_batch_size, dict) else {}
        self.warmup_steps = int(opts.get("warmup_steps", 0))
        self._get_optimizer = get_optimizer
        self._get_buffers = get_buffers
        self._device = torch.device(device)
        self._float_dtype = float_dtype
        self._extern_data_template = extern_data_template
        self._run_step = run_step
        self._post_step = post_step if opts.get("capture_optimizer", False) else None
        self._params = params
        self._grad_params = [p for p in params if p.requires_grad]
        self._compile = bool(opts.get("compile", False))
        self._capture_graph = bool(opts.get("capture", True))
        # partitioned: joint AOT path instead of one inference-style whole-step graph,
        # fw/bwd split by min-cut remat, grads via .backward() (still captured in-graph);
        # enables activation_memory_budget as the save-vs-recompute knob
        self._partitioned = bool(opts.get("partitioned", False))
        # 0..1 fraction of the save-everything activation memory (torch._functorch.config);
        # only meaningful with "partitioned"
        self._activation_memory_budget: Optional[float] = opts.get("activation_memory_budget")
        # with "partitioned" + budget: lift the min-cut recompute allowlist bans
        # (matmul-and-friends outputs are otherwise never recomputed, the budget saturates)
        self._aggressive_recomputation = bool(opts.get("aggressive_recomputation", False))
        # partitioned mode: sorted (data-buf keys, lens-buf keys) lifted to trace inputs; see _compiled_call_args
        self._partitioned_buf_keys: Optional[Tuple[List[str], List[str]]] = None
        if self._partitioned:
            assert self._compile, 'torch_cuda_graph: "partitioned" requires "compile"'
        # segmented: the first segment of the train step is captured as a forward graph and a backward
        # graph, the second segment runs eagerly in between at the batch's own shapes, for a step whose
        # middle has data-dependent sizes no static buffer should reserve (a full-sum lattice);
        # see _capture_segmented
        self._segmented = bool(opts.get("segmented", False))
        self._segments = train_step_segments
        if self._segmented:
            assert self._segments is not None and len(self._segments) == 2, (
                'torch_cuda_graph "segmented": the train step needs a graph_segments attribute'
                " with the two segments (captured, eager)"
            )
            assert not self._partitioned, 'torch_cuda_graph: "segmented" already splits the compiled step'
        self._graph_bw: Optional[torch.cuda.CUDAGraph] = None
        self._global_train_step = 0
        self._epoch = 1
        self._epoch_continuous: Optional[float] = None
        self._boundary_spec: Optional[list] = None
        self._boundary_outs: List[torch.Tensor] = []
        self._boundary_grad_bufs: Dict[int, torch.Tensor] = {}
        self._static_ctx: Optional[RunCtx] = None
        self._static_total: Optional[torch.Tensor] = None
        # debug: Inductor generates a nan-assert after every kernel,
        # pinpointing the first kernel producing nan/inf inside the compiled program
        self._inductor_nan_asserts = bool(opts.get("inductor_nan_asserts", False))
        # debug: dump the AOT-traced FX graph (pre-Inductor) into this dir,
        # to inspect for wrongly baked constants (e.g. a capacity used as a length)
        self._dump_fx_dir: Optional[str] = opts.get("dump_fx_dir")
        # debug: record the CUDA allocator history and dump a snapshot
        # (cuda-memory-snapshot.pickle in cwd, for torch.cuda.memory viz)
        # on OOM during compile/capture -- shows what actually fills the memory at the peak
        self._dump_memory_snapshot = bool(opts.get("dump_memory_snapshot", False))
        # debug (compiled-eager, i.e. "capture": False): check the loss outputs every step,
        # on the first non-finite value dump that step's raw extern-data batch to cwd and raise
        # -- hands over the exact failing batch for offline eager-vs-compiled diffing
        self._debug_nan_dump_inputs = bool(opts.get("debug_nan_dump_inputs", False))
        # debug: zero-fill every buffer the generated code allocates (see the patch func)
        self._debug_zero_init_buffers = bool(opts.get("debug_zero_init_buffers", False))
        # debug: with inductor_nan_asserts, print per-buffer NaN counts instead of asserting
        self._debug_nan_report = bool(opts.get("debug_nan_report", False))
        # debug: conservative Inductor codegen (no epilogue fusion, no pattern matcher) --
        # if the sporadic NaN vanishes, a miscompiled fusion is confirmed
        self._inductor_conservative = bool(opts.get("inductor_conservative", False))
        # debug: run the traced AOT graph with eager kernels (no Inductor at all)
        self._debug_aot_eager = bool(opts.get("debug_aot_eager", False))
        # debug: run step_core untraced, plain eager, on the same bound buffers
        # (isolates bound-regime semantics from the AOT trace)
        self._debug_eager_bound = bool(opts.get("debug_eager_bound", False))
        # debug: with debug_nan_report, torch.save these generated-code buffers each call
        # (buffer names from a previous run's generated module; numbering is stable per graph)
        self._debug_dump_buffer_names = tuple(opts.get("debug_dump_buffer_names", ()))
        self._last_extern_data_raw: Optional[Dict[str, Union[torch.Tensor, numpy.ndarray]]] = None
        if self._dump_memory_snapshot:
            # noinspection PyProtectedMember
            torch.cuda.memory._record_memory_history(max_entries=200_000)
        assert self._capture_graph or self._compile, 'torch_cuda_graph: "capture": False requires "compile": True'
        self._compiled_fn: Optional[Callable[[List[torch.Tensor]], tuple]] = None
        self._compiled_n_calls = 0
        self._rf_params = rf_params
        self._pt_model = pt_model
        if self._compile:
            assert rf_params is not None or pt_model is not None, (
                "torch_cuda_graph compile: needs the model parameters (rf_params or pt_model)"
            )
        # the compiled step takes every parameter as a trace input, see _ParamSlot;
        # collected at the first compile, when the parameters are final (device, dtype, preloads)
        self._param_slots: Optional[List[_ParamSlot]] = None
        # per loss: (name, traced Loss (for the flags), inv norm is a tensor output, else its static value)
        self._compiled_loss_meta: List[Tuple[str, Loss, bool, Optional[int]]] = []
        self._compiled_n_loss_outs = 0
        self._variant_values: Optional[List[Any]] = None
        self._variant_select: Optional[Callable[..., Any]] = None
        # per variant value, once captured: graph, result ctx
        self._variant_steps: Optional[List[Tuple[torch.cuda.CUDAGraph, RunCtx]]] = None
        variants = opts.get("variants", None)
        if variants is not None:
            variants = CollectionReadCheckCovered(variants)
            self._variant_values = list(variants["values"])
            self._variant_select = variants["select"]
            variants.assert_all_read()
            assert self._variant_values and None not in self._variant_values, (
                f"torch_cuda_graph: variants values {self._variant_values!r} must be non-empty, without None"
            )
            assert self._compile and self._capture_graph, (
                'torch_cuda_graph: "variants" requires "compile" and "capture"'
            )
            assert not self._partitioned and self._post_step is None and self.warmup_steps == 0, (
                'torch_cuda_graph: "variants" not supported with "partitioned", "capture_optimizer" or "warmup_steps"'
            )
            assert not self._segmented, 'torch_cuda_graph: "variants" not supported with "segmented"'
        opts.assert_all_read()
        for p in self._grad_params:
            p.grad = torch.zeros_like(p)  # static, never freed (the captured graph writes into these)

        self._batch_dim = get_batch_dim_from_extern_data(extern_data_template)
        self._batch_dim_bounded = self._batch_dim.dimension is None  # standard case: True
        if self._batch_dim_bounded:
            # process-wide template-dim mutation,
            # toggled off around the dynamic-shape paths (see set_bound_shapes_enabled)
            self._set_batch_dim_bound()
        else:
            assert self._batch_dim.dimension == self.batch_size_bound
        self._batch_size_buf: Optional[torch.Tensor] = None
        self._batch_size_pin: Optional[torch.Tensor] = None
        if self._mask_padding_seqs:
            self._batch_size_buf = torch.zeros((), dtype=torch.int32, device=self._device)
            self._batch_size_pin = torch.zeros((), dtype=torch.int32, pin_memory=True)
        self._data_bufs: Dict[str, torch.Tensor] = {}
        self._pinned_bufs: Dict[str, torch.Tensor] = {}  # host staging, see _copy_in
        # guards the pinned staging: the next host write must wait for the previous async H2D
        self._copy_in_event: Optional[torch.cuda.Event] = None
        self._prev_copy_shapes: Dict[str, Tuple[int, ...]] = {}
        self._lens_bufs: Dict[str, torch.Tensor] = {}
        self._host_raws: Dict[str, Any] = {}  # non-capturable (string) keys, passed through host-side
        self._packed_opts: Dict[str, Dict[str, int]] = {}  # for packed-collate keys
        self._step_buf = torch.zeros((), dtype=torch.int64, device=self._device)
        self._step_t = Tensor("global_train_step", dims=(), dtype="int64")
        self._step_t.raw_tensor = self._step_buf
        self._epoch_buf = torch.zeros((), dtype=torch.int64, device=self._device)
        self._epoch_t = Tensor("epoch", dims=(), dtype="int64")
        self._epoch_t.raw_tensor = self._epoch_buf
        # NaN while the continuous epoch is not known
        self._epoch_continuous_t = Tensor("epoch_continuous", dims=(), dtype=rf.get_default_float_dtype())
        self._epoch_continuous_buf = torch.full(
            (), float("nan"), dtype=getattr(torch, self._epoch_continuous_t.dtype), device=self._device
        )
        self._epoch_continuous_t.raw_tensor = self._epoch_continuous_buf
        # the scalar graph inputs and their static buffers, see _compiled_call_args
        self._scalar_ts = [self._step_t, self._epoch_t, self._epoch_continuous_t]
        self._scalar_bufs = [t.raw_tensor for t in self._scalar_ts]

        self._eager_stream = torch.cuda.Stream()
        self._graph: Optional[torch.cuda.CUDAGraph] = None
        self._ctx: Optional[RunCtx] = None
        self._n_eager = 0

        # declared capacities go on the template dims (persist across reset_eager;
        # capacity propagates through dim math, so derived dims are bounded too)
        self._cap_dims: List[Tuple[Dim, int]] = []
        for k, data in extern_data_template.data.items():
            for i, dim in enumerate(data.dims):
                if i >= 1 and dim.dimension is None and dim is not self._batch_dim:
                    assert k in self.dim_capacity, (
                        f"torch_cuda_graph: dim_capacity for data key {k!r} required (dyn dim {dim})"
                    )
                    dim.capacity = self.dim_capacity[k]
                    self._cap_dims.append((dim, self.dim_capacity[k]))

    def data_bound_sizes(self) -> Dict[str, int]:
        """
        :return: per key, the frames one captured step computes over (the buffer extent:
            packed total bound, or batch bound * capacity);
            the engine reports the unused part as bound slack
        """
        res = {}
        for k, buf in self._data_bufs.items():
            if k in self._packed_opts:
                res[k] = int(buf.shape[0])
            elif buf.ndim >= 2:
                res[k] = int(buf.shape[0]) * int(buf.shape[1])
        return res

    def set_bound_shapes_enabled(self, enabled: bool):
        """
        Toggle the process-wide bound-shape dim state (static batch dim, capacities).
        Dynamic-shape paths (e.g. :func:`Engine.eval_model`) need it off,
        else they build capacity-sized grids; the engine re-enables it per train epoch.
        """
        # noinspection PyProtectedMember
        from returnn.tensor import _dim_extra

        if enabled:
            if self._batch_dim_bounded:
                self._set_batch_dim_bound()
            for dim, cap in self._cap_dims:
                dim.capacity = cap
        else:
            if self._batch_dim_bounded:
                self._batch_dim.size = None
                self._batch_dim.capacity = None
                self._batch_dim.dyn_size_ext = None
            for dim, _ in self._cap_dims:
                dim.capacity = None
            # derived dims memoized their capacity lazily; clear them too (they re-derive)
            # noinspection PyProtectedMember
            for dim in list(_dim_extra.derived_capacity_memoized_dims):
                dim.capacity = None
            _dim_extra.derived_capacity_memoized_dims.clear()

    def _set_batch_dim_bound(self):
        # the copy-in fills the batch up to the bound with zero-length padding seqs
        self._batch_dim.capacity = self.batch_size_bound
        if self._mask_padding_seqs:
            self._batch_dim.size = None  # dyn size = the real batch size, set per step in _build_extern_data
        else:
            self._batch_dim.size = self.batch_size_bound
            self._batch_dim.dyn_size_ext = None

    def _get_data_buf(self, k: str, raw: torch.Tensor, packed: Optional[Dict[str, int]]) -> torch.Tensor:
        buf = self._data_bufs.get(k)
        if buf is not None:
            return buf
        data = self._extern_data_template.data[k]
        dtype = raw.dtype
        if dtype.is_floating_point and self._float_dtype:
            dtype = self._float_dtype
        if packed is not None:
            # packed collate: flat contiguous [total, ...feature];
            # total = the bound of the gapped layout, also used by _build_extern_data:
            # declared packed_total_bound, else inferred from packed_batch_size,
            # capped by every seq at full capacity
            self._packed_opts[k] = dict(packed)
            gap = int(packed.get("gap", 0))
            align = int(packed.get("align", 1))
            one_seq = -(-(self.dim_capacity[k] + gap) // align) * align
            total = self.packed_total_bound.get(k)
            if total is None and k in self._packed_batch_size:
                # packed_batch_size budgets content; the layout additionally needs the per-seq
                # gap/align rounding (each seq occupies at most len + gap + align - 1 frames,
                # as in _regap_total_bound); at gap 0 / align 1 this equals packed_batch_size
                total = self._packed_batch_size[k] + self.batch_size_bound * (gap + align - 1)
            if total is not None:
                # startup sanity check of the declared bound:
                # one seq at full dim_capacity with the configured gap/align must fit
                # (the per-batch content check happens in pack())
                assert total >= one_seq, (
                    f"torch_cuda_graph: packed_total_bound[{k!r}] = {total} cannot hold one seq at"
                    f" dim_capacity {self.dim_capacity[k]} with gap {gap} align {align}"
                    f" (needs >= {one_seq}); raise packed_total_bound / packed_batch_size or lower dim_capacity"
                )
            # every seq at full capacity always fits (_copy_in checks the seq lens against the capacity),
            # with the same per-seq slack as the inference above and the _copy_in content check
            worst_case = self.batch_size_bound * (self.dim_capacity[k] + gap + align - 1)
            total = worst_case if total is None else min(total, worst_case)
            shape = [total] + list(raw.shape[1:])
        else:
            assert all(d.dimension is not None for d in data.dims[2:]), (
                f"torch_cuda_graph: only dims[1] may be dynamic, got {data}"
            )
            has_dyn_spatial = len(data.dims) >= 2 and data.dims[1].dimension is None
            shape = [self.batch_size_bound]
            if has_dyn_spatial:
                shape.append(self.dim_capacity[k])
            shape += [d.dimension for d in data.dims[2 if has_dyn_spatial else 1 :]]
        buf = torch.zeros(shape, dtype=dtype, device=self._device)
        self._data_bufs[k] = buf
        return buf

    def _copy_in(self, extern_data_raw: Dict[str, Union[torch.Tensor, numpy.ndarray]]):
        if self._copy_in_event is not None:
            # the pinned staging buffers are reused every step:
            # do not overwrite them while the previous step's async H2D is still in flight
            # (normally hidden by the per-step loss host-read, but not guaranteed)
            self._copy_in_event.synchronize()
        batch_size: Optional[int] = None
        for k, data in self._extern_data_template.data.items():
            raw = extern_data_raw[k]
            size = extern_data_raw.get(k + ":seq_len")
            batch_size = int(size.shape[0]) if size is not None else int(raw.shape[0])
            if data.dtype == "string" or (isinstance(raw, numpy.ndarray) and raw.dtype.kind in "USO"):
                # strings (e.g. seq_tag) cannot be graph inputs; passed through host-side.
                # Under replay the captured step never re-reads them:
                # a traceable train step must not consume their values.
                if raw.shape[0] < self.batch_size_bound:
                    # pad to the bound (the batch dim is static in this regime)
                    pad_shape = (self.batch_size_bound - raw.shape[0],) + raw.shape[1:]
                    raw = numpy.concatenate([raw, numpy.full(pad_shape, "", dtype=raw.dtype)])
                self._host_raws[k] = raw
                continue
            if isinstance(raw, numpy.ndarray):
                raw = torch.from_numpy(raw)
            packed = extern_data_raw.get(k + ":packed")
            buf = self._get_data_buf(k, raw, packed)
            if raw.dtype != buf.dtype:
                raw = raw.to(dtype=buf.dtype)
            if packed is not None:
                assert raw.shape[0] <= buf.shape[0], (
                    f"torch_cuda_graph: packed {k} total {raw.shape[0]} exceeds bound {buf.shape[0]}"
                )
                # the packed content bound sizes the traced re-layout buffers;
                # a batch above it overflows them inside the replay (async illegal access),
                # so reject it here, host-side, every step
                gap_k = int(self._packed_opts[k].get("gap", 0))
                align_k = int(self._packed_opts[k].get("align", 1))
                # the align term belongs here too:
                # a seq occupies roundup(len + gap, align),
                # up to align-1 frames more than len + gap
                content_bound = buf.shape[0] - self.batch_size_bound * (gap_k + align_k - 1)
                assert raw.shape[0] <= content_bound, (
                    f"torch_cuda_graph: packed {k} content total {raw.shape[0]} exceeds the"
                    f" content bound {content_bound} (= packed_total_bound {buf.shape[0]}"
                    f" - batch_size_bound {self.batch_size_bound} * (gap {gap_k}"
                    f" + align {align_k} - 1)); raise packed_total_bound"
                )
            else:
                assert all(a <= b for a, b in zip(raw.shape, buf.shape)), (
                    f"torch_cuda_graph: {k} shape {tuple(raw.shape)} exceeds bounds {tuple(buf.shape)}"
                )
            prev_shape = self._prev_copy_shapes.get(k)
            if prev_shape is not None and any(n < p for n, p in zip(raw.shape, prev_shape)):
                # the batch extents shrank: beyond them sits the previous batch's data,
                # stale plausible values, the hardest corruption to notice
                # if any masking is imperfect; a memset is negligible vs the step
                buf.zero_()
            self._prev_copy_shapes[k] = tuple(raw.shape)
            if raw.is_pinned():
                # already pinned: direct true-async H2D, no staging memcpy
                buf[tuple(slice(0, s) for s in raw.shape)].copy_(raw, non_blocking=True)
            else:
                # pinned staging: a pageable non_blocking copy is silently synchronous,
                # so host-memcpy into pinned, then one true-async H2D into the buffer slice
                pin = self._pinned_bufs.get(k)
                if pin is None or pin.shape[0] < buf.shape[0]:
                    pin = torch.empty(buf.shape, dtype=buf.dtype, pin_memory=True)
                    self._pinned_bufs[k] = pin
                pin_slice = pin[tuple(slice(0, s) for s in raw.shape)]
                pin_slice.copy_(raw)
                buf[tuple(slice(0, s) for s in raw.shape)].copy_(pin_slice, non_blocking=True)
            if size is not None:
                lens_buf = self._lens_bufs.get(k)
                lens_pin = self._pinned_bufs.get(k + ":seq_len")
                if lens_buf is None:
                    lens_buf = torch.zeros(self.batch_size_bound, dtype=torch.int32, device=self._device)
                    self._lens_bufs[k] = lens_buf
                    lens_pin = torch.zeros(self.batch_size_bound, dtype=torch.int32, pin_memory=True)
                    self._pinned_bufs[k + ":seq_len"] = lens_pin
                n = size.shape[0]
                assert n <= self.batch_size_bound, (
                    f"torch_cuda_graph: batch size {n} exceeds batch_size_bound {self.batch_size_bound}"
                )
                # never truncate silently: a seq beyond the capacity would have its tail
                # ignored by all capacity-sized masks, degraded training with no error.
                # This is the one place seeing the true host lens every step, so enforce here.
                max_len = int(size.max()) if n > 0 else 0
                cap = self.dim_capacity.get(k)
                assert cap is None or max_len <= cap, (
                    f"torch_cuda_graph: seq len {max_len} of {k!r} exceeds dim_capacity {cap};"
                    f" raise dim_capacity (data beyond the capacity would be silently ignored)"
                )
                lens_pin[:n].copy_(size.to(dtype=torch.int32))
                lens_pin[n:].zero_()  # zero-length padding seqs
                lens_buf.copy_(lens_pin, non_blocking=True)
        if self._mask_padding_seqs:
            self._batch_size_pin.fill_(batch_size)
            self._batch_size_buf.copy_(self._batch_size_pin, non_blocking=True)
        if self._copy_in_event is None:
            self._copy_in_event = torch.cuda.Event()
        self._copy_in_event.record()

    def _build_extern_data(self) -> TensorDict:
        """
        Like :func:`returnn.torch.data.extern_data.raw_dict_to_extern_data`,
        but around the static buffers, with the template dims reset
        (so at capture time the whole layout computes in-graph).
        """
        batch_dim = self._batch_dim
        for dim in _get_dyn_dims_from_extern_data(self._extern_data_template):
            dim.reset_eager()
        if self._batch_dim_bounded and self._mask_padding_seqs:
            if batch_dim.dyn_size_ext is None:
                batch_dim.dyn_size_ext = Tensor(batch_dim.name or "batch", dims=[], dtype="int32")
            batch_dim.dyn_size_ext.raw_tensor = self._batch_size_buf  # device-resident
        extern_data = TensorDict()
        for k, data in self._extern_data_template.data.items():
            data = data.copy_template()
            if k in self._host_raws:
                data.raw_tensor = self._host_raws[k]
                extern_data.data[k] = data
                continue
            buf = self._data_bufs[k]
            lens_buf = self._lens_bufs.get(k)
            if len(data.dims) >= 2 and data.dims[1].dimension is None:
                spatial = data.dims[1]
                assert lens_buf is not None, f"torch_cuda_graph: missing seq lens for {k}"
                if spatial.dyn_size_ext is None:
                    spatial.dyn_size_ext = Tensor(spatial.name or "time", dims=[batch_dim], dtype="int32")
                spatial.dyn_size_ext.dtype = "int32"
                spatial.dyn_size_ext.raw_tensor = lens_buf  # device-resident
            if k in self._packed_opts:
                opts = self._packed_opts[k]
                gap, align = opts["gap"], opts["align"]
                spatial = data.dims[1]
                data.dtype = str(buf.dtype).split(".")[-1]
                packed_dim = Dim(buf.shape[0], name=(spatial.name or "time") + ":packed")  # static bound
                inner = Tensor(k, dims=[packed_dim] + list(data.dims[2:]), dtype=data.dtype, sparse_dim=data.sparse_dim)
                inner.raw_tensor = buf
                packed_t = rf.pack_import(
                    inner, batch_dim=batch_dim, spatial_dim=spatial, packed_dim=packed_dim, feature_dim=data.feature_dim
                )
                if gap or align > 1:
                    # the buffer size is the bound of the gapped layout, see _get_data_buf
                    packed_t = rf.packed_regap(packed_t, gap, align=align, total_bound=buf.shape[0])
                data.raw_tensor = packed_t.raw_tensor
            else:
                data.dtype = str(buf.dtype).split(".")[-1]
                data.raw_tensor = buf
            extern_data.data[k] = data
        return extern_data

    @property
    def captures_optimizer(self) -> bool:
        """whether the optimizer step (incl grad clip) is captured in-graph (opts "capture_optimizer")"""
        return self._post_step is not None

    @staticmethod
    def _reduce_all_losses(ctx: RunCtx) -> None:
        """
        Reduce every loss inside the step, incl. the error measures and zero-scaled losses
        which the total loss leaves out. The engine reads the summed losses after the step,
        and Loss caches its reduction on first use: computed there, it would be an eager op
        outside the graph, stale on every replay, and after a dynamic warmup step it would run
        after the dims went back to their bound sizes.
        """
        for loss in ctx.losses.values():
            loss.get_summed_loss()
            loss.get_inv_norm_factor()

    @contextmanager
    def _training_state_preserved(self):
        """
        Puts the training state back after the enclosed runs, which only warm the kernels:
        the module buffers and the parameters without gradient (running statistics, counters),
        and the CUDA RNG state. The copies live on the CPU, so they add nothing to the GPU memory.
        """
        tensors = list(self._get_buffers()) if self._get_buffers is not None else []
        tensors += [p for p in self._params if not p.requires_grad]
        saved = [t.detach().to("cpu", copy=True) for t in tensors]
        rng_state = torch.cuda.get_rng_state(self._device)
        try:
            yield
        finally:
            with torch.no_grad():
                for t, t0 in zip(tensors, saved):
                    t.copy_(t0)
            torch.cuda.set_rng_state(rng_state, self._device)

    def _step(self, *, post_step: bool = True) -> RunCtx:
        for p in self._grad_params:
            p.grad.zero_()  # in-graph
        with rf.set_static_traceable_ctx():
            extern_data = self._build_extern_data()
            self._run_step(
                extern_data, step=self._step_t, epoch=self._epoch_t, epoch_continuous=self._epoch_continuous_t
            )
            ctx = rf.get_run_ctx()
            total_loss = ctx.total_loss()
            self._reduce_all_losses(ctx)
        total_loss.raw_tensor.backward()
        if post_step and self._post_step is not None:
            self._post_step()  # in-graph: grad clip + optimizer step
        return ctx

    def _materialize_optimizer_state(self) -> None:
        """
        With the in-graph optimizer step ("capture_optimizer"):
        create the optimizer's lazy state without any step, as its first step would
        (the state tensors are graph inputs, so they must exist before trace/capture);
        enables ``warmup_steps: 0``. See :func:`returnn.torch.updater.init_optimizer_state`.
        The static param grads (created in ``__init__``) select the params which get state.
        No-op when state exists (e.g. after warmup steps, or loaded from a checkpoint).
        Without the in-graph optimizer step, the optimizer creates its state itself, in its first step.
        """
        from returnn.torch.updater import init_optimizer_state

        opt = self._get_optimizer() if self._get_optimizer is not None else None
        if opt is None or self._post_step is None or opt.state:
            return
        init_optimizer_state(opt)

    def _warmup_step_dynamic(
        self,
        extern_data_raw: Dict[str, Union[torch.Tensor, numpy.ndarray]],
        *,
        global_train_step: int,
        epoch: int,
        epoch_continuous: Optional[float],
    ) -> RunCtx:
        """
        One eager warmup step at the batch's actual shapes:
        eager at the bounds would peak far above the planned captured graph
        (no buffer-reuse planning).
        Dim/layout caches built here are cleared when the bound shapes re-enable.
        """
        from returnn.torch.data import extern_data as extern_data_util

        self.set_bound_shapes_enabled(False)
        try:
            # release the previous step's cached blocks: shapes differ per warmup batch,
            # and the allocator cannot merge cached blocks, so caches would stack
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            for dim in _get_dyn_dims_from_extern_data(self._extern_data_template):
                dim.reset_eager()
            extern_data = extern_data_util.raw_dict_to_extern_data(
                extern_data_raw,
                extern_data_template=self._extern_data_template,
                device=self._device,
                float_dtype=self._float_dtype,
                # like the engine's eager train path: the targets are usually
                # declared available_for_inference=False, the train step needs them
                with_eval_targets=True,
            )
            for p in self._grad_params:
                p.grad.zero_()
            # plain step and epoch values, like the normal eager engine path
            # (the device step tensor would mix devices with the cpu-resident dyn sizes here)
            self._run_step(extern_data, step=global_train_step, epoch=epoch, epoch_continuous=epoch_continuous)
            ctx = rf.get_run_ctx()
            total_loss = ctx.total_loss()
            self._reduce_all_losses(ctx)
            total_loss.raw_tensor.backward()
            if self._post_step is not None:
                self._post_step()
            return ctx
        finally:
            self.set_bound_shapes_enabled(True)

    def _make_compiled_step(self) -> Callable[[List[torch.Tensor]], tuple]:
        """
        Build the Inductor-compiled whole step:
        ``compiled(param_raws) -> (per-loss summed / tensor inv-norm raws..., grads...)``.
        AOT tracing + Inductor codegen only, no Dynamo
        (a static-traceable step is aten-trace-safe by construction).
        Grads are computed inside the traced function: one inference-style graph.
        """
        from functorch.compile import aot_function

        # noinspection PyProtectedMember
        from torch._inductor.compile_fx import compile_fx

        # torch 2.7: an earlier real flex compile poisons flex compiles under fake tracing;
        # resetting dynamo clears it, harmless (no dynamo used here)
        # noinspection PyProtectedMember
        torch._dynamo.reset()
        _apply_inductor_workarounds()
        if self._inductor_nan_asserts:
            # noinspection PyProtectedMember
            import torch._inductor.config as inductor_config

            inductor_config.nan_asserts = True
            if self._debug_nan_report:
                global _nan_check_report_mode, _nan_dump_buffer_names
                _nan_check_report_mode = True
                _nan_dump_buffer_names = self._debug_dump_buffer_names
            _patch_inductor_nan_asserts_nan_only()
        if self._debug_zero_init_buffers:
            _patch_zero_init_generated_buffers()
        if self._inductor_conservative:
            # noinspection PyProtectedMember
            import torch._inductor.config as inductor_config

            inductor_config.epilogue_fusion = False
            inductor_config.pattern_matcher = False
        slots = self._get_param_slots()
        orig_raws = [slot.raw for slot in slots]
        trainable = [r.requires_grad for r in orig_raws]

        def step_core(raws):
            """the whole train step on the given param raws -> (loss raws..., grads...), see above"""
            for slot, t in zip(slots, raws):
                slot.set(t)
            try:
                with rf.set_static_traceable_ctx():
                    extern_data = self._build_extern_data()
                    self._run_step(
                        extern_data,
                        step=self._step_t,
                        epoch=self._epoch_t,
                        epoch_continuous=self._epoch_continuous_t,
                    )
                    ctx = rf.get_run_ctx()
                    total = ctx.total_loss()
                    loss_meta = []
                    outs = []
                    for name, loss in ctx.losses.items():
                        outs.append(loss.get_summed_loss().raw_tensor)
                        inv = loss.get_inv_norm_factor()
                        inv_is_tensor = isinstance(inv, Tensor)
                        if inv_is_tensor:
                            outs.append(inv.raw_tensor)
                        loss_meta.append((name, loss, inv_is_tensor, None if inv_is_tensor else inv))
                    self._compiled_loss_meta = loss_meta
                    self._compiled_n_loss_outs = len(outs)
                    if self._partitioned:
                        # joint AOT path: the total is the differentiable output
                        # (the partitioner traces and splits its backward);
                        # the per-loss outputs are detached metadata
                        return (total.raw_tensor,) + tuple(t.detach() for t in outs)
                    train_raws = [t for t, tr in zip(raws, trainable) if tr]
                    grads = torch.autograd.grad(total.raw_tensor, train_raws, allow_unused=True)
                    grads = [g if g is not None else torch.zeros_like(t) for g, t in zip(grads, train_raws)]
                return tuple(t.detach() for t in outs + grads)
            finally:
                for slot in slots:
                    slot.set(slot.raw)

        if self._debug_eager_bound:
            # plain eager execution of the untraced step on the bound buffers:
            # everything else (copy-in, static shapes, fillers, post-step) identical
            if not self._debug_nan_dump_inputs:
                return step_core

            def eager_bound_step(raws: List[torch.Tensor]) -> Tuple[torch.Tensor, ...]:
                """on a non-finite loss: restore params+RNG, replay the step under the NaN tracer
                (raises at the exact op producing the first NaN)"""
                saved_params = [p.detach().clone() for p in self._params]
                saved_rng = torch.cuda.get_rng_state()
                outs = step_core(raws)
                # check losses and grads both: NaN grads poison the params via the
                # in-step optimizer, and the loss only turns non-finite one step later;
                # detecting at the grad step lets the replay trace the producing backward op
                bad = any(
                    bool(torch.logical_not(torch.isfinite(t)).any().item())
                    for t in outs
                    if isinstance(t, torch.Tensor) and t.is_floating_point()
                )
                if not bad:
                    return outs
                print("debug eager-bound: non-finite loss; REPLAYING the step under the NaN tracer", flush=True)
                with torch.no_grad():
                    for p, s in zip(self._params, saved_params):
                        p.copy_(s)
                torch.cuda.set_rng_state(saved_rng)
                with _NanTraceMode():
                    step_core(raws)
                raise Exception("debug eager-bound: replay did not reproduce the non-finite loss")

            return eager_bound_step
        backend = compile_fx
        if self._debug_aot_eager:
            # run the traced AOT graph with eager kernels (no Inductor codegen):
            # NaN persisting = the aten decompositions in the trace differ from plain eager;
            # clean = Inductor codegen at fault
            from functorch.compile import nop

            backend = nop
        if self._dump_fx_dir:
            assert not self._partitioned, "torch_cuda_graph: dump_fx_dir with partitioned not supported"
            dump_dir = self._dump_fx_dir
            inner_backend = backend

            def fw_compiler(gm: torch.fx.GraphModule, example_inputs: List[torch.Tensor]) -> Callable:
                """dump the AOT fw graph (grads are traced inside it, so this is the whole step), then compile"""
                os.makedirs(dump_dir, exist_ok=True)
                with open(os.path.join(dump_dir, "aot_fw_graph.py"), "wt", encoding="utf-8") as f:
                    f.write(gm.print_readable(print_output=False))
                return inner_backend(gm, example_inputs)

            return aot_function(step_core, fw_compiler=fw_compiler, num_params_buffers=len(orig_raws))
        if self._partitioned:
            return self._partitioned_aot(
                step_core, n_params=len(orig_raws), backend=backend, n_outs=lambda: self._compiled_n_loss_outs + 1
            )
        # default mode: step_core computes the grads itself, one inference-style graph,
        # never fw/bwd-partitioned (partition_fn / activation_memory_budget do not apply;
        # for that see opts "partitioned")
        backend = inductor_fw_compiler(backend)
        if torch.__version__ >= (2, 12):
            # torch >= 2.12 also lifts closed-over tensors into runtime args of the generated code
            # instead of baking them as graph constants, and raw aot_function does not supply them;
            # pass the buffers as explicit trace inputs, like the partitioned mode above.
            data_keys = sorted(self._data_bufs)
            lens_keys = sorted(self._lens_bufs)
            self._partitioned_buf_keys = (data_keys, lens_keys)
            n_params = len(orig_raws)

            def step_core_buf_inputs_v212(all_raws):
                """step_core with the closure buffers swapped for the passed trace inputs"""
                bufs = all_raws[n_params:]
                data_ph = bufs[: len(data_keys)]
                lens_ph = bufs[len(data_keys) : len(data_keys) + len(lens_keys)]
                scalar_ph = bufs[len(data_keys) + len(lens_keys) :][: len(self._scalar_ts)]
                saved = (
                    dict(self._data_bufs),
                    dict(self._lens_bufs),
                    [t.raw_tensor for t in self._scalar_ts],
                    self._batch_size_buf,
                )
                try:
                    for k, t in zip(data_keys, data_ph):
                        self._data_bufs[k] = t
                    for k, t in zip(lens_keys, lens_ph):
                        self._lens_bufs[k] = t
                    for scalar_t, t in zip(self._scalar_ts, scalar_ph):
                        scalar_t.raw_tensor = t
                    if self._batch_size_buf is not None:
                        self._batch_size_buf = bufs[-1]
                    return step_core(all_raws[:n_params])
                finally:
                    self._data_bufs.update(saved[0])
                    self._lens_bufs.update(saved[1])
                    for scalar_t, t in zip(self._scalar_ts, saved[2]):
                        scalar_t.raw_tensor = t
                    self._batch_size_buf = saved[3]

            return aot_function(
                step_core_buf_inputs_v212,
                fw_compiler=backend,
                # all inputs: static shapes also with the shape env of inductor_disk_cache_ctx
                num_params_buffers=len(self._compiled_call_args(orig_raws)),
            )
        return aot_function(step_core, fw_compiler=backend)

    def _partitioned_aot(
        self, core: Callable[[List[torch.Tensor]], tuple], *, n_params: int, backend, n_outs: Callable[[], int]
    ) -> Callable[[List[torch.Tensor]], tuple]:
        """
        The joint AOT path over ``core(param_raws) -> (differentiable total, outputs...)``:
        min-cut partitions fw/bwd, activation_memory_budget decides save-vs-recompute globally,
        and the data/lens buffers plus the step tensor are lifted to trace inputs (see :func:`_compiled_call_args`).
        The result is autograd-aware, its backward runs the compiled bwd half.

        :param core: the traced function
        :param n_params: how many leading trace inputs are the param raws
        :param backend: the Inductor compile entry, or the eager kernels of debug_aot_eager
        :param n_outs: how many outputs core returns before the saved activations, read at compile time (for the log)
        :return: the aot function
        """
        from functorch.compile import aot_function

        # noinspection PyProtectedMember
        from torch._inductor.compile_fx import compile_fx

        # noinspection PyProtectedMember
        import torch._functorch.config as functorch_config

        # noinspection PyProtectedMember
        from torch._functorch.partitioners import min_cut_rematerialization_partition

        # noinspection PyProtectedMember
        import torch._inductor.config as inductor_config_

        # stride padding would re-pad the halves' output strides;
        # without torch.compile's fw->bwd stride negotiation
        # (absent under raw aot_function), the bwd input stride asserts then fail
        inductor_config_.comprehensive_padding = False
        # shape padding off for the same reason:
        # even as a joint pass it can leave a boundary view's meta dense
        # while the fw returns the padded view
        inductor_config_.shape_padding = False
        if self._activation_memory_budget is not None:
            functorch_config.activation_memory_budget = float(self._activation_memory_budget)
        if self._aggressive_recomputation:
            functorch_config.aggressive_recomputation = True
            # aggressive_recomputation lifts all ban heuristics except reductions;
            # the big loq savers (log-softmax outputs, normalizations) are reductions -- lift that too
            functorch_config.ban_recompute_reductions = False

        inner_backend_ = backend
        if inner_backend_ is compile_fx:
            # compile each half with compile_fx_inner, as torch.compile does;
            # the full compile_fx adds a layer whose call frame pins all inputs,
            # so nothing frees progressively (OOM at bs200k)
            # noinspection PyProtectedMember
            from torch._inductor.compile_fx import compile_fx_inner

            inner_backend_ = compile_fx_inner

        def fw_compiler_logged(gm, example_inputs):
            """log the saved-activation set (what the budget solver kept), then compile"""
            out_args = [n for n in gm.graph.nodes if n.op == "output"][0].args[0]
            total_bytes = 0
            items = []
            for a in out_args[n_outs() :]:
                v = getattr(a, "meta", {}).get("val") if a is not None else None
                if v is not None and hasattr(v, "numel"):
                    nb = v.numel() * v.element_size()
                    total_bytes += nb
                    items.append((nb, tuple(v.shape), tuple(v.stride()), str(v.dtype)))
            print(
                f"torch_cuda_graph partitioned fw: {len(items)} saved activations,"
                f" {total_bytes / 2**30:.2f} GiB (traced sizes)",
                flush=True,
            )
            for nb, shape, stride, dtype in sorted(items, reverse=True)[:15]:
                print(f"  saved {nb / 2**20:9.1f} MiB {dtype} {shape} stride {stride}", flush=True)
            return inner_backend_(gm, example_inputs)

        # no make_boxed_compiler here: compile_fx_inner's CompiledFxGraph is already boxed;
        # make_boxed_compiler would re-wrap it positionally and break the calling convention
        # (TypeError: CompiledFxGraph.__call__ takes 2 positional arguments)

        def partition_fn(gm, joint_inputs, **kwargs):
            """
            As in torch.compile: the Inductor joint-graph passes run before
            partitioning, so fw and bwd split one consistent graph;
            the halves then compile with compile_fx_inner (no joint-pass re-run).
            Shape padding stays disabled, see above.
            """
            # noinspection PyProtectedMember
            from torch._inductor.fx_passes.joint_graph import joint_graph_passes

            joint_graph_passes(gm)
            fw_module, bw_module = min_cut_rematerialization_partition(gm, joint_inputs, **kwargs)
            return fw_module, bw_module

        # with compile_fx_inner halves,
        # the outer trace must apply the Inductor decomp table itself
        # (the full compile_fx did it in its inner aot layer)
        # noinspection PyProtectedMember
        from torch._inductor.decomposition import select_decomp_table

        # data/lens buffers + step and both epoch tensors as explicit trace inputs (see _compiled_call_args)
        data_keys = sorted(self._data_bufs)
        lens_keys = sorted(self._lens_bufs)
        self._partitioned_buf_keys = (data_keys, lens_keys)

        def core_buf_inputs(all_raws):
            """core with the closure buffers swapped for the passed trace inputs"""
            bufs = all_raws[n_params:]
            data_ph = bufs[: len(data_keys)]
            lens_ph = bufs[len(data_keys) : len(data_keys) + len(lens_keys)]
            scalar_ph = bufs[len(data_keys) + len(lens_keys) :][: len(self._scalar_ts)]
            saved = (
                dict(self._data_bufs),
                dict(self._lens_bufs),
                [t.raw_tensor for t in self._scalar_ts],
                self._batch_size_buf,
            )
            try:
                for k, t in zip(data_keys, data_ph):
                    self._data_bufs[k] = t
                for k, t in zip(lens_keys, lens_ph):
                    self._lens_bufs[k] = t
                for scalar_t, t in zip(self._scalar_ts, scalar_ph):
                    scalar_t.raw_tensor = t
                if self._batch_size_buf is not None:
                    self._batch_size_buf = bufs[-1]
                return core(all_raws[:n_params])
            finally:
                self._data_bufs.update(saved[0])
                self._lens_bufs.update(saved[1])
                for scalar_t, t in zip(self._scalar_ts, saved[2]):
                    scalar_t.raw_tensor = t
                self._batch_size_buf = saved[3]

        return aot_function(
            core_buf_inputs,
            fw_compiler=fw_compiler_logged,
            bw_compiler=inner_backend_,
            partition_fn=partition_fn,
            decompositions=select_decomp_table(),
            # all inputs: static shapes also with the shape env of inductor_disk_cache_ctx
            num_params_buffers=n_params + len(self._compiled_call_args([])),
        )

    def _make_compiled_segment(self) -> Callable[[List[torch.Tensor]], tuple]:
        """
        Build the Inductor-compiled first segment of a segmented step (see :func:`_capture_segmented`):
        ``compiled(param_raws, bufs...) -> (static total, per-loss outs..., boundary tensors...)``.
        Autograd-aware through the fw/bwd partition, so the backward graph replays the compiled bwd half
        from the boundary grads the eager segment leaves behind.
        """
        # noinspection PyProtectedMember
        from torch._inductor.compile_fx import compile_fx

        # noinspection PyProtectedMember
        torch._dynamo.reset()
        _apply_inductor_workarounds()
        slots = self._get_param_slots()
        n_outs = [0]

        def segment_core(raws):
            """the first segment on the given param raws, see above"""
            for slot, t in zip(slots, raws):
                slot.set(t)
            try:
                with rf.set_static_traceable_ctx():
                    extern_data = self._build_extern_data()
                    values = self._run_step(
                        extern_data,
                        step=self._step_t,
                        epoch=self._epoch_t,
                        epoch_continuous=self._epoch_continuous_t,
                        func=self._segments[0],
                    )
                    ctx = rf.get_run_ctx()
                    outs = []
                    loss_meta = []
                    for name, loss in ctx.losses.items():
                        outs.append(loss.get_summed_loss().raw_tensor)
                        inv = loss.get_inv_norm_factor()
                        inv_is_tensor = isinstance(inv, Tensor)
                        if inv_is_tensor:
                            outs.append(inv.raw_tensor)
                        loss_meta.append((name, loss, inv_is_tensor, None if inv_is_tensor else inv))
                    self._compiled_loss_meta = loss_meta
                    self._compiled_n_loss_outs = len(outs)
                    total = ctx.total_loss() if ctx.losses else None
                    total_raw = total.raw_tensor if isinstance(total, Tensor) else torch.zeros((), device=self._device)
                    self._boundary_spec, boundary = _flatten_boundary(values, batch_dim=self._batch_dim)
                n_outs[0] = 1 + len(outs) + len(boundary)
                return (total_raw,) + tuple(t.detach() for t in outs) + tuple(boundary)
            finally:
                for slot in slots:
                    slot.set(slot.raw)

        backend = compile_fx
        if self._debug_aot_eager:
            from functorch.compile import nop

            backend = nop
        return self._partitioned_aot(segment_core, n_params=len(slots), backend=backend, n_outs=lambda: n_outs[0])

    def _get_param_slots(self) -> List[_ParamSlot]:
        """the parameters of the compiled step, collected once, see :class:`_ParamSlot`"""
        if self._param_slots is None:
            self._param_slots = _model_param_slots(rf_params=self._rf_params, pt_model=self._pt_model)
        return self._param_slots

    def _compiled_call_args(self, raws: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        The compiled step's runtime inputs: the param raws, plus (partitioned mode,
        or torch >= 2.12) the data/lens buffers, the step and both epoch tensors
        and the batch size buffer (mask_padding_seqs).
        Those are closure state of step_core,
        which would otherwise be baked and constant-folded
        (seq lens frozen at trace-time values -> wrong losses).
        """
        if self._partitioned_buf_keys is None:
            return raws
        data_keys, lens_keys = self._partitioned_buf_keys
        return (
            list(raws)
            + [self._data_bufs[k] for k in data_keys]
            + [self._lens_bufs[k] for k in lens_keys]
            + self._scalar_bufs
            + ([self._batch_size_buf] if self._batch_size_buf is not None else [])
        )

    def _ensure_compiled(self) -> Callable[[List[torch.Tensor]], tuple]:
        """build the compiled step once; the first call traces + Inductor-compiles + autotunes"""
        if self._compiled_fn is None:
            self._compiled_fn = self._make_compiled_segment() if self._segmented else self._make_compiled_step()
            # drop the warmup ctx before the first compiled run:
            # its retained ~0.4 GiB counts against a tight first-run peak
            self._ctx = None
            gc.collect()
            torch.cuda.empty_cache()
            raws = [slot.raw for slot in self._get_param_slots()]
            # the first call traces and compiles, its execution is thrown away and leaves no trace on the state
            with self._training_state_preserved(), _allow_non_fake_inputs(), inductor_disk_cache_ctx():
                outs = self._compiled_fn(self._compiled_call_args(raws))
                if self._partitioned or self._segmented:
                    # the bwd graph compiles on the first backward
                    for p in self._grad_params:
                        p.grad.zero_()
                    if self._segmented:
                        self._take_compiled_segment_outs(outs)
                        self._segment_eager()
                        self._segment_backward(post_step=False)
                    else:
                        outs[0].backward()
        return self._compiled_fn

    def _bind_grads(self, raws: List[torch.Tensor], outs: tuple):
        """
        rebind .grad to the compiled grad outputs (fresh full grads -- no accumulation, no zeroing).
        A grad in another layout than its parameter (e.g. a conv weight grad which cuDNN computed channels-last)
        is copied into the parameter's layout first, as autograd's grad accumulation does it:
        the fused and foreach optimizer kernels need the same strides for params, grads and optimizer states
        (a foreach op takes its per-tensor fallback for the whole list, a fused one raises).
        """
        grad_outs = outs[self._compiled_n_loss_outs :]
        train_raws = [r for r in raws if r.requires_grad]
        assert len(train_raws) == len(grad_outs)
        for r, g in zip(train_raws, grad_outs):
            if g.stride() != r.stride():
                g = torch.empty_like(r).copy_(g)  # inside the capture: a graph-pool buffer, refreshed per replay
            r.grad = g

    def _capture_compiled(self, graph: torch.cuda.CUDAGraph):
        """
        Trace + compile + autotune on real inputs (outside capture), then capture.
        The compiled outputs are capture-pool allocations with stable addresses,
        refreshed in place by each replay.
        """
        compiled = self._ensure_compiled()
        raws = [slot.raw for slot in self._get_param_slots()]
        self._log_misaligned_inputs(raws)
        # plain warm run (in partitioned mode incl. backward: autotune + workspaces);
        # the replay after the capture is this batch's step, so this run leaves no trace on the state either
        with self._training_state_preserved():
            outs = compiled(self._compiled_call_args(raws))
            if self._partitioned:
                for p in self._grad_params:
                    p.grad.zero_()
                outs[0].backward()
        torch.cuda.synchronize()
        # release the warm runs' cached blocks: capture allocates from its own pool,
        # cannot reuse them, and cannot cudaFree during capture either;
        # without this release, capture needs the step footprint twice
        del outs
        torch.cuda.empty_cache()
        with cuda_graph_capture(graph):
            if self._partitioned:
                # in-graph: backward accumulates into the static grads -> zero first
                for p in self._grad_params:
                    p.grad.zero_()
            outs = compiled(self._compiled_call_args(raws))
            if self._partitioned:
                outs[0].backward()
            else:
                # host-side during capture: the grads are stable graph outputs
                self._bind_grads(raws, outs)
            if self._post_step is not None:
                self._post_step()  # in-graph: grad clip + optimizer step
        self._ctx = self._build_result_ctx(outs)

    def _build_result_ctx(self, outs: tuple) -> RunCtx:
        """
        Result-facing run ctx: scalar losses wrapping the compiled outputs
        (stable graph outputs under capture, refreshed in place by each replay).
        """
        ctx = RunCtx(
            stage="train_step",
            train_flag=True,
            step=self._step_t,
            epoch=self._epoch_t,
            epoch_continuous=self._epoch_continuous_t,
        )
        # partitioned and segmented mode: outs[0] is the differentiable total, the loss outputs follow
        i = 1 if (self._partitioned or self._segmented) else 0
        for name, loss_traced, inv_is_tensor, inv_static in self._compiled_loss_meta:
            summed = Tensor(name, dims=(), dtype=str(outs[i].dtype).split(".")[-1])
            summed.raw_tensor = outs[i]
            i += 1
            inv = Tensor(name + ":inv_norm", dims=(), dtype="int64")
            if inv_is_tensor:
                inv.dtype = str(outs[i].dtype).split(".")[-1]
                inv.raw_tensor = outs[i]
                i += 1
            else:
                inv.raw_tensor = torch.tensor(inv_static, dtype=torch.int64)
            ctx.losses[name] = Loss(
                loss=summed,
                name=name,
                scale=loss_traced.scale,
                as_error=loss_traced.as_error,
                use_normalized_loss=loss_traced.use_normalized_loss,
                use_flatten_frames=loss_traced.use_flatten_frames,
                custom_inv_norm_factor=inv,
            )
        assert i == self._compiled_n_loss_outs + (1 if (self._partitioned or self._segmented) else 0)
        return ctx

    def _log_misaligned_inputs(self, raws: List[torch.Tensor]) -> None:
        """
        One-time diagnostic:
        Inductor clones every graph input whose data pointer is not 16-byte aligned,
        per call (memory + step time). Log the offenders.
        """
        bad = [(i, tuple(r.shape), r.data_ptr() % 16) for i, r in enumerate(raws) if r.data_ptr() % 16 != 0]
        if bad:
            print(
                f"torch_cuda_graph WARNING: {len(bad)} misaligned compiled-graph inputs"
                f" (Inductor clones each per call): {bad[:10]}"
            )

    def _run_compiled_eager(self) -> RunCtx:
        """
        opts "capture": False: launch the compiled bound-shaped program eagerly (no graph).
        Outputs are fresh tensors each call -> grads/ctx rebound per step.
        """
        raws = [slot.raw for slot in self._get_param_slots()]
        if self._compiled_n_calls == 0:
            self._log_misaligned_inputs(raws)
        self._compiled_n_calls += 1
        if self._partitioned:
            for p in self._grad_params:
                p.grad.zero_()
        outs = self._compiled_fn(self._compiled_call_args(raws))
        if self._debug_nan_dump_inputs:
            self._check_finite_dump_inputs(outs)
        if self._partitioned:
            outs[0].backward()
        else:
            self._bind_grads(raws, outs)
        if self._post_step is not None:
            self._post_step()  # grad clip + optimizer step (plain eager here)
        self._ctx = self._build_result_ctx(outs)
        return self._ctx

    def _take_compiled_segment_outs(self, outs: tuple) -> None:
        """
        :param outs: what the compiled first segment returned, see :func:`_make_compiled_segment`
        """
        self._static_total = outs[0]
        self._boundary_outs = list(outs[1 + self._compiled_n_loss_outs :])

    def _segment_forward(self) -> None:
        """
        The first segment on the static buffers, plain (uncompiled): the static losses reduced in place,
        the boundary taken apart into tensors (see :func:`_flatten_boundary`).
        Inside a capture, everything it leaves behind refreshes with every replay.
        """
        for p in self._grad_params:
            p.grad.zero_()
        with rf.set_static_traceable_ctx():
            extern_data = self._build_extern_data()
            values = self._run_step(
                extern_data,
                step=self._step_t,
                epoch=self._epoch_t,
                epoch_continuous=self._epoch_continuous_t,
                func=self._segments[0],
            )
            ctx = rf.get_run_ctx()
            self._reduce_all_losses(ctx)
            total = ctx.total_loss() if ctx.losses else None
            self._boundary_spec, self._boundary_outs = _flatten_boundary(values, batch_dim=self._batch_dim)
        self._static_ctx = ctx
        self._static_total = total.raw_tensor if isinstance(total, Tensor) else None

    def _drop_segment_refs(self) -> None:
        """
        Let go of everything a previous run of the first segment left behind.
        Its autograd graph keeps the grad accumulators of the parameters alive,
        and a capture which picks those up again inherits the stream they were made on,
        which for a run on the default stream breaks the capture.
        """
        self._ctx = None
        self._static_ctx = None
        self._static_total = None
        self._boundary_outs = []

    def _segment_eager(self) -> RunCtx:
        """
        The second segment, eager at the batch's own shapes, on leaves detached from the boundary tensors,
        then its backward, which leaves the boundary grads in the static grad buffers
        the backward graph starts from (and the grads of the parameters it uses in their .grad, directly).
        It sees only what the first segment returned, never the extern data, whose packed layouts the graph owns.

        :return: the run ctx with the eager losses
        """
        leaves = [t.detach().requires_grad_(t.requires_grad) for t in self._boundary_outs]
        if self._batch_dim_bounded and self._mask_padding_seqs:
            # the batch dim drops what the first segment cached on it (traced tensors when compiled),
            # its size is the real batch size buffer again
            self._batch_dim.reset_eager()
            self._batch_dim.dyn_size_ext.raw_tensor = self._batch_size_buf
        values = _unflatten_boundary(self._boundary_spec, leaves, batch_dim=self._batch_dim)
        self._run_step(
            None,
            step=self._global_train_step,
            epoch=self._epoch,
            epoch_continuous=self._epoch_continuous,
            func=self._segments[1],
            **values,
        )
        ctx = rf.get_run_ctx()
        total = ctx.total_loss() if ctx.losses else None
        if isinstance(total, Tensor):
            total.raw_tensor.backward()
        for i, (out, leaf) in enumerate(zip(self._boundary_outs, leaves)):
            if not out.requires_grad:
                continue
            buf = self._boundary_grad_bufs.get(i)
            if buf is None:
                buf = torch.zeros_like(out)
                self._boundary_grad_bufs[i] = buf
            if leaf.grad is None:
                buf.zero_()
            else:
                buf.copy_(leaf.grad)
        return ctx

    def _segment_backward(self, *, post_step: bool) -> None:
        """
        The backward of the first segment, from the static total and the boundary grad buffers
        into the static param grads, which the eager segment already holds its share in.

        :param post_step: whether the in-graph grad clip and optimizer step follow (opts "capture_optimizer")
        """
        tensors = []
        grads = []
        if self._static_total is not None and self._static_total.requires_grad:
            tensors.append(self._static_total)
            grads.append(torch.ones_like(self._static_total))
        for i, out in enumerate(self._boundary_outs):
            if out.requires_grad:
                tensors.append(out)
                grads.append(self._boundary_grad_bufs[i])
        if tensors:
            torch.autograd.backward(tensors, grad_tensors=grads)
        if post_step and self._post_step is not None:
            self._post_step()

    def _merged_ctx(self, eager_ctx: RunCtx) -> RunCtx:
        """
        :param eager_ctx: the run ctx of the second segment of this step
        :return: one ctx with the losses of both segments, the static ones refreshed by the replay
        """
        both = set(self._ctx.losses) & set(eager_ctx.losses)
        assert not both, f"torch_cuda_graph segmented: both segments mark the losses {sorted(both)}"
        ctx = RunCtx(
            stage="train_step",
            train_flag=True,
            step=self._step_t,
            epoch=self._epoch_t,
            epoch_continuous=self._epoch_continuous_t,
        )
        ctx.losses.update(self._ctx.losses)
        ctx.losses.update(eager_ctx.losses)
        return ctx

    def _run_segmented_uncaptured(self) -> RunCtx:
        """one whole segmented step without a graph and without the optimizer step, plain, for the kernel warmup"""
        self._segment_forward()
        self._ctx = self._static_ctx
        eager_ctx = self._segment_eager()
        self._segment_backward(post_step=False)
        return self._merged_ctx(eager_ctx)

    def _capture_segmented(self) -> RunCtx:
        """
        Opts "segmented": capture the first segment as a forward graph, run the eager segment on this batch,
        capture the backward of the first segment as a second graph on the same pool, replay it, and from
        then on every step is replay, eager segment, replay (see :func:`run_train_step`).

        :return: the run ctx of this step
        """
        graph = torch.cuda.CUDAGraph()
        if self._compile:
            compiled = self._ensure_compiled()
            raws = [slot.raw for slot in self._get_param_slots()]
            self._log_misaligned_inputs(raws)
            # plain warm run incl. both backward halves (autotune + workspaces), training state left alone
            with self._training_state_preserved():
                self._take_compiled_segment_outs(compiled(self._compiled_call_args(raws)))
                for p in self._grad_params:
                    p.grad.zero_()
                self._segment_eager()
                self._segment_backward(post_step=False)
                torch.cuda.synchronize()
            self._drop_segment_refs()
            torch.cuda.empty_cache()
            with cuda_graph_capture(graph):
                for p in self._grad_params:
                    p.grad.zero_()
                outs = compiled(self._compiled_call_args(raws))
            self._ctx = self._build_result_ctx(outs)
            self._take_compiled_segment_outs(outs)
            del outs
        else:
            self._drop_segment_refs()
            with cuda_graph_capture(graph):
                self._segment_forward()
            self._ctx = self._static_ctx
        self._graph = graph
        self._log_graph_pool_size(graph)
        graph.replay()
        eager_ctx = self._segment_eager()
        graph_bw = torch.cuda.CUDAGraph()
        # on the pool of the forward graph, which cuda_graph_capture does not take, so the lock directly
        with capture_lock, torch.cuda.graph(graph_bw, pool=graph.pool()):
            self._segment_backward(post_step=True)
        self._graph_bw = graph_bw
        torch.cuda.reset_peak_memory_stats()
        graph_bw.replay()
        return self._merged_ctx(eager_ctx)
    def _capture_variants(self) -> None:
        """
        opts "variants": first trace and compile the program of every variant,
        then capture all of them into one shared pool, the last value (the largest) first.
        A capture directly after each compile would hold the pool of the earlier graphs
        during the later compile runs, so the activations would be needed twice.
        The graphs never replay at the same time, so the smaller ones reuse the blocks of the largest.

        Each graph copies its grads into the static ``.grad`` buffers,
        so their addresses stay the same for all variants
        (an optimizer step captured on them would recapture at every change, see :mod:`.optimizer_step`).
        """
        global _current_step_variant
        raws = [slot.raw for slot in self._get_param_slots()]
        self._log_misaligned_inputs(raws)
        train_raws = [r for r in raws if r.requires_grad]
        compiled = []
        steps = []
        pool = torch.cuda.graph_pool_handle()
        try:
            for variant in self._variant_values:
                _current_step_variant = variant
                compiled_fn = self._make_compiled_step()
                # the first call traces and compiles, its execution is thrown away and leaves no trace on the state
                with self._training_state_preserved(), _allow_non_fake_inputs(), inductor_disk_cache_ctx():
                    outs = compiled_fn(self._compiled_call_args(raws))
                del outs
                torch.cuda.empty_cache()
                compiled.append((compiled_fn, self._compiled_loss_meta, self._compiled_n_loss_outs))
            _current_step_variant = None
            for compiled_fn, loss_meta, n_loss_outs in reversed(compiled):
                self._compiled_loss_meta, self._compiled_n_loss_outs = loss_meta, n_loss_outs
                graph = torch.cuda.CUDAGraph()
                with cuda_graph_capture(graph, pool=pool):
                    outs = compiled_fn(self._compiled_call_args(raws))
                    grad_outs = outs[n_loss_outs:]
                    assert len(train_raws) == len(grad_outs)
                    for r, g in zip(train_raws, grad_outs):
                        r.grad.copy_(g)
                steps.append((graph, self._build_result_ctx(outs)))
                del outs, grad_outs
        except torch.OutOfMemoryError:
            self._write_memory_snapshot()
            raise
        finally:
            _current_step_variant = None
        steps.reverse()
        self._variant_steps = steps
        self._log_graph_pool_size(steps[0][0])
        # as in run_train_step: count the pool once in the reported usage
        torch.cuda.reset_peak_memory_stats()

    def _run_variant_step(self, *, global_train_step: int) -> RunCtx:
        """
        opts "variants": replay the graph of the variant selected for this step.
        The loss tensors of the other variants' ctx are not valid meanwhile (shared pool).
        """
        variant = self._variant_select(global_train_step=global_train_step, **get_fwd_compat_kwargs())
        assert variant in self._variant_values, (
            f"torch_cuda_graph: variants select returned {variant!r} for step {global_train_step},"
            f" not one of the values {self._variant_values!r}"
        )
        if self._variant_steps is None:
            self._capture_variants()
        graph, ctx = self._variant_steps[self._variant_values.index(variant)]
        graph.replay()
        return ctx

    def run_train_step(
        self,
        extern_data_raw: Dict[str, Union[torch.Tensor, numpy.ndarray]],
        *,
        global_train_step: int,
        epoch: int,
        epoch_continuous: Optional[float],
    ) -> RunCtx:
        """
        Run one train step: copy the batch into the static buffers,
        then eager warmup / one-time capture / graph replay. Backward included;
        the optimizer step is the caller's job unless "capture_optimizer".

        :param extern_data_raw:
        :param global_train_step:
        :param epoch:
        :param epoch_continuous: None if not known, the traced step reads NaN then
        :return: the run ctx holding the losses; under replay the capture-time ctx,
            its loss tensors refreshed by the replay
        """
        if self._debug_nan_dump_inputs:
            self._last_extern_data_raw = extern_data_raw
        self._global_train_step = global_train_step
        self._epoch = epoch
        self._epoch_continuous = epoch_continuous
        self._copy_in(extern_data_raw)
        self._step_buf.fill_(global_train_step)
        self._epoch_buf.fill_(epoch)
        self._epoch_continuous_buf.fill_(float("nan") if epoch_continuous is None else epoch_continuous)
        if self._variant_values is not None:
            return self._run_variant_step(global_train_step=global_train_step)
        if self._graph is not None:
            self._graph.replay()
            if self._segmented:
                eager_ctx = self._segment_eager()
                self._graph_bw.replay()
                return self._merged_ctx(eager_ctx)
            return self._ctx
        if self._compiled_fn is not None:  # "capture": False mode, post-warmup
            return self._run_compiled_eager()
        if self._n_eager < self.warmup_steps:
            self._n_eager += 1
            # eager warmup on a non-default stream, see the module docstring
            self._eager_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self._eager_stream):
                self._ctx = self._warmup_step_dynamic(
                    extern_data_raw, global_train_step=global_train_step, epoch=epoch, epoch_continuous=epoch_continuous
                )
            torch.cuda.current_stream().wait_stream(self._eager_stream)
            return self._ctx
        if not self._compile:
            # side-stream warmup (kernel/cudnn warmup; each _step call is cold w.r.t. dim/layout caches);
            # without the optimizer step, these runs are thrown away, the replay below is this batch's step,
            # so they leave no trace on the training state either
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s), self._training_state_preserved():
                for _ in range(3):
                    if self._segmented:
                        self._run_segmented_uncaptured()
                    else:
                        self._step(post_step=False)
            torch.cuda.current_stream().wait_stream(s)
        # with warmup_steps 0 there was no real optimizer step yet: create the lazy state
        # explicitly -- no-op if a warmup step already did
        self._materialize_optimizer_state()
        torch.cuda.synchronize()
        # release the warmup's cached blocks before the compiled program / capture
        # allocates its own (bound-sized, differently-shaped) pool -- see _warmup_step_dynamic
        torch.cuda.empty_cache()
        try:
            if self._segmented:
                assert self._capture_graph, 'torch_cuda_graph: "segmented" needs "capture"'
                return self._capture_segmented()
            if self._compile and not self._capture_graph:
                self._ensure_compiled()
                return self._run_compiled_eager()
            graph = torch.cuda.CUDAGraph()
            if self._compile:
                # the compiled step warms itself (trace + compile + autotune, pre-capture)
                self._capture_compiled(graph)
            else:
                with cuda_graph_capture(graph):
                    # cold capture: this _step call recomputes every dim/layout cache IN-graph
                    self._ctx = self._step()
        except torch.OutOfMemoryError:
            self._write_memory_snapshot()
            raise
        self._graph = graph
        self._log_graph_pool_size(graph)
        # the pool's blocks were live during capture (inside max_memory_allocated) and are
        # freed-but-retained after (outside it); reset the peak so the reported usage
        # (allocated + pool, see the engine) counts the pool exactly once
        torch.cuda.reset_peak_memory_stats()
        # capture only records the kernels; replay now to actually compute this batch
        graph.replay()
        return self._ctx

    def release(self) -> None:
        """
        Destroy the captured graph and give its private pool back.

        Must happen before the NCCL process group is destroyed (see :func:`returnn.__main__.finalize`):
        the communicator destruction waits until every CUDA graph referencing the communicator is gone,
        so with an in-graph collective
        (distributed batch norm, see ``rf_batch_norm_distributed``),
        ``destroy_process_group`` blocks forever when the graph outlives it.
        See https://github.com/pytorch/pytorch/issues/115388.

        Also switches the bound-shape dim state off (see :func:`set_bound_shapes_enabled`),
        so that later engines in the same process see the dims as before.
        """
        self.set_bound_shapes_enabled(False)
        global _graph_pools_reserved
        if self._variant_steps is not None:
            graphs = [graph for graph, _ in self._variant_steps]
            self._variant_steps = None  # the ctx losses live in the pool as well
            for graph in graphs:
                graph.reset()
            _graph_pools_reserved = 0
        if self._graph is None:
            return
        # the ctx losses live in the pool, which is only freed once they are gone
        self._ctx = None
        self._static_ctx = None
        self._boundary_outs = []
        self._static_total = None
        if self._graph_bw is not None:
            self._graph_bw.reset()
            self._graph_bw = None
        self._graph.reset()
        self._graph = None
        _graph_pools_reserved = 0

    @staticmethod
    def _log_graph_pool_size(graph: torch.cuda.CUDAGraph) -> None:
        """
        One-time report of the graph's private pool:
        freed as tensors after capture but reserved for replay,
        so the allocated stat under-reports by the whole pool (9 vs ~46 GB at loq base).
        Also registered for the engine's memory log.
        """
        pool_id = graph.pool()
        segs = torch.cuda.memory_snapshot()
        # segment_pool_id absent (older torch) -> .get() None never matches -> tot 0, no report
        tot = sum(s.get("total_size", 0) for s in segs if s.get("segment_pool_id") == pool_id)
        live = sum(s.get("allocated_size", 0) for s in segs if s.get("segment_pool_id") == pool_id)
        global _graph_pools_reserved
        _graph_pools_reserved = tot
        if tot:
            print(
                f"torch_cuda_graph: private pool {tot / 2**30:.2f} GiB reserved"
                f" ({live / 2**30:.2f} GiB live outputs/buffers)"
                f" -- the pool is INVISIBLE in (max_)memory_allocated",
                flush=True,
            )

    def _check_finite_dump_inputs(self, outs: tuple) -> None:
        """see the debug_nan_dump_inputs option; syncs every step, debug only"""
        bad = None
        for i, o in enumerate(outs[: self._compiled_n_loss_outs]):
            if isinstance(o, torch.Tensor) and not torch.isfinite(o).all():
                bad = i
                break
        if bad is None:
            return
        fn = f"nan-step-inputs-call{self._compiled_n_calls}.pt"
        torch.save(
            {
                "call_idx": self._compiled_n_calls,
                "bad_loss_out_idx": bad,
                "loss_outs": [
                    o.detach().cpu() if isinstance(o, torch.Tensor) else o for o in outs[: self._compiled_n_loss_outs]
                ],
                "extern_data_raw": {
                    k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
                    for k, v in (self._last_extern_data_raw or {}).items()
                },
            },
            fn,
        )
        raise Exception(
            f"torch_cuda_graph debug_nan_dump_inputs:"
            f" non-finite loss output {bad} at compiled call {self._compiled_n_calls},"
            f" batch dumped to {fn}"
        )

    def _write_memory_snapshot(self) -> None:
        """dump the recorded CUDA allocator history (see the dump_memory_snapshot option)"""
        if not self._dump_memory_snapshot:
            return
        import logging

        fn = "cuda-memory-snapshot.pickle"
        # noinspection PyProtectedMember
        torch.cuda.memory._dump_snapshot(fn)
        logging.getLogger("returnn").warning("torch_cuda_graph: CUDA memory snapshot dumped to %s", fn)
