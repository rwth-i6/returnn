"""
Native ops for Torch, similar to :mod:`returnn.tf.native_op`.
"""

from __future__ import annotations
from typing import Optional, Any, Callable, Tuple, Dict
import os
import sys
import warnings
from textwrap import dedent
from threading import RLock

import torch

from returnn import native_op
from returnn.tensor import Tensor, Dim

# noinspection PyProtectedMember
from returnn.frontend._cache import Cache
from .native_op_code_compiler import OpCodeCompiler


_base_dir = os.path.dirname(os.path.dirname(os.path.abspath(os.path.dirname(__file__))))
_base_dir = os.path.realpath(_base_dir)  # Make canonical path-name.


# backend-neutral, so it lives in returnn.native_op; re-exported here for the existing callers
OpDescription = native_op.OpDescription


class OpMaker:
    """
    https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html
    https://docs.pytorch.org/cppdocs/
    """

    with_cuda: Optional[bool] = None
    global_lock = RLock()
    mod_cache = {}  # cache_key -> mod
    op_cache = {}  # cache_key -> op
    fake_impl_registered = set()  # torch.library qualnames, see :func:`_register_fake_impl`
    log_stream = sys.stdout

    def __init__(
        self,
        description: OpDescription,
        *,
        compiler_opts: Optional[Dict[str, str]] = None,
        with_cuda: Optional[bool] = None,
    ):
        """
        :param description:
        :param compiler_opts: passed on to OpCodeCompiler as kwargs
        :param with_cuda: override auto-detection of CUDA availability
        """
        if with_cuda is not None:
            self.with_cuda = with_cuda
        else:
            self._cls_init_with_cuda()
        self.description = description
        self.name = description.name
        self.compiler_opts = compiler_opts or {}

    @classmethod
    def _cls_init_with_cuda(cls):
        if cls.with_cuda is None:
            cls.with_cuda = torch.cuda.is_available()

    @property
    def op_name(self) -> str:
        """op name"""
        return self.name

    @property
    def cache_key(self) -> str:
        """cache key"""
        return self.name

    @property
    def support_native_op_cpp_filename(self) -> str:
        """
        :return: filename of NativeOp.cpp
        """
        support_native_op_cpp_filename = "%s/native_op.cpp" % _base_dir
        assert os.path.exists(support_native_op_cpp_filename)
        return support_native_op_cpp_filename

    def _make_code(self):
        # https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html
        # https://docs.pytorch.org/cppdocs/

        # We also include NativeOp.cpp.

        # noinspection PyProtectedMember
        in_info, out_info, _ = native_op.NativeOpBaseMixin._resolve_want_inplace_dummy(
            in_info=self.description.in_info, out_info=self.description.out_info
        )

        # noinspection PyShadowingNames
        def map_name(v: Dict[str, Any], is_out: bool = False) -> str:
            """name"""
            name = v["name"].lower()
            if is_out:
                name = "_out_%s" % name
            else:
                name = "_in_%s" % name
            return name

        # noinspection PyShadowingNames
        def map_type(v: Dict[str, Any]) -> str:
            """dtype"""
            t = v.get("dtype", "float32")
            if t == "float32":
                return "at::kFloat"
            elif t == "int32":
                return "at::kInt"
            else:
                raise NotImplementedError("unsupported dtype %r" % t)

        # noinspection shadowing-names
        def make_compute_code(*, cuda: bool = False) -> str:
            """compute code"""

            code_device_specific = ""
            if cuda:
                tensor_vars = [v for v in in_info if _schema_type_str(v) == "Tensor"]
                if tensor_vars:
                    code_device_specific += dedent(f"""\
                        at::Device _device = {map_name(tensor_vars[0])}.device();
                        at::OptionalDeviceGuard _device_guard(_device);
                        """)
                else:
                    code_device_specific += "at::Device _device = at::kCUDA;\n"

            code_forward_io = ""
            out_is_ref = {}  # output vars which are inplace, out_name -> in_idx
            # want_inplace: output-index which this input should operate on
            # Unlike the Theano variant, we always do it inplace,
            # so the user has to make a copy if this is not the intention.
            for in_idx, v in enumerate(in_info):
                out_idx = v.get("want_inplace", -1)
                if out_idx >= 0:
                    code_forward_io += dedent(f"""\
                        torch::Tensor {map_name(out_info[out_idx], is_out=True)} = {map_name(v)};  // inplace
                        """)
                    out_name = out_info[out_idx]["name"]
                    assert out_name not in out_is_ref
                    out_is_ref[out_name] = in_idx

            code_set_io = ""
            for in_idx, v in enumerate(in_info):
                if _schema_type_str(v) != "Tensor":
                    code_set_io += dedent(f"""\
                        torch::Tensor {map_name(v)}_tensor = torch::tensor({map_name(v)}, torch::dtype({map_type(v)}));
                        """)
                    continue  # scalar input
                ndim = len(v["shape"])
                code_set_io += dedent(f"""\
                    if({map_name(v)}.scalar_type() != {map_type(v)}) {{
                        {map_name(v)} = {map_name(v)}.to(torch::dtype({map_type(v)}));
                    }}
                    """)
                code_set_io += dedent(f"""\
                    TORCH_CHECK(
                        {map_name(v)}.dim() == {ndim},
                        "{v["name"]} shape ndim is not {ndim}, got shape ", {map_name(v)}.sizes());
                    """)
                for axis, d in enumerate(v["shape"]):
                    if isinstance(d, int):
                        code_set_io += dedent(f"""\
                            TORCH_CHECK(
                                {map_name(v)}.size({axis}) == {d},
                                "{v["name"]} shape[{axis}] != {d}, got shape ", {map_name(v)}.sizes());
                            """)

            for out_idx, v in enumerate(out_info):
                out_name = out_info[out_idx]["name"]
                if out_name in out_is_ref:  # is ref on input
                    pass
                else:  # no ref
                    cshape = "{%s}" % ", ".join(
                        [
                            str(dim) if isinstance(dim, int) else f"{map_name(in_info[dim[0]])}.size({dim[1]})"
                            for dim in v["shape"]
                        ]
                    )
                    code_set_io += dedent(f"""\
                        torch::Tensor {map_name(v, is_out=True)}
                            = torch::zeros({cshape}, torch::dtype({map_type(v)}){".device(_device)" if cuda else ""});
                        """)

            code_set_contiguous = ""
            for v in in_info:
                if v.get("need_contiguous", False) and _schema_type_str(v) == "Tensor":
                    code_set_contiguous += dedent(f"""\
                        if(!{map_name(v)}.is_contiguous()) {{
                            {map_name(v)} = {map_name(v)}.contiguous();
                        }}
                        """)

            # The user code uses inputs and outputs arrays.
            _code_wrap_io_input_vars_list = [
                f"&{map_name(v)}" + ("" if _schema_type_str(v) == "Tensor" else "_tensor") for v in in_info
            ]
            code_wrap_io = dedent(f"""\
                static const int n_inputs = {len(in_info)}, n_outputs = {len(out_info)};
                torch::Tensor* inputs[n_inputs] = {{
                    {", ".join(_code_wrap_io_input_vars_list)} }};
                torch::Tensor* _outputs_ptr[n_outputs] = {{
                    {", ".join(f"&{map_name(v, is_out=True)}" for v in out_info)} }};
                torch::Tensor** outputs[n_outputs] = {{
                    {", ".join(f"&_outputs_ptr[{i}]" for i in range(len(out_info)))} }};
                """)

            code_user = self.description.c_fw_code % {"fail": "assert(false);"}

            code_return = "return std::make_tuple(%s);\n" % ", ".join([map_name(v, is_out=True) for v in out_info])

            code_compute = "\n\n".join(
                [
                    code_device_specific,
                    code_forward_io,
                    code_set_io,
                    code_set_contiguous,
                    code_wrap_io,
                    code_user,
                    code_return,
                ]
            )

            return code_compute

        code_header = ""
        code_header += dedent("""\
            #include <torch/extension.h>
            #include <torch/types.h>
            #include <c10/core/CPUAllocator.h>
            """)
        if self.with_cuda:
            code_header += dedent("""\
              #include <cuda.h>
              #include <cuda_runtime.h>
              #include <math_constants.h>
              #include <ATen/cuda/CUDAContext.h>
              #include <c10/cuda/CUDACachingAllocator.h>
              """)

        # noinspection shadowing-names
        def _schema_type_str(v: Dict[str, Any], *, c: bool = False) -> str:
            if v.get("host_memory", False):
                assert v["ndim"] == 0  # not supported otherwise...
                dtype = v.get("dtype", "float32")
                if dtype == "float32":
                    if c:
                        return "float32_t"
                    return "float"
                elif dtype == "int32":
                    if c:
                        return "int64_t"  # int8_t, int64_t and bool are supported as an integral argument type
                    return "int"
                else:
                    raise NotImplementedError("unsupported dtype %r" % dtype)
            if c:
                return "torch::Tensor"
            return "Tensor"

        # https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/README.md#func
        alias_of_out = {}
        for v in in_info:
            out_idx = v.get("want_inplace", -1)
            if out_idx >= 0:
                alias_of_out[out_idx] = chr(ord("a") + len(alias_of_out))
        in_alias = {id(v): alias_of_out[v["want_inplace"]] for v in in_info if v.get("want_inplace", -1) >= 0}

        # noinspection shadowing-names
        def _in_schema_str(v: Dict[str, Any]) -> str:
            s = _schema_type_str(v)
            a = in_alias.get(id(v))
            return f"Tensor({a}!)" if a and s == "Tensor" else s

        # noinspection shadowing-names
        def _out_schema_str(i: int, v: Dict[str, Any]) -> str:
            s = _schema_type_str(v)
            a = alias_of_out.get(i)
            return f"Tensor({a}!)" if a and s == "Tensor" else s

        func_schema_str = "(%s)" % ", ".join(
            f"{_in_schema_str(v)} {v['name']}" for v in in_info
        ) + " -> (%s)" % ", ".join(_out_schema_str(i, v) for i, v in enumerate(out_info))

        code_header += dedent(
            f"""\
            #define _ns  // so _ns::something will use the root namespace
            #define TORCH 1
            #define CUDA 0
            // survives the later `#undef CUDA` (Torch name collision): op code that needs a
            // compile-time CUDA test must use RETURNN_CUDA (see e.g. norm_block_dim in native_op.py)
            #define RETURNN_CUDA 0
            #include "{self.support_native_op_cpp_filename}"

            TORCH_LIBRARY({self.op_name}, m) {{
                m.def("{self.op_name}{func_schema_str}");
            }}

            """
        )

        if self.description.cpu_support:
            # noinspection PyProtectedMember
            code_cpu_op = self.description._reduce_c_extra_support_code(self.description.c_extra_support_code)
            code_cpu_op += dedent(
                f"""\

                std::tuple<{", ".join(["torch::Tensor"] * len(out_info))}>
                {self.op_name}_cpu(
                    {", ".join(f"{_schema_type_str(v, c=True)} {map_name(v)}" for v in in_info)}
                ) {{
                """
            )
            code_cpu_op += make_compute_code()
            code_cpu_op += dedent(
                f"""\
                }}

                TORCH_LIBRARY_IMPL({self.op_name}, CPU, m) {{
                    m.impl("{self.op_name}", &{self.op_name}_cpu);
                }}
                """
            )
        else:
            code_cpu_op = ""

        if self.with_cuda:
            # noinspection PyProtectedMember
            code_cuda_op = dedent(f"""\
                namespace _cuda_impl {{

                    #ifdef _ns
                      #undef _ns
                      #define _ns _ns
                    #endif
                    namespace _ns = ::_cuda_impl;
                    #undef Ndarray_memcpy
                    #undef Ndarray_memset
                    #undef Ndarray_sgemm
                    #undef Ndarray_sgemv
                    #undef Ndarray_sgemm_batched
                    #undef DEF_KERNEL
                    #undef start_dev_kernel
                    #undef assert_cmp
                    #undef threadIdx
                    #undef blockIdx
                    #undef blockDim
                    #undef gridDim
                    #undef DEF_SHARED
                    #undef DEV_FUNC
                    #undef HANDLE_LAST_ERROR
                    #undef HOST_FUNC
                    #undef INF_F
                    #undef NAN_F
                    #undef elem_atomic_add
                    #undef elem_atomic_cas
                    #undef elem_atomic_min
                    #undef float_as_int
                    #undef int_as_float
                    #undef start_dev_kernel2
                    #undef CHECK_WITH_MSG

                    #undef CUDA
                    #define CUDA 1
                    #undef RETURNN_CUDA
                    #define RETURNN_CUDA 1  // survives the CUDA undef below

                    #include "{self.support_native_op_cpp_filename}"

                    #undef CUDA  // name collision in Torch code below
                    // NOTE: `#if CUDA` in op code appended after this point sees CUDA UNDEFINED (0!)
                    // -- that silently serialized the normalize kernel (block dim 1) for years.
                    // Use RETURNN_CUDA instead.
                """)
            # noinspection PyProtectedMember
            code_cuda_op += self.description._reduce_c_extra_support_code(self.description.c_extra_support_code)
            code_cuda_op += dedent(f"""\

                    std::tuple<{", ".join(["torch::Tensor"] * len(out_info))}>
                    {self.op_name}_cuda(
                        {", ".join(f"{_schema_type_str(v, c=True)} {map_name(v)}" for v in in_info)}
                    ) {{
                """)
            code_cuda_op += make_compute_code(cuda=True)
            code_cuda_op += dedent(f"""\
                    }}

                    TORCH_LIBRARY_IMPL({self.op_name}, CUDA, m) {{
                        m.impl("{self.op_name}", &{self.op_name}_cuda);
                    }}
                }}  // namespace _cuda_impl
                """)
        else:
            code_cuda_op = ""

        return code_header + code_cpu_op + code_cuda_op

    def _make_mod(self):
        if self.cache_key in self.mod_cache:
            return self.mod_cache[self.cache_key]

        comp = OpCodeCompiler(
            base_name=self.name,
            code_version=self.description.code_version,
            code=self._make_code(),
            include_deps=[self.support_native_op_cpp_filename],
            use_cuda_if_available=self.with_cuda,
            log_stream=self.log_stream,
            **dict(self.compiler_opts),
        )
        mod = comp.load_module()
        mod._op_compiler = comp
        self.mod_cache[self.cache_key] = mod
        return mod

    def _register_fake_impl(self):
        """
        Fake (meta) impl for PT2 fake-tensor propagation (torch.compile / make_fx -> Inductor):
        output shapes are closed-form from the op description
        (out_info shape entries: literal int, or (in_idx, dim_idx) referencing an input dim).
        """
        import torch.library

        if not hasattr(torch.library, "register_fake"):  # torch < 2.4
            return
        qualname = f"{self.op_name}::{self.op_name}"
        if qualname in self.fake_impl_registered:
            # same op name from another cache key; the fake impl is shape-generic, one is enough
            return
        out_info = self.description.out_info
        dtype_map = {"float32": torch.float32, "int32": torch.int32, "int8": torch.int8, "int64": torch.int64}

        def _fake_impl(*args):
            device = next(a.device for a in args if isinstance(a, torch.Tensor))
            outs = []
            for o in out_info:
                shape = []
                for d in o["shape"]:
                    if isinstance(d, int):
                        shape.append(d)
                    else:
                        in_idx, dim_idx = d
                        shape.append(args[in_idx].shape[dim_idx])
                outs.append(torch.empty(shape, dtype=dtype_map[o.get("dtype", "float32")], device=device))
            return tuple(outs)

        torch.library.register_fake(qualname, _fake_impl)
        self.fake_impl_registered.add(qualname)

    def make_op(self):
        """
        :return: op
        """
        with self.global_lock:
            if self.cache_key in self.op_cache:
                return self.op_cache[self.cache_key]
            mod = self._make_mod()
            op = getattr(mod, self.op_name)
            op._op_maker = self
            op._op_module = mod
            self.op_cache[self.cache_key] = op
            self._register_fake_impl()

            if self.description.is_grad_defined:
                pass  # not implemented yet...

        return op


def make_op(cls, **kwargs):
    """
    :param type[returnn.native_op.NativeOpGenBase] cls:
    :param kwargs: passed to OpMaker
    :return: op
    :rtype: (torch.Tensor) -> tuple[torch.Tensor]
    """
    maker = OpMaker(OpDescription.from_gen_base(cls), **kwargs)
    return maker.make_op()


def ctc_loss(
    *,
    logits: torch.Tensor,
    logits_seq_lens: torch.Tensor,
    targets: torch.Tensor,
    targets_seq_lens: torch.Tensor,
    label_loop: bool = True,
    logits_time_major: bool = False,
    logits_normalize: bool = True,
    blank_index: int = -1,
    max_approx: bool = False,
) -> torch.Tensor:
    """
    Similar to :func:`tf.nn.ctc_loss`.
    We use our :func:`fast_baum_welch`.
    Also see :class:`FastBaumWelchLoss`.

    :param logits: (time,batch,dim) or (batch,time,dim). unnormalized (before softmax)
    :param logits_seq_lens: shape (batch,) of int32|int64
    :param logits_time_major:
    :param targets: batch-major, [batch,time]
    :param targets_seq_lens: (batch,)
    :param label_loop: (ctc_merge_repeated in tf.nn.ctc_loss)
    :param logits_normalize: apply log_softmax on logits (default).
      if False, you might also set grad_wrt_softmax_in=False
    :param blank_index: vocab index of the blank symbol
    :param max_approx: use max approximation (Viterbi) instead of full sum
    :return: loss, shape (batch,)
    """
    from .array_ import sequence_mask_time_major

    assert logits.ndim == 3
    dim = logits.shape[-1]
    if not logits_time_major:
        logits = torch.transpose(logits, 0, 1)  # (time,batch,dim)

    if blank_index < 0:
        blank_index += dim
    assert 0 <= blank_index < dim
    edges, weights, start_end_states = get_ctc_fsa_fast_bw(
        targets=targets, seq_lens=targets_seq_lens, blank_idx=blank_index, label_loop=label_loop
    )
    n_states = _get_ctc_fsa_fast_bw_num_states(targets)

    seq_mask = sequence_mask_time_major(logits_seq_lens, maxlen=logits.shape[0])  # (time,batch), bool

    if max_approx:
        log_probs = torch.log_softmax(logits, dim=-1) if logits_normalize else logits  # (time,batch,dim)
        alignment, _ = fast_viterbi(
            am_scores=log_probs,
            am_seq_len=logits_seq_lens,
            edges=edges,
            weights=weights,
            start_end_states=start_end_states,
            mask_idx=blank_index,
            n_states=n_states,
        )
        # alignment is (time,batch)
        log_probs_ = torch.gather(log_probs, 2, alignment.unsqueeze(-1).long())  # (time,batch,1)
        log_probs_ = log_probs_.squeeze(-1)  # (time,batch)
        log_probs_ = torch.where(seq_mask, log_probs_, 0.0)
        loss = -torch.sum(log_probs_, dim=0)  # (batch,)
        return loss

    loss = _FastBaumWelchScoresAutogradFunc.apply(
        logits, logits_normalize, seq_mask, edges, weights, start_end_states, n_states
    )
    return loss


# noinspection PyMethodOverriding,PyAbstractClass
class _FastBaumWelchScoresAutogradFunc(torch.autograd.Function):
    """
    Full-sum (Baum-Welch) score as an autograd function.
    """

    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        logits_normalize: bool,
        seq_mask: torch.Tensor,
        edges: torch.Tensor,
        weights: torch.Tensor,
        start_end_states: torch.Tensor,
        n_states: Optional[int] = None,
    ) -> torch.Tensor:
        """
        :return: full-sum loss per seq (batch,)
        """
        if logits_normalize:
            log_sm = torch.log_softmax(logits, dim=-1)  # (time,batch,dim)
        else:
            log_sm = logits
        fwdbwd, obs_scores = fast_baum_welch(
            am_scores=-log_sm,
            seq_mask=seq_mask,
            edges=edges,
            weights=weights,
            start_end_states=start_end_states,
            n_states=n_states,
        )
        loss = obs_scores[0]  # (batch,)
        ctx.grad_wrt_softmax_in = logits_normalize
        if logits_normalize:
            ctx.save_for_backward(log_sm, seq_mask, fwdbwd)
        else:
            ctx.save_for_backward(seq_mask, fwdbwd)
        return loss

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[Optional[torch.Tensor], ...]:
        """
        :return: grad w.r.t. the logits, None for the other inputs
        """
        if ctx.grad_wrt_softmax_in:
            log_sm, seq_mask, fwdbwd = ctx.saved_tensors
        else:
            log_sm = None
            seq_mask, fwdbwd = ctx.saved_tensors
        bw = torch.exp(-fwdbwd)  # (time,batch,dim)
        if ctx.grad_wrt_softmax_in:
            grad_x = torch.exp(log_sm) - bw  # (time,batch,dim)
        else:
            grad_x = -bw  # (time,batch,dim)
        grad_x = torch.where(seq_mask[:, :, None], grad_x, 0.0)  # (time,batch,dim)
        grad_x *= grad_output[None, :, None]
        return grad_x, None, None, None, None, None, None, None


def get_ctc_fsa_fast_bw(
    *,
    targets: torch.Tensor,
    seq_lens: torch.Tensor,
    blank_idx: int,
    label_loop: bool = True,
    edges_bound: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    See :class:`NativeOp.GetCtcFsaFastBwOp` (and :class:`NativeOp.GetCtcFsaFastBwPackedOp`).
    Generates a FSA with CTC topology. The output format is compatible to :func:`fast_baum_welch`.

    :param targets: shape (batch,target_time), int32
    :param seq_lens: shape (batch), int32
    :param blank_idx: vocab index of the blank symbol
    :param label_loop: True -> normal CTC; False -> RNA-like
    :param edges_bound: total edge count for the PACKED edge layout: seq b owns edge slots
        ``[offsets[b], offsets[b+1])``, sized ``5*len+5`` = exactly its valid edge count,
        the rest up to the bound is INF filler.
        Must be >= ``5*sum(seq_lens) + 5*batch`` (asserted, capture-safe).
        With a static over-allocated targets buffer (CUDA-graph regime), tie this to the
        packed targets TOTAL bound: the FastBaumWelch kernels then iterate a content-sized
        edge list instead of the buffer-sized one (batch * capacity), which otherwise
        dominates their per-frame cost.
        The packed layout also numbers the STATES by content,
        so the state count follows the targets total as well.
        None = the rectangular layout over the targets buffer width.
    :return: edges, weights, start_end_states;
        edges is (4,num_edges), int32, edges of the graph (from,to,emission_idx,sequence_idx).
        weights is (num_edges,), float32. zero for the used edges, +inf for filler edges
        (packed layout; the rectangular layout marks the unused-tail edges the same way).
        start_end_states is (2,batch), int32, (start,end) state idx in FSA.
    """
    assert targets.ndim == 2
    cache_key = (_wrap_raw_tensor(targets), _wrap_raw_tensor(seq_lens), blank_idx, label_loop, edges_bound)
    cached = _ctc_fsa_cache.get(cache_key)
    if cached is not None:
        edges, weights, start_end_states = cached
        return edges.raw_tensor, weights.raw_tensor, start_end_states.raw_tensor
    targets = targets.to(torch.int32)
    n_batch, n_time = targets.shape

    from .assert_ import assert_

    # The check on the seq lens is important
    # because invalid seq lens might not directly lead to an error here
    # but it might just return an invalid FSA.
    # An invalid FSA can however later cause a crash in the FastBaumWelchOp.
    # <= (not ==): a static over-allocated targets buffer (CUDA-graph regime) is wider than the max len;
    # the op handles shorter lens per seq anyway, only lens beyond the buffer are dangerous
    assert_(seq_lens.max() <= n_time, "get_ctc_fsa_fast_bw seq_lens invalid")

    if edges_bound is not None:
        seq_lens_i32 = seq_lens.to(torch.int32)
        edge_offsets = _ctc_fsa_edge_offsets(seq_lens_i32, n_time=n_time, edges_bound=edges_bound)
        # a too-small bound would silently DROP edges of the tail seqs -> must trip loudly
        assert_(edge_offsets[-1] <= edges_bound, "get_ctc_fsa_fast_bw edges_bound too small")
        weights = torch.zeros((edges_bound,), device=targets.device)
        maker = OpMaker(OpDescription.from_gen_base(native_op.GetCtcFsaFastBwPackedOp))
        op = maker.make_op()
        edges, start_end_states, weights = op(targets, seq_lens_i32, edge_offsets, blank_idx, weights, label_loop)
    else:
        n_edges = n_batch * (5 * (n_time - 1) + 10)  # see op documentation
        weights = torch.zeros((n_edges,), device=targets.device)
        maker = OpMaker(OpDescription.from_gen_base(native_op.GetCtcFsaFastBwOp))
        op = maker.make_op()
        edges, start_end_states, weights = op(targets, seq_lens, blank_idx, weights, label_loop)

    _ctc_fsa_cache.set(cache_key, tuple(_wrap_raw_tensor(x) for x in (edges, weights, start_end_states)))
    return edges, weights, start_end_states


def _get_ctc_fsa_fast_bw_num_states(targets: torch.Tensor) -> int:
    """
    :param targets: shape (batch,target_time)
    :return: upper bound of the state count of the rectangular FSA from :func:`get_ctc_fsa_fast_bw`,
        from the shapes only, (2 * n_time + 3) states per seq
    """
    n_batch, n_time = targets.shape
    return n_batch * (2 * n_time + 3)


def _ctc_fsa_edge_offsets(seq_lens: torch.Tensor, *, n_time: int, edges_bound: Optional[int]) -> torch.Tensor:
    """
    :param seq_lens: (batch,), the target lengths
    :param n_time: the width of the targets buffer
    :param edges_bound: see :func:`get_ctc_fsa_fast_bw`, None for the rectangular edge layout
    :return: (batch+1,), int32, ascending: seq b owns the edges [offsets[b], offsets[b+1]) of the CTC automaton
        of :func:`get_ctc_fsa_fast_bw`, 5*len+5 of them in the packed layout (len 0 uses 2 of its 5),
        5*(n_time-1)+10 in the rectangular one
    """
    n_batch = seq_lens.shape[0]
    if edges_bound is None:
        return torch.arange(n_batch + 1, dtype=torch.int32, device=seq_lens.device) * (5 * (n_time - 1) + 10)
    edge_offsets = torch.zeros((n_batch + 1,), dtype=torch.int32, device=seq_lens.device)
    edge_offsets[1:] = torch.cumsum(seq_lens.to(torch.int32) * 5 + 5, dim=0)
    return edge_offsets


# The aux CTC heads (e.g. aux_loss_layers [4, 10, 16]) all score the SAME targets,
# so they build the same FSA; only the logits differ.
# This is the chokepoint for every caller, packed and padded alike,
# which is why the cache sits here and not in a backend.
# Under static traceable, the Cache scopes the entries to the step (see rf.static_traceable_generation),
# so no FSA crosses a trace or a CUDA graph capture (where the targets buffer is refilled in place every step).
# One slot is enough: the heads are evaluated back to back.
_ctc_fsa_cache = Cache(1)


def _wrap_raw_tensor(x: torch.Tensor) -> Tensor:
    """
    :param x: raw tensor
    :return: x wrapped into a :class:`Tensor` with static dims, e.g. for :class:`Cache` keys and values
    """
    dims = [Dim(d, name=f"dim{i}") for i, d in enumerate(x.shape)]
    return Tensor("raw", dims=dims, dtype=str(x.dtype).replace("torch.", ""), raw_tensor=x)


def fast_baum_welch(
    *,
    am_scores: torch.Tensor,
    seq_mask: torch.Tensor,
    edges: torch.Tensor,
    weights: torch.Tensor,
    start_end_states: torch.Tensor,
    n_states: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    :param am_scores: (time, batch, dim), in -log space
    :param seq_mask: (time, batch) -> 0 or 1 (index mask, via seq lens)
    :param edges: (4,num_edges), edges of the graph (from,to,emission_idx,sequence_idx)
    :param weights: (num_edges,), weights of the edges
    :param start_end_states: (2, batch), (start,end) state idx in automaton.
        there is only one single automaton.
    :param n_states: state count of the automaton. derived from start_end_states by default
        (a data-dependent device read, i.e. a sync -- pass it if you know it statically).
        The op allocates its state scratch itself, like fast_viterbi;
        an earlier version took a writable state_buffer tensor as op input, which was unsound.
    :return: (fwdbwd, obs_scores), fwdbwd is (time, batch, dim), obs_scores is (time, batch), in -log space
    """
    op = make_fast_baum_welch_op()
    float_idx = seq_mask.float()
    if n_states is None:
        last_state_idx = int(start_end_states[1].max())  # see get_automata_for_batch
        assert last_state_idx >= 0, f"fast_baum_welch last_state_idx must be >= 0, got {last_state_idx}"
        n_states = last_state_idx + 1
    fwdbwd, obs_scores = op(am_scores, edges, weights, start_end_states, float_idx, n_states)  # noqa
    return fwdbwd, obs_scores


def make_fast_baum_welch_op(**kwargs):
    """
    :return: op
    :rtype: (torch.Tensor) -> tuple[torch.Tensor]
    """
    maker = OpMaker(OpDescription.from_gen_base(native_op.FastBaumWelchOp), **kwargs)
    return maker.make_op()


def ctc_loss_packed(
    *,
    logits: torch.Tensor,
    seq_starts: torch.Tensor,
    logits_seq_lens: torch.Tensor,
    max_seq_len: Optional[int] = None,
    targets: torch.Tensor,
    targets_seq_lens: torch.Tensor,
    label_loop: bool = True,
    logits_normalize: bool = True,
    blank_index: int = -1,
    edges_bound: Optional[int] = None,
    gather_kernels: Optional[bool] = None,
) -> torch.Tensor:
    """
    Packed variant of :func:`ctc_loss`:
    the logits come as one flat buffer over all sequences, no padding
    (like the flash-attention varlen layout).
    The peak memory advantage over :func:`ctc_loss` follows the padding ratio
    (the biggest buffers are the (frames,dim) logits / log-probs / fwdbwd).
    Any packed layout: seq b occupies [seq_starts[b], seq_starts[b] + logits_seq_lens[b]);
    frames not covered by any seq (gap / alignment padding) are never read and get zero grad.
    seq_starts must be ASCENDING: the backward maps each frame to its seq by searchsorted over them.
    Filler (zero-length) seqs of a bound-shaped batch therefore belong past the content,
    not at offset 0.

    :param logits: (total_time, dim), the seqs concatenated along time. unnormalized (before softmax)
    :param seq_starts: (batch,), int32. start offset of each seq in the total_time axis
    :param logits_seq_lens: shape (batch,) of int32|int64
    :param max_seq_len: max of logits_seq_lens. pass it if known, to avoid a device sync
    :param targets: batch-major, [batch,target_time]
    :param targets_seq_lens: (batch,)
    :param label_loop: (ctc_merge_repeated in tf.nn.ctc_loss)
    :param logits_normalize: apply log_softmax on logits (default)
    :param blank_index: vocab index of the blank symbol
    :param edges_bound: packed FSA edge layout, see :func:`get_ctc_fsa_fast_bw`.
        With a static over-allocated targets buffer (CUDA-graph regime), pass
        ``5 * targets_total_bound + 5 * batch``: the BW kernels then iterate the
        content-sized edge list instead of batch * capacity edges.
    :param gather_kernels: use :class:`returnn.native_op.FastBaumWelchPackedGatherOp`,
        which is faster on the GPU and gives the same loss in every run.
        By default the config option ``torch_ctc_packed_gather_kernels``,
        which is on by default with behavior version 39.
        Its automaton of one seq must fit into the shared memory of a CUDA block, about 1100 labels;
        a wider targets buffer takes :class:`returnn.native_op.FastBaumWelchPackedOp`.
    :return: loss, shape (batch,)
    """
    from .array_ import sequence_mask_time_major

    assert logits.ndim == 2
    dim = logits.shape[-1]
    if blank_index < 0:
        blank_index += dim
    assert 0 <= blank_index < dim
    edges, weights, start_end_states = get_ctc_fsa_fast_bw(
        targets=targets,
        seq_lens=targets_seq_lens,
        blank_idx=blank_index,
        label_loop=label_loop,
        edges_bound=edges_bound,
    )
    seq_mask = sequence_mask_time_major(logits_seq_lens, maxlen=max_seq_len)  # (time,batch), bool
    # every seq owns a contiguous slice of the automaton (see construct_kernel), the op runs one seq per block.
    # Its state count is static, (2*len+3) at most (2*n_tgt_time+3), as a data-dependent max over the lens
    # would be a device read, a sync, and illegal under CUDA-graph capture.
    n_tgt_time = targets.shape[1]
    edge_offsets = _ctc_fsa_edge_offsets(targets_seq_lens, n_time=n_tgt_time, edges_bound=edges_bound)
    max_seq_states = 2 * n_tgt_time + 3
    max_seq_edges = 5 * n_tgt_time + 5
    gather_op = native_op.FastBaumWelchPackedGatherOp
    if gather_kernels is None:
        gather_kernels = gather_op.enabled_by_config("torch_ctc_packed_gather_kernels")
    if not gather_op.fits_shared_mem(max_seq_states=max_seq_states, max_seq_edges=max_seq_edges):
        gather_kernels = False
    loss = _FastBaumWelchScoresPackedAutogradFunc.apply(
        logits,
        logits_normalize,
        seq_starts,
        seq_mask,
        edges,
        weights,
        start_end_states,
        edge_offsets,
        max_seq_states,
        max_seq_edges if gather_kernels else None,
    )
    return loss


# noinspection PyMethodOverriding,PyAbstractClass
class _FastBaumWelchScoresPackedAutogradFunc(torch.autograd.Function):
    """
    Full-sum (Baum-Welch) score as an autograd function, on packed logits.
    """

    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        logits_normalize: bool,
        seq_starts: torch.Tensor,
        seq_mask: torch.Tensor,
        edges: torch.Tensor,
        weights: torch.Tensor,
        start_end_states: torch.Tensor,
        edge_offsets: torch.Tensor,
        max_seq_states: int,
        max_seq_edges: Optional[int],
    ) -> torch.Tensor:
        """
        :return: full-sum loss per seq (batch,)
        """
        if logits_normalize:
            log_sm = torch.log_softmax(logits, dim=-1)  # (total_time,dim)
        else:
            log_sm = logits
        opts = dict(
            am_scores=-log_sm,
            seq_starts=seq_starts,
            seq_mask=seq_mask,
            edges=edges,
            weights=weights,
            start_end_states=start_end_states,
            edge_offsets=edge_offsets,
            max_seq_states=max_seq_states,
        )
        ctx.fwdbwd_is_posterior = max_seq_edges is not None
        if max_seq_edges is not None:
            fwdbwd, obs_scores = fast_baum_welch_packed_gather(max_seq_edges=max_seq_edges, **opts)
        else:
            fwdbwd, obs_scores = fast_baum_welch_packed(**opts)
        loss = obs_scores[0]  # (batch,)
        # map every frame of the (possibly gapped) packed buffer to its seq, to scale grads by the
        # per-seq incoming grad. Built from seq_starts so gapped layouts work too; gap frames map
        # nowhere and are masked out of the grad (the native op never writes their fwdbwd).
        total_time = logits.shape[0]
        seq_lens = seq_mask.to(torch.int64).sum(dim=0).to(logits.device)  # (batch,)
        # searchsorted over the ascending seq starts: static shapes, pure device ops
        # (CUDA-graph capturable; a repeat_interleave over the lens would be data-dependent-shaped).
        # Gap frames land past their seq's len and are masked; frames past the last seq likewise.
        rows = torch.arange(total_time, device=logits.device)
        starts64 = seq_starts.to(torch.int64).contiguous()
        frame_seq_idx = (torch.searchsorted(starts64, rows, right=True) - 1).clamp(min=0)
        offsets = rows - starts64[frame_seq_idx]
        valid_mask = (offsets >= 0) & (offsets < seq_lens[frame_seq_idx])
        ctx.grad_wrt_softmax_in = logits_normalize
        if logits_normalize:
            ctx.save_for_backward(log_sm, frame_seq_idx, valid_mask, fwdbwd)
        else:
            ctx.save_for_backward(frame_seq_idx, valid_mask, fwdbwd)
        return loss

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[Optional[torch.Tensor], ...]:
        """
        :return: grad w.r.t. the logits, None for the other inputs
        """
        if ctx.grad_wrt_softmax_in:
            log_sm, frame_seq_idx, valid_mask, fwdbwd = ctx.saved_tensors
        else:
            log_sm = None
            frame_seq_idx, valid_mask, fwdbwd = ctx.saved_tensors
        bw = fwdbwd if ctx.fwdbwd_is_posterior else torch.exp(-fwdbwd)  # (total_time,dim)
        if ctx.grad_wrt_softmax_in:
            grad_x = torch.exp(log_sm) - bw  # (total_time,dim)
        else:
            grad_x = -bw  # (total_time,dim)
        # gap frames have no valid fwdbwd -> select 0 (not multiply, to avoid nan*0 on uninit frames)
        grad_x = torch.where(valid_mask[:, None], grad_x, 0.0)
        grad_x *= grad_output[frame_seq_idx][:, None]
        return grad_x, None, None, None, None, None, None, None, None, None


# fast_baum_welch_packed warns once its edge scratch (one float32 score per edge and frame) passes this size
_FAST_BW_PACKED_SCRATCH_WARN_BYTES = 4 * 2**30


def _warn_fast_bw_packed_scratch(*, n_frames: int, n_edges: int, n_scores: int):
    # static shapes only, so no device read: the scratch is sized by the bounds, not by the data
    scratch_bytes = n_frames * n_edges * n_scores * 4
    if scratch_bytes > _FAST_BW_PACKED_SCRATCH_WARN_BYTES:
        warnings.warn(
            f"fast_baum_welch_packed: the edge scratch takes {scratch_bytes / 2**30:.1f} GiB"
            f" ({n_edges} edges x {n_frames} frames x {n_scores} float32 scores)."
            f" This usually means a loose edges_bound, see ctc_loss_packed.",
            stacklevel=3,
        )


def fast_baum_welch_packed(
    *,
    am_scores: torch.Tensor,
    seq_starts: torch.Tensor,
    seq_mask: torch.Tensor,
    edges: torch.Tensor,
    weights: torch.Tensor,
    start_end_states: torch.Tensor,
    edge_offsets: torch.Tensor,
    max_seq_states: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Packed variant of :func:`fast_baum_welch`, see :class:`NativeOp.FastBaumWelchPackedOp`.
    Every seq owns a contiguous slice of the automaton, its states from its start to its end state
    and its edges from ``edge_offsets``, as the CTC automata of :func:`get_ctc_fsa_fast_bw` do.

    :param am_scores: (total_time, dim), in -log space. the seqs concatenated along time
    :param seq_starts: (batch,), int32. start offset of each seq in the total_time axis
    :param seq_mask: (max_time, batch) -> 0 or 1 (index mask, via seq lens)
    :param edges: (4,num_edges), edges of the graph (from,to,emission_idx,sequence_idx)
    :param weights: (num_edges,), weights of the edges
    :param start_end_states: (2, batch), (start,end) state idx in automaton.
        there is only one single automaton.
    :param edge_offsets: (batch+1,), ascending, seq b owns the edges [edge_offsets[b], edge_offsets[b+1])
    :param max_seq_states: the maximum state count of one seq, static (a max over the device data would be a sync)
    :return: (fwdbwd, obs_scores), fwdbwd is (total_time, dim), obs_scores is (max_time, batch), in -log space
    """
    _warn_fast_bw_packed_scratch(n_frames=seq_mask.shape[0], n_edges=edges.shape[1], n_scores=1)
    op = make_fast_baum_welch_packed_op()
    float_idx = seq_mask.float()
    seq_starts = seq_starts.to(torch.int32)
    edge_offsets = edge_offsets.to(torch.int32)
    fwdbwd, obs_scores = op(
        am_scores, edges, weights, start_end_states, float_idx, seq_starts, edge_offsets, max_seq_states
    )
    return fwdbwd, obs_scores


def make_fast_baum_welch_packed_op(
    **kwargs,
) -> Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int],
    Tuple[torch.Tensor, torch.Tensor],
]:
    """
    :return: op
    """
    maker = OpMaker(OpDescription.from_gen_base(native_op.FastBaumWelchPackedOp), **kwargs)
    return maker.make_op()


def fast_baum_welch_packed_gather(
    *,
    am_scores: torch.Tensor,
    seq_starts: torch.Tensor,
    seq_mask: torch.Tensor,
    edges: torch.Tensor,
    weights: torch.Tensor,
    start_end_states: torch.Tensor,
    edge_offsets: torch.Tensor,
    max_seq_states: int,
    max_seq_edges: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Like :func:`fast_baum_welch_packed`, via :class:`NativeOp.FastBaumWelchPackedGatherOp`:
    faster on the GPU, and the same obs scores in every run.
    The automaton of one seq must fit into the shared memory of a CUDA block:
    ``(3 * (max_seq_states + 1) + max_seq_edges) * 4`` bytes within 48 KB.

    :param am_scores: (total_time, dim), in -log space. the seqs concatenated along time
    :param seq_starts: (batch,), int32, ascending. start offset of each seq in the total_time axis
    :param seq_mask: (max_time, batch) -> 0 or 1 (index mask, via seq lens)
    :param edges: (4,num_edges), edges of the graph (from,to,emission_idx,sequence_idx)
    :param weights: (num_edges,), weights of the edges
    :param start_end_states: (2, batch), (start,end) state idx in automaton.
        there is only one single automaton.
    :param edge_offsets: (batch+1,), ascending, seq b owns the edges [edge_offsets[b], edge_offsets[b+1])
    :param max_seq_states: the maximum state count of one seq, static (a max over the device data would be a sync)
    :param max_seq_edges: the maximum edge count of one seq, static
    :return: (posteriors, obs_scores), posteriors is (total_time, dim), not in -log space,
        obs_scores is (max_time, batch), in -log space
    """
    _warn_fast_bw_packed_scratch(n_frames=seq_mask.shape[0], n_edges=edges.shape[1], n_scores=2)
    op = make_fast_baum_welch_packed_gather_op()
    float_idx = seq_mask.float()
    seq_starts = seq_starts.to(torch.int32)
    edge_offsets = edge_offsets.to(torch.int32)
    posteriors, obs_scores = op(
        am_scores, edges, weights, start_end_states, float_idx, seq_starts, edge_offsets, max_seq_states, max_seq_edges
    )
    return posteriors, obs_scores


def make_fast_baum_welch_packed_gather_op(
    **kwargs,
) -> Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int],
    Tuple[torch.Tensor, torch.Tensor],
]:
    """
    :return: op
    """
    maker = OpMaker(OpDescription.from_gen_base(native_op.FastBaumWelchPackedGatherOp), **kwargs)
    return maker.make_op()


def fast_viterbi(
    *,
    am_scores: torch.Tensor,
    am_seq_len: torch.Tensor,
    edges: torch.Tensor,
    weights: torch.Tensor,
    start_end_states: torch.Tensor,
    mask_idx: int = 0,
    n_states: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    :param am_scores: (time, batch, dim), in +log space, already normalized / just used as-is
    :param am_seq_len: (batch,), int32
    :param edges: (4,num_edges), edges of the graph (from,to,emission_idx,sequence_idx)
    :param weights: (num_edges,), weights of the edges (-log space, same as for fast_baum_welch)
    :param start_end_states: (2, batch), (start,end) state idx in automaton.
        there is only one single automaton.
    :param mask_idx: vocab index used for masking (e.g. padding, or if not path was found)
    :param n_states: state count of the automaton. derived from start_end_states by default
    :return: (alignment, scores), alignment is (time, batch), scores is (batch,), in +log space.
        note: scores are not differentiable here.
        do gather+sum on the am_scores by the alignment to get it differentiable.
    """
    if n_states is None:
        last_state_idx = start_end_states[1].max()
        n_states = last_state_idx + 1
    maker = OpMaker(OpDescription.from_gen_base(native_op.FastViterbiOp))
    op = maker.make_op()
    alignment, scores = op(am_scores, am_seq_len, edges, weights, start_end_states, n_states, mask_idx)
    return alignment, scores


def fast_viterbi_packed(
    *,
    am_scores: torch.Tensor,
    am_seq_len: torch.Tensor,
    seq_starts: torch.Tensor,
    max_seq_len: int,
    edges: torch.Tensor,
    weights: torch.Tensor,
    start_end_states: torch.Tensor,
    n_states: Optional[int] = None,
    mask_idx: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Packed variant of :func:`fast_viterbi`, see :class:`NativeOp.FastViterbiPackedOp`.

    :param am_scores: (total_time, dim), in +log space, the seqs concatenated along time
    :param am_seq_len: (batch,)
    :param seq_starts: (batch,), start offset of each seq in the total_time axis
    :param max_seq_len: frames the recursion runs over, at least the max of am_seq_len.
        A host int, the packed shape does not give it and reading the lens would be a sync
    :param edges: (4,num_edges), edges of the graph (from,to,emission_idx,sequence_idx)
    :param weights: (num_edges,), weights of the edges (-log space, same as for fast_baum_welch)
    :param start_end_states: (2, batch), (start,end) state idx in automaton
    :param n_states: state count of the automaton, derived from start_end_states by default,
        which is a device read, so a traced or captured step passes it
    :param mask_idx: vocab index written to the frames outside the sequences, and where no path was found
    :return: (alignment, scores), alignment is (total_time,), scores is (batch,), in +log space
    """
    if n_states is None:
        n_states = int(start_end_states[1].max()) + 1
    maker = OpMaker(OpDescription.from_gen_base(native_op.FastViterbiPackedOp))
    op = maker.make_op()
    alignment, scores = op(
        am_scores,
        am_seq_len.to(torch.int32),
        seq_starts.to(torch.int32),
        edges,
        weights,
        start_end_states,
        max_seq_len,
        n_states,
        mask_idx,
    )
    return alignment, scores


def ctc_best_path(
    *,
    logits: torch.Tensor,
    logits_seq_lens: torch.Tensor,
    targets: torch.Tensor,
    targets_seq_lens: torch.Tensor,
    label_loop: bool = True,
    logits_time_major: bool = False,
    logits_normalize: bool = True,
    blank_index: int = -1,
) -> torch.Tensor:
    """
    :param logits: (time,batch,dim) or (batch,time,dim). unnormalized (before softmax)
    :param logits_seq_lens: shape (batch,) of int32|int64
    :param logits_time_major:
    :param targets: batch-major, [batch,time]
    :param targets_seq_lens: (batch,)
    :param label_loop: (ctc_merge_repeated in tf.nn.ctc_loss)
    :param logits_normalize: apply log_softmax on logits (default).
      if False, you might also set grad_wrt_softmax_in=False
    :param blank_index: vocab index of the blank symbol
    :return: alignment, (time, batch). note, to get the scores, do gather+sum on the am_scores by the alignment.
    """
    assert logits.ndim == 3
    dim = logits.shape[-1]
    if not logits_time_major:
        logits = torch.transpose(logits, 0, 1)  # (time,batch,dim)
    if logits_normalize:
        log_sm = torch.log_softmax(logits, dim=-1)  # (time,batch,dim)
    else:
        log_sm = logits

    if blank_index < 0:
        blank_index += dim
    assert 0 <= blank_index < dim
    edges, weights, start_end_states = get_ctc_fsa_fast_bw(
        targets=targets, seq_lens=targets_seq_lens, blank_idx=blank_index, label_loop=label_loop
    )

    alignment, _ = fast_viterbi(
        am_scores=log_sm,
        am_seq_len=logits_seq_lens,
        edges=edges,
        weights=weights,
        start_end_states=start_end_states,
        mask_idx=blank_index,
        n_states=_get_ctc_fsa_fast_bw_num_states(targets),
    )
    return alignment


def ctc_best_path_packed(
    *,
    logits: torch.Tensor,
    seq_starts: torch.Tensor,
    logits_seq_lens: torch.Tensor,
    max_seq_len: Optional[int] = None,
    targets: torch.Tensor,
    targets_seq_lens: torch.Tensor,
    label_loop: bool = True,
    logits_normalize: bool = True,
    blank_index: int = -1,
    edges_bound: Optional[int] = None,
) -> torch.Tensor:
    """
    Packed variant of :func:`ctc_best_path`, the logits laid out as for :func:`ctc_loss_packed`.

    :param logits: (total_time, dim), the seqs concatenated along time. unnormalized (before softmax)
    :param seq_starts: (batch,), start offset of each seq in the total_time axis
    :param logits_seq_lens: shape (batch,) of int32|int64
    :param max_seq_len: max of logits_seq_lens, or a static bound above it. pass it if known, to avoid a device sync
    :param targets: batch-major, [batch,target_time]
    :param targets_seq_lens: (batch,)
    :param label_loop: (ctc_merge_repeated in tf.nn.ctc_loss)
    :param logits_normalize: apply log_softmax on logits (default)
    :param blank_index: vocab index of the blank symbol
    :param edges_bound: packed FSA edge layout, see :func:`ctc_loss_packed`
    :return: alignment, (total_time,), blank on every frame outside the sequences
    """
    from .assert_ import assert_

    assert logits.ndim == 2
    dim = logits.shape[-1]
    if blank_index < 0:
        blank_index += dim
    assert 0 <= blank_index < dim
    if max_seq_len is None:
        max_seq_len = int(logits_seq_lens.max())
    # a longer sequence would read the recursion buffer past its end
    assert_(logits_seq_lens.max() <= max_seq_len, "ctc_best_path_packed: a sequence longer than max_seq_len")
    log_sm = torch.log_softmax(logits, dim=-1) if logits_normalize else logits
    edges, weights, start_end_states = get_ctc_fsa_fast_bw(
        targets=targets,
        seq_lens=targets_seq_lens,
        blank_idx=blank_index,
        label_loop=label_loop,
        edges_bound=edges_bound,
    )
    # the state count from the shapes, see ctc_loss_packed, reading it off start_end_states would be a sync
    n_batch, n_tgt_time = targets.shape
    n_states = 2 * (edges_bound // 5) + n_batch if edges_bound is not None else n_batch * (2 * n_tgt_time + 3)
    alignment, _ = fast_viterbi_packed(
        am_scores=log_sm,
        am_seq_len=logits_seq_lens,
        seq_starts=seq_starts,
        max_seq_len=max_seq_len,
        edges=edges,
        weights=weights,
        start_end_states=start_end_states,
        n_states=n_states,
        mask_idx=blank_index,
    )
    return alignment


def edit_distance(a, a_len, b, b_len):
    """
    Wraps :class:`NativeOp.EditDistanceOp`.

    :param torch.Tensor a: (batch,time1), int32
    :param torch.Tensor a_len: (batch,), int32
    :param torch.Tensor b: (batch,time2), int32
    :param torch.Tensor b_len: (batch,), int32
    :return: (batch,) tensor, int32, un-normalized edit distance
    :rtype: torch.Tensor
    """
    maker = OpMaker(OpDescription.from_gen_base(native_op.EditDistanceOp))
    op = maker.make_op()
    return op(a, a_len, b, b_len)


def optimal_completion_edit_distance(a, a_len, b, b_len):
    """
    Wraps :class:`NativeOp.OptimalCompletionEditDistanceOp`.

    :param torch.Tensor a: (batch,time1), int32. prefix
    :param torch.Tensor a_len: (batch,), int32
    :param torch.Tensor b: (batch,time2), int32
    :param torch.Tensor b_len: (batch,), int32
    :return: (batch,) tensor, int32, un-normalized edit distance
    :rtype: torch.Tensor
    """
    maker = OpMaker(OpDescription.from_gen_base(native_op.OptimalCompletionEditDistanceOp))
    op = maker.make_op()
    return op(a, a_len, b, b_len)


def optimal_completion_edit_distance_per_successor(a, a_len, b, b_len, successors):
    """
    Wraps :class:`NativeOp.OptimalCompletionEditDistancePerSuccessorOp`.

    :param torch.Tensor a: (batch,time1), int32. prefix
    :param torch.Tensor a_len: (batch,), int32
    :param torch.Tensor b: (batch,time2), int32
    :param torch.Tensor b_len: (batch,), int32
    :param torch.Tensor|int successors: (n_labels,), int32. scalar means tf.range(successors)
    :return: (batch,n_labels) tensor, int32, un-normalized edit distance
    :rtype: torch.Tensor
    """
    if isinstance(successors, int):
        n_labels = successors
        successors = torch.arange(0, n_labels, 1)
    assert isinstance(successors, torch.Tensor)
    maker = OpMaker(OpDescription.from_gen_base(native_op.OptimalCompletionEditDistancePerSuccessorOp))
    op = maker.make_op()
    return op(a, a_len, b, b_len, successors)


def next_edit_distance_row(last_row, a, a_n, a_ended, b, b_len):
    """
    Wraps :class:`NativeOp.NextEditDistanceRowOp`.

    :param torch.Tensor last_row: 2d (batch,b_time + 1), int32. last edit distances
    :param torch.Tensor a: symbols. 1d (batch,), int32. current.
    :param torch.Tensor|int a_n: scalar or 1d (batch,), int32. current position
    :param torch.Tensor a_ended: 1d (batch,), int32 (casted from bool, because int32 easier to handle)
    :param torch.Tensor b: symbols. 2d (batch,b_time), int32
    :param torch.Tensor b_len: 1d (batch,), int32
    :return: 2d (batch,b_time + 1), int32, next (unnormalized) edit distance row
    :rtype: torch.Tensor
    """
    a_ended = a_ended.int()
    if isinstance(a_n, int):
        a_n = torch.tensor(a_n, device=a.device)
    if a_n.ndim == 0:
        a_n = a_n[None].tile(a_ended.shape)
    maker = OpMaker(OpDescription.from_gen_base(native_op.NextEditDistanceRowOp))
    op = maker.make_op()
    return op(last_row, a, a_n, a_ended, b, b_len)


def edit_distance_via_next_edit_distance_row(a, a_len, b, b_len, optimal_completion=False, full_row_output=False):
    """
    This is mostly for demonstration and debugging.
    Should be equivalent to :func:`edit_distance` or :func:`optimal_completion_edit_distance`
    (which should be much faster).

    :param torch.Tensor a: (batch,time1), int32
    :param torch.Tensor a_len: (batch,), int32
    :param torch.Tensor b: (batch,time2), int32
    :param torch.Tensor b_len: (batch,), int32
    :param bool optimal_completion: calc optimal completion edit distance instead
    :param bool full_row_output: outputs the full final row
    :return: (batch,) or (batch,time2+1) tensor, int32, un-normalized edit distance
    :rtype: torch.Tensor
    """
    batch_size = a.size(0)
    time1 = a.size(1)
    time2 = b.size(1)

    row = torch.arange(time2 + 1, device=a.device)[None, :].tile((batch_size, 1))  # (B,time2+1)
    for i in range(time1):
        a_ended = i >= a_len  # (B,)
        a_cur = a[:, i]  # (B,)
        row = next_edit_distance_row(a=a_cur, a_n=i, a_ended=a_ended, b=b, b_len=b_len, last_row=row)

    if full_row_output:
        assert not optimal_completion  # assert the default, this would not have an effect
        return row
    elif not optimal_completion:
        return row[:, -1]
    else:
        return torch.min(row, dim=1).values


def next_edit_distance_reduce(last_row, a, a_n, a_ended, b, b_len, optimal_completion=False, a_blank_idx=None):
    """
    Wraps :class:`NativeOp.NextEditDistanceReduceOp`.

    :param torch.Tensor last_row: 2d (batch,b_time + 1), int32. last edit distances
    :param torch.Tensor a: symbols. 2d (batch|1,n_labels), int32. current.
    :param torch.Tensor a_n: scalar or 1d (batch,), int32. current position
    :param torch.Tensor a_ended: 1d (batch,), int32 (casted from bool, because int32 easier to handle)
    :param torch.Tensor b: symbols. 2d (batch,b_time), int32
    :param torch.Tensor b_len: 1d (batch,), int32
    :param torch.Tensor|int|None a_blank_idx: scalar, int32
    :param bool|torch.Tensor optimal_completion:
    :return: 2d (batch,n_labels), int32, next (unnormalized) (optimal completion) edit distance
    :rtype: torch.Tensor
    """
    a_ended = a_ended.int()
    if a_n.ndim == 0:
        a_n = a_n[None].tile(a_ended.shape)
    if a_blank_idx is None:
        a_blank_idx = -1
    maker = OpMaker(OpDescription.from_gen_base(native_op.NextEditDistanceReduceOp))
    op = maker.make_op()
    return op(last_row, a, a_n, a_ended, b, b_len, optimal_completion, a_blank_idx)


def optimal_completion_edit_distance_per_successor_via_next_edit_distance(a, a_len, b, b_len, successors):
    """
    Uses :func:`next_edit_distance_reduce` and :func:`edit_distance_via_next_edit_distance_row`.
    Mostly for demonstration/testing.
    In practice, you would do something similar, but in your own loop.
    Similar to :func:`optimal_completion_edit_distance_per_successor`,
    but the handling of ended sequences (from ``a``) is different.

    :param torch.Tensor a: (batch,time1), int32. prefix
    :param torch.Tensor a_len: (batch,), int32
    :param torch.Tensor b: (batch,time2), int32
    :param torch.Tensor b_len: (batch,), int32
    :param torch.Tensor|int successors: (n_labels,), int32. scalar means tf.range(successors)
    :return: (batch,n_labels) tensor, int32, un-normalized edit distance
    :rtype: torch.Tensor
    """
    if isinstance(successors, int):
        n_labels = successors
        successors = torch.arange(0, n_labels, 1)[None]  # (1,n_labels)
    assert isinstance(successors, torch.Tensor)
    last_row = edit_distance_via_next_edit_distance_row(a, a_len, b, b_len, full_row_output=True)
    return next_edit_distance_reduce(
        last_row,
        a=successors,
        a_n=torch.tensor(a.size(1)),
        a_ended=a_len != a.size(1),
        b=b,
        b_len=b_len,
        optimal_completion=True,
    )
