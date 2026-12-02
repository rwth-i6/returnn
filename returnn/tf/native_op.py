"""
TF implementation of :mod:`NativeOp`.
Wrappers for most relevant NativeOp ops.
"""

from __future__ import annotations

from typing import Optional
import os
import sys
import tensorflow as tf

try:
    from tensorflow.python.ops.nn import rnn_cell
except ImportError:
    from tensorflow.python.ops import rnn_cell
from threading import RLock
import typing

import returnn.native_op as native_op
import returnn.tf.compat as tf_compat
import returnn.tf.util.basic as tf_util
from returnn.util.basic import camel_case_to_snake_case

_base_dir = os.path.dirname(os.path.abspath(os.path.dirname(__file__)))
_base_dir = os.path.realpath(_base_dir)  # Make canonical path-name.


# backend-neutral, so it lives in returnn.native_op; re-exported here for the existing callers
OpDescription = native_op.OpDescription


class OpMaker:
    """
    https://www.tensorflow.org/guide/extend/op
    """

    with_cuda = None  # type: typing.Optional[bool]
    # https://github.com/tensorflow/tensorflow/issues/6602
    tf_blas_gemm_workaround = tf_util.tf_version_tuple() < (1, 6, 0)
    global_lock = RLock()
    mod_cache = {}  # cache_key -> mod
    op_cache = {}  # cache_key -> op
    log_stream = sys.stdout  # type: typing.TextIO

    def __init__(
        self,
        description,
        compiler_opts=None,
        search_for_runtime_blas=True,
        search_for_numpy_blas=True,
        search_for_system_blas=True,
        blas_lib=None,
    ):
        """
        :param OpDescription description:
        :param dict[str]|None compiler_opts: passed on to OpCodeCompiler as kwargs
        """
        self._cls_init()
        self.description = description
        self.name = description.name
        self.compiler_opts = compiler_opts or {}
        self.search_for_runtime_blas = search_for_runtime_blas
        self.search_for_numpy_blas = search_for_numpy_blas
        self.search_for_system_blas = search_for_system_blas
        self.blas_lib = blas_lib

    @classmethod
    def _cls_init(cls):
        if cls.with_cuda is None:
            cls.with_cuda = tf_util.CudaEnv.get_instance().is_available()
            if cls.with_cuda and cls.tf_blas_gemm_workaround:
                cls._load_cuda_blas_gemm()

    @classmethod
    def cuda_blas_gemm_so_filename(cls):
        """
        :rtype: str
        """
        # noinspection PyUnresolvedReferences
        from tensorflow.contrib.rnn.python.ops import lstm_ops

        lstm_ops_so = "%s/_lstm_ops.so" % os.path.dirname(lstm_ops.__file__)
        assert os.path.exists(lstm_ops_so)
        return lstm_ops_so

    @classmethod
    def _load_cuda_blas_gemm(cls):
        """
        https://github.com/tensorflow/tensorflow/issues/6602
        As a workaround for TF issue 6602, we link to some functions
        which are implemented in contrib.rnn.kernels.blas_gemm.
        See NativeOp.cpp.
        To make the symbols available in the namespace, load the library now.
        This issue if fixed with tensorflow 1.5
        """
        if tf_util.CudaEnv.verbose_find_cuda:
            print("Load tf.contrib lstm_ops...")
        lstm_ops_so = cls.cuda_blas_gemm_so_filename()
        if tf_util.CudaEnv.verbose_find_cuda:
            print("Load tf.contrib lstm_ops lib:", lstm_ops_so)
        # Maybe a bit hacky: Just load all symbols into the global namespace.
        from ctypes import RTLD_GLOBAL, CDLL

        CDLL(lstm_ops_so, mode=RTLD_GLOBAL)
        if tf_util.CudaEnv.verbose_find_cuda:
            print("tf.contrib lstm_ops lib loaded.")

    @property
    def op_name(self):
        """
        :rtype: str
        """
        return self.name

    @property
    def cache_key(self):
        """
        :rtype: str
        """
        return self.name

    @property
    def support_native_op_cpp_filename(self):
        """
        :rtype: str
        """
        support_native_op_cpp_filename = "%s/native_op.cpp" % _base_dir
        assert os.path.exists(support_native_op_cpp_filename)
        return support_native_op_cpp_filename

    def _make_code(self):
        # In the user code, we assume that we have the following variables:
        # int n_inputs; int n_outputs;
        # Ndarray* inputs[n_inputs]; Ndarray** outputs[n_outputs];
        # Reference:
        # https://www.tensorflow.org/guide/extend/op
        # https://github.com/tensorflow/tensorflow/blob/master/tensorflow/g3doc/how_tos/adding_an_op/
        # https://github.com/tensorflow/tensorflow/blob/master/tensorflow/core/framework/op_kernel.h
        # https://github.com/tensorflow/tensorflow/blob/master/tensorflow/core/framework/op_def_builder.h
        # https://github.com/tensorflow/tensorflow/blob/master/tensorflow/core/kernels/pad_op.cc
        # https://github.com/tensorflow/tensorflow/blob/master/tensorflow/core/kernels/debug_ops.h  CopyOp...
        # https://stackoverflow.com/questions/37565367/designing-an-accumulating-tensorflow-gpu-operator
        # We also include NativeOp.cpp.
        # noinspection PyProtectedMember
        in_info, out_info, _ = native_op.NativeOpBaseMixin._resolve_want_inplace_dummy(
            in_info=self.description.in_info, out_info=self.description.out_info
        )
        out_is_ref = dict()  # output vars which are inplace, out_name -> in_idx
        # want_inplace: output-index which this input should operate on
        # Unlike the Theano variant, we always do it inplace,
        # so the user has to make a copy if this is not the intention.
        for in_idx, v in enumerate(in_info):
            out_idx = v.get("want_inplace", -1)
            if out_idx >= 0:
                out_name = out_info[out_idx]["name"]
                assert out_name not in out_is_ref
                out_is_ref[out_name] = in_idx

        # noinspection PyShadowingNames
        def map_name(v, is_out=False):
            """
            :param dict[str] v:
            :param bool is_out:
            :rtype: str
            """
            name = v["name"].lower()
            if is_out:
                # Maybe it clashes with some input name. TF doesn't allow the same name.
                if any([v["name"].lower() == name for v in in_info]):
                    name = "out_%s" % name
            return name

        # noinspection PyShadowingNames
        def map_type(v, is_out=False):
            """
            :param dict[str] v:
            :param bool is_out:
            :rtype: str
            """
            # the mapping does not differ between in and out here
            del is_out  # same mapping for in and out
            t = v.get("dtype", "float32")
            return t

        code_register_op_io = ""
        for v in in_info:
            code_register_op_io += '.Input("%s: %s")\n' % (map_name(v), map_type(v))
        for v in out_info:
            code_register_op_io += '.Output("%s: %s")\n' % (map_name(v, is_out=True), map_type(v, is_out=True))
        code_set_out_shape = ""

        def make_dim_str(c):
            """
            :param (int,int)|int c:
            :rtype: str
            """
            if isinstance(c, tuple):
                in_idx_, in_dim = c
                dim_if_def = "c->Dim(c->input(%i), %i)" % (in_idx_, in_dim)
                def_check = "c->RankKnown(c->input(%i))" % in_idx_
                return "%s ? %s : c->UnknownDim()" % (def_check, dim_if_def)
            elif isinstance(c, int):
                return str(c)
            else:
                raise Exception("type: %s" % type(c))

        for i, v in enumerate(in_info):
            code_set_out_shape += """
      if(c->Rank(c->input(%(idx)i)) != tensorflow::shape_inference::InferenceContext::kUnknownRank
           && c->Rank(c->input(%(idx)i)) != %(rank)i)
        return errors::InvalidArgument(
          "wrong rank for input (%(idx)i) '%(name)s'. required %(rank)i but got ", c->Rank(c->input(%(idx)i)));
      """ % {
                "idx": i,
                "rank": v["ndim"],
                "name": v["name"],
            }
        for i, v in enumerate(out_info):
            code_set_out_shape += "c->set_output(%i, c->MakeShape({%s}));\n" % (
                i,
                ", ".join([make_dim_str(c) for c in v["shape"]]),
            )
        code_register_op_io += """
    .SetShapeFn([](::tensorflow::shape_inference::InferenceContext* c) {
      if(!c)
        return errors::InvalidArgument("undefined context (mismatch in C++ ABI?)");
      if(c->num_inputs() != %(num_inputs)i)
        return errors::InvalidArgument("wrong number of inputs. required %(num_inputs)i but got ", c->num_inputs());
      if(c->num_outputs() != %(num_outputs)i)
        return errors::InvalidArgument("wrong number of outputs. required %(num_outputs)i but got ", c->num_outputs());
      %(code_set_out_shape)s
      return Status();
    })
    """ % {
            "num_inputs": len(in_info),
            "num_outputs": len(out_info),
            "code_set_out_shape": code_set_out_shape,
        }
        code_forward_io = ""
        for in_idx, v in enumerate(in_info):
            out_idx = v.get("want_inplace", -1)
            if out_idx >= 0:
                code_forward_io += """
          // Note: forward_ref_input_to_ref_output expects the input tensor to be a reference, and not a value;
          //   otherwise it will trigger an assertion.
          if (IsRefType(context->input_dtype({in_idx})))
            context->forward_ref_input_to_ref_output({in_idx}, {out_idx});
          """.format(in_idx=in_idx, out_idx=out_idx)
        code_set_io = ""
        for in_idx, v in enumerate(in_info):
            ndim = len(v["shape"])
            code_set_io += """
      OP_REQUIRES(
        context, context->input(%i).dims() == %i,
        errors::InvalidArgument("shape ndim is not %i, got shape ",
                                context->input(%i).shape().DebugString()));
      """ % (
                in_idx,
                ndim,
                ndim,
                in_idx,
            )
            for axis, d in enumerate(v["shape"]):
                if isinstance(d, int):
                    code_set_io += """
          OP_REQUIRES(
            context, context->input(%i).dim_size(%i) == %i,
            errors::InvalidArgument("shape[%i] != %i, got shape ",
                                    context->input(%i).shape().DebugString()));
          """ % (
                        in_idx,
                        axis,
                        d,
                        axis,
                        d,
                        in_idx,
                    )
        code_set_io += """
    Ndarray* inputs[n_inputs];
    Ndarray** outputs[n_outputs];
    """
        for in_idx, v in enumerate(in_info):
            out_idx = v.get("want_inplace", -1)
            if out_idx >= 0:  # is ref
                # mutable_input if it is a ref-type, i.e. a Variable.
                # code_set_io += "Ndarray mutable_input_%i = context->mutable_input(%i, false);\n" % (in_idx, in_idx)
                # code_set_io += "inputs[%i] = &mutable_input_%i;\n" % (in_idx, in_idx)
                # Maybe we could use a TemporaryVariable or so
                # but not sure if the gradient will flow through tf.assign().
                # https://github.com/tensorflow/tensorflow/blob/master/tensorflow/core/ops/state_ops.cc
                # but a normal tensor is never mutable, thus create a copy of the input now.
                code_set_io += "Ndarray* output_%i = NULL;\n" % (out_idx,)
                cshape = "TensorShape({%s})" % ", ".join(
                    ["context->input(%i).dim_size(%i)" % (in_idx, in_dim) for in_dim in range(len(v["shape"]))]
                )
                code_set_io += "OP_REQUIRES_OK(context, context->allocate_output(%i, %s, &output_%i));\n" % (
                    out_idx,
                    cshape,
                    out_idx,
                )
                code_set_io += "inputs[%i] = output_%i;\n" % (in_idx, out_idx)
                # We always make a copy for now.
                # I'm not sure if inplace is an option for TF because we don't know if any other operation in the graph
                # wants to access it. Maybe we can check the reference count or so?
                # Some references for inplace operations:
                # https://github.com/tensorflow/tensorflow/blob/master/tensorflow/core/kernels/inplace_ops.cc
                # https://github.com/tensorflow/tensorflow/blob/master/tensorflow/core/kernels/strided_slice_op.cc
                code_set_io += "make_copy(context, inputs[%i], &context->input(%i));\n" % (in_idx, in_idx)
            else:  # no ref
                # TODO: if not on GPU but GPU requested, move to GPU first, maybe via allocate_temp?
                code_set_io += "inputs[%i] = const_cast<Ndarray*>(&context->input(%i));\n" % (in_idx, in_idx)
        for out_idx, v in enumerate(out_info):
            out_name = out_info[out_idx]["name"]
            if out_name in out_is_ref:  # is ref on input
                in_idx = out_is_ref[out_name]
                code_set_io += "outputs[%i] = &inputs[%i];\n" % (out_idx, in_idx)
            else:  # no ref
                code_set_io += "Ndarray* output_%i = NULL;\n" % (out_idx,)
                code_set_io += "outputs[%i] = &output_%i;\n" % (out_idx, out_idx)
                cshape = "TensorShape({%s})" % ", ".join(
                    [
                        (
                            str(dim) if isinstance(dim, int) else ("inputs[%i]->dim_size(%i)" % dim)
                        )  # also see make_dim_str
                        for dim in v["shape"]
                    ]
                )
                code_set_io += "OP_REQUIRES_OK(context, context->allocate_output(%i, %s, &output_%i));\n" % (
                    out_idx,
                    cshape,
                    out_idx,
                )
                code_set_io += "Ndarray_set_zero(*outputs[%i]);\n" % out_idx

        code_user = self.description.c_fw_code % {"fail": "assert(false);"}
        code_compute = "\n".join([code_forward_io, code_set_io, code_user])
        register_gpu_kernel_opts = ".Device(DEVICE_GPU)\n"
        for v in in_info:
            if v.get("host_memory", False):
                register_gpu_kernel_opts += """.HostMemory("%s")\n""" % map_name(v)
        # noinspection PyProtectedMember
        format_args = {
            "op_name": self.op_name,
            "code_register_op_io": code_register_op_io,
            "code_forward_io": code_forward_io,
            "code_set_io": code_set_io,
            "code_compute": code_compute,
            "user_code_kernels": self.description._reduce_c_extra_support_code(self.description.c_extra_support_code),
            "native_op_cpp_filename": self.support_native_op_cpp_filename,
            "register_gpu_kernel_opts": register_gpu_kernel_opts,
            "n_inputs": len(in_info),
            "n_outputs": len(out_info),
        }
        code_header = ""
        if self.with_cuda:
            code_header += """
      // For Eigen::GpuDevice.
      #define EIGEN_USE_GPU 1
      """
        code_header += """
    // For Eigen::ThreadPoolDevice.
    #define EIGEN_USE_THREADS 1

    #include "tensorflow/core/framework/op.h"
    #include "tensorflow/core/framework/shape_inference.h"
    #include "tensorflow/core/framework/op_kernel.h"
    #include "tensorflow/core/common_runtime/device.h"
    """
        if self.with_cuda:
            # https://docs.nvidia.com/cuda/cublas
            code_header += """
      #include <cuda.h>
      #include <cuda_runtime.h>
      #include <cublas_v2.h>
      #include <math_constants.h>

      """

            if not self.tf_blas_gemm_workaround:
                # https://github.com/tensorflow/tensorflow/issues/6602 ?
                code_header += '#include "tensorflow/core/platform/stream_executor.h"\n'
        # sgemm
        code_header += """
    typedef float real;
    typedef int integer;
    extern "C" {
    extern int sgemm_(char *transa, char *transb,
      integer *m, integer *n, integer *k,
      const real *alpha,
      const real *a, integer *lda,
      const real *b, integer *ldb,
      const real *beta,
      real *c, integer *ldc);
    }
    """
        code_header += (
            """
    using namespace tensorflow;

    #define _ns  // so _ns::something will use the root namespace
    #define TENSORFLOW 1
    #define CUDA 0
    #include "%(native_op_cpp_filename)s"

    static const int n_inputs = %(n_inputs)i, n_outputs = %(n_outputs)i;

    REGISTER_OP("%(op_name)s")
    %(code_register_op_io)s;
    """
            % format_args
        )
        if self.description.cpu_support:
            code_cpu_op = (
                """
      %(user_code_kernels)s

      class %(op_name)sOp : public OpKernel {
      public:
        explicit %(op_name)sOp(OpKernelConstruction* context) : OpKernel(context) {}
        void Compute(OpKernelContext* context) override {
          %(code_compute)s
        }
      };

      REGISTER_KERNEL_BUILDER(Name("%(op_name)s").Device(DEVICE_CPU), %(op_name)sOp);
      """
                % format_args
            )
        else:
            code_cpu_op = ""
        if self.with_cuda:
            code_gpu_op = (
                """
      namespace _gpu {
        #ifdef _ns
          #undef _ns
          #define _ns _ns
        #endif
        namespace _ns = ::_gpu;
        #undef CUDA
        #define CUDA 1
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
        #include "%(native_op_cpp_filename)s"

        %(user_code_kernels)s

        class %(op_name)sGpuOp : public OpKernel {
        public:
          explicit %(op_name)sGpuOp(OpKernelConstruction* context) : OpKernel(context) {}
          void Compute(OpKernelContext* context) override {
            %(code_compute)s
          }
        };

        REGISTER_KERNEL_BUILDER(
          Name("%(op_name)s")
          %(register_gpu_kernel_opts)s,
          %(op_name)sGpuOp);
      }
      """
                % format_args
            )
        else:
            code_gpu_op = ""
        return code_header + code_cpu_op + code_gpu_op

    def _make_mod(self):
        if self.cache_key in self.mod_cache:
            return self.mod_cache[self.cache_key]

        # Note about BLAS / matmul:
        # Earlier, we assumed that TensorFlow/Eigen used BLAS internally,
        # and our code directly called BLAS sgemm_, so we needed to link directly to BLAS.
        # Now, by default, we use the underlying Eigen library,
        # which is the same code path that TF also uses for CPU matmul.
        # Only if an explicit BLAS library is specified, we use that instead.
        ld_flags = []
        c_macro_defines = {}

        if self.blas_lib is not None and os.path.exists(self.blas_lib):
            path = os.path.dirname(self.blas_lib)
            if path == "":
                path = "."
            ld_flags += ["-L%s" % path, "-l:%s" % os.path.basename(self.blas_lib)]
            c_macro_defines["HAVE_CUSTOM_BLAS"] = "1"

        comp = tf_util.OpCodeCompiler(
            base_name=self.name,
            code_version=self.description.code_version,
            code=self._make_code(),
            include_deps=[self.support_native_op_cpp_filename],
            ld_flags=ld_flags,
            c_macro_defines=c_macro_defines,
            use_cuda_if_available=self.with_cuda,
            log_stream=self.log_stream,
            **dict(self.compiler_opts),
        )
        mod = comp.load_tf_module()
        mod._op_compiler = comp
        self.mod_cache[self.cache_key] = mod
        return mod

    def make_op(self, grad_func=None):
        """
        :param None|(tf.Operation,*tf.Tensor)->tf.Tensor grad_func:
        :return: op
        """
        with self.global_lock:
            if self.cache_key in self.op_cache:
                return self.op_cache[self.cache_key]
            mod = self._make_mod()
            op = getattr(mod, camel_case_to_snake_case(self.op_name))
            op._op_maker = self
            op._op_module = mod
            self.op_cache[self.cache_key] = op

            if self.description.is_grad_defined:
                assert not grad_func
                grad_description = self.description.grad()
                grad_op_maker = OpMaker(
                    description=grad_description,
                    compiler_opts=self.compiler_opts,
                    search_for_numpy_blas=self.search_for_numpy_blas,
                    blas_lib=self.blas_lib,
                )
                grad_op = grad_op_maker.make_op()

                def grad_func(fwd_op, *bwd_grads):
                    """
                    :param tf.Operation fwd_op: for fwd_op.inputs and fwd_op.outputs
                    :param list[tf.Tensor] bwd_grads:
                    :return: list of tensors of gradients for each input
                    :rtype: list[tf.Tensor]
                    """
                    assert len(bwd_grads) == len(fwd_op.outputs)

                    grad_inputs = list(fwd_op.inputs) + list(fwd_op.outputs) + list(bwd_grads)
                    # noinspection PyProtectedMember
                    grad_inputs = self.description._filter_grad_inputs(grad_inputs)
                    grad_outputs = tf_util.make_var_tuple(grad_op(*grad_inputs))
                    if grad_description.num_dummy_outs > 0:
                        grad_outputs = grad_outputs[: -grad_description.num_dummy_outs]
                    grad_outputs = self.description.make_results_of_gradient(grad_outputs)
                    return grad_outputs

                grad_func.__name__ = grad_description.name
                grad_func.grad_op = grad_op

            else:
                grad_op = None

            if grad_func:
                from tensorflow.python.framework import ops

                ops.RegisterGradient(self.name)(grad_func)
                op.grad_func = grad_func
                op.grad_op = grad_op

        return op


def load_dump_file(filename):
    """
    See dump_to_file() in NativeOp.cpp.

    :param str filename:
    :rtype: numpy.ndarray
    """
    import numpy
    from struct import unpack

    with open(filename, "rb") as f:

        def _read_uint64():
            return int(unpack("Q", f.read(8))[0])

        def _read_bytes():
            size = _read_uint64()
            return f.read(size)

        def _read_str():
            return _read_bytes().decode("utf8")

        header = _read_str()
        assert header == "NativeOp_dump"
        dtype_name = _read_str()
        if dtype_name == "float":
            dtype_name = "float32"
        dtype = numpy.dtype(dtype_name)
        dtype_size = _read_uint64()
        assert dtype.itemsize == dtype_size, "dtype %r %r: %r != %r" % (dtype_name, dtype, dtype.itemsize, dtype_size)
        ndim = _read_uint64()
        dims = [_read_uint64() for _ in range(ndim)]
        data = _read_bytes()
        assert len(data) == numpy.prod(dims) * dtype.itemsize
        v_flat = numpy.frombuffer(data, dtype=dtype)
        v = v_flat.reshape(dims).copy()
        return v


def make_op(cls, **kwargs):
    """
    :param type[returnn.native_op.NativeOpGenBase] cls:
    :param kwargs: passed to OpMaker
    :return: op
    :rtype: (tf.Tensor) -> tuple[tf.Tensor]
    """
    maker = OpMaker(OpDescription.from_gen_base(cls), **kwargs)
    return maker.make_op()


def make_lstm_op(**kwargs):
    """
    See :class:`NativeLstmCell` for usage.

    :return: op
    :rtype: (tf.Tensor) -> tuple[tf.Tensor]
    """
    return make_op(native_op.LstmGenericBase, **kwargs)


class RecSeqCellOp:
    """
    In TF terminology, this is a "fused" cell, i.e. the op loops over the time.
    Similar is e.g. :class:`tf.contrib.rnnLSTMBlockFusedCell`.
    """

    does_input_projection = False
    does_direction_handling = False

    def __init__(self, n_hidden, n_input_dim=None, n_input_dim_parts=None, input_is_sparse=False, step=None):
        """
        :param int n_hidden:
        :param int|None n_input_dim: n_hidden by default
        :param int|list[int]|None n_input_dim_parts: [n_input_dim] by default
        :param bool input_is_sparse:
        :param int|None step: what direction and step to use
        """
        if n_input_dim is None:
            n_input_dim = n_hidden
        if n_input_dim_parts is None:
            n_input_dim_parts = [n_input_dim]
        assert n_input_dim == sum(n_input_dim_parts)
        self.n_hidden = n_hidden  # hidden-dim and output-dim
        self.n_input_dim_parts = n_input_dim_parts
        self.n_input_dim = n_input_dim  # input dim for the inputs in __call__
        self.input_is_sparse = input_is_sparse
        self.step = step if self.does_direction_handling else None

    @property
    def state_size(self):
        """
        :rtype: int|tuple[int]
        """
        return self.n_hidden

    def __call__(self, inputs, index, initial_state=None, recurrent_weights_initializer=None):
        """
        :param tf.Tensor inputs: shape (time,batch,n_input_dim)
        :param tf.Tensor index: shape (time,batch)
        :param tf.Tensor|object|None initial_state: optional initial state of shape (batch,n_hidden)
        :param ()->tf.Tensor recurrent_weights_initializer:
        :returns: output fused tensor shape (time,batch,n_hidden), last hidden state (batch,n_hidden)
        :rtype: (tf.Tensor, tf.Tensor)
        """
        raise NotImplementedError


class NativeLstmCell(RecSeqCellOp):
    """
    Native LSTM.
    """

    def __init__(self, forget_bias=0.0, **kwargs):
        """
        :param float forget_bias:
        """
        super(NativeLstmCell, self).__init__(**kwargs)
        assert forget_bias == 0, "Not implemented/supported (should be done via right param init)"
        self.n_input_dim_parts = [self.n_hidden] * 4
        self.n_input_dim = self.n_hidden * 4
        self.op = make_lstm_op()

    @classmethod
    def map_layer_inputs_to_op(cls, z, rec_weights, i, initial_state=None):
        """
        Just like NativeOp.LstmGenericBase.map_layer_inputs_to_op().

        :param tf.Tensor z: Z: inputs: shape (time,batch,n_hidden*4)
        :param tf.Tensor rec_weights: V_h / W_re: shape (n_hidden,n_hidden*4)
        :param tf.Tensor i: index: shape (time,batch)
        :param tf.Tensor|None initial_state: shape (batch,n_hidden)
        :rtype: (tf.Tensor,tf.Tensor,tf.Tensor,tf.Tensor)
        """
        assert z.get_shape().ndims == 3
        assert rec_weights.get_shape().ndims == 2
        assert i.get_shape().ndims == 2
        if i.dtype != tf.float32:
            if not hasattr(i, "cast_float32"):
                from returnn.tf.util.basic import reuse_name_scope_of_tensor

                with reuse_name_scope_of_tensor(i):
                    i_cast_float32 = tf.cast(i, dtype=tf.float32, name="index_cast_float32")
                i.cast_float32 = i_cast_float32
            i = i.cast_float32
        n_batch = tf.shape(z)[1]
        n_out = tf.shape(rec_weights)[0]
        if initial_state is not None:
            if isinstance(initial_state, rnn_cell.LSTMStateTuple):
                initial_state = initial_state.c
            c = initial_state
        else:
            c = tf.zeros((n_batch, n_out), dtype=tf.float32)
        return z, rec_weights, c, i

    def __call__(self, inputs, index, initial_state=None, recurrent_weights_initializer=None):
        """
        :param tf.Tensor inputs: shape (time,batch,n_hidden*4)
        :param tf.Tensor index: shape (time,batch)
        :param tf.Tensor|None initial_state: shape (batch,n_hidden)
        :param ()->tf.Tensor recurrent_weights_initializer:
        :returns: shape (time,batch,n_hidden), shape (batch,n_hidden)
        :rtype: (tf.Tensor, tf.Tensor)
        """
        rec_weights = tf_compat.v1.get_variable(
            name="W_re", shape=(self.n_hidden, self.n_hidden * 4), initializer=recurrent_weights_initializer
        )
        tf_util.set_param_axes_split_info(rec_weights, [[self.n_hidden], [self.n_hidden] * 4])
        out, _, final_state = self.op(
            *self.map_layer_inputs_to_op(z=inputs, rec_weights=rec_weights, i=index, initial_state=initial_state)
        )
        return out, final_state


class NativeLstmLowMemCell(RecSeqCellOp):
    """
    Native LSTM, low mem variant.
    """

    does_input_projection = True
    does_direction_handling = True

    def __init__(self, **kwargs):
        super(NativeLstmLowMemCell, self).__init__(**kwargs)
        self.op = make_op(native_op.LstmLowMem)
        assert not self.input_is_sparse, "not supported"

    def map_layer_inputs_to_op(self, x, weights, b, i, initial_state=None):
        """
        Just like NativeOp.LstmGenericBase.map_layer_inputs_to_op().
        :param tf.Tensor x: inputs: shape (time,batch,n_input_dim)
        :param tf.Tensor weights: shape (n_input_dim+n_hidden,n_hidden*4)
        :param tf.Tensor b: shape (n_hidden*4,)
        :param tf.Tensor i: index: shape (time,batch)
        :param tf.Tensor|None initial_state: shape (batch,n_hidden)
        :rtype: tuple[tf.Tensor]
        """
        x.set_shape(tf.TensorShape([None, None, self.n_input_dim]))
        weights.set_shape(tf.TensorShape([self.n_input_dim + self.n_hidden, self.n_hidden * 4]))
        i.set_shape(tf.TensorShape([None, None]))
        if i.dtype != tf.float32:
            if not hasattr(i, "cast_float32"):
                from returnn.tf.util.basic import reuse_name_scope_of_tensor

                with reuse_name_scope_of_tensor(i):
                    i_cast_float32 = tf.cast(i, dtype=tf.float32, name="index_cast_float32")
                i.cast_float32 = i_cast_float32
            i = i.cast_float32
        n_batch = tf.shape(x)[1]
        if initial_state is not None:
            c0 = initial_state
        else:
            c0 = tf.zeros((n_batch, self.n_hidden), dtype=tf.float32, name="initial_c")
        # We could make `h` a variable exactly if `c` is a trainable variable.
        y0 = tf.zeros((n_batch, self.n_hidden), dtype=tf.float32, name="initial_h")
        start = tf.constant(0, name="start")
        step = tf.constant(self.step or 1, name="step")
        return x, weights, b, y0, c0, i, start, step

    def __call__(self, inputs, index, initial_state=None, recurrent_weights_initializer=None):
        """
        :param tf.Tensor inputs: shape (time,batch,n_input_dim)
        :param tf.Tensor index: shape (time,batch)
        :param tf.Tensor|None initial_state: shape (batch,n_hidden)
        :param ()->tf.Tensor recurrent_weights_initializer:
        :returns: shape (time,batch,n_hidden), shape (batch,n_hidden)
        :rtype: (tf.Tensor, tf.Tensor)
        """
        weights = tf_compat.v1.get_variable(
            name="W",
            shape=(self.n_input_dim + self.n_hidden, self.n_hidden * 4),
            initializer=recurrent_weights_initializer,
        )
        b = tf_compat.v1.get_variable(name="b", shape=(self.n_hidden * 4,), initializer=tf.zeros_initializer())
        tf_util.set_param_axes_split_info(weights, [[self.n_input_dim, self.n_hidden], [self.n_hidden] * 4])
        tf_util.set_param_axes_split_info(b, [[self.n_hidden] * 4])
        out, _, final_state = self.op(
            *self.map_layer_inputs_to_op(x=inputs, weights=weights, b=b, i=index, initial_state=initial_state)
        )
        return out, final_state


class NativeLstm2(RecSeqCellOp):
    """
    Native LSTM 2.
    See :class:`NativeOp.NativeLstm2`.
    """

    does_input_projection = False
    does_direction_handling = True

    def __init__(self, rec_weight_dropout=0.0, rec_weight_dropout_shape=None, forget_bias=0.0, **kwargs):
        """
        :param float rec_weight_dropout: weight dropout in the recurrent matrix, https://openreview.net/pdf?id=SyyGPP0TZ
        :param tuple[int|None]|None rec_weight_dropout_shape:
            e.g. (None,1) to use dropout on all rec inputs (save memory)
        :param float forget_bias:
        """
        super(NativeLstm2, self).__init__(**kwargs)
        assert forget_bias == 0, "Not implemented/supported (should be done via right param init)"
        self.n_input_dim_parts = [self.n_hidden] * 4
        self.n_input_dim = self.n_hidden * 4
        self.rec_weight_dropout = rec_weight_dropout
        self.rec_weight_dropout_shape = rec_weight_dropout_shape
        self.op = make_op(native_op.NativeLstm2)

    @property
    def state_size(self):
        """
        :rtype: rnn_cell.LSTMStateTuple
        """
        return rnn_cell.LSTMStateTuple(c=self.n_hidden, h=self.n_hidden)

    def __call__(self, inputs, index, initial_state=None, recurrent_weights_initializer=None):
        """
        :param tf.Tensor inputs: shape (time,batch,n_hidden)
        :param tf.Tensor index: shape (time,batch)
        :param tf.Tensor|object|None initial_state: shape (batch,n_hidden)
        :param ()->tf.Tensor recurrent_weights_initializer:
        :returns: shape (time,batch,n_hidden), shape (batch,n_hidden)
        :rtype: (tf.Tensor, tf.Tensor)
        """
        weights = tf_compat.v1.get_variable(
            name="W_re", shape=(self.n_hidden, self.n_hidden * 4), initializer=recurrent_weights_initializer
        )
        tf_util.set_param_axes_split_info(weights, [[self.n_hidden], [self.n_hidden] * 4])
        if self.rec_weight_dropout:
            from returnn.tf.util.basic import dropout

            weights = dropout(
                weights,
                keep_prob=1.0 - self.rec_weight_dropout,
                noise_shape=self.rec_weight_dropout_shape,
                cond_on_train=True,
                seed=tf_util.get_random_seed(),
            )
        inputs.set_shape(tf.TensorShape([None, None, self.n_hidden * 4]))
        weights.set_shape(tf.TensorShape([self.n_hidden, self.n_hidden * 4]))
        index.set_shape(tf.TensorShape([None, None]))
        from returnn.tf.util.basic import to_float32

        index_f32 = to_float32(index)
        n_batch = tf.shape(inputs)[1]
        if initial_state is None:
            c0 = tf.zeros((n_batch, self.n_hidden), dtype=tf.float32, name="initial_c")
            y0 = tf.zeros((n_batch, self.n_hidden), dtype=tf.float32, name="initial_h")
        elif isinstance(initial_state, rnn_cell.LSTMStateTuple):
            c0 = initial_state.c
            y0 = initial_state.h
        elif isinstance(initial_state, dict):
            assert set(initial_state.keys()) == {"c", "h"}
            c0 = initial_state["c"]
            y0 = initial_state["h"]
        else:
            assert isinstance(initial_state, tf.Tensor)
            c0 = initial_state
            y0 = tf.zeros((n_batch, self.n_hidden), dtype=tf.float32, name="initial_h")
        start = tf.constant(0, name="start")
        step = tf.constant(self.step or 1, name="step")
        out, _, _, final_cell_state = self.op(inputs, weights, y0, c0, index_f32, start, step)  # noqa
        if out.get_shape().as_list()[0] is None or out.get_shape().as_list()[0] > 0:
            final_output = _lstm_last_output(out, y0, index, 0, self.step)
        else:
            final_output = y0
        return out, rnn_cell.LSTMStateTuple(h=final_output, c=final_cell_state)


def _lstm_last_output(out, y0, mask, start: int, step: Optional[int]):
    if step is None:
        step = 1
    n_time = tf.shape(out)[0]
    if step < 0:
        start = n_time - start - 1
    mask = tf.cast(mask, tf.int32)  # [T,B]
    mask_indices = tf.range(n_time)[:, None]  # [T,1]
    mask_indices = tf_util.where_bc(tf.cast(mask, tf.bool), mask_indices, -1 if step > 0 else n_time)  # [T,B]
    mask_indices = mask_indices[start::step]  # [T',B]
    last_indices = (tf.reduce_max if step > 0 else tf.reduce_min)(mask_indices, axis=0)  # [B]
    last_indices_ = tf.clip_by_value(last_indices, clip_value_min=0, clip_value_max=n_time - 1)  # [B]
    idx_ext = tf_util.nd_indices(last_indices_, indices_batch_major=False)  # [B,2] -> (time,batch) indices
    final_output = tf.gather_nd(out, indices=idx_ext)  # [B,n_hidden]
    valid = tf.logical_and(tf.greater_equal(last_indices, 0), tf.less(last_indices, n_time))  # [B]
    final_output = tf_util.where_bc(valid[:, None], final_output, y0)
    return final_output


class TwoDNativeLstmCell(RecSeqCellOp):
    """
    Native 2D LSTM.
    """

    does_input_projection = True

    def __init__(self, pooling, **kwargs):
        super(TwoDNativeLstmCell, self).__init__(**kwargs)
        self.pooling = pooling
        self.op = make_op(native_op.TwoDLSTM)

    # noinspection PyPep8Naming
    @classmethod
    def map_layer_inputs_to_op(cls, X, V_h, V_v, W, i, previous_state=None, previous_output=None, iteration=None):
        """
        Just like NativeOp.LstmGenericBase.map_layer_inputs_to_op().
        :param tf.Tensor X: inputs: shape (timeT,timeS,batch,n_hidden*5)
        :param tf.Tensor V_h: W_re: shape (n_hidden,n_hidden*5)
        :param tf.Tensor V_v: W_re: shape (n_hidden,n_hidden*5)
        :param tf.Tensor W:
        :param tf.Tensor i: index: shape (time,batch)
        :param tf.Tensor previous_state:
        :param tf.Tensor previous_output:
        :param tf.Tensor iteration:
        :rtype: (tf.Tensor,tf.Tensor,tf.Tensor,tf.Tensor)
        """
        assert X.get_shape().ndims == 4
        assert V_h.get_shape().ndims == 2
        assert V_v.get_shape().ndims == 2
        assert W.get_shape().ndims == 2
        assert i.get_shape().ndims == 2
        if i.dtype != tf.float32:
            if not hasattr(i, "cast_float32"):
                from returnn.tf.util.basic import reuse_name_scope_of_tensor

                with reuse_name_scope_of_tensor(i):
                    i_cast_float32 = tf.cast(i, dtype=tf.float32, name="index_cast_float32")
                i.cast_float32 = i_cast_float32
            i = i.cast_float32
        # n_batch = tf.shape(X)[2]
        n_out = tf.shape(V_h)[0]

        # ptr_storage_fwd
        height = tf.shape(X)[0]
        width = tf.shape(X)[1]
        max_diag_size = tf.minimum(height, width)
        ptr_storage_fwd = tf.zeros(
            (1 * 6 * max_diag_size * 2,), dtype=tf.float32
        )  # 1 * 5 * max_diag_size * sizeof(float*) / sizeof(float)
        # ptr_storage_bwd
        height = tf.shape(X)[0]
        width = tf.shape(X)[1]
        max_diag_size = tf.minimum(height, width)
        ptr_storage_bwd = tf.zeros(
            (1 * 10 * max_diag_size * 2,), dtype=tf.float32
        )  # 1 * 10 * max_diag_size * sizeof(float*) / sizeof(float)

        # valid
        n_minibatch = tf.shape(X)[2]
        valid = tf.zeros((1 * max_diag_size * n_minibatch,), dtype=tf.float32)

        # workmem
        workmem = tf.zeros((2, 2, tf.shape(X)[1] + tf.shape(X)[0], tf.shape(X)[2], tf.shape(X)[3]), dtype=tf.float32)
        # workmem2
        workmem2 = tf.zeros((tf.shape(X)[0], tf.shape(X)[2], 5 * tf.shape(X)[3]), dtype=tf.float32)

        i_trg = tf.ones([tf.shape(X)[0], tf.shape(X)[2]])
        sizes = tf.stack([tf.reduce_sum(i_trg, axis=0), tf.reduce_sum(i, axis=0)], axis=1)  # target, source
        # sizes = tf.Print(sizes, [tf.shape(sizes), sizes], "sizes", summarize=5000)

        # X = tf.Print(X, ["2D-LSTM: X", tf.shape(X)], summarize=4)
        # sizes = tf.Print(sizes, ["2D-LSTM: sizes", sizes], summarize=999)
        # i = tf.Print(i, ["2D-LSTM: i", i], summarize=999)

        # bias
        b = tf.zeros((5 * n_out,), dtype=tf.float32)

        DYDummy = tf.zeros((tf.shape(X)[0], tf.shape(X)[1], tf.shape(X)[2], tf.shape(V_h)[0]), dtype=tf.float32)

        return (
            X,
            V_h,
            V_v,
            W,
            b,
            ptr_storage_fwd,
            ptr_storage_bwd,
            valid,
            workmem,
            workmem2,
            sizes,
            DYDummy,
            previous_state,
            previous_output,
            iteration,
        )

    def __call__(
        self,
        source,
        src_mask,
        recurrent_weights_initializer=None,
        target=None,
        previous_state=None,
        previous_output=None,
        iteration=None,
    ):
        """
        :param tf.Tensor source: shape (src_length, batch, src_features)
        :param tf.Tensor src_mask: shape (time, batch)
        :param ()->tf.Tensor recurrent_weights_initializer
        :param tf.Tensor target: shape (trg_length, batch, trg_features)
        :param tf.Tensor previous_state: shape (trg_length, src_length, batch, n_hidden*5)
        :param tf.Tensor previous_output: shape (trg_length, src_length, batch, n_hidden)
        :param tf.Tensor iteration: shape (batch,)
        :returns:
          shape (src_len, batch, n_hidden),
          shape (trg_len, src_len, batch, n_hidden),
          shape (trg_len, src_len, batch, n_hidden*5)
        :rtype: (tf.Tensor, tf.Tensor)
        """
        mat_vh_re = tf_compat.v1.get_variable(
            name="Vh_re", shape=(self.n_hidden, self.n_hidden * 5), initializer=recurrent_weights_initializer
        )
        mat_vv_re = tf_compat.v1.get_variable(
            name="Vv_re", shape=(self.n_hidden, self.n_hidden * 5), initializer=recurrent_weights_initializer
        )
        mat_w_re = tf_compat.v1.get_variable(
            name="W_re", shape=(self.n_input_dim, self.n_hidden * 5), initializer=recurrent_weights_initializer
        )
        tf_util.set_param_axes_split_info(mat_w_re, [[self.n_input_dim], [self.n_hidden] * 5])

        twod_input = tf.concat(
            [
                tf.tile(tf.expand_dims(source, 0), [tf.shape(target)[0], 1, 1, 1]),  # source
                tf.tile(tf.expand_dims(target, 1), [1, tf.shape(source)[0], 1, 1]),  # target
            ],
            axis=3,
        )  # (trg_len, src_len, batch, features)

        out_complete, final_state = self.op(
            *self.map_layer_inputs_to_op(
                X=twod_input,
                V_h=mat_vh_re,
                V_v=mat_vv_re,
                W=mat_w_re,
                i=src_mask,
                previous_state=previous_state,
                previous_output=previous_output,
                iteration=iteration,
            )
        )

        # outComplete (trg_len, src_len, batch, n_hidden)
        # final_state (trg_len, src_len, batch, n_hidden*5)

        # noinspection PyShadowingNames
        def last_pooling(src_mask, out_complete):
            """
            :param tf.Tensor src_mask:
            :param tf.Tensor out_complete:
            :rtype: tf.Tensor
            """
            # The output of the operation are two 2D grids
            # For the prediction of the next target word, only the last output of each row is relevant
            # To select them, we have to find the position of the last word of each sentence
            # To this end, we shift the mask by one position and compare with the unshifted mask:
            # The only position that's
            # different is the position of the last 1 (the last word).
            # 1) append one 0 to the src mask.
            # This ensures, that every mask ends in a 0, even if the sentence has maximal length
            additional = tf.zeros([1, tf.shape(src_mask)[1]], dtype=tf.bool)
            extended_src_mask = tf.concat([src_mask, additional], axis=0)

            # 2) move the index by one position
            rolled = tf_compat.v1.manip.roll(extended_src_mask, shift=[1], axis=[0])

            # 3) compare
            rolled = tf.cast(rolled, tf.uint8)
            extended_src_mask = tf.cast(extended_src_mask, tf.uint8)
            bitwise = tf.bitwise.bitwise_xor(rolled, extended_src_mask)

            # 4) we shifted the mask, this has to be undone. We have to remove the added 0 at the end as well
            last_index = tf_compat.v1.manip.roll(bitwise, shift=[-1], axis=[0])
            last_index = tf.cast(last_index, dtype=tf.float32)
            last_index = last_index[:-1, :]

            # So far, the mask had the shape (src_len, batch).
            # To use it on the 2D output, we need (trg_len, src_len, batch, features)
            last_index = tf.expand_dims(last_index, axis=0)
            last_index = tf.expand_dims(last_index, axis=3)

            # Mask out everything but the values for the last word, then sum to remove the dimension
            self_computed_last_out = out_complete * last_index
            self_computed_last_out = tf.reduce_sum(self_computed_last_out, axis=1)  # (trg_len, batch, n_hidden)

            return self_computed_last_out

        # noinspection PyShadowingNames
        def max_pooling(out_complete):
            """
            :param tf.Tensor out_complete:
            :rtype: tf.Tensor
            """
            return tf.reduce_max(out_complete, axis=1)

        # noinspection PyShadowingNames
        def average_pooling(src_mask, out_complete):
            """
            :param tf.Tensor src_mask:
            :param tf.Tensor out_complete:
            :rtype: tf.Tensor
            """
            src_mask = tf.cast(src_mask, dtype=tf.float32)  # (src_len, batch)
            src_mask = tf.expand_dims(src_mask, axis=0)  # (1, src_len, batch)
            src_mask = tf.expand_dims(src_mask, axis=3)  # (1, src_len, batch, 1)
            out_complete = out_complete * src_mask  # (trg_len, src_len, batch, n_hidden)
            src_len = tf.reduce_sum(src_mask, axis=1)  # (1, batch, 1)
            out_sum = tf.reduce_sum(out_complete, axis=1)  # (trg_len, batch, n_hidden)
            return out_sum / src_len  # (trg_len, batch, n_hidden)

        # noinspection PyShadowingNames
        def weighted_pooling(src_mask, out_complete, target):
            """
            :param tf.Tensor src_mask:
            :param tf.Tensor out_complete:
            :param tf.Tensor target:
            :rtype: tf.Tensor
            """
            # no masking needed in this pooling variant
            del src_mask  # no masking in this variant
            trg_features = target.shape[2]
            mat_w_att = tf_compat.v1.get_variable(  # (trg_features, n_hidden)
                name="W_att", shape=(trg_features, self.n_hidden), initializer=recurrent_weights_initializer
            )

            # if we assume the following shapes:
            # target: (trg_len, batch, trg_features) = (t, b, f)
            # W_att: (trg_features, n_hidden) = (f, n)
            # out_complete: (trg_len, src_len, batch, n_hidden) = (t, s, b, n)
            # and weights should have the shape (trg_len, src_len, batch) = (t, s, b)
            # then we can write the computation as
            # weights_{t,s,b} = \sum_{f} \sum_{n} target_{t,b,f} * Watt_{f,n} * outcomplete_{t,s,b,n}
            # using Einstein summation, the sums can be omitted:
            # weights_{t,s,b} = target_{t,b,f} * Watt_{f,n} * outcomplete_{t,s,b,n}
            energies = tf.einsum("tbf,fn,tsbn->tsb", target, mat_w_att, out_complete)  # (trg_len, src_len, batch)

            energies_extended = tf.expand_dims(energies, axis=3)  # (trg_len, src_len, batch, 1)
            weights = tf.nn.softmax(energies_extended, axis=1)  # (trg_len, src_len, batch, 1)
            weighted = weights * out_complete  # (trg_len, src_len, batch, n_hidden)
            weighted_sum = tf.reduce_sum(weighted, axis=1)  # (trg_len, batch, n_hidden)

            return weighted_sum

        if self.pooling == "max":
            output = max_pooling(out_complete)
        elif self.pooling == "average":
            output = average_pooling(src_mask, out_complete)
        elif self.pooling == "weighted":
            output = weighted_pooling(src_mask, out_complete, target)
        else:
            output = last_pooling(src_mask, out_complete)

        return output, out_complete, final_state


def chunk(x, index, chunk_size, chunk_step):
    """
    :param tf.Tensor x: (time,batch,dim)
    :param tf.Tensor index: (time,batch)
    :param int|tf.Tensor chunk_size:
    :param int|tf.Tensor chunk_step:
    :return: out, oindex.
      out is of shape (chunk_size, n_batch * n_chunks, n_dim), oindex of shape (chunk_size, n_batch * n_chunks).
    :rtype: (tf.Tensor,tf.Tensor)
    """
    assert x.get_shape().ndims == 3
    x_shape = tf.shape(x)
    n_time = x_shape[0]
    n_batch = x_shape[1]
    n_dim = x_shape[2]
    n_chunks = tf.maximum(n_time - chunk_size + chunk_step - 1, 0) // chunk_step + 1
    chunk_params = tf.cast([chunk_size, chunk_step], tf.float32)  # that's currently the API...
    out_buffer = tf.zeros((chunk_size, n_batch * n_chunks, n_dim), dtype=x.dtype)
    oindex_buffer = tf.zeros((chunk_size, n_batch * n_chunks), dtype=index.dtype)
    chunk_op = OpMaker(OpDescription.from_gen_base(native_op.Chunking)).make_op(grad_func=_chunk_grad)
    out, oindex = chunk_op(x, index, out_buffer, oindex_buffer, chunk_params)
    return out, oindex


def _chunk_grad(op, *output_grads):
    """
    :param tf.Operation op:
    :param tf.Tensor output_grads:
    :return: input_grads
    :rtype: tuple[tf.Tensor]
    """
    x, index, _, _, chunk_params = op.inputs  # type: tf.Tensor
    out_grad, _ = output_grads
    assert x.get_shape().ndims == 3
    x_shape = tf.shape(x)
    n_time = x_shape[0]
    n_batch = x_shape[1]
    chunk_size = tf.cast(chunk_params[0], tf.int32)
    chunk_step = tf.cast(chunk_params[1], tf.int32)
    out, oindex = op.outputs
    x_grad, _, factors = unchunk(
        out_grad, index=oindex, chunk_size=chunk_size, chunk_step=chunk_step, n_time=n_time, n_batch=n_batch
    )
    # We applied the factor in unchunk, but for this gradient, we actually don't want that, so undo it.
    x_grad /= tf.expand_dims(factors, axis=2)
    return x_grad, None, None, None, None


def unchunk(x, index, chunk_size, chunk_step, n_time, n_batch):
    """
    :param tf.Tensor x: output e.g. from :func:`chunk`
    :param tf.Tensor index:
    :param int|tf.Tensor chunk_size:
    :param int|tf.Tensor chunk_step:
    :param tf.Tensor n_time:
    :param tf.Tensor n_batch:
    :return: out, oindex, ofactors
    :rtype: (tf.Tensor,tf.Tensor,tf.Tensor)
    """
    assert x.get_shape().ndims == 3
    n_dim = tf.shape(x)[2]
    chunk_params = tf.cast([chunk_size, chunk_step], tf.float32)  # that's currently the API...
    out_buffer = tf.zeros((n_time, n_batch, n_dim), dtype=x.dtype)
    oindex_buffer = tf.zeros((n_time, n_batch), dtype=index.dtype)
    ofactors_buffer = tf.zeros((n_time, n_batch), dtype=x.dtype)
    unchunk_op = OpMaker(OpDescription.from_gen_base(native_op.UnChunking)).make_op(grad_func=_unchunk_grad)
    out, oindex, ofactors = unchunk_op(x, index, out_buffer, oindex_buffer, ofactors_buffer, chunk_params)
    return out, oindex, ofactors


def _unchunk_grad(op, *output_grads):
    """
    :param tf.Operation op:
    :param tf.Tensor output_grads:
    :return: input_grads
    :rtype: tuple[tf.Tensor]
    """
    x, index, _, _, _, chunk_params = op.inputs
    out_grad, _, _ = output_grads
    chunk_size = tf.cast(chunk_params[0], tf.int32)
    chunk_step = tf.cast(chunk_params[1], tf.int32)
    out, oindex, factors = op.outputs
    out_grad *= tf.expand_dims(factors, axis=2)
    x_grad, _ = chunk(out_grad, index=oindex, chunk_size=chunk_size, chunk_step=chunk_step)
    return x_grad, None, None, None, None, None


def make_fast_baum_welch_op(**kwargs):
    """
    :return: op
    :rtype: (tf.Tensor) -> tuple[tf.Tensor]
    """
    maker = OpMaker(OpDescription.from_gen_base(native_op.FastBaumWelchOp), **kwargs)
    return maker.make_op()


def fast_baum_welch(am_scores, edges, weights, start_end_states, float_idx):
    """
    :param tf.Tensor am_scores: (time, batch, dim), in -log space
    :param tf.Tensor edges: (4,num_edges), edges of the graph (from,to,emission_idx,sequence_idx)
    :param tf.Tensor weights: (num_edges,), weights of the edges
    :param tf.Tensor start_end_states: (2, batch), (start,end) state idx in automaton.
        there is only one single automaton.
    :param tf.Tensor float_idx: (time, batch) -> 0 or 1 (index mask, via seq lens)
    :return: (fwdbwd, obs_scores), fwdbwd is (time, batch, dim), obs_scores is (time, batch), in -log space
    :rtype: (tf.Tensor, tf.Tensor)
    """
    op = make_fast_baum_welch_op()
    float_idx = tf.cast(float_idx, tf.float32)
    # The op takes the state count as a host scalar and allocates its state scratch itself
    # (like fast_viterbi). An earlier version took a (2, n_states) state_buffer tensor as op
    # input, which the kernel wrote into -- unsound, a shared/CSE-merged input corrupted
    # concurrent op instances -- and whose content was never used anyway.
    last_state_idx = tf.reduce_max(start_end_states[1])  # see get_automata_for_batch
    with tf.control_dependencies(
        [
            tf_compat.v1.assert_greater_equal(
                last_state_idx, 0, data=["last_state_idx must be >= 0 but is:", last_state_idx]
            )
        ]
    ):
        n_states = tf.cast(last_state_idx, tf.int32) + 1
    fwdbwd, obs_scores = op(am_scores, edges, weights, start_end_states, float_idx, n_states)  # noqa
    return fwdbwd, obs_scores


def fast_baum_welch_by_sprint_automata(am_scores, float_idx, tags, sprint_opts, tdp_scale=1.0):
    """
    :param tf.Tensor am_scores: (time, batch, dim), in -log space
    :param tf.Tensor float_idx: (time, batch) -> 0 or 1 (index mask, via seq lens)
    :param tf.Tensor tags: (batch,) -> seq name (str)
    :param float tdp_scale: weights are multiplied by this
    :param dict[str] sprint_opts:
    :return: (fwdbwd, obs_scores), fwdbwd is (time, batch, dim), obs_scores is (time, batch), in -log space
    :rtype: (tf.Tensor, tf.Tensor)
    """
    from returnn.tf.sprint import get_sprint_automata_for_batch_op

    edges, weights, start_end_states = get_sprint_automata_for_batch_op(sprint_opts=sprint_opts, tags=tags)
    if tdp_scale != 1:
        if tdp_scale == 0:
            weights = tf.zeros_like(weights)
        else:
            weights *= tdp_scale
    return fast_baum_welch(
        am_scores=am_scores, float_idx=float_idx, edges=edges, weights=weights, start_end_states=start_end_states
    )


def tf_fast_bw_fsa_staircase(seq_lens, **opts):
    """
    :param tf.Tensor seq_lens: shape (batch,)
    :param opts: passed to :func:`Fsa.fast_bw_fsa_staircase`
    :return: edges, weights, start_end_states
    :rtype: (tf.Tensor, tf.Tensor, tf.Tensor)
    """
    from returnn.util.fsa import fast_bw_fsa_staircase

    def py_fast_bw_fsa_staircase_wrapper(seq_lens_):
        """
        :param numpy.ndarray seq_lens_:
        :rtype: (numpy.ndarray,numpy.ndarray,numpy.ndarray)
        """
        fsa = fast_bw_fsa_staircase(seq_lens_, **opts)
        assert fsa.start_end_states.shape == (2, len(seq_lens_)), "shape mismatch %r, n_batch %r, seq lens %r" % (
            fsa.start_end_states.shape,
            len(seq_lens_),
            seq_lens_,
        )
        return fsa.edges.astype("int32"), fsa.weights.astype("float32"), fsa.start_end_states.astype("int32")

    edges, weights, start_end_states = tf_compat.v1.py_func(
        py_fast_bw_fsa_staircase_wrapper, [seq_lens], [tf.int32, tf.float32, tf.int32], stateful=False
    )
    # edges: (4, num_edges), edges of the graph (from,to,emission_idx,sequence_idx)
    # weights: (num_edges,), weights of the edges
    # start_end_states: (2, batch), (start,end) state idx in automaton.
    edges.set_shape((4, None))
    weights.set_shape((None,))
    start_end_states.set_shape((2, None))
    return edges, weights, start_end_states


def get_ctc_fsa_fast_bw(targets, seq_lens, blank_idx, label_loop=True, edges_bound: Optional[int] = None):
    """
    See :class:`NativeOp.GetCtcFsaFastBwOp` (and :class:`NativeOp.GetCtcFsaFastBwPackedOp`).
    Generates a FSA with CTC topology. The output format is compatible to :func:`fast_baum_welch`.

    :param tf.Tensor targets: shape (batch,time), int32
    :param tf.Tensor seq_lens: shape (batch), int32
    :param int blank_idx: vocab index of the blank symbol
    :param bool label_loop: True -> normal CTC; False -> RNA-like
    :param edges_bound: total edge count for the packed edge layout: seq b owns edge slots
        ``[offsets[b], offsets[b+1])``, sized ``5*len+5``, the rest up to the bound is filler.
        Must be >= ``5*sum(seq_lens) + 5*batch``.
        None = the rectangular layout over the targets buffer width.
        Same meaning as in the torch counterpart.
    :return: edges, weights, start_end_states;
      edges is (4,num_edges), int32, edges of the graph (from,to,emission_idx,sequence_idx).
      weights is (num_edges,), float32. zero for the used edges, +inf for filler edges.
      start_end_states is (2,batch), int32, (start,end) state idx in FSA.
    :rtype: (tf.Tensor,tf.Tensor,tf.Tensor)
    """
    assert targets.get_shape().ndims == 2
    targets_shape = tf.shape(targets)
    targets = tf.cast(targets, tf.int32)
    n_batch = targets_shape[0]
    n_time = targets_shape[1]
    with tf.control_dependencies(
        [
            # The check on the seq lens is important
            # because invalid seq lens might not directly lead to an error here
            # but it might just return an invalid FSA.
            # An invalid FSA can however later cause a crash in the FastBaumWelchOp.
            # <= (not ==): a static over-allocated targets buffer (tf_static_shapes)
            # is wider than the max len; the op handles shorter lens per seq anyway,
            # only lens beyond the buffer are dangerous. Same as the torch counterpart.
            tf_compat.v1.assert_less_equal(
                tf.reduce_max(seq_lens),
                n_time,
                data=["get_ctc_fsa_fast_bw seq_lens invalid", seq_lens, n_time, targets_shape],
                summarize=100,
            )
        ]
    ):
        if edges_bound is not None:
            seq_lens_i32 = tf.cast(seq_lens, tf.int32)
            edge_offsets = _ctc_fsa_edge_offsets(seq_lens_i32, n_time=n_time, edges_bound=edges_bound)
            # a too-small bound would silently drop the edges of the tail seqs
            with tf.control_dependencies(
                [
                    tf_compat.v1.assert_less_equal(
                        edge_offsets[-1],
                        tf.constant(edges_bound, dtype=tf.int32),
                        data=["get_ctc_fsa_fast_bw edges_bound too small", edge_offsets[-1], edges_bound],
                    )
                ]
            ):
                weights = tf.zeros((edges_bound,))
            maker = OpMaker(OpDescription.from_gen_base(native_op.GetCtcFsaFastBwPackedOp))
            op = maker.make_op()
            edges, start_end_states, weights = op(targets, seq_lens_i32, edge_offsets, blank_idx, weights, label_loop)
        else:
            n_edges = n_batch * (5 * (n_time - 1) + 10)  # see op documentation
            weights = tf.zeros((n_edges,))
            maker = OpMaker(OpDescription.from_gen_base(native_op.GetCtcFsaFastBwOp))
            op = maker.make_op()
            edges, start_end_states, weights = op(targets, seq_lens, blank_idx, weights, label_loop)
    return edges, weights, start_end_states


def _ctc_fsa_edge_offsets(seq_lens, *, n_time, edges_bound: Optional[int]):
    """
    :param tf.Tensor seq_lens: (batch,), the target lengths
    :param tf.Tensor|int n_time: the width of the targets buffer
    :param edges_bound: see :func:`get_ctc_fsa_fast_bw`, None for the rectangular edge layout
    :return: (batch+1,), int32, ascending: seq b owns the edges [offsets[b], offsets[b+1]) of the CTC automaton
        of :func:`get_ctc_fsa_fast_bw`, 5*len+5 of them in the packed layout (len 0 uses 2 of its 5),
        5*(n_time-1)+10 in the rectangular one. Same as the torch counterpart.
    :rtype: tf.Tensor
    """
    seq_lens = tf.cast(seq_lens, tf.int32)
    if edges_bound is None:
        return tf.range(tf.shape(seq_lens)[0] + 1, dtype=tf.int32) * (5 * (n_time - 1) + 10)
    return tf.concat([[0], tf.cumsum(seq_lens * 5 + 5)], axis=0)


def fast_baum_welch_staircase(am_scores, seq_lens, **opts):
    """
    :param tf.Tensor am_scores: (time, batch, dim), in -log space
    :param tf.Tensor seq_lens: (batch,) -> values in [1, ..., dim-1]
    :param opts: passed to :func:`Fsa.fast_bw_fsa_staircase`
    :return: (fwdbwd, obs_scores), fwdbwd is (time, batch, dim), obs_scores is (time, batch), in -log space
    :rtype: (tf.Tensor, tf.Tensor)
    """
    from returnn.tf.util.basic import sequence_mask_time_major

    edges, weights, start_end_states = tf_fast_bw_fsa_staircase(seq_lens, **opts)
    float_idx = sequence_mask_time_major(seq_lens)
    return fast_baum_welch(
        am_scores=am_scores, edges=edges, weights=weights, start_end_states=start_end_states, float_idx=float_idx
    )


def ctc_loss(
    *,
    logits,
    logits_seq_lens,
    logits_time_major,
    targets,
    targets_seq_lens,
    label_loop: Optional[bool] = None,
    ctc_merge_repeated: Optional[bool] = None,
    logits_normalize=True,
    grad_wrt_softmax_in=True,
    blank_index=-1,
    zero_infinity: Optional[bool] = None,
):
    """
    Similar to :func:`tf.nn.ctc_loss`.
    We use our :func:`fast_baum_welch`.
    Also see :class:`FastBaumWelchLoss`.

    :param tf.Tensor logits: (time,batch,dim) or (batch,time,dim). unnormalized (before softmax)
    :param tf.Tensor logits_seq_lens: shape (batch,) of int32|int64
    :param bool logits_time_major:
    :param tf.Tensor targets: batch-major, [batch,time]
    :param tf.Tensor targets_seq_lens: (batch,)
    :param label_loop:
    :param ctc_merge_repeated: alias for label_loop
    :param bool logits_normalize: apply log_softmax on logits (default).
      if False, you might also set grad_wrt_softmax_in=False
    :param bool grad_wrt_softmax_in: assume ``p(s|x) = softmax(logits)``, and define the gradient w.r.t. logits.
      This is ``p(s|x) - bw``, where ``bw`` is the Baum-Welch soft alignment.
      If logits are already normalized (e.g. we just use ``log p(s|x) = logits``),
      the error signal to logits should be ``-bw``.
    :param int blank_index: vocab index of the blank symbol
    :param zero_infinity: for sequences with no valid alignment, contribute 0 loss AND 0 gradient,
      like PyTorch ctc_loss(zero_infinity=True).
      Without it, such a sequence gets loss 0 (fast_baum_welch finds no path)
      but an error signal of softmax(logits), i.e. a full-magnitude gradient toward uniform.
      Default from the config option ``tf_native_ctc_zero_infinity``, else behavior version >= 30.
    :return: loss, shape (batch,)
    :rtype: tf.Tensor
    """
    if ctc_merge_repeated is not None:
        assert label_loop is None
        label_loop = ctc_merge_repeated
    if label_loop is None:
        label_loop = True
    assert logits.get_shape().ndims == 3 and logits.get_shape().dims[-1].value
    dim = logits.get_shape().dims[-1].value
    if not logits_time_major:
        logits = tf.transpose(logits, [1, 0, 2])  # (time,batch,dim)
    if logits_normalize:
        log_sm = tf.nn.log_softmax(logits)  # (time,batch,dim)
    else:
        log_sm = logits
    from returnn.tf.util.basic import sequence_mask_time_major, where_bc

    # maxlen from the logits, not from the lens: an over-allocated buffer (tf_static_shapes)
    # is wider than the longest seq, and a mask sized by the lens is then not broadcastable
    seq_mask = sequence_mask_time_major(logits_seq_lens, maxlen=tf.shape(logits)[0])  # (time,batch)

    if blank_index < 0:
        blank_index += dim
    assert 0 <= blank_index < dim
    edges, weights, start_end_states = get_ctc_fsa_fast_bw(
        targets=targets, seq_lens=targets_seq_lens, blank_idx=blank_index, label_loop=label_loop
    )
    fwdbwd, obs_scores = fast_baum_welch(
        am_scores=-log_sm, float_idx=seq_mask, edges=edges, weights=weights, start_end_states=start_end_states
    )
    loss = obs_scores[0]  # (batch,)
    n_batch = tf.shape(loss)[0]
    bw = tf.exp(-fwdbwd)  # (time,batch,dim)
    if grad_wrt_softmax_in:
        grad_x = tf.exp(log_sm) - bw  # (time,batch,dim)
    else:
        grad_x = -bw  # (time,batch,dim)
    grad_x = where_bc(seq_mask[:, :, None], grad_x, 0.0)
    if zero_infinity is None:
        zero_infinity = _ctc_zero_infinity_default()
    if zero_infinity:
        # No valid alignment -> no path -> bw == 0, so grad_x above is just softmax(logits):
        # a full-magnitude gradient toward uniform, on frames with no supervision.
        # The loss is already 0 here, so strictly only the gradient needs zeroing.
        valid = _ctc_seq_has_valid_path(
            targets=targets, targets_seq_lens=targets_seq_lens, logits_seq_lens=logits_seq_lens, label_loop=label_loop
        )
        grad_x = where_bc(valid[None, :, None], grad_x, 0.0)
        loss = tf.where(valid, loss, tf.zeros_like(loss))
    from returnn.tf.util.basic import custom_gradient

    loss = tf.reshape(loss, [1, n_batch, 1])  # (1,batch,1), such that we can broadcast to logits/grad_x
    loss = custom_gradient.generic_loss_and_error_signal(loss=loss, x=logits, grad_x=grad_x)
    loss = tf.reshape(loss, [n_batch])
    return loss


def make_fast_baum_welch_packed_op(**kwargs):
    """
    :param kwargs: passed on to OpMaker
    :return: op
    """
    maker = OpMaker(OpDescription.from_gen_base(native_op.FastBaumWelchPackedOp), **kwargs)
    return maker.make_op()


def fast_baum_welch_packed(
    am_scores, edges, weights, start_end_states, float_idx, seq_starts, edge_offsets, max_seq_states
):
    """
    Packed variant of :func:`fast_baum_welch`: the am scores are one flat buffer over all seqs.
    Every seq owns a contiguous slice of the automaton, its states from its start to its end state
    and its edges from ``edge_offsets``, as the CTC automata of :func:`get_ctc_fsa_fast_bw` do.

    :param tf.Tensor am_scores: (total_time, dim), in -log space, the seqs concatenated along time
    :param tf.Tensor edges: (4,num_edges), edges of the graph (from,to,emission_idx,sequence_idx)
    :param tf.Tensor weights: (num_edges,), weights of the edges
    :param tf.Tensor start_end_states: (2, batch), (start,end) state idx in the automaton
    :param tf.Tensor float_idx: (max_time, batch) -> 0 or 1, which also gives the recursion length
    :param tf.Tensor seq_starts: (batch,), int32, start offset of each seq in the total_time axis
    :param tf.Tensor edge_offsets: (batch+1,), ascending, seq b owns the edges [edge_offsets[b], edge_offsets[b+1])
    :param tf.Tensor|int max_seq_states: the maximum state count of one seq, it sizes the op's shared memory
    :return: (fwdbwd, obs_scores), fwdbwd is (total_time, dim), obs_scores is (max_time, batch)
    :rtype: (tf.Tensor, tf.Tensor)
    """
    op = make_fast_baum_welch_packed_op()
    float_idx = tf.cast(float_idx, tf.float32)
    fwdbwd, obs_scores = op(  # noqa
        am_scores,
        edges,
        weights,
        start_end_states,
        float_idx,
        tf.cast(seq_starts, tf.int32),
        tf.cast(edge_offsets, tf.int32),
        max_seq_states,
    )
    return fwdbwd, obs_scores


def make_fast_baum_welch_packed_gather_op(**kwargs):
    """
    :param kwargs: passed on to OpMaker
    :return: op
    """
    maker = OpMaker(OpDescription.from_gen_base(native_op.FastBaumWelchPackedGatherOp), **kwargs)
    return maker.make_op()


def fast_baum_welch_packed_gather(
    am_scores, edges, weights, start_end_states, float_idx, seq_starts, edge_offsets, max_seq_states, max_seq_edges
):
    """
    Like :func:`fast_baum_welch_packed`, via :class:`returnn.native_op.FastBaumWelchPackedGatherOp`:
    faster on the GPU, and the same obs scores in every run.
    The automaton of one seq must fit into the shared memory of a CUDA block
    (:func:`returnn.native_op.FastBaumWelchPackedGatherOp.fits_shared_mem`).

    :param tf.Tensor am_scores: (total_time, dim), in -log space, the seqs concatenated along time
    :param tf.Tensor edges: (4,num_edges), edges of the graph (from,to,emission_idx,sequence_idx)
    :param tf.Tensor weights: (num_edges,), weights of the edges
    :param tf.Tensor start_end_states: (2, batch), (start,end) state idx in the automaton
    :param tf.Tensor float_idx: (max_time, batch) -> 0 or 1, which also gives the recursion length
    :param tf.Tensor seq_starts: (batch,), int32, ascending, start offset of each seq in the total_time axis
    :param tf.Tensor edge_offsets: (batch+1,), ascending, seq b owns the edges [edge_offsets[b], edge_offsets[b+1])
    :param tf.Tensor|int max_seq_states: the maximum state count of one seq
    :param tf.Tensor|int max_seq_edges: the maximum edge count of one seq
    :return: (posteriors, obs_scores), posteriors is (total_time, dim), not in -log space,
        obs_scores is (max_time, batch), in -log space
    :rtype: (tf.Tensor, tf.Tensor)
    """
    op = make_fast_baum_welch_packed_gather_op()
    float_idx = tf.cast(float_idx, tf.float32)
    posteriors, obs_scores = op(  # noqa
        am_scores,
        edges,
        weights,
        start_end_states,
        float_idx,
        tf.cast(seq_starts, tf.int32),
        tf.cast(edge_offsets, tf.int32),
        max_seq_states,
        max_seq_edges,
    )
    return posteriors, obs_scores


def ctc_loss_packed(
    *,
    logits,
    seq_starts,
    logits_seq_lens,
    max_seq_len=None,
    targets,
    targets_seq_lens,
    label_loop: bool = True,
    logits_normalize: bool = True,
    blank_index: int = -1,
    edges_bound: Optional[int] = None,
    gather_kernels: Optional[bool] = None,
):
    """
    Packed variant of :func:`ctc_loss`: the logits are one flat buffer over all seqs, no padding.
    Seq b occupies ``[seq_starts[b], seq_starts[b] + logits_seq_lens[b])``;
    frames outside any seq are never read and get zero gradient.

    :param tf.Tensor logits: (total_time, dim), unnormalized (before softmax)
    :param tf.Tensor seq_starts: (batch,), int32, ascending
    :param tf.Tensor logits_seq_lens: (batch,)
    :param int|tf.Tensor|None max_seq_len: max of logits_seq_lens; pass it if known
    :param tf.Tensor targets: batch-major, (batch,target_time)
    :param tf.Tensor targets_seq_lens: (batch,)
    :param label_loop: True -> normal CTC; False -> RNA-like
    :param logits_normalize: apply log_softmax on the logits (default)
    :param blank_index: vocab index of the blank symbol
    :param edges_bound: packed FSA edge layout, see :func:`get_ctc_fsa_fast_bw`
    :param gather_kernels: use :class:`returnn.native_op.FastBaumWelchPackedGatherOp`,
        which is faster on the GPU and gives the same loss in every run.
        By default the config option ``tf_ctc_packed_gather_kernels``,
        which is on by default with behavior version 39.
        Its automaton of one seq must fit into the shared memory of a CUDA block, about 1100 labels;
        a wider targets buffer takes :class:`returnn.native_op.FastBaumWelchPackedOp`.
    :return: loss, shape (batch,)
    :rtype: tf.Tensor
    """
    from returnn.tf.util.basic import sequence_mask_time_major, where_bc

    assert logits.get_shape().ndims == 2 and logits.get_shape().dims[-1].value
    dim = logits.get_shape().dims[-1].value
    if blank_index < 0:
        blank_index += dim
    assert 0 <= blank_index < dim
    seq_starts = tf.cast(seq_starts, tf.int32)
    logits_seq_lens_i32 = tf.cast(logits_seq_lens, tf.int32)
    gather_op = native_op.FastBaumWelchPackedGatherOp
    if gather_kernels is None:
        gather_kernels = gather_op.enabled_by_config("tf_ctc_packed_gather_kernels")

    @tf.custom_gradient
    def _loss(logits_):
        log_sm = tf.nn.log_softmax(logits_) if logits_normalize else logits_  # (total,dim)
        edges, weights, start_end_states = get_ctc_fsa_fast_bw(
            targets=targets,
            seq_lens=targets_seq_lens,
            blank_idx=blank_index,
            label_loop=label_loop,
            edges_bound=edges_bound,
        )
        seq_mask = sequence_mask_time_major(logits_seq_lens_i32, maxlen=max_seq_len)  # (max_time,batch)
        # every seq owns a contiguous slice of the automaton (see construct_kernel), the op runs one seq per block,
        # with (2*len+3) states at most (2*n_tgt_time+3)
        n_tgt_time = targets.get_shape().dims[1].value
        if n_tgt_time is None:
            n_tgt_time = tf.shape(targets)[1]
        max_seq_states = 2 * n_tgt_time + 3
        max_seq_edges = 5 * n_tgt_time + 5
        opts = dict(
            am_scores=-log_sm,
            edges=edges,
            weights=weights,
            start_end_states=start_end_states,
            float_idx=seq_mask,
            seq_starts=seq_starts,
            edge_offsets=_ctc_fsa_edge_offsets(targets_seq_lens, n_time=n_tgt_time, edges_bound=edges_bound),
            max_seq_states=max_seq_states,
        )

        def _bw_scatter():
            fwdbwd, obs_scores_ = fast_baum_welch_packed(**opts)
            return tf.exp(-fwdbwd), obs_scores_

        def _bw_gather():
            return fast_baum_welch_packed_gather(max_seq_edges=max_seq_edges, **opts)

        # bw is the soft alignment, the posteriors, (total,dim)
        fits = gather_op.fits_shared_mem(max_seq_states=max_seq_states, max_seq_edges=max_seq_edges)
        if not gather_kernels or fits is False:
            bw, obs_scores = _bw_scatter()
        elif fits is True:
            bw, obs_scores = _bw_gather()
        else:
            bw, obs_scores = tf.cond(fits, _bw_gather, _bw_scatter)
        loss_ = obs_scores[0]  # (batch,)
        # per frame, the seq it belongs to, and whether it is content at all:
        # the gap frames of a packed layout are not covered by any seq
        total_time = tf.shape(logits_)[0]
        frame_idx = tf.range(total_time, dtype=tf.int32)  # (total,)
        seq_of_frame = tf.searchsorted(seq_starts, frame_idx, side="right") - 1  # (total,)
        seq_of_frame = tf.maximum(seq_of_frame, 0)
        offset_in_seq = frame_idx - tf.gather(seq_starts, seq_of_frame)
        is_content = tf.logical_and(
            offset_in_seq >= 0, offset_in_seq < tf.gather(logits_seq_lens_i32, seq_of_frame)
        )  # (total,)

        def grad(d_loss):
            """
            :param tf.Tensor d_loss: (batch,)
            :return: gradient w.r.t. the logits, (total,dim)
            """
            # p(s|x) - bw w.r.t. the raw logits, -bw if they are already normalized
            grad_x = (tf.exp(log_sm) - bw) if logits_normalize else -bw
            grad_x = where_bc(is_content[:, None], grad_x, 0.0)
            return grad_x * tf.gather(d_loss, seq_of_frame)[:, None]

        return loss_, grad

    return _loss(logits)


def fast_viterbi(*, am_scores, am_seq_len, edges, weights, start_end_states, mask_idx: int = 0):
    """
    :param tf.Tensor am_scores: (time, batch, dim), in +log space (unlike fast_baum_welch)
    :param tf.Tensor am_seq_len: (batch,), int32
    :param tf.Tensor edges: (4,num_edges), edges of the graph (from,to,emission_idx,sequence_idx)
    :param tf.Tensor weights: (num_edges,), weights of the edges (-log space, same as for fast_baum_welch)
    :param tf.Tensor start_end_states: (2, batch), (start,end) state idx in automaton.
        there is only one single automaton.
    :param mask_idx: vocab index used for masking (e.g. padding, or if not path was found)
    :return: (alignment, scores), alignment is (time, batch), scores is (batch,), in +log space
    :rtype: (tf.Tensor, tf.Tensor)
    """
    last_state_idx = tf.reduce_max(start_end_states[1])
    n_states = last_state_idx + 1
    maker = OpMaker(OpDescription.from_gen_base(native_op.FastViterbiOp))
    op = maker.make_op()
    alignment, scores = op(am_scores, am_seq_len, edges, weights, start_end_states, n_states, mask_idx)
    return alignment, scores


def _ctc_seq_has_valid_path(*, targets, targets_seq_lens, logits_seq_lens, label_loop: bool):
    """
    :param tf.Tensor targets: batch-major, [batch,time]
    :param tf.Tensor targets_seq_lens: (batch,)
    :param tf.Tensor logits_seq_lens: (batch,)
    :param label_loop: if set, repeated labels need a blank between them, costing an extra frame
    :return: (batch,) bool, whether any alignment exists at all
    :rtype: tf.Tensor
    """
    required_lens = targets_seq_lens
    if label_loop:
        targets_mask = tf.sequence_mask(targets_seq_lens, maxlen=tf.shape(targets)[1])
        adjacent_repeats = tf.logical_and(tf.equal(targets[:, 1:], targets[:, :-1]), targets_mask[:, 1:])
        required_lens += tf.reduce_sum(tf.cast(adjacent_repeats, targets_seq_lens.dtype), axis=1)
    return tf.greater_equal(logits_seq_lens, tf.cast(required_lens, logits_seq_lens.dtype))


def _ctc_zero_infinity_default() -> bool:
    """
    :return: default for :func:`ctc_loss` ``zero_infinity``
    """
    from returnn.config import get_global_config
    from returnn.util.basic import BehaviorVersion

    config = get_global_config(raise_exception=False)
    if config:
        if "tf_native_ctc_zero_infinity" in config.typed_dict:
            value = config.typed_dict["tf_native_ctc_zero_infinity"]
            assert value is None or isinstance(value, bool)
            if value is not None:
                return value
        elif "tf_native_ctc_zero_infinity" in config.dict:
            value = config.bool("tf_native_ctc_zero_infinity", None)
            if value is not None:
                return value
    return BehaviorVersion.get() >= 30


def ctc_loss_viterbi(
    *,
    logits,
    logits_seq_lens,
    logits_time_major,
    targets,
    targets_seq_lens,
    blank_index=-1,
    label_loop: bool = True,
    logits_normalize=True,
    grad_wrt_softmax_in=True,
    zero_infinity: Optional[bool] = None,
):
    """
    Similar to :func:`ctc_loss`.
    However, instead of using the full sum, we use the best path (i.e. Viterbi instead of Baum-Welch).
    We use our :func:`fast_viterbi`.

    :param tf.Tensor logits: (time,batch,dim) or (batch,time,dim). unnormalized (before softmax)
    :param tf.Tensor logits_seq_lens: shape (batch,) of int32|int64
    :param bool logits_time_major:
    :param tf.Tensor targets: batch-major, [batch,time]
    :param tf.Tensor targets_seq_lens: (batch,)
    :param int blank_index: vocab index of the blank symbol
    :param label_loop:
    :param bool logits_normalize: apply log_softmax on logits (default).
      The cross entropy below runs on the logits either way,
      which stays well defined when they are already normalized, as softmax(log p) == p.
    :param bool grad_wrt_softmax_in: assume ``p(s|x) = softmax(logits)``,
      and define the gradient w.r.t. logits, which is ``p(s|x) - onehot(alignment)``.
      If logits are already normalized (``log p(s|x) = logits``),
      the error signal to logits should be ``-onehot(alignment)``, so set this False.
      As in :func:`ctc_loss`, follow ``logits_normalize``.
    :param zero_infinity: for sequences with no valid alignment, contribute 0 loss AND 0 gradient,
      like PyTorch ctc_loss(zero_infinity=True).
      Without it, such a sequence gets loss inf, which poisons the batch loss,
      and :func:`fast_viterbi` fills its alignment with the mask index,
      so the cross entropy below trains toward that filler label.
      Default from the config option ``tf_native_ctc_zero_infinity``, else behavior version >= 30.
    :return: loss, shape (batch,)
    :rtype: tf.Tensor
    """
    assert logits.get_shape().ndims == 3 and logits.get_shape().dims[-1].value
    dim = logits.get_shape().dims[-1].value
    if not logits_time_major:
        logits = tf.transpose(logits, [1, 0, 2])  # (time,batch,dim)
    if logits_normalize:
        log_sm = tf.nn.log_softmax(logits)  # (time,batch,dim)
    else:
        log_sm = logits

    if blank_index < 0:
        blank_index += dim
    assert 0 <= blank_index < dim
    edges, weights, start_end_states = get_ctc_fsa_fast_bw(
        targets=targets, seq_lens=targets_seq_lens, blank_idx=blank_index, label_loop=label_loop
    )
    alignment, scores = fast_viterbi(
        am_scores=log_sm, am_seq_len=logits_seq_lens, edges=edges, weights=weights, start_end_states=start_end_states
    )
    loss = -scores

    if grad_wrt_softmax_in:
        # We make use of the original TF sparse CE function,
        # which also calculates the gradient, p - onehot(alignment).
        # The CE op works on the flat tensor, thus we first convert it here, to get the op directly.
        logits_flat = tf.reshape(logits, [-1, dim])
        alignment_flat = tf.reshape(alignment, tf.shape(logits_flat)[:-1])
        loss_ce = tf.nn.sparse_softmax_cross_entropy_with_logits(logits=logits_flat, labels=alignment_flat)
        assert loss_ce.op.type == "SparseSoftmaxCrossEntropyWithLogits"
        # See _SparseSoftmaxCrossEntropyWithLogitsGrad.
        from tensorflow.python.ops import array_ops

        ce_grad = array_ops.prevent_gradient(loss_ce.op.outputs[1], message="No second order grad for CE.")
        assert isinstance(ce_grad, tf.Tensor)
        ce_grad.set_shape(logits_flat.get_shape())  # (time*batch,dim)
        ce_grad = tf.reshape(ce_grad, tf.shape(logits))  # (time,batch,dim)
    else:
        # w.r.t. already normalized log probs the error signal is just -onehot(alignment),
        # so build it directly instead of subtracting p back off the CE gradient
        ce_grad = -tf.one_hot(alignment, depth=dim, dtype=logits.dtype)  # (time,batch,dim)
    from returnn.tf.util.basic import sequence_mask_time_major, where_bc

    seq_mask = sequence_mask_time_major(logits_seq_lens)  # (time,batch)
    seq_mask_bc_float = tf.cast(tf.expand_dims(seq_mask, 2), tf.float32)  # (time,batch,1)
    ce_grad *= seq_mask_bc_float

    if zero_infinity is None:
        zero_infinity = _ctc_zero_infinity_default()
    if zero_infinity:
        # No valid alignment -> fast_viterbi scores -inf and fills the alignment with its mask
        # index, so the CE above is a real gradient toward that filler label.
        # Both need zeroing: generic_loss_and_error_signal takes the gradient from grad_x,
        # so masking the loss alone would leave the gradient untouched.
        valid = _ctc_seq_has_valid_path(
            targets=targets, targets_seq_lens=targets_seq_lens, logits_seq_lens=logits_seq_lens, label_loop=label_loop
        )
        ce_grad = where_bc(valid[None, :, None], ce_grad, 0.0)
        loss = tf.where(valid, loss, tf.zeros_like(loss))

    from returnn.tf.util.basic import custom_gradient

    n_batch = tf.shape(loss)[0]
    loss = tf.reshape(loss, [1, n_batch, 1])  # (1,batch,1), such that we can broadcast to logits/ce_grad
    loss = custom_gradient.generic_loss_and_error_signal(loss=loss, x=logits, grad_x=ce_grad)
    loss = tf.reshape(loss, [n_batch])
    return loss


def edit_distance(a, a_len, b, b_len):
    """
    Wraps :class:`NativeOp.EditDistanceOp`.

    :param tf.Tensor a: (batch,time1), int32
    :param tf.Tensor a_len: (batch,), int32
    :param tf.Tensor b: (batch,time2), int32
    :param tf.Tensor b_len: (batch,), int32
    :return: (batch,) tensor, int32, un-normalized edit distance
    :rtype: tf.Tensor
    """
    maker = OpMaker(OpDescription.from_gen_base(native_op.EditDistanceOp))
    op = maker.make_op()
    return op(a, a_len, b, b_len)


def optimal_completion_edit_distance(a, a_len, b, b_len):
    """
    Wraps :class:`NativeOp.OptimalCompletionEditDistanceOp`.

    :param tf.Tensor a: (batch,time1), int32. prefix
    :param tf.Tensor a_len: (batch,), int32
    :param tf.Tensor b: (batch,time2), int32
    :param tf.Tensor b_len: (batch,), int32
    :return: (batch,) tensor, int32, un-normalized edit distance
    :rtype: tf.Tensor
    """
    maker = OpMaker(OpDescription.from_gen_base(native_op.OptimalCompletionEditDistanceOp))
    op = maker.make_op()
    return op(a, a_len, b, b_len)


def optimal_completion_edit_distance_per_successor(a, a_len, b, b_len, successors):
    """
    Wraps :class:`NativeOp.OptimalCompletionEditDistancePerSuccessorOp`.

    :param tf.Tensor a: (batch,time1), int32. prefix
    :param tf.Tensor a_len: (batch,), int32
    :param tf.Tensor b: (batch,time2), int32
    :param tf.Tensor b_len: (batch,), int32
    :param tf.Tensor|int successors: (n_labels,), int32. scalar means tf.range(successors)
    :return: (batch,n_labels) tensor, int32, un-normalized edit distance
    :rtype: tf.Tensor
    """
    if isinstance(successors, int):
        n_labels = successors
        successors = tf.range(n_labels, name="successors_range")
        successors.set_shape((n_labels,))
    assert isinstance(successors, tf.Tensor)
    successors.set_shape((None,))
    maker = OpMaker(OpDescription.from_gen_base(native_op.OptimalCompletionEditDistancePerSuccessorOp))
    op = maker.make_op()
    return op(a, a_len, b, b_len, successors)


def next_edit_distance_row(last_row, a, a_n, a_ended, b, b_len):
    """
    Wraps :class:`NativeOp.NextEditDistanceRowOp`.

    :param tf.Tensor last_row: 2d (batch,b_time + 1), int32. last edit distances
    :param tf.Tensor a: symbols. 1d (batch,), int32. current.
    :param tf.Tensor a_n: scalar or 1d (batch,), int32. current position
    :param tf.Tensor a_ended: 1d (batch,), int32 (casted from bool, because int32 easier to handle)
    :param tf.Tensor b: symbols. 2d (batch,b_time), int32
    :param tf.Tensor b_len: 1d (batch,), int32
    :return: 2d (batch,b_time + 1), int32, next (unnormalized) edit distance row
    :rtype: tf.Tensor
    """
    a_ended = tf.cast(a_ended, tf.int32)
    if a_n.shape.ndims == 0:
        a_n = tf.tile(tf.expand_dims(a_n, 0), tf.shape(a_ended))
    maker = OpMaker(OpDescription.from_gen_base(native_op.NextEditDistanceRowOp))
    op = maker.make_op()
    return op(last_row, a, a_n, a_ended, b, b_len)


def edit_distance_via_next_edit_distance_row(a, a_len, b, b_len, optimal_completion=False, full_row_output=False):
    """
    This is mostly for demonstration and debugging.
    Should be equivalent to :func:`edit_distance` or :func:`optimal_completion_edit_distance`
    (which should be much faster).

    :param tf.Tensor a: (batch,time1), int32
    :param tf.Tensor a_len: (batch,), int32
    :param tf.Tensor b: (batch,time2), int32
    :param tf.Tensor b_len: (batch,), int32
    :param bool optimal_completion: calc optimal completion edit distance instead
    :param bool full_row_output: outputs the full final row
    :return: (batch,) or (batch,time2+1) tensor, int32, un-normalized edit distance
    :rtype: tf.Tensor
    """
    from returnn.tf.util.basic import expand_dims_unbroadcast

    with tf.name_scope("edit_distance_via_next_edit_distance_row"):
        initial_row = expand_dims_unbroadcast(tf.range(tf.shape(b)[1] + 1), axis=0, dim=tf.shape(b)[0])  # (B,time2+1)

        def cond(i, last_row):
            """
            :param tf.Tensor i:
            :param tf.Tensor last_row:
            :rtype: tf.Tensor
            """
            # the tf.while_loop cond signature must mirror the body signature
            del last_row  # cond mirrors the body signature
            return tf.less(i, tf.shape(a)[1])

        def body(i, last_row):
            """
            :param tf.Tensor i:
            :param tf.Tensor last_row:
            :rtype: (tf.Tensor,tf.Tensor)
            """
            a_ended = tf.greater_equal(i, a_len)  # (B,)
            a_cur = a[:, i]  # (B,). would be more efficient via tf.TensorArray, but this is for demo only anyway
            next_row = next_edit_distance_row(a=a_cur, a_n=i, a_ended=a_ended, b=b, b_len=b_len, last_row=last_row)
            return i + 1, next_row

        _, final_row = tf.while_loop(body=body, cond=cond, loop_vars=(0, initial_row), back_prop=False)

        if full_row_output:
            assert not optimal_completion  # assert the default, this would not have an effect
            return final_row
        elif not optimal_completion:
            return final_row[:, -1]
        else:
            return tf.reduce_min(final_row, axis=1)


def next_edit_distance_reduce(last_row, a, a_n, a_ended, b, b_len, optimal_completion=False, a_blank_idx=None):
    """
    Wraps :class:`NativeOp.NextEditDistanceReduceOp`.

    :param tf.Tensor last_row: 2d (batch,b_time + 1), int32. last edit distances
    :param tf.Tensor a: symbols. 2d (batch|1,n_labels), int32. current.
    :param tf.Tensor a_n: scalar or 1d (batch,), int32. current position
    :param tf.Tensor a_ended: 1d (batch,), int32 (casted from bool, because int32 easier to handle)
    :param tf.Tensor b: symbols. 2d (batch,b_time), int32
    :param tf.Tensor b_len: 1d (batch,), int32
    :param tf.Tensor|int|None a_blank_idx: scalar, int32
    :param bool|tf.Tensor optimal_completion:
    :return: 2d (batch,n_labels), int32, next (unnormalized) (optimal completion) edit distance
    :rtype: tf.Tensor
    """
    optimal_completion = tf.cast(tf.convert_to_tensor(optimal_completion), tf.int32)
    a_ended = tf.cast(a_ended, tf.int32)
    if a_n.shape.ndims == 0:
        a_n = tf.tile(tf.expand_dims(a_n, 0), tf.shape(a_ended))
    if a_blank_idx is None:
        a_blank_idx = -1
    a_blank_idx = tf.cast(a_blank_idx, tf.int32)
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

    :param tf.Tensor a: (batch,time1), int32. prefix
    :param tf.Tensor a_len: (batch,), int32
    :param tf.Tensor b: (batch,time2), int32
    :param tf.Tensor b_len: (batch,), int32
    :param tf.Tensor|int successors: (n_labels,), int32. scalar means tf.range(successors)
    :return: (batch,n_labels) tensor, int32, un-normalized edit distance
    :rtype: tf.Tensor
    """
    if isinstance(successors, int):
        n_labels = successors
        successors = tf.expand_dims(tf.range(n_labels, name="successors_range"), axis=0)
        successors.set_shape((1, n_labels))
    assert isinstance(successors, tf.Tensor)
    successors.set_shape((None, None))
    last_row = edit_distance_via_next_edit_distance_row(a, a_len, b, b_len, full_row_output=True)
    return next_edit_distance_reduce(
        last_row,
        a=successors,
        a_n=tf.shape(a)[1],
        a_ended=tf.not_equal(tf.shape(a)[1], a_len),
        b=b,
        b_len=b_len,
        optimal_completion=True,
    )


def _debug_dumped_fast_baum_welch(prefix, postfix=".dump"):
    """
    If you uncomment the debug_print statements in FastBaumWelchOp, as well as dump_to_file inside debug_print,
    you will get some dump files in the current directory. These can be loaded here and evald again.

    :param str prefix: filename prefix, e.g. "ff_out_bw__FastBaumWelchOp_"
    :param str postfix: filename postfix
    :return: output from fast_baum_welch(), evald
    :rtype: (numpy.ndarray. numpy.ndarray)
    """
    with tf.Graph().as_default() as graph:
        with tf_compat.v1.Session(graph=graph) as session:
            arg_names = {
                "am_scores": None,
                "edges": None,
                "weights": None,
                "start_end_states": None,
                "float_idx": "index",
                # state_buffer dumps are ignored: the op allocates its scratch itself now
            }
            args = {}
            for name, file_postfix in list(arg_names.items()):
                if file_postfix is None:
                    file_postfix = name
                filename = prefix + file_postfix + postfix
                print("load", filename)
                args[name] = tf.constant(load_dump_file(filename))
            print("run...")
            out_list = fast_baum_welch(**args)
            return session.run(out_list)


def have_blocksparse_requirements():
    """
    :return: whether we can use the OpenAI blocksparse module
    :rtype: bool
    """
    if not tf_util.is_gpu_available():
        return False
    if not tf_util.OpCodeCompiler.cuda_available():
        return False
    min_compute_capability = tf_util.get_available_gpu_cuda_min_compute_capability()
    if min_compute_capability < 3.5:
        return False
    path = os.path.dirname(__file__) + "/extern/blocksparse/blocksparse"
    if not os.path.exists(path):  # not checked out?
        return False
    return True


def init_blocksparse(with_native_module=True):
    """
    :param bool with_native_module:
    """
    if with_native_module:
        assert tf_util.is_gpu_available(), "we currently need a GPU"
        assert tf_util.OpCodeCompiler.cuda_available(), "CUDA not available"
        min_compute_capability = tf_util.get_available_gpu_cuda_min_compute_capability()
        assert min_compute_capability and min_compute_capability >= 3.5, "we need at least compute capability 3.5"
    path = os.path.dirname(__file__) + "/extern/blocksparse"
    assert os.path.exists(path), "maybe submodule not checked out?"
    import sys

    if path not in sys.path:
        # At the beginning, to make sure we find it firs.t
        sys.path.insert(0, path)
    # test it
    if with_native_module:
        # noinspection PyUnresolvedReferences,PyPackageRequirements
        from blocksparse import op_module

        op_module.get_module()


def demo():
    """
    Simple demo for testing the compilation.
    """
    print("TFNativeOp demo")
    tf_util.CudaEnv.verbose_find_cuda = True
    print("CUDA path: %s" % tf_util.CudaEnv.get_instance().cuda_path)
    op = make_op(native_op.LstmLowMem, compiler_opts={"static_version_name": "demo"})
    print(op)


if __name__ == "__main__":
    from returnn.util import better_exchook

    better_exchook.install()
    demo()
