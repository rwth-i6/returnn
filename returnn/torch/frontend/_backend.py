"""
Backend for exposing PyTorch-specific functionality.
"""

from __future__ import annotations
from typing import Optional, Union, Any, Sequence, Tuple, List, Dict, Generator
import contextlib
import torch
import numpy

from returnn.tensor import Tensor, Dim, single_step_dim
from returnn.util.basic import prod, get_global_inf_value

# noinspection PyProtectedMember
from returnn.frontend._backend import Backend
from returnn.frontend import RawTensorTypes
import returnn.frontend as rf

# noinspection PyProtectedMember
from returnn.frontend import _random_journal

# noinspection PyProtectedMember
from returnn.frontend import _utils

from . import raw_ops
from ..util import native_op
from ..util.assert_ import assert_

_TT = Tensor[torch.Tensor]


# Ignore this warning until we really expect that we implemented everything.
# noinspection PyAbstractClass
class TorchBackend(Backend[torch.Tensor]):
    """
    PyTorch backend
    """

    name = "torch"
    RawTensorType = torch.Tensor

    @staticmethod
    def executing_eagerly() -> bool:
        """
        :return: whether we are executing eagerly
        """
        return True

    @staticmethod
    def assert_(condition: Tensor, message: str, *, stop: bool = True):
        """assert"""
        assert condition.dims == (), "condition for assert must be a scalar"
        assert_(condition.raw_tensor, message, stop=stop)

    @staticmethod
    def set_random_seed(seed: int):
        """
        :param seed:
        """
        torch.random.manual_seed(seed)

    @staticmethod
    def get_random_state() -> Dict[str, bytes]:
        """
        :return: random state
        """
        res = {
            "cpu": torch.random.get_rng_state().detach().cpu().numpy().tobytes(),
        }
        cuda_states = [state.detach().cpu().numpy().tobytes() for state in torch.cuda.get_rng_state_all()]
        if len(cuda_states) == 1:
            res["cuda"] = cuda_states[0]
        elif len(cuda_states) > 1:
            for i, state in enumerate(cuda_states):
                res[f"cuda{i}"] = state
        return res

    @staticmethod
    def set_random_state(state: Dict[str, bytes]):
        """
        :param state: as returned by :func:`get_random_state`.
            This might not always be successful (e.g. different hardware, different backend version),
            so the calling code should always have called set_random_seed before to have the random generators
            in a reasonable fallback state.
        """
        if "cpu" in state:
            torch.random.set_rng_state(torch.from_numpy(numpy.frombuffer(state["cpu"], dtype="uint8")))
        for k, v in state.items():
            if k.startswith("cuda"):
                i = int(k[4:] or 0)  # "cuda" without index: a single device
                torch.cuda.set_rng_state(torch.from_numpy(numpy.frombuffer(v, dtype="uint8")), i)

    @staticmethod
    def raw_to_numpy(raw_tensor: torch.Tensor) -> numpy.ndarray:
        """
        :param raw_tensor:
        :return: numpy array with the same content
        """
        return raw_tensor.detach().cpu().numpy()

    # keep in sync with native implementation
    @staticmethod
    def get_dtype_name_raw(raw_tensor: torch.Tensor) -> str:
        """
        :return: dtype of raw tensor, as string
        """
        return str(raw_tensor.dtype).replace("torch.", "")

    @staticmethod
    def as_dtype_raw(dtype_name: str) -> torch.dtype:
        """
        :param dtype_name: e.g. "float32"
        :return: dtype object
        """
        dtype = getattr(torch, dtype_name)
        assert isinstance(dtype, torch.dtype)
        return dtype

    @staticmethod
    def get_ndim_raw(raw_tensor: torch.Tensor) -> int:
        """
        :return: ndim of raw tensor
        """
        return raw_tensor.dim()

    @staticmethod
    def get_shape_raw(raw_tensor: torch.Tensor) -> Tuple[int, ...]:
        """shape"""
        return tuple(raw_tensor.shape)

    @staticmethod
    def get_shape_tuple_raw(raw_tensor: torch.Tensor) -> Tuple[int, ...]:
        """
        :return: shape of raw tensor
        """
        return tuple(raw_tensor.shape)

    @staticmethod
    def get_known_shape_raw(raw_tensor: torch.Tensor) -> Tuple[Optional[int], ...]:
        """
        :return: shape of raw tensor; here for PyTorch the full shape is always known
        """
        return tuple(raw_tensor.size())

    @staticmethod
    def get_new_dim_raw(raw_tensor: torch.Tensor, axis: int, *, name: str) -> Dim:
        """
        :param raw_tensor:
        :param axis:
        :param name:
        :return: new Dim object
        """
        return Dim(int(raw_tensor.size(axis)), name=name)

    @staticmethod
    def get_device(x: Tensor[torch.Tensor]) -> Optional[str]:
        """device"""
        raw_tensor: Optional[torch.Tensor] = x.raw_tensor
        if raw_tensor is None:
            return None
        dev = raw_tensor.device
        # None for a bare device like "cuda" (the torch stub claims int, hence the annotation)
        index: Optional[int] = dev.index
        if index is None:
            return dev.type
        return f"{dev.type}:{index}"

    @staticmethod
    def copy_to_device(x: Tensor, device: Optional[str]) -> Tensor:
        """
        :param x:
        :param device:
        """
        if not device:
            return x
        x = x.copy()
        x.raw_tensor = x.raw_tensor.to(device)
        return x

    @staticmethod
    def expand_dims_raw(raw_tensor: torch.Tensor, axis: int) -> torch.Tensor:
        """
        :param raw_tensor:
        :param axis: e.g. 1
        :return: raw tensor with new axis
        """
        return raw_tensor.unsqueeze(axis)

    # keep in sync with native implementation
    @staticmethod
    def expand_raw(raw_tensor: torch.Tensor, axis: int, dim: Union[int, torch.Tensor]) -> torch.Tensor:
        """
        :param raw_tensor:
        :param axis: shape[axis] must be 1
        :param dim: the new dim for shape[axis]
        :return: shape[axis] expands to dim.
            in PyTorch or other frameworks which support custom strides,
            this is an efficient view and not a copy.
        """
        return raw_tensor.expand(*[-1 if i != axis else dim for i in range(raw_tensor.dim())])

    @staticmethod
    def copy(tensor: Tensor[torch.Tensor]) -> Tensor[torch.Tensor]:
        """copy"""
        out = tensor.copy_template()
        out.raw_tensor = tensor.raw_tensor.clone()
        return out

    @staticmethod
    def cast_raw(raw_tensor: torch.Tensor, dtype: str) -> torch.Tensor:
        """cast"""
        return raw_tensor.to(dtype=TorchBackend.as_dtype_raw(dtype))

    @staticmethod
    def set_requires_gradient(tensor: Tensor[torch.Tensor]):
        """set requires grad"""
        tensor.raw_tensor.requires_grad = True

    @staticmethod
    def gradient(y: Tensor, x: Tensor) -> Tensor:
        """gradient"""
        out = x.copy_template(name="gradient")
        out.raw_tensor = torch.autograd.grad(y.raw_tensor, x.raw_tensor, create_graph=True)[0]
        return out

    @staticmethod
    def stop_gradient(tensor: Tensor) -> Tensor:
        """stop grad"""
        out = tensor.copy()
        out.raw_tensor = out.raw_tensor.detach()
        return out

    @staticmethod
    def stop_gradient_scope() -> Any:
        """stop gradient scope"""
        return torch.no_grad()

    @staticmethod
    def scaled_gradient(tensor: Tensor, scale: Union[float, Tensor]) -> Tensor:
        """scaled gradient"""
        return TorchBackend.scaled_gradient_ext(tensor, scale=scale)

    @staticmethod
    def scaled_gradient_ext(
        x: Tensor,
        *,
        scale: Union[float, Tensor] = 1.0,
        shift: Optional[Union[float, Tensor]] = None,
        scale_shift_by_sum_over_axis: Optional[Dim] = None,
    ):
        """scaled gradient ext"""
        from returnn.torch.util.scaled_gradient import scaled_gradient_ext

        out = x.copy()
        out.raw_tensor = scaled_gradient_ext(
            out.raw_tensor,
            scale=scale.copy_compatible_to_dims_raw(x.dims) if isinstance(scale, Tensor) else scale,
            shift=shift.copy_compatible_to_dims_raw(x.dims) if isinstance(shift, Tensor) else shift,
            scale_shift_by_sum_over_axis=(
                x.get_axis_from_description(scale_shift_by_sum_over_axis, allow_int=False)
                if scale_shift_by_sum_over_axis is not None
                else None
            ),
        )
        return out

    @staticmethod
    def gradient_checkpoint_scope():
        """gradient checkpoint scope"""
        from returnn.torch.util.gradient_checkpoint import gradient_checkpoint_scope

        return gradient_checkpoint_scope()

    @staticmethod
    def merge_dims(
        source: Tensor,
        *,
        dims: Sequence[Dim],
        out_dim: Dim,
    ) -> Tensor:
        """
        Merges a list of axes into a single one. (Flatten the dims.)
        E.g. input is (batch, width, height, dim) and dims=(width,height), then we get (batch, width*height, dim).
        Or input is (batch, time, height, dim) and axes=(height,dim), then we get (batch, time, height*dim).

        :param source:
        :param dims:
        :param out_dim:
        :return: tensor
        """
        assert len(dims) >= 2
        first_axis = min([source.dims.index(d) for d in dims])
        pre_dims = source.dims[:first_axis]
        post_dims = [d for d in source.dims if d not in dims and d not in pre_dims]
        source = source.copy_transpose(tuple(pre_dims) + tuple(dims) + tuple(post_dims), allow_int=False)
        out = Tensor(
            "merge_dims",
            dims=pre_dims + (out_dim,) + tuple(post_dims),
            dtype=source.dtype,
            sparse_dim=source.sparse_dim,
        )
        # raw shape only (no get_dim_value() host sync); the product, not -1, which is ambiguous with an empty dim
        src_shape = source.raw_tensor.shape
        merged = 1
        for n in src_shape[len(pre_dims) : len(pre_dims) + len(dims)]:
            merged = merged * n
        out_shape = list(src_shape[: len(pre_dims)]) + [merged] + list(src_shape[len(pre_dims) + len(dims) :])
        out.raw_tensor = torch.reshape(source.raw_tensor, out_shape)
        if source.feature_dim is not None:
            if source.feature_dim in dims:
                out.feature_dim = out_dim
            else:
                out.feature_dim = source.feature_dim
        return out

    @staticmethod
    def split_dims(
        source: Tensor,
        *,
        axis: Dim,
        dims: Sequence[Dim],
        pad_to_multiples: Optional[bool] = None,
        pad_value: Union[None, int, float] = None,
    ) -> Tensor:
        """split dims"""
        assert pad_to_multiples in (None, False)  # not implemented
        axis_ = source.get_axis_from_description(axis)
        out_dims = source.dims[:axis_] + tuple(dims) + source.dims[axis_ + 1 :]
        # Build the reshape target from the source's (backed) raw shape for the unchanged axes,
        # plus the split dims' static sizes (-1 for a single unknown one) for the split axis.
        # This avoids a get_dim_value() host sync on any dynamic unchanged dim
        # (such a sync breaks CUDA-graph capture and forces a torch.compile graph break);
        # the unchanged sizes read off the raw shape are identical to get_dim_value().
        src_shape = source.raw_tensor.shape
        split_sizes = [d.dimension if d.dimension is not None else -1 for d in dims]
        if split_sizes.count(-1) > 1:
            # more than one unknown split size cannot be expressed with a single -1; use explicit values
            split_sizes = [d.get_dim_value() for d in dims]
        out_shape = list(src_shape[:axis_]) + split_sizes + list(src_shape[axis_ + 1 :])
        out_raw = torch.reshape(source.raw_tensor, out_shape)
        out = Tensor(
            "split_dims",
            dims=out_dims,
            dtype=source.dtype,
            sparse_dim=source.sparse_dim,
            raw_tensor=out_raw,
        )
        if source.feature_dim and source.feature_dim != axis:
            # preserve the feature dim if it was not the split axis (consistent to reshape and the TF layer)
            out.feature_dim = source.feature_dim
        return out

    @staticmethod
    def reshape(source: Tensor, in_dims: Sequence[Dim], out_dims: Sequence[Dim]) -> Tensor:
        """reshape"""
        in_dims_axes = [source.get_axis_from_description(d, allow_int=False) for d in in_dims]
        assert sorted(set(in_dims_axes)) == sorted(in_dims_axes), f"reshape {source}: invalid in_dims {in_dims}"
        insert_axis = min(in_dims_axes)
        dims = list(source.dim_tags)
        permute = list(range(source.batch_ndim))
        for axis in sorted(set(in_dims_axes), reverse=True):
            dims.pop(axis)
            permute.pop(axis)
        permute = permute[:insert_axis] + in_dims_axes + permute[insert_axis:]
        source = source.copy_transpose(permute)
        dims = dims[:insert_axis] + list(out_dims) + dims[insert_axis:]
        out = Tensor("reshape", dims=dims, dtype=source.dtype, sparse_dim=source.sparse_dim)
        if source.feature_dim and source.feature_dim not in in_dims:
            out.feature_dim = source.feature_dim
        out.raw_tensor = torch.reshape(source.placeholder, [d.get_dim_value() for d in dims])
        return out

    @staticmethod
    def split(source: Tensor, *, axis: Dim, out_dims: Sequence[Dim]) -> Tuple[Tensor, ...]:
        """split"""
        src_axis_int = source.get_axis_from_description(axis)
        out_raw_list = torch.split(
            source.raw_tensor,
            split_size_or_sections=[d.get_dim_value() for d in out_dims],
            dim=src_axis_int,
        )
        out_tuple = tuple(
            source.copy_template_replace_dim_tag(axis=src_axis_int, new_dim_tag=dim, name=f"split{i}")
            for i, dim in enumerate(out_dims)
        )
        for i, out in enumerate(out_tuple):
            out.raw_tensor = out_raw_list[i]
        return out_tuple

    @staticmethod
    def expand_dim(source: Tensor, dim: Dim) -> Tensor:
        """expand dim"""
        assert dim not in source.dims
        # Some heuristic where to put the new dim.
        axis = len(source.dims)  # default: at the end
        if dim.is_static():
            if source.have_feature_axis():
                axis = source.feature_dim_axis
        if dim.is_dynamic():
            for i, d in reversed(list(enumerate(source.dims))):
                assert isinstance(d, Dim)
                if d.is_dynamic():
                    axis = i + 1
                    break
        new_dim_tags = list(source.dims)
        new_dim_tags.insert(axis, dim)
        out = source.copy_template_new_dim_tags(new_dim_tags)
        if source.feature_dim:
            out.feature_dim = source.feature_dim
        out_raw = torch.unsqueeze(source.raw_tensor, axis)
        if dim.is_dynamic() or dim.dimension != 1:
            # expand creates a non-contiguous view (stride=0) instead of a full copy via tile.
            out_raw = out_raw.expand([dim.get_dim_value() if d == dim else -1 for d in out.dims])
        out.raw_tensor = out_raw
        return out

    @staticmethod
    def squeeze(source: Tensor, axis: Dim) -> Tensor:
        """squeeze"""
        axis = source.get_axis_from_description(axis)
        out = source.copy_template_excluding_axis(axis)
        out.raw_tensor = torch.squeeze(source.raw_tensor, axis)
        return out

    @staticmethod
    def concat(
        *sources: Tuple[Tensor, Dim],
        allow_broadcast: bool = False,
        out_dim: Dim,
    ) -> Tensor:
        """concat"""
        axis = sources[0][0].get_axis_from_description(sources[0][1])
        other_dims = list(sources[0][0].dims)
        other_dims.remove(sources[0][1])
        need_broadcast = False
        if allow_broadcast:
            for source, dim in sources[1:]:
                assert dim in source.dims
                if set(source.dims) - {dim} != set(other_dims):
                    need_broadcast = True
                for dim_ in source.dims:
                    if dim_ == dim:
                        continue
                    if dim_ not in other_dims:
                        other_dims.append(dim_)
        sources_raw = []
        if allow_broadcast and need_broadcast:
            for source, dim in sources:
                # Maybe extend dims, and also transpose in the right dim order.
                templ = Tensor(
                    source.name,
                    dims=other_dims[:axis] + [dim] + other_dims[axis:],
                    dtype=source.dtype,
                    sparse_dim=source.sparse_dim,
                )
                source_ = source.copy_compatible_to(templ, unbroadcast=True)
                sources_raw.append(source_.raw_tensor)
        else:  # not allow_broadcast
            for source, dim in sources:
                templ_dims = other_dims[:axis] + [dim] + other_dims[axis:]
                assert set(templ_dims) == set(source.dims), (
                    f"concat {source} {dim} not allowed with allow_broadcast=False"
                )
                source_ = source.copy_transpose(templ_dims)
                sources_raw.append(source_.raw_tensor)
        out_raw = torch.cat([s for s in sources_raw], dim=axis)
        out = Tensor(
            "concat",
            dims=other_dims[:axis] + [out_dim] + other_dims[axis:],
            dtype=TorchBackend.get_dtype_name_raw(out_raw),
            sparse_dim=sources[0][0].sparse_dim,
            raw_tensor=out_raw,
        )
        if sources[0][0].feature_dim and sources[0][0].feature_dim != sources[0][1]:
            out.feature_dim = sources[0][0].feature_dim
        return out

    @staticmethod
    def pad(
        source: Tensor,
        *,
        axes: Sequence[Dim],
        padding: Sequence[Tuple[Union[Dim, int, Tensor], Union[Dim, int, Tensor]]],
        out_dims: Sequence[Dim],
        handle_dynamic_dims: bool,
        mode: str = "constant",
        value: Optional[Union[rf.RawTensorTypes, Tensor]] = None,
    ) -> Tensor:
        """pad"""
        assert len(out_dims) == len(axes) == len(padding)
        remaining_dims = set(axes)
        raw_pad = []
        for dim in reversed(source.dims):
            if dim not in remaining_dims:
                raw_pad += [0, 0]
                continue
            remaining_dims.remove(dim)
            left, right = padding[axes.index(dim)]
            if isinstance(left, Dim):
                if handle_dynamic_dims:
                    assert not left.need_masking(), f"pad: left {left} needs masking, not supported currently"
                left_ = left.get_dim_value()
            elif isinstance(left, Tensor):
                if handle_dynamic_dims:
                    assert not left.dims, f"pad: left {left} needs masking, not supported currently"
                left_ = torch.max(left.raw_tensor)
            elif isinstance(left, int):
                left_ = left
            else:
                raise TypeError(f"pad: invalid left {left!r}")
            if isinstance(right, Dim):
                right_ = right.get_dim_value()
            elif isinstance(right, Tensor):
                right_ = torch.max(right.raw_tensor)
            elif isinstance(right, int):
                right_ = right
            else:
                raise TypeError(f"pad: invalid right {right!r}")
            raw_pad += [left_, right_]
            if not remaining_dims:
                break
        # Use torch.nn.functional.pad if possible. It's possible for scalar `value` (or None).
        if (isinstance(value, Tensor) and value.dims == ()) or (not isinstance(value, Tensor)):
            if isinstance(value, Tensor):
                assert value.dims == ()
                value = value.raw_tensor
            out = source.copy_template_new_dim_tags(
                [out_dims[axes.index(dim)] if dim in axes else dim for dim in source.dim_tags], keep_special_axes=True
            )
            out.raw_tensor = torch.nn.functional.pad(source.raw_tensor, pad=raw_pad, mode=mode, value=value)
        else:  # Fallback to concat.
            assert isinstance(value, Tensor) and value.dims  # non-scalar
            assert all(dim in source.dims and dim not in axes for dim in value.dims)
            assert len(axes) == 1  # not implemented otherwise currently...
            pad_left, pad_right = padding[0]
            pad_left = pad_left if isinstance(pad_left, Dim) else Dim(pad_left, name="pad_left")
            pad_right = pad_right if isinstance(pad_right, Dim) else Dim(pad_right, name="pad_right")
            out = TorchBackend.concat(
                *(
                    ([(rf.expand_dim(value, pad_left), pad_left)] if pad_left.dimension else [])
                    + ([(source, axes[0])])
                    + ([(rf.expand_dim(value, pad_right), pad_right)] if pad_right.dimension else [])
                ),
                allow_broadcast=True,
                out_dim=out_dims[0],
            )
        if any(dim.need_masking() for dim in out_dims) and handle_dynamic_dims:
            if all(right == 0 for right in raw_pad[1::2]) and mode != "circular":
                pass  # no masking needed
            else:
                if mode != "constant":
                    raise NotImplementedError(
                        f"pad: mode {mode} not implemented with dynamic dims and handle_dynamic_dims=True"
                    )
                for out_dim, middle, (left, right) in zip(out_dims, axes, padding):
                    if (
                        middle.need_masking()
                        or (isinstance(left, Dim) and left.need_masking())
                        or (isinstance(left, Tensor) and left.dims)
                    ):
                        if isinstance(left, Dim):
                            left = left.get_size_tensor(device=out.device)
                        assert isinstance(left, (int, Tensor))
                        if (
                            isinstance(right, Dim)
                            or (isinstance(right, int) and right > 0)
                            or isinstance(right, Tensor)
                        ):
                            mask = rf.compare_bc(
                                rf.range_over_dim(out_dim, device=out.device),
                                "<",
                                left + middle.get_size_tensor(device=out.device),
                            )
                            if isinstance(value, Tensor):
                                other = value.copy_compatible_to_dims_raw(out.dims)
                            elif value is None:
                                other = torch.zeros((), dtype=out.raw_tensor.dtype, device=out.raw_tensor.device)
                            elif torch.result_type(out.raw_tensor, value) != out.raw_tensor.dtype:
                                # E.g. a bool tensor with int scalar value would promote to int64.
                                other = torch.tensor(value, dtype=out.raw_tensor.dtype, device=out.raw_tensor.device)
                            else:
                                other = value
                            out.raw_tensor = torch.where(
                                mask.copy_compatible_to_dims_raw(out.dims), out.raw_tensor, other
                            )
        return out

    @staticmethod
    def slice_update(target: Tensor, value: Tensor, *, axis: Dim, start: Tensor) -> Tensor:
        """
        :param target: with ``axis``
        :param value: without ``axis``
        :param axis:
        :param start: index in ``axis``, scalar or with other dims of ``target``
        :return: ``target`` with ``value`` at ``start`` along ``axis``

        ``scatter_`` into the target's buffer, so the target itself is updated.
        Where autograd records the write, ``scatter`` writes into a copy instead.
        A ``start`` outside ``axis`` fails
        (CPU: error, CUDA: device-side assert, also under graph capture, without host sync),
        where the generic select would silently write nothing.
        """
        axis_int = target.dims.index(axis)
        other_dims = target.dims[:axis_int] + target.dims[axis_int + 1 :]
        shape = list(target.raw_tensor.shape)
        shape[axis_int] = 1
        index = start.copy_compatible_to_dims_raw(other_dims).unsqueeze(axis_int)
        index = index.to(device=target.raw_tensor.device, dtype=torch.int64).expand(shape)
        src = value.copy_compatible_to_dims_raw(other_dims).unsqueeze(axis_int).to(target.raw_tensor.dtype)
        src = src.expand(shape)
        if torch.is_grad_enabled() and (target.raw_tensor.requires_grad or src.requires_grad):
            out_raw = target.raw_tensor.scatter(axis_int, index, src)
        else:
            out_raw = target.raw_tensor.scatter_(axis_int, index, src)
        out = target.copy_template()
        out.raw_tensor = out_raw
        return out

    @staticmethod
    def stack(sources: Sequence[Tensor], *, out_dim: Dim) -> Tensor:
        """stack"""
        out_dims = (out_dim,) + sources[0].dims
        out = Tensor("stack", dims=out_dims, dtype=sources[0].dtype, sparse_dim=sources[0].sparse_dim)
        out.raw_tensor = torch.stack([s.copy_compatible_to_dims_raw(out_dims[1:]) for s in sources], dim=0)
        return out

    @staticmethod
    def unstack(source: Tensor, *, axis: Dim) -> Tuple[Tensor, ...]:
        """unstack via torch.unbind"""
        axis_int = source.dims.index(axis)
        template = source.copy_template_excluding_axis(axis_int)
        result = []
        for raw in torch.unbind(source.raw_tensor, dim=axis_int):
            out = template.copy_template()
            out.raw_tensor = raw
            result.append(out)
        return tuple(result)

    _ActivationFuncMapping = {"log_sigmoid": torch.nn.functional.logsigmoid}

    @staticmethod
    def activation_raw(raw_tensor: torch.Tensor, func: str) -> torch.Tensor:
        """
        :param raw_tensor:
        :param func: e.g. "tanh"
        :return: raw tensor after activation
        """
        assert func in Backend._AllowedActivationFuncs
        f = getattr(torch, func, None)
        if not f:
            f = getattr(torch.nn.functional, func, None)
            if not f:
                f = TorchBackend._ActivationFuncMapping.get(func)
                if not f:
                    raise ValueError(f"unknown activation function {func!r}")
        return f(raw_tensor)

    @staticmethod
    def softmax(tensor: Tensor, *, axis: Dim, use_mask: bool = True) -> Tensor:
        """
        :param tensor:
        :param axis:
        :param use_mask:
        :return: softmax over axis
        """
        out = tensor.copy_template("softmax")
        mask = None
        if use_mask and axis.need_masking():
            tensor = tensor.copy()
            mask = tensor.get_sequence_mask_broadcast(axis=axis)
            inf_value = get_global_inf_value()
            tensor.raw_tensor = torch.where(mask, tensor.raw_tensor, -inf_value)
        axis_int = tensor.dims.index(axis)
        any_valid = None
        if mask is not None and rf.is_static_traceable():
            # Bound-shape regime (e.g. torch_cuda_graph):
            # zero-length filler seqs have FULLY masked rows,
            # where the stable softmax would give NaN ((-inf)-(-inf)),
            # poisoning anything that touches those rows. Define those rows as 0 instead.
            # The 0 energies are substituted BEFORE the softmax (finite uniform row),
            # so not even the softmax backward sees NaN
            # (its grads for those rows are select-masked to 0 by the wheres either way).
            any_valid = mask.any(dim=axis_int, keepdim=True)
            tensor.raw_tensor = torch.where(any_valid, tensor.raw_tensor, torch.zeros_like(tensor.raw_tensor))
        out_raw = torch.softmax(tensor.raw_tensor, dim=axis_int)
        if any_valid is not None:
            out_raw = torch.where(any_valid, out_raw, torch.zeros_like(out_raw))
        out.dtype = TorchBackend.get_dtype_name_raw(out_raw)
        out.raw_tensor = out_raw
        return out

    @staticmethod
    def log_softmax(tensor: Tensor, *, axis: Dim, use_mask: bool = True) -> Tensor:
        """
        :param tensor:
        :param axis:
        :param use_mask:
        :return: log_softmax over axis
        """
        out = tensor.copy_template("log_softmax")
        mask = None
        if use_mask and axis.need_masking():
            tensor = tensor.copy()
            mask = tensor.get_sequence_mask_broadcast(axis=axis)
            inf_value = get_global_inf_value()
            tensor.raw_tensor = torch.where(mask, tensor.raw_tensor, -inf_value)
        axis_int = tensor.dims.index(axis)
        any_valid = None
        if mask is not None and rf.is_static_traceable():
            # see softmax above: fully-masked rows (zero-length filler seqs) -> -inf, not NaN
            any_valid = mask.any(dim=axis_int, keepdim=True)
            tensor.raw_tensor = torch.where(any_valid, tensor.raw_tensor, torch.zeros_like(tensor.raw_tensor))
        out_raw = torch.log_softmax(tensor.raw_tensor, dim=axis_int)
        if any_valid is not None:
            out_raw = torch.where(any_valid, out_raw, torch.full_like(out_raw, -get_global_inf_value()))
        out.dtype = TorchBackend.get_dtype_name_raw(out_raw)
        out.raw_tensor = out_raw
        return out

    @staticmethod
    def should_pickle_tensor(raw_tensor: torch.Tensor) -> bool:
        """
        Only cpu tensors: an accelerator tensor in a pickle materializes a full
        CUDA context wherever it is loaded (e.g. every spawned dataset worker),
        and the values are per-step state that never belongs in a pickle.
        Dropped raws arrive as None (template), failing visibly if values were expected.
        """
        return raw_tensor.device.type == "cpu"

    @staticmethod
    def softmax_cross_entropy_with_logits(*, logits: Tensor, targets: Tensor, axis: Dim):
        """
        Efficient cross entropy. For PyTorch this is actually the default cross entropy function.
        (torch.nn.functional.cross_entropy)

        :param logits: target estimates given as inputs to softmax (i.e. unnormalized)
        :param targets: probabilities, i.e. normalized, can also be sparse
        :param axis: class labels dim over which softmax is computed
        :return: cross entropy (same Dims as 'logits' but without 'axis')
        """
        assert axis in logits.dims, "Specified axis not present in logits."

        if axis == targets.sparse_dim:
            assert logits.dims_set - {axis} == targets.dims_set, (
                "logits Dims and target Dims have to match (except for implicit sparse_dim)."
            )

            logits_dim_order = list(targets.dims)
            if len(logits_dim_order) > 0:
                # PyTorch's cross_entropy expects class probabilities over second axis.
                logits_dim_order.insert(1, axis)
            else:
                logits_dim_order = [axis]

            if targets.dtype != "int64":
                targets = targets.copy()
                targets.dtype = "int64"
                targets.raw_tensor = targets.raw_tensor.long()

        else:
            assert not targets.sparse_dim, (
                "We expect that cross entropy would always be calculated along the sparse dim, if there is one."
            )
            assert logits.dims_set == targets.dims_set, "logits Dims and target Dims have to match."
            assert axis in targets.dims, "Specified axis not present in targets."

            if len(targets.dims) > 1:
                # PyTorch's cross_entropy expects class probabilities over second axis.
                targets = targets.copy_move_axis(targets.dims.index(axis), 1)

            logits_dim_order = targets.dims

        # We need same order of axes as in target.
        logits = logits.copy_transpose(logits_dim_order)

        raw_cross_entropy = torch.nn.functional.cross_entropy(
            input=logits.raw_tensor, target=targets.raw_tensor, reduction="none"
        )

        out_dims = list(logits.dims)
        out_dims.remove(axis)

        cross_entropy = Tensor(
            name="cross_entropy",
            dims=out_dims,
            raw_tensor=raw_cross_entropy,
            # take the dtype from the raw result:
            # under autocast, F.cross_entropy computes in float32 even for bf16 logits
            dtype=TorchBackend.get_dtype_name_raw(raw_cross_entropy),
        )

        return cross_entropy

    @staticmethod
    def ctc_loss_packed_raw(**kwargs):
        """CTC loss on a packed logits buffer, see :func:`Backend.ctc_loss_packed_raw`"""
        from returnn.torch.util import native_op

        return native_op.ctc_loss_packed(**kwargs)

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
        """CTC"""
        assert targets.sparse_dim and targets.sparse_dim.dimension <= logits.feature_dim.dimension
        # PyTorch expects the logits to be of shape (T, B, C) where T is the input spatial dim.
        batch_dims = logits.remaining_dims((input_spatial_dim, logits.feature_dim))
        batch_dims_targets = targets.remaining_dims(targets_spatial_dim)
        if set(batch_dims) != set(batch_dims_targets):
            # Need to broadcast.
            logits = rf.expand_dims(logits, [d for d in batch_dims_targets if d not in batch_dims])
            targets = rf.expand_dims(targets, [d for d in batch_dims if d not in batch_dims_targets])
            batch_dims = logits.remaining_dims((input_spatial_dim, logits.feature_dim))
        batch_shape = [d.get_dim_value() for d in batch_dims]
        batch_n_elems = prod(batch_shape)
        logits = logits.copy_transpose([input_spatial_dim] + batch_dims + [logits.feature_dim])
        logits_raw: torch.Tensor = logits.raw_tensor
        input_lengths: torch.Tensor = input_spatial_dim.dyn_size_ext.copy_compatible_to_dims_raw(batch_dims)
        if input_lengths.numel() != batch_n_elems:
            input_lengths = input_lengths.expand(batch_shape)
        logits_raw_shape = logits_raw.shape  # [T, B..., C]
        if len(batch_dims) != 1:
            logits_raw = torch.reshape(
                logits_raw, logits_raw.shape[:1] + (batch_n_elems,) + logits_raw.shape[-1:]
            )  # [T, B', C]
            input_lengths = torch.reshape(input_lengths, (batch_n_elems,))  # [B']
        if logits_normalized:
            log_probs = logits_raw
        else:
            log_probs = torch.nn.functional.log_softmax(logits_raw, dim=-1)
        # PyTorch expects the targets to be of shape (B, S) where S is the targets spatial dim.
        targets_raw = targets.copy_compatible_to_dims_raw(batch_dims + [targets_spatial_dim])  # [B..., S]
        targets_raw_shape = batch_shape + [targets_spatial_dim.get_dim_value()]
        if targets_raw.numel() != prod(targets_raw_shape):
            targets_raw = targets_raw.expand(targets_raw_shape)
        targets_lengths = targets_spatial_dim.dyn_size_ext.copy_compatible_to_dims_raw(batch_dims)
        if targets_lengths.numel() != batch_n_elems:
            targets_lengths = targets_lengths.expand(batch_shape)
        if len(batch_dims) != 1:
            targets_raw = torch.reshape(targets_raw, (batch_n_elems, targets_raw.shape[-1]))  # [B', S]
            targets_lengths = torch.reshape(targets_lengths, (batch_n_elems,))  # [B']
        if use_native_op is None:
            if max_approx or not label_loop:
                use_native_op = True
            else:
                # This was the current default.
                # We might change the default in the future, maybe via new behavior version.
                use_native_op = False
        if use_native_op:
            loss_raw = native_op.ctc_loss(
                logits=log_probs,
                logits_normalize=False,
                logits_seq_lens=input_lengths,
                logits_time_major=True,
                targets=targets_raw,
                targets_seq_lens=targets_lengths,
                blank_index=blank_index,
                max_approx=max_approx,
                label_loop=label_loop,
            )
        else:  # not native_op
            if max_approx:
                raise NotImplementedError("ctc_loss: max_approx not implemented for PyTorch")
            if not label_loop:
                raise NotImplementedError("ctc_loss: label_loop=False not implemented for PyTorch")
            if log_probs.dtype == torch.bfloat16:
                # Currently (PyTorch 2.5), ctc_loss does not support bfloat16.
                log_probs = log_probs.to(torch.float32)
            loss_raw = torch.nn.functional.ctc_loss(
                log_probs=log_probs,
                targets=targets_raw,
                input_lengths=input_lengths,
                target_lengths=targets_lengths,
                blank=blank_index,
                zero_infinity=True,
                reduction="none",
            )
        if len(batch_dims) != 1:
            loss_raw = torch.reshape(loss_raw, logits_raw_shape[1:-1])
        loss = Tensor(
            name="ctc_loss",
            dims=batch_dims,
            raw_tensor=loss_raw,
            dtype=TorchBackend.get_dtype_name_raw(loss_raw),
        )
        return loss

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
        """CTC best path"""
        assert targets.sparse_dim and targets.sparse_dim.dimension <= logits.feature_dim.dimension
        # PyTorch expects the logits to be of shape (T, B, C) where T is the input spatial dim.
        batch_dims = logits.remaining_dims((input_spatial_dim, logits.feature_dim))
        batch_dims_targets = targets.remaining_dims(targets_spatial_dim)
        if set(batch_dims) != set(batch_dims_targets):
            # Need to broadcast.
            logits = rf.expand_dims(logits, [d for d in batch_dims_targets if d not in batch_dims])
            targets = rf.expand_dims(targets, [d for d in batch_dims if d not in batch_dims_targets])
            batch_dims = logits.remaining_dims((input_spatial_dim, logits.feature_dim))
        batch_shape = [d.get_dim_value() for d in batch_dims]
        batch_n_elems = prod(batch_shape)
        logits = logits.copy_transpose([input_spatial_dim] + batch_dims + [logits.feature_dim])
        logits_raw: torch.Tensor = logits.raw_tensor
        input_lengths: torch.Tensor = input_spatial_dim.dyn_size_ext.copy_compatible_to_dims_raw(batch_dims)
        if input_lengths.numel() != batch_n_elems:
            input_lengths = input_lengths.expand(batch_shape)
        if len(batch_dims) != 1:
            logits_raw = torch.reshape(
                logits_raw, logits_raw.shape[:1] + (batch_n_elems,) + logits_raw.shape[-1:]
            )  # [T, B', C]
            input_lengths = torch.reshape(input_lengths, (batch_n_elems,))  # [B']
        if logits_normalized:
            log_probs = logits_raw
        else:
            log_probs = torch.nn.functional.log_softmax(logits_raw, dim=-1)
        # PyTorch expects the targets to be of shape (B, S) where S is the targets spatial dim.
        targets_raw = targets.copy_compatible_to_dims_raw(batch_dims + [targets_spatial_dim])  # [B..., S]
        targets_raw_shape = batch_shape + [targets_spatial_dim.get_dim_value()]
        if targets_raw.numel() != prod(targets_raw_shape):
            targets_raw = targets_raw.expand(targets_raw_shape)
        targets_lengths = targets_spatial_dim.dyn_size_ext.copy_compatible_to_dims_raw(batch_dims)
        if targets_lengths.numel() != batch_n_elems:
            targets_lengths = targets_lengths.expand(batch_shape)
        if len(batch_dims) != 1:
            targets_raw = torch.reshape(targets_raw, (batch_n_elems, targets_raw.shape[-1]))  # [B', S]
            targets_lengths = torch.reshape(targets_lengths, (batch_n_elems,))  # [B']
        alignment_raw = native_op.ctc_best_path(
            logits=log_probs,
            logits_normalize=True,
            logits_seq_lens=input_lengths,
            logits_time_major=True,
            targets=targets_raw,
            targets_seq_lens=targets_lengths,
            blank_index=blank_index,
            label_loop=label_loop,
        )  # (time,batch)
        if len(batch_dims) != 1:
            alignment_raw = torch.reshape(alignment_raw, log_probs.shape[:-1])
        alignment = Tensor(
            name="ctc_best_path",
            dims=[input_spatial_dim] + batch_dims,
            sparse_dim=logits.feature_dim,
            raw_tensor=alignment_raw,
            dtype=TorchBackend.get_dtype_name_raw(alignment_raw),
        )
        return alignment

    @staticmethod
    def ctc_best_path_packed_raw(**kwargs):
        """CTC best path on a packed logits buffer, see :func:`Backend.ctc_best_path_packed_raw`"""
        from returnn.torch.util import native_op

        return native_op.ctc_best_path_packed(**kwargs)

    @staticmethod
    def have_edit_distance() -> bool:
        """whether edit distance is available"""
        return True

    @staticmethod
    def edit_distance(a: Tensor, a_spatial_dim: Dim, b: Tensor, b_spatial_dim: Dim) -> Tensor:
        """edit distance"""
        a_batch_dims = a.remaining_dims(a_spatial_dim)
        b_batch_dims = b.remaining_dims(b_spatial_dim)
        batch_dims = a_batch_dims + [d for d in b_batch_dims if d not in a_batch_dims]
        a_raw = a.copy_compatible_to_dims_raw(batch_dims + [a_spatial_dim], unbroadcast=True)
        b_raw = b.copy_compatible_to_dims_raw(batch_dims + [b_spatial_dim], unbroadcast=True)
        a_seq_len = a_spatial_dim.dyn_size_ext.copy_compatible_to_dims_raw(batch_dims, unbroadcast=True)
        b_seq_len = b_spatial_dim.dyn_size_ext.copy_compatible_to_dims_raw(batch_dims, unbroadcast=True)
        batch_shape = None
        if len(batch_dims) != 1:
            batch_shape = [d.get_dim_value() for d in batch_dims]
            batch_n_elems = prod(batch_shape)
            a_raw = torch.reshape(a_raw, (batch_n_elems, a_spatial_dim.get_dim_value()))
            b_raw = torch.reshape(b_raw, (batch_n_elems, b_spatial_dim.get_dim_value()))
            a_seq_len = torch.reshape(a_seq_len, (batch_n_elems,))
            b_seq_len = torch.reshape(b_seq_len, (batch_n_elems,))
        dist_raw = native_op.edit_distance(a_raw, a_seq_len, b_raw, b_seq_len)
        if len(batch_dims) != 1:
            dist_raw = torch.reshape(dist_raw, batch_shape)
        return rf.convert_to_tensor(dist_raw, name="edit_distance", dims=batch_dims)

    @staticmethod
    def create_parameter_raw(tensor: rf.Parameter, *, device: Optional[str] = None) -> torch.nn.Parameter:
        """
        :return: parameter
        """
        data = torch.zeros(
            [d.get_dim_value() for d in tensor.dims],
            dtype=TorchBackend.as_dtype_raw(tensor.dtype),
            device=device or rf.get_default_device(),
        )
        if tensor.dtype.startswith("int") or tensor.dtype == "bool":
            requires_grad = False
        else:
            requires_grad = True
        return torch.nn.Parameter(data, requires_grad=requires_grad)

    @staticmethod
    def set_parameter_initial_value(param: rf.Parameter, value: Union[None, Tensor, rf.RawTensorTypes]) -> None:
        """
        :param param: parameter
        :param value: initial value
        """
        if value is None:
            value = 0
        raw_param = param.raw_tensor
        assert isinstance(raw_param, torch.nn.Parameter)
        with torch.no_grad():
            if isinstance(value, Tensor):
                value_raw = value.copy_compatible_to_dims_raw(param.dims)
                raw_param.copy_(value_raw)
            elif isinstance(value, numpy.ndarray):
                raw_param.copy_(torch.from_numpy(value))
            else:
                raw_param.copy_(value)

    @staticmethod
    def set_parameter_trainable(param: rf.Parameter, trainable: bool) -> None:
        """set trainable"""
        raw_param = param.raw_tensor
        assert isinstance(raw_param, torch.nn.Parameter)
        raw_param.requires_grad = trainable

    @staticmethod
    def parameter_assign(param: rf.Parameter, value: Tensor, *, op: str = "assign") -> None:
        """param assign"""
        raw_param = param.raw_tensor
        if rf.is_static_traceable():
            # under tracing, this can be a functionalized substitute (a plain Tensor, not nn.Parameter):
            # make_fx/AOT with the params passed as function inputs
            assert isinstance(raw_param, torch.Tensor)
        else:
            assert isinstance(raw_param, torch.nn.Parameter)
        value_raw = value.copy_compatible_to_dims_raw(param.dims)
        with torch.no_grad():
            if op == "assign":
                raw_param.copy_(value_raw)
            elif op == "add":
                raw_param.add_(value_raw)
            else:
                raise ValueError(f"Parameter {param} assign: Unsupported op: {op}")

    @staticmethod
    def parameter_assign_key(
        param: rf.Parameter,
        key: rf.ItemKeyType,
        value: Tensor,
        *,
        op: str = "assign",
        axis: Optional[Union[Dim, Sequence[Dim]]] = None,
        key_dim: Optional[Union[Dim, Sequence[Dim]]] = None,
    ) -> None:
        """param assign"""
        raw_param = param.raw_tensor
        assert isinstance(raw_param, torch.nn.Parameter)
        key_raw, res_dims = _utils.strided_slice_raw_key(param, axis, key, key_dim)
        value_raw = value.copy_compatible_to_dims_raw(res_dims)
        with torch.no_grad():
            if op == "assign":
                raw_param[key_raw] = value_raw
            elif op == "add":
                raw_param[key_raw] += value_raw
            else:
                raise ValueError(f"Parameter {param} assign: Unsupported op: {op}")

    @staticmethod
    def parameter_move_to(param: rf.Parameter, *, device: Optional[str] = None, dtype: Optional[str] = None):
        """to"""
        pt_param: torch.nn.Parameter = param.raw_tensor
        device = torch.device(device) if device else None
        dtype = TorchBackend.as_dtype_raw(dtype) if dtype else None
        pt_param = pt_param.to(device, dtype)
        # See similar logic in torch.nn.Module._apply.
        pt_param = torch.nn.Parameter(pt_param, pt_param.requires_grad)
        param.raw_tensor = pt_param

    # keep in sync with native implementation
    @staticmethod
    def compare_raw(a: torch.Tensor, kind: str, b: torch.Tensor) -> torch.Tensor:
        """
        :param a:
        :param kind: "equal", "less", "less_equal", "greater", "greater_equal", "not_equal"
        :param b:
        :return: a `kind` b
        """
        assert a.dim() == b.dim() or a.dim() == 0 or b.dim() == 0
        if kind == "equal":
            kind = "eq"  # eq is different to equal; eq returns a torch Tensor
        op = getattr(torch, kind)  # e.g. torch.equal
        return op(a, b)

    # keep in sync with native implementation
    @staticmethod
    def combine_raw(a: torch.Tensor, kind: str, b: torch.Tensor) -> torch.Tensor:
        """
        :param a:
        :param kind: "add", "sub", "mul", "truediv", "floordiv", "mod", "pow",
            "maximum", "minimum", "logical_and", "logical_or", "squared_difference",
            "logaddexp"
        :param b:
        :return: a `kind` b
        """
        assert a.dim() == b.dim() or a.dim() == 0 or b.dim() == 0
        if kind == "squared_difference":
            return raw_ops.squared_difference(a, b)
        kind = {
            "truediv": "true_divide",
            "floordiv": "floor_divide",
            "mod": "remainder",
        }.get(kind, kind)
        op = getattr(torch, kind)  # e.g. torch.add
        return op(a, b)

    @staticmethod
    def reshape_raw(
        raw_tensor: torch.Tensor, shape: Union[Sequence[Union[int, torch.Tensor]], torch.Tensor]
    ) -> torch.Tensor:
        """
        :param raw_tensor:
        :param shape:
        :return: reshaped raw tensor; wraps torch.reshape
        """
        return torch.reshape(raw_tensor, shape)

    @classmethod
    def squeeze_raw(cls, raw_tensor: torch.Tensor, axes: Sequence[int]) -> torch.Tensor:
        """squeeze"""
        if len(axes) == 1:
            return raw_tensor.squeeze(dim=axes[0])
        elif len(axes) == 0:
            return raw_tensor
        else:
            return super().squeeze_raw(raw_tensor, axes=axes)

    @staticmethod
    def transpose_raw(raw_tensor: torch.Tensor, perm: Sequence[int]) -> torch.Tensor:
        """
        :param raw_tensor:
        :param perm: e.g. [0, 2, 1]
        :return: permuted (transposed) raw tensor; wraps torch.permute
        """
        if all([p == i for i, p in enumerate(perm)]):
            return raw_tensor
        return torch.permute(raw_tensor, tuple(perm))

    @staticmethod
    def convert_to_tensor(
        value: Union[Tensor, torch.Tensor, RawTensorTypes],
        *,
        dims: Sequence[Dim],
        dtype: str,
        sparse_dim: Optional[Dim] = None,
        feature_dim: Optional[Dim] = None,
        device: Optional[str] = None,
        name: Optional[str] = None,
    ) -> Tensor[torch.Tensor]:
        """convert to tensor"""
        if isinstance(value, Tensor):
            return value
        if isinstance(value, torch.Tensor):
            name = name or "raw_tensor"
        else:
            name = name or "const"
            # Host data (numpy array etc.) is REAL and trace-independent: create it OUTSIDE
            # every active python dispatch mode (fake AND functional), so a trace sees an
            # already-materialized real device tensor and bakes it as a graph CONSTANT.
            # Created INSIDE the modes it becomes a lifted input with a per-call H2D copy
            # in the compiled program -- a sync, illegal under CUDA-graph capture.
            # (Hit via the mel filterbank matrix with torch_cuda_graph warmup_steps 0, where
            # the trace is the very first execution; with a warmup the matrix was already in
            # the eager cache, which is why this never showed up before.)
            # Scalars are exempt: they are inlined into the graph anyway.
            from contextlib import nullcontext

            ctx = nullcontext()
            if not isinstance(value, (bool, int, float, complex, numpy.number)):
                try:
                    # noinspection PyProtectedMember
                    from torch.utils._python_dispatch import _disable_current_modes
                except ImportError:  # older torch: no python dispatch modes to disable
                    _disable_current_modes = None
                if _disable_current_modes is not None:
                    ctx = _disable_current_modes()

            with ctx:
                if isinstance(value, (bool, int, float, complex, numpy.number)):
                    # torch.full avoids a device sync.
                    # https://github.com/pytorch/pytorch/issues/120996#issuecomment-2319976284
                    value = torch.full(
                        (), value, dtype=TorchBackend.as_dtype_raw(dtype), device=device or rf.get_default_device()
                    )
                else:
                    value = torch.tensor(
                        value,
                        dtype=TorchBackend.as_dtype_raw(dtype),
                        device=device or rf.get_default_device(),
                    )
        assert isinstance(value, torch.Tensor)
        return Tensor(name, dims=dims, dtype=dtype, sparse_dim=sparse_dim, feature_dim=feature_dim, raw_tensor=value)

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
        """full"""
        del like  # plain storage, no layout to follow
        shape = [dim.get_dim_value() for dim in dims]
        if isinstance(fill_value, Tensor):
            fill_value = fill_value.raw_tensor
        if torch.onnx.is_in_onnx_export():
            # onnx::ConstantOfShape (via torch.full) must get shape as int64.
            # https://github.com/rwth-i6/returnn/issues/1333#issuecomment-1607236783
            shape = [dim.long() if isinstance(dim, torch.Tensor) else dim for dim in shape]
        raw_tensor = torch.full(
            shape, fill_value, dtype=TorchBackend.as_dtype_raw(dtype), device=device or rf.get_default_device()
        )
        return Tensor(
            "full", dims=dims, sparse_dim=sparse_dim, feature_dim=feature_dim, dtype=dtype, raw_tensor=raw_tensor
        )

    @staticmethod
    def gather(source: Tensor, *, indices: Union[Tensor, int], axis: Dim, clip_to_valid: bool = False) -> Tensor:
        """
        Gather.

        There are a few options in PyTorch, all having somewhat different semantics
        and different advantages or disadvantages and different limitations.

        - torch.gather, most generic
        - torch.index_select, similar as tf.gather, but does not support batch axes
        - Tensor.__getitem__
        - torch.embedding
        """
        axis_int = source.get_axis_from_description(axis, allow_int=False)
        if isinstance(indices, Tensor):
            indices: Tensor[torch.Tensor]
        elif isinstance(indices, int):
            if indices == 0 or not clip_to_valid:  # fast path (no clip needed)
                out = Tensor(
                    "gather",
                    dims=source.dims[:axis_int] + source.dims[axis_int + 1 :],
                    dtype=source.dtype,
                    sparse_dim=source.sparse_dim,
                )
                if source.feature_dim and source.feature_dim in out.dims:
                    out.feature_dim = source.feature_dim
                if axis_int == 0:
                    out.raw_tensor = source.raw_tensor[indices]
                else:
                    out.raw_tensor = source.raw_tensor[(slice(None),) * axis_int + (indices,)]
                return out
            indices = Tensor(
                "indices_int",
                dims=(),
                dtype=rf.get_default_array_index_dtype(),
                raw_tensor=torch.full(
                    (),
                    indices,
                    dtype=TorchBackend.as_dtype_raw(rf.get_default_array_index_dtype()),
                    device=source.raw_tensor.device,
                ),
            )
        else:
            raise TypeError(f"Unsupported type for indices: {type(indices)}")
        if clip_to_valid:
            if axis.dyn_size_ext is not None:
                indices = rf.clip_by_value(
                    indices,
                    0,
                    rf.relu(rf.cast(axis.get_dyn_size_ext_for_device(indices.device), indices.dtype) - 1),
                    allow_broadcast_all_sources=True,
                )
            else:
                indices = indices.copy()
                indices.raw_tensor = torch.clamp(indices.raw_tensor, 0, source.raw_tensor.shape[axis_int] - 1)
        index_own_dims = [dim for dim in indices.dims if dim not in source.dims or dim == axis]
        out = Tensor(
            "gather",
            dims=list(source.dims[:axis_int]) + index_own_dims + list(source.dims[axis_int + 1 :]),
            dtype=source.dtype,
            sparse_dim=source.sparse_dim,
        )
        if source.feature_dim and source.feature_dim in out.dims:
            out.feature_dim = source.feature_dim
        if indices.dims_set.intersection(source.dims_set - {axis}):
            # We cannot use index_select in this case. Need to fallback to gather.
            indices = indices.copy_compatible_to(out, check_dtype=False, check_sparse=False, unbroadcast=True)
            if len(index_own_dims) == 1:
                index_own_dims_flat = index_own_dims[0]  # good
            elif len(index_own_dims) == 0:
                index_own_dims_flat = Dim(1, name="dummy")
                indices = indices.copy_add_dim_by_tag(index_own_dims_flat, unbroadcast=True, axis=axis_int)
            else:
                indices, index_own_dims_flat = rf.merge_dims(indices, dims=index_own_dims)
            index_ext_dims = list(source.dims)
            index_ext_dims[axis_int] = index_own_dims_flat
            assert indices.dims == tuple(index_ext_dims)
            out_raw = torch.gather(
                source.raw_tensor,
                dim=axis_int,
                # torch.gather wants indices as int64, and the indices should be the same device as the source.
                index=indices.raw_tensor.type(torch.int64).to(source.raw_tensor.device),
            )
            if len(index_own_dims) == 1:
                pass  # nothing to do
            elif len(index_own_dims) == 0:
                out_raw = out_raw.squeeze(axis_int)
            else:
                out_raw = out_raw.reshape([d.get_dim_value() for d in out.dims])
            out.raw_tensor = out_raw
        elif axis_int == 0 and indices.batch_ndim == 0:
            # torch advanced indexing / index_select need int64 indices (torch < 2.0 rejects int32)
            out.raw_tensor = source.raw_tensor[indices.raw_tensor.type(torch.int64)]
        elif axis_int == 0 and source.batch_ndim == 2:
            # This is exactly what torch.embedding is intended for. Let's use that.
            out.raw_tensor = torch.embedding(source.raw_tensor, indices.raw_tensor.type(torch.int64))
        elif indices.batch_ndim <= 1:
            # Note: This also works when indices is on CPU and source is on GPU.
            out.raw_tensor = source.raw_tensor[(slice(None),) * axis_int + (indices.raw_tensor.type(torch.int64),)]
        else:
            out_raw = torch.index_select(
                source.raw_tensor, dim=axis_int, index=indices.raw_tensor.flatten().type(torch.int64)
            )
            out_shape = (
                source.raw_tensor.shape[:axis_int] + indices.raw_tensor.shape + source.raw_tensor.shape[axis_int + 1 :]
            )
            out.raw_tensor = out_raw.reshape(out_shape)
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
        Scatters into new zero-tensor.
        If entries in indices are duplicated, with mode="sum", the corresponding values in source will be added together
        (``scatter_add`` in PyTorch), otherwise min/max.
        (segment_sum can be implemented via this.)

        :param source: [batch_dims..., indices_dim(s)..., feature_dims...]
        :param indices: [batch_dims..., indices_dim(s)...] -> out_dim
        :param indices_dim:
        :param mode: "sum", "max", "min"
        :param fill_value:
        :param out_dim:
        :return: [batch_dims..., out_dim, feature_dims...]
        """
        if isinstance(indices_dim, Dim):
            indices_dim = [indices_dim]
        else:
            assert len(indices_dim) >= 1
            indices_dim = list(indices_dim)
        assert indices.dtype.startswith("int")
        if isinstance(out_dim, Dim):
            out_flat_dim = out_dim
            out_dim = [out_dim]
        elif len(out_dim) == 1:
            out_flat_dim = out_dim[0]
            out_dim = [out_flat_dim]
        else:
            assert len(out_dim) > 1
            out_flat_dim = out_dim[0]
            for dim in out_dim[1:]:
                out_flat_dim = out_flat_dim * dim
            out_dim = list(out_dim)
        batch_dims = indices.remaining_dims(indices_dim)
        feature_dims = source.remaining_dims(batch_dims + indices_dim)
        if len(indices_dim) > 1:
            indices, indices_flat_dim = rf.merge_dims(indices, dims=indices_dim)
            source, _ = rf.merge_dims(source, dims=indices_dim, out_dim=indices_flat_dim)
        else:
            indices_flat_dim = indices_dim[0]
        source = source.copy_transpose(batch_dims + [indices_flat_dim] + feature_dims)
        indices = indices.copy_compatible_to(
            # scatter_add_ does not support broadcasting, and expects indices and source to have the same number of dims
            source,
            unbroadcast=True,
            add_dims=True,
            check_sparse=False,
            check_dtype=False,
        )
        out_dims = batch_dims + [out_flat_dim] + feature_dims
        out_shape = [d.get_dim_value() for d in out_dims]
        if mode == "sum" and isinstance(fill_value, (int, float)) and fill_value == 0:
            out_raw = torch.zeros(out_shape, dtype=source.raw_tensor.dtype, device=source.raw_tensor.device)
            out_raw.scatter_add_(dim=len(batch_dims), index=indices.raw_tensor.to(torch.int64), src=source.raw_tensor)
        elif mode == "sum":
            out_raw = torch.full(out_shape, fill_value, dtype=source.raw_tensor.dtype, device=source.raw_tensor.device)
            out_raw.scatter_reduce_(
                dim=len(batch_dims),
                index=indices.raw_tensor.to(torch.int64),
                src=source.raw_tensor,
                reduce="sum",
                include_self=False,
            )
        elif mode in ("max", "min"):
            out_raw = torch.full(out_shape, fill_value, dtype=source.raw_tensor.dtype, device=source.raw_tensor.device)
            out_raw.scatter_reduce_(
                dim=len(batch_dims),
                index=indices.raw_tensor.to(torch.int64),
                src=source.raw_tensor,
                reduce="a" + mode,
                include_self=False,
            )
        else:
            raise ValueError(f"scatter: mode {mode!r} not supported")
        res = Tensor(
            "scatter",
            dims=out_dims,
            dtype=source.dtype,
            sparse_dim=source.sparse_dim,
            raw_tensor=out_raw,
        )
        if len(out_dim) > 1:
            res = rf.split_dims(res, axis=out_flat_dim, dims=out_dim)
        return res

    @staticmethod
    def slice(
        source: Tensor,
        *,
        axis: Dim,
        start: Optional[Union[int, Tensor]] = None,
        end: Optional[Union[int, Tensor]] = None,
        step: Optional[Union[int, Tensor]] = None,
        size: Optional[Union[int, Tensor, Dim]] = None,
        out_dim: Dim,
    ) -> Tensor:
        """slice"""
        assert step is None or (isinstance(step, int) and step == 1), "slice: step != 1 not yet implemented"
        axis_int = source.get_axis_from_description(axis, allow_int=False)
        out = source.copy_template_replace_dim_tag(axis=axis_int, new_dim_tag=out_dim)
        if isinstance(start, Tensor):
            assert start.dims == ()
            start = start.raw_tensor
        elif start is None:
            start = 0
        if isinstance(size, Dim):
            assert end is None
            size = size.get_dim_value()
        elif isinstance(size, Tensor):
            assert end is None
            size = size.raw_tensor if size.dims == () else size.raw_tensor.max()
        elif isinstance(size, int):
            pass
        elif size is None:
            if isinstance(end, Tensor):
                end = end.raw_tensor if end.dims == () else end.raw_tensor.max()
            elif isinstance(end, int):
                if end < 0:
                    end += axis.get_dim_value()
            elif end is None:
                end = axis.get_dim_value()
            else:
                raise TypeError(f"slice: unsupported type for end: {type(end)}")
            size = end - start
        else:
            raise TypeError(f"slice: unsupported type for size: {type(size)}")
        out.raw_tensor = torch.narrow(source.raw_tensor, dim=axis_int, start=start, length=size)
        return out

    @staticmethod
    def flip_no_mask(source: Tensor, *, axis: Dim) -> Tensor:
        """flip, ignoring masking"""
        axis_int = source.get_axis_from_description(axis, allow_int=False)
        out = source.copy_template("flip")
        out.raw_tensor = torch.flip(source.raw_tensor, [axis_int])
        return out

    @staticmethod
    def where(
        cond: Tensor,
        true_: Union[Tensor, rf.RawTensorTypes],
        false_: Union[Tensor, rf.RawTensorTypes],
        *,
        allow_broadcast_all_sources: bool = False,
    ) -> Tensor:
        """where"""
        if isinstance(true_, Tensor):
            dtype = true_.dtype
        elif isinstance(false_, Tensor):
            dtype = false_.dtype
        else:
            dtype = None
        true_ = rf.convert_to_tensor(true_, _backend=TorchBackend, dtype=dtype, device=cond.device)
        false_ = rf.convert_to_tensor(false_, _backend=TorchBackend, dtype=dtype, device=cond.device)
        out = Tensor.get_common_data(
            [true_, false_, cond], allow_broadcast_all_sources=allow_broadcast_all_sources, name="where"
        )
        out.dtype = true_.dtype
        out.sparse_dim = true_.sparse_dim or false_.sparse_dim
        out.feature_dim = true_.feature_dim or false_.feature_dim
        cond_bc_raw = cond.copy_compatible_to_dims_raw(out.dims)
        true_bc_raw = true_.copy_compatible_to_dims_raw(out.dims)
        false_bc_raw = false_.copy_compatible_to_dims_raw(out.dims)
        out.raw_tensor = torch.where(cond_bc_raw, true_bc_raw, false_bc_raw)
        return out

    @staticmethod
    def sort(source: Tensor, *, axis: Dim, descending: bool, stable: bool) -> Tuple[Tensor, Tensor, Dim]:
        """sort. return values and indices"""
        if axis.need_masking():
            raise NotImplementedError(f"sort: dynamic axis {axis} not supported")
        axis_int = source.get_axis_from_description(axis, allow_int=False)
        # Move to last axis. Should be more efficient.
        source = source.copy_move_axis(axis_int, -1)
        axis_int = source.batch_ndim - 1
        values_raw, indices_raw = torch.sort(source.raw_tensor, dim=axis_int, descending=descending, stable=stable)
        out_dims = list(source.dims)
        out_dim = axis.copy(same_as_self=False, description=f"{axis.description}:sorted")
        out_dims[axis_int] = out_dim
        values = rf.convert_to_tensor(values_raw, dims=out_dims, feature_dim={axis: out_dim}.get(source.feature_dim))
        indices = rf.convert_to_tensor(indices_raw, dims=out_dims, sparse_dim=axis)
        return values, indices, out_dim

    @staticmethod
    def search_sorted(
        sorted_seq: Tensor, values: Tensor, *, axis: Dim, side: str = "left", out_dtype: str = "int32"
    ) -> Tensor:
        """search sorted"""
        if out_dtype == "int32":
            out_int32 = True
        elif out_dtype == "int64":
            out_int32 = False
        else:
            raise NotImplementedError(f"search_sorted: out_dtype {out_dtype} not supported")
        if axis not in sorted_seq.dims:
            raise ValueError(f"search_sorted: axis {axis} not in sorted_seqs {sorted_seq}")
        masked = axis.need_masking()
        if masked:
            # What lies behind the end of a sequence counts as larger than any value,
            # so the padding stays sorted whatever it holds.
            dtype = TorchBackend.as_dtype_raw(sorted_seq.dtype)
            largest = float("inf") if dtype.is_floating_point else torch.iinfo(dtype).max
            sorted_seq = sorted_seq.copy_masked(largest, dims=[axis])
        sorted_seq_dims = [dim for dim in sorted_seq.dims if dim != axis] + [axis]
        for dim in sorted_seq_dims[:-1]:
            if dim not in values.dims:
                raise ValueError(f"search_sorted: dim {dim} in sorted_seq {sorted_seq} but not in values {values}")
        values_rem_dims = [dim for dim in values.dims if dim not in sorted_seq_dims[:-1]]
        values_dims = sorted_seq_dims[:-1] + values_rem_dims
        sorted_seq_raw: torch.Tensor = sorted_seq.copy_compatible_to_dims_raw(sorted_seq_dims)
        values_raw: torch.Tensor = values.copy_compatible_to_dims_raw(values_dims)
        if len(values_rem_dims) != 1:
            values_raw = values_raw.reshape(values_raw.shape[: len(sorted_seq_dims[:-1])] + (-1,))
        out = Tensor("search_sorted", dims=sorted_seq_dims[:-1] + values_rem_dims, dtype=out_dtype, sparse_dim=axis)
        out_raw = torch.searchsorted(sorted_seq_raw, values_raw, side=side, out_int32=out_int32)
        if len(values_rem_dims) != 1:
            out_raw = out_raw.reshape([dim.get_dim_value() for dim in out.dims])
        out.raw_tensor = out_raw
        if masked:
            # a value as large as what the padding counts as would still land behind the end (side="right")
            lens = axis.get_size_tensor(device=out.device)
            out = rf.minimum(out, rf.cast(lens, out.dtype))
            out.sparse_dim = axis
        return out

    @staticmethod
    def is_finite(x: Tensor) -> Tensor:
        """is finite"""
        out = x.copy_template("is_finite", dtype="bool")
        out.raw_tensor = torch.isfinite(x.raw_tensor)
        return out

    @staticmethod
    def is_infinite(x: Tensor) -> Tensor:
        """is positive or negative infinite"""
        out = x.copy_template("is_infinite", dtype="bool")
        out.raw_tensor = torch.isinf(x.raw_tensor)
        return out

    @staticmethod
    def is_neg_infinite(x: Tensor) -> Tensor:
        """is negative infinite"""
        out = x.copy_template("is_neg_infinite", dtype="bool")
        out.raw_tensor = torch.isneginf(x.raw_tensor)
        return out

    @staticmethod
    def clip_by_value(
        x: Tensor,
        clip_value_min: Union[Tensor, rf.RawTensorTypes],
        clip_value_max: Union[Tensor, rf.RawTensorTypes],
        *,
        allow_broadcast_all_sources: bool = False,
    ) -> Tensor:
        """clip by value"""
        clip_value_min = rf.convert_to_tensor(clip_value_min, _backend=TorchBackend, device=x.device)
        clip_value_max = rf.convert_to_tensor(clip_value_max, _backend=TorchBackend, device=x.device)
        out = Tensor.get_common_data(
            [x, clip_value_min, clip_value_max],
            allow_broadcast_all_sources=allow_broadcast_all_sources,
            name="clip_by_value",
        )
        out.dtype = x.dtype
        out.sparse_dim = x.sparse_dim
        out.feature_dim = x.feature_dim
        x_bc_raw = x.copy_compatible_to_dims_raw(out.dims)
        min_bc_raw = clip_value_min.copy_compatible_to_dims_raw(out.dims)
        max_bc_raw = clip_value_max.copy_compatible_to_dims_raw(out.dims)
        out.raw_tensor = torch.clamp(x_bc_raw, min_bc_raw, max_bc_raw)
        return out

    @staticmethod
    def lerp(
        start: Tensor, end: Tensor, weight: Union[float, Tensor], *, allow_broadcast_all_sources: bool = False
    ) -> Tensor:
        """lerp"""
        weight = rf.convert_to_tensor(weight, _backend=TorchBackend, device=start.device)
        out = Tensor.get_common_data(
            [start, end, weight], allow_broadcast_all_sources=allow_broadcast_all_sources, name="lerp"
        )
        out.raw_tensor = torch.lerp(
            start.copy_compatible_to_dims_raw(out.dims),
            end.copy_compatible_to_dims_raw(out.dims),
            weight.copy_compatible_to_dims_raw(out.dims),
        )
        return out

    @staticmethod
    def cumsum(source: Tensor, *, spatial_dim: Dim) -> Tensor:
        """cumsum"""
        axis = source.get_axis_from_description(spatial_dim)
        out = source.copy_template("cumsum")
        out.raw_tensor = torch.cumsum(source.raw_tensor, dim=axis, dtype=source.raw_tensor.dtype)
        return out

    @staticmethod
    def real_as_complex(x: Tensor, *, pair_dim: Dim) -> Tensor:
        """real as complex"""
        pair_axis = x.dims.index(pair_dim)
        x_raw = x.raw_tensor
        if pair_axis != len(x.dims) - 1:
            x_raw = x_raw.movedim(pair_axis, -1)
        strides = x_raw.stride()
        if strides[-1] != 1 or any(s % 2 != 0 for s in strides[:-1]):
            x_raw = x_raw.contiguous()
        out_raw = torch.view_as_complex(x_raw)
        out_dims = tuple(d for i, d in enumerate(x.dims) if i != pair_axis)
        out_dtype = "complex64" if x.dtype == "float32" else "complex128"
        out = Tensor("real_as_complex", dims=out_dims, dtype=out_dtype)
        out.raw_tensor = out_raw
        return out

    @staticmethod
    def complex_as_real(x: Tensor, *, out_dim: Optional[Dim] = None) -> Tuple[Tensor, Dim]:
        """complex as real. call torch.view_as_real"""
        if out_dim is None:
            out_dim = Dim(2, name="real_imag")
        out_raw = torch.view_as_real(x.raw_tensor)
        out_dims = x.dims + (out_dim,)
        out_dtype = "float32" if x.dtype == "complex64" else "float64"
        out = Tensor("complex_as_real", dims=out_dims, dtype=out_dtype)
        out.raw_tensor = out_raw
        return out, out_dim

    @staticmethod
    def make_complex(real: Tensor, imag: Tensor) -> Tensor:
        """make complex"""
        out = real.copy_template("make_complex")
        out.dtype = "complex64" if real.dtype == "float32" else "complex128"
        out.raw_tensor = torch.complex(
            real.copy_compatible_to_dims_raw(out.dims),
            imag.copy_compatible_to_dims_raw(out.dims),
        )
        return out

    @staticmethod
    def apply_rope(x: Tensor, pos_enc: Tensor, feat_dim: Dim) -> Tensor:
        """Apply RoPE using a ``torch.compile``-compiled kernel."""
        from returnn.torch.util.rope import apply_rope, apply_rope_plain

        if rf.is_static_traceable():
            # inside the outer aten trace, a nested torch.compile artifact cannot run
            # (data-pointer reads, illegal on fake tensors);
            # the plain ops trace into the outer graph and Inductor fuses them there
            apply_rope = apply_rope_plain
        feat_axis = x.dims.index(feat_dim)
        x_dims_feat_last = x.dims[:feat_axis] + x.dims[feat_axis + 1 :] + (feat_dim,)
        x_raw = x.raw_tensor
        if feat_axis != len(x.dims) - 1:
            x_raw = x_raw.movedim(feat_axis, -1)
        pe_raw = pos_enc.copy_compatible_to_dims_raw(x_dims_feat_last)
        out_raw = apply_rope(x_raw, pe_raw)
        out = Tensor("apply_rope", dims=x_dims_feat_last, dtype=TorchBackend.get_dtype_name_raw(out_raw))
        out.raw_tensor = out_raw
        return out

    @staticmethod
    def matmul(a: _TT, b: _TT, *, reduce: Union[Dim, Sequence[Dim]], use_mask: bool = True) -> _TT:
        """
        batched matmul of a and b, see base class doc string
        """
        if isinstance(reduce, Dim):
            reduce = [reduce]

        if use_mask and any(dim.dyn_size_ext for dim in reduce):
            raise NotImplementedError("masking in matmul reduce not yet implemented")

        a_dims = a.dims
        b_dims = b.dims

        if not all(dim in a_dims for dim in reduce) or not all(dim in b_dims for dim in reduce):
            # revert to the generic einsum implementation
            assert all(dim in a_dims + b_dims for dim in reduce), "Some reduce Dims not in a or b."
            result_dims = [dim for dim in a_dims if dim not in reduce] + [
                dim for dim in b_dims if dim not in reduce and dim not in a_dims
            ]
            map_to_letter = {}
            for dim in a_dims + b_dims:
                if dim not in map_to_letter:
                    map_to_letter[dim] = chr(97 + len(map_to_letter))  # 'a', 'b', 'c', ...
            a_subscript = "".join(map_to_letter[dim] for dim in a_dims)
            b_subscript = "".join(map_to_letter[dim] for dim in b_dims)
            out_subscript = "".join(map_to_letter[dim] for dim in result_dims)
            raw_result = torch.einsum(f"{a_subscript},{b_subscript}->{out_subscript}", a.raw_tensor, b.raw_tensor)
            result_tensor = Tensor(
                "einsum", dims=result_dims, raw_tensor=raw_result, dtype=TorchBackend.get_dtype_name_raw(raw_result)
            )
            return result_tensor

        if len(reduce) > 1:
            reduce = list(reduce)
            reduce.sort(key=lambda dim: a_dims.index(dim))

        # matmul might get square matrices as arguments, where a dim could occur multiple times.
        # This complicates the logic here, and we properly have to handle match_priority.
        a_reduce_axes = [a.get_axis_from_description(reduce_dim) for reduce_dim in reduce]
        b_reduce_axes = [b.get_axis_from_description(reduce_dim) for reduce_dim in reduce]

        # We assume that dim tags in remaining dims are unique.
        common_dims = [dim for i, dim in enumerate(a_dims) if dim in b_dims and i not in a_reduce_axes]
        a_common_axes = [a_dims.index(common_dim) for common_dim in common_dims]
        b_common_axes = [b_dims.index(common_dim) for common_dim in common_dims]

        a_unique_axes = [i for i in range(len(a_dims)) if i not in a_reduce_axes and i not in a_common_axes]
        b_unique_axes = [i for i in range(len(b_dims)) if i not in b_reduce_axes and i not in b_common_axes]

        a_raw = a.raw_tensor
        b_raw = b.raw_tensor

        a_shape = a_raw.shape
        b_shape = b_raw.shape

        common_axes_shape = tuple(a_shape[i] for i in a_common_axes)
        b_common_axes_shape = tuple(b_shape[i] for i in b_common_axes)
        assert common_axes_shape == b_common_axes_shape, "Tensor shape for common Dims of a and b does not match."

        common_axes_total_dimension = prod(common_axes_shape)

        a_unique_axes_shape = tuple(a_shape[i] for i in a_unique_axes)
        b_unique_axes_shape = tuple(b_shape[i] for i in b_unique_axes)

        a_unique_axes_total_dimension = prod(a_unique_axes_shape)
        b_unique_axes_total_dimension = prod(b_unique_axes_shape)

        reduce_axes_shape = tuple(a_shape[i] for i in a_reduce_axes)
        b_reduce_axes_shape = tuple(b_shape[i] for i in b_reduce_axes)
        assert reduce_axes_shape == b_reduce_axes_shape, "Tensor shape for reduce Dims does not match between a and b."

        reduce_axes_total_dimension = prod(reduce_axes_shape)

        # First check whether we can use torch.nn.functional.linear.
        if len(b_common_axes) == 0 and len(b_reduce_axes) == 1 and len(b_unique_axes) == 1:
            a_raw = torch.permute(a_raw, a_unique_axes + a_reduce_axes)
            b_raw = torch.permute(b_raw, b_unique_axes + b_reduce_axes)

            raw_result = torch.nn.functional.linear(a_raw, b_raw)

        else:
            a_raw = torch.permute(a_raw, a_common_axes + a_unique_axes + a_reduce_axes)
            b_raw = torch.permute(b_raw, b_common_axes + b_reduce_axes + b_unique_axes)

            if common_axes_total_dimension == 1:  # standard matrix multiplication
                a_raw = torch.reshape(a_raw, (a_unique_axes_total_dimension, reduce_axes_total_dimension))
                b_raw = torch.reshape(b_raw, (reduce_axes_total_dimension, b_unique_axes_total_dimension))

                raw_result = torch.mm(a_raw, b_raw)

            else:  # batched matrix multiplication
                a_raw = torch.reshape(
                    a_raw, (common_axes_total_dimension, a_unique_axes_total_dimension, reduce_axes_total_dimension)
                )
                b_raw = torch.reshape(
                    b_raw, (common_axes_total_dimension, reduce_axes_total_dimension, b_unique_axes_total_dimension)
                )

                raw_result = torch.bmm(a_raw, b_raw)

            raw_result = torch.reshape(raw_result, common_axes_shape + a_unique_axes_shape + b_unique_axes_shape)

        a_unique_dims = [a_dims[i] for i in a_unique_axes]
        b_unique_dims = [b_dims[i] for i in b_unique_axes]
        result_dims = common_dims + a_unique_dims + b_unique_dims

        result_tensor = Tensor(
            name="dot", dims=result_dims, raw_tensor=raw_result, dtype=TorchBackend.get_dtype_name_raw(raw_result)
        )

        return result_tensor

    @staticmethod
    def range_over_dim(dim: Dim, *, dtype: Optional[str] = None, device: Optional[str] = None) -> Tensor[torch.Tensor]:
        """
        :param dim:
        :param dtype:
        :param device:
        :return: tensor with shape [dim]
        """
        if not dtype and dim.dyn_size_ext is not None:
            dtype = dim.dyn_size_ext.dtype
        if not dtype:
            dtype = rf.get_default_array_index_dtype()
        out = Tensor(
            "range",
            dims=[dim],
            sparse_dim=dim if dtype.startswith("int") or dtype.startswith("uint") else None,
            dtype=dtype,
        )
        out.raw_tensor = torch.arange(
            dim.get_dim_value(), dtype=TorchBackend.as_dtype_raw(out.dtype), device=device or rf.get_default_device()
        )
        return out

    @staticmethod
    def reduce(
        source: Tensor[torch.Tensor],
        *,
        mode: str,
        axis: Union[Dim, Sequence[Dim]],
        use_mask: bool = True,
    ) -> Tensor[torch.Tensor]:
        """reduce"""
        assert mode in Backend._AllowedReduceModes
        if isinstance(axis, Dim):
            axis = [axis]
        assert all(isinstance(dim, Dim) for dim in axis)
        raw_dims = [source.get_axis_from_description(dim) for dim in axis]
        res_dims = [dim for i, dim in enumerate(source.dims) if i not in raw_dims]
        correction_factor: Union[None, float, Tensor] = None
        if use_mask and any(dim.need_masking() for dim in axis):
            source = source.copy()
            dtype = source.raw_tensor.dtype
            if mode in ("max", "logsumexp", "argmax"):
                mask_value = torch.finfo(dtype).min if dtype.is_floating_point else torch.iinfo(dtype).min
            elif mode in ("min", "argmin"):
                mask_value = torch.finfo(dtype).max if dtype.is_floating_point else torch.iinfo(dtype).max
            elif mode == "sum":
                mask_value = 0
            elif mode == "mean":
                mask_value = 0
                correction_factor = rf.masked_fraction_of_shape(axis, inverse=True, device=source.device)
            elif mode == "all":
                mask_value = True
            elif mode == "any":
                mask_value = False
            else:
                raise NotImplementedError(f"reduce_{mode} not implemented with masking on tensor {source!r}.")
            for dim in axis:
                if dim.need_masking():
                    mask = source.get_sequence_mask_broadcast(dim)
                    source.raw_tensor = torch.where(mask, source.raw_tensor, mask_value)
        func = getattr(torch, mode)
        if mode in ("max", "min") and any(source.raw_tensor.shape[d] == 0 for d in raw_dims):
            # torch rejects max/min over an empty axis; the result is that of fully masked positions
            dtype = source.raw_tensor.dtype
            if dtype.is_floating_point:
                fill = torch.finfo(dtype).min if mode == "max" else torch.finfo(dtype).max
            else:
                fill = torch.iinfo(dtype).min if mode == "max" else torch.iinfo(dtype).max
            res_shape = [n for i, n in enumerate(source.raw_tensor.shape) if i not in raw_dims]
            raw_result = torch.full(res_shape, fill, dtype=dtype, device=source.raw_tensor.device)
        elif not res_dims and mode != "logsumexp":  # logsumexp requires dim arg
            raw_result = func(source.raw_tensor)
        elif len(raw_dims) == 1:
            raw_result = func(source.raw_tensor, dim=raw_dims[0])
            if mode in ["max", "min"]:
                # result is a tuple (values, indices). https://pytorch.org/docs/stable/generated/torch.max.html
                raw_result, _ = raw_result
        else:
            raw_result = func(source.raw_tensor, dim=raw_dims)
        if correction_factor is not None:
            raw_result *= (
                correction_factor.copy_compatible_to_dims_raw(res_dims).to(raw_result.device)
                if isinstance(correction_factor, Tensor)
                else correction_factor
            )
        res = Tensor(
            name=f"reduce_{mode}",
            raw_tensor=raw_result,
            dims=res_dims,
            dtype=TorchBackend.get_dtype_name_raw(raw_result),
            sparse_dim=axis[0] if mode.startswith("arg") else source.sparse_dim,
        )
        return res

    @staticmethod
    def reduce_distributed(source: Tensor[torch.Tensor], *, mode: str) -> Tensor[torch.Tensor]:
        """all-reduce across DDP workers; see :func:`returnn.frontend.reduce` with distributed=True"""
        from returnn.torch.distributed import get_ctx

        ctx = get_ctx()
        if ctx is None or ctx.size() <= 1:
            return source
        import torch.distributed as dist

        out = source.copy_template()
        if mode == "sum":
            from returnn.torch.util.distributed import all_reduce_sum

            out.raw_tensor = all_reduce_sum(source.raw_tensor)
        elif mode in ("max", "min"):
            # No correct differentiable distributed max/min here, so refuse rather than give a wrong grad.
            assert not source.raw_tensor.requires_grad, (
                f"reduce_distributed mode {mode!r} does not support gradients:"
                f" there is no correct differentiable distributed {mode}."
            )
            raw = source.raw_tensor.clone()
            dist.all_reduce(raw, op=dist.ReduceOp.MAX if mode == "max" else dist.ReduceOp.MIN)
            out.raw_tensor = raw
        else:
            raise NotImplementedError(f"reduce_distributed: mode {mode!r} not supported (sum/max/min only)")
        return out

    # noinspection PyShadowingBuiltins
    @staticmethod
    def top_k(
        source: Tensor[torch.Tensor],
        *,
        axis: Union[Dim, Sequence[Dim]],
        k: Union[int, Tensor],
        k_dim: Optional[Dim] = None,
        sorted: bool = True,
    ) -> Tuple[Tensor, Union[Tensor, Sequence[Tensor]], Dim]:
        """top_k"""
        if not k_dim:
            k_dim = Dim(k, name="top-k-dim")
        axes = [axis] if isinstance(axis, Dim) else axis
        if any(a.need_masking() for a in axes):
            mask_value = (
                torch.finfo(source.raw_tensor.dtype).min
                if source.raw_tensor.dtype.is_floating_point
                else torch.iinfo(source.raw_tensor.dtype).min
            )
            source = source.copy()
            for a in axes:
                if a.need_masking():
                    source = rf.where(
                        a.get_mask(dim_order=source.dims, device=source.device),
                        source,
                        mask_value,
                    )
        if isinstance(axis, (list, tuple)):
            # Move axis to the end, in the right order.
            source = source.copy_transpose([d for d in source.dims if d not in axis] + list(axis))
            source_raw_flat = source.raw_tensor.flatten(start_dim=source.batch_ndim - len(axis))
            values_raw, indices_raw = torch.topk(
                source_raw_flat, k=k_dim.get_dim_value(), dim=-1, largest=True, sorted=sorted
            )
            values = source.copy_template_new_dim_tags(
                new_dim_tags=source.dims[: -len(axis)] + (k_dim,), name="top_k_values"
            )
            if source.feature_dim and source.feature_dim in values.dims:
                values.feature_dim = source.feature_dim
            values.raw_tensor = values_raw
            indices_out = []
            for i, a in reversed(list(enumerate(axis))):
                assert isinstance(a, Dim)
                indices_out_raw = indices_raw % a.dimension
                indices_raw = indices_raw // a.dimension
                indices = values.copy_template(name=f"top_k_indices_{a.name or i}")
                indices.feature_dim = None
                indices.dtype = TorchBackend.get_dtype_name_raw(indices_out_raw)
                indices.sparse_dim = a
                indices.raw_tensor = indices_out_raw
                indices_out.insert(0, indices)
            return values, indices_out, k_dim
        assert isinstance(axis, Dim)
        axis_int = source.get_axis_from_description(axis, allow_int=False)
        # Move to last axis. Should be more efficient.
        source = source.copy_move_axis(axis_int, -1)
        axis_int = source.batch_ndim - 1
        values_raw, indices_raw = torch.topk(
            source.raw_tensor, k=k_dim.get_dim_value(), dim=axis_int, largest=True, sorted=sorted
        )
        values = source.copy_template_replace_dim_tag(axis=axis_int, new_dim_tag=k_dim, name="top_k_values")
        values.raw_tensor = values_raw
        indices = source.copy_template_replace_dim_tag(axis=axis_int, new_dim_tag=k_dim, name="top_k_indices")
        indices.feature_dim = None
        indices.dtype = TorchBackend.get_dtype_name_raw(indices_raw)
        indices.sparse_dim = axis
        indices.raw_tensor = indices_raw
        return values, indices, k_dim

    @staticmethod
    @contextlib.contextmanager
    def random_journal_record() -> Generator[_random_journal.RandomJournal]:
        """
        :return: the journal
        """
        prev_journal = TorchBackend._random_journal
        try:
            TorchBackend._random_journal = _random_journal.RandomJournal()
            yield TorchBackend._random_journal
        finally:
            TorchBackend._random_journal = prev_journal

    _random_journal = None  # type: Optional[_random_journal.RandomJournal]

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
        out: Optional[Tensor[torch.Tensor]] = None,
        like: Optional[rf.TensorLayout] = None,
    ) -> Tensor:
        """
        random. See `rf.random` for details.
        """
        del like  # plain storage, no layout to follow
        shape = [d.get_dim_value() for d in dims]
        dtype_ = TorchBackend.as_dtype_raw(dtype)
        if out is None:
            out = Tensor(
                name=f"random_{distribution}", dims=dims, dtype=dtype, sparse_dim=sparse_dim, feature_dim=feature_dim
            )
            out.raw_tensor = torch.empty(shape, dtype=dtype_, device=device or rf.get_default_device())
        if out.raw_tensor.device.type == "meta":
            return out  # nothing more to do
        assert explicit_state is None  # not implemented otherwise
        generator = None  # using the global default from PT
        assert isinstance(static, bool)
        if static:
            assert seed is not None
            generator = torch.Generator(device=out.raw_tensor.device)
            generator.manual_seed(seed)
        else:
            assert seed is None
        assert auto_update_state is None  # not implemented otherwise
        if distribution == "uniform":
            assert mean is None and stddev is None  # not implemented otherwise
            if dtype_.is_floating_point:
                if minval is None:
                    minval = 0
                if maxval is None:
                    maxval = 1
                if isinstance(minval, Tensor):
                    assert minval.dims == (), f"only scalar minval supported, got {minval}"
                    minval = minval.raw_tensor
                if isinstance(maxval, Tensor) and maxval.dims:
                    # per-element upper bound: affine transform of U[0,1) -> [minval, maxval).
                    maxval_raw = maxval.copy_compatible_to_dims_raw(out.dims)
                    with torch.no_grad():
                        u = torch.rand(out.raw_tensor.shape, generator=generator, device=out.raw_tensor.device)
                        out.raw_tensor.copy_(minval + u * (maxval_raw - minval))
                else:  # scalar
                    if isinstance(maxval, Tensor):
                        assert maxval.dims == ()
                        maxval = maxval.raw_tensor
                    with torch.no_grad():
                        out.raw_tensor.uniform_(minval, maxval, generator=generator)  # noqa
            else:  # integer dtype
                if minval is None:
                    minval = 0
                assert maxval is not None, "maxval must be specified for integer random uniform"
                # torch random_ takes host int bounds only.
                # cpu scalar-tensor bounds are host-readable for free -> random_ (as always).
                # Device or per-element tensor bounds: affine transform of U[0,1) -> [minval, maxval),
                # floored to int, fully on device
                # (reading a device scalar syncs, and is illegal under CUDA-graph capture).
                # Under static traceable, int bounds also take the affine path (any device:
                # cpu aten ops get traced all the same).
                # Keeps aten.random_ out of traced programs:
                # one uniform RNG mechanism (torch.rand/philox) for capture replay and Inductor,
                # and its overload name "from" is a Python keyword,
                # which breaks FX codegen (upstream PyTorch bug, SyntaxError in generated code).
                if (
                    any(
                        isinstance(v, Tensor) and (v.dims or (v.raw_tensor is not None and v.device != "cpu"))
                        for v in (minval, maxval)
                    )
                    or rf.is_static_traceable()
                ):
                    if isinstance(minval, Tensor):
                        minval = minval.copy_compatible_to_dims_raw(out.dims) if minval.dims else minval.raw_tensor
                    if isinstance(maxval, Tensor):
                        maxval = maxval.copy_compatible_to_dims_raw(out.dims) if maxval.dims else maxval.raw_tensor
                    with torch.no_grad():
                        u = torch.rand(out.raw_tensor.shape, generator=generator, device=out.raw_tensor.device)
                        if isinstance(maxval, torch.Tensor):
                            maxval = maxval.to(u.dtype)
                        out.raw_tensor.copy_((minval + u * (maxval - minval)).floor().to(out.raw_tensor.dtype))
                else:  # host-readable scalar bounds
                    if isinstance(minval, Tensor):
                        assert minval.dims == ()
                        minval = minval.raw_tensor
                    if isinstance(maxval, Tensor):
                        assert maxval.dims == ()
                        maxval = maxval.raw_tensor
                    with torch.no_grad():
                        out.raw_tensor.random_(minval, maxval, generator=generator)
        elif distribution == "normal":
            assert minval is None and maxval is None
            if mean is None:
                mean = 0
            if stddev is None:
                stddev = 1
            if isinstance(mean, Tensor):
                assert mean.dims == (), f"only scalar mean supported, got {mean}"
                mean = mean.raw_tensor
            if isinstance(stddev, Tensor):
                assert stddev.dims == (), f"only scalar stddev supported, got {stddev}"
                stddev = stddev.raw_tensor
            with torch.no_grad():
                out.raw_tensor.normal_(mean, stddev, generator=generator)
        elif distribution == "truncated_normal":
            if mean is None:
                mean = 0
            if stddev is None:
                stddev = 1
            if minval is None:
                minval = mean - 2 * stddev
            if maxval is None:
                maxval = mean + 2 * stddev

            from . import _rand

            _rand.no_grad_trunc_normal_(out.raw_tensor, mean=mean, std=stddev, a=minval, b=maxval, generator=generator)
        else:
            raise NotImplementedError(f"random distribution {distribution} not implemented")
        if TorchBackend._random_journal:
            out_ = out.copy()
            out_.raw_tensor = out_.raw_tensor.detach().cpu().numpy()
            TorchBackend._random_journal.append(
                distribution=distribution,
                mean=mean,
                stddev=stddev,
                bound=bound,
                minval=minval,
                maxval=maxval,
                seed=seed,
                static=static,
                out=out_,
            )
        return out

    @staticmethod
    def random_choice_with_replacement(dims: Sequence[Dim], *, probs: Tensor, axis: Dim) -> Tensor:
        """random choice with replacement"""
        assert all(d == axis or d in dims for d in probs.dims), (
            f"random_choice_with_replacement: dims {dims} not compatible with probs {probs} and axis {axis}"
        )
        common_dims = [d for d in dims if d in probs.dims]
        assert axis not in common_dims
        probs = probs.copy_transpose(common_dims + [axis])
        non_common_dims = [d for d in dims if d not in common_dims]
        num_samples = prod([d.get_dim_value() for d in non_common_dims])
        if len(common_dims) >= 2:
            probs, flat_common_dim = rf.merge_dims(probs, dims=common_dims)
        out_raw = torch.multinomial(probs.raw_tensor, num_samples=num_samples, replacement=True)
        out_raw = out_raw.reshape(
            [d.get_dim_value() for d in common_dims] + [d.get_dim_value() for d in non_common_dims]
        )
        out = rf.convert_to_tensor(out_raw, dims=common_dims + non_common_dims, sparse_dim=axis)
        out = out.copy_transpose(dims)
        out.name = "random_choice_with_replacement"
        return out

    @staticmethod
    def masked_select(
        tensor: Tensor, *, mask: Tensor, dims: Sequence[Dim], out_dim: Optional[Dim] = None
    ) -> Tuple[Tensor, Dim]:
        """
        :param tensor:
        :param mask:
        :param dims: the order of the dims defines the format. those dims should be exactly the dims of the mask.
        :param out_dim:
        :return: tensor where all dims in mask/dims are removed and replaced by a new dim.
            the new dim is also returned.
            if mask==True for all elements, the returned tensor would be simply the flattened input tensor.
        """
        from returnn.torch.util.array_ import masked_select

        assert mask.dtype == "bool"
        if set(dims) != set(mask.dims):
            assert len(dims) == 1  # the frontend pre-merges multiple dims
            # noinspection PyProtectedMember
            from returnn.frontend.array_ import _masked_select_subset

            return _masked_select_subset(tensor, mask=mask, dim=dims[0], out_dim=out_dim)
        remaining_dims = [d for d in tensor.dims if d not in mask.dims]
        tensor_templ_dims = tuple(dims) + tuple(remaining_dims)
        in_raw = tensor.copy_compatible_to_dims_raw(tensor_templ_dims)
        if any([in_raw.shape[i] == 1 < d.get_dim_value() for i, d in enumerate(dims)]):
            # unbroadcast
            in_raw = in_raw.expand([d.get_dim_value() for d in tensor_templ_dims])
        if mask.raw_tensor.device.type == "meta":
            # This is not supported, but also, we would anyway not know the out shape.
            # However, instead of erroring, just assume some dummy mask.
            # https://github.com/pytorch/pytorch/issues/109871
            out_raw = in_raw.flatten()
        elif rf.is_static_traceable():
            # bound-shape regime: static out shape (the full mask size), device-side out len --
            # no data-dependent shapes and no host sync (torch.nonzero in masked_select has both).
            # The tail beyond the out len is zeros;
            # reductions over the out dim mask it via the dyn size (a device scalar) with static shapes.
            from returnn.torch.util.array_ import masked_select_bound

            mask_raw = mask.copy_compatible_to_dims_raw(dims)
            # a given out_dim can declare a tighter bound via its capacity (like pack total_bound)
            bound = out_dim.capacity if out_dim is not None else None
            out_raw, out_len_raw = masked_select_bound(in_raw, mask_raw, bound=bound)
            if not out_dim:
                out_dim = Dim(None, name="masked_select")
            if out_dim.capacity is None:
                out_dim.capacity = int(out_raw.shape[0])
            if out_dim.dyn_size_ext is None:
                out_dim.dyn_size_ext = Tensor("masked_select_size", dims=(), dtype="int64")
            if out_dim.dyn_size_ext.raw_tensor is None:
                out_dim.dyn_size_ext.raw_tensor = out_len_raw
        else:
            mask_raw = mask.copy_compatible_to_dims_raw(dims)
            known_mask_len = (
                out_dim.get_dim_value()
                if out_dim and out_dim.dyn_size_ext is not None and out_dim.dyn_size_ext.raw_tensor is not None
                else None
            )
            out_raw = masked_select(in_raw, mask_raw, mask_len=known_mask_len)
        if not out_dim:
            out_dim = Dim(None, name="masked_select")
        if out_dim.dyn_size_ext is None:
            out_dim.dyn_size_ext = Tensor("masked_select_size", dims=(), dtype="int64")
        if out_dim.dyn_size_ext.raw_tensor is None:
            out_dim.dyn_size_ext.raw_tensor = torch.tensor(out_raw.shape[0], dtype=torch.int64)
        out = Tensor(
            "masked_select",
            dims=(out_dim,) + tuple(remaining_dims),
            dtype=tensor.dtype,
            sparse_dim=tensor.sparse_dim,
            feature_dim=tensor.feature_dim,
            raw_tensor=out_raw,
        )
        return out, out_dim

    @staticmethod
    def masked_scatter(
        source: Tensor, backup: Optional[Tensor] = None, *, mask: Tensor, dims: Sequence[Dim], in_dim: Dim
    ) -> Tensor:
        """masked scatter"""
        assert mask.dtype == "bool"
        # Note: If mask.dims != dims, then sum(mask_raw.flatten()) could have less elements than source_raw
        # (not counting remaining_dims), and then the out_raw.masked_scatter_ below fails silently!
        # That's why we assert this here.
        # Currently in the RF code, we have a generic fallback implementation,
        # very similar to masked_select.
        assert set(mask.dims) == set(dims)
        assert in_dim in source.dims
        remaining_dims = [d for d in source.dims if d not in mask.dims and d != in_dim]
        source_templ_dims = (in_dim,) + tuple(remaining_dims)
        source_raw = source.copy_compatible_to_dims_raw(source_templ_dims)

        out_dims = tuple(dims) + tuple(remaining_dims)
        out_shape = [d.get_dim_value() for d in out_dims]
        if backup is None:
            out_raw = torch.zeros(out_shape, dtype=source_raw.dtype, device=source_raw.device)
        else:
            assert set(backup.dims).issubset(out_dims), f"backup dims {backup.dims} not subset of out dims {out_dims}"
            for d in out_dims:
                if d not in backup.dims:
                    backup = rf.expand_dim(backup, dim=d)
            backup = backup.copy_transpose(out_dims)
            out_raw = backup.raw_tensor.clone()  # we operate inplace below

        mask = mask.copy_masked(mask_value=False)
        mask_raw = mask.copy_compatible_to_dims_raw(out_dims)
        if torch.__version__ < (2, 1):
            # There is a bug in older PyTorch where masked_scatter_ does not work correctly with non-contiguous tensors.
            # https://github.com/pytorch/pytorch/issues/99638
            out_raw = out_raw.contiguous()
            mask_raw = mask_raw.contiguous()
            source_raw = source_raw.contiguous()
        out_raw.masked_scatter_(mask_raw, source_raw)
        return Tensor(
            "masked_scatter",
            dims=out_dims,
            dtype=TorchBackend.get_dtype_name_raw(out_raw),
            sparse_dim=source.sparse_dim,
            feature_dim=source.feature_dim,
            raw_tensor=out_raw,
        )

    @staticmethod
    def batch_norm(
        source: Tensor[torch.Tensor],
        *,
        in_dim: Union[Dim, Sequence[Dim]],
        running_mean: Optional[Tensor],
        running_variance: Optional[Tensor],
        gamma: Optional[Tensor],
        beta: Optional[Tensor],
        epsilon: float,
        momentum: float,
        affine: bool,
        use_mask: bool,
    ) -> Tensor:
        """batch norm"""
        if use_mask:
            raise NotImplementedError("batch_norm with masking not implemented")
        if (running_mean is None) != (running_variance is None):
            raise ValueError("running_mean and running_variance must be both None or both not None")
        assert isinstance(in_dim, Dim)  # multiple dims not supported yet
        if affine:
            if gamma is None or beta is None:
                raise ValueError("gamma and beta must be given if affine=True")
            if not gamma.dims == beta.dims == (in_dim,):
                raise ValueError(f"gamma and beta must have shape [{in_dim}], got gamma {gamma} and beta {beta}")
        if running_mean is not None:
            if not running_mean.dims == running_variance.dims == (in_dim,):
                raise ValueError(
                    f"running_mean and running_variance must have shape [{in_dim}], got "
                    f"running_mean {running_mean} and running_variance {running_variance}"
                )
        feat_axis = source.get_axis_from_description(in_dim)
        if feat_axis == 0:
            pre_dims = 1
        else:
            pre_dims = numpy.prod(source.raw_tensor.shape[:feat_axis])
        # Torch batch_norm expects (N,C,+) as shape.
        src_raw = torch.reshape(source.raw_tensor, [pre_dims, in_dim.get_dim_value(), -1])
        # https://github.com/pytorch/pytorch/blob/59605811488eb07b3b8bf70a5f0b4b56b34b4a61/aten/src/ATen/native/Normalization.cpp#L546
        out_raw = torch.nn.functional.batch_norm(
            src_raw,
            running_mean=running_mean.raw_tensor if running_mean is not None else None,
            running_var=running_variance.raw_tensor if running_variance is not None else None,
            weight=gamma.raw_tensor if affine else None,
            bias=beta.raw_tensor if affine else None,
            # training: means whether we should use the current batch statistics
            #   + update the running statistics (if given)
            training=rf.get_run_ctx().is_train_flag_enabled(func=rf.BatchNorm.__call__) or (running_mean is None),
            momentum=momentum,
            eps=epsilon,
        )
        out = source.copy_template()
        out.raw_tensor = torch.reshape(out_raw, source.raw_tensor.shape)
        out.feature_dim = in_dim
        return out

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
    ) -> Tensor:
        """
        Scaled dot-product attention through the fused torch kernel when it is causal with no attention mask tensor,
        or when it is not causal and has a boolean attention mask, else the generic composition.

        :param query: {..., query_spatial_dim, qk_feat_dim}
        :param key: {..., kv_spatial_dim, qk_feat_dim}
        :param value: {..., kv_spatial_dim, v_feat_dim}
        :param attention_mask: additive or boolean mask, the fused kernel takes a boolean one
            where :func:`_utils.should_use_fused_masked_attention` allows it
        :param att_dropout: dropout on the attention weights
        :param att_dropout_broadcast: whether that dropout broadcasts over all but the kv spatial dim
        :param v_feat_dim: feature dim of value
        :param qk_feat_dim: feature dim of query and key
        :param kv_spatial_dim: spatial dim of key and value the attention reduces
        :param query_spatial_dim: spatial dim of query
        :param is_causal: whether query position i attends kv positions up to i
        :param scale: applied to the energies, the inverse root of the key dim when not given
        :return: attention output, see :func:`rf.dot_attention`
        """
        out = None
        if is_causal and attention_mask is None:
            fused = _utils.should_use_fused_causal_attention()
        else:
            fused = not is_causal and attention_mask is not None and _utils.should_use_fused_masked_attention()
        if fused:
            out = _fused_attention(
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
        if out is None:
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
        return out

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
        Chunked self-attention with relative positional encoding through the Triton kernel
        (:mod:`returnn.torch.util.chunked_rel_pos_att_triton`), which reads the history of a chunk
        straight from the chunk buffer, so no key or value is replicated per history slot.
        The generic composition runs where the kernel does not cover the case.

        :param query: {..., chunked_time_dim, chunk_dim, qk_feat_dim}, not yet scaled
        :param key: {..., chunked_time_dim, chunk_dim, qk_feat_dim}
        :param value: {..., chunked_time_dim, chunk_dim, v_feat_dim}
        :param pos_emb: {..., pos_emb_spatial_dim, qk_feat_dim}, relative positional encoding
        :param pos_bias_u: {..., qk_feat_dim}, added to query for the content-based term
        :param pos_bias_v: {..., qk_feat_dim}, added to query for the position-based term
        :param att_dropout: dropout for attention weights
        :param att_dropout_broadcast: whether to broadcast over all but ``hist_dim``, which the kernel
            cannot express, so only the generic composition serves it
        :param v_feat_dim: embedding dimension of value
        :param qk_feat_dim: embedding dimension of key and query
        :param chunk_dim: rows of one chunk, its center plus its right context
        :param chunked_time_dim: the chunks
        :param hist_dim: the keys one chunk attends over
        :param pos_emb_spatial_dim: relative-position axis of pos_emb
        :param chunk_history: how many previous chunks every chunk attends over
        :param end_chunk_size_dim: rows a previous chunk contributes, its center
        :return: attention output
        """
        dropout_active = False
        if att_dropout:
            train_flag = rf.get_run_ctx().is_train_flag_enabled(func=rf.dropout)
            if not isinstance(train_flag, bool):
                # a dynamic train flag decides per call, which only the generic composition expresses
                return Backend.chunked_rel_pos_self_attention(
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
            dropout_active = train_flag
        out = None
        if not (dropout_active and att_dropout_broadcast):
            out = _chunked_rel_pos_att_triton(
                query,
                key,
                value,
                pos_emb,
                pos_bias_u=pos_bias_u,
                pos_bias_v=pos_bias_v,
                att_dropout=att_dropout if dropout_active else 0.0,
                v_feat_dim=v_feat_dim,
                qk_feat_dim=qk_feat_dim,
                chunk_dim=chunk_dim,
                chunked_time_dim=chunked_time_dim,
                pos_emb_spatial_dim=pos_emb_spatial_dim,
                chunk_history=chunk_history,
                end_chunk_size_dim=end_chunk_size_dim,
            )
        if out is None:
            return Backend.chunked_rel_pos_self_attention(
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
        return out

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
        filter_size: Sequence[Dim],  # to have the order well-defined
        padding: Union[str, int, Sequence[int]],
        strides: Optional[Union[int, Sequence[int]]] = None,
        dilation_rate: Optional[Union[int, Sequence[int]]] = None,
        groups: Optional[int] = None,
        bias: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Sequence[Dim]]:
        """conv"""
        if not out_spatial_dims:
            out_spatial_dims = rf.make_conv_out_spatial_dims(
                in_spatial_dims=in_spatial_dims,
                filter_size=filter_size,
                strides=strides or 1,
                dilation_rate=dilation_rate or 1,
                padding=padding,
            )
        filter_in_dim = in_dim if not groups or groups == 1 else in_dim // groups
        filter_dims = (out_dim, filter_in_dim) + tuple(filter_size)
        filter = filter.copy_transpose(filter_dims)
        if (
            len(filter_size) == 1
            and groups
            and groups == in_dim.dimension == out_dim.dimension
            and _is_unit_conv_arg(strides)
            and _is_unit_conv_arg(dilation_rate)
            and (padding in ("same", "valid") or isinstance(padding, int) or _conv_padding_pair_1d(padding) is not None)
            and source.raw_tensor.is_cuda
        ):
            out = _conv_depthwise_1d_triton(
                source,
                in_dim=in_dim,
                out_dim=out_dim,
                in_spatial_dim=in_spatial_dims[0],
                out_spatial_dim=out_spatial_dims[0],
                filter=filter,
                padding=padding,
                bias=bias,
            )
            if out is not None:
                return out, out_spatial_dims
        batch_dims = [d for d in source.dims if d not in (in_dim,) + tuple(in_spatial_dims)]
        # Torch conv expects (N,C,<spatial dims>) as shape.
        source = source.copy_transpose(batch_dims + [in_dim] + list(in_spatial_dims))
        if len(batch_dims) == 1:
            src_raw = source.raw_tensor
        else:
            # merge the batch dims; sizes from the raw shape: no host sync, unambiguous next to an empty dim
            src_shape = source.raw_tensor.shape
            src_raw = torch.reshape(
                source.raw_tensor, [prod(src_shape[: len(batch_dims)])] + list(src_shape[len(batch_dims) :])
            )
        use_striding = strides and (strides > 1 if isinstance(strides, int) else any(s > 1 for s in strides))
        if isinstance(padding, (list, tuple)) and any(isinstance(p, (list, tuple)) for p in padding):
            # torch pads both sides of a dim alike, so a (left, right) pair is padded here
            pads = []
            for p in reversed(padding):
                if isinstance(p, (list, tuple)):
                    pads.extend([int(p[0]), int(p[1])])
                elif isinstance(p, int):
                    pads.extend([p, p])
                else:
                    raise NotImplementedError(f"conv: padding {padding!r} mixes a (left, right) pair with {p!r}")
            src_raw = torch.nn.functional.pad(src_raw, pads)
            padding = 0
        if padding == "same" and not use_striding and all(d.dimension % 2 == 1 for d in filter_size):
            if all(filter_size[0].dimension == d.dimension for d in filter_size):  # all same
                padding = (filter_size[0].dimension - 1) // 2
            else:
                padding = tuple(d.dimension // 2 for d in filter_size)
        if padding == "same" and (use_striding or torch.onnx.is_in_onnx_export()):
            # padding='same' is not supported for strided convolutions.
            # Moreover, padding specified as a string isn't supported for ONNX exporting as of 2023/05/19.
            # Manual add the padding, and then do not use any padding in the conv.
            padding = 0
            pads = []
            for i, s in reversed(list(enumerate(filter_size))):
                if use_striding:
                    stride_ = strides[i] if isinstance(strides, (list, tuple)) else strides
                else:
                    stride_ = 1
                # What is the logic here? Also see https://github.com/rwth-i6/returnn/issues/1693.
                # You might be aware, in case without striding,
                # we simply have pad_left = (s.dimension - 1) // 2,
                # or the total amount of padding is s.dimension - 1
                # (s.dimension is the filter size).
                # So we add the same amount of padding on both sides (or one less on the left side if odd).
                # The output seq length in case of "valid" padding is ⌈(in_len - s.dimension + 1) / stride⌉.
                # The output seq length in case of "same" padding with no striding (stride = 1)
                # is simply the same as the input length (that's why it's called "same").
                # What is the output seq length in case of "same" padding with striding?
                # It should be out_len = ⌈in_len / stride⌉ (it should be independent of s.dimension).
                # We can rewrite out_len as:
                # out_len = ⌊(in_len + stride - 1) / stride⌋ = (in_len + stride - 1 - (in_len - 1) % stride) / stride
                # So, then we need to add a total amount of padding of s.dimension - 1.
                # However, doing it the same way as without striding is incorrect.
                # Why? Because then the first window might have more padding than the final window.
                # But we want to have an even amount of padding on the first and last window,
                # or maybe one less on the first window if odd.
                # How many frames do the windows cover?
                # in_len_covered = out_len * stride + (s.dimension - stride)
                # So we have:
                # in_len_covered = (in_len + stride - 1 - (in_len - 1) % stride) + (s.dimension - stride)
                #                = in_len + s.dimension - 1 - (in_len - 1) % stride
                # Now, the amount of padding which actually matters is:
                # pad = in_len_covered - in_len = s.dimension - 1 - (in_len - 1) % stride.
                pad = s.dimension - 1 - (src_raw.shape[2 + i] - 1) % stride_
                pad_left = pad // 2
                pad_right = pad - pad_left
                pads.extend([pad_left, pad_right])
            src_raw = torch.nn.functional.pad(src_raw, pads)
        if padding == "valid":
            # padding as string is not supported e.g. in ONNX.
            padding = 0
        n_sp = len(filter_size)
        if padding == "same":
            in_sizes = [src_raw.shape[2 + i] for i in range(n_sp)]
            out_sizes = in_sizes
            kernel_extents = [1] * n_sp
        else:
            pads_ = [padding[i] if isinstance(padding, (list, tuple)) else padding for i in range(n_sp)]
            strides_ = [strides[i] if isinstance(strides, (list, tuple)) else strides or 1 for i in range(n_sp)]
            dilations_ = [
                dilation_rate[i] if isinstance(dilation_rate, (list, tuple)) else dilation_rate or 1
                for i in range(n_sp)
            ]
            in_sizes = [src_raw.shape[2 + i] + 2 * pads_[i] for i in range(n_sp)]
            kernel_extents = [dilations_[i] * (filter_size[i].dimension - 1) + 1 for i in range(n_sp)]
            out_sizes = [max(0, (in_sizes[i] - kernel_extents[i]) // strides_[i] + 1) for i in range(n_sp)]
        if any(n < k for n, k in zip(in_sizes, kernel_extents)):
            # torch rejects an input smaller than the kernel, as empty seqs give; the output is empty
            dtype = src_raw.dtype
            if src_raw.is_cuda and torch.is_autocast_enabled():
                # torch 2.4: the autocast dtype query takes the device type
                dtype = (
                    torch.get_autocast_dtype("cuda") if torch.__version__ >= (2, 4) else torch.get_autocast_gpu_dtype()
                )
            out_raw = torch.zeros(
                (src_raw.shape[0], filter.raw_tensor.shape[0]) + tuple(out_sizes), dtype=dtype, device=src_raw.device
            )
        elif len(filter_size) == 1:
            # There is also conv_tbc, but it's a bit limited (no dilation)
            # and also unclear when exactly it is faster.
            out_raw = torch.nn.functional.conv1d(
                src_raw,
                weight=filter.raw_tensor,
                bias=bias.raw_tensor if bias is not None else None,
                stride=strides or 1,
                padding=padding,
                dilation=dilation_rate or 1,
                groups=groups or 1,
            )
        elif len(filter_size) == 2:
            out_raw = torch.nn.functional.conv2d(
                src_raw,
                weight=filter.raw_tensor,
                bias=bias.raw_tensor if bias is not None else None,
                stride=strides or 1,
                padding=padding,
                dilation=dilation_rate or 1,
                groups=groups or 1,
            )
        elif len(filter_size) == 3:
            out_raw = torch.nn.functional.conv3d(
                src_raw,
                weight=filter.raw_tensor,
                bias=bias.raw_tensor if bias is not None else None,
                stride=strides or 1,
                padding=padding,
                dilation=dilation_rate or 1,
                groups=groups or 1,
            )
        else:
            raise ValueError(f"invalid number of filter dims {filter_size}, expected 1, 2, or 3")
        out = Tensor(
            "conv", dims=batch_dims + [out_dim] + list(out_spatial_dims), dtype=TorchBackend.get_dtype_name_raw(out_raw)
        )
        if len(batch_dims) == 1:
            out.raw_tensor = out_raw
        else:
            out.raw_tensor = torch.reshape(out_raw, [d.get_dim_value() for d in out.dims])
        out.feature_dim = out_dim
        return out, out_spatial_dims

    # noinspection PyShadowingBuiltins
    @staticmethod
    def transposed_conv(
        source: Tensor,
        *,
        in_dim: Dim,
        out_dim: Dim,
        in_spatial_dims: Sequence[Dim],
        out_spatial_dims: Optional[Sequence[Dim]] = None,
        filter: Tensor,
        filter_size: Sequence[Dim],
        padding: str,
        remove_padding: Union[Sequence[int], int] = 0,
        output_padding: Optional[Union[Sequence[Optional[int]], int]] = None,
        strides: Optional[Sequence[int]] = None,
        bias: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Sequence[Dim]]:
        """transposed convolution"""
        if not out_spatial_dims:
            out_spatial_dims = rf.make_transposed_conv_out_spatial_dims(
                in_spatial_dims=in_spatial_dims,
                filter_size=filter_size,
                strides=strides,
                padding=padding,
                output_padding=output_padding,
            )
            assert remove_padding == 0  # not implemented yet otherwise...
        if strides is None:
            strides = [fs.dimension for fs in filter_size]
        filter_dims = (in_dim, out_dim) + tuple(filter_size)
        filter = filter.copy_transpose(filter_dims)
        batch_dims = [d for d in source.dims if d not in (in_dim,) + tuple(in_spatial_dims)]
        # Torch conv expects (N,C,<spatial dims>) as shape.
        source = source.copy_transpose(batch_dims + [in_dim] + list(in_spatial_dims))
        if len(batch_dims) == 1:
            src_raw = source.raw_tensor
        else:
            # merge the batch dims; sizes from the raw shape: no host sync, unambiguous next to an empty dim
            src_shape = source.raw_tensor.shape
            src_raw = torch.reshape(
                source.raw_tensor, [prod(src_shape[: len(batch_dims)])] + list(src_shape[len(batch_dims) :])
            )
        if padding == "same":
            raise NotImplementedError("transposed_conv with padding='same' not implemented")
        if padding == "valid":
            padding_val = 0
        else:
            raise ValueError(f"invalid padding {padding!r}, expected 'same' or 'valid'")
        if len(filter_size) == 1:
            out_raw = torch.nn.functional.conv_transpose1d(
                src_raw,
                weight=filter.raw_tensor,
                bias=bias.raw_tensor if bias is not None else None,
                stride=strides,
                padding=padding_val,
                output_padding=output_padding or 0,
            )
        elif len(filter_size) == 2:
            out_raw = torch.nn.functional.conv_transpose2d(
                src_raw,
                weight=filter.raw_tensor,
                bias=bias.raw_tensor if bias is not None else None,
                stride=strides,
                padding=padding_val,
                output_padding=output_padding or 0,
            )
        elif len(filter_size) == 3:
            out_raw = torch.nn.functional.conv_transpose3d(
                src_raw,
                weight=filter.raw_tensor,
                bias=bias.raw_tensor if bias is not None else None,
                stride=strides,
                padding=padding_val,
                output_padding=output_padding or 0,
            )
        else:
            raise ValueError(f"invalid number of filter dims {filter_size}, expected 1, 2, or 3")
        if remove_padding:
            if isinstance(remove_padding, int):
                remove_padding = [remove_padding] * len(out_spatial_dims)
            assert len(remove_padding) == len(out_spatial_dims)
            slices = [slice(None)] * out_raw.ndim
            for i, pad in enumerate(remove_padding):
                if pad > 0:
                    slices[2 + i] = slice(0, -pad)
            out_raw = out_raw[tuple(slices)]
        out = Tensor(
            "transposed_conv",
            dims=batch_dims + [out_dim] + list(out_spatial_dims),
            dtype=TorchBackend.get_dtype_name_raw(out_raw),
        )
        if len(batch_dims) == 1:
            out.raw_tensor = out_raw
        else:
            out.raw_tensor = torch.reshape(out_raw, [d.get_dim_value() for d in out.dims])
        out.feature_dim = out_dim
        return out, out_spatial_dims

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
        """pool"""
        if out_spatial_dims is None:
            out_spatial_dims = rf.make_conv_out_spatial_dims(
                in_spatial_dims=in_spatial_dims,
                filter_size=pool_size,
                strides=strides,
                dilation_rate=dilation_rate,
                padding=padding,
            )
        batch_dims = [d for d in source.dims if d not in tuple(in_spatial_dims)]
        # Torch conv expects (N,C,<spatial dims>) as shape.
        # batch_dims would actually cover the channel-dim (C) as well,
        # as it does not really matter to differentiate it from other batch dims.
        source = source.copy_transpose(batch_dims + list(in_spatial_dims))
        # merge the batch dims, the last kept as the channel dim; sizes from the raw shape, not -1 (empty spatial dim)
        src_shape = source.raw_tensor.shape
        n_batch = len(batch_dims)
        src_raw = torch.reshape(
            source.raw_tensor,
            [prod(src_shape[: max(n_batch - 1, 0)]), src_shape[n_batch - 1] if batch_dims else 1]
            + list(src_shape[n_batch:]),
        )
        assert isinstance(strides, (list, tuple)) and len(strides) == len(in_spatial_dims) == len(pool_size)
        if isinstance(padding, str) and padding.lower() == "same":
            # padding='same' is not quite the same as ceil_mode=True, so we explicitly pad here.
            padding = []
            for i, s in enumerate(pool_size):
                # See comment in conv.
                # I'm a bit unsure here... https://github.com/pytorch/pytorch/issues/148123
                pad = s - 1 - (src_raw.shape[2 + i] - 1) % strides[i]
                padding.append(pad // 2)
            ceil_mode = True
        elif isinstance(padding, str) and padding.lower() == "valid":
            padding = 0
            ceil_mode = False
        elif isinstance(padding, (int, tuple, list)):
            ceil_mode = False
        else:
            raise ValueError(f"invalid padding {padding!r} (type {type(padding).__name__}")
        func_name = f"{mode}_pool{len(in_spatial_dims)}d"
        func = getattr(torch.nn.functional, func_name)  # e.g. torch.nn.functional.max_pool1d
        kwargs = {}
        if dilation_rate and any(
            d != 1 for d in ([dilation_rate] if isinstance(dilation_rate, int) else dilation_rate)
        ):
            # Only optionally add it to kwargs. Might not be supported by all pool modes, e.g. avg_pool.
            assert mode == "max", "dilation_rate only supported for max_pool"
            kwargs["dilation"] = dilation_rate
        if mode == "avg":
            kwargs["count_include_pad"] = False
        if any(n == 0 for n in src_raw.shape[2:]):
            # torch rejects an empty spatial dim, as empty seqs give; the output is empty
            out_raw = torch.zeros(
                tuple(src_raw.shape[:2]) + (0,) * len(in_spatial_dims), dtype=src_raw.dtype, device=src_raw.device
            )
        else:
            out_raw = func(
                src_raw, kernel_size=pool_size, stride=strides, ceil_mode=ceil_mode, padding=padding, **kwargs
            )
        out = Tensor("pool", dims=batch_dims + list(out_spatial_dims), dtype=source.dtype)
        out.raw_tensor = torch.reshape(out_raw, [d.get_dim_value() for d in out.dims])
        if source.feature_dim and source.feature_dim in out.dims:
            out.feature_dim = source.feature_dim
        return out, out_spatial_dims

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
        """stft"""
        batch_dims = [d for d in x.dims if d != in_spatial_dim]
        x = x.copy_transpose(batch_dims + [in_spatial_dim])
        x_raw = torch.reshape(x.raw_tensor, (prod(x.raw_tensor.shape[:-1]), x.raw_tensor.shape[-1]))

        # TF code: y = tf.signal.stft(x, frame_length=frame_size, frame_step=frame_shift, fft_length=fft_size)
        # This is similar to what SciPy will also return.
        # It is somewhat nontrivial to get the same result in PyTorch, esp for the case frame_length < fft_length,
        # and even more when frame_length % 2 != 0.
        # PyTorch behaves like librosa.
        # https://github.com/pytorch/pytorch/issues/100177
        # https://github.com/albertz/playground/blob/master/tf_pt_stft.py

        if frame_length < fft_length and window_use_frame_length:
            # PyTorch uses windows always of the fft_length,
            # so the output seq len is ⌈(T - fft_length + 1) / frame_step⌉.
            # TF/SciPy use windows of frame_length,
            # so the output seq len is ⌈(T - frame_length + 1) / frame_step⌉.
            # By padding the difference (fft_length - frame_length) to the right,
            # we get the same output seq length in both cases.
            x_raw = torch.nn.functional.pad(x_raw, (0, (fft_length - frame_length)))

        if fft_length > x_raw.shape[1]:
            # Torch does not really support the empty case.
            # Under static tracing this branch is baked into the graph: the traced graph would then
            # contain no stft at all, and every later replay returns zeros, whatever the input.
            # The shapes are static there, so this is a config error (buffer smaller than one frame),
            # not something a later step could recover from -- fail loudly instead of silently.
            assert not rf.is_static_traceable(), (
                f"stft: input {x_raw.shape[1]} < fft_length {fft_length} under static tracing;"
                f" the traced graph would have no stft op and replay only zeros"
            )
            y = Tensor("stft", dims=batch_dims + [out_dim, out_spatial_dim], feature_dim=out_dim, dtype="complex64")
            y.raw_tensor = torch.zeros([d.get_dim_value() for d in y.dims], dtype=torch.complex64)
            return y

        if window_enforce_even:
            frame_length -= frame_length % 2

        window_pt = torch.hann_window(frame_length, device=x_raw.device)
        if frame_length < fft_length:
            if align_window_left:  # this is how TF/SciPy do it
                window_pt = torch.nn.functional.pad(window_pt, (0, (fft_length - frame_length)))
            else:  # this is how PyTorch/librosa do it
                pad_left = (fft_length - frame_length) // 2
                pad_right = fft_length - frame_length - pad_left
                window_pt = torch.nn.functional.pad(window_pt, (pad_left, pad_right))

        orig_dtype = x_raw.dtype
        if orig_dtype == torch.bfloat16:
            # PyTorch stft does not support bfloat16 currently (PyTorch 2.5):
            # https://github.com/pytorch/pytorch/issues/117844
            # (Check back later here whether that's still the case...)
            x_raw = x_raw.to(torch.float32)
        y_raw = torch.stft(
            x_raw,
            n_fft=fft_length,
            hop_length=frame_step,
            # PyTorch anyway uses a window with size = n_fft internally.
            # So we just explicitly handle the window logic.
            win_length=fft_length,
            window=window_pt,
            center=False,
            return_complex=True,
        )
        y = Tensor("stft", dims=batch_dims + [out_dim, out_spatial_dim], dtype=TorchBackend.get_dtype_name_raw(y_raw))
        y.feature_dim = out_dim
        y.raw_tensor = torch.reshape(y_raw, [d.get_dim_value() for d in y.dims])
        return y

    @staticmethod
    def lstm(
        source: _TT,
        *,
        state_h: _TT,
        state_c: _TT,
        ff_weight: _TT,
        rec_weight: _TT,
        bias: Optional[_TT],
        spatial_dim: Dim,
        in_dim: Dim,
        out_dim: Dim,
    ) -> Tuple[_TT, Tuple[_TT, _TT]]:
        """
        Wraps the functional LSTM from PyTorch.

        :return: Tuple consisting of two elements: the result as a :class:`Tensor`
            and the new state as a :class:`State` (different from the previous one).
        """
        squeeze_spatial_dim = False
        if spatial_dim == single_step_dim:
            spatial_dim = Dim(1, name="dummy-spatial-dim-single-step")
            source = source.copy_add_dim_by_tag(spatial_dim, unbroadcast=True, axis=0)
            squeeze_spatial_dim = True

        # The order in the parameters for lstm_params is specified as follows:
        # Feed-forward has priority over recurrent, and weights have priority over biases: (w_ih, w_hh, b_ih, b_hh).
        # See https://github.com/pytorch/pytorch/blob/c263bd43/torch/nn/modules/rnn.py#L107.
        # Alternatively see the implementation of LSTMCell:
        # https://github.com/pytorch/pytorch/blob/4bead64/aten/src/ATen/native/RNN.cpp#L1458.
        if bias is None:
            lstm_params = (ff_weight.raw_tensor, rec_weight.raw_tensor)
            has_biases = False
        else:
            # Note that the mathematical definition of the model does not require two bias terms.
            # PyTorch just follows what CuDNN does here.
            # I don't really understand why CuDNN have two bias terms:
            # https://stackoverflow.com/questions/76051800/why-does-the-cudnn-lstm-requires-two-biases-b-ih-and-b-hh
            # It looks like an oversight by the CuDNN devs.
            # I'm not sure if the two bias terms get the same gradient or not.
            # If they do not, that would be mathematical incorrect, but maybe that's how CuDNN works.
            # To really get both gradients, we don't just set one bias to zero, but we use 0.5 * bias for both.
            bias_raw = bias.raw_tensor * 0.5
            lstm_params = (
                ff_weight.raw_tensor,
                rec_weight.raw_tensor,
                bias_raw,
                bias_raw,
            )
            has_biases = True

        batch_dims = [d for d in source.dims if d != spatial_dim and d != in_dim]
        source = source.copy_transpose([spatial_dim] + batch_dims + [in_dim])
        state_h = state_h.copy_transpose(batch_dims + [out_dim])
        state_c = state_c.copy_transpose(batch_dims + [out_dim])

        source_raw = source.raw_tensor
        state_h_raw = state_h.raw_tensor
        state_c_raw = state_c.raw_tensor
        batch_dim = torch.prod(torch.tensor([d.get_dim_value() for d in batch_dims])) if batch_dims else 1
        if len(batch_dims) != 1:
            # Torch LSTM expects (seq_len, batch, input_size) as shape.
            # We need to merge all batch dims together.
            source_raw = torch.reshape(
                source_raw, [spatial_dim.get_dim_value()] + [batch_dim] + [in_dim.get_dim_value()]
            )
        # Torch LSTM expects (num_layers * num_directions, batch, hidden_size) as shape.
        state_h_raw = torch.reshape(state_h_raw, [1, batch_dim, out_dim.get_dim_value()])
        state_c_raw = torch.reshape(state_c_raw, [1, batch_dim, out_dim.get_dim_value()])

        sizes = spatial_dim.get_size_tensor()
        all_same_size = not sizes.dims
        sizes = sizes.copy_compatible_to(
            Tensor("batch_dims", batch_dims, dtype=sizes.dtype), unbroadcast=True, check_sparse=False
        )
        sizes_raw = torch.reshape(sizes.raw_tensor, [batch_dim])

        # See the code of torch.nn.LSTM for sorting the batch dims.
        # We need pack_padded_sequence because otherwise the LSTM would ignore the padding,
        # and we would get incorrect final states.
        # Seqs of the same size are not sorted, sorted_indices and unsorted_indices are None then.
        source_packed = torch.nn.utils.rnn.pack_padded_sequence(source_raw, sizes_raw, enforce_sorted=all_same_size)
        if source_packed.sorted_indices is not None:
            state_h_raw = state_h_raw.index_select(dim=1, index=source_packed.sorted_indices)
            state_c_raw = state_c_raw.index_select(dim=1, index=source_packed.sorted_indices)

        out_raw, new_state_h_raw, new_state_c_raw = torch.lstm(
            source_packed.data,
            source_packed.batch_sizes,
            (state_h_raw, state_c_raw),
            lstm_params,
            has_biases=has_biases,
            num_layers=1,
            dropout=0.0,
            train=rf.get_run_ctx().is_train_flag_enabled(func=rf.LSTM.__call__),
            bidirectional=False,
        )

        # Unsort the batch dims.
        if source_packed.unsorted_indices is not None:
            new_state_h_raw = new_state_h_raw.index_select(dim=1, index=source_packed.unsorted_indices)
            new_state_c_raw = new_state_c_raw.index_select(dim=1, index=source_packed.unsorted_indices)
        # Unpack the sequence.
        output_packed = torch.nn.utils.rnn.PackedSequence(
            out_raw,
            batch_sizes=source_packed.batch_sizes,
            sorted_indices=source_packed.sorted_indices,
            unsorted_indices=source_packed.unsorted_indices,
        )
        out_raw = torch.nn.utils.rnn.pad_packed_sequence(output_packed)[0]

        if len(batch_dims) != 1:
            out_raw = torch.reshape(
                out_raw,
                [spatial_dim.get_dim_value()] + [d.get_dim_value() for d in batch_dims] + [out_dim.get_dim_value()],
            )
        new_state_h_raw = torch.reshape(new_state_h_raw, [d.get_dim_value() for d in state_h.dims])
        new_state_c_raw = torch.reshape(new_state_c_raw, [d.get_dim_value() for d in state_c.dims])

        out = source.copy_template_replace_dim_tag(axis=-1, new_dim_tag=out_dim, name="lstm")
        out.feature_dim = out_dim
        out.dtype = TorchBackend.get_dtype_name_raw(out_raw)  # maybe due to AMP
        out.raw_tensor = out_raw

        new_state_h = state_h.copy_template()
        new_state_h.dtype = TorchBackend.get_dtype_name_raw(new_state_h_raw)  # maybe due to AMP
        new_state_h.raw_tensor = new_state_h_raw
        new_state_h.feature_dim = out_dim

        new_state_c = state_c.copy_template()
        new_state_c.dtype = TorchBackend.get_dtype_name_raw(new_state_c_raw)  # maybe due to AMP
        new_state_c.raw_tensor = new_state_c_raw
        new_state_c.feature_dim = out_dim

        if squeeze_spatial_dim:
            out = out.copy_squeeze_axes([out.get_axis_from_description(spatial_dim)])

        return out, (new_state_h, new_state_c)

    TensorArrayType = List[Tensor]

    @staticmethod
    def tensor_array_unstack(tensor: Tensor, *, axis: Dim) -> TensorArrayType:
        """unstack"""
        axis_int = tensor.get_axis_from_description(axis)
        out_tensors_raw = torch.unbind(tensor.raw_tensor, dim=axis_int)
        out_tensor_template = tensor.copy_template().copy_template_excluding_axis(axis_int)
        out_tensors = []
        for out_tensor_raw in out_tensors_raw:
            out_tensor = out_tensor_template.copy_template()
            out_tensor.raw_tensor = out_tensor_raw
            out_tensors.append(out_tensor)
        return out_tensors

    @staticmethod
    def tensor_array_stack(tensor_array: TensorArrayType, *, axis: Dim, tensor_template: Tensor) -> Tensor:
        """stack"""
        if tensor_array:
            # In the actual array, the tensors might be a better template (different dim order).
            # We already checked in TensorArray that they are compatible.
            tensor_template = tensor_array[0].copy_template()
        out_tensor = tensor_template.copy_add_dim_by_tag(axis, unbroadcast=True, axis=0)
        if not tensor_array:
            return rf.zeros_like(out_tensor)
        tensor_array_raw = [tensor.copy_transpose(tensor_template.dims).raw_tensor for tensor in tensor_array]
        out_tensor_raw = torch.stack(tensor_array_raw, dim=0)
        out_tensor.raw_tensor = out_tensor_raw
        return out_tensor


def _is_unit_conv_arg(value: Optional[Union[int, Sequence[int]]]) -> bool:
    """
    :param value: strides or dilation rate as given to conv, None or int or per-spatial-dim sequence
    :return: whether it means 1 on every spatial dim
    """
    if value is None or value == 1:
        return True
    return isinstance(value, (list, tuple)) and all(v == 1 for v in value)


def _conv_padding_pair_1d(padding) -> Optional[Tuple[int, int]]:
    """
    :param padding: as :func:`rf.conv` takes it
    :return: (left, right) when it is a one-entry sequence holding a pair, else None
    """
    if isinstance(padding, (list, tuple)) and len(padding) == 1 and isinstance(padding[0], (list, tuple)):
        pad_l, pad_r = padding[0]
        return int(pad_l), int(pad_r)
    return None


# noinspection PyShadowingBuiltins
def _conv_depthwise_1d_triton(
    source: Tensor,
    *,
    in_dim: Dim,
    out_dim: Dim,
    in_spatial_dim: Dim,
    out_spatial_dim: Dim,
    filter: Tensor,
    padding: Union[str, int],
    bias: Optional[Tensor],
    row_lo: Optional[Tensor] = None,
    row_hi: Optional[Tensor] = None,
) -> Optional[Tensor]:
    """
    Depthwise 1-D conv (one filter per channel, stride 1, no dilation) on CUDA
    through :mod:`returnn.torch.util.depthwise_conv_triton`,
    computed in the (batch..., time, channel) layout, so nothing is transposed around the conv.
    Under CUDA autocast the operands are cast to the autocast dtype first, as torch's conv would cast them.

    :param source: with in_dim and in_spatial_dim
    :param in_dim: channel dim, equal to out_dim and to the group count
    :param out_dim:
    :param in_spatial_dim:
    :param out_spatial_dim: as made by :func:`rf.make_conv_out_spatial_dims`
    :param filter: transposed to (out_dim, in_dim // groups, filter_size)
    :param padding: "same", "valid", the frames of zero padding on each side,
        or a one-entry sequence with a (left, right) pair
    :param bias: over out_dim, or None
    :param row_lo: [in_spatial_dim] int32, for sequences which follow each other along in_spatial_dim (packed):
        for every frame the first frame of its sequence, see :func:`depthwise_conv_triton.depthwise_conv1d`.
        Needs row_hi and the padding "same".
    :param row_hi: [in_spatial_dim] int32, for every frame the end frame (exclusive) of its sequence
    :return: the output with dims batch dims + (out_spatial_dim, out_dim),
        or None when Triton is unavailable, for other dtypes than the kernels take
        or when torch would reject the mixed dtypes
    """
    if not all(
        operand.raw_tensor.dtype in (torch.float16, torch.bfloat16, torch.float32)
        for operand in [source, filter] + ([bias] if bias is not None else [])
    ):
        return None
    # torch 2.4: the autocast queries by device type, and the custom ops that a traced step needs
    if torch.__version__ < (2, 4) or torch.onnx.is_in_onnx_export():
        return None
    try:
        from returnn.torch.util import depthwise_conv_triton
    except ImportError:
        return None
    if not depthwise_conv_triton.is_available():
        return None
    if not torch.is_autocast_enabled("cuda") and any(
        param.raw_tensor.dtype != source.raw_tensor.dtype for param in [filter] + ([bias] if bias is not None else [])
    ):
        return None
    width = filter.dims[-1].dimension
    pair = _conv_padding_pair_1d(padding)
    if pair is not None:
        pad_l, pad_r = pair
    elif padding == "same":
        pad_l, pad_r = (width - 1) // 2, width // 2
    elif padding == "valid":
        pad_l = pad_r = 0
    else:
        pad_l = pad_r = int(padding)
    batch_dims = [d for d in source.dims if d not in (in_dim, in_spatial_dim)]
    source = source.copy_transpose(batch_dims + [in_spatial_dim, in_dim])
    src_shape = list(source.raw_tensor.shape)
    n_time_in = src_shape[-2]
    n_time_out = n_time_in + pad_l + pad_r - width + 1
    x_raw = source.raw_tensor.reshape(-1, n_time_in, in_dim.dimension)
    w_raw = filter.raw_tensor.reshape(out_dim.dimension, width)
    bias_raw = bias.raw_tensor if bias is not None else None
    if torch.is_autocast_enabled("cuda"):
        amp_dtype = torch.get_autocast_dtype("cuda")
        x_raw, w_raw = x_raw.to(amp_dtype), w_raw.to(amp_dtype)
        bias_raw = bias_raw.to(amp_dtype) if bias_raw is not None else None
    out_raw = depthwise_conv_triton.depthwise_conv1d(
        x_raw,
        w_raw,
        bias_raw,
        pad_l=pad_l,
        n_time_out=n_time_out,
        row_lo=row_lo.raw_tensor if row_lo is not None else None,
        row_hi=row_hi.raw_tensor if row_hi is not None else None,
    )
    out = Tensor("conv", dims=batch_dims + [out_spatial_dim, out_dim], dtype=TorchBackend.get_dtype_name_raw(out_raw))
    out.raw_tensor = out_raw.reshape(src_shape[:-2] + [n_time_out, out_dim.dimension])
    out.feature_dim = out_dim
    return out


def _fused_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    attention_mask: Optional[Tensor],
    att_dropout: float,
    att_dropout_broadcast: bool,
    v_feat_dim: Dim,
    qk_feat_dim: Dim,
    kv_spatial_dim: Dim,
    query_spatial_dim: Dim,
    is_causal: bool,
    scale: Optional[float],
) -> Optional[Tensor]:
    """
    Attention through the fused torch kernel, which never materializes the energies, causal or under a boolean mask.

    :param query: {..., query_spatial_dim, qk_feat_dim}
    :param key: {..., kv_spatial_dim, qk_feat_dim}
    :param value: {..., kv_spatial_dim, v_feat_dim}
    :param attention_mask: bool, over kv_spatial_dim and (some of) the query dims: which keys every query attends,
        None where it is causal. The padded keys are masked on top, as the generic composition does in its softmax.
    :param att_dropout: dropout on the attention weights
    :param att_dropout_broadcast: whether that dropout broadcasts over all but the kv spatial dim
    :param v_feat_dim: feature dim of value
    :param qk_feat_dim: feature dim of query and key
    :param kv_spatial_dim: spatial dim of key and value the attention reduces
    :param query_spatial_dim: spatial dim of query, as long as kv_spatial_dim where it is causal,
        for right-padded sequences where the causal mask alone keeps every valid query position on valid keys
    :param is_causal: whether query position i attends kv positions up to i, exactly where there is no mask
    :param scale: applied to the energies, the inverse root of the key dim when not given
    :return: the attention output {..., query_spatial_dim, v_feat_dim}, or None where the fused kernel does not apply
    """
    assert is_causal == (attention_mask is None), "the fused kernel is causal or under a mask"
    raws = (query.raw_tensor, key.raw_tensor, value.raw_tensor)
    common = [d for d in query.dims if d not in (query_spatial_dim, qk_feat_dim)]
    key_extra = [d for d in key.dims if d not in (kv_spatial_dim, qk_feat_dim) and d not in common]
    value_extra = [d for d in value.dims if d not in (kv_spatial_dim, v_feat_dim) and d not in common]
    mask_dims = common + [query_spatial_dim, kv_spatial_dim]
    if attention_mask is not None:
        if attention_mask.dtype != "bool":
            return None
        if kv_spatial_dim.need_masking():
            padding = kv_spatial_dim.get_mask(device=attention_mask.device)
            attention_mask = rf.combine_bc(attention_mask, "logical_and", padding)
    train_flag = rf.get_run_ctx().is_train_flag_enabled(func=rf.dropout)
    if (
        any(not isinstance(raw, torch.Tensor) or not raw.dtype.is_floating_point for raw in raws)
        or any(raw.device.type not in ("cpu", "cuda") for raw in raws)
        or query_spatial_dim not in query.dims
        or qk_feat_dim not in query.dims
        or qk_feat_dim not in key.dims
        or kv_spatial_dim not in key.dims
        or kv_spatial_dim not in value.dims
        or v_feat_dim not in value.dims
        or key_extra
        or value_extra
        or (attention_mask is not None and any(d not in mask_dims for d in attention_mask.dims))
        or not isinstance(train_flag, bool)
        or (att_dropout > 0.0 and train_flag and att_dropout_broadcast)
        or torch.onnx.is_in_onnx_export()
        # torch 2.0 added the kernel, torch 2.1 its scale argument
        or torch.__version__ < ((2, 0) if scale is None else (2, 1))
    ):
        return None

    dtype = raws[0].dtype
    for raw in raws[1:]:
        dtype = torch.promote_types(dtype, raw.dtype)
    q_raw = query.copy_compatible_to_dims_raw(common + [query_spatial_dim, qk_feat_dim]).to(dtype)
    k_raw = key.copy_compatible_to_dims_raw(common + [kv_spatial_dim, qk_feat_dim]).to(dtype)
    v_raw = value.copy_compatible_to_dims_raw(common + [kv_spatial_dim, v_feat_dim]).to(dtype)
    if is_causal and q_raw.shape[-2] != k_raw.shape[-2]:
        return None
    k_raw = k_raw.expand(*q_raw.shape[:-2], *k_raw.shape[-2:])
    v_raw = v_raw.expand(*q_raw.shape[:-2], *v_raw.shape[-2:])
    mask_raw = None if attention_mask is None else attention_mask.copy_compatible_to_dims_raw(mask_dims)

    out_raw = torch.nn.functional.scaled_dot_product_attention(
        q_raw,
        k_raw,
        v_raw,
        attn_mask=mask_raw,
        dropout_p=att_dropout if train_flag else 0.0,
        is_causal=is_causal,
        **({} if scale is None else {"scale": scale}),
    )
    out = Tensor(
        "dot_attention",
        dims=common + [query_spatial_dim, v_feat_dim],
        dtype=TorchBackend.get_dtype_name_raw(out_raw),
        raw_tensor=out_raw,
    )
    if value.feature_dim in out.dims:
        out.feature_dim = value.feature_dim
    return out


def _chunked_rel_pos_att_triton(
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
    The chunked rel-pos self-attention on padded storage through
    :mod:`returnn.torch.util.chunked_rel_pos_att_triton`, whose rows are the chunk buffer read as
    (batch times chunks times chunk rows), with one start and one length per sequence.

    :param query: {batch, chunked_time_dim, chunk_dim, heads, qk_feat_dim}, not yet scaled
    :param key: {batch, chunked_time_dim, chunk_dim, heads, qk_feat_dim}
    :param value: {batch, chunked_time_dim, chunk_dim, heads, v_feat_dim}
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
    :return: attention output {batch, chunked_time_dim, chunk_dim, heads, v_feat_dim},
        None where the kernel does not cover the case
    """
    try:
        from ..util import chunked_rel_pos_att_triton as kernel
    except ImportError:
        return None
    if query.device is None or not str(query.device).startswith("cuda"):
        return None
    if not kernel.supports_geometry(
        chunk_size=chunk_dim.dimension,
        kept_rows=end_chunk_size_dim.dimension,
        key_dim=qk_feat_dim.dimension,
        value_dim=v_feat_dim.dimension,
    ):
        return None
    if chunked_time_dim.dyn_size_ext is None:
        return None
    batch_dims = list(chunked_time_dim.dyn_size_ext.dims)
    head_dims = [d for d in query.remaining_dims((chunked_time_dim, chunk_dim, qk_feat_dim)) if d not in batch_dims]
    if len(batch_dims) != 1 or len(head_dims) != 1 or head_dims[0].dimension is None:
        return None
    (batch_dim,), (heads_dim,) = batch_dims, head_dims
    lead = [batch_dim, chunked_time_dim, chunk_dim, heads_dim]
    if set(key.dims) != set(lead + [qk_feat_dim]) or set(value.dims) != set(lead + [v_feat_dim]):
        return None
    if not {pos_emb_spatial_dim, qk_feat_dim} <= set(pos_emb.dims) <= {pos_emb_spatial_dim, heads_dim, qk_feat_dim}:
        return None

    scale = qk_feat_dim.dimension**-0.5
    q_with_bias_u = (query + pos_bias_u) if pos_bias_u is not None else query
    q_with_bias_v = (query + pos_bias_v) if pos_bias_v is not None else query
    # the kernel scales the content-based term itself, so the position term arrives pre-scaled
    matrix_bd = rf.matmul(q_with_bias_v, pos_emb, reduce=qk_feat_dim) * scale
    n_heads, s_rows = heads_dim.dimension, chunk_dim.dimension

    def _rows(tensor: Tensor, last: Dim) -> torch.Tensor:
        return tensor.copy_compatible_to_dims_raw(lead + [last]).reshape(-1, n_heads, last.dimension)

    q_raw = q_with_bias_u.copy_compatible_to_dims_raw(lead + [qk_feat_dim])
    n_batch, n_chunks = q_raw.shape[0], q_raw.shape[1]
    q_t = q_raw.reshape(-1, n_heads, qk_feat_dim.dimension)
    k_t, v_t = _rows(key, qk_feat_dim), _rows(value, v_feat_dim)
    bd_t = _rows(matrix_bd, pos_emb_spatial_dim)
    dev = q_t.device
    # one sequence is one row block of chunks, so its rows start where its first chunk does
    seq_starts = (torch.arange(n_batch, device=dev) * (n_chunks * s_rows)).to(torch.int32)
    seq_lens = chunked_time_dim.get_dyn_size_ext_for_device(dev).copy_compatible_to_dims_raw([batch_dim])
    seq_lens = (seq_lens * s_rows).to(torch.int32)
    out_t = kernel.chunked_rel_pos_att_autocast(
        q_t,
        k_t,
        v_t,
        bd_t,
        seq_starts,
        seq_lens,
        n_chunks * s_rows,
        chunk_size=s_rows,
        kept_rows=end_chunk_size_dim.dimension,
        history=chunk_history,
        dropout_p=att_dropout,
        scale=scale,
    )
    out = Tensor(
        "chunked_rel_pos_att",
        dims=lead + [v_feat_dim],
        dtype=TorchBackend.get_dtype_name_raw(out_t),
        feature_dim=v_feat_dim,
    )
    out.raw_tensor = out_t.reshape(n_batch, n_chunks, s_rows, n_heads, v_feat_dim.dimension)
    return out
