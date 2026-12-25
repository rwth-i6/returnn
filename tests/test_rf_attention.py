"""
RETURNN frontend (returnn.frontend) tests
"""

from __future__ import annotations
from typing import Union, Tuple
import numpy as np
import numpy.testing
import _setup_test_env  # noqa
import returnn.frontend as rf
from returnn.tensor import Tensor, Dim, TensorDict, batch_dim, single_step_dim
from returnn.frontend._backend import Backend
from rf_utils import run_model, tf_scope


def _setup():
    try:
        import lovely_tensors

        lovely_tensors.monkey_patch()
    except ImportError:
        pass


_setup()


def test_dot_attention():
    time_dim = Dim(Tensor("time", [batch_dim], dtype="int32"))
    key_dim = Dim(7, name="key")
    value_dim = Dim(13, name="value")
    extern_data = TensorDict(
        {
            "q": Tensor("q", [batch_dim, time_dim, key_dim], dtype="float32"),
            "k": Tensor("k", [batch_dim, time_dim, key_dim], dtype="float32"),
            "v": Tensor("v", [batch_dim, time_dim, value_dim], dtype="float32", feature_dim_axis=2),
        }
    )

    class _Net(rf.Module):
        def __call__(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
            kv_axis = Dim(None, name="kv-axis")
            k, _ = rf.replace_dim(k, in_dim=time_dim, out_dim=kv_axis)
            v, _ = rf.replace_dim(v, in_dim=time_dim, out_dim=kv_axis)
            return rf.dot_attention(q, k, v, axis=kv_axis, key_dim=key_dim)

    # noinspection PyShadowingNames
    def _forward_step(*, model: _Net, extern_data: TensorDict):
        out = model(q=extern_data["q"], k=extern_data["k"], v=extern_data["v"])
        out.mark_as_default_output(shape=(batch_dim, time_dim, value_dim))

    run_model(extern_data, lambda *, epoch, step: _Net(), _forward_step)


def test_dot_attention_multi_query_dims():
    # Query with MULTIPLE dims beyond the keys' dims (here: beam + time),
    # as in beam rescoring: the query attends per (beam, time) position over the same keys.
    # Covers the dot_attention contract:
    # "The query can have other dimensions or not. Any other unrelated axes do not matter."
    time_dim = Dim(Tensor("time", [batch_dim], dtype="int32"))
    beam_dim = Dim(3, name="beam")
    key_dim = Dim(7, name="key")
    value_dim = Dim(13, name="value")
    extern_data = TensorDict(
        {
            "q": Tensor("q", [batch_dim, beam_dim, time_dim, key_dim], dtype="float32"),
            "k": Tensor("k", [batch_dim, time_dim, key_dim], dtype="float32"),
            "v": Tensor("v", [batch_dim, time_dim, value_dim], dtype="float32", feature_dim_axis=2),
        }
    )

    class _Net(rf.Module):
        def __call__(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
            kv_axis = Dim(None, name="kv-axis")
            k, _ = rf.replace_dim(k, in_dim=time_dim, out_dim=kv_axis)
            v, _ = rf.replace_dim(v, in_dim=time_dim, out_dim=kv_axis)
            return rf.dot_attention(q, k, v, axis=kv_axis, key_dim=key_dim)

    # noinspection PyShadowingNames
    def _forward_step(*, model: _Net, extern_data: TensorDict):
        out = model(q=extern_data["q"], k=extern_data["k"], v=extern_data["v"])
        out.mark_as_default_output(shape=(batch_dim, beam_dim, time_dim, value_dim))

    run_model(extern_data, lambda *, epoch, step: _Net(), _forward_step)


def test_self_attention():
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
            self.self_att = rf.SelfAttention(
                in_dim=in_dim,
                proj_dim=Dim(5, name="out"),
                key_dim_total=Dim(21, name="key-dim-total"),
                value_dim_total=Dim(33, name="value-dim-total"),
                num_heads=3,
            )
            self.out_dim = self.self_att.out_dim

        def __call__(self, x: Tensor, *, axis: Dim) -> Tensor:
            """forward"""
            return self.self_att(x, axis=axis)

    # noinspection PyShadowingNames
    def _forward_step(*, model: _Net, extern_data: TensorDict):
        out = model(extern_data["data"], axis=time_dim)
        out.mark_as_default_output(shape=(batch_dim, time_dim, model.out_dim))

    run_model(extern_data, lambda *, epoch, step: _Net(), _forward_step)


def test_self_attention_to_pure_torch():
    # test whether the torch and returnn implementation of the mhsa layer are equivalent
    import torch
    import returnn.frontend as rf
    from returnn.tensor import Dim

    # torch.backends.mha.set_fastpath_enabled(False)

    rf.select_backend_torch()
    rf.init_forward_step_run_ctx()
    rf.set_random_seed(1)

    batch_dim = Dim(3, name="batch")
    spatial_dim = Dim(11, name="spatial")
    out_dim = Dim(54, name="out")
    num_heads = 2

    random_opts = {"distribution": "normal", "dtype": "float32"}
    rf_input = rf.random(dims=[batch_dim, spatial_dim, out_dim], **random_opts)
    qkv_weight = rf.random(dims=[out_dim, 3 * out_dim], **random_opts)
    qkv_bias = rf.random(dims=[3 * out_dim], **random_opts)
    proj_weight = rf.random(dims=[out_dim.copy(match_priority=1), out_dim], **random_opts)
    proj_bias = rf.random(dims=[out_dim], **random_opts)

    rf_mhsa = rf.SelfAttention(
        in_dim=out_dim,
        proj_dim=out_dim,
        key_dim_total=out_dim,
        value_dim_total=out_dim,
        num_heads=num_heads,
    )
    rf_mhsa.qkv.weight.initial = qkv_weight
    rf_mhsa.qkv.bias.initial = qkv_bias
    rf_mhsa.proj.weight.initial = proj_weight
    rf_mhsa.proj.bias.initial = proj_bias

    torch_input = rf_input.raw_tensor
    torch_mhsa = torch.nn.MultiheadAttention(
        out_dim.dimension,
        num_heads,
        batch_first=True,
    )
    torch_mhsa.load_state_dict(
        {
            "in_proj_weight": qkv_weight.raw_tensor.reshape(
                out_dim.dimension, num_heads, 3, out_dim.dimension // num_heads
            )
            .permute(2, 1, 3, 0)
            .reshape(-1, out_dim.dimension),
            "in_proj_bias": qkv_bias.raw_tensor.reshape(num_heads, 3, out_dim.dimension // num_heads)
            .permute(1, 0, 2)
            .reshape(-1),
            "out_proj.weight": proj_weight.raw_tensor.reshape(
                num_heads, out_dim.dimension // num_heads, out_dim.dimension
            )
            .permute(2, 0, 1)
            .reshape(-1, out_dim.dimension),
            "out_proj.bias": proj_bias.raw_tensor,
        }
    )
    torch_mhsa.eval()

    rf_output = rf_mhsa(rf_input, axis=spatial_dim)
    torch_output, torch_attn_weights = torch_mhsa(torch_input, torch_input, torch_input, key_padding_mask=None)

    print("RF output")
    print(rf_output.raw_tensor)
    print(rf_output.raw_tensor.shape)
    print("---------------------------")
    print("Torch output")
    print(torch_output)
    print(torch_output.shape)

    torch.testing.assert_allclose(rf_output.raw_tensor, torch_output, atol=1e-3, rtol=1e-4)


def test_causal_self_attention():
    from returnn.tensor import single_step_dim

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
            self.self_att = rf.CausalSelfAttention(
                in_dim=in_dim,
                proj_dim=Dim(5, name="out"),
                key_dim_total=Dim(21, name="key-dim-total"),
                value_dim_total=Dim(33, name="value-dim-total"),
                num_heads=3,
            )
            self.out_dim = self.self_att.out_dim

        def __call__(self, x: Tensor, *, axis: Dim) -> Tensor:
            """forward"""

            def _body(_x: Tensor, _state: rf.State) -> Tuple[Tensor, rf.State]:
                _y, _state.self_att = self.self_att(_x, axis=single_step_dim, state=_state.self_att)
                return _y, _state

            y, _, _ = rf.scan(
                spatial_dim=axis,
                xs=x,
                body=_body,
                ys=Tensor("y", dims=[batch_dim, self.out_dim], dtype="float32"),
                initial=rf.State(self_att=self.self_att.default_initial_state(batch_dims=[batch_dim])),
            )
            return y

    # noinspection PyShadowingNames
    def _forward_step(*, model: _Net, extern_data: TensorDict):
        out = model(extern_data["data"], axis=time_dim)
        out.mark_as_default_output(shape=(batch_dim, time_dim, model.out_dim))

    run_model(
        extern_data,
        lambda *, epoch, step: _Net(),
        _forward_step,
        # TF needs TensorArray unstack, not implemented yet
        test_tensorflow=False,
    )


def test_rotary_embedding():
    import torch
    from transformers.models.llama.modeling_llama import LlamaConfig, LlamaRotaryEmbedding

    config = LlamaConfig(
        vocab_size=11,
        hidden_size=64,
        intermediate_size=64 * 4,
        num_hidden_layers=2,
        num_attention_heads=2,
        max_position_embeddings=128,
    )
    model_hf = LlamaRotaryEmbedding(config=config)

    rf.select_backend_torch()
    rf.set_random_seed(42)

    batch_dim = Dim(3, name="batch")
    seq_dim = Dim(rf.random_uniform([batch_dim], minval=7, maxval=13, dtype="int32"), name="seq")
    model_head_dim = Dim(config.hidden_size // config.num_attention_heads, name="model_head")

    # base is a bit different in rf.sinusoidal_positional_encoding (like the original)
    # vs how it's used for RoPE.
    # log(base) / (dim / 2 - 1) = log(10_000) * 2 / dim
    # <=> log(base) = log(10_000) * (dim / 2 - 1) * 2 / dim = log(10_000) * (1 - 2 / dim)
    # <=> base = 10_000 ** (1 - 2 / dim)
    out_rf = rf.sinusoidal_positional_encoding(
        spatial_dim=seq_dim, feat_dim=model_head_dim, base=10_000 ** (1 - 2 / model_head_dim.dimension)
    )
    print("out_rf:", out_rf)
    # For the comparison below.
    out_rf = rf.expand_dim(out_rf, batch_dim)
    out_rf = out_rf.copy_transpose((batch_dim, seq_dim, model_head_dim))
    # Split the sin/cos for the comparison below.
    out_rf_sin, out_rf_cos = rf.split(out_rf, axis=model_head_dim, out_dims=[model_head_dim.div_left(2)] * 2)
    print("out_rf':", out_rf_sin, out_rf_cos)

    position_ids = rf.expand_dim(rf.range_over_dim(seq_dim), batch_dim)  # LlamaRotaryEmbedding wants this
    out_hf_cos, out_hf_sin = model_hf(
        torch.zeros(()), position_ids=position_ids.copy_compatible_to_dims_raw((batch_dim, seq_dim))
    )
    print("out_hf:", out_hf_sin, out_hf_cos)
    # The values are just repeated. Cut off the second half for comparison.
    out_hf_cos = out_hf_cos[:, :, : out_hf_cos.shape[-1] // 2]
    out_hf_sin = out_hf_sin[:, :, : out_hf_sin.shape[-1] // 2]
    print("out_hf':", out_hf_sin, out_hf_cos)

    assert out_rf_sin.raw_tensor.shape == out_hf_sin.shape
    assert out_rf_cos.raw_tensor.shape == out_hf_cos.shape
    torch.testing.assert_allclose(out_rf_sin.raw_tensor, out_hf_sin)
    torch.testing.assert_allclose(out_rf_cos.raw_tensor, out_hf_cos)


def test_apply_rope():
    """Check that the torch backend's apply_rope matches the reference :func:`_apply_rope_real`."""
    import torch

    # noinspection PyProtectedMember
    from returnn.frontend.attention import _apply_rope, _apply_rope_real

    rf.select_backend_torch()
    rf.set_random_seed(42)

    batch_dim_ = Dim(3, name="batch")
    time_dim = Dim(14, name="time")
    heads_dim = Dim(4, name="heads")
    feat_dim = Dim(64, name="feat")
    canonical_dims = (batch_dim_, time_dim, heads_dim, feat_dim)

    # Standard layout: feat_dim is last.
    x = rf.random_uniform([batch_dim_, time_dim, heads_dim, feat_dim])
    pos_enc = rf.sinusoidal_positional_encoding(spatial_dim=time_dim, feat_dim=feat_dim)

    out_torch = _apply_rope(x, pos_enc, feat_dim)
    out_ref = _apply_rope_real(x, pos_enc, feat_dim)

    torch.testing.assert_close(
        out_torch.copy_compatible_to_dims_raw(canonical_dims),
        out_ref.copy_compatible_to_dims_raw(canonical_dims),
    )

    # Non-standard layout: feat_dim is not last.
    x_t = x.copy_transpose([batch_dim_, feat_dim, time_dim, heads_dim])
    out_torch_t = _apply_rope(x_t, pos_enc, feat_dim)
    out_ref_t = _apply_rope_real(x_t, pos_enc, feat_dim)

    torch.testing.assert_close(
        out_torch_t.copy_compatible_to_dims_raw(canonical_dims),
        out_ref_t.copy_compatible_to_dims_raw(canonical_dims),
    )


def _check_rope_causal_self_att_vs_hf(*, rope_base: float = 10_000.0):
    import torch
    from returnn.util.pprint import pprint
    from returnn.util.debug import PyTracer, check_py_traces_rf_to_pt_equal

    # noinspection PyProtectedMember
    from returnn.frontend.attention import _apply_rope as rf_apply_rope
    from returnn.frontend.conversions.hf_llama import import_params_hf_llama_att_to_rf_rotary_att

    from transformers.models.llama.modeling_llama import (
        LlamaAttention,
        LlamaRotaryEmbedding,
        LlamaConfig,
        apply_rotary_pos_emb,
        eager_attention_forward,
    )

    config = LlamaConfig(
        vocab_size=11,
        hidden_size=64,
        intermediate_size=64 * 4,
        num_hidden_layers=2,
        num_attention_heads=2,
        max_position_embeddings=128,
        rope_theta=rope_base,
    )

    model_hf = LlamaAttention(config, layer_idx=0)

    rf.select_backend_torch()
    rf.set_random_seed(42)

    model_dim = Dim(config.hidden_size, name="model")
    model_rf = rf.RotaryPosCausalSelfAttention(
        in_dim=model_dim,
        proj_dim=model_dim,
        num_heads=config.num_attention_heads,
        key_dim_total=model_dim,
        value_dim_total=model_dim,
        with_bias=False,
        rope_base=rope_base,
    )
    import_params_hf_llama_att_to_rf_rotary_att(model_hf, model_rf)

    batch_dim = Dim(3, name="batch")
    seq_dim = Dim(rf.random_uniform([batch_dim], minval=7, maxval=13, dtype="int32"), name="seq")
    in_ = rf.random_uniform([batch_dim, seq_dim, model_dim])
    in_.name = "input"

    # noinspection PyProtectedMember
    from returnn.frontend.attention import _sinusoidal_positional_encoding_cache

    # Make sure sinusoidal_encoding really runs inside the trace:
    # the cache also hits across equal-valued dims (from earlier tests in this process).
    _sinusoidal_positional_encoding_cache._lru_cache.cache_clear()

    from returnn.config import Config, global_config_ctx

    # the trace compares the energies of the generic path, which the fused kernel never computes
    with PyTracer(
        [
            rf.RotaryPosCausalSelfAttention.__call__,
            rf.sinusoidal_encoding,
            Backend.scaled_dot_product_attention,
            rf_apply_rope,
        ],
        (Tensor, Dim),
    ) as trace_rf, global_config_ctx(Config({"rf_fused_causal_attention": False})):
        out_rf, _ = model_rf(in_, axis=seq_dim, state=model_rf.default_initial_state(batch_dims=[batch_dim]))
        out_rf = out_rf.copy_transpose((batch_dim, seq_dim, model_dim))
    pprint(trace_rf.captured_locals)

    position_ids = rf.expand_dim(rf.range_over_dim(seq_dim), batch_dim)  # LlamaRotaryEmbedding wants this
    with PyTracer(
        [LlamaAttention.forward, LlamaRotaryEmbedding.forward, apply_rotary_pos_emb, eager_attention_forward],
        torch.Tensor,
    ) as trace_hf:
        # causal_mask code copied from LlamaAttention
        sequence_length = target_length = in_.raw_tensor.shape[1]
        causal_mask = torch.full(
            (sequence_length, target_length),
            fill_value=torch.finfo(in_.raw_tensor.dtype).min,
            dtype=in_.raw_tensor.dtype,
            device=in_.raw_tensor.device,
        )
        causal_mask = torch.triu(causal_mask, diagonal=1)
        cache_position = torch.arange(0, in_.raw_tensor.shape[1], device=in_.raw_tensor.device)
        causal_mask *= torch.arange(target_length, device=cache_position.device) > cache_position.reshape(-1, 1)
        causal_mask = causal_mask[None, None, :, :].expand(in_.raw_tensor.shape[0], 1, -1, -1)
        rotary_emb = LlamaRotaryEmbedding(config=config)
        position_embeddings = rotary_emb(
            torch.zeros(()), position_ids=position_ids.copy_compatible_to_dims_raw((batch_dim, seq_dim))
        )
        out_hf, *_ = model_hf(in_.raw_tensor, attention_mask=causal_mask, position_embeddings=position_embeddings)
    pprint(trace_hf.captured_locals)

    print("First HF att weight tensor:")
    print(trace_hf.captured_locals[LlamaAttention.forward][0]["attn_weights"][-1][0, 0, 0].detach().numpy())

    check_py_traces_rf_to_pt_equal(
        trace_rf.captured_locals,
        trace_hf.captured_locals,
        [
            (
                (rf.RotaryPosCausalSelfAttention.__call__, 0, "q", 0),
                # input: batch_dim, seq_dim, model_dim
                # input_shape: batch_dim, seq_dim
                # HF query_states': (batch_dim, seq_dim, num_heads, self.head_dim),
                #   then transposed to (batch_dim, num_heads, seq_dim, self.head_dim)
                (LlamaAttention.forward, 0, "query_states", 0),
                lambda x, *, name, **_: rf.convert_to_tensor(
                    # reorder complex numbers
                    x.reshape(*x.shape[:-1], 2, -1).transpose(-1, -2).flatten(-2),
                    dims=(batch_dim, model_rf.num_heads, seq_dim, model_rf.key_dim_per_head),
                    name=name,
                ),
            ),
            (
                (rf.RotaryPosCausalSelfAttention.__call__, 0, "k", 0),
                (LlamaAttention.forward, 0, "key_states", 0),
                lambda x, *, name, **_: rf.convert_to_tensor(
                    # reorder complex numbers
                    x.reshape(*x.shape[:-1], 2, -1).transpose(-1, -2).flatten(-2),
                    dims=(batch_dim, model_rf.num_heads, seq_dim, model_rf.key_dim_per_head),
                    name=name,
                ),
            ),
            (
                (rf.sinusoidal_encoding, 0, "div_term", 0),
                (LlamaRotaryEmbedding.forward, 0, "inv_freq_expanded", 0),
                lambda x, *, name, **_: rf.convert_to_tensor(
                    x[0, :, 0], dims=[model_rf.key_dim_per_head.div_left(2)], name=name
                ),
            ),
            (
                (rf.sinusoidal_encoding, 0, "arg_sin", 0),
                (LlamaRotaryEmbedding.forward, 0, "freqs", 0),
                lambda x, *, name, resolve_dim, **_: rf.convert_to_tensor(
                    x[0],
                    dims=(resolve_dim("arg_sin.dims[0]"), model_rf.key_dim_per_head.div_left(2)),
                    name=name,
                ),
            ),
            (
                (rf.RotaryPosCausalSelfAttention.__call__, 0, "q", -1),
                (LlamaAttention.forward, 0, "query_states", -1),
                lambda x, *, name, **_: rf.convert_to_tensor(
                    x.reshape(*x.shape[:-1], 2, -1).transpose(-1, -2).flatten(-2),
                    dims=(batch_dim, model_rf.num_heads, seq_dim, model_rf.key_dim_per_head),
                    name=name,
                ),
            ),
            (
                (Backend.scaled_dot_product_attention, 0, "energy", 0),
                (eager_attention_forward, 0, "attn_weights", 0),
                (batch_dim, model_rf.num_heads, seq_dim, "kv_spatial_dim"),
            ),
            (
                (Backend.scaled_dot_product_attention, 0, "att_weights", 0),
                (LlamaAttention.forward, 0, "attn_weights", -1),
                (batch_dim, model_rf.num_heads, seq_dim, "kv_spatial_dim"),
            ),
            (
                (Backend.scaled_dot_product_attention, 0, "att", 0),
                (LlamaAttention.forward, 0, "attn_output", 0),
                (batch_dim, seq_dim, model_rf.num_heads, model_rf.value_dim_per_head),
            ),
        ],
    )

    print("Final check...")
    assert out_rf.raw_tensor.shape == out_hf.shape
    torch.testing.assert_close(out_rf.raw_tensor, out_hf)
    print("  all matched!")


def test_rope_causal_self_att():
    _check_rope_causal_self_att_vs_hf()


def test_rope_causal_self_att_rope_base():
    _check_rope_causal_self_att_vs_hf(rope_base=1_000_000.0)


def test_causal_self_att_variants_single_step_vs_full_seq():
    from returnn.tensor import single_step_dim

    time_dim = Dim(Tensor("time", [batch_dim], dtype="int32"))
    in_dim = Dim(7 * 2, name="in")
    extern_data = TensorDict(
        {
            "data": Tensor("data", [batch_dim, time_dim, in_dim], dtype="float32"),
        }
    )

    # noinspection PyShadowingNames
    def _forward_step(*, model: Union[rf.CausalSelfAttention], extern_data: TensorDict):
        x = extern_data["data"]

        out_seq_level, _ = model(x, axis=time_dim)
        out_seq_level.mark_as_output("out_seq_level", shape=[batch_dim, time_dim, model.out_dim])

        out_seq_level_explicit_initial_state, _ = model(
            x, axis=time_dim, state=model.default_initial_state(batch_dims=[batch_dim])
        )
        out_seq_level_explicit_initial_state.mark_as_output(
            "out_seq_level_explicit_initial_state", shape=[batch_dim, time_dim, model.out_dim]
        )

        def _body(
            _x: Tensor, _state: Union[rf.CausalSelfAttentionState]
        ) -> Tuple[Tensor, Union[rf.CausalSelfAttentionState]]:
            return model(_x, axis=single_step_dim, state=_state)

        out_single_steps, _, _ = rf.scan(
            spatial_dim=time_dim,
            xs=x,
            body=_body,
            ys=Tensor("y", dims=[batch_dim, model.out_dim], dtype="float32"),
            initial=model.default_initial_state(batch_dims=[batch_dim]),
        )
        out_single_steps.mark_as_output("out_single_steps", shape=[batch_dim, time_dim, model.out_dim])

    common_opts = dict(
        in_dim=in_dim,
        proj_dim=Dim(5, name="out"),
        key_dim_total=Dim(21 * 2, name="key-dim-total"),
        value_dim_total=Dim(33, name="value-dim-total"),
        num_heads=3,
    )

    def _make_causal_self_att(**_kwargs):
        return rf.CausalSelfAttention(**common_opts)

    def _make_rope_causal_self_att(**_kwargs):
        return rf.RotaryPosCausalSelfAttention(**common_opts)

    def _make_rope_causal_self_att_rope_base(**_kwargs):
        return rf.RotaryPosCausalSelfAttention(**common_opts, rope_base=1_000_000.0)

    def _make_rel_pos_causal_self_att(**_kwargs):
        return rf.RelPosCausalSelfAttention(**common_opts)

    models = [
        _make_causal_self_att,
        _make_rope_causal_self_att,
        _make_rope_causal_self_att_rope_base,
        _make_rel_pos_causal_self_att,
    ]

    for get_model in models:
        print("> Testing model:", get_model.__name__)
        res = run_model(
            extern_data,
            get_model,
            _forward_step,
            # TF needs TensorArray unstack, not implemented yet
            test_tensorflow=False,
        )

        # Check that the single-step and the seq-level output are the same.
        res_seq_level = res.data["out_seq_level"].raw_tensor
        for key in ["out_seq_level_explicit_initial_state", "out_single_steps"]:
            res_other = res.data[key].raw_tensor
            assert res_seq_level.shape == res_other.shape
            numpy.testing.assert_allclose(
                res_other, res_seq_level, atol=1e-5, rtol=1e-5, err_msg=f"output {key} differs"
            )


def test_relative_positional_encoding():
    time_dim = Dim(Tensor("time", [batch_dim], dtype="int32"))
    in_dim = Dim(8, name="in")
    extern_data = TensorDict(
        {
            "data": Tensor("data", [batch_dim, time_dim, in_dim], dtype="float32"),
        }
    )

    class _Net(rf.Module):
        def __call__(self, x: Tensor, *, axis: Dim) -> Tuple[Tensor, Dim]:
            x, dim = rf.relative_positional_encoding(
                key_value_spatial_dim=axis, query_spatial_dim=axis, feat_dim=in_dim, device=x.device
            )
            return x, dim

    # noinspection PyShadowingNames
    def _forward_step(*, model: _Net, extern_data: TensorDict):
        out, dim = model(extern_data["data"], axis=time_dim)
        out.mark_as_default_output(shape=(dim, in_dim))

    run_model(extern_data, lambda *, epoch, step: _Net(), _forward_step)


def test_relative_positional_encoding_cross():
    enc_spatial_dim = Dim(Tensor("enc_spatial", [batch_dim], dtype="int32"))
    dec_spatial_dim = Dim(Tensor("dec_spatial", [batch_dim], dtype="int32"))
    in_dim = Dim(8, name="in")
    extern_data = TensorDict(
        {
            "enc": Tensor("enc", [batch_dim, enc_spatial_dim, in_dim], dtype="float32"),
            "dec": Tensor("dec", [batch_dim, dec_spatial_dim, in_dim], dtype="float32"),
        }
    )

    # noinspection PyShadowingNames
    def _forward_step(**_kwargs):
        out, dim = rf.relative_positional_encoding(
            key_value_spatial_dim=enc_spatial_dim, query_spatial_dim=dec_spatial_dim, feat_dim=in_dim
        )
        out.mark_as_default_output(shape=(dim, in_dim))

    run_model(extern_data, lambda **_kwargs: rf.Module(), _forward_step)


def test_rel_pos_self_attention():
    time_dim = Dim(Tensor("time", [batch_dim], dtype="int32"))
    in_dim = Dim(8, name="in")
    extern_data = TensorDict(
        {
            "data": Tensor("data", [batch_dim, time_dim, in_dim], dtype="float32"),
        }
    )
    check_batching = False

    class _Net(rf.Module):
        def __init__(self):
            super().__init__()
            self.self_att = rf.RelPosSelfAttention(
                in_dim=in_dim,
                proj_dim=Dim(5, name="out"),
                key_dim_total=Dim(21, name="key-dim-total"),
                value_dim_total=Dim(33, name="value-dim-total"),
                num_heads=3,
            )
            self.out_dim = self.self_att.out_dim

        def __call__(self, x: Tensor, *, axis: Dim) -> Tensor:
            """forward"""
            nonlocal check_batching
            if check_batching:
                assert rf.is_executing_eagerly()
                assert batch_dim in x.dims and axis != batch_dim
                y = self.self_att(x, axis=axis)
                for b in range(batch_dim.get_dim_value()):
                    x_b = rf.gather(x, axis=batch_dim, indices=b)
                    assert batch_dim in axis.dyn_size_ext.dims  # current assumption...
                    seq_len = rf.gather(axis.dyn_size_ext, axis=batch_dim, indices=b)
                    axis_b = Dim(seq_len, name=f"time_b{b}")
                    # Note: The current order (replace_dim and then slice) is somewhat dependent
                    # on the current internal behavior of gather and replace_dim,
                    # which might change at some point...
                    x_b, _ = rf.replace_dim(x_b, in_dim=axis, out_dim=axis_b)
                    x_b, _ = rf.slice(x_b, axis=axis_b, start=0, end=seq_len, out_dim=axis_b)
                    y_b = self.self_att(x_b, axis=axis_b)
                    y_b_ = rf.gather(y, axis=batch_dim, indices=b)
                    y_b_, _ = rf.replace_dim(y_b_, in_dim=axis, out_dim=axis_b)
                    y_b_, _ = rf.slice(y_b_, axis=axis_b, start=0, end=seq_len, out_dim=axis_b)
                    y_b_ = y_b_.copy_transpose(y_b.dims)
                    # Assuming PyTorch...
                    np.testing.assert_almost_equal(
                        y_b.raw_tensor.cpu().detach().numpy(), y_b_.raw_tensor.cpu().detach().numpy(), decimal=5
                    )
                return y

            return self.self_att(x, axis=axis)

    # noinspection PyShadowingNames
    def _forward_step(*, model: _Net, extern_data: TensorDict):
        out = model(extern_data["data"], axis=time_dim)
        out.mark_as_default_output(shape=(batch_dim, time_dim, model.out_dim))

    run_model(extern_data, lambda *, epoch, step: _Net(), _forward_step)
    check_batching = True
    run_model(extern_data, lambda *, epoch, step: _Net(), _forward_step, test_tensorflow=False)


def test_rel_pos_self_attention_band():
    # A query attends only the keys in [i - left_context, i + lookahead], the mask of a streaming encoder.
    # That is structure a backend can use, where a boolean mask over (queries, keys) is the full lattice,
    # which is what a hand-built band costs today.
    # It must match the explicit masked energies, causal, with a left context and with a lookahead,
    # and without a band it must stay what it was.
    import torch

    rf.select_backend_torch()
    n = 6
    time, kv_time = Dim(n, name="time"), Dim(n, name="kv_time")
    heads, feat, v_feat = Dim(2, name="heads"), Dim(4, name="feat"), Dim(3, name="v_feat")
    pos_dim = Dim(2 * n - 1, name="pos")
    gen = torch.Generator().manual_seed(51)

    def _t(name, dims, *shape):
        t = Tensor(name, dims=dims, dtype="float32")
        t.raw_tensor = torch.randn(*shape, generator=gen)
        return t

    q = _t("q", (time, heads, feat), n, 2, 4)
    k = _t("k", (kv_time, heads, feat), n, 2, 4)
    v = _t("v", (kv_time, heads, v_feat), n, 2, 3)
    pos_emb = _t("pos_emb", (pos_dim, feat), 2 * n - 1, 4)
    bias_u = _t("bias_u", (heads, feat), 2, 4)
    bias_v = _t("bias_v", (heads, feat), 2, 4)
    scale = 4**-0.5
    rel = torch.arange(n)[None, :] - torch.arange(n)[:, None]

    def _ref(left, ahead):
        energy = torch.einsum("ihd,jhd->hij", q.raw_tensor + bias_u.raw_tensor, k.raw_tensor)
        energy = energy + torch.einsum(
            "ihd,ijd->hij", q.raw_tensor + bias_v.raw_tensor, pos_emb.raw_tensor[rel + n - 1]
        )
        allowed = torch.ones(n, n, dtype=torch.bool) if ahead is None else rel <= ahead
        if left is not None:
            allowed = allowed & (rel >= -left)
        energy = torch.where(allowed[None], energy * scale, torch.full_like(energy, float("-inf")))
        return torch.einsum("hij,jhd->ihd", torch.softmax(energy, dim=-1), v.raw_tensor)

    kwargs = dict(
        pos_bias_u=bias_u,
        pos_bias_v=bias_v,
        att_dropout=0.0,
        att_dropout_broadcast=False,
        v_feat_dim=v_feat,
        qk_feat_dim=feat,
        kv_spatial_dim=kv_time,
        query_spatial_dim=time,
        pos_emb_spatial_dim=pos_dim,
    )
    order = (time, heads, v_feat)
    for left, ahead in ((None, None), (None, 0), (2, 0), (None, 2), (3, 1)):
        att = Backend.rel_pos_self_attention(q, k, v, pos_emb, left_context=left, lookahead=ahead, **kwargs)
        torch.testing.assert_close(att.copy_transpose(order).raw_tensor, _ref(left, ahead), msg=f"{left} {ahead}")
    plain = Backend.rel_pos_self_attention(q, k, v, pos_emb, **kwargs)
    torch.testing.assert_close(plain.copy_transpose(order).raw_tensor, _ref(None, None))


def test_sinusoidal_positional_encoding():
    time_dim = Dim(Tensor("time", [batch_dim], dtype="int32"))
    feat_dim = Dim(8, name="feat")
    extern_data = TensorDict(
        {
            "data": Tensor("data", [batch_dim, time_dim, feat_dim], dtype="float32"),
        }
    )

    def _forward_step(**_kwargs):
        out = rf.sinusoidal_positional_encoding(spatial_dim=time_dim, feat_dim=feat_dim)
        out.mark_as_default_output(shape=(time_dim, feat_dim))

    res = run_model(extern_data, lambda *, epoch, step: rf.Module(), _forward_step)

    from returnn.tf.util import basic as tf_util

    with tf_scope() as session:
        tf_ref = tf_util.get_positional_encoding(
            num_channels=feat_dim.dimension, length=res.data["output"].raw_tensor.shape[0]
        )
        tf_ref_v = session.run(tf_ref)

    np.testing.assert_almost_equal(res.data["output"].raw_tensor, tf_ref_v, decimal=5)


def test_CausalSelfAttention():
    time_dim = Dim(Tensor("time", [batch_dim], dtype="int32"))
    feat_dim = Dim(8, name="feat")
    key_dim = Dim(6, name="key")
    value_dim = Dim(10, name="value")
    extern_data = TensorDict(
        {
            "data": Tensor("data", [batch_dim, time_dim, feat_dim], dtype="float32"),
        }
    )

    def _forward_step(*, model: rf.CausalSelfAttention, extern_data: TensorDict):
        data = extern_data["data"]
        data.mark_as_output("data", shape=[batch_dim, time_dim, feat_dim])
        time_dim.dyn_size_ext.mark_as_output("seq_len", shape=[batch_dim])
        out, _ = model(data, axis=time_dim)
        out.mark_as_default_output(shape=(batch_dim, time_dim, value_dim))
        model.qkv.weight.mark_as_output("qkv_weight", shape=[feat_dim, 2 * key_dim + value_dim])

    res = run_model(
        extern_data,
        lambda *, epoch, step: rf.CausalSelfAttention(
            in_dim=feat_dim,
            proj_dim=None,
            key_dim_total=key_dim,
            value_dim_total=value_dim,
            num_heads=2,
            with_bias=False,
        ),
        _forward_step,
        # Some problem with dimension tags currently in the TF-layers-dict backend...
        # Anyway, we compare to the TF SelfAttentionLayer with attention_left_only=True below.
        test_tensorflow=False,
    )

    extern_data.reset_content()

    with tf_scope() as session:
        from returnn.tf.network import TFNetwork, ExternData

        net_dict = {
            "self_att": {
                "class": "self_attention",
                "from": "data",
                "num_heads": 2,
                "total_key_dim": key_dim.dimension,
                "attention_left_only": True,
                "out_dim": value_dim,
                "is_output_layer": True,
            }
        }
        net = TFNetwork(
            extern_data=ExternData(
                {
                    "data": {
                        "dims": [batch_dim, time_dim, feat_dim],
                        "time_dim_axis": 1,
                        "feature_dim_axis": 2,
                        "dtype": "float32",
                        "version": 1,
                    }
                }
            )
        )
        net.construct_from_dict(net_dict)
        layer = net.get_default_output_layer()
        layer.params["QKV"].load(res.data["qkv_weight"].raw_tensor, session=session)
        out = layer.output.copy_transpose([batch_dim, time_dim, value_dim]).copy_masked(0.0)

        out_tf_v = session.run(
            out.raw_tensor,
            feed_dict={
                net.extern_data.data["data"].placeholder: res.data["data"].raw_tensor,
                net.extern_data.data["data"].dims[1].dyn_size_ext.raw_tensor: res.data["seq_len"].raw_tensor,
            },
        )
        numpy.testing.assert_almost_equal(res.data["output"].raw_tensor, out_tf_v, decimal=5)


def test_causal_self_att_after_concat_state():
    """compare single step vs full seq vs half concat half"""
    time1_dim = Dim(Tensor("time1", [batch_dim], dtype="int32"))
    time2_dim = Dim(Tensor("time2", [batch_dim], dtype="int32"))
    feat_dim = Dim(8, name="feat")
    key_dim = Dim(6, name="key")
    value_dim = Dim(10, name="value")
    extern_data = TensorDict(
        {
            "data1": Tensor("data1", [batch_dim, time1_dim, feat_dim], dtype="float32"),
            "data2": Tensor("data2", [batch_dim, time2_dim, feat_dim], dtype="float32"),
        }
    )

    def _forward_step(*, model: rf.CausalSelfAttention, extern_data: TensorDict):
        data1, data2 = extern_data["data1"], extern_data["data2"]
        data, time_dim = rf.concat((data1, time1_dim), (data2, time2_dim))

        # First on the whole sequence
        out, _ = model(data, axis=time_dim)
        out.mark_as_default_output(shape=(batch_dim, time_dim, value_dim))

        # Now step-by-step
        state = model.default_initial_state(batch_dims=[batch_dim])
        res = []
        for t in range(time_dim.get_dim_value()):
            x_t = rf.gather(data, axis=time_dim, indices=t)
            res_t, state = model(x_t, axis=single_step_dim, state=state)
            res.append(res_t)
        res_, _ = rf.stack(res, out_dim=time_dim)
        res_.mark_as_output("out_single_steps", shape=(batch_dim, time_dim, value_dim))

        # Now concat the two halves
        res1, state = model(data1, axis=time1_dim)
        res2, _ = model(data2, axis=time2_dim, state=state)
        res_, _ = rf.concat((res1, time1_dim), (res2, time2_dim), out_dim=time_dim)
        res_.mark_as_output("out_concat_two", shape=(batch_dim, time_dim, value_dim))

    res = run_model(
        extern_data,
        lambda **_kwargs: rf.CausalSelfAttention(
            in_dim=feat_dim,
            proj_dim=None,
            key_dim_total=key_dim,
            value_dim_total=value_dim,
            num_heads=2,
            with_bias=False,
        ),
        _forward_step,
        test_tensorflow=False,
    )
    out_whole = res["output"].raw_tensor
    out_single_steps = res["out_single_steps"].raw_tensor
    out_concat_two = res["out_concat_two"].raw_tensor
    np.testing.assert_allclose(out_whole, out_single_steps, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(out_whole, out_concat_two, atol=1e-5, rtol=1e-5)


def test_causal_self_att_bounded_cache_overflow_fails():
    # Bounded KV cache at its capacity: the last free slot is written,
    # and a step beyond must fail instead of advancing the length over a lost entry.
    import torch

    rf.select_backend_torch()
    batch = Dim(2, name="batch")
    model_dim = Dim(8, name="model")
    capacity = 2
    with rf.set_default_device_ctx("cpu"):
        rf.set_random_seed(42)
        att = rf.CausalSelfAttention(
            model_dim, proj_dim=model_dim, key_dim_total=model_dim, value_dim_total=model_dim, num_heads=2
        )
        x = Tensor("x", [batch, model_dim], dtype="float32", raw_tensor=torch.randn(2, 8))

        def _state(length: int):
            state = att.default_initial_state(batch_dims=[batch], capacity=capacity)
            lens = Tensor("hist_len", [batch], dtype="int32", raw_tensor=torch.full((2,), length, dtype=torch.int32))
            hist_dim = Dim(lens, name="self_att_hist", capacity=capacity)
            state.k_accum, _ = rf.replace_dim(state.k_accum, in_dim=state.accum_axis, out_dim=hist_dim)
            state.v_accum, _ = rf.replace_dim(state.v_accum, in_dim=state.accum_axis, out_dim=hist_dim)
            state.accum_axis = hist_dim
            return state

        _, new_state = att(x, axis=single_step_dim, state=_state(capacity - 1))
        assert new_state.accum_axis.dyn_size_ext.raw_tensor.tolist() == [capacity, capacity]
        k_raw = new_state.k_accum.copy_transpose(
            [batch, new_state.accum_axis, att.num_heads, att.key_dim_per_head]
        ).raw_tensor
        assert (k_raw[:, capacity - 1] != 0).any() and (k_raw[:, : capacity - 1] == 0).all()
        try:
            att(x, axis=single_step_dim, state=_state(capacity))
        except (IndexError, RuntimeError) as exc:
            print("expected error:", exc)
        else:
            raise AssertionError("write beyond the KV cache capacity did not fail")


def test_causal_self_attention_static_traceable_bound():
    """
    Bound-shape regime (static traceable): the causal hist kv dim gets its capacity
    from the axis capacity, so the seq mask stays static-shaped
    (no data-dependent size read -- illegal under tracing / CUDA-graph capture).
    Same numbers as the eager run on the valid frames.
    """
    import torch

    rf.select_backend_torch()
    batch = Dim(3, name="batch")
    time_dim = Dim(Tensor("time", [batch], dtype="int32", raw_tensor=torch.tensor([5, 4, 2], dtype=torch.int32)))
    time_dim.capacity = 5  # == the padded size below, so both runs see the same shapes
    in_dim = Dim(8, name="in")
    with rf.set_default_device_ctx("cpu"):
        rf.set_random_seed(42)
        att = rf.CausalSelfAttention(
            in_dim,
            proj_dim=Dim(8, name="proj"),
            key_dim_total=Dim(8, name="key"),
            value_dim_total=Dim(8, name="value"),
            num_heads=2,
            att_dropout=0.0,
        )
        x = Tensor("x", [batch, time_dim, in_dim], dtype="float32")
        x.raw_tensor = torch.randn(3, 5, 8, generator=torch.Generator().manual_seed(1))
        out_eager, _ = att(x, axis=time_dim)
        with rf.set_static_traceable_ctx():
            out_bound, _ = att(x, axis=time_dim)
        mask = rf.sequence_mask([batch, time_dim], device="cpu")
        zero = rf.zeros((), dtype="float32")
        a = rf.where(mask, out_eager, zero).copy_transpose(out_bound.dims).raw_tensor
        b = rf.where(mask, out_bound, zero).copy_transpose(out_bound.dims).raw_tensor
        torch.testing.assert_close(a, b)


def test_dot_attention_keys_dims_not_in_query():
    # Keys have a dim (here: batch) which the query does not have,
    # e.g. a flat query (implicit batch) attending to batched keys.
    # The query-spatial inference must only remove dims actually present in the query;
    # it crashed in remaining_dims (ValueError list.remove) on the keys-only dim before.
    import torch

    batch = Dim(2, name="batch_keys_only")
    kv_time = Dim(5, name="kv_time")
    feat = Dim(8, name="feat")
    q_flat = Dim(4, name="q_flat")
    gen = torch.Generator().manual_seed(42)
    query = Tensor("q", dims=(q_flat, feat), dtype="float32")
    query.raw_tensor = torch.randn(4, 8, generator=gen)
    keys = Tensor("k", dims=(batch, kv_time, feat), dtype="float32")
    keys.raw_tensor = torch.randn(2, 5, 8, generator=gen)
    values = Tensor("v", dims=(batch, kv_time, feat), dtype="float32")
    values.raw_tensor = torch.randn(2, 5, 8, generator=gen)
    att = rf.dot_attention(query, keys, values, key_dim=feat, axis=kv_time)
    assert att.dims_set == {q_flat, batch, feat}
    assert torch.isfinite(att.raw_tensor).all()


def test_dot_attention_self_att_axis_in_query():
    # axis in the query = (full) self-attention: each query position attends over all kv positions.
    # Must match the explicit replace_dim formulation.
    import torch

    batch = Dim(2, name="batch")
    time = Dim(5, name="time")
    feat = Dim(8, name="feat")
    gen = torch.Generator().manual_seed(43)
    x = {}
    for name in ("q", "k", "v"):
        t = Tensor(name, dims=(batch, time, feat), dtype="float32")
        t.raw_tensor = torch.randn(2, 5, 8, generator=gen)
        x[name] = t
    att = rf.dot_attention(x["q"], x["k"], x["v"], key_dim=feat, axis=time)
    assert att.dims_set == {batch, time, feat}
    kv_time = Dim(None, name="kv_time")
    k2, _ = rf.replace_dim(x["k"], in_dim=time, out_dim=kv_time)
    v2, _ = rf.replace_dim(x["v"], in_dim=time, out_dim=kv_time)
    att_ref = rf.dot_attention(x["q"], k2, v2, key_dim=feat, axis=kv_time)
    torch.testing.assert_close(
        att.copy_transpose((batch, time, feat)).raw_tensor,
        att_ref.copy_transpose((batch, time, feat)).raw_tensor,
    )


def test_causal_dot_attention_under_cuda_graph_capture():
    import torch
    import unittest

    if not torch.cuda.is_available():
        raise unittest.SkipTest("cuda only: real graph capture")
    rf.select_backend_torch()
    batch = Dim(3, name="batch")
    lens = Tensor("time", [batch], dtype="int32", raw_tensor=torch.tensor([5, 4, 2], dtype=torch.int32, device="cuda"))
    time_dim = Dim(lens, name="time", capacity=5)
    feat = Dim(8, name="feat")
    gen = torch.Generator().manual_seed(44)
    x = {}
    for name in ("q", "k", "v"):
        t = Tensor(name, dims=(batch, time_dim, feat), dtype="float32")
        t.raw_tensor = torch.randn(3, 5, 8, generator=gen).cuda()
        x[name] = t

    def _att():
        return rf.dot_attention(x["q"], x["k"], x["v"], key_dim=feat, axis=time_dim, causal_query_spatial_dim=time_dim)

    with rf.set_default_device_ctx("cuda"):
        ref = _att().copy_transpose((batch, time_dim, feat)).raw_tensor.clone()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side), rf.set_static_traceable_ctx():
            _att()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph), rf.set_static_traceable_ctx():
            out = _att()
        graph.replay()
        torch.cuda.synchronize()
        mask = rf.sequence_mask([batch, time_dim], device="cuda").copy_transpose((batch, time_dim)).raw_tensor
        got = out.copy_transpose((batch, time_dim, feat)).raw_tensor
        torch.testing.assert_close(
            torch.where(mask.unsqueeze(-1), got, torch.zeros_like(got)),
            torch.where(mask.unsqueeze(-1), ref, torch.zeros_like(ref)),
        )


def _grouped_attention_inputs(device: str = "cpu"):
    """queries and keys of two sequences, the keys in groups of three frames with a partial last group"""
    import torch

    batch = Dim(2, name="batch")
    heads, feat, v_feat = Dim(2, name="heads"), Dim(4, name="feat"), Dim(6, name="v_feat")

    def _time(name, lens):
        lens = torch.tensor(lens, dtype=torch.int32)
        return Dim(Tensor(f"{name}_lens", dims=[batch], dtype="int32", raw_tensor=lens), name=name)

    def _randn(*shape):
        return torch.randn(*shape, generator=gen).to(device)

    q_time, kv_time = _time("q_time", [4, 3]), _time("kv_time", [7, 5])
    gen = torch.Generator().manual_seed(44)
    query = Tensor("q", dims=(batch, q_time, heads, feat), dtype="float32", raw_tensor=_randn(2, 4, 2, 4))
    keys = Tensor("k", dims=(batch, kv_time, heads, feat), dtype="float32", raw_tensor=_randn(2, 7, 2, 4))
    values = Tensor("v", dims=(batch, kv_time, heads, v_feat), dtype="float32", raw_tensor=_randn(2, 7, 2, 6))
    query_group = Tensor("q_group", dims=(batch, q_time), dtype="int32")
    query_group.raw_tensor = torch.tensor([[0, 1, 2, 2], [0, 1, 1, 0]], dtype=torch.int32, device=device)
    key_group = rf.range_over_dim(kv_time, device=device) // 3
    return query, keys, values, query_group, key_group, (batch, q_time, kv_time, heads, feat, v_feat)


def test_dot_attention_groups_match_masked_energies():
    # A query attends only the keys of its own group ("equal") or of the groups up to its own ("less_equal"),
    # e.g. a label over the encoder frames of its chunk.
    # That is structure the backend can use, where a boolean mask over (queries, keys) is only the full lattice.
    # It must match the explicit composition with masked energies, also through the regrouped path
    # (max_group_size), with a partial last group and with padded keys and queries.
    import torch

    rf.select_backend_torch()
    query, keys, values, query_group, key_group, dims = _grouped_attention_inputs()
    batch, q_time, kv_time, heads, feat, v_feat = dims
    order = (batch, q_time, heads, v_feat)
    for mode, op in (("equal", "=="), ("less_equal", "<=")):
        allowed = rf.compare_bc(key_group, op, query_group)
        energy = rf.matmul(query * feat.dimension**-0.5, keys, reduce=feat)
        att_weights = rf.softmax(rf.where(allowed, energy, float("-inf")), axis=kv_time)
        ref = rf.matmul(att_weights, values, reduce=kv_time, use_mask=False).copy_transpose(order).raw_tensor
        for max_group_size in (None, 3) if mode == "equal" else (None,):
            att = rf.dot_attention(
                query,
                keys,
                values,
                key_dim=feat,
                axis=kv_time,
                query_group=query_group,
                key_group=key_group,
                group_mode=mode,
                max_group_size=max_group_size,
            )
            assert att.dims_set == set(order), (mode, max_group_size, att.dims)
            got = att.copy_transpose(order).raw_tensor
            for b, n in enumerate((4, 3)):
                torch.testing.assert_close(got[b, :n], ref[b, :n], msg=f"{mode} {max_group_size} seq {b}")


def test_dot_attention_groups_in_self_attention():
    # Query and keys share the time dim, and so do their groups.
    # The groups have to be compared across positions, not position by position, which would allow everything.
    # With zero queries and keys every allowed key gets the same weight, so the result is the mean of its values.
    import torch

    rf.select_backend_torch()
    time = Dim(4, name="time")
    feat, v_feat = Dim(2, name="feat"), Dim(1, name="v_feat")
    zeros = Tensor("qk", dims=(time, feat), dtype="float32", raw_tensor=torch.zeros(4, 2))
    values = Tensor("v", dims=(time, v_feat), dtype="float32", raw_tensor=torch.tensor([[1.0], [3.0], [10.0], [20.0]]))
    group = Tensor("group", dims=(time,), dtype="int32", raw_tensor=torch.tensor([0, 0, 1, 1], dtype=torch.int32))
    for mode, max_group_size, expected in (
        ("equal", None, [2.0, 2.0, 15.0, 15.0]),
        ("equal", 2, [2.0, 2.0, 15.0, 15.0]),
        ("less_equal", None, [2.0, 2.0, 8.5, 8.5]),
    ):
        att = rf.dot_attention(
            zeros,
            zeros,
            values,
            key_dim=feat,
            axis=time,
            query_group=group,
            key_group=group,
            group_mode=mode,
            max_group_size=max_group_size,
        )
        assert att.dims_set == {time, v_feat}, (mode, max_group_size, att.dims)
        got = att.copy_transpose((time, v_feat)).raw_tensor[:, 0].tolist()
        assert got == expected, (mode, max_group_size, got)


def test_dot_attention_groups_broadcast_over_the_key_batch():
    # Queries without the batch dim of the keys: their groups broadcast over it, with a group size as without.
    import torch

    rf.select_backend_torch()
    _, keys, values, _, _, dims = _grouped_attention_inputs()
    batch, _, kv_time, heads, feat, v_feat = dims
    q_flat = Dim(3, name="q_flat")
    gen = torch.Generator().manual_seed(45)
    query = Tensor("q", dims=(q_flat, heads, feat), dtype="float32", raw_tensor=torch.randn(3, 2, 4, generator=gen))
    query_group = Tensor(
        "q_group", dims=(q_flat,), dtype="int32", raw_tensor=torch.tensor([0, 1, 0], dtype=torch.int32)
    )
    key_group = rf.expand_dim(rf.range_over_dim(kv_time) // 3, dim=batch)
    opts = dict(key_dim=feat, axis=kv_time, query_group=query_group, key_group=key_group)
    order = (batch, q_flat, heads, v_feat)
    ref = rf.dot_attention(query, keys, values, **opts).copy_transpose(order).raw_tensor
    got = rf.dot_attention(query, keys, values, max_group_size=3, **opts).copy_transpose(order).raw_tensor
    torch.testing.assert_close(got, ref)
