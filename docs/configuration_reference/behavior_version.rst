.. _behavior_version:

====================
``behavior_version``
====================

Instead of maintaining different versions explicitly,
RETURNN has a ``behavior_version`` parameter to specify
the default behavior of the configuration,
as well as restricting the usage of legacy parameters/options.

This "version" number is not related anyhow to new features or bugfixes,
which are always added for all behavior versions.
Still, it may change the default parameters of certain features such as of available layers.

Each version change will be explicitly document here,
and the documentation is indented to always reflect
the recommended usage with the latest ``behavior_version``,
and not listing legacy/deprecated parameters.


Version History
---------------

Behavior version 42 (2026-10-07)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

On the PyTorch backend, RF causal attention without an attention mask tensor
(:func:`rf.dot_attention` with ``causal_query_spatial_dim``)
now goes through the fused kernel ``torch.nn.functional.scaled_dot_product_attention``,
which never materializes the attention energies and weights.
This covers :class:`rf.CausalSelfAttention` and :class:`rf.RotaryPosCausalSelfAttention`
on a full sequence.
The kernel computes the same function but reassociates the reduction,
so its values differ from the generic path within the float tolerance.
Where the kernel does not apply (e.g. with broadcast attention dropout, before PyTorch 2.0,
or with an explicit ``scale`` before PyTorch 2.1), the generic path runs as before.

There is also the global config option ``rf_fused_causal_attention: bool``
to override in both directions.

See PR `#1850 <https://github.com/rwth-i6/returnn/pull/1850>`__.

Behavior version 41 (2026-10-07)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With PyTorch distributed training (``torch_distributed``),
every eval dataset which supports sharding (:func:`Dataset.supports_sharding`)
and has the same random seed on every rank
is evaluated in shards over all ranks, instead of on rank 0 alone while the other ranks wait.
The eval datasets get the same random seed on every rank for this.
Every rank gets the same scores, see :ref:`multi_gpu`.

There is also the option ``eval_on_all_ranks: bool`` in ``torch_distributed``
to override in both directions.

See PR `#1855 <https://github.com/rwth-i6/returnn/pull/1855>`__.

Behavior version 40 (2026-10-11)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With ``weight_decay`` in the PyTorch backend optimizer,
params with at most one dim get no weight decay,
which covers the biases and the scale and shift of all normalization layers.
The default ``weight_decay_modules_blacklist`` is ``(torch.nn.Embedding, rf.Embedding)``.

Before, only params named ``bias`` and the params of ``torch.nn.LayerNorm`` and ``torch.nn.Embedding``
got no weight decay,
so e.g. the ``scale`` of :class:`rf.LayerNorm` and :class:`rf.RMSNorm`,
``gamma`` and ``beta`` of :class:`rf.BatchNorm` and the ``weight`` of :class:`rf.Embedding` were decayed.

The option ``weight_decay_modules_blacklist`` still sets the blacklist,
and ``weight_decay_custom_include_check`` decides per param.

See PR `#1923 <https://github.com/rwth-i6/returnn/pull/1923>`__.

Behavior version 39 (2026-12-01)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Packed CTC loss (``ctc_loss_packed``, e.g. ``rf.ctc_loss`` on packed tensors), for PyTorch, TF and JAX:
it uses the native op ``FastBaumWelchPackedGatherOp``,
where a thread owns a state,
and sums the scores of the edges into it, in a fixed order.
The loss is the same up to numerics,
it is bit-equal between runs,
and the op is faster on the GPU.
The automaton of one seq must fit into the shared memory of a CUDA block, about 1100 labels;
a wider targets buffer takes ``FastBaumWelchPackedOp`` as before.

Before, it always used ``FastBaumWelchPackedOp``,
where a thread owns an edge,
and adds its score into the state with a compare-and-swap loop,
so the loss differed between two runs on the same input.

There are also the global config options ``torch_ctc_packed_gather_kernels: bool``,
``tf_ctc_packed_gather_kernels: bool`` and ``jax_ctc_packed_gather_kernels: bool``
to override in both directions.

See PR `#2089 <https://github.com/rwth-i6/returnn/pull/2089>`__ (PyTorch)
and PR `#2091 <https://github.com/rwth-i6/returnn/pull/2091>`__ (TF, JAX).

Behavior version 38 (2026-10-14)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

PyTorch distributed training (``torch_distributed``) with ``reduce_type`` ``"param"``:
at the end of every train epoch, before the checkpoint is written, the state which goes into the checkpoint
is made the same on every rank: the params, the buffers and the optimizer state take the mean over the ranks,
the step counts the max.
So the checkpoint and the eval are the average, every rank starts the next epoch with the state of the checkpoint,
and resuming from the checkpoint continues with the same model and optimizer state as the uninterrupted training.

Before, rank 0 wrote its own params, buffers and optimizer state, up to ``param_sync_step - 1`` local steps away
from the average, and the ranks continued with their own diverged state and step counts.

There is also the option ``sync_at_epoch_end: bool`` in ``torch_distributed`` to override in both directions.

Behavior version 37 (2026-10-13)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

PyTorch DataLoader with ``torch_dataloader_opts`` ``num_workers > 1``:
every worker yields its own shard of the dataset,
so the workers together yield every seq once per epoch.
Before, every worker iterated over the whole dataset,
so every seq came ``num_workers`` times per epoch.
A dataset which does not support sharding raises an error now.

There is also the global config option ``torch_dataloader_shard_workers: bool`` to override in both directions.

Behavior version 36 (2026-10-10)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Static shapes, where each batch is filled up to ``batch_size_bound`` with zero-length padding seqs
(PyTorch ``torch_cuda_graph``, TF ``tf_static_shapes``, JAX ``jax_static_shapes`` with packed keys):
the batch dim keeps the real batch size as its dyn size, with ``batch_size_bound`` as its capacity,
so the padding seqs are masked.

Before, the batch dim was static (the bound), or its size was the bound,
and the padding seqs were not distinguishable from real empty seqs.
E.g. appending EOS to the targets via ``rf.pad`` gave each padding seq an artificial EOS target,
which entered the loss, the gradients and the normalization.
(JAX padded keys always kept the real batch size.)

There is also the option ``mask_padding_seqs: bool`` in each of these to override in both directions.

See PR `#1980 <https://github.com/rwth-i6/returnn/pull/1980>`__.

Behavior version 35 (2026-10-07)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

PyTorch bucket batching (``torch_batching`` with ``BucketOrderingIterDataPipe``):
``complete_frac`` and ``seq_idx`` keep the input order across the emitted batches,
so ``epoch_continuous`` does not go backwards.
This affects e.g. ``dynamic_learning_rate``.

Before, each seq kept its own values,
and the partially filled buckets emitted at the end of the epoch brought the progress back to an earlier point.

There is also the option ``monotonic_data_keys`` of ``BucketOrderingIterDataPipe``
to override in both directions.

See PR `#1942 <https://github.com/rwth-i6/returnn/pull/1942>`__.

Behavior version 34 (2026-10-06)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`rf.moments` with ``use_mask=False`` takes its mean over all frames too, like the variance.
Before, the mean was always masked while the variance was not,
so the variance was taken around the mean of other frames.

:class:`rf.BatchNorm` passes its ``use_mask`` on to :func:`rf.moments`.
Before, the statistics of its generic path were always masked.
So with ``use_mask=False``, the distributed :class:`rf.BatchNorm` took them without the padding,
while the local one (the fused op) takes them over all frames, including the padding.

There is also the global config option ``rf_moments_use_fixed_masking: bool``
to override in both directions.

See PR `#1915 <https://github.com/rwth-i6/returnn/pull/1915>`__.

Behavior version 33 (2026-10-06)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

PyTorch distributed training (``torch_distributed``):
the train loop uses the mean of the ``complete_frac`` of all ranks,
so ``epoch_continuous`` is the same on every rank.
This affects ``dynamic_learning_rate`` and a callable ``accum_grad_multiple_step``.

Before, each rank used its own ``complete_frac``, which differs between ranks
as each rank consumes a different number of sequences per step.
A schedule on ``epoch_continuous`` then applied a different learning rate on each rank,
and the model replicas diverged although the gradients are averaged.

There is also the option ``sync_complete_frac: bool`` in ``torch_distributed`` to override in both directions.
With ``reduce_type`` ``"param"``, it applies in the steps where the parameters are synced.

Behavior version 32 (2026-10-02)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`rf.moments` reduces float input of lower precision (float16, bfloat16, float8, ...) in float32
and returns the statistics in float32.
This affects all RF norms using it
(:class:`rf.LayerNorm`, :class:`rf.GroupNorm`, :class:`rf.GroupNormSpatial`, :func:`rf.normalize`,
and :class:`rf.BatchNorm` when it masks or is distributed).

Before, a bfloat16 reduction over many frames drifted by several ulps, and differently per layout
(padded, packed, bound packed), and a float16 variance above 65504 overflowed.

There is also the global config option ``rf_moments_float32: bool`` to override in both directions,
and the ``compute_dtype`` argument of :func:`rf.moments` per call.

See PR `#1914 <https://github.com/rwth-i6/returnn/pull/1914>`__.

Behavior version 31 (2026-08-26)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The behavior version is now propagated to spawned dataset worker subprocesses:
the PyTorch dataloader workers, :class:`MultiProcDataset`, :class:`PostprocessingDataset`
and the :class:`DistributeFilesDataset` sub-epoch workers.

Before, only the config was copied there, and ``BehaviorVersion.get()`` fell back to the minimum
(normally 0), so version-gated behavior silently differed between main process and dataset worker.
Note that the dataset lives in such a worker by default,
since the dataloader defaults to ``num_workers = 1``.

The visible case is :class:`DistributeFilesDataset` sharding:
its ``behavior_version >= 26`` gate is evaluated in the worker,
so a config with ``behavior_version = 26`` still got the legacy double sharding,
where every rank consumes only 1/N^2 of the data.

There is also the global config option ``propagate_behavior_version_to_subprocs: bool``
to override in both directions.

See issue `#1837 <https://github.com/rwth-i6/returnn/issues/1837>`__.

Behavior version 30 (2026-08-09)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`returnn.tf.native_op.ctc_loss` and :func:`returnn.tf.native_op.ctc_loss_viterbi`:
a sequence with no valid alignment
(targets longer than the input, or repeated labels with too few frames for the blanks between them)
now contributes 0 loss AND 0 gradient, as PyTorch ``ctc_loss(zero_infinity=True)`` does.

Before, the two failed differently, both silently wrong:

``ctc_loss`` gave loss 0 but an error signal of ``softmax(logits)``.
:func:`fast_baum_welch` finds no path, so the Baum-Welch term is 0 and only ``exp(log_sm)`` remains,
i.e. a full-magnitude gradient pushing the distribution toward uniform
on exactly the frames that carry no supervision.

``ctc_loss_viterbi`` gave loss ``inf``, which poisons the batch loss,
and :func:`fast_viterbi` fills the alignment of such a sequence with its mask index,
so the cross entropy trained toward that filler label at full strength.

There is also the global config option ``tf_native_ctc_zero_infinity: bool``
and the explicit ``zero_infinity`` argument to override in both directions.
The RF TF backend always passes ``zero_infinity=True``, independent of the behavior version,
so it matches the PyTorch backend.

Behavior version 29 (2026-08-03)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`ConformerEncoderLayer` conv-block :class:`rf.BatchNorm`:
``conv_norm_opts`` no longer forces ``use_mask=False``.
It now leaves the choice to :class:`rf.BatchNorm` itself (via :func:`rf.use_mask_default`),
which masks by default, so the batch statistics run over the real frames.

Unmasked, the statistics run over the raw storage rather than over the real frames,
so they depend on how the batch is stored:
a padded batch includes its padding frames, a packed batch includes its gap frames.
The same model then normalizes differently depending on the storage layout,
and packed and padded training cannot agree.

There is also the global config option ``rf_conformer_conv_norm_use_mask: bool``
to override in both directions.

Behavior version 28 (2026-07-29)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`rf.audio.specaugment`: the number of spatial (time) masks is now drawn
per sequence from a range following that sequence's OWN length,
instead of one range from the longest sequence in the batch.
The augmentation of a sequence thus no longer depends on the batch composition.

There is also the global config option ``rf_specaugment_num_masks_per_seq: bool``
and the explicit ``num_masks_per_seq`` argument to override in both directions.

Behavior version 27 (2026-07-20)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

RF ``Linear`` (with bias), ``LayerNorm``, ``RMSNorm``, ``GroupNorm``:
the module output now keeps the input dtype under autocast,
instead of being promoted to float32 by the final bias add / scale mul.
The internal statistics (norm mean/variance) stay float32.

There is also the global config option ``rf_module_output_keep_dtype: bool``
to explicitly enable the new behavior.

See issue `#1828 <https://github.com/rwth-i6/returnn/issues/1828>`__.

Behavior version 26 (2026-06-11)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`DistributeFilesDataset` with sharding
(any ``_num_shards > 1``: via ``distrib_shard_files=True``
or via the ``_num_shards``/``_shard_index`` properties):
the sub-epoch dataset no longer inherits the sharding info
(``_num_shards``/``_shard_index``) from the parent dataset.
Before, the sub-epoch dataset sharded its seq order a second time,
on top of the file-level sharding,
so every rank consumed only ``1/num_shards`` of its own file shard
(``1/num_shards^2`` of the data, union ``1/num_shards`` across ranks) --
silent data loss.
The fixed behavior is also available independent of the behavior version
via the new ``sharding_fix=True`` dataset option
(a new option, so an older RETURNN rejects it loudly,
rather than silently doing the wrong thing as a special flag value would);
``sharding_fix=False`` keeps the legacy behavior.

See issue `#1738 <https://github.com/rwth-i6/returnn/issues/1738>`__.

**Important/warning**:
there is a high chance that behavior version 26 is still not enough,
because of issue `#1837 <https://github.com/rwth-i6/returnn/issues/1837>`__,
and you actually need at least behavior version 31.

Behavior version 25 (2026-03-01)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

RF ``scatter`` with custom ``fill_value``,
and related also ``scatter_mean`` and ``scatter_logsumexp``:
Indices of padded area could incorrectly influence the result.
This is fixed.

There is also the global config option ``rf_scatter_use_fixed_masking: bool``
to explicitly enable the new behavior.

See issue `#1815 <https://github.com/rwth-i6/returnn/issues/1815>`__.

Behavior version 24 (2025-03-02)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

RF ``conv`` and ``pool`` ``padding="same"`` with striding:
Now, will add padding left/right independent of dimension length,
i.e. also independent of batching.

There is also the global config option ``rf_use_consistent_same_padding: bool`` to overwrite this.

See issue `#1693 <https://github.com/rwth-i6/returnn/issues/1693>`__.

Behavior version 23 (2025-02-25)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

RF ``Conv1d.__init__`` and co, ``conv``,
``TransposedConv1d.__init__`` an co, ``transposed_conv``,
``pool``, ``max_pool``, ``pool1d`` and co,
``stft``, ``window`` default changed:

* ``use_mask``: False → True

There is also the global config option ``rf_use_mask: bool`` to overwrite the global default
for these and also additionally for ``BatchNorm.__init__``.

See issue `#1691 <https://github.com/rwth-i6/returnn/issues/1691>`__.

Behavior version 22 (2025-01-22)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Using ``Tensor.__bool__`` is disallowed.
This also means implicit casts to bool, like in ``if tensor: ...``.

See issue `#1680 <https://github.com/rwth-i6/returnn/issues/1680>`__.

Behavior version 21 (2024-04-25)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

RF ``pad`` and TF ``PadLayer`` defaults changed:

* ``handle_dynamic_dims``: False → True

Behavior version 20 (2024-01-05)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

RF ``TransformerDecoder`` defaults changed:

* ``share_embedding``: False → True
* ``input_embedding_scale``: 1.0 → sqrt(model_dim)
* ``input_dropout``: 0.0 → dropout

Behavior version 19 (2023-11-13)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

RF ``SelfAttention`` (and derived classes)
and RF ``dot_attention``:
The attention dropout (via ``att_dropout`` option)
broadcasted over all but the reduced-time dimension before,
which is very likely not what you want.
Now with behavior version 19, the attention dropout does not broadcast.
You can also explicitly get the new behavior via the global config option
``rf_att_dropout_broadcast = False``.

Behavior version 18 (2023-09-02)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

TF ``WindowLayer`` returns an optimized dimension order by default.
This is the dimension order which is used anyway internally.
The old behavior was to reshuffle the dim order to the original input order.
There should not be any reason to use the old behavior
(please report it if you think otherwise),
so the flag to control this is considered internal (``_use_opt_dim_order``).

Behavior version 17 (2023-04-19)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

TF ``ZoneoutLSTMCell`` used the wrong output,
which was different from ``h``
(it was actually the original output without zoneout),
so it was not as specified in the Zoneout paper,
and likely suboptimal.

A new flag ``use_zoneout_output`` was introduced
to switch between both behaviors.
Setting it to ``True`` enables the correct behavior
and makes it consistent with the paper.
Setting it to ``False`` enables the old incorrect behavior.

With behaviour version 17,
the default changed to ``use_zoneout_output=True``.
If you want to get the old behavior with a new behavior version,
just set ``use_zoneout_output=False``.

See issue `#1313 <https://github.com/rwth-i6/returnn/issues/1313>`__.

Behavior version 16 (2022-11-11)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``Dim.is_equal`` is more restrictive and does not give equality
for different user-generated tags,
or also when comparing user-generated to auto-generated tags.
This should rarely have an effect for you.

For TF layers:
It might break when you mix ``n_out`` and then later also have a different
own dim tag for the same dim.
In that case, they will not match because the tag is different.
In such cases, just make use of dim tags consistently, i.e. use ``out_dim``,
or specify the dim tag directly in a shape.

See issue `#865 <https://github.com/rwth-i6/returnn/issues/865>`__
and issue `#1219 <https://github.com/rwth-i6/returnn/issues/1219>`__.

Behavior version 15 (2022-11-08)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``TFNetwork.global_train_step`` should deterministically
always return the initial value of the current step.
Before, it could non-deterministically return the current step or the next step.
This has an influence on any code which makes use of it.
The biggest effect is on gradient accumulation
where the old non-deterministic behavior likely was wrong.

See issue `#1205 <https://github.com/rwth-i6/returnn/issues/1205>`__.

Behavior version 14 (2022-10-19)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The dim matching in TF :class:`DotLayer` is now more strict
for the case that ``var1`` and ``var2`` are not provided,
to figure out the common dims.

If this causes problems to you,
e.g. because you are not using dim tags consistently,
then just specify ``var1`` and ``var2`` explicitly.

See issue `#1154 <https://github.com/rwth-i6/returnn/issues/1154>`__.

Behavior version 13 (2022-10-13)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This enables some extra checks in the TF :class:`RecLayer` which break some old configs,
where the old configs where actually broken,
but those broken parts did not play a role for the training
and thus it did not matter.
However, we don't want to allow such broken configs anymore.
More specifically, an optimized-out ``output`` sub-layer of a :class:`RecLayer`
must have the same time dim as the :class:`RecLayer` itself.
For some specific transducer configs, we have this problem
(`example <https://github.com/rwth-i6/returnn-experiments/blob/264d13aef3321d48f685cc9750fd277fb70cc74e/2020-rnn-transducer/configs/rna-tf2.blank0.enc6l-grow2l.scratch-lm.rdrop02.lm1-1024.attwb5-drop02.l2_1e_4.mlr50.config#L778>`__).

This behavior version might also require
that the dim tags of ``extern_data`` are properly defined.

See issue `#1140 <https://github.com/rwth-i6/returnn/issues/1140>`__.

Behavior version 12 (2022-01-06)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The TF batch norm default settings have been changed.
The old settings did not make much sense
and almost always lead to unwanted behavior.

Specifically, the changes are:

* ``momentum``: 0.99 → 0.1
* ``update_sample_only_in_training``: False → True
* ``delay_sample_update``: False → True
* ``param_version``: 0 → 2 (see `#898 <https://github.com/rwth-i6/returnn/issues/898>`__)
* ``masked_time``: True → must be specified explicitly

See issue `#522 <https://github.com/rwth-i6/returnn/issues/522>`__.

Behavior version 11 (2021-12-16)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Broadcasting dims no longer match in TF :class:`CombineLayer` and others.
This was never needed, instead broadcasting happens in RETURNN automatically to non-existing dims.
To fix this, do not add any broadcasting dims.

See issue `#666 <https://github.com/rwth-i6/returnn/issues/666>`__.

Behavior version 10 (2021-12-07)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

TF :class:`ConvLayer` use ``with_bias=True`` by default.

See issue `#787 <https://github.com/rwth-i6/returnn/issues/787>`__.

Behavior version 9 (2021-12-03)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

TF :class:`ConvLayer`, :class:`PoolLayer` use ``auto_use_channel_first=True`` by default.

In principle, nothing should ever change due to this
when a config is correct in that nothing depends on the order of axes.
However, this is now introduced as a new behavior version
because older configs might depend on the order of axes.
With the other behavior changes, this is mostly disallowed though,
so when you make use of a higher behavior version anyway,
this should be safe.

Behavior version 8 (2021-11-30)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

TF :class:`ConvLayer`, :class:`PoolLayer` and :class:`TransposedConvLayer`
require ``in_spatial_dims`` to be specified
when the input has more than one spatial dimension
(which implies that you perform 2D or 3D convolution or pooling).

This is required to make the order of the spatial axes well defined
because the input axes could have been reordered in any way before.
See issue `#594 <https://github.com/rwth-i6/returnn/issues/594>`__.

Usually, you would use :class:`Dim` to specify ``in_spatial_dims``.
However, to make the transition easier for this specific new behavior,
you can also use a string description for a dimension.
So example usages look like:

.. code-block:: python

    enc_dim = Dim(...)
    dec_dim = Dim(...)

    in_spatial_dims = (enc_dim, dec_tim)
    in_spatial_dims = ("T", "dim:16")
    in_spatial_dims = ("stag:encoder", "stag:decoder")

Behavior version 7 (2021-11-29)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For TF layers:
Do not allow to specify ``axes`` or ``axis`` arguments in a way that depends on the order of the axes.
E.g. things like ``axis="spatial:1"`` would not be allowed.

To fix this, use dimension tags, i.e. :class:`DimensionTag` instances.
To fix older configs without too much effort,
you might also want to use ``"stag:<name>"`` or ``"stag-single:<idx>:<name>"``
or ``"dim:<static-dim>"``.

Behavior version 6 (2021-11-27)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

TF :class:`MergeDimsLayer` uses ``keep_order=True`` and does not allow ``keep_order=False``.
There never should be a reason to use ``keep_order=False`` anyway.
If you have that, just remove it.
If that causes any problems, there is probably some other issue in your config.

See issue `#654 <https://github.com/rwth-i6/returnn/issues/654>`__.

Behavior version 5 (2021-11-26)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For TF layers:
Any ``axis`` or ``axes`` argument in layers does not allow int values anymore.
Instead, use either a str like ``"F"`` or ``"stag:..."``
or use a :class:`DimensionTag` instance.

See issue `#773 <https://github.com/rwth-i6/returnn/issues/773>`__.

Behavior version 4 (2021-11-23)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For TF layers:
Broadcasting in all inputs simultaneously in layers and other ops
is not allowed anymore by default.
In all inputs simultaneously means that there is no input which has all common dimensions.

Layers can explicitly allow this by specifying ``out_shape``.
In case you stumble upon this, specify ``out_shape`` in the layer.

See :func:`validate_broadcast_all_sources`
and issue `#691 <https://github.com/rwth-i6/returnn/issues/691>`__.

Behavior version 3 (2021-11-08)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

TF ``DotLayer``: disallow ``int`` axes descriptions, remove and change defaults.

Change ``-1`` to e.g. ``"static:-1"`` or ``"F"``.
Change ``-2`` to e.g. ``"dynamic:0"`` or ``"T"`` or ``"stag:..."`` or ``dim_tag``.

See issue `#627 <https://github.com/rwth-i6/returnn/issues/627>`__.

Behavior version 2 (2021-08-27)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Disallow boolean optimizer specifications such as ``adam = True``
in favor of using ``optimizer = {"class": "adam", ...}``

See issue `#512 <https://github.com/rwth-i6/returnn/issues/514>`__.

Behavior version 1 (2021-05-28)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For TF layers:
Disallow not specifying ``"from"`` in layer definition dictionaries,
thus making use of the hidden default ``"data"`` as layer input.

``"from"`` needs to be set explicitly now.
Set it to ``"data"`` or ``"data:data"`` or some other layer or ``()`` (empty).

See issue `#519 <https://github.com/rwth-i6/returnn/issues/519>`__.

