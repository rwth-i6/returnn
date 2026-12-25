"""
Main engine for PyTorch
"""

from __future__ import annotations

from typing import Optional, Any, Union, Callable, Iterator, Dict, Set, List, Tuple
from contextlib import nullcontext, ExitStack, contextmanager

import sys
import gc
import os
import functools
import time
import socket
import fnmatch
import re
import math

import torch
import torch.distributed
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch import autocast
from torch.cuda import amp
from torch.profiler import record_function
import numpy as np

import returnn
from returnn.config import Config
from returnn.log import log
from returnn.engine.base import EngineBase
import returnn.frontend as rf
from returnn.tensor import TensorDict, Tensor, Dim
from returnn.datasets.basic import init_dataset, init_dataset_via_str, Dataset
from returnn.util import basic as util
from returnn.util import NumbersDict
from returnn.util.basic import hms, NotSpecified
from returnn.util import multi_proc_manager_with_watchdog
from returnn.util.result_with_reason import ResultWithReason
from returnn.util.debug import debug_shell
from returnn.util.math import simplify_and_format_number, merge_random_seeds
from returnn.util.hot_reload import should_use_hot_reloading, ConfigHotReloader
from returnn.forward_iface import ForwardCallbackIface

from .updater import Updater
from .data import pipeline as data_pipeline
from .data import returnn_dataset_wrapper
from .data import extern_data as extern_data_util
from .data.queued_data_iter import QueuedDataIter
from .data.pin_memory import PinMemoryDataLoader
from .frontend.bridge import rf_module_to_pt_module, wrapped_pt_module_to_rf_module
from .util import diagnose_gpu
from .util import graph_capture
from .util import module as util_module
from .util.exception_helper import help_on_torch_exception
from .util.debug_inf_nan import debug_inf_nan
from .util.graph_capture import graph_pools_reserved
from .distributed import DistributedContext, get_ctx as dist_get_ctx


class Engine(EngineBase):
    """
    PyTorch engine
    """

    def __init__(self, config: Config):
        """
        :param config:
        """
        super().__init__(config=config)
        rf.select_backend_torch()
        if util.BackendEngine.selected_engine is None:
            util.BackendEngine.select_engine(default_fallback_engine=util.BackendEngine.Torch, config=self.config)
        self.model_filename = self.config.value("model", None)
        self._mp_manager = multi_proc_manager_with_watchdog.create_manager()
        self._epoch_mp_shared = self._mp_manager.Value("i", 0)
        # separate from _epoch_mp_shared: the next train epoch can be prepared during the eval of the current one
        self._train_epoch_mp_shared = self._mp_manager.Value("i", 0)
        self.train_dataset: Optional[Dataset] = None
        self.eval_datasets = {}
        self.extern_data: Optional[TensorDict] = None
        self._train_dataloader: Optional[Union[DataLoader, PinMemoryDataLoader]] = None
        self._eval_dataloaders: Dict[str, Union[DataLoader, PinMemoryDataLoader]] = {}
        # torch_preload_next_train_epoch, see _preload_train_epoch
        self._preload_next_train_epoch = config.bool("torch_preload_next_train_epoch", False)
        self._preloaded_train_data_iter: Optional[Iterator[Any]] = None
        self._preloaded_train_random_seed: Optional[int] = None
        self._preloaded_train_rng_state: Optional[torch.Tensor] = None
        # Names of the eval datasets which are split over all ranks, every rank evaluating its shard, see eval_model.
        self._eval_datasets_on_all_ranks: Set[str] = set()
        self._hot_reloader = ConfigHotReloader(config.typed_dict) if should_use_hot_reloading(config=config) else None

        self._start_epoch: Optional[int] = None
        self._final_epoch: Optional[int] = None
        self._min_seq_length: Union[int, float, Dict[str, int], NumbersDict] = config.typed_value(
            "min_seq_length", None
        ) or config.int("min_seq_length", None)
        self._max_seq_length: Union[int, float, Dict[str, int], NumbersDict] = config.typed_value(
            "max_seq_length", None
        ) or config.int("max_seq_length", None)
        self._orig_model: Optional[Union[rf.Module, torch.nn.Module]] = None
        self._pt_model: Optional[torch.nn.Module] = None
        self._epoch_start_func: Optional[Callable] = self.config.typed_value("epoch_start")
        self._epoch_end_func: Optional[Callable] = self.config.typed_value("epoch_end")
        self._train_step_func: Optional[Callable] = None
        self._forward_step_func: Optional[Callable] = self.config.typed_value("forward_step")
        self._forward_step_expected_outputs: Optional[TensorDict] = None
        if self.config.typed_value("model_outputs") is not None:
            self._forward_step_expected_outputs = TensorDict()
            self._forward_step_expected_outputs.update(self.config.typed_value("model_outputs"), auto_convert=True)
        self._save_model_epoch_interval = 1
        self._ignore_param_set: Set[str] = set()  # for the updater and for saving the model checkpoint
        self._updater: Optional[Updater] = None

        self._use_autocast = False
        self._autocast_dtype: Optional[str] = None
        self._grad_scaler: Optional[amp.GradScaler] = None

        dev_ = get_device_from_config(config)
        self._device = dev_.result
        print("Using device:", self._device, f"({dev_.reason or '?'})", file=log.v2)

        self._torch_distributed_ctx: Optional[DistributedContext] = None
        self._ddp_pt_model: Optional[DistributedDataParallel] = None

        if config.typed_value("torch_distributed") is not None:
            self._torch_distributed_ctx = dist_get_ctx(config=config)
            local_rank = self._torch_distributed_ctx.local_rank()
            print(f"Start running torch distributed training on local rank {local_rank}.", file=log.v2)

        if self._device == "cuda" or self._device.startswith("cuda:"):
            # Theano and TensorFlow print sth like: Using gpu device 2: GeForce GTX 980 (...)
            # Print in a similar format so that some scripts which grep our stdout work just as before.
            diagnose_gpu.print_using_cuda_device_report(self._device, file=log.v2)

        if self._device.startswith("cuda:"):
            # There is potentially lots of code which would use the default CUDA device,
            # even sometimes ignoring the input device.
            # For example, DistributedDataParallel _verify_param_shape_across_processes does that
            # (https://github.com/rwth-i6/returnn/issues/1469 https://github.com/pytorch/pytorch/issues/114765).
            # The user code potentially also just uses "cuda" as device, which would use the default device.
            # Thus, to be on the safe side, we set the default device to the one we want to use.
            torch.cuda.set_device(self._device)

        self._log_memory_usage = config.bool("torch_log_memory_usage", False)
        self._log_batch_size = config.bool("log_batch_size", False) and log.verbose[5]
        self._calculate_exp_loss = config.bool("calculate_exp_loss", False)
        self._reset_dev_memory_caches = config.bool("reset_dev_memory_caches", False)
        self._forward_auto_split_batch_on_oom = config.bool("forward_auto_split_batch_on_oom", False)
        self._stop_on_nonfinite_train_score = config.bool("stop_on_nonfinite_train_score", True)
        # whole-train-step CUDA-graph capture, see returnn.torch.util.graph_capture.
        # opts parsed here, the instance is created lazily at the first train step.
        self._graph_capture_opts = config.typed_value("torch_cuda_graph", None)
        self._graph_capture: Optional[graph_capture.GraphCapturedTrainStep] = None
        # for torch_profile once=True
        self._torch_profile_exported = False

        # Dump stacks when a train step stops making progress, see returnn.util.watch_stall.
        self._stall_heartbeat = None
        _stall_opts = config.typed_value("torch_watch_stall", None)
        if isinstance(_stall_opts, (int, float)):
            _stall_opts = {"timeout": float(_stall_opts)}
        if not _stall_opts and os.environ.get("RETURNN_WATCH_STALL"):
            _stall_opts = {"timeout": float(os.environ["RETURNN_WATCH_STALL"])}
        if _stall_opts:
            from returnn.util.watch_stall import watch_stall

            self._stall_heartbeat = watch_stall(**_stall_opts)

        if config.bool("use_tensorboard", False):
            from torch.utils.tensorboard import SummaryWriter

            self._tensorboard_writer = SummaryWriter()
            self._tensorboard_opts = config.typed_value("tensorboard_opts", {})
        else:
            self._tensorboard_writer = None

        wandb_opts = config.typed_value("wandb_opts", None)
        if wandb_opts is not None and (not self._torch_distributed_ctx or self._torch_distributed_ctx.rank() == 0):
            wandb_opts = wandb_opts.copy()
            self._wandb_log_every_n_train_steps: Optional[int] = wandb_opts.pop("log_every_n_train_steps", 100)
            self._wandb_opts: Optional[Dict[str, Any]] = wandb_opts
        else:
            self._wandb_log_every_n_train_steps = None
            self._wandb_opts = None
        self._wandb_run = None

        default_float_dtype = config.value("default_float_dtype", None)
        if default_float_dtype is not None:
            assert isinstance(default_float_dtype, str)
            default_float_dtype = getattr(torch, default_float_dtype)
            assert isinstance(default_float_dtype, torch.dtype)
        self._default_float_dtype: Optional[torch.dtype] = default_float_dtype

        amp_options = self.config.opt_typed_value("torch_amp")
        grad_scaler_opts = self.config.typed_value("grad_scaler", NotSpecified)
        if amp_options is not None:
            self._use_autocast = True
            if isinstance(amp_options, dict):
                amp_options = util.CollectionReadCheckCovered(amp_options)
                dtype = amp_options.get("dtype", None)
                grad_scaler_opts = amp_options.get("grad_scaler", grad_scaler_opts)
                amp_options.assert_all_read()
            elif isinstance(amp_options, str):
                dtype = amp_options
            else:
                raise TypeError(f"Invalid type for torch_amp: {type(amp_options)}")
            if isinstance(dtype, str):
                dtype = getattr(torch, dtype)
            assert isinstance(dtype, torch.dtype) or dtype is None
            print(f"Using autocast (automatic mixed precision (AMP)) with dtype {dtype}", file=log.v2)
            self._autocast_dtype = dtype

        if grad_scaler_opts is NotSpecified:
            grad_scaler_opts = {} if self._use_autocast else None
        if grad_scaler_opts is not None:
            assert isinstance(grad_scaler_opts, dict)
            print("Using GradScaler with options:", grad_scaler_opts, file=log.v2)
            self._grad_scaler = amp.GradScaler(**grad_scaler_opts)

    def init_network_from_config(self, config: Optional[Config] = None):
        """init model"""
        assert config is self.config or not config
        super().init_network_from_config(config=config)

        extern_data_dict = self.config.typed_value("extern_data")
        assert extern_data_dict, "extern_data is not specified in config"
        self.extern_data = extern_data_util.extern_data_template_from_config_opts(extern_data_dict)

        self._load_model()

    def init_train_from_config(
        self,
        config: Optional[Config] = None,
        train_data: Optional[Dataset] = None,
        dev_data: Optional[Dataset] = None,
        eval_data: Optional[Dataset] = None,
    ):
        """
        :param config:
        :param train_data:
        :param dev_data:
        :param eval_data:
        """
        assert config is self.config or not config
        config = self.config
        super().init_train_from_config(config=config)

        self.train_dataset = train_data
        self.eval_datasets.clear()
        if dev_data:
            self.eval_datasets["dev"] = dev_data
        if eval_data:
            self.eval_datasets["eval"] = eval_data
        if config.has("eval_datasets"):
            for dataset_name, dataset_opts in config.typed_value("eval_datasets", {}).items():
                self.eval_datasets[dataset_name] = init_dataset(
                    dataset_opts,
                    default_kwargs={"name": dataset_name, **Dataset.get_default_kwargs_eval_on_all_ranks(config)},
                )

        self._train_dataloader = self._create_data_loader(train_data, train=True) if train_data else None
        if self._preload_next_train_epoch and self._train_dataloader is not None:
            loader = self._train_dataloader
            if isinstance(loader, PinMemoryDataLoader):
                loader = loader.data_loader
            if loader.num_workers == 0:
                # the reset of the dataset would run in the main proc, on the dataset object of the main proc
                raise ValueError(f"{self}: torch_preload_next_train_epoch needs torch_dataloader_opts num_workers > 0")
            if loader.generator is not None:
                # the eval DataLoaders draw from the same generator, so the draw order would change
                raise ValueError(f"{self}: torch_preload_next_train_epoch does not support a DataLoader generator")
        self._eval_datasets_on_all_ranks.clear()
        for dataset_name, dataset in self.eval_datasets.items():
            if (
                self._torch_distributed_ctx
                and self._torch_distributed_ctx.size() > 1
                and self._torch_distributed_ctx.eval_on_all_ranks()
            ):
                # split only if every rank supports sharding and orders the dataset with the same seed
                rank_infos: List[Tuple[bool, int]] = [(False, 0)] * self._torch_distributed_ctx.size()
                torch.distributed.all_gather_object(
                    rank_infos, (dataset.supports_sharding(), dataset.random_seed_offset)
                )
                supports_sharding = [supported for supported, _ in rank_infos]
                assert len(set(supports_sharding)) == 1, (
                    f"{dataset}: supports_sharding differs across the ranks: {supports_sharding}"
                )
                random_seed_offsets = [offset for _, offset in rank_infos]
                if supports_sharding[0] and len(set(random_seed_offsets)) == 1:
                    dataset.set_sharding(
                        num_shards=self._torch_distributed_ctx.size(), shard_index=self._torch_distributed_ctx.rank()
                    )
                    self._eval_datasets_on_all_ranks.add(dataset_name)
                    print(
                        f"Eval dataset {dataset_name!r} is split over {self._torch_distributed_ctx.size()} ranks.",
                        file=log.v3,
                    )
                elif supports_sharding[0]:
                    print(
                        f"Eval dataset {dataset_name!r} has a different random_seed_offset on each rank"
                        f" {random_seed_offsets}, it is evaluated on rank 0 only.",
                        file=log.v3,
                    )
                else:
                    print(
                        f"Eval dataset {dataset_name!r} does not support sharding, it is evaluated on rank 0 only.",
                        file=log.v3,
                    )
            self._eval_dataloaders[dataset_name] = self._create_data_loader(dataset, train=False)

        self._start_epoch = self.get_train_start_epoch(self.config)
        self._final_epoch = self.config_get_final_epoch(self.config)

        self.init_network_from_config(config=config)

        self._save_model_epoch_interval = config.int("save_interval", 1)

        if self._torch_distributed_ctx:
            self._ddp_pt_model = self._torch_distributed_ctx.maybe_make_distributed_module(
                module=_WrappedModuleRunStep(module=self._pt_model, engine=self)
            )
        self._updater = Updater(
            config=self.config, network=self._pt_model, device=self._device, initial_learning_rate=self.learning_rate
        )
        self._updater.create_optimizer()
        if self._start_epoch > 1:
            self._load_optimizer(epoch=self._start_epoch - 1)

        self._train_step_func = self.config.typed_value("train_step")
        assert self._train_step_func, "train_step not defined"

        if self.config.typed_value("torch_optimizer_step", None) is not None:
            # separately compiled + captured optimizer step, see returnn.torch.util.optimizer_step
            assert self._grad_scaler is None, "torch_optimizer_step: grad scaler not supported"
            assert not (self._graph_capture_opts or {}).get("capture_optimizer", False), (
                "torch_optimizer_step: exclusive with torch_cuda_graph capture_optimizer"
            )

        if self._graph_capture_opts is not None:
            # whole-train-step CUDA-graph capture/replay, incl backward
            # (see returnn.torch.util.graph_capture)
            accum = self.config.typed_dict.get("accum_grad_multiple_step")
            assert (accum is None or accum == 1) and self.config.int("accum_grad_multiple_step", 1) == 1, (
                "torch_cuda_graph: grad accumulation not supported"
            )
            assert self._grad_scaler is None, "torch_cuda_graph: grad scaler not supported"
            # DDP reduces grads via autograd hooks during backward.
            # The compiled step returns the grads instead, so those hooks never fire.
            # The reduce types without a DDP wrap are fine.
            assert self._ddp_pt_model is None, (
                "torch_cuda_graph: DistributedDataParallel not supported,"
                " use reduce_type 'grad_explicit' or 'param', or sync levels"
            )
            # "param" syncs after the optimizer step, outside the compiled region, so it needs nothing.
            # "grad" reduces between step and optimizer, so the optimizer cannot be in-graph.
            if self._torch_distributed_ctx and self._torch_distributed_ctx.has_grad_sync():
                assert not self._graph_capture_opts.get("capture_optimizer", False), (
                    "torch_cuda_graph: capture_optimizer with grad sync"
                    " (reduce_type 'grad_explicit' or a 'grad' sync level) is not supported,"
                    " the grad reduce must run between the step and the optimizer"
                    " (torch_optimizer_step captures the optimizer step separately)"
                )
            self._graph_capture = graph_capture.GraphCapturedTrainStep(
                opts=graph_capture.bounds_from_config(
                    self._graph_capture_opts, config=self.config, extern_data_template=self.extern_data
                ),
                extern_data_template=self.extern_data,
                device=self._device,
                float_dtype=self._default_float_dtype,
                params=list(self._pt_model.parameters()),
                run_step=(
                    lambda extern_data_, *, step, epoch, epoch_continuous, func=None, **func_kwargs: self._run_step(
                        extern_data_,
                        train_flag=True,
                        train_func=True,
                        step=step,
                        epoch=epoch,
                        epoch_continuous=epoch_continuous,
                        func=func,
                        func_kwargs=func_kwargs,
                    )
                ),
                # opts "segmented": the two segments of the train step, see graph_capture
                train_step_segments=getattr(self._train_step_func, "graph_segments", None),
                post_step=lambda: self._updater.step(grad_scaler=None),
                # to create the lazy optimizer state before the capture, see _materialize_optimizer_state
                get_optimizer=lambda: self._updater.get_optimizer(),
                # to put the running statistics back after the warm runs, see _training_state_preserved
                get_buffers=lambda: list(self._pt_model.buffers()),
                rf_params=(list(self._orig_model.parameters()) if isinstance(self._orig_model, rf.Module) else None),
                # opts "compile" with a torch module model: its parameters are found on the modules themselves
                pt_model=self._pt_model,
                # lets the capture infer a missing packed_total_bound from the content budget
                packed_batch_size=self.config.typed_value("packed_batch_size", None),
            )
            if self._graph_capture.captures_optimizer:
                # LR as a device tensor = a graph input: the per-step LR schedule
                # stays functional under the captured optimizer
                self._updater.use_device_lr_tensors(self._device)

    def set_epoch(self, epoch: int):
        """set epoch"""
        super().set_epoch(epoch)
        self._epoch_mp_shared.value = epoch
        self._train_epoch_mp_shared.value = epoch

    def finalize(self, error_occurred: bool = False):
        """
        Called at the very end of a RETURNN run (:func:`returnn.__main__.finalize`),
        before the process group is destroyed, which a live captured graph would block
        (see :func:`returnn.torch.util.graph_capture.GraphCapturedTrainStep.release`).

        Also stops the workers and pinning threads of the data loaders
        (see :func:`returnn.torch.data.pipeline.shutdown_data_loader`),
        as the engine usually stays alive until the interpreter exits.
        Can be called multiple times.

        :param error_occurred:
        """
        if self._wandb_run is not None:
            self._wandb_run.finish(exit_code=1 if error_occurred else 0)
            self._wandb_run = None
        if self._graph_capture is not None:
            self._graph_capture.release()
            self._graph_capture = None
        for data_loader in [self._train_dataloader, *self._eval_dataloaders.values()]:
            if data_loader is not None:
                data_pipeline.shutdown_data_loader(data_loader)
        # Its pinning thread and persistent workers were stopped above, non-persistent workers stop when it is freed.
        self._drop_preloaded_train_data()

    def train(self):
        """
        Main training loop.
        """
        assert self._pt_model is not None, "Model not initialized, call init_train_from_config()."
        assert self.train_dataset is not None, "Train dataset missing, call init_train_from_config() with train_data."

        self._check_missing_eval()

        if self._start_epoch > self._final_epoch:
            print(f"Already trained until final epoch {self._final_epoch}, nothing to do.", file=log.v3)
            return

        print(
            f"Starting training at epoch {self._start_epoch}, global train step {self.global_train_step}", file=log.v3
        )
        self.set_epoch(self._start_epoch - 1)
        while self.epoch + 1 <= self._final_epoch:
            self.set_epoch(self.epoch + 1)
            self.init_train_epoch()
            epoch_start_time = time.monotonic()
            self.train_epoch()
            self._maybe_stop_for_resubmission(time.monotonic() - epoch_start_time)

        if self._tensorboard_writer:
            self._tensorboard_writer.close()

        print(f"Finished training at epoch {self.epoch}, global train step {self.global_train_step}", file=log.v3)

    def _maybe_stop_for_resubmission(self, last_epoch_wall_sec: float):
        """
        If the remaining SLURM wall-time is less than the (safety-scaled) last epoch's wall-time,
        stop the training now by sending SIGINT to the Sisyphus task worker's process group.
        Sisyphus then re-submits the job, and we avoid wasting time on a half-finished epoch.

        Why SIGINT:
            This is like pressing Ctrl+C in a shell, i.e. sending SIGINT to the foreground PG.
            The Sisyphus task worker gets it as ``KeyboardInterrupt``.
            That is a ``BaseException``, not caught by ``sisyphus.task.Task.run()``'s ``except`` clauses,
            so it propagates without setting ``self.error()``, ``self.finished()``, or ``out_of_memory``.
            Sisyphus thus sees the job as cleanly interrupted and resubmits.
            See the SIGINT block below for the torchelastic (torchrun) subtlety.

        See https://github.com/rwth-i6/returnn/issues/1818.
        """
        from returnn.util.basic import slurm_time_left_sec
        import os
        import signal

        if not self.config.bool("stop_for_resubmission_when_low_time_left", False):
            return
        if self._final_epoch is not None and self.epoch >= self._final_epoch:
            return  # training is complete, a resubmission would only finalize the job
        time_left = slurm_time_left_sec()
        if time_left is None:
            return  # not in SLURM, or squeue query failed -- no-op.
        safety = self.config.float("stop_for_resubmission_safety_factor", 1.2)
        needed = last_epoch_wall_sec * safety
        if time_left >= needed:
            return
        print(
            f"stop_for_resubmission_when_low_time_left:"
            f" SLURM time_left={time_left}s, last epoch wall={last_epoch_wall_sec:.1f}s,"
            f" needed (x{safety})={needed:.1f}s -- stopping early so sisyphus can resubmit.",
            file=log.v1,
        )
        if self._wandb_run is not None:
            self._wandb_run.finish(exit_code=0)
            self._wandb_run = None
        # Send SIGINT to the process group that contains the Sisyphus task worker.
        # Under torchelastic, each rank is its own session (Popen start_new_session=True),
        # separate from torchrun and the Sisyphus worker, which share one PG.
        # Signalling our own PG would hit only the ranks,
        # which exit nonzero -> torchrun ChildFailedError -> Sisyphus error, not a clean resubmit.
        # So in that case signal the parent PG (torchrun's, which is also the Sisyphus worker's).
        import torch.distributed

        if torch.distributed.is_torchelastic_launched():
            pgid = os.getpgid(os.getppid())
        else:
            pgid = os.getpgrp()
        os.kill(-pgid, signal.SIGINT)

    def init_train_epoch(self):
        """
        init train (sub)epoch. LR etc
        """
        self.learning_rate = self.learning_rate_control.get_learning_rate_for_epoch(self.epoch)

        # Update learning rate
        self._updater.set_learning_rate(self.learning_rate)
        self._updater.set_current_train_step(
            global_train_step=self.global_train_step, epoch=self.epoch, epoch_continuous=self.epoch - 1
        )

        self.learning_rate_control.epoch_data[self.epoch].meta.update(
            {
                "global_train_step": self.global_train_step,
                "effective_learning_rate": self._updater.get_effective_learning_rate(),
                "returnn": util.describe_returnn_version(),
                "torch": util.describe_torch_version(),
                "time": time.strftime("%Y-%m-%d-%H-%M-%S (UTC%z)"),
                "hostname": socket.gethostname(),
                "device": torch.cuda.get_device_name() if torch.device(self._device).type == "cuda" else self._device,
                "cpu": util.get_cpu_model_name(),
                "distributed": self._torch_distributed_ctx.__repr__() if self._torch_distributed_ctx else None,
            }
        )

        # Note: The RF/Torch default random number generator influences many things during training,
        # such as dropout and other random operations inside the model,
        # but also some potential shuffling in the dataset iterator.
        # Also see Dataset._get_default_random_seed_offset() and Dataset._get_random_seed_for_epoch().
        rf.set_random_seed(self._get_train_epoch_random_seed(self.epoch))

    def _get_train_epoch_random_seed(self, epoch: int) -> int:
        random_seed = self.config.int("random_seed", 42)
        seed_data = [epoch, self.global_train_step, random_seed]
        if self._torch_distributed_ctx:
            seed_data.append(self._torch_distributed_ctx.rank())
        return merge_random_seeds(seed_data)  # Join all seeds into one int.

    def _maybe_reset_dev_memory_caches(self, *, force: bool = False):
        if not force and not self._reset_dev_memory_caches:
            return
        gc.collect()
        torch.cuda.empty_cache()

    def _reset_dev_memory_stats(self):
        dev = torch.device(self._device)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        self._maybe_report_dev_memory_stats()

    def _maybe_report_dev_memory_stats(self):
        if not self._log_memory_usage:
            return
        dev = torch.device(self._device)
        if dev.type == "cuda":
            stats = [
                f"alloc cur {util.human_bytes_size(torch.cuda.memory_allocated(dev))}",
                f"alloc peak {util.human_bytes_size(torch.cuda.max_memory_allocated(dev))}",
                f"reserved cur {util.human_bytes_size(torch.cuda.memory_reserved(dev))}",
                f"reserved peak {util.human_bytes_size(torch.cuda.max_memory_reserved(dev))}",
            ]
            print(f"Memory usage ({self._device}):", " ".join(stats), file=log.v1)

    def _on_epoch_start(self, *, dataset_name: str):
        if self._epoch_start_func:
            self._epoch_start_func(
                epoch=self.epoch,
                step=self.global_train_step,
                model=self._orig_model,
                dataset_name=dataset_name,
                **util.get_fwd_compat_kwargs(),
            )

    def _on_epoch_end(self, *, dataset_name: str):
        if self._epoch_end_func:
            self._epoch_end_func(
                epoch=self.epoch,
                step=self.global_train_step,
                model=self._orig_model,
                dataset_name=dataset_name,
                **util.get_fwd_compat_kwargs(),
            )

    def _create_train_dataset_from_config(self) -> Optional[Dataset]:
        """
        :return: a fresh instance of the train dataset as defined in the config,
            built like :func:`returnn.__main__.load_data` does
            (incl. the dataset options taken from the global config, e.g. ``window``),
            or None if the config does not define it (e.g. holds a dataset instance)
        """
        if self.config.is_typed("train"):
            train_opts = self.config.typed_value("train")
            if isinstance(train_opts, dict):
                kwargs = {"name": "train", **train_opts}
                Dataset.kwargs_update_from_config(self.config, kwargs)
                return init_dataset(kwargs)
            if callable(train_opts):
                return init_dataset(train_opts, default_kwargs={"name": "train"})
            return None
        config_str = self.config.value("train", "")
        if not config_str:
            return None
        return init_dataset_via_str(config_str, config=self.config, name="train")

    def _refresh_batch_norm_stats_after_optimizer_eval(self):
        """
        With a schedule-free optimizer (e.g. AMUSE), the params now hold the averaged weights x,
        but the BatchNorm running stats were collected under the training iterate y.
        Like the AMUSE reference implementation, forward some train batches in train mode
        without gradient, so the running stats follow the averaged weights,
        before evaluation and checkpoint saving.
        Config ``schedule_free_batchnorm_refresh_batches`` (default 50), 0 disables it.
        In distributed training, all ranks stop as soon as one runs out of data, as in the train loop.
        Under graph capture, the refresh runs eagerly with dynamic shapes, as :func:`eval_model` does.
        """
        if not self._updater.is_schedule_free_optimizer():
            return
        num_batches = self.config.int("schedule_free_batchnorm_refresh_batches", 50)
        if num_batches <= 0:
            return
        has_batch_norm = False
        for module in self._pt_model.modules():
            # noinspection PyProtectedMember
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm) and module.track_running_stats:
                has_batch_norm = True
                break
            rf_module = wrapped_pt_module_to_rf_module(module)
            if isinstance(rf_module, rf.BatchNorm) and rf_module.running_mean is not None:
                has_batch_norm = True
                break
        if not has_batch_norm:
            return
        print(
            f"Refresh BatchNorm running stats with {num_batches} train batches under the averaged weights.",
            file=log.v3,
        )
        # Not every dataset can be iterated a second time within the same epoch
        # (e.g. DistributeFilesDataset keeps its epoch worker, which cannot go backwards),
        # so use a fresh instance from the config when possible.
        dataset = self._create_train_dataset_from_config()
        own_dataset = dataset is not None and dataset is not self.train_dataset
        if not own_dataset:
            print(
                "BatchNorm stats refresh without train dataset options in the config,"
                " iterating the train dataset a second time within the epoch (not every dataset supports that).",
                file=log.v3,
            )
            dataset = self.train_dataset
        if self._graph_capture is not None:
            # Dynamic shapes as in eval_model, train_epoch re-enables the bound shapes.
            self._graph_capture.set_bound_shapes_enabled(False)
        data_loader = self._create_data_loader(dataset, train=True)
        data_iter = iter(data_loader)
        self._pt_model.train()
        try:
            with torch.no_grad():
                for _ in range(num_batches):
                    extern_data_raw = next(data_iter, None)
                    # The forward can run collectives (e.g. rf.BatchNorm with distributed stats),
                    # so every rank must run the same number of batches.
                    if self._torch_distributed_ctx:
                        _has_data = torch.tensor([extern_data_raw is not None], dtype=torch.int8)
                        torch.distributed.all_reduce(_has_data, op=torch.distributed.ReduceOp.MIN)
                        if not _has_data[0]:
                            break
                    elif extern_data_raw is None:
                        break
                    extern_data = extern_data_util.raw_dict_to_extern_data(
                        extern_data_raw,
                        extern_data_template=self.extern_data,
                        device=self._device,
                        float_dtype=self._default_float_dtype,
                        with_eval_targets=True,
                    )
                    # the refresh follows the training of the epoch
                    self._run_step(extern_data, train_flag=True, train_func=True, epoch_continuous=float(self.epoch))
        finally:
            del data_iter, data_loader
            if own_dataset:
                dataset.finish_epoch(free_resources=True)

    def train_epoch(self):
        """
        train one (sub)epoch
        """
        if self._graph_capture is not None:
            # eval_model disables the bound-shape dim state; the train steps need it back on
            self._graph_capture.set_bound_shapes_enabled(True)
        print(
            "start",
            self.get_epoch_str(),
            "global train step",
            self.global_train_step,
            "with effective learning rate",
            self._updater.get_effective_learning_rate(),
            "...",
            file=log.v3,
        )

        accumulated_losses_dict = NumbersDict()
        accumulated_inv_norm_factors_dict = NumbersDict()
        step_idx = 0
        epoch_start_time = time.monotonic()

        if self._preloaded_train_data_iter is not None:
            assert self._preloaded_train_random_seed == self._get_train_epoch_random_seed(self.epoch)
            data_iter = self._preloaded_train_data_iter
            # as if iter() had drawn from it now, after the seed was set in init_train_epoch
            torch.default_generator.set_state(self._preloaded_train_rng_state)
            self._drop_preloaded_train_data()
        else:
            data_iter = iter(self._train_dataloader)
        elapsed_computation_time = 0

        self._pt_model.train()
        self._maybe_reset_dev_memory_caches()
        self._reset_dev_memory_stats()

        self._on_epoch_start(dataset_name="train")
        # Schedule-free optimizers switch to the training iterate here (see set_optimizer_training_mode).
        self._updater.set_optimizer_training_mode(train=True)

        if self.config.bool("debug_shell_before_train_loop", False):
            print("debug_shell_before_train_loop", file=log.v1)
            debug_shell(user_ns=locals(), user_global_ns=globals(), exit_afterwards=False)

        accum_grad_multiple_step_dyn = None
        if self.config.typed_dict.get("accum_grad_multiple_step") is not None:
            v = self.config.typed_dict["accum_grad_multiple_step"]
            if isinstance(v, int):
                accum_grad_multiple_step = v
            else:
                assert callable(v), "accum_grad_multiple_step should be an int or callable"
                accum_grad_multiple_step = 0
                accum_grad_multiple_step_dyn = v
        else:
            accum_grad_multiple_step = self.config.int("accum_grad_multiple_step", 1)

        zero_grad_next_step = True
        cur_count_grad_accum = 0
        epoch_update_step_idx = 0  # optimizer updates so far in this epoch, the unit of the param sync period
        extern_data = None

        total_data_size_packed = NumbersDict()
        total_data_size_padded = NumbersDict()

        prof = _opt_torch_profiler_from_opts(
            opts=self.config.opt_typed_value("torch_profile"),
            torch_distributed_ctx=self._torch_distributed_ctx,
            exported_before=self._torch_profile_exported,
        )
        if prof:
            prof.__enter__()

        report_prefix = f"ep {self.epoch} train"
        # Under graph capture, the host runs one step ahead:
        # a step's values are read and reported only after the next step is launched,
        # so the GPU never waits for the host between two steps (see _StepValues).
        report_one_step_later = self._graph_capture is not None
        prev_step: Optional[Tuple[_StepValues, Dict[str, Any]]] = None

        def _report_step(values: _StepValues, info: Dict[str, Any]):
            """
            Accumulate, log and check the values of one train step, once they are on the host.

            :param values: the losses, loss norm factors and grad norm of the step
            :param info: what else the report needs of the step
            """
            nonlocal accumulated_losses_dict, accumulated_inv_norm_factors_dict
            host_values = values.get()
            losses_dict = NumbersDict({name: host_values[name] for name in info["losses"]})
            inv_norm_factors_dict = NumbersDict({name: host_values[f"{name}:inv_norm"] for name in info["losses"]})
            norm_key = info["grad_norm_key"]
            if norm_key is not None:
                losses_dict[norm_key] = host_values[norm_key]
                inv_norm_factors_dict[norm_key] = 1.0  # once per update step
            accumulated_losses_dict += losses_dict
            accumulated_inv_norm_factors_dict += inv_norm_factors_dict
            eval_info = self._maybe_extend_losses_info(losses_dict / inv_norm_factors_dict)
            _print_process(
                report_prefix,
                step=info["step_idx"],
                eval_info=dict(eval_info),
                step_duration=info["step_duration"],
                start_elapsed=info["start_elapsed"],
                complete_frac=info["complete_frac"],
                num_seqs=info["num_seqs"],
                batch_size_info=info["batch_size_info"],
                log_memory_usage_device=self._device if self._log_memory_usage else None,
            )
            if (
                self._tensorboard_writer
                and info["global_train_step"] % self._tensorboard_opts.get("log_every_n_train_steps", 100) == 0
            ):
                # write losses/errors to tensorboard
                for key, val in eval_info.items():
                    self._tensorboard_writer.add_scalar(f"train/{key}", val, global_step=info["global_train_step"])
                self._tensorboard_writer.add_scalar(
                    "train/learning_rate", info["learning_rate"], global_step=info["global_train_step"]
                )
            if (
                self._wandb_log_every_n_train_steps is not None
                and info["global_train_step"] % self._wandb_log_every_n_train_steps == 0
            ):
                self._wandb_log(
                    {
                        **{f"train_step/{key}": val for key, val in eval_info.items()},
                        "train_step/learning_rate": info["learning_rate"],
                    },
                    step=info["global_train_step"],
                )

            if self._stop_on_nonfinite_train_score:
                if any(np.isinf(score) or np.isnan(score) for score in accumulated_losses_dict.values()):
                    print("Model seems broken, got inf or nan score.", file=log.v1)
                    print(
                        "Accumulated scores:",
                        accumulated_losses_dict / accumulated_inv_norm_factors_dict,
                        file=log.v1,
                    )

                    print("Checking for inf/nan in model parameters...", file=log.v1)
                    count_nan_inf_params = 0
                    for name, param in self._pt_model.named_parameters():
                        got_nan_inf_t = torch.stack([torch.isnan(param).any(), torch.isinf(param).any()]).cpu()
                        got_nan = got_nan_inf_t[0].item()
                        got_inf = got_nan_inf_t[1].item()
                        if got_nan or got_inf:
                            s = "/".join([s_ for s_, b in [("nan", got_nan), ("inf", got_inf)] if b])
                            print(f"  {name} {param}: {s}", file=log.v1)
                            count_nan_inf_params += 1
                    if count_nan_inf_params == 0:
                        print("(No inf/nan in model parameters.)", file=log.v1)

                    step_extern_data = info["extern_data"]

                    def _debug_func() -> torch.Tensor:
                        self._run_step(
                            step_extern_data,
                            train_flag=True,
                            train_func=True,
                            epoch_continuous=info["epoch_continuous"],
                        )
                        loss = rf.get_run_ctx().total_loss()
                        assert isinstance(loss, Tensor)
                        return loss.raw_tensor

                    if step_extern_data is not None:
                        print("Running debug_inf_nan...", file=log.v1)
                        debug_inf_nan(_debug_func, with_grad=True)
                    else:
                        print("(debug_inf_nan not supported under torch_cuda_graph.)", file=log.v1)
                    if count_nan_inf_params > 0 and info["global_train_step"] == 1:
                        print(
                            "This was the second step, so likely the first step grad was broken."
                            " Try again with reset model...",
                            file=log.v1,
                        )
                        self._load_model()
                        debug_inf_nan(_debug_func, with_grad=True)
                    raise Exception(f"Inf/nan score in step {info['step_idx']}.")

        try:
            while True:
                with torch.no_grad(), record_function("data_loading"):
                    extern_data_raw = next(data_iter, None)

                step_begin_time = time.monotonic()

                if step_idx == 0 and log.verbose[5]:
                    print("Time to get first batch data:", hms(step_begin_time - epoch_start_time), file=log.v5)

                complete_frac = float(extern_data_raw["complete_frac"]) if extern_data_raw is not None else -1.0
                has_data = extern_data_raw is not None
                # Sync only on first train step, when we have run out of data and every time we synchronize
                # the model between workers, on the group of that sync.
                # This allows the different workers to progress independently between synchronizations.
                # A callable accum_grad_multiple_step is only known after the step, so sync in every step then.
                control_levels = []
                if self._torch_distributed_ctx:
                    control_levels = self._torch_distributed_ctx.control_sync_levels(
                        epoch_update_step_idx=epoch_update_step_idx,
                        # whether this step completes the grad accumulation, i.e. ends with an optimizer update
                        update_step=(0 if zero_grad_next_step else cur_count_grad_accum) + 1
                        >= accum_grad_multiple_step,
                        world=accum_grad_multiple_step_dyn is not None or step_idx == 0,
                        no_data=extern_data_raw is None,
                    )
                if control_levels:
                    # use all reduce to check if all workers have data, if at least one worker does not have data,
                    # all workers finish this epoch
                    # The tensors are on the device the level syncs on, for the same backend (e.g. NCCL, not gloo).
                    level = control_levels[0]
                    sync_device = "cpu" if level.sync_on_cpu else self._device
                    if self._torch_distributed_ctx.sync_complete_frac():
                        # mean over the ranks: a schedule on epoch_continuous must give the same LR on every rank
                        _data_info = torch.tensor(
                            [has_data, complete_frac >= 0.0, max(complete_frac, 0.0)],
                            dtype=torch.float64,
                            device=sync_device,
                        )
                        torch.distributed.all_reduce(_data_info, op=torch.distributed.ReduceOp.SUM, group=level.group)
                        size = level.group_size()
                        num_has_data, num_has_complete_frac, complete_frac_sum = _data_info.tolist()
                        has_data = num_has_data == size
                        complete_frac = complete_frac_sum / size if num_has_complete_frac == size else -1.0
                    else:
                        _has_data = torch.tensor([has_data], dtype=torch.int8, device=sync_device)
                        torch.distributed.all_reduce(_has_data, op=torch.distributed.ReduceOp.MIN, group=level.group)
                        has_data = bool(_has_data[0])
                if not has_data:
                    # The outer groups learn it at their next control sync. Join it now, they reach it later.
                    for level in control_levels[1:]:
                        sync_device = "cpu" if level.sync_on_cpu else self._device
                        if self._torch_distributed_ctx.sync_complete_frac():
                            _data_info = torch.zeros((3,), dtype=torch.float64, device=sync_device)
                            torch.distributed.all_reduce(
                                _data_info, op=torch.distributed.ReduceOp.SUM, group=level.group
                            )
                        else:
                            _has_data = torch.zeros((1,), dtype=torch.int8, device=sync_device)
                            torch.distributed.all_reduce(
                                _has_data, op=torch.distributed.ReduceOp.MIN, group=level.group
                            )
                    break

                if self._stall_heartbeat is not None:
                    self._stall_heartbeat.value = time.time()

                # convert values to Python ints to prevent overflow.
                # The native reduction promotes int32 to int64 and is one op instead of one per seq.
                keys_w_seq_len = [k for k in extern_data_raw if f"{k}:seq_len" in extern_data_raw]
                total_data_size_packed += NumbersDict(
                    {k: int(extern_data_raw[f"{k}:seq_len"].sum()) for k in keys_w_seq_len},
                )
                total_data_size_padded += NumbersDict(
                    {k: int(util.prod(extern_data_raw[k].shape[:2])) for k in keys_w_seq_len},
                )

                epoch_continuous = self.epoch - 1 + complete_frac if complete_frac >= 0.0 else None
                num_seqs = int(extern_data_raw["num_seqs"])

                # clear the gradients when every gradient accumulation loop starts
                if zero_grad_next_step:
                    if self._graph_capture_opts is None:
                        # under graph capture, the grads are static buffers zeroed in-graph
                        self._updater.zero_grad()
                    cur_count_grad_accum = 0

                if self._graph_capture is not None:
                    # whole-train-step CUDA-graph capture/replay, incl backward
                    # (see returnn.torch.util.graph_capture; created in init_train_from_config)
                    extern_data = None
                    train_ctx = self._graph_capture.run_train_step(
                        extern_data_raw,
                        global_train_step=self.global_train_step,
                        epoch=self.epoch,
                        epoch_continuous=epoch_continuous,
                    )
                    total_loss = None
                else:
                    extern_data = extern_data_util.raw_dict_to_extern_data(
                        extern_data_raw,
                        extern_data_template=self.extern_data,
                        device=self._device,
                        float_dtype=self._default_float_dtype,
                        with_eval_targets=True,
                    )
                    self._run_step(extern_data, train_flag=True, train_func=True, epoch_continuous=epoch_continuous)
                    train_ctx = rf.get_run_ctx()
                    total_loss = train_ctx.total_loss()

                if accum_grad_multiple_step_dyn:
                    accum_grad_multiple_step = accum_grad_multiple_step_dyn(
                        epoch=self.epoch,
                        epoch_continuous=epoch_continuous,
                        global_train_step=self.global_train_step,
                        **util.get_fwd_compat_kwargs(),
                    )
                cur_count_grad_accum += 1
                perform_update_step = cur_count_grad_accum >= accum_grad_multiple_step
                if self._graph_capture is None:  # under graph capture, backward is inside the graph
                    no_sync_ctx = (
                        self._ddp_pt_model.no_sync()
                        if (self._ddp_pt_model is not None and not perform_update_step)
                        else nullcontext()
                    )
                    with no_sync_ctx, record_function("backward"):
                        if self._grad_scaler is not None:
                            self._grad_scaler.scale(total_loss.raw_tensor).backward()
                        else:
                            total_loss.raw_tensor.backward()

                # The grads are complete here, and the optimizer step follows,
                # so this is where they get averaged over the ranks.
                if perform_update_step and self._torch_distributed_ctx:
                    with record_function("reduce_grads"):
                        self._torch_distributed_ctx.maybe_reduce_grads(module=self._pt_model)

                # only update the weights when every gradient accumulation loop ends
                # (under graph capture with capture_optimizer, the update is inside the graph)
                if perform_update_step and (self._graph_capture is None or not self._graph_capture.captures_optimizer):
                    with record_function("optimizer_step"):
                        self._updater.step(grad_scaler=self._grad_scaler)
                zero_grad_next_step = perform_update_step

                raw_values = {name: loss.get_summed_loss() for name, loss in train_ctx.losses.items()}
                raw_values.update(
                    {f"{name}:inv_norm": loss.get_inv_norm_factor() for name, loss in train_ctx.losses.items()}
                )
                grad_norm_key = None
                if self._updater.log_grad_norm_p is not None and perform_update_step:
                    grad_norm_key = f"grad_norm:p{simplify_and_format_number(self._updater.log_grad_norm_p)}"
                    assert grad_norm_key not in train_ctx.losses
                    # recorded pre-clip inside updater.step (in-graph static tensor under capture)
                    assert self._updater.last_grad_norm is not None
                    raw_values[grad_norm_key] = self._updater.last_grad_norm
                step_values = _StepValues(raw_values)
                step_info = {
                    "losses": list(train_ctx.losses.keys()),
                    "grad_norm_key": grad_norm_key,
                    "step_idx": step_idx,
                    "global_train_step": self.global_train_step,
                    "learning_rate": self._updater.get_effective_learning_rate(),
                    "complete_frac": complete_frac,
                    "epoch_continuous": epoch_continuous,
                    "num_seqs": num_seqs,
                    "extern_data": extern_data,
                    "batch_size_info": (
                        (
                            _get_batch_size_info(extern_data)
                            if extern_data is not None
                            # graph capture: no TensorDict is built, use the raw batch
                            else _get_batch_size_info_raw(extern_data_raw)
                        )
                        if self._log_batch_size
                        else None
                    ),
                }

                if perform_update_step:
                    if self._torch_distributed_ctx:
                        self._torch_distributed_ctx.step_after_param_update(
                            module=self._pt_model,
                            optimizer=self._updater.get_optimizer(),
                            epoch_update_step_idx=epoch_update_step_idx,
                        )
                    epoch_update_step_idx += 1

                if report_one_step_later:
                    # this step is launched, so the previous one is reported while the GPU runs this one
                    if prev_step is not None:
                        _report_step(*prev_step)
                    prev_step = (step_values, step_info)

                step_end_time = time.monotonic()
                step_duration = step_end_time - step_begin_time
                elapsed_computation_time += step_duration
                step_info["step_duration"] = step_duration
                step_info["start_elapsed"] = step_end_time - epoch_start_time
                if not report_one_step_later:
                    _report_step(step_values, step_info)

                step_idx += 1
                self.global_train_step += 1
                self._updater.set_current_train_step(
                    global_train_step=self.global_train_step, epoch=self.epoch, epoch_continuous=epoch_continuous
                )

                if prof:
                    prof.step()

            if prev_step is not None:
                _report_step(*prev_step)

        except Exception as exc:
            if prof:
                prof.__exit__(type(exc), exc, exc.__traceback__)
            help_on_torch_exception(exc, step_idx=step_idx, model=self._orig_model, extern_data=extern_data)
            raise

        if prof:
            prof.__exit__(None, None, None)
            if prof.exported:
                self._torch_profile_exported = True

        if self._torch_distributed_ctx:
            # all ranks left the train loop together, so this collective matches
            self.global_train_step = self._torch_distributed_ctx.step_after_epoch(
                module=self._pt_model, optimizer=self._updater.get_optimizer(), global_train_step=self.global_train_step
            )

        elapsed = time.monotonic() - epoch_start_time
        elapsed_computation_percentage = elapsed_computation_time / elapsed
        # Frames the computation ran over but which carry no content.
        # Padded: the padding of each batch. Packed: zero by construction -- EXCEPT under
        # bound shapes (graph capture), where every step computes over the full static buffer,
        # so the unused part of that bound is exactly the same waste as padding, just elsewhere.
        # Hence "bound slack" (bound - content) there and "padding" (padded - content) otherwise;
        # both are 1 - content/computed, so the numbers stay comparable across the modes.
        bound_shapes = self._graph_capture is not None
        if bound_shapes:
            bound_sizes = NumbersDict(self._graph_capture.data_bound_sizes())
            # a key the captured graph never gets has no bound, so no slack to report;
            # keeping it would divide by a missing key, which yields the numerator
            total_data_size_packed = NumbersDict(
                {k: v for k, v in total_data_size_packed.items() if k in bound_sizes.dict}
            )
            total_data_size_computed = bound_sizes * step_idx
        else:
            total_data_size_computed = total_data_size_padded
        total_slack_ratio = NumbersDict.constant_like(1.0, total_data_size_packed) - (
            total_data_size_packed / total_data_size_computed
        )
        assert 0.0 <= total_slack_ratio.min_value() <= total_slack_ratio.max_value() <= 1.0
        slack_str = ", ".join(f"{k}: {v:.1%}" for k, v in total_slack_ratio.items())
        print(
            f"Epoch {self.epoch}: Trained {step_idx} steps, {hms(elapsed)} elapsed "
            f"({elapsed_computation_percentage:.1%} computing time, "
            f"{slack_str} {'bound slack' if bound_shapes else 'padding'})",
            file=log.v3,
        )

        self.learning_rate_control.epoch_data[self.epoch].meta.update(
            {
                "epoch_num_train_steps": step_idx,
                "epoch_train_time_secs": round(elapsed),
                "global_train_step_end": self.global_train_step,
            }
        )
        if self._device == "cuda" and torch.cuda.is_initialized():
            # peak over the epoch, since the counters are reset below.
            # A later OOM is then attributable to growth versus a single spike.
            self.learning_rate_control.epoch_data[self.epoch].meta.update(
                {
                    "epoch_peak_mem_alloc_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
                    "epoch_peak_mem_reserved_gb": round(torch.cuda.max_memory_reserved() / (1024**3), 2),
                }
            )
            torch.cuda.reset_peak_memory_stats()

        accumulated_losses_dict = accumulated_losses_dict / accumulated_inv_norm_factors_dict
        accumulated_losses_dict = self._maybe_extend_losses_info(accumulated_losses_dict)
        self.learning_rate_control.set_epoch_error(
            self.epoch, {f"train_loss_{k}": v for k, v in accumulated_losses_dict.items()}
        )
        if self._do_save():
            self.learning_rate_control.save()

        print(f"Epoch {self.epoch}: Total train loss:", _format_score(dict(accumulated_losses_dict)), file=log.v3)
        self._wandb_log({f"train/{k}": v for k, v in accumulated_losses_dict.items()})

        self._maybe_report_dev_memory_stats()

        self._on_epoch_end(dataset_name="train")
        # Schedule-free optimizers switch to the averaged weights here (see set_optimizer_training_mode).
        self._updater.set_optimizer_training_mode(train=False)
        self._refresh_batch_norm_stats_after_optimizer_eval()

        if self.epoch % self._save_model_epoch_interval == 0 or self.epoch == self._final_epoch:
            if self.model_filename:
                self._save_model()
                self._save_optimizer()
            else:
                print("Not saving model, `model` not specified.", file=log.v3)

        if self._preload_next_train_epoch and self.epoch < self._final_epoch:
            del data_iter  # frees its pinning thread and non-persistent workers before the next iter()
            self._preload_train_epoch(self.epoch + 1)

        self.eval_model()
        if self.config.bool_or_other("cleanup_old_models", None):
            self.cleanup_old_models()

    def _preload_train_epoch(self, epoch: int):
        """
        Creates the train data iterator for the next epoch already now, before the eval,
        so the DataLoader workers init the dataset and prefetch the first batches while the eval runs
        (config option ``torch_preload_next_train_epoch``).
        :func:`train_epoch` of that epoch then uses it, with the same result as creating it there:
        the train dataset gets the same epoch, and iter() the same random state.

        :param epoch: the next train epoch
        """
        print(f"Preloading train data for epoch {epoch}", file=log.v4)
        random_seed = self._get_train_epoch_random_seed(epoch)
        rng_state = torch.default_generator.get_state()
        # iter() draws the DataLoader seeds from this generator, see _BaseDataLoaderIter.
        # init_train_epoch seeds it like this for the epoch.
        torch.default_generator.manual_seed(random_seed)
        self._train_epoch_mp_shared.value = epoch  # read by the dataset reset in the workers
        self._preloaded_train_data_iter = iter(self._train_dataloader)
        self._preloaded_train_random_seed = random_seed
        self._preloaded_train_rng_state = torch.default_generator.get_state()
        torch.default_generator.set_state(rng_state)  # the eval gets the same random state as without preloading

    def _drop_preloaded_train_data(self):
        self._preloaded_train_data_iter = None
        self._preloaded_train_random_seed = None
        self._preloaded_train_rng_state = None

    def _do_save(self):
        if self._device == "meta":
            return False
        if not super()._do_save():
            return False
        return True

    def eval_model(self, *, skip_already_evaluated: bool = False):
        """
        Runs model on all eval datasets and calculates the loss.
        """
        if self._graph_capture is not None:
            # eval runs the plain dynamic-shape path; train_epoch re-enables
            self._graph_capture.set_bound_shapes_enabled(False)
        self._pt_model.eval()
        self._maybe_reset_dev_memory_caches()
        self._reset_dev_memory_stats()

        eval_dump_str = []
        dist_sync_device = None
        if self._torch_distributed_ctx:
            # as for the control sync in training: the same backend (e.g. NCCL, not gloo)
            dist_sync_device = "cpu" if self._torch_distributed_ctx.world_sync_on_cpu() else self._device

        dataset_names = [
            name
            for name in self.eval_datasets
            if not (skip_already_evaluated and self._is_dataset_evaluated(name=name))
        ]
        # A dataset which is split over the ranks must score the model which rank 0 saves.
        # Every rank keeps its own training state aside meanwhile.
        own_model_state = None
        if any(name in self._eval_datasets_on_all_ranks for name in dataset_names):
            own_model_state = self._take_rank0_model_state()

        for dataset_name in dataset_names:
            data_loader = self._eval_dataloaders[dataset_name]
            # Split over all ranks: every rank evaluates its shard of the dataset (see init_train_from_config),
            # and the sums are gathered at the end.
            # Otherwise, only rank 0 evaluates the dataset.
            on_all_ranks = dataset_name in self._eval_datasets_on_all_ranks

            if not on_all_ranks and self._torch_distributed_ctx and self._torch_distributed_ctx.rank() != 0:
                # We need to make sure the data loader iterator was created for proper synchronization.
                # However, this dataset is evaluated on rank 0 only.
                iter(data_loader)
                # We wait here until rank 0 is done w/ the eval.
                # Regularly synchronizing should fix potential timeout issues, like
                # https://github.com/rwth-i6/returnn/issues/1621.
                _has_data = torch.tensor([True], device=dist_sync_device, dtype=torch.int8)
                while _has_data:
                    torch.distributed.broadcast(_has_data, src=0)
                continue

            print(f"Evaluating dataset {dataset_name!r}", file=log.v3)

            self._on_epoch_start(dataset_name=dataset_name)

            accumulated_losses_dict = NumbersDict()
            accumulated_inv_norm_factors_dict = NumbersDict()
            step_idx = 0
            eval_start_time = time.monotonic()

            report_prefix = f"ep {self.epoch} {dataset_name} eval"
            with torch.no_grad():
                for extern_data_raw in data_loader:
                    if not on_all_ranks and self._torch_distributed_ctx and step_idx % 100 == 0:
                        _has_data = torch.tensor([True], device=dist_sync_device, dtype=torch.int8)
                        torch.distributed.broadcast(_has_data, src=0)

                    complete_frac = float(extern_data_raw["complete_frac"])
                    num_seqs = int(extern_data_raw["num_seqs"])

                    extern_data = extern_data_util.raw_dict_to_extern_data(
                        extern_data_raw,
                        extern_data_template=self.extern_data,
                        device=self._device,
                        float_dtype=self._default_float_dtype,
                        with_eval_targets=True,
                    )

                    # Not through the DDP wrapper when split over the ranks:
                    # eval needs no gradient sync, and any collective in a step would hang,
                    # as the ranks run different numbers of steps.
                    # The eval follows the training of the epoch.
                    self._run_step(
                        extern_data, train_func=True, epoch_continuous=float(self.epoch), _inside_wrapped=on_all_ranks
                    )
                    step_end_time = time.monotonic()

                    train_ctx = rf.get_run_ctx()

                    losses_dict = NumbersDict(
                        {
                            name: (
                                float(loss.get_summed_loss().raw_tensor.detach().cpu().item())
                                if self._device != "meta"
                                else float("nan")
                            )
                            for name, loss in train_ctx.losses.items()
                        }
                    )
                    inv_norm_factors_dict = NumbersDict(
                        {name: float(_to_raw(loss.get_inv_norm_factor())) for name, loss in train_ctx.losses.items()}
                    )

                    accumulated_losses_dict += losses_dict
                    accumulated_inv_norm_factors_dict += inv_norm_factors_dict
                    eval_info = self._maybe_extend_losses_info(losses_dict / inv_norm_factors_dict)
                    _print_process(
                        report_prefix,
                        step=step_idx,
                        eval_info=dict(eval_info),
                        complete_frac=complete_frac,
                        num_seqs=num_seqs,
                        start_elapsed=step_end_time - eval_start_time,
                        log_memory_usage_device=self._device if self._log_memory_usage else None,
                    )

                    step_idx += 1

            score_keys = None
            if on_all_ranks:
                # A rank with an empty shard ran no step here, so the score keys come along with the sums.
                score_keys = set()
                if step_idx > 0:
                    score_keys = {name for name, loss in rf.get_run_ctx().losses.items() if not loss.as_error}
                accumulated_losses_dict, accumulated_inv_norm_factors_dict, step_idx, score_keys = self._sum_over_ranks(
                    accumulated_losses_dict, accumulated_inv_norm_factors_dict, step_idx, score_keys
                )
            assert step_idx > 0, f"No data in dataset {dataset_name!r}."
            accumulated_losses_dict = accumulated_losses_dict / accumulated_inv_norm_factors_dict
            accumulated_losses_dict = self._maybe_extend_losses_info(accumulated_losses_dict, score_keys=score_keys)

            if self._tensorboard_writer and (not on_all_ranks or self._torch_distributed_ctx.rank() == 0):
                # write losses/errors to tensorboard
                for key, val in accumulated_losses_dict.items():
                    self._tensorboard_writer.add_scalar(
                        f"{dataset_name}/{key}", val, global_step=self.global_train_step
                    )
            self._wandb_log({f"{dataset_name}/{k}": v for k, v in accumulated_losses_dict.items()})

            self.learning_rate_control.set_epoch_error(
                self.epoch, {f"{dataset_name}_loss_{k}": v for k, v in accumulated_losses_dict.items()}
            )
            if self._do_save():
                self.learning_rate_control.save()

            # Same format as the TF engine.
            eval_dump_str += ["%s: %s" % (dataset_name, _format_score(dict(accumulated_losses_dict)))]

            if self._torch_distributed_ctx and not on_all_ranks:
                assert self._torch_distributed_ctx.rank() == 0
                _has_data = torch.tensor([False], device=dist_sync_device, dtype=torch.int8)
                torch.distributed.broadcast(_has_data, src=0)

            self._on_epoch_end(dataset_name=dataset_name)

        if own_model_state is not None:
            self._restore_model_state(own_model_state)

        if not self._torch_distributed_ctx or self._torch_distributed_ctx.rank() == 0:
            print(
                f"Epoch {self.epoch} evaluation:",
                " ".join(eval_dump_str) if eval_dump_str else "(No evaluations.)",
                file=log.v1,
            )

        self._maybe_report_dev_memory_stats()

        # Maybe sync train/dev/eval scores for the epoch.
        if self._torch_distributed_ctx:
            ls = [self.learning_rate_control.epoch_data[self.epoch]]
            torch.distributed.broadcast_object_list(ls, src=0, device=torch.device(dist_sync_device))
            assert isinstance(ls[0], self.learning_rate_control.EpochData)
            self.learning_rate_control.epoch_data[self.epoch] = ls[0]

    def _sum_over_ranks(
        self, losses: NumbersDict, inv_norm_factors: NumbersDict, num_steps: int, score_keys: Set[str]
    ) -> Tuple[NumbersDict, NumbersDict, int, Set[str]]:
        """
        :param losses: summed losses of the local shard of an eval dataset
        :param inv_norm_factors: summed inverse norm factors of the local shard
        :param num_steps: number of local steps
        :param score_keys: names of the losses which are scores, not errors (empty without a local step)
        :return: the sums over all ranks, and the union of the score keys.
            Every rank adds the parts in rank order, so every rank gets the same numbers.
        """
        parts = [None] * self._torch_distributed_ctx.size()
        torch.distributed.all_gather_object(parts, (losses, inv_norm_factors, num_steps, score_keys))
        losses, inv_norm_factors, num_steps, score_keys = NumbersDict(), NumbersDict(), 0, set()
        for part_losses, part_inv_norm_factors, part_num_steps, part_score_keys in parts:
            losses += part_losses
            inv_norm_factors += part_inv_norm_factors
            num_steps += part_num_steps
            score_keys |= part_score_keys
        return losses, inv_norm_factors, num_steps, score_keys

    def _model_state_tensors(self) -> List[torch.Tensor]:
        """
        :return: the params and buffers of the model
        """
        assert self._pt_model is not None
        return list(self._pt_model.parameters()) + list(self._pt_model.buffers())

    def _take_rank0_model_state(self) -> Optional[List[torch.Tensor]]:
        """
        Every rank overwrites the params and buffers of :func:`_model_state_tensors` with rank 0's, in place (so
        captured CUDA graphs keep their addresses), so that an eval which is split over the ranks scores the model
        which rank 0 saves.
        E.g. BatchNorm running statistics without distributed statistics,
        parameter averaging between its syncs or a learning rate per rank leave the ranks with different values.

        :return: this rank's own values, to put back via :func:`_restore_model_state`, None on rank 0
        """
        tensors = self._model_state_tensors()
        own = None
        if self._torch_distributed_ctx.rank() != 0:
            own = [tensor.detach().to("cpu", copy=True) for tensor in tensors]
        with torch.no_grad():
            for tensor in tensors:
                if tensor.is_contiguous():
                    torch.distributed.broadcast(tensor.data, src=0)
                    continue
                # broadcast needs contiguous memory, a strided tensor gets the values through a contiguous copy
                value = tensor.data.contiguous()
                torch.distributed.broadcast(value, src=0)
                tensor.data.copy_(value)
        return own

    def _restore_model_state(self, own: List[torch.Tensor]):
        """
        :param own: this rank's own values of the params and buffers, from :func:`_take_rank0_model_state`
        """
        with torch.no_grad():
            for tensor, value in zip(self._model_state_tensors(), own):
                tensor.data.copy_(value)

    def _wandb_init(self):
        """
        Create the W&B run, if enabled via wandb_opts.
        """

        if self._wandb_opts is None or self._wandb_run is not None:
            return

        # noinspection PyUnresolvedReferences,PyPackageRequirements
        import wandb
        import hashlib

        opts = self._wandb_opts.copy()
        task = self.config.value("task", "train")
        opts.setdefault("job_type", task)
        if self.config.files and not os.environ.get("WANDB_RUN_ID"):
            run_key = (task, [os.path.abspath(filename) for filename in self.config.files])
            opts.setdefault("id", hashlib.sha256(repr(run_key).encode("utf-8")).hexdigest())
        if os.environ.get("SLURM_JOB_NAME"):
            opts.setdefault("name", os.environ["SLURM_JOB_NAME"])
        if not any(k in opts for k in ("resume", "resume_from", "fork_from")):  # mutually exclusive
            opts.setdefault("resume", "allow")
        run_id = opts.get("id") or os.environ.get("WANDB_RUN_ID")
        if task == "train" and not run_id:
            print(
                "wandb_opts: no run 'id' given, a restarted job will create a new W&B run."
                " Set a fixed 'id' (e.g. the job hash) to continue the same run.",
                file=log.v2,
            )
        self._wandb_run = wandb.init(**opts)

    def _wandb_log(self, metrics: Dict[str, float], *, step: Optional[int] = None):
        """
        Log to Weights & Biases, if enabled via wandb_opts.

        :param metrics: metrics to log.
        :param step: the global train step of the metrics, default the current one
        """
        if self._wandb_run is not None:
            step = self.global_train_step if step is None else step
            self._wandb_run.log({**metrics, "epoch": self.epoch}, step=step)

    def _maybe_extend_losses_info(self, losses: NumbersDict, *, score_keys: Optional[Set[str]] = None) -> NumbersDict:
        """
        :param losses:
        :param score_keys: names of the losses which are scores, not errors.
            By default, taken from the losses of the last step in the current run ctx.
        :return: maybe extended losses
        """
        if self._calculate_exp_loss and losses.has_values():
            if score_keys is None:
                # Assume the current run ctx still has info about the losses from the last step.
                assert rf.get_run_ctx().losses
                score_keys = set(k for k, v in rf.get_run_ctx().losses.items() if not v.as_error)
            losses_ = {}
            for key, value in losses.items():
                losses_[key] = value
                if key in score_keys:
                    try:
                        losses_[f"{key}:exp"] = math.exp(value)
                    except OverflowError:
                        losses_[f"{key}:exp"] = float("inf")
            losses = NumbersDict(losses_)
        return losses

    def _create_data_loader(
        self, dataset: Dataset, *, train: bool = False, dataset_init_epoch: bool = True
    ) -> Union[DataLoader, PinMemoryDataLoader]:
        """
        :param dataset: RETURNN dataset
        :param train: Train might use a separate batch size in the config (batch_size_train vs batch_size_dev).
            Also online_shuffle_batches is only used in training.
        :param dataset_init_epoch: Whether to call dataset.init_seq_order(epoch=self.epoch) or not.
        :return: PyTorch data loader created from given RETURNN dataset,
            maybe wrapped for the background pinning, see :class:`PinMemoryDataLoader`
        """
        # Make sure that _dataset_reset does not keep a ref to `self`,
        # otherwise it would trigger to pickle `self` and all its members.
        if dataset_init_epoch:
            dataset_reset = returnn_dataset_wrapper.ReturnnDatasetResetMpSharedEpochCallback(
                dataset=dataset, epoch_mp_shared=self._train_epoch_mp_shared if train else self._epoch_mp_shared
            )
        else:
            dataset_reset = returnn_dataset_wrapper.ReturnnDatasetResetNoOpCallback()

        shard_workers = self.config.typed_value("torch_dataloader_shard_workers", None)
        assert shard_workers is None or isinstance(shard_workers, bool), (
            f"config torch_dataloader_shard_workers, expected bool or None, got {shard_workers!r}"
        )
        wrapped_dataset = returnn_dataset_wrapper.ReturnnDatasetIterDataPipe(
            dataset, reset_callback=dataset_reset, shard_workers=shard_workers
        )
        if (self._min_seq_length is not None) or (self._max_seq_length is not None):
            wrapped_dataset = data_pipeline.LenFilterDataPipe(
                wrapped_dataset, min_seq_length=self._min_seq_length, max_seq_length=self._max_seq_length
            )
        chunking = self.config.typed_value("chunking", None)
        min_chunk_size = self.config.typed_value("min_chunk_size", 0)
        if chunking:
            wrapped_dataset = data_pipeline.ChunkingIterDataPipe(
                wrapped_dataset, chunking, min_chunk_size=min_chunk_size
            )

        batches_dataset = data_pipeline.get_batching_iterable_dataset_from_config(
            dataset=wrapped_dataset, config=self.config, train=train
        )

        online_shuffle_batches = self.config.typed_value("online_shuffle_batches", None)
        if train and online_shuffle_batches:
            if isinstance(online_shuffle_batches, int):
                online_shuffle_batches = {"buffer_size": online_shuffle_batches}
            elif isinstance(online_shuffle_batches, dict):
                if "buffer_size" not in online_shuffle_batches:
                    raise ValueError(
                        f"config online_shuffle_batches, buffer_size not defined, got {online_shuffle_batches}"
                    )
            else:
                raise TypeError(
                    f"config online_shuffle_batches, expected int or dict, got {type(online_shuffle_batches)}"
                )
            # Note on random seed: This is handled by the PyTorch DataLoader iterator logic and IterDataPipe reset.
            # Specifically, when we create a new DataLoader iterator,
            # this will get fetch a new random number (from current Torch RNG state),
            # use that as seed for the shuffle buffer.
            # Note: In case of distributed training, it will broadcast the seed from rank 0 to all others.
            # This is maybe not really what we want?
            # https://discuss.pytorch.org/t/shuffleriterdatapipe-but-different-random-seed-per-distributed-rank/212612
            # I currently don't really see a good way to override this behavior.
            # Also note that we are likely using persistent multiprocessing data loader workers,
            # so calling torch.utils.data.graph_settings.apply_random_seed here in the main proc
            # will not have an effect then.
            batches_dataset = data_pipeline.ShufflingDataPipe(
                batches_dataset, monotonic_data_keys=("complete_frac", "seq_idx"), **online_shuffle_batches
            )

        loader_opts = self.config.typed_value("torch_dataloader_opts") or {}
        assert isinstance(loader_opts, dict), f"config torch_dataloader_opts, expected dict, got {type(loader_opts)}"

        if not dataset_init_epoch:
            loader_opts = loader_opts.copy()
            # We want to keep the current initialized seq order of the dataset.
            # Multiprocessing does not quite work with this
            # (the serialization of the dataset state does not cover the current seq order).
            loader_opts["num_workers"] = 0

        pin_in_background = False
        if (
            loader_opts.get("pin_memory")
            and loader_opts.get("num_workers", 1) > 0
            and str(self._device).startswith("cuda")
        ):
            # The DataLoader would pin in its own thread, also during a CUDA graph capture,
            # which invalidates the capture. Pin in our own thread instead, which waits for the captures.
            # Always, not only with torch_cuda_graph / torch_optimizer_step configured:
            # one code path, same speed as the DataLoader pinning.
            # (With num_workers 0, the DataLoader pins in the main thread, which is fine.)
            loader_opts = loader_opts.copy()
            loader_opts.pop("pin_memory")
            loader_opts.pop("pin_memory_device", None)
            pin_in_background = True

        data_loader = data_pipeline.create_data_loader_from_batches(batches_dataset, loader_opts)

        if data_loader.num_workers > 0:  # uses multi processing
            # We are not using the dataset anymore here in the main proc,
            # so free all resources as much as we can.
            # https://github.com/rwth-i6/returnn/issues/1443
            # Do this after creating the data loader - so in case it used the fork start method,
            # it would still potentially have resources ready to use.
            dataset.finish_epoch(free_resources=True)

        if pin_in_background:
            return PinMemoryDataLoader(data_loader, device=self._device)
        return data_loader

    @contextmanager
    def _run_ctx_mgr(self):
        with ExitStack() as stack:
            if self._use_autocast:
                stack.enter_context(autocast(device_type=self._device.split(":")[0], dtype=self._autocast_dtype))
            stack.enter_context(rf.set_default_device_ctx(self._device))
            if self._default_float_dtype:
                stack.enter_context(rf.set_default_float_dtype_ctx(str(self._default_float_dtype).split(".")[-1]))
                stack.enter_context(_set_torch_default_dtype_ctx_mgr(self._default_float_dtype))
            stack.enter_context(record_function("model_step"))
            yield

    def _run_step(
        self,
        extern_data: TensorDict,
        *,
        train_flag: bool = False,
        train_func: bool,
        step: Optional[Union[int, Tensor]] = None,
        epoch: Optional[Union[int, Tensor]] = None,
        epoch_continuous: Optional[Union[float, Tensor]] = None,
        _inside_wrapped: bool = False,
        func: Optional[Callable] = None,
        func_kwargs: Optional[Dict[str, Any]] = None,
    ):
        """
        :param extern_data: model inputs for the step
        :param train_flag: whether the model is in train mode (e.g. dropout enabled)
        :param train_func: whether to run the train step func (losses) or the forward step func (outputs)
        :param step: override for the run-ctx global train step
            (e.g. a device tensor under CUDA-graph capture, see :mod:`returnn.torch.util.graph_capture`)
        :param epoch: override for the run-ctx epoch, like ``step``
        :param epoch_continuous: the run-ctx continuous epoch for the train step func, None if not known
        :param _inside_wrapped: internal, for the DDP-wrapped module call
        :param func: a function to run instead of the configured step function, under the same run ctx,
            e.g. one segment of a train step (see ``torch_cuda_graph`` "segmented")
        :param func_kwargs: further keyword arguments for the step function
        :return: whatever the step function returns (nothing through the DDP-wrapped module);
            the outputs and losses are written to the run context (:func:`rf.get_run_ctx`).
        """
        if self._ddp_pt_model is not None and not _inside_wrapped:
            self._ddp_pt_model(
                extern_data=extern_data, train_flag=train_flag, train_func=train_func, epoch_continuous=epoch_continuous
            )
            return None

        if step is None:
            step = self.global_train_step
        if epoch is None:
            epoch = self.epoch
        if train_func:
            assert self._train_step_func is not None
            f = self._train_step_func
            rf.init_train_step_run_ctx(train_flag=train_flag, step=step, epoch=epoch, epoch_continuous=epoch_continuous)
        else:
            assert self._forward_step_func is not None, "define forward_step in the config"
            f = self._forward_step_func
            rf.init_forward_step_run_ctx(expected_outputs=self._forward_step_expected_outputs, step=step, epoch=epoch)
        if func is not None:
            f = func
        elif train_func and getattr(f, "graph_segments", None) is not None and not rf.is_static_traceable():
            # a segmented train step crosses the boundary between its segments also where it is not replayed
            f = functools.partial(graph_capture.run_segments, f.graph_segments)

        sentinel_kw = util.get_fwd_compat_kwargs()
        with self._run_ctx_mgr():
            if not self._hot_reloader:  # common path
                return f(model=self._orig_model, extern_data=extern_data, **sentinel_kw, **(func_kwargs or {}))

            while True:
                # We are maybe trying again. Clear outputs/losses.
                rf.get_run_ctx().outputs.data.clear()
                rf.get_run_ctx().losses.clear()

                try:
                    res = f(model=self._orig_model, extern_data=extern_data, **sentinel_kw, **(func_kwargs or {}))
                    r = self._hot_reloader.user_interaction(return_actions={"t": "try again", "c": "continue"})
                    if r == "t":
                        continue
                    elif r == "c":
                        return res
                    else:
                        raise ValueError(f"Invalid hot reloader action {r!r}")

                except (Exception, KeyboardInterrupt) as exc:
                    print("Exception in model step function with hot reloading enabled:", file=log.v1)
                    help_on_torch_exception(exc, model=self._orig_model)
                    sys.excepthook(type(exc), exc, exc.__traceback__)
                    self._hot_reloader.user_interaction()

    def _load_model(self):
        """
        Sets self._model to a torch.nn.Module.
        """
        # Check existing model. This takes `load` and `load_epoch` into account,
        # and also whether we are in train or eval mode.
        epoch, model_epoch_filename = self.get_epoch_model(self.config)
        step = None

        filename = None
        checkpoint_state = None
        if model_epoch_filename:
            filename = model_epoch_filename + util.get_model_filename_postfix()
            if not os.path.exists(filename) and os.path.exists(model_epoch_filename):
                filename = model_epoch_filename
            print("Load model %s" % (filename,), file=log.v4)
            checkpoint_state = _torch_load(filename, device=self._device)
            if epoch is None:
                epoch = checkpoint_state.get("epoch", self._start_epoch or 1)
            step = checkpoint_state.get("step", 1)
            print(f"  epoch {epoch}, global train step {step}", file=log.v4)
            # The checkpoint was saved when the step was already increased (but not the epoch yet).
            # Restore the last step.
            # Below, we will increase the step again in case we are training.
            step -= 1

        is_training = self.config.value("task", "train") == "train"
        is_first_train_epoch = not epoch and (is_training or self.config.value("task", "train") == "initialize_model")

        if not model_epoch_filename:
            step = 0
            epoch = self._start_epoch or 1

        self._create_model(epoch=epoch, step=step)

        non_critical_for_restore_set = set()
        if isinstance(self._orig_model, rf.Module):
            for key, param in self._orig_model.named_parameters():
                assert isinstance(param, rf.Parameter)
                if param.non_critical_for_restore:
                    non_critical_for_restore_set.add(key)

        self._ignore_param_set.clear()
        loaded_state_keys = set()
        missing_keys = set()
        unexpected_keys = set()
        if checkpoint_state is not None:
            model_state = checkpoint_state.get("model", checkpoint_state)
            loaded_state_keys.update(model_state.keys())
            missing_keys_main_ckpt, unexpected_keys_main_ckpt = self._pt_model.load_state_dict(
                model_state, strict=False
            )
            missing_keys.update(missing_keys_main_ckpt)
            unexpected_keys.update(unexpected_keys_main_ckpt)
            if unexpected_keys_main_ckpt:
                print(
                    f"Note: While loading {filename}, unexpected key(s) in state_dict: "
                    + ", ".join(map(repr, sorted(unexpected_keys_main_ckpt))),
                    file=log.v4,
                )
            del model_state
        # https://github.com/rwth-i6/returnn/issues/1345
        del checkpoint_state
        gc.collect()

        preload_from_files = self.config.typed_value("preload_from_files", {})
        if preload_from_files:
            model_state_keys_set = set(self._pt_model.state_dict().keys())
            # see `preload_from_files` in tf engine and `returnn.tf.network.CustomCheckpointLoader`
            # We use the reversed sorted order here to achieve consistent behavior with the TF engine.
            # There, the keys are used in sorted order but if a variable is loaded,
            # it will not be considered anymore afterward.
            # So the first occurrence is used.
            # Here, we overwrite variables even if they have been loaded before.
            # In order to get consistent behavior, we use the reversed order.
            for preload_key, opts in reversed(sorted(preload_from_files.items())):
                assert isinstance(opts, dict) and "filename" in opts
                init_for_train: Union[bool, str] = opts.get("init_for_train", False)
                if init_for_train:
                    if isinstance(init_for_train, str) and init_for_train == "always":
                        # No matter if this is the first train epoch
                        # or training with loading some prev epoch,
                        # those parameters will always be loaded via preload_from_files,
                        # and thus also not stored in our own checkpoint.
                        pass
                    elif isinstance(init_for_train, bool) and init_for_train:
                        if not is_first_train_epoch:
                            continue
                    else:
                        raise ValueError(
                            f"preload key {preload_key}:"
                            f" invalid init_for_train value {init_for_train!r} (type {type(init_for_train).__name__})"
                        )
                else:  # default: init for recog
                    if is_training:
                        continue
                if opts["filename"] is None:
                    print(f"Pre-load (initialize) weights for key '{preload_key}'", file=log.v3)
                    if opts.get("pattern", None) is not None:
                        pattern = opts["pattern"]
                        match = re.compile(fnmatch.translate(pattern)).match
                    elif opts.get("prefix", None) is not None:
                        match = re.compile(re.escape(opts["prefix"]) + ".*").fullmatch
                    else:
                        raise ValueError(f"preload key {preload_key} without file {opts}: no pattern or prefix given")
                    remove = []
                    for name in self._pt_model.state_dict().keys():
                        if match(name) and name in missing_keys:
                            remove.append(name)
                    if remove:
                        print(f"Randomly initialize params: {remove}", file=log.v3)
                        missing_keys.difference_update(remove)
                    else:
                        print("(No relevant parameters matching.)", file=log.v3)
                    continue
                print(f"Pre-load weights for key '{preload_key}' from {opts['filename']}", file=log.v3)
                preload_model_state = _torch_load(opts["filename"], device=self._device)
                if opts.get("checkpoint_key", "model") is not None:
                    # This can be used if an external checkpoint saves a checkpoint a different structure that just the
                    # model state dict. E.g., if a checkpoint is created using
                    # `torch.save({"model": model.state_dict(), "optimizer": optimizer.state)_dict(), ...})`
                    # we can set checkpoint_key = "model" to load the model.
                    # Currently, this only supports single level dicts, but it could be extended if needed.
                    preload_model_state = preload_model_state[opts.get("checkpoint_key", "model")]
                if opts.get("prefix", ""):
                    # Only params with this prefix should be loaded.
                    # They are expected to be in the checkpoint without this prefix.
                    # By adding the prefix to all params,
                    # we make sure that only params matching this condition are loaded.
                    # This is in line with the behavior of the TF engine.
                    preload_model_state = {opts["prefix"] + key: value for key, value in preload_model_state.items()}
                ignore_params = opts.get("ignore_params", [])
                ignore_params_prefixes = opts.get("ignore_params_prefixes", [])
                for key in list(preload_model_state.keys()):
                    if key in ignore_params or any(
                        [key.startswith(ignore_key) for ignore_key in ignore_params_prefixes]
                    ):
                        print(f"Ignoring variable {key}", file=log.v3)
                        preload_model_state.pop(key)
                for new_name, name_in_checkpoint in opts.get("var_name_mapping", {}).items():
                    preload_model_state[new_name] = preload_model_state.pop(name_in_checkpoint)
                if init_for_train == "always":
                    self._ignore_param_set.update(set(preload_model_state.keys()).intersection(model_state_keys_set))
                missing_keys_preload, unexpected_keys_preload = self._pt_model.load_state_dict(
                    preload_model_state, strict=False
                )
                preload_model_state_keys = set(preload_model_state.keys())
                loaded_state_keys.update(preload_model_state.keys())
                missing_keys.difference_update(preload_model_state.keys())

                custom_missing_load_func = opts.get("custom_missing_load_func")
                if custom_missing_load_func:
                    custom_missing_vars_map = {}
                    for var_name in missing_keys_preload:
                        var_shape = self._pt_model.state_dict()[var_name].shape
                        var_val = custom_missing_load_func(
                            name=var_name,
                            shape=var_shape,
                            preload_model_state=preload_model_state,
                            **util.get_fwd_compat_kwargs(),
                        )
                        if var_val is not None:
                            assert var_val.shape == var_shape
                            custom_missing_vars_map[var_name] = var_val
                    preload_model_state.update(custom_missing_vars_map)
                    missing_keys_preload, unexpected_keys_preload = self._pt_model.load_state_dict(
                        preload_model_state, strict=False
                    )
                    loaded_state_keys.update(preload_model_state.keys())
                    missing_keys.difference_update(preload_model_state.keys())

                del preload_model_state
                gc.collect()

                if opts.get("prefix", ""):
                    prefix_keys = [key for key in self._pt_model.state_dict() if key.startswith(opts.get("prefix", ""))]
                    if not prefix_keys:
                        raise Exception(
                            "No keys with prefix %r found in model.\nModel params:\n%s"
                            % (opts.get("prefix", ""), ", ".join(name for name, _ in self._pt_model.named_parameters()))
                        )
                else:
                    prefix_keys = model_state_keys_set
                missing_keys_preload = (
                    set(prefix_keys).intersection(set(missing_keys_preload)).difference(loaded_state_keys)
                )
                unexpected_keys_preload = (
                    set(prefix_keys).intersection(set(unexpected_keys_preload)).difference(loaded_state_keys)
                )
                if not preload_model_state_keys.intersection(prefix_keys):
                    raise Exception(
                        f"No keys with prefix {opts.get('prefix', '')!r} found in preload model state.\n"
                        f"Preload model state keys: {preload_model_state_keys}\n"
                        f"Model state keys: {model_state_keys_set}"
                    )
                if missing_keys_preload and not opts.get("ignore_missing", False):
                    missing_keys.update(missing_keys_preload)
                if missing_keys_preload:
                    print(f"Missing keys: {missing_keys_preload}", file=log.v4)
                if unexpected_keys_preload:
                    print(
                        f"Note: While loading preload_from_files {opts['filename']}, unexpected key(s) in state_dict: "
                        + ", ".join(map(repr, sorted(unexpected_keys_preload))),
                        file=log.v4,
                    )
                    unexpected_keys.update(unexpected_keys_preload)

        if self._ignore_param_set:
            util_module.convert_parameters_to_buffers(self._pt_model, self._ignore_param_set, persistent=False)

        if missing_keys.intersection(non_critical_for_restore_set):
            # We ignore missing keys which are non-critical for restore.
            print(
                "Ignoring missing keys which are non-critical for restore:",
                missing_keys.intersection(non_critical_for_restore_set),
                file=log.v4,
            )
            missing_keys.difference_update(non_critical_for_restore_set)
        if missing_keys:
            raise Exception(
                "\n".join(
                    [
                        f"While loading model {filename}, preload_from_files {bool(preload_from_files)}:",
                        "Unexpected key(s) in state_dict: " + ", ".join(map(repr, sorted(unexpected_keys))),
                        "Missing key(s) in state_dict: " + ", ".join(map(repr, sorted(missing_keys))),
                        "Any missing key is an error.",
                    ]
                )
            )

        if self._default_float_dtype:
            self._pt_model.to(dtype=self._default_float_dtype)
        self._pt_model.to(self._device)

        if model_epoch_filename and is_training:
            # We loaded a model from a checkpoint, and the epoch and step were taken from it.
            # The epoch was just finished, so we need to increment it.
            # We decremented the step above.
            epoch += 1
            step += 1
        self.set_epoch(epoch)  # in training, this will be reset to start_epoch
        self.global_train_step = step
        self._wandb_init()

        load_model_post_hooks = self.config.typed_value("load_model_post_hooks")
        if load_model_post_hooks:
            with self._run_ctx_mgr():
                sentinel_kw = util.get_fwd_compat_kwargs()
                for hook in load_model_post_hooks:
                    hook(model=self._orig_model, **sentinel_kw)

    def _create_model(self, *, epoch: int, step: int):
        """
        Set up self._pt_model and self._orig_model
        by calling get_model from the config.

        Note on the `epoch` and `step` args:
        In case we are loading a model:
          This is the epoch and step of the model we are loading.
        In case we are initializing a model:
          Epoch starts at 1, step starts at 0.
        The step is the global train step, i.e. the number of train steps we have done so far over all epochs,
        so it does not reset to 0 at each epoch.
        In a checkpoint, we stored the epoch of the most recent epoch we just finished.
        We stored the global train step after we already incremented it (that's why you have step -= 1 above).
        The checkpoint is always stored when we just have finished the epoch.

        :param epoch:
        :param step:
        """
        # See :mod:`rf.rand` docstring for an explanation of this logic.
        random_seed = self.config.int("random_seed", 42)
        random_seed = (epoch * 193939 + step * 19937 + random_seed * 27644437 + 479001599) % (2**31)
        rf.set_random_seed(random_seed)

        get_model_func = self.config.typed_value("get_model")
        assert get_model_func, "get_model not defined in config"
        sentinel_kw = util.get_fwd_compat_kwargs()
        model = get_model_func(epoch=epoch, step=step, device=self._device, **sentinel_kw)
        self._orig_model = model
        if isinstance(model, rf.Module):
            self._pt_model = rf_module_to_pt_module(model)
        elif isinstance(model, torch.nn.Module):
            self._pt_model = model
        else:
            raise TypeError(f"get_model returned {model} of type {type(model)}, expected rf.Module or torch.nn.Module")
        assert isinstance(self._pt_model, torch.nn.Module)
        print("Model:", self._pt_model, file=log.v4)
        num_params = sum([parameter.numel() for parameter in self._pt_model.parameters()])
        print(f"net params #: {num_params}", file=log.v2)

    def get_pt_model(self) -> Optional[torch.nn.Module]:
        """
        :return: PyTorch Module. in case this is using RF, it will return the wrapped module
        """
        return self._pt_model

    def _save_model(self):
        """
        Saves the state of self._model to file.
        """
        if not self._do_save():
            return
        filename = self.get_epoch_model_filename() + util.get_model_filename_postfix()
        directory = os.path.dirname(filename)
        if not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)

        print("Save model under %s" % (filename,), file=log.v4)
        # First write to a temp-file, to be sure that writing happens without errors,
        # and only afterward rename to the target file.
        tmp_filename = filename + ".tmp_write"
        if os.path.exists(tmp_filename):
            os.unlink(tmp_filename)
        state_dict = self._pt_model.state_dict()
        if self._ignore_param_set:
            # Do some extra check that we don't save the ignored parameters.
            # Should not be in the state_dict anymore because we should have converted them to buffers
            # via util_module.convert_parameters_to_buffers before.
            remaining = set(state_dict.keys()).intersection(self._ignore_param_set)
            assert not remaining, f"_save_model: found remaining params in state_dict to ignore: {remaining}"
        torch.save(
            {
                "model": state_dict,
                "epoch": self.epoch,
                "step": self.global_train_step,
                "effective_learning_rate": self._updater.get_effective_learning_rate() if self._updater else None,
                "returnn_version": returnn.__long_version__,
            },
            tmp_filename,
        )
        os.rename(tmp_filename, filename)

    def get_pt_optimizer(self) -> Optional[torch.optim.Optimizer]:
        """
        :return: PyTorch optimizer
        """
        if not self._updater:
            return None
        return self._updater.get_optimizer()

    def _load_optimizer(self, *, epoch: int):
        """
        Loads a torch.optim.Optimizer from disk and uses it as the optimizer.
        This function is a wrapper to Updater.load_optimizer().
        """
        filename = self.get_epoch_model_filename(epoch=epoch) + ".opt" + util.get_model_filename_postfix()
        self._updater.load_optimizer(filename)

    def _save_optimizer(self):
        """
        Saves the optimizer state to a file.
        This function is a wrapper to Updater.save_optimizer().
        """
        if not self._do_save():
            return
        filename = self.get_epoch_model_filename() + ".opt" + util.get_model_filename_postfix()
        self._updater.save_optimizer(filename)

        # keep only the last two optimizer states (two in case one file gets corrupted)
        clean_epoch = self.epoch - 2
        apply_keep_logic = self.config.bool("apply_cleanup_old_models_to_optim_states", False)
        if clean_epoch > 0 and not apply_keep_logic:
            filename = self.get_epoch_model_filename(epoch=clean_epoch) + ".opt" + util.get_model_filename_postfix()
            if os.path.isfile(filename):
                os.unlink(filename)

    def forward_with_callback(
        self,
        *,
        dataset: Dataset,
        callback: ForwardCallbackIface,
        dataset_init_epoch: bool = True,
        allow_skipping_seqs: bool = False,
    ):
        """forward"""
        assert isinstance(dataset, Dataset)
        assert isinstance(callback, ForwardCallbackIface)

        epoch_start_time = time.monotonic()
        elapsed_computation_time = 0.0

        self._pt_model.eval()
        self._maybe_reset_dev_memory_caches()
        self._reset_dev_memory_stats()

        if dataset_init_epoch:
            if not self.config.bool("sort_dataset", True):
                pass
            elif dataset.seq_ordering == "sorted_reverse":
                pass
            elif dataset.supports_seq_order_sorting():
                # We can sort it. Sort it in reverse to make sure that we have enough memory right at the beginning.
                print("Dataset supports sorting, i.e. it will be sorted for optimal performance.", file=log.v3)
                dataset.seq_ordering = "sorted_reverse"
            else:
                print(
                    "Dataset does not support sorting, i.e. it will not be sorted for optimal performance.",
                    file=log.v3,
                )

        if allow_skipping_seqs:
            # Dangerous! If you enable this, you could lose sequences,
            # and your evaluation pipeline may silently produce incorrect results!
            print(
                f"Note: allow_skipping_seqs is enabled (with min_seq_length {self._min_seq_length},"
                f" max_seq_length {self._max_seq_length}),"
                f" this may lead to incorrect evaluation results!",
                file=log.v2,
            )
        else:
            assert (self._min_seq_length is None) and (self._max_seq_length is None), (
                f"min_seq_length {self._min_seq_length}, max_seq_length {self._max_seq_length} not allowed,"
                f" we want to keep all source sentences."
            )

        data_loader = self._create_data_loader(dataset, dataset_init_epoch=dataset_init_epoch)
        if self._forward_auto_split_batch_on_oom:
            data_loader = QueuedDataIter(data_loader)

        batch_dim = extern_data_util.get_batch_dim_from_extern_data(self.extern_data)

        def _get_tensor_wo_batch_numpy(x: Tensor) -> Tensor:
            if batch_dim not in x.dims:
                raise Exception(f"Expected {batch_dim} in {x}.")
            if x.dims.index(batch_dim) != 0:
                x = x.copy_move_axis(x.dims.index(batch_dim), 0)

            y_kwargs = x.copy_template_excluding_axis(0).get_kwargs()
            y_kwargs["dims"] = [_get_dim_tag_wo_batch(dim) for dim in y_kwargs["dims"]]
            y = Tensor(**y_kwargs)

            if x.batch_ndim > 1:
                raw = x.raw_tensor[batch_idx]
            else:
                # Keep it as ndarray.
                raw = x.raw_tensor[batch_idx : batch_idx + 1].reshape(())
            if any(d is not d_ for d, d_ in zip(x.dims[1:], y.dims)):  # replaced any dims?
                # Cut off any padding.
                raw = raw[tuple(slice(None, dim.get_dim_value()) for dim in y.dims)]
            # Convert it to Numpy array.
            # Note that users might also want to get the PyTorch tensors instead.
            # They might even want to get the whole batched tensor.
            # If that use cases comes up at some later point,
            # we can introduce it as an option, sth like "forward_raw_tensors" or so.
            # Currently, this callback interface is intended to also be used by other backends,
            # and then the user can always assume Numpy arrays.
            if isinstance(raw, torch.Tensor):  # might already be numpy array
                raw = raw.detach().cpu()
                if raw.dtype == torch.bfloat16:
                    raw = raw.float()
                raw = raw.numpy()
            y.raw_tensor = raw
            return y

        def _get_dim_tag_wo_batch(dim: Dim) -> Dim:
            """
            This is for dim tags with dyn_size_ext which include the batch_dim,
            e.g. the standard [batch] sizes.
            In the callback, we pass each sequence without the batch dim,
            so we must adapt the dim tags.
            """
            if dim.dyn_size_ext is None:
                return dim
            if batch_dim not in dim.dyn_size_ext.dims:
                return dim
            new_dim = dim.copy()
            new_dim.dyn_size_ext = _get_tensor_wo_batch_numpy(dim.dyn_size_ext)
            return new_dim

        report_prefix = f"ep {self.epoch} {dataset.name} forward"
        with torch.no_grad():
            callback.init(model=self._orig_model)

            step_idx = 0
            for extern_data_raw in data_loader:
                step_begin_time = time.monotonic()

                complete_frac = float(extern_data_raw["complete_frac"])
                num_seqs = int(extern_data_raw["num_seqs"])

                if self._forward_step_expected_outputs:
                    # Also resets any dyn dims, which might have been set in the prev step.
                    self._forward_step_expected_outputs.reset_content()
                extern_data = extern_data_util.raw_dict_to_extern_data(
                    extern_data_raw,
                    extern_data_template=self.extern_data,
                    device=self._device,
                    float_dtype=self._default_float_dtype,
                )
                try:
                    self._run_step(extern_data, train_func=False)
                except Exception as exc:
                    if (
                        isinstance(exc, torch.cuda.OutOfMemoryError)
                        and self._forward_auto_split_batch_on_oom
                        and extern_data_util.raw_dict_can_split_batch(extern_data_raw)
                    ):
                        help_on_torch_exception(
                            exc,
                            step_idx=step_idx,
                            model=self._orig_model,
                            extern_data=extern_data,
                            always_direct_print=True,
                        )
                        util.traceback_clear_frames(exc.__traceback__)
                        diagnose_gpu.garbage_collect()
                        print(f"{report_prefix}, split step {step_idx} batch and try again...", file=log.v3)
                        data_loader.extend(extern_data_util.raw_dict_split_batch(extern_data_raw, splits=2))
                        continue
                    help_on_torch_exception(exc, step_idx=step_idx, model=self._orig_model, extern_data=extern_data)
                    raise
                ctx = rf.get_run_ctx()
                ctx.check_outputs_complete()

                model_outputs = ctx.outputs
                for batch_idx in range(batch_dim.get_dim_value()):
                    seq_tag = extern_data["seq_tag"].raw_tensor[batch_idx].item()
                    model_outputs_per_batch = TensorDict()
                    for k, v in model_outputs.data.items():
                        model_outputs_per_batch.data[k] = _get_tensor_wo_batch_numpy(v)
                    callback.process_seq(seq_tag=seq_tag, outputs=model_outputs_per_batch)

                step_end_time = time.monotonic()
                step_duration = step_end_time - step_begin_time
                elapsed_computation_time += step_duration

                _print_process(
                    report_prefix,
                    step=step_idx,
                    eval_info=None,
                    step_duration=step_duration,
                    start_elapsed=step_end_time - epoch_start_time,
                    complete_frac=complete_frac,
                    num_seqs=num_seqs,
                    batch_size_info=_get_batch_size_info(extern_data) if self._log_batch_size else None,
                    log_memory_usage_device=self._device if self._log_memory_usage else None,
                )
                step_idx += 1

            callback.finish()

        elapsed = time.monotonic() - epoch_start_time
        elapsed_computation_percentage = elapsed_computation_time / elapsed
        print(
            "Forward %i steps, %s elapsed (%.1f%% computing time)"
            % (step_idx, hms(elapsed), (elapsed_computation_percentage * 100.0)),
            file=log.v3,
        )

        self._maybe_report_dev_memory_stats()

    @staticmethod
    def delete_model(filename):
        """
        :param str filename:
        :return: accumulated file-size in bytes of deleted files
        :rtype: int
        """
        # This assumes PyTorch models here.
        # They consist of a file with the extension ".pt" and potentially an optimizer state with extension ".opt.pt"

        count_bytes = 0
        fname = filename + ".pt"
        assert os.path.exists(fname)
        count_bytes += os.stat(fname).st_size
        os.remove(fname)
        opt_fname = filename + ".opt.pt"
        if os.path.exists(opt_fname):
            count_bytes += os.stat(opt_fname).st_size
            os.remove(opt_fname)
        assert count_bytes > 0
        return count_bytes

    def _check_missing_eval(self):
        """
        Checks if there are outstanding tasks (eval_model) for the epoch,
        and executes them.
        """
        if not self.learning_rate_control.filename:
            return
        if self._start_epoch == 1:
            return

        # If the learning rate (scores) file is somehow corrupt,
        # check that and stop, otherwise we would potentially corrupt the data even more.
        for epoch in range(self.get_start_epoch_no_existing_model(self.config), self._start_epoch - 1):
            for name in ["train"] + list(self.eval_datasets.keys()):
                if not self._is_dataset_evaluated(name=name, epoch=epoch):
                    raise Exception(f"Scores of epoch {epoch} for {name} are missing.")

        self.set_epoch(self._start_epoch - 1)
        if not self._is_dataset_evaluated(name="train"):
            raise Exception(f"Scores of last train epoch {self.epoch} are missing.")
        for name in self.eval_datasets.keys():
            if not self._is_dataset_evaluated(name=name):
                # This can happen when we have a previous model but did not test it yet.
                print(f"Last epoch model not yet evaluated on {name}. Doing that now.", file=log.v3)
                self.eval_model(skip_already_evaluated=True)
                break


def _to_raw(n: Union[int, float, Tensor]):
    if isinstance(n, (int, float)):
        return n
    if isinstance(n, Tensor):
        x = n.raw_tensor.detach().cpu()
        if x.dtype == torch.bfloat16:
            x = x.float()
        return x.numpy()
    raise TypeError(f"Unexpected {n} of type {type(n)}")


class _StepValues:
    """
    The losses, loss norm factors and grad norm of one train step, read to the host with at most one wait.
    The values on a CUDA device go into one pinned host buffer through a non-blocking copy,
    and only :func:`get` waits for that copy.
    So under graph capture the engine launches the next step before it reads a step's values,
    and the GPU does not idle while the host reads, logs and prepares the next batch.
    """

    def __init__(self, values: Dict[str, Union[int, float, Tensor, torch.Tensor]]):
        """
        :param values: by name, a number, an RF tensor or a raw tensor, each a scalar
        """
        self._host: Dict[str, float] = {}
        self._pending_names: List[str] = []
        self._buffer: Optional[torch.Tensor] = None
        self._event: Optional[torch.cuda.Event] = None
        pending = []
        for name, value in values.items():
            if isinstance(value, Tensor):
                value = value.raw_tensor
            if not isinstance(value, torch.Tensor):
                self._host[name] = float(value)
            elif value.device.type == "cuda":
                self._pending_names.append(name)
                pending.append(value.detach().reshape(()).to(torch.float64))
            elif value.device.type == "meta":
                self._host[name] = float("nan")
            else:
                self._host[name] = float(value.detach().cpu().double().reshape(()))
        if pending:
            stacked = torch.stack(pending)
            self._buffer = torch.empty(stacked.shape, dtype=stacked.dtype, pin_memory=True)
            self._buffer.copy_(stacked, non_blocking=True)
            self._event = torch.cuda.Event()
            self._event.record()

    def get(self) -> Dict[str, float]:
        """
        :return: every value as a float, after waiting for the copy from the device if it still runs
        """
        if self._event is not None:
            self._event.synchronize()
            self._host.update(zip(self._pending_names, self._buffer.tolist()))
            self._event = None
        return self._host


def _print_process(
    report_prefix: str,
    *,
    step: int,
    eval_info: Optional[Dict[str, Any]] = None,
    batch_size_info: Optional[Dict[str, Any]] = None,
    step_duration: Optional[float] = None,
    start_elapsed: Optional[float] = None,
    complete_frac: Optional[float] = None,
    num_seqs: Optional[int] = None,
    log_memory_usage_device: Optional[str] = None,
):
    """
    Similar but simplified from TF engine _print_process.

    :param report_prefix:
    :param step: for this epoch
    :param eval_info:
    :param batch_size_info:
    :param step_duration: time elapsed for this step (secs)
    :param start_elapsed: time elapsed since epoch start (secs)
    :param complete_frac: how much of the current epoch is already consumed
    :param num_seqs: total number of seqs this epoch
    :param log_memory_usage_device: if given, will log memory usage (peak allocated memory)
    :return: nothing, will be printed to log
    """
    if log.verbose[5]:  # report every minibatch
        if step == 0 and num_seqs is not None and num_seqs >= 0:
            print(f"{report_prefix} num_seqs: {num_seqs}", file=log.v5)
        info = [report_prefix, "step %i" % step]
        if eval_info:  # Such as score.
            info += ["%s %s" % (k, _format_score_value(v)) for k, v in eval_info.items()]
        if batch_size_info:
            info += ["%s %s" % (k, _format_score_value(v)) for k, v in batch_size_info.items()]
        if log_memory_usage_device:
            dev = torch.device(log_memory_usage_device)
            if dev.type == "cuda":
                pool = graph_pools_reserved()
                # The reported usage is the real GPU need: the tracked peak PLUS the
                # CUDA-graph private pool (replay working memory, freed as tensors but
                # retained for replay -- INVISIBLE in the allocated stats; measured loq
                # graphc: 9GB allocated peak, 46GB resident). No double counting: the peak
                # stats are reset right after the capture, where the pool was still live
                # (see GraphCapturedTrainStep). With no pool this is max_memory_allocated,
                # exactly as before. Deliberately NOT memory_reserved: that also counts
                # unrelated allocator cache.
                usage = torch.cuda.max_memory_allocated(dev) + pool
                info += [f"mem_usage:{log_memory_usage_device} {util.human_bytes_size(usage)}"]
                if pool:
                    info += [f"mem_graph_pool:{log_memory_usage_device} {util.human_bytes_size(pool)}"]
        if step_duration is not None:
            info += ["%.3f sec/step" % step_duration]
        if start_elapsed is not None:
            info += ["elapsed %s" % hms(start_elapsed)]
        if complete_frac not in (-1, None):
            assert 1 >= complete_frac > 0, f"{step} step, {complete_frac} complete_frac"
            assert start_elapsed is not None
            total_time_estimated = start_elapsed / complete_frac
            remaining_estimated = total_time_estimated - start_elapsed
            info += [
                "exp. remaining %s" % hms(remaining_estimated),
                "complete %.02f%%" % (complete_frac * 100),
            ]
        if start_elapsed is not None and complete_frac is None:
            info += ["(unk epoch len)"]
        print(", ".join(filter(None, info)), file=log.v5)


def _format_score(score: Dict[str, float]) -> str:
    """
    Like the TF engine format_score.

    :param score:
    :return: score(s) as str
    """
    if not score:
        return "None"
    if len(score) == 1:
        return _format_score_value(list(score.values())[0])
    return " ".join(["%s %s" % (k, _format_score_value(v)) for k, v in score.items()])


def _format_score_value(v: Any) -> str:
    if isinstance(v, float):
        if abs(v) > 1.0e3 or abs(v) < 1.0e-3:
            return f"{v:.3e}"
        else:
            return f"{v:.3f}"
    return str(v)


def _get_gpu_device() -> Optional[str]:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return "mps"
    return None


def _get_batch_size_info(extern_data: TensorDict) -> Dict[str, int]:
    batch_dim = extern_data_util.get_batch_dim_from_extern_data(extern_data)
    info = {"num_seqs": int(batch_dim.get_dim_value())}
    covered_dims = {batch_dim}
    for k, v in extern_data.data.items():
        for dim in v.dims:
            if dim.is_dynamic() and dim not in covered_dims:
                covered_dims.add(dim)
                info[f"max_size:{dim.name}"] = int(dim.get_dim_value())
                size = dim.dyn_size_ext
                if size is not None and size.dims and size.raw_tensor is not None:
                    # summed seq lens = the CONTENT along this dim. The padded step computes on
                    # num_seqs * max_size instead, so the two together say how much of the batch
                    # was padding -- and it is the number comparable to a packed step's content.
                    info[f"sum_size:{dim.name}"] = int(size.raw_tensor.sum())
    return info


def _get_batch_size_info_raw(extern_data_raw: Dict[str, Any]) -> Dict[str, int]:
    """
    Same purpose as :func:`_get_batch_size_info`, but from the raw data-loader batch:
    under graph capture the engine never builds a :class:`TensorDict`
    (the raw dict goes straight into the captured step's copy-in),
    so that variant would report nothing there.

    :param extern_data_raw: raw batch dict from the data loader
    :return: num seqs, and per data key the max seq len and the summed (content) seq len.
        The sum is what a packed step actually computes on, so it is the meaningful
        throughput measure -- for a padded step it differs from num_seqs * max_size.
    """
    info = {}
    for k in extern_data_raw:
        seq_lens = extern_data_raw.get(f"{k}:seq_len")
        if seq_lens is None:
            continue
        if "num_seqs" not in info:
            info["num_seqs"] = int(len(seq_lens))
        info[f"max_size:{k}"] = int(seq_lens.max()) if len(seq_lens) else 0
        info[f"sum_size:{k}"] = int(seq_lens.sum())
    return info


def get_device_from_config(config: Config) -> ResultWithReason[str]:
    """
    :param config:
    :return: the device the engine runs on: the resolved ``device`` option (:func:`get_device_from_config_opt`),
        in distributed training (``torch_distributed``) the CUDA device of the local rank
    """
    dev_ = get_device_from_config_opt(config.value("device", None))
    if config.typed_value("torch_distributed") is not None:
        if dev_.result == "cpu" and config.value("device", None) == "cpu":
            pass  # explicitly requested, e.g. the gloo backend for tests
        else:
            assert dev_.result == "cuda", f"torch distributed: unexpected device {dev_.result!r}"
            local_rank = dist_get_ctx(config=config).local_rank()
            dev_ = ResultWithReason(f"cuda:{local_rank}", f"torch distributed local rank {local_rank}")
    return dev_


def get_device_from_config_opt(device: Optional[str]) -> ResultWithReason[str]:
    """
    :param device: as in config
    :return: resolved device
    """
    if os.environ.get("PT_DEVICE"):
        return ResultWithReason(os.environ["PT_DEVICE"], "PT_DEVICE env var")
    if not device:
        device = _get_gpu_device()
        if device:
            return ResultWithReason(device, "GPU automatically selected")
        return ResultWithReason("cpu", "no GPU found")
    reason = "config"
    if device == "gpu":
        device = _get_gpu_device()
        if not device:
            reasons = diagnose_gpu.diagnose_no_gpu()
            raise Exception("No GPU device found, but config requested 'gpu' device.\n" + "\n".join(reasons))
        reason = "'gpu' in config"
    return ResultWithReason(device, reason)


class _WrappedModuleRunStep(torch.nn.Module):
    """
    Wraps any Torch module (pure or RF),
    and the `forward` function calls the run step function (train_step or forward_step)
    and returns all produced raw tensors via the run context (losses or outputs) (:func:`rf.get_run_ctx`).
    This is useful to use the API of DistributedDataParallel and potentially other PyTorch modules.
    """

    def __init__(self, *, module: torch.nn.Module, engine: Engine):
        super().__init__()
        self.module = module
        self.engine = engine

    def forward(self, *args, **kwargs):
        """
        Call run step function (train_step or forward_step).

        :return: all produced raw tensors via the run context (:func:`rf.get_run_ctx`).
        """
        # noinspection PyProtectedMember
        self.engine._run_step(*args, **kwargs, _inside_wrapped=True)

        # Note that we don't directly use the returned raw values here,
        # but the PyTorch API might,
        # e.g. DistributedDataParallel checks it to collect all gradients.
        # We will use rf.get_run_ctx() later again in the engine to access these values.
        res = {}
        ctx = rf.get_run_ctx()
        for name, out in ctx.outputs.data.items():
            res["output/" + name] = out.raw_tensor
        for name, loss in ctx.losses.items():
            res["loss/" + name] = loss.loss.raw_tensor
        return res


@contextmanager
def _set_torch_default_dtype_ctx_mgr(dtype: torch.dtype):
    old_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        yield
    finally:
        torch.set_default_dtype(old_dtype)


def _torch_load(filename: Union[str, os.PathLike], *, device: str) -> Dict[str, Any]:
    # Might resolve PtCheckpoint or Sisyphus Path objects or so.
    filename = os.fspath(filename)

    if filename.endswith(".safetensors"):
        from safetensors.torch import load_file as safetensors_load

        return safetensors_load(filename, device=device)

    return torch.load(filename, map_location=device)


class _TorchProfiler:
    def __init__(
        self,
        profiler: torch.profiler.profile,
        max_step: Optional[int],
        *,
        exit_after_profile: bool = True,
        filename_suffix: str = "",
    ):
        self.profiler = profiler
        self.max_step = max_step
        self.exit_after_profile = exit_after_profile
        self.trace_filename = f"torch_profile{filename_suffix}.json"
        self.memory_filename = f"torch_memory_profile{filename_suffix}.html"
        self.entered = False
        self.exported = False

    def __enter__(self):
        self.profiler.__enter__()
        self.entered = True

    def __exit__(self, exc_type, exc_val, exc_tb):
        if not self.entered:
            return
        self.entered = False
        self.profiler.__exit__(exc_type, exc_val, exc_tb)

        if exc_type is None:
            print(f"Torch profiling finished, exporting Chrome trace to {self.trace_filename}...", file=log.v2)
            self.profiler.export_chrome_trace(self.trace_filename)
            if self.profiler.profile_memory:
                print(f"Exporting Torch memory profile to {self.memory_filename}...", file=log.v2)
                # deprecated, but the named replacement (_record_memory_history/_export_memory_snapshot)
                # is private API and emits a snapshot pickle instead of this HTML timeline
                # noinspection PyDeprecation
                self.profiler.export_memory_timeline(self.memory_filename)
            self.exported = True

            if self.exit_after_profile:
                print("Exiting program after Torch profiling.", file=log.v2)
                sys.exit(0)
            print("Continuing training after Torch profiling.", file=log.v2)

    def step(self):
        """step"""
        if not self.entered:  # already stopped and exported
            return
        self.profiler.step()
        if self.max_step is not None and self.profiler.step_num > self.max_step:
            print(f"Reached max profiling step {self.max_step}, stopping Torch profiler.", file=log.v2)
            self.__exit__(None, None, None)


def _opt_torch_profiler_from_opts(
    opts: Union[None, int, bool, str, Dict[str, Any]],
    torch_distributed_ctx: Optional[DistributedContext],
    *,
    exported_before: bool = False,
) -> Optional[_TorchProfiler]:
    """
    :param opts: ``torch_profile`` config option.
        If a dict, these keys are handled here, all others are passed to :class:`torch.profiler.profile`:

        - ``exit_after_profile`` (default True): exit the program after the profile was exported.
          If False, training continues (incl. saving models etc.).
        - ``once`` (default False): profile only one epoch per engine process.
          Otherwise every epoch is profiled again and overwrites the files.
        - ``ranks`` (distributed only): global ranks to profile, list of ints or "all".
          Default (None): local rank 0 on each node (https://github.com/rwth-i6/returnn/issues/1821).
          Filenames get a ``.rank{rank}`` suffix if multiple ranks can be profiled.
    :param torch_distributed_ctx:
    :param exported_before: whether a profile was already exported in this engine process
    """
    if isinstance(opts, str):
        from returnn.util.basic import to_bool

        opts = to_bool(opts)

    if opts is None:
        return None
    elif isinstance(opts, (bool, int)):
        if not opts:
            return None
        opts = {}
    elif isinstance(opts, dict):
        opts = opts.copy()
    else:
        raise TypeError(f"Invalid type for torch_profile {opts!r}: {type(opts)}")

    exit_after_profile = opts.pop("exit_after_profile", True)
    once = opts.pop("once", False)
    ranks = opts.pop("ranks", None)
    if ranks is not None and ranks != "all":
        if not isinstance(ranks, (list, tuple)) or not all(isinstance(r, int) for r in ranks):
            raise TypeError(f"torch_profile: invalid ranks {ranks!r}, expected list of ints or 'all'")
    if once and exported_before:
        return None

    filename_suffix = ""
    if torch_distributed_ctx is not None:
        rank = torch_distributed_ctx.rank()
        if ranks is None:
            if torch_distributed_ctx.local_rank() != 0:
                return None
            # local rank 0 of multiple nodes would write the same files
            multiple_ranks = torch_distributed_ctx.size() > torch_distributed_ctx.local_size()
        else:
            if ranks != "all" and rank not in ranks:
                return None
            multiple_ranks = torch_distributed_ctx.size() > 1
        if multiple_ranks:
            filename_suffix = f".rank{rank}"

    from torch.profiler import profile, ProfilerActivity, schedule

    print("Using Torch profiler...", file=log.v2)

    prof_max_step = None

    if "activities" not in opts:
        activities = [ProfilerActivity.CPU]
        if torch.cuda.is_available():
            activities += [ProfilerActivity.CUDA]
        elif hasattr(torch, "xpu") and torch.xpu.is_available():  # torch.xpu does not exist in older torch
            activities += [ProfilerActivity.XPU]
        opts["activities"] = activities

    opts.setdefault("profile_memory", True)
    opts.setdefault("record_shapes", True)
    opts.setdefault("with_stack", True)
    opts.setdefault("with_flops", True)
    # Note: active*repeat are the steps we actually profile.
    opts.setdefault("schedule", dict(skip_first=10, wait=5, warmup=3, active=3, repeat=1))

    if isinstance(opts["schedule"], dict):
        schedule_opts: Dict[str, Any] = opts["schedule"]
        schedule_opts = schedule_opts.copy()
        schedule_opts.setdefault("repeat", 0)
        schedule_opts.setdefault("skip_first", 0)
        skip_first_wait = schedule_opts.pop("skip_first_wait", 0)
        if skip_first_wait:  # only pass if set, older torch (e.g. 2.0) does not have it
            schedule_opts["skip_first_wait"] = skip_first_wait
        opts["schedule"] = schedule(**schedule_opts)

        if schedule_opts["repeat"] > 0:
            prof_max_step = (schedule_opts["wait"] + schedule_opts["warmup"] + schedule_opts["active"]) * schedule_opts[
                "repeat"
            ]
            prof_max_step += schedule_opts["skip_first"]
            if skip_first_wait != 0:
                prof_max_step -= schedule_opts["wait"]
            print(f"Profiling will stop automatically after {prof_max_step} steps.", file=log.v3)

    prof = profile(**opts)
    return _TorchProfiler(prof, prof_max_step, exit_after_profile=exit_after_profile, filename_suffix=filename_suffix)
