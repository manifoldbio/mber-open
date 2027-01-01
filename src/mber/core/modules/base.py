"""
Base module implementation for all mBER modules.
This provides common functionality to reduce code duplication.
"""

from typing import Optional, Any
import gc
import os
import sys
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from time import perf_counter

from mber.core.data.state import DesignState
from mber.utils.afm import (
    activate_afm_colabdesign,
    release_accelerator_pools,
    validate_afm_model_transition,
)
from mber.utils.runtime import flush_torch_cache, resolve_aux_device
from mber.utils.timing_utils import timer


class BaseModule:
    """
    Base class for all mBER modules.
    Provides common functionality like logging setup, teardown, and config management.
    """
    
    def __init__(
        self,
        config: Any,
        environment_config: Any,
        verbose: bool = True,
        name: Optional[str] = None,
        keep_models: bool = False,
    ) -> None:
        """
        Initialize base module with common functionality.
        
        Args:
            config: Module-specific configuration
            environment_config: Environment configuration
            verbose: Whether to print log messages to console
            name: Module name for logging (defaults to class name)
            keep_models: If True, retain model attributes across per-run cleanup
        """
        self.config = config
        self.environment_config = environment_config
        self.verbose = verbose
        self.module_name = name or self.__class__.__name__
        self._stage = self.module_name.lower().removesuffix("module")
        self.keep_models = keep_models
        self._shared_attrs: set[str] = set()
        self._aux_names: dict[str, str] = {}

        # Initialize member variables to be set up in _setup_logging
        self.logger = None
        self.log_store = None
        self.original_stdout = None
        self._log = None
    
    def _setup_logging(self) -> None:
        """Set up logging using the centralized MberLogger."""
        from mber.core.logging import MberLogger
        
        self.logger, self.log_store = MberLogger.setup_logger(
            self.module_name, reset_logs=True
        )
        self._log = lambda message, level="info": MberLogger.log(
            self.logger, self.log_store, message, level, verbose=self.verbose
        )
        
        # Start capturing stdout
        self.original_stdout = MberLogger.start_stdout_capture(self.logger, self.log_store)
        
        # Log a test message
        self._log(f"{self.module_name} initialized with logging")
    
    @contextmanager
    def _setup_stage(self, data):
        """Time setup on the right stage and undo capture on partial setup."""
        data.timings = {}
        data.logs = []
        start = perf_counter()
        try:
            self._setup_logging()
            yield
            data.timings["setup"] = perf_counter() - start
        except BaseException:
            self._stop_logging()
            raise

    def _stop_logging(self, design_state: Optional[DesignState] = None) -> None:
        from mber.core.logging import MberLogger

        if self.original_stdout is None:
            return
        MberLogger.stop_stdout_capture(self.original_stdout)
        self.original_stdout = None
        data = getattr(design_state, f"{self._stage}_data", None)
        if data is not None:
            data.logs = self.log_store.get_logs()

    def _save_configuration_data(self, design_state: DesignState) -> None:
        data = design_state.config_data
        if hasattr(data, f"{self._stage}_config"):
            setattr(data, f"{self._stage}_config", asdict(self.config))
        for name in ("environment_config", "loss_config"):
            if hasattr(self, name) and getattr(data, name) is None:
                setattr(data, name, asdict(getattr(self, name)))
        if hasattr(self, "model_config"):
            current = asdict(self.model_config)
            if self._stage == "evaluation" and data.model_config is not None:
                # The design ensemble belongs to the trajectory that produced the sequences.
                evaluation = {k: v for k, v in current.items()
                              if k.startswith("eval_") or k.endswith("_eval")}
                current = {**data.model_config, **evaluation}
            data.model_config = current

    def teardown(self, design_state: Optional[DesignState] = None, release_shared: bool = False) -> None:
        """Close capture and release resources even when a run did not finish."""
        start = perf_counter()
        try:
            self._stop_logging(design_state)
            if design_state is not None:
                self._save_configuration_data(design_state)
        finally:
            self._cleanup_resources(release_shared=release_shared)
            if release_shared and self.log_store is not None:
                self.log_store.clear()
        data = getattr(design_state, f"{self._stage}_data", None)
        if data is not None:
            data.timings["teardown"] = perf_counter() - start

    def _aux_device(self):
        env_device = getattr(self.environment_config, "device", None)
        return resolve_aux_device(self.config.aux_device, env_device=env_device)

    def _share_aux_model(self, attr, name, model):
        """Borrow a matching model or detach the previous shared wrapper."""
        if model is None and attr not in self._shared_attrs:
            return
        if getattr(self, attr, None) is not model:
            self._detach_or_release(attr)
        if model is not None:
            setattr(self, attr, model)
            self._shared_attrs.add(attr)
            self._aux_names[attr] = name

    def _load_aux_model(self, attr, name, registry, *, timings=None, label=None):
        """Replace an incompatible wrapper before allocating new weights."""
        if getattr(self, attr, None) is not None and self._aux_names.get(attr) == name:
            return False
        self._detach_or_release(attr)
        # Auto mode keeps inactive models on CPU. Trajectory bias updates are CPU-only.
        device = "cpu" if getattr(self.config, "aux_device", "auto") == "auto" else self._aux_device()
        if device.startswith("cuda"):
            release_accelerator_pools()
        with timer(label, self._log, timings) if timings is not None else nullcontext():
            setattr(self, attr, registry[name](device=device))
        self._aux_names[attr] = name
        return True

    @contextmanager
    def _use_aux_model(self, model):
        """Keep only the active auxiliary model on the accelerator in auto mode."""
        device = self._aux_device()
        if model.device != device:
            if device.startswith("cuda"):
                release_accelerator_pools()
            try:
                model.to_device(device)
            except RuntimeError as exc:
                if self.config.aux_device == "auto" and "out of memory" in str(exc).lower():
                    model.to_device("cpu")
                else:
                    raise
        try:
            yield model
        finally:
            if self.config.aux_device == "auto" and model.device != "cpu":
                model.to_device("cpu")

    def _detach_or_release(self, attr: str) -> None:
        """Release an owned model wrapper, or detach a shared reference without releasing it."""
        model = getattr(self, attr, None)
        was_shared = attr in self._shared_attrs
        self._shared_attrs.discard(attr)
        self._aux_names.pop(attr, None)
        if not was_shared and model is not None and callable(getattr(model, "release", None)):
            model.release()
        setattr(self, attr, None)

    def _cleanup_resources(self, release_shared: bool = False) -> None:
        """Keep shared models until explicit teardown, even for single-run modules."""
        if self.keep_models and not release_shared:
            return

        torch = sys.modules.get("torch")
        attrs = vars(self)
        shared = {id(attrs[k]) for k in self._shared_attrs if k in attrs}
        released = set()
        for name in list(attrs):
            value = attrs[name]
            if not release_shared and id(value) in shared:
                continue
            # Require the wrapper interface so locks and semaphores stay untouched.
            if (
                not isinstance(value, type)
                and callable(getattr(value, "to_device", None))
                and callable(getattr(value, "release", None))
            ):
                if id(value) not in released:
                    value.release()
                    released.add(id(value))
            elif name not in self._shared_attrs and (torch is None or not isinstance(value, torch.nn.Module)):
                continue
            self._aux_names.pop(name, None)
            delattr(self, name)
            del value

        if release_shared:
            self._shared_attrs.clear()
        gc.collect()
        release_accelerator_pools()
        flush_torch_cache()


class _BaseAFModule(BaseModule):
    """Shared model preparation for trajectory and evaluation modules."""

    _model_attr: str
    _loaded_af_sig = None
    _loaded_afm_sig = None
    _owned_loss_cbs = ()
    _initial_opt = None

    def _reset_af_model(self):
        self._owned_loss_cbs = ()
        self._initial_opt = None
        self._loaded_af_sig = None
        self._loaded_afm_sig = None
        self._detach_or_release(self._model_attr)
        release_accelerator_pools()

    def _prepare_model(
        self, *, models, multimer, recycles,
        protocol="binder", use_templates=False, debug=False,
    ):
        from copy import deepcopy

        indices = tuple(models) if models else ()
        path = os.path.expanduser(self.environment_config.af_params_dir)
        sig = (protocol, multimer, use_templates, path, indices, recycles, debug)
        loaded = getattr(self, self._model_attr) is not None
        if not loaded or not self.config.reuse_model or sig != self._loaded_af_sig:
            if loaded:
                self._reset_af_model()
                # Loss callbacks can hold cycles back to the old model and its weights.
                gc.collect()
            afm_status = activate_afm_colabdesign(self.environment_config)
            from mber.models.colabdesign.model import AFModel
            from mber.models.colabdesign.loss import (
                add_rg_loss, add_i_ptm_loss, add_hbond_loss, add_salt_bridge_loss,
            )
            model = AFModel(
                protocol=protocol, debug=debug, data_dir=path, use_multimer=multimer,
                use_templates=use_templates, num_recycles=recycles,
                model_indices=indices or None, best_metric="loss",
            )
            # Install once, before the first runner captures the callbacks.
            callbacks = model._callbacks["model"]["loss"]
            start = len(callbacks)
            add_rg_loss(model, self.loss_config.weights_rg)
            add_i_ptm_loss(model, self.loss_config.weights_iptm)
            add_hbond_loss(model, self.loss_config.weights_hbond)
            add_salt_bridge_loss(model, self.loss_config.weights_salt_bridge)
            self._owned_loss_cbs = callbacks[start:]
            self._initial_opt = deepcopy(model.opt)
            self._loaded_af_sig = sig
            self._loaded_afm_sig = (bool(afm_status["active"]), afm_status["requested_backend"])
        else:
            if self._loaded_afm_sig is not None:
                validate_afm_model_transition(self.environment_config, self._loaded_afm_sig)
            model = getattr(self, self._model_attr)
            # Restore defaults before _prep_binder snapshots the next run's options.
            model.opt = deepcopy(self._initial_opt)
            callbacks = model._callbacks["model"]["loss"]
            callbacks.extend(cb for cb in self._owned_loss_cbs if cb not in callbacks)
        return model

    def _configure_loss(self, model):
        cfg = self.loss_config
        model.opt["weights"].update(
            dgram_cce=0., rmsd=0., fape=0., plddt=cfg.weights_plddt,
            con=cfg.weights_con_intra, i_con=cfg.weights_con_inter,
            pae=cfg.weights_pae_intra, i_pae=cfg.weights_pae_inter,
            rg=cfg.weights_rg, i_ptm=cfg.weights_iptm, hbond=cfg.weights_hbond,
            salt_bridge=cfg.weights_salt_bridge, seq_ent=cfg.weights_seq_ent,
        )
        model.opt["con"].update(num=cfg.intra_contact_number, cutoff=cfg.intra_contact_distance,
                                binary=False, seqsep=9)
        model.opt["i_con"].update(num=cfg.inter_contact_number, cutoff=cfg.inter_contact_distance,
                                  binary=False)

    def teardown(self, design_state: Optional[DesignState] = None, release_shared: bool = False) -> None:
        if design_state is None or release_shared or not (self.keep_models and self.config.reuse_model):
            self._reset_af_model()
        super().teardown(design_state, release_shared)
