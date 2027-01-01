"""
Base module for trajectory optimization in protein design.
This provides the core functionality that specific trajectory modules can inherit.
"""

from typing import Optional

import numpy as np

from mber.core.modules.base import _BaseAFModule
from mber.core.modules.config import (
    BaseModelConfig,
    BaseLossConfig,
    BaseTrajectoryConfig,
    BaseEnvironmentConfig,
)
from mber.core.data.state import DesignState
from mber.models.plm import PLM_MODELS
from mber.utils.plm_utils import generate_bias_unmasked
from mber.utils.timing_utils import timer, time_method


class BaseTrajectoryModule(_BaseAFModule):
    """
    Base module for trajectory optimization in protein design.
    This provides the core functionality that specific trajectory modules can inherit.
    """

    _model_attr = "af_model"

    def __init__(
        self,
        model_config: BaseModelConfig,
        loss_config: BaseLossConfig,
        trajectory_config: BaseTrajectoryConfig,
        environment_config: BaseEnvironmentConfig,
        keep_models: bool = False,
    ) -> None:
        # Initialize the base module
        super().__init__(
            config=trajectory_config,
            environment_config=environment_config,
            verbose=True,
            name="TrajectoryModule",
            keep_models=keep_models,
        )

        # Store configs for specific access
        self.model_config = model_config
        self.loss_config = loss_config
        self.trajectory_config = trajectory_config

        # Initialize member variables
        self.af_model = None
        self.esm_model = None
        self.pssm_logits = None
        self._compiled_shapes = set()

    def setup(
        self, design_state: DesignState, debug: bool = False, force_model_setup: bool = False,
    ) -> None:
        """Set up models, trajectories, and loss functions."""
        self.pssm_logits = None
        data = design_state.trajectory_data
        data.early_stop = False
        data.trajectory_complete = False
        data.metrics = []
        data.best_pdb = None
        data.final_seqs = []
        data.updated_bias = None
        data.pssm_logits = None
        data.animated_trajectory = None
        data.step_timings = {}
        with self._setup_stage(data):
            timings = data.timings
            if force_model_setup:
                self._loaded_af_sig = None
            with timer("Setup models", self._log, timings):
                self._setup_models(design_state, debug=debug)
            with timer("Setup trajectory", self._log, timings):
                self._setup_trajectory(design_state)
            with timer("Setup optimizer", self._log, timings):
                self._setup_optimizer(design_state)
            self._configure_loss(self.af_model)
            with timer("Precompile model", self._log, timings):
                self._precompile_model(design_state)

    @time_method()
    def run(self, design_state: DesignState) -> DesignState:
        """Run the trajectory optimization."""
        # Perform initial design step
        with timer(
            "Design logits phase", self._log, design_state.trajectory_data.step_timings
        ):
            continue_signal = self._design_logits(design_state=design_state)

        if not continue_signal:
            self._handle_early_stopping(design_state)
            return design_state

        # Sample designs using PSSM from logits + bias
        with timer(
            "Sample designs PSSM phase",
            self._log,
            design_state.trajectory_data.step_timings,
        ):
            self._sample_designs_pssm(
                design_state=design_state,
                update_esm_bias=self.trajectory_config.update_esm_bias,
            )

        return design_state

    def teardown(self, design_state: Optional[DesignState] = None, release_shared: bool = False) -> None:
        try:
            if design_state is not None:
                with timer("Update design state", self._log, design_state.trajectory_data.timings):
                    self._update_design_state(design_state)
        finally:
            self.pssm_logits = None
            super().teardown(design_state, release_shared)

    def _reset_af_model(self):
        self._compiled_shapes.clear()
        super()._reset_af_model()

    @time_method()
    def _setup_optimizer(self, design_state: DesignState) -> None:
        """Configure and set up the optimizer based on TrajectoryConfig."""
        optimizer_type = self.trajectory_config.optimizer_type
        learning_rate = self.trajectory_config.optimizer_learning_rate

        # Log optimizer configuration
        self._log(f"Configuring optimizer: {optimizer_type} with lr={learning_rate}")

        # Extract optimizer parameters from trajectory config
        optimizer_params = {
            "b1": self.trajectory_config.optimizer_b1,
            "b2": self.trajectory_config.optimizer_b2,
            "eps": self.trajectory_config.optimizer_eps,
            "weight_decay": self.trajectory_config.optimizer_weight_decay,
        }
        
        # Add schedule-free specific parameters when relevant
        if "schedule_free" in optimizer_type:
            optimizer_params.update({
                "weight_lr_power": self.trajectory_config.optimizer_weight_lr_power,
                "warmup_steps": self.trajectory_config.optimizer_warmup_steps,
            })
        
        # Use unified optimizer setup method
        self.af_model.set_optimizer(
            optimizer=optimizer_type,
            learning_rate=learning_rate,
            **{k: v for k, v in optimizer_params.items() if v is not None}
        )
        
        self._log(f"Configured optimizer: {optimizer_type}")

    def _setup_models(self, design_state: DesignState, debug: bool = False) -> None:
        cfg = self.model_config
        self.af_model = self._prepare_model(
            models=cfg.design_models, multimer=cfg.use_multimer_design,
            recycles=cfg.num_recycles_design, debug=debug,
        )
        self._design_models = self.af_model.map_model_indices(cfg.design_models)
        if self.config.update_esm_bias:
            self._load_aux_model("esm_model", self.config.plm_model, PLM_MODELS)
        elif getattr(self, "esm_model", None) is not None:
            self._detach_or_release("esm_model")

    @time_method()
    def _setup_trajectory(self, design_state: DesignState) -> None:
        """Set up trajectory optimization parameters."""
        # Initialize trajectory seed and name if not present
        if design_state.trajectory_data.seed is None:
            seed = np.random.randint(1_000_000, 9_999_999)
            design_state.trajectory_data.seed = seed
            self._log(f"Generated random seed for trajectory: {seed}", level="info")

        if not design_state.trajectory_data.trajectory_name:
            name = f"{design_state.template_data.target_name}_{design_state.trajectory_data.seed}"
            design_state.trajectory_data.trajectory_name = name
            self._log(f"Set trajectory name: {name}", level="info")

        # Create PDB file from template
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".pdb") as template_pdb:
            # Write template_pdb to tmpfile as raw text
            template_pdb.write(design_state.template_data.template_pdb.encode())
            template_pdb.flush()
            pdb_filename = template_pdb.name

            # Configure masking options based on trajectory config
            rm_binder_template = (
                design_state.template_data.get_flex_pos(as_array=False)
                if self.trajectory_config.mask_binder_variable_template
                else False
            )

            rm_binder_seq = (
                True
                if self.trajectory_config.mask_binder_seq
                else design_state.template_data.get_flex_pos(as_array=False)
            )

            rm_binder_sc = (
                True
                if self.trajectory_config.mask_binder_sidechains
                else design_state.template_data.get_flex_pos(as_array=False)
            )

            if self.trajectory_config.mask_binder:
                rm_binder_template = True
                rm_binder_seq = True
                rm_binder_sc = True

            # Initialize AF model with the template
            
            # Now that we've renamed all chains in the PDB files to H, we use the proper chain IDs
            self.af_model._prep_binder(
                pdb_filename=pdb_filename,
                chain=design_state.template_data.target_chain, 
                binder_chain=design_state.template_data.binder_chain,
                binder_len=design_state.template_data.binder_len,
                hotspot=design_state.template_data.target_hotspot_residues,
                seed=design_state.trajectory_data.seed,
                rm_aa=self.trajectory_config.rm_aa,
                rm_target=self.trajectory_config.mask_target,
                rm_target_seq=self.trajectory_config.mask_target_seq,
                rm_target_sc=self.trajectory_config.mask_target_sidechains,
                rm_template_ic=True,
                rm_binder=rm_binder_template,
                rm_binder_seq=rm_binder_seq,
                rm_binder_sc=rm_binder_sc,
            )

        self._apply_initial_seq(design_state)

    def _apply_initial_seq(self, design_state: DesignState) -> None:
        # Fix unmasked residues for pssm step
        self.af_model.opt["fix_binder_pos"] = (
            design_state.template_data.get_fix_pos() - 1
        )

        bias = design_state.template_data.binder_bias
        probs = np.exp(bias - bias.max(axis=1, keepdims=True))
        self.af_model.set_seq(seq=probs / probs.sum(axis=1, keepdims=True), bias=bias)

    def _precompile_model(self, design_state: DesignState) -> None:
        """Warm up once per shape, then restart exactly as for a cache hit."""
        model = self.af_model
        shape = (model._target_len, model._binder_len)
        if shape in self._compiled_shapes:
            return
        try:
            model.design(iters=1, models=self._design_models, num_models=1)
            self._compiled_shapes.add(shape)
        except Exception as exc:
            self._log(f"Precompilation failed: {exc}", level="warning")
        finally:
            model.restart(seed=design_state.trajectory_data.seed, rm_aa=self.config.rm_aa)
            self._apply_initial_seq(design_state)
            self._setup_optimizer(design_state)
            self._configure_loss(model)

    def _handle_early_stopping(self, design_state: DesignState) -> None:
        """Handle early stopping due to low iPTM."""
        self._log(
            "Early stopping design due to low iPTM. Exiting run phase.", level="warning"
        )
        design_state.trajectory_data.early_stop = True
        design_state.trajectory_data.trajectory_complete = True

    @time_method()
    def _design_logits(self, design_state: DesignState) -> bool:
        """Run the design optimization phase to generate logits."""
        design_models = self._design_models

        # First part of design with early stopping check
        self.af_model.design(
            iters=int(
                self.trajectory_config.soft_iters
                * self.trajectory_config.early_stop_fraction
            ),
            soft=0,
            e_soft=self.trajectory_config.early_stop_fraction,
            models=design_models,
            num_models=1,
            sample_models=True,
            save_best=True,
        )

        # Early stopping check
        if self.trajectory_config.early_stopping:
            best_iptm = self.af_model._tmp["best"]["aux"]["i_ptm"]
            if best_iptm < self.trajectory_config.early_stop_iptm:
                self._log(
                    f"Early stopping design due to low iPTM: {best_iptm:.4f}",
                    level="warning",
                )
                return False

        # Continue with remaining soft iterations
        self.af_model.design(
            iters=int(
                self.trajectory_config.soft_iters
                * (1 - self.trajectory_config.early_stop_fraction)
            ),
            soft=self.trajectory_config.early_stop_fraction,
            e_soft=1,
            models=design_models,
            num_models=1,
            sample_models=True,
            save_best=True,
        )

        # Temperature-based design phase
        self.af_model.design(
            iters=self.trajectory_config.temp_iters,
            soft=1,
            temp=1,
            e_temp=1e-2,
            models=design_models,
            num_models=1,
            sample_models=True,
            save_best=True,
        )

        # Hard design phase
        if self.trajectory_config.hard_iters > 0:
            self.af_model.design(
                iters=self.trajectory_config.hard_iters,
                soft=1,
                hard=1,
                temp=1e-2,
                models=design_models,
                num_models=1,
                sample_models=True,
                dropout=False,
                save_best=True,
            )

        return True

    @time_method()
    def _sample_designs_pssm(
        self, design_state: DesignState, update_esm_bias: bool = True
    ) -> None:
        """Sample design sequences using PSSM-based generation."""
        if update_esm_bias and hasattr(self, "esm_model") and self.esm_model:
            last_seq = self.af_model.get_trajectory_seqs(as_str=True)[-1]
            self._log(f"Updating ESM bias from last sequence: {last_seq}")

            design_state.trajectory_data.updated_bias = generate_bias_unmasked(
                last_seq,
                model=self.esm_model,
                template_data=design_state.template_data,
                omit_aas=self.trajectory_config.rm_aa,
            )

            self.af_model.set_seq(
                seq=last_seq, bias=design_state.trajectory_data.updated_bias
            )

        # Get best PSSM logits
        self.pssm_logits = np.squeeze(
            self.af_model._tmp["best"]["aux"]["seq"]["logits"], axis=0
        )

        # Clear best to take only PSSM PDB
        self.af_model.clear_best()

        # Run PSSM-based design
        self.af_model.design_pssm_semigreedy(
            soft_iters=0,
            hard_iters=self.trajectory_config.pssm_iters,
            tries=self.trajectory_config.greedy_tries,
            models=self._design_models,
            num_models=1,
            sample_models=True,
            ramp_models=False,
            save_best=True,
            seq_logits=self.af_model.aux["seq"]["logits"],
        )

    @time_method()
    def _update_design_state(self, design_state: DesignState) -> None:
        """Update design state with trajectory results."""
        # Get trajectory metrics
        trajectory_metrics = self.af_model.get_trajectory_metrics()

        # Convert any numpy arrays to lists for serialization
        for step in trajectory_metrics:
            for key, value in step.items():
                if isinstance(value, np.ndarray):
                    step[key] = value.tolist()

        design_state.trajectory_data.metrics = trajectory_metrics

        # Get final sequences (empty when early-stopped; unique PSSM sequences otherwise)
        if design_state.trajectory_data.early_stop:
            design_state.trajectory_data.final_seqs = []
        else:
            pssm_seqs = self.af_model.get_trajectory_seqs(as_str=True)[
                -self.trajectory_config.pssm_iters :
            ]
            design_state.trajectory_data.final_seqs = list(dict.fromkeys(pssm_seqs))

        # Get best PDB and other outputs
        design_state.trajectory_data.best_pdb = self.af_model.save_pdb()
        design_state.trajectory_data.pssm_logits = self.pssm_logits
        if self.trajectory_config.generate_animation:
            design_state.trajectory_data.animated_trajectory = self.af_model.animate()
        else:
            design_state.trajectory_data.animated_trajectory = None

        design_state.trajectory_data.trajectory_complete = True
