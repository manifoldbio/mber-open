"""
Base module for evaluating designed protein binders.
This provides the core functionality that specific evaluation modules can inherit.
"""

from pathlib import Path
import tempfile
from typing import Callable, Optional

from mber.core.modules.base import _BaseAFModule
from mber.core.modules.config import (
    BaseModelConfig,
    BaseLossConfig,
    BaseEvaluationConfig,
    BaseEnvironmentConfig,
)
from mber.core.data.state import DesignState, BinderData
from mber.models.colabfold.relax import relax_me
from mber.models.plm import PLM_MODELS
from mber.models.folding import FOLDING_MODELS
from mber.utils.afm import release_accelerator_pools
from mber.utils.pdb_utils import fold_binder
from mber.utils.timing_utils import timer, time_method


def _resolve_relax_use_gpu(requested: Optional[bool], env_device: Optional[str]) -> bool:
    """Prefer OpenMM CUDA in auto mode unless the environment requests CPU."""
    if requested is not None:
        return bool(requested)
    if (env_device or "").strip().lower() == "cpu":
        return False
    try:
        import openmm

        openmm.Platform.getPlatformByName("CUDA")
    except Exception:
        return False
    return True


class BaseEvaluationModule(_BaseAFModule):
    """
    Base module for evaluating designed protein binders.
    This provides the core functionality that specific evaluation modules can inherit.
    """

    _model_attr = "af_complex_model"

    def __init__(
        self,
        model_config: BaseModelConfig,
        loss_config: BaseLossConfig,
        evaluation_config: BaseEvaluationConfig,
        environment_config: BaseEnvironmentConfig,
        keep_models: bool = False,
        shared_esm_model=None,
        shared_folding_model=None,
        accept_binder: Optional[Callable[[BinderData], bool]] = None,
    ) -> None:
        # Initialize the base module
        super().__init__(
            config=evaluation_config,
            environment_config=environment_config,
            verbose=True,
            name="EvaluationModule",
            keep_models=keep_models,
        )

        # Store configs for specific access
        self.model_config = model_config
        self.loss_config = loss_config
        self.evaluation_config = evaluation_config

        # Initialize member variables
        self.af_complex_model = None
        self.esm_model = self.monomer_folding_model = None
        self._share_aux_model("esm_model", evaluation_config.plm_model, shared_esm_model)
        self._share_aux_model(
            "monomer_folding_model", evaluation_config.monomer_folding_model, shared_folding_model,
        )
        self.accept_binder = accept_binder

    def setup(self, design_state: DesignState) -> None:
        """Set up models and evaluation parameters for this trajectory."""
        data = design_state.evaluation_data
        data.evaluation_complete = False
        data.binders = []
        with self._setup_stage(data):
            with timer("Setup models", self._log, data.timings):
                self._setup_models(design_state)
            with timer("Setup evaluation parameters", self._log, data.timings):
                self._setup_evaluation(design_state)
                self._configure_loss(self.af_complex_model)

    def _should_relax(self, binder: BinderData) -> bool:
        if not self.config.relax_accepted_only:
            return True
        if self.accept_binder is not None:
            return self.accept_binder(binder)
        return all(
            limit is None or (score is not None and float(score) >= limit)
            for score, limit in (
                (binder.i_ptm, getattr(self.config, "min_iptm", None)),
                (binder.plddt, getattr(self.config, "min_plddt", None)),
            )
        )

    @time_method()
    def run(self, design_state: DesignState) -> DesignState:
        """Evaluate each distinct sequence and batch work by auxiliary model."""
        cfg = self.evaluation_config
        use_gpu = _resolve_relax_use_gpu(cfg.use_gpu, getattr(self.environment_config, "device", None))
        binders = []
        sequences = dict.fromkeys(design_state.trajectory_data.final_seqs or [])
        for i, seq in enumerate(sequences, 1):
            timings = {}
            with timer(f"Predict binder {i} complex", self._log, timings):
                binder = self._predict_complex_unrelaxed(design_state, seq)
            binder.timings = timings
            if self._should_relax(binder):
                with timer(f"Relax binder {i} complex", self._log, timings):
                    if use_gpu:
                        release_accelerator_pools()
                    binder.relaxed_pdb, debug, _ = relax_me(
                        pdb_lines=binder.complex_pdb,
                        use_gpu=use_gpu,
                        max_iterations=cfg.max_iterations,
                        tolerance=cfg.tolerance,
                        stiffness=cfg.stiffness,
                        max_outer_iterations=cfg.max_outer_iterations,
                    )
                    binder.unrelaxed_energy = float(debug["initial_energy"])
                    binder.relaxed_energy = float(debug["final_energy"])
                    binder.relax_rmsd = float(debug["rmsd"])
            binders.append(binder)

        if binders:
            with self._use_aux_model(self.monomer_folding_model):
                for i, binder in enumerate(binders, 1):
                    with timer(f"Fold binder {i} monomer", self._log, binder.timings):
                        binder.monomer_pdb = self._fold_monomer(design_state, binder.binder_seq)
            with self._use_aux_model(self.esm_model):
                for i, binder in enumerate(binders, 1):
                    with timer(f"Calculate ESM score for binder {i}", self._log, binder.timings):
                        binder.esm_score = self._get_esm_score(design_state, binder.binder_seq)

        design_state.evaluation_data.binders = binders
        design_state.evaluation_data.evaluation_complete = True
        return design_state

    def _setup_models(self, design_state: DesignState) -> None:
        cfg = self.evaluation_config
        models = self.model_config
        self.af_complex_model = self._prepare_model(
            models=models.eval_models, multimer=models.use_multimer_eval,
            recycles=models.num_recycles_eval,
        )
        self._eval_models = self.af_complex_model.map_model_indices(models.eval_models)
        self._load_aux_model("esm_model", cfg.plm_model, PLM_MODELS)
        self._load_aux_model("monomer_folding_model", cfg.monomer_folding_model, FOLDING_MODELS)

    def _fold_monomer(self, design_state: DesignState, binder_seq: str) -> str:
        with tempfile.TemporaryDirectory() as tmpdir:
            return fold_binder(self.monomer_folding_model, binder_seq, output_dir=Path(tmpdir))

    @time_method()
    def _setup_evaluation(self, design_state: DesignState) -> None:
        """Set up the evaluation parameters and prepare models."""
        # Write template PDB to temporary file
        with tempfile.NamedTemporaryFile(suffix=".pdb") as template_pdb:
            # Write template_pdb to tmpfile as raw text
            template_pdb.write(design_state.template_data.template_pdb.encode())
            template_pdb.flush()
            pdb_filename = template_pdb.name

            flex = design_state.template_data.get_flex_pos(as_array=False)
            self.af_complex_model._prep_binder(
                pdb_filename=pdb_filename,
                chain=design_state.template_data.target_chain,
                binder_chain=design_state.template_data.binder_chain,
                binder_len=design_state.template_data.binder_len,
                hotspot=design_state.template_data.target_hotspot_residues,
                seed=design_state.trajectory_data.seed,
                rm_target=False,
                rm_target_seq=False,
                rm_target_sc=False,
                rm_template_ic=True,
                rm_binder=flex,
                rm_binder_seq=flex,
                rm_binder_sc=flex,
            )

    def _predict_complex_unrelaxed(
        self, design_state: DesignState, binder_seq: str
    ) -> BinderData:
        """Predict the protein complex and collect pre-relax metrics."""
        self.af_complex_model.predict(
            seq=binder_seq,
            models=self._eval_models,
        )
        complex_pdb = self.af_complex_model.save_pdb()
        evaluation_metrics = self.af_complex_model.aux["log"]
        return BinderData(
            binder_seq=binder_seq,
            complex_pdb=complex_pdb,
            plddt=float(evaluation_metrics["plddt"]),
            ptm=float(evaluation_metrics["ptm"]),
            i_ptm=float(evaluation_metrics["i_ptm"]),
            pae=float(evaluation_metrics["pae"]),
            i_pae=float(evaluation_metrics["i_pae"]),
            seq_ent=float(evaluation_metrics["seq_ent"]),
        )

    def _get_esm_score(self, design_state: DesignState, binder_seq: str) -> float:
        return self.esm_model.get_unmask_cce_score(binder_seq)
