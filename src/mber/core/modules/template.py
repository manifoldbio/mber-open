"""
Base module for setting up template information needed for protein design.
This provides the core functionality that specific template modules can inherit.
"""

from copy import copy
import os
import tempfile
from pathlib import Path
import torch
from typing import Optional

from mber.core.modules.base import BaseModule
from mber.core.modules.config import BaseTemplateConfig, BaseEnvironmentConfig
from mber.core.data.state import DesignState, TemplateData
from mber.core.sasa import find_hotspots, HotspotSelectionStrategy
from mber.core.truncation import ProteinTruncator
from mber.models.plm import PLM_MODELS
from mber.models.folding import FOLDING_MODELS
from mber.utils.pdb_utils import process_target, combine_structures, fold_binder
from mber.utils.plm_utils import generate_sequence_from_mask, generate_bias_from_mask
from mber.utils.timing_utils import time_method


class BaseTemplateModule(BaseModule):
    """
    Base module for setting up template information needed for protein design.
    This provides the core functionality that specific template modules can inherit.
    """
    
    def __init__(
        self,
        template_config: BaseTemplateConfig,
        environment_config: BaseEnvironmentConfig,
        verbose: bool = True,
        keep_models: bool = False,
        shared_esm_model=None,
        shared_folding_model=None,
    ) -> None:
        # Initialize the base module first
        super().__init__(
            config=template_config,
            environment_config=environment_config,
            verbose=verbose,
            name="TemplateModule",
            keep_models=keep_models,
        )

        self.template_config = template_config  # For specific access if needed

        self.temp_dir = None
        self.esm_model = self.folding_model = None
        self._share_aux_model("esm_model", template_config.plm_model, shared_esm_model)
        self._share_aux_model("folding_model", template_config.folding_model, shared_folding_model)
        self._cache = {}

    def setup(self, design_state: DesignState) -> None:
        """Set up models and utilities needed for template preparation."""
        if design_state.template_data is None:
            design_state.template_data = TemplateData(target_id="", target_name="")
        data = design_state.template_data
        data.template_preparation_complete = False
        data.target_source = data.template_pdb = data.full_target_pdb = None
        data.target_chain = data.binder_chain = None
        data.binder_len = data.binder_seq = data.binder_bias = None
        with self._setup_stage(data):
            self._setup_models(design_state)

    @time_method()
    def run(self, design_state: DesignState) -> DesignState:
        """Keep temporary files local to this trajectory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            self.temp_dir = Path(tmpdir)
            try:
                design_state = self._process_target(design_state)
                design_state = self._process_hotspots(design_state)
                design_state = self._create_truncation(design_state)
                if design_state.template_data.masked_binder_seq:
                    design_state = self._process_masked_sequence(design_state)
                design_state.template_data.template_preparation_complete = True
                return design_state
            finally:
                self.temp_dir = None

    def teardown(self, design_state: Optional[DesignState] = None, release_shared: bool = False) -> None:
        if release_shared or design_state is None or not self.keep_models:
            self._cache.clear()
        super().teardown(design_state, release_shared)

    def _setup_models(self, design_state: DesignState) -> None:
        cfg = self.template_config
        timings = design_state.template_data.timings
        if self._load_aux_model("esm_model", cfg.plm_model, PLM_MODELS,
                                timings=timings, label="Initialize ESM2 model"):
            self._cache.pop("logits", None)
            self._cache.pop("bias", None)
        self._load_aux_model("folding_model", cfg.folding_model, FOLDING_MODELS,
                             timings=timings, label="Initialize folding model")

    def _cached(self, name, key, load):
        """Cache only the latest value per operation, bounding memory across targets."""
        if not self.template_config.cache_target:
            return load()
        if name not in self._cache or self._cache[name][0] != key:
            self._cache[name] = (key, load())
        return self._cache[name][1]

    @staticmethod
    def _target_cache_key(target_id: str):
        if os.path.isfile(target_id):
            st = os.stat(target_id)
            return ("file", os.path.realpath(target_id), st.st_mtime_ns, st.st_size)
        return ("id", target_id)

    @time_method()
    def _process_target(self, design_state: DesignState) -> DesignState:
        data = design_state.template_data
        target_id = os.path.expanduser(data.target_id)
        key = self._target_cache_key(target_id)
        data.template_pdb = self._cached("target", key, lambda: process_target(target_id)[0])
        return design_state

    @time_method()
    def _process_hotspots(self, design_state: DesignState) -> DesignState:
        """Analyze structure for hotspots if not provided."""
        if not design_state.template_data.target_hotspot_residues:
            hotspot_strategy = getattr(
                HotspotSelectionStrategy(),
                self.template_config.hotspot_strategy
            )
            
            hotspots = find_hotspots(
                design_state.template_data.template_pdb, 
                design_state.template_data.region,
                sasa_threshold=self.template_config.sasa_threshold,
                hotspot_strategy=hotspot_strategy
            )
            
            design_state.template_data.target_hotspot_residues = hotspots
            self._log(f"Using automatically detected hotspots: {hotspots}")
        else:
            self._log(f"Using provided hotspots: {design_state.template_data.target_hotspot_residues}")
        
        return design_state
    
    @time_method()
    def _create_truncation(self, design_state: DesignState) -> DesignState:
        """Create truncation of target structure."""
        data = design_state.template_data
        cfg = self.template_config
        key = (data.template_pdb, data.region, data.include_surrounding_context,
               copy(data.target_hotspot_residues), cfg.pae_threshold, cfg.distance_threshold, cfg.gap_penalty)

        def truncate():
            truncator = ProteinTruncator(
                pdb_content=data.template_pdb, region_str=data.region, pae_matrix=None,
                include_surrounding_context=data.include_surrounding_context,
            )
            _, full_pdb, chain = truncator.create_truncation(
                hotspots_str=data.target_hotspot_residues, output_dir=self.temp_dir,
                pae_threshold=cfg.pae_threshold, distance_threshold=cfg.distance_threshold,
                gap_penalty=cfg.gap_penalty,
            )
            return full_pdb, chain

        data.full_target_pdb, data.target_chain = self._cached("truncation", key, truncate)
        return design_state

    @time_method()
    def _process_masked_sequence(self, design_state: DesignState) -> DesignState:
        """Sample anew each time, reusing only deterministic logits and bias."""
        data = design_state.template_data
        cfg = self.template_config
        mask = data.masked_binder_seq

        def load_logits():
            with self._use_aux_model(self.esm_model) as model:
                return model.get_logits(masked_sequence=mask)

        key = (cfg.plm_model, mask)
        logits = self._cached("logits", key, load_logits)
        # Reuse the wrapper's own sampling algorithm without modifying the shared model.
        sampler = copy(self.esm_model)
        sampler.get_logits = lambda masked_sequence, as_numpy=True: (
            logits.copy() if as_numpy else torch.as_tensor(logits).clone()
        )
        data.binder_seq = generate_sequence_from_mask(sampler, mask, temperature=cfg.sampling_temperature)
        data.binder_len = len(data.binder_seq)
        data.binder_bias = self._cached(
            "bias", (key, cfg.omit_amino_acids, cfg.bias_temperature),
            lambda: generate_bias_from_mask(sampler, data, cfg.omit_amino_acids, cfg.bias_temperature),
        ).copy()

        with self._use_aux_model(self.folding_model) as model:
            binder_pdb = fold_binder(model, data.binder_seq, output_dir=self.temp_dir)
        data.template_pdb = combine_structures(
            data.full_target_pdb, binder_pdb, data.target_chain, output_dir=self.temp_dir
        )
        data.binder_chain = cfg.binder_chain
        return design_state
