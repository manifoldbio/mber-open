from .folding_model_bases import ProteinFoldingModel, _load_immune_builder
from ImmuneBuilder import NanoBodyBuilder2

import os
from typing import Optional, Union
from pathlib import Path
import torch
from mber.utils.runtime import resolve_aux_device


class NBB2Model(ProteinFoldingModel):
    """NanoBodyBuilder2 implementation of the ProteinFoldingModel interface."""

    def __init__(
        self,
        model: NanoBodyBuilder2 = None,
        device: Optional[str] = None,
        weights_dir: Optional[str] = "~/.mber/nbb2_weights",
    ):
        """Initialize NanoBodyBuilder2 model."""
        device = resolve_aux_device() if device is None else str(device)
        if model is None:
            weights_dir = os.path.expanduser(weights_dir)
            os.makedirs(weights_dir, exist_ok=True)
            model = _load_immune_builder(NanoBodyBuilder2, device, weights_dir=weights_dir)
        self.model = model
        self.device = device
        if str(getattr(self.model, "device", None)) != self.device:
            self.to_device(self.device)

    def predict_structure(
        self,
        sequence: Union[str, dict],
        output_pdb_path: Union[str, Path],
    ) -> str:
        """
        Predict the 3D structure of a protein sequence and save it as a PDB file.
        
        Args:
            sequence: Amino acid sequence as string or dict ({"H": sequence})
            output_pdb_path: Path to save the PDB file

        Returns:
            Path to the saved PDB file
        """
        model = self._require_model()

        # Ensure output path is a string
        output_pdb_path = str(output_pdb_path)
        
        # Convert string sequence to dictionary format if needed
        if isinstance(sequence, str):
            sequence = {"H": sequence}
            
        # NBB2 expects dict format
        if not isinstance(sequence, dict):
            raise ValueError("Sequence must be a string or dictionary with chain as key")
            
        with torch.no_grad():
            nanobody = model.predict(sequence)

        nanobody.save(output_pdb_path)
        return output_pdb_path
