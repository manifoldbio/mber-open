from .folding_model_bases import ProteinFoldingModel, _load_immune_builder
from ImmuneBuilder import ABodyBuilder2
from typing import Optional
from pathlib import Path
import torch
from mber.utils.runtime import resolve_aux_device


class ABB2Model(ProteinFoldingModel):
    """ABodyBuilder2 implementation of the ProteinFoldingModel interface."""

    def __init__(
        self,
        model: ABodyBuilder2 = None,
        device: Optional[str] = None,
    ):
        """Initialize ABodyBuilder2 model."""
        device = resolve_aux_device() if device is None else str(device)
        if model is None:
            model = _load_immune_builder(ABodyBuilder2, device)
        self.model = model
        self.device = device
        if str(getattr(self.model, "device", None)) != self.device:
            self.to_device(self.device)

    def predict_structure(
        self,
        sequence: str,
        output_pdb_path: Path,
    ) -> Path:
        """
        Predict the 3D structure of a paired heavy-chain light-chain antibody Fab domain and save it as a PDB file.
        
        Chains should be separated by the '|' character (e.g. "{Hchain_seq}|{Lchain_seq}")
        """
        model = self._require_model()

        # if sequence contains (G4S)3, assume it is scFv and split it into H and L chains
        if "GGGGSGGGGSGGGGS" in sequence:
            sequence = sequence.split("GGGGSGGGGSGGGGS")
            sequence = {"L": sequence[0], "H": sequence[1]}
        else:
            sequence = {"H": sequence.split("|")[1], "L": sequence.split("|")[0]}

        print(f"Predicting structure for H chain: {sequence['H']} and L chain: {sequence['L']} with ABodyBuilder2...")

        with torch.no_grad():
            antibody = model.predict(sequence)

        antibody.save(output_pdb_path)
        return output_pdb_path
