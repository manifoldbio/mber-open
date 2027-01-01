from .folding_model_bases import ProteinFoldingModel
from pathlib import Path
from mber.utils.runtime import preserve_xla_flags, resolve_aux_device
import torch
import re

with preserve_xla_flags():
    from colabdesign import mk_afdesign_model


class AF2Model(ProteinFoldingModel):
    """ColabDesign implementation of AlphaFold2 in the ProteinFoldingModel interface."""

    def __init__(
        self,
        model = None,
        device: str | None = None,
    ):
        """Initialize AF2 model (ColabDesign)."""
        self.device = resolve_aux_device() if device is None else str(device)
        self.model = model if model is not None else mk_afdesign_model(
                            protocol="hallucination",
                            use_templates=False,
                            initial_guess=False,
                            use_initial_atom_pos=False,
                            num_recycles=3,
                            data_dir='~/.mber/af_params',
                            use_multimer=False,
                        )

    def to_device(self, device: str) -> "AF2Model":
        """Place ColabDesign weights on the requested JAX device."""
        model = self._require_model()
        if not hasattr(model, "_model_params"):
            return super().to_device(device)
        import jax

        target = torch.device(device)
        backend = "gpu" if target.type == "cuda" else target.type
        dest = jax.devices(backend)[target.index or 0]
        model._model_params = jax.device_put(model._model_params, dest)
        self.device = str(target)
        return self

    def predict_structure(
        self,
        sequence: str,
        output_pdb_path: Path,
    ) -> Path:
        """Predict the 3D structure of a protein sequence and save it as a PDB file."""
        self._require_model()
        if '|' in sequence:
            raise ValueError("AF2Model does not currently support multiple chains.")

        sequence = re.sub("[^A-Z]", "", sequence.upper())
        self.model.set_seq(sequence)
        print("Folding sequence with AF2 model (ColabDesign)...")
        self.model.predict(models=[0], num_recycles=3, verbose=False)
        self.model.save_pdb(output_pdb_path)

        return output_pdb_path