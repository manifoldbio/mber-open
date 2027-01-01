from abc import ABC, abstractmethod
from threading import RLock, get_ident
from typing import Self
from pathlib import Path

from mber.utils.runtime import flush_torch_cache


_builder_lock = RLock()


def _load_immune_builder(builder, device, **kwargs):
    """ImmuneBuilder selects its checkpoint and ensemble device via is_available."""
    if device != "cpu":
        return builder(numbering_scheme="raw", **kwargs)

    import torch

    # Limit the override to this constructor's thread, including during downloads.
    with _builder_lock:
        owner = get_ident()
        available = torch.cuda.is_available
        try:
            torch.cuda.is_available = lambda: get_ident() != owner and available()
            return builder(numbering_scheme="raw", **kwargs)
        finally:
            torch.cuda.is_available = available


class ProteinFoldingModel(ABC):
    """Abstract base class for protein structure prediction models."""

    def _require_model(self):
        if self.model is None:
            raise RuntimeError(f"{type(self).__name__} has been released")
        return self.model

    def to_device(self, device: str) -> Self:
        """Move a single model or all members of an ImmuneBuilder ensemble."""
        model = self._require_model()
        device = str(device)
        members = getattr(model, "models", None)
        if isinstance(members, dict):
            for member in members.values():
                if hasattr(member, "to"):
                    member.to(device)
            model.device = device
        elif hasattr(model, "to"):
            model.to(device)
        self.device = device
        if device.startswith("cpu"):
            flush_torch_cache()
        return self

    def release(self) -> None:
        """Offload weights and drop references, including ensemble members."""
        if self.model is None:
            return
        try:
            if self.device != "cpu":
                self.to_device("cpu")
        finally:
            members = getattr(self.model, "models", None)
            if isinstance(members, dict):
                members.clear()
            self.model = None

    @abstractmethod
    def predict_structure(
        self,
        sequence: str,
        output_pdb_path: Path,
        **kwargs
    ) -> Path:
        """
        Predict the 3D structure of a protein sequence and save it as a PDB file.

        Args:
            sequence: Amino acid sequence
            output_pdb_path: Path to save the PDB file
            confidence_threshold: Optional threshold for model confidence

        Returns:
            Tuple of (path to saved PDB file, predicted confidence score)
        """
        pass
