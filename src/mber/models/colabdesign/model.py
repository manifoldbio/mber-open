import os
from typing import List, Optional, Sequence, Union

from mber.utils.runtime import preserve_xla_flags

with preserve_xla_flags():
    from colabdesign.shared.model import order_aa
    from colabdesign import mk_af_model

from mber.models.colabdesign.design import _mber_af_design
from mber.models.colabdesign.prep import _mber_af_prep
from mber.models.colabdesign.loss import _mber_af_loss
from mber.models.colabdesign.inputs import _mber_af_inputs
from mber.models.colabdesign.utils import _mber_af_utils

import jax
import numpy as np
from numpy.typing import NDArray


def _model_index(index):
    if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
        raise ValueError(f"Expected an integer model index, got {index!r}")
    return int(index)


class AFModel(mk_af_model, _mber_af_design, _mber_af_prep, _mber_af_loss, _mber_af_inputs, _mber_af_utils):
    """Custom model class for colabdesign, inheriting from mk_af_model and other components."""

    def __init__(self, protocol="fixbb", use_multimer=False, use_templates=False,
                 *args, model_indices: Optional[Sequence[int]] = None, **kwargs):
        if "data_dir" in kwargs:
            kwargs["data_dir"] = os.path.expanduser(kwargs["data_dir"])

        self._optimizer_cache = {}
        self._model_index_map = None
        self._reverse_model_index_map = None
        if model_indices is not None:
            if "model_names" in kwargs:
                raise ValueError("Pass either model_indices or model_names, not both.")
            # Match the default ensembles and order in mk_af_model.
            templates = use_templates or protocol == "binder"
            count = 2 if templates and not use_multimer else 5
            suffix = "multimer_v3" if use_multimer else "ptm"
            selected = {}
            for index in model_indices:
                i = _model_index(index)
                if not 0 <= i < count:
                    raise ValueError(f"Model index {i} out of range for {count} models")
                selected[i] = f"model_{i + 1}_{suffix}"
            if not selected:
                raise ValueError("model_indices must not be empty.")
            kwargs["model_names"] = list(selected.values())

        super().__init__(protocol, use_multimer, use_templates, *args, **kwargs)
        if model_indices is not None:
            # The loader can skip missing weights, shifting subsequent indices.
            local = {name: i for i, name in enumerate(self._model_names)}
            self._model_index_map = {i: local[name] for i, name in selected.items() if name in local}
            self._reverse_model_index_map = {
                local_idx: orig_idx for orig_idx, local_idx in self._model_index_map.items()
            }

    def map_model_indices(self, models):
        """Translate original zero-based indices to loaded indices, preserving names."""
        return self._translate_indices(models, self._model_index_map)

    def unmap_model_indices(self, models):
        """Restore original ensemble indices for exported metrics."""
        return self._translate_indices(models, self._reverse_model_index_map)

    @staticmethod
    def _translate_indices(models, mapping):
        def translate(index):
            if isinstance(index, str):
                return index
            index = _model_index(index)
            if mapping is None:
                return index
            if index not in mapping:
                raise ValueError(f"Requested model index {index} was not loaded")
            return mapping[index]

        if isinstance(models, np.ndarray):
            models = models.tolist()
        if models is None or isinstance(models, str):
            return models
        if isinstance(models, Sequence):
            return [translate(i) for i in models]
        return translate(models)

    def get_trajectory_metrics(self) -> List[dict]:
        metrics = []
        for entry in self._tmp["log"]:
            copied = dict(entry)
            if "models" in copied:
                copied["models"] = self.unmap_model_indices(copied["models"])
            metrics.append(copied)
        return metrics
    
    def get_trajectory_seqs(self, as_str: bool=True) -> Union[List[str], NDArray]:
        seqs_order = np.argmax(np.array(self._tmp['traj']['seq']), axis=-1).squeeze(axis=1)

        if as_str:
            vectorized_order_aa = np.vectorize(lambda x: order_aa[int(x)])
            seqs_aa = vectorized_order_aa(seqs_order)
            return [''.join(seq) for seq in seqs_aa]
        else:
            return seqs_order
            
    def set_optimizer(
        self, 
        optimizer: Optional[str] = None, 
        learning_rate: Optional[float] = None, 
        norm_seq_grad: Optional[bool] = None, 
        **kwargs
    ):
        '''
        Set optimizer with support for both standard and schedule-free optimizers.
        Treats all optimizer types uniformly without special evaluation handling.
        
        Args:
            optimizer: Optimizer type ('adam', 'sgd', 'adamw', 'schedule_free_adam', 'schedule_free_sgd')
            learning_rate: Learning rate
            norm_seq_grad: Whether to normalize sequence gradients
            **kwargs: Optimizer-specific parameters
        '''
        from mber.models.colabdesign.optimizer import get_optimizer
        
        # Set defaults
        if optimizer is None: 
            optimizer = self._args["optimizer"]
        if learning_rate is not None: 
            self.opt["learning_rate"] = learning_rate
        if norm_seq_grad is not None: 
            self.opt["norm_seq_grad"] = norm_seq_grad
        
        # Map common parameter names to optax names
        param_mapping = {
            'beta1': 'b1',
            'beta2': 'b2',
            'epsilon': 'eps'
        }
        
        # Convert parameter names if needed
        for common_name, optax_name in param_mapping.items():
            if common_name in kwargs and optax_name not in kwargs:
                kwargs[optax_name] = kwargs.pop(common_name)

        key = (optimizer, self.opt["learning_rate"], tuple(sorted(kwargs.items())))
        try:
            cached = self._optimizer_cache.get(key)
        except TypeError:  # Unhashable options cannot safely be cached.
            key = cached = None

        if cached is None:
            optimizer_obj = get_optimizer(
                optimizer_type=optimizer, learning_rate=self.opt["learning_rate"], **kwargs
            )

            def update_grad(state, grad, params):
                updates, state = optimizer_obj.update(grad, state, params)
                return state, jax.tree_util.tree_map(lambda x: -x, updates)

            cached = optimizer_obj, jax.jit(update_grad)
            if key is not None:
                self._optimizer_cache[key] = cached

        # Reuse the compiled update, never the previous trajectory's state.
        optimizer_obj, self._optimizer = cached
        self._state = optimizer_obj.init(self._params)
