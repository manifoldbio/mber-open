"""Optional ariax-formers integration for ColabDesign. Import only stdlib here."""

from collections.abc import Mapping
from importlib.util import find_spec
import os
import sys
from typing import Any
import warnings

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}
_BACKENDS = {"auto", "cuda", "tpu", "metal"}
_OFF_EXPLICIT_TARGETS = (
    "colabdesign",
    "mber",
    "ImmuneBuilder.models",
    "transformers.models.esm.modeling_esm",
    "transformers.models.esm.modeling_esmfold",
)
_OFF_UNPATCH_PLUGINS = ("colabdesign", "ipa_models", "esmc", "hf_esmfold", "esmfold2")
_STATE = {"active": False, "requested_backend": "auto", "reason": "uninitialized"}


def _parse_opts(cfg) -> tuple[str, str]:
    def option(key):
        value = cfg.get(key) if isinstance(cfg, Mapping) else getattr(cfg, key, None)
        return "auto" if value is None else value

    raw = option("afm_af2")
    if isinstance(raw, bool):
        mode = "on" if raw else "off"
    elif isinstance(raw, str) and (mode := raw.strip().lower()) in (_TRUE | _FALSE | {"auto"}):
        if mode != "auto":
            mode = "on" if mode in _TRUE else "off"
    else:
        raise ValueError(f"Invalid afm_af2 {raw!r}. Expected auto, on or off.")

    backend = option("afm_backend")
    if not isinstance(backend, str) or backend.strip().lower() not in _BACKENDS:
        raise ValueError(f"Invalid afm_backend {backend!r}. Expected auto, cuda, tpu or metal.")
    return mode, backend.strip().lower()


def _env_disabled() -> bool:
    return os.environ.get("AFM_DISABLE", "").strip().lower() in _TRUE


def _effective_backend(backend: str) -> str:
    if backend == "auto":
        return os.environ.get("AFM_BACKEND", "auto").strip().lower() or "auto"
    return backend


def _afm_finders():
    # The .pth hook can run as sitecustomize, outside the installed package.
    for finder in sys.meta_path:
        if any(cls.__name__ == "_AriaxAutoPatchFinder" for cls in type(finder).__mro__):
            yield finder


def _disable(backend: str) -> None:
    # Suppress Tier-2 .pth auto-patching for mBER's auxiliary PyTorch models too.
    globals()["__ariax_formers_explicit_api_targets__"] = _OFF_EXPLICIT_TARGETS
    for finder in _afm_finders():
        if hasattr(finder, "_metal_prejax_done"):
            finder._metal_prejax_done = True
    release_accelerator_pools()
    # A notebook may have loaded plugins before mBER declared explicit ownership.
    plugins = sys.modules.get("ariax_formers.plugins")
    get_plugin = getattr(plugins, "get_plugin", None)
    if callable(get_plugin):
        for name in _OFF_UNPATCH_PLUGINS:
            try:
                plugin = get_plugin(name)
            except KeyError:
                plugin = None
            if getattr(plugin, "active", False):
                plugin.unpatch()
    _STATE.update(active=False, requested_backend=backend,
                  reason="env_disabled" if _env_disabled() else "disabled")


def _prepare_env(mode: str, backend: str) -> bool:
    if mode == "off" or _env_disabled():
        _disable(backend)
        return False
    globals().pop("__ariax_formers_explicit_api_targets__", None)
    try:
        installed = sys.modules.get("ariax_formers") is not None or find_spec("ariax_formers") is not None
    except ImportError:
        installed = False
    if not installed:
        _STATE.update(active=False, requested_backend=backend, reason="not_installed")
        if mode == "on":
            raise RuntimeError(
                'afm_af2=on requires ariax-formers. Install with pip install -e ".[accel]" '
                'or pass --ariax-formers off.'
            )
        return False
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    if backend != "auto":
        os.environ["AFM_BACKEND"] = backend
    return True


def _fail_or_warn(mode: str, message: str, exc: Exception | None = None) -> None:
    if mode == "on":
        raise RuntimeError(message) from exc
    warnings.warn(f"{message}. Falling back to stock JAX/XLA.", RuntimeWarning, stacklevel=3)


def configure_afm_pre_jax(cfg: Any = None) -> bool:
    """Set backend preferences and configure Metal before importing JAX."""
    mode, backend = _parse_opts(cfg)
    if not _prepare_env(mode, backend):
        return False
    requested = _effective_backend(backend)
    auto_metal = requested == "auto" and sys.platform == "darwin"
    if "jax" not in sys.modules and (requested == "metal" or auto_metal):
        try:
            from ariax_formers import af2

            # The backend checks Apple hardware, installed plugins and JAX selectors.
            af2.get_metal_af2_backend().configure_before_jax()
            for finder in _afm_finders():
                if hasattr(finder, "_metal_prejax_done"):
                    finder._metal_prejax_done = True
        except Exception as exc:
            _fail_or_warn(mode, f"ariax-formers Metal setup failed ({exc})", exc)
            return False
    return True


def activate_afm_colabdesign(cfg: Any = None) -> dict[str, Any]:
    """Patch only ColabDesign before constructing a new AF model."""
    mode, backend = _parse_opts(cfg)
    if not _prepare_env(mode, backend):
        return get_afm_status()
    try:
        import ariax_formers

        result = ariax_formers.patch_colabdesign(strict=(mode == "on"))
    except Exception as exc:
        _STATE.update(active=False, requested_backend=backend, reason=f"error:{exc}")
        _fail_or_warn(mode, f"ariax-formers activation failed ({exc})", exc)
        return get_afm_status()

    active = bool(getattr(result, "active", False))
    reason = getattr(result, "reason", "") or ("active" if active else "inactive")
    _STATE.update(active=active, requested_backend=_effective_backend(backend), reason=reason)
    if active:
        for finder in _afm_finders():
            mark_applied = getattr(finder, "mark_applied", None)
            if callable(mark_applied):
                mark_applied("colabdesign")
    else:
        _fail_or_warn(mode, f"ariax-formers ColabDesign plugin inactive ({reason})")
    return get_afm_status()


def validate_afm_model_transition(cfg: Any, cached_sig: tuple[bool, str]) -> None:
    """Reject changes that would silently reuse an incompatible compiled model."""
    active, cached_backend = cached_sig
    mode, backend = _parse_opts(cfg)
    if _env_disabled():
        mode = "off"
    if active and mode == "off":
        raise RuntimeError("Cannot disable ariax-formers on a cached accelerated AF2 model.")
    if not active and mode == "on":
        raise RuntimeError("Cached AF2 model was built without ariax-formers.")
    if _STATE["reason"] != "uninitialized":
        # Another module may have replaced the process-wide plugin since construction.
        if active != _STATE["active"] or (active and cached_backend != _STATE["requested_backend"]):
            raise RuntimeError("The ColabDesign patch changed. Rebuild the cached AF2 model.")
    requested = _effective_backend(backend)
    if active and requested != "auto" and requested != cached_backend:
        raise RuntimeError(f"Cannot switch cached AF2 model from {cached_backend!r} to {requested!r}.")


def release_accelerator_pools() -> None:
    """Free CUDA tape storage without loading or compiling an accelerator."""
    if not _STATE["active"]:
        return
    trunk_ops = sys.modules.get("ariax_formers.jax.trunk_ops")
    if not getattr(trunk_ops, "_SO_PATHS", None):
        return
    release = getattr(trunk_ops, "release_external_tape_pool", None)
    if callable(release):
        try:
            release()
        except Exception as exc:
            warnings.warn(f"Could not release ariax-formers tape pool ({exc})", RuntimeWarning)


def get_afm_status() -> dict[str, Any]:
    return dict(_STATE)
