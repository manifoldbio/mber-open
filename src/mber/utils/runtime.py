"""Lightweight stdlib-only runtime helpers for JAX/PyTorch environment setup."""

from __future__ import annotations

from contextlib import contextmanager
import os
import sys
from typing import Iterator, Optional


@contextmanager
def preserve_xla_flags() -> Iterator[None]:
    """Preserve user-supplied XLA_FLAGS tokens across imports that overwrite them."""
    original = os.environ.get("XLA_FLAGS")
    try:
        yield
    finally:
        current = os.environ.get("XLA_FLAGS")
        if original is not None and current != original:
            # Keep the caller's values and append new flags supplied by the import.
            keys = {token.partition("=")[0] for token in original.split()}
            merged = [original] if original else []
            for token in (current or "").split():
                key = token.partition("=")[0]
                if key not in keys:
                    merged.append(token)
                    keys.add(key)
            os.environ["XLA_FLAGS"] = " ".join(merged)


def set_jax_preallocate_false() -> None:
    """Disable upfront JAX GPU memory preallocation unless explicitly configured."""
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def configure_jax_compilation_cache(cache_dir: Optional[str] = None) -> Optional[str]:
    """Configure a persistent JAX compilation cache directory unless disabled."""
    if os.environ.get("MBER_DISABLE_JIT_CACHE", "").strip().lower() in {"1", "true", "yes"}:
        return None

    resolved = os.path.expanduser(
        cache_dir or os.environ.get("JAX_COMPILATION_CACHE_DIR") or "~/.mber/jit_cache"
    )
    try:
        os.makedirs(resolved, exist_ok=True)
    except OSError:
        return None

    os.environ["JAX_COMPILATION_CACHE_DIR"] = resolved
    jax_mod = sys.modules.get("jax")
    if jax_mod is not None:
        try:
            jax_mod.config.update("jax_compilation_cache_dir", resolved)
        except (AttributeError, ValueError):
            pass
    return resolved


def flush_torch_cache() -> None:
    """Release cached PyTorch CUDA memory if torch is already imported."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and torch_mod.cuda.is_initialized():
        torch_mod.cuda.empty_cache()


def resolve_aux_device(requested: str = "auto", env_device: Optional[str] = None) -> str:
    """Resolve auxiliary PyTorch model device ('cuda', 'cuda:N', or 'cpu')."""
    mode = (requested or "auto").strip().lower()
    env = (env_device or "").strip().lower()
    if mode == "auto":
        if env == "cpu":
            return "cpu"
        try:
            import torch
        except ImportError:
            return "cpu"
        if not torch.cuda.is_available():
            return "cpu"
        mode = "cuda"
    if mode == "cuda":
        return env if env.startswith("cuda:") else "cuda"
    return mode if mode.startswith("cuda:") else "cpu"


__all__ = [
    "preserve_xla_flags",
    "set_jax_preallocate_false",
    "configure_jax_compilation_cache",
    "flush_torch_cache",
    "resolve_aux_device",
]
