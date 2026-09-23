"""One place that imports JAX and turns on float64.

The same two lines sit at the top of ``tcat_kinetics.integrate`` and
``tcat_kinetics.axial``; whoever imports first flips the flag process-wide.
Kept in its own module so the numpy-only parts of this library (the SVD
saliency, the rubberband support search, the .dpt reader) can be imported by
a ``--dry-run`` or a ``--version`` call without paying JAX's import time.
"""

from __future__ import annotations

import os
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

# Every tool call is its own process, and each one recompiled the residual, the
# Jacobian and the IFT graphs (measured 2026-09-23: 10-20 s of every 100-180 s band
# fit). A persistent on-disk cache keyed by JAX on the computation makes the second
# process pay nothing. Results are unaffected: a cache hit is the same executable.
# TCAT_JAX_CACHE overrides the location; an empty value disables it.
_cache = os.environ.get("TCAT_JAX_CACHE", str(Path.home() / ".cache" / "tcat-jax"))
if _cache:
    try:
        Path(_cache).mkdir(parents=True, exist_ok=True)
        jax.config.update("jax_compilation_cache_dir", _cache)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
    except Exception:            # an old JAX without the options, or a read-only home: run uncached
        pass

import jax.numpy as jnp  # noqa: E402  (after the flag, deliberately)

__all__ = ["jax", "jnp"]
