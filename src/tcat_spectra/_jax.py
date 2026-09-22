"""One place that imports JAX and turns on float64.

The same two lines sit at the top of ``tcat_kinetics.integrate`` and
``tcat_kinetics.axial``; whoever imports first flips the flag process-wide.
Kept in its own module so the numpy-only parts of this library (the SVD
saliency, the rubberband support search, the .dpt reader) can be imported by
a ``--dry-run`` or a ``--version`` call without paying JAX's import time.
"""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402  (after the flag, deliberately)

__all__ = ["jax", "jnp"]
