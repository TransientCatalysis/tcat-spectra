"""Single-beam intensity to decadic absorbance. Differentiable.

    A(nu, t) = -log10( I(nu, t) / I0(nu) )

Beer-Lambert is the step that makes everything downstream linear in
concentration, which is what licenses an additive band model and a low-rank
decomposition. It is a change of QUANTITY (intensity -> absorbance), so in the
framework it is a sensor model applied by ``tcat-calibrate-ir``
(``sensor_model=ir-absorbance``) with the reference spectrum cited as its own
``ir_reference`` calibration artifact -- never a silent step in a reader.

Written against ``jax.numpy`` so the reference spectrum is a differentiable
input: d(area)/d(I0) is one of the sensitivities the band fit reports.
"""

from __future__ import annotations

from ._jax import jnp


def absorbance(intensity, reference):
    """``-log10(I / I0)``; ``intensity`` is ``(..., n_wn)``, ``reference`` ``(n_wn,)``."""
    intensity = jnp.asarray(intensity)
    reference = jnp.asarray(reference)
    return -jnp.log10(intensity / reference)
