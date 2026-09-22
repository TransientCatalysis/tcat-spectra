"""Band profiles and their analytic areas. Differentiable.

Each band is a pseudo-Voigt: a linear mix of a Gaussian and a Lorentzian of the
SAME centre, height and FWHM,

    V(nu) = eta * G(nu) + (1 - eta) * L(nu)

with sigma = w / (2 sqrt(2 ln 2)) and gamma = w / 2 chosen so both halves share
the FWHM ``w``. The integral is closed-form,

    integral V dnu = [ eta * sqrt(pi) / (2 sqrt(ln 2)) + (1 - eta) * pi / 2 ] * h * w

which at eta = 0.5 is the 1.3176 in Gunnar Sly's walkthrough. Areas come from
this formula, never from quadrature over the measured window: the Lorentzian
wings fall as 1/nu^2 and a +/-500-FWHM window still truncates ~0.4 %.

``eta`` is a parameter here, not a constant, so d(area)/d(eta) exists: fixing
it at 0.5 is a modelling assumption the sensitivity report has to be able to
price.
"""

from __future__ import annotations

import math

from ._jax import jnp

_GAUSS_AREA = math.sqrt(math.pi) / (2.0 * math.sqrt(math.log(2.0)))   # 1.0645...
_LORENTZ_AREA = math.pi / 2.0                                          # 1.5708...
_FWHM_TO_SIGMA = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))


def gaussian(x, centre, height, fwhm):
    """``(n,) x`` against ``(p,)`` band parameters -> ``(n, p)``."""
    x = jnp.asarray(x)[:, None]
    sigma = jnp.asarray(fwhm) * _FWHM_TO_SIGMA
    return jnp.asarray(height) * jnp.exp(-0.5 * ((x - jnp.asarray(centre)) / sigma) ** 2)


def lorentzian(x, centre, height, fwhm):
    x = jnp.asarray(x)[:, None]
    gamma = jnp.asarray(fwhm) / 2.0
    return jnp.asarray(height) / (1.0 + ((x - jnp.asarray(centre)) / gamma) ** 2)


def pseudo_voigt(x, centre, height, fwhm, eta=0.5):
    """``eta`` may be a scalar or ``(p,)`` -- one mixing per band."""
    eta = jnp.asarray(eta)
    return eta * gaussian(x, centre, height, fwhm) + (1.0 - eta) * lorentzian(x, centre, height, fwhm)


def area_constant(eta):
    """Integral of a unit-height, unit-FWHM pseudo-Voigt: 1.3176 at eta = 0.5."""
    eta = jnp.asarray(eta)
    return eta * _GAUSS_AREA + (1.0 - eta) * _LORENTZ_AREA


def band_areas(height, fwhm, eta=0.5):
    return area_constant(eta) * jnp.asarray(height) * jnp.asarray(fwhm)


def profiles(x, theta, eta=0.5):
    """The whole model from the packed vector ``theta = [centres, heights, fwhms]``.

    Packing order is the one the band model-spec declares in ``free_parameters``;
    two implementations packing differently would compare ``k4`` at position 7
    against ``k4`` at position 3, which is the failure that field exists to stop.
    Returns ``(n, p)``; sum over axis 1 for the total.
    """
    centre, height, fwhm = jnp.reshape(jnp.asarray(theta), (3, -1))
    return pseudo_voigt(x, centre, height, fwhm, eta)
