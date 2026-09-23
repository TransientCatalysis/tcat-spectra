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
from dataclasses import dataclass

import numpy as np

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


def pseudo_voigt_split(x, centre, height, fwhm, asym, eta=0.5):
    """An asymmetric pseudo-Voigt: the same centre and height, a FWHM ``w exp(-a)``
    on the low-wavenumber side and ``w exp(+a)`` on the high side, so ``w`` stays the
    geometric mean and ``a`` is the log width ratio. Continuous at the centre (both
    halves are at their maximum there). The form is the split pseudo-Voigt of XPS
    and Raman practice; it is the mildest asymmetry that keeps the closed-form
    area, ``ac(eta) h w cosh(a)``."""
    x = jnp.asarray(x)[:, None]
    centre = jnp.asarray(centre); height = jnp.asarray(height); fwhm = jnp.asarray(fwhm); asym = jnp.asarray(asym)
    w_side = jnp.where(x < centre, fwhm * jnp.exp(-asym), fwhm * jnp.exp(asym))    # (n, p)
    sigma = w_side * _FWHM_TO_SIGMA
    gamma = w_side / 2.0
    g = height * jnp.exp(-0.5 * ((x - centre) / sigma) ** 2)
    lo = height / (1.0 + ((x - centre) / gamma) ** 2)
    eta = jnp.asarray(eta)
    return eta * g + (1.0 - eta) * lo


#: The line-shape families a band fit may use. A family is a modelling choice and is
#: HASHED by the tools that expose it; ``pseudo-voigt`` (one fixed eta for every band)
#: is the source walkthrough's and the default.
SHAPES = ("pseudo-voigt", "free-eta", "split")
ASYM_BOUND = 1.0          # |log width ratio| <= 1: sides may differ by up to e^2 ~ 7.4x


@dataclass(frozen=True)
class Shape:
    """How a band's profile is parameterised beyond centre, height and FWHM.

    ``pseudo-voigt``: nothing extra; eta is a fixed number the spec (or the tool)
    supplies. ``free-eta``: one mixing parameter per band in [0, 1], fitted.
    ``split``: one asymmetry per band (log width ratio in [-1, 1]), fitted, eta
    fixed. The extra block sits AFTER the widths in the packed vector, so a shape
    with none packs exactly as before and every id minted before this class
    existed keeps its meaning.
    """
    kind: str = "pseudo-voigt"

    def __post_init__(self):
        if self.kind not in SHAPES:
            raise ValueError(f"lineshape={self.kind!r}; known: {SHAPES}")

    def n_extra(self, p: int) -> int:
        return 0 if self.kind == "pseudo-voigt" else int(p)

    @property
    def extra_label(self) -> str | None:
        return {"pseudo-voigt": None, "free-eta": "eta", "split": "asym"}[self.kind]

    def extra_bounds(self, p: int):
        if self.kind == "free-eta":
            return np.zeros(p), np.ones(p)
        if self.kind == "split":
            return np.full(p, -ASYM_BOUND), np.full(p, ASYM_BOUND)
        return np.zeros(0), np.zeros(0)

    def extra_start(self, p: int, eta: float):
        if self.kind == "free-eta":
            return np.full(p, float(eta))
        if self.kind == "split":
            return np.zeros(p)
        return np.zeros(0)

    def extra_scale(self, p: int):
        return np.ones(self.n_extra(p))

    def profiles(self, x, core, extra, eta):
        """``(n, p)`` band profiles from the core ``[centres, heights, fwhms]`` and the extra block."""
        centre, height, fwhm = jnp.reshape(jnp.asarray(core), (3, -1))
        if self.kind == "free-eta":
            return pseudo_voigt(x, centre, height, fwhm, jnp.asarray(extra))
        if self.kind == "split":
            return pseudo_voigt_split(x, centre, height, fwhm, jnp.asarray(extra), eta)
        return pseudo_voigt(x, centre, height, fwhm, eta)

    def areas(self, core, extra, eta):
        """Closed-form areas ``(p,)``."""
        _, height, fwhm = jnp.reshape(jnp.asarray(core), (3, -1))
        if self.kind == "free-eta":
            return area_constant(jnp.asarray(extra)) * height * fwhm
        if self.kind == "split":
            return area_constant(eta) * height * fwhm * jnp.cosh(jnp.asarray(extra))
        return area_constant(eta) * height * fwhm

    def height_for_area(self, area, fwhm, extra_j, eta):
        """The height that gives ``area`` at this width and extra parameter (the area pin)."""
        if self.kind == "free-eta":
            return area / (area_constant(extra_j) * fwhm)
        if self.kind == "split":
            return area / (area_constant(eta) * fwhm * jnp.cosh(extra_j))
        return area / (area_constant(eta) * fwhm)


DEFAULT_SHAPE = Shape("pseudo-voigt")
