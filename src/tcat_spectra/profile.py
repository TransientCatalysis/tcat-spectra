"""Profile likelihood of a band AREA.

A linearised interval (s^2 (J^T J)^-1 at the optimum) and a profile bound answer
different questions: the profile re-optimises every other parameter
at each held value and reads the interval off the objective itself, so it is the
non-quadratic answer, and it tells held from unbounded -- a profile has THREE
states per side (crossed, at a bound, walked without crossing).

The AREA itself is held (an area pin: ac * h * w fixed, the width free, the height
implied). Holding the height instead walks the anticorrelated (h, w) valley and
reads too narrow -- measured 0.23x the linearised width on a synthetic band whose
covariance was exactly right. The threshold is on the WHITENED chi-square, which is
a chi-square when the noise model holds (delta 3.84 for 95 %); a caller who wants
the F-form (sigma re-estimated from the residual) passes ``delta_chi2`` scaled by
``chi2_0 / dof`` -- the Birge-inflated threshold.
"""

from __future__ import annotations

import numpy as np

from .bandfit import fit_frames_trf
from .lineshape import area_constant

DELTA_CHI2_95 = 3.841458820694124   # chi-square(1) at 0.95


def profile_area(wavenumber, y, anchors, j, fit, *, eta=0.5, centre_bounds=None, fwhm_bounds=None, gas=None,
                 sigma=None, rho=0.0, basis=None, delta_chi2=DELTA_CHI2_95, rel_tol=0.01, max_steps=24,
                 first_step=0.05, shape=None, height_cap=None) -> dict:
    """Profile band ``j``'s area on one frame, starting from ``fit`` (a FrameFit with ``u`` and ``chi2``).

    Returns area_lo / area_hi (nan when that side did not cross), the state of each
    side (``crossed`` | ``at_bound`` | ``not_crossed``), the number of refits, and
    ``reference_moved``: a profile point that sits BELOW the reference chi-square by
    more than rounding, which says the fit was not at its optimum and the answer is
    a refit, not a wider band. ``at_bound`` on the low side is an area
    walked to zero without crossing; on the high side, an implied height above the
    frame maximum (the fitter's own ceiling on h)."""
    if sigma is None:
        raise ValueError("a profile needs the noise model: pass sigma (and rho)")
    p = len(anchors)
    ac = float(area_constant(eta))
    a0 = float(fit.areas[j])
    y_max = float(fit.y_max)
    chi2_0 = float(fit.chi2)
    target = chi2_0 + delta_chi2
    n_refits = 0
    moved = False

    def at(a):
        nonlocal n_refits, moved
        f = fit_frames_trf(wavenumber, np.asarray(y)[None], anchors, eta=eta, centre_bounds=centre_bounds,
                           fwhm_bounds=fwhm_bounds, gas=gas, sigma=sigma, rho=rho, basis=basis,
                           area_pins={j: float(a)}, start=fit.u, shape=shape, height_cap=height_cap)[0]
        n_refits += 1
        if f.chi2 < chi2_0 - 1e-6 * max(1.0, chi2_0):
            moved = True
        return float(f.chi2), float(f.u[p + j])

    # Steps are in units of max(a0, 2 % of the largest area the box allows): a band
    # the fit switched off has a0 = 0 and a purely relative step would never leave it.
    w_hi = float(fwhm_bounds[j][1]) if fwhm_bounds is not None else float(fit.u[2 * p + j]) * 2.0
    scale = max(a0, 0.02 * ac * y_max * w_hi)
    # The first step is the linearised half-width when the fit has one (a tight first
    # bracket), else first_step of the scale; the bisection tolerance is RELATIVE TO
    # THE HALF-WIDTH BEING MEASURED, not to the area -- a tolerance of 1 % of the area
    # is coarser than a 0.4 % interval and quantised the first version to 1.7x.
    lin = float(fit.area_sigma[j]) if getattr(fit, "area_sigma", None) is not None else 0.0
    first = 1.2 * 1.96 * lin / scale if lin > 0 and np.isfinite(lin) else first_step
    out = {"band": int(j), "area0": a0, "chi2_0": chi2_0, "delta_chi2": float(delta_chi2)}
    for side, sign in (("hi", +1), ("lo", -1)):
        step = first
        a_in = a0
        a_out = None
        state = "not_crossed"
        for _ in range(max_steps):
            a = a0 + sign * step * scale
            clipped = False
            if sign < 0 and a <= 0.0:
                a, clipped = 0.0, True
            chi, h_implied = at(a)
            if chi >= target:
                a_out = a
                state = "crossed"
                break
            a_in = a
            if clipped or (sign > 0 and h_implied > y_max):
                state = "at_bound"
                break
            step *= 2.0
        if a_out is not None:
            lo_a, hi_a = (a_in, a_out) if sign > 0 else (a_out, a_in)
            tol = max(rel_tol * abs(a_out - a0), 1e-6 * scale)
            while abs(hi_a - lo_a) > tol:
                mid = 0.5 * (lo_a + hi_a)
                chi, _h = at(mid)
                if (chi >= target) == (sign > 0):
                    hi_a = mid
                else:
                    lo_a = mid
            out[f"area_{side}"] = float(hi_a if sign > 0 else lo_a)
        else:
            out[f"area_{side}"] = float("nan")
        out[f"state_{side}"] = state
    out["n_refits"] = n_refits
    out["reference_moved"] = bool(moved)
    return out
