"""Fit a sum of pseudo-Voigt bands to each frame. Two solvers, both named.

The band list (anchors) is the HYPOTHESIS the fit is conditioned on; it arrives
as a model-spec artifact and this module never picks it. What this module owns
is the bounded least-squares problem Gunnar Sly's walkthrough poses:

    theta = [centres, heights, fwhms]     (3p,)
    minimise  sum_n [ sum_j V(nu_n; theta_j) - A(nu_n) ]^2
    subject to per-band boxes derived from the nearest-neighbour spacing d_j:
        centre in  mu_j +/- centre_drift * d_j        (0.25)
        height in  [0, max A]
        fwhm   in  [fwhm_floor, fwhm_ceiling * d_j]   (1 cm-1, 2.0)

Two implementations, and their names are HASHED into every artifact they mint
because they are different computations (fragile 16):

``slsqp-reference``  The walkthrough's algorithm verbatim -- scipy SLSQP, the
                     spectrum normalised by its maximum, explicit ordering
                     constraints mu_{j+1} >= mu_j. Exists to reproduce the
                     frozen notebook outputs. No derivatives of the optimum.
``trf-jax``          The default. scipy's bounded trust-region-reflective least
                     squares driven by a JIT-compiled JAX Jacobian, in theta
                     space with the box handled natively. The ordering
                     constraints are NOT imposed because they are REDUNDANT:
                     with d_j the nearest-neighbour spacing, adjacent centre
                     boxes mu_j +/- d_j/4 are separated by at least half the
                     gap, so they cannot cross (a test pins this, and the bounds
                     builder refuses a centre_drift that breaks it). Its optimum
                     is the point whose derivatives with respect to the
                     assumptions ``sensitivity`` computes.

Every frame returns a CERTIFICATE -- the gradient norm at the returned point and
the solver's own status -- because an unconverged optimum fits the data at
least as well as a converged one and a downstream reader cannot tell them apart
from the numbers alone (fragile 47).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .decompose import nearest_distances

SOLVERS = ("slsqp-reference", "trf-jax")
WARM_STARTS = ("none", "previous")



# ------------------------------------------------------------------- bounds

def bounds_from_anchors(anchors, y_max, *, centre_drift=0.25, fwhm_ceiling=2.0, fwhm_floor=1.0):
    """``(lo, hi)`` in packing order ``[centres, heights, fwhms]``. Differentiable in its inputs.

    Refuses ``centre_drift >= 0.5``: beyond that, adjacent centre boxes can
    overlap and the ordering the ``trf-jax`` solver relies on is no longer
    guaranteed by the boxes alone.
    """
    from ._jax import jnp

    if float(centre_drift) >= 0.5:
        raise ValueError("centre_drift must be < 0.5 so adjacent centre boxes cannot overlap; "
                         f"got {centre_drift}")
    anchors = jnp.asarray(anchors)
    d = jnp.asarray(nearest_distances(np.asarray(anchors)))
    p = anchors.shape[0]
    lo = jnp.concatenate([anchors - centre_drift * d, jnp.zeros(p), jnp.full((p,), fwhm_floor)])
    hi = jnp.concatenate([anchors + centre_drift * d, jnp.full((p,), y_max), fwhm_ceiling * d])
    return lo, hi


def initial_theta(wavenumber, y, anchors, *, fwhm_start=0.25):
    """Anchors at their positions, heights read off the spectrum, widths a quarter of the spacing."""
    wavenumber = np.asarray(wavenumber)
    y = np.asarray(y)
    anchors = np.asarray(anchors, dtype=float)
    d = nearest_distances(anchors)
    idx = np.array([int(np.argmin(np.abs(wavenumber - a))) for a in anchors])
    return np.concatenate([anchors, y[idx], fwhm_start * d])


# ------------------------------------------------------------------ results

@dataclass
class FrameFit:
    theta: np.ndarray            # (3p,) original units
    areas: np.ndarray            # (p,)
    residual: np.ndarray         # (n,) model - data
    converged: bool
    grad_norm: float             # projected-gradient norm at the returned point (trf-jax); SLSQP's iteration count
    at_bound: np.ndarray         # (3p,) bool
    n_steps: int
    baseline_coefficients: np.ndarray | None = None   # joint-spline only
    y_max: float = 1.0                                 # the frame's maximum: the scale of a height

    @property
    def n_bands(self) -> int:
        return self.theta.shape[0] // 3

    def inert_bands(self, rel_tol: float = 1e-6) -> np.ndarray:
        """Bands the fit switched OFF: height within ``rel_tol`` of the frame
        maximum of its zero lower bound.

        Their centre and width then have (numerically) no effect on the model,
        so those columns of any Hessian are zero to rounding -- not
        ill-conditioned, absent. Relative because a bounded solver approaches
        a bound asymptotically; TRF leaves a switched-off height at ~1e-8 of
        the scale, never at exactly 0.0.
        """
        p = self.n_bands
        return self.theta[p:2 * p] <= rel_tol * self.y_max

    def refused_columns(self) -> np.ndarray:
        """Columns of theta an implicit-function solve must NOT include: on a
        bound, or belonging to an inert band. Fragile 23's rule, applied here:
        a covariance or a sensitivity is read off the same columns the guard
        kept, never pseudo-inverted through the ones it refused."""
        p = self.n_bands
        inert = self.inert_bands()
        return self.at_bound | np.concatenate([inert, inert, inert])


# ------------------------------------------------------------ SLSQP reference

def fit_frame_slsqp(wavenumber, y, anchors, *, eta=0.5, centre_drift=0.25, fwhm_ceiling=2.0,
                    fwhm_floor=1.0, centre_bounds=None, fwhm_bounds=None, maxiter=500) -> FrameFit:
    """Gunnar Sly's ``fit_spectra``, kept verbatim as the regression reference.

    numpy/scipy only. The spectrum is divided by its maximum, heights and areas
    rescaled afterwards; a frame whose maximum is <= 0 returns zero areas
    rather than NaN.
    """
    from scipy.optimize import minimize

    from .lineshape import area_constant

    wavenumber = np.asarray(wavenumber, dtype=float)
    y = np.asarray(y, dtype=float)
    anchors = np.asarray(anchors, dtype=float)
    p = len(anchors)
    dist = nearest_distances(anchors)
    norm = float(y.max())
    if norm <= 0:
        theta = np.concatenate([anchors, np.zeros(p), dist * 0.25])
        return FrameFit(theta, np.zeros(p), np.zeros_like(y), True, 0.0,
                        np.zeros(3 * p, bool), 0)
    ys = y / norm
    x0 = initial_theta(wavenumber, ys, anchors)
    c_lo, c_hi = (anchors - centre_drift * dist, anchors + centre_drift * dist) if centre_bounds is None \
        else (np.asarray(centre_bounds, float)[:, 0], np.asarray(centre_bounds, float)[:, 1])
    w_lo, w_hi = (np.full(p, fwhm_floor), fwhm_ceiling * dist) if fwhm_bounds is None \
        else (np.asarray(fwhm_bounds, float)[:, 0], np.asarray(fwhm_bounds, float)[:, 1])
    lo = np.concatenate([c_lo, np.zeros(p), w_lo])
    hi = np.concatenate([c_hi, np.full(p, ys.max()), w_hi])
    bounds = list(zip(lo, hi))
    constraints = [{"type": "ineq", "fun": (lambda x, i=i: x[i + 1] - x[i])} for i in range(p - 1)]

    def model(theta):
        c, h, w = theta.reshape(3, -1)
        sig = w / np.sqrt(2 * np.log(2)) / 2
        gam = w / 2
        X = wavenumber[:, None]
        g = h * np.exp(-0.5 * ((X - c) / sig) ** 2)
        l = h / (1 + ((X - c) / gam) ** 2)
        return (eta * g + (1 - eta) * l).sum(axis=1)

    def obj(theta):
        return float(np.sum((model(theta) - ys) ** 2))

    res = minimize(obj, x0, bounds=bounds, constraints=constraints, method="SLSQP",
                   options={"maxiter": maxiter})
    theta = np.array(res.x, dtype=float)
    resid = (model(theta) - ys) * norm
    theta_out = theta.copy()
    theta_out[p:2 * p] *= norm
    areas = float(area_constant(eta)) * theta_out[p:2 * p] * theta_out[2 * p:]
    tol = 1e-6
    at_bound = (theta <= lo + tol) | (theta >= hi - tol)
    return FrameFit(theta_out, areas, resid, bool(res.success), float(res.get("nit", 0)),
                    at_bound, int(res.get("nit", 0)), y_max=norm)


# ----------------------------------------------------------------- resolution

def resolution_scores(wavenumber, theta, eta=0.5) -> np.ndarray:
    """Gunnar Sly's geometric resolution metric R_i in [0, 1], per band.

    R_i = integral max(V_i - sum_{j != i} V_j, 0) / integral V_i : the fraction
    of a band's area that no other band can claim. A geometric statement about
    the fitted decomposition, not a confidence interval -- it knows nothing
    about noise and nothing about whether the anchor set is right.
    """
    from ._jax import jnp
    from .lineshape import profiles

    x = np.asarray(wavenumber, dtype=float)
    P = np.asarray(profiles(jnp.asarray(x), jnp.asarray(theta), eta))
    total = P.sum(axis=1)
    order = np.argsort(x)
    out = np.zeros(P.shape[1])
    for i in range(P.shape[1]):
        peak = P[:, i]
        exposed = np.maximum(peak - (total - peak), 0.0)
        denom = np.trapz(peak[order], x[order]) if hasattr(np, "trapz") else np.trapezoid(peak[order], x[order])
        if denom != 0.0:
            num = np.trapz(exposed[order], x[order]) if hasattr(np, "trapz") else np.trapezoid(exposed[order], x[order])
            out[i] = num / denom
    return out


# ------------------------------------------------------------ TRF (scipy + AD)

def _objective_parts(wavenumber, anchors_np, eta, basis=None):
    """JIT-compiled residual and Jacobian in THETA space for one frame."""
    from ._jax import jax, jnp
    from .lineshape import profiles

    wavenumber = jnp.asarray(wavenumber, dtype=jnp.float64)
    basis_j = None if basis is None else jnp.asarray(basis, dtype=jnp.float64)
    p = len(anchors_np)

    def residual(u, y):
        theta, coeffs = u[: 3 * p], u[3 * p:]
        total = profiles(wavenumber, theta, eta).sum(axis=1)
        if basis_j is not None:
            total = total + basis_j @ coeffs
        return total - y

    return jax.jit(residual), jax.jit(jax.jacfwd(residual))


def fit_frames_trf(wavenumber, Y, anchors, *, eta=0.5, centre_drift=0.25, fwhm_ceiling=2.0,
                   fwhm_floor=1.0, centre_bounds=None, fwhm_bounds=None, basis=None,
                   warm_start="none", ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=400) -> list[FrameFit]:
    """Bounded least squares in THETA space: scipy's trust-region-reflective solver
    driven by a JIT-compiled JAX Jacobian. Solver name ``trf-jax``.

    Why not the sigmoid-in-z Levenberg-Marquardt this module first tried: a
    parameter on its bound saturates the sigmoid, its column of the Jacobian
    vanishes, and the step in z wanders with no effect on the residual -- the
    termination test never fires (measured 2026-09-22: 400/400 steps on every
    frame, 252 of 1999 flagged converged, while the gradient was already 1e-13).
    TRF treats the box natively and stops. The optimum is a point in theta
    space, and its derivatives with respect to the assumptions come from the
    implicit function theorem on the FREE set (``sensitivity``), which does
    not care how the point was found.

    ``centre_bounds`` / ``fwhm_bounds`` ``(p, 2)`` override the multiplier rule
    with explicit boxes -- what a band model-spec carries. Heights are always
    bounded by the FRAME's maximum, which a spec cannot know.

    ``warm_start``: ``none`` starts every frame from the anchors (frames are
    independent, order does not matter); ``previous`` starts frame i from frame
    i-1's optimum, clipped into its own box. Concentrations are continuous in
    time so the previous optimum is usually the better guess, and it keeps a
    trace from hopping between the near-degenerate decompositions Section 4 of
    the walkthrough demonstrates -- but it makes the fit of frame i depend on
    the frames before it, so the choice is HASHED.

    The certificate per frame is the projected-gradient norm: the gradient
    on free coordinates, and on a bound only the component pointing INTO the
    box (KKT).
    """
    if warm_start not in WARM_STARTS:
        raise ValueError(f"warm_start={warm_start!r}; known: {WARM_STARTS}")
    from scipy.optimize import least_squares

    from .lineshape import area_constant

    wavenumber = np.asarray(wavenumber, dtype=float)
    Y = np.atleast_2d(np.asarray(Y, dtype=float))
    anchors_np = np.asarray(anchors, dtype=float)
    p = len(anchors_np)
    n_b = 0 if basis is None else int(np.asarray(basis).shape[1])
    d = nearest_distances(anchors_np)
    if centre_drift >= 0.5:
        raise ValueError("centre_drift must be < 0.5 so adjacent centre boxes cannot overlap")

    residual, jacobian = _objective_parts(wavenumber, anchors_np, eta, basis)
    ac = float(area_constant(eta))
    c_lo, c_hi = (anchors_np - centre_drift * d, anchors_np + centre_drift * d) if centre_bounds is None \
        else (np.asarray(centre_bounds, float)[:, 0], np.asarray(centre_bounds, float)[:, 1])
    w_lo, w_hi = (np.full(p, fwhm_floor), fwhm_ceiling * d) if fwhm_bounds is None \
        else (np.asarray(fwhm_bounds, float)[:, 0], np.asarray(fwhm_bounds, float)[:, 1])
    if np.any(c_hi[:-1] >= c_lo[1:]):
        raise ValueError("adjacent centre boxes overlap; the ordering the solver relies on is not guaranteed")
    out = []
    for i in range(Y.shape[0]):
        y = Y[i]
        y_max = float(max(y.max(), 1e-12))
        lo = np.concatenate([c_lo, np.zeros(p), w_lo, np.full(n_b, -np.inf)])
        hi = np.concatenate([c_hi, np.full(p, y_max), w_hi, np.full(n_b, np.inf)])
        if warm_start == "previous" and out:
            theta0 = np.concatenate([out[-1].theta, out[-1].baseline_coefficients if n_b else np.zeros(0)])
        else:
            theta0 = np.concatenate([initial_theta(wavenumber, y, anchors_np), np.zeros(n_b)])
        theta0[: 3 * p] = np.clip(theta0[: 3 * p], lo[: 3 * p] + 1e-9 * (hi[: 3 * p] - lo[: 3 * p]),
                                  hi[: 3 * p] - 1e-9 * (hi[: 3 * p] - lo[: 3 * p]))
        # x_scale: centres in cm-1, heights in absorbance, widths in cm-1 -- three
        # scales two orders apart; TRF's scaling makes the trust region round.
        x_scale = np.concatenate([np.maximum(d, 1.0), np.full(p, y_max), np.maximum(d, 1.0),
                                  np.full(n_b, y_max)])
        res = least_squares(lambda u: np.asarray(residual(u, y)), theta0,
                            jac=lambda u: np.asarray(jacobian(u, y)), bounds=(lo, hi),
                            method="trf", x_scale=x_scale, ftol=ftol, xtol=xtol, gtol=gtol,
                            max_nfev=max_nfev)
        u = res.x
        g = res.jac.T @ res.fun
        # Relative to the box: TRF's reflective steps land within ~1e-8 of a bound
        # they are pressing on, never on it exactly.
        tol = 1e-6 * np.where(np.isfinite(hi - lo), hi - lo, 1.0)
        at_lo = u <= lo + tol
        at_hi = u >= hi - tol
        # Projected gradient: on a bound, only the component pointing into the box counts.
        proj = np.where(at_lo, np.minimum(g, 0.0), np.where(at_hi, np.maximum(g, 0.0), g))
        gnorm = float(np.linalg.norm(proj))
        h = u[p:2 * p]
        w = u[2 * p:3 * p]
        out.append(FrameFit(u[: 3 * p].copy(), ac * h * w, np.asarray(res.fun), bool(res.success),
                            gnorm, (at_lo | at_hi)[: 3 * p], int(res.nfev),
                            baseline_coefficients=(u[3 * p:].copy() if n_b else None), y_max=y_max))
    return out
