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
because they are different computations, and fits under different solvers
must never share an id:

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
from the numbers alone.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .decompose import band_spacing, nearest_distances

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
    d = jnp.asarray(band_spacing(np.asarray(anchors)))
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
class GasTemplates:
    """Gas-phase species fitted as whole rovibrational envelopes: per species an
    amplitude (>= 0) and a Gaussian width, and ONE rotational temperature shared by
    every species by default, packed AFTER the band parameters as
    [amp_1..amp_g, T (1, or T_1..T_g when not shared), w_1..w_g].

    Why the temperature is shared: the species sit in one cell at one temperature.
    Left free per species, a weak, overlapped envelope (CO under a surface band)
    runs to the temperature ceiling and serves as a broad pedestal -- measured
    on a CO/O2 dosing run: CO sat on the ceiling in most frames while the
    isolated CO2 envelope read a steady, physical temperature. Tying them lets the
    resolved species set the shape of the buried one."""
    species: tuple[str, ...]
    T_bounds: tuple[float, float] = (250.0, 800.0)
    width_bounds: tuple[float, float] = (2.0, 16.0)
    T0: float = 400.0
    width0: float = 6.0
    shared_temperature: bool = True
    T_fixed: float | None = None       # a run-level temperature (gas.fit_run_parameters); no T column is fitted
    # The line width is the INSTRUMENT's (resolution and apodisation) plus pressure
    # broadening that is small beside it at these resolutions, so it too is one
    # number for the spectrometer, shared by every species and held for the run once
    # a resolved species has measured it. Left per species and per frame it followed
    # whatever the template could not fit (measured: a CO width narrow enough to show
    # rotational structure the instrument cannot have resolved).
    shared_width: bool = True
    width_fixed: float | None = None

    @property
    def n(self) -> int:
        return len(self.species)

    @property
    def n_T(self) -> int:
        if self.T_fixed is not None:
            return 0
        return 1 if self.shared_temperature else len(self.species)

    @property
    def n_W(self) -> int:
        if self.width_fixed is not None:
            return 0
        return 1 if self.shared_width else len(self.species)

    @property
    def n_params(self) -> int:
        return len(self.species) + self.n_T + self.n_W

    def temperatures(self, gas_vec):
        """Per-species temperature from a packed gas vector (broadcasts the shared one)."""
        g = self.n
        if self.T_fixed is not None:
            return np.full(g, float(self.T_fixed))
        T = np.asarray(gas_vec)[g:g + self.n_T]
        return np.repeat(T, g) if self.shared_temperature else T

    def widths(self, gas_vec):
        g = self.n
        if self.width_fixed is not None:
            return np.full(g, float(self.width_fixed))
        W = np.asarray(gas_vec)[g + self.n_T:g + self.n_T + self.n_W]
        return np.repeat(W, g) if self.shared_width else W

    def lower(self):
        return np.concatenate([np.zeros(self.n), np.full(self.n_T, self.T_bounds[0]), np.full(self.n_W, self.width_bounds[0])])

    def upper(self, y_max):
        return np.concatenate([np.full(self.n, y_max), np.full(self.n_T, self.T_bounds[1]), np.full(self.n_W, self.width_bounds[1])])

    def start(self, y_max):
        return np.concatenate([np.full(self.n, 0.1 * y_max), np.full(self.n_T, self.T0), np.full(self.n_W, self.width0)])

    def scale(self, y_max):
        return np.concatenate([np.full(self.n, y_max), np.full(self.n_T, 100.0), np.full(self.n_W, 5.0)])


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
    gas: np.ndarray | None = None                      # (gas.n_params,) [amps, temperature(s), widths] of the gas templates
    gas_areas: np.ndarray | None = None                # (g,) amplitude x integral of the unit envelope
    area_sigma: np.ndarray | None = None               # (p,) linearised conditional sigma of each area (needs sigma)
    chi2: float | None = None                          # whitened residual sum of squares (needs sigma)
    u: np.ndarray | None = None                        # the FULL packed optimum [theta, shape extra, gas, baseline coefficients]
    at_bound_full: np.ndarray | None = None            # (len(u),) bool
    gas_templates: "GasTemplates | None" = None        # the packing `gas` follows
    shape_params: np.ndarray | None = None             # (shape.n_extra(p),) per-band eta or asymmetry, else empty
    shape: "Shape | None" = None                       # the line-shape family the packing follows
    trust_region_solver: str = "exact"                 # "lsmr-after-svd-failure" when the exact step failed (see fit_frames_trf)

    def refused_columns_full(self) -> np.ndarray:
        """`refused_columns()` extended over the full packed vector: gas and baseline
        columns are refused only when on a bound."""
        if self.u is None:
            return self.refused_columns()
        out = self.at_bound_full.copy()
        p = self.n_bands
        ne = 0 if self.shape_params is None else int(self.shape_params.size)
        out[: 3 * p] |= self.refused_columns()
        if ne:                                                  # an inert band's shape parameter moves nothing either
            out[3 * p:3 * p + ne] |= self.inert_bands()
        off = 3 * p + ne
        if self.gas is not None and self.gas.size and self.gas_templates is not None:
            gt = self.gas_templates
            g = gt.n
            inert = self.gas[:g] <= 1e-6 * self.y_max          # amplitude switched off
            if gt.n_W == g:                                     # its own width moves nothing ...
                for i in np.flatnonzero(inert):
                    out[off + g + gt.n_T + i] = True
            elif gt.n_W == 1 and bool(np.all(inert)):
                out[off + g + gt.n_T] = True
            if gt.n_T == g:                                     # ... nor its own temperature
                for i in np.flatnonzero(inert):
                    out[off + g + i] = True
            elif gt.n_T == 1 and bool(np.all(inert)):           # a shared T with every amplitude off
                out[off + g] = True
        return out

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
        bound, or belonging to an inert band. The rule, applied here:
        a covariance or a sensitivity is read off the same columns the guard
        kept, never pseudo-inverted through the ones it refused."""
        p = self.n_bands
        inert = self.inert_bands()
        return self.at_bound | np.concatenate([inert, inert, inert])


# ------------------------------------------------------------ SLSQP reference

def fit_frame_slsqp(wavenumber, y, anchors, *, eta=0.5, centre_drift=0.25, fwhm_ceiling=2.0,
                    fwhm_floor=1.0, centre_bounds=None, fwhm_bounds=None, maxiter=500,
                    height_cap=None) -> FrameFit:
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
    dist = band_spacing(anchors)
    norm = float(y.max())
    if norm <= 0:
        theta = np.concatenate([anchors, np.zeros(p), dist * 0.25])
        return FrameFit(theta, np.zeros(p), np.zeros_like(y), True, 0.0,
                        np.zeros(3 * p, bool), 0, u=theta.copy(), at_bound_full=np.zeros(3 * p, bool))
    ys = y / norm
    x0 = initial_theta(wavenumber, ys, anchors)
    c_lo, c_hi = (anchors - centre_drift * dist, anchors + centre_drift * dist) if centre_bounds is None \
        else (np.asarray(centre_bounds, float)[:, 0], np.asarray(centre_bounds, float)[:, 1])
    w_lo, w_hi = (np.full(p, fwhm_floor), fwhm_ceiling * dist) if fwhm_bounds is None \
        else (np.asarray(fwhm_bounds, float)[:, 0], np.asarray(fwhm_bounds, float)[:, 1])
    check_boxes(anchors, c_lo, c_hi, w_lo, w_hi)
    lo = np.concatenate([c_lo, np.zeros(p), w_lo])
    h_hi = np.full(p, ys.max()) if height_cap is None else np.minimum(ys.max(), np.asarray(height_cap, float) / norm)
    hi = np.concatenate([c_hi, h_hi, w_hi])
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
    # The packed vector is theta itself on this path (no gas, no joint baseline), so
    # a consumer that reads `u` -- the sensitivity pass does -- sees the same thing.
    return FrameFit(theta_out, areas, resid, bool(res.success), float(res.get("nit", 0)),
                    at_bound, int(res.get("nit", 0)), y_max=norm, u=theta_out.copy(), at_bound_full=at_bound.copy())


# ----------------------------------------------------------------- resolution

def resolution_scores(wavenumber, theta, eta=0.5, shape=None, extra=None) -> np.ndarray:
    """Gunnar Sly's geometric resolution metric R_i in [0, 1], per band.

    R_i = integral max(V_i - sum_{j != i} V_j, 0) / integral V_i : the fraction
    of a band's area that no other band can claim. A geometric statement about
    the fitted decomposition, not a confidence interval -- it knows nothing
    about noise and nothing about whether the anchor set is right.
    """
    from ._jax import jnp
    from .lineshape import DEFAULT_SHAPE

    shape = shape or DEFAULT_SHAPE
    x = np.asarray(wavenumber, dtype=float)
    P = np.asarray(shape.profiles(jnp.asarray(x), jnp.asarray(theta),
                                  jnp.asarray(extra if extra is not None else np.zeros(0)), eta))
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

def _model_from_u(wavenumber, u, p, eta, basis_j=None, gas=None, n_b=0, shape=None):
    """The full model of one frame from the packed vector
    u = [theta (3p), shape extra (shape.n_extra(p)), gas (gas.n_params), baseline coeffs (n_b)]."""
    from ._jax import jnp
    from .gas import envelope
    from .lineshape import DEFAULT_SHAPE

    shape = shape or DEFAULT_SHAPE
    ne = shape.n_extra(p)
    theta = u[: 3 * p]
    total = shape.profiles(wavenumber, theta, u[3 * p:3 * p + ne], eta).sum(axis=1)
    off = 3 * p + ne
    if gas is not None and gas.n:
        g, nT, nW = gas.n, gas.n_T, gas.n_W
        amps = u[off:off + g]
        temps = u[off + g:off + g + nT]
        widths = u[off + g + nT:off + g + nT + nW]
        for i, s in enumerate(gas.species):
            T_i = gas.T_fixed if nT == 0 else temps[0 if nT == 1 else i]
            w_i = gas.width_fixed if nW == 0 else widths[0 if nW == 1 else i]
            total = total + amps[i] * envelope(wavenumber, s, T=T_i, width=w_i)
        off += gas.n_params
    if basis_j is not None and n_b:
        total = total + basis_j @ u[off:off + n_b]
    return total


def whitener(sigma, rho):
    """AR(1) whitening along the wavenumber axis: r~_i = (r_i - rho r_{i-1}) / (sigma_i sqrt(1 - rho^2)),
    r~_0 = r_0 / sigma_0. With the noise model's correlation length L, rho = exp(-1/L).
    Exact for AR(1) noise, so the weighted sum of squares is a chi-square and the
    linearised covariance needs no effective-n fudge."""
    from ._jax import jnp

    sigma = jnp.asarray(sigma)
    s = jnp.sqrt(1.0 - rho ** 2)

    def apply(r):
        head = r[:1] / sigma[:1]
        tail = (r[1:] - rho * r[:-1]) / (sigma[1:] * s)
        return jnp.concatenate([head, tail])

    return apply


def packed_box(c_lo, c_hi, w_lo, w_hi, d, y_max, gas=None, n_b=0, shape=None, height_cap=None):
    """Bounds and TRF scales of the packed vector [theta (3p), shape extra, gas, baseline]
    for one frame. x_scale: centres in cm-1, heights in absorbance, widths in cm-1 --
    three scales two orders apart; TRF's scaling makes the trust region round.

    Heights run from 0 to the FRAME's maximum, or to ``height_cap`` (p,) where that
    is lower: a cap a band specification states, read rather than ignored."""
    from .lineshape import DEFAULT_SHAPE

    shape = shape or DEFAULT_SHAPE
    p = len(c_lo)
    e_lo, e_hi = shape.extra_bounds(p)
    lo = np.concatenate([c_lo, np.zeros(p), w_lo, e_lo])
    h_hi = np.full(p, y_max) if height_cap is None else np.minimum(y_max, np.asarray(height_cap, float))
    hi = np.concatenate([c_hi, h_hi, w_hi, e_hi])
    x_scale = np.concatenate([np.maximum(d, 1.0), np.full(p, y_max), np.maximum(d, 1.0), shape.extra_scale(p)])
    if gas is not None and gas.n:
        lo = np.concatenate([lo, gas.lower()])
        hi = np.concatenate([hi, gas.upper(y_max)])
        x_scale = np.concatenate([x_scale, gas.scale(y_max)])
    lo = np.concatenate([lo, np.full(n_b, -np.inf)])
    hi = np.concatenate([hi, np.full(n_b, np.inf)])
    x_scale = np.concatenate([x_scale, np.full(n_b, y_max)])
    return lo, hi, x_scale


class BoxError(ValueError):
    """A band's centre or width box cannot bound a fit: empty, inverted or not finite."""


def check_boxes(anchors, c_lo, c_hi, w_lo, w_hi) -> None:
    """Refuse a box no bounded fit can use, naming the band, the parameter and the bounds.

    A bounded least-squares solver needs lower < upper for every free variable.
    Handed an empty or inverted box it either raises from deep inside the
    optimiser with no band named, or (clipping a start into the box) returns a
    point that was never fitted. Checked where the boxes are made, before any
    frame is touched.
    """
    anchors = np.asarray(anchors, dtype=float)
    for j, anchor in enumerate(anchors):
        for what, lo, hi in (("centre", c_lo[j], c_hi[j]), ("width (FWHM)", w_lo[j], w_hi[j])):
            lo, hi = float(lo), float(hi)
            if np.isfinite(lo) and np.isfinite(hi) and lo < hi:
                continue
            kind = ("not finite" if not (np.isfinite(lo) and np.isfinite(hi))
                    else "empty" if lo == hi else "inverted")
            raise BoxError(
                f"band {j + 1} of {len(anchors)} (anchor {anchor:.2f} cm-1): the {what} box "
                f"[{lo}, {hi}] is {kind}; a bounded fit needs lower < upper")


def band_boxes(anchors_np, centre_drift=0.25, fwhm_ceiling=2.0, fwhm_floor=1.0, centre_bounds=None, fwhm_bounds=None):
    """The per-band centre and width boxes from the anchors (or the spec's explicit bounds).

    Sized from ``band_spacing``, so a lone band takes the declared lone-band
    spacing; refused by ``check_boxes`` when any box is empty or inverted."""
    p = len(anchors_np)
    d = band_spacing(anchors_np)
    c_lo, c_hi = (anchors_np - centre_drift * d, anchors_np + centre_drift * d) if centre_bounds is None \
        else (np.asarray(centre_bounds, float)[:, 0], np.asarray(centre_bounds, float)[:, 1])
    w_lo, w_hi = (np.full(p, fwhm_floor), fwhm_ceiling * d) if fwhm_bounds is None \
        else (np.asarray(fwhm_bounds, float)[:, 0], np.asarray(fwhm_bounds, float)[:, 1])
    check_boxes(anchors_np, c_lo, c_hi, w_lo, w_hi)
    return c_lo, c_hi, w_lo, w_hi, d


_OBJECTIVE_CACHE: dict = {}
_OBJECTIVE_CACHE_MAX = 64


def _digest(a):
    import hashlib
    if a is None:
        return None
    arr = np.ascontiguousarray(np.asarray(a, dtype=float))
    return hashlib.blake2b(arr.tobytes(), digest_size=8).hexdigest() + f":{arr.shape}"


def _objective_parts(wavenumber, anchors_np, eta, basis=None, gas=None, sigma=None, rho=0.0, pins=None,
                     area_pins=None, shape=None):
    """Compiled residual and Jacobian for one frame layout, cached by everything that
    shapes the graph. The graph depends on the NUMBER of bands, the gas and baseline
    configuration, the shape family, the whitening and the pin pattern -- not on the
    anchors' values -- so a BIC sweep or a profile walk that visits many anchor sets
    of the same size compiles once (measured: a discovery run on a 400-frame synthetic
    movie took 7 minutes, most of it JAX compilation, before this cache)."""
    from .lineshape import DEFAULT_SHAPE

    shape_k = (shape or DEFAULT_SHAPE).kind
    gas_k = None if gas is None else (gas.species, gas.n_T, gas.n_W, gas.T_fixed, gas.width_fixed)
    key = (_digest(wavenumber), len(anchors_np), float(eta), _digest(basis), gas_k, _digest(sigma),
           None if rho is None else float(rho),
           # A pin's VALUE is part of the graph (it is baked into `expand`), so it is in the
           # key; a None value is a placeholder for a column held by an area pin.
           tuple(sorted((int(k), None if v is None else float(v)) for k, v in (pins or {}).items())),
           tuple(sorted((int(k), float(v)) for k, v in (area_pins or {}).items())), shape_k)
    hit = _OBJECTIVE_CACHE.get(key)
    if hit is not None:
        return hit
    out = _objective_parts_uncached(wavenumber, anchors_np, eta, basis, gas, sigma, rho, pins, area_pins, shape)
    if len(_OBJECTIVE_CACHE) >= _OBJECTIVE_CACHE_MAX:
        _OBJECTIVE_CACHE.pop(next(iter(_OBJECTIVE_CACHE)))
    _OBJECTIVE_CACHE[key] = out
    return out


def _objective_parts_uncached(wavenumber, anchors_np, eta, basis=None, gas=None, sigma=None, rho=0.0, pins=None,
                              area_pins=None, shape=None):
    """JIT-compiled residual and Jacobian in THETA space for one frame; whitened when
    sigma is given. ``pins`` = {index into the FULL packed vector: held value}: a held
    column is REMOVED from the optimisation vector (the kinetics stack's convention:
    never held by narrowing its bounds), which is what a profile likelihood needs. Returns (residual,
    jacobian, free_idx): the callables take the FREE vector."""
    from ._jax import jax, jnp

    wavenumber = jnp.asarray(wavenumber, dtype=jnp.float64)
    basis_j = None if basis is None else jnp.asarray(basis, dtype=jnp.float64)
    n_b = 0 if basis is None else int(np.asarray(basis).shape[1])
    from .lineshape import DEFAULT_SHAPE

    shape = shape or DEFAULT_SHAPE
    p = len(anchors_np)
    ne = shape.n_extra(p)
    n_total = 3 * p + ne + (gas.n_params if gas is not None else 0) + n_b
    pins = dict(pins or {})
    # An AREA pin holds the area of band j: h leaves the free vector and is
    # recomputed from the (free) width and shape parameter, so a profile over the
    # area asks about the area -- a profile over h alone walks the anticorrelated
    # (h, w) valley and reads too narrow (measured on a synthetic band: 0.23x).
    area_pins = dict(area_pins or {})
    for j in area_pins:
        pins[p + j] = 0.0                                   # placeholder; overwritten in expand
    free_idx = np.array([i for i in range(n_total) if i not in pins], dtype=int)
    pin_idx = np.array(sorted(pins), dtype=int)
    pin_val = jnp.asarray([pins[i] for i in pin_idx], dtype=jnp.float64)
    white = whitener(sigma, float(rho)) if sigma is not None else (lambda r: r)
    free_j = jnp.asarray(free_idx)

    def expand(u_free):
        if not len(pin_idx):
            return u_free
        full = jnp.zeros(n_total, dtype=jnp.float64).at[free_j].set(u_free).at[jnp.asarray(pin_idx)].set(pin_val)
        for j, a in area_pins.items():
            extra_j = full[3 * p + j] if ne else None
            full = full.at[p + j].set(shape.height_for_area(a, full[2 * p + j], extra_j, eta))
        return full

    def residual(u_free, y):
        return white(_model_from_u(wavenumber, expand(u_free), p, eta, basis_j, gas, n_b, shape) - y)

    return jax.jit(residual), jax.jit(jax.jacfwd(residual)), free_idx


def fit_frames_trf(wavenumber, Y, anchors, *, eta=0.5, centre_drift=0.25, fwhm_ceiling=2.0,
                   fwhm_floor=1.0, centre_bounds=None, fwhm_bounds=None, basis=None, gas=None,
                   sigma=None, rho=0.0, warm_start="none", ftol=1e-10, xtol=1e-10, gtol=1e-10,
                   max_nfev=400, pins=None, area_pins=None, start=None, shape=None, workers=None,
                   height_cap=None) -> list[FrameFit]:
    """Bounded least squares in THETA space: scipy's trust-region-reflective solver
    driven by a JIT-compiled JAX Jacobian. Solver name ``trf-jax``.

    Why not the sigmoid-in-z Levenberg-Marquardt this module first tried: a
    parameter on its bound saturates the sigmoid, its column of the Jacobian
    vanishes, and the step in z wanders with no effect on the residual -- the
    termination test never fires (measured: the full step budget spent on every
    frame and only a small minority flagged converged, while the gradient had
    already vanished).
    TRF treats the box natively and stops. The optimum is a point in theta
    space, and its derivatives with respect to the assumptions come from the
    implicit function theorem on the FREE set (``sensitivity``), which does
    not care how the point was found.

    ``centre_bounds`` / ``fwhm_bounds`` ``(p, 2)`` override the multiplier rule
    with explicit boxes -- what a band model-spec carries. Heights are bounded by
    the FRAME's maximum, which a spec cannot know, and by ``height_cap`` (p,) where a
    spec states a lower cap.

    ``gas``: a ``GasTemplates`` adds whole rovibrational envelopes (one amplitude,
    temperature and width each) after the bands. ``sigma`` ``(n,)`` with ``rho``
    whitens the residual (AR(1) along wavenumber) so the returned ``chi2`` is a
    chi-square and ``area_sigma`` is the linearised conditional standard error
    of each area from the whitened Jacobian.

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
    # Frames are independent unless warm_start chains them, so the loop splits across
    # processes with IDENTICAL results: same solver, same start, same box per frame,
    # only the order of work changes. The vmapped Levenberg-Marquardt below was the
    # other route and measured no faster (its path differs from TRF's on a sizeable
    # minority of frames, landing on other local optima); this one keeps the optimum and the id.
    # workers: None -> TCAT_WORKERS or half the cores; 0/1 -> in-process.
    n_frames = int(np.atleast_2d(np.asarray(Y)).shape[0])
    if workers is None:
        import os
        workers = int(os.environ.get("TCAT_WORKERS", max(1, (os.cpu_count() or 2) // 2)))
    if workers and workers > 1 and n_frames >= 4 * workers and warm_start == "none" and start is None:
        return _fit_frames_trf_pooled(wavenumber, Y, anchors, workers, dict(
            eta=eta, centre_drift=centre_drift, fwhm_ceiling=fwhm_ceiling, fwhm_floor=fwhm_floor,
            centre_bounds=centre_bounds, fwhm_bounds=fwhm_bounds, basis=basis, gas=gas, sigma=sigma, rho=rho,
            warm_start=warm_start, ftol=ftol, xtol=xtol, gtol=gtol, max_nfev=max_nfev, pins=pins,
            area_pins=area_pins, shape=shape, height_cap=height_cap))
    from scipy.optimize import least_squares


    wavenumber = np.asarray(wavenumber, dtype=float)
    Y = np.atleast_2d(np.asarray(Y, dtype=float))
    anchors_np = np.asarray(anchors, dtype=float)
    p = len(anchors_np)
    n_b = 0 if basis is None else int(np.asarray(basis).shape[1])
    if centre_drift >= 0.5:
        raise ValueError("centre_drift must be < 0.5 so adjacent centre boxes cannot overlap")
    # One rule for every path (a lone band takes the declared lone-band spacing), and
    # an empty or inverted box is refused here, by band, before any frame is fitted.
    c_lo, c_hi, w_lo, w_hi, d = band_boxes(anchors_np, centre_drift, fwhm_ceiling, fwhm_floor,
                                           centre_bounds, fwhm_bounds)

    from ._jax import jax, jnp
    from .lineshape import DEFAULT_SHAPE

    shape = shape or DEFAULT_SHAPE
    ne = shape.n_extra(p)
    n_g = 0 if gas is None else gas.n_params
    residual, jacobian, free_idx = _objective_parts(wavenumber, anchors_np, eta, basis, gas, sigma, rho, pins,
                                                    area_pins, shape)
    pins = dict(pins or {})
    area_pins = dict(area_pins or {})
    for j in area_pins:
        pins.setdefault(p + j, None)                       # held, value known only after the solve
    # Areas and their Jacobian come from the shape, by AD, so a new family cannot
    # leave a hand-written derivative behind (the split form's cosh did, once).
    area_fn = jax.jit(lambda uu: shape.areas(uu[: 3 * p], uu[3 * p:3 * p + ne], eta))
    area_jac = jax.jit(jax.jacfwd(area_fn))
    if np.any(c_hi[:-1] >= c_lo[1:]):
        raise ValueError("adjacent centre boxes overlap; the ordering the solver relies on is not guaranteed")
    gas_integral = None
    if n_g:
        from .gas import envelope
        wn_sorted = np.sort(np.asarray(wavenumber))
        trap = getattr(np, "trapezoid", None) or np.trapz

        def gas_integral(s, T, w):
            # Integrated absorbance of the envelope at the FITTED temperature and width:
            # a column density to first order, which a unit-maximum amplitude is not.
            return float(trap(np.asarray(envelope(wn_sorted, s, T=T, width=w)), wn_sorted))
    out = []
    for i in range(Y.shape[0]):
        y = Y[i]
        y_max = float(max(y.max(), 1e-12))
        lo, hi, x_scale = packed_box(c_lo, c_hi, w_lo, w_hi, d, y_max, gas, n_b, shape, height_cap)
        if start is not None and not out:
            theta0 = np.array(start, dtype=float).copy()      # a caller's full packed start (profiles, refits)
        elif warm_start == "previous" and out:
            prev = out[-1]
            theta0 = np.concatenate([prev.theta, prev.shape_params if ne else np.zeros(0), prev.gas if n_g else np.zeros(0),
                                     prev.baseline_coefficients if n_b else np.zeros(0)])
        else:
            theta0 = np.concatenate([initial_theta(wavenumber, y, anchors_np), shape.extra_start(p, eta)])
            if n_g:
                theta0 = np.concatenate([theta0, gas.start(y_max)])
            theta0 = np.concatenate([theta0, np.zeros(n_b)])
        nb0 = len(theta0) - n_b
        theta0[:nb0] = np.clip(theta0[:nb0], lo[:nb0] + 1e-9 * (hi[:nb0] - lo[:nb0]), hi[:nb0] - 1e-9 * (hi[:nb0] - lo[:nb0]))
        for i_pin, v_pin in pins.items():                     # a held value sits where it is held
            if v_pin is not None:
                theta0[i_pin] = v_pin
        solve = dict(jac=lambda uf: np.asarray(jacobian(uf, y)), bounds=(lo[free_idx], hi[free_idx]),
                     method="trf", x_scale=x_scale[free_idx], ftol=ftol, xtol=xtol, gtol=gtol,
                     max_nfev=max_nfev)
        trust_region_solver = "exact"
        try:
            res = least_squares(lambda uf: np.asarray(residual(uf, y)), theta0[free_idx], **solve)
        except np.linalg.LinAlgError:
            # SciPy's exact trust-region step takes an SVD of the Jacobian rescaled by the
            # distance to each bound, and near a bound that rescaling can stop LAPACK
            # converging on a FINITE matrix (measured: an 18-band discovery refit with a
            # CO2 template, whose raw Jacobian decomposes with either driver). One frame
            # must not abort a run, and must not pass silently either: the frame is
            # re-solved with the SVD-free `lsmr` step, its convergence flag is that
            # solve's own, and the frame records which step it took.
            res = least_squares(lambda uf: np.asarray(residual(uf, y)), theta0[free_idx],
                                tr_solver="lsmr", **solve)
            trust_region_solver = "lsmr-after-svd-failure"
        u = theta0.copy()
        u[free_idx] = res.x
        for j, a in area_pins.items():                        # the held area's implied height
            u[p + j] = float(shape.height_for_area(a, u[2 * p + j], u[3 * p + j] if ne else None, eta))
        J_full = np.zeros((len(res.fun), len(u)))
        J_full[:, free_idx] = np.asarray(res.jac)
        held = np.zeros(len(u), bool); held[list(pins)] = True
        out.append(_frame_result(u, np.asarray(res.fun), J_full, lo, hi, held, int(res.nfev), bool(res.success),
                                 p=p, ne=ne, n_g=n_g, n_b=n_b, gas=gas, shape=shape, area_fn=area_fn,
                                 area_jac=area_jac, weighted=sigma is not None, y_max=y_max, gas_integral=gas_integral))
        out[-1].trust_region_solver = trust_region_solver
    return out


def _fit_chunk(args):
    """Worker: one chunk of frames, in-process (workers=0), in a fresh interpreter."""
    wavenumber, Y, anchors, kwargs = args
    return fit_frames_trf(wavenumber, Y, anchors, workers=0, **kwargs)


def _fit_frames_trf_pooled(wavenumber, Y, anchors, workers, kwargs) -> list[FrameFit]:
    """Split the frames into ``workers`` contiguous chunks and fit them in a spawn
    pool. Spawn, not fork: JAX must not be forked after it has initialised. Each
    worker pays its JAX import once and finds the compiled graphs in the persistent
    cache (tcat_spectra._jax), so the fixed cost is a few seconds per process."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    Y = np.atleast_2d(np.asarray(Y, dtype=float))
    bounds = np.linspace(0, Y.shape[0], workers + 1).astype(int)
    jobs = [(np.asarray(wavenumber, dtype=float), Y[a:b], np.asarray(anchors, dtype=float), kwargs)
            for a, b in zip(bounds[:-1], bounds[1:]) if b > a]
    # A ProcessPoolExecutor raises BrokenProcessPool when a worker dies (a Pool.map
    # hangs), and spawn needs an importable main: a caller running from stdin or an
    # interactive kernel gets the in-process loop instead of a dead pool.
    import sys
    main = sys.modules.get("__main__")
    if getattr(main, "__file__", None) in (None, "<stdin>") or not str(getattr(main, "__file__", "")).endswith(".py"):
        return fit_frames_trf(wavenumber, Y, anchors, workers=0, **kwargs)
    ctx = mp.get_context("spawn")
    try:
        with ProcessPoolExecutor(max_workers=len(jobs), mp_context=ctx) as pool:
            parts = list(pool.map(_fit_chunk, jobs))
    except Exception:                          # a broken pool falls back to the serial loop, same result
        return fit_frames_trf(wavenumber, Y, anchors, workers=0, **kwargs)
    return [f for part in parts for f in part]


def _frame_result(u, fun, J_full, lo, hi, held, nfev, success, *, p, ne, n_g, n_b, gas, shape, area_fn, area_jac,
                  weighted, y_max, gas_integral) -> FrameFit:
    """Everything a fitter reports about one frame, from its optimum and Jacobian.
    Shared by the per-frame TRF loop and the batched solver, so the two can only
    differ in the optimum they reach, never in what they say about it."""
    from ._jax import jnp

    g = J_full.T @ fun
    # Relative to the box: a reflective step lands within ~1e-8 of a bound it is
    # pressing on, never on it exactly.
    tol = 1e-6 * np.where(np.isfinite(hi - lo), hi - lo, 1.0)
    at_lo = u <= lo + tol
    at_hi = u >= hi - tol
    at_lo |= held                                          # a held column is refused like a bound
    # Projected gradient: on a bound, only the component pointing into the box counts.
    proj = np.where(at_lo, np.minimum(g, 0.0), np.where(at_hi, np.maximum(g, 0.0), g))
    proj[held] = 0.0
    gnorm = float(np.linalg.norm(proj))
    h = u[p:2 * p]
    areas = np.asarray(area_fn(jnp.asarray(u)))
    area_sigma = chi2 = None
    if weighted:
        # Linearised conditional covariance on the FREE columns of the whitened
        # Jacobian; a refused column (on a bound) contributes no variance.
        # Free = not on a bound AND not a column of an inert band: a switched-off
        # band's centre and width move nothing, so their columns are zero to
        # rounding and inv(J^T J) through them is not large, it is garbage
        # (found by a synthetic test whose linearised sigma came out
        # 4x the profile's because of exactly this).
        inert_h = h <= 1e-6 * y_max
        free = ~(at_lo | at_hi)
        free[: 3 * p] &= ~np.concatenate([inert_h, inert_h, inert_h])
        J = J_full[:, free]
        cov = np.zeros((len(u), len(u)))
        try:
            cov_f = np.linalg.inv(J.T @ J)
            cov[np.ix_(free, free)] = cov_f
        except np.linalg.LinAlgError:
            cov[:] = np.nan
        dA = np.asarray(area_jac(jnp.asarray(u)))                       # (p, len(u))
        area_sigma = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", dA, cov, dA), 0.0))
        chi2 = float(np.sum(fun ** 2))
    off_g = 3 * p + ne
    gas_vec = u[off_g:off_g + n_g].copy() if n_g else None
    gas_areas = None
    if n_g:
        Ts, ws = gas.temperatures(gas_vec), gas.widths(gas_vec)
        gas_areas = np.array([gas_vec[i] * gas_integral(s, Ts[i], ws[i]) for i, s in enumerate(gas.species)])
    return FrameFit(u[: 3 * p].copy(), areas, np.asarray(fun), bool(success), gnorm, (at_lo | at_hi)[: 3 * p], int(nfev),
                    baseline_coefficients=(u[off_g + n_g:].copy() if n_b else None), y_max=y_max,
                    gas=gas_vec, gas_areas=gas_areas, area_sigma=area_sigma, chi2=chi2,
                    u=u.copy(), at_bound_full=(at_lo | at_hi), gas_templates=gas,
                    shape_params=u[3 * p:3 * p + ne].copy(), shape=shape)


def fit_frames_batched(wavenumber, Y, anchors, *, eta=0.5, centre_drift=0.25, fwhm_ceiling=2.0, fwhm_floor=1.0,
                       centre_bounds=None, fwhm_bounds=None, basis=None, gas=None, sigma=None, rho=0.0,
                       shape=None, max_iter=300, ftol=1e-10, xtol=1e-10, gtol=1e-8, chunk=256,
                       height_cap=None) -> list[FrameFit]:
    """Every frame at once: a projected Levenberg-Marquardt in the fitter's scaled
    variables, vmapped over frames. Solver name ``lm-jax-batched``.

    The per-frame TRF loop spends its time in Python and scipy around a small
    dense problem (measured: more than half of a band fit's wall time);
    the frames are independent and identical in shape, so one compiled kernel over
    a chunk of them is the natural form. The step is Levenberg-Marquardt on the
    free variables with the box handled by projection: a variable on a bound whose
    gradient points outward is frozen for that step, the step is clipped to the
    box, and it is accepted only if the cost falls (damping down by 3) or rejected
    (damping up by 4). Termination on relative cost change under ``ftol``, a
    projected gradient under ``gtol`` in scaled units, or ``max_iter``. Same box,
    same scaling, same result assembly as ``fit_frames_trf``; the two are different
    computations by construction.

    MEASURED on a full transient run (bands plus gas templates): not faster than
    the TRF loop once its termination rule was made sound, and it lands on a
    different local optimum on a sizeable minority of frames (chi-square both
    above and below TRF's) -- the per-frame problem is multimodal and the two
    paths diverge. Kept, tested on a
    synthetic spectrum, and NOT exposed as a tool solver; the speed-up that keeps
    the optimum is the process pool in ``fit_frames_trf``.
    """
    from ._jax import jax, jnp
    from .lineshape import DEFAULT_SHAPE

    shape = shape or DEFAULT_SHAPE
    wavenumber = np.asarray(wavenumber, dtype=float)
    Y = np.atleast_2d(np.asarray(Y, dtype=float))
    anchors_np = np.asarray(anchors, dtype=float)
    p = len(anchors_np)
    ne = shape.n_extra(p)
    n_b = 0 if basis is None else int(np.asarray(basis).shape[1])
    n_g = 0 if gas is None else gas.n_params
    c_lo, c_hi, w_lo, w_hi, d = band_boxes(anchors_np, centre_drift, fwhm_ceiling, fwhm_floor, centre_bounds, fwhm_bounds)
    residual, jacobian, _ = _objective_parts(wavenumber, anchors_np, eta, basis, gas, sigma, rho, shape=shape)
    area_fn = jax.jit(lambda uu: shape.areas(uu[: 3 * p], uu[3 * p:3 * p + ne], eta))
    area_jac = jax.jit(jax.jacfwd(area_fn))
    if n_g:
        from .gas import envelope
        wn_sorted = np.sort(wavenumber)
        trap = getattr(np, "trapezoid", None) or np.trapz

        def gas_integral(s, T, w):
            return float(trap(np.asarray(envelope(wn_sorted, s, T=T, width=w)), wn_sorted))
    else:
        gas_integral = None

    F = Y.shape[0]
    y_max = np.maximum(Y.max(axis=1), 1e-12)
    boxes = [packed_box(c_lo, c_hi, w_lo, w_hi, d, float(y_max[i]), gas, n_b, shape, height_cap) for i in range(F)]
    LO = np.stack([b[0] for b in boxes]); HI = np.stack([b[1] for b in boxes]); XS = np.stack([b[2] for b in boxes])
    U0 = np.stack([np.concatenate([initial_theta(wavenumber, Y[i], anchors_np), shape.extra_start(p, eta),
                                   gas.start(float(y_max[i])) if n_g else np.zeros(0), np.zeros(n_b)]) for i in range(F)])
    m = U0.shape[1]
    span = np.where(np.isfinite(HI - LO), HI - LO, 1.0)
    U0 = np.clip(U0, LO + 1e-9 * span, HI - 1e-9 * span)
    lo_fin = np.where(np.isfinite(LO), LO, -1e300); hi_fin = np.where(np.isfinite(HI), HI, 1e300)

    def cost(u, y):
        r = residual(u, y)
        return 0.5 * jnp.sum(r * r)

    def one(u0, y, lo, hi, xs):
        tol = 1e-6 * jnp.where(jnp.isfinite(hi - lo), hi - lo, 1.0)

        def body(state):
            u, mu, c, it, done = state
            r = residual(u, y)
            J = jacobian(u, y) * xs[None, :]                       # scaled columns
            g = J.T @ r
            frozen = ((u <= lo + tol) & (g > 0)) | ((u >= hi - tol) & (g < 0))
            Jf = jnp.where(frozen[None, :], 0.0, J)
            A = Jf.T @ Jf
            diag = jnp.where(frozen, 1.0, jnp.maximum(jnp.diag(A), 1e-12))
            A = A + jnp.diag(mu * diag) + jnp.diag(jnp.where(frozen, 1.0, 0.0))
            gf = jnp.where(frozen, 0.0, g)
            dz = -jnp.linalg.solve(A, gf)
            u_try = jnp.clip(u + dz * xs, lo, hi)
            c_try = cost(u_try, y)
            accept = c_try < c
            u_new = jnp.where(accept, u_try, u)
            mu_new = jnp.where(accept, jnp.maximum(mu / 3.0, 1e-15), mu * 4.0)
            c_new = jnp.where(accept, c_try, c)
            gproj = jnp.where(frozen, 0.0, g)
            # A small gain means convergence only when the step was a near-Gauss-Newton
            # one (small damping) -- a heavily damped step gains little because it is
            # short, not because the optimum is near. Measured before this rule: a
            # sizeable minority of frames stopped with chi-square well above TRF's.
            step_scaled = jnp.linalg.norm(jnp.where(frozen, 0.0, dz))
            small_gain = accept & (mu <= 1e-2) & ((c - c_try) <= ftol * jnp.maximum(c, 1e-300))
            small_step = accept & (mu <= 1e-2) & (step_scaled <= xtol * (jnp.linalg.norm(u / xs) + xtol))
            done_new = small_gain | small_step | (jnp.linalg.norm(gproj) < gtol * jnp.maximum(jnp.sqrt(2 * c), 1e-300)) | (mu_new > 1e12)
            return u_new, mu_new, c_new, it + 1, done_new

        def cond(state):
            u, mu, c, it, done = state
            return (~done) & (it < max_iter)

        c0 = cost(u0, y)
        u, mu, c, it, done = jax.lax.while_loop(cond, body, (u0, 1e-3, c0, 0, False))
        r = residual(u, y)
        J = jacobian(u, y)
        return u, r, J, it, done

    solve = jax.jit(jax.vmap(one))
    out = []
    for s0 in range(0, F, chunk):
        sl = slice(s0, min(s0 + chunk, F))
        Us, Rs, Js, its, dones = solve(jnp.asarray(U0[sl]), jnp.asarray(Y[sl]), jnp.asarray(lo_fin[sl]),
                                       jnp.asarray(hi_fin[sl]), jnp.asarray(XS[sl]))
        Us, Rs, Js, its, dones = map(np.asarray, (Us, Rs, Js, its, dones))
        for k in range(Us.shape[0]):
            i = s0 + k
            out.append(_frame_result(Us[k], Rs[k], Js[k], LO[i], HI[i], np.zeros(m, bool), int(its[k]), bool(dones[k]),
                                     p=p, ne=ne, n_g=n_g, n_b=n_b, gas=gas, shape=shape, area_fn=area_fn,
                                     area_jac=area_jac, weighted=sigma is not None, y_max=float(y_max[i]),
                                     gas_integral=gas_integral))
    return out
