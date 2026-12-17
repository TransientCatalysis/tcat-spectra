"""Time-coupled band fitting: every frame at once, with a smoothness penalty on the
parameter trajectories.

The per-frame fit estimates each frame's parameters from that frame alone, so a
band's area trace carries the frame-to-frame scatter of independent estimates.
Global analysis and MCR start from the other end -- one model over the whole
matrix -- and the smoothness prior is the mildest coupling between the two: the
objective is the sum of every frame's whitened residual plus
lambda * sum_t |(u_{t+1} - 2 u_t + u_{t-1}) / x_scale|^2, a second-difference
(Whittaker) penalty in the fitter's own parameter scales. lambda is HASHED where a
tool exposes it; lambda = 0 is the per-frame fit exactly.

The system is block-tridiagonal: each frame's Jacobian is the per-frame one (the
same JIT-compiled function, vmapped in chunks) and the penalty adds a banded
operator, so scipy's trust-region-reflective solver with an LSMR inner solve
handles 2000 frames x 16 parameters as one bounded problem.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bandfit import FrameFit, _objective_parts, band_boxes, packed_box
from .lineshape import DEFAULT_SHAPE


@dataclass
class CoupledFit:
    fits: list[FrameFit]        # one per frame, the coupled optimum; area_sigma copied from the warm start (uncoupled, conservative)
    smoothness: float
    chi2_data: float            # sum over frames of the whitened residual sum of squares
    penalty: float              # lambda * sum of squared scaled second differences
    chi2_data_start: float      # the same sum at the warm start (the per-frame optimum)
    nfev: int
    converged: bool
    roughness_start: np.ndarray  # per band: rms second difference of the area trace at the start
    roughness: np.ndarray        # ... and at the coupled optimum


def fit_frames_coupled(wavenumber, Y, anchors, warm, *, smoothness, eta=0.5, centre_drift=0.25, fwhm_ceiling=2.0,
                       fwhm_floor=1.0, centre_bounds=None, fwhm_bounds=None, basis=None, gas=None, sigma=None,
                       rho=0.0, max_nfev=60, chunk=128, ftol=1e-8, xtol=1e-8, gtol=1e-8, shape=None,
                       height_cap=None) -> CoupledFit:
    # gtol is accepted for signature compatibility; termination is on the objective's gain
    # and the projected step (a banded Gauss-Newton has no separate gradient test).
    """Refit every frame jointly from the per-frame optima ``warm`` (list of FrameFit)."""
    from ._jax import jax, jnp

    shape = shape or DEFAULT_SHAPE

    if smoothness <= 0:
        raise ValueError("smoothness must be > 0; the per-frame fit is lambda = 0")
    Y = np.asarray(Y, float)
    F, n = Y.shape
    anchors_np = np.asarray(anchors, float)
    p = len(anchors_np)
    n_b = 0 if basis is None else int(np.asarray(basis).shape[1])
    ne = shape.n_extra(p)
    residual, jacobian, free_idx = _objective_parts(wavenumber, anchors_np, eta, basis, gas, sigma, rho, shape=shape)
    m = len(free_idx)
    c_lo, c_hi, w_lo, w_hi, d = band_boxes(anchors_np, centre_drift, fwhm_ceiling, fwhm_floor, centre_bounds, fwhm_bounds)
    boxes = [packed_box(c_lo, c_hi, w_lo, w_hi, d, float(max(Y[i].max(), 1e-12)), gas, n_b, shape, height_cap)
             for i in range(F)]
    area_fn = jax.jit(lambda uu: shape.areas(uu[: 3 * p], uu[3 * p:3 * p + ne], eta))
    LO = np.concatenate([b[0] for b in boxes]); HI = np.concatenate([b[1] for b in boxes])
    XS = np.concatenate([b[2] for b in boxes])
    U0 = np.concatenate([np.asarray(f.u, float) for f in warm])
    eps = 1e-9 * np.where(np.isfinite(HI - LO), HI - LO, 1.0)
    U0 = np.clip(U0, LO + eps, HI - eps)

    # ---- the penalty operator: second differences along time, per parameter, in the
    # fitter's scales. P is ((F-2) m) x (F m); the normal matrix J^T J + P^T P is banded
    # with upper bandwidth 2m (a frame's own block plus the +-2-frame coupling of P).
    from scipy.sparse import csr_matrix
    from scipy.linalg import solveh_banded

    sq = np.sqrt(smoothness)
    rows, cols, vals = [], [], []
    r = 0
    for t in range(1, F - 1):
        for k in range(m):
            for dt, coef in ((-1, 1.0), (0, -2.0), (1, 1.0)):
                rows.append(r); cols.append((t + dt) * m + k); vals.append(sq * coef / XS[t * m + k])
            r += 1
    P = csr_matrix((vals, (rows, cols)), shape=(r, F * m))
    PtP = (P.T @ P).tocoo()
    bw = 2 * m                                                  # upper bandwidth
    N = F * m
    pen_band = np.zeros((bw + 1, N))
    for i, j, v in zip(PtP.row, PtP.col, PtP.data):
        if i <= j:
            pen_band[bw + i - j, j] += v

    res_v = jax.jit(jax.vmap(residual, in_axes=(0, 0)))
    jac_v = jax.jit(jax.vmap(jacobian, in_axes=(0, 0)))
    Yj = jnp.asarray(Y)

    def frame_parts(U):
        """Residuals (F, n), Jacobians (F, n, m) for every frame, in chunks."""
        R = np.empty((F, Y.shape[1])); J = np.empty((F, Y.shape[1], m))
        for i in range(0, F, chunk):
            sl = slice(i, min(i + chunk, F))
            R[sl] = np.asarray(res_v(jnp.asarray(U[sl]), Yj[sl]))
            J[sl] = np.asarray(jac_v(jnp.asarray(U[sl]), Yj[sl]))
        return R, J

    def objective(Uflat):
        R = np.concatenate([np.asarray(res_v(jnp.asarray(Uflat.reshape(F, m)[i:i + chunk]), Yj[i:i + chunk])).ravel()
                            for i in range(0, F, chunk)])
        return 0.5 * float(R @ R) + 0.5 * float(np.sum((P @ Uflat) ** 2)), float(R @ R)

    # ---- projected Gauss-Newton with a banded Cholesky solve. The generic TRF + LSMR
    # route measured minutes on a full transient run and stopped unconverged; the
    # normal equations of this problem are block-tridiagonal in frames and solve in
    # milliseconds, so each iteration costs one pass of per-frame Jacobians.
    Uflat = U0.copy()
    tol_b = 1e-6 * np.where(np.isfinite(HI - LO), HI - LO, 1.0)
    phi, chi2_now = objective(Uflat)
    converged = False
    nfev = 0
    for it in range(max_nfev):
        R, J = frame_parts(Uflat.reshape(F, m))
        nfev += 1
        g_data = np.einsum("fnm,fn->fm", J, R).ravel()
        g = g_data + P.T @ (P @ Uflat)
        frozen = ((Uflat <= LO + tol_b) & (g > 0)) | ((Uflat >= HI - tol_b) & (g < 0))
        # banded normal matrix: per-frame J^T J blocks on offsets 0..m-1, plus the penalty
        G = np.einsum("fnm,fnk->fmk", J, J)                     # (F, m, m)
        band = pen_band.copy()
        for off in range(m):
            # entries H[i, i+off] within a frame: i = f*m + k, j = i + off, k + off < m
            for k in range(m - off):
                band[bw - off, np.arange(F) * m + k + off] += G[:, k, k + off]
        # freeze active-bound variables: identity row/column, zero right-hand side
        if frozen.any():
            idx = np.flatnonzero(frozen)
            for off in range(0, bw + 1):
                # zero the couplings of frozen columns (upper storage: band[bw-off, j] = H[j-off, j])
                jj = idx[idx - off >= 0]
                band[bw - off, jj] = 0.0
                ii = idx[idx + off < N]
                band[bw - off, ii + off] = 0.0
            band[bw, idx] = 1.0
        rhs = -np.where(frozen, 0.0, g)
        band[bw] += 1e-12 * np.maximum(band[bw], 1.0)          # a hair of ridge against exact singularity
        try:
            delta = solveh_banded(band, rhs, lower=False)
        except np.linalg.LinAlgError:
            band[bw] += 1e-6 * np.maximum(band[bw], 1.0)
            delta = solveh_banded(band, rhs, lower=False)
        delta[frozen] = 0.0
        # backtracking on the full objective, projected onto the box
        alpha = 1.0
        accepted = False
        for _ in range(12):
            U_try = np.clip(Uflat + alpha * delta, LO, HI)
            phi_try, chi2_try = objective(U_try)
            if phi_try < phi:
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            converged = True                                    # no descent along the GN direction: at a stationary point of the box problem
            break
        gain = phi - phi_try
        Uflat, phi, chi2_now = U_try, phi_try, chi2_try
        if gain <= ftol * max(phi, 1e-300) or np.max(np.abs(alpha * delta) / np.maximum(XS, 1e-300)) <= xtol:
            converged = True
            break
    R, J = frame_parts(Uflat.reshape(F, m))

    class _Res:                                                 # what the result assembly below reads
        pass
    res = _Res()
    res.x = Uflat
    res.fun = np.concatenate([R.ravel(), P @ Uflat])
    res.success = converged
    res.nfev = nfev
    U = res.x.reshape(F, m)
    r_data = res.fun[: F * n].reshape(F, n)
    chi2_data = float(np.sum(r_data ** 2))
    penalty = float(np.sum(res.fun[F * n:] ** 2))
    _, chi2_start = objective(U0)
    tol = 1e-6 * np.where(np.isfinite(HI - LO), HI - LO, 1.0)
    at_lo = (res.x <= LO + tol).reshape(F, m); at_hi = (res.x >= HI - tol).reshape(F, m)
    fits = []
    for i in range(F):
        u = U[i]
        w0 = warm[i]
        off_g = 3 * p + ne
        gas_vec = u[off_g:off_g + (gas.n_params if gas is not None else 0)].copy() if gas is not None else None
        gas_areas = None
        if gas is not None and w0.gas_areas is not None:
            # Rescale the warm start's integral (area per unit amplitude) by the new amplitude.
            per_amp = np.where(w0.gas[: gas.n] > 0, w0.gas_areas / np.maximum(w0.gas[: gas.n], 1e-300), 0.0)
            gas_areas = gas_vec[: gas.n] * per_amp
        fits.append(FrameFit(u[: 3 * p].copy(), np.asarray(area_fn(jnp.asarray(u))), r_data[i], bool(res.success), float("nan"),
                             (at_lo[i] | at_hi[i])[: 3 * p], int(res.nfev),
                             baseline_coefficients=(u[off_g + (gas.n_params if gas is not None else 0):].copy() if n_b else None),
                             y_max=w0.y_max, gas=gas_vec, gas_areas=gas_areas, area_sigma=w0.area_sigma,
                             chi2=float(np.sum(r_data[i] ** 2)), u=u.copy(), at_bound_full=(at_lo[i] | at_hi[i]),
                             gas_templates=gas, shape_params=u[3 * p:3 * p + ne].copy(), shape=shape))
    A0 = np.array([f.areas for f in warm]); A1 = np.array([f.areas for f in fits])
    rough = lambda A: np.sqrt(np.mean(np.diff(A, n=2, axis=0) ** 2, axis=0)) if F > 2 else np.zeros(p)
    return CoupledFit(fits, float(smoothness), chi2_data, penalty, chi2_start, int(res.nfev), bool(res.success),
                      rough(A0), rough(A1))
