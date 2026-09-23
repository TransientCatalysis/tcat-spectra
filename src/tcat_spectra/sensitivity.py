"""How much does each assumption move each area? Implicit-function-theorem sensitivities.

The band fit returns theta*(phi): the optimum depends on everything that was
held fixed while fitting -- the reference spectrum I0, the raw frame, the
baseline's hyperparameters, the line-shape mixing eta, the bound multipliers.
Call that nuisance vector phi. At an optimum in the unconstrained variable z,

    g(z, phi) = d L / d z = 0,       so       dz*/dphi = - H_zz^{-1}  dg/dphi

and areas(theta(z*), eta) follow by the chain rule. One Hessian and one
mixed-derivative block per frame, both exact by automatic differentiation --
against thousands of refits for a finite-difference table. This is the
data-side nuisance column that ``tcat_coox/marginalize.py`` currently obtains
by finite differences through the MS calibration chain; here it is analytic.

Two rules carried over from the kinetics stack, because they were paid for
there (fragile 16, 23, 42):

* A tangent is VERIFIED against a finite-difference refit before it is
  reported (``audit``): the AD number is trusted only where re-solving at a
  perturbed phi agrees with it. The report carries ``jacobian_source``.
* A parameter ON a bound, or belonging to a band the fit switched off, is
  REFUSED (excluded from the solve) rather than pseudo-inverted into a
  plausible number. Note what refusing means: the IFT then reports ZERO
  motion for that parameter, and that is wrong whenever the bound itself
  depends on phi -- a height pinned at the frame maximum moves with the
  frame's gain. The audit is what catches it: the FD refit disagrees and the
  verdict becomes ``fd``, labelled. Measured on the synthetic fixture
  2026-09-22: a height at ``y_max`` gave a 16 % gap; the same problem with the
  bound inactive verified to 1e-7.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Sensitivity:
    d_area_d_phi: dict            # name -> (p, size_of_phi_component) array
    at_bound: np.ndarray          # (3p,) bool -- columns refused in the IFT solve
    hessian_condition: float
    jacobian_source: str          # "verified" | "unverified" | "fd"
    audit: dict | None = None     # name -> {"ad": ..., "fd": ..., "rel_gap": ...}


def ift_area_jacobian(objective, areas_fn, z_star, phi: dict, *, at_bound=None):
    """d areas / d phi at the optimum ``z_star`` of ``objective(z, phi)``.

    ``objective(z, phi) -> scalar`` and ``areas_fn(z, phi) -> (p,)`` are pure JAX
    functions; ``phi`` is a dict of arrays. Columns of ``z`` flagged ``at_bound``
    are held fixed (removed from the linear solve) -- a parameter the optimiser
    pinned is not a parameter the data moved.
    """
    from ._jax import jax, jnp

    z_star = jnp.asarray(z_star)
    n = z_star.shape[0]
    free = np.ones(n, bool) if at_bound is None else ~np.asarray(at_bound, bool)
    free_idx = jnp.asarray(np.flatnonzero(free))

    H = jax.hessian(objective, argnums=0)(z_star, phi)
    Hf = H[jnp.ix_(free_idx, free_idx)]
    cond = float(jnp.linalg.cond(Hf)) if Hf.size else float("nan")

    dA_dz = jax.jacfwd(areas_fn, argnums=0)(z_star, phi)          # (p, n)
    out = {}
    for name in phi:
        def g_of_phi(v, name=name):
            return jax.grad(objective, argnums=0)(z_star, {**phi, name: v})

        dg_dphi = jax.jacfwd(g_of_phi)(phi[name])                    # (n, *shape)
        shp = dg_dphi.shape[1:]
        dg = dg_dphi.reshape(n, -1)[free_idx]                        # (n_free, m)
        dz = -jnp.linalg.solve(Hf, dg)                                # (n_free, m)
        dz_full = jnp.zeros((n, dz.shape[1])).at[free_idx].set(dz)
        implicit = dA_dz @ dz_full                                    # (p, m)

        def a_of_phi(v, name=name):
            return areas_fn(z_star, {**phi, name: v})

        explicit = jax.jacfwd(a_of_phi)(phi[name]).reshape(dA_dz.shape[0], -1)
        out[name] = np.asarray((implicit + explicit).reshape((dA_dz.shape[0],) + shp))
    return out, cond


def fd_refit_check(refit, areas_at, phi: dict, names, *, rel_step=1e-3, abs_step=1e-6):
    """Central finite differences of the FULL refit for a few scalar phi components.

    ``refit(phi) -> areas (p,)`` re-solves the frame. Used to verify the IFT
    number on the components a user is most likely to quote (eta, a baseline
    hyperparameter). Returns name -> (p,) FD column. Only scalar components.
    """
    out = {}
    for name in names:
        v = float(np.asarray(phi[name]))
        h = max(abs(v) * rel_step, abs_step)
        up = refit({**phi, name: np.asarray(v + h)})
        dn = refit({**phi, name: np.asarray(v - h)})
        out[name] = (np.asarray(up) - np.asarray(dn)) / (2 * h)
    return out


def verdict(ad: dict, fd: dict, *, tol=0.05, inert: dict | None = None):
    """Per-component agreement. A gap under ``tol`` (relative to the larger
    magnitude, floored) verifies the tangent; otherwise the FD column is what
    gets reported, labelled.

    ``inert[name]`` is a boolean mask of bands the fit switched off on that frame.
    They are left out of the gap: an inert band has no tangent (its columns are
    refused, so the IFT reports zero), while a finite-difference REFIT is free to
    leave the bound and land somewhere else -- a discontinuity, not a derivative.
    Measured 2026-09-23: a split fit's audit read a relative gap of 1.0 on one frame
    entirely from a band whose area was 0.0000 +- 0.0007. The per-band gaps are
    kept in the record so the excluded band is visible."""
    audit = {}
    ok = True
    for name, col in fd.items():
        a = np.asarray(ad[name]).reshape(-1)
        f = np.asarray(col).reshape(-1)
        live = np.ones(a.shape, bool) if not inert or name not in inert else ~np.asarray(inert[name], bool).reshape(-1)
        scale = max(np.max(np.abs(a[live])) if live.any() else 0.0, np.max(np.abs(f[live])) if live.any() else 0.0, 1e-12)
        per_band = np.abs(a - f) / scale
        gap = float(np.max(per_band[live])) if live.any() else 0.0
        audit[name] = {"ad": a.tolist(), "fd": f.tolist(), "rel_gap": gap, "per_band_gap": per_band.tolist(),
                       "inert_excluded": [int(i) for i in np.flatnonzero(~live)]}
        ok = ok and gap <= tol
    return ("verified" if ok else "fd"), audit


def batched_area_sensitivities(wavenumber, Y, thetas, free_masks, *, eta, chunk=128, gas=None,
                               sigma=None, rho=0.0, basis=None, shape=None):
    """``d areas / d eta`` and ``d areas / d y`` for every frame, by the IFT, in chunks.

    ``Y`` ``(F, n)`` are the frames as FITTED (after a separate baseline, if any);
    ``thetas`` ``(F, m)`` their optima in the fitter's full packing
    ``[bands (3p), gas (gas.n_params), baseline coefficients]``; ``free_masks`` ``(F, m)`` True
    where a column may move. The objective is the fitter's own: the same model
    (bands, gas templates, joint baseline) and the same AR(1) whitening, so the
    stationarity condition being differentiated is the one the optimum satisfies.
    Same shapes for every frame, so the Hessian solve is masked rather than sliced --
    refused rows and columns are replaced by the identity and their right-hand sides
    zeroed, which is the free-block solve without a ragged batch -- and each chunk
    is one ``jax.jit`` of a ``jax.vmap``.

    The data-side block is analytic, not differentiated: for a least-squares
    objective in whitened residuals L = 1/2 |W (m(theta) - y)|^2 the gradient is
    g = (WJ)^T W (m - y), so dg/dy = -(WJ)^T W exactly, with J = dm/dtheta.

    Returns ``d_eta`` ``(F, p)``, ``d_y`` ``(F, p, n)`` and the masked Hessian's
    condition number per frame.
    """
    from ._jax import jax, jnp
    from .bandfit import _model_from_u, whitener
    from .lineshape import DEFAULT_SHAPE

    shape = shape or DEFAULT_SHAPE

    wn = jnp.asarray(wavenumber, dtype=jnp.float64)
    Y = np.asarray(Y, dtype=np.float64)
    thetas = np.asarray(thetas, dtype=np.float64)
    free_masks = np.asarray(free_masks, dtype=bool)
    F = Y.shape[0]
    n_b = 0 if basis is None else int(np.asarray(basis).shape[1])
    basis_j = None if basis is None else jnp.asarray(basis, dtype=jnp.float64)
    n_g = 0 if gas is None else gas.n_params
    per_band = 3 + shape.n_extra(1)                        # columns per band in the packing
    p = (thetas.shape[1] - n_g - n_b) // per_band
    ne = shape.n_extra(p)
    white = whitener(sigma, float(rho)) if sigma is not None else (lambda r: r)
    Wmat = jnp.asarray(jax.jacfwd(white)(jnp.zeros(Y.shape[1]))) if sigma is not None else None

    def model(u, e):
        return _model_from_u(wn, u, p, e, basis_j, gas, n_b, shape)

    def objective(u, y, e):
        return 0.5 * jnp.sum(white(model(u, e) - y) ** 2)

    def areas(u, e):
        # Under free-eta the fixed eta enters nothing, so d(area)/d(eta) is exactly zero
        # there -- the mixing is a fitted parameter and its uncertainty is in the
        # conditional covariance instead. No special case needed: AD reports it.
        return shape.areas(u[: 3 * p], u[3 * p:3 * p + ne], e)

    def one(u, y, m):
        e = jnp.asarray(eta, dtype=jnp.float64)
        H = jax.hessian(objective, argnums=0)(u, y, e)
        M = jnp.outer(m, m)
        Hm = jnp.where(M, H, 0.0) + jnp.diag(jnp.where(m, 0.0, 1.0))
        J = jax.jacfwd(model, argnums=0)(u, e)                     # (n, m)
        WJ = J if Wmat is None else Wmat @ J
        dg_dy = -(WJ.T @ (Wmat if Wmat is not None else jnp.eye(J.shape[0])))   # (m, n), exact
        dg_de = jax.jacfwd(lambda ee: jax.grad(objective, argnums=0)(u, y, ee))(e)
        dth_dy = -jnp.linalg.solve(Hm, jnp.where(m[:, None], dg_dy, 0.0))
        dth_de = -jnp.linalg.solve(Hm, jnp.where(m, dg_de, 0.0))
        dA_dth = jax.jacfwd(areas, argnums=0)(u, e)
        dA_de_explicit = jax.jacfwd(areas, argnums=1)(u, e)
        return dA_dth @ dth_de + dA_de_explicit, dA_dth @ dth_dy, jnp.linalg.cond(Hm)

    batched = jax.jit(jax.vmap(one))
    d_eta = np.empty((F, p)); d_y = np.empty((F, p, Y.shape[1])); cond = np.empty(F)
    for s in range(0, F, chunk):
        sl = slice(s, min(s + chunk, F))
        a, b, c = batched(jnp.asarray(thetas[sl]), jnp.asarray(Y[sl]), jnp.asarray(free_masks[sl]))
        d_eta[sl], d_y[sl], cond[sl] = np.asarray(a), np.asarray(b), np.asarray(c)
    return d_eta, d_y, cond


def batched_asls_chain(A, d_y, *, lam, p, n_iter, chunk=64):
    """Chain rule through an AsLS baseline for every frame at once.

    The fit saw ``y = A - asls(A)``. Given ``d_y[f] = d areas / d y`` for frame
    ``f`` (``(F, p, n)``), this returns ``d areas / d A`` (``(F, p, n)``) and the
    derivatives of the areas with respect to the baseline's two hyperparameters
    (``(F, p)`` each). One vjp per area row and two jvps per frame, exactly as
    the per-frame loop it replaces -- but under one ``jax.jit`` of a ``jax.vmap``,
    chunked because AsLS carries a dense ``n x n`` Cholesky per iteration and
    ``F x n x n`` doubles for the whole run would not fit. Measured 2026-09-22 on
    100 frames of the 2054 export: 0.33 s/frame as a Python loop; the batched
    form reproduces it to 1e-10 absolute (see the caller's test).
    """
    from ._jax import jax, jnp
    from .baseline import asls

    A = np.asarray(A, dtype=np.float64)
    d_y = np.asarray(d_y, dtype=np.float64)
    F = A.shape[0]
    lam_j = jnp.asarray(float(lam), dtype=jnp.float64)
    p_j = jnp.asarray(float(p), dtype=jnp.float64)
    it = int(n_iter)

    def corrected(a, l, q):
        return a - asls(a, l, q, it)

    def one(a, rows):
        _, vjp = jax.vjp(lambda v: corrected(v, lam_j, p_j), a)
        d_a = jax.vmap(lambda row: vjp(row)[0])(rows)                       # (p, n)
        _, dl = jax.jvp(lambda l: corrected(a, l, p_j), (lam_j,), (jnp.asarray(1.0),))
        _, dq = jax.jvp(lambda q: corrected(a, lam_j, q), (p_j,), (jnp.asarray(1.0),))
        return d_a, rows @ dl, rows @ dq

    batched = jax.jit(jax.vmap(one))
    d_A = np.empty_like(d_y)
    d_lam = np.empty(d_y.shape[:2])
    d_p = np.empty(d_y.shape[:2])
    for s in range(0, F, chunk):
        sl = slice(s, min(s + chunk, F))
        a, b, c = batched(jnp.asarray(A[sl]), jnp.asarray(d_y[sl]))
        d_A[sl], d_lam[sl], d_p[sl] = np.asarray(a), np.asarray(b), np.asarray(c)
    return d_A, d_lam, d_p
