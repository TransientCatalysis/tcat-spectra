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


def verdict(ad: dict, fd: dict, *, tol=0.05):
    """Per-component agreement. A gap under ``tol`` (relative to the larger
    magnitude, floored) verifies the tangent; otherwise the FD column is what
    gets reported, labelled."""
    audit = {}
    ok = True
    for name, col in fd.items():
        a = np.asarray(ad[name]).reshape(-1)
        f = np.asarray(col).reshape(-1)
        scale = max(np.max(np.abs(a)), np.max(np.abs(f)), 1e-12)
        gap = float(np.max(np.abs(a - f)) / scale)
        audit[name] = {"ad": a.tolist(), "fd": f.tolist(), "rel_gap": gap}
        ok = ok and gap <= tol
    return ("verified" if ok else "fd"), audit


def batched_area_sensitivities(wavenumber, Y, thetas, free_masks, *, eta, extra=None):
    """``d areas / d eta`` and ``d areas / d y`` for every frame at once, by the IFT.

    ``Y`` ``(F, n)`` are the frames as FITTED (after the baseline, if any);
    ``thetas`` ``(F, 3p)`` their optima; ``free_masks`` ``(F, 3p)`` True where a
    column may move (``~FrameFit.refused_columns()``). Same shapes for every
    frame, so the Hessian solve is masked rather than sliced -- refused rows and
    columns are replaced by the identity and their right-hand sides zeroed,
    which is the free-block solve without a ragged batch -- and the whole thing
    is one ``jax.jit`` of a ``jax.vmap``.

    Returns ``d_eta`` ``(F, p)``, ``d_y`` ``(F, p, n)`` and the masked Hessian's
    condition number per frame. Sensitivity to anything upstream of ``y`` (the
    reference spectrum, a baseline's hyperparameters) follows by the chain rule
    from ``d_y``, which is why it is the one Jacobian worth carrying.
    """
    from ._jax import jax, jnp
    from .lineshape import band_areas, profiles

    wn = jnp.asarray(wavenumber, dtype=jnp.float64)
    Y = jnp.asarray(Y, dtype=jnp.float64)
    thetas = jnp.asarray(thetas, dtype=jnp.float64)
    free = jnp.asarray(free_masks, dtype=bool)
    p = thetas.shape[1] // 3

    def objective(theta, y, e):
        return 0.5 * jnp.sum((profiles(wn, theta, e).sum(1) - y) ** 2)

    def areas(theta, e):
        return band_areas(theta[p:2 * p], theta[2 * p:], e)

    def one(theta, y, m):
        e = jnp.asarray(eta, dtype=jnp.float64)
        H = jax.hessian(objective, argnums=0)(theta, y, e)
        M = jnp.outer(m, m)
        Hm = jnp.where(M, H, 0.0) + jnp.diag(jnp.where(m, 0.0, 1.0))
        g = lambda th, yy, ee: jax.grad(objective, argnums=0)(th, yy, ee)
        dg_dy = jax.jacfwd(g, argnums=1)(theta, y, e)             # (3p, n)
        dg_de = jax.jacfwd(g, argnums=2)(theta, y, e)             # (3p,)
        dth_dy = -jnp.linalg.solve(Hm, jnp.where(m[:, None], dg_dy, 0.0))
        dth_de = -jnp.linalg.solve(Hm, jnp.where(m, dg_de, 0.0))
        dA_dth = jax.jacfwd(areas, argnums=0)(theta, e)           # (p, 3p)
        dA_de_explicit = jax.jacfwd(areas, argnums=1)(theta, e)   # (p,)
        d_y = dA_dth @ dth_dy                                     # (p, n)
        d_eta = dA_dth @ dth_de + dA_de_explicit                  # (p,)
        cond = jnp.linalg.cond(Hm)
        return d_eta, d_y, cond

    d_eta, d_y, cond = jax.jit(jax.vmap(one))(thetas, Y, free)
    return np.asarray(d_eta), np.asarray(d_y), np.asarray(cond)
