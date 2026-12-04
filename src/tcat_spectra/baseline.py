"""Baselines: the modelling assumption between absorbance and a band model.

Beer-Lambert says A(nu) is zero where nothing absorbs. In a DRIFTS cell it is
not: scattering, source drift between reference and sample, thermal detector
changes and window fouling add a broad, smooth, slowly drifting offset, and
an offset under a band of width w adds w * offset to its area. So

    A_meas(nu) = sum_i A_i(nu)  +  b(nu)

and b has to be estimated from an ASSUMPTION about what separates it from the
bands. Three assumptions live here, each a hashed value of the ``baseline``
parameter on the tools that apply one, because they give different areas:

``rubberband``   Gunnar Sly's choice: the lower piecewise-linear envelope
                 (bands are positive and narrow, so between them the spectrum
                 returns to the baseline). Guarantees A - b >= 0. Independent
                 per frame; clamps the minimum to zero, so a broad band spanning
                 the window is partly eaten. The SUPPORT search is combinatorial
                 -- numpy, outside any differentiation -- and given the support
                 the baseline is a LINEAR map of the spectrum (``jnp.interp``),
                 so d(baseline)/d(spectrum) is exact almost everywhere and
                 d(baseline)/d(hyperparameters) does not exist. The report says
                 so rather than printing zeros.
``asls``         Eilers & Boelens asymmetric least squares: minimise
                 sum_i w_i (y_i - z_i)^2 + lambda * ||D2 z||^2 with w_i = p where
                 y_i > z_i and 1 - p elsewhere, iterated a FIXED number of times
                 so the result is a smooth function of (lambda, p) -- the
                 sensitivity Gunnar's caveats ask for. Does not clamp.
``joint-spline`` No separate step: a low-order B-spline baseline is fitted
                 WITH the bands (``bandfit`` takes the basis). Removes the
                 clamping artefact entirely; fully smooth. The basis is built
                 here.
``none``         Fit the absorbance as is.

Which one is right is not a library decision. The tools hash the choice and its
hyperparameters so two analyses under different baselines can never collide on
one artifact id: anything that affects an output must be hashed.
"""

from __future__ import annotations

import numpy as np

METHODS = ("none", "rubberband", "asls", "joint-spline")


# ----------------------------------------------------------------- rubberband

def rubberband_support(y: np.ndarray, max_iter: int = 100, tol: float = 0.0) -> np.ndarray:
    """Indices of the lower-envelope support points. Gunnar Sly's algorithm, verbatim.

    Start from the two endpoints; for each chord between consecutive support
    points, if the data dips more than ``tol`` below the chord, the deepest point
    joins the support; repeat until nothing new is snagged.
    """
    y = np.asarray(y, dtype=float)
    N = y.size
    support = [0, N - 1]
    for _ in range(max_iter):
        new = set(support)
        for i0, i1 in zip(support[:-1], support[1:]):
            denom = i1 - i0
            if denom <= 1:
                continue
            i = np.arange(i0 + 1, i1)
            t = (i - i0) / denom
            diff = y[i] - (y[i0] + t * (y[i1] - y[i0]))
            k = int(np.argmin(diff))
            if diff[k] < -tol:
                new.add(int(i[k]))
        new = sorted(new)
        if len(new) == len(support):
            break
        support = new
    return np.asarray(support, dtype=np.int64)


def rubberband(y: np.ndarray, max_iter: int = 100, tol: float = 0.0) -> np.ndarray:
    """The rubberband baseline of one spectrum; everywhere <= y. numpy."""
    y = np.asarray(y, dtype=float)
    support = rubberband_support(y, max_iter, tol)
    return np.interp(np.arange(y.size), support, y[support])


def rubberband_given_support(y, support):
    """The same baseline as a differentiable LINEAR map of ``y`` at a FIXED support.

    ``support`` comes from ``rubberband_support`` on the concrete spectrum and is
    held constant under differentiation -- the piecewise-linear structure means
    the derivative is exact wherever the support does not change, which is
    almost everywhere.
    """
    from ._jax import jnp

    y = jnp.asarray(y)
    support = jnp.asarray(support)
    return jnp.interp(jnp.arange(y.shape[0]), support, y[support])


# ----------------------------------------------------------------------- AsLS

def second_difference(n: int) -> np.ndarray:
    """The (n-2, n) second-difference operator D2."""
    D = np.zeros((n - 2, n))
    idx = np.arange(n - 2)
    D[idx, idx] = 1.0
    D[idx, idx + 1] = -2.0
    D[idx, idx + 2] = 1.0
    return D


def asls(y, lam: float = 1e5, p: float = 0.01, n_iter: int = 10):
    """Asymmetric least squares baseline (Eilers & Boelens 2005). Differentiable.

    A FIXED iteration count, so the output is a deterministic, differentiable
    function of ``(y, lam, p)``; ``n_iter`` is part of the hashed hyperparameter
    set because it changes the result. Dense Cholesky solves: at n ~ 800 that is
    cheap, and it stays inside JAX so the baseline is one more term in the
    chain the sensitivities walk.
    """
    from ._jax import jax, jnp

    y = jnp.asarray(y)
    n = y.shape[0]
    D = jnp.asarray(second_difference(n))
    penalty = lam * (D.T @ D)

    def body(_, z):
        w = jnp.where(y > z, p, 1.0 - p)
        A = jnp.diag(w) + penalty
        c, lower = jax.scipy.linalg.cho_factor(A)

        # The PRIMAL is exactly cho_solve(A, w*y). Routing it through
        # custom_linear_solve changes only how DERIVATIVES are taken: JAX then
        # differentiates the linear map (matvec, which closes over w and lam)
        # and re-uses the factor for the solves, instead of differentiating
        # through the Cholesky factorisation itself -- an O(n^3) cost per
        # cotangent row that dominated the per-frame sensitivity loop (measured:
        # the batched form with this change is an order of magnitude faster
        # and agrees with the old one to 1e-10).
        def matvec(v):
            return w * v + penalty @ v

        def solve(_matvec, b):
            return jax.scipy.linalg.cho_solve((c, lower), b)

        return jax.lax.custom_linear_solve(matvec, w * y, solve, symmetric=True)

    z0 = jnp.asarray(y)
    return jax.lax.fori_loop(0, n_iter, body, z0)


# ----------------------------------------------------------------- B-splines

def bspline_basis(x: np.ndarray, n_bases: int = 6, degree: int = 3) -> np.ndarray:
    """A dense ``(n, n_bases)`` cubic B-spline basis with uniform interior knots.

    For ``joint-spline``: the baseline is ``basis @ c`` with ``c`` fitted beside
    the bands. Few bases on purpose -- a baseline that can bend as fast as a band
    is a band.
    """
    from scipy.interpolate import BSpline

    x = np.asarray(x, dtype=float)
    lo, hi = float(x.min()), float(x.max())
    n_interior = n_bases - degree - 1
    if n_interior < 0:
        raise ValueError("n_bases must be at least degree + 1")
    interior = np.linspace(lo, hi, n_interior + 2)[1:-1]
    knots = np.concatenate([[lo] * (degree + 1), interior, [hi] * (degree + 1)])
    return BSpline.design_matrix(x, knots, degree).toarray()


# ------------------------------------------------------------------ dispatch

def correct_frames(matrix: np.ndarray, method: str = "rubberband", **hyper) -> np.ndarray:
    """Baseline-correct every row of ``(n_frames, n_wn)``. numpy result.

    For ``none`` and ``joint-spline`` the matrix is returned unchanged -- the
    former by definition, the latter because the baseline is fitted with the
    bands, not before them.
    """
    if method not in METHODS:
        raise ValueError(f"baseline={method!r}; known: {METHODS}")
    X = np.asarray(matrix, dtype=float)
    if method in ("none", "joint-spline"):
        return X
    if method == "rubberband":
        return np.stack([X[i] - rubberband(X[i], **hyper) for i in range(X.shape[0])])
    # asls
    from ._jax import jax, jnp

    lam = float(hyper.get("lam", 1e5))
    p = float(hyper.get("p", 0.01))
    n_iter = int(hyper.get("n_iter", 10))
    base = jax.vmap(lambda row: asls(row, lam, p, n_iter))(jnp.asarray(X))
    return np.asarray(X - np.asarray(base))
