import numpy as np

from tcat_spectra._jax import jnp
from tcat_spectra.bandfit import fit_frames_trf
from tcat_spectra.lineshape import band_areas, profiles
from tcat_spectra.sensitivity import fd_refit_check, ift_area_jacobian, verdict


def _problem(synthetic, anchors=None):
    wn = jnp.asarray(synthetic["wn"])
    y0 = jnp.asarray(synthetic["bands"])
    anchors = synthetic["anchors"] if anchors is None else anchors
    p = len(anchors)

    def objective(theta, phi):
        y = y0 * phi["gain"]
        return 0.5 * jnp.sum((profiles(wn, theta, phi["eta"]).sum(1) - y) ** 2)

    def areas_fn(theta, phi):
        return band_areas(theta[p:2 * p], theta[2 * p:], phi["eta"])

    def refit(phi):
        y = np.asarray(y0) * float(phi["gain"])
        return fit_frames_trf(synthetic["wn"], y[None], anchors, eta=float(phi["eta"]))[0]

    return objective, areas_fn, refit


def test_the_implicit_derivative_of_the_areas_matches_a_finite_difference_refit(synthetic):
    objective, areas_fn, refit = _problem(synthetic)
    phi = {"eta": jnp.asarray(0.5), "gain": jnp.asarray(1.0)}
    fit = refit(phi)
    assert fit.refused_columns().sum() == 0          # the fixture is built so nothing sits on a bound
    J, cond = ift_area_jacobian(objective, areas_fn, jnp.asarray(fit.theta), phi, at_bound=fit.refused_columns())
    fd = fd_refit_check(lambda ph: refit(ph).areas, None, phi, ["eta", "gain"], rel_step=2e-3)
    source, audit = verdict(J, fd, tol=0.02)
    assert source == "verified", audit
    # A pure gain on the data scales every area linearly: d area / d gain == area.
    assert np.allclose(J["gain"].reshape(-1), fit.areas, rtol=1e-3)


def test_an_inert_band_is_refused_rather_than_pseudo_inverted(synthetic):
    """A fifth anchor where nothing absorbs has zero height at the optimum; its
    centre and width move nothing and their Hessian rows are exactly zero. The
    solve must exclude them and still verify against a refit.

    Verified on ``gain`` and not on ``eta``: a pure gain keeps the optimum's
    residual identically zero so the inert band STAYS inert, whereas perturbing
    eta creates a model mismatch that the spare band switches on to absorb (as
    a 500 cm-1-wide pedestal) -- a discontinuity in the optimum, which is
    exactly what the FD audit exists to catch, and it does."""
    anchors = np.sort(np.append(synthetic["anchors"], 1600.0))
    objective, areas_fn, refit = _problem(synthetic, anchors)
    phi = {"eta": jnp.asarray(0.5), "gain": jnp.asarray(1.0)}
    fit = refit(phi)
    assert fit.inert_bands().sum() == 1
    J, cond = ift_area_jacobian(objective, areas_fn, jnp.asarray(fit.theta), phi, at_bound=fit.refused_columns())
    assert np.isfinite(cond) and cond < 1e12
    fd = fd_refit_check(lambda ph: refit(ph).areas, None, phi, ["gain"], rel_step=2e-3)
    source, audit = verdict({"gain": J["gain"]}, fd, tol=0.02)
    assert source == "verified", audit


def test_the_verdict_falls_back_to_fd_and_says_so_when_the_tangent_disagrees():
    source, audit = verdict({"x": np.array([1.0, 2.0])}, {"x": np.array([1.0, 3.0])}, tol=0.05)
    assert source == "fd" and audit["x"]["rel_gap"] > 0.05


def test_the_batched_asls_chain_equals_the_per_frame_loop_and_the_forward_is_unchanged(synthetic):
    """The tool's asls sensitivity used to be a Python loop of one vjp and two jvps
    per frame through the AsLS iteration; the batched form must give the same
    numbers. Also pins that routing the solve through custom_linear_solve left
    the FORWARD baseline bit-identical to a plain Cholesky solve."""
    import jax
    import jax.numpy as jnp

    from tcat_spectra.baseline import asls, second_difference
    from tcat_spectra.sensitivity import batched_asls_chain

    rng = np.random.default_rng(4)
    wn = synthetic["wn"]
    A = np.stack([synthetic["bands"] * s + synthetic["baseline"] + 1e-3 * rng.standard_normal(len(wn))
                  for s in (0.6, 1.0, 1.4)])
    d_y = rng.standard_normal((3, 4, len(wn)))
    lam, pp, it = 1e5, 0.01, 4

    # forward: the custom_linear_solve route equals a plain Cholesky solve
    y = jnp.asarray(A[0]); n = len(wn)
    D = jnp.asarray(second_difference(n)); pen = lam * (D.T @ D); z = y
    for _ in range(it):
        w = jnp.where(y > z, pp, 1.0 - pp)
        c, lower = jax.scipy.linalg.cho_factor(jnp.diag(w) + pen)
        z = jax.scipy.linalg.cho_solve((c, lower), w * y)
    assert np.array_equal(np.asarray(z), np.asarray(asls(y, lam, pp, it)))

    # derivatives: batched == the loop it replaced
    fn = lambda a, l, q: a - asls(a, l, q, it)
    ref_A = np.empty_like(d_y); ref_l = np.empty((3, 4)); ref_p = np.empty((3, 4))
    for i in range(3):
        a = jnp.asarray(A[i])
        _, vjp = jax.vjp(lambda v: fn(v, lam, pp), a)
        ref_A[i] = np.asarray(jax.vmap(lambda row: vjp(row)[0])(jnp.asarray(d_y[i])))
        _, dl = jax.jvp(lambda l: fn(a, l, pp), (jnp.asarray(lam),), (jnp.asarray(1.0),))
        _, dq = jax.jvp(lambda q: fn(a, lam, q), (jnp.asarray(pp),), (jnp.asarray(1.0),))
        ref_l[i] = d_y[i] @ np.asarray(dl); ref_p[i] = d_y[i] @ np.asarray(dq)
    d_A, d_lam, d_p = batched_asls_chain(A, d_y, lam=lam, p=pp, n_iter=it, chunk=2)
    assert np.abs(d_A - ref_A).max() <= 1e-10
    assert np.abs(d_lam - ref_l).max() <= 1e-10
    assert np.abs(d_p - ref_p).max() <= 1e-10
