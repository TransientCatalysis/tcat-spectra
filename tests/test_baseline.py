import numpy as np
import pytest

from tcat_spectra.baseline import asls, bspline_basis, correct_frames, rubberband, rubberband_given_support, rubberband_support

from conftest import skip_without_data


def test_the_rubberband_lies_at_or_below_the_data_and_touches_it(synthetic):
    y = synthetic["bands"] + synthetic["baseline"]
    b = rubberband(y)
    assert np.all(b <= y + 1e-12)
    assert np.isclose((y - b).min(), 0.0)


def test_the_rubberband_is_idempotent():
    rng = np.random.default_rng(0)
    y = np.abs(rng.standard_normal(300)).cumsum() / 10 + np.sin(np.linspace(0, 6, 300))
    once = y - rubberband(y)
    twice = once - rubberband(once)
    assert np.allclose(once, twice, atol=1e-12)


def test_the_differentiable_form_equals_the_numpy_form_at_the_same_support(synthetic):
    y = synthetic["bands"] + synthetic["baseline"]
    support = rubberband_support(y)
    assert np.allclose(np.asarray(rubberband_given_support(y, support)), rubberband(y), atol=1e-12)


def test_the_rubberband_gradient_with_respect_to_the_spectrum_is_the_interpolation_operator(synthetic):
    """Given the support, the baseline is linear in y: its Jacobian has rows
    that sum to one (interpolation weights) and is zero off the support."""
    from tcat_spectra._jax import jax, jnp

    y = synthetic["bands"] + synthetic["baseline"]
    support = rubberband_support(y)
    J = np.asarray(jax.jacfwd(lambda v: rubberband_given_support(v, support))(jnp.asarray(y)))
    assert np.allclose(J.sum(axis=1), 1.0)
    off = np.setdiff1d(np.arange(len(y)), support)
    assert np.allclose(J[:, off], 0.0)


def test_asls_removes_a_slow_baseline_without_clamping(synthetic):
    from tcat_spectra._jax import jnp

    y = synthetic["bands"] + synthetic["baseline"]
    z = np.asarray(asls(jnp.asarray(y), lam=1e6, p=0.01, n_iter=10))
    corrected = y - z
    # Between bands the corrected spectrum sits near zero on BOTH sides -- no clamp.
    quiet = np.abs(synthetic["wn"] - 1700) < 50
    assert np.abs(corrected[quiet]).max() < 5e-3
    assert corrected[quiet].min() < 0


def test_asls_is_differentiable_in_its_hyperparameters(synthetic):
    from tcat_spectra._jax import jax, jnp

    y = jnp.asarray(synthetic["bands"] + synthetic["baseline"])
    g = jax.grad(lambda lam: jnp.sum(asls(y, lam, 0.01, 5)))(1e5)
    assert np.isfinite(float(g)) and float(g) != 0.0


def test_the_bspline_basis_partitions_unity():
    B = bspline_basis(np.linspace(2500, 1500, 400), n_bases=6)
    assert B.shape == (400, 6)
    assert np.allclose(B.sum(axis=1), 1.0)


def test_correct_frames_refuses_an_unknown_method():
    with pytest.raises(ValueError):
        correct_frames(np.zeros((2, 5)), "polynomial")


@skip_without_data
@pytest.mark.needs_data
def test_every_frame_of_the_export_baselines_to_the_walkthroughs_corrected_absorbance(corrected):
    """Sanity on the measured export: every frame, non-negative by construction, and
    the corrected maximum is where the walkthrough's Figure 3 puts it."""
    assert corrected.shape == (1999, 778)
    assert corrected.min() >= 0.0
    assert 0.15 < corrected.max() < 0.17
