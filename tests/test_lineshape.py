import numpy as np

from tcat_spectra._jax import jnp
from tcat_spectra.lineshape import area_constant, band_areas, profiles, pseudo_voigt


def test_the_area_constant_is_the_walkthroughs_1_3176_at_half_mixing():
    assert abs(float(area_constant(0.5)) - 1.3176) < 5e-5


def test_the_analytic_area_matches_quadrature_over_a_very_wide_window():
    # The Lorentzian half decays as 1/x^2: a +/-500 FWHM window still truncates
    # ~0.4 %, which is why areas come from the closed form and not from trapz.
    x = np.linspace(-50000, 50000, 4_000_001)
    for eta in (0.0, 0.5, 1.0):
        prof = np.asarray(pseudo_voigt(jnp.asarray(x), jnp.asarray([0.0]), jnp.asarray([1.0]), jnp.asarray([10.0]), eta))[:, 0]
        numeric = np.trapezoid(prof, x) if hasattr(np, "trapezoid") else np.trapz(prof, x)
        assert abs(numeric / 10.0 - float(area_constant(eta))) < 2e-3


def test_all_three_shapes_share_the_declared_fwhm():
    x = jnp.linspace(-40.0, 40.0, 80001)
    for eta in (0.0, 0.5, 1.0):
        y = np.asarray(pseudo_voigt(x, jnp.asarray([0.0]), jnp.asarray([1.0]), jnp.asarray([12.0]), eta))[:, 0]
        above = np.asarray(x)[y >= 0.5]
        assert abs((above.max() - above.min()) - 12.0) < 0.01


def test_profiles_unpack_theta_in_the_declared_order_centres_heights_fwhms():
    wn = jnp.linspace(2500.0, 1500.0, 501)
    theta = jnp.asarray([2000.0, 1800.0, 0.5, 2.0, 10.0, 20.0])
    P = np.asarray(profiles(wn, theta))
    assert P.shape == (501, 2)
    assert abs(P[:, 0].max() - 0.5) < 1e-6 and abs(P[:, 1].max() - 2.0) < 1e-6
    assert abs(float(band_areas(theta[2:4], theta[4:6])[1]) - 1.3176 * 2.0 * 20.0) < 1e-2
