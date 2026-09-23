import numpy as np
import pytest

from tcat_spectra.bandfit import fit_frames_trf
from tcat_spectra.lineshape import ASYM_BOUND, DEFAULT_SHAPE, SHAPES, Shape, area_constant, profiles


@pytest.mark.parametrize("kind", SHAPES)
def test_every_shape_closed_form_area_matches_quadrature(kind):
    """The area formula is what the tool reports; it must be the integral of the drawn profile."""
    shape = Shape(kind)
    # +-100 FWHM: the Lorentzian half still loses ~0.3 % beyond that (the module
    # docstring's point), so the closed form, not quadrature, is what the tools report.
    x = np.linspace(0.0, 4000.0, 800001)
    core = np.array([2000.0, 0.05, 20.0])
    extra = {"pseudo-voigt": np.zeros(0), "free-eta": np.array([0.3]), "split": np.array([0.6])}[kind]
    prof = np.asarray(shape.profiles(x, core, extra, 0.5))[:, 0]
    quad = float(np.trapz(prof, x)) if hasattr(np, "trapz") else float(np.trapezoid(prof, x))
    closed = float(shape.areas(core, extra, 0.5)[0])
    assert abs(quad - closed) / closed < 3e-3
    assert abs(float(shape.height_for_area(closed, 20.0, extra[0] if extra.size else None, 0.5)) - 0.05) < 1e-12


def test_the_default_shape_packs_and_computes_exactly_as_before():
    x = np.linspace(1900.0, 2100.0, 100)
    theta = np.array([2000.0, 0.05, 20.0])
    assert DEFAULT_SHAPE.n_extra(1) == 0
    assert np.allclose(np.asarray(DEFAULT_SHAPE.profiles(x, theta, np.zeros(0), 0.5)), np.asarray(profiles(x, theta, 0.5)))
    assert np.isclose(float(DEFAULT_SHAPE.areas(theta, np.zeros(0), 0.5)[0]), float(area_constant(0.5)) * 0.05 * 20.0)


def test_a_split_fit_recovers_an_asymmetric_band_that_a_symmetric_one_cannot():
    """The generality test: a band with a low-wavenumber tail. The symmetric fit leaves
    a structured residual; the split fit recovers the asymmetry and the true area."""
    rng = np.random.default_rng(2)
    x = np.linspace(1950.0, 2150.0, 300)
    truth_core = np.array([2050.0, 0.08, 18.0]); a_true = 0.5
    y = np.asarray(Shape("split").profiles(x, truth_core, np.array([a_true]), 0.5))[:, 0] + 5e-4 * rng.standard_normal(len(x))
    sig = np.full(len(x), 5e-4)
    sym = fit_frames_trf(x, y[None], np.array([2050.0]), sigma=sig)[0]
    spl = fit_frames_trf(x, y[None], np.array([2050.0]), sigma=sig, shape=Shape("split"))[0]
    assert spl.chi2 < 0.2 * sym.chi2
    assert abs(spl.shape_params[0] - a_true) < 0.05 and abs(spl.u[3]) < ASYM_BOUND
    true_area = float(Shape("split").areas(truth_core, np.array([a_true]), 0.5)[0])
    assert abs(spl.areas[0] - true_area) / true_area < 0.01
    assert len(spl.u) == 4 and spl.at_bound_full.shape == (4,) and spl.area_sigma[0] > 0


def test_free_eta_is_fitted_per_band_and_its_column_is_refused_when_inert():
    rng = np.random.default_rng(3)
    x = np.linspace(1900.0, 2200.0, 240)
    y = np.asarray(profiles(x, np.array([2000.0, 2100.0, 0.05, 0.0, 20.0, 20.0]), 0.2)).sum(axis=1) + 5e-4 * rng.standard_normal(len(x))
    f = fit_frames_trf(x, y[None], np.array([2000.0, 2100.0]), sigma=np.full(len(x), 5e-4), shape=Shape("free-eta"))[0]
    assert f.shape_params.shape == (2,) and abs(f.shape_params[0] - 0.2) < 0.15
    refused = f.refused_columns_full()
    assert refused[3 * 2 + 1]                      # the inert band's eta moves nothing
    assert len(f.u) == 8


def test_the_process_pool_reproduces_the_serial_per_frame_fit_bit_for_bit():
    """Workers only split the loop; the optimum, the Jacobian and every reported number
    must be the serial ones. Frames are tiny so the pool's fixed cost dominates -- the
    point here is equality, not speed."""
    rng = np.random.default_rng(5)
    x = np.linspace(1900.0, 2200.0, 120)
    F = 16
    Y = np.stack([np.asarray(profiles(x, np.array([2000.0, 2100.0, 0.04 + 0.01 * np.sin(t), 0.03, 20.0, 25.0]), 0.5)).sum(axis=1)
                  for t in np.linspace(0, 3, F)]) + 5e-4 * rng.standard_normal((F, len(x)))
    sig = np.full(len(x), 5e-4)
    serial = fit_frames_trf(x, Y, np.array([2000.0, 2100.0]), sigma=sig, workers=0)
    pooled = fit_frames_trf(x, Y, np.array([2000.0, 2100.0]), sigma=sig, workers=2)
    assert len(pooled) == F
    for a, b in zip(serial, pooled):
        assert np.array_equal(a.u, b.u) and np.array_equal(a.areas, b.areas) and np.array_equal(a.area_sigma, b.area_sigma)
        assert a.chi2 == b.chi2 and a.n_steps == b.n_steps
