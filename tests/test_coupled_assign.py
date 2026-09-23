import numpy as np

from tcat_spectra.assign import CLASSES_CO_ON_PD, dynamic_groups, position_posterior, shared_course
from tcat_spectra.bandfit import fit_frames_trf
from tcat_spectra.coupled import fit_frames_coupled
from tcat_spectra.lineshape import profiles


def test_the_coupled_fit_smooths_a_noisy_trace_at_a_small_cost_in_chi2_and_lambda_zero_is_refused():
    """A smooth true trajectory plus noise: the per-frame areas scatter, the coupled
    ones scatter less, and the data chi-square rises by a fraction of a percent."""
    rng = np.random.default_rng(11)
    wn = np.linspace(1900.0, 2200.0, 200)
    F = 40
    t = np.linspace(0, 1, F)
    h_true = 0.04 + 0.02 * np.sin(2 * np.pi * t)
    Y = np.stack([np.asarray(profiles(wn, np.array([2000.0, 2100.0, h, 0.03, 20.0, 25.0]), 0.5)).sum(axis=1)
                  for h in h_true]) + 1e-3 * rng.standard_normal((F, len(wn)))
    sig = np.full(len(wn), 1e-3)
    warm = fit_frames_trf(wn, Y, np.array([2000.0, 2100.0]), sigma=sig)
    cf = fit_frames_coupled(wn, Y, np.array([2000.0, 2100.0]), warm, smoothness=1e4, sigma=sig, ftol=1e-6, xtol=1e-6, gtol=1e-6)
    assert np.all(cf.roughness < cf.roughness_start)
    assert cf.chi2_data >= cf.chi2_data_start - 1e-6                     # coupling can only cost data fit
    assert cf.chi2_data / cf.chi2_data_start < 1.02
    assert len(cf.fits) == F and cf.fits[0].u.shape == warm[0].u.shape
    import pytest
    with pytest.raises(ValueError):
        fit_frames_coupled(wn, Y, np.array([2000.0, 2100.0]), warm, smoothness=0.0, sigma=sig)


def test_position_posteriors_sum_to_one_and_a_band_between_windows_is_not_confident():
    for c in (1850.0, 2020.0, 2089.0, 2115.0, 2349.0):
        post = position_posterior(c)
        assert abs(sum(x["probability"] for x in post) - 1.0) < 1e-9
    assert position_posterior(1850.0)[0]["name"].startswith("three-fold")
    assert position_posterior(2349.0)[0]["name"].startswith("gas CO2")
    edge = position_posterior(2100.0)                     # on the atop / Pd+ / gas-CO boundary
    assert edge[0]["probability"] < 0.7
    assert len({c["name"] for c in CLASSES_CO_ON_PD}) == len(CLASSES_CO_ON_PD)


def test_shared_course_is_high_for_a_scaled_copy_and_low_for_independent_traces_and_groups_use_complete_linkage():
    rng = np.random.default_rng(3)
    F = 60
    a = 1 + np.sin(np.linspace(0, 3, F)); s = np.full(F, 0.02)
    b = 2.5 * a + 0.02 * rng.standard_normal(F)
    c = 1 + np.cos(np.linspace(0, 3, F)) + 0.02 * rng.standard_normal(F)
    assert shared_course(a, s, b, s)["probability_shared"] > 0.95
    assert shared_course(a, s, c, s)["probability_shared"] < 0.05
    noisy = 0.3 * a + 1.0 * rng.standard_normal(F)        # consistent with anything at sigma 1
    g = dynamic_groups(np.stack([a, b, c, noisy], 1), np.stack([s, s, s, np.full(F, 1.0)], 1), ["a", "b", "c", "noisy"])
    assert ["a", "b"] in [sorted(x) for x in g["groups"]] or ["a", "b", "noisy"] in [sorted(x) for x in g["groups"]]
    assert not any({"a", "c"} <= set(x) for x in g["groups"])   # the noisy band never chains a and c together
