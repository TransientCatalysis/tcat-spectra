import numpy as np
import pytest

from tcat_spectra.decompose import centred_svd, find_anchors, lag_autocorrelation, nearest_distances, saliency

from conftest import skip_without_data


def test_a_rank_two_matrix_has_two_components_and_the_rest_is_float_dust():
    rng = np.random.default_rng(1)
    t = np.linspace(0, 1, 300)
    c = np.stack([np.exp(-3 * t), 1 - np.exp(-3 * t)], axis=1)          # (frames, 2) smooth kinetics
    e = np.stack([np.exp(-((np.arange(100) - 30) / 5) ** 2), np.exp(-((np.arange(100) - 70) / 5) ** 2)], axis=1)
    X = c @ e.T
    dec = centred_svd(X, 0.999)
    assert dec.loadings.shape[1] <= 2                                   # mean-centring removes one direction of a rank-2 sum
    full = centred_svd(X, None)
    assert full.evr[:1].sum() > 0.99 and full.evr[3:].max() < 1e-12


def test_a_smooth_trace_autocorrelates_and_white_noise_does_not():
    rng = np.random.default_rng(2)
    smooth = np.sin(np.linspace(0, 3, 2000))[:, None]
    noise = rng.standard_normal((2000, 1))
    assert lag_autocorrelation(smooth, 10)[0] > 0.99
    assert abs(lag_autocorrelation(noise, 10)[0]) < 0.1


def test_the_saliency_ignores_a_component_that_fails_the_correlation_threshold():
    rng = np.random.default_rng(3)
    t = np.linspace(0, 1, 500)
    band = np.exp(-((np.arange(200) - 100) / 8) ** 2)
    X = np.outer(1 - np.exp(-4 * t), band) + 1e-3 * rng.standard_normal((500, 200))
    s = saliency(X, explained_variance=None, lag=10, r_threshold=0.1)
    assert s.kept[0] and not s.kept[-1]                                  # chemistry kept, float dust rejected
    assert int(np.argmax(s.values)) == 100


def test_anchors_respect_the_minimum_separation_on_a_descending_axis():
    wn = np.linspace(2500, 1500, 778)
    S = np.exp(-((wn - 2100) / 6) ** 2) + np.exp(-((wn - 2110) / 6) ** 2) + np.exp(-((wn - 1850) / 10) ** 2)
    anchors = find_anchors(wn, S, min_separation=20.0)
    assert len(anchors) == 2 and anchors[0] < anchors[1]                 # the 2100/2110 pair collapses to one


def test_nearest_distances_take_the_smaller_gap_inside_and_the_only_gap_at_the_ends():
    assert np.array_equal(nearest_distances([0.0, 10.0, 15.0, 40.0]), [10.0, 5.0, 5.0, 25.0])
    assert np.array_equal(nearest_distances([3.0]), [0.0])


@skip_without_data
@pytest.mark.needs_data
def test_the_walkthroughs_five_components_seven_anchors_and_correlations_reproduce(corrected, export, walkthrough):
    """The discovery stage reproduces Gunnar Sly's notebook end to end, with a
    centred SVD in place of scikit-learn's PCA: same variance ratios, same
    lag-10 correlations, same seven anchors to the printed precision."""
    s = saliency(corrected, explained_variance=0.999, lag=10, r_threshold=0.1)
    summary = walkthrough["summary"]
    assert s.decomposition.loadings.shape[1] == summary["n_components"] == 5
    assert np.allclose(s.decomposition.evr, summary["evr"], rtol=1e-9)
    assert np.allclose(s.r, summary["r_lag10"], atol=1e-9)
    anchors = find_anchors(export.wavenumber, s.values, min_separation=20.0, prominence_fraction=0.1)
    assert np.allclose(anchors, summary["peak_wn"], atol=1e-6)
    assert len(anchors) == 7
