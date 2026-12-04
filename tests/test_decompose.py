import numpy as np
import pytest

from tcat_spectra.decompose import centred_svd, find_anchors, lag_autocorrelation, nearest_distances, saliency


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


def test_a_lone_band_takes_the_declared_spacing_and_neighbours_keep_their_own():
    """Boxes are sized from the spacing to the nearest neighbour, and a lone band has
    none: its nearest distance is zero. It takes one declared spacing instead, the same
    number wherever a box is built."""
    from tcat_spectra.decompose import LONE_BAND_SPACING_CM1, band_spacing

    assert np.array_equal(band_spacing([2072.0]), [LONE_BAND_SPACING_CM1])
    assert LONE_BAND_SPACING_CM1 == 50.0
    several = [0.0, 10.0, 15.0, 40.0]
    assert np.array_equal(band_spacing(several), nearest_distances(several))
    assert band_spacing([]).shape == (0,)


def _one_band_saliency(seed=5):
    """One band on an otherwise empty window, as a saliency sees it: a peak, and ripples
    of noise everywhere else. The median is then the noise level."""
    rng = np.random.default_rng(seed)
    wn = np.linspace(2190.0, 1950.0, 121)
    return wn, np.exp(-((wn - 2072.0) / 12.0) ** 2) + 2e-3 * np.abs(rng.standard_normal(wn.size))


def test_a_floor_relative_to_the_median_returns_noise_anchors_beside_one_band():
    """The default rule, kept as it is: on a sparse spectrum the median saliency is the
    noise, a tenth of it is below every ripple, and the ripples come back as anchors.
    Pinned so that the default cannot change without this test saying so."""
    wn, S = _one_band_saliency()
    default = find_anchors(wn, S)
    assert np.array_equal(default, find_anchors(wn, S, prominence_reference="median"))
    assert any(abs(a - 2072.0) < 3 for a in default)
    assert len(default) > 1, "the median floor no longer passes noise here; the default changed"


def test_a_floor_relative_to_the_maximum_returns_the_band_and_no_noise_anchor():
    wn, S = _one_band_saliency()
    anchors = find_anchors(wn, S, prominence_reference="max")
    assert len(anchors) == 1 and abs(anchors[0] - 2072.0) < 3


def test_a_floor_relative_to_the_maximum_keeps_bands_of_comparable_strength():
    """It is a floor on prominence RELATIVE to the strongest feature: bands within the
    fraction of it are kept, one far below it is not (the per-regime discovery and
    the BIC count exist for that one)."""
    rng = np.random.default_rng(6)
    wn = np.linspace(2500.0, 1500.0, 778)
    S = (np.exp(-((wn - 2080.0) / 10) ** 2) + 0.4 * np.exp(-((wn - 1930.0) / 18) ** 2)
         + 0.03 * np.exp(-((wn - 2300.0) / 10) ** 2) + 1e-3 * np.abs(rng.standard_normal(wn.size)))
    anchors = find_anchors(wn, S, prominence_reference="max")
    assert [round(float(a), -1) for a in anchors] == [1930.0, 2080.0]
    weak_too = find_anchors(wn, S, prominence_reference="max", prominence_fraction=0.02)
    assert [round(float(a), -1) for a in weak_too] == [1930.0, 2080.0, 2300.0]


def test_an_unknown_prominence_reference_is_refused_by_name():
    wn, S = _one_band_saliency()
    with pytest.raises(ValueError, match="prominence_reference"):
        find_anchors(wn, S, prominence_reference="mean")
