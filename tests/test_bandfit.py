import numpy as np
import pytest

from tcat_spectra.bandfit import SOLVERS, bounds_from_anchors, fit_frame_slsqp, fit_frames_trf, resolution_scores
from tcat_spectra.decompose import nearest_distances


def test_the_ordering_constraints_are_redundant_under_the_walkthroughs_bounds():
    """With d_j the nearest-neighbour spacing, centre boxes mu_j +/- d_j/4 of
    ADJACENT anchors cannot overlap, so mu_{j+1} >= mu_j is implied by the box
    and the TRF solver may drop it. This is the fact the solver rests on."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        anchors = np.sort(rng.uniform(1500, 2500, rng.integers(2, 12)))
        anchors = anchors[np.concatenate([[True], np.diff(anchors) > 1e-3])]
        lo, hi = bounds_from_anchors(anchors, 1.0, centre_drift=0.25)
        p = len(anchors)
        assert np.all(np.asarray(hi[:p])[:-1] < np.asarray(lo[:p])[1:])


def test_a_centre_drift_that_could_break_the_ordering_is_refused():
    with pytest.raises(ValueError):
        bounds_from_anchors(np.array([2000.0, 2020.0]), 1.0, centre_drift=0.5)


def test_bounds_follow_the_walkthroughs_table():
    anchors = np.array([1850.0, 2090.0, 2340.0])
    lo, hi = bounds_from_anchors(anchors, 0.7, centre_drift=0.25, fwhm_ceiling=2.0, fwhm_floor=1.0)
    d = nearest_distances(anchors)
    assert np.allclose(lo, np.concatenate([anchors - d / 4, [0, 0, 0], [1, 1, 1]]))
    assert np.allclose(hi, np.concatenate([anchors + d / 4, [0.7] * 3, 2 * d]))


@pytest.mark.parametrize("solver", SOLVERS)
def test_both_solvers_recover_known_bands_from_a_clean_synthetic_spectrum(synthetic, solver):
    wn, theta, y = synthetic["wn"], synthetic["theta"], synthetic["bands"]
    if solver == "slsqp-reference":
        fit = fit_frame_slsqp(wn, y, synthetic["anchors"])
    else:
        fit = fit_frames_trf(wn, y[None], synthetic["anchors"])[0]
    assert fit.converged
    assert np.allclose(fit.theta, theta, rtol=2e-3, atol=1e-3)
    assert np.allclose(fit.areas, 1.3176 * theta[4:8] * theta[8:12], rtol=3e-3)


def test_the_trf_certificate_is_a_projected_gradient_and_flags_bounds(synthetic):
    wn, y = synthetic["wn"], synthetic["bands"]
    # A fourth anchor where nothing absorbs: its height goes to the zero bound,
    # the band is inert, and both facts are reported rather than inferred.
    anchors = np.sort(np.append(synthetic["anchors"], 1600.0))
    fit = fit_frames_trf(wn, y[None], anchors)[0]
    assert fit.grad_norm < 1e-6
    inert = fit.inert_bands()
    assert inert.sum() == 1 and anchors[inert][0] == 1600.0
    refused = fit.refused_columns()
    p = len(anchors)
    j = int(np.flatnonzero(inert)[0])
    assert refused[j] and refused[p + j] and refused[2 * p + j]


def test_a_zero_frame_returns_zero_areas_not_nan(synthetic):
    fit = fit_frame_slsqp(synthetic["wn"], np.zeros_like(synthetic["wn"]), synthetic["anchors"])
    assert np.all(fit.areas == 0.0) and np.all(np.isfinite(fit.theta))


def test_warm_start_is_a_named_choice(synthetic):
    with pytest.raises(ValueError):
        fit_frames_trf(synthetic["wn"], synthetic["bands"][None], synthetic["anchors"], warm_start="random")


def test_resolution_is_one_for_isolated_bands_and_low_for_a_buried_one():
    wn = np.linspace(2500, 1500, 1001)
    isolated = np.array([1700.0, 2300.0, 1.0, 1.0, 10.0, 10.0])
    assert np.all(resolution_scores(wn, isolated) > 0.99)
    buried = np.array([2000.0, 2004.0, 1.0, 0.05, 20.0, 10.0])
    R = resolution_scores(wn, buried)
    assert R[0] > 0.9 and R[1] < 0.05


def test_a_lone_bands_boxes_are_sized_from_the_declared_spacing_not_from_zero():
    """One anchor has no neighbour, so its nearest distance is zero and boxes sized
    from it were [a, a] for the centre and [floor, 0] for the width. Every path now
    sizes a lone band's boxes from the declared lone-band spacing."""
    from tcat_spectra.bandfit import band_boxes
    from tcat_spectra.decompose import LONE_BAND_SPACING_CM1 as D

    anchor = np.array([2072.0])
    lo, hi = bounds_from_anchors(anchor, 0.7, centre_drift=0.25, fwhm_ceiling=2.0, fwhm_floor=1.0)
    assert np.allclose(lo, [2072.0 - D / 4, 0.0, 1.0]) and np.allclose(hi, [2072.0 + D / 4, 0.7, 2 * D])
    assert np.all(np.asarray(lo) < np.asarray(hi))
    c_lo, c_hi, w_lo, w_hi, d = band_boxes(anchor)
    assert (c_lo[0], c_hi[0], w_lo[0], w_hi[0], d[0]) == (2072.0 - D / 4, 2072.0 + D / 4, 1.0, 2 * D, D)


@pytest.mark.parametrize("which, bounds, kind", [
    ("fwhm_bounds", [[30.0, 60.0], [1.0, 0.0], [5.0, 40.0], [5.0, 40.0]], "inverted"),
    ("centre_bounds", [[1840.0, 1860.0], [2090.0, 2090.0], [2105.0, 2115.0], [2330.0, 2350.0]], "empty"),
    ("fwhm_bounds", [[30.0, 60.0], [1.0, float("nan")], [5.0, 40.0], [5.0, 40.0]], "not finite"),
])
@pytest.mark.parametrize("solver", SOLVERS)
def test_an_empty_or_inverted_box_is_refused_by_band_before_any_frame_is_fitted(
        synthetic, monkeypatch, solver, which, bounds, kind):
    """The solver used to be handed the box and raise from inside the optimiser, with
    no band named. The refusal now names the band, the parameter and the bounds, and
    it GATES: the optimiser is never called."""
    import scipy.optimize
    from tcat_spectra.bandfit import BoxError

    def never(*a, **k):
        raise AssertionError("the optimiser was reached with a box no fit can use")

    # Both fitters import their optimiser from scipy.optimize when called.
    monkeypatch.setattr(scipy.optimize, "least_squares", never)
    monkeypatch.setattr(scipy.optimize, "minimize", never)
    wn, y = synthetic["wn"], synthetic["bands"]
    with pytest.raises(BoxError) as caught:
        if solver == "slsqp-reference":
            fit_frame_slsqp(wn, y, synthetic["anchors"], **{which: np.array(bounds)})
        else:
            fit_frames_trf(wn, y[None], synthetic["anchors"], **{which: np.array(bounds)})
    message = str(caught.value)
    assert "band 2 of 4" in message and "2090.00 cm-1" in message and kind in message
    assert ("width" if which == "fwhm_bounds" else "centre") in message
    assert str(float(bounds[1][0])) in message


@pytest.mark.parametrize("solver", SOLVERS)
def test_a_stated_height_cap_is_enforced_and_a_loose_one_changes_nothing(synthetic, solver):
    """A band specification may state an upper bound on a height. It used to be read
    by nobody: every height ran to the frame's maximum. A cap below the fitted height
    now binds; a cap above every height leaves the fit exactly as it was."""
    wn, y, anchors = synthetic["wn"], synthetic["bands"], synthetic["anchors"]

    def fit(cap=None):
        if solver == "slsqp-reference":
            return fit_frame_slsqp(wn, y, anchors, height_cap=cap)
        return fit_frames_trf(wn, y[None], anchors, height_cap=cap, workers=0)[0]

    free = fit()
    p = len(anchors)
    heights = free.theta[p:2 * p]
    loose = fit(np.full(p, 10.0))
    assert np.array_equal(loose.theta, free.theta)
    cap = heights.copy()
    cap[1] = 0.5 * heights[1]
    tight = fit(cap)
    assert tight.theta[p + 1] <= cap[1] * (1 + 1e-9)
    assert tight.at_bound[p + 1]
