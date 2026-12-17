"""A frame whose exact trust-region step fails its SVD is re-solved, and says so."""
import numpy as np
import scipy.optimize

from tcat_spectra.bandfit import fit_frames_trf
from tcat_spectra.lineshape import profiles


def _frames(rng):
    wn = np.linspace(2200.0, 1900.0, 300)
    theta = np.array([1990.0, 2080.0, 0.02, 0.05, 30.0, 20.0])
    y = np.asarray(profiles(wn, theta, 0.5)).sum(axis=1)
    return wn, np.vstack([y + 2e-4 * rng.standard_normal(wn.size) for _ in range(2)])


def test_an_svd_failure_in_the_exact_step_is_re_solved_with_lsmr_and_recorded(monkeypatch):
    """SciPy's exact trust-region step rescales the Jacobian by the distance to each
    bound before its SVD, and LAPACK can fail to converge on that FINITE matrix (seen
    on an 18-band discovery refit). One frame must not abort the run, and must not
    pass silently: it is re-solved without an SVD and records which step it took."""
    wn, Y = _frames(np.random.default_rng(0))
    real = scipy.optimize.least_squares
    calls = []

    def flaky(*args, **kwargs):
        calls.append(kwargs.get("tr_solver"))
        if kwargs.get("tr_solver") is None and len(calls) == 1:
            raise np.linalg.LinAlgError("SVD did not converge")
        return real(*args, **kwargs)

    monkeypatch.setattr(scipy.optimize, "least_squares", flaky)
    fits = fit_frames_trf(wn, Y, [1990.0, 2080.0], workers=0)
    assert calls == [None, "lsmr", None]
    assert [f.trust_region_solver for f in fits] == ["lsmr-after-svd-failure", "exact"]
    assert fits[0].converged and np.allclose(fits[0].theta[:2], [1990.0, 2080.0], atol=1.0)


def test_a_frame_solved_normally_records_the_exact_step():
    wn, Y = _frames(np.random.default_rng(1))
    assert {f.trust_region_solver for f in fit_frames_trf(wn, Y, [1990.0, 2080.0], workers=0)} == {"exact"}
