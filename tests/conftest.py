"""Shared fixtures. Every test here runs on synthetic spectra built from known bands."""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def synthetic():
    """Four known pseudo-Voigt bands on a descending axis plus a gentle baseline.

    Two of them (2090/2110) overlap on purpose: the spectrum maximum then
    exceeds every individual height, so no fitted height sits on its
    ``y_max`` upper bound -- a bound that itself depends on the data, which the
    implicit-function sensitivities cannot follow and would (correctly) refuse."""
    from tcat_spectra._jax import jnp
    from tcat_spectra.lineshape import profiles

    wn = np.linspace(2500, 1500, 778)  # descending, like the export
    theta = np.array([1850.0, 2090.0, 2110.0, 2340.0, 0.5, 0.8, 0.6, 0.3, 30.0, 18.0, 14.0, 12.0])
    bands = np.asarray(profiles(jnp.asarray(wn), jnp.asarray(theta))).sum(axis=1)
    baseline = 0.02 + 1e-5 * (wn - 2000.0)
    return {"wn": wn, "theta": theta, "bands": bands, "baseline": baseline, "anchors": theta[:4]}
