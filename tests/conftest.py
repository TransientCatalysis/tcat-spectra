"""Shared fixtures. The measured export lives in a data spoke that is not public,
checked out beside this repository; tests that need it carry ``needs_data`` and SKIP when it is
absent -- and one test asserts the fixtures are non-empty when present, so the
suite cannot pass vacuously by never seeing the data (fragile 27)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
DATA_SPOKE = HERE.parents[1] / "tcat-data-psu-ir"
RAW = DATA_SPOKE / "raw" / "ir-2054-dosing-20co-8o2" / "2054_Dosing_20CO_8O2.0.dpt"
REFERENCE = DATA_SPOKE / "reference" / "ir-2054-dosing" / "walkthrough_outputs"

needs_data = pytest.mark.needs_data
skip_without_data = pytest.mark.skipif(not RAW.exists(), reason="private tcat-data-psu-ir spoke not checked out beside this repository")


@pytest.fixture(scope="session")
def export():
    from tcat_spectra.dpt import read_dpt

    if not RAW.exists():
        pytest.skip("no PSU export")
    return read_dpt(RAW)


@pytest.fixture(scope="session")
def corrected(export):
    """Rubberband-corrected absorbance, the walkthrough's ``df`` transposed."""
    from tcat_spectra.baseline import correct_frames

    A = -np.log10(export.intensity / export.reference)
    return correct_frames(A, "rubberband")


@pytest.fixture(scope="session")
def walkthrough():
    """The notebook's frozen outputs (a full-stride run)."""
    if not REFERENCE.exists():
        pytest.skip("no frozen walkthrough outputs")
    import csv

    def table(name):
        with (REFERENCE / name).open() as fh:
            rows = list(csv.reader(fh))
        header = rows[0][1:]
        body = np.array([[float(v) for v in r[1:]] for r in rows[1:]])
        return header, body

    _, areas = table("areas.csv")
    _, fwhm = table("fwhm.csv")
    _, centres = table("centers.csv")
    _, resolution = table("resolution.csv")
    summary = json.loads((REFERENCE / "summary.json").read_text())
    return {"areas": areas, "fwhm": fwhm, "centres": centres, "resolution": resolution, "summary": summary}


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
