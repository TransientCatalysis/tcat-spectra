"""A band's WIDTH box is sized from its spacing capped at the lone-band spacing.

Uncapped, a band far from every neighbour took a width box of fwhm_ceiling times
that distance, and an absent band was fitted as a broad pedestal with spurious area."""

import numpy as np

from tcat_spectra.decompose import LONE_BAND_SPACING_CM1, band_spacing, width_spacing


def test_a_far_band_takes_the_lone_band_spacing_and_a_crowded_band_its_own():
    positions = np.array([1870.0, 2034.0, 2074.0])
    assert band_spacing(positions).tolist() == [164.0, 40.0, 40.0]
    assert width_spacing(positions).tolist() == [LONE_BAND_SPACING_CM1, 40.0, 40.0]


def test_a_lone_band_is_unchanged():
    assert width_spacing(np.array([2072.0])).tolist() == [LONE_BAND_SPACING_CM1]
