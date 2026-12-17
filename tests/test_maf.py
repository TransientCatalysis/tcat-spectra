import numpy as np

from tcat_spectra.decompose import maf


def test_maf_orders_a_smooth_source_first_even_when_noise_carries_more_variance():
    rng = np.random.default_rng(0)
    t = np.linspace(0, 1, 600)
    smooth = 1 - np.exp(-4 * t)                          # chemistry
    band = np.exp(-((np.arange(120) - 60) / 6) ** 2)
    X = 0.2 * np.outer(smooth, band) + 0.03 * rng.standard_normal((600, 120))
    dec = maf(X, 3)
    assert dec.evr[0] > 0.9                              # the first factor is the smooth one
    corr = abs(np.corrcoef(dec.scores[:, 0], smooth)[0, 1])
    assert corr > 0.95
