import numpy as np
import pytest

from tcat_spectra.decompose import maf, saliency, saliency_maf

from conftest import skip_without_data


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


@skip_without_data
@pytest.mark.needs_data
def test_on_the_export_maf_ranks_baseline_drift_first_which_is_why_it_is_not_the_default(corrected, export):
    """Measured: the most autocorrelated factors of the measured export are
    near-zero-variance drifts (almost perfectly autocorrelated, with a negligible
    share of the retained variance), and the saliency built on them picks more
    than twice as many anchors as PCA-saliency. Pure
    smoothness ordering rewards drift; the PCA-then-weight compromise (variance x
    autocorrelation) is what keeps the chemistry first. MAF stays in the library as
    the literature-native form of the criterion, with this test as the reason it
    is not wired into the tool."""
    from tcat_spectra.decompose import find_anchors

    dec = maf(corrected, 8)
    share = dec.scores.var(axis=0) / dec.scores.var(axis=0).sum()
    assert dec.evr[0] > 0.99 and share[0] < 0.01
    a_pca = find_anchors(export.wavenumber, saliency(corrected).values)
    a_maf = find_anchors(export.wavenumber, saliency_maf(corrected, n_components=5).values)
    assert len(a_pca) == 7 and len(a_maf) > 12
