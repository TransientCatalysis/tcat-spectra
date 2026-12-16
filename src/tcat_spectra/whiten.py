"""One noise covariance per run, and the whitening transform every consumer shares.

Moved here from ``tcat_xafs.whiten`` (2026-12-16, PI: the shared spectral stack lives in tcat-spectra) so that
the modality-agnostic tools -- decomposition and demodulation -- can whiten any spectral stack without
importing an XAS library; ``tcat_xafs.whiten`` re-exports these names.

Why one SHARED matrix and not one per spectrum: whitening is a linear change of coordinates on the axis.
Applied identically to every row, ``Z = X W^T`` keeps the data's rank -- a two-component run stays two
components, so the rank tests, PCA and MCR read the same chemistry they would read unweighted, now on a scale
where unit variance means "noise" (Wentzell & Lohnes 1999, 10.1016/S0169-7439(98)00090-2, maximum-likelihood
PCA with a common error covariance; Wentzell et al. 1997, 10.1002/(SICI)1099-128X(199707)11:4<339::AID-CEM476>3.0.CO;2-L).
Whitening each row by its own covariance would rotate each row differently and break that low-rank structure.
The price is that row-to-row differences in the noise are averaged; ``run_covariance`` reports how much they
vary so a consumer can judge that.

The covariance is built from a noise model's stored ``terms``, averaged over rows::

    Sigma = D^1/2 R D^1/2                  white: D = mean_s sigma_white^2, R = Toeplitz(white_correlation)
          + sigma_x^2 g g^T                axis jitter (g = dm/dx of the run's mean spectrum m)
          + s_m^2 m m^T                    multiplicative
          + P C_b P^T                      smooth per-row background (Legendre in the axis)

``terms`` keys: ``white_correlation`` (required: lag 0, 1, ... along the axis INDEX), ``jitter_sigma_axis``
(axis units; ``jitter_sigma_E_eV`` is the XAS noise model's name for it and is read too),
``multiplicative_s_m``, ``background_cov_legendre`` with ``background_order``. The jitter and multiplicative
terms use the run's MEAN spectrum, so each is rank one; the spread of a real signal across rows is not noise
and is not added.
"""

from __future__ import annotations

import numpy as np

TERMS = ("white", "jitter", "multiplicative", "background")
EIGEN_FLOOR = 1e-10       # relative to the largest eigenvalue: floor before the inverse square root


def legendre(x: np.ndarray, order: int) -> np.ndarray:
    """Legendre design matrix (n, order + 1) over ``x`` mapped onto [-1, 1]."""
    lo, hi = float(np.min(x)), float(np.max(x))
    u = np.zeros_like(x, dtype=float) if hi == lo else 2 * (np.asarray(x, float) - lo) / (hi - lo) - 1
    return np.polynomial.legendre.legvander(u, order)


def _correlation_matrix(r: np.ndarray, n: int) -> np.ndarray:
    col = np.zeros(n)
    r = np.asarray(r, float)[:n]
    col[: r.size] = r
    idx = np.arange(n)
    R = col[np.abs(idx[:, None] - idx[None, :])]          # symmetric Toeplitz
    w, V = np.linalg.eigh(R)
    if w.min() < 0:                                       # a truncated sample correlation need not be PSD
        R = (V * np.maximum(w, 0.0)) @ V.T
        d = np.sqrt(np.diag(R))
        R = R / d[:, None] / d[None, :]
    return R


def _jitter(terms: dict):
    for key in ("jitter_sigma_axis", "jitter_sigma_E_eV"):
        if terms.get(key) is not None:
            return float(terms[key])
    return None


def run_covariance(values: np.ndarray, axis: np.ndarray, sigma_white: np.ndarray, terms: dict, *,
                   include=None) -> tuple[np.ndarray, dict]:
    """(Sigma, info): the run's shared (n_x, n_x) noise covariance from a noise model's stored terms.

    ``values`` are the rows the noise model describes (n_rows, n_x), ``axis`` their ascending axis.
    ``include=None`` takes the white term and every other term the model carries; an explicit ``include``
    refuses a term the model does not carry. The white term is always required: a covariance without it is
    not a noise model. ``info`` reports the terms used and the white variance's spread across rows
    (``white_cv_across_sweeps``: the coefficient of variation per axis point, median and max), which is what a
    shared matrix averages away."""
    present = {"white": terms.get("white_correlation") is not None,
               "jitter": _jitter(terms) is not None,
               "multiplicative": terms.get("multiplicative_s_m") is not None,
               "background": terms.get("background_cov_legendre") is not None}
    if include is None:
        include = tuple(t for t in TERMS if present[t] or t == "white")
    unknown = set(include) - set(TERMS)
    if unknown:
        raise ValueError(f"whiten include {sorted(unknown)}; known: {TERMS}")
    if not present["white"]:
        raise ValueError("noise_model terms have no 'white_correlation' (a model from before 2026-12-15): refit the "
                         "noise model")
    missing = [t for t in include if not present[t]]
    if missing:
        raise ValueError(f"whiten include {missing}: the noise model carries no such term")
    X = np.asarray(values, float)
    x = np.asarray(axis, float)
    sw2 = np.asarray(sigma_white, float) ** 2
    n = x.size
    d = np.sqrt(sw2.mean(axis=0))
    Sigma = d[:, None] * _correlation_matrix(terms["white_correlation"], n) * d[None, :]
    m = X.mean(axis=0)
    if "jitter" in include:
        g = np.gradient(m, x)
        Sigma += _jitter(terms) ** 2 * np.outer(g, g)
    if "multiplicative" in include:
        Sigma += float(terms["multiplicative_s_m"]) ** 2 * np.outer(m, m)
    if "background" in include:
        P = legendre(x, int(terms["background_order"]))
        Sigma += P @ np.asarray(terms["background_cov_legendre"], float) @ P.T
    cv = np.sqrt(sw2).std(axis=0) / np.sqrt(sw2).mean(axis=0)
    info = {"include": list(include), "white_correlation_lags": len(terms.get("white_correlation") or []),
            "white_cv_across_sweeps": {"median": float(np.median(cv)), "max": float(cv.max())}}
    return Sigma, info


def whitener(Sigma: np.ndarray) -> tuple[np.ndarray, dict]:
    """(W, info): the symmetric inverse square root ``Sigma^-1/2``, eigenvalues floored at ``EIGEN_FLOOR`` of the
    largest (a floored direction is reported, never silently amplified)."""
    S = np.asarray(Sigma, float)
    S = 0.5 * (S + S.T)
    w, V = np.linalg.eigh(S)
    floor = EIGEN_FLOOR * w.max()
    n_floored = int(np.sum(w < floor))
    w = np.maximum(w, floor)
    W = (V / np.sqrt(w)) @ V.T
    return W, {"condition": float(w.max() / w.min()), "n_floored": n_floored}


def whiten(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Rows of ``X`` in whitened coordinates: ``X W^T`` (``W`` symmetric)."""
    return np.asarray(X, float) @ np.asarray(W, float).T
