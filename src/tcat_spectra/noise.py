"""A noise model for the absorbance, from the data that already contains one.

Every interval this chain reports is conditional on a noise level, and until now
that level was `unknown`: a post-hoc residual scale that conflates model error with
measurement error. The export supplies a better estimate for free. Before the gas
switch the surface is static, so the pre-step frames are REPLICATES of one spectrum
and their scatter is the frame-to-frame noise -- per wavenumber, with its
correlation along the axis. Two things it cannot see, and says so: the reference
spectrum's own noise, which enters every frame identically (a common-mode offset
that frame differences cancel; it is carried instead as a prior on the
reference-sensitivity column, `sigma_reference`), and the quantisation floor of the
printed intensities, which is added in quadrature.

Weighting a factorisation by per-element uncertainty is Paatero & Tapper's positive
matrix factorisation (Environmetrics 1994, 10.1002/env.3170050203); here the same
weights enter a band fit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class NoiseModel:
    sigma: np.ndarray            # (n_wn,) frame-to-frame standard deviation of absorbance
    quiet_frames: tuple[int, int]  # inclusive first, exclusive last frame used
    n_quiet: int
    correlation_length: float    # e-folding lag, in wavenumber samples, of the residual autocorrelation
    quantisation_sigma: float    # the floor from the printed precision, in absorbance units
    mean_sigma: float
    sigma_reference: np.ndarray  # (n_wn,) prior width for a reference-spectrum error, in log10 units


def quiet_frames(A: np.ndarray, *, fraction: float = 0.1, min_frames: int = 20) -> tuple[int, int]:
    """The frames before the first change: from 0 to the frame where the total
    BASELINE-CORRECTED absorbance first exceeds `fraction` of its later plateau
    (median of the upper half). Corrected, because the raw total drifts from frame
    0 and would call the very first frames the change. Refuses with a clear
    message when fewer than `min_frames` qualify."""
    from .baseline import correct_frames

    tot = correct_frames(np.asarray(A), "rubberband").sum(axis=1)
    plateau = np.median(np.sort(tot)[len(tot) // 2:])
    base = np.median(tot[: max(min_frames, len(tot) // 20)])
    on = int(np.argmax(tot > base + fraction * (plateau - base)))
    if on < min_frames:
        raise ValueError(f"only {on} frames precede the first change; need >= {min_frames} replicates "
                         "to estimate the noise. Pass the quiet window explicitly.")
    return 0, on


def estimate(A: np.ndarray, *, frames: tuple[int, int] | None = None, quantisation_step: float = 1e-5,
             intensity_scale: float = 0.5) -> NoiseModel:
    """Per-wavenumber noise from replicate frames.

    `quantisation_step` is the printed precision of the single-beam intensity and
    `intensity_scale` a typical intensity, so the floor in absorbance units is
    step / (ln 10 * I) / sqrt(12) per spectrum -- uniform rounding error, propagated
    through -log10.
    """
    A = np.asarray(A, dtype=float)
    lo, hi = frames if frames is not None else quiet_frames(A)
    Q = A[lo:hi]
    # Differences of consecutive replicates cancel any slow drift of the baseline
    # (which a plain scatter about the mean would count as noise); var(A_t+1 - A_t)
    # is twice the per-frame variance for independent frames.
    resid = np.diff(Q, axis=0) / np.sqrt(2.0)
    sigma = np.sqrt(np.mean(resid ** 2, axis=0))
    # residual autocorrelation along the wavenumber axis, averaged over frames
    r = resid - resid.mean(axis=1, keepdims=True)
    num = np.mean(np.sum(r[:, 1:] * r[:, :-1], axis=1))
    den = np.mean(np.sum(r * r, axis=1))
    rho1 = float(num / den) if den > 0 else 0.0
    corr_len = float(-1.0 / np.log(rho1)) if 0 < rho1 < 1 else 0.0
    q_sigma = quantisation_step / (np.log(10.0) * intensity_scale) / np.sqrt(12.0)
    sigma_total = np.sqrt(sigma ** 2 + q_sigma ** 2)
    # A reference error d(log10 I0) enters every frame as +dA; its width is unknown from
    # frame differences, so the prior is the same instrument's per-spectrum noise.
    sigma_ref = sigma_total.copy()
    return NoiseModel(sigma=sigma_total, quiet_frames=(lo, hi), n_quiet=int(hi - lo), correlation_length=corr_len,
                      quantisation_sigma=float(q_sigma), mean_sigma=float(sigma_total.mean()), sigma_reference=sigma_ref)


def effective_n(n: int, correlation_length: float) -> float:
    """Effective number of independent residuals along one spectrum: n / (1 + 2 sum_k rho^k)
    for an AR(1) with rho = exp(-1/L), the correction a profile threshold needs (the
    kinetics stack applies the same to autocorrelated time residuals)."""
    if correlation_length <= 0:
        return float(n)
    rho = np.exp(-1.0 / correlation_length)
    return float(n * (1 - rho) / (1 + rho))
