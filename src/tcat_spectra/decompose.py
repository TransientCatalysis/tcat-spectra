"""Where, in wavenumber, does time-correlated variance live? numpy only.

The band-discovery stage of Gunnar Sly's walkthrough, one function per idea:

1. ``centred_svd``       -- PCA as the SVD of the mean-centred (frames x wn)
                            matrix. A centred SVD with ``svd_solver='full'`` is
                            exactly what scikit-learn's PCA computes, so no
                            dependency on it; verified to reproduce the
                            walkthrough's components and their variance
                            ratios on its own measured export.
2. ``lag_autocorrelation`` -- the chemistry-vs-noise discriminator: a chemical
                            score trace is smooth (r ~ 1 at small lags), white
                            detector noise is not (r ~ 0 at any lag >= 1).
3. ``saliency``          -- S(nu) = sum_k evr_k |r_k|^2 |V_k(nu)| over the
                            components passing the |r| threshold. Unitless; only
                            its RELATIVE size across wavenumber means anything.
4. ``find_anchors``      -- S(nu) -> a finite list of positions, with a minimum
                            separation that encodes the experiment's resolving
                            power and a prominence floor that rejects ripples on
                            shoulders.

None of this is a differentiation target: the component count and the peak
picker are discrete by nature. Its sensitivity is measured by re-running under
a grid of hyperparameters and reporting anchor stability, which is cheap
(seconds) and honest. The anchors it produces are a HYPOTHESIS about the
sample and leave this library as a model-spec artifact, minted by
``tcat-peaks-ir``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Decomposition:
    scores: np.ndarray       # (n_frames, k)  time traces  U * S
    loadings: np.ndarray     # (n_wn, k)      spectral shapes  V
    evr: np.ndarray          # (k,)           explained variance ratio


def centred_svd(matrix: np.ndarray, explained_variance: float | None = 0.999) -> Decomposition:
    """PCA of ``matrix`` ``(n_frames, n_wn)`` -- a sample is one FRAME.

    ``explained_variance`` in (0, 1) keeps the smallest number of components
    whose cumulative ratio reaches it; ``None`` keeps all. Full SVD, no
    randomisation, so the result is a deterministic function of the input.
    """
    X = np.asarray(matrix, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"expected a 2-D (frames, wavenumber) matrix, got shape {X.shape}")
    Xc = X - X.mean(axis=0, keepdims=True)
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    total = float(np.sum(s ** 2))
    evr = s ** 2 / total if total > 0 else np.zeros_like(s)
    if explained_variance is None:
        k = len(s)
    else:
        if not 0.0 < explained_variance < 1.0:
            raise ValueError("explained_variance must be in (0, 1) or None")
        k = int(np.searchsorted(np.cumsum(evr), explained_variance)) + 1
        k = min(k, len(s))
    return Decomposition(scores=U[:, :k] * s[:k], loadings=Vt[:k].T.copy(), evr=evr[:k].copy())


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation with a guard against a zero-variance input."""
    a = (a - a.mean()) / (a.std() + 1e-12)
    b = (b - b.mean()) / (b.std() + 1e-12)
    return float(np.mean(a * b))


def lag_autocorrelation(scores: np.ndarray, lag: int) -> np.ndarray:
    """``r_k(lag)`` for every column of ``scores``; 0.0 where the trace is shorter than the lag."""
    lag = int(lag)
    if lag < 1:
        raise ValueError("lag must be >= 1")
    out = np.zeros(scores.shape[1])
    for k in range(scores.shape[1]):
        s = scores[:, k]
        out[k] = pearson(s[:-lag], s[lag:]) if lag < len(s) else 0.0
    return out


def autocorrelation_function(trace: np.ndarray, lag_max: int) -> np.ndarray:
    """Normalised autocorrelation at lags 0..lag_max, for inspecting the lag choice."""
    x = trace - trace.mean()
    den = float(np.dot(x, x))
    return np.array([np.dot(x[: len(x) - L], x[L:]) / den for L in range(lag_max + 1)])


@dataclass(frozen=True)
class Saliency:
    values: np.ndarray            # (n_wn,)
    weights: np.ndarray           # (k,) evr_k * |r_k|^2
    r: np.ndarray                 # (k,)
    kept: np.ndarray              # (k,) bool -- passed the |r| threshold
    decomposition: Decomposition


def saliency(matrix: np.ndarray, *, explained_variance: float = 0.999, lag: int = 10,
             r_threshold: float = 0.1, r_power: float = 2.0) -> Saliency:
    """S(nu) = sum_{k: |r_k| > r_threshold} evr_k |r_k|^r_power |V_k(nu)|.

    The absolute value on the loading is essential: PC sign is arbitrary and a
    band that DECAYS has a negative loading and is as real as one that grows.
    """
    dec = centred_svd(matrix, explained_variance)
    r = lag_autocorrelation(dec.scores, lag)
    weights = dec.evr * np.abs(r) ** r_power
    kept = np.abs(r) > r_threshold
    S = np.zeros(dec.loadings.shape[0])
    for k in np.flatnonzero(kept):
        S += weights[k] * np.abs(dec.loadings[:, k])
    return Saliency(values=S, weights=weights, r=r, kept=kept, decomposition=dec)


#: What the prominence floor of ``find_anchors`` is a fraction OF.
#:
#: ``median`` is the source walkthrough's rule and the default: the floor is a
#: fraction of the MEDIAN saliency. It reads as intended where bands fill the
#: axis, so that the median is a typical band's saliency. Where they do not --
#: one or two bands on an otherwise empty window -- the median is the noise
#: level, a tenth of it is below every ripple, and every ripple that clears the
#: minimum separation is returned as an anchor.
#:
#: ``max`` makes the floor a fraction of the LARGEST saliency: a peak is kept
#: when it stands at least that fraction of the strongest feature's height above
#: its surroundings, whatever the rest of the axis holds. It cannot return a
#: ripple beside a band, and it cannot find a band much weaker than the
#: strongest one; that is what the per-regime discovery and the BIC count are for.
PROMINENCE_REFERENCES = ("median", "max")


def find_anchors(wavenumber: np.ndarray, values: np.ndarray, *, min_separation: float = 20.0,
                 prominence_fraction: float = 0.1, prominence_reference: str = "median") -> np.ndarray:
    """Peak positions of ``values(wavenumber)``, ascending in wavenumber.

    ``min_separation`` is in wavenumber units and is converted with the MEDIAN
    absolute spacing, because the axis may be descending and need not be
    uniform. ``prominence_fraction`` multiplies the median of ``values``, or
    their maximum under ``prominence_reference="max"`` (``PROMINENCE_REFERENCES``).
    """
    from scipy.signal import find_peaks

    if prominence_reference not in PROMINENCE_REFERENCES:
        raise ValueError(f"prominence_reference must be one of {PROMINENCE_REFERENCES}, "
                         f"got {prominence_reference!r}")
    wavenumber = np.asarray(wavenumber, dtype=float)
    values = np.asarray(values, dtype=float)
    dx = float(np.median(np.abs(np.diff(wavenumber))))
    distance = int(np.ceil(min_separation / dx))
    reference = float(np.median(values)) if prominence_reference == "median" else float(np.max(values))
    idx, _ = find_peaks(values, distance=distance, prominence=reference * prominence_fraction)
    return np.sort(wavenumber[idx])


def nearest_distances(positions: np.ndarray) -> np.ndarray:
    """Distance from each SORTED position to its nearest neighbour; endpoints take their one gap."""
    x = np.asarray(positions, dtype=float)
    n = len(x)
    if n <= 1:
        return np.zeros(n)
    gaps = np.diff(x)
    out = np.empty(n)
    out[0], out[-1] = gaps[0], gaps[-1]
    if n > 2:
        out[1:-1] = np.minimum(gaps[:-1], gaps[1:])
    return out


#: The spacing a LONE band is given, in cm-1. Every box in this library is sized
#: from a band's distance to its nearest neighbour (centre within a fraction of
#: it, width up to a multiple of it), and a lone band has no neighbour: its
#: nearest distance is zero, and boxes sized from zero are empty. So a lone band
#: takes this declared spacing instead -- with the default fractions, a centre
#: box of +/- 12.5 cm-1 and a width of up to 100 cm-1. A constant of the
#: source, so it is hashed through every tool's digest; one number for the
#: fitters AND for the boxes a discovery writes into a specification, which
#: used to disagree (the fitters had it inline, three times; the writer did not).
LONE_BAND_SPACING_CM1 = 50.0


def band_spacing(positions: np.ndarray) -> np.ndarray:
    """The spacing each band's boxes are sized from: ``nearest_distances``, and
    ``LONE_BAND_SPACING_CM1`` for a band with no neighbour."""
    x = np.asarray(positions, dtype=float)
    if len(x) == 1:
        return np.array([LONE_BAND_SPACING_CM1])
    return nearest_distances(x)


def width_spacing(positions: np.ndarray) -> np.ndarray:
    """The spacing a band's WIDTH box is sized from: ``band_spacing``, capped at
    ``LONE_BAND_SPACING_CM1``.

    A band far from every neighbour used to take a width box of fwhm_ceiling times
    the distance to that neighbour -- hundreds of cm-1 for a bridge-bonded band
    well below the atop bands -- so on frames where the band is ABSENT the fit
    filled the box with a broad, low pedestal and reported its area as signal.
    Distance to a neighbour says how much room a band has, not how broad it can
    be; past the lone-band spacing a band is as alone as a lone band, so it takes
    the lone band's width box. The centre box keeps the full spacing: a band that
    shifts with coverage needs the room, and an absent band cannot invent area by
    moving.
    """
    return np.minimum(band_spacing(positions), LONE_BAND_SPACING_CM1)


# ------------------------------------------------- maximum autocorrelation factors

def maf(matrix: np.ndarray, n_components: int | None = None, n_pcs: int = 20) -> Decomposition:
    """Maximum autocorrelation factors (Switzer & Green 1984; Larsen, J. Chemom. 2002,
    10.1002/cem.743): the linear combinations of the wavenumber channels whose time
    courses are MOST autocorrelated, ordered by autocorrelation instead of variance.

    Solves the generalised eigenproblem  Sigma_D v = lambda Sigma v  with Sigma the
    covariance of the centred frames and Sigma_D the covariance of their lag-1
    differences; the lag-1 autocorrelation of factor v is 1 - lambda/2, so the
    smallest lambda is the smoothest factor. This is the exact solution of the
    criterion the PCA-then-reweight saliency approximates, and the literature-native
    form of "chemistry is smooth in time, noise is not".

    Returned in the `Decomposition` shape: `scores` (frames x k) are the factor time
    courses, `loadings` (wn x k) the factor directions (unit norm, so |loading| is a
    spectrum-like shape), and `evr` holds the factor AUTOCORRELATIONS, not variance
    ratios -- the field is reused so the saliency code path is shared, and the
    caller must not read it as variance.
    """
    X = np.asarray(matrix, dtype=np.float64)
    Xc = X - X.mean(axis=0, keepdims=True)
    n_t, n_w = Xc.shape
    # Work in the leading PCA subspace (`n_pcs` components), then solve the small
    # generalised problem there. Restricting the search space is not a shortcut: in
    # the full wavenumber space the maximisation finds chance autocorrelations of
    # pure noise (measured: rho 0.57 for white noise in 120 dimensions over 600
    # frames), and Sigma is singular there anyway.
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    keep = (s > s[0] * 1e-8)
    keep[n_pcs:] = False
    U, s, Vt = U[:, keep], s[keep], Vt[keep]
    T = U * s                                  # scores in the PCA basis (frames x r)
    Sigma = np.cov(T, rowvar=False)
    D = np.diff(T, axis=0)
    Sigma_D = np.cov(D, rowvar=False)
    from scipy.linalg import eigh

    lam, W = eigh(Sigma_D, Sigma)               # ascending lambda = descending autocorrelation
    rho = 1.0 - lam / 2.0
    k = len(lam) if n_components is None else min(n_components, len(lam))
    W = W[:, :k]
    scores = T @ W                               # (frames x k)
    loadings = (Vt.T @ W)                        # (wn x k)
    norms = np.linalg.norm(loadings, axis=0)
    loadings = loadings / norms
    scores = scores * norms
    return Decomposition(scores=scores, loadings=loadings, evr=rho[:k].copy())


def saliency_maf(matrix: np.ndarray, *, n_components: int = 5, r_threshold: float = 0.1,
                 r_power: float = 2.0) -> Saliency:
    """S(nu) = sum_k var_k * rho_k^power |V_k(nu)| over the `n_components` most
    autocorrelated factors with rho_k > r_threshold, var_k their share of the
    retained variance -- the MAF twin of `saliency`."""
    dec = maf(matrix, n_components)
    var = dec.scores.var(axis=0)
    var = var / var.sum()
    r = dec.evr
    weights = var * np.abs(r) ** r_power
    kept = np.abs(r) > r_threshold
    S = np.zeros(dec.loadings.shape[0])
    for k in np.flatnonzero(kept):
        S += weights[k] * np.abs(dec.loadings[:, k])
    return Saliency(values=S, weights=weights, r=r, kept=kept, decomposition=dec)


def segment_frames(matrix: np.ndarray, *, min_fraction: float = 0.05, n_components: int = 2,
                   max_segments: int = 6, k_mad: float = 5.0) -> list[tuple[int, int]]:
    """Split a run into regimes wherever its leading time traces are in transit.

    A discovery run over a whole experiment weights every frame by its variance,
    so a species present only in one regime (after a switch, during a dose) can
    fall under the prominence floor of the whole-run saliency. Segmenting first
    and discovering per segment removes that bias without anyone naming the
    regimes by hand.

    The criterion is physical rather than statistical: a regime is a stretch in
    which the spectrum is quasi-steady, a transition is a stretch in which it
    moves. The traces are the leading ``n_components`` centred-SVD scores plus the
    total absorbance, standardised; the SPEED is the norm of their frame-to-frame
    change, smoothed over the minimum segment length; frames are "in transit"
    where the smoothed speed exceeds the run's median speed by ``k_mad`` robust
    standard deviations. Steady runs and transit runs shorter than
    ``min_fraction`` of the frames are merged into their neighbours, the result is
    capped at ``max_segments`` by merging the shortest, and the segments are
    returned as half-open ``(start, stop)`` pairs covering the run in order.

    Why not a change-point model: piecewise-constant and piecewise-linear BIC
    segmentation were both tried and both cut every ramp into slivers of the
    minimum length, because a ramp is neither constant nor straight and the
    residual it leaves is far above the noise floor. An experiment that is one
    long transient (a PRBS run) has a large median speed and comes back whole,
    which is the right answer: it has one regime.
    """
    X = np.asarray(matrix, dtype=float)
    F = X.shape[0]
    if F < 6:
        return [(0, F)]
    dec = centred_svd(X)
    k = min(n_components, dec.scores.shape[1])
    traces = np.column_stack([dec.scores[:, :k], X.sum(axis=1)])
    traces = (traces - traces.mean(axis=0)) / np.maximum(traces.std(axis=0), 1e-12)
    min_len = max(int(np.ceil(min_fraction * F)), 3)
    w = max(min_len // 2, 1)
    kernel = np.ones(w) / w

    def running_mean(v):
        return np.convolve(np.pad(v, (w // 2, w - 1 - w // 2), mode="edge"), kernel, mode="valid")

    # Smooth the traces BEFORE differencing: the speed of a noisy trace is set by
    # its noise, and on a baseline-corrected movie (a lower envelope of the noise)
    # that floor reached the transit speed itself. A run's regimes are a property
    # of its slow motion; the running mean over half the minimum segment keeps it.
    traces = np.column_stack([running_mean(traces[:, j]) for j in range(traces.shape[1])])
    speed = np.linalg.norm(np.diff(traces, axis=0), axis=1)
    smooth = running_mean(speed)
    med = float(np.median(smooth))
    mad = float(np.median(np.abs(smooth - med))) * 1.4826
    transit = smooth > med + k_mad * max(mad, 1e-12)
    transit = np.concatenate([transit, transit[-1:]])            # speed has F-1 entries; the last frame follows its neighbour
    # runs of equal state
    bounds = [0] + [i for i in range(1, F) if transit[i] != transit[i - 1]] + [F]
    segs = [[bounds[i], bounds[i + 1]] for i in range(len(bounds) - 1)]
    # merge runs shorter than min_len into the shorter neighbour, then cap the count
    def merge_shortest(segs, pred):
        while len(segs) > 1:
            lengths = [b - a for a, b in segs]
            i = int(np.argmin(lengths))
            if not pred(lengths[i], len(segs)):
                return segs
            if i == 0:
                segs[1][0] = segs[0][0]; del segs[0]
            elif i == len(segs) - 1:
                segs[-2][1] = segs[-1][1]; del segs[-1]
            else:
                left, right = segs[i - 1], segs[i + 1]
                if (left[1] - left[0]) <= (right[1] - right[0]):
                    left[1] = segs[i][1]
                else:
                    right[0] = segs[i][0]
                del segs[i]
        return segs
    segs = merge_shortest(segs, lambda length, n: length < min_len)
    segs = merge_shortest(segs, lambda length, n: n > max_segments)
    return [(int(a), int(b)) for a, b in segs]
