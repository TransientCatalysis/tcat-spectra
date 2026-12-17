"""Band -> species assignment as PROBABILITIES, from two independent kinds of evidence.

1. Position. A literature table of carbonyl classes on supported palladium (and
   the gas envelopes) as WINDOWS with sources; the posterior over classes for a
   band at centre nu is the window's uniform density convolved with a Gaussian
   of width ``position_sigma`` (coverage-dependent dipole shifts, support effects
   and the scale of a DFT frequency are all of that order), normalised over the
   classes. A band that sits between windows says so with a flat posterior rather
   than a confident wrong label.

2. Dynamics. Two bands that carry the same time course up to a scale factor are
   either one species or two species in lockstep; the test is a weighted fit
   a_j(t) = c a_i(t) against the alternative that the two courses are independent,
   compared by BIC under the fit's own sigmas (Birge-inflated, so model misfit
   does not masquerade as evidence). The shared-course probability is the BIC
   weight. Groups are the connected components at probability > 0.5.

Neither is the final word: the review's prototype measured that a STEP experiment
cannot separate surface species by dynamics (their courses are too alike) and that
PRBS-IR is the experiment under which it is identifiable. The numbers here are the
honest present state, and the table of classes is data a spec may override.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr

#: Windows in cm-1. Sources are DOIs in tcat-campaign-ir/docs/references.bib.
CLASSES_CO_ON_PD = [
    {"name": "gas CO2 (nu3)", "lo": 2300.0, "hi": 2390.0, "kind": "gas", "source": "10.1016/j.jqsrt.2021.107949"},
    {"name": "gas CO (P/R envelope)", "lo": 2100.0, "hi": 2190.0, "kind": "gas", "source": "10.1016/j.jqsrt.2021.107949; 10.1016/j.apcata.2015.01.042"},
    {"name": "CO on Pd2+ (cationic)", "lo": 2140.0, "hi": 2180.0, "kind": "surface", "source": "10.1039/ft9928800741; 10.1002/anie.202200434"},
    {"name": "CO on Pd+ / Pd(delta+)", "lo": 2100.0, "hi": 2140.0, "kind": "surface", "source": "10.1039/ft9928800741; 10.1021/acs.jpcc.5c07618"},
    {"name": "linear (atop) CO on Pd0", "lo": 2040.0, "hi": 2100.0, "kind": "surface", "source": "10.1063/1.2101487; 10.1039/b606431k"},
    {"name": "atop CO on low-coordinated / interface Pd0", "lo": 2000.0, "hi": 2040.0, "kind": "surface", "source": "10.1063/1.2101487; 10.1038/s41929-021-00621-1"},
    {"name": "bridged CO on Pd0 (two-fold)", "lo": 1900.0, "hi": 2000.0, "kind": "surface", "source": "10.1063/1.2101487; 10.1039/ft9969203233"},
    {"name": "three-fold hollow CO on Pd0", "lo": 1800.0, "hi": 1900.0, "kind": "surface", "source": "10.1063/1.2101487; 10.1039/b606431k"},
    {"name": "carbonate / formate on the support", "lo": 1200.0, "hi": 1700.0, "kind": "surface", "source": "10.1016/s0920-5861(98)00504-5"},
]

POSITION_SIGMA_CM1 = 12.0


def position_posterior(centre_cm1: float, classes=None, position_sigma: float = POSITION_SIGMA_CM1, prior=None) -> list[dict]:
    """P(class | centre) over the class table, each window a uniform density
    convolved with N(0, position_sigma). Returns the classes with `probability`,
    sorted, most probable first."""
    classes = list(classes or CLASSES_CO_ON_PD)
    s = float(position_sigma)
    like = np.array([(ndtr((c["hi"] - centre_cm1) / s) - ndtr((c["lo"] - centre_cm1) / s)) / (c["hi"] - c["lo"])
                     for c in classes])
    pri = np.ones(len(classes)) if prior is None else np.asarray(prior, float)
    post = like * pri
    total = post.sum()
    post = post / total if total > 0 else np.full(len(classes), 1.0 / len(classes))
    out = [dict(c, probability=float(q)) for c, q in zip(classes, post)]
    out.sort(key=lambda c: -c["probability"])
    return out


def shared_course(a_i, s_i, a_j, s_j) -> dict:
    """Do two area traces share one time course up to a scale? Weighted fit
    a_j = c a_i, BIC against independent courses, probability = the BIC weight.
    Only frames where both sigmas are finite and positive count."""
    a_i, s_i, a_j, s_j = (np.asarray(x, float) for x in (a_i, s_i, a_j, s_j))
    ok = np.isfinite(a_i) & np.isfinite(a_j) & (s_i > 0) & (s_j > 0)
    a_i, s_i, a_j, s_j = a_i[ok], s_i[ok], a_j[ok], s_j[ok]
    F = len(a_i)
    if F < 4 or np.all(a_i == 0) or np.all(a_j == 0):
        return {"probability_shared": float("nan"), "scale": float("nan"), "frames": int(F), "chi2": float("nan")}
    c = float(np.sum(a_i * a_j / s_j ** 2) / max(np.sum(a_i ** 2 / s_j ** 2), 1e-300))
    for _ in range(3):                                   # errors-in-variables: the scale enters the weight
        var = s_j ** 2 + c ** 2 * s_i ** 2
        c = float(np.sum(a_i * a_j / var) / max(np.sum(a_i ** 2 / var), 1e-300))
    var = s_j ** 2 + c ** 2 * s_i ** 2
    chi2 = float(np.sum((a_j - c * a_i) ** 2 / var))
    n_obs = 2 * F
    bic_shared = chi2 + (F + 1) * np.log(n_obs)          # one common course (F values) and a scale
    bic_separate = 0.0 + 2 * F * np.log(n_obs)           # two free courses fit their own data exactly
    dbic = bic_shared - bic_separate
    prob = float(1.0 / (1.0 + np.exp(np.clip(dbic / 2.0, -700, 700))))
    r = float(np.corrcoef(a_i, a_j)[0, 1]) if np.std(a_i) > 0 and np.std(a_j) > 0 else float("nan")
    return {"probability_shared": prob, "scale": c, "frames": int(F), "chi2": chi2, "chi2_per_frame": chi2 / F,
            "delta_bic": float(dbic), "correlation": r}


def dynamic_groups(areas, sigmas, labels, threshold: float = 0.5) -> dict:
    """Pairwise shared-course probabilities and the connected components above threshold.
    ``areas``/``sigmas`` are (F, k) over the k traces (surface bands and gas species alike)."""
    areas = np.asarray(areas, float); sigmas = np.asarray(sigmas, float)
    k = areas.shape[1]
    pairs = {}
    P = np.eye(k)
    for i in range(k):
        for j in range(i + 1, k):
            r = shared_course(areas[:, i], sigmas[:, i], areas[:, j], sigmas[:, j])
            pairs[f"{labels[i]}|{labels[j]}"] = r
            P[i, j] = P[j, i] = 0.0 if not np.isfinite(r["probability_shared"]) else r["probability_shared"]
    # COMPLETE linkage: every pair inside a group must share. Single linkage was
    # tried first and chained two distinguishable courses through a third, noisy
    # band whose wide sigma made it consistent with both (measured: one band read
    # as "shared" with each of two others at P = 1.0 while those two read 0 together).
    unassigned = list(range(k))
    groups: list[list[str]] = []
    while unassigned:
        seed = unassigned.pop(0)
        group = [seed]
        for j in list(unassigned):
            if all(P[i, j] > threshold for i in group):
                group.append(j)
                unassigned.remove(j)
        groups.append([labels[i] for i in group])
    return {"pairs": pairs, "groups": groups, "threshold": threshold, "probability_matrix": P.tolist(),
            "labels": list(labels), "linkage": "complete"}
