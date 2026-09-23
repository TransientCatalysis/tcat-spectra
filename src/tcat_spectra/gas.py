"""Gas-phase CO and CO2 as SPECIES, not as pairs of bands.

In a DRIFTS cell the gas above the bed shows its rovibrational envelope: the CO
fundamental centred at 2143 cm-1 with P and R branch maxima near 2115 and 2175,
and the CO2 nu3 band centred at 2349 with maxima near 2335 and 2360. A peak
picker reports each envelope as two bands, and a per-band fit then reports two
areas that rise and fall together (measured on the 2054 export: correlation 0.95
to 0.97 within each pair). One species, one amplitude, one width is the model.

The envelope is synthesised from the line positions of a linear rotor with
different rotational constants in the two vibrational states,
R(J): nu0 + 2B' + (3B' - B'')J + (B' - B'')J^2 and P(J): nu0 - (B' + B'')J + (B' - B'')J^2,
with Boltzmann populations at T and the Honl-London factors, convolved with a
Gaussian of instrumental width. Constants (CO: nu0 2143.27, B'' 1.9225, B' 1.9050
cm-1; CO2 nu3: nu0 2349.14, B'' 0.39021, B' 0.38714 cm-1, even J only in the ground
state by nuclear-spin statistics) -- HITRAN2020 (Gordon et al. 2022, 10.1016/j.jqsrt.2021.107949) is
the source of record for line-by-line intensities when the project has an API
key; this closed form reproduces the envelope shape to the level a 1.3 cm-1
sampling resolves and is what ships with the library.
"""

from __future__ import annotations

import numpy as np

K_B_CM = 0.6950348  # Boltzmann constant in cm-1 / K

SPECIES = {
    "co": {"nu0": 2143.27, "B": 1.9225, "Bp": 1.9050, "even_only": False, "label": "gas CO"},
    "co2": {"nu0": 2349.14, "B": 0.39021, "Bp": 0.38714, "even_only": True, "label": "gas CO2"},
}


def _lines(species: str, j_max: int = 60):
    """Temperature-independent part: line positions and the Honl-London x degeneracy
    factors for the P and R branches, with the rotational energy of each lower state."""
    s = SPECIES[species]
    nu0, B, Bp = s["nu0"], s["B"], s["Bp"]
    J = np.arange(0, j_max + 1)
    if s["even_only"]:
        J = J[J % 2 == 0]
    # R branch: J -> J+1, Honl-London (J+1); P branch: J -> J-1, factor J (J >= 1)
    pos_R = nu0 + 2 * Bp + (3 * Bp - B) * J + (Bp - B) * J ** 2
    Jp = J[J >= 1]
    pos_P = nu0 - (Bp + B) * Jp + (Bp - B) * Jp ** 2
    pos = np.concatenate([pos_P, pos_R])
    hl = np.concatenate([Jp.astype(float), (J + 1).astype(float)])
    E = B * np.concatenate([Jp * (Jp + 1), J * (J + 1)]).astype(float)
    return pos, hl, E


def line_list(species: str, T: float = 300.0, j_max: int = 60):
    """(positions, relative intensities) for the P and R branches at temperature T. numpy."""
    pos, hl, E = _lines(species, j_max)
    inten = hl * np.exp(-E / (K_B_CM * T))
    return pos, inten / inten.max()


def envelope(wavenumber, species: str, *, T: float = 300.0, width: float = 4.0):
    """Unit-maximum envelope of `species` on `wavenumber`, Gaussian-broadened to FWHM `width`.
    Differentiable in T and width (the summation is a fixed set of lines)."""
    from ._jax import jnp

    pos, hl, E = _lines(species)
    inten = jnp.asarray(hl) * jnp.exp(-jnp.asarray(E) / (K_B_CM * jnp.asarray(T)))   # traceable in T
    x = jnp.asarray(wavenumber)[:, None]
    sig = jnp.asarray(width) / (2 * np.sqrt(2 * np.log(2)))
    prof = (inten[None, :] * jnp.exp(-0.5 * ((x - jnp.asarray(pos)[None, :]) / sig) ** 2)).sum(axis=1)
    return prof / jnp.max(prof)


def branch_maxima(species: str, T: float = 300.0, width: float = 4.0, n: int = 4001):
    """Wavenumbers of the P and R maxima, for matching picked anchors to a species."""
    s = SPECIES[species]
    wn = np.linspace(s["nu0"] - 120, s["nu0"] + 120, n)
    prof = np.asarray(envelope(wn, species, T=T, width=width))
    left, right = wn < s["nu0"], wn > s["nu0"]
    return float(wn[left][np.argmax(prof[left])]), float(wn[right][np.argmax(prof[right])])
