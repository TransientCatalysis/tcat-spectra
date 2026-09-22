"""Read a Bruker OPUS data point table (.dpt) as exported for a transient run.

The layout, as measured on PSU's ``2054_Dosing_20CO_8O2.0.dpt`` (2026-09-21)
and as Gunnar Sly's walkthrough documents it:

* plain comma-separated text, NO header row;
* column 0: the wavenumber axis in cm-1, DESCENDING (spectroscopic convention);
* column 1: the REFERENCE single-beam spectrum I0 -- the background collected
  before the experiment. It is not a frame, and treating it as one yields a
  frame of identically zero absorbance;
* columns 2..: sample single-beam spectra I(nu, t), one per frame, in
  acquisition order. There is no timestamp anywhere in the file; the column
  index IS the time coordinate, and the frame period has to come from the
  instrument owner.

This module changes the CONTAINER only. It does not ratio against the
reference, subtract anything, or reorder the axis; those are transformations
with their own artifacts (tcat-data-standard converters/base.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class DptExport:
    """One .dpt file, as exported.

    ``intensity`` is ``(n_frames, n_wavenumber)`` -- frames along axis 0, the
    orientation the data standard's IR converter stub asks for -- which is the
    TRANSPOSE of the file's column layout. ``wavenumber`` is kept in the file's
    (descending) order so nothing here silently re-sorts an axis.
    """

    wavenumber: np.ndarray       # (n_wn,) cm-1, as stored (descending)
    reference: np.ndarray        # (n_wn,) single-beam I0
    intensity: np.ndarray        # (n_frames, n_wn) single-beam I
    decimals: int                # digits after the point in the intensity text

    @property
    def n_frames(self) -> int:
        return int(self.intensity.shape[0])

    @property
    def quantisation_step(self) -> float:
        """The resolution of the printed intensities. 1e-5 on the PSU export.

        Recorded because it is a floor on the noise nobody would otherwise
        write down: a value printed to five decimals cannot carry a sixth.
        """
        return 10.0 ** (-self.decimals)


def _count_decimals(token: str) -> int:
    token = token.strip()
    if "e" in token.lower():
        raise ValueError(f"scientific notation in a .dpt cell ({token!r}); not the export this reader knows")
    return len(token.split(".")[1]) if "." in token else 0


def read_dpt(path: str | Path) -> DptExport:
    """Read one .dpt. Fails loudly on any shape this reader was not written for."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        first = fh.readline()
    if not first or first.lstrip()[0] not in "0123456789-+.":
        raise ValueError(f"{path.name}: first line is not numeric; a header row is not the .dpt layout")
    tokens = first.rstrip("\n").split(",")
    if len(tokens) < 3:
        raise ValueError(f"{path.name}: {len(tokens)} columns; need wavenumber + reference + >= 1 frame")
    decimals = {_count_decimals(t) for t in tokens[1:]}
    if len(decimals) != 1:
        raise ValueError(f"{path.name}: intensities printed at mixed precision {sorted(decimals)}")

    table = np.loadtxt(path, delimiter=",", dtype=np.float64)
    if table.ndim != 2 or table.shape[1] != len(tokens):
        raise ValueError(f"{path.name}: ragged rows (first row {len(tokens)} columns, table {table.shape})")
    wavenumber = table[:, 0]
    d = np.diff(wavenumber)
    if not (np.all(d < 0) or np.all(d > 0)):
        raise ValueError(f"{path.name}: wavenumber axis is not monotone")
    if np.any(table[:, 1:] <= 0):
        raise ValueError(f"{path.name}: non-positive single-beam intensity; -log10(I/I0) would be undefined")
    return DptExport(
        wavenumber=wavenumber,
        reference=table[:, 1].copy(),
        intensity=np.ascontiguousarray(table[:, 2:].T),
        decimals=decimals.pop(),
    )
