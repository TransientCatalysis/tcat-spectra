"""The spectral stack: what a modality-agnostic analysis tool reads, whatever wrote the container.

Decomposition and demodulation need the same few things from any time-resolved spectroscopy run: rows of
spectra on one ascending axis, when each row (and each point) was measured, and what is known about the noise.
Before 2026-12-16 both tools read only the XAS container (``tcat-xafs/xas-mu-stack/1``); the PI asked for them
to take any spectral stack, with the reader here, beside the containers it reads.

``read_stack(directory)`` opens an artifact directory (its ``dataset.json`` and one recognised ``.zarr.zip``)
and returns ``(document, SpectralStack)``. Adapters, by what the container says it is:

* ``tcat-xafs/xas-mu-stack/1`` (``tcat-xas-normalize``): axis = photon energy (eV); arrays ``flat`` (default),
  ``norm``, ``mu``; per-point times ``time_s``; ``sigma``/``sigma_white`` of ``flat`` and the noise model's
  ``terms``; the nuisance Jacobian ``dflat_dphi``; reference point E0 (``e0_eV``). Read from the raw arrays,
  so this library does not import the XAS one.
* the 2-D spectral container (``tcat_spectra_layout`` 1, e.g. ``tcat-calibrate-ir``'s absorbance): axis =
  wavenumber (cm-1), turned ascending; one array ``values``; ``noise_sigma`` (per wavenumber) as every row's
  sigma, all of it white, with an AR(1) correlation of the stated length (``attrs.noise.
  correlation_length_samples``) along the axis index. Times: an extra array ``time_s`` (one per frame), else
  ``attrs.frame_period_s`` with ``attrs.t0_unix``, else NONE -- the export carries no timestamps, and a tool
  that needs a clock refuses rather than inventing one.

A stack is a VIEW: it is never written. Containers keep their own layouts and writers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .container import AXIS_NAME

MU_STACK_LAYOUT = "tcat-xafs/xas-mu-stack/1"
#: lags of the AR(1) white correlation built for a container that states only a correlation length
AR1_MAX_LAG = 40


@dataclass
class SpectralStack:
    axis: np.ndarray                       # (n_x,) strictly ascending
    axis_quantity: str                     # "photon_energy" | "wavenumber" | ...
    axis_units: str                        # "eV" | "cm-1" | ...
    arrays: dict                           # name -> (n_s, n_x) rows
    default_array: str                     # what ``array="default"`` means for this container
    scan: np.ndarray                       # (n_s,) acquisition index of each row in its source
    time: np.ndarray | None = None         # (n_s, n_x) unix s per point, or None (no clock)
    sigma: np.ndarray | None = None        # (n_s, n_x) 1-sigma of ``noise_array``, or None
    noise_array: str | None = None         # which array ``sigma`` describes
    sigma_white: np.ndarray | None = None  # (n_s, n_x) the uncorrelated part of sigma, or None
    noise_model: dict | None = None        # the writer's noise-model record (its ``terms`` build the covariance)
    nuisance_jacobian: np.ndarray | None = None   # (n_phi, n_s, n_x) d(noise_array)/d(nuisance), or None
    nuisances: list | None = None         # one record per Jacobian row
    reference_point: float | None = None   # an axis origin for relative windows (XAS: E0), or None
    reference_name: str | None = None      # what it is ("e0_eV")
    attrs: dict = field(default_factory=dict)   # the container's own attrs, untouched
    source_layout: str = ""
    axis_name: str = "axis"                # the array name a tool writes this axis under

    def __post_init__(self) -> None:
        self.axis = np.asarray(self.axis, dtype=np.float64)
        if self.axis.ndim != 1 or np.any(np.diff(self.axis) <= 0):
            raise ValueError("axis must be a strictly ascending 1-D grid")
        if not self.arrays:
            raise ValueError("a stack needs at least one array of rows")
        if self.default_array not in self.arrays:
            raise ValueError(f"default_array {self.default_array!r} is not one of {sorted(self.arrays)}")
        n_x = self.axis.size
        shapes = {k: np.shape(v) for k, v in self.arrays.items()}
        n_s = next(iter(shapes.values()))[0] if shapes else 0
        for k, s in shapes.items():
            if s != (n_s, n_x):
                raise ValueError(f"array {k} {s} does not match ({n_s}, {n_x})")
        self.arrays = {k: np.asarray(v, dtype=np.float64) for k, v in self.arrays.items()}
        self.scan = np.asarray(self.scan, dtype=np.int64)
        if self.scan.shape != (n_s,):
            raise ValueError(f"scan {self.scan.shape} must be ({n_s},)")
        if self.time is not None:
            self.time = np.asarray(self.time, dtype=np.float64)
            if self.time.shape != (n_s, n_x):
                raise ValueError(f"time {self.time.shape} does not match ({n_s}, {n_x})")
        if self.sigma is not None:
            if self.noise_array not in self.arrays:
                raise ValueError(f"sigma describes noise_array {self.noise_array!r}, not one of {sorted(self.arrays)}")
            self.sigma = np.asarray(self.sigma, dtype=np.float64)
            if self.sigma.shape != (n_s, n_x):
                raise ValueError(f"sigma {self.sigma.shape} does not match ({n_s}, {n_x})")
        if self.sigma_white is not None:
            if self.sigma is None:
                raise ValueError("sigma_white without sigma: the white part is a part of a noise model")
            self.sigma_white = np.asarray(self.sigma_white, dtype=np.float64)
            if self.sigma_white.shape != (n_s, n_x):
                raise ValueError(f"sigma_white {self.sigma_white.shape} does not match ({n_s}, {n_x})")

    @property
    def n_spectra(self) -> int:
        return int(self.scan.size)

    @property
    def t_mid(self) -> np.ndarray | None:
        """One time per row (the mean of its per-point times), or None when the container has no clock."""
        return None if self.time is None else self.time.mean(axis=1)

    @property
    def noise_terms(self) -> dict | None:
        return (self.noise_model or {}).get("terms")

    def array(self, name: str) -> np.ndarray:
        """Rows of ``name``; ``"default"`` is the container's analysis default."""
        key = self.default_array if name == "default" else name
        if key not in self.arrays:
            raise ValueError(f"array={name!r}: this stack ({self.source_layout}) holds {sorted(self.arrays)} "
                             f"(default {self.default_array!r})")
        return self.arrays[key]

    def resolve(self, name: str) -> str:
        return self.default_array if name == "default" else name


# --- adapters --------------------------------------------------------------------------------------

def from_mu_arrays(arrays: dict, attrs: dict) -> SpectralStack:
    """The XAS mu-stack (``tcat-xafs/xas-mu-stack/1``), read from its raw arrays."""
    attrs = {k: v for k, v in attrs.items() if k != "layout"}
    nm = attrs.get("noise_model")
    return SpectralStack(
        axis=arrays["energy_eV"], axis_quantity="photon_energy", axis_units="eV",
        arrays={k: arrays[k] for k in ("flat", "norm", "mu")}, default_array="flat",
        scan=arrays["scan_index"], time=arrays["time_s"],
        sigma=arrays.get("sigma"), noise_array="flat" if arrays.get("sigma") is not None else None,
        sigma_white=arrays.get("sigma_white"), noise_model=nm,
        nuisance_jacobian=arrays.get("dflat_dphi"), nuisances=attrs.get("nuisances"),
        reference_point=float(attrs["e0_eV"]) if attrs.get("e0_eV") is not None else None,
        reference_name="e0_eV" if attrs.get("e0_eV") is not None else None,
        attrs=attrs, source_layout=MU_STACK_LAYOUT, axis_name="energy_eV")


def from_spectral_arrays(sa) -> SpectralStack:
    """The 2-D spectral container (``tcat_spectra.container.SpectralArrays``), e.g. an IR absorbance run."""
    wn = np.asarray(sa.wavenumber, float)
    order = np.argsort(wn)
    if np.any(np.diff(wn[order]) <= 0):
        raise ValueError("the wavenumber axis has repeated values")
    values = np.asarray(sa.values, float)[:, order]
    n_s, n_x = values.shape
    attrs = dict(sa.attrs)
    time = None
    if "time_s" in sa.extra:
        t = np.asarray(sa.extra["time_s"], float)
        if t.shape != (n_s,):
            raise ValueError(f"extra array time_s {t.shape} must be one time per frame ({n_s},)")
        time = np.repeat(t[:, None], n_x, axis=1)
    elif attrs.get("frame_period_s") is not None and attrs.get("t0_unix") is not None:
        t = float(attrs["t0_unix"]) + float(attrs["frame_period_s"]) * np.asarray(sa.frame, float)
        time = np.repeat(t[:, None], n_x, axis=1)
    sigma = sigma_white = noise_model = None
    if "noise_sigma" in sa.extra:
        s = np.asarray(sa.extra["noise_sigma"], float)
        if s.shape != (n_x,):
            raise ValueError(f"noise_sigma {s.shape} must be one sigma per axis point ({n_x},)")
        sigma = np.repeat(s[order][None, :], n_s, axis=0)
        sigma_white = sigma
        noise = attrs.get("noise") or {}
        L = noise.get("correlation_length_samples")
        r = [1.0] if not L or float(L) <= 0 else list(np.exp(-np.arange(AR1_MAX_LAG) / float(L)))
        noise_model = {"terms": {"white_correlation": r},
                       "source": "the container's noise_sigma (all white) with an AR(1) correlation of length "
                                 f"{L} samples along the axis index" if L else
                                 "the container's noise_sigma (all white), no correlation stated",
                       "writer": noise}
    return SpectralStack(
        axis=wn[order], axis_quantity="wavenumber", axis_units="cm-1",
        arrays={"values": values}, default_array="values", scan=sa.frame, time=time,
        sigma=sigma, noise_array="values" if sigma is not None else None, sigma_white=sigma_white,
        noise_model=noise_model, attrs={**attrs, "quantity": sa.quantity}, source_layout="tcat-spectra/2d/1",
        axis_name=AXIS_NAME)


def read_stack(directory: str | Path) -> tuple[dict, SpectralStack]:
    """(dataset document, stack) for an artifact directory; ``ValueError`` naming what is wrong."""
    from .container import read_arrays, read_spectra

    directory = Path(directory)
    p = directory / "dataset.json"
    if not p.exists():
        raise ValueError(f"{directory.name}: no dataset.json (not a dataset artifact)")
    doc = json.loads(p.read_text(encoding="utf-8"))
    found = []
    for path in sorted(directory.glob("*.zarr.zip")):
        arrays, attrs = read_arrays(path)
        if attrs.get("layout") == MU_STACK_LAYOUT:
            found.append(("mu", path, arrays, attrs))
        elif attrs.get("tcat_spectra_layout") == 1:
            found.append(("2d", path, None, None))
    if len(found) != 1:
        raise ValueError(f"{doc.get('dataset_id')}: expected one spectral container ({MU_STACK_LAYOUT}, or the 2-D "
                         f"spectral container), found {len(found)}")
    kind, path, arrays, attrs = found[0]
    stack = from_mu_arrays(arrays, attrs) if kind == "mu" else from_spectral_arrays(read_spectra(path))
    return doc, stack
