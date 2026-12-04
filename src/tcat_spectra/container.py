"""The 2-D spectral container: one Zarr ZipStore file per artifact.

Every other dataset in the framework is a tidy CSV whose ``channels`` are keyed
by column. A transient IR run is a ``(frames x wavenumber)`` matrix and hundreds
of columns cannot each be a declared channel. The data standard anticipated this:
``manifest-entry.format`` includes ``zarr`` with a ``shape`` field and a dataset's
channels may be keyed "by array (zarr) name" -- but nothing had ever written one.
This module is that writer and reader.

Layout of the group (array names ARE the channel keys):

    values[frame, wavenumber]          the spectra; attrs['quantity'] says what
    wavenumber_cm-1[wavenumber]        the axis, in the export's order
    frame[frame]                       frame index (time coordinate until a
                                       frame period is known)
    reference_intensity[wavenumber]    optional: the I0 column of the export

A ZIP is ONE file, so a manifest entry carries one sha256 and the bytes host
anywhere a file can. The write is DETERMINISTIC -- fixed ZIP timestamps,
sorted member order, a deterministic codec -- so re-running a converter on the
same input yields the same bytes and the same checksum, and CI can regenerate a
canonical file and diff it (generated files are regenerated, never edited by hand).
"""

from __future__ import annotations

import json
import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

AXIS_NAME = "wavenumber_cm-1"
FRAME_NAME = "frame"
VALUES_NAME = "values"
REFERENCE_NAME = "reference_intensity"

#: A fixed ZIP timestamp. ZIP has no "no timestamp"; 1980-01-01 is its epoch.
_EPOCH = (1980, 1, 1, 0, 0, 0)


@dataclass
class SpectralArrays:
    wavenumber: np.ndarray                   # (n_wn,)
    values: np.ndarray                       # (n_frames, n_wn)
    quantity: str                            # e.g. "single_beam_intensity", "absorbance"
    frame: np.ndarray | None = None          # (n_frames,) int; default arange
    reference: np.ndarray | None = None      # (n_wn,)
    attrs: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)  # name -> array over the wavenumber axis (e.g. noise_sigma)

    def __post_init__(self) -> None:
        self.wavenumber = np.asarray(self.wavenumber, dtype=np.float64)
        self.values = np.asarray(self.values, dtype=np.float64)
        if self.values.ndim != 2 or self.values.shape[1] != self.wavenumber.shape[0]:
            raise ValueError(f"values {self.values.shape} does not match wavenumber {self.wavenumber.shape}")
        if self.frame is None:
            self.frame = np.arange(self.values.shape[0], dtype=np.int64)
        self.frame = np.asarray(self.frame, dtype=np.int64)
        if self.frame.shape != (self.values.shape[0],):
            raise ValueError(f"frame {self.frame.shape} does not match values {self.values.shape}")
        if self.reference is not None:
            self.reference = np.asarray(self.reference, dtype=np.float64)
            if self.reference.shape != self.wavenumber.shape:
                raise ValueError("reference does not match the wavenumber axis")

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(int(s) for s in self.values.shape)


def _deterministic_zip(src_dir: Path, dest: Path) -> None:
    members = sorted(p for p in src_dir.rglob("*") if p.is_file())
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_STORED) as zf:
        for p in members:
            info = zipfile.ZipInfo(p.relative_to(src_dir).as_posix(), date_time=_EPOCH)
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 0o644 << 16
            zf.writestr(info, p.read_bytes())


def write_spectra(path: str | Path, arrays: SpectralArrays) -> Path:
    """Write ``arrays`` to ``path`` (a ``.zarr.zip``). Deterministic bytes."""
    import zarr
    from zarr.codecs import BytesCodec, ZstdCodec

    path = Path(path)
    codecs = [BytesCodec(endian="little"), ZstdCodec(level=5, checksum=False)]
    with tempfile.TemporaryDirectory() as tmp:
        store_dir = Path(tmp) / "group"
        root = zarr.open_group(store=str(store_dir), mode="w", zarr_format=3)
        n_frames, n_wn = arrays.shape
        v = root.create_array(VALUES_NAME, shape=(n_frames, n_wn), dtype="float64",
                              chunks=(min(n_frames, 256), n_wn), compressors=codecs[1:], serializer=codecs[0])
        v[:] = arrays.values
        v.attrs["quantity"] = arrays.quantity
        v.attrs["dims"] = [FRAME_NAME, AXIS_NAME]
        a = root.create_array(AXIS_NAME, shape=(n_wn,), dtype="float64", chunks=(n_wn,),
                              compressors=codecs[1:], serializer=codecs[0])
        a[:] = arrays.wavenumber
        a.attrs["units"] = "cm-1"
        a.attrs["order"] = "descending" if arrays.wavenumber[0] > arrays.wavenumber[-1] else "ascending"
        f = root.create_array(FRAME_NAME, shape=(n_frames,), dtype="int64", chunks=(n_frames,),
                              compressors=codecs[1:], serializer=codecs[0])
        f[:] = arrays.frame
        f.attrs["units"] = "1"
        f.attrs["quantity"] = "frame_index"
        if arrays.reference is not None:
            r = root.create_array(REFERENCE_NAME, shape=(n_wn,), dtype="float64", chunks=(n_wn,),
                                  compressors=codecs[1:], serializer=codecs[0])
            r[:] = arrays.reference
            r.attrs["quantity"] = "single_beam_intensity"
        for name, value in sorted(arrays.extra.items()):
            value = np.asarray(value, dtype=np.float64)
            e = root.create_array(name, shape=value.shape, dtype="float64", chunks=value.shape,
                                  compressors=codecs[1:], serializer=codecs[0])
            e[...] = value
        root.attrs.update({k: v for k, v in arrays.attrs.items()})
        root.attrs["tcat_spectra_layout"] = 1
        # Write attrs out before zipping (zarr writes eagerly, but be explicit).
        del root, v, a, f
        _deterministic_zip(store_dir, path)
    return path


def read_spectra(path: str | Path) -> SpectralArrays:
    import zarr
    from zarr.storage import ZipStore

    path = Path(path)
    store = ZipStore(str(path), mode="r")
    try:
        root = zarr.open_group(store=store, mode="r")
        values = root[VALUES_NAME]
        reference = root[REFERENCE_NAME][:] if REFERENCE_NAME in root else None
        known = {VALUES_NAME, AXIS_NAME, FRAME_NAME, REFERENCE_NAME}
        extra = {k: root[k][...] for k in root.array_keys() if k not in known}
        return SpectralArrays(
            wavenumber=root[AXIS_NAME][:],
            values=values[:],
            quantity=str(values.attrs["quantity"]),
            frame=root[FRAME_NAME][:],
            reference=reference,
            attrs={k: v for k, v in root.attrs.items() if k != "tcat_spectra_layout"},
            extra=extra,
        )
    finally:
        store.close()


def find_spectra_file(directory: str | Path) -> Path:
    """The one ``.zarr.zip`` in an artifact directory, or a clear error."""
    directory = Path(directory)
    hits = sorted(directory.glob("*.zarr.zip"))
    if len(hits) != 1:
        raise FileNotFoundError(f"{directory}: expected exactly one .zarr.zip, found {len(hits)}")
    return hits[0]


def channel_documents(arrays: SpectralArrays, *, uncertainty: dict | None = None,
                      notes: str | None = None) -> dict:
    """Schema-shaped ``channels`` for a dataset record describing this container.

    Keyed by array name, as ``dataset.schema.json`` says a zarr dataset's channels
    are. ``uncertainty`` defaults to ``unknown`` because a single-beam export
    states none; a caller with a measured noise model passes it in.
    """
    unc = uncertainty or {"kind": "none", "noise_model": {"family": "unknown"}}
    units = {"single_beam_intensity": "1", "absorbance": "1"}.get(arrays.quantity, "1")
    channels = {
        VALUES_NAME: {"units": units, "quantity": arrays.quantity, "uncertainty": unc,
                      "notes": (notes or "") + f" 2-D array [frame, {AXIS_NAME}], shape {list(arrays.shape)}."},
        AXIS_NAME: {"units": "cm-1", "quantity": "wavenumber",
                    "uncertainty": {"kind": "none", "noise_model": {"family": "exact"}},
                    "notes": "The axis of the values array, in the export's order."},
        FRAME_NAME: {"units": "1", "quantity": "frame_index",
                     "uncertainty": {"kind": "none", "noise_model": {"family": "exact"}},
                     "notes": "Acquisition order. The export carries no timestamps; the frame period is instrument metadata."},
    }
    if arrays.reference is not None:
        channels[REFERENCE_NAME] = {
            "units": "1", "quantity": "single_beam_intensity", "uncertainty": unc,
            "notes": "The export's column 1: the reference (background) single-beam spectrum, kept as exported. "
                     "Ratioing against it is a sensor model applied by tcat-calibrate-ir, citing an ir_reference calibration.",
        }
    return channels


def to_json_attrs(d: dict) -> dict:
    """Round-trip guard: zarr attrs must be JSON; numpy scalars are not."""
    return json.loads(json.dumps(d, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


# ------------------------------------------------- generic named arrays

def write_arrays(path: str | Path, arrays: dict, attrs: dict | None = None) -> Path:
    """Named numeric arrays -> one deterministic Zarr ZipStore. For a tool's
    report-sized products (a sensitivity block, a saliency spectrum) that are
    too large for JSON and belong beside the artifact's document."""
    import zarr
    from zarr.codecs import BytesCodec, ZstdCodec

    path = Path(path)
    codecs = [BytesCodec(endian="little"), ZstdCodec(level=5, checksum=False)]
    with tempfile.TemporaryDirectory() as tmp:
        store_dir = Path(tmp) / "group"
        root = zarr.open_group(store=str(store_dir), mode="w", zarr_format=3)
        for name, value in arrays.items():
            value = np.asarray(value)
            if value.dtype == bool:
                value = value.astype(np.int8)
            chunks = tuple(min(s, 256) if i == 0 else s for i, s in enumerate(value.shape)) or (1,)
            a = root.create_array(name, shape=value.shape or (1,), dtype=str(value.dtype), chunks=chunks,
                                  compressors=codecs[1:], serializer=codecs[0])
            a[...] = value if value.shape else value.reshape(1)
        root.attrs.update(to_json_attrs(attrs or {}))
        del root
        _deterministic_zip(store_dir, path)
    return path


def read_arrays(path: str | Path) -> tuple[dict, dict]:
    import zarr
    from zarr.storage import ZipStore

    store = ZipStore(str(path), mode="r")
    try:
        root = zarr.open_group(store=store, mode="r")
        return {k: root[k][...] for k in root.array_keys()}, dict(root.attrs)
    finally:
        store.close()
