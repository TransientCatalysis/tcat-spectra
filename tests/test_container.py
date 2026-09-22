import hashlib

import numpy as np

from tcat_spectra.container import SpectralArrays, channel_documents, find_spectra_file, read_spectra, write_spectra


def _arrays(n_frames=7, n_wn=11, with_reference=True):
    rng = np.random.default_rng(0)
    return SpectralArrays(
        wavenumber=np.linspace(2500, 1500, n_wn),
        values=rng.random((n_frames, n_wn)),
        quantity="single_beam_intensity",
        reference=rng.random(n_wn) if with_reference else None,
        attrs={"source_file": "x.dpt", "printed_decimals": 5},
    )


def test_a_round_trip_is_bit_exact_including_axes_reference_and_attrs(tmp_path):
    arrays = _arrays()
    path = write_spectra(tmp_path / "a.zarr.zip", arrays)
    back = read_spectra(path)
    assert np.array_equal(back.values, arrays.values)
    assert np.array_equal(back.wavenumber, arrays.wavenumber)
    assert np.array_equal(back.reference, arrays.reference)
    assert np.array_equal(back.frame, np.arange(7))
    assert back.quantity == "single_beam_intensity"
    assert back.attrs == arrays.attrs


def test_writing_the_same_arrays_twice_yields_identical_bytes(tmp_path):
    """CI regenerates a canonical file and diffs it, so the writer must be a pure
    function of its input -- fixed ZIP timestamps, sorted members, a
    deterministic codec."""
    arrays = _arrays()
    a = write_spectra(tmp_path / "a.zarr.zip", arrays)
    b = write_spectra(tmp_path / "b.zarr.zip", arrays)
    assert hashlib.sha256(a.read_bytes()).digest() == hashlib.sha256(b.read_bytes()).digest()


def test_the_reference_is_optional_and_its_absence_round_trips(tmp_path):
    back = read_spectra(write_spectra(tmp_path / "a.zarr.zip", _arrays(with_reference=False)))
    assert back.reference is None


def test_shape_mismatches_are_refused_at_construction():
    import pytest

    with pytest.raises(ValueError):
        SpectralArrays(wavenumber=np.arange(5.0), values=np.zeros((3, 4)), quantity="absorbance")
    with pytest.raises(ValueError):
        SpectralArrays(wavenumber=np.arange(4.0), values=np.zeros((3, 4)), quantity="absorbance", reference=np.zeros(3))


def test_exactly_one_container_per_artifact_directory(tmp_path):
    import pytest

    with pytest.raises(FileNotFoundError):
        find_spectra_file(tmp_path)
    write_spectra(tmp_path / "a.zarr.zip", _arrays())
    assert find_spectra_file(tmp_path).name == "a.zarr.zip"
    write_spectra(tmp_path / "b.zarr.zip", _arrays())
    with pytest.raises(FileNotFoundError):
        find_spectra_file(tmp_path)


def test_channel_documents_are_keyed_by_array_name_and_carry_units_and_uncertainty():
    docs = channel_documents(_arrays())
    assert set(docs) == {"values", "wavenumber_cm-1", "frame", "reference_intensity"}
    for ch in docs.values():
        assert {"units", "quantity", "uncertainty"} <= set(ch)
    assert docs["values"]["quantity"] == "single_beam_intensity"


def test_named_arrays_round_trip_and_are_deterministic(tmp_path):
    from tcat_spectra.container import read_arrays, write_arrays

    arrays = {"a": np.arange(12.0).reshape(3, 4), "flags": np.array([True, False]), "s": np.array(3.5)}
    p1 = write_arrays(tmp_path / "x.zarr.zip", arrays, {"note": "t"})
    p2 = write_arrays(tmp_path / "y.zarr.zip", arrays, {"note": "t"})
    assert p1.read_bytes() == p2.read_bytes()
    back, attrs = read_arrays(p1)
    assert np.array_equal(back["a"], arrays["a"]) and attrs == {"note": "t"}
    assert np.array_equal(back["flags"], [1, 0])
