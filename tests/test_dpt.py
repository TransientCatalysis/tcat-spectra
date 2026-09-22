import numpy as np
import pytest

from tcat_spectra.dpt import read_dpt


def _write(tmp_path, rows, name="x.dpt"):
    p = tmp_path / name
    p.write_text("\n".join(",".join(r) for r in rows) + "\n")
    return p


def test_the_reference_is_column_one_and_frames_come_out_frames_first(tmp_path):
    p = _write(tmp_path, [["2500.00000", "0.50000", "0.40000", "0.30000"],
                          ["2499.00000", "0.60000", "0.50000", "0.40000"]])
    d = read_dpt(p)
    assert d.intensity.shape == (2, 2)              # (frames, wavenumber)
    assert np.array_equal(d.reference, [0.5, 0.6])
    assert np.array_equal(d.intensity[0], [0.4, 0.5])
    assert d.decimals == 5 and d.quantisation_step == 1e-5


def test_a_header_row_is_refused_because_the_layout_has_none(tmp_path):
    p = _write(tmp_path, [["wavenumber", "ref", "f0"], ["2500.0", "0.5", "0.4"]])
    with pytest.raises(ValueError, match="header"):
        read_dpt(p)


def test_a_non_monotone_axis_is_refused(tmp_path):
    p = _write(tmp_path, [["2500.0", "0.5", "0.4"], ["2400.0", "0.5", "0.4"], ["2450.0", "0.5", "0.4"]])
    with pytest.raises(ValueError, match="monotone"):
        read_dpt(p)


def test_a_non_positive_intensity_is_refused_before_it_becomes_a_nan_absorbance(tmp_path):
    p = _write(tmp_path, [["2500.0", "0.5", "0.0"], ["2499.0", "0.5", "0.4"]])
    with pytest.raises(ValueError, match="non-positive"):
        read_dpt(p)
