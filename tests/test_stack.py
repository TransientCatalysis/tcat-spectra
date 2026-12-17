"""The spectral stack (``tcat_spectra.stack``) and the shared whitening (``tcat_spectra.whiten``): one reader that
gives a decomposition or demodulation tool the same view of an XAS mu-stack and of an IR spectral container,
and the run covariance built from a noise model's terms. Synthetic containers throughout."""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("zarr")

from tcat_spectra import stack as S
from tcat_spectra import whiten as WH
from tcat_spectra.container import SpectralArrays, write_arrays, write_spectra

T0 = 1.8e9


def _artifact(tmp_path, name="a"):
    d = tmp_path / name
    d.mkdir()
    (d / "dataset.json").write_text(json.dumps({"dataset_id": f"synth-{name}"}))
    return d


def _mu(tmp_path, n_s=6, n_e=40, sigma=True):
    d = _artifact(tmp_path, "mu")
    e = np.linspace(5450.0, 5500.0, n_e)
    t = T0 + 20.0 * np.arange(n_s)[:, None] + np.linspace(0, 14, n_e)[None, :]
    rng = np.random.default_rng(0)
    flat = rng.normal(size=(n_s, n_e))
    arrays = {"energy_eV": e, "time_s": t, "scan_index": np.arange(n_s) + 3, "step": np.ones(n_s),
              "shift_eV": np.zeros(n_s), "mu": flat + 1, "norm": flat + 2, "flat": flat}
    attrs = {"layout": S.MU_STACK_LAYOUT, "e0_eV": 5465.0}
    if sigma:
        arrays["sigma"] = np.full((n_s, n_e), 0.02)
        arrays["sigma_white"] = np.full((n_s, n_e), 0.01)
        attrs["noise_model"] = {"terms": {"white_correlation": [1.0, 0.5], "jitter_sigma_E_eV": 0.04,
                                          "multiplicative_s_m": 0.02}}
    write_arrays(d / "mustack.zarr.zip", arrays, attrs)
    return d, arrays


def _ir(tmp_path, n_f=5, time="array", corr=2.0, name="ir"):
    d = _artifact(tmp_path, name)
    wn = np.linspace(2400.0, 1800.0, 30)               # descending, as an FTIR export
    vals = np.arange(n_f)[:, None] + wn[None, :] / 1e4
    extra = {"noise_sigma": wn / 1e6}
    attrs = {"noise": {"correlation_length_samples": corr}}
    if time == "array":
        extra["time_s"] = T0 + 0.5 * np.arange(n_f)
    elif time == "period":
        attrs.update({"frame_period_s": 0.5, "t0_unix": T0})
    write_spectra(d / "absorbance.zarr.zip", SpectralArrays(wavenumber=wn, values=vals, quantity="absorbance",
                                                            attrs=attrs, extra=extra))
    return d, wn, vals


def test_a_mu_stack_reads_through_the_generic_view(tmp_path):
    d, arrays = _mu(tmp_path)
    doc, st = S.read_stack(d)
    assert doc["dataset_id"] == "synth-mu" and st.source_layout == S.MU_STACK_LAYOUT
    assert st.axis_units == "eV" and st.reference_point == 5465.0 and st.reference_name == "e0_eV"
    np.testing.assert_array_equal(st.array("default"), arrays["flat"])
    assert st.resolve("default") == "flat" and set(st.arrays) == {"flat", "norm", "mu"}
    assert st.noise_array == "flat" and st.sigma_white is not None
    assert st.noise_terms["jitter_sigma_E_eV"] == 0.04
    np.testing.assert_allclose(st.t_mid, arrays["time_s"].mean(axis=1))
    np.testing.assert_array_equal(st.scan, arrays["scan_index"])


def test_an_ir_container_reads_ascending_with_every_column_turned_together(tmp_path):
    d, wn, vals = _ir(tmp_path)
    _, st = S.read_stack(d)
    assert st.axis_units == "cm-1" and np.all(np.diff(st.axis) > 0)
    np.testing.assert_allclose(st.axis, wn[::-1])
    np.testing.assert_allclose(st.array("default"), vals[:, ::-1])
    np.testing.assert_allclose(st.sigma[0], (wn / 1e6)[::-1])      # sigma turned with the axis, not left behind
    assert st.default_array == "values" and st.reference_point is None
    np.testing.assert_allclose(st.t_mid, T0 + 0.5 * np.arange(5))
    r = st.noise_terms["white_correlation"]
    assert r[0] == 1.0 and r[1] == pytest.approx(np.exp(-0.5)) and len(r) == S.AR1_MAX_LAG


def test_an_ir_container_takes_its_clock_from_a_frame_period_or_has_none(tmp_path):
    d, _, _ = _ir(tmp_path, time="period", name="p")
    np.testing.assert_allclose(S.read_stack(d)[1].t_mid, T0 + 0.5 * np.arange(5))
    d, _, _ = _ir(tmp_path, time=None, name="n")
    st = S.read_stack(d)[1]
    assert st.time is None and st.t_mid is None                     # no clock is reported, never invented


def test_an_unknown_array_is_refused_naming_what_the_stack_holds(tmp_path):
    d, _, _ = _ir(tmp_path)
    with pytest.raises(ValueError, match=r"holds \['values'\]"):
        S.read_stack(d)[1].array("flat")


def test_a_directory_without_exactly_one_spectral_container_is_refused(tmp_path):
    d = _artifact(tmp_path, "empty")
    with pytest.raises(ValueError, match="found 0"):
        S.read_stack(d)
    d, _ = _mu(tmp_path)
    write_arrays(d / "second.zarr.zip", {"x": np.zeros(3)}, {"layout": S.MU_STACK_LAYOUT})
    with pytest.raises(ValueError, match="found 2"):
        S.read_stack(d)
    with pytest.raises(ValueError, match="no dataset.json"):
        S.read_stack(tmp_path)


def test_the_run_covariance_of_white_noise_alone_is_d_r_d_and_whitening_makes_it_unit():
    n = 25
    x = np.linspace(0, 1, n)
    sw = np.full((4, n), 0.1)
    Sigma, info = WH.run_covariance(np.zeros((4, n)), x, sw, {"white_correlation": [1.0, 0.6, 0.2]})
    assert info["include"] == ["white"]                             # only what the model carries
    assert Sigma[0, 0] == pytest.approx(0.01) and Sigma[0, 1] == pytest.approx(0.006) and Sigma[0, 3] == 0
    W, winfo = WH.whitener(Sigma)
    np.testing.assert_allclose(W @ Sigma @ W.T, np.eye(n), atol=1e-8)
    assert winfo["n_floored"] == 0


def test_whitening_refuses_a_model_without_its_white_term_or_an_absent_term_asked_for():
    x = np.linspace(0, 1, 5)
    with pytest.raises(ValueError, match="white_correlation"):
        WH.run_covariance(np.zeros((2, 5)), x, np.ones((2, 5)), {"multiplicative_s_m": 0.1})
    with pytest.raises(ValueError, match="carries no such term"):
        WH.run_covariance(np.zeros((2, 5)), x, np.ones((2, 5)), {"white_correlation": [1.0]},
                          include=("white", "jitter"))


def test_the_axis_jitter_term_reads_the_generic_and_the_xas_name_alike():
    x = np.linspace(0, 1, 10)
    m = np.tile(x ** 2, (3, 1))
    a, _ = WH.run_covariance(m, x, np.ones((3, 10)), {"white_correlation": [1.0], "jitter_sigma_axis": 0.1})
    b, _ = WH.run_covariance(m, x, np.ones((3, 10)), {"white_correlation": [1.0], "jitter_sigma_E_eV": 0.1})
    np.testing.assert_allclose(a, b)
    assert not np.allclose(a, np.eye(10))
