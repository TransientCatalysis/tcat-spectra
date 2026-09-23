import numpy as np
import pytest

from tcat_spectra.bandfit import GasTemplates, fit_frames_trf, whitener
from tcat_spectra.gas import branch_maxima, envelope, line_list
from tcat_spectra.noise import effective_n, estimate, quiet_frames

from conftest import skip_without_data


def test_replicate_frames_give_the_noise_and_drift_does_not_inflate_it():
    rng = np.random.default_rng(0)
    n_t, n_w = 200, 100
    drift = np.linspace(0, 0.05, n_t)[:, None] * np.ones((1, n_w))     # slow baseline drift
    noise = 1e-3 * rng.standard_normal((n_t, n_w))
    A = 0.1 + drift + noise
    nm = estimate(A, frames=(0, n_t), quantisation_step=0.0, intensity_scale=1.0)
    assert abs(nm.sigma.mean() - 1e-3) / 1e-3 < 0.05       # the drift (0.05 over the window) did not enter
    assert nm.correlation_length < 1.0                      # white along the axis


def test_the_quiet_window_stops_at_the_first_change():
    rng = np.random.default_rng(1)
    A = 1e-4 * rng.standard_normal((300, 50))
    A[120:, 20:30] += np.linspace(0, 0.2, 180)[:, None]
    lo, hi = quiet_frames(A)
    assert lo == 0 and 110 <= hi <= 140


def test_effective_n_shrinks_with_correlation_length():
    assert effective_n(778, 0.0) == 778
    assert 10 < effective_n(778, 25.0) < 20


def test_the_whitener_turns_ar1_noise_into_unit_white_noise():
    rng = np.random.default_rng(2)
    rho, n = 0.9, 20000
    e = np.empty(n); e[0] = rng.standard_normal()
    for i in range(1, n):
        e[i] = rho * e[i - 1] + np.sqrt(1 - rho ** 2) * rng.standard_normal()
    sigma = 2.0 * np.ones(n)
    w = np.asarray(whitener(sigma, rho)(2.0 * e))
    assert abs(w.std() - 1.0) < 0.03
    assert abs(np.corrcoef(w[1:], w[:-1])[0, 1]) < 0.03


def test_gas_envelopes_have_their_branch_maxima_where_the_spectroscopy_says():
    p, r = branch_maxima("co", T=300.0)
    assert 2110 < p < 2120 and 2168 < r < 2180          # CO fundamental, 2143 centre
    p2, r2 = branch_maxima("co2", T=300.0)
    assert 2330 < p2 < 2340 and 2358 < r2 < 2366        # CO2 nu3, 2349 centre
    pos, inten = line_list("co2")
    assert np.all(inten >= 0) and inten.max() == 1.0


def test_the_envelope_is_differentiable_in_temperature_and_width():
    from tcat_spectra._jax import jax, jnp

    wn = jnp.linspace(2100.0, 2200.0, 200)
    g = jax.grad(lambda T: jnp.sum(envelope(wn, "co", T=T, width=5.0)))(400.0)
    assert np.isfinite(float(g)) and float(g) != 0.0


def test_a_synthetic_frame_with_a_gas_envelope_is_recovered_by_a_template_not_two_bands():
    from tcat_spectra._jax import jnp

    wn = np.linspace(2500, 1500, 778)
    truth = 0.02 * np.asarray(envelope(jnp.asarray(wn), "co", T=450.0, width=6.0))
    fit = fit_frames_trf(wn, truth[None], np.array([1900.0]), gas=GasTemplates(("co",)))[0]
    amp, T, w = fit.gas
    assert abs(amp - 0.02) < 1e-3 and abs(T - 450.0) < 30 and abs(w - 6.0) < 0.5
    assert fit.gas_areas is not None and fit.gas_areas[0] > 0


@skip_without_data
@pytest.mark.needs_data
def test_the_export_noise_is_half_a_milliabsorbance_and_correlated_along_the_axis(export):
    A = -np.log10(export.intensity / export.reference)
    nm = estimate(A, quantisation_step=export.quantisation_step, intensity_scale=float(np.median(export.intensity)))
    assert 250 <= nm.quiet_frames[1] <= 275
    assert 4e-4 < nm.mean_sigma < 7e-4
    assert 15 < nm.correlation_length < 40


def test_a_dataset_level_temperature_is_recovered_from_synthetic_frames_and_held_in_the_band_fit():
    """One T for the run, estimated jointly over frames from a resolved species, then
    held: the packing shrinks by the temperature column and the recovered value is
    the one the frames were made with."""
    from tcat_spectra.gas import fit_temperature

    rng = np.random.default_rng(5)
    wn = np.linspace(2250.0, 2450.0, 160)
    T_true, w_true = 420.0, 7.0
    env = np.asarray(envelope(wn, "co2", T=T_true, width=w_true))
    amps = np.linspace(0.0, 0.05, 12)
    Y = amps[:, None] * env[None, :] + 1e-3 * np.linspace(0, 1, 12)[:, None] + 4e-4 * rng.standard_normal((12, len(wn)))
    T, sigma_T, w, chi2, n = fit_temperature(wn, Y, "co2", sigma=np.full(len(wn), 4e-4), T0=350.0)
    assert abs(T - T_true) < 3 * max(sigma_T, 1.0) and abs(T - T_true) < 25.0
    assert 0.8 < chi2 / n < 1.3
    held = GasTemplates(("co2",), T_fixed=T)
    free = GasTemplates(("co2",))
    assert held.n_params == 2 and free.n_params == 3 and held.n_T == 0
    fits = fit_frames_trf(wn, Y[-1:], np.array([2400.0]), gas=held, sigma=np.full(len(wn), 4e-4))
    f = fits[0]
    assert len(f.u) == 3 + held.n_params
    assert np.allclose(held.temperatures(f.gas), T)
    assert abs(f.gas_areas[0] - amps[-1] * np.trapezoid(env, wn)) / (amps[-1] * np.trapezoid(env, wn)) < 0.1


def test_the_shared_temperature_and_width_pack_one_column_each_and_an_inert_species_refuses_its_own_columns():
    """Default: [amp_1..g, T, width] -- one temperature and one instrument width for
    every species. Per-species widths refuse the width of a switched-off species;
    a held width or temperature packs no column at all."""
    g = GasTemplates(("co", "co2"))
    assert g.n_T == 1 and g.n_W == 1 and g.n_params == 4
    vec = np.array([0.0, 0.02, 400.0, 6.0])
    assert np.allclose(g.temperatures(vec), [400.0, 400.0]) and np.allclose(g.widths(vec), [6.0, 6.0])
    held = GasTemplates(("co", "co2"), T_fixed=394.0, width_fixed=7.0)
    assert held.n_params == 2 and np.allclose(held.widths(np.array([0.1, 0.2])), [7.0, 7.0])
    per = GasTemplates(("co", "co2"), shared_width=False)
    assert per.n_params == 5
    from tcat_spectra.bandfit import FrameFit
    vec_per = np.array([0.0, 0.02, 400.0, 6.0, 8.0])
    f = FrameFit(theta=np.array([2000.0, 0.1, 10.0]), areas=np.array([1.0]), residual=np.zeros(4), converged=True,
                 grad_norm=0.0, at_bound=np.zeros(3, bool), n_steps=1, y_max=0.1, gas=vec_per,
                 u=np.concatenate([[2000.0, 0.1, 10.0], vec_per]), at_bound_full=np.zeros(8, bool), gas_templates=per,
                 shape_params=np.zeros(0))
    refused = f.refused_columns_full()
    assert refused[3 + 2 + 1] and not refused[3 + 2 + 2]     # CO's width refused, CO2's kept
    assert not refused[3 + 2]                                 # the shared T stays: CO2 is live



def test_a_pinned_column_is_held_and_removed_from_the_optimisation_and_the_profile_walks_an_inert_band():
    """pins hold a packed column at a value (the kinetics stack's removal convention);
    the profile of an area crosses on both sides for a real band, and for a band the
    fit switched off it reports the lower side at its bound rather than never moving."""
    from tcat_spectra.lineshape import profiles
    from tcat_spectra.profile import profile_area

    rng = np.random.default_rng(7)
    wn = np.linspace(1900.0, 2200.0, 240)
    truth = np.array([2000.0, 2100.0, 0.05, 0.0, 20.0, 20.0])           # second band absent
    y = np.asarray(profiles(wn, truth, 0.5)).sum(axis=1) + 5e-4 * rng.standard_normal(len(wn))
    sig = np.full(len(wn), 5e-4)
    f = fit_frames_trf(wn, y[None], np.array([2000.0, 2100.0]), sigma=sig)[0]
    held = fit_frames_trf(wn, y[None], np.array([2000.0, 2100.0]), sigma=sig, pins={2: 0.04})[0]
    assert abs(held.u[2] - 0.04) < 1e-12 and held.at_bound_full[2] and held.chi2 > f.chi2
    pr = profile_area(wn, y, np.array([2000.0, 2100.0]), 0, f, sigma=sig)
    assert pr["state_lo"] == "crossed" and pr["state_hi"] == "crossed" and not pr["reference_moved"]
    assert pr["area_lo"] < f.areas[0] < pr["area_hi"]
    lin = 1.96 * f.area_sigma[0]
    assert 0.6 < (pr["area_hi"] - pr["area_lo"]) / (2 * lin) < 1.6      # quadratic here, so they agree
    pr2 = profile_area(wn, y, np.array([2000.0, 2100.0]), 1, f, sigma=sig)
    assert pr2["state_lo"] in ("at_bound", "crossed") and pr2["state_hi"] == "crossed" and np.isfinite(pr2["area_hi"])
    # An area pin holds the area itself: the implied height times the refit width.
    held_a = fit_frames_trf(wn, y[None], np.array([2000.0, 2100.0]), sigma=sig, area_pins={0: 1.2})[0]
    assert abs(held_a.areas[0] - 1.2) < 1e-9 and held_a.at_bound_full[2]


def test_the_slsqp_reference_fit_carries_its_packed_vector_like_the_trf_one():
    """The sensitivity pass reads `u` off every fit; the walkthrough-verbatim solver
    returned None there and the first notebook died on it (2026-09-23)."""
    from tcat_spectra.bandfit import fit_frame_slsqp
    from tcat_spectra.lineshape import profiles

    wn = np.linspace(1900.0, 2200.0, 200)
    y = np.asarray(profiles(wn, np.array([2000.0, 2100.0, 0.05, 0.03, 20.0, 25.0]), 0.5)).sum(axis=1)
    f = fit_frame_slsqp(wn, y, np.array([2000.0, 2100.0]))
    assert f.u is not None and f.u.shape == (6,) and f.at_bound_full.shape == (6,)
    assert np.allclose(f.u, f.theta)
