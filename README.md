# tcat-spectra

The spectroscopy library behind the TransientCatalysis IR tools. **A library:
it mints no artifacts and owns no CLI.** `tcat-calibrate-ir` and `tcat-peaks-ir`
import it and declare it in `Tool.libraries`, so this package's source digest is
part of each tool's identity `<name>@<version>+<digest8>` -- a change here
re-hashes exactly the tools whose closure includes it, and nothing else.

Why a library and not code inside one tool: the same arithmetic (Beer-Lambert,
a baseline, the band model) is applied by two tools, and a library is where
computation appearing in two implementations goes
(`tcat-tool-standard/ARCHITECTURE.md`, lever 3). It is what XAS/MES will reuse.

## What is here

| module | what | numpy or JAX |
|---|---|---|
| `dpt` | Bruker OPUS data point table reader: wavenumber, reference, frames. Container only. | numpy |
| `container` | The 2-D spectral container: a Zarr v3 group in ONE ZipStore file, written deterministically. First Zarr in the framework. | numpy + zarr |
| `beer_lambert` | `A = -log10(I / I0)`, with the reference as a differentiable input. | JAX |
| `baseline` | `rubberband` (Gunnar Sly's; support in numpy, interpolation differentiable), `asls` (Eilers; differentiable in lambda, p), a B-spline basis for `joint-spline`. | both |
| `decompose` | Centred SVD, lag autocorrelation, the saliency spectrum, anchor picking. Reproduces the walkthrough's components and anchors on its own measured export without scikit-learn. | numpy |
| `lineshape` | Gaussian / Lorentzian / pseudo-Voigt with `eta` as a parameter, analytic areas. | JAX |
| `bandfit` | Two named solvers: `slsqp-reference` (the walkthrough verbatim) and `trf-jax` (bounded TRF with an AD Jacobian, the default). Per-frame certificates; `refused_columns()`. | scipy + JAX |
| `sensitivity` | `d areas / d assumptions` by the implicit function theorem at the optimum, audited against a finite-difference refit. | JAX |

## Provenance of the method

The pipeline is Gunnar L. Sly's (Penn State) *Fitting Transient IR Spectra Without
Assuming the Chemistry* walkthrough, 2026-09. Frozen outputs of a full run of his
notebook on a measured export are kept in a data spoke that is not public, and
the tests that reproduce them live with that data. The tests here are synthetic.

Two things measured while porting, both recorded in the tests rather than
asserted: the walkthrough's SLSQP ordering constraints are **redundant** under
its own bounds (adjacent centre boxes cannot overlap), which is what lets the
default solver be a plain box-constrained least squares; and SLSQP itself stops
on the flat valleys the walkthrough's Section 4 describes -- TRF reaches a lower
residual on nearly every frame, and areas of overlapped bands move appreciably
between the two, which is that section's point made quantitative.

## Install

```bash
pip install -e ".[fit,dev]"     # numpy, scipy, jax, optimistix, zarr
pytest -q -m "not slow"          # ~40 s; the reproduction tests need measured data that is not public, and skip without it
```

## Contract

`__version__` is the contract version of this library's public API. It moves
when a signature changes, never for a bug fix -- the source digest already
distinguishes two implementations. Re-run `tcat-spoke fingerprint` in any commit
touching `src/`.
