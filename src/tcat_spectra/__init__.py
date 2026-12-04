"""tcat-spectra: spectroscopy numerics for the TransientCatalysis tool spokes.

A LIBRARY. It mints no artifacts and owns no CLI. Every tool that imports it
declares it in ``Tool.libraries`` so this package's source digest folds into
that tool's identity -- which is the whole reason the maths lives here rather
than inside one tool: two tools (``tcat-calibrate-ir`` and ``tcat-peaks-ir``)
apply the same absorbance, baseline and band-model arithmetic, and a library is
where computation appearing in two implementations goes
(tcat-tool-standard/ARCHITECTURE.md, lever 3).

``__version__`` is the CONTRACT version of this library's public API, bumped
when a signature changes; the digest that identifies the code is computed from
the source at run time and never edited by hand.
"""

__version__ = "0.2.0"
