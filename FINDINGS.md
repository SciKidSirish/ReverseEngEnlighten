# ENLIGHTEN XD / DALAI extraction findings

Research date: 2026-11-22. Upstream source revisions:

- ENLIGHTEN: `b7ca3fceacead80e2c4c01b9341976357b41e695`
  (post-4.3.5 main; its XD files are unchanged from the 4.3.3 commit).
- Wasatch.PY: `efe2964fe7d74232b0f263becefdc2b2f14cf686`.
- Official packaged assets: `wp-enlighten==4.3.5` PyPI wheel, cross-checked
  against the official ENLIGHTEN 4.3.3 Windows installer.

## Concrete answer

XD is extractable and runnable without ENLIGHTEN's GUI or acquisition objects.
The neural-network architecture is not implemented in Python; it is embodied in
Wasatch-supplied TFLite weights. ENLIGHTEN's Python code chooses a model,
resamples and normalizes the spectrum, invokes LiteRT, rescales and crops the
result, and optionally performs a resolution-based deconvolution.

The standalone implementation is `src/wasatch_xd`. It loads an official model
and paired JSON config, calls byte-identical copies of the upstream preprocessing
modules, and returns `XDResult(wavenumbers, spectrum, metadata)`. It deliberately
does not claim that an arbitrary baseline or smoother is XD.

## 1. Location and invocation

The core ENLIGHTEN files are:

- `src/wp_enlighten/post_processing/XDFeature.py`: GUI integration, model
  discovery/loading, family routing, trimming, and result attachment.
- `src/wp_enlighten/post_processing/XDAdditionalFiles/prep_spectra_X.py`:
  X-family input/output transforms and optional deconvolution.
- `.../prep_spectra_XM.py`: XM transform; also selected by the current shared
  XM/XS/XL Fingerprint config.
- `.../prep_spectra_XS.py`: dedicated XS transform retained upstream, but not
  selected by the distributed shared config because `XDFeature.process_XD`
  checks family `XM` before `XS`.
- `Controller.process_reading` calls `self.XD.process(pr)` after acquisition
  corrections and before normal boxcar/interpolation.

ENLIGHTEN's effective order around XD is:

1. Construct `ProcessedReading` from the Wasatch.PY `Reading`.
2. Dark subtraction.
3. Optional InGaAs and etalon correction.
4. Horizontal ROI/cropping.
5. Reference-mode processing, or (for Raman) optional Raman intensity
   correction, baseline correction, and Richardson–Lucy processing.
6. XD reads `pr.get_wavenumbers()` and `pr.get_processed()` and runs the model.
7. XD output is stored as a child `ProcessedReading` (`pr.XD`); it does not
   replace the parent's normal processed spectrum.
8. Normal boxcar and interpolation continue on the parent. XD interpolation is
   separately used for display/export only.

The XD docstring mentions etalon removal, but the actual code performs etalon
correction earlier in `Controller`; `process_XD` itself does not do it.

GUI gating requires a Raman-shift display axis and, outside Expert mode, a laser
state/Auto-Raman request. Those are safety/UI conditions, not model inputs. The
standalone wrapper never controls or enables a laser.

## 2. Models, assets, and availability

The Git repository contains only an ignored/placeholder `XD_models` directory.
`.gitignore` excludes the real directory, and the 4.2.2 changelog/PR explicitly
says weights are not stored in Git and released installers should contain them.
Issue #590 says “Add private repo for model storage.”

The weights are nevertheless publicly downloadable as packaged application
assets:

| Model | Label | Config families | Input | Output | SHA-256 |
|---|---|---|---:|---:|---|
| `X-v3-8.tflite` | Functional | X, XL | `[1,2376,1]` float32 | `[1,2008,1]` float32 | `a7aed010f3e8630ed66000e9136157006453148f4ab6dba5113da4114ff6c3c9` |
| `XM_wide_model_iter062.tflite` | Fingerprint | XM, XS, XL | `[1,2284,1]` float32 | `[1,2004,1]` float32 | `bc37b9b80724a4e364fbc97694b010799489e225641207ad8e0b23ae9d84885b` |

Both appear in the `wp-enlighten==4.3.5` universal wheel. The same model bytes
appear in `Enlighten-Setup64-4.3.3.exe` (installer SHA-256
`2890f91cc0c65831c5a816d08ad4b4c89ccf6f90da9841322323eb71a49e87bb`).
The 4.3.5 wheel configs add XL to both family lists compared with 4.3.3.

No network download occurs at runtime. Model selection is based on the config's
family list and the connected spectrometer model string in ENLIGHTEN. A model
file without its JSON sidecar is not sufficient to reproduce upstream routing.

Licensing: ENLIGHTEN source and the PyPI project declare MIT, and the official
wheel packages the weights. No separate model-specific license was found. This
supports ordinary use as Wasatch-distributed application assets, but does not
remove ambiguity around repackaging weights in a commercial third-party product.
Confirm redistribution rights with Wasatch if that matters to deployment.

## 3. Exact tensor, preprocessing, axis, and configuration behavior

Common behavior:

- Input is a one-dimensional intensity array paired with a strictly increasing
  Raman-shift axis in cm⁻¹. ENLIGHTEN obtains both after horizontal ROI through
  `ProcessedReading`.
- LiteRT input is reshaped to `[1, points, 1]` and cast to `float32`.
- Model output is flattened, multiplied by the saved input maximum when
  normalization was performed, and paired with a newly generated uniform axis.
- Output is clipped to the input axis's first/last values, then optional left and
  right trims are applied inclusively.
- Optional deconvolution uses `EEPROM.avg_resolution`, constructs a dense
  wavelength-dependent Gaussian resolution matrix, and runs 25 multiplicative
  iterations. It is O(n²) memory/compute and is off by default.

X / Functional:

- Interpolate with `np.interp` to 2376 points spaced 1.6 cm⁻¹.
- Nominal output start is 300 cm⁻¹; input starts 184 pixels earlier to account
  for U-Net edge loss. The start shifts when that preserves more of a shorter
  input range.
- Always divide by the interpolated spectrum maximum.
- Model output is 2008 points; overhang is `(2376-2008)/2 = 184` on each side.

XM / shared Fingerprint:

- The current `is_wide=true` config selects 2284 points at 1.0 cm⁻¹ spacing.
- Nominal output start is 300 cm⁻¹, with 140-pixel edge loss.
- Always divide by the interpolated spectrum maximum.
- Model output is 2004 points.
- Because the distributed config lists `XM`, `XS`, and `XL`, and ENLIGHTEN tests
  `XM` before `XS`, this is also the genuine current path for XS/XL using that
  shared model.

Retained dedicated XS code (not reached by the current shared config):

- Interpolates to 2376 values over nominal 216–2592 cm⁻¹ using `np.linspace`.
- Produces 2008 axis values over nominal 400–2408 cm⁻¹.
- Normalizes only when `input_must_be_normalized` is true.

Axis generation in Wasatch.PY is
`1e7 / excitation_nm - 1e7 / wavelength_nm + wavenumber_correction`. The wrapper
accepts an existing wavenumber axis (preferred), or reproduces this equation
from wavelengths, excitation, and optional correction.

Edge cases in upstream include division by zero for an all-zero/non-positive
spectrum and index errors if the input range does not overlap the model output.
The wrapper reports clear validation errors before calling the model.

Runtime imports needed by the exact source are NumPy, SciPy, and
`ai_edge_litert`. SciPy's `interp1d` is imported upstream but not used; it remains
a dependency so the vendored files stay byte-identical. PySide, the ENLIGHTEN
controller, Wasatch.PY, and a connected spectrometer are not required for plain
array inference.

## 4. Separation from GUI and Wasatch.PY

`XDFeature` itself remains coupled to a controller and Qt widgets in its
constructor, despite a 2026 commit/PR described as making it easier to call from
external scripts. The computational boundary is clean, however:

`TFLite Interpreter + ModelConfig + prep_spectra_*.clean_spectrum(...)`.

The wrapper implements exactly that boundary. `process` accepts arrays.
`process_wasatch` is a thin adapter for either:

- a Wasatch.PY `ProcessedReading` (`get_processed`, `get_wavenumbers`), or
- a raw `Reading.spectrum` plus `SpectrometerSettings.wavenumbers`.

For a raw `Reading`, the wrapper does not silently reproduce dark subtraction,
ROI, intensity correction, baseline correction, or other ENLIGHTEN features.
Use a `ProcessedReading`, or apply the acquisition corrections you require and
pass the resulting array explicitly.

## 5. Raspberry Pi and Python 3.13

Realistic target: Raspberry Pi 4/5, **64-bit** Raspberry Pi OS/Debian, CPython
3.11–3.14. Python 3.13 is viable:

- ENLIGHTEN 4.3.5 declares Python `>=3.11,<3.15`.
- `ai-edge-litert==2.4.0` publishes a
  `cp313-cp313-manylinux_2_27_aarch64` wheel.
- NumPy/SciPy have current CPython 3.13 ARM64 Linux wheels.
- ENLIGHTEN's own October 2026 Pi notes tested Debian 13 and replaced full
  TensorFlow with LiteRT specifically to reduce installation/runtime burden.

Not viable without extra work: 32-bit Raspberry Pi OS/ARMv7, because the
official LiteRT package does not publish a matching 32-bit wheel. A Pi Zero 2 W
has only 512 MB; upstream says the full GUI is unsuitable. This standalone
wrapper is much smaller than ENLIGHTEN, but it has not been benchmarked on that
device, and optional dense deconvolution is especially unattractive there.

This workspace's direct Python 3.13.15 / AMD64 test loaded the shared model in
about 0.016 s and had a median 0.035 s inference over ten runs. Those numbers are
only a correctness/performance sanity check, not a Pi benchmark.

## Verification evidence

`tests/test_processor.py` and `scripts/verify_upstream_parity.py` load the saved
XS spectrum, instantiate separate LiteRT interpreters, and compare wrapper output
against direct execution of the checked-out upstream modules.

Observed on Python 3.13.15, `ai-edge-litert 2.4.0`, NumPy 2.5.5:

```text
5 passed
X-v3-8:
  points: 1250
  axis exact: True
  spectrum exact: True
  max abs delta: 0
XM_wide_model_iter062:
  points: 2002
  axis exact: True
  spectrum exact: True
  max abs delta: 0
```

This verifies the isolated inference/preprocessing/trimming path against upstream
for both distributed models. It does not validate scientific accuracy against a
known ground-truth Raman spectrum, nor does it compare against a live ENLIGHTEN
GUI acquisition on Raspberry Pi. No hardware or laser was accessed.

## Relevant history/issues

- [Issue #590](https://github.com/WasatchPhotonics/ENLIGHTEN/issues/590)
  introduced DALAI as a public feature and mentions private model storage.
- [Issue #607](https://github.com/WasatchPhotonics/ENLIGHTEN/issues/607) /
  [PR #611](https://github.com/WasatchPhotonics/ENLIGHTEN/pull/611) fixed X instruments initially selecting Fingerprint
  despite displaying Functional.
- [PR #613](https://github.com/WasatchPhotonics/ENLIGHTEN/pull/613) and
  [issue #616](https://github.com/WasatchPhotonics/ENLIGHTEN/issues/616)
  concern separate/interpolated DALAI export metadata.
- Commits `afa7412` through `08c3613` renamed DALAI to XD in September 2026;
  this was a rename, not a replacement algorithm.
- Commit `aeaf6d0` and [PR #622](https://github.com/WasatchPhotonics/ENLIGHTEN/pull/622)
  made classes easier for external scripts.
- Commit `c19421b` / PR #622 replaced `tensorflow.lite` with
  `ai_edge_litert`, motivated in part by Raspberry Pi Zero 2 W testing.

