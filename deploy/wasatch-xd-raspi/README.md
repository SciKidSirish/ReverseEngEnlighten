# Standalone Wasatch ENLIGHTEN XD wrapper

This workspace isolates the genuine Wasatch Photonics ENLIGHTEN **XD** pipeline
(formerly **DALAI**) from its Qt GUI. It accepts a Raman spectrum plus its
wavenumber axis, invokes the official TFLite model through LiteRT, and returns
the model-generated spectrum, output axis, and provenance metadata.

No replacement baseline or denoising algorithm is used. The three files in
`src/wasatch_xd/_upstream/` are byte-identical copies of ENLIGHTEN's
preprocessors at commit `b7ca3fceacead80e2c4c01b9341976357b41e695`.

## Setup

Python 3.11–3.14 on a 64-bit OS is recommended. This was executed successfully
with Python 3.13.15 on Windows; PyPI also publishes a CPython 3.13 ARM64 Linux
wheel for `ai-edge-litert` 2.4.0, suitable for 64-bit Raspberry Pi OS.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
```

Use `requirements-lock.txt` instead when reproducing the exact verified test
environment.

On Raspberry Pi OS / Linux, activate with `source .venv/bin/activate` and use
`python` in place of `.\.venv\Scripts\python.exe`.

## Copy-pastable saved-spectrum example

The included example is an ENLIGHTEN column CSV from an XS spectrometer. The
official shared XM/XS model is the correct model for it.

```powershell
.\.venv\Scripts\wasatch-xd.exe `
  examples\acetaminophen-xs-saved.csv `
  --model models\XM_wide_model_iter062.tflite `
  --output examples\acetaminophen-xd.csv
```

This writes `acetaminophen-xd.csv` (`Wavenumber,XD`) and a metadata JSON file.

Python usage with arrays:

```python
from wasatch_xd import XDProcessor

xd = XDProcessor("models/XM_wide_model_iter062.tflite")
result = xd.process(spectrum, wavenumbers)
print(result.wavenumbers, result.spectrum, result.metadata)
```

With a Wasatch.PY `ProcessedReading`:

```python
result = xd.process_wasatch(processed_reading)
```

With a raw Wasatch.PY `Reading`, pass its `SpectrometerSettings` so the wrapper
can obtain the Raman-shift axis:

```python
result = xd.process_wasatch(reading, settings=spectrometer_settings)
```

XD requires a calibrated, strictly increasing Raman-shift axis. A bare intensity
array is insufficient; pass `wavenumbers`, or pass `wavelengths_nm` and
`excitation_nm` to `process`. The input should already include the upstream
acquisition corrections you want (dark subtraction, ROI, Raman intensity
correction, and so on). The wrapper does not recreate those separate ENLIGHTEN
features.

## Models and licensing

`models/` contains the two official models extracted from the platform-neutral
`wp-enlighten==4.3.5` PyPI wheel. The model bytes exactly match those in
Wasatch's public ENLIGHTEN 4.3.3 Windows installer:

- `X-v3-8`: Functional region, X/XL families, 2376 → 2008 points.
- `XM_wide_model_iter062`: Fingerprint region, XM/XS/XL families, 2284 → 2004 points.

The Git repository intentionally omits the model weights. The PyPI project is
declared MIT and packages the weights, but no model-specific license statement
or redistribution grant was found. That makes normal use of the official wheel
the clearest path, while commercial redistribution of the weights is worth
confirming with Wasatch.

See [FINDINGS.md](FINDINGS.md) for the traced data flow, compatibility findings,
hashes, limitations, and parity evidence. See [COMMANDS.md](COMMANDS.md) for the
reproducible command log.

