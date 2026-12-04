# wasatch_xd standalone folder

Copy the entire `wasatch_xd` directory into your Python repository. Install the
three runtime dependencies in your virtual environment:

```bash
python -m pip install ai-edge-litert numpy scipy
```

Example:

```python
from pathlib import Path
import wasatch_xd
from wasatch_xd import XDProcessor

package_dir = Path(wasatch_xd.__file__).resolve().parent
processor = XDProcessor(
    package_dir / "models" / "XM_wide_model_iter062.tflite"
)

result = processor.process(
    spectrum=reading.spectrum,
    wavenumbers=spectrometer_settings.wavenumbers,
)

xd_axis = result.wavenumbers
xd_spectrum = result.spectrum
```

Use `X-v3-8.tflite` for the Functional/X-family model. Use
`XM_wide_model_iter062.tflite` for the shared Fingerprint/XM/XS model.

Keep each `.json` configuration beside its matching `.tflite` model.
