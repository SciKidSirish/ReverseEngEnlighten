"""GUI-free adapter for the XD implementation shipped in ENLIGHTEN.

Inference and preprocessing are delegated to the genuine TFLite model and the
three preprocessing modules vendored unchanged from ENLIGHTEN.  This module
only supplies model discovery, validation, Wasatch.PY object adaptation,
post-inference trimming, and provenance metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Mapping

import numpy as np
from ai_edge_litert.interpreter import Interpreter

from ._upstream import prep_spectra_X, prep_spectra_XM, prep_spectra_XS


ENLIGHTEN_COMMIT = "b7ca3fceacead80e2c4c01b9341976357b41e695"


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as infile:
        for block in iter(lambda: infile.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class XDResult:
    """An XD spectrum on the model-generated Raman-shift axis."""

    wavenumbers: np.ndarray
    spectrum: np.ndarray
    metadata: Mapping[str, Any]


@dataclass(frozen=True)
class _ModelConfig:
    basename: str
    label: str | None
    order: int
    target_spectrometer_families: tuple[str, ...]
    input_must_be_normalized: bool
    is_wide: bool
    model_path: Path
    config_path: Path

    @classmethod
    def load(cls, model_path: Path, config_path: Path | None = None) -> "_ModelConfig":
        if config_path is None:
            config_path = model_path.with_suffix(".json")
        if not model_path.is_file():
            raise FileNotFoundError(f"XD model not found: {model_path}")
        if not config_path.is_file():
            raise FileNotFoundError(
                f"XD config not found: {config_path}. The JSON sidecar determines "
                "the genuine ENLIGHTEN preprocessing path."
            )
        with config_path.open(encoding="utf-8") as infile:
            raw = json.load(infile)
        families = tuple(str(value).upper() for value in raw.get("target_spectrometer_families", ()))
        if not families:
            raise ValueError(f"No target_spectrometer_families in {config_path}")
        return cls(
            basename=model_path.stem,
            label=raw.get("label"),
            order=int(raw.get("order", 999)),
            target_spectrometer_families=families,
            input_must_be_normalized=bool(raw.get("input_must_be_normalized", False)),
            is_wide=bool(raw.get("is_wide", False)),
            model_path=model_path.resolve(),
            config_path=config_path.resolve(),
        )


def discover_models(model_dir: str | Path) -> list[Path]:
    """Return models that have the JSON sidecars required by ENLIGHTEN."""

    root = Path(model_dir)
    return sorted(path for path in root.glob("*.tflite") if path.with_suffix(".json").is_file())


class XDProcessor:
    """Load one official XD TFLite model and process plain numeric arrays."""

    def __init__(self, model_path: str | Path, config_path: str | Path | None = None):
        model = Path(model_path)
        config = None if config_path is None else Path(config_path)
        self.config = _ModelConfig.load(model, config)
        self.interpreter = Interpreter(model_path=str(self.config.model_path))
        self.interpreter.allocate_tensors()

        # This priority exactly matches XDFeature.process_XD in ENLIGHTEN.  The
        # distributed Fingerprint config lists both XM and XS, so ENLIGHTEN
        # intentionally selects the XM preprocessor for that shared model.
        families = self.config.target_spectrometer_families
        if "X" in families:
            self._preprocessor = prep_spectra_X
            self._preprocessor_name = "prep_spectra_X.clean_spectrum"
        elif "XM" in families:
            self._preprocessor = prep_spectra_XM
            self._preprocessor_name = "prep_spectra_XM.clean_spectrum"
        elif "XS" in families:
            self._preprocessor = prep_spectra_XS
            self._preprocessor_name = "prep_spectra_XS.clean_spectrum"
        else:
            raise ValueError(f"Unsupported XD target families: {families}")

    @staticmethod
    def wavenumbers_from_wavelengths(
        wavelengths_nm: Iterable[float],
        excitation_nm: float,
        wavenumber_correction: float = 0.0,
    ) -> np.ndarray:
        """Generate Raman shifts using Wasatch.PY's underlying equation."""

        wavelengths = np.asarray(wavelengths_nm, dtype=np.float64)
        if excitation_nm <= 0:
            raise ValueError("excitation_nm must be positive")
        if np.any(wavelengths <= 0):
            raise ValueError("wavelengths_nm must all be positive")
        return 1e7 / float(excitation_nm) - 1e7 / wavelengths + float(wavenumber_correction)

    def process(
        self,
        spectrum: Iterable[float],
        wavenumbers: Iterable[float] | None = None,
        *,
        wavelengths_nm: Iterable[float] | None = None,
        excitation_nm: float | None = None,
        wavenumber_correction: float = 0.0,
        deconvolute: bool = False,
        avg_resolution: float | None = None,
        left_trim_cm: float | None = None,
        right_trim_cm: float | None = None,
    ) -> XDResult:
        """Process a spectrum through the genuine ENLIGHTEN XD implementation.

        Supply a Raman-shift axis in ``wavenumbers``.  Alternatively supply
        ``wavelengths_nm`` and ``excitation_nm`` so the Raman-shift axis can be
        generated.  The spectrum should already contain whichever acquisition
        corrections you want applied before XD (for example dark subtraction,
        horizontal ROI, and Raman intensity correction).
        """

        y = np.asarray(spectrum, dtype=np.float64)
        if wavenumbers is None:
            if wavelengths_nm is None or excitation_nm is None:
                raise ValueError(
                    "XD requires a Raman-shift axis: provide wavenumbers, or both "
                    "wavelengths_nm and excitation_nm"
                )
            x = self.wavenumbers_from_wavelengths(
                wavelengths_nm, excitation_nm, wavenumber_correction
            )
        else:
            if wavelengths_nm is not None or excitation_nm is not None:
                raise ValueError("Provide wavenumbers or wavelength inputs, not both")
            x = np.asarray(wavenumbers, dtype=np.float64)

        self._validate_input(x, y)
        if deconvolute and (avg_resolution is None or avg_resolution <= 0):
            raise ValueError("deconvolute=True requires a positive avg_resolution")

        input_details = self.interpreter.get_input_details()[0]
        output_details = self.interpreter.get_output_details()[0]
        eeprom = SimpleNamespace(avg_resolution=avg_resolution or 0.0)
        out_x, out_y = self._preprocessor.clean_spectrum(
            self.interpreter,
            x,
            y,
            eeprom,
            deconvolute,
            model_config=self.config,
        )
        out_x = np.asarray(out_x)
        out_y = np.asarray(out_y)

        trim_start = x[0] if left_trim_cm is None else float(left_trim_cm)
        trim_end = x[-1] if right_trim_cm is None else float(right_trim_cm)
        if trim_start > trim_end:
            raise ValueError("left_trim_cm must not exceed right_trim_cm")
        keep = (trim_start <= out_x) & (out_x <= trim_end)
        out_x = out_x[keep]
        out_y = out_y[keep]
        if out_x.size == 0:
            raise ValueError("Trimming removed the entire XD result")

        metadata = {
            "algorithm": "Wasatch Photonics ENLIGHTEN XD (formerly DALAI)",
            "enlighten_commit": ENLIGHTEN_COMMIT,
            "model_name": self.config.basename,
            "model_label": self.config.label,
            "model_sha256": _sha256(self.config.model_path),
            "config_sha256": _sha256(self.config.config_path),
            "target_spectrometer_families": list(self.config.target_spectrometer_families),
            "preprocessor": self._preprocessor_name,
            "input_must_be_normalized": self.config.input_must_be_normalized,
            "is_wide": self.config.is_wide,
            "model_input_shape": input_details["shape"].tolist(),
            "model_output_shape": output_details["shape"].tolist(),
            "input_points": int(x.size),
            "input_wavenumber_range_cm-1": [float(x[0]), float(x[-1])],
            "output_points": int(out_x.size),
            "output_wavenumber_range_cm-1": [float(out_x[0]), float(out_x[-1])],
            "deconvoluted": bool(deconvolute),
            "avg_resolution": None if avg_resolution is None else float(avg_resolution),
            "left_trim_cm": left_trim_cm,
            "right_trim_cm": right_trim_cm,
        }
        return XDResult(wavenumbers=out_x, spectrum=out_y, metadata=metadata)

    def process_wasatch(
        self,
        reading: Any,
        settings: Any | None = None,
        **kwargs: Any,
    ) -> XDResult:
        """Adapt a Wasatch.PY ProcessedReading or Reading plus settings.

        ``ProcessedReading`` supplies ``get_processed`` and ``get_wavenumbers``.
        A raw ``Reading`` supplies ``spectrum`` and needs a
        ``SpectrometerSettings`` object with ``wavenumbers``.
        """

        if hasattr(reading, "get_processed") and hasattr(reading, "get_wavenumbers"):
            spectrum = reading.get_processed()
            wavenumbers = reading.get_wavenumbers()
            if settings is None:
                settings = getattr(reading, "settings", None)
        else:
            spectrum = getattr(reading, "spectrum", None)
            if settings is None:
                settings = getattr(reading, "settings", None)
            wavenumbers = None if settings is None else getattr(settings, "wavenumbers", None)
        if spectrum is None:
            raise ValueError("Wasatch reading has no spectrum")
        if wavenumbers is None:
            raise ValueError("Wasatch reading/settings have no Raman-shift axis")
        if kwargs.get("avg_resolution") is None and settings is not None:
            eeprom = getattr(settings, "eeprom", None)
            if eeprom is not None:
                kwargs["avg_resolution"] = getattr(eeprom, "avg_resolution", None)
        return self.process(spectrum, wavenumbers, **kwargs)

    @staticmethod
    def _validate_input(x: np.ndarray, y: np.ndarray) -> None:
        if x.ndim != 1 or y.ndim != 1:
            raise ValueError("wavenumbers and spectrum must be one-dimensional")
        if x.size != y.size or x.size < 2:
            raise ValueError("wavenumbers and spectrum must have the same length >= 2")
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            raise ValueError("wavenumbers and spectrum must contain only finite values")
        if not np.all(np.diff(x) > 0):
            raise ValueError("wavenumbers must be strictly increasing")
        if np.max(y) <= 0:
            raise ValueError("spectrum maximum must be positive for XD normalization")

