from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ai_edge_litert.interpreter import Interpreter

from wasatch_xd import XDProcessor, discover_models


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
EXAMPLE = ROOT / "examples" / "acetaminophen-xs-saved.csv"
UPSTREAM = ROOT / "upstream" / "ENLIGHTEN" / "src" / "wp_enlighten" / "post_processing" / "XDAdditionalFiles"


def load_example() -> tuple[np.ndarray, np.ndarray]:
    lines = EXAMPLE.read_text(encoding="utf-8").splitlines()
    header = next(i for i, line in enumerate(lines) if line == "Pixel,Wavenumber,Processed")
    rows = csv.DictReader(lines[header:])
    x, y = [], []
    for row in rows:
        x.append(float(row["Wavenumber"]))
        y.append(float(row["Processed"]))
    return np.asarray(x), np.asarray(y)


def import_upstream(name: str):
    path = UPSTREAM / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"parity_{name}", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("model_name", "module_name"),
    [
        ("X-v3-8", "prep_spectra_X"),
        # The official config lists XM before XS in ENLIGHTEN's priority chain.
        ("XM_wide_model_iter062", "prep_spectra_XM"),
    ],
)
def test_wrapper_matches_upstream_preprocessor_exactly(model_name: str, module_name: str):
    x, y = load_example()
    model_path = MODELS / f"{model_name}.tflite"
    processor = XDProcessor(model_path)
    wrapped = processor.process(y, x)

    upstream = import_upstream(module_name)
    reference_model = Interpreter(model_path=str(model_path))
    reference_model.allocate_tensors()
    config_data = json.loads(model_path.with_suffix(".json").read_text(encoding="utf-8"))
    model_config = SimpleNamespace(
        basename=model_name,
        input_must_be_normalized=config_data.get("input_must_be_normalized", False),
        is_wide=config_data.get("is_wide", False),
    )
    expected_x, expected_y = upstream.clean_spectrum(
        reference_model,
        x,
        y,
        SimpleNamespace(avg_resolution=0.0),
        False,
        model_config=model_config,
    )

    np.testing.assert_array_equal(wrapped.wavenumbers, expected_x)
    np.testing.assert_array_equal(wrapped.spectrum, expected_y)


def test_official_models_are_discoverable():
    assert [path.name for path in discover_models(MODELS)] == [
        "X-v3-8.tflite",
        "XM_wide_model_iter062.tflite",
    ]


def test_wasatch_processed_reading_adapter():
    x, y = load_example()

    class FakeProcessedReading:
        settings = SimpleNamespace(eeprom=SimpleNamespace(avg_resolution=7.0))

        def get_processed(self):
            return y

        def get_wavenumbers(self):
            return x

    direct = XDProcessor(MODELS / "XM_wide_model_iter062.tflite").process(y, x)
    adapted = XDProcessor(MODELS / "XM_wide_model_iter062.tflite").process_wasatch(
        FakeProcessedReading()
    )
    np.testing.assert_array_equal(adapted.wavenumbers, direct.wavenumbers)
    np.testing.assert_array_equal(adapted.spectrum, direct.spectrum)


def test_requires_axis():
    _, y = load_example()
    processor = XDProcessor(MODELS / "XM_wide_model_iter062.tflite")
    with pytest.raises(ValueError, match="Raman-shift axis"):
        processor.process(y)

