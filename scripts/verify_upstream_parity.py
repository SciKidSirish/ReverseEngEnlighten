"""Generate a human-readable parity report against the checked-out ENLIGHTEN code."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from ai_edge_litert.interpreter import Interpreter

from wasatch_xd import XDProcessor


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream/ENLIGHTEN/src/wp_enlighten/post_processing/XDAdditionalFiles"


def load_example():
    lines = (ROOT / "examples/acetaminophen-xs-saved.csv").read_text(encoding="utf-8").splitlines()
    header = next(i for i, line in enumerate(lines) if line == "Pixel,Wavenumber,Processed")
    rows = csv.DictReader(lines[header:])
    data = [(float(row["Wavenumber"]), float(row["Processed"])) for row in rows]
    return np.asarray([row[0] for row in data]), np.asarray([row[1] for row in data])


def load_module(name):
    spec = importlib.util.spec_from_file_location(name, UPSTREAM / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    x, y = load_example()
    for basename, module_name in (
        ("X-v3-8", "prep_spectra_X"),
        ("XM_wide_model_iter062", "prep_spectra_XM"),
    ):
        model_path = ROOT / "models" / f"{basename}.tflite"
        actual = XDProcessor(model_path).process(y, x)
        config = json.loads(model_path.with_suffix(".json").read_text(encoding="utf-8"))
        reference_model = Interpreter(model_path=str(model_path))
        reference_model.allocate_tensors()
        expected_x, expected_y = load_module(module_name).clean_spectrum(
            reference_model,
            x,
            y,
            SimpleNamespace(avg_resolution=0.0),
            False,
            model_config=SimpleNamespace(
                basename=basename,
                input_must_be_normalized=config.get("input_must_be_normalized", False),
                is_wide=config.get("is_wide", False),
            ),
        )
        print(f"{basename}:")
        print(f"  points: {len(actual.spectrum)}")
        print(f"  axis exact: {np.array_equal(actual.wavenumbers, expected_x)}")
        print(f"  spectrum exact: {np.array_equal(actual.spectrum, expected_y)}")
        print(f"  max abs delta: {np.max(np.abs(actual.spectrum - expected_y)):.17g}")


if __name__ == "__main__":
    main()

