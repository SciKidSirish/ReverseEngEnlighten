"""Command-line interface for saved two-column/ENLIGHTEN CSV spectra."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .processor import XDProcessor


def _load_csv(path: Path) -> tuple[list[float], list[float]]:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    header_index = None
    for index, line in enumerate(lines):
        lowered = [field.strip().lower() for field in next(csv.reader([line]))]
        if "wavenumber" in lowered and any(name in lowered for name in ("processed", "spectrum", "intensity")):
            header_index = index
            break
    if header_index is None:
        raise ValueError("CSV needs Wavenumber and Processed/Spectrum/Intensity columns")
    rows = csv.DictReader(lines[header_index:])
    fields = {field.lower(): field for field in (rows.fieldnames or [])}
    y_name = next(fields[name] for name in ("processed", "spectrum", "intensity") if name in fields)
    x_name = fields["wavenumber"]
    x, y = [], []
    for row in rows:
        if row.get(x_name) and row.get(y_name):
            x.append(float(row[x_name]))
            y.append(float(row[y_name]))
    return x, y


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run genuine ENLIGHTEN XD inference")
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--left-trim", type=float)
    parser.add_argument("--right-trim", type=float)
    args = parser.parse_args(argv)

    x, y = _load_csv(args.input_csv)
    processor = XDProcessor(args.model)
    result = processor.process(
        y,
        x,
        left_trim_cm=args.left_trim,
        right_trim_cm=args.right_trim,
    )
    with args.output.open("w", newline="", encoding="utf-8") as outfile:
        writer = csv.writer(outfile)
        writer.writerow(["Wavenumber", "XD"])
        writer.writerows(zip(result.wavenumbers, result.spectrum))
    metadata_path = args.output.with_suffix(args.output.suffix + ".metadata.json")
    metadata_path.write_text(json.dumps(result.metadata, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

