# Raspberry Pi installation

This package requires a 64-bit ARM operating system and Python 3.11–3.14.

Check the Pi before installing:

```bash
uname -m
python3 --version
```

`uname -m` must print `aarch64` (or `arm64`). Extract the archive, enter its
directory, and run:

```bash
chmod +x raspi-install.sh
./raspi-install.sh
```

No `sudo` is used. If `python3 -m venv` reports that `ensurepip` is unavailable,
the Pi is missing its distribution-provided venv package. Install the matching
`python3-venv` package using your normal OS administration process, then rerun
the script.

Smoke-test the genuine shared XM/XS model:

```bash
.venv/bin/wasatch-xd \
  examples/acetaminophen-xs-saved.csv \
  --model models/XM_wide_model_iter062.tflite \
  --output examples/acetaminophen-xd.csv
```

The command should create `examples/acetaminophen-xd.csv` and
`examples/acetaminophen-xd.csv.metadata.json`.
