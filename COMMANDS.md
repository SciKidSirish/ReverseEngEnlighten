# Reproducible command log

Commands below are PowerShell and are shown with workspace-relative paths. They
cover the material acquisition, extraction, setup, and verification steps. The
failed first clone attempts (sandbox network blocked) were rerun unchanged with
network approval. No command accessed a spectrometer or laser.

## Source acquisition and revision checks

```powershell
git clone https://github.com/WasatchPhotonics/ENLIGHTEN.git upstream/ENLIGHTEN
git clone https://github.com/WasatchPhotonics/Wasatch.PY.git upstream/Wasatch.PY
git -C upstream/ENLIGHTEN rev-parse HEAD
git -C upstream/Wasatch.PY rev-parse HEAD
rg -n -i --hidden --glob '!*.pyc' "dalai|wp[ _-]?xd|fluorescen|noise|deep.?learning|onnx|tensorflow|torch|model" upstream/ENLIGHTEN
rg -n -i --hidden --glob '!*.pyc' "dalai|wp[ _-]?xd|fluorescen|noise|wavenumber" upstream/Wasatch.PY
git -C upstream/ENLIGHTEN log --all --date=short --format='%h %ad %s' -- src/wp_enlighten/post_processing/XDFeature.py src/wp_enlighten/post_processing/XDAdditionalFiles
git -C upstream/ENLIGHTEN log --all -i -G 'DALAI|XD_models|XDFeature|tensorflow.lite|ai_edge_litert' --date=short --format='%h %ad %s' --all
curl.exe -L --fail -H "Accept: application/vnd.github+json" -o upstream/issues-dalai.json "https://api.github.com/search/issues?q=repo%3AWasatchPhotonics%2FENLIGHTEN+DALAI+in%3Atitle%2Cbody&per_page=100"
curl.exe -L --fail -H "Accept: application/vnd.github+json" -o upstream/issues-xd.json "https://api.github.com/search/issues?q=repo%3AWasatchPhotonics%2FENLIGHTEN+XD+in%3Atitle%2Cbody&per_page=100"
```

## Official installer and model extraction cross-check

```powershell
curl.exe -L --fail --retry 2 -o upstream/installers/Enlighten-Setup64-4.3.3.exe https://wasatchphotonics.com/binaries/apps/enlighten/beta/Enlighten-Setup64-4.3.3.exe
curl.exe -L --fail -H "Accept: application/vnd.github+json" -o upstream/installers/innoextract-release.json https://api.github.com/repos/UserUnknownFactor/innoextract_win/releases/latest
curl.exe -L --fail --retry 2 -o upstream/installers/innoextract670.zip https://github.com/UserUnknownFactor/innoextract_win/releases/download/670/innoextract670.zip
Expand-Archive -LiteralPath upstream/installers/innoextract670.zip -DestinationPath upstream/installers/innoextract670 -Force
& upstream/installers/innoextract670/innoextract.exe --silent --output-dir upstream/installers/Enlighten-4.3.3-extracted upstream/installers/Enlighten-Setup64-4.3.3.exe
Get-FileHash -Algorithm SHA256 upstream/installers/Enlighten-Setup64-4.3.3.exe
Get-ChildItem -Recurse upstream/installers/Enlighten-4.3.3-extracted -Filter '*.tflite' | Get-FileHash -Algorithm SHA256
```

## Current PyPI model distribution

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy scipy ai-edge-litert pytest
.\.venv\Scripts\python.exe -m pip download --no-deps --dest upstream/pypi wp-enlighten==4.3.5
New-Item -ItemType Directory -Force -Path upstream/pypi/wp_enlighten-4.3.5
.\.venv\Scripts\python.exe -m zipfile -e upstream/pypi/wp_enlighten-4.3.5-py3-none-any.whl upstream/pypi/wp_enlighten-4.3.5
Copy-Item upstream/pypi/wp_enlighten-4.3.5/wp_enlighten/assets/example_data/XD_models/X-v3-8.* models
Copy-Item upstream/pypi/wp_enlighten-4.3.5/wp_enlighten/assets/example_data/XD_models/XM_wide_model_iter062.* models
```

PyPI ARM64/Python 3.13 wheel availability was checked with:

```powershell
curl.exe -L --fail -o upstream/ai-edge-litert-2.4.0.json https://pypi.org/pypi/ai-edge-litert/2.4.0/json
$j = Get-Content -Raw upstream/ai-edge-litert-2.4.0.json | ConvertFrom-Json
$j.urls | Select-Object filename,packagetype,size,python_version
```

## Install and verify the isolated wrapper

```powershell
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\verify_upstream_parity.py
.\.venv\Scripts\wasatch-xd.exe examples\acetaminophen-xs-saved.csv --model models\XM_wide_model_iter062.tflite --output examples\acetaminophen-xd.csv
```

Exact tested environment:

```text
Python 3.13.15 (Windows AMD64)
ai-edge-litert==2.4.0
numpy==2.5.5
scipy==1.18.1
pytest==9.2.0
```

