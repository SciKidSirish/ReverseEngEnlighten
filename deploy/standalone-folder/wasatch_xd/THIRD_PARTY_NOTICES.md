# Third-party and upstream notices

## ENLIGHTEN preprocessing source

The files under `src/wasatch_xd/_upstream/` are unmodified copies from:

`WasatchPhotonics/ENLIGHTEN`, commit
`b7ca3fceacead80e2c4c01b9341976357b41e695`, paths
`src/wp_enlighten/post_processing/XDAdditionalFiles/prep_spectra_*.py`.

ENLIGHTEN is distributed under the MIT License. Copyright © 2026 Wasatch
Photonics. The upstream license is preserved in `LICENSE.ENLIGHTEN`.

## XD model files

The `.tflite` and paired `.json` files in `models/` were extracted from the
official `wp-enlighten==4.3.5` PyPI wheel. The two model binaries are byte-for-
byte identical to those in the public official installer
`Enlighten-Setup64-4.3.3.exe`, downloaded from
`https://wasatchphotonics.com/binaries/apps/enlighten/beta/`. The PyPI JSON
sidecars are newer and add XL to the supported family lists.

The PyPI distribution declares the project MIT, but no model-specific license,
EULA, or redistribution notice was found adjacent to the models or in the public
source tree. Confirm commercial redistribution rights with Wasatch rather than
assuming the source-code license necessarily covers separately maintained model
weights.

## LiteRT

`ai-edge-litert` is provided by Google AI Edge under Apache-2.0. It is installed
as a dependency and is not vendored here.

