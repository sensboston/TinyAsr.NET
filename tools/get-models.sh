#!/usr/bin/env bash
# Downloads the model files of the pinned tinyasr commit into models/ and checks them.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models
for f in en-ru-uk.tzf.gz silero_vad.onnx.gz; do
  [ -f "models/$f" ] || curl -fsSL --retry 3 -o "models/$f" "https://raw.githubusercontent.com/dkaraush/tinyasr/c2e03f26442ab2e4b9e14c3919a85eede2f86d84/models/$f"
done
cd models
if command -v sha256sum >/dev/null; then sha256sum -c ../tools/models.sha256; else shasum -a 256 -c ../tools/models.sha256; fi
