#!/usr/bin/env bash
# Downloads model files of the pinned tinyasr commit into models/ and checks them.
#   get-models.sh                    en-ru-uk and Silero VAD, what the build needs
#   get-models.sh ja fr-de tinylid   more of them, by the start of the file name
#   get-models.sh all                all of them (1.3 GB)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models
url=https://raw.githubusercontent.com/dkaraush/tinyasr/c2e03f26442ab2e4b9e14c3919a85eede2f86d84/models
[ $# -gt 0 ] || set -- en-ru-uk
for want in silero_vad "$@"; do
  found=
  while read -r sum name; do
    f=${name#\*}
    [ "$want" = all ] || [ "$want" = "${f%%.*}" ] || continue
    found=1
    [ -f "models/$f" ] || curl -fsSL --retry 3 -o "models/$f" "$url/$f"
    if command -v sha256sum >/dev/null; then got=$(sha256sum "models/$f"); else got=$(shasum -a 256 "models/$f"); fi
    [ "${got%% *}" = "$sum" ] || { echo "$f: wrong checksum" >&2; exit 1; }
    echo "$f: OK"
  done < tools/models.sha256
  [ -n "$found" ] || { echo "no such model: $want" >&2; exit 1; }
done
