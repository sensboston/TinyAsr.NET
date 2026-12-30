#!/bin/sh
# Builds the page into web/site: needs the wasm-tools workload and the files of tools/get-models.sh
set -e
cd "$(dirname "$0")"
rm -rf site
dotnet publish TinyAsr.NET.Web.csproj -c Release -o bin/publish
cp -r bin/publish/wwwroot site
mkdir -p site/models site/samples
cp ../models/en-ru-uk.tzf.gz ../models/silero_vad.onnx.gz site/models/
cp ../tests/TinyAsr.NET.Tests/audio/en4.wav site/samples/en.wav
cp ../tests/TinyAsr.NET.Tests/audio/ru2.wav site/samples/ru.wav
cp ../THIRD-PARTY-NOTICES.md site/
