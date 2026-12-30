# Downloads the model files of the pinned tinyasr commit into models/ and checks them.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$dir = Join-Path $PSScriptRoot '../models'
New-Item -ItemType Directory -Force $dir | Out-Null
foreach ($line in Get-Content (Join-Path $PSScriptRoot 'models.sha256')) {
    $hash, $name = $line -split '[ *]+'
    $file = Join-Path $dir $name
    if (-not (Test-Path $file)) { Invoke-WebRequest -UseBasicParsing "https://raw.githubusercontent.com/dkaraush/tinyasr/c2e03f26442ab2e4b9e14c3919a85eede2f86d84/models/$name" -OutFile $file }
    if ((Get-FileHash $file -Algorithm SHA256).Hash -ne $hash) { throw "${name}: wrong checksum" }
}
