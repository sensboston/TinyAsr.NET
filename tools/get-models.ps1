# Downloads model files of the pinned tinyasr commit into models/ and checks them.
#   get-models.ps1                    en-ru-uk and Silero VAD, what the build needs
#   get-models.ps1 ja fr-de tinylid   more of them, by the start of the file name
#   get-models.ps1 all                all of them (1.3 GB)
param([Parameter(ValueFromRemainingArguments)][string[]]$Names = @('en-ru-uk'))
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$dir = Join-Path $PSScriptRoot '../models'
New-Item -ItemType Directory -Force $dir | Out-Null
$files = Get-Content (Join-Path $PSScriptRoot 'models.sha256') | ForEach-Object {
    $hash, $name = $_ -split '[ *]+'
    [pscustomobject]@{ Hash = $hash; Name = $name; Model = $name.Split('.')[0] }
}
foreach ($want in @('silero_vad') + $Names) {
    $found = @($files | Where-Object { $want -eq 'all' -or $_.Model -eq $want })
    if ($found.Count -eq 0) { throw "no such model: $want" }
    foreach ($f in $found) {
        $file = Join-Path $dir $f.Name
        if (-not (Test-Path $file)) { Invoke-WebRequest -UseBasicParsing "https://raw.githubusercontent.com/dkaraush/tinyasr/c2e03f26442ab2e4b9e14c3919a85eede2f86d84/models/$($f.Name)" -OutFile $file }
        if ((Get-FileHash $file -Algorithm SHA256).Hash -ne $f.Hash) { throw "$($f.Name): wrong checksum" }
        "$($f.Name): OK"
    }
}
