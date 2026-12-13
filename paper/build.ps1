# Build paper/main.pdf: regenerate the numbers, then compile with Tectonic.
#   powershell -ExecutionPolicy Bypass -File paper/build.ps1            (from the repo root)
#   powershell -ExecutionPolicy Bypass -File paper/build.ps1 -SkipNumbers
# Run `uv run python scripts/make_results.py` first if the response cache changed.
# Tectonic: `tectonic` on PATH, or $env:TECTONIC, or C:\data\tools\tectonic\tectonic.exe (official 0.17.0 release).
# Bash equivalent: uv run python scripts/paper_numbers.py && cd paper && tectonic --keep-logs --keep-intermediates main.tex
param([switch]$SkipNumbers)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$paper = Join-Path $repo "paper"

if (-not $SkipNumbers) {
    Push-Location $repo
    try { uv run python scripts/paper_numbers.py; if ($LASTEXITCODE -ne 0) { throw "paper_numbers.py failed" } }
    finally { Pop-Location }
}

$tectonic = $env:TECTONIC
if (-not $tectonic) {
    $cmd = Get-Command tectonic -ErrorAction SilentlyContinue
    if ($cmd) { $tectonic = $cmd.Source } else { $tectonic = "C:\data\tools\tectonic\tectonic.exe" }
}
if (-not (Test-Path $tectonic)) { throw "Tectonic not found (set `$env:TECTONIC)" }

Push-Location $paper
try {
    # Stale intermediates from an earlier build must not be reused (all of these are git-ignored).
    foreach ($ext in "aux", "bbl", "blg", "log", "out") { Remove-Item -ErrorAction SilentlyContinue "main.$ext" }
    # Tectonic writes main.log only when intermediates are kept.
    & $tectonic --keep-logs --keep-intermediates main.tex
    if ($LASTEXITCODE -ne 0) { throw "tectonic failed" }
    $bad = Select-String -Path main.log -Pattern "undefined"
    if ($bad) { $bad | ForEach-Object { Write-Warning $_.Line }; throw "undefined references/citations in main.log" }
    $over = (Select-String -Path main.log -Pattern "^Overfull").Count
    Remove-Item -ErrorAction SilentlyContinue main.aux, main.out
    Write-Host "paper/main.pdf built; 0 undefined references/citations; $over overfull boxes (see paper/main.log)."
}
finally { Pop-Location }
