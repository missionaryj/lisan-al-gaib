# Builds larp.exe for Ryzen 7000 (Zen 4) and newer: the zen4 profile (release
# with fat LTO and one codegen unit) compiled with -C target-cpu=znver4.
# The explicit --target keeps the flag off build scripts and proc macros, so
# this also builds on a processor without AVX-512 (the result only runs on
# one with it). Output: target\x86_64-pc-windows-msvc\zen4\larp.exe
param([int]$Jobs = 0)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$env:RUSTFLAGS = '-C target-cpu=znver4'
$cargoArgs = @('build', '--profile', 'zen4', '-p', 'larp', '--target', 'x86_64-pc-windows-msvc')
if ($Jobs -gt 0) { $cargoArgs += @('-j', $Jobs) }
& cargo @cargoArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$targetDir = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path (Get-Location) 'target' }
$exe = Join-Path $targetDir 'x86_64-pc-windows-msvc\zen4\larp.exe'
Write-Host "built $exe"
