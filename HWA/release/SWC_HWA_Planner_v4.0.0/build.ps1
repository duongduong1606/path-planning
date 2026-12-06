# Standalone build & unit-test script for SWC_HWA_Planner v4.0.0 (C11, zero-malloc, FP32)
param(
    [switch]$NativeArch,
    [switch]$RunTests
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$inc  = Join-Path $root "include"
$src  = Join-Path $root "src"
$bin  = Join-Path $root "bin"
$tst  = Join-Path $root "tests"
New-Item -ItemType Directory -Force -Path $bin | Out-Null

$archFlags = @()
if ($NativeArch) {
    $archFlags += "-march=native"
}

$sources = @(
    (Join-Path $src "pp_planner_hfsm_tcn.c"),
    (Join-Path $src "hwa_tcn_inference.c"),
    (Join-Path $src "hwa_tcn_weights.c"),
    (Join-Path $src "neural_cilqr_opt.c")
)

$dll = Join-Path $bin "libpp_hwa_nano_v4_cilqr.dll"
Write-Host "[BUILD] Compiling standalone shared library: $dll"
& gcc -std=c11 -O3 @archFlags -shared -fPIC `
    -DHWA_USE_HOLISTIC_TCN -DTCN_USE_CILQR `
    -I"$inc" -I"$src" `
    $sources -lm -o "$dll"
if ($LASTEXITCODE -ne 0) { throw "DLL build failed" }

$lib = Join-Path $bin "libpp_hwa_nano_v4_cilqr.a"
Write-Host "[BUILD] Compiling standalone static library: $lib"
$objDir = Join-Path $bin "obj"
New-Item -ItemType Directory -Force -Path $objDir | Out-Null
$objs = @()
foreach ($s in $sources) {
    $o = Join-Path $objDir ([System.IO.Path]::GetFileNameWithoutExtension($s) + ".o")
    & gcc -std=c11 -O3 @archFlags -c `
        -DHWA_USE_HOLISTIC_TCN -DTCN_USE_CILQR `
        -I"$inc" -I"$src" "$s" -o "$o"
    if ($LASTEXITCODE -ne 0) { throw "Object build failed: $s" }
    $objs += $o
}
& ar rcs "$lib" $objs
if ($LASTEXITCODE -ne 0) { throw "Static archive build failed" }
Remove-Item -Recurse -Force $objDir

if ($RunTests) {
    $testSrc = Join-Path $tst "test_swc_unit_verification.c"
    $testExe = Join-Path $env:TEMP "test_swc_unit_verification.exe"
    Write-Host "[TEST] Compiling C11 unit & SWC verification suite..."
    & gcc -std=c11 -O3 @archFlags `
        -DHWA_USE_HOLISTIC_TCN -DTCN_USE_CILQR `
        -I"$inc" -I"$src" `
        "$testSrc" "$lib" -lm -o "$testExe"
    if ($LASTEXITCODE -ne 0) { throw "Unit test build failed" }
    Write-Host "[TEST] Running C11 unit & SWC verification suite..."
    try {
        & "$testExe"
        if ($LASTEXITCODE -ne 0) { throw "Unit tests failed with exit code $LASTEXITCODE" }
    } finally {
        if (Test-Path "$testExe") { Remove-Item -Force "$testExe" }
    }
}

Write-Host "[BUILD] Done."
