# SWC_HWA_Planner v4.0.0 — Automated Hardware Benchmark & Cross-Evaluation Runner
# Windows PowerShell 5.1 compatible.

$ErrorActionPreference = "Stop"

$BenchDir   = Split-Path -Parent $MyInvocation.MyCommand.Path
$ReleaseDir = Split-Path -Parent $BenchDir
$SrcDir     = Join-Path $ReleaseDir "src"
$IncDir     = Join-Path $ReleaseDir "include"
$EvidDir    = Join-Path $ReleaseDir "evidence"
$BuildPort  = Join-Path $BenchDir "build_portable"
$BuildNat   = Join-Path $BenchDir "build_native"
$BuildFast  = Join-Path $BenchDir "build_fastmath"
$BuildInt8  = Join-Path $BenchDir "build_int8"
$BuildMcu   = Join-Path $BenchDir "build_mcu_int8_fp32"

New-Item -ItemType Directory -Force -Path $BuildPort, $BuildNat, $BuildFast, $BuildInt8, $BuildMcu, $EvidDir | Out-Null

$Sources = @(
    "pp_planner_hfsm_tcn.c",
    "hwa_tcn_inference.c",
    "hwa_tcn_weights.c",
    "neural_cilqr_opt.c"
)

$CommonFlags = @(
    "-std=c11",
    "-Wall",
    "-Wextra",
    "-DHWA_USE_HOLISTIC_TCN",
    "-DTCN_USE_CILQR",
    "-I$IncDir",
    "-I$SrcDir"
)

function Build-And-Measure {
    param(
        [string]$Label,
        [string]$OutDir,
        [string[]]$OptFlags,
        [bool]$RunBench,
        [bool]$UseInt8Weights = $false
    )
    Write-Host "`n[BUILD] $Label ($($OptFlags -join ' '))"
    $Objs = @()
    $CurSources = @("pp_planner_hfsm_tcn.c", "hwa_tcn_inference.c", $(if ($UseInt8Weights) { "hwa_tcn_weights_int8.c" } else { "hwa_tcn_weights.c" }), "neural_cilqr_opt.c")
    foreach ($s in $CurSources) {
        $base = [System.IO.Path]::GetFileNameWithoutExtension($s)
        $srcPath = Join-Path $SrcDir $s
        $objPath = Join-Path $OutDir "$base.o"
        $args = @("-c", $srcPath, "-o", $objPath, "-fstack-usage") + $CommonFlags + $OptFlags
        & gcc @args
        if ($LASTEXITCODE -ne 0) { throw "gcc failed on $s ($Label)" }
        $Objs += $objPath
    }

    # Static binary section sizes (size + objdump -h)
    $sizeOut = Join-Path $OutDir "size.txt"
    $objdumpOut = Join-Path $OutDir "objdump_h.txt"
    & size @Objs | Out-File -Encoding utf8 $sizeOut
    & objdump -h @Objs | Out-File -Encoding utf8 $objdumpOut

    # Shared library for Python parity/accuracy check
    $dllPath = Join-Path $OutDir "libhwa_tcn_$Label.dll"
    $wObj = if ($UseInt8Weights) { Join-Path $OutDir "hwa_tcn_weights_int8.o" } else { Join-Path $OutDir "hwa_tcn_weights.o" }
    $tcnObjs = @(
        (Join-Path $OutDir "hwa_tcn_inference.o"),
        $wObj
    )
    & gcc -shared -o $dllPath @tcnObjs -lm
    if ($LASTEXITCODE -ne 0) { throw "gcc DLL link failed ($Label)" }

    if ($RunBench) {
        $benchObj = Join-Path $OutDir "bench_hwa_ecu.o"
        $benchExe = Join-Path $OutDir "bench_hwa_ecu_$Label.exe"
        $bArgs = @("-c", (Join-Path $BenchDir "bench_hwa_ecu.c"), "-o", $benchObj) + $CommonFlags + $OptFlags
        & gcc @bArgs
        if ($LASTEXITCODE -ne 0) { throw "gcc failed on bench_hwa_ecu.c ($Label)" }

        & gcc -o $benchExe $benchObj @Objs -lm
        if ($LASTEXITCODE -ne 0) { throw "gcc link failed on bench_hwa_ecu ($Label)" }

        # Check DLL imports (verify zero CUDA/OpenCL/GPU libs)
        $importsOut = Join-Path $OutDir "imports.txt"
        & objdump -p $benchExe | Select-String "DLL Name:" | Out-File -Encoding utf8 $importsOut

        $jsonOut = Join-Path $EvidDir "host_bench_$Label.json"
        Write-Host "[RUN] $benchExe $Label $jsonOut"
        & $benchExe $Label $jsonOut
        if ($LASTEXITCODE -ne 0) { throw "Benchmark execution failed ($Label)" }
    }
}

Build-And-Measure -Label "portable" -OutDir $BuildPort -OptFlags @("-O3") -RunBench $true
Build-And-Measure -Label "native"   -OutDir $BuildNat  -OptFlags @("-O3", "-march=native") -RunBench $true
Build-And-Measure -Label "fastmath" -OutDir $BuildFast -OptFlags @("-O3", "-march=native", "-ffast-math") -RunBench $false
Build-And-Measure -Label "int8"     -OutDir $BuildInt8 -OptFlags @("-O3", "-DHWA_WEIGHTS_INT8=1") -RunBench $true -UseInt8Weights $true
Build-And-Measure -Label "mcu_int8_fp32" -OutDir $BuildMcu -OptFlags @("-O3", "-DHWA_WEIGHTS_INT8=1", "-DCILQR_USE_FP32=1") -RunBench $true -UseInt8Weights $true

Write-Host "`n[ANALYZE] Running ECU cross-evaluation and report generator..."
$PyExe = "C:\Users\PC\miniconda3\envs\lateral-planning\python.exe"
if (-not (Test-Path $PyExe)) { $PyExe = "python" }

& $PyExe (Join-Path $BenchDir "analyze_ecu_projection.py")
if ($LASTEXITCODE -ne 0) { throw "analyze_ecu_projection.py failed" }

Write-Host "`n[DONE] Hardware benchmark & ECU cross-evaluation complete."
