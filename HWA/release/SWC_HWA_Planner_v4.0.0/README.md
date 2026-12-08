# SWC_HWA_Planner v4.1.0 — Production Release Package

**Hybrid Holistic Neural (`HWA v4.1-Nano`, 151,674 params, Poly-Residual — FP32 & INT8) + Nonlinear AL-CILQR + Deterministic HFSM**  
Pure C11 | Zero-Malloc | Bitwise Deterministic | 40 Hz (`25 ms`) | Caller-Owned State `23,208 B` (`< 32 KB`) | Total RAM `54.35 KB` (`< 64 KB`)

## Key Highlights (`v4.1.0` Poly-Residual + Optimized vs `v4.0.0` Baseline)

| Metric | `v4.0.0` Baseline | **`v4.1.0` FP32** *(Default)* | **`v4.1.0` INT8** (`-DHWA_WEIGHTS_INT8=1`) | **`v4.1.0` MCU** (`INT8 + CILQR_USE_FP32`) |
|---|---:|---:|---:|---:|
| **Host Mean (`P1`, `-O3` Portable)** | `1,319.5 µs` | **`441.6 µs`** (`2.99×` faster) | `463.7 µs` | `467.9 µs` |
| **Host Cold WCET (`P6`)** | `2,728.8 µs` | `1,107.9 µs` | **`913.4 µs`** (`2.99×` faster) | `917.2 µs` |
| **NVIDIA DRIVE Orin (1× A78AE @ 2 GHz)** | `3.63 / 8.07 ms` | **`1.28 / 3.35 ms`** (`5.1% / 13.4%` CPU) | `~1.34 / 2.85 ms` (`5.4% / 11.4%`) | `~1.35 / 2.90 ms` |
| **Worst-Case Static Stack / Total RAM** | `85.95 / 108.62 KB` | **`31.69 / 54.35 KB`** | **`31.69 / 54.35 KB`** | **`23.9 / 46.6 KB`** |
| **Weights `.rodata` (Flash)** | `593.1 KB` | `593.1 KB` | **`161.6 KB`** (`3.67×` smaller) | **`161.6 KB`** |
| **C11 Unit Tests / Stratified SIL (141)** | `35/35` · `136/141` (`96.45%`) | **`35/35` · `141/141` (`100.0%`)** | **`35/35` · `141/141` (`100.0%`)** | `35/35` |
| **Clean `nominal_highway` / `nominal_curve`** | `d_max 0.534 m` · **`168 ELK ticks`** | **`d_max 0.372 m` · `0 ELK`** | **`d_max 0.380 m` · `0 ELK`** | — |
| **500-Seed Monte Carlo (`realtime_sim`)** | `d_rms 0.290 m`, `10/50` hwy ELK, `5.88 ms` p95 | **`d_rms 0.259 m` (-10.7%), `2/50` hwy ELK, `1.44 ms` p95** | **`d_rms 0.259 m`, `2/50` hwy ELK, `1.58 ms` p95** | — |

## Package Layout

```text
SWC_HWA_Planner_v4.0.0/
├── CMakeLists.txt                                      # Standalone CMake build (DLL + static lib + unit tests)
├── build.ps1                                           # One-command Windows GCC build & unit test script
├── MANIFEST.sha256                                     # SHA-256 checksums of all release files
├── include/
│   ├── pp_planner.h                                    # Public C11 call contract (ICD Section 4)
│   └── pp_types.h                                      # Public ICD data types (ICD Sections 4–6)
├── src/
│   ├── pp_planner_hfsm_tcn.c                           # SWU-1, SWU-2, SWU-5 (Input Monitor, HFSM, Stitcher)
│   ├── pp_lead_follow.h                                # SWU-1 Lead-Follow fallback module
│   ├── hwa_tcn_inference.h / .c                        # SWU-3 Holistic TCN-v4 FP32 & INT8 inference engine
│   ├── hwa_tcn_weights.h / .c                          # SWU-3 Frozen v4-Nano FP32 weights (593.0 KB .rodata)
│   ├── hwa_tcn_weights_int8.h / .c                     # SWU-3 Per-channel INT8 weights (161.6 KB .rodata)
│   └── neural_cilqr_opt.h / .c                         # SWU-4 Nonlinear 5D Frenet AL-CILQR optimizer (FP64/FP32)
├── bin/
│   ├── libpp_hwa_nano_v4_cilqr.dll                     # Prebuilt portable FP32 shared library (-O3)
│   ├── libpp_hwa_nano_v4_cilqr_int8.dll                # Prebuilt portable INT8 shared library (-O3)
│   └── libpp_hwa_nano_v4_cilqr.a                       # Prebuilt portable static archive (-O3)
├── benchmark/
│   ├── bench_hwa_ecu.c                                 # 6-profile Host & ARM64 (Orin/TDA4VM) hardware benchmark
│   ├── run_benchmark.ps1                               # Multi-config build & measurement script
│   └── analyze_ecu_projection.py                       # 3-tier calibrated Cross-ECU roofline & IPC projection
├── tools/
│   └── quantize_weights_int8.py                        # Per-channel symmetric INT8 weight quantizer
├── tests/
│   ├── test_swc_unit_verification.c                    # 35-check C11 Unit & SWC Verification Suite (TDD)
│   ├── run_release_sil_smoke.py                        # Stratified all-family SIL runner (regression-c-v9)
│   └── run_release_multiseed_500.py                    # 500-seed closed-loop Monte Carlo verification runner
├── docs/
│   ├── 01_SRS_Software_Requirements.md                 # Step 1: Software Requirements & Acceptance Criteria
│   ├── 02_SAD_Software_Architecture.md                 # Step 2: SWC Interfaces & 5-SWU Decomposition
│   ├── 03_SDD_Detailed_Design.md                       # Step 3: Algorithms, HFSM State Machine & Fault Logic
│   ├── 04_TS_Test_Specification_and_Traceability.md    # Step 4: Given/When/Then Tests & Traceability Matrix
│   ├── 05_UVR_Implementation_and_Unit_Verification.md  # Step 5: Static Analysis, Unit Tests & gcov Coverage
│   ├── 06_IVR_Integration_and_System_Verification.md   # Step 6: Stratified SIL (141 runs, 47 families) & 500-Seed MC
│   ├── 07_VVR_Vehicle_Validation_Calibration_and_Release.md # Step 7: Vehicle Test Plan, Calibration & Limitations
│   ├── 08_Calibration_and_Tuning_Guide.md              # Step 8: Calibration & Field Tuning Guide
│   └── 09_Hardware_Benchmark_and_ECU_Projection.md     # Step 9: 11-Metric Hardware Benchmark & Cross-ECU Matrix
└── evidence/
    ├── static_analysis.log                             # GCC -Wall -Wextra -Wpedantic (0 warnings)
    ├── unit_test_results.txt                           # 35/35 PASSED + WCET latency
    ├── coverage_summary.txt                            # gcov -b line & branch coverage report
    ├── sil_stratified_v4_nano.json / sil_stratified_v4_opt_{fp32,int8}.json
    ├── multiseed_500_v4_nano.json / multiseed_500_v4_opt.json
    └── hardware_benchmark_results.json / host_bench_{native,int8,mcu_int8_fp32}.json
```

## Quick Build & Verification

```powershell
# 1. Build standalone portable shared (.dll) and static (.a) libraries and run 35 C11 unit tests
powershell -ExecutionPolicy Bypass -File .\build.ps1 -RunTests

# 2. Run 6-profile Hardware Benchmark & Cross-ECU Projection
powershell -ExecutionPolicy Bypass -File .\benchmark\run_benchmark.ps1

# 3. Verify SHA-256 integrity
Get-Content .\MANIFEST.sha256
```
