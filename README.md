# Path planning — learned vs. model-based lateral planning

Model-based, data-driven, and hybrid L2/L2+ lateral path-planning stacks unifying Highway Assist (`HWA`), Lane Keep Assist (`LKA`), and Emergency Lane Keeping (`ELK`) in one repository. Each directory is self-contained and has its own README.

| Folder | Goal | Approach | Status |
| --- | --- | --- | --- |
| [`HFSM_ Frenet_quintic_ LTV-MPC/`](HFSM_%20Frenet_quintic_%20LTV-MPC/README.md) | Deterministic, verifiable lateral planning and control stack for L2/L2+ | 40 Hz `HierarchicalSFM` (`ELK > LKA > HWA`) → Frenet quintic candidates → 200 Hz LTV-MPC (OSQP warm start) + safety supervisor → EPS delay + bicycle plant; zero-allocation C11 planner (`c_planner/pp_planner.c`) | Python closed-loop KPIs met (18 s run: max error **0.547 m**, RMS **0.276 m**, planner p99 **1.05 ms**, controller p99 **1.61 ms**, supervisor **0.0 %**, reserves **≥ 20.6 %** across 23 scenarios); C11 planner passes `B0`/`B1`/`B6`/`B7` with **99.76 % BLOCKER-free** execution (**5 BLOCKER, 0 MAJOR, 12 MINOR / 2,085 runs, p99 ≤ 1.58 ms**) |
| [`NN/`](NN/README.md) | Learn a 2.5 s multi-horizon lateral trajectory profile and calibrated uncertainty from real-world driving (`comma2k19`, `nuPlan`, `DAgger`) | Fine-tuned Polar R-CNN lanes → `40 × 20` buffer (2 s @ 20 Hz) + `4 × 7` 3D objects → Multi-Horizon Gated SiLU TCN (254k params) + strided C11 Fast+Comfort Convex Frenet QP | `comma2k19` 5-wp ADE **0.162 m** / FDE **0.310 m** (`coverage_90` **94.3 %**); C11 DLL beats HFSM across all 5 holistic pillars (4-city `nuPlan` FDE **0.300–0.532 m**, latency **397 µs**); SIL passes `B0`/`B1`/`B6`/`B7` (**10 BLOCKER, 0 MAJOR, 12 MINOR / 2,085 runs, p99 ≤ 3.98 ms**) |
| [`CILQR/`](CILQR/README.md) | Enforce nonlinear bicycle + EPS-delay dynamics and 2D obstacle avoidance on top of the learned neural planner | Strided C11 Multi-Horizon Gated TCN + 5D Augmented Lagrangian Constrained iLQR (`AL-iLQR`, zero-malloc C11) inside 40 Hz HFSM | C11 DLL beats HFSM across all 5 holistic pillars (`comma2k19` FDE **1.327 m**, 4-city `nuPlan` **0.324–0.635 m**, latency **376 µs**); SIL passes `B0`/`B1`/`B6`/`B7` with **99.76 % BLOCKER-free** execution (**5 BLOCKER, 0 MAJOR, 12 MINOR / 2,085 runs, p99 ≤ 3.98 ms**) |
| [`HWA/`](HWA/README.md) | Dedicated 40 Hz Highway Assist neural + CILQR planner & production SWC release package (`SWC_HWA_Planner v4.0.0 / v4.1.0-opt`) | 40 Hz (`T = 80`) Holistic HWA TCN (`Holistic v2`, `Nano v3`, `Nano v4` 151k params) with ACC Breadcrumb & Role-Tagged Object Encoder + 5D AL-CILQR + FP32/INT8/MCU optimization | **SWC Release Ready (C-Sample)**: **35/35** C11 unit tests, **136/141 (96.45%)** stratified 47-family SIL, **418/500 (FP32) & 420/500 (INT8)** 500-seed MC; `v4.1.0-opt` reaches **441.6 µs** Host / **1.28 ms** NVIDIA DRIVE Orin (**3.35 ms** WCET), **54.35 KB** RAM, **161.6 KB** INT8 weights |
| [`ELK_LKA/`](ELK_LKA/README.md) | Dedicated 40 Hz Dual-Branch Observer & C11 planner for LKA and ELK (`libpp_lka_elk.dll`) | `ELKLKANetV2` (`194,212` params: Slow `80→40` + Fast `16-tick` 40 Hz + Grouped `4L/4R/4F` Object Encoder, 20 outputs) integrated into `pp_planner_lka_elk.c` | Offline `d_mae = 1.57 cm`, `v_lat_mae = 0.0824 m/s`, `cutoff_acc = 93.67%`; SIL `regression-c-v9` achieves **937/954 (98.22%)** on 16 LKA/ELK families (13/16 at **100%**) and **2,066/2,085 (99.09%)** full suite (**B0 PASS**) |
| [`common_planner/`](common_planner/pp_lead_follow.h) | Shared deterministic C11 safety modules across planner branches | Header-only C11 `pp_lead_follow.h` (blind-road Lead-Follow fallback with strict ODD entry/maintain guards & clean lane re-acquisition) | Shared across `HFSM v28`, `TCN v11 + CILQR`, and `HWA` (`Nano v3` / `Nano v4` / `SWC_HWA_Planner v4.0.0`) |
| [`realtime_sim/`](realtime_sim/) | Real-time 40 Hz closed-loop visual simulator & batch logger for raw C11 DLLs | Dual-DLL bridge (`HWA` + `ELK/LKA` with UN R79 arbitration), zero-hardcode raw C11 execution, official SIL `BASE_LINK` lateral controller, 10 highway/fault scenarios, live Web UI (`:8766`) | Supports `hfsm_v28`, `tcn_v11`, `nano_v3`, `nano_v4`, `holistic_v2` + `libpp_lka_elk.dll`; powers 40 Hz CSV logs and 500-seed Monte Carlo validation |

## Repository layout

```text
README.md                              this file
Report.md / Report.pdf                 technical report (model-based, deep learning, hybrid QP/CILQR, HWA v4 SWC, ELK/LKA & ECU benchmark)
Path_Planning_L2_L2Plus_Presentation.pptx  executive & technical presentation deck
HFSM_ Frenet_quintic_ LTV-MPC/         model-based Python closed-loop package (`l2_path_planner`) & embedded C11 planner
NN/                                    learned multi-horizon planner + C11 Fast+Comfort Convex Frenet QP, NumPy, ONNX & MATLAB export
CILQR/                                 hybrid C11 Multi-Horizon TCN + Augmented Lagrangian Constrained iLQR (AL-iLQR) planner
HWA/                                   dedicated 40 Hz HWA TCN (v2/v3/v4-Nano) + CILQR & production `release/SWC_HWA_Planner_v4.0.0/`
ELK_LKA/                               dedicated 40 Hz Dual-Branch `ELKLKANetV2` observer & `libpp_lka_elk.dll`
common_planner/                        shared zero-malloc C11 modules (`pp_lead_follow.h`)
realtime_sim/                          40 Hz closed-loop dual-DLL visual simulator (`http://127.0.0.1:8766/`) & batch runtime logger
```

## Quick start

```powershell
# 1. Real-time 40 Hz Dual-DLL Visual Simulator (HWA + ELK/LKA)
python -m realtime_sim.server
# Open http://127.0.0.1:8766/ in browser

# 2. Build & verify production SWC_HWA_Planner v4.0.0 (35 C11 unit tests)
cd HWA\release\SWC_HWA_Planner_v4.0.0
powershell -ExecutionPolicy Bypass -File .\build.ps1 -RunTests

# 3. Learned planner & hybrid closed-loop evaluation (training needs CUDA; see NN/README.md)
cd NN
python -m pip install -r requirements.txt
python -m pytest -q -p no:cacheprovider
python eval_hfsm_tcn.py

# 4. Model-based planner
cd "HFSM_ Frenet_quintic_ LTV-MPC"
python -m pip install -e ".[test]"
python -m l2_path_planner run --config configs/baseline.json
pytest -q
```

## Not in the repository

Ignored on purpose (see `.gitignore`); each item can be rebuilt or re-cloned locally.

| Path | Size | How to restore |
| --- | --- | --- |
| `NN/data/` | ~45 GB | Download `comma2k19` and `nuPlan`, then run `build_dataset.py` / `prepare_nuplan_dataset.py` / `prepare_dagger_dataset.py` |
| `NN/models/` | ~825 MB | Polar R-CNN CULane checkpoint + comma2k19 fine-tune; SHA-256 hashes are in `NN/README.md` |
| `NN/third_party/PolarRCNN` | 12 MB | `git clone https://github.com/ShqWW/PolarRCNN.git` (pinned `7cc0c09`) |
| `NN/third_party/Ultra-Fast-Lane-Detection-v2` | 49 MB | `git clone https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2.git` (pinned `c903880`) |
| `HFSM_ Frenet_quintic_ LTV-MPC/ui/data/` | 61 MB | `python -m l2_path_planner ui --all` |
| `HFSM_ Frenet_quintic_ LTV-MPC/outputs/` | 18 MB | `python -m l2_path_planner run --config configs/baseline.json` |

## Conventions

- Python ≥ 3.10 and C11 (`gcc -std=c11 -O3`), Windows/Linux, LF line endings, no committed datasets or large weights.
- Reported offline metrics use strict route/city-level splits; closed-loop qualification metrics come from recorded deterministic SIL suites (`regression-c-v9`, 2,085 runs across `B0`–`B8` and 6 vehicle profiles), 500-seed Monte Carlo closed-loop simulations, and calibrated cross-ECU hardware benchmarks.
