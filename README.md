# Path planning — learned vs. model-based lateral planning

Model-based, data-driven, and hybrid L2/L2+ lateral path-planning stacks unifying Highway Assist (`HWA`), Lane Keep Assist (`LKA`), and Emergency Lane Keeping (`ELK`) in one repository. Each directory is self-contained and has its own README.

| Folder | Goal | Approach | Status |
| --- | --- | --- | --- |
| [`NN/`](NN/README.md) | Learn a 2.5 s multi-horizon lateral trajectory profile and calibrated uncertainty from real-world driving (`comma2k19`, `nuPlan`, `DAgger`) | Fine-tuned Polar R-CNN lanes → `40 × 20` buffer (2 s @ 20 Hz) + `4 × 7` 3D objects → Multi-Horizon Gated SiLU TCN (254k params) + strided C11 Fast+Comfort Convex Frenet QP | `comma2k19` 5-wp ADE **0.162 m** / FDE **0.310 m** (`coverage_90` **94.3 %**); C11 DLL beats HFSM across all 5 holistic pillars (4-city `nuPlan` FDE **0.300–0.532 m**, latency **397 µs**); SIL passes `B0`/`B1`/`B6`/`B7` (**10 BLOCKER, 0 MAJOR, 12 MINOR / 2,085 runs, p99 ≤ 3.98 ms**) |
| [`CILQR/`](CILQR/README.md) | Enforce nonlinear bicycle + EPS-delay dynamics and 2D obstacle avoidance on top of the learned neural planner | Strided C11 Multi-Horizon Gated TCN + 5D Augmented Lagrangian Constrained iLQR (`AL-iLQR`, zero-malloc C11) inside 40 Hz HFSM | C11 DLL beats HFSM across all 5 holistic pillars (`comma2k19` FDE **1.327 m**, 4-city `nuPlan` **0.324–0.635 m**, latency **376 µs**); SIL passes `B0`/`B1`/`B6`/`B7` with **99.76 % BLOCKER-free** execution (**5 BLOCKER, 0 MAJOR, 12 MINOR / 2,085 runs, p99 ≤ 3.98 ms**) |
| [`HFSM_ Frenet_quintic_ LTV-MPC/`](HFSM_%20Frenet_quintic_%20LTV-MPC/README.md) | Deterministic, verifiable lateral planning and control stack for L2/L2+ | 40 Hz `HierarchicalSFM` (`ELK > LKA > HWA`) → Frenet quintic candidates → 200 Hz LTV-MPC (OSQP warm start) + safety supervisor → EPS delay + bicycle plant; zero-allocation C11 planner (`c_planner/pp_planner.c`) | Python closed-loop KPIs met (18 s run: max error **0.547 m**, RMS **0.276 m**, planner p99 **1.05 ms**, controller p99 **1.61 ms**, supervisor **0.0 %**, reserves **≥ 20.6 %** across 23 scenarios); C11 planner passes `B0`/`B1`/`B6`/`B7` with **99.76 % BLOCKER-free** execution (**5 BLOCKER, 0 MAJOR, 12 MINOR / 2,085 runs, p99 ≤ 1.58 ms**) |

## Repository layout

```text
README.md                              this file
Report.md / Report.pdf                 technical report (model-based, deep learning & hybrid QP/CILQR stacks)
NN/                                    learned multi-horizon planner + C11 Fast+Comfort Convex Frenet QP, NumPy, ONNX & MATLAB export
CILQR/                                 hybrid C11 Multi-Horizon TCN + Augmented Lagrangian Constrained iLQR (AL-iLQR) planner
HFSM_ Frenet_quintic_ LTV-MPC/          model-based Python closed-loop package (`l2_path_planner`) & embedded C11 planner
```

## Quick start

```powershell
# Learned planner & hybrid closed-loop evaluation (training needs CUDA; see NN/README.md)
cd NN
python -m pip install -r requirements.txt
python -m pytest -q -p no:cacheprovider
python eval_hfsm_tcn.py

# Model-based planner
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

- Python ≥ 3.10 and C11 (`gcc -std=c11 -O2`), Windows/Linux, LF line endings, no committed datasets or large weights.
- Reported offline metrics use strict route/city-level splits; closed-loop qualification metrics come from recorded deterministic SIL suites (2,085 runs across `B0`–`B8` and 6 vehicle profiles) and 200 Hz dynamic-bicycle simulations.
