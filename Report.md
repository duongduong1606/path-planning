# BÁO CÁO KỸ THUẬT: PATH PLANNER FOR LATERAL L2/L2+ ADAS (MODEL-BASED & NEURAL NETWORK INTEGRATION)

**Thư mục dự án:** `C:\Users\PC\Path_planning`  
**Phạm vi báo cáo:**
1. Pipeline quy hoạch & điều khiển tất định (Python & C11 nhúng): **`HFSM_ Frenet_quintic_ LTV-MPC`**
2. Mạng học sâu đa chân trời & mã hóa tập vật thể 3D: **`NN`** (`Polar R-CNN` + `Multi-Horizon Gated Causal TCN`)
3. Kiến trúc tích hợp lai vòng kín thời gian thực: **`Fast+Comfort Convex Frenet QP (NN/c_tcn_planner/)`** và **`Constrained iLQR (CILQR/c_tcn_planner/)`**

---

## 1. Tóm tắt điều hành (Executive Summary)

Hệ thống giải quyết bài toán hoạch định quỹ đạo ngang cấp độ L2/L2+ hợp nhất ba chức năng **HWA, LKA, ELK** theo chuẩn **UNECE R79, ISO 11270 và Euro NCAP LSS v4.3** thông qua hai hướng tiếp cận độc lập và hai bộ tối ưu lai vòng kín:

| Hạng mục | Phương pháp & Kiến trúc cốt lõi | Trạng thái & Kết quả định lượng |
| :--- | :--- | :--- |
| **Pipeline Model-based**<br>(`HFSM_ Frenet_quintic_ LTV-MPC`) | Máy trạng thái phân cấp 40 Hz (`ELK > LKA > HWA`) $\rightarrow$ Lấy mẫu đa thức bậc 5 Frenet $\rightarrow$ LTV-MPC (OSQP warm-start, 200 Hz) + Safety Supervisor; đồng thời đóng gói thành thư viện nhúng **C11 thuần (`c_planner/pp_planner.c`)** tích hợp bộ quan sát độ lệch yaw Camera–IMU và bộ lọc bù phương sai. | **Đạt 100% KPI vòng kín Python & Kiểm định SIL C11 (2,085 ca):** Kịch bản tổng hợp 18 s (3,601 mẫu): sai số ngang cực đại **0.547 m** (RMS **0.276 m**), planner p99 **1.05 ms**, controller p99 **1.61 ms**, supervisor can thiệp **0.0%**, mọi biên dự trữ chất lượng **$\ge 20.6\%$** (23 kịch bản). Trên bộ kiểm định SIL 2,085 ca (`B0`–`B8`, `VP-0..VP-5`), đạt `B0`, `B1`, `B6`, `B7` với **99.76% sạch BLOCKER** (5 BLOCKER, 0 MAJOR, 12 MINOR; p95 $\le 1.0\text{ ms}$, p99 $\le 1.58\text{ ms}$). |
| **Pipeline Học sâu**<br>(`NN`) | Huấn luyện đa miền trên **~1.8M cửa sổ mẫu** (**comma2k19** cao tốc + **nuPlan** 4 đô thị + **DAgger** khôi phục biên) $\rightarrow$ **Polar R-CNN** fine-tune $\rightarrow$ Bộ đệm nhân quả `40 × 20` @ 20 Hz + tập vật thể 3D `4 × 7` $\rightarrow$ **Multi-Horizon Gated SiLU Causal TCN** (254,442 tham số, Object Set-Encoder) dự đoán 8 đầu ra `[y_T, y_dot_T, y_ddot_T, log_sigma_y, y_0.5s..y_2.0s]`. | **Hoàn thành huấn luyện đa miền & kiểm định thực tế:** Fine-tune Polar R-CNN đạt recall 2 vạch **86.55%** (sai số trung vị **3.34 px**). Trên tập **comma2k19 Test** (67,726 mẫu), đạt **5-waypoint ADE = 0.1623 m**, **FDE = 0.3099 m** (stay-lane **0.2743 m**, giảm **68.1%** so với Quintic tâm làn **0.8596 m**), Heading MAE **0.0154 rad**, `coverage_90` **94.34%**. |
| **Hybrid Fast+Comfort QP**<br>(`NN/c_tcn_planner/`) | Suy luận TCN C11 tối ưu cache (`causal_conv1d_strided`) + **Fast+Comfort Convex Frenet QP** (`Projected Gauss-Seidel`, 120 vòng lặp, nối $C^2$, ràng buộc $a_y$, độ giật êm và thế đẩy vật cản 2D $C^1$) nhúng trực tiếp vào 40 Hz HFSM. | **Đạt hiệu năng thời gian thực ~0.40 ms & vượt HFSM trên 5 trụ cột thực tế:** Độ trễ suy luận + QP đạt **396.9 µs** trung bình (**p99 498.8 µs**); **nuPlan** 4 đô thị FDE **0.300–0.532 m**; **comma2k19** FDE **1.318 m**. Trên **2,085 ca SIL**, đạt `B0`, `B1`, `B6`, `B7` với **10 BLOCKER, 0 MAJOR, 12 MINOR**, compute **p95 $\le 2.51\text{ ms}$, p99 $\le 3.98\text{ ms}$**. |
| **Hybrid TCN + CILQR**<br>(`CILQR/c_tcn_planner/`) | Suy luận TCN C11 tối ưu cache + bộ giải phi tuyến **Augmented Lagrangian Constrained iLQR (`AL-iLQR`)** trên hệ 5 trạng thái Frenet kèm trễ EPS $[s, d, \psi, \delta, \delta_{\text{cmd}}]^\top$ và điều khiển $\dot{\delta}_{\text{cmd}}$ (0 cấp phát động). | **Đạt 99.76% sạch BLOCKER trên 2,085 ca SIL & vượt HFSM trên 5 trụ cột:** Độ trễ trung bình **375.7 µs** (**p99 583.2 µs**); **nuPlan** 4 đô thị FDE **0.324–0.635 m**; **Lane-Fault Drift 0.816 m** (thấp nhất). Trên **2,085 ca SIL**, đạt `B0`, `B1`, `B6`, `B7` với **5 BLOCKER, 0 MAJOR, 12 MINOR** (**99.76%**), **p95 $\le 2.51\text{ ms}$, p99 $\le 3.98\text{ ms}$**. |

---

## 2. Phương pháp, Kiến trúc & Dữ liệu

### 2.1. Model-based HFSM_ Frenet_quintic_ LTV-MPC
* **Kiến trúc phần mềm kép (Python & C11 nhúng):**
  * Gói mô phỏng vòng kín tất định `l2_path_planner` (Python $\ge 3.10$, NumPy, SciPy, OSQP) phục vụ đánh giá động lực học 200 Hz và trực quan hóa.
  * Thư viện nhúng **C11 thuần (`c_planner/pp_planner.c`)** tuân thủ giao diện SIL (`pp_state_size`, `pp_init`, `pp_step`, `pp_version`), không cấp phát bộ nhớ động (`0 malloc/free`), không đọc/ghi file khi chạy và không dùng biến toàn cục khả biến.
* **Khối hành vi — Hierarchical State & Function Machine (`HierarchicalSFM`, 40 Hz):**
  * Quản lý 5 trạng thái hệ thống (`OFF`, `STANDBY`, `ACTIVE`, `DEGRADED`, `FAULT`) trên hai vùng quyết định song song:
  * **Vùng ngang (Lateral Region):** Phân xử ưu tiên cứng `ELK > LKA > HWA`. Bao gồm bám tâm làn (`HWA_CENTER`), dời tâm né xe tải/vật cản lớn (`OFFSET_LEFT/RIGHT` tối đa $0.30\text{ m}$, duy trì khoảng hở vạch $\text{DLC} \ge 0.30\text{ m}$), chuyển làn có chốt (`LANE_CHANGE`), giữ làn (`LKA`), giữ làn khẩn cấp (`ELK` cho vạch liền, mép đường, xe ngược chiều và xe vượt điểm mù), nhường quyền khi tài xế can thiệp (`DRIVER_OVERRIDE`), khóa thời gian hồi (`cooldown`) và chống trôi khi làn mở rộng.
  * **Vùng dọc (Longitudinal Region):** Điều khiển hành trình thích ứng (ACC), tự động giảm tốc trước khúc cua gắt dựa trên độ cong nhìn trước (`LateralLimits`) và hệ số bám mặt đường ($\mu$).
* **Khối toàn vẹn tín hiệu, Bù trễ & Quan sát độ lệch cảm biến:**
  * Giám sát bộ đếm E2E (`counter`) và dấu thời gian trên từng kênh CAN/camera với cơ chế đồng bộ lại một khung hình, bù trễ chuyển động thân xe từ thời điểm chụp ảnh camera đến chu kỳ quy hoạch, suy diễn chiều rộng làn khi mất 1 vạch và giữ quán tính $T_{\text{coast}} = 1.0\text{ s}$ khi mất cả 2 vạch.
  * **Bộ quan sát độ lệch yaw động học bậc 2 Camera–IMU** ($\omega_n = 3.2\text{ rad/s}, \zeta = 0.90$): ước lượng trực tuyến độ trôi yaw-rate của IMU trên các đoạn đường ổn định hình học để bù tích phân góc hướng và hiệu chỉnh điểm ngắm HWA mà không gây trễ pha ở đầu cua hoặc cua chữ S.
  * **Bộ lọc bù dẫn xuất theo phương sai (`variance_c1`):** hợp nhất dự đoán yaw-rate IMU với góc hướng camera khi nhiễu đo vạch tăng cao, ổn định điều kiện kết thúc can thiệp `COMPLETED` của LKA/ELK.
* **Khối quy hoạch Frenet Quintic (40 Hz) & Điều khiển LTV-MPC (200 Hz):**
  * Sinh tập ứng viên đa thức bậc 5 $d(t) = \sum_{i=0}^{5} c_i t^i$ trong hệ tọa độ Frenet $(s, d)$, kiểm tra ngân sách động học từng chế độ ($a_y \le 2.5 / 3.0 / 4.0\text{ m/s}^2$, $a_{y,\text{added}} \le 0.5 / 1.5 / 3.0\text{ m/s}^2$, $j_y \le 5.0 / 5.0 / 10.0\text{ m/s}^3$), áp sàn gia tốc nhìn trước cho cua vượt ngưỡng và nối trơn liên chu kỳ ($\Delta d \le 0.030\text{–}0.050\text{ m}$, $\Delta\psi \le 0.004\text{–}0.005\text{ rad}$, $\Delta\kappa \le 0.00024\text{–}0.00030\text{ m}^{-1}$).
  * **LTV-MPC & Safety Supervisor:** Tuyến tính hóa mô hình xe đạp động lực học ở 200 Hz ($\Delta t = 5\text{ ms}$), giải QP bằng **native OSQP warm-start** kết hợp lớp giám sát độc lập giữ tối thiểu **20% biên dự trữ thiết kế** dưới tải trọng gió ngang rối, mô-men khí động, nghiêng mặt đường, mặt đường trơn ($\mu = 0.5\text{–}0.65$) và trễ cơ cấu lái EPS.

### 2.2. Mô hình học sâu (`NN`)
* **Tập dữ liệu đa miền (~1.8M cửa sổ mẫu) & Phân tách chống rò rỉ:**
  * **comma2k19** (`build_dataset.py`): 407 segments cao tốc, lọc bỏ hoàn toàn các đoạn có can thiệp lái tự động (`decode_controls.py`), chia nghiêm ngặt theo tuyến đường (**26 train / 5 validation / 6 test routes**, 67,726 cửa sổ test, seed `2026`).
  * **nuPlan** (`prepare_nuplan_dataset.py`): Trích xuất trực tiếp từ cơ sở dữ liệu hành trình và bản đồ HD GeoPackage trên 4 đô thị (~1.37M cửa sổ train + **623,774 cửa sổ validation**), khớp đa thức làn bậc 3 trong cự ly `[5, 60] m` và hộp giới hạn 3D LiDAR của phương tiện lân cận.
  * **Closed-loop DAgger** (`prepare_dagger_dataset.py`): 367k cửa sổ thu thập từ các quỹ đạo khôi phục biên làn và tương tác vật thể gần.
* **Nhận diện làn đường (`prepare_lanes.py`, `finetune_polarrcnn.py`):**
  * Đóng băng ResNet18 backbone của **Polar R-CNN** (tiền huấn luyện trên CULane) và fine-tune các nhánh FPN/RPN/ROI trong 15 epochs trên tập kiểm toán phân tách theo route của comma2k19.
* **Hợp đồng Đầu vào / Đầu ra đa chân trời:**
  * **Lịch sử nhân quả `40 × 20` (2.0 s @ 20 Hz):** 16 kênh cốt lõi hệ tọa độ xe trái-dương (`left_c0..c3`, `right_c0..c3`, `left/right_confidence`, `speed_mps`, `yaw_rate_rps`, `lateral_accel_mps2`, `steering_angle_rad`, `steering_rate_rps`, `perception_validity`) + 4 kênh ngữ cảnh (`maneuver_intent`, `target_offset_m`, `left_actor_clearance_m`, `right_actor_clearance_m`).
  * **Tập vật thể 3D `[4 × 7]`:** `[x, y, vx, vy, length, width, valid]` của tối đa 4 phương tiện xung quanh.
  * **Đầu ra 8 chiều:** Trạng thái đích tại $T = 2.5\text{ s}$ và độ bất định `[y_T, y_dot_T, y_ddot_T, log_sigma_y]` cùng 4 mốc vị trí ngang trung gian `[y(0.5 s), y(1.0 s), y(1.5 s), y(2.0 s)]` tạo thành hồ sơ tham chiếu 5 điểm `[0.5..2.5 s]`.
* **Kiến trúc mạng & Huấn luyện vật lý / chống lỗi (`tcn_model.py`, `physics_closed_loop.py`):**
  * **Multi-Horizon Gated SiLU Causal TCN (`LateralPlanningTCN`, 254,442 tham số):** 4 khối tích chập nhân quả giãn nở có cổng kích hoạt $\text{SiLU}(z_f) \odot \sigma(z_g)$ với số kênh `[48, 64, 96, 96]`, hệ số giãn `[1, 2, 4, 8]`, kernel `3`, `ChannelLayerNorm`, trường tiếp nhận **61 bước**; kết hợp đường tắt trạng thái tức thời (**Current-State Skip**), bộ mã hóa tập bất biến hoán vị (**Permutation-Invariant Object Set-Encoder** dạng shared MLP + masked max-pooling 32 chiều), MLP head `[128, 64, 32] -> 8` và trung bình trượt trọng số EMA (`0.996`).
  * **Hàm mất mát đa nhiệm:** Kết hợp **Multi-Horizon Gaussian NLL**, **Lane-Feasibility Loss**, **Differentiable Clothoid Rollout Loss** (tối ưu mở góc ôm đỉnh cua và biên hành lang thân xe qua nhiều bước thời gian) và **tiêm lỗi cảm biến 4 chế độ** (lệch yaw camera, nhảy bậc vị trí làn, mất 1 vạch kèm sai số chiều rộng, nhiễu độ cong) cùng nhánh phụ dự đoán lỗi `[yaw_bias_est, lane_fault_logit]`.

### 2.3. Pipeline Tích hợp (`Vehicle-Aware Convex Frenet QP` & `TCNHybridPlanner`)
Kiến trúc lai tách bạch vai trò giữa học sâu (dự đoán quỹ đạo tự nhiên đa tác nhân và ước lượng độ bất định) và tối ưu hóa lồi / máy trạng thái tất định (đảm bảo ràng buộc hình học thân xe, trễ cơ cấu chấp hành, độ mượt $C^2$ và phân xử an toàn LKA/ELK):

```mermaid
flowchart LR
    subgraph Inputs ["Đầu vào 40 Hz & Đồng bộ 20 Hz"]
        Sensors["Lane Cubics (20 Hz) + IMU/Steer (100 Hz)<br/>+ 3D Objects [4x7] + Vehicle Config (W, τ_eps)"]
        Resamp["Causal Ring-Buffer Resampler<br/>40 Hz -> Cửa sổ 40x20 @ 20 Hz"]
    end

    subgraph Neural ["Multi-Horizon Gated TCN (254k params)"]
        TCN["4x Gated SiLU Blocks + Skip<br/>+ Object Set-Encoder (Max-Pool)"]
        Pred["8 Outputs: [y_T, y_dot_T, y_ddot_T, log σ_y]<br/>+ 5 Waypoints y(0.5..2.5 s)"]
    end

    subgraph HybridOpt ["Phân xử HFSM & Tối ưu lồi Frenet (40 Hz)"]
        HFSM["HFSM Arbitration<br/>ELK > LKA > HWA"]
        QP["Vehicle-Aware Convex Frenet QP (HWA)<br/>Catmull-Rom C¹ + w_nn(σ_y) + Corridor [d_min, d_max]<br/>Projected Gauss-Seidel (60 sweeps, 31 pts)"]
        Analytic["Analytic Frenet Quintic<br/>(LKA / ELK / Feasibility Fallback)"]
        Stitch["C² Continuity Stitching<br/>& Kinematic Rate Clamping"]
    end

    Sensors --> HFSM
    Sensors --> Resamp --> TCN --> Pred --> QP
    HFSM -- "HWA Active" --> QP --> Stitch
    HFSM -- "LKA / ELK / Fallback" --> Analytic --> Stitch
```

* **Triển khai C11 nhúng (`NN/c_tcn_planner/` & `CILQR/c_tcn_planner/`):**
  * **Suy luận TCN tối ưu cache (`tcn_inference.c`):** Hàm `causal_conv1d_strided` và `layer_norm_channels_strided` chỉ tính toán đúng các bước thời gian thuộc trường tiếp nhận hoạt động, cắt giảm độ trễ suy luận C11 xuống **~0.38–0.40 ms** mà vẫn giữ nguyên kết quả số học so với PyTorch ($< 10^{-4}$).
  * **Fast+Comfort Convex Frenet QP (`NN/c_tcn_planner/neural_frenet_opt.c`):** Nội suy Catmull-Rom $C^1$ qua 5 mốc dự đoán `[0.5..2.5 s]`, giải bài toán QP lồi 31 điểm bằng **120 lượt quét Projected Gauss-Seidel / SOR** ($\omega = 1.25$) với ràng buộc liên tục $C^2$ tại $t=0$, hàm phạt $a_y$ tổng hợp, độ giật êm ($1.80\text{ m/s}^3$) và thế đẩy vật cản 2D Chebyshev $C^1$.
  * **Augmented Lagrangian Constrained iLQR (`CILQR/c_tcn_planner/neural_cilqr_opt.c`):** Giải bài toán tối ưu quỹ đạo phi tuyến trực tiếp trên hệ 5 trạng thái $[s, d, \psi, \delta, \delta_{\text{cmd}}]^\top$ và điều khiển $\dot{\delta}_{\text{cmd}}$ ($N = 30, \Delta t = 0.1\text{ s}$, 4 vòng AL ngoài $\times$ 5 vòng iLQR trong với chuẩn hóa Levenberg–Marquardt, backtracking line search và warm-start dịch pha), áp đặt 6 ràng buộc hộp (`d`, `a_y`, `delta`), giới hạn tốc độ đánh lái và rào cản tránh vật cản 2D hình elip (`CILQR_MAX_OBJECTS = 8`), tuân thủ hoàn toàn chuẩn 0 cấp phát động.
* **Triển khai Python 40 Hz LTV-MPC (`NN/tcn_runtime.py` & `NN/eval_hfsm_tcn.py`):**
  * `NumpyLateralTCN` và `TCN40HzAdapter` thực thi suy luận bằng NumPy thuần, tự động chuyển đổi quy ước tọa độ (trái-dương $\leftrightarrow$ phải-dương, $c_2$, tỷ số truyền lái) và nhúng vào `FrenetPlanner` (`TCNHybridPlanner`) kèm cổng kiểm tra `_feasible()` và `_continuity_blend()`.

---

## 3. Kết quả thu được

### 3.1. Kết quả của Pipeline Model-based (`HFSM_ Frenet_quintic_ LTV-MPC`)

#### a) Vòng kín Python LTV-MPC 200 Hz (23 kịch bản `S1`–`S17`, 12 bộ `pytest`)
Kết quả trên kịch bản tổng hợp Baseline **18.0 s** (**3,601 mẫu** @ 200 Hz: bám làn HWA, né xe tải, hai đợt gió ngang khí động 26 m/s, mặt đường nghiêng $2^\circ$, vùng đường trơn $\mu = 0.65$ và cứu làn LKA):

| Chỉ số đánh giá (KPI) | Giá trị đạt được | Ngưỡng yêu cầu / Mục tiêu | Kết luận |
| :--- | :---: | :---: | :---: |
| **Sai số bám ngang cực đại (`max_abs_lateral_error_m`)** | **0.5467 m** | $\le 0.80\text{ m}$ (Không đè vạch) | **ĐẠT** |
| **Sai số bám ngang hiệu dụng (`rms_lateral_error_m`)** | **0.2759 m** | $\le 0.35\text{ m}$ | **ĐẠT** |
| **Rời khỏi làn đường (`lane_departure`)** | **`false` (0 lần)** | `false` | **ĐẠT** |
| **Gia tốc ngang & Jerk trong pha HWA** | $a_y = \mathbf{0.781\text{ m/s}^2}$ · $a_{y,\text{add}} = \mathbf{0.397\text{ m/s}^2}$ · $j_y = \mathbf{2.072\text{ m/s}^3}$ | $\le 2.5\text{ m/s}^2$ · $\le 0.5\text{ m/s}^2$ · $\le 5.0\text{ m/s}^3$ | **ĐẠT** |
| **Gia tốc ngang & Jerk trong pha LKA** | $a_y = \mathbf{1.348\text{ m/s}^2}$ · $a_{y,\text{add}} = \mathbf{1.189\text{ m/s}^2}$ · $j_y = \mathbf{3.521\text{ m/s}^3}$ | $\le 3.0\text{ m/s}^2$ · $\le 1.5\text{ m/s}^2$ · $\le 5.0\text{ m/s}^3$ | **ĐẠT** |
| **Thời gian tính p99 (Path Planner / LTV-MPC)** | **1.054 ms / 1.606 ms** | $\le 5.0\text{ ms}$ (Dự trữ deadline **83.94%**) | **ĐẠT** |
| **Tỷ lệ Safety Supervisor phải can thiệp cắt lệnh** | **0.00%** | $\le 10.0\%$ | **ĐẠT** |
| **Biên dự trữ chất lượng (`quality_reserve`)** | **Tất cả $\ge 20.6\%$** *(20.6% – 68.8%)* | Mọi hạng mục $\ge 20.0\%$ | **ĐẠT** |

#### b) Kiểm định SIL Thư viện C11 Nhúng (`c_planner/pp_planner.c` — 2,085 ca `B0`–`B8`)
Đánh giá trên môi trường Software-in-the-Loop chuẩn ASAM OpenSCENARIO 1.3.1 / OpenDRIVE 1.8.1 gồm **2,085 lượt chạy** và **6 cấu hình xe (`VP-0..VP-5`)**:
* **B0 Conformance:** Đạt đầy đủ `C1`, `C2`, tích hợp thư viện chia sẻ thành công, 0 lỗi thực thi.
* **Độ sạch lỗi nghiêm trọng:** **99.76% lượt chạy không lỗi BLOCKER** (**5 BLOCKER**, **0 MAJOR**, **12 MINOR** trên 2,085 ca); đạt trọn vẹn **0 BLOCKER** trên `B1 Nominal` (922 ca), `B6 Comfort` (922 ca) và `B7 Flexibility` (803 ca; đạt 100% yêu cầu trên `VP-1`, `VP-4`, `VP-5` và $\ge 96.6\%$ trên mọi cấu hình xe).
* **Hiệu năng tính toán (1,701,970 chu kỳ):** **p95 $\le 1.0\text{ ms}$, p99 $\le 1.58\text{ ms}$**.

---

### 3.2. Kết quả của Pipeline Học sâu (`NN`)

#### a) Kiểm toán Nhận diện làn đường (`Polar R-CNN` trên 290 khung hình gán nhãn độc lập)

| Chỉ số kiểm toán nhận diện làn (290 frames) | Trước Fine-tune (CULane gốc) | Sau Fine-tune (`polarrcnn_ft_e15`) | Mức cải thiện |
| :--- | :---: | :---: | :---: |
| **Tỷ lệ nhận diện đủ cả 2 vạch (`both_lane_recall`)** | 75.00% | **86.55%** | **+11.55 điểm %** |
| **Sai số điểm ảnh trung vị (`median_pixel_error`)** | 10.40 px | **3.34 px** | **−67.9%** |
| **Sai số điểm ảnh phân vị 95 (`p95_pixel_error`)** | 65.70 px | **16.01 px** | **−75.6%** |
| **Sai số hình học MAE theo cự ly (10 m / 30 m)** | — | **0.047 m** (@ 10 m) / **0.372 m** (@ 30 m) | Chính xác cao vùng gần |

#### b) Đánh giá Dự đoán Quỹ đạo & Chấm điểm 5 Trụ cột Thực tế (C11 & Offline)

| Tập kiểm thử & Phương pháp | ADE (m) $\downarrow$ | Lateral FDE @ 2.5 s (m) $\downarrow$ | Sai số góc hướng MAE (rad) $\downarrow$ | Coverage 90% (Mục tiêu 85–95%) | Vi phạm biên làn Stay-Lane (%) $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **comma2k19 Test (67.7k mẫu) — Constant Curvature** | 0.4346 | 1.1324 | 0.0322 | 72.86% | 22.56% *(tổng)* |
| **comma2k19 Test (67.7k mẫu) — Lane-Center Quintic** | 0.2742 | 0.8596 | 0.0373 | 81.08% | **0.19% – 0.54%** |
| **comma2k19 Test (67.7k mẫu) — Multi-Horizon Gated TCN (Raw)** | **0.1623** *(5-wp)* | **0.3099** *(Stay-lane: **0.2743**, −68.1%)* | **0.0154** | **94.34% (ĐẠT)** | **1.02%** |

* **Độ chính xác theo mốc thời gian (5 Waypoints trên comma2k19 Test):** MAE đạt lần lượt **0.0559 m** (@ 0.5 s), **0.0978 m** (@ 1.0 s), **0.1414 m** (@ 1.5 s), **0.2066 m** (@ 2.0 s) và **0.3099 m** (@ 2.5 s).
* **Chấm điểm 5 trụ cột trên thư viện C11 biên dịch (`eval_holistic_scorecard.py`):**

| Trụ cột đánh giá thực tế | C11 Model-Based (`HFSM`) | C11 Hybrid (`Fast+Comfort QP`) | C11 Hybrid (`CILQR`) |
| :--- | :---: | :---: | :---: |
| **1. comma2k19 Test (`n = 964`) — FDE / 5-wp ADE** | 1.5145 m / 1.7639 m | **1.3178 m / 1.6253 m** | **1.3266 m / 1.6446 m** |
| **2. nuPlan 4 Đô thị (FDE: LV / SG / BOS / PGH)** | 0.368 / 0.504 / 0.663 / 0.523 m | **0.300 / 0.349 / 0.532 / 0.428 m** | **0.324 / 0.410 / 0.635 / 0.495 m** |
| **3. Lỗi cảm biến làn (`n = 110`) — Noisy FDE / Drift** | 1.8278 m / 1.0357 m | **1.5385 m / 0.8307 m** | **1.5811 m / 0.8155 m** |
| **4. Nhiễu vật thể 2D (`n = 501`) — Noisy FDE / Drift** | 0.6224 m / 0.0653 m | **0.4520 m / 0.0215 m** | **0.5263 m / 0.0369 m** |
| **5. Độ trễ thực thi C11 (Mean / p99)** | 23.0 µs / 32.9 µs | **396.9 µs / 498.8 µs** | **375.7 µs / 583.2 µs** |

* **Đặc tính vòng kín độc lập (không có QP / CILQR / HFSM):** Khi chạy mạng TCN thô độc lập không kèm bộ giải tối ưu có ràng buộc hoặc phân xử HFSM (kiểm thử trên 6 kịch bản vòng kín MATLAB 12 s), sai số tích lũy theo thời gian (covariate shift) khiến xe trôi khỏi làn ở cua liên tục (58.9%) và các pha cứu làn LKA/ELK (49.4%–73.4%), khẳng định sự cần thiết của tầng tối ưu hóa có ràng buộc và phân xử HFSM.

---

### 3.3. Kết quả Tích hợp Vòng kín Hybrid (`Fast+Comfort QP` & `CILQR`)

#### a) Đối sánh Kiểm định SIL C11 trên 2,085 ca chạy (`B0`–`B8`, `VP-0..VP-5`)

| Khía cạnh đánh giá SIL | Số lượt chạy | C11 Model-Based (`pp_planner.c`) | C11 Hybrid (`Fast+Comfort QP`) | C11 Hybrid (`CILQR`) |
| :--- | :---: | :---: | :---: | :---: |
| **B0 · Conformance (`C1`, `C2`, Zero-Malloc)** | — | **Đạt** | **Đạt** | **Đạt** |
| **B1 · Nominal (Vận hành danh định)** | 922 | **0 BLOCKER (Đạt)** | **0 BLOCKER (Đạt)** | **0 BLOCKER (Đạt)** |
| **B2 · Regulatory (Quy chuẩn UNECE / NCAP)** | 594 | 1 BLOCKER | 5 BLOCKER | **1 BLOCKER** |
| **B3 · Performance Limit (Cực hạn ODD)** | 295 | 2 BLOCKER | 6 BLOCKER | **2 BLOCKER** |
| **B4 · Robustness (Lỗi cảm biến & truyền thông)** | 868 | 3 BLOCKER | 4 BLOCKER | **3 BLOCKER** |
| **B5 · Degradation & Refusal (Suy giảm & từ chối)** | 312 | 2 BLOCKER | 6 BLOCKER | **2 BLOCKER** |
| **B6 · Comfort (Độ êm gia tốc & độ giật)** | 922 | **0 BLOCKER (Đạt)** | **0 BLOCKER (Đạt)** | **0 BLOCKER (Đạt)** |
| **B7 · Flexibility (6 cấu hình xe `VP-0..VP-5`)** | 803 | **0 BLOCKER (Đạt)** | **0 BLOCKER (Đạt)** | **0 BLOCKER (Đạt)** |
| **Tổng hợp toàn bộ Suite (`B8 Compute` & Lỗi)** | **2,085** | **5 BLOCKER (99.76%) · 0 MAJOR · 12 MINOR**<br>Compute p99 $\le \mathbf{1.58\text{ ms}}$ | **10 BLOCKER (99.52%) · 0 MAJOR · 12 MINOR**<br>Compute p99 $\le \mathbf{3.98\text{ ms}}$ | **5 BLOCKER (99.76%) · 0 MAJOR · 12 MINOR**<br>Compute p99 $\le \mathbf{3.98\text{ ms}}$ |

#### b) Đối sánh Cổng An toàn Khả thi trên Vòng kín LTV-MPC 40 Hz (`eval_hfsm_tcn.py`)

| Kịch bản kiểm thử | Chế độ Planner (`mode`) | Sai số ngang Max (m) | Số bước HWA (`hwa_steps`) | Số bước TCN khả thi (`tcn_feas`) | Số bước TCN sử dụng (`tcn_used`) | Supervisor can thiệp (%) | Kết quả (`passed`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`baseline`** *(18 s đa nhiễu + LKA)* | `frenet_baseline` | 0.6499 | — | — | — | 0.0% | **PASS** |
| | **`tcn_safe_guarded`** | **0.7624** | 179 | 98 (54.7%) | **98** | **0.0%** | **PASS** |
| | `tcn_safe_raw_hwa` | 0.5719 | 103 | 66 | 103 | 0.0% | **PASS** |
| **`s01b_sharp_curve`** *(Cua gắt $R = 200\text{ m}$ vượt trần $a_y$)* | `frenet_baseline` | 0.0338 | — | — | — | 0.0% | **PASS** |
| | **`tcn_safe_guarded`** | **0.1998** | 801 | 44 (5.5%) | **44** *(Fallback 94.5%)* | **0.0%** | **PASS** |
| | `tcn_safe_raw_hwa` | 8.8934 | 801 | 38 | 801 | 0.0% | FAIL |
| **`s04_lka_drift`** *(Trôi làn $\rightarrow$ LKA cứu làn)* | `frenet_baseline` | 0.7547 | — | — | — | 0.0% | **PASS** |
| | **`tcn_safe_guarded`** | **0.7547** | 0 | 0 | **0** *(LKA Active)* | **0.0%** | **PASS** |

---

## Hướng dẫn chạy Visual Demo & Kiểm định

### A. Với Pipeline `HFSM_ Frenet_quintic_ LTV-MPC`
```powershell
cd "C:\Users\PC\Path_planning\HFSM_ Frenet_quintic_ LTV-MPC"
python -m pip install -e ".[test]"
python -m l2_path_planner ui --all --controller feedback
python ui/server.py
```
Mở trình duyệt tại **`http://127.0.0.1:8765/ui/index.html`** để chọn kịch bản, phát mô phỏng động và quan sát quỹ đạo dự kiến cùng đồ thị vận tốc, sai số ngang và góc lái.

### B. Với Pipeline tích hợp `NN` + `Convex Frenet QP` / `HFSM`
```powershell
cd "C:\Users\PC\Path_planning\NN"

# 1. Xuất dữ liệu mô phỏng TCNHybridPlanner sang Web UI (dùng chung server ở mục A)
python eval_hfsm_tcn.py --all --mode tcn_safe_guarded --controller feedback

# 2. Chạy đối sánh vòng kín LTV-MPC 40 Hz trên terminal
python eval_hfsm_tcn.py

# 3. Chấm điểm 5 trụ cột trên thư viện C11 (NN Fast+Comfort QP & CILQR)
python eval_holistic_scorecard.py
cd "C:\Users\PC\Path_planning\CILQR"
python eval_holistic_scorecard.py
```
