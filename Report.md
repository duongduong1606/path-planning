# BÁO CÁO KỸ THUẬT: PATH PLANNER FOR LATERAL L2/L2+ ADAS (MODEL-BASED & NEURAL NETWORK INTEGRATION)

**Thư mục dự án:** `C:\Users\PC\Path_planning`  
**Phạm vi báo cáo:**
1. Pipeline quy hoạch & điều khiển tất định (Python & C11 nhúng): **`HFSM_ Frenet_quintic_ LTV-MPC`**
2. Mạng học sâu đa chân trời & mã hóa tập vật thể 3D: **`NN`** (`Polar R-CNN` + `Multi-Horizon Gated Causal TCN`)
3. Kiến trúc tích hợp lai vòng kín thời gian thực: **`Fast+Comfort Convex Frenet QP (NN/c_tcn_planner/)`** và **`Constrained iLQR (CILQR/c_tcn_planner/)`**
4. Hai nhánh chuyên biệt tách pipeline ở tần số **40 Hz (`T = 80`)**: **`HWA/`** (`Holistic HWA TCN v2 / Nano v3 / Nano v4 + CILQR`) và **`ELK_LKA/`** (`Dual-Branch ELKLKANetV2 + libpp_lka_elk.dll`)
5. Gói phát hành sản xuất nhúng **`SWC_HWA_Planner v4.0.0 / v4.1.0-opt`** (FP32 / INT8 / MCU, tài liệu ASPICE V-Model `docs/01..09`, Hardware Benchmark & Cross-ECU Projection)
6. Mô-đun dùng chung **`common_planner/pp_lead_follow.h`** và Trình mô phỏng vòng kín 40 Hz thời gian thực **`realtime_sim/`** (Dual-DLL `HWA + ELK/LKA`, phân xử UN R79, 500-Seed Monte Carlo)

---

## 1. Tóm tắt điều hành (Executive Summary)

Hệ thống giải quyết bài toán hoạch định quỹ đạo ngang cấp độ L2/L2+ hợp nhất ba chức năng **HWA, LKA, ELK** theo chuẩn **UNECE R79, ISO 11270 và Euro NCAP LSS v4.3** từ nghiên cứu thuật toán, kiểm định SIL/Monte Carlo đến đóng gói SWC nhúng sẵn sàng cho ECU xe điện:

| Hạng mục | Phương pháp & Kiến trúc cốt lõi | Trạng thái & Kết quả định lượng |
| :--- | :--- | :--- |
| **Pipeline Model-based**<br>(`HFSM_ Frenet_quintic_ LTV-MPC`) | Máy trạng thái phân cấp 40 Hz (`ELK > LKA > HWA`) $\rightarrow$ Lấy mẫu đa thức bậc 5 Frenet $\rightarrow$ LTV-MPC (OSQP warm-start, 200 Hz) + Safety Supervisor; đồng thời đóng gói thành thư viện nhúng **C11 thuần (`c_planner/pp_planner.c`)** tích hợp bộ quan sát độ lệch yaw Camera–IMU và bộ lọc bù phương sai. | **Đạt 100% KPI vòng kín Python & Kiểm định SIL C11 (2,085 ca):** Kịch bản tổng hợp 18 s (3,601 mẫu): sai số ngang cực đại **0.547 m** (RMS **0.276 m**), planner p99 **1.05 ms**, controller p99 **1.61 ms**, supervisor can thiệp **0.0%**, mọi biên dự trữ chất lượng **$\ge 20.6\%$** (23 kịch bản). Trên bộ kiểm định SIL 2,085 ca (`B0`–`B8`, `VP-0..VP-5`), đạt `B0`, `B1`, `B6`, `B7` với **99.76% sạch BLOCKER** (5 BLOCKER, 0 MAJOR, 12 MINOR; p95 $\le 1.0\text{ ms}$, p99 $\le 1.58\text{ ms}$). |
| **Pipeline Học sâu**<br>(`NN`) | Huấn luyện đa miền trên **~1.8M cửa sổ mẫu** (**comma2k19** cao tốc + **nuPlan** 4 đô thị + **DAgger** khôi phục biên) $\rightarrow$ **Polar R-CNN** fine-tune $\rightarrow$ Bộ đệm nhân quả `40 × 20` @ 20 Hz + tập vật thể 3D `4 × 7` $\rightarrow$ **Multi-Horizon Gated SiLU Causal TCN** (254,442 tham số, Object Set-Encoder) dự đoán 8 đầu ra `[y_T, y_dot_T, y_ddot_T, log_sigma_y, y_0.5s..y_2.0s]`. | **Hoàn thành huấn luyện đa miền & kiểm định thực tế:** Fine-tune Polar R-CNN đạt recall 2 vạch **86.55%** (sai số trung vị **3.34 px**). Trên tập **comma2k19 Test** (67,726 mẫu), đạt **5-waypoint ADE = 0.1623 m**, **FDE = 0.3099 m** (stay-lane **0.2743 m**, giảm **68.1%** so với Quintic tâm làn **0.8596 m**), Heading MAE **0.0154 rad**, `coverage_90` **94.34%**. |
| **Hybrid Fast+Comfort QP**<br>(`NN/c_tcn_planner/`) | Suy luận TCN C11 tối ưu cache (`causal_conv1d_strided`) + **Fast+Comfort Convex Frenet QP** (`Projected Gauss-Seidel`, 120 vòng lặp, nối $C^2$, ràng buộc $a_y$, độ giật êm và thế đẩy vật cản 2D $C^1$) nhúng trực tiếp vào 40 Hz HFSM. | **Đạt hiệu năng thời gian thực ~0.40 ms & vượt HFSM trên 5 trụ cột thực tế:** Độ trễ suy luận + QP đạt **396.9 µs** trung bình (**p99 498.8 µs**); **nuPlan** 4 đô thị FDE **0.300–0.532 m**; **comma2k19** FDE **1.318 m**. Trên **2,085 ca SIL**, đạt `B0`, `B1`, `B6`, `B7` với **10 BLOCKER, 0 MAJOR, 12 MINOR**, compute **p95 $\le 2.51\text{ ms}$, p99 $\le 3.98\text{ ms}$**. |
| **Hybrid TCN + CILQR**<br>(`CILQR/c_tcn_planner/`) | Suy luận TCN C11 tối ưu cache + bộ giải phi tuyến **Augmented Lagrangian Constrained iLQR (`AL-iLQR`)** trên hệ 5 trạng thái Frenet kèm trễ EPS $[s, d, \psi, \delta, \delta_{\text{cmd}}]^\top$ và điều khiển $\dot{\delta}_{\text{cmd}}$ (0 cấp phát động). | **Đạt 99.76% sạch BLOCKER trên 2,085 ca SIL & vượt HFSM trên 5 trụ cột:** Độ trễ trung bình **375.7 µs** (**p99 583.2 µs**); **nuPlan** 4 đô thị FDE **0.324–0.635 m**; **Lane-Fault Drift 0.816 m** (thấp nhất). Trên **2,085 ca SIL**, đạt `B0`, `B1`, `B6`, `B7` với **5 BLOCKER, 0 MAJOR, 12 MINOR** (**99.76%**), **p95 $\le 2.51\text{ ms}$, p99 $\le 3.98\text{ ms}$**. |
| **Nhánh chuyên biệt HWA & SWC v4.0.0 / v4.1.0-opt**<br>(`HWA/` & `HWA/release/`) | Kiến trúc 40 Hz (`T = 80`) với **ACC Breadcrumb Encoder** + **Role-Tagged Surround Object Encoder** (`Left/Right/Front`), huấn luyện trên **9,094 segments (5.68M anchors)** qua các thế hệ `Holistic v2`, `Nano v3`, và sản xuất **`Nano v4` (151,674 params)** + **AL-CILQR**; đóng gói SWC độc lập kèm tối ưu **FP32 / INT8 / MCU** và bộ tài liệu V-Model (`docs/01..09`). | **Sẵn sàng C-Sample / HIL & Đạt chuẩn ECU 40 Hz:** **35/35** C11 Unit Tests (`0` warning, `memcmp == 0`), **136/141 (96.45%)** Stratified SIL (47 families), **418/500 (FP32) & 420/500 (INT8)** Monte Carlo 500-seed. Bản **`v4.1.0-opt`** đạt **441.6 µs** Host (`2.99×` nhanh hơn baseline), **1.28 ms / 3.35 ms WCET** trên **NVIDIA DRIVE Orin** (`5.1% / 13.4%` CPU, `0%` GPU), RAM **54.35 KB** (`< 64 KB`), bản **INT8** nén trọng số **`3.67×`** (**161.6 KB** `.rodata`) không tụt SIL. |
| **Nhánh chuyên biệt ELK/LKA**<br>(`ELK_LKA/`) | Bộ quan sát 40 Hz 2 nhánh **`ELKLKANetV2`** (`194,212` params: Slow `T=80->40` + Fast `16-tick` + Grouped Object Encoder `4L/4R/4F`, 20 đầu ra) trên **10,362 segments (6.29M anchors)**, nhúng vào `libpp_lka_elk.dll`. | **Đạt 98.22% trên 16 họ LKA/ELK & 99.09% toàn suite `regression-c-v9`:** `d_mae = 1.57 cm`, `v_lat_mae = 0.0824 m/s`, `cutoff_acc = 93.67%`; SIL **937/954** ca LKA/ELK (13/16 họ đạt **100%**), toàn suite **2,066/2,085** (**B0 PASS**). |
| **Lead-Follow & Mô phỏng 40 Hz**<br>(`common_planner/` & `realtime_sim/`) | Header dùng chung `pp_lead_follow.h` (bám xe trước khi mất cả 2 vạch + thoát mượt tái bắt làn) và trình mô phỏng vòng kín Dual-DLL 40 Hz (`http://127.0.0.1:8766/`) chạy 100% DLL C11 thô kèm phân xử UN R79 (`HWA ON -> ELK ONLY`). | **Kiểm chứng 40 lượt chạy vòng kín (`4` engine × `10` kịch bản) & 500-Seed MC:** `0` tick HWA mất hiệu lực trên toàn bộ 40 lượt ghi log 40 Hz (`hfsm_v28`, `tcn_v11`, `nano_v3`, `nano_v4`), hỗ trợ kiểm thử trực quan thời gian thực không che lỗi. |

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
  * Giám sát bộ đếm E2E (`counter`) và dấu thời gian trên từng kênh CAN/camera với cơ chế đồng bộ lại một khung hình, bù trễ chuyển động thân xe từ thời điểm chụp ảnh camera đến chu kỳ quy hoạch, suy diễn chiều rộng làn khi mất 1 vạch và giữ quán tính $T_{\text{coast}} = 1.0\text{ s}$ khi mất cả 2 vạch (kèm mô-đun Lead-Follow dùng chung `common_planner/pp_lead_follow.h` trong giới hạn ODD).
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

### 2.4. Nhánh chuyên biệt HWA & Gói sản xuất `SWC_HWA_Planner v4.0.0 / v4.1.0-opt` (`HWA/`)
* **Tập dữ liệu HWA (`HWA_data/unified_hwa`):** Tổng cộng **9,094 segments** (**5,520.77 MB**, **51,984,062 frames @ 40 Hz**, **5,680,631 anchors**, `0` NaN/Inf), tổng hợp từ **comma2k19** (`2,009` segments), **nuPlan 4 đô thị** (`5,393` segments: SG `2,645`, BOS `1,829`, LV `746`, PGH `173`), **procedural_hwa** (`1,620`) và **benchmark_hwa** (`72`).
* **Kiến trúc `HolisticHwaTCN` (`HWA/models/holistic_hwa_tcn.py`):**
  * **Lịch sử 40 Hz (`T = 80 = 2.0 s`, 34 đặc trưng):** Stem `stride-2` (80 $\rightarrow$ 40) + 4 khối Gated Causal Dilated TCN (`dilations = [1, 2, 4, 8]`) + nhánh tắt tức thời 40 Hz (`obs[-1, 34]`).
  * **ACC Target Breadcrumb & Role-Tagged Surround Object Encoder:** Bộ mã hóa tích chập nhân quả riêng cho lịch sử 2.0 s của xe mục tiêu ACC (`Slot 8`) và bộ mã hóa 12 vật thể xung quanh tách biệt theo vai trò không gian (`Left [0:4]`, `Right [4:8]`, `Front [8:12]`).
  * **Đa nhiệm 30 đầu ra & Tiến hóa mô hình:** Dự đoán đồng thời Trajectory (`8`: `wp5`, `y_dot_T`, `y_ddot_T`, `log_sigma_y`), Clean Centerline (`6`), LCC Mode (`6` lớp), LCC Aux (`4`: `desired_offset_m`, `opp_lane_blocked`, `lead_follow_entry/maintain`) và Anomaly (`6`).
    * **`Holistic v2 (Full)`**: Bản đầy đủ ưu tiên độ mượt cực đại.
    * **`Nano v3 (Distill)`**: Chưng cất tri thức giảm gần `2×` độ trễ C11.
    * **`Nano v4 (Production SWC — 151,674 params)`**: Chưng cất kết hợp `TCN v11` KD + đối xứng gương (`sym`) + tăng cường lỗi tổng hợp (`syn`), đóng gói thành **`HWA/release/SWC_HWA_Planner_v4.0.0/`** phân rã thành **5 SWU** (`SWU-1` Input Monitor & Lead-Follow, `SWU-2` HFSM, `SWU-3` TCN-v4 FP32/INT8, `SWU-4` 5D AL-CILQR, `SWU-5` Stitcher) với đầy đủ 9 tài liệu ASPICE V-Model (`01_SRS` đến `09_Hardware_Benchmark_and_ECU_Projection.md`), `CMakeLists.txt`, `MANIFEST.sha256` và bộ tối ưu **`v4.1.0-opt`** (strided cache-aware inference, cắt giảm static stack `2.7×`, lượng tử hóa trọng số per-channel **INT8** `3.67×`, tùy chọn `CILQR_USE_FP32` cho MCU).
* **Mô-đun dùng chung Lead-Follow (`common_planner/pp_lead_follow.h`):** Tách thành header C11 thuần dùng chung cho cả `HFSM v28`, `TCN v11 + CILQR` và `HWA`, áp dụng nghiêm ngặt ngưỡng ODD (vận tốc $\le 60\text{ km/h}$, cự ly xe trước $[2, 50]\text{ m}$, khoảng mù $\le 30\text{ m}$ vào / $\le 70\text{ m}$ giới hạn) và tự động xả sạch `have_lane` / `lane_c0_bias` khi tái bắt vạch để quay mượt về tâm làn.

### 2.5. Nhánh chuyên biệt ELK/LKA (`ELK_LKA/`: 40 Hz Dual-Branch Observer + C11 Planner)
* **Tập dữ liệu ELK/LKA (`ELK_LKA_data/unified_v2`):** **10,362 segments**, **6,292,179 anchors** (`train: 4,583,281`, `val: 1,497,734`, `test: 211,164`; `0` NaN/Inf, `0` route leakage) từ **nuPlan** (`5,531,473`), **comma2k19** (`506,267`) và **procedural_vn_40hz** (`254,439`), tập trung mạnh vào `departure_recovery` (`56.74%`), `width_change_ramp_toll` (`34.31%`), `lane_loss_ghost` (`4.06%`), vùng cut-off (`13.77%`) và giao thông hỗn hợp.
* **Kiến trúc `ELKLKANetV2` (`ELK_LKA/nn_v2/model.py`, `194,212` tham số, ~4.3M MACs/tick):**
  * **Slow Full-History Branch (`80 -> 40, C = 80`):** Causal stride-2 stem + 5 khối Gated Depthwise-Separable Dilated Residual TCN (`d = [1, 2, 4, 8, 16]`).
  * **Fast 40 Hz Local Transient Branch (`16 ticks = 0.4 s, C = 48`):** Giữ nguyên độ phân giải 40 Hz (không stride) để bắt chính xác vận tốc cắt ngang cut-off (`|v_lat| < 0.15 m/s`) và các cú nhảy bậc mép đường / vạch ma.
  * **Grouped Mixed-Traffic Object Encoder (`K = 12, F = 9 -> 4L/4R/4F`):** PointNet MLP (`9 -> 48 -> 48`) với masked max-pool tách biệt theo 3 vùng trái/phải/trước.
  * **Multi-Task Heads (20 đầu ra):** `[d_center, v_lat, psi_lane]`, `log_sigma[3]`, `clean_center_y[0..50 m]`, `clean_lane_width`, hành lang an toàn `[safe_d_min, safe_d_max]`, `yaw_bias_est`, và 5 cờ lỗi `fault_logits`, tích hợp vào `libpp_lka_elk.dll` (`pp_planner_lka_elk.c`).

### 2.6. Trình mô phỏng Vòng kín 40 Hz Thời gian thực (`realtime_sim/`)
* **Nguyên tắc không che lỗi (100% Raw C11 DLL):** Thực thi đồng thời hai thư viện C11 độc lập (**HWA** chọn nóng giữa `hfsm_v28`, `tcn_v11`, `nano_v3`, `nano_v4`, `holistic_v2` và **ELK/LKA** `libpp_lka_elk.dll`) thông qua bộ điều khiển ngang `BASE_LINK` chuẩn SIL, tuyệt đối không lọc trước lỗi cảm biến hay chèn deadband nhân tạo ở tầng Python.
* **Phân xử UN R79 L2+ & Bộ 10 kịch bản kiểm thử:** Khi `HWA` bật, `LKA` (vạch đứt) bị khóa (`ELK ONLY (LKA OFF)`) trong khi `ELK` (vạch liền / mép đường / ngược chiều) luôn trực sẵn làm lưới an toàn khẩn cấp. Bao phủ 10 kịch bản: `nominal_highway`, `nominal_curve`, `lcc_truck_pass`, `lcc_line_fault`, `lcc_curvature_error`, `lka_drift_curve`, `lka_drift_straight`, `elk_widening_lane`, `elk_mixed_45m`, và `lcc_both_lines_lost` (Lead-Follow ODD).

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

### 3.4. Kết quả Nhánh chuyên biệt HWA & Gói sản xuất `SWC_HWA_Planner v4.0.0 / v4.1.0-opt`

#### a) Đánh giá Offline & 5 Trụ cột C11 (`Holistic v2` & `Nano v3`)
* **Đánh giá Offline trên 1,379,485 mẫu Test (`eval_test_report.json`):**

| Phiên bản mô hình HWA | Waypoint MAE (`wp_mae`) | FDE @ 2.5 s (`wp25_mae`) | `center_mae` | `mode_acc` | `offset_mae` | `opp_blk` / `lf_entry` / `lf_maint` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`HWA Holistic v2 (Full)`** *(epoch 30)* | **0.0793 m** | **0.1707 m** | **0.2248 m** | **98.43%** | **0.456 cm** | **97.67% / 98.59% / 99.27%** |
| **`HWA Nano v3 (Distill)`** *(epoch 25)* | 0.0905 m | 0.1928 m | 0.2876 m | 98.37% | 0.464 cm | 97.48% / 98.58% / 99.15% |

* **Chấm điểm 5 Trụ cột C11 & Targeted SIL (125 ca chạy trọng tâm):**

| Phiên bản tích hợp C11 | Targeted SIL (125 ca) | comma2k19 FDE / `ay_smooth` | nuPlan (LV / SG / BOS / PGH) | Obj Noise Drift | Độ trễ C11 (Mean / p99) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`HFSM v28`** *(Baseline)* | 123/125 (`2 PP-SWR-051`) | 1.5145 m / 3.0846 | 0.368 / 0.504 / 0.663 / 0.523 m | 0.0653 m | 23.2 µs / 39.1 µs |
| **`TCN v11 + CILQR`** | 123/125 (`2 PP-SWR-051`) | **1.3266 m** / 2.9767 | **0.324 / 0.410 / 0.635 / 0.495 m** | 0.0369 m | 370.9 µs / 550.6 µs |
| **`HWA Holistic v2 + CILQR`** | 119/125 (`6 PP-SWR-051`) | 1.5001 m / **2.7972 (mượt nhất)** | 0.375 / 0.494 / 0.670 / 0.597 m | **0.0336 m** | 463.7 µs / 661.9 µs |
| **`HWA Nano v3 (Distill) + CILQR`** | 118/125 (`5×051 + 2×006`) | 1.4830 m / 2.8078 | 0.336 / 0.457 / 0.649 / 0.538 m | **0.0330 m** | **235.4 µs / 432.8 µs** *(nhanh ~2×)* |

#### b) Kiểm định Sản xuất `SWC_HWA_Planner v4.0.0 / v4.1.0-opt` (`HWA Nano v4`, 151k params)
* **Kiểm định V-Model (SWE.4–SWE.6):**
  * **Unit & SWU Integration (`test_swc_unit_verification.c`):** **35 / 35 PASS (`100%`)**, `0` cảnh báo biên dịch (`-Wall -Wextra -Wpedantic`), tất định từng byte (`memcmp == 0` sau 200 bước động), `0 B` heap / `.data` / `.bss`.
  * **Stratified All-Family SIL (`regression-c-v9`, 141 ca / 47 họ):** **136 / 141 (`96.45%`)**, **45 / 47 họ đạt 100%** (toàn bộ 22 họ tiêm lỗi `F01–F23` đạt `66/66 = 100%`, 22/24 họ `S*` đạt `100%`; chỉ 5 ca fail ở `S3/S3b` do biên độ né xe tải ban đầu bảo thủ hơn ngưỡng `PP-SWR-055/056/058`). Kết quả **giữ nguyên 100%** khi nén sang **INT8**.
  * **500-Seed Closed-Loop Monte Carlo (`realtime_sim`, 10 kịch bản × 50 seeds):** **`418 / 500` (`83.6%`)** bản FP32 và **`420 / 500` (`84.0%`)** bản INT8 (`6/10` kịch bản $\ge 98\%$: `nominal_highway`, `nominal_curve`, `lcc_line_fault`, `lka_drift_straight` đạt **50/50 = 100%**, `lcc_truck_pass` & `elk_mixed_45m` đạt **49/50 = 98%**).
* **Tối ưu hóa Nhúng `v4.1.0-opt` (FP32 / INT8 / MCU) so với `v4.0.0` Baseline (`09_Hardware_Benchmark_and_ECU_Projection.md`):**

| Chỉ tiêu Phần cứng & Kiểm định | `v4.0.0` Baseline | **`v4.1.0-opt` FP32** *(Mặc định)* | **`v4.1.0-opt` INT8** (`-DHWA_WEIGHTS_INT8=1`) | **`v4.1.0-opt` MCU** (`INT8 + CILQR_USE_FP32`) | Mức cải thiện |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Host Mean (`P1`, `-O3` Portable)** | 1,319.5 µs | **441.6 µs** | 463.7 µs | 467.9 µs | **Nhanh hơn `2.99×`** |
| **Host Cold WCET (`P6` 8-obj)** | 2,728.8 µs | 1,107.9 µs | **913.4 µs** | 917.2 µs | **Nhanh hơn `2.99×` (INT8)** |
| **NVIDIA DRIVE Orin (Mean / WCET)** | 3.63 / 8.07 ms | **1.28 / 3.35 ms** | ~1.34 / 2.85 ms | ~1.35 / 2.90 ms | **WCET giảm `2.4–2.8×`** |
| **Orin CPU Util @ 40 Hz (Mean / WCET)** | 14.5% / 32.3% | **5.1% / 13.4%** | **5.4% / 11.4%** | 5.4% / 11.6% | **Giảm `2.8×` tải CPU (`0%` GPU)** |
| **Worst-Case Static Stack / Total RAM** | 85.95 / 108.62 KB | **31.69 / 54.35 KB** | **31.69 / 54.35 KB** | **23.9 / 46.6 KB** | **Giảm `2.7–3.6×` (`< 64 KB`)** |
| **Weights `.rodata` (Flash)** | 593.1 KB | 593.1 KB | **161.6 KB** | **161.6 KB** | **Nén `3.67×`** (lọt L2 `256 KB`) |
| **Stratified SIL (141) / 500-Seed MC** | 96.45% · 83.6% | **96.45% · 83.6%** (`p95 1.58 ms`) | **96.45% · 84.0%** (`p95 1.71 ms`) | 35/35 Unit Tests | **0% tụt SIL, MC p95 nhanh `3.7×`** |

* **Ma trận Khả thi Đa ECU Xe điện (Cross-ECU Projection, chu kỳ 40 Hz = 25 ms):**

| ECU Mục tiêu | Kiến trúc lõi | Execution Time (Nominal) | WCET (+ biên RTOS `×1.5`) | CPU Util @ 40 Hz (Mean / WCET) | Throughput | Đạt chuẩn 40 Hz? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **NVIDIA DRIVE Orin-N/X** *(Primary)* | 1× Cortex-A78AE @ 2.0 GHz | **1.28 ms** | **3.35 ms** | **5.1% / 13.4%** | 784 FPS | **PASS** (dư biên lớn, `0%` GPU) |
| **TI TDA4VM (Jacinto 7)** *(Secondary)* | 1× Cortex-A72 @ 2.0 GHz | **1.66 ms** | **4.36 ms** | **6.6% / 17.4%** | 604 FPS | **PASS** (BOM thấp) |
| **Infineon AURIX TC397** *(Safety MCU)* | 1× TriCore 1.6.2P @ 300 MHz | 20.02 ms | 65.70 ms | 80.1% / 262.8% | 49.9 FPS | **FAIL** *(cần port `MCU` INT8+FP32 hoặc 20 Hz)* |

---

### 3.5. Kết quả Nhánh chuyên biệt ELK/LKA (`ELK_LKA/`: `ELKLKANetV2` + `libpp_lka_elk.dll`)

* **Độ chính xác Bộ quan sát `ELKLKANetV2` (`44,755` mẫu test, `194,212` params):**
  * `d_mae = 1.57 cm` (`p95 = 4.79 cm`), `v_lat_mae = 0.0824 m/s`, `psi_mae = 0.087 deg`, `cy_mae = 10.42 cm`, `width_mae = 4.86 cm`, `corr_mae = 7.13 cm`, `yaw_bias_mae = 0.00073 rad/s`.
  * Phân loại vùng cut-off: `cutoff_acc = 93.67%` (`F1 = 0.8971`); phát hiện `lane_loss F1 = 0.9922`, `ramp_split_or_toll F1 = 0.9652`.
* **Kiểm định SIL C11 trên Bộ chuẩn `regression-c-v9` (`libpp_lka_elk.dll`, B0 Conformance = PASS):**
  * **16 họ kịch bản chuyên biệt LKA/ELK (`S4–S17`, 954 lượt chạy):** Đạt **937/954 (98.22%)**; trong đó **13/16 họ đạt 100.0%** (`S4b, S6, S6b, S7, S8, S8b, S8c, S9, S10, S11, S13, S16, S17`), `S5` đạt **99.19%** (122/123), `S4` đạt **97.39%** (149/153), `S12` đạt **76.92%** (40/52) — toàn bộ 17 ca fail in-scope chỉ liên quan đến mã `PP-SWR-032`.
  * **Toàn bộ Suite `regression-c-v9` (2,085 lượt chạy `S*, F*, G*`):** Đạt **2,066/2,085 (99.09%)**, chỉ còn 19 ca failed in-scope.

---

### 3.6. Kết quả Ghi Log Vòng kín 40 Hz Dual-DLL (`realtime_sim/logs/`, 40 lượt chạy)

Ghi nhận đồng bộ 4 engine HWA (`hfsm_v28`, `tcn_v11`, `nano_v3`, `nano_v4`) ghép cặp cùng `libpp_lka_elk.dll` trên toàn bộ 10 kịch bản (15.0 s = 600 ticks @ 40 Hz, `VP-0`, chạy 100% DLL thô):
* **Toàn bộ 40/40 lượt chạy đạt `0` tick HWA mất hiệu lực (`hwa_invalid_ticks = 0`)**.
* Trên kịch bản mở rộng làn (`elk_widening_lane`, mở rộng ổn định $+1.90\text{ m}$ từ $s \in [110, 165]\text{ m}$): các nhánh Neural + CILQR (`tcn_v11`, `nano_v3`, `nano_v4`) giữ bám làn mượt (`d_rms = 0.129–0.147 m`, `0` lần kích hoạt ELK) so với `hfsm_v28` (`d_rms = 0.564 m`, `228` ticks ELK).
* Trên kịch bản mất 1 vạch (`lcc_line_fault`) và mất cả 2 vạch bám xe trước (`lcc_both_lines_lost`): cả 4 engine duy trì ổn định (`lcc_line_fault` `d_rms = 0.008–0.153 m`; Lead-Follow `d_rms = 0.279–0.288 m`, tái bắt làn sạch sau khoảng mù 60 m).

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

### C. Với Nhánh chuyên biệt `HWA` & Gói sản xuất `SWC_HWA_Planner v4.0.0 / v4.1.0-opt`
```powershell
# 1. Benchmark nội bộ HWA
cd "C:\Users\PC\Path_planning\HWA"
python tests/benchmark_hwa_internal.py

# 2. Build độc lập & chạy 35 bài Unit Test C11 của gói SWC v4.0.0
cd "C:\Users\PC\Path_planning\HWA\release\SWC_HWA_Planner_v4.0.0"
powershell -ExecutionPolicy Bypass -File .\build.ps1 -RunTests

# 3. Chạy Hardware Benchmark 6 profile & Nội suy Đa ECU (Orin / TDA4VM / TC397)
powershell -ExecutionPolicy Bypass -File .\benchmark\run_benchmark.ps1
```

### D. Với Nhánh chuyên biệt `ELK_LKA` (40 Hz `ELKLKANetV2` + `libpp_lka_elk.dll`)
```powershell
cd "C:\Users\PC\Path_planning\ELK_LKA"
python tests/run_internal_lka_elk_benchmark.py
python tests/run_internal_lka_elk_benchmark.py --all
```

### E. Với Trình mô phỏng Vòng kín 40 Hz Dual-DLL (`realtime_sim/`)
```powershell
cd "C:\Users\PC\Path_planning"
# 1. Khởi chạy Web UI mô phỏng thời gian thực (http://127.0.0.1:8766/)
python -m realtime_sim.server

# 2. Ghi bộ log 40 Hz (4 engine x 10 kịch bản) ra realtime_sim/logs/
$env:PYTHONPATH="."; python -m realtime_sim.record_logs
```
