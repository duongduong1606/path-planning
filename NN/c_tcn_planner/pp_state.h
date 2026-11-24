/* Extended planner state including pure-C11 TCN ring buffer and hold state. */

#ifndef PP_STATE_H
#define PP_STATE_H

#include <stdbool.h>
#include <stdint.h>

#include "arbitration.h"
#include "curvature.h"
#include "feasibility.h"
#include "input_check.h"
#include "generators/qp.h"
#include "intervention.h"
#include "offset.h"
#include "pp_calibration.h"
#include "pp_types.h"
#include "reference_line.h"
#include "stitching.h"
#include "tcn_inference.h"

#define PP_STATE_MAGIC (0x50504C31UL) /* "PPL1" */

typedef struct {
    pp_counter_check_t lane_model_check;
    pp_counter_check_t object_list_check;
    pp_counter_check_t vehicle_state_check;
    pp_counter_check_t function_requests_check;
    pp_counter_check_t longitudinal_plan_check;
    pp_received_lane_model_t lane_model;
    pp_received_object_list_t object_list;
    pp_received_vehicle_state_estimate_t vehicle_state;
    pp_received_function_requests_t function_requests;
    pp_received_longitudinal_plan_t longitudinal_plan;
} pp_held_inputs_t;

typedef struct {
    uint32_t magic;
    bool initialized;
    pp_held_inputs_t held;
    pp_vehicle_config_t vehicle;
    const pp_calibration_t *cal;
    uint8_t trajectory_counter;
    uint8_t path_status_counter;
    uint8_t lateral_limits_counter;
    pp_reference_memory_t ref_mem;
    pp_previous_path_t prev_path;
    pp_limit_flag_t limit_flag;
    bool recentering;
    bool driver_override;
    pp_active_function_t last_active;
    pp_arbitration_memory_t arbitration;
    pp_edge_memory_t edge_mem;
    pp_intervention_path_t intervention_path;
    pp_lateral_velocity_history_t end_velocity;
    bool requests_clock_set;
    uint64_t last_requests_us;
    bool has_prev_t0;
    uint64_t prev_t0_us;
    pp_curvature_t curv;
    bool t5_has_stamp;
    uint64_t t5_stamp_us;
    pp_qp_ws_t qp;
    pp_offset_state_t offset;
    tcn_state_t tcn;
} pp_state_t;

#endif /* PP_STATE_H */
