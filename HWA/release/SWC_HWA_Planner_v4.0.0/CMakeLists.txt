cmake_minimum_required(VERSION 3.16)
project(SWC_HWA_Planner VERSION 4.0.0 LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

option(HWA_ENABLE_NATIVE_ARCH "Enable -march=native CPU-specific tuning (non-portable binaries)" OFF)
option(HWA_WEIGHTS_INT8 "Use Per-Channel Symmetric INT8 compressed weights (162 KB .rodata vs 593 KB FP32)" OFF)
option(CILQR_USE_FP32 "Use FP32 arithmetic in AL-CILQR for MCUs without hardware FP64 FPU (e.g. AURIX TC397)" OFF)
option(HWA_BUILD_TESTS "Build C11 unit & SWC verification test suite" ON)

set(HWA_WEIGHTS_SRC src/hwa_tcn_weights.c)
if (HWA_WEIGHTS_INT8)
    set(HWA_WEIGHTS_SRC src/hwa_tcn_weights_int8.c)
endif()

set(HWA_SOURCES
    src/pp_planner_hfsm_tcn.c
    src/hwa_tcn_inference.c
    ${HWA_WEIGHTS_SRC}
    src/neural_cilqr_opt.c
)

set(HWA_EXTRA_DEFS)
if (HWA_WEIGHTS_INT8)
    list(APPEND HWA_EXTRA_DEFS HWA_WEIGHTS_INT8=1)
endif()
if (CILQR_USE_FP32)
    list(APPEND HWA_EXTRA_DEFS CILQR_USE_FP32=1)
endif()

set(HWA_COMPILE_FLAGS)
if (MSVC)
    list(APPEND HWA_COMPILE_FLAGS /O2 /W3)
else()
    list(APPEND HWA_COMPILE_FLAGS -O3 -Wall -Wextra)
    if (HWA_ENABLE_NATIVE_ARCH)
        list(APPEND HWA_COMPILE_FLAGS -march=native)
    endif()
endif()

add_library(pp_hwa_nano_v4_cilqr SHARED ${HWA_SOURCES})
target_include_directories(pp_hwa_nano_v4_cilqr
    PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_compile_definitions(pp_hwa_nano_v4_cilqr PRIVATE
    HWA_USE_HOLISTIC_TCN
    TCN_USE_CILQR
    ${HWA_EXTRA_DEFS}
)
target_compile_options(pp_hwa_nano_v4_cilqr PRIVATE ${HWA_COMPILE_FLAGS})
if (NOT MSVC)
    target_link_libraries(pp_hwa_nano_v4_cilqr PRIVATE m)
endif()

add_library(pp_hwa_nano_v4_cilqr_static STATIC ${HWA_SOURCES})
target_include_directories(pp_hwa_nano_v4_cilqr_static
    PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_compile_definitions(pp_hwa_nano_v4_cilqr_static PRIVATE
    HWA_USE_HOLISTIC_TCN
    TCN_USE_CILQR
    ${HWA_EXTRA_DEFS}
)
target_compile_options(pp_hwa_nano_v4_cilqr_static PRIVATE ${HWA_COMPILE_FLAGS})
if (NOT MSVC)
    target_link_libraries(pp_hwa_nano_v4_cilqr_static PRIVATE m)
endif()

if (HWA_BUILD_TESTS)
    enable_testing()
    add_executable(test_swc_unit_verification
        tests/test_swc_unit_verification.c
    )
    target_include_directories(test_swc_unit_verification PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_compile_definitions(test_swc_unit_verification PRIVATE
        HWA_USE_HOLISTIC_TCN
        TCN_USE_CILQR
        ${HWA_EXTRA_DEFS}
    )
    target_compile_options(test_swc_unit_verification PRIVATE ${HWA_COMPILE_FLAGS})
    target_link_libraries(test_swc_unit_verification PRIVATE pp_hwa_nano_v4_cilqr_static)
    if (NOT MSVC)
        target_link_libraries(test_swc_unit_verification PRIVATE m)
    endif()
    add_test(NAME swc_unit_verification COMMAND test_swc_unit_verification)
endif()
