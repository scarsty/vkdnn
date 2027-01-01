cmake_minimum_required(VERSION 3.20)
project(vkdnn VERSION 0.1.0 LANGUAGES C CXX)

if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

find_package(Vulkan REQUIRED)
get_filename_component(VKDNN_VULKAN_BIN "${Vulkan_GLSLC_EXECUTABLE}" DIRECTORY)
find_program(VKDNN_GLSLC NAMES glslc HINTS "$ENV{VULKAN_SDK}/Bin" "${VKDNN_VULKAN_BIN}" REQUIRED)
# Compile both address widths with identical specialization and float controls.
function(vkdnn_shader output)
    set(rule ${ARGN})
    list(FIND rule DEPENDS split)
    list(SUBLIST rule 0 ${split} commands)
    math(EXPR first_dependency "${split} + 1")
    list(SUBLIST rule ${first_dependency} -1 dependencies)
    string(REPLACE "_spv.inc" "_index64_spv.inc" wide "${output}")
    string(REPLACE "${output}" "${wide}" wide_commands "${commands}")
    if("-P" IN_LIST commands)
        list(FIND wide_commands "-P" script)
        list(INSERT wide_commands ${script} -DVKDNN_INDEX64=ON)
    else()
        list(FIND wide_commands "-mfmt=c" format)
        list(INSERT wide_commands ${format} -DVKDNN_INDEX64)
    endif()
    add_custom_command(OUTPUT "${output}" "${wide}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/generated"
        ${commands} ${wide_commands}
        DEPENDS src/ops/indexing.glsl src/ops/shader_constants.h ${dependencies})
endfunction()

set(FORWARD_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/forward_spv.inc")
vkdnn_shader("${FORWARD_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/forward.comp" -o "${FORWARD_SPV}"
    DEPENDS src/ops/forward.comp src/ops/gelu.glsl VERBATIM)

set(GEMM_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_spv.inc")
set(GEMM_TN_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_tn_spv.inc")
set(GEMM_BATCH_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_batch_spv.inc")
vkdnn_shader("${GEMM_BATCH_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_BATCH_TILE=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_tn.comp" -o "${GEMM_BATCH_SPV}"
    DEPENDS src/ops/gemm_tn.comp VERBATIM)
vkdnn_shader("${GEMM_TN_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_tn.comp" -o "${GEMM_TN_SPV}"
    DEPENDS src/ops/gemm_tn.comp VERBATIM)
set(BACKWARD_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/backward_spv.inc")
set(RMS_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/rms_spv.inc")
vkdnn_shader("${RMS_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/rms.comp" -o "${RMS_SPV}"
    DEPENDS src/ops/rms.comp VERBATIM)
vkdnn_shader("${BACKWARD_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/backward.comp" -o "${BACKWARD_SPV}"
    DEPENDS src/ops/backward.comp src/ops/gelu.glsl VERBATIM)
vkdnn_shader("${GEMM_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm.comp" -o "${GEMM_SPV}"
    DEPENDS src/ops/gemm.comp VERBATIM)
set(CONVOLUTION_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_spv.inc")
vkdnn_shader("${CONVOLUTION_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution.comp" -o "${CONVOLUTION_SPV}"
    DEPENDS src/ops/convolution.comp VERBATIM)
set(CONVOLUTION_TILE_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_tile_spv.inc")
vkdnn_shader("${CONVOLUTION_TILE_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -DVKDNN_FORWARD_TILE=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution.comp" -o "${CONVOLUTION_TILE_SPV}"
    DEPENDS src/ops/convolution.comp VERBATIM)
set(CONVOLUTION_DW_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dw_spv.inc")
set(CONVOLUTION_STRIDE2_PROTO_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_stride2_fwd_proto_spv.inc")
vkdnn_shader("${CONVOLUTION_STRIDE2_PROTO_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_stride2_fwd_proto.comp" -o "${CONVOLUTION_STRIDE2_PROTO_SPV}"
    DEPENDS src/ops/convolution_stride2_fwd_proto.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_STRIDE2_PROTO_INDEX64_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_stride2_fwd_proto_index64_spv.inc")
vkdnn_shader("${CONVOLUTION_STRIDE2_PROTO_INDEX64_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_INDEX64=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_stride2_fwd_proto.comp" -o "${CONVOLUTION_STRIDE2_PROTO_INDEX64_SPV}"
    DEPENDS src/ops/convolution_stride2_fwd_proto.comp cmake/vkdnn.cmake VERBATIM)
set(DX_STRIDE2_DIRECT_INDEX64_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/dx_stride2_direct_index64_spv.inc")
vkdnn_shader("${DX_STRIDE2_DIRECT_INDEX64_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_INDEX64=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/dx_stride2_direct.comp" -o "${DX_STRIDE2_DIRECT_INDEX64_SPV}"
    DEPENDS src/ops/dx_stride2_direct.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_STRIDE2_DENSE_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_stride2_dense_spv.inc")
vkdnn_shader("${CONVOLUTION_STRIDE2_DENSE_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_stride2_dense.comp" -o "${CONVOLUTION_STRIDE2_DENSE_SPV}"
    DEPENDS src/ops/convolution_stride2_dense.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_STRIDE2_DENSE_INDEX64_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_stride2_dense_index64_spv.inc")
vkdnn_shader("${CONVOLUTION_STRIDE2_DENSE_INDEX64_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_INDEX64=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_stride2_dense.comp" -o "${CONVOLUTION_STRIDE2_DENSE_INDEX64_SPV}"
    DEPENDS src/ops/convolution_stride2_dense.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_STRIDE2_DENSE_SHORT_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_stride2_dense_short_spv.inc")
vkdnn_shader("${CONVOLUTION_STRIDE2_DENSE_SHORT_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_SHORT_PANEL=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_stride2_dense.comp" -o "${CONVOLUTION_STRIDE2_DENSE_SHORT_SPV}"
    DEPENDS src/ops/convolution_stride2_dense.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_STRIDE2_DENSE_SHORT_INDEX64_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_stride2_dense_short_index64_spv.inc")
vkdnn_shader("${CONVOLUTION_STRIDE2_DENSE_SHORT_INDEX64_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_INDEX64=1 -DVKDNN_SHORT_PANEL=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_stride2_dense.comp" -o "${CONVOLUTION_STRIDE2_DENSE_SHORT_INDEX64_SPV}"
    DEPENDS src/ops/convolution_stride2_dense.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_STRIDE2_WINOGRAD_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_stride2_winograd_spv.inc")
vkdnn_shader("${CONVOLUTION_STRIDE2_WINOGRAD_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_stride2_winograd.comp" -o "${CONVOLUTION_STRIDE2_WINOGRAD_SPV}"
    DEPENDS src/ops/convolution_stride2_winograd.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_STRIDE2_WINOGRAD_INDEX64_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_stride2_winograd_index64_spv.inc")
vkdnn_shader("${CONVOLUTION_STRIDE2_WINOGRAD_INDEX64_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_INDEX64=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_stride2_winograd.comp" -o "${CONVOLUTION_STRIDE2_WINOGRAD_INDEX64_SPV}"
    DEPENDS src/ops/convolution_stride2_winograd.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_DX_STRIDE2_PACKED_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dx_stride2_packed_spv.inc")
vkdnn_shader("${CONVOLUTION_DX_STRIDE2_PACKED_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dx_stride2_packed.comp" -o "${CONVOLUTION_DX_STRIDE2_PACKED_SPV}"
    DEPENDS src/ops/convolution_dx_stride2_packed.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_DX_STRIDE2_PACKED_INDEX64_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dx_stride2_packed_index64_spv.inc")
vkdnn_shader("${CONVOLUTION_DX_STRIDE2_PACKED_INDEX64_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_INDEX64=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dx_stride2_packed.comp" -o "${CONVOLUTION_DX_STRIDE2_PACKED_INDEX64_SPV}"
    DEPENDS src/ops/convolution_dx_stride2_packed.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_DX_STRIDE2_PHASE_WIDE_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dx_stride2_phase_wide_spv.inc")
vkdnn_shader("${CONVOLUTION_DX_STRIDE2_PHASE_WIDE_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_DX_WIDE=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dx_stride2_phase.comp" -o "${CONVOLUTION_DX_STRIDE2_PHASE_WIDE_SPV}"
    DEPENDS src/ops/convolution_dx_stride2_phase.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_DX_STRIDE2_PHASE_WIDE_INDEX64_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dx_stride2_phase_wide_index64_spv.inc")
vkdnn_shader("${CONVOLUTION_DX_STRIDE2_PHASE_WIDE_INDEX64_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_DX_WIDE=1 -DVKDNN_INDEX64=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dx_stride2_phase.comp" -o "${CONVOLUTION_DX_STRIDE2_PHASE_WIDE_INDEX64_SPV}"
    DEPENDS src/ops/convolution_dx_stride2_phase.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_DX_STRIDE2_PHASE_LONG_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dx_stride2_phase_long_spv.inc")
vkdnn_shader("${CONVOLUTION_DX_STRIDE2_PHASE_LONG_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_DX_WIDE=1 -DVKDNN_DX_LONG=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dx_stride2_phase.comp" -o "${CONVOLUTION_DX_STRIDE2_PHASE_LONG_SPV}"
    DEPENDS src/ops/convolution_dx_stride2_phase.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_DX_STRIDE2_PHASE_LONG_INDEX64_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dx_stride2_phase_long_index64_spv.inc")
vkdnn_shader("${CONVOLUTION_DX_STRIDE2_PHASE_LONG_INDEX64_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_DX_WIDE=1 -DVKDNN_INDEX64=1 -DVKDNN_DX_LONG=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dx_stride2_phase.comp" -o "${CONVOLUTION_DX_STRIDE2_PHASE_LONG_INDEX64_SPV}"
    DEPENDS src/ops/convolution_dx_stride2_phase.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_DW_STRIDE2_DEPTHWISE_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dw_stride2_depthwise_spv.inc")
vkdnn_shader("${CONVOLUTION_DW_STRIDE2_DEPTHWISE_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dw_stride2_depthwise.comp" -o "${CONVOLUTION_DW_STRIDE2_DEPTHWISE_SPV}"
    DEPENDS src/ops/convolution_dw_stride2_depthwise.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_DW_STRIDE2_DEPTHWISE_INDEX64_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dw_stride2_depthwise_index64_spv.inc")
vkdnn_shader("${CONVOLUTION_DW_STRIDE2_DEPTHWISE_INDEX64_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_INDEX64=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dw_stride2_depthwise.comp" -o "${CONVOLUTION_DW_STRIDE2_DEPTHWISE_INDEX64_SPV}"
    DEPENDS src/ops/convolution_dw_stride2_depthwise.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_DW_DEPTHWISE3_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dw_depthwise3_spv.inc")
vkdnn_shader("${CONVOLUTION_DW_DEPTHWISE3_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dw_depthwise3.comp" -o "${CONVOLUTION_DW_DEPTHWISE3_SPV}"
    DEPENDS src/ops/convolution_dw_depthwise3.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_DW_DEPTHWISE3_INDEX64_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dw_depthwise3_index64_spv.inc")
vkdnn_shader("${CONVOLUTION_DW_DEPTHWISE3_INDEX64_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_INDEX64=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dw_depthwise3.comp" -o "${CONVOLUTION_DW_DEPTHWISE3_INDEX64_SPV}"
    DEPENDS src/ops/convolution_dw_depthwise3.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_DW_HORIZONTAL_STRIP_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dw_horizontal_strip_spv.inc")
vkdnn_shader("${CONVOLUTION_DW_HORIZONTAL_STRIP_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dw_horizontal_strip.comp" -o "${CONVOLUTION_DW_HORIZONTAL_STRIP_SPV}"
    DEPENDS src/ops/convolution_dw_horizontal_strip.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_DW_HORIZONTAL_STRIP_INDEX64_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dw_horizontal_strip_index64_spv.inc")
vkdnn_shader("${CONVOLUTION_DW_HORIZONTAL_STRIP_INDEX64_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_INDEX64=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dw_horizontal_strip.comp" -o "${CONVOLUTION_DW_HORIZONTAL_STRIP_INDEX64_SPV}"
    DEPENDS src/ops/convolution_dw_horizontal_strip.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_DW_PLANE_TILE_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dw_plane_tile_spv.inc")
vkdnn_shader("${CONVOLUTION_DW_PLANE_TILE_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dw_plane_tile.comp" -o "${CONVOLUTION_DW_PLANE_TILE_SPV}"
    DEPENDS src/ops/convolution_dw_plane_tile.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_DW_PLANE_TILE_INDEX64_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dw_plane_tile_index64_spv.inc")
vkdnn_shader("${CONVOLUTION_DW_PLANE_TILE_INDEX64_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_INDEX64=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dw_plane_tile.comp" -o "${CONVOLUTION_DW_PLANE_TILE_INDEX64_SPV}"
    DEPENDS src/ops/convolution_dw_plane_tile.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_DW_GROUP_PANEL_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dw_group_panel_spv.inc")
vkdnn_shader("${CONVOLUTION_DW_GROUP_PANEL_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dw_group_panel.comp" -o "${CONVOLUTION_DW_GROUP_PANEL_SPV}"
    DEPENDS src/ops/convolution_dw_group_panel.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_DW_GROUP_PANEL_INDEX64_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dw_group_panel_index64_spv.inc")
vkdnn_shader("${CONVOLUTION_DW_GROUP_PANEL_INDEX64_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_INDEX64=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dw_group_panel.comp" -o "${CONVOLUTION_DW_GROUP_PANEL_INDEX64_SPV}"
    DEPENDS src/ops/convolution_dw_group_panel.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_DW_SLIDING_ROWS_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dw_sliding_rows_spv.inc")
vkdnn_shader("${CONVOLUTION_DW_SLIDING_ROWS_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dw_sliding_rows.comp" -o "${CONVOLUTION_DW_SLIDING_ROWS_SPV}"
    DEPENDS src/ops/convolution_dw_sliding_rows.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_DW_SLIDING_ROWS_INDEX64_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dw_sliding_rows_index64_spv.inc")
vkdnn_shader("${CONVOLUTION_DW_SLIDING_ROWS_INDEX64_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_INDEX64=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dw_sliding_rows.comp" -o "${CONVOLUTION_DW_SLIDING_ROWS_INDEX64_SPV}"
    DEPENDS src/ops/convolution_dw_sliding_rows.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_DW_WAVE_ROWS_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dw_wave_rows_spv.inc")
vkdnn_shader("${CONVOLUTION_DW_WAVE_ROWS_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dw_wave_rows.comp" -o "${CONVOLUTION_DW_WAVE_ROWS_SPV}"
    DEPENDS src/ops/convolution_dw_wave_rows.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_DW_WAVE_ROWS_INDEX64_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dw_wave_rows_index64_spv.inc")
vkdnn_shader("${CONVOLUTION_DW_WAVE_ROWS_INDEX64_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_INDEX64=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dw_wave_rows.comp" -o "${CONVOLUTION_DW_WAVE_ROWS_INDEX64_SPV}"
    DEPENDS src/ops/convolution_dw_wave_rows.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_DW_WAVE_ROWS_WIDE_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dw_wave_rows_wide_spv.inc")
vkdnn_shader("${CONVOLUTION_DW_WAVE_ROWS_WIDE_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dw_wave_rows_wide.comp" -o "${CONVOLUTION_DW_WAVE_ROWS_WIDE_SPV}"
    DEPENDS src/ops/convolution_dw_wave_rows_wide.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_DW_WAVE_ROWS_WIDE_INDEX64_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dw_wave_rows_wide_index64_spv.inc")
vkdnn_shader("${CONVOLUTION_DW_WAVE_ROWS_WIDE_INDEX64_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_INDEX64=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dw_wave_rows_wide.comp" -o "${CONVOLUTION_DW_WAVE_ROWS_WIDE_INDEX64_SPV}"
    DEPENDS src/ops/convolution_dw_wave_rows_wide.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_DW_STRIPE_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dw_stripe_spv.inc")
vkdnn_shader("${CONVOLUTION_DW_STRIPE_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dw_stripe.comp" -o "${CONVOLUTION_DW_STRIPE_SPV}"
    DEPENDS src/ops/convolution_dw_stripe.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_DW_STRIPE_INDEX64_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dw_stripe_index64_spv.inc")
vkdnn_shader("${CONVOLUTION_DW_STRIPE_INDEX64_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_INDEX64=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dw_stripe.comp" -o "${CONVOLUTION_DW_STRIPE_INDEX64_SPV}"
    DEPENDS src/ops/convolution_dw_stripe.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_FORWARD_GROUP4_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_forward_group4_spv.inc")
vkdnn_shader("${CONVOLUTION_FORWARD_GROUP4_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_forward_group4.comp" -o "${CONVOLUTION_FORWARD_GROUP4_SPV}"
    DEPENDS src/ops/convolution_forward_group4.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_FORWARD_GROUP4_INDEX64_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_forward_group4_index64_spv.inc")
vkdnn_shader("${CONVOLUTION_FORWARD_GROUP4_INDEX64_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_INDEX64=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_forward_group4.comp" -o "${CONVOLUTION_FORWARD_GROUP4_INDEX64_SPV}"
    DEPENDS src/ops/convolution_forward_group4.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_DX_WIDE_WINDOW_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dx_wide_window_spv.inc")
vkdnn_shader("${CONVOLUTION_DX_WIDE_WINDOW_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DWIDE_DX_TILE -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_forward_window.comp" -o "${CONVOLUTION_DX_WIDE_WINDOW_SPV}"
    DEPENDS src/ops/convolution_forward_window.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_DX_WIDE_WINDOW_INDEX64_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dx_wide_window_index64_spv.inc")
vkdnn_shader("${CONVOLUTION_DX_WIDE_WINDOW_INDEX64_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DWIDE_DX_TILE -DVKDNN_INDEX64=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_forward_window.comp" -o "${CONVOLUTION_DX_WIDE_WINDOW_INDEX64_SPV}"
    DEPENDS src/ops/convolution_forward_window.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_FORWARD_WINDOW_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_forward_window_spv.inc")
vkdnn_shader("${CONVOLUTION_FORWARD_WINDOW_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_forward_window.comp" -o "${CONVOLUTION_FORWARD_WINDOW_SPV}"
    DEPENDS src/ops/convolution_forward_window.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_FORWARD_WINDOW_INDEX64_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_forward_window_index64_spv.inc")
vkdnn_shader("${CONVOLUTION_FORWARD_WINDOW_INDEX64_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_INDEX64=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_forward_window.comp" -o "${CONVOLUTION_FORWARD_WINDOW_INDEX64_SPV}"
    DEPENDS src/ops/convolution_forward_window.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_DX_NARROW_PAIR_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dx_narrow_pair_spv.inc")
vkdnn_shader("${CONVOLUTION_DX_NARROW_PAIR_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dx_narrow_pair.comp" -o "${CONVOLUTION_DX_NARROW_PAIR_SPV}"
    DEPENDS src/ops/convolution_dx_narrow_pair.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_DX_NARROW_PAIR_INDEX64_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dx_narrow_pair_index64_spv.inc")
vkdnn_shader("${CONVOLUTION_DX_NARROW_PAIR_INDEX64_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_INDEX64=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dx_narrow_pair.comp" -o "${CONVOLUTION_DX_NARROW_PAIR_INDEX64_SPV}"
    DEPENDS src/ops/convolution_dx_narrow_pair.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_DX_PHASE_QUAD_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dx_phase_quad_spv.inc")
vkdnn_shader("${CONVOLUTION_DX_PHASE_QUAD_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dx_phase_quad.comp" -o "${CONVOLUTION_DX_PHASE_QUAD_SPV}"
    DEPENDS src/ops/convolution_dx_phase_quad.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_DX_PHASE_QUAD_INDEX64_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dx_phase_quad_index64_spv.inc")
vkdnn_shader("${CONVOLUTION_DX_PHASE_QUAD_INDEX64_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_INDEX64=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dx_phase_quad.comp" -o "${CONVOLUTION_DX_PHASE_QUAD_INDEX64_SPV}"
    DEPENDS src/ops/convolution_dx_phase_quad.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_DX_PHASE_PAIR_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dx_phase_pair_spv.inc")
vkdnn_shader("${CONVOLUTION_DX_PHASE_PAIR_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dx_phase_pair.comp" -o "${CONVOLUTION_DX_PHASE_PAIR_SPV}"
    DEPENDS src/ops/convolution_dx_phase_pair.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_DX_PHASE_PAIR_INDEX64_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dx_phase_pair_index64_spv.inc")
vkdnn_shader("${CONVOLUTION_DX_PHASE_PAIR_INDEX64_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_INDEX64=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dx_phase_pair.comp" -o "${CONVOLUTION_DX_PHASE_PAIR_INDEX64_SPV}"
    DEPENDS src/ops/convolution_dx_phase_pair.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_SHALLOW_PAIR_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_shallow_pair_spv.inc")
vkdnn_shader("${CONVOLUTION_SHALLOW_PAIR_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_shallow_pair.comp" -o "${CONVOLUTION_SHALLOW_PAIR_SPV}"
    DEPENDS src/ops/convolution_shallow_pair.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_SHALLOW_PAIR_INDEX64_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_shallow_pair_index64_spv.inc")
vkdnn_shader("${CONVOLUTION_SHALLOW_PAIR_INDEX64_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_INDEX64=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_shallow_pair.comp" -o "${CONVOLUTION_SHALLOW_PAIR_INDEX64_SPV}"
    DEPENDS src/ops/convolution_shallow_pair.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_BATCH_PAIR_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_batch_pair_spv.inc")
vkdnn_shader("${CONVOLUTION_BATCH_PAIR_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_batch_pair.comp" -o "${CONVOLUTION_BATCH_PAIR_SPV}"
    DEPENDS src/ops/convolution_batch_pair.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_BATCH_PAIR_INDEX64_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_batch_pair_index64_spv.inc")
vkdnn_shader("${CONVOLUTION_BATCH_PAIR_INDEX64_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_INDEX64=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_batch_pair.comp" -o "${CONVOLUTION_BATCH_PAIR_INDEX64_SPV}"
    DEPENDS src/ops/convolution_batch_pair.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_HORIZONTAL_VECTOR_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_horizontal_vector_spv.inc")
vkdnn_shader("${CONVOLUTION_HORIZONTAL_VECTOR_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_horizontal_vector.comp" -o "${CONVOLUTION_HORIZONTAL_VECTOR_SPV}"
    DEPENDS src/ops/convolution_horizontal_vector.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_HORIZONTAL_VECTOR_INDEX64_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_horizontal_vector_index64_spv.inc")
vkdnn_shader("${CONVOLUTION_HORIZONTAL_VECTOR_INDEX64_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_INDEX64=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_horizontal_vector.comp" -o "${CONVOLUTION_HORIZONTAL_VECTOR_INDEX64_SPV}"
    DEPENDS src/ops/convolution_horizontal_vector.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_NARROW_WINOGRAD_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_narrow_winograd_spv.inc")
vkdnn_shader("${CONVOLUTION_NARROW_WINOGRAD_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_narrow_winograd.comp" -o "${CONVOLUTION_NARROW_WINOGRAD_SPV}"
    DEPENDS src/ops/convolution_narrow_winograd.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_NARROW_WINOGRAD_INDEX64_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_narrow_winograd_index64_spv.inc")
vkdnn_shader("${CONVOLUTION_NARROW_WINOGRAD_INDEX64_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_INDEX64=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_narrow_winograd.comp" -o "${CONVOLUTION_NARROW_WINOGRAD_INDEX64_SPV}"
    DEPENDS src/ops/convolution_narrow_winograd.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_SLIDING_ROWS_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_sliding_rows_spv.inc")
vkdnn_shader("${CONVOLUTION_SLIDING_ROWS_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_sliding_rows.comp" -o "${CONVOLUTION_SLIDING_ROWS_SPV}"
    DEPENDS src/ops/convolution_sliding_rows.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_SLIDING_ROWS_INDEX64_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_sliding_rows_index64_spv.inc")
vkdnn_shader("${CONVOLUTION_SLIDING_ROWS_INDEX64_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_INDEX64=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_sliding_rows.comp" -o "${CONVOLUTION_SLIDING_ROWS_INDEX64_SPV}"
    DEPENDS src/ops/convolution_sliding_rows.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_GROUP_PATCH_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_group_patch_spv.inc")
vkdnn_shader("${CONVOLUTION_GROUP_PATCH_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_group_patch.comp" -o "${CONVOLUTION_GROUP_PATCH_SPV}"
    DEPENDS src/ops/convolution_group_patch.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_GROUP_PATCH_INDEX64_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_group_patch_index64_spv.inc")
vkdnn_shader("${CONVOLUTION_GROUP_PATCH_INDEX64_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_INDEX64=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_group_patch.comp" -o "${CONVOLUTION_GROUP_PATCH_INDEX64_SPV}"
    DEPENDS src/ops/convolution_group_patch.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_GROUP_PAIR_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_group_pair_spv.inc")
vkdnn_shader("${CONVOLUTION_GROUP_PAIR_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_group_pair.comp" -o "${CONVOLUTION_GROUP_PAIR_SPV}"
    DEPENDS src/ops/convolution_group_pair.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_GROUP_PAIR_INDEX64_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_group_pair_index64_spv.inc")
vkdnn_shader("${CONVOLUTION_GROUP_PAIR_INDEX64_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_INDEX64=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_group_pair.comp" -o "${CONVOLUTION_GROUP_PAIR_INDEX64_SPV}"
    DEPENDS src/ops/convolution_group_pair.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_SHALLOW_PATCH_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_shallow_patch_spv.inc")
vkdnn_shader("${CONVOLUTION_SHALLOW_PATCH_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_shallow_patch.comp" -o "${CONVOLUTION_SHALLOW_PATCH_SPV}"
    DEPENDS src/ops/convolution_shallow_patch.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_SHALLOW_PATCH_INDEX64_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_shallow_patch_index64_spv.inc")
vkdnn_shader("${CONVOLUTION_SHALLOW_PATCH_INDEX64_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_INDEX64=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_shallow_patch.comp" -o "${CONVOLUTION_SHALLOW_PATCH_INDEX64_SPV}"
    DEPENDS src/ops/convolution_shallow_patch.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_HORIZONTAL_ROW_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_horizontal_row_spv.inc")
vkdnn_shader("${CONVOLUTION_HORIZONTAL_ROW_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_horizontal_row.comp" -o "${CONVOLUTION_HORIZONTAL_ROW_SPV}"
    DEPENDS src/ops/convolution_horizontal_row.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_HORIZONTAL_ROW_INDEX64_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_horizontal_row_index64_spv.inc")
vkdnn_shader("${CONVOLUTION_HORIZONTAL_ROW_INDEX64_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_INDEX64=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_horizontal_row.comp" -o "${CONVOLUTION_HORIZONTAL_ROW_INDEX64_SPV}"
    DEPENDS src/ops/convolution_horizontal_row.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_DX_STRIDE2_PHASE_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dx_stride2_phase_spv.inc")
vkdnn_shader("${CONVOLUTION_DX_STRIDE2_PHASE_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dx_stride2_phase.comp" -o "${CONVOLUTION_DX_STRIDE2_PHASE_SPV}"
    DEPENDS src/ops/convolution_dx_stride2_phase.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_DX_STRIDE2_PHASE_INDEX64_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dx_stride2_phase_index64_spv.inc")
vkdnn_shader("${CONVOLUTION_DX_STRIDE2_PHASE_INDEX64_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_INDEX64=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dx_stride2_phase.comp" -o "${CONVOLUTION_DX_STRIDE2_PHASE_INDEX64_SPV}"
    DEPENDS src/ops/convolution_dx_stride2_phase.comp cmake/vkdnn.cmake VERBATIM)
set(CONVOLUTION_WINOGRAD_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_winograd_spv.inc")
vkdnn_shader("${CONVOLUTION_WINOGRAD_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -DVKDNN_FORWARD_TILE=1 -DVKDNN_WINOGRAD_TILE=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution.comp" -o "${CONVOLUTION_WINOGRAD_SPV}"
    DEPENDS src/ops/convolution.comp VERBATIM)
set(CONVOLUTION_PRECOMP_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_precomp_spv.inc")
vkdnn_shader("${CONVOLUTION_PRECOMP_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -DVKDNN_FORWARD_TILE=1 -DVKDNN_PRECOMP=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution.comp" -o "${CONVOLUTION_PRECOMP_SPV}"
    DEPENDS src/ops/convolution.comp VERBATIM)
vkdnn_shader("${CONVOLUTION_DW_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dw.comp" -o "${CONVOLUTION_DW_SPV}"
    DEPENDS src/ops/convolution_dw.comp VERBATIM)
option(VKDNN_BUILD_STATIC "Build vkdnn as a static library instead of a shared library" OFF)
if(VKDNN_BUILD_STATIC)
    set(VKDNN_LIBRARY_TYPE STATIC)
else()
    set(VKDNN_LIBRARY_TYPE SHARED)
endif()
add_library(vkdnn ${VKDNN_LIBRARY_TYPE} src/core/vkdnn.cpp src/core/ctc_backend.cpp src/core/runtime.cpp src/core/convolution_routes_common.cpp src/core/pooling_routes.cpp src/core/pooling_dispatch.cpp src/core/softmax_routes.cpp src/core/softmax_dispatch.cpp src/core/activation_routes.cpp src/core/activation_dispatch.cpp src/core/normalization_routes.cpp src/core/normalization_dispatch.cpp src/core/absmax_backend.cpp
    src/core/convolution_dispatch_common.cpp
    src/core/convolution_panels.cpp
    src/core/convolution_projection.cpp
    src/core/convolution_panel_routes.cpp
    src/core/convolution_shader_routes.cpp
    src/core/convolution_scalar_panel.cpp
    src/core/convolution_transform_dispatch.cpp
    src/core/convolution_transform_routes.cpp
    src/core/convolution_scalar_routes.cpp
    src/core/convolution_execution.cpp
    src/core/convolution_candidate_core.cpp
    src/core/convolution_candidate_panels.cpp
    src/core/convolution_candidate_patch.cpp
    src/core/convolution_candidate_gradients.cpp
    src/core/convolution_candidate_partial.cpp
    src/core/convolution_candidate_transforms.cpp
    src/core/convolution_entry.cpp
    src/core/convolution_verify_routes.cpp
    src/core/convolution_dispatch_nvidia.cpp
    src/core/convolution_dispatch_amd.cpp
    src/core/convolution_dispatch_bf16.cpp
    src/core/gemm_dispatch_common.cpp
    src/core/gemm_dispatch_default.cpp
    src/core/gemm_shader_routes.cpp
    src/core/gemm_dispatch_nt.cpp
    src/core/gemm_dispatch_reduction.cpp
    src/core/gemm_dispatch_batch.cpp
    src/core/gemm_dispatch_amd.cpp
    src/core/gemm_dispatch_nvidia.cpp
    src/core/gemm_dispatch_bf16.cpp
    src/core/reduction_dispatch_bf16.cpp
    src/core/linear_dispatch.cpp
    src/core/linear_routes.cpp
    src/core/spatial_dispatch.cpp
    src/core/spatial_routes.cpp
    src/core/compute_dispatch_bf16.cpp
    src/core/compute_dispatch.cpp
    src/core/compute_routes.cpp
    src/core/basic_training_backend.cpp
    src/core/indexing_backend.cpp
    src/core/indexing_routes.cpp
    src/core/local_attention_backend.cpp
    src/core/matrix_data_loss_backend.cpp
    src/core/moe_backend.cpp
    src/core/roi_align_backend.cpp
    src/core/routing_embedding_backend.cpp
    src/core/training_backend.cpp
    src/core/training_routes.cpp
    src/core/training_steps_backend.cpp
    src/core/training_steps_routes.cpp
    src/core/gemm_routes_common.cpp src/core/gemm_routes_amd.cpp src/core/gemm_routes_nvidia.cpp src/core/convolution_routes_amd.cpp src/core/convolution_routes_nvidia.cpp src/ops/cnn_stubs.cpp src/ops/forward.cpp src/ops/gemm.cpp "${FORWARD_SPV}" "${GEMM_SPV}" "${CONVOLUTION_SPV}" "${CONVOLUTION_TILE_SPV}" "${CONVOLUTION_DW_SPV}" "${CONVOLUTION_STRIDE2_PROTO_SPV}" "${CONVOLUTION_STRIDE2_PROTO_INDEX64_SPV}" "" "" "" "" "" "" "" "" "" "" "" "" "" "" "" "" "" "" "" "" "" "" "${CONVOLUTION_STRIDE2_DENSE_SPV}" "${CONVOLUTION_STRIDE2_DENSE_INDEX64_SPV}" "${CONVOLUTION_STRIDE2_DENSE_SHORT_SPV}" "${CONVOLUTION_STRIDE2_DENSE_SHORT_INDEX64_SPV}" "${CONVOLUTION_STRIDE2_WINOGRAD_SPV}" "${CONVOLUTION_STRIDE2_WINOGRAD_INDEX64_SPV}" "" "" "" "" "${CONVOLUTION_DX_STRIDE2_PHASE_WIDE_SPV}" "${CONVOLUTION_DX_STRIDE2_PHASE_WIDE_INDEX64_SPV}" "${CONVOLUTION_DX_STRIDE2_PACKED_SPV}" "${CONVOLUTION_DX_STRIDE2_PACKED_INDEX64_SPV}" "${CONVOLUTION_DX_STRIDE2_PHASE_LONG_SPV}" "${CONVOLUTION_DX_STRIDE2_PHASE_LONG_INDEX64_SPV}" "${CONVOLUTION_DW_STRIDE2_DEPTHWISE_SPV}" "${CONVOLUTION_DW_DEPTHWISE3_SPV}" "${CONVOLUTION_FORWARD_GROUP4_SPV}" "${CONVOLUTION_DX_WIDE_WINDOW_SPV}" "${CONVOLUTION_DX_WIDE_WINDOW_INDEX64_SPV}" "${CONVOLUTION_HORIZONTAL_ROW_SPV}" "${CONVOLUTION_SHALLOW_PATCH_SPV}" "${CONVOLUTION_GROUP_PAIR_SPV}" "${CONVOLUTION_GROUP_PATCH_SPV}" "${CONVOLUTION_SLIDING_ROWS_SPV}" "${CONVOLUTION_NARROW_WINOGRAD_SPV}" "${CONVOLUTION_HORIZONTAL_VECTOR_SPV}" "${CONVOLUTION_BATCH_PAIR_SPV}" "${CONVOLUTION_SHALLOW_PAIR_SPV}" "${CONVOLUTION_DX_PHASE_PAIR_SPV}" "${CONVOLUTION_DX_PHASE_QUAD_SPV}" "${CONVOLUTION_DX_NARROW_PAIR_SPV}" "${CONVOLUTION_FORWARD_WINDOW_SPV}" "${CONVOLUTION_DW_HORIZONTAL_STRIP_SPV}" "${CONVOLUTION_DW_GROUP_PANEL_SPV}" "${CONVOLUTION_DW_PLANE_TILE_SPV}" "${CONVOLUTION_DW_SLIDING_ROWS_SPV}" "${CONVOLUTION_DW_WAVE_ROWS_SPV}" "${CONVOLUTION_DW_WAVE_ROWS_WIDE_SPV}" "${CONVOLUTION_DW_WAVE_ROWS_WIDE_INDEX64_SPV}" "${CONVOLUTION_DW_STRIPE_SPV}" "${CONVOLUTION_DW_STRIDE2_DEPTHWISE_INDEX64_SPV}" "${CONVOLUTION_DW_DEPTHWISE3_INDEX64_SPV}" "${CONVOLUTION_FORWARD_GROUP4_INDEX64_SPV}" "${CONVOLUTION_HORIZONTAL_ROW_INDEX64_SPV}" "${CONVOLUTION_SHALLOW_PATCH_INDEX64_SPV}" "${CONVOLUTION_GROUP_PAIR_INDEX64_SPV}" "${CONVOLUTION_GROUP_PATCH_INDEX64_SPV}" "${CONVOLUTION_SLIDING_ROWS_INDEX64_SPV}" "${CONVOLUTION_NARROW_WINOGRAD_INDEX64_SPV}" "${CONVOLUTION_HORIZONTAL_VECTOR_INDEX64_SPV}" "${CONVOLUTION_BATCH_PAIR_INDEX64_SPV}" "${CONVOLUTION_SHALLOW_PAIR_INDEX64_SPV}" "${CONVOLUTION_DX_PHASE_PAIR_INDEX64_SPV}" "${CONVOLUTION_DX_PHASE_QUAD_INDEX64_SPV}" "${CONVOLUTION_DX_NARROW_PAIR_INDEX64_SPV}" "${CONVOLUTION_FORWARD_WINDOW_INDEX64_SPV}" "${CONVOLUTION_DW_HORIZONTAL_STRIP_INDEX64_SPV}" "${CONVOLUTION_DW_GROUP_PANEL_INDEX64_SPV}" "${CONVOLUTION_DW_PLANE_TILE_INDEX64_SPV}" "${CONVOLUTION_DW_SLIDING_ROWS_INDEX64_SPV}" "${CONVOLUTION_DW_WAVE_ROWS_INDEX64_SPV}" "${CONVOLUTION_DW_STRIPE_INDEX64_SPV}" "${CONVOLUTION_DX_STRIDE2_PHASE_SPV}" "${CONVOLUTION_DX_STRIDE2_PHASE_INDEX64_SPV}" "" "" "" "" "${BACKWARD_SPV}")
set(RMS_BACKWARD_DX_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/rms_backward_dx_spv.inc")
vkdnn_shader("${RMS_BACKWARD_DX_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/rms_backward_dx.comp" -o "${RMS_BACKWARD_DX_SPV}"
    DEPENDS src/ops/rms_backward_dx.comp VERBATIM)
set(CONVOLUTION_STRIDE2_PACKED_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_stride2_dense_packed_spv.inc")
vkdnn_shader("${CONVOLUTION_STRIDE2_PACKED_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_SHORT_PANEL=1 -DVKDNN_PACK_FILTER=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_stride2_dense.comp" -o "${CONVOLUTION_STRIDE2_PACKED_SPV}"
    DEPENDS src/ops/convolution_stride2_dense.comp cmake/vkdnn.cmake VERBATIM)
target_sources(vkdnn PRIVATE "${CONVOLUTION_STRIDE2_PACKED_SPV}")
target_sources(vkdnn PRIVATE "${RMS_SPV}" "${RMS_BACKWARD_DX_SPV}")
set(ACTIVATION_EXTENDED_BACKWARD_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/activation_extended_backward_spv.inc")
vkdnn_shader("${ACTIVATION_EXTENDED_BACKWARD_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/activation_extended_backward.comp" -o "${ACTIVATION_EXTENDED_BACKWARD_SPV}"
    DEPENDS src/ops/activation_extended_backward.comp src/ops/gelu.glsl VERBATIM)
target_sources(vkdnn PRIVATE "${ACTIVATION_EXTENDED_BACKWARD_SPV}")
set(ACTIVATION_EXTENDED_BACKWARD_PAIR_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/activation_extended_backward_pair_spv.inc")
vkdnn_shader("${ACTIVATION_EXTENDED_BACKWARD_PAIR_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DACTIVATION_BACKWARD_PAIR -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/activation_extended_backward.comp" -o "${ACTIVATION_EXTENDED_BACKWARD_PAIR_SPV}"
    DEPENDS src/ops/activation_extended_backward.comp src/ops/gelu.glsl VERBATIM)
target_sources(vkdnn PRIVATE "${ACTIVATION_EXTENDED_BACKWARD_PAIR_SPV}")
set(ACTIVATION_EXTENDED_BACKWARD_WIDE_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/activation_extended_backward_wide_spv.inc")
vkdnn_shader("${ACTIVATION_EXTENDED_BACKWARD_WIDE_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DACTIVATION_BACKWARD_PAIR -DACTIVATION_BACKWARD_WIDE -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/activation_extended_backward.comp" -o "${ACTIVATION_EXTENDED_BACKWARD_WIDE_SPV}"
    DEPENDS src/ops/activation_extended_backward.comp src/ops/gelu.glsl VERBATIM)
target_sources(vkdnn PRIVATE "${ACTIVATION_EXTENDED_BACKWARD_WIDE_SPV}")
set(ACTIVATION_EXTENDED_FORWARD_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/activation_extended_forward_spv.inc")
vkdnn_shader("${ACTIVATION_EXTENDED_FORWARD_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/activation_extended_forward.comp" -o "${ACTIVATION_EXTENDED_FORWARD_SPV}"
    DEPENDS src/ops/activation_extended_forward.comp src/ops/gelu.glsl VERBATIM)
target_sources(vkdnn PRIVATE "${ACTIVATION_EXTENDED_FORWARD_SPV}")
set(POOL_PAIR_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/pool_pair_spv.inc")
vkdnn_shader("${POOL_PAIR_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/pool_pair.comp" -o "${POOL_PAIR_SPV}"
    DEPENDS src/ops/pool_pair.comp VERBATIM)
target_sources(vkdnn PRIVATE "${POOL_PAIR_SPV}")
foreach(module gemm_bf16 gemm_bf16_cooperative gemm_narrow_output_tn gemm_short_reduction_nt gemm_narrow_output_nn gemm_skinny gemm_batched_nt_row_pair gemm_batched_nn_row_pair gemm_batched_tn_row_pair gemm_batched_tn_vec2_load gemm_batched_tn_vec2_epilogue)
    set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/${module}_spv.inc")
    vkdnn_shader("${output}" COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/${module}.comp" -o "${output}" DEPENDS "src/ops/${module}.comp" VERBATIM)
    target_sources(vkdnn PRIVATE "${output}")
endforeach()
foreach(depth 32 64 128)
    set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_bf16_workgroup_k${depth}_spv.inc")
    vkdnn_shader("${output}"
        COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.3 -O -DVKDNN_K_TILE=${depth} -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_bf16_workgroup.comp" -o "${output}"
        DEPENDS src/ops/gemm_bf16_workgroup.comp VERBATIM)
    target_sources(vkdnn PRIVATE "${output}")
endforeach()
set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_bf16_workgroup_static_nn_spv.inc")
vkdnn_shader("${output}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.3 -O -DVKDNN_K_TILE=128 -DVKDNN_BF16_STATIC_NN -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_bf16_workgroup.comp" -o "${output}"
    DEPENDS src/ops/gemm_bf16_workgroup.comp VERBATIM)
target_sources(vkdnn PRIVATE "${output}")
set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_bf16_workgroup_bias_spv.inc")
vkdnn_shader("${output}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.3 -O -DVKDNN_K_TILE=64 -DVKDNN_BF16_STATIC_NN -DVKDNN_BF16_BIAS -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_bf16_workgroup.comp" -o "${output}"
    DEPENDS src/ops/gemm_bf16_workgroup.comp VERBATIM)
target_sources(vkdnn PRIVATE "${output}")
set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_bf16_workgroup_bias_wide_spv.inc")
vkdnn_shader("${output}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.3 -O -DVKDNN_K_TILE=64 -DVKDNN_BF16_STATIC_NN -DVKDNN_BF16_BIAS -DVKDNN_BF16_SINGLE_MATRIX -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_bf16_workgroup.comp" -o "${output}"
    DEPENDS src/ops/gemm_bf16_workgroup.comp VERBATIM)
target_sources(vkdnn PRIVATE "${output}")
set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_bf16_workgroup_bias_compact_spv.inc")
vkdnn_shader("${output}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.3 -O -DVKDNN_K_TILE=64 -DVKDNN_BF16_COMPACT_TILE -DVKDNN_BF16_STATIC_NN -DVKDNN_BF16_BIAS -DVKDNN_BF16_SINGLE_MATRIX -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_bf16_workgroup.comp" -o "${output}"
    DEPENDS src/ops/gemm_bf16_workgroup.comp VERBATIM)
target_sources(vkdnn PRIVATE "${output}")
set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_merge_bias_spv.inc")
vkdnn_shader("${output}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.3 -O -DVKDNN_BF16_BIAS -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_merge.comp" -o "${output}"
    DEPENDS src/ops/gemm_merge.comp VERBATIM)
target_sources(vkdnn PRIVATE "${output}")
set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_bf16_workgroup_full_tile_spv.inc")
vkdnn_shader("${output}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.3 -O -DVKDNN_K_TILE=64 -DVKDNN_BF16_FULL_TILE_UNDEFINED_CLAMP -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_bf16_workgroup.comp" -o "${output}"
    DEPENDS src/ops/gemm_bf16_workgroup.comp VERBATIM)
target_sources(vkdnn PRIVATE "${output}")
set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_bf16_workgroup_column_panel_spv.inc")
vkdnn_shader("${output}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.3 -O -DVKDNN_K_TILE=32 -DVKDNN_BF16_STATIC_NN -DVKDNN_BF16_COLUMN_PANEL -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_bf16_workgroup.comp" -o "${output}"
    DEPENDS src/ops/gemm_bf16_workgroup.comp VERBATIM)
target_sources(vkdnn PRIVATE "${output}")
set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_bf16_workgroup_single_nn_spv.inc")
vkdnn_shader("${output}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.3 -O -DVKDNN_K_TILE=32 -DVKDNN_BF16_STATIC_NN -DVKDNN_BF16_SINGLE_MATRIX -DVKDNN_BF16_FULL_TILE_UNDEFINED_CLAMP -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_bf16_workgroup.comp" -o "${output}"
    DEPENDS src/ops/gemm_bf16_workgroup.comp VERBATIM)
target_sources(vkdnn PRIVATE "${output}")
set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_bf16_warp_spv.inc")
vkdnn_shader("${output}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.3 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_bf16_warp.comp" -o "${output}"
    DEPENDS src/ops/gemm_bf16_warp.comp VERBATIM)
target_sources(vkdnn PRIVATE "${output}")
set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_bf16_block_spv.inc")
vkdnn_shader("${output}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.3 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_bf16_block.comp" -o "${output}"
    DEPENDS src/ops/gemm_bf16_block.comp VERBATIM)
target_sources(vkdnn PRIVATE "${output}")
set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_bf16_block_bias_spv.inc")
vkdnn_shader("${output}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.3 -O -DVKDNN_BF16_BIAS -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_bf16_block.comp" -o "${output}"
    DEPENDS src/ops/gemm_bf16_block.comp VERBATIM)
target_sources(vkdnn PRIVATE "${output}")
set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_bf16_workgroup_tail_spv.inc")
vkdnn_shader("${output}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.3 -O -DVKDNN_K_TILE=32 -DVKDNN_BF16_COMPACT_TILE -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_bf16_workgroup.comp" -o "${output}"
    DEPENDS src/ops/gemm_bf16_workgroup.comp VERBATIM)
target_sources(vkdnn PRIVATE "${output}")
set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_bf16_workgroup_rect_spv.inc")
vkdnn_shader("${output}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.3 -O -DVKDNN_K_TILE=64 -DVKDNN_BF16_RECTANGULAR_TILE -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_bf16_workgroup.comp" -o "${output}"
    DEPENDS src/ops/gemm_bf16_workgroup.comp VERBATIM)
target_sources(vkdnn PRIVATE "${output}")
set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_bf16_workgroup_compact_nn_spv.inc")
vkdnn_shader("${output}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.3 -O -DVKDNN_K_TILE=32 -DVKDNN_BF16_COMPACT_TILE -DVKDNN_BF16_STATIC_NN -DVKDNN_BF16_SINGLE_MATRIX -DVKDNN_BF16_FULL_TILE_UNDEFINED_CLAMP -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_bf16_workgroup.comp" -o "${output}"
    DEPENDS src/ops/gemm_bf16_workgroup.comp VERBATIM)
target_sources(vkdnn PRIVATE "${output}")
set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_bf16_workgroup_compact_wide_nn_spv.inc")
vkdnn_shader("${output}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.3 -O -DVKDNN_K_TILE=64 -DVKDNN_BF16_COMPACT_TILE -DVKDNN_BF16_STATIC_NN -DVKDNN_BF16_SINGLE_MATRIX -DVKDNN_BF16_FULL_TILE_UNDEFINED_CLAMP -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_bf16_workgroup.comp" -o "${output}"
    DEPENDS src/ops/gemm_bf16_workgroup.comp VERBATIM)
target_sources(vkdnn PRIVATE "${output}")
set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_bf16_workgroup_edge_nn_spv.inc")
vkdnn_shader("${output}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.3 -O -DVKDNN_BF16_COMPACT_TILE -DVKDNN_K_TILE=64 -DVKDNN_BF16_STATIC_NN -DVKDNN_BF16_SINGLE_MATRIX -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_bf16_workgroup.comp" -o "${output}"
    DEPENDS src/ops/gemm_bf16_workgroup.comp VERBATIM)
target_sources(vkdnn PRIVATE "${output}")
set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_bf16_workgroup_single_nt_spv.inc")
vkdnn_shader("${output}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.3 -O -DVKDNN_K_TILE=64 -DVKDNN_BF16_STATIC_NT -DVKDNN_BF16_SINGLE_MATRIX -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_bf16_workgroup.comp" -o "${output}"
    DEPENDS src/ops/gemm_bf16_workgroup.comp VERBATIM)
target_sources(vkdnn PRIVATE "${output}")
set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_bf16_workgroup_single_tn_spv.inc")
vkdnn_shader("${output}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.3 -O -DVKDNN_K_TILE=64 -DVKDNN_BF16_STATIC_TN -DVKDNN_BF16_SINGLE_MATRIX -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_bf16_workgroup.comp" -o "${output}"
    DEPENDS src/ops/gemm_bf16_workgroup.comp VERBATIM)
target_sources(vkdnn PRIVATE "${output}")
set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_bf16_workgroup_single_wide_nn_spv.inc")
vkdnn_shader("${output}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.3 -O -DVKDNN_K_TILE=64 -DVKDNN_BF16_STATIC_NN -DVKDNN_BF16_SINGLE_MATRIX -DVKDNN_BF16_FULL_TILE_UNDEFINED_CLAMP -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_bf16_workgroup.comp" -o "${output}"
    DEPENDS src/ops/gemm_bf16_workgroup.comp VERBATIM)
target_sources(vkdnn PRIVATE "${output}")
set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_bf16_workgroup_rect_nn_spv.inc")
vkdnn_shader("${output}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.3 -O -DVKDNN_K_TILE=128 -DVKDNN_BF16_RECTANGULAR_TILE -DVKDNN_BF16_STATIC_NN -DVKDNN_BF16_SINGLE_MATRIX -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_bf16_workgroup.comp" -o "${output}"
    DEPENDS src/ops/gemm_bf16_workgroup.comp VERBATIM)
target_sources(vkdnn PRIVATE "${output}")
set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_bf16_workgroup_short_panel_spv.inc")
vkdnn_shader("${output}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.3 -O -DVKDNN_K_TILE=64 -DVKDNN_BF16_SHORT_PANEL -DVKDNN_BF16_FULL_TILE_UNDEFINED_CLAMP -DVKDNN_BF16_STATIC_NN -DVKDNN_BF16_SINGLE_MATRIX -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_bf16_workgroup.comp" -o "${output}"
    DEPENDS src/ops/gemm_bf16_workgroup.comp VERBATIM)
target_sources(vkdnn PRIVATE "${output}")
set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_bf16_workgroup_static_nt_spv.inc")
vkdnn_shader("${output}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.3 -O -DVKDNN_K_TILE=64 -DVKDNN_BF16_STATIC_NT -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_bf16_workgroup.comp" -o "${output}"
    DEPENDS src/ops/gemm_bf16_workgroup.comp VERBATIM)
target_sources(vkdnn PRIVATE "${output}")
set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_bf16_workgroup_split_nn_spv.inc")
vkdnn_shader("${output}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.3 -O -DVKDNN_K_TILE=64 -DVKDNN_BF16_STATIC_NN -DVKDNN_BF16_SINGLE_MATRIX -DVKDNN_BF16_SPLIT_NN -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_bf16_workgroup.comp" -o "${output}"
    DEPENDS src/ops/gemm_bf16_workgroup.comp VERBATIM)
target_sources(vkdnn PRIVATE "${output}")
set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_bf16_workgroup_shallow_nt_spv.inc")
vkdnn_shader("${output}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.3 -O -DVKDNN_K_TILE=32 -DVKDNN_BF16_STATIC_NT -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_bf16_workgroup.comp" -o "${output}"
    DEPENDS src/ops/gemm_bf16_workgroup.comp VERBATIM)
target_sources(vkdnn PRIVATE "${output}")
set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_bf16_workgroup_column_nt_spv.inc")
vkdnn_shader("${output}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.3 -O -DVKDNN_K_TILE=32 -DVKDNN_BF16_STATIC_NT -DVKDNN_BF16_WIDE_COLUMNS -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_bf16_workgroup.comp" -o "${output}"
    DEPENDS src/ops/gemm_bf16_workgroup.comp VERBATIM)
target_sources(vkdnn PRIVATE "${output}")
set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_bf16_workgroup_static_tn_spv.inc")
vkdnn_shader("${output}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.3 -O -DVKDNN_K_TILE=32 -DVKDNN_BF16_STATIC_TN -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_bf16_workgroup.comp" -o "${output}"
    DEPENDS src/ops/gemm_bf16_workgroup.comp VERBATIM)
target_sources(vkdnn PRIVATE "${output}")
set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_bf16_workgroup_large_tile_spv.inc")
vkdnn_shader("${output}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.3 -O -DVKDNN_K_TILE=32 -DVKDNN_BF16_LARGE_TILE -DVKDNN_BF16_FULL_TILE_UNDEFINED_CLAMP -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_bf16_workgroup.comp" -o "${output}"
    DEPENDS src/ops/gemm_bf16_workgroup.comp VERBATIM)
target_sources(vkdnn PRIVATE "${output}")
set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_bf16_workgroup_full_panel_spv.inc")
vkdnn_shader("${output}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.3 -O -DVKDNN_K_TILE=32 -DVKDNN_BF16_LARGE_TILE -DVKDNN_BF16_SINGLE_MATRIX -DVKDNN_BF16_STATIC_NN -DVKDNN_BF16_FULL_TILE_UNDEFINED_CLAMP -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_bf16_workgroup.comp" -o "${output}"
    DEPENDS src/ops/gemm_bf16_workgroup.comp VERBATIM)
target_sources(vkdnn PRIVATE "${output}")
set(SPATIAL_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/spatial_spv.inc")
vkdnn_shader("${SPATIAL_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/spatial.comp" -o "${SPATIAL_SPV}"
    DEPENDS src/ops/spatial.comp VERBATIM)
target_sources(vkdnn PRIVATE "${SPATIAL_SPV}")
set(CTC_LOSS_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/ctc_loss_spv.inc")
vkdnn_shader("${CTC_LOSS_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/ctc_loss.comp" -o "${CTC_LOSS_SPV}"
    DEPENDS src/ops/ctc_loss.comp VERBATIM)
target_sources(vkdnn PRIVATE "${CTC_LOSS_SPV}")
set(PRELU_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/prelu_spv.inc")
vkdnn_shader("${PRELU_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/prelu.comp" -o "${PRELU_SPV}"
    DEPENDS src/ops/prelu.comp VERBATIM)
target_sources(vkdnn PRIVATE "${PRELU_SPV}")
set(GEMM_BATCH_PANEL_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_batch_panel_spv.inc")
vkdnn_shader("${GEMM_BATCH_PANEL_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_batch_panel.comp" -o "${GEMM_BATCH_PANEL_SPV}"
    DEPENDS src/ops/gemm_batch_panel.comp VERBATIM)
target_sources(vkdnn PRIVATE "${GEMM_BATCH_PANEL_SPV}")
set(FLOW_WARP_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/flow_warp_spv.inc")
vkdnn_shader("${FLOW_WARP_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/flow_warp.comp" -o "${FLOW_WARP_SPV}"
    DEPENDS src/ops/flow_warp.comp VERBATIM)
target_sources(vkdnn PRIVATE "${FLOW_WARP_SPV}")
set(FLOW_WARP_ATOMIC_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/flow_warp_atomic_spv.inc")
vkdnn_shader("${FLOW_WARP_ATOMIC_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DWARP_NATIVE_ATOMIC -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/flow_warp.comp" -o "${FLOW_WARP_ATOMIC_SPV}"
    DEPENDS src/ops/flow_warp.comp VERBATIM)
target_sources(vkdnn PRIVATE "${FLOW_WARP_ATOMIC_SPV}")
target_include_directories(vkdnn PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_sources(vkdnn PRIVATE src/ops/convolution_query.cpp)
target_sources(vkdnn PRIVATE "${GEMM_TN_SPV}" "${GEMM_BATCH_SPV}")
foreach(rows 32 64)
    set(panel "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_split_panel_${rows}_spv.inc")
    vkdnn_shader("${panel}"
        COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DTILE_ROWS=${rows} -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_split_panel.comp" -o "${panel}"
        DEPENDS src/ops/gemm_split_panel.comp VERBATIM)
    target_sources(vkdnn PRIVATE "${panel}")
endforeach()
foreach(rows 32 64)
    set(panel "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_split_vector_${rows}_spv.inc")
    vkdnn_shader("${panel}"
        COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVECTOR_A -DTILE_ROWS=${rows} -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_split_panel.comp" -o "${panel}"
        DEPENDS src/ops/gemm_split_panel.comp VERBATIM)
    target_sources(vkdnn PRIVATE "${panel}")
endforeach()
set(wide_panel "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_split_wide_spv.inc")
vkdnn_shader("${wide_panel}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DTILE_ROWS=32 -DTILE_COLS=128 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_split_panel.comp" -o "${wide_panel}"
    DEPENDS src/ops/gemm_split_panel.comp VERBATIM)
target_sources(vkdnn PRIVATE "${wide_panel}")
set(tall_panel "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_split_tall_spv.inc")
vkdnn_shader("${tall_panel}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_split_tall.comp" -o "${tall_panel}"
    DEPENDS src/ops/gemm_split_tall.comp VERBATIM)
target_sources(vkdnn PRIVATE "${tall_panel}")
set(tall_tn_panel "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_split_tall_tn_spv.inc")
vkdnn_shader("${tall_tn_panel}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DTRANSPOSE_A -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_split_tall.comp" -o "${tall_tn_panel}"
    DEPENDS src/ops/gemm_split_tall.comp VERBATIM)
target_sources(vkdnn PRIVATE "${tall_tn_panel}")
set(tall_vector_panel "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_split_tall_vector_spv.inc")
vkdnn_shader("${tall_vector_panel}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVECTOR_A -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_split_tall.comp" -o "${tall_vector_panel}"
    DEPENDS src/ops/gemm_split_tall.comp VERBATIM)
target_sources(vkdnn PRIVATE "${tall_vector_panel}")
set(tall_tail_panel "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_split_tall_tail_spv.inc")
vkdnn_shader("${tall_tail_panel}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVECTOR_A -DCOLUMNS=56 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_split_tall.comp" -o "${tall_tail_panel}"
    DEPENDS src/ops/gemm_split_tall.comp VERBATIM)
target_sources(vkdnn PRIVATE "${tall_tail_panel}")
foreach(STAGE split merge split_nn split_small split_rect)
    set(SPLIT_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_${STAGE}_spv.inc")
    vkdnn_shader("${SPLIT_SPV}"
        COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_${STAGE}.comp" -o "${SPLIT_SPV}"
        DEPENDS "src/ops/gemm_${STAGE}.comp" VERBATIM)
    target_sources(vkdnn PRIVATE "${SPLIT_SPV}")
endforeach()
target_sources(vkdnn PRIVATE "${CONVOLUTION_PRECOMP_SPV}")
target_sources(vkdnn PRIVATE "${CONVOLUTION_WINOGRAD_SPV}")
set(CONVOLUTION_FWD_LOCAL_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_fwd_local_spv.inc")
vkdnn_shader("${CONVOLUTION_FWD_LOCAL_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -DVKDNN_FORWARD_TILE=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/dx-classified.comp" -o "${CONVOLUTION_FWD_LOCAL_SPV}"
    DEPENDS src/ops/dx-classified.comp VERBATIM)
target_sources(vkdnn PRIVATE "${CONVOLUTION_FWD_LOCAL_SPV}")
set(CONVOLUTION_DX_LOCAL_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dx_local_spv.inc")
vkdnn_shader("${CONVOLUTION_DX_LOCAL_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -DVKDNN_DX_LOCAL=1 -DVKDNN_FORWARD_TILE=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/dx-classified.comp" -o "${CONVOLUTION_DX_LOCAL_SPV}"
    DEPENDS src/ops/dx-classified.comp VERBATIM)
target_sources(vkdnn PRIVATE "${CONVOLUTION_DX_LOCAL_SPV}")
option(VKDNN_HXGD_F43 "Enable capability-gated backward-data F(4,3)" ON)
find_program(VKDNN_SPIRV_DIS NAMES spirv-dis HINTS "${VKDNN_VULKAN_BIN}" REQUIRED)
find_program(VKDNN_SPIRV_AS NAMES spirv-as HINTS "${VKDNN_VULKAN_BIN}" REQUIRED)
find_program(VKDNN_SPIRV_VAL NAMES spirv-val HINTS "${VKDNN_VULKAN_BIN}" REQUIRED)
if(VKDNN_HXGD_F43)
    target_compile_definitions(vkdnn PRIVATE VKDNN_HXGD_F43)
endif()
# Keep the unmasked tile free of tail checks even before driver specialization.
foreach(variant tail k16 plain reuse packed direct)
    set(tile_source src/ops/gemm_nn_register_tile.comp)
    if(variant STREQUAL "reuse" OR variant STREQUAL "packed" OR variant STREQUAL "direct")
        set(tile_source src/ops/gemm_nn_block.comp)
    endif()
    set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_nn_${variant}_spv.inc")
    vkdnn_shader("${output}"
        COMMAND "${CMAKE_COMMAND}" -DGLSLC=${VKDNN_GLSLC} -DNN_TILE=${variant}
            -DSPIRV_DIS=${VKDNN_SPIRV_DIS} -DSPIRV_AS=${VKDNN_SPIRV_AS} -DSPIRV_VAL=${VKDNN_SPIRV_VAL}
            -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/${tile_source} -DOUTPUT=${output}
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/vkdnn.cmake"
        DEPENDS "${tile_source}" cmake/vkdnn.cmake VERBATIM)
    target_sources(vkdnn PRIVATE "${output}")
endforeach()
# The short filter transform shares the existing tiled product and fold.
foreach(stage transform product fold)
    set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/winograd_filter_${stage}_f23_spv.inc")
    set(source "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/winograd_filter_${stage}.comp")
    vkdnn_shader("${output}"
        COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DVKDNN_FILTER_F23=1 -mfmt=c "${source}" -o "${output}"
        DEPENDS "${source}" VERBATIM)
    target_sources(vkdnn PRIVATE "${output}")
endforeach()
foreach(module loss_mean stride_pair_image stride_pair_filter stride_pair_tail narrow_image narrow_flat narrow_fused narrow_pairs narrow_phase narrow_phase_columns convolution_stride_band narrow_grouped narrow_grouped_slim narrow_grouped_sampled narrow_triplets narrow_packed narrow_interleaved narrow_wide_phases narrow_column_triplets narrow_phase_triplets narrow_aligned_pairs narrow_sampled narrow_stream_filter narrow_extended narrow_filter winograd_image winograd_filter_transform winograd_filter_product winograd_filter_fold linear_row_tail linear_prefetch gemm_nt_prefetch linear_vector linear_forward linear_weight point_scalar point_plane_vector vertical_patch stride3_rows stride3_small_input group_plane group_filter_strip gemm_patch_tile pool_plane_reduce depthwise_plane layer_rows layer_gradient_strip layer_subgroup layer_warp convolution_rgb_seven convolution_stride_forward_panel  convolution_stride_forward_block convolution_stride_forward_packed convolution_stride_forward_rgb convolution_crop_rgb convolution_dx_crop_rgb convolution_dx_stride2_grouped   convolution_dx_lattice convolution_dx_stride_ordered_phase convolution_dx_phase_strip convolution_dx_patch_fold convolution_dx_stride_compact_phase convolution_dx_stride_weight_panel convolution_dx_stride_packed_phase convolution_dx_rgb_window convolution_spatial_panel convolution_patch_panel convolution_dw_patch_small convolution_patch_small convolution_bias_rows convolution_dx_stride_rgb convolution_bias_chunk convolution_bias_merge pool_backward_wide bias_column_reduce activation_sine_step activation_unary_vector batch_channel_strips pool_max_overlap pool_window pool_gradient_tile pool_gradient_plane layout_matrix_tile layout_transpose concat_channels concat_many channel_elementwise softmax_long_row softmax_strips reverse_pool_backward_pair convolution_dw_stride_direct_wide convolution_dw_stride_slim convolution_dw_stride_rgb_panel convolution_dw_stride_packed_merge convolution_dw_row_aligned convolution_dw_stride_channel_vector convolution_dw_stride_vector_partial convolution_dw_stride_tap_merge convolution_dw_stride_transpose_merge gemm_batch_tail gemm_batch_strip gemm_batch_nt_tail gemm_tn_register_tile gemm_tn_stripe gemm_tn_double_buffer linear_double_buffer gemm_nt_double_buffer convolution_dense_pack convolution_short_dx convolution_five_fused convolution_sampled_tile convolution_point_dot convolution_shallow_strip depthwise_large convolution_three_transform convolution_five_transform convolution_dilated_group_dx gemm_tn_square_panel gemm_nn_register_tile gemm_nn_vector_panel gemm_nn_square_panel gemm_nn_row_panel gemm_nn_short_row_panel gemm_nn_short_row_panel_address gemm_nn_short_row_panel_address_bias gemm_scalar_panel gemm_split_narrow gemm_edge_panel gemm_split_edge gemm_nn_column_panel gemm_nn_tall_column_panel gemm_nt_register_tile gemm_nt_shallow_panel gemm_nt_row_panel gemm_nt_wide_panel gemm_nt_square_panel gemm_nt_column_panel gemm_nt_split_panel gemm_nt_split_tall gemm_nt_column_merge gemm_nt_compact_panel)
    set(merge_input "")
    if(module STREQUAL "convolution_five_transform" OR module STREQUAL "convolution_five_fused")
        set(merge_input src/ops/convolution_five_transform.glsl)
    elseif(module STREQUAL "narrow_flat" OR module STREQUAL "narrow_grouped" OR module STREQUAL "narrow_grouped_slim" OR module STREQUAL "narrow_grouped_sampled" OR module STREQUAL "narrow_triplets" OR module STREQUAL "narrow_packed" OR module STREQUAL "narrow_wide_phases" OR module STREQUAL "narrow_aligned_pairs" OR module STREQUAL "narrow_phase_triplets" OR module STREQUAL "narrow_column_triplets" OR module STREQUAL "narrow_interleaved" OR module STREQUAL "narrow_sampled" OR module STREQUAL "narrow_phase" OR module STREQUAL "narrow_phase_columns" OR module STREQUAL "narrow_pairs" OR module STREQUAL "narrow_fused" OR module STREQUAL "narrow_stream_filter" OR module STREQUAL "narrow_extended")
        set(merge_input src/ops/narrow_fused.glsl)
    elseif(module STREQUAL "convolution_dw_stride_packed_merge" OR module STREQUAL "convolution_dw_stride_tap_merge")
        set(merge_input src/ops/convolution_dw_merge.glsl)
    elseif(module STREQUAL "gemm_nn_short_row_panel" OR module STREQUAL "gemm_nn_short_row_panel_address" OR module STREQUAL "gemm_nn_short_row_panel_address_bias")
        set(merge_input src/ops/gemm_nn_short_row_panel.glsl)
    elseif(module STREQUAL "gemm_nt_split_panel" OR module STREQUAL "gemm_nt_split_tall")
        set(merge_input src/ops/gemm_nt_split.glsl)
    endif()
    set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/${module}_spv.inc")
    vkdnn_shader("${output}"
        COMMAND "${CMAKE_COMMAND}" -DGLSLC=${VKDNN_GLSLC}
            -DSPIRV_DIS=${VKDNN_SPIRV_DIS} -DSPIRV_AS=${VKDNN_SPIRV_AS} -DSPIRV_VAL=${VKDNN_SPIRV_VAL}
            -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/src/ops/${module}.comp -DOUTPUT=${output}
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/vkdnn.cmake"
        DEPENDS "src/ops/${module}.comp" ${merge_input} cmake/vkdnn.cmake VERBATIM)
    target_sources(vkdnn PRIVATE "${output}")
endforeach()
foreach(module convolution_dw_winograd_fused convolution_dw_paired convolution_dw_pad_paired convolution_dw_winograd_fused_paired dx_f43 dx_f43_weights pad_local pad_local_register pad_local_register_vec2 convolution_direct_tiled convolution_dw_row_reduce convolution_dx_split_channels)
    set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/${module}_spv.inc")
    if(module MATCHES "^dx_f43")
        set(weights OFF)
        if(module STREQUAL "dx_f43_weights")
            set(weights ON)
        endif()
        vkdnn_shader("${output}"
            COMMAND "${CMAKE_COMMAND}" -DGLSLC=${VKDNN_GLSLC}
                -DSPIRV_DIS=${VKDNN_SPIRV_DIS} -DSPIRV_AS=${VKDNN_SPIRV_AS} -DSPIRV_VAL=${VKDNN_SPIRV_VAL}
                -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/src/ops/dx-f43.comp -DOUTPUT=${output} -DWEIGHTS=${weights}
                -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/vkdnn.cmake"
            DEPENDS src/ops/dx-f43.comp cmake/vkdnn.cmake VERBATIM)
    else()
        set(flags --target-env=vulkan1.2)
        set(source "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/${module}.comp")
        if(module MATCHES "dw" OR module MATCHES "^pad_" OR module STREQUAL "convolution_direct_tiled" OR module STREQUAL "convolution_dx_split_channels")
            list(APPEND flags -O)
        else()
            list(APPEND flags -DVKDNN_FORWARD_TILE=1)
        endif()
        vkdnn_shader("${output}"
            COMMAND "${VKDNN_GLSLC}" ${flags} -mfmt=c "${source}" -o "${output}"
            DEPENDS "${source}" VERBATIM)
    endif()
    target_sources(vkdnn PRIVATE "${output}")
endforeach()
set(CONVOLUTION_IMPLICIT_BACKWARD_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_implicit_backward_spv.inc")
vkdnn_shader("${CONVOLUTION_IMPLICIT_BACKWARD_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_implicit_backward.comp" -o "${CONVOLUTION_IMPLICIT_BACKWARD_SPV}"
    DEPENDS src/ops/convolution_implicit_backward.comp VERBATIM)
target_sources(vkdnn PRIVATE "${CONVOLUTION_IMPLICIT_BACKWARD_SPV}")
set(CONVOLUTION_DW_COMPONENT_BLOCK_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dw_component_block_spv.inc")
vkdnn_shader("${CONVOLUTION_DW_COMPONENT_BLOCK_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dw_component_block.comp" -o "${CONVOLUTION_DW_COMPONENT_BLOCK_SPV}"
    DEPENDS src/ops/convolution_dw_component_block.comp VERBATIM)
target_sources(vkdnn PRIVATE "${CONVOLUTION_DW_COMPONENT_BLOCK_SPV}")
set(CONVOLUTION_DW_FOLD_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dw_fold_spv.inc")
vkdnn_shader("${CONVOLUTION_DW_FOLD_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dw_fold.comp" -o "${CONVOLUTION_DW_FOLD_SPV}"
    DEPENDS src/ops/convolution_dw_fold.comp VERBATIM)
target_sources(vkdnn PRIVATE "${CONVOLUTION_DW_FOLD_SPV}")
set(CONVOLUTION_DW_PRODUCT_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dw_product_spv.inc")
vkdnn_shader("${CONVOLUTION_DW_PRODUCT_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dw_product.comp" -o "${CONVOLUTION_DW_PRODUCT_SPV}"
    DEPENDS src/ops/convolution_dw_product.comp VERBATIM)
target_sources(vkdnn PRIVATE "${CONVOLUTION_DW_PRODUCT_SPV}")
set(CONVOLUTION_DW_RGB_WINDOW_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dw_rgb_window_spv.inc")
vkdnn_shader("${CONVOLUTION_DW_RGB_WINDOW_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dw_rgb_window.comp" -o "${CONVOLUTION_DW_RGB_WINDOW_SPV}"
    DEPENDS src/ops/convolution_dw_rgb_window.comp VERBATIM)
target_sources(vkdnn PRIVATE "${CONVOLUTION_DW_RGB_WINDOW_SPV}")
set(CONVOLUTION_POINT_DW_SUBGROUP_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_point_dw_subgroup_spv.inc")
vkdnn_shader("${CONVOLUTION_POINT_DW_SUBGROUP_SPV}"
    COMMAND "${CMAKE_COMMAND}" -DGLSLC=${VKDNN_GLSLC}
        -DSPIRV_DIS=${VKDNN_SPIRV_DIS} -DSPIRV_AS=${VKDNN_SPIRV_AS} -DSPIRV_VAL=${VKDNN_SPIRV_VAL}
        -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_point_dw_subgroup.comp -DOUTPUT=${CONVOLUTION_POINT_DW_SUBGROUP_SPV}
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/vkdnn.cmake"
    DEPENDS src/ops/convolution_point_dw_subgroup.comp cmake/vkdnn.cmake VERBATIM)
target_sources(vkdnn PRIVATE "${CONVOLUTION_POINT_DW_SUBGROUP_SPV}")
set(CONVOLUTION_POINT_PANEL_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_point_panel_spv.inc")
vkdnn_shader("${CONVOLUTION_POINT_PANEL_SPV}"
    COMMAND "${CMAKE_COMMAND}" -DGLSLC=${VKDNN_GLSLC}
        -DSPIRV_DIS=${VKDNN_SPIRV_DIS} -DSPIRV_AS=${VKDNN_SPIRV_AS} -DSPIRV_VAL=${VKDNN_SPIRV_VAL}
        -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_point_panel.comp -DOUTPUT=${CONVOLUTION_POINT_PANEL_SPV}
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/vkdnn.cmake"
    DEPENDS src/ops/convolution_point_panel.comp cmake/vkdnn.cmake VERBATIM)
target_sources(vkdnn PRIVATE "${CONVOLUTION_POINT_PANEL_SPV}")
set(CONVOLUTION_POINT_DX_TRANSPOSE_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_point_dx_transpose_spv.inc")
vkdnn_shader("${CONVOLUTION_POINT_DX_TRANSPOSE_SPV}"
    COMMAND "${CMAKE_COMMAND}" -DGLSLC=${VKDNN_GLSLC}
        -DSPIRV_DIS=${VKDNN_SPIRV_DIS} -DSPIRV_AS=${VKDNN_SPIRV_AS} -DSPIRV_VAL=${VKDNN_SPIRV_VAL}
        -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_point_dx_transpose.comp -DOUTPUT=${CONVOLUTION_POINT_DX_TRANSPOSE_SPV}
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/vkdnn.cmake"
    DEPENDS src/ops/convolution_point_dx_transpose.comp cmake/vkdnn.cmake VERBATIM)
target_sources(vkdnn PRIVATE "${CONVOLUTION_POINT_DX_TRANSPOSE_SPV}")
set(CONVOLUTION_POINT_WIDE_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_point_wide_spv.inc")
vkdnn_shader("${CONVOLUTION_POINT_WIDE_SPV}"
    COMMAND "${CMAKE_COMMAND}" -DGLSLC=${VKDNN_GLSLC}
        -DSPIRV_DIS=${VKDNN_SPIRV_DIS} -DSPIRV_AS=${VKDNN_SPIRV_AS} -DSPIRV_VAL=${VKDNN_SPIRV_VAL}
        -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_point_wide.comp -DOUTPUT=${CONVOLUTION_POINT_WIDE_SPV}
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/vkdnn.cmake"
    DEPENDS src/ops/convolution_point_wide.comp cmake/vkdnn.cmake VERBATIM)
target_sources(vkdnn PRIVATE "${CONVOLUTION_POINT_WIDE_SPV}")
foreach(kind batch batch_filter)
    set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_point_${kind}_spv.inc")
    set(point_filter OFF)
    if(kind STREQUAL "batch_filter")
        set(point_filter ON)
    endif()
    vkdnn_shader("${output}"
        COMMAND "${CMAKE_COMMAND}" "-DGLSLC=${VKDNN_GLSLC}" "-DSPIRV_DIS=${VKDNN_SPIRV_DIS}" "-DSPIRV_AS=${VKDNN_SPIRV_AS}" "-DSPIRV_VAL=${VKDNN_SPIRV_VAL}"
            "-DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_point_batch.comp" "-DOUTPUT=${output}" "-DPOINT_FILTER=${point_filter}" -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/vkdnn.cmake"
        DEPENDS src/ops/convolution_point_batch.comp cmake/vkdnn.cmake VERBATIM)
    target_sources(vkdnn PRIVATE "${output}")
endforeach()
set(CONVOLUTION_DW_FUSED_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dw_fused_spv.inc")
vkdnn_shader("${CONVOLUTION_DW_FUSED_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dw_fused.comp" -o "${CONVOLUTION_DW_FUSED_SPV}"
    DEPENDS src/ops/convolution_dw_fused.comp VERBATIM)
target_sources(vkdnn PRIVATE "${CONVOLUTION_DW_FUSED_SPV}")
set(CONVOLUTION_DW_SHUFFLE_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dw_shuffle_spv.inc")
set(CONVOLUTION_FIRST_DW_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_first_dw_spv.inc")
vkdnn_shader("${CONVOLUTION_FIRST_DW_SPV}"
    COMMAND "${CMAKE_COMMAND}" -DGLSLC=${VKDNN_GLSLC}
        -DSPIRV_DIS=${VKDNN_SPIRV_DIS} -DSPIRV_AS=${VKDNN_SPIRV_AS} -DSPIRV_VAL=${VKDNN_SPIRV_VAL}
        -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_first_dw.comp -DOUTPUT=${CONVOLUTION_FIRST_DW_SPV}
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/vkdnn.cmake"
    DEPENDS src/ops/convolution_first_dw.comp cmake/vkdnn.cmake VERBATIM)
target_sources(vkdnn PRIVATE "${CONVOLUTION_FIRST_DW_SPV}")
set(CONVOLUTION_FIRST_FWD_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_first_fwd_spv.inc")
vkdnn_shader("${CONVOLUTION_FIRST_FWD_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_first_fwd.comp" -o "${CONVOLUTION_FIRST_FWD_SPV}"
    DEPENDS src/ops/convolution_first_fwd.comp VERBATIM)
target_sources(vkdnn PRIVATE "${CONVOLUTION_FIRST_FWD_SPV}")
set(CONVOLUTION_STRIDE2_WINOGRAD_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_stride2_winograd_spv.inc")
vkdnn_shader("${CONVOLUTION_STRIDE2_WINOGRAD_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_stride2_winograd.comp" -o "${CONVOLUTION_STRIDE2_WINOGRAD_SPV}"
    DEPENDS src/ops/convolution_stride2_winograd.comp VERBATIM)
target_sources(vkdnn PRIVATE "${CONVOLUTION_STRIDE2_WINOGRAD_SPV}")
vkdnn_shader("${CONVOLUTION_DW_SHUFFLE_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dw_shuffle.comp" -o "${CONVOLUTION_DW_SHUFFLE_SPV}"
    DEPENDS src/ops/convolution_dw_shuffle.comp VERBATIM)
target_sources(vkdnn PRIVATE "${CONVOLUTION_DW_SHUFFLE_SPV}")
set(CONVOLUTION_FFT_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_fft_spv.inc")
vkdnn_shader("${CONVOLUTION_FFT_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_fft.comp" -o "${CONVOLUTION_FFT_SPV}"
    DEPENDS src/ops/convolution_fft.comp VERBATIM)
target_sources(vkdnn PRIVATE "${CONVOLUTION_FFT_SPV}")
foreach(vector ON OFF)
    set(variant subgroup)
    if(NOT vector)
        set(variant scalar)
    endif()
    foreach(direction forward backward)
        set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/softmax_${variant}_${direction}_spv.inc")
        vkdnn_shader("${output}"
            COMMAND "${CMAKE_COMMAND}" -DGLSLC=${VKDNN_GLSLC}
                -DSPIRV_DIS=${VKDNN_SPIRV_DIS} -DSPIRV_AS=${VKDNN_SPIRV_AS} -DSPIRV_VAL=${VKDNN_SPIRV_VAL}
                -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/src/ops/softmax_subgroup.comp -DOUTPUT=${output}
                -DSOFTMAX_DIRECTION=${direction} -DSOFTMAX_VECTOR=${vector}
                -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/vkdnn.cmake"
            DEPENDS src/ops/softmax_subgroup.comp cmake/vkdnn.cmake VERBATIM)
        target_sources(vkdnn PRIVATE "${output}")
    endforeach()
endforeach()
target_sources(vkdnn PRIVATE src/ops/helpers.cpp)
if(VKDNN_BUILD_STATIC)
    target_compile_definitions(vkdnn PUBLIC VKDNN_STATIC)
else()
    target_compile_definitions(vkdnn PRIVATE VKDNN_BUILDING_LIBRARY)
endif()
option(VKDNN_WINDOW_TIMING "Enable isolated low-density GPU timing diagnostics" OFF)
if(VKDNN_WINDOW_TIMING)
    target_compile_definitions(vkdnn PRIVATE VKDNN_WINDOW_TIMING)
endif()
option(VKDNN_TUNING_LOG "Log individual kernel candidates and selections" OFF)
if(VKDNN_TUNING_LOG)
    target_compile_definitions(vkdnn PRIVATE VKDNN_TUNING_LOG)
endif()
option(VKDNN_VERIFY_AUTOTUNE "Reject convolution candidates that fail numerical validation during first selection" OFF)
if(VKDNN_VERIFY_AUTOTUNE)
    target_compile_definitions(vkdnn PRIVATE VKDNN_VERIFY_AUTOTUNE)
endif()
target_link_libraries(vkdnn PRIVATE Vulkan::Vulkan)
include(GNUInstallDirs)
target_include_directories(vkdnn PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
target_compile_features(vkdnn PRIVATE cxx_std_17)
set_target_properties(vkdnn PROPERTIES CXX_EXTENSIONS OFF)

option(VKDNN_TRAINING_CUDNN_BENCH "Build the isolated RTX training primitive benchmark against cuDNN" OFF)
if(VKDNN_TRAINING_CUDNN_BENCH)
    if(NOT WIN32 OR NOT VKDNN_WINDOW_TIMING)
        message(FATAL_ERROR "VKDNN_TRAINING_CUDNN_BENCH requires Windows (adapter LUIDs) and VKDNN_WINDOW_TIMING")
    endif()
    find_package(CUDAToolkit 13.2 REQUIRED)
    set(VKDNN_BENCH_CUDNN_ROOT "${CUDAToolkit_LIBRARY_ROOT}" CACHE PATH "cuDNN SDK root for the RTX benchmark")
    find_path(VKDNN_BENCH_CUDNN_INCLUDE cudnn.h HINTS "${VKDNN_BENCH_CUDNN_ROOT}/include" ${CUDAToolkit_INCLUDE_DIRS} REQUIRED)
    find_library(VKDNN_BENCH_CUDNN_LIBRARY NAMES cudnn cudnn64_9
        HINTS "${VKDNN_BENCH_CUDNN_ROOT}/lib/x64" "${VKDNN_BENCH_CUDNN_ROOT}/lib" "${CUDAToolkit_LIBRARY_DIR}" REQUIRED)
    set(VKDNN_BENCH_CCCC_LIBRARY "" CACHE FILEPATH "Optional CCCC Release cccc-cuda static library with cuda_set_current_stream")
    add_executable(vkdnn_training_primitives_bench tests/training_primitives_bench.cpp)
    target_compile_features(vkdnn_training_primitives_bench PRIVATE cxx_std_17)
    target_compile_definitions(vkdnn_training_primitives_bench PRIVATE VKDNN_WINDOW_TIMING)
    target_include_directories(vkdnn_training_primitives_bench SYSTEM PRIVATE "${VKDNN_BENCH_CUDNN_INCLUDE}")
    target_link_libraries(vkdnn_training_primitives_bench PRIVATE vkdnn "${VKDNN_BENCH_CUDNN_LIBRARY}")
    if(VKDNN_BENCH_CCCC_LIBRARY)
        target_compile_definitions(vkdnn_training_primitives_bench PRIVATE VKDNN_BENCH_CCCC)
        target_link_libraries(vkdnn_training_primitives_bench PRIVATE "${VKDNN_BENCH_CCCC_LIBRARY}")
    endif()
    target_link_libraries(vkdnn_training_primitives_bench PRIVATE CUDA::cudart)
    set_target_properties(vkdnn_training_primitives_bench PROPERTIES CXX_EXTENSIONS OFF)
endif()

include(CTest)
include(cmake/vkdnn.cmake)
set(moe_spv "${CMAKE_CURRENT_BINARY_DIR}/generated/moe_spv.inc")
vkdnn_shader("${moe_spv}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/moe.comp" -o "${moe_spv}"
    DEPENDS src/ops/moe.comp src/ops/moe_layout.inc VERBATIM)
target_sources(vkdnn PRIVATE "${moe_spv}")
if(BUILD_TESTING)
    add_executable(vkdnn_moe_test tests/moe_test.cpp)
    target_link_libraries(vkdnn_moe_test PRIVATE vkdnn)
    add_test(NAME vkdnn_moe COMMAND vkdnn_moe_test)
    set_tests_properties(vkdnn_moe PROPERTIES RUN_SERIAL TRUE)
endif()
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()

install(TARGETS vkdnn)
install(FILES include/vkdnn/vkdnn.h DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/vkdnn")

# Localized MSVC include scanning may miss the generated SPIR-V headers.
# Each shader rule emits the normal and wide-index headers together.
if(MSVC AND CMAKE_GENERATOR MATCHES "Ninja")
    get_target_property(vkdnn_sources vkdnn SOURCES)
    foreach(source IN LISTS vkdnn_sources)
        if(NOT source MATCHES "[.]cpp$")
            continue()
        endif()
        get_filename_component(source_path "${source}" ABSOLUTE)
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source_path}")
        file(STRINGS "${source_path}" shader_includes REGEX "^ *#include .*_spv[.]inc")
        foreach(line IN LISTS shader_includes)
            string(REGEX MATCH "[A-Za-z0-9_]+_spv[.]inc" header "${line}")
            set_property(SOURCE "${source}" APPEND PROPERTY OBJECT_DEPENDS
                "${CMAKE_CURRENT_BINARY_DIR}/generated/${header}")
        endforeach()
    endforeach()
endif()
