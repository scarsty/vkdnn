cmake_minimum_required(VERSION 3.20)
project(vkdnn VERSION 0.1.0 LANGUAGES C CXX)

if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

find_package(Vulkan REQUIRED)
get_filename_component(VKDNN_VULKAN_BIN "${Vulkan_GLSLC_EXECUTABLE}" DIRECTORY)
find_program(VKDNN_GLSLC NAMES glslc HINTS "$ENV{VULKAN_SDK}/Bin" "${VKDNN_VULKAN_BIN}" REQUIRED)
set(FORWARD_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/forward_spv.inc")
add_custom_command(OUTPUT "${FORWARD_SPV}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/generated"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/forward.comp" -o "${FORWARD_SPV}"
    DEPENDS src/ops/forward.comp VERBATIM)

set(GEMM_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_spv.inc")
set(GEMM_TN_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_tn_spv.inc")
add_custom_command(OUTPUT "${GEMM_TN_SPV}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/generated"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_tn.comp" -o "${GEMM_TN_SPV}"
    DEPENDS src/ops/gemm_tn.comp VERBATIM)
set(BACKWARD_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/backward_spv.inc")
add_custom_command(OUTPUT "${BACKWARD_SPV}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/generated"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/backward.comp" -o "${BACKWARD_SPV}"
    DEPENDS src/ops/backward.comp VERBATIM)
add_custom_command(OUTPUT "${GEMM_SPV}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/generated"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm.comp" -o "${GEMM_SPV}"
    DEPENDS src/ops/gemm.comp VERBATIM)
set(CONVOLUTION_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_spv.inc")
add_custom_command(OUTPUT "${CONVOLUTION_SPV}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/generated"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution.comp" -o "${CONVOLUTION_SPV}"
    DEPENDS src/ops/convolution.comp VERBATIM)
set(CONVOLUTION_TILE_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_tile_spv.inc")
add_custom_command(OUTPUT "${CONVOLUTION_TILE_SPV}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/generated"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -DVKDNN_FORWARD_TILE=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution.comp" -o "${CONVOLUTION_TILE_SPV}"
    DEPENDS src/ops/convolution.comp VERBATIM)
set(CONVOLUTION_DW_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dw_spv.inc")
set(CONVOLUTION_WINOGRAD_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_winograd_spv.inc")
add_custom_command(OUTPUT "${CONVOLUTION_WINOGRAD_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -DVKDNN_FORWARD_TILE=1 -DVKDNN_WINOGRAD_TILE=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution.comp" -o "${CONVOLUTION_WINOGRAD_SPV}"
    DEPENDS src/ops/convolution.comp VERBATIM)
set(CONVOLUTION_PRECOMP_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_precomp_spv.inc")
add_custom_command(OUTPUT "${CONVOLUTION_PRECOMP_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -DVKDNN_FORWARD_TILE=1 -DVKDNN_PRECOMP=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution.comp" -o "${CONVOLUTION_PRECOMP_SPV}"
    DEPENDS src/ops/convolution.comp VERBATIM)
add_custom_command(OUTPUT "${CONVOLUTION_DW_SPV}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/generated"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dw.comp" -o "${CONVOLUTION_DW_SPV}"
    DEPENDS src/ops/convolution_dw.comp VERBATIM)
add_library(vkdnn SHARED src/core/vkdnn.cpp src/core/runtime.cpp src/ops/cnn_stubs.cpp src/ops/forward.cpp src/ops/gemm.cpp "${FORWARD_SPV}" "${GEMM_SPV}" "${CONVOLUTION_SPV}" "${CONVOLUTION_TILE_SPV}" "${CONVOLUTION_DW_SPV}" "${BACKWARD_SPV}")
target_include_directories(vkdnn PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_sources(vkdnn PRIVATE src/ops/convolution_query.cpp)
target_sources(vkdnn PRIVATE "${GEMM_TN_SPV}")
foreach(STAGE split merge split_nn)
    set(SPLIT_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/gemm_${STAGE}_spv.inc")
    add_custom_command(OUTPUT "${SPLIT_SPV}"
        COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/gemm_${STAGE}.comp" -o "${SPLIT_SPV}"
        DEPENDS "src/ops/gemm_${STAGE}.comp" VERBATIM)
    target_sources(vkdnn PRIVATE "${SPLIT_SPV}")
endforeach()
target_sources(vkdnn PRIVATE "${CONVOLUTION_PRECOMP_SPV}")
target_sources(vkdnn PRIVATE "${CONVOLUTION_WINOGRAD_SPV}")
set(CONVOLUTION_FWD_LOCAL_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_fwd_local_spv.inc")
add_custom_command(OUTPUT "${CONVOLUTION_FWD_LOCAL_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_fwd_local.comp" -o "${CONVOLUTION_FWD_LOCAL_SPV}"
    DEPENDS src/ops/convolution_fwd_local.comp VERBATIM)
target_sources(vkdnn PRIVATE "${CONVOLUTION_FWD_LOCAL_SPV}")
set(CONVOLUTION_DX_LOCAL_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dx_local_spv.inc")
add_custom_command(OUTPUT "${CONVOLUTION_DX_LOCAL_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -DVKDNN_DX_LOCAL=1 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_fwd_local.comp" -o "${CONVOLUTION_DX_LOCAL_SPV}"
    DEPENDS src/ops/convolution_fwd_local.comp VERBATIM)
target_sources(vkdnn PRIVATE "${CONVOLUTION_DX_LOCAL_SPV}")
set(CONVOLUTION_IMPLICIT_BACKWARD_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_implicit_backward_spv.inc")
add_custom_command(OUTPUT "${CONVOLUTION_IMPLICIT_BACKWARD_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_implicit_backward.comp" -o "${CONVOLUTION_IMPLICIT_BACKWARD_SPV}"
    DEPENDS src/ops/convolution_implicit_backward.comp VERBATIM)
target_sources(vkdnn PRIVATE "${CONVOLUTION_IMPLICIT_BACKWARD_SPV}")
set(CONVOLUTION_DW_FUSED_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dw_fused_spv.inc")
add_custom_command(OUTPUT "${CONVOLUTION_DW_FUSED_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dw_fused.comp" -o "${CONVOLUTION_DW_FUSED_SPV}"
    DEPENDS src/ops/convolution_dw_fused.comp VERBATIM)
target_sources(vkdnn PRIVATE "${CONVOLUTION_DW_FUSED_SPV}")
set(CONVOLUTION_DW_SHUFFLE_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_dw_shuffle_spv.inc")
add_custom_command(OUTPUT "${CONVOLUTION_DW_SHUFFLE_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_dw_shuffle.comp" -o "${CONVOLUTION_DW_SHUFFLE_SPV}"
    DEPENDS src/ops/convolution_dw_shuffle.comp VERBATIM)
target_sources(vkdnn PRIVATE "${CONVOLUTION_DW_SHUFFLE_SPV}")
set(CONVOLUTION_FFT_SPV "${CMAKE_CURRENT_BINARY_DIR}/generated/convolution_fft_spv.inc")
add_custom_command(OUTPUT "${CONVOLUTION_FFT_SPV}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convolution_fft.comp" -o "${CONVOLUTION_FFT_SPV}"
    DEPENDS src/ops/convolution_fft.comp VERBATIM)
target_sources(vkdnn PRIVATE "${CONVOLUTION_FFT_SPV}")
target_sources(vkdnn PRIVATE src/ops/helpers.cpp)
target_compile_definitions(vkdnn PRIVATE VKDNN_BUILDING_LIBRARY)
option(VKDNN_WINDOW_TIMING "Enable isolated low-density GPU timing diagnostics" OFF)
if(VKDNN_WINDOW_TIMING)
    target_compile_definitions(vkdnn PRIVATE VKDNN_WINDOW_TIMING)
endif()
target_link_libraries(vkdnn PRIVATE Vulkan::Vulkan)
target_include_directories(vkdnn PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(vkdnn PRIVATE cxx_std_17)
set_target_properties(vkdnn PROPERTIES CXX_EXTENSIONS OFF)

include(CTest)
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
