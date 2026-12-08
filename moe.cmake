# Include from the root after add_library(vkdnn ...) and include(CTest).
set(moe_spv "${CMAKE_CURRENT_BINARY_DIR}/generated/moe_spv.inc")
add_custom_command(OUTPUT "${moe_spv}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/generated"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/moe.comp" -o "${moe_spv}"
    DEPENDS src/ops/moe.comp src/ops/moe_layout.inc VERBATIM)
target_sources(vkdnn PRIVATE "${moe_spv}")
if(BUILD_TESTING)
    add_executable(vkdnn_moe_test tests/moe_test.cpp)
    target_link_libraries(vkdnn_moe_test PRIVATE vkdnn)
    add_test(NAME vkdnn_moe COMMAND vkdnn_moe_test)
    set_tests_properties(vkdnn_moe PROPERTIES RUN_SERIAL TRUE)
endif()
