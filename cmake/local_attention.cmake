set(local_attention_spv "${CMAKE_CURRENT_BINARY_DIR}/generated/local_attention_spv.inc")
add_custom_command(OUTPUT "${local_attention_spv}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/generated"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/local_attention.comp" -o "${local_attention_spv}"
    DEPENDS src/ops/local_attention.comp VERBATIM)
target_sources(vkdnn PRIVATE "${local_attention_spv}")
if(BUILD_TESTING)
    add_executable(vkdnn_local_attention_test tests/local_attention_test.cpp)
    target_link_libraries(vkdnn_local_attention_test PRIVATE vkdnn)
    target_compile_features(vkdnn_local_attention_test PRIVATE cxx_std_17)
    add_test(NAME vkdnn.local_attention COMMAND vkdnn_local_attention_test)
    set_tests_properties(vkdnn.local_attention PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
endif()
