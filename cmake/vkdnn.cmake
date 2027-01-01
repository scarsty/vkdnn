# Also invoked in script mode by the shader build rules.
if(CMAKE_SCRIPT_MODE_FILE)
    foreach(tool GLSLC SPIRV_DIS SPIRV_AS SPIRV_VAL)
        if(NOT DEFINED ${tool})
            message(FATAL_ERROR "Missing shader tool: ${tool}")
        endif()
    endforeach()
    set(flags --target-env=vulkan1.2 -O)
    if(VKDNN_INDEX64)
        list(APPEND flags -DVKDNN_INDEX64)
    endif()
    if(NN_TILE)
        string(TOUPPER "${NN_TILE}" variant)
        list(APPEND flags "-DNN_${variant}")
    endif()
    if(POINT_FILTER)
        list(APPEND flags -DPOINT_FILTER=1)
    endif()
    if(CROSS_ENTROPY_ALIGNED)
        list(APPEND flags -DCROSS_ENTROPY_ALIGNED)
    endif()
    if(CROSS_ENTROPY_BINARY)
        list(APPEND flags -DCROSS_ENTROPY_BINARY)
    endif()
    if(WEIGHTS)
        list(APPEND flags -DDX_F43_WEIGHTS=1)
    endif()
    if(SOFTMAX_DIRECTION STREQUAL "backward")
        list(APPEND flags -DSOFTMAX_BACKWARD)
    endif()
    if(SOFTMAX_VECTOR)
        list(APPEND flags -DSOFTMAX_VECTOR)
    endif()
    execute_process(COMMAND "${GLSLC}" ${flags} "${SOURCE}" -o "${OUTPUT}.raw.spv" COMMAND_ERROR_IS_FATAL ANY)
    execute_process(COMMAND "${SPIRV_DIS}" "${OUTPUT}.raw.spv" -o "${OUTPUT}.raw.asm" COMMAND_ERROR_IS_FATAL ANY)
    file(READ "${OUTPUT}.raw.asm" assembly)
    string(REGEX MATCHALL "%[0-9]+ = OpF(Mul|Add|Sub) " operations "${assembly}")
    set(decorations "")
    foreach(operation IN LISTS operations)
        string(REGEX MATCH "%[0-9]+" id "${operation}")
        if(NOT assembly MATCHES "OpDecorate ${id} NoContraction[\r\n]")
            string(APPEND decorations "               OpDecorate ${id} NoContraction\n")
        endif()
    endforeach()
    string(FIND "${assembly}" "               OpDecorate" position)
    if(position LESS 0)
        message(FATAL_ERROR "No SPIR-V annotation section")
    endif()
    string(SUBSTRING "${assembly}" 0 ${position} prefix)
    string(SUBSTRING "${assembly}" ${position} -1 suffix)
    set(assembly "${prefix}${decorations}${suffix}")
    string(REPLACE "OpCapability Shader" "OpCapability SignedZeroInfNanPreserve\n               OpCapability Shader" assembly "${assembly}")
    string(REGEX REPLACE "(OpExecutionMode (%[0-9]+) LocalSize [^\r\n]+)" "\\1\n               OpExecutionMode \\2 SignedZeroInfNanPreserve 32" assembly "${assembly}")
    file(WRITE "${OUTPUT}.asm" "${assembly}")
    execute_process(COMMAND "${SPIRV_AS}" --preserve-numeric-ids --target-env spv1.5 "${OUTPUT}.asm" -o "${OUTPUT}.spv" COMMAND_ERROR_IS_FATAL ANY)
    execute_process(COMMAND "${SPIRV_VAL}" --target-env vulkan1.2 "${OUTPUT}.spv" COMMAND_ERROR_IS_FATAL ANY)
    file(READ "${OUTPUT}.spv" bytes HEX)
    string(REGEX REPLACE "([0-9a-f][0-9a-f])([0-9a-f][0-9a-f])([0-9a-f][0-9a-f])([0-9a-f][0-9a-f])" "0x\\4\\3\\2\\1," words "${bytes}")
    file(WRITE "${OUTPUT}" "{${words}}")
    return()
endif()

# Basic training
foreach(module basic_training basic_training_pair)
    set(flags)
    if(module STREQUAL "basic_training_pair")
        list(APPEND flags -DBASIC_TRAINING_PAIR)
    endif()
    set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/${module}_spv.inc")
    vkdnn_shader("${output}"
        COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O ${flags} -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/basic_training.comp" -o "${output}"
        DEPENDS src/ops/basic_training.comp VERBATIM)
    target_sources(vkdnn PRIVATE "${output}")
endforeach()

foreach(kind l1 kl reparam rmsprop)
    string(TOUPPER "${kind}" op)
    set(source src/ops/basic_training_vec4.comp)
    set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/basic_training_${kind}_vec4_spv.inc")
    vkdnn_shader("${output}"
        COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DBASIC_TRAINING_${op} -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/${source}" -o "${output}"
        DEPENDS "${source}" VERBATIM)
    target_sources(vkdnn PRIVATE "${output}")
endforeach()

# Absmax
set(absmax_spv "${CMAKE_CURRENT_BINARY_DIR}/generated/absmax_spv.inc")
vkdnn_shader("${absmax_spv}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/absmax.comp" -o "${absmax_spv}"
    DEPENDS src/ops/absmax.comp VERBATIM)
target_sources(vkdnn PRIVATE "${absmax_spv}")
if(BUILD_TESTING)
    add_executable(vkdnn_absmax_test tests/absmax_test.cpp)
    target_link_libraries(vkdnn_absmax_test PRIVATE vkdnn)
    target_compile_features(vkdnn_absmax_test PRIVATE cxx_std_17)
    add_test(NAME vkdnn.absmax COMMAND vkdnn_absmax_test)
    set_tests_properties(vkdnn.absmax PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
endif()

# Training steps
set(block_selection_spv "${CMAKE_CURRENT_BINARY_DIR}/generated/block_selection_spv.inc")
vkdnn_shader("${block_selection_spv}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -DSELECT_SUBGROUP -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/training_steps.comp" -o "${block_selection_spv}"
    DEPENDS src/ops/training_steps.comp VERBATIM)
target_sources(vkdnn PRIVATE "${block_selection_spv}")
set(expert_linear_spv "${CMAKE_CURRENT_BINARY_DIR}/generated/expert_linear_spv.inc")
vkdnn_shader("${expert_linear_spv}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/expert_linear.comp" -o "${expert_linear_spv}"
    DEPENDS src/ops/expert_linear.comp VERBATIM)
target_sources(vkdnn PRIVATE "${expert_linear_spv}")
set(expert_joint_spv "${CMAKE_CURRENT_BINARY_DIR}/generated/expert_joint_spv.inc")
vkdnn_shader("${expert_joint_spv}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DEXPERT_JOINT -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/expert_linear.comp" -o "${expert_joint_spv}"
    DEPENDS src/ops/expert_linear.comp VERBATIM)
target_sources(vkdnn PRIVATE "${expert_joint_spv}")
set(tiled_attention_spv "${CMAKE_CURRENT_BINARY_DIR}/generated/tiled_attention_spv.inc")
vkdnn_shader("${tiled_attention_spv}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/tiled_attention.comp" -o "${tiled_attention_spv}"
    DEPENDS src/ops/tiled_attention.comp src/ops/attention_options.glsl VERBATIM)
target_sources(vkdnn PRIVATE "${tiled_attention_spv}")
set(streaming_attention_spv "${CMAKE_CURRENT_BINARY_DIR}/generated/streaming_attention_spv.inc")
vkdnn_shader("${streaming_attention_spv}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/streaming_attention.comp" -o "${streaming_attention_spv}"
    DEPENDS src/ops/streaming_attention.comp src/ops/attention_options.glsl VERBATIM)
target_sources(vkdnn PRIVATE "${streaming_attention_spv}")
set(training_steps_spv "${CMAKE_CURRENT_BINARY_DIR}/generated/training_steps_spv.inc")
vkdnn_shader("${training_steps_spv}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/training_steps.comp" -o "${training_steps_spv}"
    DEPENDS src/ops/training_steps.comp VERBATIM)
target_sources(vkdnn PRIVATE "${training_steps_spv}")
if(BUILD_TESTING)
    add_executable(vkdnn_training_steps_test tests/training_steps_test.cpp)
    target_link_libraries(vkdnn_training_steps_test PRIVATE vkdnn)
    target_compile_features(vkdnn_training_steps_test PRIVATE cxx_std_17)
    add_test(NAME vkdnn.training_steps COMMAND vkdnn_training_steps_test)
    set_tests_properties(vkdnn.training_steps PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
endif()

# Local attention
set(local_attention_spv "${CMAKE_CURRENT_BINARY_DIR}/generated/local_attention_spv.inc")
vkdnn_shader("${local_attention_spv}"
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

# Training primitives
foreach(module training_normalization training_batch_inference_vec4 training_batch_inference_vec4_128 training_batch_inference_vec4_batch training_batch_inference_vec4_batch_128 training_group_forward_vec4 training_group_backward_vec4 training_pointwise
        training_lrn_forward_vec4 training_lrn_backward_tile training_lrn_forward_window training_lrn_backward_terms
        training_batch_grad_apply_plane training_dropout_forward training_dropout_backward training_dropout_backward_128
        training_dropout_forward_bf16 training_dropout_forward_bf16_128 training_dropout_backward_bf16 activation_extended_backward_bf16 activation_unary_bf16 activation_unary_native_bf16 activation_extended_backward_native_bf16 softmax_gradient_bf16 spatial_mean_bf16 basic_training_bf16 training_steps_bf16 prelu_bf16 concat_channels_bf16 permute_bf16 moe_training_bf16 indexing_bf16 spatial_bf16 loss_mean_bf16 cross_entropy_bf16 absmax_bf16 forward_bf16 group_norm_bf16 local_attention_bf16 pooling_bf16 softmax_rows_bf16 layer_rows_bf16 attention_short_bf16 attention_gradient_bf16 bias_rows_bf16)
    set(source "src/ops/${module}.comp")
    set(flags)
    if(module MATCHES "^(loss_mean|cross_entropy|absmax|forward|local_attention)_bf16$")
        set(source src/ops/${CMAKE_MATCH_1}.comp)
        set(flags -DBF16_STORAGE)
    elseif(module STREQUAL "prelu_bf16")
        set(source src/ops/prelu.comp)
        set(flags -DPRELU_BF16)
    elseif(module STREQUAL "training_batch_inference_vec4_128")
        set(source src/ops/training_batch_inference_vec4.comp)
        set(flags -DTRAINING_BATCH_INFERENCE_128)
    elseif(module STREQUAL "training_batch_inference_vec4_batch" OR module STREQUAL "training_batch_inference_vec4_batch_128")
        set(source src/ops/training_batch_inference_vec4.comp)
        set(flags -DTRAINING_BATCH_INFERENCE_GRID)
        if(module STREQUAL "training_batch_inference_vec4_batch_128")
            list(APPEND flags -DTRAINING_BATCH_INFERENCE_128)
        endif()
    elseif(module STREQUAL "training_lrn_forward_vec4")
        set(source src/ops/training_pointwise.comp)
        set(flags -DTRAINING_LRN_FORWARD_VEC4)
    elseif(module STREQUAL "training_lrn_backward_tile")
        set(source src/ops/training_pointwise.comp)
        set(flags -DTRAINING_LRN_BACKWARD_TILE)
    elseif(module STREQUAL "activation_unary_native_bf16")
        set(source src/ops/activation_unary_vector.comp)
        set(flags -DPACKED_BFLOAT16 -DNATIVE_BFLOAT16)
    elseif(module STREQUAL "activation_extended_backward_native_bf16")
        set(source src/ops/activation_extended_backward.comp)
        set(flags -DPACKED_BFLOAT16 -DNATIVE_BFLOAT16)
    elseif(module STREQUAL "activation_unary_bf16")
        set(source src/ops/activation_unary_vector.comp)
        set(flags -DPACKED_BFLOAT16)
    elseif(module STREQUAL "activation_extended_backward_bf16")
        set(source src/ops/activation_extended_backward.comp)
        set(flags -DPACKED_BFLOAT16)
    elseif(module STREQUAL "training_dropout_forward_bf16" OR module STREQUAL "training_dropout_forward_bf16_128")
        set(source src/ops/training_pointwise.comp)
        set(flags -DTRAINING_DROPOUT_FORWARD -DPACKED_BFLOAT16)
        if(module STREQUAL "training_dropout_forward_bf16_128")
            list(APPEND flags -DTRAINING_DROPOUT_FORWARD_128)
        endif()
    elseif(module STREQUAL "training_dropout_backward_bf16")
        set(source src/ops/training_pointwise.comp)
        set(flags -DTRAINING_DROPOUT_BACKWARD -DPACKED_BFLOAT16)
    elseif(module STREQUAL "training_dropout_forward")
        set(source src/ops/training_pointwise.comp)
        set(flags -DTRAINING_DROPOUT_FORWARD)
    elseif(module STREQUAL "training_dropout_backward")
        set(source src/ops/training_pointwise.comp)
        set(flags -DTRAINING_DROPOUT_BACKWARD)
    elseif(module STREQUAL "training_dropout_backward_128")
        set(source src/ops/training_pointwise.comp)
        set(flags -DTRAINING_DROPOUT_BACKWARD -DTRAINING_DROPOUT_BACKWARD_128)
    endif()
    set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/${module}_spv.inc")
    vkdnn_shader("${output}"
        COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O ${flags} -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/${source}" -o "${output}"
        DEPENDS "${source}" src/ops/bfloat16.glsl src/ops/gelu.glsl src/ops/activation_codes.glsl VERBATIM)
    target_sources(vkdnn PRIVATE "${output}")
endforeach()
if(BUILD_TESTING)
    add_executable(vkdnn_training_primitives_test tests/training_primitives_test.cpp)
    target_compile_features(vkdnn_training_primitives_test PRIVATE cxx_std_17)
    target_link_libraries(vkdnn_training_primitives_test PRIVATE vkdnn)
    set_target_properties(vkdnn_training_primitives_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    add_test(NAME vkdnn.training_primitives COMMAND vkdnn_training_primitives_test)
    set_tests_properties(vkdnn.training_primitives PROPERTIES SKIP_RETURN_CODE 77)
endif()

# Indexing
set(point_conv_bf16_spv "${CMAKE_CURRENT_BINARY_DIR}/generated/point_conv_bf16_spv.inc")
vkdnn_shader("${point_conv_bf16_spv}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.3 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/point_conv_bf16.comp" -o "${point_conv_bf16_spv}"
    DEPENDS src/ops/point_conv_bf16.comp VERBATIM)
target_sources(vkdnn PRIVATE "${point_conv_bf16_spv}")
set(implicit_conv_bf16_spv "${CMAKE_CURRENT_BINARY_DIR}/generated/implicit_conv_bf16_spv.inc")
vkdnn_shader("${implicit_conv_bf16_spv}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.3 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/implicit_conv_bf16.comp" -o "${implicit_conv_bf16_spv}"
    DEPENDS src/ops/implicit_conv_bf16.comp VERBATIM)
target_sources(vkdnn PRIVATE "${implicit_conv_bf16_spv}")
set(subgroup_conv_bf16_spv "${CMAKE_CURRENT_BINARY_DIR}/generated/subgroup_conv_bf16_spv.inc")
vkdnn_shader("${subgroup_conv_bf16_spv}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.3 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/subgroup_conv_bf16.comp" -o "${subgroup_conv_bf16_spv}"
    DEPENDS src/ops/subgroup_conv_bf16.comp VERBATIM)
target_sources(vkdnn PRIVATE "${subgroup_conv_bf16_spv}")
set(group_conv_bf16_spv "${CMAKE_CURRENT_BINARY_DIR}/generated/group_conv_bf16_spv.inc")
vkdnn_shader("${group_conv_bf16_spv}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.3 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/group_conv_bf16.comp" -o "${group_conv_bf16_spv}"
    DEPENDS src/ops/group_conv_bf16.comp VERBATIM)
target_sources(vkdnn PRIVATE "${group_conv_bf16_spv}")
set(expert_linear_bf16_spv "${CMAKE_CURRENT_BINARY_DIR}/generated/expert_linear_bf16_spv.inc")
vkdnn_shader("${expert_linear_bf16_spv}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.3 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/expert_linear_bf16.comp" -o "${expert_linear_bf16_spv}"
    DEPENDS src/ops/expert_linear_bf16.comp VERBATIM)
target_sources(vkdnn PRIVATE "${expert_linear_bf16_spv}")
set(attention_matrix_bf16_spv "${CMAKE_CURRENT_BINARY_DIR}/generated/attention_matrix_bf16_spv.inc")
vkdnn_shader("${attention_matrix_bf16_spv}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.3 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/attention_matrix_bf16.comp" -o "${attention_matrix_bf16_spv}"
    DEPENDS src/ops/attention_matrix_bf16.comp VERBATIM)
target_sources(vkdnn PRIVATE "${attention_matrix_bf16_spv}")
set(attention_stream_gradient_bf16_spv "${CMAKE_CURRENT_BINARY_DIR}/generated/attention_stream_gradient_bf16_spv.inc")
vkdnn_shader("${attention_stream_gradient_bf16_spv}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.3 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/attention_stream_gradient_bf16.comp" -o "${attention_stream_gradient_bf16_spv}"
    DEPENDS src/ops/attention_stream_gradient_bf16.comp VERBATIM)
target_sources(vkdnn PRIVATE "${attention_stream_gradient_bf16_spv}")
set(batch_train_plane_spv "${CMAKE_CURRENT_BINARY_DIR}/generated/training_batch_train_plane_spv.inc")
vkdnn_shader("${batch_train_plane_spv}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.3 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/training_batch_train_plane.comp" -o "${batch_train_plane_spv}"
    DEPENDS src/ops/training_batch_train_plane.comp VERBATIM)
target_sources(vkdnn PRIVATE "${batch_train_plane_spv}")

set(indexing_spv "${CMAKE_CURRENT_BINARY_DIR}/generated/indexing_spv.inc")
vkdnn_shader("${indexing_spv}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/indexing.comp" -o "${indexing_spv}"
    DEPENDS src/ops/indexing.comp VERBATIM)
set(embedding_row_forward_spv "${CMAKE_CURRENT_BINARY_DIR}/generated/embedding_row_forward_spv.inc")
vkdnn_shader("${embedding_row_forward_spv}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/embedding_row_forward.comp" -o "${embedding_row_forward_spv}"
    DEPENDS src/ops/embedding_row_forward.comp VERBATIM)
target_sources(vkdnn PRIVATE "${embedding_row_forward_spv}")
set(embedding_row_accumulate_spv "${CMAKE_CURRENT_BINARY_DIR}/generated/embedding_row_accumulate_spv.inc")
vkdnn_shader("${embedding_row_accumulate_spv}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/embedding_row_accumulate.comp" -o "${embedding_row_accumulate_spv}"
    DEPENDS src/ops/embedding_row_accumulate.comp VERBATIM)
target_sources(vkdnn PRIVATE "${embedding_row_accumulate_spv}")
set(embedding_backward_atomic_spv "${CMAKE_CURRENT_BINARY_DIR}/generated/embedding_backward_atomic_spv.inc")
vkdnn_shader("${embedding_backward_atomic_spv}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/embedding_backward_atomic.comp" -o "${embedding_backward_atomic_spv}"
    DEPENDS src/ops/embedding_backward_atomic.comp VERBATIM)
set(indexing_causal_row_spv "${CMAKE_CURRENT_BINARY_DIR}/generated/indexing_causal_row_spv.inc")
vkdnn_shader("${indexing_causal_row_spv}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DINDEXING_CAUSAL_ROW -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/indexing.comp" -o "${indexing_causal_row_spv}"
    DEPENDS src/ops/indexing.comp VERBATIM)
set(nearest_forward_pair_spv "${CMAKE_CURRENT_BINARY_DIR}/generated/nearest_forward_pair_spv.inc")
vkdnn_shader("${nearest_forward_pair_spv}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/nearest_forward_pair.comp" -o "${nearest_forward_pair_spv}"
    DEPENDS src/ops/nearest_forward_pair.comp VERBATIM)
target_sources(vkdnn PRIVATE "${indexing_spv}" "${embedding_backward_atomic_spv}" "${indexing_causal_row_spv}" "${nearest_forward_pair_spv}")
foreach(direction IN ITEMS forward backward)
    set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/route_pair_${direction}_spv.inc")
    set(flags)
    if(direction STREQUAL "backward")
        list(APPEND flags -DROUTE_PAIR_BACKWARD)
    endif()
    vkdnn_shader("${output}"
        COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O ${flags} -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/route_pair.comp" -o "${output}"
        DEPENDS src/ops/route_pair.comp VERBATIM)
    target_sources(vkdnn PRIVATE "${output}")
endforeach()
if(BUILD_TESTING)
    add_executable(vkdnn_indexing_test tests/indexing_test.cpp)
    target_link_libraries(vkdnn_indexing_test PRIVATE vkdnn)
    target_compile_features(vkdnn_indexing_test PRIVATE cxx_std_17)
    add_test(NAME vkdnn.indexing COMMAND vkdnn_indexing_test)
    set_tests_properties(vkdnn.indexing PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
    add_executable(vkdnn_route_pair_test tests/route_pair_test.cpp)
    target_link_libraries(vkdnn_route_pair_test PRIVATE vkdnn)
    target_compile_features(vkdnn_route_pair_test PRIVATE cxx_std_17)
    add_test(NAME vkdnn.route_pair COMMAND vkdnn_route_pair_test)
    set_tests_properties(vkdnn.route_pair PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
endif()

# Routing embedding
foreach(shader IN ITEMS moe_global_group sin_time_embed)
    set(spv "${CMAKE_CURRENT_BINARY_DIR}/generated/${shader}_spv.inc")
    vkdnn_shader("${spv}"
        COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/${shader}.comp" -o "${spv}"
        DEPENDS "src/ops/${shader}.comp" VERBATIM)
    target_sources(vkdnn PRIVATE "${spv}")
endforeach()
if(BUILD_TESTING)
    add_executable(vkdnn_routing_embedding_test tests/routing_embedding_test.cpp)
    target_link_libraries(vkdnn_routing_embedding_test PRIVATE vkdnn)
    target_compile_features(vkdnn_routing_embedding_test PRIVATE cxx_std_17)
    add_test(NAME vkdnn.routing_embedding COMMAND vkdnn_routing_embedding_test)
    set_tests_properties(vkdnn.routing_embedding PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
endif()

option(VKDNN_MOE_GLOBAL_GROUP_CUDA_BENCH "Build a comparison against the real CCCC CUDA global grouping" OFF)
if(VKDNN_MOE_GLOBAL_GROUP_CUDA_BENCH)
    if(NOT WIN32 OR NOT VKDNN_WINDOW_TIMING)
        message(FATAL_ERROR "Global-group comparison requires Windows adapter LUIDs and VKDNN_WINDOW_TIMING=ON")
    endif()
    set(VKDNN_CCCC_ROOT "" CACHE PATH "Path to the CCCC checkout")
    set(cccc_cuda "${VKDNN_CCCC_ROOT}/cccc-cuda")
    if(NOT EXISTS "${cccc_cuda}/cuda_functions.cu" OR NOT EXISTS "${cccc_cuda}/cuda_functions.h")
        message(FATAL_ERROR "VKDNN_CCCC_ROOT must contain cccc-cuda/cuda_functions.{cu,h}")
    endif()
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 120-real CACHE STRING "CUDA GPU architectures for the global-group comparison")
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit 13.2 REQUIRED)
    add_executable(vkdnn_moe_global_group_cuda_bench tests/moe_global_group_cuda_bench.cpp "${cccc_cuda}/cuda_functions.cu")
    target_include_directories(vkdnn_moe_global_group_cuda_bench PRIVATE "${cccc_cuda}")
    target_compile_features(vkdnn_moe_global_group_cuda_bench PRIVATE cxx_std_17 cuda_std_17)
    target_compile_definitions(vkdnn_moe_global_group_cuda_bench PRIVATE VKDNN_WINDOW_TIMING)
    target_link_libraries(vkdnn_moe_global_group_cuda_bench PRIVATE vkdnn CUDA::cudart)
    set_target_properties(vkdnn_moe_global_group_cuda_bench PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
endif()

# Matrix data loss
set(conversion "${CMAKE_CURRENT_BINARY_DIR}/generated/convert_data_spv.inc")
vkdnn_shader("${conversion}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convert_data.comp" -o "${conversion}"
    DEPENDS src/ops/convert_data.comp VERBATIM)
foreach(module cross_entropy cross_entropy_aligned cross_entropy_binary_aligned)
    set(output "${CMAKE_CURRENT_BINARY_DIR}/generated/${module}_spv.inc")
    set(flags)
    if(module MATCHES "_aligned$")
        list(APPEND flags -DCROSS_ENTROPY_ALIGNED=ON)
    endif()
    if(module STREQUAL "cross_entropy_binary_aligned")
        list(APPEND flags -DCROSS_ENTROPY_BINARY=ON)
    endif()
    vkdnn_shader("${output}"
        COMMAND "${CMAKE_COMMAND}" -DGLSLC=${VKDNN_GLSLC}
            -DSPIRV_DIS=${VKDNN_SPIRV_DIS} -DSPIRV_AS=${VKDNN_SPIRV_AS} -DSPIRV_VAL=${VKDNN_SPIRV_VAL}
            ${flags} -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/src/ops/cross_entropy.comp -DOUTPUT=${output}
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/vkdnn.cmake"
        DEPENDS src/ops/cross_entropy.comp cmake/vkdnn.cmake VERBATIM)
    target_sources(vkdnn PRIVATE "${output}")
endforeach()
set(convert_bf16_aligned "${CMAKE_CURRENT_BINARY_DIR}/generated/convert_bf16_to_fp32_aligned_spv.inc")
vkdnn_shader("${convert_bf16_aligned}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convert_bf16_to_fp32_aligned.comp" -o "${convert_bf16_aligned}"
    DEPENDS src/ops/convert_bf16_to_fp32_aligned.comp VERBATIM)
target_sources(vkdnn PRIVATE "${conversion}" "${convert_bf16_aligned}")
foreach(format f32_bf16 f16_f32 f16_bf16 bf16_f16)
    string(TOUPPER "${format}" upper_format)
    set(quad "${CMAKE_CURRENT_BINARY_DIR}/generated/convert_quad_${format}_spv.inc")
    vkdnn_shader("${quad}"
        COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DCONVERT_${upper_format} -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/convert_data_quad.comp" -o "${quad}"
        DEPENDS src/ops/convert_data_quad.comp src/ops/bfloat16.glsl VERBATIM)
    target_sources(vkdnn PRIVATE "${quad}")
endforeach()

if(BUILD_TESTING)
    add_executable(vkdnn_matrix_data_loss_test tests/matrix_data_loss_test.cpp)
    target_link_libraries(vkdnn_matrix_data_loss_test PRIVATE vkdnn)
    target_compile_features(vkdnn_matrix_data_loss_test PRIVATE cxx_std_17)
    add_test(NAME vkdnn.matrix_data_loss COMMAND vkdnn_matrix_data_loss_test)
    set_tests_properties(vkdnn.matrix_data_loss PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
    add_executable(vkdnn_convert_bits_test tests/convert_bits_test.cpp)
    target_link_libraries(vkdnn_convert_bits_test PRIVATE vkdnn)
    target_compile_features(vkdnn_convert_bits_test PRIVATE cxx_std_17)
    add_test(NAME vkdnn.convert_bits COMMAND vkdnn_convert_bits_test --allow-physical-gpu)
    set_tests_properties(vkdnn.convert_bits PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
endif()

# Indexing cuda bench
option(VKDNN_INDEXING_CUDA_BENCH "Build an FP32 indexing comparison against the CCCC CUDA kernels" OFF)
if(VKDNN_INDEXING_CUDA_BENCH)
    # Standalone opt-in target; the vkdnn library itself never links CUDA.
    if(NOT WIN32)
        message(FATAL_ERROR "The indexing comparison requires Windows adapter LUIDs")
    endif()
    if(NOT VKDNN_WINDOW_TIMING)
        message(FATAL_ERROR "The indexing comparison requires VKDNN_WINDOW_TIMING=ON")
    endif()
    set(VKDNN_CCCC_ROOT "" CACHE PATH "Path to the CCCC checkout (not cccc-lite)")
    set(cccc_cuda "${VKDNN_CCCC_ROOT}/cccc-cuda")
    if(NOT EXISTS "${cccc_cuda}/cuda_functions.cu" OR NOT EXISTS "${cccc_cuda}/cuda_functions.h")
        message(FATAL_ERROR "Set VKDNN_CCCC_ROOT to a CCCC checkout containing cccc-cuda/cuda_functions.{cu,h}")
    endif()
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 120-real CACHE STRING "CUDA GPU architectures for the indexing benchmark")
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit 13.2 REQUIRED)

    add_executable(vkdnn_indexing_cuda_bench
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/indexing_cuda_bench.cpp"
        "${cccc_cuda}/cuda_functions.cu")
    target_include_directories(vkdnn_indexing_cuda_bench PRIVATE "${cccc_cuda}")
    target_compile_definitions(vkdnn_indexing_cuda_bench PRIVATE VKDNN_WINDOW_TIMING)
    target_compile_features(vkdnn_indexing_cuda_bench PRIVATE cxx_std_17 cuda_std_17)
    target_link_libraries(vkdnn_indexing_cuda_bench PRIVATE vkdnn CUDA::cudart)
    set_target_properties(vkdnn_indexing_cuda_bench PROPERTIES
        CXX_EXTENSIONS OFF CUDA_EXTENSIONS OFF CUDA_RUNTIME_LIBRARY Shared
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
endif()

# Roi align
set(roi_align_spv "${CMAKE_CURRENT_BINARY_DIR}/generated/roi_align_spv.inc")
vkdnn_shader("${roi_align_spv}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/roi_align.comp" -o "${roi_align_spv}"
    DEPENDS src/ops/roi_align.comp VERBATIM)
set(roi_align_backward_spv "${CMAKE_CURRENT_BINARY_DIR}/generated/roi_align_backward_atomic_spv.inc")
vkdnn_shader("${roi_align_backward_spv}"
    COMMAND "${VKDNN_GLSLC}" --target-env=vulkan1.2 -O -DROI_ALIGN_NATIVE_BACKWARD -mfmt=c "${CMAKE_CURRENT_SOURCE_DIR}/src/ops/roi_align.comp" -o "${roi_align_backward_spv}"
    DEPENDS src/ops/roi_align.comp VERBATIM)
target_sources(vkdnn PRIVATE "${roi_align_spv}" "${roi_align_backward_spv}")
if(BUILD_TESTING)
    add_executable(vkdnn_roi_align_test tests/roi_align_test.cpp)
    target_link_libraries(vkdnn_roi_align_test PRIVATE vkdnn)
    target_compile_features(vkdnn_roi_align_test PRIVATE cxx_std_17)
    add_test(NAME vkdnn.roi_align COMMAND vkdnn_roi_align_test)
    set_tests_properties(vkdnn.roi_align PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
endif()

set(VKDNN_ROI_ALIGN_CUDA_LIBRARY "" CACHE FILEPATH "Existing CCCC CUDA library for the optional ROI Align benchmark")
if(VKDNN_ROI_ALIGN_CUDA_LIBRARY)
    if(NOT VKDNN_WINDOW_TIMING)
        message(FATAL_ERROR "ROI Align comparison requires VKDNN_WINDOW_TIMING")
    endif()
    find_package(CUDAToolkit 13.2 REQUIRED)
    add_executable(vkdnn_roi_align_bench tests/roi_align_benchmark.cpp)
    target_compile_definitions(vkdnn_roi_align_bench PRIVATE VKDNN_WINDOW_TIMING)
    target_compile_features(vkdnn_roi_align_bench PRIVATE cxx_std_17)
    target_link_libraries(vkdnn_roi_align_bench PRIVATE vkdnn "${VKDNN_ROI_ALIGN_CUDA_LIBRARY}" CUDA::cudart)
endif()

