#include "absmax_internal.h"
#include "activation_routes.h"
#include "context_internal.h"
#include "convolution_candidates.h"
#include "convolution_dispatch.h"
#include "convolution_execution.h"
#include "convolution_shader_routes.h"
#include "gemm_dispatch.h"
#include "gemm_routes_common.h"
#include "gemm_shader_routes.h"
#include "matrix_data_loss_internal.h"
#include "route_measurement.h"

#include "pooling_routes.h"
#include "runtime_internal.h"
#include "softmax_routes.h"
#include <optional>

#include "profile_internal.h"
#include <atomic>
#include <cstdio>
#include <vulkan/vulkan.h>

#ifdef VKDNN_PROFILE
#if defined(VKDNN_H8_FINITE_PROBE) && !defined(VKDNN_TRACE_CONVOLUTION)
#define VKDNN_TRACE_CONVOLUTION
#endif
#ifdef VKDNN_TRACE_CONVOLUTION
thread_local std::string activeConvolution;
thread_local bool firstConvolutionStage = false;
#endif
static VkResult profileWaitForFences(VkDevice device, uint32_t count, const VkFence* fences, VkBool32 all, uint64_t timeout)
{
    VKDNN_PROFILE_SCOPE("stage.fence_wait");
    return vkWaitForFences(device, count, fences, all, timeout);
}
static VkResult profileDeviceWaitIdle(VkDevice device)
{
    VKDNN_PROFILE_SCOPE("stage.device_wait");
    return vkDeviceWaitIdle(device);
}
static VkResult profileQueueSubmit(VkQueue queue, uint32_t count, const VkSubmitInfo* submit, VkFence fence)
{
    VKDNN_PROFILE_SCOPE("stage.queue_submit");
    return vkQueueSubmit(queue, count, submit, fence);
}
#define vkWaitForFences profileWaitForFences
#define vkDeviceWaitIdle profileDeviceWaitIdle
#define vkQueueSubmit profileQueueSubmit
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <system_error>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(VKDNN_GPU_LABELS) || defined(VKDNN_STAGE_PROFILE)
thread_local std::string convolutionLabel;

#endif

static constexpr uint32_t forwardSpirv32[] =
#include "forward_spv.inc"
    ;
static constexpr uint32_t forwardSpirv64[] =
#include "forward_index64_spv.inc"
    ;
const vkdnn::ShaderBinary forwardSpirv[] = { forwardSpirv32, forwardSpirv64 };
static constexpr uint32_t backwardSpirv32[] =
#include "backward_spv.inc"
    ;
static constexpr uint32_t backwardSpirv64[] =
#include "backward_index64_spv.inc"
    ;
const vkdnn::ShaderBinary backwardSpirv[] = { backwardSpirv32, backwardSpirv64 };
static constexpr uint32_t depthwisePlaneSpirv32[] =
#include "depthwise_plane_spv.inc"
    ;
static constexpr uint32_t depthwisePlaneSpirv64[] =
#include "depthwise_plane_index64_spv.inc"
    ;
const vkdnn::ShaderBinary depthwisePlaneSpirv[] = { depthwisePlaneSpirv32, depthwisePlaneSpirv64 };
static constexpr uint32_t channelElementwiseSpirv32[] =
#include "channel_elementwise_spv.inc"
    ;
static constexpr uint32_t channelElementwiseSpirv64[] =
#include "channel_elementwise_index64_spv.inc"
    ;
const vkdnn::ShaderBinary channelElementwiseSpirv[] = { channelElementwiseSpirv32, channelElementwiseSpirv64 };
static constexpr uint32_t gemmSpirv32[] =
#include "gemm_spv.inc"
    ;
static constexpr uint32_t gemmSpirv64[] =
#include "gemm_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmSpirv[] = { gemmSpirv32, gemmSpirv64 };
static constexpr uint32_t gemmBf16Spirv32[] =
#include "gemm_bf16_spv.inc"
    ;
static constexpr uint32_t gemmBf16Spirv64[] =
#include "gemm_bf16_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmBf16Spirv[] = { gemmBf16Spirv32, gemmBf16Spirv64 };
static constexpr uint32_t gemmBf16CooperativeSpirv32[] =
#include "gemm_bf16_cooperative_spv.inc"
    ;
static constexpr uint32_t gemmBf16CooperativeSpirv64[] =
#include "gemm_bf16_cooperative_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmBf16CooperativeSpirv[] = { gemmBf16CooperativeSpirv32, gemmBf16CooperativeSpirv64 };
static constexpr uint32_t gemmBf16LinearCompact32[] =
#include "gemm_bf16_workgroup_bias_compact_spv.inc"
    ;
static constexpr uint32_t gemmBf16LinearCompact64[] =
#include "gemm_bf16_workgroup_bias_compact_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmBf16LinearCompactCode[] = { gemmBf16LinearCompact32, gemmBf16LinearCompact64 };
static constexpr uint32_t gemmBf16LinearWide32[] =
#include "gemm_bf16_workgroup_bias_wide_spv.inc"
    ;
static constexpr uint32_t gemmBf16LinearWide64[] =
#include "gemm_bf16_workgroup_bias_wide_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmBf16LinearWideCode[] = { gemmBf16LinearWide32, gemmBf16LinearWide64 };
static constexpr uint32_t gemmBf16Warp32[] =
#include "gemm_bf16_warp_spv.inc"
    ;
static constexpr uint32_t gemmBf16Warp64[] =
#include "gemm_bf16_warp_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmBf16Warp[] = { gemmBf16Warp32, gemmBf16Warp64 };
static constexpr uint32_t gemmBf16Block32[] =
#include "gemm_bf16_block_spv.inc"
    ;
static constexpr uint32_t gemmBf16Block64[] =
#include "gemm_bf16_block_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmBf16Block[] = { gemmBf16Block32, gemmBf16Block64 };
static constexpr uint32_t gemmBf16BlockBias32[] =
#include "gemm_bf16_block_bias_spv.inc"
    ;
static constexpr uint32_t gemmBf16BlockBias64[] =
#include "gemm_bf16_block_bias_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmBf16BlockBias[] = { gemmBf16BlockBias32, gemmBf16BlockBias64 };
static constexpr uint32_t gemmBf16Tail32[] =
#include "gemm_bf16_workgroup_tail_spv.inc"
    ;
static constexpr uint32_t gemmBf16Tail64[] =
#include "gemm_bf16_workgroup_tail_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmBf16Tail[] = { gemmBf16Tail32, gemmBf16Tail64 };
static constexpr uint32_t gemmBf16Rect32[] =
#include "gemm_bf16_workgroup_rect_spv.inc"
    ;
static constexpr uint32_t gemmBf16Rect64[] =
#include "gemm_bf16_workgroup_rect_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmBf16Rect[] = { gemmBf16Rect32, gemmBf16Rect64 };
static constexpr uint32_t gemmBf16WorkgroupSpirv32[] =
#include "gemm_bf16_workgroup_k32_spv.inc"
    ;
static constexpr uint32_t gemmBf16WorkgroupSpirv64[] =
#include "gemm_bf16_workgroup_k32_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmBf16WorkgroupSpirv[] = { gemmBf16WorkgroupSpirv32, gemmBf16WorkgroupSpirv64 };
static constexpr uint32_t gemmBf16WorkgroupWideKSpirv32[] =
#include "gemm_bf16_workgroup_k64_spv.inc"
    ;
static constexpr uint32_t gemmBf16WorkgroupWideKSpirv64[] =
#include "gemm_bf16_workgroup_k64_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmBf16WorkgroupWideKSpirv[] = { gemmBf16WorkgroupWideKSpirv32, gemmBf16WorkgroupWideKSpirv64 };
static constexpr uint32_t gemmBf16WorkgroupDeepKSpirv32[] =
#include "gemm_bf16_workgroup_k128_spv.inc"
    ;
static constexpr uint32_t gemmBf16WorkgroupDeepKSpirv64[] =
#include "gemm_bf16_workgroup_k128_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmBf16WorkgroupDeepKSpirv[] = { gemmBf16WorkgroupDeepKSpirv32, gemmBf16WorkgroupDeepKSpirv64 };
static constexpr uint32_t gemmBf16WorkgroupStaticNnSpirv32[] =
#include "gemm_bf16_workgroup_static_nn_spv.inc"
    ;
static constexpr uint32_t gemmBf16WorkgroupStaticNnSpirv64[] =
#include "gemm_bf16_workgroup_static_nn_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmBf16WorkgroupStaticNnSpirv[] = { gemmBf16WorkgroupStaticNnSpirv32, gemmBf16WorkgroupStaticNnSpirv64 };
static constexpr uint32_t gemmBf16WorkgroupFullTileSpirv32[] =
#include "gemm_bf16_workgroup_full_tile_spv.inc"
    ;
static constexpr uint32_t gemmBf16WorkgroupFullTileSpirv64[] =
#include "gemm_bf16_workgroup_full_tile_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmBf16WorkgroupFullTileSpirv[] = { gemmBf16WorkgroupFullTileSpirv32, gemmBf16WorkgroupFullTileSpirv64 };
static constexpr uint32_t gemmBf16WorkgroupColumnPanelSpirv32[] =
#include "gemm_bf16_workgroup_column_panel_spv.inc"
    ;
static constexpr uint32_t gemmBf16WorkgroupColumnPanelSpirv64[] =
#include "gemm_bf16_workgroup_column_panel_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmBf16WorkgroupColumnPanelSpirv[] = { gemmBf16WorkgroupColumnPanelSpirv32, gemmBf16WorkgroupColumnPanelSpirv64 };
static constexpr uint32_t gemmBf16WorkgroupSingleNnSpirv32[] =
#include "gemm_bf16_workgroup_single_nn_spv.inc"
    ;
static constexpr uint32_t gemmBf16WorkgroupSingleNnSpirv64[] =
#include "gemm_bf16_workgroup_single_nn_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmBf16WorkgroupSingleNnSpirv[] = { gemmBf16WorkgroupSingleNnSpirv32, gemmBf16WorkgroupSingleNnSpirv64 };
static constexpr uint32_t gemmBf16WorkgroupCompactNnSpirv32[] =
#include "gemm_bf16_workgroup_compact_nn_spv.inc"
    ;
static constexpr uint32_t gemmBf16WorkgroupCompactNnSpirv64[] =
#include "gemm_bf16_workgroup_compact_nn_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmBf16WorkgroupCompactNnSpirv[] = { gemmBf16WorkgroupCompactNnSpirv32, gemmBf16WorkgroupCompactNnSpirv64 };
static constexpr uint32_t gemmBf16WorkgroupCompactWideNnSpirv32[] =
#include "gemm_bf16_workgroup_compact_wide_nn_spv.inc"
    ;
static constexpr uint32_t gemmBf16WorkgroupCompactWideNnSpirv64[] =
#include "gemm_bf16_workgroup_compact_wide_nn_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmBf16WorkgroupCompactWideNnSpirv[] = { gemmBf16WorkgroupCompactWideNnSpirv32, gemmBf16WorkgroupCompactWideNnSpirv64 };
static constexpr uint32_t gemmBf16WorkgroupEdgeNnSpirv32[] =
#include "gemm_bf16_workgroup_edge_nn_spv.inc"
    ;
static constexpr uint32_t gemmBf16WorkgroupEdgeNnSpirv64[] =
#include "gemm_bf16_workgroup_edge_nn_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmBf16WorkgroupEdgeNnSpirv[] = { gemmBf16WorkgroupEdgeNnSpirv32, gemmBf16WorkgroupEdgeNnSpirv64 };
static constexpr uint32_t gemmBf16WorkgroupRectNnSpirv32[] =
#include "gemm_bf16_workgroup_rect_nn_spv.inc"
    ;
static constexpr uint32_t gemmBf16WorkgroupRectNnSpirv64[] =
#include "gemm_bf16_workgroup_rect_nn_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmBf16WorkgroupRectNnSpirv[] = { gemmBf16WorkgroupRectNnSpirv32, gemmBf16WorkgroupRectNnSpirv64 };
static constexpr uint32_t gemmBf16WorkgroupSingleNtSpirv32[] =
#include "gemm_bf16_workgroup_single_nt_spv.inc"
    ;
static constexpr uint32_t gemmBf16WorkgroupSingleNtSpirv64[] =
#include "gemm_bf16_workgroup_single_nt_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmBf16WorkgroupSingleNtSpirv[] = { gemmBf16WorkgroupSingleNtSpirv32, gemmBf16WorkgroupSingleNtSpirv64 };
static constexpr uint32_t gemmBf16WorkgroupSingleTnSpirv32[] =
#include "gemm_bf16_workgroup_single_tn_spv.inc"
    ;
static constexpr uint32_t gemmBf16WorkgroupSingleTnSpirv64[] =
#include "gemm_bf16_workgroup_single_tn_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmBf16WorkgroupSingleTnSpirv[] = { gemmBf16WorkgroupSingleTnSpirv32, gemmBf16WorkgroupSingleTnSpirv64 };
static constexpr uint32_t gemmBf16WorkgroupSingleWideNnSpirv32[] =
#include "gemm_bf16_workgroup_single_wide_nn_spv.inc"
    ;
static constexpr uint32_t gemmBf16WorkgroupSingleWideNnSpirv64[] =
#include "gemm_bf16_workgroup_single_wide_nn_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmBf16WorkgroupSingleWideNnSpirv[] = { gemmBf16WorkgroupSingleWideNnSpirv32, gemmBf16WorkgroupSingleWideNnSpirv64 };
static constexpr uint32_t gemmBf16WorkgroupShortPanelSpirv32[] =
#include "gemm_bf16_workgroup_short_panel_spv.inc"
    ;
static constexpr uint32_t gemmBf16WorkgroupShortPanelSpirv64[] =
#include "gemm_bf16_workgroup_short_panel_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmBf16WorkgroupShortPanelSpirv[] = { gemmBf16WorkgroupShortPanelSpirv32, gemmBf16WorkgroupShortPanelSpirv64 };
static constexpr uint32_t gemmBf16WorkgroupStaticNtSpirv32[] =
#include "gemm_bf16_workgroup_static_nt_spv.inc"
    ;
static constexpr uint32_t gemmBf16WorkgroupStaticNtSpirv64[] =
#include "gemm_bf16_workgroup_static_nt_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmBf16WorkgroupStaticNtSpirv[] = { gemmBf16WorkgroupStaticNtSpirv32, gemmBf16WorkgroupStaticNtSpirv64 };
static constexpr uint32_t gemmBf16WorkgroupSplitNnSpirv32[] =
#include "gemm_bf16_workgroup_split_nn_spv.inc"
    ;
static constexpr uint32_t gemmBf16WorkgroupSplitNnSpirv64[] =
#include "gemm_bf16_workgroup_split_nn_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmBf16WorkgroupSplitNnSpirv[] = { gemmBf16WorkgroupSplitNnSpirv32, gemmBf16WorkgroupSplitNnSpirv64 };
static constexpr uint32_t gemmBf16WorkgroupShallowNtSpirv32[] =
#include "gemm_bf16_workgroup_shallow_nt_spv.inc"
    ;
static constexpr uint32_t gemmBf16WorkgroupShallowNtSpirv64[] =
#include "gemm_bf16_workgroup_shallow_nt_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmBf16WorkgroupShallowNtSpirv[] = { gemmBf16WorkgroupShallowNtSpirv32, gemmBf16WorkgroupShallowNtSpirv64 };
static constexpr uint32_t gemmBf16WorkgroupColumnNtSpirv32[] =
#include "gemm_bf16_workgroup_column_nt_spv.inc"
    ;
static constexpr uint32_t gemmBf16WorkgroupColumnNtSpirv64[] =
#include "gemm_bf16_workgroup_column_nt_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmBf16WorkgroupColumnNtSpirv[] = { gemmBf16WorkgroupColumnNtSpirv32, gemmBf16WorkgroupColumnNtSpirv64 };
static constexpr uint32_t gemmBf16WorkgroupStaticTnSpirv32[] =
#include "gemm_bf16_workgroup_static_tn_spv.inc"
    ;
static constexpr uint32_t gemmBf16WorkgroupStaticTnSpirv64[] =
#include "gemm_bf16_workgroup_static_tn_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmBf16WorkgroupStaticTnSpirv[] = { gemmBf16WorkgroupStaticTnSpirv32, gemmBf16WorkgroupStaticTnSpirv64 };
static constexpr uint32_t gemmBf16WorkgroupLargeTileSpirv32[] =
#include "gemm_bf16_workgroup_large_tile_spv.inc"
    ;
static constexpr uint32_t gemmBf16WorkgroupLargeTileSpirv64[] =
#include "gemm_bf16_workgroup_large_tile_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmBf16WorkgroupLargeTileSpirv[] = { gemmBf16WorkgroupLargeTileSpirv32, gemmBf16WorkgroupLargeTileSpirv64 };
static constexpr uint32_t gemmBf16WorkgroupFullPanelSpirv32[] =
#include "gemm_bf16_workgroup_full_panel_spv.inc"
    ;
static constexpr uint32_t gemmBf16WorkgroupFullPanelSpirv64[] =
#include "gemm_bf16_workgroup_full_panel_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmBf16WorkgroupFullPanelSpirv[] = { gemmBf16WorkgroupFullPanelSpirv32, gemmBf16WorkgroupFullPanelSpirv64 };
static constexpr uint32_t gemmTnRegisterTileSpirv32[] =
#include "gemm_tn_register_tile_spv.inc"
    ;
static constexpr uint32_t gemmTnRegisterTileSpirv64[] =
#include "gemm_tn_register_tile_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmTnRegisterTileSpirv[] = { gemmTnRegisterTileSpirv32, gemmTnRegisterTileSpirv64 };
static constexpr uint32_t gemmTnSquarePanelSpirv32[] =
#include "gemm_tn_square_panel_spv.inc"
    ;
static constexpr uint32_t gemmTnSquarePanelSpirv64[] =
#include "gemm_tn_square_panel_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmTnSquarePanelSpirv[] = { gemmTnSquarePanelSpirv32, gemmTnSquarePanelSpirv64 };
static constexpr uint32_t gemmNnDirectSpirv32[] =
#include "gemm_nn_direct_spv.inc"
    ;
static constexpr uint32_t gemmNnDirectSpirv64[] =
#include "gemm_nn_direct_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmNnDirectSpirv[] = { gemmNnDirectSpirv32, gemmNnDirectSpirv64 };
static constexpr uint32_t gemmNnReuseSpirv32[] =
#include "gemm_nn_reuse_spv.inc"
    ;
static constexpr uint32_t gemmNnReuseSpirv64[] =
#include "gemm_nn_reuse_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmNnReuseSpirv[] = { gemmNnReuseSpirv32, gemmNnReuseSpirv64 };
static constexpr uint32_t gemmNnPackedSpirv32[] =
#include "gemm_nn_packed_spv.inc"
    ;
static constexpr uint32_t gemmNnPackedSpirv64[] =
#include "gemm_nn_packed_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmNnPackedSpirv[] = { gemmNnPackedSpirv32, gemmNnPackedSpirv64 };
static constexpr uint32_t gemmNnTailSpirv32[] =
#include "gemm_nn_tail_spv.inc"
    ;
static constexpr uint32_t gemmNnTailSpirv64[] =
#include "gemm_nn_tail_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmNnTailSpirv[] = { gemmNnTailSpirv32, gemmNnTailSpirv64 };
static constexpr uint32_t gemmNnK16Spirv32[] =
#include "gemm_nn_k16_spv.inc"
    ;
static constexpr uint32_t gemmNnK16Spirv64[] =
#include "gemm_nn_k16_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmNnK16Spirv[] = { gemmNnK16Spirv32, gemmNnK16Spirv64 };
static constexpr uint32_t gemmNnPlainSpirv32[] =
#include "gemm_nn_plain_spv.inc"
    ;
static constexpr uint32_t gemmNnPlainSpirv64[] =
#include "gemm_nn_plain_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmNnPlainSpirv[] = { gemmNnPlainSpirv32, gemmNnPlainSpirv64 };
static constexpr uint32_t gemmNnRegisterTileSpirv32[] =
#include "gemm_nn_register_tile_spv.inc"
    ;
static constexpr uint32_t gemmNnRegisterTileSpirv64[] =
#include "gemm_nn_register_tile_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmNnRegisterTileSpirv[] = { gemmNnRegisterTileSpirv32, gemmNnRegisterTileSpirv64 };
static constexpr uint32_t gemmNnVectorPanelSpirv32[] =
#include "gemm_nn_vector_panel_spv.inc"
    ;
static constexpr uint32_t gemmNnVectorPanelSpirv64[] =
#include "gemm_nn_vector_panel_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmNnVectorPanelSpirv[] = { gemmNnVectorPanelSpirv32, gemmNnVectorPanelSpirv64 };
static constexpr uint32_t gemmNnSquarePanelSpirv32[] =
#include "gemm_nn_square_panel_spv.inc"
    ;
static constexpr uint32_t gemmNnSquarePanelSpirv64[] =
#include "gemm_nn_square_panel_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmNnSquarePanelSpirv[] = { gemmNnSquarePanelSpirv32, gemmNnSquarePanelSpirv64 };
static constexpr uint32_t gemmNnRowPanelSpirv32[] =
#include "gemm_nn_row_panel_spv.inc"
    ;
static constexpr uint32_t gemmNnRowPanelSpirv64[] =
#include "gemm_nn_row_panel_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmNnRowPanelSpirv[] = { gemmNnRowPanelSpirv32, gemmNnRowPanelSpirv64 };
static constexpr uint32_t gemmNnShortRowPanelSpirv32[] =
#include "gemm_nn_short_row_panel_spv.inc"
    ;
static constexpr uint32_t gemmNnShortRowPanelSpirv64[] =
#include "gemm_nn_short_row_panel_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmNnShortRowPanelSpirv[] = { gemmNnShortRowPanelSpirv32, gemmNnShortRowPanelSpirv64 };
static constexpr uint32_t gemmNnShortRowAddressSpirv32[] =
#include "gemm_nn_short_row_panel_address_spv.inc"
    ;
static constexpr uint32_t gemmNnShortRowAddressSpirv64[] =
#include "gemm_nn_short_row_panel_address_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmNnShortRowAddressSpirv[] = { gemmNnShortRowAddressSpirv32, gemmNnShortRowAddressSpirv64 };
static constexpr uint32_t gemmNnColumnPanelSpirv32[] =
#include "gemm_nn_column_panel_spv.inc"
    ;
static constexpr uint32_t gemmNnColumnPanelSpirv64[] =
#include "gemm_nn_column_panel_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmNnColumnPanelSpirv[] = { gemmNnColumnPanelSpirv32, gemmNnColumnPanelSpirv64 };
static constexpr uint32_t gemmNnTallColumnPanelSpirv32[] =
#include "gemm_nn_tall_column_panel_spv.inc"
    ;
static constexpr uint32_t gemmNnTallColumnPanelSpirv64[] =
#include "gemm_nn_tall_column_panel_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmNnTallColumnPanelSpirv[] = { gemmNnTallColumnPanelSpirv32, gemmNnTallColumnPanelSpirv64 };
static constexpr uint32_t gemmNtShallowPanelSpirv32[] =
#include "gemm_nt_shallow_panel_spv.inc"
    ;
static constexpr uint32_t gemmNtShallowPanelSpirv64[] =
#include "gemm_nt_shallow_panel_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmNtShallowPanelSpirv[] = { gemmNtShallowPanelSpirv32, gemmNtShallowPanelSpirv64 };
static constexpr uint32_t gemmNtRegisterTileSpirv32[] =
#include "gemm_nt_register_tile_spv.inc"
    ;
static constexpr uint32_t gemmNtRegisterTileSpirv64[] =
#include "gemm_nt_register_tile_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmNtRegisterTileSpirv[] = { gemmNtRegisterTileSpirv32, gemmNtRegisterTileSpirv64 };
static constexpr uint32_t gemmNtWidePanelSpirv32[] =
#include "gemm_nt_wide_panel_spv.inc"
    ;
static constexpr uint32_t gemmNtWidePanelSpirv64[] =
#include "gemm_nt_wide_panel_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmNtWidePanelSpirv[] = { gemmNtWidePanelSpirv32, gemmNtWidePanelSpirv64 };
static constexpr uint32_t gemmNtSquarePanelSpirv32[] =
#include "gemm_nt_square_panel_spv.inc"
    ;
static constexpr uint32_t gemmNtSquarePanelSpirv64[] =
#include "gemm_nt_square_panel_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmNtSquarePanelSpirv[] = { gemmNtSquarePanelSpirv32, gemmNtSquarePanelSpirv64 };
static constexpr uint32_t gemmNtColumnPanelSpirv32[] =
#include "gemm_nt_column_panel_spv.inc"
    ;
static constexpr uint32_t gemmNtColumnPanelSpirv64[] =
#include "gemm_nt_column_panel_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmNtColumnPanelSpirv[] = { gemmNtColumnPanelSpirv32, gemmNtColumnPanelSpirv64 };
static constexpr uint32_t gemmNtCompactPanelSpirv32[] =
#include "gemm_nt_compact_panel_spv.inc"
    ;
static constexpr uint32_t gemmNtCompactPanelSpirv64[] =
#include "gemm_nt_compact_panel_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmNtCompactPanelSpirv[] = { gemmNtCompactPanelSpirv32, gemmNtCompactPanelSpirv64 };
static constexpr uint32_t gemmTnSpirv32[] =
#include "gemm_tn_spv.inc"
    ;
static constexpr uint32_t gemmTnSpirv64[] =
#include "gemm_tn_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmTnSpirv[] = { gemmTnSpirv32, gemmTnSpirv64 };
static constexpr uint32_t gemmBatchSpirv32[] =
#include "gemm_batch_spv.inc"
    ;
static constexpr uint32_t gemmBatchSpirv64[] =
#include "gemm_batch_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmBatchSpirv[] = { gemmBatchSpirv32, gemmBatchSpirv64 };
static constexpr uint32_t gemmBatchTailSpirv32[] =
#include "gemm_batch_tail_spv.inc"
    ;
static constexpr uint32_t gemmBatchTailSpirv64[] =
#include "gemm_batch_tail_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmBatchTailSpirv[] = { gemmBatchTailSpirv32, gemmBatchTailSpirv64 };
static constexpr uint32_t gemmSplitTallSpirv32[] =
#include "gemm_split_tall_spv.inc"
    ;
static constexpr uint32_t gemmSplitTallSpirv64[] =
#include "gemm_split_tall_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmSplitTallSpirv[] = { gemmSplitTallSpirv32, gemmSplitTallSpirv64 };
static constexpr uint32_t gemmSplitTallTnSpirv32[] =
#include "gemm_split_tall_tn_spv.inc"
    ;
static constexpr uint32_t gemmSplitTallTnSpirv64[] =
#include "gemm_split_tall_tn_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmSplitTallTnSpirv[] = { gemmSplitTallTnSpirv32, gemmSplitTallTnSpirv64 };
static constexpr uint32_t gemmSplitTallVectorSpirv32[] =
#include "gemm_split_tall_vector_spv.inc"
    ;
static constexpr uint32_t gemmSplitTallVectorSpirv64[] =
#include "gemm_split_tall_vector_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmSplitTallVectorSpirv[] = { gemmSplitTallVectorSpirv32, gemmSplitTallVectorSpirv64 };
static constexpr uint32_t gemmSplitTallTailSpirv32[] =
#include "gemm_split_tall_tail_spv.inc"
    ;
static constexpr uint32_t gemmSplitTallTailSpirv64[] =
#include "gemm_split_tall_tail_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmSplitTallTailSpirv[] = { gemmSplitTallTailSpirv32, gemmSplitTallTailSpirv64 };
static constexpr uint32_t gemmSplitWideSpirv32[] =
#include "gemm_split_wide_spv.inc"
    ;
static constexpr uint32_t gemmSplitWideSpirv64[] =
#include "gemm_split_wide_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmSplitWideSpirv[] = { gemmSplitWideSpirv32, gemmSplitWideSpirv64 };
static constexpr uint32_t gemmSplitCompactSpirv32[] =
#include "gemm_split_panel_32_spv.inc"
    ;
static constexpr uint32_t gemmSplitCompactSpirv64[] =
#include "gemm_split_panel_32_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmSplitCompactSpirv[] = { gemmSplitCompactSpirv32, gemmSplitCompactSpirv64 };
static constexpr uint32_t gemmSplitPanelSpirv32[] =
#include "gemm_split_panel_64_spv.inc"
    ;
static constexpr uint32_t gemmSplitPanelSpirv64[] =
#include "gemm_split_panel_64_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmSplitPanelSpirv[] = { gemmSplitPanelSpirv32, gemmSplitPanelSpirv64 };
static constexpr uint32_t gemmVectorCompactSpirv32[] =
#include "gemm_split_vector_32_spv.inc"
    ;
static constexpr uint32_t gemmVectorCompactSpirv64[] =
#include "gemm_split_vector_32_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmVectorCompactSpirv[] = { gemmVectorCompactSpirv32, gemmVectorCompactSpirv64 };
static constexpr uint32_t gemmVectorPanelSpirv32[] =
#include "gemm_split_vector_64_spv.inc"
    ;
static constexpr uint32_t gemmVectorPanelSpirv64[] =
#include "gemm_split_vector_64_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmVectorPanelSpirv[] = { gemmVectorPanelSpirv32, gemmVectorPanelSpirv64 };
static constexpr uint32_t gemmSplitRectSpirv32[] =
#include "gemm_split_rect_spv.inc"
    ;
static constexpr uint32_t gemmSplitRectSpirv64[] =
#include "gemm_split_rect_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmSplitRectSpirv[] = { gemmSplitRectSpirv32, gemmSplitRectSpirv64 };
static constexpr uint32_t gemmSplitSmallSpirv32[] =
#include "gemm_split_small_spv.inc"
    ;
static constexpr uint32_t gemmSplitSmallSpirv64[] =
#include "gemm_split_small_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmSplitSmallSpirv[] = { gemmSplitSmallSpirv32, gemmSplitSmallSpirv64 };
static constexpr uint32_t gemmSplitNnSpirv32[] =
#include "gemm_split_nn_spv.inc"
    ;
static constexpr uint32_t gemmSplitNnSpirv64[] =
#include "gemm_split_nn_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmSplitNnSpirv[] = { gemmSplitNnSpirv32, gemmSplitNnSpirv64 };
static constexpr uint32_t gemmSplitSpirv32[] =
#include "gemm_split_spv.inc"
    ;
static constexpr uint32_t gemmSplitSpirv64[] =
#include "gemm_split_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmSplitSpirv[] = { gemmSplitSpirv32, gemmSplitSpirv64 };
static constexpr uint32_t gemmMergeSpirv32[] =
#include "gemm_merge_spv.inc"
    ;
static constexpr uint32_t gemmMergeSpirv64[] =
#include "gemm_merge_index64_spv.inc"
    ;
const vkdnn::ShaderBinary gemmMergeSpirv[] = { gemmMergeSpirv32, gemmMergeSpirv64 };
static constexpr uint32_t convolutionSpirv32[] =
#include "convolution_spv.inc"
    ;
static constexpr uint32_t convolutionSpirv64[] =
#include "convolution_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionSpirv[] = { convolutionSpirv32, convolutionSpirv64 };
static constexpr uint32_t convolutionTileSpirv32[] =
#include "convolution_tile_spv.inc"
    ;
static constexpr uint32_t convolutionTileSpirv64[] =
#include "convolution_tile_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionTileSpirv[] = { convolutionTileSpirv32, convolutionTileSpirv64 };
static constexpr uint32_t convolutionDwSpirv32[] =
#include "convolution_dw_spv.inc"
    ;
static constexpr uint32_t convolutionDwSpirv64[] =
#include "convolution_dw_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDwSpirv[] = { convolutionDwSpirv32, convolutionDwSpirv64 };
static constexpr uint32_t convolutionDwShuffleSpirv32[] =
#include "convolution_dw_shuffle_spv.inc"
    ;
static constexpr uint32_t convolutionDwShuffleSpirv64[] =
#include "convolution_dw_shuffle_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDwShuffleSpirv[] = { convolutionDwShuffleSpirv32, convolutionDwShuffleSpirv64 };
static constexpr uint32_t convolutionFirstDwSpirv32[] =
#include "convolution_first_dw_spv.inc"
    ;
static constexpr uint32_t convolutionFirstDwSpirv64[] =
#include "convolution_first_dw_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionFirstDwSpirv[] = { convolutionFirstDwSpirv32, convolutionFirstDwSpirv64 };
static constexpr uint32_t convolutionDwPadPairedSpirv32[] =
#include "convolution_dw_pad_paired_spv.inc"
    ;
static constexpr uint32_t convolutionDwPadPairedSpirv64[] =
#include "convolution_dw_pad_paired_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDwPadPairedSpirv[] = { convolutionDwPadPairedSpirv32, convolutionDwPadPairedSpirv64 };
static constexpr uint32_t convolutionFirstFwdSpirv32[] =
#include "convolution_first_fwd_spv.inc"
    ;
static constexpr uint32_t convolutionFirstFwdSpirv64[] =
#include "convolution_first_fwd_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionFirstFwdSpirv[] = { convolutionFirstFwdSpirv32, convolutionFirstFwdSpirv64 };
static constexpr uint32_t convolutionStride2ProtoSpirv32[] =
#include "convolution_stride2_fwd_proto_spv.inc"
    ;
static constexpr uint32_t convolutionStride2ProtoSpirv64[] =
#include "convolution_stride2_fwd_proto_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionStride2ProtoSpirv[] = { convolutionStride2ProtoSpirv32, convolutionStride2ProtoSpirv64 };
static constexpr uint32_t padLocalRegisterSpirv32[] =
#include "pad_local_register_spv.inc"
    ;
static constexpr uint32_t padLocalRegisterSpirv64[] =
#include "pad_local_register_index64_spv.inc"
    ;
const vkdnn::ShaderBinary padLocalRegisterSpirv[] = { padLocalRegisterSpirv32, padLocalRegisterSpirv64 };
static constexpr uint32_t padLocalRegisterVec2Spirv32[] =
#include "pad_local_register_vec2_spv.inc"
    ;
static constexpr uint32_t padLocalRegisterVec2Spirv64[] =
#include "pad_local_register_vec2_index64_spv.inc"
    ;
const vkdnn::ShaderBinary padLocalRegisterVec2Spirv[] = { padLocalRegisterVec2Spirv32, padLocalRegisterVec2Spirv64 };
static constexpr uint32_t padLocalSpirv32[] =
#include "pad_local_spv.inc"
    ;
static constexpr uint32_t padLocalSpirv64[] =
#include "pad_local_index64_spv.inc"
    ;
const vkdnn::ShaderBinary padLocalSpirv[] = { padLocalSpirv32, padLocalSpirv64 };
static constexpr uint32_t convolutionDirectTiledSpirv32[] =
#include "convolution_direct_tiled_spv.inc"
    ;
static constexpr uint32_t convolutionDirectTiledSpirv64[] =
#include "convolution_direct_tiled_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDirectTiledSpirv[] = { convolutionDirectTiledSpirv32, convolutionDirectTiledSpirv64 };
static constexpr uint32_t convolutionDwRowReduceSpirv32[] =
#include "convolution_dw_row_reduce_spv.inc"
    ;
static constexpr uint32_t convolutionDwRowReduceSpirv64[] =
#include "convolution_dw_row_reduce_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDwRowReduceSpirv[] = { convolutionDwRowReduceSpirv32, convolutionDwRowReduceSpirv64 };
static constexpr uint32_t convolutionDwRowAlignedSpirv32[] =
#include "convolution_dw_row_aligned_spv.inc"
    ;
static constexpr uint32_t convolutionDwRowAlignedSpirv64[] =
#include "convolution_dw_row_aligned_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDwRowAlignedSpirv[] = { convolutionDwRowAlignedSpirv32, convolutionDwRowAlignedSpirv64 };
static constexpr uint32_t convolutionDxSplitChannelsSpirv32[] =
#include "convolution_dx_split_channels_spv.inc"
    ;
static constexpr uint32_t convolutionDxSplitChannelsSpirv64[] =
#include "convolution_dx_split_channels_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDxSplitChannelsSpirv[] = { convolutionDxSplitChannelsSpirv32, convolutionDxSplitChannelsSpirv64 };
static constexpr uint32_t convolutionWinogradSpirv32[] =
#include "convolution_winograd_spv.inc"
    ;
static constexpr uint32_t convolutionWinogradSpirv64[] =
#include "convolution_winograd_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionWinogradSpirv[] = { convolutionWinogradSpirv32, convolutionWinogradSpirv64 };
static constexpr uint32_t convolutionFwdLocalSpirv32[] =
#include "convolution_fwd_local_spv.inc"
    ;
static constexpr uint32_t convolutionFwdLocalSpirv64[] =
#include "convolution_fwd_local_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionFwdLocalSpirv[] = { convolutionFwdLocalSpirv32, convolutionFwdLocalSpirv64 };
static constexpr uint32_t convolutionDxLocalSpirv32[] =
#include "convolution_dx_local_spv.inc"
    ;
static constexpr uint32_t convolutionDxLocalSpirv64[] =
#include "convolution_dx_local_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDxLocalSpirv[] = { convolutionDxLocalSpirv32, convolutionDxLocalSpirv64 };
static constexpr uint32_t convolutionDxF43WeightsSpirv32[] =
#include "dx_f43_weights_spv.inc"
    ;
static constexpr uint32_t convolutionDxF43WeightsSpirv64[] =
#include "dx_f43_weights_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDxF43WeightsSpirv[] = { convolutionDxF43WeightsSpirv32, convolutionDxF43WeightsSpirv64 };
static constexpr uint32_t convolutionDxF43Spirv32[] =
#include "dx_f43_spv.inc"
    ;
static constexpr uint32_t convolutionDxF43Spirv64[] =
#include "dx_f43_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDxF43Spirv[] = { convolutionDxF43Spirv32, convolutionDxF43Spirv64 };
static constexpr uint32_t convolutionPrecompSpirv32[] =
#include "convolution_precomp_spv.inc"
    ;
static constexpr uint32_t convolutionPrecompSpirv64[] =
#include "convolution_precomp_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionPrecompSpirv[] = { convolutionPrecompSpirv32, convolutionPrecompSpirv64 };
static constexpr uint32_t convolutionDwStrideDirectWideSpirv32[] =
#include "convolution_dw_stride_direct_wide_spv.inc"
    ;
static constexpr uint32_t convolutionDwStrideDirectWideSpirv64[] =
#include "convolution_dw_stride_direct_wide_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDwStrideDirectWideSpirv[] = { convolutionDwStrideDirectWideSpirv32, convolutionDwStrideDirectWideSpirv64 };
static constexpr uint32_t convolutionDwStrideSlimSpirv32[] =
#include "convolution_dw_stride_slim_spv.inc"
    ;
static constexpr uint32_t convolutionDwStrideSlimSpirv64[] =
#include "convolution_dw_stride_slim_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDwStrideSlimSpirv[] = { convolutionDwStrideSlimSpirv32, convolutionDwStrideSlimSpirv64 };
static constexpr uint32_t convolutionDwStrideRgbPanelSpirv32[] =
#include "convolution_dw_stride_rgb_panel_spv.inc"
    ;
static constexpr uint32_t convolutionDwStrideRgbPanelSpirv64[] =
#include "convolution_dw_stride_rgb_panel_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDwStrideRgbPanelSpirv[] = { convolutionDwStrideRgbPanelSpirv32, convolutionDwStrideRgbPanelSpirv64 };
static constexpr uint32_t convolutionDwStridePackedMergeSpirv32[] =
#include "convolution_dw_stride_packed_merge_spv.inc"
    ;
static constexpr uint32_t convolutionDwStridePackedMergeSpirv64[] =
#include "convolution_dw_stride_packed_merge_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDwStridePackedMergeSpirv[] = { convolutionDwStridePackedMergeSpirv32, convolutionDwStridePackedMergeSpirv64 };
static constexpr uint32_t convolutionDwStrideChannelVectorSpirv32[] =
#include "convolution_dw_stride_channel_vector_spv.inc"
    ;
static constexpr uint32_t convolutionDwStrideChannelVectorSpirv64[] =
#include "convolution_dw_stride_channel_vector_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDwStrideChannelVectorSpirv[] = { convolutionDwStrideChannelVectorSpirv32, convolutionDwStrideChannelVectorSpirv64 };
static constexpr uint32_t convolutionDwStrideVectorPartialSpirv32[] =
#include "convolution_dw_stride_vector_partial_spv.inc"
    ;
static constexpr uint32_t convolutionDwStrideVectorPartialSpirv64[] =
#include "convolution_dw_stride_vector_partial_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDwStrideVectorPartialSpirv[] = { convolutionDwStrideVectorPartialSpirv32, convolutionDwStrideVectorPartialSpirv64 };
static constexpr uint32_t convolutionDwStrideTapMergeSpirv32[] =
#include "convolution_dw_stride_tap_merge_spv.inc"
    ;
static constexpr uint32_t convolutionDwStrideTapMergeSpirv64[] =
#include "convolution_dw_stride_tap_merge_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDwStrideTapMergeSpirv[] = { convolutionDwStrideTapMergeSpirv32, convolutionDwStrideTapMergeSpirv64 };
static constexpr uint32_t convolutionDwStrideTransposeMergeSpirv32[] =
#include "convolution_dw_stride_transpose_merge_spv.inc"
    ;
static constexpr uint32_t convolutionDwStrideTransposeMergeSpirv64[] =
#include "convolution_dw_stride_transpose_merge_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDwStrideTransposeMergeSpirv[] = { convolutionDwStrideTransposeMergeSpirv32, convolutionDwStrideTransposeMergeSpirv64 };
static constexpr uint32_t convolutionStrideForwardPanelSpirv32[] =
#include "convolution_stride_forward_panel_spv.inc"
    ;
static constexpr uint32_t convolutionStrideForwardPanelSpirv64[] =
#include "convolution_stride_forward_panel_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionStrideForwardPanelSpirv[] = { convolutionStrideForwardPanelSpirv32, convolutionStrideForwardPanelSpirv64 };
static constexpr uint32_t convolutionStride2DenseSpirv32[] =
#include "convolution_stride2_dense_spv.inc"
    ;
static constexpr uint32_t convolutionStride2DenseSpirv64[] =
#include "convolution_stride2_dense_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionStride2DenseSpirv[] = { convolutionStride2DenseSpirv32, convolutionStride2DenseSpirv64 };
static constexpr uint32_t convolutionStride2DenseShortSpirv32[] =
#include "convolution_stride2_dense_short_spv.inc"
    ;
static constexpr uint32_t convolutionStride2DenseShortSpirv64[] =
#include "convolution_stride2_dense_short_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionStride2DenseShortSpirv[] = { convolutionStride2DenseShortSpirv32, convolutionStride2DenseShortSpirv64 };
static constexpr uint32_t convolutionStride2WinogradSpirv32[] =
#include "convolution_stride2_winograd_spv.inc"
    ;
static constexpr uint32_t convolutionStride2WinogradSpirv64[] =
#include "convolution_stride2_winograd_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionStride2WinogradSpirv[] = { convolutionStride2WinogradSpirv32, convolutionStride2WinogradSpirv64 };
static constexpr uint32_t convolutionStrideForwardBlockSpirv32[] =
#include "convolution_stride_forward_block_spv.inc"
    ;
static constexpr uint32_t convolutionStrideForwardBlockSpirv64[] =
#include "convolution_stride_forward_block_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionStrideForwardBlockSpirv[] = { convolutionStrideForwardBlockSpirv32, convolutionStrideForwardBlockSpirv64 };
static constexpr uint32_t convolutionStrideForwardPackedSpirv32[] =
#include "convolution_stride_forward_packed_spv.inc"
    ;
static constexpr uint32_t convolutionStrideForwardPackedSpirv64[] =
#include "convolution_stride_forward_packed_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionStrideForwardPackedSpirv[] = { convolutionStrideForwardPackedSpirv32, convolutionStrideForwardPackedSpirv64 };
static constexpr uint32_t convolutionDxCropRgbSpirv32[] =
#include "convolution_dx_crop_rgb_spv.inc"
    ;
static constexpr uint32_t convolutionDxCropRgbSpirv64[] =
#include "convolution_dx_crop_rgb_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDxCropRgbSpirv[] = { convolutionDxCropRgbSpirv32, convolutionDxCropRgbSpirv64 };
static constexpr uint32_t convolutionCropRgbSpirv32[] =
#include "convolution_crop_rgb_spv.inc"
    ;
static constexpr uint32_t convolutionCropRgbSpirv64[] =
#include "convolution_crop_rgb_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionCropRgbSpirv[] = { convolutionCropRgbSpirv32, convolutionCropRgbSpirv64 };
static constexpr uint32_t convolutionStrideForwardRgbSpirv32[] =
#include "convolution_stride_forward_rgb_spv.inc"
    ;
static constexpr uint32_t convolutionStrideForwardRgbSpirv64[] =
#include "convolution_stride_forward_rgb_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionStrideForwardRgbSpirv[] = { convolutionStrideForwardRgbSpirv32, convolutionStrideForwardRgbSpirv64 };
static constexpr uint32_t convolutionDxStrideOrderedPhaseSpirv32[] =
#include "convolution_dx_stride_ordered_phase_spv.inc"
    ;
static constexpr uint32_t convolutionDxStrideOrderedPhaseSpirv64[] =
#include "convolution_dx_stride_ordered_phase_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDxStrideOrderedPhaseSpirv[] = { convolutionDxStrideOrderedPhaseSpirv32, convolutionDxStrideOrderedPhaseSpirv64 };
static constexpr uint32_t convolutionDxStrideCompactPhaseSpirv32[] =
#include "convolution_dx_stride_compact_phase_spv.inc"
    ;
static constexpr uint32_t convolutionDxStrideCompactPhaseSpirv64[] =
#include "convolution_dx_stride_compact_phase_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDxStrideCompactPhaseSpirv[] = { convolutionDxStrideCompactPhaseSpirv32, convolutionDxStrideCompactPhaseSpirv64 };
static constexpr uint32_t convolutionDxStridePackedPhaseSpirv32[] =
#include "convolution_dx_stride_packed_phase_spv.inc"
    ;
static constexpr uint32_t convolutionDxStridePackedPhaseSpirv64[] =
#include "convolution_dx_stride_packed_phase_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDxStridePackedPhaseSpirv[] = { convolutionDxStridePackedPhaseSpirv32, convolutionDxStridePackedPhaseSpirv64 };
static constexpr uint32_t convolutionDxStride2GroupedSpirv32[] =
#include "convolution_dx_stride2_grouped_spv.inc"
    ;
static constexpr uint32_t convolutionDxStride2GroupedSpirv64[] =
#include "convolution_dx_stride2_grouped_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDxStride2GroupedSpirv[] = { convolutionDxStride2GroupedSpirv32, convolutionDxStride2GroupedSpirv64 };
static constexpr uint32_t convolutionDxPatchFoldSpirv32[] =
#include "convolution_dx_patch_fold_spv.inc"
    ;
static constexpr uint32_t convolutionDxPatchFoldSpirv64[] =
#include "convolution_dx_patch_fold_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDxPatchFoldSpirv[] = { convolutionDxPatchFoldSpirv32, convolutionDxPatchFoldSpirv64 };
static constexpr uint32_t convolutionDxStride2PackedSpirv32[] =
#include "convolution_dx_stride2_packed_spv.inc"
    ;
static constexpr uint32_t convolutionDxStride2PackedSpirv64[] =
#include "convolution_dx_stride2_packed_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDxStride2PackedSpirv[] = { convolutionDxStride2PackedSpirv32, convolutionDxStride2PackedSpirv64 };
static constexpr uint32_t convolutionDxStride2PhaseWideSpirv32[] =
#include "convolution_dx_stride2_phase_wide_spv.inc"
    ;
static constexpr uint32_t convolutionDxStride2PhaseWideSpirv64[] =
#include "convolution_dx_stride2_phase_wide_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDxStride2PhaseWideSpirv[] = { convolutionDxStride2PhaseWideSpirv32, convolutionDxStride2PhaseWideSpirv64 };
static constexpr uint32_t convolutionDxStride2PhaseLongSpirv32[] =
#include "convolution_dx_stride2_phase_long_spv.inc"
    ;
static constexpr uint32_t convolutionDxStride2PhaseLongSpirv64[] =
#include "convolution_dx_stride2_phase_long_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDxStride2PhaseLongSpirv[] = { convolutionDxStride2PhaseLongSpirv32, convolutionDxStride2PhaseLongSpirv64 };
static constexpr uint32_t convolutionDwStride2DepthwiseSpirv32[] =
#include "convolution_dw_stride2_depthwise_spv.inc"
    ;
static constexpr uint32_t convolutionDwStride2DepthwiseSpirv64[] =
#include "convolution_dw_stride2_depthwise_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDwStride2DepthwiseSpirv[] = { convolutionDwStride2DepthwiseSpirv32, convolutionDwStride2DepthwiseSpirv64 };
static constexpr uint32_t convolutionDwDepthwise3Spirv32[] =
#include "convolution_dw_depthwise3_spv.inc"
    ;
static constexpr uint32_t convolutionDwDepthwise3Spirv64[] =
#include "convolution_dw_depthwise3_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDwDepthwise3Spirv[] = { convolutionDwDepthwise3Spirv32, convolutionDwDepthwise3Spirv64 };
static constexpr uint32_t convolutionDwHorizontalStripSpirv32[] =
#include "convolution_dw_horizontal_strip_spv.inc"
    ;
static constexpr uint32_t convolutionDwHorizontalStripSpirv64[] =
#include "convolution_dw_horizontal_strip_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDwHorizontalStripSpirv[] = { convolutionDwHorizontalStripSpirv32, convolutionDwHorizontalStripSpirv64 };
static constexpr uint32_t convolutionDwPlaneTileSpirv32[] =
#include "convolution_dw_plane_tile_spv.inc"
    ;
static constexpr uint32_t convolutionDwPlaneTileSpirv64[] =
#include "convolution_dw_plane_tile_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDwPlaneTileSpirv[] = { convolutionDwPlaneTileSpirv32, convolutionDwPlaneTileSpirv64 };
static constexpr uint32_t convolutionDwGroupPanelSpirv32[] =
#include "convolution_dw_group_panel_spv.inc"
    ;
static constexpr uint32_t convolutionDwGroupPanelSpirv64[] =
#include "convolution_dw_group_panel_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDwGroupPanelSpirv[] = { convolutionDwGroupPanelSpirv32, convolutionDwGroupPanelSpirv64 };
static constexpr uint32_t convolutionDwSlidingRowsSpirv32[] =
#include "convolution_dw_sliding_rows_spv.inc"
    ;
static constexpr uint32_t convolutionDwSlidingRowsSpirv64[] =
#include "convolution_dw_sliding_rows_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDwSlidingRowsSpirv[] = { convolutionDwSlidingRowsSpirv32, convolutionDwSlidingRowsSpirv64 };
static constexpr uint32_t convolutionDwWaveRowsSpirv32[] =
#include "convolution_dw_wave_rows_spv.inc"
    ;
static constexpr uint32_t convolutionDwWaveRowsSpirv64[] =
#include "convolution_dw_wave_rows_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDwWaveRowsSpirv[] = { convolutionDwWaveRowsSpirv32, convolutionDwWaveRowsSpirv64 };
static constexpr uint32_t convolutionDwWaveRowsWideSpirv32[] =
#include "convolution_dw_wave_rows_wide_spv.inc"
    ;
static constexpr uint32_t convolutionDwWaveRowsWideSpirv64[] =
#include "convolution_dw_wave_rows_wide_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDwWaveRowsWideSpirv[] = { convolutionDwWaveRowsWideSpirv32, convolutionDwWaveRowsWideSpirv64 };
static constexpr uint32_t convolutionDwStripeSpirv32[] =
#include "convolution_dw_stripe_spv.inc"
    ;
static constexpr uint32_t convolutionDwStripeSpirv64[] =
#include "convolution_dw_stripe_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDwStripeSpirv[] = { convolutionDwStripeSpirv32, convolutionDwStripeSpirv64 };
static constexpr uint32_t convolutionStrideBandSpirv32[] =
#include "convolution_stride_band_spv.inc"
    ;
static constexpr uint32_t convolutionStrideBandSpirv64[] =
#include "convolution_stride_band_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionStrideBandSpirv[] = { convolutionStrideBandSpirv32, convolutionStrideBandSpirv64 };
static constexpr uint32_t convolutionForwardGroup4Spirv32[] =
#include "convolution_forward_group4_spv.inc"
    ;
static constexpr uint32_t convolutionForwardGroup4Spirv64[] =
#include "convolution_forward_group4_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionForwardGroup4Spirv[] = { convolutionForwardGroup4Spirv32, convolutionForwardGroup4Spirv64 };
static constexpr uint32_t convolutionDxWideWindowSpirv32[] =
#include "convolution_dx_wide_window_spv.inc"
    ;
static constexpr uint32_t convolutionDxWideWindowSpirv64[] =
#include "convolution_dx_wide_window_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDxWideWindowSpirv[] = { convolutionDxWideWindowSpirv32, convolutionDxWideWindowSpirv64 };
static constexpr uint32_t convolutionForwardWindowSpirv32[] =
#include "convolution_forward_window_spv.inc"
    ;
static constexpr uint32_t convolutionForwardWindowSpirv64[] =
#include "convolution_forward_window_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionForwardWindowSpirv[] = { convolutionForwardWindowSpirv32, convolutionForwardWindowSpirv64 };
static constexpr uint32_t convolutionDxNarrowPairSpirv32[] =
#include "convolution_dx_narrow_pair_spv.inc"
    ;
static constexpr uint32_t convolutionDxNarrowPairSpirv64[] =
#include "convolution_dx_narrow_pair_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDxNarrowPairSpirv[] = { convolutionDxNarrowPairSpirv32, convolutionDxNarrowPairSpirv64 };
static constexpr uint32_t convolutionDxPhaseQuadSpirv32[] =
#include "convolution_dx_phase_quad_spv.inc"
    ;
static constexpr uint32_t convolutionDxPhaseQuadSpirv64[] =
#include "convolution_dx_phase_quad_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDxPhaseQuadSpirv[] = { convolutionDxPhaseQuadSpirv32, convolutionDxPhaseQuadSpirv64 };
static constexpr uint32_t convolutionDxPhasePairSpirv32[] =
#include "convolution_dx_phase_pair_spv.inc"
    ;
static constexpr uint32_t convolutionDxPhasePairSpirv64[] =
#include "convolution_dx_phase_pair_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDxPhasePairSpirv[] = { convolutionDxPhasePairSpirv32, convolutionDxPhasePairSpirv64 };
static constexpr uint32_t convolutionShallowPairSpirv32[] =
#include "convolution_shallow_pair_spv.inc"
    ;
static constexpr uint32_t convolutionShallowPairSpirv64[] =
#include "convolution_shallow_pair_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionShallowPairSpirv[] = { convolutionShallowPairSpirv32, convolutionShallowPairSpirv64 };
static constexpr uint32_t convolutionBatchPairSpirv32[] =
#include "convolution_batch_pair_spv.inc"
    ;
static constexpr uint32_t convolutionBatchPairSpirv64[] =
#include "convolution_batch_pair_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionBatchPairSpirv[] = { convolutionBatchPairSpirv32, convolutionBatchPairSpirv64 };
static constexpr uint32_t convolutionHorizontalVectorSpirv32[] =
#include "convolution_horizontal_vector_spv.inc"
    ;
static constexpr uint32_t convolutionHorizontalVectorSpirv64[] =
#include "convolution_horizontal_vector_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionHorizontalVectorSpirv[] = { convolutionHorizontalVectorSpirv32, convolutionHorizontalVectorSpirv64 };
static constexpr uint32_t convolutionNarrowWinogradSpirv32[] =
#include "convolution_narrow_winograd_spv.inc"
    ;
static constexpr uint32_t convolutionNarrowWinogradSpirv64[] =
#include "convolution_narrow_winograd_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionNarrowWinogradSpirv[] = { convolutionNarrowWinogradSpirv32, convolutionNarrowWinogradSpirv64 };
static constexpr uint32_t convolutionSlidingRowsSpirv32[] =
#include "convolution_sliding_rows_spv.inc"
    ;
static constexpr uint32_t convolutionSlidingRowsSpirv64[] =
#include "convolution_sliding_rows_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionSlidingRowsSpirv[] = { convolutionSlidingRowsSpirv32, convolutionSlidingRowsSpirv64 };
static constexpr uint32_t convolutionGroupPatchSpirv32[] =
#include "convolution_group_patch_spv.inc"
    ;
static constexpr uint32_t convolutionGroupPatchSpirv64[] =
#include "convolution_group_patch_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionGroupPatchSpirv[] = { convolutionGroupPatchSpirv32, convolutionGroupPatchSpirv64 };
static constexpr uint32_t convolutionGroupPairSpirv32[] =
#include "convolution_group_pair_spv.inc"
    ;
static constexpr uint32_t convolutionGroupPairSpirv64[] =
#include "convolution_group_pair_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionGroupPairSpirv[] = { convolutionGroupPairSpirv32, convolutionGroupPairSpirv64 };
static constexpr uint32_t convolutionShallowPatchSpirv32[] =
#include "convolution_shallow_patch_spv.inc"
    ;
static constexpr uint32_t convolutionShallowPatchSpirv64[] =
#include "convolution_shallow_patch_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionShallowPatchSpirv[] = { convolutionShallowPatchSpirv32, convolutionShallowPatchSpirv64 };
static constexpr uint32_t convolutionHorizontalRowSpirv32[] =
#include "convolution_horizontal_row_spv.inc"
    ;
static constexpr uint32_t convolutionHorizontalRowSpirv64[] =
#include "convolution_horizontal_row_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionHorizontalRowSpirv[] = { convolutionHorizontalRowSpirv32, convolutionHorizontalRowSpirv64 };
static constexpr uint32_t convolutionDxStride2PhaseSpirv32[] =
#include "convolution_dx_stride2_phase_spv.inc"
    ;
static constexpr uint32_t convolutionDxStride2PhaseSpirv64[] =
#include "convolution_dx_stride2_phase_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDxStride2PhaseSpirv[] = { convolutionDxStride2PhaseSpirv32, convolutionDxStride2PhaseSpirv64 };
static constexpr uint32_t convolutionPatchSmallSpirv32[] =
#include "convolution_patch_small_spv.inc"
    ;
static constexpr uint32_t convolutionPatchSmallSpirv64[] =
#include "convolution_patch_small_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionPatchSmallSpirv[] = { convolutionPatchSmallSpirv32, convolutionPatchSmallSpirv64 };
static constexpr uint32_t convolutionDwPatchSmallSpirv32[] =
#include "convolution_dw_patch_small_spv.inc"
    ;
static constexpr uint32_t convolutionDwPatchSmallSpirv64[] =
#include "convolution_dw_patch_small_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDwPatchSmallSpirv[] = { convolutionDwPatchSmallSpirv32, convolutionDwPatchSmallSpirv64 };
static constexpr uint32_t convolutionPatchPanelSpirv32[] =
#include "convolution_patch_panel_spv.inc"
    ;
static constexpr uint32_t convolutionPatchPanelSpirv64[] =
#include "convolution_patch_panel_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionPatchPanelSpirv[] = { convolutionPatchPanelSpirv32, convolutionPatchPanelSpirv64 };
static constexpr uint32_t convolutionSpatialPanelSpirv32[] =
#include "convolution_spatial_panel_spv.inc"
    ;
static constexpr uint32_t convolutionSpatialPanelSpirv64[] =
#include "convolution_spatial_panel_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionSpatialPanelSpirv[] = { convolutionSpatialPanelSpirv32, convolutionSpatialPanelSpirv64 };
static constexpr uint32_t convolutionDxStrideRgbSpirv32[] =
#include "convolution_dx_stride_rgb_spv.inc"
    ;
static constexpr uint32_t convolutionDxStrideRgbSpirv64[] =
#include "convolution_dx_stride_rgb_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDxStrideRgbSpirv[] = { convolutionDxStrideRgbSpirv32, convolutionDxStrideRgbSpirv64 };
static constexpr uint32_t convolutionDwProductSpirv32[] =
#include "convolution_dw_product_spv.inc"
    ;
static constexpr uint32_t convolutionDwProductSpirv64[] =
#include "convolution_dw_product_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDwProductSpirv[] = { convolutionDwProductSpirv32, convolutionDwProductSpirv64 };
static constexpr uint32_t convolutionDwFoldSpirv32[] =
#include "convolution_dw_fold_spv.inc"
    ;
static constexpr uint32_t convolutionDwFoldSpirv64[] =
#include "convolution_dw_fold_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDwFoldSpirv[] = { convolutionDwFoldSpirv32, convolutionDwFoldSpirv64 };
static constexpr uint32_t convolutionDwComponentBlockSpirv32[] =
#include "convolution_dw_component_block_spv.inc"
    ;
static constexpr uint32_t convolutionDwComponentBlockSpirv64[] =
#include "convolution_dw_component_block_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDwComponentBlockSpirv[] = { convolutionDwComponentBlockSpirv32, convolutionDwComponentBlockSpirv64 };
static constexpr uint32_t convolutionDxRgbWindowSpirv32[] =
#include "convolution_dx_rgb_window_spv.inc"
    ;
static constexpr uint32_t convolutionDxRgbWindowSpirv64[] =
#include "convolution_dx_rgb_window_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDxRgbWindowSpirv[] = { convolutionDxRgbWindowSpirv32, convolutionDxRgbWindowSpirv64 };
static constexpr uint32_t convolutionDwRgbWindowSpirv32[] =
#include "convolution_dw_rgb_window_spv.inc"
    ;
static constexpr uint32_t convolutionDwRgbWindowSpirv64[] =
#include "convolution_dw_rgb_window_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDwRgbWindowSpirv[] = { convolutionDwRgbWindowSpirv32, convolutionDwRgbWindowSpirv64 };
static constexpr uint32_t convolutionDxStrideWeightPanelSpirv32[] =
#include "convolution_dx_stride_weight_panel_spv.inc"
    ;
static constexpr uint32_t convolutionDxStrideWeightPanelSpirv64[] =
#include "convolution_dx_stride_weight_panel_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDxStrideWeightPanelSpirv[] = { convolutionDxStrideWeightPanelSpirv32, convolutionDxStrideWeightPanelSpirv64 };
static constexpr uint32_t convolutionImplicitBackwardSpirv32[] =
#include "convolution_implicit_backward_spv.inc"
    ;
static constexpr uint32_t convolutionImplicitBackwardSpirv64[] =
#include "convolution_implicit_backward_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionImplicitBackwardSpirv[] = { convolutionImplicitBackwardSpirv32, convolutionImplicitBackwardSpirv64 };
static constexpr uint32_t convolutionDwWinogradFusedSpirv32[] =
#include "convolution_dw_winograd_fused_spv.inc"
    ;
static constexpr uint32_t convolutionDwWinogradFusedSpirv64[] =
#include "convolution_dw_winograd_fused_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDwWinogradFusedSpirv[] = { convolutionDwWinogradFusedSpirv32, convolutionDwWinogradFusedSpirv64 };
static constexpr uint32_t convolutionDwWinogradFusedPairedSpirv32[] =
#include "convolution_dw_winograd_fused_paired_spv.inc"
    ;
static constexpr uint32_t convolutionDwWinogradFusedPairedSpirv64[] =
#include "convolution_dw_winograd_fused_paired_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDwWinogradFusedPairedSpirv[] = { convolutionDwWinogradFusedPairedSpirv32, convolutionDwWinogradFusedPairedSpirv64 };
static constexpr uint32_t convolutionPointDwSubgroupSpirv32[] =
#include "convolution_point_dw_subgroup_spv.inc"
    ;
static constexpr uint32_t convolutionPointDwSubgroupSpirv64[] =
#include "convolution_point_dw_subgroup_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionPointDwSubgroupSpirv[] = { convolutionPointDwSubgroupSpirv32, convolutionPointDwSubgroupSpirv64 };
static constexpr uint32_t convolutionPointPanelSpirv32[] =
#include "convolution_point_panel_spv.inc"
    ;
static constexpr uint32_t convolutionPointPanelSpirv64[] =
#include "convolution_point_panel_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionPointPanelSpirv[] = { convolutionPointPanelSpirv32, convolutionPointPanelSpirv64 };
static constexpr uint32_t convolutionPointDxTransposeSpirv32[] =
#include "convolution_point_dx_transpose_spv.inc"
    ;
static constexpr uint32_t convolutionPointDxTransposeSpirv64[] =
#include "convolution_point_dx_transpose_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionPointDxTransposeSpirv[] = { convolutionPointDxTransposeSpirv32, convolutionPointDxTransposeSpirv64 };
static constexpr uint32_t convolutionScalarSpirv32[] =
#include "point_scalar_spv.inc"
    ;
static constexpr uint32_t convolutionScalarSpirv64[] =
#include "point_scalar_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionScalarSpirv[] = { convolutionScalarSpirv32, convolutionScalarSpirv64 };
static constexpr uint32_t convolutionPointBatchSpirv32[] =
#include "convolution_point_batch_spv.inc"
    ;
static constexpr uint32_t convolutionPointBatchSpirv64[] =
#include "convolution_point_batch_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionPointBatchSpirv[] = { convolutionPointBatchSpirv32, convolutionPointBatchSpirv64 };
static constexpr uint32_t convolutionPointWideSpirv32[] =
#include "convolution_point_wide_spv.inc"
    ;
static constexpr uint32_t convolutionPointWideSpirv64[] =
#include "convolution_point_wide_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionPointWideSpirv[] = { convolutionPointWideSpirv32, convolutionPointWideSpirv64 };
static constexpr uint32_t convolutionPointBatchFilterSpirv32[] =
#include "convolution_point_batch_filter_spv.inc"
    ;
static constexpr uint32_t convolutionPointBatchFilterSpirv64[] =
#include "convolution_point_batch_filter_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionPointBatchFilterSpirv[] = { convolutionPointBatchFilterSpirv32, convolutionPointBatchFilterSpirv64 };
static constexpr uint32_t convolutionDwFusedSpirv32[] =
#include "convolution_dw_fused_spv.inc"
    ;
static constexpr uint32_t convolutionDwFusedSpirv64[] =
#include "convolution_dw_fused_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDwFusedSpirv[] = { convolutionDwFusedSpirv32, convolutionDwFusedSpirv64 };
static constexpr uint32_t convolutionDwPairedSpirv32[] =
#include "convolution_dw_paired_spv.inc"
    ;
static constexpr uint32_t convolutionDwPairedSpirv64[] =
#include "convolution_dw_paired_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionDwPairedSpirv[] = { convolutionDwPairedSpirv32, convolutionDwPairedSpirv64 };
static constexpr uint32_t convolutionFftSpirv32[] =
#include "convolution_fft_spv.inc"
    ;
static constexpr uint32_t convolutionFftSpirv64[] =
#include "convolution_fft_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convolutionFftSpirv[] = { convolutionFftSpirv32, convolutionFftSpirv64 };

using namespace vkdnn;

uint32_t phasePairChannels(const ConvolutionParams& p)
{
    // Eight channels per pair keep the square stride-two kernels within a short register panel.
    if (p.sh == 2 && p.sw == 2 && p.kh == p.kw && (p.kh == 4 || p.kh == 7)) { return 8; }
    // Reduce register pressure for long, narrow stride phases.
    if (p.sh == 2 && p.sw == 2 && p.fc >= 96 && std::min(p.kh, p.kw) == 4 && std::max(p.kh, p.kw) >= 8) { return 12; }
    return (p.fc + 13) / 14 == (p.fc + 15) / 16 ? 14 : 16;
}

// Wide stride-two dW reuses a padded input tile across eight filters per wave.
// Keep four waves for partial panels and for the larger 7x7 register footprint.
uint32_t wideRowThreads(const ConvolutionParams& p, const VkPhysicalDeviceLimits& limits)
{
    if (p.kh == 5 && p.kw == 3) { return 256; }
    if (p.kh == 10) { return 448; }
    if (p.kh == 5 && p.w >= 24) { return 320; }
    if (p.sh == 1 && p.sw == 1) { return 128; }
    const bool fullPanel = p.kh == 5 && p.k % 64 == 0 && p.fc >= 112;
    if (fullPanel && limits.maxComputeWorkGroupInvocations >= 512 && limits.maxComputeWorkGroupSize[0] >= 512) { return 512; }
    return 256;
}

static VkResult submitQueue(ContextHandle context, const VkSubmitInfo* submit, VkFence fence)
{
    if (context->queueMutex)
    {
        std::lock_guard<std::mutex> lock(*context->queueMutex);
        return vkQueueSubmit(context->queue, 1, submit, fence);
    }
    return vkQueueSubmit(context->queue, 1, submit, fence);
}

static vkdnnError_t flushSubmissions(ContextHandle context)
{
    if (!context->queuedSubmissionCount) { return vkdnnSuccess; }
    VkCommandBuffer command = context->queuedSubmissions[0]->command;
    VkFence fence = context->queuedSubmissions[0]->fence;
    VkMemoryBarrier barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    auto result = vkEndCommandBuffer(command);
    if (result == VK_ERROR_DEVICE_LOST) { return vkdnnErrorDeviceLost; }
    if (result != VK_SUCCESS) { return vkdnnErrorUnknown; }
    result = vkResetFences(context->device, 1, &fence);
    if (result == VK_ERROR_DEVICE_LOST) { return vkdnnErrorDeviceLost; }
    if (result != VK_SUCCESS) { return vkdnnErrorUnknown; }
    VkSubmitInfo submit{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &command;
    result = submitQueue(context, &submit, fence);
    if (result == VK_ERROR_DEVICE_LOST) { return vkdnnErrorDeviceLost; }
    if (result == VK_ERROR_OUT_OF_DEVICE_MEMORY || result == VK_ERROR_OUT_OF_HOST_MEMORY) { return vkdnnErrorMemoryAllocation; }
    if (result != VK_SUCCESS) { return vkdnnErrorUnknown; }
    for (uint32_t index = 0; index < context->queuedSubmissionCount; ++index)
    {
        context->queuedSubmissions[index]->completionFence = fence;
    }
    context->queuedSubmissionCount = 0;
    return vkdnnSuccess;
}

static constexpr uint32_t maxComputeBindings = 32;
static constexpr uint32_t convertDataSpirv32[] =
#include "convert_data_spv.inc"
    ;
static constexpr uint32_t convertDataSpirv64[] =
#include "convert_data_index64_spv.inc"
    ;
const vkdnn::ShaderBinary convertDataSpirv[] = { convertDataSpirv32, convertDataSpirv64 };

vkdnnError_t dispatchBuffers(ContextHandle context, vkdnnMemory_t* memory, uint32_t bufferCount,
    const vkdnn::ShaderBinary* code, const void* params, uint32_t paramSize, uint32_t groups, uint32_t groupsY,
    uint32_t tileExtent, const DispatchClear* clear, uint32_t secondSpecialization, uint32_t thirdSpecialization, bool specializeTransform, uint32_t fourthSpecialization)
{
    VKDNN_PROFILE_SCOPE("stage.dispatch_total");
    const auto& properties = context->properties;
    if (clear && (clear->binding >= bufferCount || !clear->bytes || (clear->offset | clear->bytes) % 4 || clear->offset > memory[clear->binding]->size || clear->bytes > memory[clear->binding]->size - clear->offset))
    {
        return vkdnnErrorInvalidValue;
    }
    if (paramSize > properties.limits.maxPushConstantsSize
        || groups > properties.limits.maxComputeWorkGroupCount[0]
        || groupsY > properties.limits.maxComputeWorkGroupCount[1])
    {
        return vkdnnErrorNotSupported;
    }
    auto descriptorRange = [&](uint32_t i)
    {
        // Packed conversions and BF16 GEMM access the containing word of the final halfword.
        if ((code == gemmBf16Spirv && i < 2) || code == convertDataSpirv) { return (memory[i]->size + 3) & ~VkDeviceSize(3); }
        return memory[i]->size;
    };
    // Every binding participates, including index buffers, scratch and gradients.
    bool wideIndexing = false;
    for (uint32_t i = 0; i < bufferCount; ++i)
    {
        if (descriptorRange(i) > properties.limits.maxStorageBufferRange) { wideIndexing = true; }
    }
    if (wideIndexing && !context->wideIndexingSupported) { return vkdnnErrorNotSupported; }
    auto status = [](VkResult result)
    {
        if (result == VK_SUCCESS)
        {
            return vkdnnSuccess;
        }
        if (result == VK_ERROR_DEVICE_LOST)
        {
            return vkdnnErrorDeviceLost;
        }
        if (result == VK_ERROR_OUT_OF_DEVICE_MEMORY || result == VK_ERROR_OUT_OF_HOST_MEMORY)
        {
            return vkdnnErrorMemoryAllocation;
        }
        return vkdnnErrorUnknown;
    };
    vkdnnContext::ComputeResources* cached = nullptr;
    std::array<uint32_t, 14> spec{};
    spec[0] = tileExtent;
    spec[1] = secondSpecialization;
    spec[2] = thirdSpecialization;
    spec[3] = fourthSpecialization;
    if (specializeTransform)
    {
        const auto& g = *static_cast<const ConvolutionParams*>(params);
        spec = { tileExtent, secondSpecialization, thirdSpecialization, g.h, g.w, g.oh, g.ow, g.c, g.k, g.groups, g.kh, g.kw, g.fc, g.sh };
    }
    const auto gemmCount = specializeGemmShader(spec, code, params, properties, tileExtent, thirdSpecialization);
    const auto convolutionCount = specializeConvolutionShader(spec, code, params, properties, tileExtent, secondSpecialization);
    for (const auto& entry : context->compute)
    {
        if (entry->code == code
            && entry->bufferCount == bufferCount && entry->paramSize == paramSize && entry->specialization == spec && entry->wideIndexing == wideIndexing)
        {
            cached = entry.get();
            break;
        }
    }
    VkResult result = VK_SUCCESS;
    if (!cached)
    {
        auto pending = std::make_unique<vkdnnContext::ComputeResources>();
        auto& r = *pending;
        r.device = context->device;
        r.code = code;
        r.bufferCount = bufferCount;
        r.paramSize = paramSize;
        r.specialization = spec;
        r.wideIndexing = wideIndexing;
        VkShaderModuleCreateInfo shader{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
        // Keep the pair identity for specialization, profiling and the pipeline cache.
        const auto& binary = code[wideIndexing ? 1 : 0];
        shader.codeSize = binary.bytes;
        shader.pCode = binary.words;
        result = vkCreateShaderModule(r.device, &shader, nullptr, &r.shader);
        if (result != VK_SUCCESS)
        {
            return status(result);
        }
        VkDescriptorSetLayoutBinding bindings[maxComputeBindings]{};
        for (uint32_t i = 0; i < bufferCount; ++i)
        {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo setInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
        setInfo.bindingCount = bufferCount;
        setInfo.pBindings = bindings;
        result = vkCreateDescriptorSetLayout(r.device, &setInfo, nullptr, &r.setLayout);
        if (result != VK_SUCCESS)
        {
            return status(result);
        }
        VkPushConstantRange push{ VK_SHADER_STAGE_COMPUTE_BIT, 0, paramSize };
        VkPipelineLayoutCreateInfo layout{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        layout.setLayoutCount = 1;
        layout.pSetLayouts = &r.setLayout;
        layout.pushConstantRangeCount = 1;
        layout.pPushConstantRanges = &push;
        result = vkCreatePipelineLayout(r.device, &layout, nullptr, &r.layout);
        if (result != VK_SUCCESS)
        {
            return status(result);
        }
        VkComputePipelineCreateInfo pipeline{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
#ifdef VK_EXT_shader_64bit_indexing
        VkPipelineCreateFlags2CreateInfoKHR flags{ VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR };
        if (wideIndexing)
        {
            // Runtime SSBO arrays need 64-bit byte offsets even for 32-bit element indices.
            flags.flags = VK_PIPELINE_CREATE_2_64_BIT_INDEXING_BIT_EXT;
            pipeline.pNext = &flags;
        }
#endif
        pipeline.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pipeline.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        if (code == gemmBf16CooperativeSpirv) { pipeline.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT; }
        pipeline.stage.module = r.shader;
        pipeline.stage.pName = "main";
        pipeline.layout = r.layout;
        VkSpecializationMapEntry map[14]{};
        VkSpecializationInfo info{};
        uint32_t specializationCount = tileExtent ? 1u : 0u;
        if (secondSpecialization) { specializationCount = 2u; }
        if (thirdSpecialization) { specializationCount = 3u; }
        if (specializeTransform) { specializationCount = uint32_t(spec.size()); }
        if (gemmCount) { specializationCount = gemmCount; }
        if (fourthSpecialization) { specializationCount = 4u; }
        if (convolutionCount) { specializationCount = convolutionCount; }
        if (specializationCount)
        {
            for (uint32_t i = 0; i < specializationCount; ++i)
            {
                map[i] = { i, i * uint32_t(sizeof(uint32_t)), sizeof(uint32_t) };
            }
            info = { specializationCount, map, specializationCount * sizeof(uint32_t), spec.data() };
            pipeline.stage.pSpecializationInfo = &info;
        }
        result = vkCreateComputePipelines(r.device, VK_NULL_HANDLE, 1, &pipeline, nullptr, &r.pipeline);
        if (result != VK_SUCCESS)
        {
            return status(result);
        }
        VkDescriptorPoolSize poolSize{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, bufferCount };
        VkDescriptorPoolCreateInfo pool{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
        pool.maxSets = 1;
        pool.poolSizeCount = 1;
        pool.pPoolSizes = &poolSize;
        result = vkCreateDescriptorPool(r.device, &pool, nullptr, &r.pool);
        if (result != VK_SUCCESS)
        {
            return status(result);
        }
        VkDescriptorSetAllocateInfo allocate{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
        allocate.descriptorPool = r.pool;
        allocate.descriptorSetCount = 1;
        allocate.pSetLayouts = &r.setLayout;
        result = vkAllocateDescriptorSets(r.device, &allocate, &r.set);
        if (result != VK_SUCCESS)
        {
            return status(result);
        }
        cached = pending.get();
        context->compute.push_back(std::move(pending));
    }
    auto& r = *cached;
    VkDescriptorSet set = r.set;
    VkCommandPool commandPool = context->pool;
    VkCommandBuffer command = context->command;
    VkFence fence = context->fence;
    vkdnnContext::Submission* submission = nullptr;
    if (context->asynchronous)
    {
        auto& slot = context->submissions[context->nextSubmission];
        if (!slot)
        {
            auto pending = std::make_unique<vkdnnContext::Submission>();
            pending->device = r.device;
            VkCommandPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
            poolInfo.queueFamilyIndex = context->family;
            result = vkCreateCommandPool(r.device, &poolInfo, nullptr, &pending->pool);
            if (result != VK_SUCCESS) { return status(result); }
            VkCommandBufferAllocateInfo commandInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
            commandInfo.commandPool = pending->pool;
            commandInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            commandInfo.commandBufferCount = 1;
            result = vkAllocateCommandBuffers(r.device, &commandInfo, &pending->command);
            if (result != VK_SUCCESS) { return status(result); }
            VkFenceCreateInfo fenceInfo{ VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
            result = vkCreateFence(r.device, &fenceInfo, nullptr, &pending->fence);
            if (result != VK_SUCCESS) { return status(result); }
            VkDescriptorPoolSize poolSize{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, maxComputeBindings };
            VkDescriptorPoolCreateInfo descriptorInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
            descriptorInfo.maxSets = 1;
            descriptorInfo.poolSizeCount = 1;
            descriptorInfo.pPoolSizes = &poolSize;
            result = vkCreateDescriptorPool(r.device, &descriptorInfo, nullptr, &pending->descriptors);
            if (result != VK_SUCCESS) { return status(result); }
            slot = std::move(pending);
        }
        submission = slot.get();
        if (submission->pending)
        {
            result = vkWaitForFences(r.device, 1, &submission->completionFence, VK_TRUE, UINT64_MAX);
            if (result != VK_SUCCESS) { return status(result); }
            for (auto& completed : context->submissions)
            {
                if (completed && completed->pending && completed->completionFence == submission->completionFence)
                {
                    completed->pending = false;
#ifdef VKDNN_PROFILE
                    completed->collect();
#endif
                }
            }
        }
#ifdef VKDNN_PROFILE
        submission->collect();
        if (!submission->queries)
        {
            uint32_t count = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(context->physical, &count, nullptr);
            std::vector<VkQueueFamilyProperties> families(count);
            vkGetPhysicalDeviceQueueFamilyProperties(context->physical, &count, families.data());
            uint32_t bits = families[context->family].timestampValidBits;
            if (!bits) { return vkdnnErrorNotSupported; }
            submission->timestampMask = UINT64_MAX >> (64 - bits);
            submission->timestampPeriod = context->properties.limits.timestampPeriod;
            VkQueryPoolCreateInfo query{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
            query.queryType = VK_QUERY_TYPE_TIMESTAMP;
            query.queryCount = 2;
            result = vkCreateQueryPool(r.device, &query, nullptr, &submission->queries);
            if (result != VK_SUCCESS) { return status(result); }
        }
        submission->category = "gpu.other";
#ifdef VKDNN_TRACE_CONVOLUTION
        if (!activeConvolution.empty())
        {
            submission->category = activeConvolution + (firstConvolutionStage ? ";first" : ";next");
            if (code == convolutionDwComponentBlockSpirv || code == convolutionImplicitBackwardSpirv || code == convolutionTileSpirv || code == convolutionWinogradSpirv) { submission->category += ";stage=" + std::to_string(static_cast<const ConvolutionParams*>(params)->op); }
            firstConvolutionStage = false;
        }
        else
#endif
            if (code == convolutionSpirv || code == convolutionTileSpirv || code == convolutionDwSpirv)
        {
            const auto& shape = *static_cast<const ConvolutionParams*>(params);
            std::string category = "gpu.convolution.";
            if (code == convolutionTileSpirv) { category = "gpu.convolutionTile."; }
            if (code == convolutionDwSpirv) { category = "gpu.convolutionDw."; }
            submission->category = category + std::to_string(shape.op)
                + ";count=" + std::to_string(shape.count) + ";n=" + std::to_string(shape.n) + ";c=" + std::to_string(shape.c)
                + ";h=" + std::to_string(shape.h) + ";w=" + std::to_string(shape.w)
                + ";k=" + std::to_string(shape.k) + ";kh=" + std::to_string(shape.kh)
                + ";kw=" + std::to_string(shape.kw) + ";sh=" + std::to_string(shape.sh)
                + ";sw=" + std::to_string(shape.sw) + ";groups=" + std::to_string(shape.groups);
        }
        else if (code == gemmSpirv || code == gemmTnSpirv || code == gemmTnRegisterTileSpirv || code == gemmTnSquarePanelSpirv || code == gemmNnDirectSpirv || code == gemmNnReuseSpirv || code == gemmNnPackedSpirv || code == gemmNnTailSpirv || code == gemmNnK16Spirv || code == gemmNnPlainSpirv || code == gemmNnRegisterTileSpirv || code == gemmNnVectorPanelSpirv || code == gemmNnSquarePanelSpirv || code == gemmNnRowPanelSpirv || code == gemmNnShortRowPanelSpirv || code == gemmNnShortRowAddressSpirv || code == gemmNnColumnPanelSpirv || code == gemmNnTallColumnPanelSpirv || code == gemmNtRegisterTileSpirv || code == gemmNtWidePanelSpirv || code == gemmNtShallowPanelSpirv || code == gemmNtSquarePanelSpirv || code == gemmNtCompactPanelSpirv || code == gemmNtColumnPanelSpirv || code == gemmBatchSpirv)
        {
            const auto& shape = *static_cast<const GemmParams*>(params);
            submission->category = "gpu.gemm." + std::to_string(shape.transa)
                + ";transb=" + std::to_string(shape.transb) + ";m=" + std::to_string(shape.m)
                + ";n=" + std::to_string(shape.n) + ";k=" + std::to_string(shape.k);
        }
        else if (code == forwardSpirv) { submission->category = "gpu.compute." + std::to_string(static_cast<const ComputeParams*>(params)->op); }
        else if (code == backwardSpirv) { submission->category = "gpu.activation_backward"; }
#endif
#ifdef VKDNN_STAGE_PROFILE
        if (code == convolutionSpirv || code == convolutionTileSpirv || code == convolutionDwSpirv
            || code == convolutionWinogradSpirv || code == convolutionPrecompSpirv
            || code == convolutionDwProductSpirv || code == convolutionDwFoldSpirv || code == convolutionDwComponentBlockSpirv || code == convolutionImplicitBackwardSpirv || code == convolutionFftSpirv
            || code == convolutionStrideForwardPanelSpirv || code == convolutionStrideForwardBlockSpirv || code == convolutionStrideForwardPackedSpirv || code == convolutionStrideForwardRgbSpirv || code == convolutionCropRgbSpirv || code == convolutionDxCropRgbSpirv || code == convolutionDxStrideOrderedPhaseSpirv || code == convolutionDxStrideCompactPhaseSpirv || code == convolutionDxStridePackedPhaseSpirv || code == convolutionSpatialPanelSpirv || code == convolutionPatchPanelSpirv || code == convolutionDwPatchSmallSpirv || code == convolutionPatchSmallSpirv || code == convolutionDxStrideRgbSpirv || code == convolutionDxStrideWeightPanelSpirv
            || code == convolutionDwStrideDirectWideSpirv || code == convolutionDwStrideSlimSpirv || code == convolutionDwStrideRgbPanelSpirv || code == convolutionDwStridePackedMergeSpirv || code == convolutionDwStrideVectorPartialSpirv || code == convolutionDwStrideTransposeMergeSpirv)
        {
            const auto& shape = *static_cast<const ConvolutionParams*>(params);
            submission->category = "gpu.stage;" + convolutionLabel + ";stage=" + std::to_string(shape.op)
                + ";h=" + std::to_string(shape.h) + ";c=" + std::to_string(shape.c)
                + ";k=" + std::to_string(shape.k);
        }
#endif
        result = vkResetDescriptorPool(r.device, submission->descriptors, 0);
        if (result != VK_SUCCESS) { return status(result); }
        VkDescriptorSetAllocateInfo allocate{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
        allocate.descriptorPool = submission->descriptors;
        allocate.descriptorSetCount = 1;
        allocate.pSetLayouts = &r.setLayout;
        result = vkAllocateDescriptorSets(r.device, &allocate, &set);
        if (result != VK_SUCCESS) { return status(result); }
        commandPool = submission->pool;
        command = submission->command;
        fence = submission->fence;
        if (context->queuedSubmissionCount) { command = context->queuedSubmissions[0]->command; }
    }
    VkDescriptorBufferInfo buffers[maxComputeBindings]{};
    VkWriteDescriptorSet writes[maxComputeBindings]{};
    for (uint32_t i = 0; i < bufferCount; ++i)
    {
        buffers[i] = { memory[i]->buffer, 0, descriptorRange(i) };
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &buffers[i];
    }
    vkUpdateDescriptorSets(r.device, bufferCount, writes, 0, nullptr);
    if (!submission || !context->queuedSubmissionCount)
    {
        result = vkResetCommandPool(r.device, commandPool, 0);
        if (result != VK_SUCCESS) { return status(result); }
        VkCommandBufferBeginInfo begin{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        result = vkBeginCommandBuffer(command, &begin);
        if (result != VK_SUCCESS) { return status(result); }
        context->recordingPipeline = VK_NULL_HANDLE;
    }
#ifdef VKDNN_GPU_LABELS
    std::string labelName = convolutionLabel;
    const char* shaderName = "other";
    bool convolutionShader = true;
    if (code == convolutionSpirv) { shaderName = "convolution"; }
    else if (code == convolutionTileSpirv) { shaderName = "tile"; }
    else if (code == convolutionDwSpirv) { shaderName = "dw"; }
    else if (code == convolutionDwProductSpirv) { shaderName = "convolution_dw_product"; }
    else if (code == convolutionDwFoldSpirv) { shaderName = "convolution_dw_fold"; }
    else if (code == convolutionDwComponentBlockSpirv) { shaderName = "dw_component_block"; }
    else if (code == convolutionWinogradSpirv) { shaderName = "winograd"; }
    else if (code == convolutionPrecompSpirv) { shaderName = "precomp"; }
    else if (code == convolutionImplicitBackwardSpirv) { shaderName = "implicit_backward"; }
    else if (code == convolutionStrideForwardPanelSpirv) { shaderName = "stride_forward_panel"; }
    else if (code == convolutionStrideForwardBlockSpirv) { shaderName = "stride_forward_block"; }
    else if (code == convolutionStrideForwardPackedSpirv) { shaderName = "stride_forward_packed"; }
    else if (code == convolutionDxStrideOrderedPhaseSpirv) { shaderName = "dx_stride_ordered_phase"; }
    else if (code == convolutionDxStrideCompactPhaseSpirv) { shaderName = "dx_stride_compact_phase"; }
    else if (code == convolutionDxStridePackedPhaseSpirv) { shaderName = "dx_stride_packed_phase"; }
    else if (code == convolutionDxStrideWeightPanelSpirv) { shaderName = "dx_stride_weight_panel"; }
    else if (code == convolutionFftSpirv) { shaderName = "fft"; }
    else
    {
        convolutionShader = false;
        if (code == gemmSpirv) { shaderName = "gemm"; }
        else if (code == gemmBf16Spirv) { shaderName = "gemm_bf16"; }
        else if (code == gemmBf16CooperativeSpirv) { shaderName = "gemm_bf16_cooperative"; }
        else if (code == gemmBf16WorkgroupSpirv) { shaderName = "gemm_bf16_workgroup_k32"; }
        else if (code == gemmBf16WorkgroupWideKSpirv) { shaderName = "gemm_bf16_workgroup_k64"; }
        else if (code == gemmBf16WorkgroupDeepKSpirv) { shaderName = "gemm_bf16_workgroup_k128"; }
        else if (code == gemmBf16WorkgroupStaticNnSpirv) { shaderName = "gemm_bf16_workgroup_static_nn"; }
        else if (code == gemmBf16WorkgroupFullTileSpirv) { shaderName = "gemm_bf16_workgroup_full_tile"; }
        else if (code == gemmBf16WorkgroupColumnPanelSpirv) { shaderName = "gemm_bf16_workgroup_column_panel"; }
        else if (code == gemmBf16WorkgroupShortPanelSpirv) { shaderName = "gemm_bf16_workgroup_short_panel"; }
        else if (code == gemmBf16WorkgroupSingleNnSpirv) { shaderName = "gemm_bf16_workgroup_single_nn"; }
        else if (code == gemmBf16WorkgroupCompactNnSpirv) { shaderName = "gemm_bf16_workgroup_compact_nn"; }
        else if (code == gemmBf16WorkgroupCompactWideNnSpirv) { shaderName = "gemm_bf16_workgroup_compact_wide_nn"; }
        else if (code == gemmBf16BlockBias) { shaderName = "gemm_bf16_block_bias"; }
        else if (code == gemmBf16Block) { shaderName = "gemm_bf16_block"; }
        else if (code == gemmBf16Warp) { shaderName = "gemm_bf16_warp"; }
        else if (code == gemmBf16WorkgroupRectNnSpirv) { shaderName = "gemm_bf16_workgroup_rect_nn"; }
        else if (code == gemmBf16WorkgroupEdgeNnSpirv) { shaderName = "gemm_bf16_workgroup_edge_nn"; }
        else if (code == gemmBf16WorkgroupSingleNtSpirv) { shaderName = "gemm_bf16_workgroup_single_nt"; }
        else if (code == gemmBf16WorkgroupSingleTnSpirv) { shaderName = "gemm_bf16_workgroup_single_tn"; }
        else if (code == gemmBf16WorkgroupSingleWideNnSpirv) { shaderName = "gemm_bf16_workgroup_single_wide_nn"; }
        else if (code == gemmBf16WorkgroupStaticNtSpirv) { shaderName = "gemm_bf16_workgroup_static_nt"; }
        else if (code == gemmBf16WorkgroupSplitNnSpirv) { shaderName = "gemm_bf16_workgroup_split_nn"; }
        else if (code == gemmBf16WorkgroupShallowNtSpirv) { shaderName = "gemm_bf16_workgroup_shallow_nt"; }
        else if (code == gemmBf16WorkgroupColumnNtSpirv) { shaderName = "gemm_bf16_workgroup_column_nt"; }
        else if (code == gemmBf16WorkgroupStaticTnSpirv) { shaderName = "gemm_bf16_workgroup_static_tn"; }
        else if (code == gemmBf16WorkgroupLargeTileSpirv) { shaderName = "gemm_bf16_workgroup_large_tile"; }
        else if (code == gemmBf16WorkgroupFullPanelSpirv) { shaderName = "gemm_bf16_workgroup_full_panel"; }
        else if (code == gemmTnSpirv) { shaderName = "gemm_tn"; }
        else if (code == gemmTnRegisterTileSpirv) { shaderName = "gemm_tn_register_tile"; }
        else if (code == gemmTnSquarePanelSpirv) { shaderName = spec[1] ? "gemm_tn_square_panel" : "gemm_nn_square_panel_k16"; }
        else if (code == gemmNnDirectSpirv) { shaderName = "gemm_nn_direct"; }
        else if (code == gemmNnReuseSpirv) { shaderName = "gemm_nn_reuse"; }
        else if (code == gemmNnPackedSpirv) { shaderName = "gemm_nn_packed"; }
        else if (code == gemmNnTailSpirv) { shaderName = "gemm_nn_tail"; }
        else if (code == gemmNnK16Spirv) { shaderName = "gemm_nn_k16"; }
        else if (code == gemmNnPlainSpirv) { shaderName = "gemm_nn_plain"; }
        else if (code == gemmNnRegisterTileSpirv) { shaderName = "gemm_nn_register_tile"; }
        else if (code == gemmNnVectorPanelSpirv) { shaderName = "gemm_nn_vector_panel"; }
        else if (code == gemmNnSquarePanelSpirv) { shaderName = "gemm_nn_square_panel"; }
        else if (code == gemmNnRowPanelSpirv) { shaderName = "gemm_nn_row_panel"; }
        else if (code == gemmNnShortRowAddressSpirv) { shaderName = "gemm_nn_short_row_panel_address"; }
        else if (code == gemmNnShortRowPanelSpirv) { shaderName = "gemm_nn_short_row_panel"; }
        else if (code == gemmNnColumnPanelSpirv) { shaderName = "gemm_nn_column_panel"; }
        else if (code == gemmNnTallColumnPanelSpirv) { shaderName = "gemm_nn_tall_column_panel"; }
        else if (code == gemmNtRegisterTileSpirv) { shaderName = "gemm_nt_register_tile"; }
        else if (code == gemmNtWidePanelSpirv) { shaderName = "gemm_nt_wide_panel"; }
        else if (code == gemmNtSquarePanelSpirv) { shaderName = "gemm_nt_square_panel"; }
        else if (code == gemmNtShallowPanelSpirv) { shaderName = "gemm_nt_shallow_panel"; }
        else if (code == gemmNtCompactPanelSpirv) { shaderName = "gemm_nt_compact_panel"; }
        else if (code == gemmNtColumnPanelSpirv) { shaderName = "gemm_nt_column_panel"; }
        else if (code == gemmBatchSpirv) { shaderName = "gemm_batch_tile32"; }
        else if (code == forwardSpirv) { shaderName = "compute"; }
        else if (code == backwardSpirv) { shaderName = "activation_backward"; }
    }
    labelName += ";shader=" + std::string(shaderName);
    if (convolutionShader)
    {
        const auto& shape = *static_cast<const ConvolutionParams*>(params);
        labelName += ";stage=" + std::to_string(shape.op) + ";n=" + std::to_string(shape.n)
            + ";c=" + std::to_string(shape.c) + ";h=" + std::to_string(shape.h)
            + ";w=" + std::to_string(shape.w) + ";k=" + std::to_string(shape.k);
    }
    else if (code == forwardSpirv) { labelName += ";op=" + std::to_string(static_cast<const ComputeParams*>(params)->op); }
    labelName += ";grid=" + std::to_string(groups) + "x" + std::to_string(groupsY);
    VkDebugUtilsLabelEXT label{ VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT };
    label.pLabelName = labelName.c_str();
    context->beginLabel(command, &label);
#endif
    if (context->windowActive && !context->windowStarted)
    {
        vkCmdResetQueryPool(command, context->windowQueries, 0, 2);
        vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, context->windowQueries, 0);
        context->windowStarted = true;
    }
    if (clear)
    {
        // Order the overwrite after earlier users of this range, including reads.
        VkBufferMemoryBarrier fill{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER };
        fill.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        fill.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        fill.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        fill.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        fill.buffer = memory[clear->binding]->buffer;
        fill.offset = clear->offset;
        fill.size = clear->bytes;
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &fill, 0, nullptr);
        ++context->recordedWork;
        vkCmdFillBuffer(command, fill.buffer, fill.offset, fill.size, 0);
        // Untouched rows are written only by the fill; publish those zeros as well as ordering the atomic updates.
        fill.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        fill.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
            0, 0, nullptr, 1, &fill, 0, nullptr);
    }
    VkMemoryBarrier barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
    barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    if (context->recordingPipeline != r.pipeline)
    {
        vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, r.pipeline);
        context->recordingPipeline = r.pipeline;
    }
    vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, r.layout, 0, 1, &set, 0, nullptr);
    vkCmdPushConstants(command, r.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, paramSize, params);
#ifdef VKDNN_PROFILE
    if (submission)
    {
        vkCmdResetQueryPool(command, submission->queries, 0, 2);
        vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, submission->queries, 0);
    }
#endif
    if (context->tuning && context->tuningQueries)
    {
        vkCmdResetQueryPool(command, context->tuningQueries, 0, 2);
        vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, context->tuningQueries, 0);
    }
    ++context->recordedWork;
    vkCmdDispatch(command, groups, groupsY, 1);
#ifdef VKDNN_GPU_LABELS
    context->endLabel(command);
#endif
    if (context->tuning && context->tuningQueries) { vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, context->tuningQueries, 1); }
#ifdef VKDNN_PROFILE
    if (submission) { vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, submission->queries, 1); }
#endif
    if (!submission)
    {
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
        result = vkEndCommandBuffer(command);
        if (result != VK_SUCCESS) { return status(result); }
    }
    if (submission)
    {
        submission->pending = true;
        submission->completionFence = VK_NULL_HANDLE;
#ifdef VKDNN_PROFILE
        submission->measured = true;
        submission->timeline = &context->timeline;
        submission->sequence = context->timeline.submitted++;
        submission->batchStart = context->queuedSubmissionCount == 0;
#ifdef VKDNN_STAGE_PROFILE
        {
            auto& statistics = vkdnn::statistics();
            std::lock_guard<std::mutex> lock(statistics.mutex);
            ++statistics.entries["queries.submitted"].calls;
        }
#endif
#endif
        context->queuedSubmissions[context->queuedSubmissionCount++] = submission;
        context->nextSubmission = (context->nextSubmission + 1) % context->submissions.size();
        if (context->queuedSubmissionCount == context->queuedSubmissions.size()) { return flushSubmissions(context); }
        return vkdnnSuccess;
    }
    result = vkResetFences(r.device, 1, &fence);
    if (result != VK_SUCCESS)
    {
        return status(result);
    }
    VkSubmitInfo submit{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &command;
    result = submitQueue(context, &submit, fence);
    if (result != VK_SUCCESS)
    {
        return status(result);
    }
    result = vkWaitForFences(r.device, 1, &fence, VK_TRUE, UINT64_MAX);
    if (result != VK_SUCCESS) { return status(result); }
    if (context->tuning && context->tuningQueries)
    {
        uint64_t ticks[2]{};
        result = vkGetQueryPoolResults(r.device, context->tuningQueries, 0, 2, sizeof(ticks), ticks, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
        if (result != VK_SUCCESS) { return status(result); }
        context->tuningMicroseconds += double((ticks[1] - ticks[0]) & context->tuningTimestampMask) * properties.limits.timestampPeriod / 1000;
    }
    return vkdnnSuccess;
}

namespace vkdnn
{
vkdnnError_t reservePartial(ContextHandle context, size_t bytes, PartialPolicy policy)
{
    auto& buffer = context->convolutionPartial;
    if (buffer && buffer->size >= bytes) { return vkdnnSuccess; }
    if (buffer && policy != PartialPolicy::KeepExisting)
    {
        auto status = freeMemory(context, buffer);
        if (status != vkdnnSuccess) { return status; }
        buffer = nullptr;
    }
    vkdnnMemory_t replacement = nullptr;
    auto status = allocateMemory(context, &replacement, bytes);
    if (status == vkdnnSuccess)
    {
        // Optional growth must not discard a working buffer on allocation failure.
        if (buffer)
        {
            if (auto error = freeMemory(context, buffer); error != vkdnnSuccess)
            {
                if (auto cleanup = freeMemory(context, replacement); cleanup != vkdnnSuccess) { return cleanup; }
                return error;
            }
        }
        buffer = replacement;
    }
    if (status == vkdnnErrorMemoryAllocation)
    {
        if (policy == PartialPolicy::TryNext || policy == PartialPolicy::KeepExisting) { return vkdnnErrorNotSupported; }
        // These callers guard dispatch with a null check and continue locally.
        if (policy == PartialPolicy::AllowEmpty) { return vkdnnSuccess; }
    }
    return status;
}
}    //namespace vkdnn
OperatorDevice operatorDevice(ContextHandle context)
{
    return { context->properties.limits, deviceVendorFromId(context->properties.vendorID), context->preserveFloat32, context->arithmeticSubgroupSupported, context->softmaxSubgroupSupported, context->bf16CooperativeSupported };
}

namespace
{
vkdnnError_t resultStatus(VkResult result)
{
    switch (result)
    {
    case VK_SUCCESS: return vkdnnSuccess;
    case VK_ERROR_OUT_OF_HOST_MEMORY:
    case VK_ERROR_OUT_OF_DEVICE_MEMORY: return vkdnnErrorMemoryAllocation;
    case VK_ERROR_INCOMPATIBLE_DRIVER: return vkdnnErrorNotSupported;
    case VK_ERROR_DEVICE_LOST: return vkdnnErrorDeviceLost;
    default: return vkdnnErrorUnknown;
    }
}

vkdnnDeviceType_t deviceType(VkPhysicalDeviceType type)
{
    switch (type)
    {
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return VKDNN_DEVICE_TYPE_INTEGRATED_GPU;
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return VKDNN_DEVICE_TYPE_DISCRETE_GPU;
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return VKDNN_DEVICE_TYPE_VIRTUAL_GPU;
    case VK_PHYSICAL_DEVICE_TYPE_CPU: return VKDNN_DEVICE_TYPE_CPU;
    default: return VKDNN_DEVICE_TYPE_OTHER;
    }
}

struct DeviceRegistry
{
    VkInstance instance = VK_NULL_HANDLE;
    std::vector<vkdnnDeviceProp> devices;
    std::vector<std::array<uint8_t, VK_UUID_SIZE>> uuids;
    std::vector<std::pair<bool, std::array<uint8_t, VK_LUID_SIZE>>> luids;
    std::mutex mutex;
    bool initialized = false;

    void reset()
    {
        if (instance) { vkDestroyInstance(instance, nullptr); }
        instance = VK_NULL_HANDLE;
    }

    vkdnnError_t initialize()
    {
        if (initialized) { return vkdnnSuccess; }
        reset();
        // Release Vulkan before returning, never from DLL process-detach cleanup.
        struct Cleanup
        {
            DeviceRegistry& state;
            ~Cleanup() { state.reset(); }
        } cleanup{ *this };
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "vkdnn";
        app.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        info.pApplicationInfo = &app;
        VkResult result = vkCreateInstance(&info, nullptr, &instance);
        if (result != VK_SUCCESS) { return resultStatus(result); }

        std::vector<VkPhysicalDevice> physicalDevices;
        // Bound retries so a changing driver inventory cannot block indefinitely.
        for (int attempt = 0; attempt < 8; ++attempt)
        {
            uint32_t count = 0;
            result = vkEnumeratePhysicalDevices(instance, &count, nullptr);
            if (result != VK_SUCCESS) { return resultStatus(result); }
            physicalDevices.resize(count);
            if (count == 0) { break; }
            result = vkEnumeratePhysicalDevices(instance, &count, physicalDevices.data());
            if (result == VK_INCOMPLETE) { continue; }
            if (result != VK_SUCCESS) { return resultStatus(result); }
            physicalDevices.resize(count);
            break;
        }
        if (result == VK_INCOMPLETE) { return vkdnnErrorUnknown; }

        std::vector<vkdnnDeviceProp> discovered;
        std::vector<std::array<uint8_t, VK_UUID_SIZE>> discoveredUuids;
        decltype(luids) discoveredLuids;
        for (VkPhysicalDevice device : physicalDevices)
        {
            VkPhysicalDeviceProperties properties{};
            vkGetPhysicalDeviceProperties(device, &properties);
            if (properties.apiVersion < VK_API_VERSION_1_2) { continue; }
            uint32_t count = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(device, &count, nullptr);
            std::vector<VkQueueFamilyProperties> queues(count);
            if (count == 0) { continue; }
            vkGetPhysicalDeviceQueueFamilyProperties(device, &count, queues.data());
            bool compute = false;
            for (uint32_t i = 0; i < count; ++i)
            {
                if (queues[i].queueCount > 0 && (queues[i].queueFlags & VK_QUEUE_COMPUTE_BIT))
                {
                    compute = true;
                    break;
                }
            }
            if (!compute) { continue; }

            VkPhysicalDeviceMemoryProperties memory{};
            vkGetPhysicalDeviceMemoryProperties(device, &memory);
            vkdnnDeviceProp output{};
            std::memcpy(output.name, properties.deviceName, sizeof(output.name));
            output.name[sizeof(output.name) - 1] = '\0';
            output.vendorId = properties.vendorID;
            output.deviceId = properties.deviceID;
            output.deviceType = deviceType(properties.deviceType);
            output.apiVersion = properties.apiVersion;
            output.driverVersion = properties.driverVersion;
            for (uint32_t i = 0; i < memory.memoryHeapCount; ++i)
            {
                if (memory.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
                {
                    if (memory.memoryHeaps[i].size > std::numeric_limits<uint64_t>::max() - output.totalGlobalMem)
                    {
                        return vkdnnErrorUnknown;
                    }
                    output.totalGlobalMem += memory.memoryHeaps[i].size;
                }
            }
            output.maxStorageBufferRange = properties.limits.maxStorageBufferRange;
            output.maxComputeSharedMemorySize = properties.limits.maxComputeSharedMemorySize;
            output.maxComputeWorkGroupInvocations = properties.limits.maxComputeWorkGroupInvocations;
            for (int i = 0; i < 3; ++i)
            {
                output.maxComputeWorkGroupSize[i] = properties.limits.maxComputeWorkGroupSize[i];
                output.maxComputeWorkGroupCount[i] = properties.limits.maxComputeWorkGroupCount[i];
            }
            discovered.push_back(output);
            VkPhysicalDeviceIDProperties id{};
            id.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
            VkPhysicalDeviceProperties2 extended{};
            extended.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            extended.pNext = &id;
            vkGetPhysicalDeviceProperties2(device, &extended);
            std::array<uint8_t, VK_UUID_SIZE> uuid{};
            std::memcpy(uuid.data(), id.deviceUUID, uuid.size());
            discoveredUuids.push_back(uuid);
            std::array<uint8_t, VK_LUID_SIZE> luid{};
            std::memcpy(luid.data(), id.deviceLUID, luid.size());
            discoveredLuids.emplace_back(id.deviceLUIDValid == VK_TRUE, luid);
        }
        if (discovered.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
        {
            return vkdnnErrorUnknown;
        }
        devices = std::move(discovered);
        uuids = std::move(discoveredUuids);
        luids = std::move(discoveredLuids);
        initialized = true;
        return vkdnnSuccess;
    }
};

DeviceRegistry& registry()
{
    static DeviceRegistry value;
    return value;
}

void releaseBuffer(ContextHandle handle, vkdnnMemory& memory)
{
    if (memory.mapped && memory.allocation) { vkUnmapMemory(handle->device, memory.allocation); }
    if (memory.buffer) { vkDestroyBuffer(handle->device, memory.buffer, nullptr); }
    if (memory.allocation) { vkFreeMemory(handle->device, memory.allocation, nullptr); }
    memory = {};
}

vkdnnError_t allocateBuffer(ContextHandle handle, VkDeviceSize bytes,
    VkMemoryPropertyFlags flags, vkdnnMemory& memory, VkMemoryPropertyFlags preferredFlags = 0, bool addressable = false)
{
    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = bytes;
    info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    info.usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (addressable) { info.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT; }
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkResult result = vkCreateBuffer(handle->device, &info, nullptr, &memory.buffer);
    if (result != VK_SUCCESS) { return resultStatus(result); }
    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(handle->device, memory.buffer, &requirements);
    VkPhysicalDeviceMemoryProperties properties{};
    vkGetPhysicalDeviceMemoryProperties(handle->physical, &properties);
    uint32_t type = properties.memoryTypeCount;
    for (uint32_t i = 0; i < properties.memoryTypeCount; ++i)
    {
        if ((requirements.memoryTypeBits & (1u << i))
            && (properties.memoryTypes[i].propertyFlags & flags) == flags)
        {
            if (type == properties.memoryTypeCount) { type = i; }
            if ((properties.memoryTypes[i].propertyFlags & preferredFlags) == preferredFlags)
            {
                type = i;
                break;
            }
        }
    }
    if (type == properties.memoryTypeCount)
    {
        releaseBuffer(handle, memory);
        return vkdnnErrorNotSupported;
    }
    VkMemoryAllocateInfo allocation{};
    allocation.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocation.allocationSize = requirements.size;
    allocation.memoryTypeIndex = type;
    VkMemoryAllocateFlagsInfo addressFlags{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO };
    if (addressable)
    {
        addressFlags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        allocation.pNext = &addressFlags;
    }
    result = vkAllocateMemory(handle->device, &allocation, nullptr, &memory.allocation);
    if (result == VK_SUCCESS) { result = vkBindBufferMemory(handle->device, memory.buffer, memory.allocation, 0); }
    if (result != VK_SUCCESS)
    {
        releaseBuffer(handle, memory);
        return resultStatus(result);
    }
    memory.size = bytes;
    memory.capacity = requirements.size;
    memory.coherent = (properties.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
    if (addressable)
    {
        VkBufferDeviceAddressInfo addressInfo{ VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
        addressInfo.buffer = memory.buffer;
        const auto address = vkGetBufferDeviceAddress(handle->device, &addressInfo);
        if (address % 16 == 0) { memory.address = address; }
    }
    return vkdnnSuccess;
}

bool validRange(ContextHandle handle, vkdnnMemory_t memory, size_t offset, size_t bytes)
{
    return handle && memory && offset <= memory->size && bytes <= memory->size - offset;
}

vkdnnError_t copyBufferRegions(ContextHandle handle, VkBuffer dst, VkBuffer src, uint32_t count, const VkBufferCopy* regions, bool async = false)
{
    if (async)
    {
        VkCommandBuffer asyncCommand = VK_NULL_HANDLE;
        if (handle->queuedSubmissionCount > 0)
        {
            asyncCommand = handle->queuedSubmissions[0]->command;
        }
        else if (!handle->submissions.empty() && handle->submissions[handle->nextSubmission])
        {
            auto* slot = handle->submissions[handle->nextSubmission].get();
            if (slot->pending)
            {
                VkResult waitResult = vkWaitForFences(handle->device, 1, &slot->completionFence, VK_TRUE, UINT64_MAX);
                if (waitResult != VK_SUCCESS) { return resultStatus(waitResult); }
                for (auto& completed : handle->submissions)
                {
                    if (completed && completed->pending && completed->completionFence == slot->completionFence)
                    {
                        completed->pending = false;
                        completed->completionFence = VK_NULL_HANDLE;
#ifdef VKDNN_PROFILE
                        completed->collect();
#endif
                    }
                }
            }
            VkResult beginResult = vkResetCommandPool(handle->device, slot->pool, 0);
            if (beginResult != VK_SUCCESS) { return resultStatus(beginResult); }
            VkCommandBufferBeginInfo begin{};
            begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            beginResult = vkBeginCommandBuffer(slot->command, &begin);
            if (beginResult != VK_SUCCESS) { return resultStatus(beginResult); }
            handle->recordingPipeline = VK_NULL_HANDLE;
            slot->pending = true;
            slot->completionFence = VK_NULL_HANDLE;
            handle->queuedSubmissions[0] = slot;
            handle->queuedSubmissionCount = 1;
            handle->nextSubmission = (handle->nextSubmission + 1) % handle->submissions.size();
            asyncCommand = slot->command;
        }
        if (asyncCommand != VK_NULL_HANDLE)
        {
            if (handle->windowActive && !handle->windowStarted)
            {
                vkCmdResetQueryPool(asyncCommand, handle->windowQueries, 0, 2);
                vkCmdWriteTimestamp(asyncCommand, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, handle->windowQueries, 0);
                handle->windowStarted = true;
            }
            VkMemoryBarrier barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(asyncCommand, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
            ++handle->recordedWork;
            vkCmdCopyBuffer(asyncCommand, src, dst, count, regions);
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(asyncCommand, VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
            return vkdnnSuccess;
        }
    }
    VkCommandBuffer command = handle->command;
    VkFence fence = handle->fence;
    const bool merged = handle->queuedSubmissionCount > 0;
    VkResult result = VK_SUCCESS;
    if (merged)
    {
        command = handle->queuedSubmissions[0]->command;
        fence = handle->queuedSubmissions[0]->fence;
    }
    else
    {
        result = vkResetCommandPool(handle->device, handle->pool, 0);
        if (result != VK_SUCCESS) { return resultStatus(result); }
        VkCommandBufferBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        result = vkBeginCommandBuffer(command, &begin);
        if (result != VK_SUCCESS) { return resultStatus(result); }
    }
    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    ++handle->recordedWork;
    vkCmdCopyBuffer(command, src, dst, count, regions);
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    result = vkEndCommandBuffer(command);
    if (result != VK_SUCCESS) { return resultStatus(result); }
    result = vkResetFences(handle->device, 1, &fence);
    if (result != VK_SUCCESS) { return resultStatus(result); }
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &command;
    result = submitQueue(handle, &submit, fence);
    if (result != VK_SUCCESS) { return resultStatus(result); }
    if (merged)
    {
        for (uint32_t index = 0; index < handle->queuedSubmissionCount; ++index)
        {
            handle->queuedSubmissions[index]->completionFence = fence;
        }
        handle->queuedSubmissionCount = 0;
    }
    result = vkWaitForFences(handle->device, 1, &fence, VK_TRUE, UINT64_MAX);
    if (result == VK_SUCCESS)
    {
        handle->stagingBusy = false;
        for (auto& submission : handle->submissions)
        {
            if (submission && submission->pending)
            {
                submission->pending = false;
                submission->completionFence = VK_NULL_HANDLE;
            }
#ifdef VKDNN_PROFILE
            if (submission) { submission->collect(); }
#endif
        }
    }
    return resultStatus(result);
}

// A padded staging range preserves neighboring bytes for unaligned transfers.
vkdnnError_t copyBuffer(ContextHandle handle, VkBuffer dst, VkDeviceSize dstOffset,
    VkBuffer src, VkDeviceSize srcOffset, VkDeviceSize bytes)
{
    VkBufferCopy region{ srcOffset, dstOffset, bytes };
    return copyBufferRegions(handle, dst, src, 1, &region);
}

vkdnnError_t transfer(ContextHandle handle, vkdnnMemory_t memory, size_t offset,
    void* host, size_t bytes, bool upload, bool asynchronous = false)
{
    if (!bytes) { return vkdnnSuccess; }
#ifdef VKDNN_TRANSFER_TRACE
    using Clock = std::chrono::steady_clock;
    auto entered = Clock::now();
    auto synced = entered;
#endif
    VkDeviceSize start = offset & ~VkDeviceSize(3);
    VkDeviceSize end = (offset + bytes + VkDeviceSize(3)) & ~VkDeviceSize(3);
    auto& staging = handle->staging;
    vkdnnError_t status = vkdnnSuccess;
    if (staging.size < end - start)
    {
        if (handle->stagingBusy)
        {
            status = synchronizeContext(handle);
            if (status != vkdnnSuccess) { return status; }
        }
        releaseBuffer(handle, staging);
        status = allocateBuffer(handle, end - start, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, staging, VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        if (status != vkdnnSuccess) { return status; }
    }
    const bool needReadback = !upload || start != offset || end != offset + bytes;
    if (needReadback)
    {
        status = copyBuffer(handle, staging.buffer, 0, memory->buffer, start, end - start);
        if (status != vkdnnSuccess) { return status; }
    }
    else if (handle->stagingBusy)
    {
        status = synchronizeContext(handle);
        if (status != vkdnnSuccess) { return status; }
    }
#ifdef VKDNN_TRANSFER_TRACE
    auto prepared = Clock::now();
#endif
    VkResult result = VK_SUCCESS;
    if (!staging.mapped)
    {
        result = vkMapMemory(handle->device, staging.allocation, 0, VK_WHOLE_SIZE, 0, &staging.mapped);
        if (result != VK_SUCCESS) { return resultStatus(result); }
    }
#ifdef VKDNN_TRANSFER_TRACE
    auto mappedAt = Clock::now();
#endif
    VkMappedMemoryRange range{};
    range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    range.memory = staging.allocation;
    range.size = VK_WHOLE_SIZE;
    if (needReadback && !staging.coherent)
    {
        result = vkInvalidateMappedMemoryRanges(handle->device, 1, &range);
    }
#ifdef VKDNN_TRANSFER_TRACE
    auto invalidated = Clock::now();
    auto copied = invalidated;
#endif
    if (result == VK_SUCCESS)
    {
        auto* data = static_cast<unsigned char*>(staging.mapped) + (offset - start);
        if (upload)
        {
            std::memcpy(data, host, bytes);
#ifdef VKDNN_TRANSFER_TRACE
            copied = Clock::now();
#endif
            if (!staging.coherent)
            {
                result = vkFlushMappedMemoryRanges(handle->device, 1, &range);
            }
        }
        else
        {
            std::memcpy(host, data, bytes);
#ifdef VKDNN_TRANSFER_TRACE
            copied = Clock::now();
#endif
        }
    }
#ifdef VKDNN_TRANSFER_TRACE
    auto flushed = Clock::now();
#endif
    if (result != VK_SUCCESS) { return resultStatus(result); }
#ifdef VKDNN_TRANSFER_TRACE
    auto staged = Clock::now();
#endif
    if (upload)
    {
        if (asynchronous && !needReadback && handle->asynchronous && !handle->tuning)
        {
            VkBufferCopy region{ 0, start, end - start };
            status = copyBufferRegions(handle, memory->buffer, staging.buffer, 1, &region, true);
            if (status == vkdnnSuccess && handle->queuedSubmissionCount > 0) { handle->stagingBusy = true; }
        }
        else
        {
            status = copyBuffer(handle, memory->buffer, start, staging.buffer, 0, end - start);
        }
    }
#ifdef VKDNN_TRANSFER_TRACE
    auto finished = Clock::now();
    auto us = [](auto duration)
    {
        return std::chrono::duration<double, std::micro>(duration).count();
    };
    std::fflush(stdout);
    std::fprintf(stderr, "VKXFER,%s,%zu,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n", upload ? "H2D" : "D2H", bytes, int(start == offset && end == offset + bytes), us(synced - entered), us(prepared - synced), us(staged - prepared), us(finished - staged), us(mappedAt - prepared), us(invalidated - mappedAt), us(copied - invalidated), us(flushed - copied), us(staged - flushed));
#endif
    return status;
}
}    //namespace

const char* vkGetErrorString(vkdnnError_t status)
{
    switch (status)
    {
    case vkdnnSuccess: return "Success";
    case vkdnnErrorNotImplemented: return "Not implemented";
    case vkdnnErrorNotReady: return "Not ready";
    case vkdnnErrorInvalidValue: return "Invalid value";
    case vkdnnErrorNoDevice: return "No device";
    case vkdnnErrorNotSupported: return "Not supported";
    case vkdnnErrorMemoryAllocation: return "Out of memory";
    case vkdnnErrorDeviceLost: return "Device lost";
    case vkdnnErrorUnknown: return "Internal error";
    case vkdnnErrorInitializationError: return "Initialization error";
    case vkdnnErrorInvalidDevice: return "Invalid device";
    case vkdnnErrorInvalidMemcpyDirection: return "Invalid memcpy direction";
    default: return "Unknown status";
    }
}

vkdnnError_t vkGetDeviceCount(int* count)
{
    if (!count) { return vkdnnErrorInvalidValue; }
    try
    {
        auto& state = registry();
        std::lock_guard<std::mutex> lock(state.mutex);
        vkdnnError_t status = state.initialize();
        if (status != vkdnnSuccess) { return status; }
        *count = static_cast<int>(state.devices.size());
        return vkdnnSuccess;
    } catch (const std::bad_alloc&)
    {
        return vkdnnErrorMemoryAllocation;
    } catch (const std::system_error&)
    {
        return vkdnnErrorUnknown;
    }
}

vkdnnError_t vkGetDeviceProperties(vkdnnDeviceProp* properties, int device)
{
    if (!properties) { return vkdnnErrorInvalidValue; }
    if (device < 0) { return vkdnnErrorInvalidDevice; }
    try
    {
        auto& state = registry();
        std::lock_guard<std::mutex> lock(state.mutex);
        vkdnnError_t status = state.initialize();
        if (status != vkdnnSuccess) { return status; }
        if (static_cast<size_t>(device) >= state.devices.size()) { return vkdnnErrorInvalidDevice; }
        *properties = state.devices[device];
        return vkdnnSuccess;
    } catch (const std::bad_alloc&)
    {
        return vkdnnErrorMemoryAllocation;
    } catch (const std::system_error&)
    {
        return vkdnnErrorUnknown;
    }
}

vkdnnError_t vkGetDeviceLuid(void* luid, int device)
{
    if (!luid) { return vkdnnErrorInvalidValue; }
    if (device < 0) { return vkdnnErrorInvalidDevice; }
    try
    {
        auto& state = registry();
        std::lock_guard<std::mutex> lock(state.mutex);
        auto status = state.initialize();
        if (status != vkdnnSuccess) { return status; }
        if (static_cast<size_t>(device) >= state.luids.size()) { return vkdnnErrorInvalidDevice; }
        const auto& [valid, bytes] = state.luids[device];
        if (!valid) { return vkdnnErrorNotSupported; }
        std::memcpy(luid, bytes.data(), bytes.size());
        return vkdnnSuccess;
    } catch (const std::bad_alloc&)
    {
        return vkdnnErrorMemoryAllocation;
    } catch (const std::system_error&)
    {
        return vkdnnErrorUnknown;
    }
}

static uint32_t bf16WorkgroupDepth(VkInstance instance, VkPhysicalDevice physical, bool& columnPanel, bool& compactTile)
{
    auto query = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV>(
        vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV"));
    VkPhysicalDeviceCooperativeMatrix2PropertiesNV cooperative{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_PROPERTIES_NV };
    VkPhysicalDeviceProperties2 properties{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &cooperative };
    vkGetPhysicalDeviceProperties2(physical, &properties);
    if (!query || cooperative.cooperativeMatrixWorkgroupScopeMaxWorkgroupSize < 128
        || cooperative.cooperativeMatrixFlexibleDimensionsMaxDimension < 64) { return 0; }
    uint32_t count = 0;
    if (query(physical, &count, nullptr) != VK_SUCCESS || !count) { return 0; }
    std::vector<VkCooperativeMatrixFlexibleDimensionsPropertiesNV> tiles(count, { VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_FLEXIBLE_DIMENSIONS_PROPERTIES_NV });
    if (query(physical, &count, tiles.data()) != VK_SUCCESS) { return 0; }
    const auto compatible = [](const auto& tile)
    {
        return tile.scope == VK_SCOPE_WORKGROUP_KHR && tile.workgroupInvocations == 128 && !tile.saturatingAccumulation
            && tile.MGranularity && 64 % tile.MGranularity == 0 && tile.NGranularity && 64 % tile.NGranularity == 0
            && tile.KGranularity && 32 % tile.KGranularity == 0
            && tile.AType == VK_COMPONENT_TYPE_BFLOAT16_KHR && tile.BType == VK_COMPONENT_TYPE_BFLOAT16_KHR
            && tile.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && tile.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR;
    };
    const bool supported = std::any_of(tiles.begin(), tiles.begin() + count, compatible);
    compactTile = std::any_of(tiles.begin(), tiles.begin() + count, [&](const auto& tile)
        {
            return compatible(tile) && 32 % tile.MGranularity == 0 && 32 % tile.NGranularity == 0;
        });
    columnPanel = cooperative.cooperativeMatrixFlexibleDimensionsMaxDimension >= 144 && std::any_of(tiles.begin(), tiles.begin() + count, [&](const auto& tile)
                      {
                          return compatible(tile) && 144 % tile.NGranularity == 0;
                      });
    return supported ? cooperative.cooperativeMatrixFlexibleDimensionsMaxDimension : 0;
}

static bool supportsExtensions(VkPhysicalDevice physical, const char* const* required, size_t requiredCount, bool* nvExtension = nullptr)
{
    uint32_t count = 0;
    if (vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, nullptr) != VK_SUCCESS || !count) { return false; }
    std::vector<VkExtensionProperties> extensions(count);
    if (vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, extensions.data()) != VK_SUCCESS) { return false; }
    auto hasExtension = [&](const char* name)
    {
        return std::any_of(extensions.begin(), extensions.begin() + count, [&](const auto& ext)
            {
                return std::strcmp(ext.extensionName, name) == 0;
            });
    };
    for (size_t i = 0; i < requiredCount; ++i)
    {
        if (!hasExtension(required[i])) { return false; }
    }
    if (nvExtension) { *nvExtension = hasExtension(VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME); }
    return true;
}
static bool supportsBf16Cooperative(VkInstance instance, VkPhysicalDevice physical, const char* const* required, size_t requiredCount, bool& nvExtension)
{
    uint32_t count = 0;
    if (!supportsExtensions(physical, required, requiredCount, &nvExtension)) { return false; }
    VkPhysicalDeviceCooperativeMatrixPropertiesKHR cooperative{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR };
    VkPhysicalDeviceProperties2 properties{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &cooperative };
    vkGetPhysicalDeviceProperties2(physical, &properties);
    if (!(cooperative.cooperativeMatrixSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT)) { return false; }
    auto query = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
        vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
    if (!query || query(physical, &count, nullptr) != VK_SUCCESS || !count) { return false; }
    std::vector<VkCooperativeMatrixPropertiesKHR> tiles(count, { VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR });
    if (query(physical, &count, tiles.data()) != VK_SUCCESS) { return false; }
    return std::any_of(tiles.begin(), tiles.begin() + count, [](const auto& tile)
        {
            return tile.scope == VK_SCOPE_SUBGROUP_KHR && !tile.saturatingAccumulation
                && tile.MSize == 16 && tile.NSize == 16 && tile.KSize == 16
                && tile.AType == VK_COMPONENT_TYPE_BFLOAT16_KHR && tile.BType == VK_COMPONENT_TYPE_BFLOAT16_KHR
                && tile.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && tile.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR;
        });
}

#include "roi_align_device_features.h"

vkdnnError_t vkdnn::createContext(ContextHandle* handle, int device)
{
    if (!handle || device < 0) { return vkdnnErrorInvalidValue; }
    try
    {
        std::array<uint8_t, VK_UUID_SIZE> uuid;
        {
            auto& state = registry();
            std::lock_guard<std::mutex> lock(state.mutex);
            auto status = state.initialize();
            if (status != vkdnnSuccess) { return status; }
            if (static_cast<size_t>(device) >= state.devices.size()) { return vkdnnErrorInvalidValue; }
            uuid = state.uuids[device];
        }
        auto context = std::make_unique<vkdnnContext>();
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        uint32_t loaderVersion = VK_API_VERSION_1_2;
        if (vkEnumerateInstanceVersion(&loaderVersion) != VK_SUCCESS) { loaderVersion = VK_API_VERSION_1_2; }
        app.apiVersion = std::min(loaderVersion, VK_API_VERSION_1_3);
        VkInstanceCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        info.pApplicationInfo = &app;
#ifdef VKDNN_GPU_LABELS
        const char* labelExtension = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
        info.enabledExtensionCount = 1;
        info.ppEnabledExtensionNames = &labelExtension;
#endif
        VkResult result = vkCreateInstance(&info, nullptr, &context->instance);
        if (result != VK_SUCCESS) { return resultStatus(result); }
        std::vector<VkPhysicalDevice> physical;
        for (int attempt = 0; attempt < 8; ++attempt)
        {
            uint32_t count = 0;
            result = vkEnumeratePhysicalDevices(context->instance, &count, nullptr);
            if (result != VK_SUCCESS) { return resultStatus(result); }
            physical.resize(count);
            if (!count) { break; }
            result = vkEnumeratePhysicalDevices(context->instance, &count, physical.data());
            if (result == VK_INCOMPLETE) { continue; }
            if (result != VK_SUCCESS) { return resultStatus(result); }
            physical.resize(count);
            break;
        }
        if (result == VK_INCOMPLETE) { return vkdnnErrorUnknown; }
        for (auto candidate : physical)
        {
            VkPhysicalDeviceIDProperties id{};
            id.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
            VkPhysicalDeviceProperties2 properties{};
            properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            properties.pNext = &id;
            vkGetPhysicalDeviceProperties2(candidate, &properties);
            if (std::memcmp(id.deviceUUID, uuid.data(), uuid.size()) == 0)
            {
                context->physical = candidate;
                context->properties = properties.properties;
                break;
            }
        }
        if (!context->physical) { return vkdnnErrorNoDevice; }
        VkPhysicalDeviceSubgroupProperties subgroup{};
        subgroup.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        VkPhysicalDeviceProperties2 subgroupProperties{};
        subgroupProperties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        VkPhysicalDeviceFloatControlsProperties controls{};
        controls.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES;
        VkPhysicalDeviceSubgroupSizeControlProperties subgroupSizes{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES };
        const bool spirv16 = std::min(app.apiVersion, context->properties.apiVersion) >= VK_API_VERSION_1_3;
        if (spirv16) { controls.pNext = &subgroupSizes; }
        subgroup.pNext = &controls;
        subgroupProperties.pNext = &subgroup;
        vkGetPhysicalDeviceProperties2(context->physical, &subgroupProperties);
        constexpr VkSubgroupFeatureFlags biasOperations = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
        context->biasChunkSupported = (subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT)
            && (subgroup.supportedOperations & biasOperations) == biasOperations && subgroup.subgroupSize == 32;
        constexpr VkSubgroupFeatureFlags requiredSubgroup = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
        context->preserveFloat32 = controls.shaderSignedZeroInfNanPreserveFloat32;
        context->firstDwShuffleSupported = (subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT)
            && (subgroup.supportedOperations & requiredSubgroup) == requiredSubgroup
            && subgroup.subgroupSize > 0 && subgroup.subgroupSize <= 64;
        context->waveRowShuffleSupported = context->firstDwShuffleSupported && subgroup.subgroupSize == 64;
        constexpr VkSubgroupFeatureFlags softmaxOps = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT;
        constexpr uint32_t workgroupSize = softmaxLanes * softmaxRowsPerGroup;
        const auto& limits = context->properties.limits;
        // SPIR-V 1.6 guarantees full subgroups for an aligned group size, but allows varying subgroup widths.
        context->batchTrainPlaneSupported = spirv16 && context->biasChunkSupported && context->preserveFloat32
            && subgroupSizes.minSubgroupSize == 32 && subgroupSizes.maxSubgroupSize == 32
            && limits.maxComputeWorkGroupSize[0] >= 128 && limits.maxComputeWorkGroupInvocations >= 128
            && subgroupSizes.maxComputeWorkgroupSubgroups >= 4 && limits.maxComputeSharedMemorySize >= 2 * sizeof(float);
        context->softmaxSubgroupSupported = context->preserveFloat32 && subgroup.subgroupSize == softmaxLanes
            && (subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT)
            && (subgroup.supportedOperations & softmaxOps) == softmaxOps
            && limits.maxComputeWorkGroupInvocations >= workgroupSize && limits.maxComputeWorkGroupSize[0] >= workgroupSize;
        constexpr VkSubgroupFeatureFlags arithmeticFeatures = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
        context->arithmeticSubgroupSupported = context->preserveFloat32 && (subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT)
            && (subgroup.supportedOperations & arithmeticFeatures) == arithmeticFeatures
            && limits.maxComputeWorkGroupSize[0] >= 128 && limits.maxComputeWorkGroupInvocations >= 128;
        context->depthwiseFilterSubgroupSupported = context->arithmeticSubgroupSupported && (subgroup.subgroupSize == 32 || subgroup.subgroupSize == 64);
        context->layerStripSupported = context->arithmeticSubgroupSupported && subgroup.subgroupSize == 64;
        context->pointDwSubgroupSupported = context->arithmeticSubgroupSupported && subgroup.subgroupSize == 32;
        uint32_t count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(context->physical, &count, nullptr);
        std::vector<VkQueueFamilyProperties> queues(count);
        vkGetPhysicalDeviceQueueFamilyProperties(context->physical, &count, queues.data());
        uint32_t family = count;
        for (uint32_t i = 0; i < count; ++i)
        {
            if (queues[i].queueCount && (queues[i].queueFlags & VK_QUEUE_COMPUTE_BIT))
            {
                family = i;
                break;
            }
        }
        if (family == count) { return vkdnnErrorNotSupported; }
        const uint32_t requestedQueues = std::min<uint32_t>(queues[family].queueCount, 8u);
        std::array<float, 8> priorities{ 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
        VkDeviceQueueCreateInfo queueInfo{};
        queueInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        queueInfo.queueFamilyIndex = family;
        queueInfo.queueCount = requestedQueues;
        queueInfo.pQueuePriorities = priorities.data();
        VkDeviceCreateInfo deviceInfo{};
        deviceInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        deviceInfo.queueCreateInfoCount = 1;
        deviceInfo.pQueueCreateInfos = &queueInfo;
        const char* bf16Extensions[] = { VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME, VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME,
            VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME, VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME };
        constexpr uint32_t baseExtensions = uint32_t(std::size(bf16Extensions)) - 1;
        bool nvExtension = false;
        VkPhysicalDeviceCooperativeMatrix2FeaturesNV workgroup{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV };
        VkPhysicalDeviceSubgroupSizeControlFeatures fullSubgroups{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES };
        VkPhysicalDeviceShaderBfloat16FeaturesKHR bf16{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR, &fullSubgroups };
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR cooperative{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, &bf16 };
        VkPhysicalDeviceVulkan12Features features12{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &cooperative };
        VkPhysicalDeviceVulkan11Features features11{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &features12 };
        if (subgroup.subgroupSize == 32 && (subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT)
            && (subgroup.supportedOperations & VK_SUBGROUP_FEATURE_BASIC_BIT) && limits.maxComputeWorkGroupSize[0] >= 128
            && limits.maxComputeWorkGroupInvocations >= 128 && limits.maxComputeSharedMemorySize >= 2 * 32 * 72 * 2 + 64 * 64 * 4
            && supportsBf16Cooperative(context->instance, context->physical, bf16Extensions, baseExtensions, nvExtension))
        {
            if (nvExtension && std::min(app.apiVersion, context->properties.apiVersion) >= VK_API_VERSION_1_3)
            {
                fullSubgroups.pNext = &workgroup;
            }
            VkPhysicalDeviceFeatures2 supported{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &features11 };
            vkGetPhysicalDeviceFeatures2(context->physical, &supported);
            if (features11.storageBuffer16BitAccess && features12.shaderFloat16 && features12.vulkanMemoryModel
                && features12.vulkanMemoryModelDeviceScope && cooperative.cooperativeMatrix
                && bf16.shaderBFloat16Type && bf16.shaderBFloat16CooperativeMatrix && fullSubgroups.computeFullSubgroups)
            {
                features11 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &features12 };
                features11.storageBuffer16BitAccess = VK_TRUE;
                features12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &cooperative };
                features12.shaderFloat16 = VK_TRUE;
                features12.vulkanMemoryModel = VK_TRUE;
                features12.vulkanMemoryModelDeviceScope = VK_TRUE;
                cooperative.cooperativeMatrixRobustBufferAccess = VK_FALSE;
                bf16.shaderBFloat16DotProduct = VK_FALSE;
                fullSubgroups.subgroupSizeControl = VK_FALSE;
                deviceInfo.pNext = &features11;
                deviceInfo.enabledExtensionCount = baseExtensions;
                deviceInfo.ppEnabledExtensionNames = bf16Extensions;
                context->bf16CooperativeSupported = true;
                if (workgroup.cooperativeMatrixWorkgroupScope && workgroup.cooperativeMatrixFlexibleDimensions && workgroup.cooperativeMatrixTensorAddressing)
                {
                    context->bf16WorkgroupDepth = bf16WorkgroupDepth(context->instance, context->physical, context->bf16ColumnPanel, context->bf16CompactTile);
                }
                if (context->bf16WorkgroupDepth)
                {
                    workgroup = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV };
                    workgroup.cooperativeMatrixWorkgroupScope = VK_TRUE;
                    workgroup.cooperativeMatrixFlexibleDimensions = VK_TRUE;
                    workgroup.cooperativeMatrixTensorAddressing = VK_TRUE;
                    ++deviceInfo.enabledExtensionCount;
                }
                else
                {
                    fullSubgroups.pNext = nullptr;
                }
            }
        }
        // BF16 storage shaders convert uint16_t payloads in registers without matrix instructions.
        context->storageBuffer16BitAccess = context->bf16CooperativeSupported;
        VkPhysicalDevice16BitStorageFeatures storage16{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES };
        if (context->isAmdVendor() && !context->storageBuffer16BitAccess && std::min(app.apiVersion, context->properties.apiVersion) >= VK_API_VERSION_1_1)
        {
            VkPhysicalDeviceFeatures2 supported{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &storage16 };
            vkGetPhysicalDeviceFeatures2(context->physical, &supported);
            if (storage16.storageBuffer16BitAccess)
            {
                storage16 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES };
                storage16.storageBuffer16BitAccess = VK_TRUE;
                deviceInfo.pNext = &storage16;
                context->storageBuffer16BitAccess = true;
            }
        }
        // The NN panel can load its two read-only matrices by device address.
        VkPhysicalDeviceBufferDeviceAddressFeatures addresses{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES };
        if (context->isNvidiaVendor() && std::min(app.apiVersion, context->properties.apiVersion) >= VK_API_VERSION_1_2)
        {
            VkPhysicalDeviceFeatures2 supported{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &addresses };
            vkGetPhysicalDeviceFeatures2(context->physical, &supported);
            if (addresses.bufferDeviceAddress)
            {
                context->gemmInputAddresses = true;
                // Do not chain both forms of the Vulkan 1.2 feature.
                if (deviceInfo.pNext == &features11) { features12.bufferDeviceAddress = VK_TRUE; }
                else
                {
                    addresses = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES };
                    addresses.bufferDeviceAddress = VK_TRUE;
                    addresses.pNext = const_cast<void*>(deviceInfo.pNext);
                    deviceInfo.pNext = &addresses;
                }
            }
        }
        auto atomic = storageFloat32AtomicAddFeatures(context->physical);
        std::array<const char*, std::size(bf16Extensions) + 3> enabledExtensions{};
        if (deviceInfo.enabledExtensionCount)
        {
            std::copy_n(deviceInfo.ppEnabledExtensionNames, deviceInfo.enabledExtensionCount, enabledExtensions.begin());
        }
        deviceInfo.ppEnabledExtensionNames = enabledExtensions.data();
        const char* disabledReason = "SDK lacks VK_EXT_shader_64bit_indexing";
#ifdef VK_EXT_shader_64bit_indexing
        VkPhysicalDeviceFeatures wideFeatures{};
        VkPhysicalDeviceMaintenance5FeaturesKHR maintenance{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR };
        VkPhysicalDeviceShader64BitIndexingFeaturesEXT indexing{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_64_BIT_INDEXING_FEATURES_EXT, &maintenance };
        const char* wideExtensions[] = { VK_KHR_MAINTENANCE_5_EXTENSION_NAME, VK_EXT_SHADER_64BIT_INDEXING_EXTENSION_NAME };
        if (!spirv16) { disabledReason = "Vulkan 1.3 unavailable"; }
        else if (!supportsExtensions(context->physical, wideExtensions, std::size(wideExtensions))) { disabledReason = "missing VK_EXT_shader_64bit_indexing or VK_KHR_maintenance5"; }
        else
        {
            VkPhysicalDeviceFeatures2 query{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &indexing };
            vkGetPhysicalDeviceFeatures2(context->physical, &query);
            if (!indexing.shader64BitIndexing) { disabledReason = "shader64BitIndexing unavailable"; }
            else if (!query.features.shaderInt64) { disabledReason = "shaderInt64 unavailable"; }
            else if (!maintenance.maintenance5) { disabledReason = "maintenance5 unavailable"; }
            else
            {
                for (auto name : wideExtensions) { enabledExtensions[deviceInfo.enabledExtensionCount++] = name; }
                maintenance.pNext = const_cast<void*>(deviceInfo.pNext);
                deviceInfo.pNext = &indexing;
                wideFeatures.shaderInt64 = VK_TRUE;
                deviceInfo.pEnabledFeatures = &wideFeatures;
                context->wideIndexingSupported = true;
            }
        }
#endif
        if (!context->wideIndexingSupported)
        {
            std::fprintf(stderr, "vkdnn [%s] 64-bit storage buffer indexing disabled (%s), maxStorageBufferRange=%u bytes\n", context->properties.deviceName, disabledReason, context->properties.limits.maxStorageBufferRange);
        }
        if (atomic.shaderBufferFloat32AtomicAdd)
        {
            enabledExtensions[deviceInfo.enabledExtensionCount++] = VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME;

            atomic.pNext = const_cast<void*>(deviceInfo.pNext);
            deviceInfo.pNext = &atomic;
            context->storageFloat32AtomicAdd = true;
        }
        result = vkCreateDevice(context->physical, &deviceInfo, nullptr, &context->device);
        if (result != VK_SUCCESS) { return resultStatus(result); }
#ifdef VKDNN_GPU_LABELS
        context->beginLabel = reinterpret_cast<PFN_vkCmdBeginDebugUtilsLabelEXT>(vkGetDeviceProcAddr(context->device, "vkCmdBeginDebugUtilsLabelEXT"));
        context->endLabel = reinterpret_cast<PFN_vkCmdEndDebugUtilsLabelEXT>(vkGetDeviceProcAddr(context->device, "vkCmdEndDebugUtilsLabelEXT"));
        if (!context->beginLabel || !context->endLabel) { return vkdnnErrorNotSupported; }
#endif
        context->queues.resize(requestedQueues);
        context->queueMutexes.reserve(requestedQueues);
        for (uint32_t qi = 0; qi < requestedQueues; ++qi)
        {
            vkGetDeviceQueue(context->device, family, qi, &context->queues[qi]);
            context->queueMutexes.push_back(std::make_unique<std::mutex>());
        }
        context->queue = context->queues[0];
        context->queueMutex = context->queueMutexes[0].get();
        VkCommandPoolCreateInfo pool{};
        pool.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pool.queueFamilyIndex = family;
        result = vkCreateCommandPool(context->device, &pool, nullptr, &context->pool);
        if (result != VK_SUCCESS) { return resultStatus(result); }
        VkCommandBufferAllocateInfo command{};
        command.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        command.commandPool = context->pool;
        command.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        command.commandBufferCount = 1;
        result = vkAllocateCommandBuffers(context->device, &command, &context->command);
        if (result != VK_SUCCESS) { return resultStatus(result); }
        VkFenceCreateInfo fence{};
        fence.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        result = vkCreateFence(context->device, &fence, nullptr, &context->fence);
        if (result != VK_SUCCESS) { return resultStatus(result); }
        context->family = family;
        context->index = device;
        *handle = context.release();
        return vkdnnSuccess;
    } catch (const std::bad_alloc&) { return vkdnnErrorMemoryAllocation; } catch (const std::system_error&)
    {
        return vkdnnErrorUnknown;
    }
}

vkdnnError_t vkdnn::createStreamContext(ContextHandle primary, ContextHandle* out)
{
    if (!primary || !out) { return vkdnnErrorInvalidValue; }
    try
    {
        auto child = std::make_unique<vkdnnContext>();
        child->primary = primary;
        child->instance = primary->instance;
        child->physical = primary->physical;
        child->properties = primary->properties;
        child->preserveFloat32 = primary->preserveFloat32;
        child->storageFloat32AtomicAdd = primary->storageFloat32AtomicAdd;
        child->biasChunkSupported = primary->biasChunkSupported;
        child->batchTrainPlaneSupported = primary->batchTrainPlaneSupported;
        child->softmaxSubgroupSupported = primary->softmaxSubgroupSupported;
        child->arithmeticSubgroupSupported = primary->arithmeticSubgroupSupported;
        child->layerStripSupported = primary->layerStripSupported;
        child->pointDwSubgroupSupported = primary->pointDwSubgroupSupported;
        child->wideIndexingSupported = primary->wideIndexingSupported;
        child->gemmInputAddresses = primary->gemmInputAddresses;
        child->storageBuffer16BitAccess = primary->storageBuffer16BitAccess;
        child->bf16CooperativeSupported = primary->bf16CooperativeSupported;
        child->bf16WorkgroupDepth = primary->bf16WorkgroupDepth;
        child->bf16ColumnPanel = primary->bf16ColumnPanel;
        child->bf16CompactTile = primary->bf16CompactTile;
        child->firstDwShuffleSupported = primary->firstDwShuffleSupported;
        child->waveRowShuffleSupported = primary->waveRowShuffleSupported;
        child->device = primary->device;
        child->family = primary->family;
        child->index = primary->index;
        child->asynchronous = primary->asynchronous;
        const uint32_t qIdx = primary->nextQueue.fetch_add(1) % static_cast<uint32_t>(primary->queues.size());
        child->queue = primary->queues[qIdx];
        child->queueMutex = primary->queueMutexes[qIdx].get();
        VkCommandPoolCreateInfo pool{};
        pool.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pool.queueFamilyIndex = child->family;
        auto result = vkCreateCommandPool(child->device, &pool, nullptr, &child->pool);
        if (result != VK_SUCCESS) { return resultStatus(result); }
        VkCommandBufferAllocateInfo command{};
        command.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        command.commandPool = child->pool;
        command.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        command.commandBufferCount = 1;
        result = vkAllocateCommandBuffers(child->device, &command, &child->command);
        if (result != VK_SUCCESS) { return resultStatus(result); }
        VkFenceCreateInfo fence{};
        fence.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        result = vkCreateFence(child->device, &fence, nullptr, &child->fence);
        if (result != VK_SUCCESS) { return resultStatus(result); }
        *out = child.release();
        return vkdnnSuccess;
    } catch (const std::bad_alloc&) { return vkdnnErrorMemoryAllocation; } catch (const std::system_error&)
    {
        return vkdnnErrorUnknown;
    }
}

vkdnnError_t vkdnn::destroyStreamContext(ContextHandle streamContext)
{
    if (!streamContext) { return vkdnnSuccess; }
    auto status = synchronizeContext(streamContext);
    std::vector<vkdnnMemory_t> owned(streamContext->allocations.begin(), streamContext->allocations.end());
    for (auto mem : owned)
    {
        auto freed = freeMemory(streamContext, mem);
        if (status == vkdnnSuccess && freed != vkdnnSuccess) { status = freed; }
    }
    delete streamContext;
    return status;
}

#ifdef VKDNN_REDUCE_SAMPLE
struct ReductionSamples
{
    struct Entry
    {
        uint64_t calls = 0, samples = 0;
        std::array<double, 5> microseconds{};
    };
    std::map<std::pair<uint32_t, uint32_t>, Entry> entries;
    ~ReductionSamples()
    {
        for (const auto& item : entries)
        {
            const auto& entry = item.second;
            std::fprintf(stderr, "REDUCESAMPLE,%u,%u,%llu,%llu,%.3f,%.3f,%.3f,%.3f,%.3f\n",
                item.first.first, item.first.second, static_cast<unsigned long long>(entry.calls),
                static_cast<unsigned long long>(entry.samples), entry.microseconds[0], entry.microseconds[1],
                entry.microseconds[2], entry.microseconds[3], entry.microseconds[4]);
        }
    }
};
#endif
vkdnnError_t vkdnn::reduceBuffers(ContextHandle handle, vkdnnMemory_t first, vkdnnMemory_t second,
    float* output, const GemmParams& params)
{
#ifdef VKDNN_REDUCE_SAMPLE
    static thread_local ReductionSamples statistics;
    auto& sample = statistics.entries[{ params.transa, params.k }];
    bool measured = (++sample.calls % 64) == 1;
    std::array<std::chrono::steady_clock::time_point, 6> timestamps{};
    if (measured) { timestamps[0] = std::chrono::steady_clock::now(); }
#endif
    auto& reduction = handle->reduction;
    if (!reduction.buffer)
    {
        auto status = allocateBuffer(handle, sizeof(float), VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, reduction);
        if (status != vkdnnSuccess) { return status; }
    }
    auto status = gemmBuffers(handle, first, second, &reduction, params);
    if (status != vkdnnSuccess) { return status; }
#ifdef VKDNN_REDUCE_SAMPLE
    if (measured) { timestamps[1] = std::chrono::steady_clock::now(); }
#endif
    if (handle->asynchronous)
    {
        size_t last = (handle->nextSubmission + handle->submissions.size() - 1) % handle->submissions.size();
        auto& submission = *handle->submissions[last];
        status = flushSubmissions(handle);
        if (status != vkdnnSuccess) { return status; }
#ifdef VKDNN_REDUCE_SAMPLE
        if (measured) { timestamps[2] = std::chrono::steady_clock::now(); }
#endif
        status = resultStatus(vkWaitForFences(handle->device, 1, &submission.completionFence, VK_TRUE, UINT64_MAX));
        if (status != vkdnnSuccess) { return status; }
        submission.pending = false;
    }
#ifdef VKDNN_REDUCE_SAMPLE
    if (measured) { timestamps[3] = std::chrono::steady_clock::now(); }
#endif
    void* mapped = nullptr;
    auto result = vkMapMemory(handle->device, reduction.allocation, 0, VK_WHOLE_SIZE, 0, &mapped);
    if (result != VK_SUCCESS) { return resultStatus(result); }
#ifdef VKDNN_REDUCE_SAMPLE
    if (measured) { timestamps[4] = std::chrono::steady_clock::now(); }
#endif
    VkMappedMemoryRange range{ VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE };
    range.memory = reduction.allocation;
    range.size = VK_WHOLE_SIZE;
    result = vkInvalidateMappedMemoryRanges(handle->device, 1, &range);
    if (result == VK_SUCCESS) { std::memcpy(output, mapped, sizeof(float)); }
    vkUnmapMemory(handle->device, reduction.allocation);
#ifdef VKDNN_REDUCE_SAMPLE
    if (measured && handle->asynchronous)
    {
        timestamps[5] = std::chrono::steady_clock::now();
        ++sample.samples;
        for (size_t stage = 0; stage < sample.microseconds.size(); ++stage)
        {
            sample.microseconds[stage] += std::chrono::duration<double, std::micro>(timestamps[stage + 1] - timestamps[stage]).count();
        }
    }
#endif
    return resultStatus(result);
}

vkdnnError_t vkdnn::destroyContext(ContextHandle handle)
{
    if (handle && handle->batchNormPartial)
    {
        auto status = freeMemory(handle, handle->batchNormPartial);
        if (status != vkdnnSuccess) { return status; }
        handle->batchNormPartial = nullptr;
    }
    if (handle && handle->biasPartial)
    {
        auto status = freeMemory(handle, handle->biasPartial);
        if (status != vkdnnSuccess) { return status; }
        handle->biasPartial = nullptr;
    }
    if (handle && handle->gemmPartial)
    {
        auto status = freeMemory(handle, handle->gemmPartial);
        if (status != vkdnnSuccess) { return status; }
        handle->gemmPartial = nullptr;
    }
    if (handle && handle->bf16Accumulator)
    {
        auto status = freeMemory(handle, handle->bf16Accumulator);
        if (status != vkdnnSuccess) { return status; }
        handle->bf16Accumulator = nullptr;
    }
    if (handle && handle->findTemporary)
    {
        auto status = freeMemory(handle, handle->findTemporary);
        if (status != vkdnnSuccess) { return status; }
        handle->findTemporary = nullptr;
    }
    if (handle && handle->convolutionPartial)
    {
        auto status = freeMemory(handle, handle->convolutionPartial);
        if (status != vkdnnSuccess) { return status; }
        handle->convolutionPartial = nullptr;
    }
    if (!handle || !handle->allocations.empty()) { return vkdnnErrorInvalidValue; }
    auto status = resultStatus(vkDeviceWaitIdle(handle->device));
    if (status != vkdnnSuccess && status != vkdnnErrorDeviceLost) { return status; }
    delete handle;
    return status;
}

vkdnnError_t vkdnn::setExecutionMode(ContextHandle handle, vkdnnExecutionMode mode)
{
    auto status = synchronizeContext(handle);
    if (status == vkdnnSuccess) { handle->asynchronous = mode == vkdnnExecutionAsynchronous; }
    return status;
}

vkdnnError_t vkdnn::synchronizeContext(ContextHandle handle)
{
    if (!handle) { return vkdnnErrorInvalidValue; }
    auto status = flushSubmissions(handle);
    if (status != vkdnnSuccess) { return status; }
    std::vector<VkFence> fences;
    for (auto& submission : handle->submissions)
    {
        if (submission && submission->pending && submission->completionFence != VK_NULL_HANDLE)
        {
            if (std::find(fences.begin(), fences.end(), submission->completionFence) == fences.end())
            {
                fences.push_back(submission->completionFence);
            }
        }
    }
    VkResult result = VK_SUCCESS;
    if (!fences.empty())
    {
        result = vkWaitForFences(handle->device, static_cast<uint32_t>(fences.size()), fences.data(), VK_TRUE, UINT64_MAX);
    }
    if (result == VK_SUCCESS)
    {
        handle->stagingBusy = false;
        for (auto& submission : handle->submissions)
        {
            if (submission && submission->pending)
            {
                submission->pending = false;
                submission->completionFence = VK_NULL_HANDLE;
            }
#ifdef VKDNN_PROFILE
            if (submission) { submission->collect(); }
#endif
        }
    }
    return resultStatus(result);
}

vkdnnError_t vkdnn::queryContext(ContextHandle handle)
{
    if (!handle) { return vkdnnErrorInvalidValue; }
    auto status = flushSubmissions(handle);
    if (status != vkdnnSuccess) { return status; }
    for (auto& submission : handle->submissions)
    {
        if (submission && submission->pending && submission->completionFence != VK_NULL_HANDLE)
        {
            auto result = vkGetFenceStatus(handle->device, submission->completionFence);
            if (result == VK_NOT_READY) { return vkdnnErrorNotReady; }
            if (result != VK_SUCCESS) { return resultStatus(result); }
            for (auto& other : handle->submissions)
            {
                if (other && other->pending && other->completionFence == submission->completionFence)
                {
                    other->pending = false;
                    other->completionFence = VK_NULL_HANDLE;
                }
            }
        }
    }
    return vkdnnSuccess;
}

static vkdnnError_t batchWindowBegin(ContextHandle handle)
{
    if (!handle || handle->windowActive) { return vkdnnErrorInvalidValue; }
    auto status = synchronizeContext(handle);
    if (status != vkdnnSuccess) { return status; }
    if (!handle->windowQueries)
    {
        uint32_t count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(handle->physical, &count, nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(handle->physical, &count, families.data());
        uint32_t bits = families[handle->family].timestampValidBits;
        if (!bits || !handle->properties.limits.timestampComputeAndGraphics) { return vkdnnErrorNotSupported; }
        handle->windowMask = UINT64_MAX >> (64 - bits);
        VkQueryPoolCreateInfo info{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
        info.queryType = VK_QUERY_TYPE_TIMESTAMP;
        info.queryCount = 2;
        auto result = vkCreateQueryPool(handle->device, &info, nullptr, &handle->windowQueries);
        if (result != VK_SUCCESS) { return resultStatus(result); }
    }
    handle->windowStarted = false;
    handle->windowActive = true;
    return vkdnnSuccess;
}

static vkdnnError_t batchWindowEnd(ContextHandle handle, double* microseconds)
{
    if (!handle || !microseconds || !handle->windowActive) { return vkdnnErrorInvalidValue; }
    handle->windowActive = false;
    if (!handle->windowStarted) { return vkdnnErrorInvalidValue; }
    auto status = flushSubmissions(handle);
    if (status != vkdnnSuccess) { return status; }
    auto result = vkResetCommandPool(handle->device, handle->pool, 0);
    if (result != VK_SUCCESS) { return resultStatus(result); }
    VkCommandBufferBeginInfo begin{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    result = vkBeginCommandBuffer(handle->command, &begin);
    if (result != VK_SUCCESS) { return resultStatus(result); }
    vkCmdWriteTimestamp(handle->command, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, handle->windowQueries, 1);
    result = vkEndCommandBuffer(handle->command);
    if (result != VK_SUCCESS) { return resultStatus(result); }
    result = vkResetFences(handle->device, 1, &handle->fence);
    if (result != VK_SUCCESS) { return resultStatus(result); }
    VkSubmitInfo submit{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &handle->command;
    result = submitQueue(handle, &submit, handle->fence);
    if (result != VK_SUCCESS) { return resultStatus(result); }
    result = vkWaitForFences(handle->device, 1, &handle->fence, VK_TRUE, UINT64_MAX);
    if (result != VK_SUCCESS) { return resultStatus(result); }
    uint64_t ticks[2]{};
    result = vkGetQueryPoolResults(handle->device, handle->windowQueries, 0, 2, sizeof(ticks), ticks, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
    if (result != VK_SUCCESS) { return resultStatus(result); }
    *microseconds = double((ticks[1] - ticks[0]) & handle->windowMask) * handle->properties.limits.timestampPeriod / 1000;
    return vkdnnSuccess;
}

vkdnnError_t vkdnn::windowBegin(ContextHandle handle) { return batchWindowBegin(handle); }
vkdnnError_t vkdnn::windowEnd(ContextHandle handle, double* microseconds) { return batchWindowEnd(handle, microseconds); }

vkdnnError_t vkdnn::allocateMemory(ContextHandle handle, vkdnnMemory_t* memory, size_t bytes)
{
    if (!handle || !memory || !bytes || bytes > std::numeric_limits<size_t>::max() - 3)
    {
        return vkdnnErrorInvalidValue;
    }
    try
    {
        auto allocation = std::make_unique<vkdnnMemory>();
        const auto alignedBytes = (bytes + 3) & ~VkDeviceSize(3);
        auto status = allocateBuffer(handle, alignedBytes, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, *allocation, 0, handle->gemmInputAddresses);
        if (status != vkdnnSuccess && handle->gemmInputAddresses)
        {
            status = allocateBuffer(handle, alignedBytes, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, *allocation);
        }
        if (status != vkdnnSuccess) { return status; }
        allocation->size = bytes;
        try
        {
            handle->allocations.insert(allocation.get());
        } catch (const std::bad_alloc&)
        {
            releaseBuffer(handle, *allocation);
            return vkdnnErrorMemoryAllocation;
        }
        *memory = allocation.release();
        return vkdnnSuccess;
    } catch (const std::bad_alloc&) { return vkdnnErrorMemoryAllocation; }
}

vkdnnError_t vkdnn::freeMemory(ContextHandle handle, vkdnnMemory_t memory)
{
    if (!handle || !memory || !handle->allocations.count(memory)) { return vkdnnErrorInvalidValue; }
    if (handle->asynchronous)
    {
        auto status = synchronizeContext(handle);
        if (status != vkdnnSuccess) { return status; }
    }
    releaseBuffer(handle, *memory);
    handle->allocations.erase(memory);
    delete memory;
    return vkdnnSuccess;
}

vkdnnError_t vkdnn::copyHtoD(ContextHandle handle, vkdnnMemory_t dst, size_t offset, const void* src, size_t bytes, bool asynchronous)
{
    if (!src || !validRange(handle, dst, offset, bytes)) { return vkdnnErrorInvalidValue; }
    return transfer(handle, dst, offset, const_cast<void*>(src), bytes, true, asynchronous);
}

vkdnnError_t vkdnn::copyDtoH(ContextHandle handle, void* dst, vkdnnMemory_t src, size_t offset, size_t bytes)
{
    if (!dst || !validRange(handle, src, offset, bytes)) { return vkdnnErrorInvalidValue; }
    return transfer(handle, src, offset, dst, bytes, false);
}

vkdnnError_t vkdnn::copyDtoD(ContextHandle handle, vkdnnMemory_t dst, size_t dstOffset, vkdnnMemory_t src, size_t srcOffset, size_t bytes)
{
    if (!validRange(handle, dst, dstOffset, bytes) || !validRange(handle, src, srcOffset, bytes))
    {
        return vkdnnErrorInvalidValue;
    }
    if (dst == src && bytes && dstOffset < srcOffset + bytes && srcOffset < dstOffset + bytes)
    {
        return vkdnnErrorInvalidValue;
    }
    if (!bytes) { return vkdnnSuccess; }
    VkBufferCopy region{ srcOffset, dstOffset, bytes };
    return copyBufferRegions(handle, dst->buffer, src->buffer, 1, &region, handle->asynchronous && !handle->tuning);
}

vkdnnError_t vkdnn::copyDtoD2D(ContextHandle handle, vkdnnMemory_t dst, size_t dstOffset, size_t dstPitch,
    vkdnnMemory_t src, size_t srcOffset, size_t srcPitch, size_t width, size_t height)
{
    std::vector<VkBufferCopy> regions(height);
    for (size_t row = 0; row < height; ++row) { regions[row] = { srcOffset + row * srcPitch, dstOffset + row * dstPitch, width }; }
    return copyBufferRegions(handle, dst->buffer, src->buffer, static_cast<uint32_t>(height), regions.data(), handle->asynchronous && !handle->tuning);
}

vkdnnError_t vkdnn::setMemory(ContextHandle handle, vkdnnMemory_t memory, size_t offset, int value, size_t bytes)
{
    if (!validRange(handle, memory, offset, bytes)) { return vkdnnErrorInvalidValue; }
    if (!bytes) { return vkdnnSuccess; }
    try
    {
        std::vector<unsigned char> host(bytes, static_cast<unsigned char>(value));
        return transfer(handle, memory, offset, host.data(), bytes, true);
    } catch (const std::bad_alloc&) { return vkdnnErrorMemoryAllocation; }
}

namespace vkdnn
{
vkdnnError_t absMaxIndex(ContextHandle context, vkdnnMemory_t x, const AbsMaxParams& params, int* result)
{
    static_assert(sizeof(int) == sizeof(uint32_t));
    auto& reduction = context->reduction;
    if (!reduction.buffer)
    {
        auto status = allocateBuffer(context, sizeof(uint32_t), VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, reduction);
        if (status != vkdnnSuccess) { return status; }
    }
    auto status = absMaxDispatch(context, x, &reduction, params);
    if (status != vkdnnSuccess) { return status; }
    if (context->asynchronous)
    {
        status = synchronizeContext(context);
        if (status != vkdnnSuccess) { return status; }
    }
    void* mapped = nullptr;
    auto vkStatus = vkMapMemory(context->device, reduction.allocation, 0, VK_WHOLE_SIZE, 0, &mapped);
    if (vkStatus != VK_SUCCESS) { return resultStatus(vkStatus); }
    VkMappedMemoryRange range{ VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE };
    range.memory = reduction.allocation;
    range.size = VK_WHOLE_SIZE;
    vkStatus = vkInvalidateMappedMemoryRanges(context->device, 1, &range);
    if (vkStatus == VK_SUCCESS) { std::memcpy(result, mapped, sizeof(uint32_t)); }
    vkUnmapMemory(context->device, reduction.allocation);
    return resultStatus(vkStatus);
}
}    //namespace vkdnn
