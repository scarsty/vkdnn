#include "convolution_routes.h"
#include "runtime_internal.h"

#include "profile_internal.h"
#include <atomic>
#include <cstdio>
#include <vulkan/vulkan.h>

#ifdef VKDNN_PROFILE
#if defined(VKDNN_H8_FINITE_PROBE) && !defined(VKDNN_TRACE_CONVOLUTION)
#define VKDNN_TRACE_CONVOLUTION
#endif
#ifdef VKDNN_TRACE_CONVOLUTION
static std::atomic<uint64_t> convolutionSequence{ 0 };
static thread_local std::string activeConvolution;
static thread_local bool firstConvolutionStage = false;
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
static thread_local std::string convolutionLabel;

#endif

namespace vkdnn
{
struct ShaderBinary
{
    const uint32_t* words;
    size_t bytes;
    template <size_t N>
    constexpr ShaderBinary(const uint32_t (&data)[N]) : words(data), bytes(sizeof(data)) {}
};
}    //namespace vkdnn

static constexpr uint32_t forwardSpirv32[] =
#include "forward_spv.inc"
    ;
static constexpr uint32_t forwardSpirv64[] =
#include "forward_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary forwardSpirv[] = { forwardSpirv32, forwardSpirv64 };
static constexpr uint32_t backwardSpirv32[] =
#include "backward_spv.inc"
    ;
static constexpr uint32_t backwardSpirv64[] =
#include "backward_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary backwardSpirv[] = { backwardSpirv32, backwardSpirv64 };
static constexpr uint32_t activationExtendedForwardSpirv32[] =
#include "activation_extended_forward_spv.inc"
    ;
static constexpr uint32_t activationExtendedForwardSpirv64[] =
#include "activation_extended_forward_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary activationExtendedForwardSpirv[] = { activationExtendedForwardSpirv32, activationExtendedForwardSpirv64 };
static constexpr uint32_t activationExtendedBackwardSpirv32[] =
#include "activation_extended_backward_spv.inc"
    ;
static constexpr uint32_t activationExtendedBackwardSpirv64[] =
#include "activation_extended_backward_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary activationExtendedBackwardSpirv[] = { activationExtendedBackwardSpirv32, activationExtendedBackwardSpirv64 };
static constexpr uint32_t activationExtendedBackwardBfloat16Spirv32[] =
#include "activation_extended_backward_bf16_spv.inc"
    ;
static constexpr uint32_t activationExtendedBackwardBfloat16Spirv64[] =
#include "activation_extended_backward_bf16_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary activationExtendedBackwardBfloat16Spirv[] = { activationExtendedBackwardBfloat16Spirv32, activationExtendedBackwardBfloat16Spirv64 };
static constexpr uint32_t activationExtendedBackwardPairSpirv32[] =
#include "activation_extended_backward_pair_spv.inc"
    ;
static constexpr uint32_t activationExtendedBackwardPairSpirv64[] =
#include "activation_extended_backward_pair_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary activationExtendedBackwardPairSpirv[] = { activationExtendedBackwardPairSpirv32, activationExtendedBackwardPairSpirv64 };
static constexpr uint32_t activationExtendedBackwardWideSpirv32[] =
#include "activation_extended_backward_wide_spv.inc"
    ;
static constexpr uint32_t activationExtendedBackwardWideSpirv64[] =
#include "activation_extended_backward_wide_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary activationExtendedBackwardWideSpirv[] = { activationExtendedBackwardWideSpirv32, activationExtendedBackwardWideSpirv64 };
static constexpr uint32_t depthwisePlaneSpirv32[] =
#include "depthwise_plane_spv.inc"
    ;
static constexpr uint32_t depthwisePlaneSpirv64[] =
#include "depthwise_plane_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary depthwisePlaneSpirv[] = { depthwisePlaneSpirv32, depthwisePlaneSpirv64 };
static constexpr uint32_t rmsSpirv32[] =
#include "rms_spv.inc"
    ;
static constexpr uint32_t rmsSpirv64[] =
#include "rms_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary rmsSpirv[] = { rmsSpirv32, rmsSpirv64 };
static constexpr uint32_t rmsBackwardDxSpirv32[] =
#include "rms_backward_dx_spv.inc"
    ;
static constexpr uint32_t rmsBackwardDxSpirv64[] =
#include "rms_backward_dx_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary rmsBackwardDxSpirv[] = { rmsBackwardDxSpirv32, rmsBackwardDxSpirv64 };
static constexpr uint32_t channelElementwiseSpirv32[] =
#include "channel_elementwise_spv.inc"
    ;
static constexpr uint32_t channelElementwiseSpirv64[] =
#include "channel_elementwise_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary channelElementwiseSpirv[] = { channelElementwiseSpirv32, channelElementwiseSpirv64 };
static constexpr uint32_t concatChannelsSpirv32[] =
#include "concat_channels_spv.inc"
    ;
static constexpr uint32_t concatChannelsSpirv64[] =
#include "concat_channels_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary concatChannelsSpirv[] = { concatChannelsSpirv32, concatChannelsSpirv64 };
static constexpr uint32_t spatialSpirv32[] =
#include "spatial_spv.inc"
    ;
static constexpr uint32_t spatialSpirv64[] =
#include "spatial_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary spatialSpirv[] = { spatialSpirv32, spatialSpirv64 };
static constexpr uint32_t gemmSpirv32[] =
#include "gemm_spv.inc"
    ;
static constexpr uint32_t gemmSpirv64[] =
#include "gemm_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmSpirv[] = { gemmSpirv32, gemmSpirv64 };
static constexpr uint32_t gemmBf16Spirv32[] =
#include "gemm_bf16_spv.inc"
    ;
static constexpr uint32_t gemmBf16Spirv64[] =
#include "gemm_bf16_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmBf16Spirv[] = { gemmBf16Spirv32, gemmBf16Spirv64 };
static constexpr uint32_t gemmBf16CooperativeSpirv32[] =
#include "gemm_bf16_cooperative_spv.inc"
    ;
static constexpr uint32_t gemmBf16CooperativeSpirv64[] =
#include "gemm_bf16_cooperative_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmBf16CooperativeSpirv[] = { gemmBf16CooperativeSpirv32, gemmBf16CooperativeSpirv64 };
static constexpr uint32_t gemmBf16WorkgroupSpirv32[] =
#include "gemm_bf16_workgroup_k32_spv.inc"
    ;
static constexpr uint32_t gemmBf16WorkgroupSpirv64[] =
#include "gemm_bf16_workgroup_k32_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmBf16WorkgroupSpirv[] = { gemmBf16WorkgroupSpirv32, gemmBf16WorkgroupSpirv64 };
static constexpr uint32_t gemmBf16WorkgroupWideKSpirv32[] =
#include "gemm_bf16_workgroup_k64_spv.inc"
    ;
static constexpr uint32_t gemmBf16WorkgroupWideKSpirv64[] =
#include "gemm_bf16_workgroup_k64_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmBf16WorkgroupWideKSpirv[] = { gemmBf16WorkgroupWideKSpirv32, gemmBf16WorkgroupWideKSpirv64 };
static constexpr uint32_t gemmBf16WorkgroupDeepKSpirv32[] =
#include "gemm_bf16_workgroup_k128_spv.inc"
    ;
static constexpr uint32_t gemmBf16WorkgroupDeepKSpirv64[] =
#include "gemm_bf16_workgroup_k128_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmBf16WorkgroupDeepKSpirv[] = { gemmBf16WorkgroupDeepKSpirv32, gemmBf16WorkgroupDeepKSpirv64 };
static constexpr uint32_t gemmBf16WorkgroupStaticNnSpirv32[] =
#include "gemm_bf16_workgroup_static_nn_spv.inc"
    ;
static constexpr uint32_t gemmBf16WorkgroupStaticNnSpirv64[] =
#include "gemm_bf16_workgroup_static_nn_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmBf16WorkgroupStaticNnSpirv[] = { gemmBf16WorkgroupStaticNnSpirv32, gemmBf16WorkgroupStaticNnSpirv64 };
static constexpr uint32_t gemmBf16WorkgroupFullTileSpirv32[] =
#include "gemm_bf16_workgroup_full_tile_spv.inc"
    ;
static constexpr uint32_t gemmBf16WorkgroupFullTileSpirv64[] =
#include "gemm_bf16_workgroup_full_tile_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmBf16WorkgroupFullTileSpirv[] = { gemmBf16WorkgroupFullTileSpirv32, gemmBf16WorkgroupFullTileSpirv64 };
static constexpr uint32_t gemmBf16WorkgroupColumnPanelSpirv32[] =
#include "gemm_bf16_workgroup_column_panel_spv.inc"
    ;
static constexpr uint32_t gemmBf16WorkgroupColumnPanelSpirv64[] =
#include "gemm_bf16_workgroup_column_panel_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmBf16WorkgroupColumnPanelSpirv[] = { gemmBf16WorkgroupColumnPanelSpirv32, gemmBf16WorkgroupColumnPanelSpirv64 };
static constexpr uint32_t gemmBf16WorkgroupSingleNnSpirv32[] =
#include "gemm_bf16_workgroup_single_nn_spv.inc"
    ;
static constexpr uint32_t gemmBf16WorkgroupSingleNnSpirv64[] =
#include "gemm_bf16_workgroup_single_nn_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmBf16WorkgroupSingleNnSpirv[] = { gemmBf16WorkgroupSingleNnSpirv32, gemmBf16WorkgroupSingleNnSpirv64 };
static constexpr uint32_t gemmBf16WorkgroupCompactNnSpirv32[] =
#include "gemm_bf16_workgroup_compact_nn_spv.inc"
    ;
static constexpr uint32_t gemmBf16WorkgroupCompactNnSpirv64[] =
#include "gemm_bf16_workgroup_compact_nn_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmBf16WorkgroupCompactNnSpirv[] = { gemmBf16WorkgroupCompactNnSpirv32, gemmBf16WorkgroupCompactNnSpirv64 };
static constexpr uint32_t gemmBf16WorkgroupCompactWideNnSpirv32[] =
#include "gemm_bf16_workgroup_compact_wide_nn_spv.inc"
    ;
static constexpr uint32_t gemmBf16WorkgroupCompactWideNnSpirv64[] =
#include "gemm_bf16_workgroup_compact_wide_nn_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmBf16WorkgroupCompactWideNnSpirv[] = { gemmBf16WorkgroupCompactWideNnSpirv32, gemmBf16WorkgroupCompactWideNnSpirv64 };
static constexpr uint32_t gemmBf16WorkgroupSingleWideNnSpirv32[] =
#include "gemm_bf16_workgroup_single_wide_nn_spv.inc"
    ;
static constexpr uint32_t gemmBf16WorkgroupSingleWideNnSpirv64[] =
#include "gemm_bf16_workgroup_single_wide_nn_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmBf16WorkgroupSingleWideNnSpirv[] = { gemmBf16WorkgroupSingleWideNnSpirv32, gemmBf16WorkgroupSingleWideNnSpirv64 };
static constexpr uint32_t gemmBf16WorkgroupStaticNtSpirv32[] =
#include "gemm_bf16_workgroup_static_nt_spv.inc"
    ;
static constexpr uint32_t gemmBf16WorkgroupStaticNtSpirv64[] =
#include "gemm_bf16_workgroup_static_nt_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmBf16WorkgroupStaticNtSpirv[] = { gemmBf16WorkgroupStaticNtSpirv32, gemmBf16WorkgroupStaticNtSpirv64 };
static constexpr uint32_t gemmBf16WorkgroupLargeTileSpirv32[] =
#include "gemm_bf16_workgroup_large_tile_spv.inc"
    ;
static constexpr uint32_t gemmBf16WorkgroupLargeTileSpirv64[] =
#include "gemm_bf16_workgroup_large_tile_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmBf16WorkgroupLargeTileSpirv[] = { gemmBf16WorkgroupLargeTileSpirv32, gemmBf16WorkgroupLargeTileSpirv64 };
static constexpr uint32_t gemmBf16WorkgroupFullPanelSpirv32[] =
#include "gemm_bf16_workgroup_full_panel_spv.inc"
    ;
static constexpr uint32_t gemmBf16WorkgroupFullPanelSpirv64[] =
#include "gemm_bf16_workgroup_full_panel_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmBf16WorkgroupFullPanelSpirv[] = { gemmBf16WorkgroupFullPanelSpirv32, gemmBf16WorkgroupFullPanelSpirv64 };
static constexpr uint32_t gemmTnRegisterTileSpirv32[] =
#include "gemm_tn_register_tile_spv.inc"
    ;
static constexpr uint32_t gemmTnRegisterTileSpirv64[] =
#include "gemm_tn_register_tile_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmTnRegisterTileSpirv[] = { gemmTnRegisterTileSpirv32, gemmTnRegisterTileSpirv64 };
static constexpr uint32_t gemmTnSquarePanelSpirv32[] =
#include "gemm_tn_square_panel_spv.inc"
    ;
static constexpr uint32_t gemmTnSquarePanelSpirv64[] =
#include "gemm_tn_square_panel_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmTnSquarePanelSpirv[] = { gemmTnSquarePanelSpirv32, gemmTnSquarePanelSpirv64 };
static constexpr uint32_t gemmNnDirectSpirv32[] =
#include "gemm_nn_direct_spv.inc"
    ;
static constexpr uint32_t gemmNnDirectSpirv64[] =
#include "gemm_nn_direct_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmNnDirectSpirv[] = { gemmNnDirectSpirv32, gemmNnDirectSpirv64 };
static constexpr uint32_t gemmNnReuseSpirv32[] =
#include "gemm_nn_reuse_spv.inc"
    ;
static constexpr uint32_t gemmNnReuseSpirv64[] =
#include "gemm_nn_reuse_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmNnReuseSpirv[] = { gemmNnReuseSpirv32, gemmNnReuseSpirv64 };
static constexpr uint32_t gemmNnPackedSpirv32[] =
#include "gemm_nn_packed_spv.inc"
    ;
static constexpr uint32_t gemmNnPackedSpirv64[] =
#include "gemm_nn_packed_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmNnPackedSpirv[] = { gemmNnPackedSpirv32, gemmNnPackedSpirv64 };
static constexpr uint32_t gemmNnTailSpirv32[] =
#include "gemm_nn_tail_spv.inc"
    ;
static constexpr uint32_t gemmNnTailSpirv64[] =
#include "gemm_nn_tail_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmNnTailSpirv[] = { gemmNnTailSpirv32, gemmNnTailSpirv64 };
static constexpr uint32_t gemmNnK16Spirv32[] =
#include "gemm_nn_k16_spv.inc"
    ;
static constexpr uint32_t gemmNnK16Spirv64[] =
#include "gemm_nn_k16_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmNnK16Spirv[] = { gemmNnK16Spirv32, gemmNnK16Spirv64 };
static constexpr uint32_t gemmNnPlainSpirv32[] =
#include "gemm_nn_plain_spv.inc"
    ;
static constexpr uint32_t gemmNnPlainSpirv64[] =
#include "gemm_nn_plain_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmNnPlainSpirv[] = { gemmNnPlainSpirv32, gemmNnPlainSpirv64 };
static constexpr uint32_t gemmNnRegisterTileSpirv32[] =
#include "gemm_nn_register_tile_spv.inc"
    ;
static constexpr uint32_t gemmNnRegisterTileSpirv64[] =
#include "gemm_nn_register_tile_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmNnRegisterTileSpirv[] = { gemmNnRegisterTileSpirv32, gemmNnRegisterTileSpirv64 };
static constexpr uint32_t gemmNnVectorPanelSpirv32[] =
#include "gemm_nn_vector_panel_spv.inc"
    ;
static constexpr uint32_t gemmNnVectorPanelSpirv64[] =
#include "gemm_nn_vector_panel_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmNnVectorPanelSpirv[] = { gemmNnVectorPanelSpirv32, gemmNnVectorPanelSpirv64 };
static constexpr uint32_t gemmNnSquarePanelSpirv32[] =
#include "gemm_nn_square_panel_spv.inc"
    ;
static constexpr uint32_t gemmNnSquarePanelSpirv64[] =
#include "gemm_nn_square_panel_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmNnSquarePanelSpirv[] = { gemmNnSquarePanelSpirv32, gemmNnSquarePanelSpirv64 };
static constexpr uint32_t gemmNnRowPanelSpirv32[] =
#include "gemm_nn_row_panel_spv.inc"
    ;
static constexpr uint32_t gemmNnRowPanelSpirv64[] =
#include "gemm_nn_row_panel_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmNnRowPanelSpirv[] = { gemmNnRowPanelSpirv32, gemmNnRowPanelSpirv64 };
static constexpr uint32_t gemmNnShortRowPanelSpirv32[] =
#include "gemm_nn_short_row_panel_spv.inc"
    ;
static constexpr uint32_t gemmNnShortRowPanelSpirv64[] =
#include "gemm_nn_short_row_panel_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmNnShortRowPanelSpirv[] = { gemmNnShortRowPanelSpirv32, gemmNnShortRowPanelSpirv64 };
static constexpr uint32_t gemmNnShortRowAddressSpirv32[] =
#include "gemm_nn_short_row_panel_address_spv.inc"
    ;
static constexpr uint32_t gemmNnShortRowAddressSpirv64[] =
#include "gemm_nn_short_row_panel_address_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmNnShortRowAddressSpirv[] = { gemmNnShortRowAddressSpirv32, gemmNnShortRowAddressSpirv64 };
static constexpr uint32_t gemmNnShortRowAddressBiasSpirv32[] =
#include "gemm_nn_short_row_panel_address_bias_spv.inc"
    ;
static constexpr uint32_t gemmNnShortRowAddressBiasSpirv64[] =
#include "gemm_nn_short_row_panel_address_bias_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmNnShortRowAddressBiasSpirv[] = { gemmNnShortRowAddressBiasSpirv32, gemmNnShortRowAddressBiasSpirv64 };
static constexpr uint32_t gemmNnColumnPanelSpirv32[] =
#include "gemm_nn_column_panel_spv.inc"
    ;
static constexpr uint32_t gemmNnColumnPanelSpirv64[] =
#include "gemm_nn_column_panel_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmNnColumnPanelSpirv[] = { gemmNnColumnPanelSpirv32, gemmNnColumnPanelSpirv64 };
static constexpr uint32_t gemmNnTallColumnPanelSpirv32[] =
#include "gemm_nn_tall_column_panel_spv.inc"
    ;
static constexpr uint32_t gemmNnTallColumnPanelSpirv64[] =
#include "gemm_nn_tall_column_panel_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmNnTallColumnPanelSpirv[] = { gemmNnTallColumnPanelSpirv32, gemmNnTallColumnPanelSpirv64 };
static constexpr uint32_t gemmNtShallowPanelSpirv32[] =
#include "gemm_nt_shallow_panel_spv.inc"
    ;
static constexpr uint32_t gemmNtShallowPanelSpirv64[] =
#include "gemm_nt_shallow_panel_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmNtShallowPanelSpirv[] = { gemmNtShallowPanelSpirv32, gemmNtShallowPanelSpirv64 };
static constexpr uint32_t gemmNtRegisterTileSpirv32[] =
#include "gemm_nt_register_tile_spv.inc"
    ;
static constexpr uint32_t gemmNtRegisterTileSpirv64[] =
#include "gemm_nt_register_tile_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmNtRegisterTileSpirv[] = { gemmNtRegisterTileSpirv32, gemmNtRegisterTileSpirv64 };
static constexpr uint32_t gemmNtWidePanelSpirv32[] =
#include "gemm_nt_wide_panel_spv.inc"
    ;
static constexpr uint32_t gemmNtWidePanelSpirv64[] =
#include "gemm_nt_wide_panel_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmNtWidePanelSpirv[] = { gemmNtWidePanelSpirv32, gemmNtWidePanelSpirv64 };
static constexpr uint32_t gemmNtSquarePanelSpirv32[] =
#include "gemm_nt_square_panel_spv.inc"
    ;
static constexpr uint32_t gemmNtSquarePanelSpirv64[] =
#include "gemm_nt_square_panel_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmNtSquarePanelSpirv[] = { gemmNtSquarePanelSpirv32, gemmNtSquarePanelSpirv64 };
static constexpr uint32_t gemmNtColumnPanelSpirv32[] =
#include "gemm_nt_column_panel_spv.inc"
    ;
static constexpr uint32_t gemmNtColumnPanelSpirv64[] =
#include "gemm_nt_column_panel_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmNtColumnPanelSpirv[] = { gemmNtColumnPanelSpirv32, gemmNtColumnPanelSpirv64 };
static constexpr uint32_t gemmNtCompactPanelSpirv32[] =
#include "gemm_nt_compact_panel_spv.inc"
    ;
static constexpr uint32_t gemmNtCompactPanelSpirv64[] =
#include "gemm_nt_compact_panel_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmNtCompactPanelSpirv[] = { gemmNtCompactPanelSpirv32, gemmNtCompactPanelSpirv64 };
static constexpr uint32_t gemmTnSpirv32[] =
#include "gemm_tn_spv.inc"
    ;
static constexpr uint32_t gemmTnSpirv64[] =
#include "gemm_tn_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmTnSpirv[] = { gemmTnSpirv32, gemmTnSpirv64 };
static constexpr uint32_t gemmBatchSpirv32[] =
#include "gemm_batch_spv.inc"
    ;
static constexpr uint32_t gemmBatchSpirv64[] =
#include "gemm_batch_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmBatchSpirv[] = { gemmBatchSpirv32, gemmBatchSpirv64 };
static constexpr uint32_t gemmBatchTailSpirv32[] =
#include "gemm_batch_tail_spv.inc"
    ;
static constexpr uint32_t gemmBatchTailSpirv64[] =
#include "gemm_batch_tail_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmBatchTailSpirv[] = { gemmBatchTailSpirv32, gemmBatchTailSpirv64 };
static constexpr uint32_t gemmSplitTallSpirv32[] =
#include "gemm_split_tall_spv.inc"
    ;
static constexpr uint32_t gemmSplitTallSpirv64[] =
#include "gemm_split_tall_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmSplitTallSpirv[] = { gemmSplitTallSpirv32, gemmSplitTallSpirv64 };
static constexpr uint32_t gemmSplitTallTnSpirv32[] =
#include "gemm_split_tall_tn_spv.inc"
    ;
static constexpr uint32_t gemmSplitTallTnSpirv64[] =
#include "gemm_split_tall_tn_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmSplitTallTnSpirv[] = { gemmSplitTallTnSpirv32, gemmSplitTallTnSpirv64 };
static constexpr uint32_t gemmSplitTallVectorSpirv32[] =
#include "gemm_split_tall_vector_spv.inc"
    ;
static constexpr uint32_t gemmSplitTallVectorSpirv64[] =
#include "gemm_split_tall_vector_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmSplitTallVectorSpirv[] = { gemmSplitTallVectorSpirv32, gemmSplitTallVectorSpirv64 };
static constexpr uint32_t gemmSplitTallTailSpirv32[] =
#include "gemm_split_tall_tail_spv.inc"
    ;
static constexpr uint32_t gemmSplitTallTailSpirv64[] =
#include "gemm_split_tall_tail_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmSplitTallTailSpirv[] = { gemmSplitTallTailSpirv32, gemmSplitTallTailSpirv64 };
static constexpr uint32_t gemmSplitWideSpirv32[] =
#include "gemm_split_wide_spv.inc"
    ;
static constexpr uint32_t gemmSplitWideSpirv64[] =
#include "gemm_split_wide_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmSplitWideSpirv[] = { gemmSplitWideSpirv32, gemmSplitWideSpirv64 };
static constexpr uint32_t gemmSplitCompactSpirv32[] =
#include "gemm_split_panel_32_spv.inc"
    ;
static constexpr uint32_t gemmSplitCompactSpirv64[] =
#include "gemm_split_panel_32_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmSplitCompactSpirv[] = { gemmSplitCompactSpirv32, gemmSplitCompactSpirv64 };
static constexpr uint32_t gemmSplitPanelSpirv32[] =
#include "gemm_split_panel_64_spv.inc"
    ;
static constexpr uint32_t gemmSplitPanelSpirv64[] =
#include "gemm_split_panel_64_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmSplitPanelSpirv[] = { gemmSplitPanelSpirv32, gemmSplitPanelSpirv64 };
static constexpr uint32_t gemmVectorCompactSpirv32[] =
#include "gemm_split_vector_32_spv.inc"
    ;
static constexpr uint32_t gemmVectorCompactSpirv64[] =
#include "gemm_split_vector_32_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmVectorCompactSpirv[] = { gemmVectorCompactSpirv32, gemmVectorCompactSpirv64 };
static constexpr uint32_t gemmVectorPanelSpirv32[] =
#include "gemm_split_vector_64_spv.inc"
    ;
static constexpr uint32_t gemmVectorPanelSpirv64[] =
#include "gemm_split_vector_64_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmVectorPanelSpirv[] = { gemmVectorPanelSpirv32, gemmVectorPanelSpirv64 };
static constexpr uint32_t gemmSplitRectSpirv32[] =
#include "gemm_split_rect_spv.inc"
    ;
static constexpr uint32_t gemmSplitRectSpirv64[] =
#include "gemm_split_rect_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmSplitRectSpirv[] = { gemmSplitRectSpirv32, gemmSplitRectSpirv64 };
static constexpr uint32_t gemmSplitSmallSpirv32[] =
#include "gemm_split_small_spv.inc"
    ;
static constexpr uint32_t gemmSplitSmallSpirv64[] =
#include "gemm_split_small_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmSplitSmallSpirv[] = { gemmSplitSmallSpirv32, gemmSplitSmallSpirv64 };
static constexpr uint32_t gemmSplitNnSpirv32[] =
#include "gemm_split_nn_spv.inc"
    ;
static constexpr uint32_t gemmSplitNnSpirv64[] =
#include "gemm_split_nn_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmSplitNnSpirv[] = { gemmSplitNnSpirv32, gemmSplitNnSpirv64 };
static constexpr uint32_t gemmSplitSpirv32[] =
#include "gemm_split_spv.inc"
    ;
static constexpr uint32_t gemmSplitSpirv64[] =
#include "gemm_split_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmSplitSpirv[] = { gemmSplitSpirv32, gemmSplitSpirv64 };
static constexpr uint32_t gemmMergeSpirv32[] =
#include "gemm_merge_spv.inc"
    ;
static constexpr uint32_t gemmMergeSpirv64[] =
#include "gemm_merge_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary gemmMergeSpirv[] = { gemmMergeSpirv32, gemmMergeSpirv64 };
static constexpr uint32_t convolutionSpirv32[] =
#include "convolution_spv.inc"
    ;
static constexpr uint32_t convolutionSpirv64[] =
#include "convolution_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionSpirv[] = { convolutionSpirv32, convolutionSpirv64 };
static constexpr uint32_t convolutionBiasChunkSpirv32[] =
#include "convolution_bias_chunk_spv.inc"
    ;
static constexpr uint32_t convolutionBiasChunkSpirv64[] =
#include "convolution_bias_chunk_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionBiasChunkSpirv[] = { convolutionBiasChunkSpirv32, convolutionBiasChunkSpirv64 };
static constexpr uint32_t convolutionBiasMergeSpirv32[] =
#include "convolution_bias_merge_spv.inc"
    ;
static constexpr uint32_t convolutionBiasMergeSpirv64[] =
#include "convolution_bias_merge_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionBiasMergeSpirv[] = { convolutionBiasMergeSpirv32, convolutionBiasMergeSpirv64 };
static constexpr uint32_t convolutionTileSpirv32[] =
#include "convolution_tile_spv.inc"
    ;
static constexpr uint32_t convolutionTileSpirv64[] =
#include "convolution_tile_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionTileSpirv[] = { convolutionTileSpirv32, convolutionTileSpirv64 };
static constexpr uint32_t convolutionDwSpirv32[] =
#include "convolution_dw_spv.inc"
    ;
static constexpr uint32_t convolutionDwSpirv64[] =
#include "convolution_dw_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDwSpirv[] = { convolutionDwSpirv32, convolutionDwSpirv64 };
static constexpr uint32_t convolutionDwShuffleSpirv32[] =
#include "convolution_dw_shuffle_spv.inc"
    ;
static constexpr uint32_t convolutionDwShuffleSpirv64[] =
#include "convolution_dw_shuffle_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDwShuffleSpirv[] = { convolutionDwShuffleSpirv32, convolutionDwShuffleSpirv64 };
static constexpr uint32_t convolutionFirstDwSpirv32[] =
#include "convolution_first_dw_spv.inc"
    ;
static constexpr uint32_t convolutionFirstDwSpirv64[] =
#include "convolution_first_dw_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionFirstDwSpirv[] = { convolutionFirstDwSpirv32, convolutionFirstDwSpirv64 };
static constexpr uint32_t convolutionDwPadPairedSpirv32[] =
#include "convolution_dw_pad_paired_spv.inc"
    ;
static constexpr uint32_t convolutionDwPadPairedSpirv64[] =
#include "convolution_dw_pad_paired_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDwPadPairedSpirv[] = { convolutionDwPadPairedSpirv32, convolutionDwPadPairedSpirv64 };
static constexpr uint32_t convolutionFirstFwdSpirv32[] =
#include "convolution_first_fwd_spv.inc"
    ;
static constexpr uint32_t convolutionFirstFwdSpirv64[] =
#include "convolution_first_fwd_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionFirstFwdSpirv[] = { convolutionFirstFwdSpirv32, convolutionFirstFwdSpirv64 };
static constexpr uint32_t convolutionStride2ProtoSpirv32[] =
#include "convolution_stride2_fwd_proto_spv.inc"
    ;
static constexpr uint32_t convolutionStride2ProtoSpirv64[] =
#include "convolution_stride2_fwd_proto_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionStride2ProtoSpirv[] = { convolutionStride2ProtoSpirv32, convolutionStride2ProtoSpirv64 };
static constexpr uint32_t padLocalRegisterSpirv32[] =
#include "pad_local_register_spv.inc"
    ;
static constexpr uint32_t padLocalRegisterSpirv64[] =
#include "pad_local_register_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary padLocalRegisterSpirv[] = { padLocalRegisterSpirv32, padLocalRegisterSpirv64 };
static constexpr uint32_t padLocalRegisterVec2Spirv32[] =
#include "pad_local_register_vec2_spv.inc"
    ;
static constexpr uint32_t padLocalRegisterVec2Spirv64[] =
#include "pad_local_register_vec2_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary padLocalRegisterVec2Spirv[] = { padLocalRegisterVec2Spirv32, padLocalRegisterVec2Spirv64 };
static constexpr uint32_t padLocalSpirv32[] =
#include "pad_local_spv.inc"
    ;
static constexpr uint32_t padLocalSpirv64[] =
#include "pad_local_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary padLocalSpirv[] = { padLocalSpirv32, padLocalSpirv64 };
static constexpr uint32_t convolutionDirectTiledSpirv32[] =
#include "convolution_direct_tiled_spv.inc"
    ;
static constexpr uint32_t convolutionDirectTiledSpirv64[] =
#include "convolution_direct_tiled_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDirectTiledSpirv[] = { convolutionDirectTiledSpirv32, convolutionDirectTiledSpirv64 };
static constexpr uint32_t convolutionDwRowReduceSpirv32[] =
#include "convolution_dw_row_reduce_spv.inc"
    ;
static constexpr uint32_t convolutionDwRowReduceSpirv64[] =
#include "convolution_dw_row_reduce_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDwRowReduceSpirv[] = { convolutionDwRowReduceSpirv32, convolutionDwRowReduceSpirv64 };
static constexpr uint32_t convolutionDwRowAlignedSpirv32[] =
#include "convolution_dw_row_aligned_spv.inc"
    ;
static constexpr uint32_t convolutionDwRowAlignedSpirv64[] =
#include "convolution_dw_row_aligned_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDwRowAlignedSpirv[] = { convolutionDwRowAlignedSpirv32, convolutionDwRowAlignedSpirv64 };
static constexpr uint32_t convolutionDxSplitChannelsSpirv32[] =
#include "convolution_dx_split_channels_spv.inc"
    ;
static constexpr uint32_t convolutionDxSplitChannelsSpirv64[] =
#include "convolution_dx_split_channels_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDxSplitChannelsSpirv[] = { convolutionDxSplitChannelsSpirv32, convolutionDxSplitChannelsSpirv64 };
static constexpr uint32_t convolutionWinogradSpirv32[] =
#include "convolution_winograd_spv.inc"
    ;
static constexpr uint32_t convolutionWinogradSpirv64[] =
#include "convolution_winograd_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionWinogradSpirv[] = { convolutionWinogradSpirv32, convolutionWinogradSpirv64 };
static constexpr uint32_t convolutionFwdLocalSpirv32[] =
#include "convolution_fwd_local_spv.inc"
    ;
static constexpr uint32_t convolutionFwdLocalSpirv64[] =
#include "convolution_fwd_local_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionFwdLocalSpirv[] = { convolutionFwdLocalSpirv32, convolutionFwdLocalSpirv64 };
static constexpr uint32_t convolutionDxLocalSpirv32[] =
#include "convolution_dx_local_spv.inc"
    ;
static constexpr uint32_t convolutionDxLocalSpirv64[] =
#include "convolution_dx_local_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDxLocalSpirv[] = { convolutionDxLocalSpirv32, convolutionDxLocalSpirv64 };
static constexpr uint32_t convolutionDxF43WeightsSpirv32[] =
#include "dx_f43_weights_spv.inc"
    ;
static constexpr uint32_t convolutionDxF43WeightsSpirv64[] =
#include "dx_f43_weights_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDxF43WeightsSpirv[] = { convolutionDxF43WeightsSpirv32, convolutionDxF43WeightsSpirv64 };
static constexpr uint32_t convolutionDxF43Spirv32[] =
#include "dx_f43_spv.inc"
    ;
static constexpr uint32_t convolutionDxF43Spirv64[] =
#include "dx_f43_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDxF43Spirv[] = { convolutionDxF43Spirv32, convolutionDxF43Spirv64 };
static constexpr uint32_t convolutionPrecompSpirv32[] =
#include "convolution_precomp_spv.inc"
    ;
static constexpr uint32_t convolutionPrecompSpirv64[] =
#include "convolution_precomp_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionPrecompSpirv[] = { convolutionPrecompSpirv32, convolutionPrecompSpirv64 };
static constexpr uint32_t convolutionDwStrideDirectWideSpirv32[] =
#include "convolution_dw_stride_direct_wide_spv.inc"
    ;
static constexpr uint32_t convolutionDwStrideDirectWideSpirv64[] =
#include "convolution_dw_stride_direct_wide_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDwStrideDirectWideSpirv[] = { convolutionDwStrideDirectWideSpirv32, convolutionDwStrideDirectWideSpirv64 };
static constexpr uint32_t convolutionDwStrideSlimSpirv32[] =
#include "convolution_dw_stride_slim_spv.inc"
    ;
static constexpr uint32_t convolutionDwStrideSlimSpirv64[] =
#include "convolution_dw_stride_slim_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDwStrideSlimSpirv[] = { convolutionDwStrideSlimSpirv32, convolutionDwStrideSlimSpirv64 };
static constexpr uint32_t convolutionDwStrideRgbPanelSpirv32[] =
#include "convolution_dw_stride_rgb_panel_spv.inc"
    ;
static constexpr uint32_t convolutionDwStrideRgbPanelSpirv64[] =
#include "convolution_dw_stride_rgb_panel_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDwStrideRgbPanelSpirv[] = { convolutionDwStrideRgbPanelSpirv32, convolutionDwStrideRgbPanelSpirv64 };
static constexpr uint32_t convolutionDwStridePackedMergeSpirv32[] =
#include "convolution_dw_stride_packed_merge_spv.inc"
    ;
static constexpr uint32_t convolutionDwStridePackedMergeSpirv64[] =
#include "convolution_dw_stride_packed_merge_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDwStridePackedMergeSpirv[] = { convolutionDwStridePackedMergeSpirv32, convolutionDwStridePackedMergeSpirv64 };
static constexpr uint32_t convolutionDwStrideChannelVectorSpirv32[] =
#include "convolution_dw_stride_channel_vector_spv.inc"
    ;
static constexpr uint32_t convolutionDwStrideChannelVectorSpirv64[] =
#include "convolution_dw_stride_channel_vector_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDwStrideChannelVectorSpirv[] = { convolutionDwStrideChannelVectorSpirv32, convolutionDwStrideChannelVectorSpirv64 };
static constexpr uint32_t convolutionDwStrideVectorPartialSpirv32[] =
#include "convolution_dw_stride_vector_partial_spv.inc"
    ;
static constexpr uint32_t convolutionDwStrideVectorPartialSpirv64[] =
#include "convolution_dw_stride_vector_partial_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDwStrideVectorPartialSpirv[] = { convolutionDwStrideVectorPartialSpirv32, convolutionDwStrideVectorPartialSpirv64 };
static constexpr uint32_t convolutionDwStrideTapMergeSpirv32[] =
#include "convolution_dw_stride_tap_merge_spv.inc"
    ;
static constexpr uint32_t convolutionDwStrideTapMergeSpirv64[] =
#include "convolution_dw_stride_tap_merge_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDwStrideTapMergeSpirv[] = { convolutionDwStrideTapMergeSpirv32, convolutionDwStrideTapMergeSpirv64 };
static constexpr uint32_t convolutionDwStrideTransposeMergeSpirv32[] =
#include "convolution_dw_stride_transpose_merge_spv.inc"
    ;
static constexpr uint32_t convolutionDwStrideTransposeMergeSpirv64[] =
#include "convolution_dw_stride_transpose_merge_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDwStrideTransposeMergeSpirv[] = { convolutionDwStrideTransposeMergeSpirv32, convolutionDwStrideTransposeMergeSpirv64 };
static constexpr uint32_t convolutionStrideForwardPanelSpirv32[] =
#include "convolution_stride_forward_panel_spv.inc"
    ;
static constexpr uint32_t convolutionStrideForwardPanelSpirv64[] =
#include "convolution_stride_forward_panel_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionStrideForwardPanelSpirv[] = { convolutionStrideForwardPanelSpirv32, convolutionStrideForwardPanelSpirv64 };
static constexpr uint32_t convolutionStride2DenseSpirv32[] =
#include "convolution_stride2_dense_spv.inc"
    ;
static constexpr uint32_t convolutionStride2DenseSpirv64[] =
#include "convolution_stride2_dense_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionStride2DenseSpirv[] = { convolutionStride2DenseSpirv32, convolutionStride2DenseSpirv64 };
static constexpr uint32_t convolutionStride2DenseShortSpirv32[] =
#include "convolution_stride2_dense_short_spv.inc"
    ;
static constexpr uint32_t convolutionStride2DenseShortSpirv64[] =
#include "convolution_stride2_dense_short_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionStride2DenseShortSpirv[] = { convolutionStride2DenseShortSpirv32, convolutionStride2DenseShortSpirv64 };
static constexpr uint32_t convolutionStride2WinogradSpirv32[] =
#include "convolution_stride2_winograd_spv.inc"
    ;
static constexpr uint32_t convolutionStride2WinogradSpirv64[] =
#include "convolution_stride2_winograd_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionStride2WinogradSpirv[] = { convolutionStride2WinogradSpirv32, convolutionStride2WinogradSpirv64 };
static constexpr uint32_t convolutionStrideForwardBlockSpirv32[] =
#include "convolution_stride_forward_block_spv.inc"
    ;
static constexpr uint32_t convolutionStrideForwardBlockSpirv64[] =
#include "convolution_stride_forward_block_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionStrideForwardBlockSpirv[] = { convolutionStrideForwardBlockSpirv32, convolutionStrideForwardBlockSpirv64 };
static constexpr uint32_t convolutionStrideForwardPackedSpirv32[] =
#include "convolution_stride_forward_packed_spv.inc"
    ;
static constexpr uint32_t convolutionStrideForwardPackedSpirv64[] =
#include "convolution_stride_forward_packed_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionStrideForwardPackedSpirv[] = { convolutionStrideForwardPackedSpirv32, convolutionStrideForwardPackedSpirv64 };
static constexpr uint32_t convolutionDxCropRgbSpirv32[] =
#include "convolution_dx_crop_rgb_spv.inc"
    ;
static constexpr uint32_t convolutionDxCropRgbSpirv64[] =
#include "convolution_dx_crop_rgb_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDxCropRgbSpirv[] = { convolutionDxCropRgbSpirv32, convolutionDxCropRgbSpirv64 };
static constexpr uint32_t convolutionCropRgbSpirv32[] =
#include "convolution_crop_rgb_spv.inc"
    ;
static constexpr uint32_t convolutionCropRgbSpirv64[] =
#include "convolution_crop_rgb_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionCropRgbSpirv[] = { convolutionCropRgbSpirv32, convolutionCropRgbSpirv64 };
static constexpr uint32_t convolutionStrideForwardRgbSpirv32[] =
#include "convolution_stride_forward_rgb_spv.inc"
    ;
static constexpr uint32_t convolutionStrideForwardRgbSpirv64[] =
#include "convolution_stride_forward_rgb_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionStrideForwardRgbSpirv[] = { convolutionStrideForwardRgbSpirv32, convolutionStrideForwardRgbSpirv64 };
static constexpr uint32_t convolutionDxStrideOrderedPhaseSpirv32[] =
#include "convolution_dx_stride_ordered_phase_spv.inc"
    ;
static constexpr uint32_t convolutionDxStrideOrderedPhaseSpirv64[] =
#include "convolution_dx_stride_ordered_phase_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDxStrideOrderedPhaseSpirv[] = { convolutionDxStrideOrderedPhaseSpirv32, convolutionDxStrideOrderedPhaseSpirv64 };
static constexpr uint32_t convolutionDxStrideCompactPhaseSpirv32[] =
#include "convolution_dx_stride_compact_phase_spv.inc"
    ;
static constexpr uint32_t convolutionDxStrideCompactPhaseSpirv64[] =
#include "convolution_dx_stride_compact_phase_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDxStrideCompactPhaseSpirv[] = { convolutionDxStrideCompactPhaseSpirv32, convolutionDxStrideCompactPhaseSpirv64 };
static constexpr uint32_t convolutionDxStridePackedPhaseSpirv32[] =
#include "convolution_dx_stride_packed_phase_spv.inc"
    ;
static constexpr uint32_t convolutionDxStridePackedPhaseSpirv64[] =
#include "convolution_dx_stride_packed_phase_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDxStridePackedPhaseSpirv[] = { convolutionDxStridePackedPhaseSpirv32, convolutionDxStridePackedPhaseSpirv64 };
static constexpr uint32_t convolutionDxStride2GroupedSpirv32[] =
#include "convolution_dx_stride2_grouped_spv.inc"
    ;
static constexpr uint32_t convolutionDxStride2GroupedSpirv64[] =
#include "convolution_dx_stride2_grouped_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDxStride2GroupedSpirv[] = { convolutionDxStride2GroupedSpirv32, convolutionDxStride2GroupedSpirv64 };
static constexpr uint32_t convolutionDxPatchFoldSpirv32[] =
#include "convolution_dx_patch_fold_spv.inc"
    ;
static constexpr uint32_t convolutionDxPatchFoldSpirv64[] =
#include "convolution_dx_patch_fold_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDxPatchFoldSpirv[] = { convolutionDxPatchFoldSpirv32, convolutionDxPatchFoldSpirv64 };
static constexpr uint32_t convolutionDxStride2PackedSpirv32[] =
#include "convolution_dx_stride2_packed_spv.inc"
    ;
static constexpr uint32_t convolutionDxStride2PackedSpirv64[] =
#include "convolution_dx_stride2_packed_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDxStride2PackedSpirv[] = { convolutionDxStride2PackedSpirv32, convolutionDxStride2PackedSpirv64 };
static constexpr uint32_t convolutionDxStride2PhaseWideSpirv32[] =
#include "convolution_dx_stride2_phase_wide_spv.inc"
    ;
static constexpr uint32_t convolutionDxStride2PhaseWideSpirv64[] =
#include "convolution_dx_stride2_phase_wide_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDxStride2PhaseWideSpirv[] = { convolutionDxStride2PhaseWideSpirv32, convolutionDxStride2PhaseWideSpirv64 };
static constexpr uint32_t convolutionDxStride2PhaseLongSpirv32[] =
#include "convolution_dx_stride2_phase_long_spv.inc"
    ;
static constexpr uint32_t convolutionDxStride2PhaseLongSpirv64[] =
#include "convolution_dx_stride2_phase_long_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDxStride2PhaseLongSpirv[] = { convolutionDxStride2PhaseLongSpirv32, convolutionDxStride2PhaseLongSpirv64 };
static constexpr uint32_t convolutionDwStride2DepthwiseSpirv32[] =
#include "convolution_dw_stride2_depthwise_spv.inc"
    ;
static constexpr uint32_t convolutionDwStride2DepthwiseSpirv64[] =
#include "convolution_dw_stride2_depthwise_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDwStride2DepthwiseSpirv[] = { convolutionDwStride2DepthwiseSpirv32, convolutionDwStride2DepthwiseSpirv64 };
static constexpr uint32_t convolutionDwDepthwise3Spirv32[] =
#include "convolution_dw_depthwise3_spv.inc"
    ;
static constexpr uint32_t convolutionDwDepthwise3Spirv64[] =
#include "convolution_dw_depthwise3_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDwDepthwise3Spirv[] = { convolutionDwDepthwise3Spirv32, convolutionDwDepthwise3Spirv64 };
static constexpr uint32_t convolutionDwHorizontalStripSpirv32[] =
#include "convolution_dw_horizontal_strip_spv.inc"
    ;
static constexpr uint32_t convolutionDwHorizontalStripSpirv64[] =
#include "convolution_dw_horizontal_strip_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDwHorizontalStripSpirv[] = { convolutionDwHorizontalStripSpirv32, convolutionDwHorizontalStripSpirv64 };
static constexpr uint32_t convolutionDwPlaneTileSpirv32[] =
#include "convolution_dw_plane_tile_spv.inc"
    ;
static constexpr uint32_t convolutionDwPlaneTileSpirv64[] =
#include "convolution_dw_plane_tile_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDwPlaneTileSpirv[] = { convolutionDwPlaneTileSpirv32, convolutionDwPlaneTileSpirv64 };
static constexpr uint32_t convolutionDwGroupPanelSpirv32[] =
#include "convolution_dw_group_panel_spv.inc"
    ;
static constexpr uint32_t convolutionDwGroupPanelSpirv64[] =
#include "convolution_dw_group_panel_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDwGroupPanelSpirv[] = { convolutionDwGroupPanelSpirv32, convolutionDwGroupPanelSpirv64 };
static constexpr uint32_t convolutionDwSlidingRowsSpirv32[] =
#include "convolution_dw_sliding_rows_spv.inc"
    ;
static constexpr uint32_t convolutionDwSlidingRowsSpirv64[] =
#include "convolution_dw_sliding_rows_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDwSlidingRowsSpirv[] = { convolutionDwSlidingRowsSpirv32, convolutionDwSlidingRowsSpirv64 };
static constexpr uint32_t convolutionDwWaveRowsSpirv32[] =
#include "convolution_dw_wave_rows_spv.inc"
    ;
static constexpr uint32_t convolutionDwWaveRowsSpirv64[] =
#include "convolution_dw_wave_rows_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDwWaveRowsSpirv[] = { convolutionDwWaveRowsSpirv32, convolutionDwWaveRowsSpirv64 };
static constexpr uint32_t convolutionDwWaveRowsWideSpirv32[] =
#include "convolution_dw_wave_rows_wide_spv.inc"
    ;
static constexpr uint32_t convolutionDwWaveRowsWideSpirv64[] =
#include "convolution_dw_wave_rows_wide_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDwWaveRowsWideSpirv[] = { convolutionDwWaveRowsWideSpirv32, convolutionDwWaveRowsWideSpirv64 };
static constexpr uint32_t convolutionDwStripeSpirv32[] =
#include "convolution_dw_stripe_spv.inc"
    ;
static constexpr uint32_t convolutionDwStripeSpirv64[] =
#include "convolution_dw_stripe_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDwStripeSpirv[] = { convolutionDwStripeSpirv32, convolutionDwStripeSpirv64 };
static constexpr uint32_t convolutionStrideBandSpirv32[] =
#include "convolution_stride_band_spv.inc"
    ;
static constexpr uint32_t convolutionStrideBandSpirv64[] =
#include "convolution_stride_band_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionStrideBandSpirv[] = { convolutionStrideBandSpirv32, convolutionStrideBandSpirv64 };
static constexpr uint32_t convolutionForwardGroup4Spirv32[] =
#include "convolution_forward_group4_spv.inc"
    ;
static constexpr uint32_t convolutionForwardGroup4Spirv64[] =
#include "convolution_forward_group4_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionForwardGroup4Spirv[] = { convolutionForwardGroup4Spirv32, convolutionForwardGroup4Spirv64 };
static constexpr uint32_t convolutionDxWideWindowSpirv32[] =
#include "convolution_dx_wide_window_spv.inc"
    ;
static constexpr uint32_t convolutionDxWideWindowSpirv64[] =
#include "convolution_dx_wide_window_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDxWideWindowSpirv[] = { convolutionDxWideWindowSpirv32, convolutionDxWideWindowSpirv64 };
static constexpr uint32_t convolutionForwardWindowSpirv32[] =
#include "convolution_forward_window_spv.inc"
    ;
static constexpr uint32_t convolutionForwardWindowSpirv64[] =
#include "convolution_forward_window_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionForwardWindowSpirv[] = { convolutionForwardWindowSpirv32, convolutionForwardWindowSpirv64 };
static constexpr uint32_t convolutionDxNarrowPairSpirv32[] =
#include "convolution_dx_narrow_pair_spv.inc"
    ;
static constexpr uint32_t convolutionDxNarrowPairSpirv64[] =
#include "convolution_dx_narrow_pair_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDxNarrowPairSpirv[] = { convolutionDxNarrowPairSpirv32, convolutionDxNarrowPairSpirv64 };
static constexpr uint32_t convolutionDxPhaseQuadSpirv32[] =
#include "convolution_dx_phase_quad_spv.inc"
    ;
static constexpr uint32_t convolutionDxPhaseQuadSpirv64[] =
#include "convolution_dx_phase_quad_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDxPhaseQuadSpirv[] = { convolutionDxPhaseQuadSpirv32, convolutionDxPhaseQuadSpirv64 };
static constexpr uint32_t convolutionDxPhasePairSpirv32[] =
#include "convolution_dx_phase_pair_spv.inc"
    ;
static constexpr uint32_t convolutionDxPhasePairSpirv64[] =
#include "convolution_dx_phase_pair_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDxPhasePairSpirv[] = { convolutionDxPhasePairSpirv32, convolutionDxPhasePairSpirv64 };
static constexpr uint32_t convolutionShallowPairSpirv32[] =
#include "convolution_shallow_pair_spv.inc"
    ;
static constexpr uint32_t convolutionShallowPairSpirv64[] =
#include "convolution_shallow_pair_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionShallowPairSpirv[] = { convolutionShallowPairSpirv32, convolutionShallowPairSpirv64 };
static constexpr uint32_t convolutionBatchPairSpirv32[] =
#include "convolution_batch_pair_spv.inc"
    ;
static constexpr uint32_t convolutionBatchPairSpirv64[] =
#include "convolution_batch_pair_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionBatchPairSpirv[] = { convolutionBatchPairSpirv32, convolutionBatchPairSpirv64 };
static constexpr uint32_t convolutionHorizontalVectorSpirv32[] =
#include "convolution_horizontal_vector_spv.inc"
    ;
static constexpr uint32_t convolutionHorizontalVectorSpirv64[] =
#include "convolution_horizontal_vector_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionHorizontalVectorSpirv[] = { convolutionHorizontalVectorSpirv32, convolutionHorizontalVectorSpirv64 };
static constexpr uint32_t convolutionNarrowWinogradSpirv32[] =
#include "convolution_narrow_winograd_spv.inc"
    ;
static constexpr uint32_t convolutionNarrowWinogradSpirv64[] =
#include "convolution_narrow_winograd_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionNarrowWinogradSpirv[] = { convolutionNarrowWinogradSpirv32, convolutionNarrowWinogradSpirv64 };
static constexpr uint32_t convolutionSlidingRowsSpirv32[] =
#include "convolution_sliding_rows_spv.inc"
    ;
static constexpr uint32_t convolutionSlidingRowsSpirv64[] =
#include "convolution_sliding_rows_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionSlidingRowsSpirv[] = { convolutionSlidingRowsSpirv32, convolutionSlidingRowsSpirv64 };
static constexpr uint32_t convolutionGroupPatchSpirv32[] =
#include "convolution_group_patch_spv.inc"
    ;
static constexpr uint32_t convolutionGroupPatchSpirv64[] =
#include "convolution_group_patch_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionGroupPatchSpirv[] = { convolutionGroupPatchSpirv32, convolutionGroupPatchSpirv64 };
static constexpr uint32_t convolutionGroupPairSpirv32[] =
#include "convolution_group_pair_spv.inc"
    ;
static constexpr uint32_t convolutionGroupPairSpirv64[] =
#include "convolution_group_pair_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionGroupPairSpirv[] = { convolutionGroupPairSpirv32, convolutionGroupPairSpirv64 };
static constexpr uint32_t convolutionShallowPatchSpirv32[] =
#include "convolution_shallow_patch_spv.inc"
    ;
static constexpr uint32_t convolutionShallowPatchSpirv64[] =
#include "convolution_shallow_patch_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionShallowPatchSpirv[] = { convolutionShallowPatchSpirv32, convolutionShallowPatchSpirv64 };
static constexpr uint32_t convolutionHorizontalRowSpirv32[] =
#include "convolution_horizontal_row_spv.inc"
    ;
static constexpr uint32_t convolutionHorizontalRowSpirv64[] =
#include "convolution_horizontal_row_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionHorizontalRowSpirv[] = { convolutionHorizontalRowSpirv32, convolutionHorizontalRowSpirv64 };
static constexpr uint32_t convolutionDxStride2PhaseSpirv32[] =
#include "convolution_dx_stride2_phase_spv.inc"
    ;
static constexpr uint32_t convolutionDxStride2PhaseSpirv64[] =
#include "convolution_dx_stride2_phase_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDxStride2PhaseSpirv[] = { convolutionDxStride2PhaseSpirv32, convolutionDxStride2PhaseSpirv64 };
static constexpr uint32_t convolutionPatchSmallSpirv32[] =
#include "convolution_patch_small_spv.inc"
    ;
static constexpr uint32_t convolutionPatchSmallSpirv64[] =
#include "convolution_patch_small_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionPatchSmallSpirv[] = { convolutionPatchSmallSpirv32, convolutionPatchSmallSpirv64 };
static constexpr uint32_t convolutionDwPatchSmallSpirv32[] =
#include "convolution_dw_patch_small_spv.inc"
    ;
static constexpr uint32_t convolutionDwPatchSmallSpirv64[] =
#include "convolution_dw_patch_small_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDwPatchSmallSpirv[] = { convolutionDwPatchSmallSpirv32, convolutionDwPatchSmallSpirv64 };
static constexpr uint32_t convolutionPatchPanelSpirv32[] =
#include "convolution_patch_panel_spv.inc"
    ;
static constexpr uint32_t convolutionPatchPanelSpirv64[] =
#include "convolution_patch_panel_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionPatchPanelSpirv[] = { convolutionPatchPanelSpirv32, convolutionPatchPanelSpirv64 };
static constexpr uint32_t convolutionSpatialPanelSpirv32[] =
#include "convolution_spatial_panel_spv.inc"
    ;
static constexpr uint32_t convolutionSpatialPanelSpirv64[] =
#include "convolution_spatial_panel_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionSpatialPanelSpirv[] = { convolutionSpatialPanelSpirv32, convolutionSpatialPanelSpirv64 };
static constexpr uint32_t convolutionDxStrideRgbSpirv32[] =
#include "convolution_dx_stride_rgb_spv.inc"
    ;
static constexpr uint32_t convolutionDxStrideRgbSpirv64[] =
#include "convolution_dx_stride_rgb_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDxStrideRgbSpirv[] = { convolutionDxStrideRgbSpirv32, convolutionDxStrideRgbSpirv64 };
static constexpr uint32_t convolutionDwProductSpirv32[] =
#include "convolution_dw_product_spv.inc"
    ;
static constexpr uint32_t convolutionDwProductSpirv64[] =
#include "convolution_dw_product_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDwProductSpirv[] = { convolutionDwProductSpirv32, convolutionDwProductSpirv64 };
static constexpr uint32_t convolutionDwFoldSpirv32[] =
#include "convolution_dw_fold_spv.inc"
    ;
static constexpr uint32_t convolutionDwFoldSpirv64[] =
#include "convolution_dw_fold_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDwFoldSpirv[] = { convolutionDwFoldSpirv32, convolutionDwFoldSpirv64 };
static constexpr uint32_t convolutionDwComponentBlockSpirv32[] =
#include "convolution_dw_component_block_spv.inc"
    ;
static constexpr uint32_t convolutionDwComponentBlockSpirv64[] =
#include "convolution_dw_component_block_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDwComponentBlockSpirv[] = { convolutionDwComponentBlockSpirv32, convolutionDwComponentBlockSpirv64 };
static constexpr uint32_t convolutionDxRgbWindowSpirv32[] =
#include "convolution_dx_rgb_window_spv.inc"
    ;
static constexpr uint32_t convolutionDxRgbWindowSpirv64[] =
#include "convolution_dx_rgb_window_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDxRgbWindowSpirv[] = { convolutionDxRgbWindowSpirv32, convolutionDxRgbWindowSpirv64 };
static constexpr uint32_t convolutionDwRgbWindowSpirv32[] =
#include "convolution_dw_rgb_window_spv.inc"
    ;
static constexpr uint32_t convolutionDwRgbWindowSpirv64[] =
#include "convolution_dw_rgb_window_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDwRgbWindowSpirv[] = { convolutionDwRgbWindowSpirv32, convolutionDwRgbWindowSpirv64 };
static constexpr uint32_t convolutionDxStrideWeightPanelSpirv32[] =
#include "convolution_dx_stride_weight_panel_spv.inc"
    ;
static constexpr uint32_t convolutionDxStrideWeightPanelSpirv64[] =
#include "convolution_dx_stride_weight_panel_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDxStrideWeightPanelSpirv[] = { convolutionDxStrideWeightPanelSpirv32, convolutionDxStrideWeightPanelSpirv64 };
static constexpr uint32_t convolutionImplicitBackwardSpirv32[] =
#include "convolution_implicit_backward_spv.inc"
    ;
static constexpr uint32_t convolutionImplicitBackwardSpirv64[] =
#include "convolution_implicit_backward_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionImplicitBackwardSpirv[] = { convolutionImplicitBackwardSpirv32, convolutionImplicitBackwardSpirv64 };
static constexpr uint32_t convolutionDwWinogradFusedSpirv32[] =
#include "convolution_dw_winograd_fused_spv.inc"
    ;
static constexpr uint32_t convolutionDwWinogradFusedSpirv64[] =
#include "convolution_dw_winograd_fused_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDwWinogradFusedSpirv[] = { convolutionDwWinogradFusedSpirv32, convolutionDwWinogradFusedSpirv64 };
static constexpr uint32_t convolutionDwWinogradFusedPairedSpirv32[] =
#include "convolution_dw_winograd_fused_paired_spv.inc"
    ;
static constexpr uint32_t convolutionDwWinogradFusedPairedSpirv64[] =
#include "convolution_dw_winograd_fused_paired_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDwWinogradFusedPairedSpirv[] = { convolutionDwWinogradFusedPairedSpirv32, convolutionDwWinogradFusedPairedSpirv64 };
static constexpr uint32_t convolutionPointDwSubgroupSpirv32[] =
#include "convolution_point_dw_subgroup_spv.inc"
    ;
static constexpr uint32_t convolutionPointDwSubgroupSpirv64[] =
#include "convolution_point_dw_subgroup_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionPointDwSubgroupSpirv[] = { convolutionPointDwSubgroupSpirv32, convolutionPointDwSubgroupSpirv64 };
static constexpr uint32_t convolutionPointPanelSpirv32[] =
#include "convolution_point_panel_spv.inc"
    ;
static constexpr uint32_t convolutionPointPanelSpirv64[] =
#include "convolution_point_panel_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionPointPanelSpirv[] = { convolutionPointPanelSpirv32, convolutionPointPanelSpirv64 };
static constexpr uint32_t convolutionPointDxTransposeSpirv32[] =
#include "convolution_point_dx_transpose_spv.inc"
    ;
static constexpr uint32_t convolutionPointDxTransposeSpirv64[] =
#include "convolution_point_dx_transpose_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionPointDxTransposeSpirv[] = { convolutionPointDxTransposeSpirv32, convolutionPointDxTransposeSpirv64 };
static constexpr uint32_t convolutionScalarSpirv32[] =
#include "point_scalar_spv.inc"
    ;
static constexpr uint32_t convolutionScalarSpirv64[] =
#include "point_scalar_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionScalarSpirv[] = { convolutionScalarSpirv32, convolutionScalarSpirv64 };
static constexpr uint32_t convolutionPointBatchSpirv32[] =
#include "convolution_point_batch_spv.inc"
    ;
static constexpr uint32_t convolutionPointBatchSpirv64[] =
#include "convolution_point_batch_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionPointBatchSpirv[] = { convolutionPointBatchSpirv32, convolutionPointBatchSpirv64 };
static constexpr uint32_t convolutionPointWideSpirv32[] =
#include "convolution_point_wide_spv.inc"
    ;
static constexpr uint32_t convolutionPointWideSpirv64[] =
#include "convolution_point_wide_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionPointWideSpirv[] = { convolutionPointWideSpirv32, convolutionPointWideSpirv64 };
static constexpr uint32_t convolutionPointBatchFilterSpirv32[] =
#include "convolution_point_batch_filter_spv.inc"
    ;
static constexpr uint32_t convolutionPointBatchFilterSpirv64[] =
#include "convolution_point_batch_filter_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionPointBatchFilterSpirv[] = { convolutionPointBatchFilterSpirv32, convolutionPointBatchFilterSpirv64 };
struct PointBatchParams
{
    uint32_t area, channels, outputs, batches, transposeWeights, srcOffset, weightOffset, dstOffset;
    float alpha, beta;
};
static constexpr uint32_t convolutionDwFusedSpirv32[] =
#include "convolution_dw_fused_spv.inc"
    ;
static constexpr uint32_t convolutionDwFusedSpirv64[] =
#include "convolution_dw_fused_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDwFusedSpirv[] = { convolutionDwFusedSpirv32, convolutionDwFusedSpirv64 };
static constexpr uint32_t convolutionDwPairedSpirv32[] =
#include "convolution_dw_paired_spv.inc"
    ;
static constexpr uint32_t convolutionDwPairedSpirv64[] =
#include "convolution_dw_paired_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionDwPairedSpirv[] = { convolutionDwPairedSpirv32, convolutionDwPairedSpirv64 };
static constexpr uint32_t convolutionFftSpirv32[] =
#include "convolution_fft_spv.inc"
    ;
static constexpr uint32_t convolutionFftSpirv64[] =
#include "convolution_fft_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convolutionFftSpirv[] = { convolutionFftSpirv32, convolutionFftSpirv64 };

namespace vkdnn
{
struct RoutePlan
{
    uint32_t algorithm = 0;
};

struct ConvolutionPlan
{
    uint32_t algorithm = CONV_ALGO_DIRECT;
    uint32_t partitionCount = 0;
};
struct vkdnnMemory
{
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory allocation = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    VkDeviceSize capacity = 0;
    VkDeviceAddress address = 0;
    void* mapped = nullptr;
    bool coherent = false;
};

enum class GemmAlgorithm
{
    Default = 0,
    ScalarPanel = 1,
    VectorPanel = 2,
    EdgePanel = 3,
    SplitEdge = 4,
    MaskedBatch = 5,
    MaskedVector = 6,
    SplitNarrow = 7,
    PerBatch = 8,
    RegisterTile = 9,
    Prefetch = 10,
    LinearVector = 11,
    LinearTail = 12,
    LinearShifted = 13,
    LinearPrefetch = 14,
    Direct = 15,
    SplitFour = 16
};

struct GemmPlan
{
    GemmAlgorithm algorithm;
    uint32_t slices = 0;
    uint32_t columns = 0;
};

struct vkdnnContext
{
#ifdef VKDNN_GPU_LABELS
    PFN_vkCmdBeginDebugUtilsLabelEXT beginLabel = nullptr;
    PFN_vkCmdEndDebugUtilsLabelEXT endLabel = nullptr;
#endif
#ifdef VKDNN_PROFILE
    struct Timeline
    {
        uint64_t submitted = 0, collected = 0, previousEnd = 0;
        std::map<uint64_t, std::array<uint64_t, 3>> completed;
#ifdef VKDNN_BATCH_TIMELINE
        double workMs = 0, innerGapMs = 0, batchGapMs = 0;
        uint64_t batches = 0;
#endif
        void add(uint64_t sequence, const uint64_t* ticks, double period, uint64_t mask, bool batchStart)
        {
            completed.emplace(sequence, std::array<uint64_t, 3>{ ticks[0], ticks[1], uint64_t(batchStart) });
            auto& statistics = vkdnn::statistics();
            std::lock_guard<std::mutex> lock(statistics.mutex);
            while (completed.count(collected))
            {
                auto value = completed.at(collected);
#ifdef VKDNN_BATCH_TIMELINE
                workMs += double((value[1] - value[0]) & mask) * period / 1000000;
                batches += value[2];
                if (collected)
                {
                    auto& gap = value[2] ? batchGapMs : innerGapMs;
                    gap += double((value[0] - previousEnd) & mask) * period / 1000000;
                }
                if ((collected + 1) % 256 == 0)
                {
                    std::fflush(stdout);
                    auto hostMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
                    std::fprintf(stderr, "VKBATCH,%llu,%llu,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n", static_cast<unsigned long long>(collected + 1), static_cast<unsigned long long>(batches), workMs, innerGapMs, batchGapMs, statistics.entries["stage.fence_wait"].milliseconds, statistics.entries["stage.queue_submit"].milliseconds, hostMs);
                }
#endif
                if (collected)
                {
                    auto& entry = statistics.entries["timeline.dispatch_gap"];
                    ++entry.calls;
                    entry.milliseconds += double((value[0] - previousEnd) & mask) * period / 1000000;
                }
                previousEnd = value[1];
                completed.erase(collected++);
            }
        }
    } timeline;
#endif
    struct Submission
    {
        VkDevice device = VK_NULL_HANDLE;
        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandBuffer command = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        VkFence completionFence = VK_NULL_HANDLE;
        VkDescriptorPool descriptors = VK_NULL_HANDLE;
        bool pending = false;
#ifdef VKDNN_PROFILE
        VkQueryPool queries = VK_NULL_HANDLE;
        double timestampPeriod = 0;
        uint64_t timestampMask = 0;
        std::string category;
        bool measured = false;
        Timeline* timeline = nullptr;
        uint64_t sequence = 0;
        bool batchStart = false;
        void collect()
        {
            if (!measured) { return; }
            uint64_t ticks[2]{};
            auto result = vkGetQueryPoolResults(device, queries, 0, 2, sizeof(ticks), ticks, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
            if (result != VK_SUCCESS)
            {
                std::fprintf(stderr, "GPU timestamp read failed: %d\n", int(result));
                return;
            }
            timeline->add(sequence, ticks, timestampPeriod, timestampMask, batchStart);
            auto& statistics = vkdnn::statistics();
            std::lock_guard<std::mutex> lock(statistics.mutex);
            auto& entry = statistics.entries[category];
            ++entry.calls;
            entry.milliseconds += double((ticks[1] - ticks[0]) & timestampMask) * timestampPeriod / 1000000;
#ifdef VKDNN_STAGE_PROFILE
            ++statistics.entries["queries.collected"].calls;
#endif
            measured = false;
        }
#endif
        ~Submission()
        {
#ifdef VKDNN_PROFILE
            if (queries) { vkDestroyQueryPool(device, queries, nullptr); }
#endif
            if (descriptors) { vkDestroyDescriptorPool(device, descriptors, nullptr); }
            if (fence) { vkDestroyFence(device, fence, nullptr); }
            if (pool) { vkDestroyCommandPool(device, pool, nullptr); }
        }
    };
    struct ComputeResources
    {
        VkDevice device;
        const vkdnn::ShaderBinary* code;
        uint32_t bufferCount, paramSize;
        bool wideIndexing = false;
        std::array<uint32_t, 14> specialization{};
        VkShaderModule shader = VK_NULL_HANDLE;
        VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
        VkDescriptorPool pool = VK_NULL_HANDLE;
        VkDescriptorSet set = VK_NULL_HANDLE;
        ~ComputeResources()
        {
            if (pool) { vkDestroyDescriptorPool(device, pool, nullptr); }
            if (pipeline) { vkDestroyPipeline(device, pipeline, nullptr); }
            if (layout) { vkDestroyPipelineLayout(device, layout, nullptr); }
            if (setLayout) { vkDestroyDescriptorSetLayout(device, setLayout, nullptr); }
            if (shader) { vkDestroyShaderModule(device, shader, nullptr); }
        }
    };
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties properties{};
    bool preserveFloat32 = false;
    bool storageFloat32AtomicAdd = false;
    bool biasChunkSupported = false;
    std::atomic<uintptr_t> denseInputHint{ 0 };
    bool batchTrainPlaneSupported = false;
    bool softmaxSubgroupSupported = false;
    bool arithmeticSubgroupSupported = false;
    bool depthwiseFilterSubgroupSupported = false;
    bool layerStripSupported = false;
    bool pointDwSubgroupSupported = false;
    bool wideIndexingSupported = false;
    bool gemmInputAddresses = false;
    bool bf16CooperativeSupported = false;
    uint32_t bf16WorkgroupDepth = 0;
    bool bf16ColumnPanel = false;
    bool bf16CompactTile = false;
    bool firstDwShuffleSupported = false;
    bool waveRowShuffleSupported = false;

    bool firstDwShuffleReported = false;
    vkdnnContext* primary = nullptr;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    std::mutex* queueMutex = nullptr;
    std::vector<VkQueue> queues;
    std::vector<std::unique_ptr<std::mutex>> queueMutexes;
    std::atomic<uint32_t> nextQueue{ 1 };
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer command = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    uint32_t family = 0;
    bool asynchronous = true;
    size_t nextSubmission = 0;
    std::array<std::unique_ptr<Submission>, 64> submissions;
    std::array<Submission*, 32> queuedSubmissions{};
    uint32_t queuedSubmissionCount = 0;
    VkPipeline recordingPipeline = VK_NULL_HANDLE;
    struct ConvolutionChoice
    {
        uint32_t candidate = uint32_t(CONV_ALGO_DIRECT);
        std::map<uint32_t, double> microseconds;
    };
    VkQueryPool tuningQueries = VK_NULL_HANDLE;
    uint64_t tuningTimestampMask = 0;
    double tuningMicroseconds = 0;
    bool tuning = false;
    using RouteKey = std::array<uint32_t, 20>;
    std::map<RouteKey, RoutePlan> measuredRoutes;
    std::map<RouteKey, ConvolutionPlan> convolutionRoutes;
    std::map<RouteKey, GemmPlan> gemmRoutes;
    VkQueryPool windowQueries = VK_NULL_HANDLE;
    uint64_t windowMask = 0;
    bool windowActive = false;
    bool windowStarted = false;
    vkdnnMemory staging;
    bool stagingBusy = false;
    vkdnnMemory reduction;
    vkdnnMemory_t biasPartial = nullptr;
    vkdnnMemory_t convolutionPartial = nullptr;
    vkdnnMemory_t bf16Accumulator = nullptr;
    vkdnnMemory_t findTemporary = nullptr;
    vkdnnMemory_t gemmPartial = nullptr;
    vkdnnMemory_t batchNormPartial = nullptr;
    int index = -1;
    std::unordered_set<vkdnnMemory_t> allocations;
    // Runtime calls serialize and wait for the fence before reusing descriptors.
    // Contexts are explicitly reset, not deleted by DLL process-detach cleanup.
    std::vector<std::unique_ptr<ComputeResources>> compute;

    ~vkdnnContext()
    {
        if (device)
        {
            for (auto& submission : submissions) { submission.reset(); }
            compute.clear();
            if (tuningQueries) { vkDestroyQueryPool(device, tuningQueries, nullptr); }
            if (windowQueries) { vkDestroyQueryPool(device, windowQueries, nullptr); }
            if (staging.mapped && staging.allocation) { vkUnmapMemory(device, staging.allocation); }
            if (staging.buffer) { vkDestroyBuffer(device, staging.buffer, nullptr); }
            if (staging.allocation) { vkFreeMemory(device, staging.allocation, nullptr); }
            if (reduction.buffer) { vkDestroyBuffer(device, reduction.buffer, nullptr); }
            if (reduction.allocation) { vkFreeMemory(device, reduction.allocation, nullptr); }
            if (fence) { vkDestroyFence(device, fence, nullptr); }
            if (pool) { vkDestroyCommandPool(device, pool, nullptr); }
            if (!primary) { vkDestroyDevice(device, nullptr); }
        }
        if (!primary && instance) { vkDestroyInstance(instance, nullptr); }
    }
};

}    //namespace vkdnn
using namespace vkdnn;

static constexpr uint32_t filterPartitions(uint32_t algorithm)
{
    switch (algorithm)
    {
    case CONV_ALGO_DW_SPLIT8: return 8;
    case CONV_ALGO_DW_SPLIT32: return 32;
    case CONV_ALGO_DW_SPLIT64: return 64;
    default: return 1;
    }
}

static uint32_t phasePairChannels(const ConvolutionParams& p)
{
    // Eight channels per pair keep the square stride-two kernels within a short register panel.
    if (p.sh == 2 && p.sw == 2 && p.kh == p.kw && (p.kh == 4 || p.kh == 7)) { return 8; }
    // Reduce register pressure for long, narrow stride phases.
    if (p.sh == 2 && p.sw == 2 && p.fc >= 96 && std::min(p.kh, p.kw) == 4 && std::max(p.kh, p.kw) >= 8) { return 12; }
    return (p.fc + 13) / 14 == (p.fc + 15) / 16 ? 14 : 16;
}

// Wide stride-two dW reuses a padded input tile across eight filters per wave.
// Keep four waves for partial panels and for the larger 7x7 register footprint.
static uint32_t wideRowThreads(const ConvolutionParams& p, const VkPhysicalDeviceLimits& limits)
{
    if (p.kh == 5 && p.kw == 3) { return 256; }
    if (p.kh == 10) { return 448; }
    if (p.kh == 5 && p.w >= 24) { return 320; }
    if (p.sh == 1 && p.sw == 1) { return 128; }
    const bool fullPanel = p.kh == 5 && p.k % 64 == 0 && p.fc >= 112;
    if (fullPanel && limits.maxComputeWorkGroupInvocations >= 512 && limits.maxComputeWorkGroupSize[0] >= 512) { return 512; }
    return 256;
}

static vkdnnError_t convolutionCandidate(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y,
    const ConvolutionParams& params, uint32_t route, int implementation = -1,
    bool scalarOutput = false, bool allowTuning = true);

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

static constexpr uint32_t rmsBackwardDxBindings = 5;
static constexpr uint32_t maxComputeBindings = 32;
static constexpr uint32_t convertDataSpirv32[] =
#include "convert_data_spv.inc"
    ;
static constexpr uint32_t convertDataSpirv64[] =
#include "convert_data_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary convertDataSpirv[] = { convertDataSpirv32, convertDataSpirv64 };

struct DispatchClear
{
    uint32_t binding;
    size_t offset, bytes;
};

static uint32_t batchPanelRoute(const GemmParams& p, bool tail, bool wide)
{
    if (p.transa) { return GEMM_BATCH_PANEL_TRANSPOSE_A; }
    if (p.transb) { return GEMM_BATCH_PANEL_TRANSPOSE_B; }
    if (tail) { return GEMM_BATCH_PANEL_COLUMN_TAIL; }
    return wide ? GEMM_BATCH_PANEL_WIDE : GEMM_BATCH_PANEL_NORMAL;
}

static uint32_t splitNarrowRoute(const GemmParams& p, bool compact)
{
    if (p.transa && p.transb) { return compact ? SPLIT_NARROW_COMPACT_TRANSPOSE_AB : SPLIT_NARROW_TRANSPOSE_AB; }
    if (p.transa) { return compact ? SPLIT_NARROW_COMPACT_TRANSPOSE_A : SPLIT_NARROW_TRANSPOSE_A; }
    if (p.transb) { return compact ? SPLIT_NARROW_COMPACT_TRANSPOSE_B : SPLIT_NARROW_TRANSPOSE_B; }
    return compact ? SPLIT_NARROW_COMPACT : SPLIT_NARROW_NORMAL;
}

static uint32_t directNarrowRoute(const GemmParams& p, bool vectorLoad)
{
    if (p.transa && p.transb) { return vectorLoad ? SPLIT_NARROW_VECTOR_TRANSPOSE_AB : SPLIT_NARROW_DIRECT_TRANSPOSE_AB; }
    if (p.transa) { return vectorLoad ? SPLIT_NARROW_VECTOR_TRANSPOSE_A : SPLIT_NARROW_DIRECT_TRANSPOSE_A; }
    if (p.transb) { return vectorLoad ? SPLIT_NARROW_VECTOR_TRANSPOSE_B : SPLIT_NARROW_DIRECT_TRANSPOSE_B; }
    return vectorLoad ? SPLIT_NARROW_VECTOR : SPLIT_NARROW_DIRECT;
}

static uint32_t gemmBatchTailRoute(uint32_t transa, uint32_t transb)
{
    if (transa != 0 && transb != 0) { return GEMM_BATCH_TAIL_TRANSPOSE_AB; }
    if (transa != 0) { return GEMM_BATCH_TAIL_TRANSPOSE_A; }
    if (transb != 0) { return GEMM_BATCH_TAIL_TRANSPOSE_B; }
    return GEMM_BATCH_TAIL_NORMAL;
}
static vkdnnError_t dispatchBuffers(ContextHandle context, vkdnnMemory_t* memory, uint32_t bufferCount,
    const vkdnn::ShaderBinary* code, const void* params, uint32_t paramSize, uint32_t groups, uint32_t groupsY,
    uint32_t tileExtent = 0, const DispatchClear* clear = nullptr, uint32_t secondSpecialization = 0, uint32_t thirdSpecialization = 0, bool specializeTransform = false)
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
    if (specializeTransform)
    {
        const auto& g = *static_cast<const ConvolutionParams*>(params);
        spec = { tileExtent, secondSpecialization, thirdSpecialization, g.h, g.w, g.oh, g.ow, g.c, g.k, g.groups, g.kh, g.kw, g.fc, g.sh };
    }
    const bool ntPanelSpec = code == gemmNtRegisterTileSpirv && (tileExtent == GEMM_NT_REGISTER_FIXED_PANEL || tileExtent == GEMM_NT_REGISTER_BATCH_GROUP);
    const bool ntSquareSpec = ntPanelSpec || code == gemmNtSquarePanelSpirv || code == gemmNtCompactPanelSpirv || code == gemmNtColumnPanelSpirv;
    if (code == gemmNtShallowPanelSpirv)
    {
        const auto& p = *static_cast<const GemmParams*>(params);
        spec = { p.k, p.lda, p.ldb, p.ldc };
    }
    if (ntSquareSpec)
    {
        const auto& p = *static_cast<const GemmParams*>(params);
        spec = { tileExtent, p.k, p.lda, p.ldb, p.ldc };
        if (code == gemmNtColumnPanelSpirv)
        {
            // Two buffers each hold 128 rows of A and 128 padded columns of B.
            constexpr uint32_t deepBytes = 2 * 24 * (128 + 128) * sizeof(float);
            spec[5] = properties.vendorID == 0x10de && properties.limits.maxComputeSharedMemorySize >= deepBytes ? 24u : 16u;
        }
    }
    const bool squarePanelSpec = code == gemmTnSquarePanelSpirv;
    if (squarePanelSpec) { spec[1] = static_cast<const GemmParams*>(params)->transa; }
    const bool singleNnSpec = code == gemmBf16WorkgroupCompactNnSpirv || code == gemmBf16WorkgroupCompactWideNnSpirv || code == gemmBf16WorkgroupSingleWideNnSpirv || code == gemmBf16WorkgroupSingleNnSpirv || code == gemmBf16WorkgroupFullPanelSpirv;
    if (singleNnSpec)
    {
        const auto& p = *static_cast<const GemmParams*>(params);
        spec = { p.m, p.n, p.k, p.lda, p.ldb, p.ldc };
    }
    const bool scalarSpec = (code == convolutionPointDwSubgroupSpirv && tileExtent >= 1) || code == convolutionDxPatchFoldSpirv || code == convolutionDxStride2PackedSpirv
        || (code == convolutionScalarSpirv && (tileExtent >= POINT_VARIANT_SAMPLED_FORWARD || tileExtent == POINT_VARIANT_DX || tileExtent == POINT_VARIANT_DW || tileExtent == POINT_VARIANT_SPLIT_DW || tileExtent == POINT_VARIANT_ALIGNED_DW))
        || (code == convolutionPatchPanelSpirv && (tileExtent == PATCH_EXPAND_POINT || tileExtent == PATCH_FOLD_STRIDE || tileExtent == PATCH_GROUP_DX || tileExtent == PATCH_FOLD_STRIDE_ODD || tileExtent == PATCH_PACK_VECTOR || tileExtent == PATCH_PACK_TRANSPOSE));
    if (scalarSpec)
    {
        const auto& p = *static_cast<const ConvolutionParams*>(params);
        if (code == convolutionDxPatchFoldSpirv)
        {
            spec = { tileExtent, p.c, p.w, p.h, p.ow, p.oh, p.groups, p.n };
        }
        else if (code == convolutionDxStride2PackedSpirv)
        {
            spec = { tileExtent, p.c, p.k, p.ow, p.oh, p.groups, p.n, p.kh * p.kw, secondSpecialization };
        }
        else if (code == convolutionPointDwSubgroupSpirv)
        {
            spec = { tileExtent, p.w, p.h, p.ow, p.oh };
        }
        else if (code == convolutionPatchPanelSpirv)
        {
            spec = { tileExtent, p.c, p.k, p.w, p.h, p.ow, p.oh, p.groups, p.n };
        }
        else
        {
            spec = { tileExtent, p.c, p.k, p.w, p.h, p.ow, p.oh, p.fc, p.sh, p.groups, p.n };
        }
        // The patch shader reads the group count from fc and specializes the tap geometry.
        if (code == convolutionScalarSpirv && (tileExtent >= POINT_VARIANT_GENERAL_FORWARD && tileExtent != POINT_VARIANT_BETA_MERGE && tileExtent != POINT_VARIANT_SPATIAL_POINT && tileExtent != POINT_VARIANT_DW_DIRECT && tileExtent != POINT_VARIANT_DW_WIDE && tileExtent != POINT_VARIANT_SCALAR_GROUP))
        {
            spec[7] = (p.kh - 1) | ((p.kw - 1) << 4) | (p.dh << 8) | (p.dw << 12) | (p.sw << 16);
            // Four taps cover two adjacent rows of a 2x2 patch or one strip of a wider patch.
            if (tileExtent == POINT_VARIANT_GENERAL_DW && deviceVendorFromId(properties.vendorID) == DeviceVendor::Amd
                && p.fc == 1 && p.n <= 4 && uint64_t(p.oh) * p.ow >= 1024 && p.k >= 64 && p.c >= 64 * p.kh * p.kw && p.kh == p.kw && (p.kw == 2 || p.kw == 8)
                && !p.ph && !p.pw && p.dh == 1 && p.dw == 1 && p.sh == 1 && p.sw == 1
                && p.oh && p.ow && uint64_t(p.oh - 1) + p.kh <= p.h && uint64_t(p.ow - 1) + p.kw <= p.w)
            {
                spec[11] = VK_TRUE;
            }
            // The general panel packs the group count in fc and the patch depth in c.
            const bool forwardPatch = tileExtent == POINT_VARIANT_GENERAL_FORWARD || tileExtent == POINT_VARIANT_GENERAL_SPLIT_FORWARD || tileExtent == POINT_VARIANT_BATCH_FORWARD;
            if (forwardPatch && deviceVendorFromId(properties.vendorID) == DeviceVendor::Amd && !p.ph && !p.pw && p.dh == 1 && p.dw == 1
                && p.kh >= 2 && p.kw >= 2 && p.kh <= 11 && p.kw <= 11 && p.fc && p.c >= 4 * p.kh * p.kw && p.k / p.fc >= 2
                && (p.kh != p.kw || (p.n >= 8 && (p.kh != 3 || p.fc > 1 || (p.c >= 32 * p.kh * p.kw && p.k >= 32 && p.sh == 1 && p.sw == 1)) && ((p.sh == 1 && p.sw == 1 && p.k / p.fc > 32) || p.c >= 64 * p.kh * p.kw)))
                && p.oh && p.ow && uint64_t(p.oh - 1) * p.sh + p.kh <= p.h && uint64_t(p.ow - 1) * p.sw + p.kw <= p.w)
            {
                spec[11] = VK_TRUE;
            }
            // Specialize the padding so each lane can reuse its spatial origin across taps.
            const bool tinyRectangle = p.sh == 1 && p.sw == 1 && p.ph == 2 && p.pw == 1 && p.h <= 8 && p.w <= 8 && p.kh == 5 && p.kw == 3 && p.k >= 128;
            const bool shortSquare = p.sh == 2 && p.sw == 2 && p.ph == 2 && p.pw == 2 && p.kh == 5 && p.kw == 5 && p.h <= 16 && p.w <= 16 && p.k >= 128 && p.c >= 25 * 96;
            const bool horizontalBand = p.kh == 1 && p.kw == 7 && !p.ph && p.pw == 3 && p.sh == 1 && p.sw == 1 && p.c >= 7 * 128;
            if (tileExtent == POINT_VARIANT_BATCH_FORWARD && deviceVendorFromId(properties.vendorID) == DeviceVendor::Amd && p.fc == 1 && p.dh == 1 && p.dw == 1 && (tinyRectangle || shortSquare || horizontalBand))
            {
                spec[12] = p.ph;
                spec[13] = p.pw;
            }
            // Reuse the origin for every tap of a horizontal or vertical strip.
            if (forwardPatch && deviceVendorFromId(properties.vendorID) == DeviceVendor::Amd && p.dh == 1 && p.dw == 1
                && ((p.kh == 1 && p.kw >= 2 && p.kw <= 5) || (p.kw == 1 && p.kh >= 3 && p.kh <= 8))
                && p.n >= 4 && uint64_t(p.h) * p.w >= 256 && p.fc && p.c >= 16 * p.kh * p.kw)
            {
                spec[11] = !p.ph && !p.pw;
                spec[12] = p.ph;
                spec[13] = p.pw;
            }
            // Padded rectangular filters with a vertical stride can diverge at
            // both ends of a wave. Mask loads on large planes with a single output panel.

            if (forwardPatch && deviceVendorFromId(properties.vendorID) == DeviceVendor::Amd && (p.ph || p.pw)
                && p.dh == 1 && p.dw == 1 && p.sh == 2 && (p.kh != p.kw || (p.kh >= 5 && p.c >= 32 * p.kh * p.kw)) && uint64_t(p.h) * p.w >= 1024
                && p.fc && p.c >= 8 * p.kh * p.kw && p.k / p.fc <= 64)
            {
                spec[12] = p.ph;
                spec[13] = p.pw;
            }
        }
    }
    const bool pointBatchSpec = code == convolutionPointBatchSpirv || code == convolutionPointWideSpirv;
    if (pointBatchSpec)
    {
        const auto& p = *static_cast<const PointBatchParams*>(params);
        spec = { p.area, p.outputs, p.channels, p.transposeWeights };
    }
    const bool padSpec = code == padLocalSpirv || code == padLocalRegisterSpirv || code == padLocalRegisterVec2Spirv;
    const bool f43Spec = code == convolutionDxF43Spirv || code == convolutionDxF43WeightsSpirv;
    const bool convolutionSpec = code == convolutionStrideBandSpirv || code == convolutionForwardGroup4Spirv || code == convolutionForwardWindowSpirv || code == convolutionDxNarrowPairSpirv || code == convolutionDxPhaseQuadSpirv || code == convolutionDxPhasePairSpirv || code == convolutionShallowPairSpirv || code == convolutionBatchPairSpirv || code == convolutionHorizontalVectorSpirv || code == convolutionSlidingRowsSpirv || code == convolutionNarrowWinogradSpirv || code == convolutionGroupPatchSpirv || code == convolutionGroupPairSpirv || code == convolutionShallowPatchSpirv || code == convolutionHorizontalRowSpirv || code == convolutionDxWideWindowSpirv || code == convolutionDwStripeSpirv || code == convolutionDwSlidingRowsSpirv || code == convolutionDwWaveRowsSpirv || code == convolutionDwWaveRowsWideSpirv || code == convolutionDwHorizontalStripSpirv || code == convolutionDwPlaneTileSpirv || code == convolutionDwGroupPanelSpirv || code == depthwisePlaneSpirv || code == convolutionDwStrideVectorPartialSpirv || code == convolutionDxStridePackedPhaseSpirv || code == convolutionDwPairedSpirv || code == convolutionDwPadPairedSpirv || padSpec || code == convolutionDwRgbWindowSpirv || code == convolutionDirectTiledSpirv
        || code == convolutionDwRowReduceSpirv || code == convolutionDwRowAlignedSpirv || f43Spec;
    if (convolutionSpec)
    {
        const auto& p = *static_cast<const ConvolutionParams*>(params);
        if (code == depthwisePlaneSpirv)
        {
            const uint32_t route = p.sh == 2 && p.sw == 2 ? DEPTHWISE_PLANE_STRIDE : DEPTHWISE_PLANE_BASE;
            const uint32_t stepRoute = p.sh == 2 && p.sw == 2 ? DEPTHWISE_STEP_STRIDE : DEPTHWISE_STEP_UNIT;
            spec = { route, p.kh, p.dh, p.op, stepRoute };
        }
        else
        {
            const uint32_t specBatch = (padSpec || code == convolutionDirectTiledSpirv) ? 0u : p.n;
            spec = { p.w, p.h, p.ow, p.oh, p.c, p.k, p.ph, p.pw, specBatch };
            if (code == convolutionDwStrideVectorPartialSpirv)
            {
                spec[9] = p.kh;
                spec[10] = p.cOffset;
            }
            if (code == convolutionStrideBandSpirv || code == convolutionForwardGroup4Spirv || code == convolutionForwardWindowSpirv || code == convolutionDxNarrowPairSpirv || code == convolutionDxPhaseQuadSpirv || code == convolutionDxPhasePairSpirv || code == convolutionShallowPairSpirv || code == convolutionBatchPairSpirv || code == convolutionHorizontalVectorSpirv || code == convolutionSlidingRowsSpirv || code == convolutionNarrowWinogradSpirv || code == convolutionGroupPatchSpirv || code == convolutionGroupPairSpirv || code == convolutionShallowPatchSpirv || code == convolutionHorizontalRowSpirv || code == convolutionDxWideWindowSpirv)
            {
                spec = { p.w, p.h, p.ow, p.oh, p.fc, p.k / p.groups, p.sh, p.sw, p.op, p.kh, p.kw };
                if (code == convolutionDxPhasePairSpirv) { spec[8] = phasePairChannels(p); }
            }
            if (code == convolutionDwStripeSpirv || code == convolutionDwSlidingRowsSpirv || code == convolutionDwWaveRowsSpirv || code == convolutionDwWaveRowsWideSpirv || code == convolutionDwHorizontalStripSpirv || code == convolutionDwPlaneTileSpirv || code == convolutionDwGroupPanelSpirv)
            {
                spec[9] = p.kh;
                spec[10] = code == convolutionDwWaveRowsWideSpirv ? wideRowThreads(p, properties.limits) : p.kw;
            }
            if (padSpec) { spec[9] = tileExtent; }
        }
        if (code == padLocalSpirv)
        {
            // Doubling the input panel halves the loop barriers and needs another 8 KiB of shared memory.
            const bool dense = p.c >= 128 && p.k >= 128 && p.c % 16 == 0 && p.k % 16 == 0;
            const bool largeForward = p.nan == WINOGRAD_WEIGHTS_FORWARD && p.c >= 48 && p.k >= 48 && uint64_t(p.count) * p.c >= (1ull << 28);
            const bool wide = properties.vendorID == 0x10de && properties.limits.maxComputeSharedMemorySize >= 32776 && (dense || largeForward);
            spec[10] = wide ? 16u : 8u;
        }
        if (code == convolutionDwRgbWindowSpirv || code == convolutionDirectTiledSpirv || code == convolutionDwRowReduceSpirv || code == convolutionDwRowAlignedSpirv)
        {
            if (code == convolutionDwRowAlignedSpirv)
            {
                spec[6] = tileExtent;
                spec[7] = p.n;
                spec[8] = p.sh;
            }
            else
            {
                spec[7] = tileExtent;
                spec[9] = p.op;
                spec[10] = p.sh;
            }
        }
    }
    if (code == convolutionDxSplitChannelsSpirv)
    {
        const auto& p = *static_cast<const ConvolutionParams*>(params);
        spec = { p.w, p.h, p.ow, p.oh, p.k };
    }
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
        if (ntSquareSpec) { specializationCount = code == gemmNtColumnPanelSpirv ? 6u : 5u; }
        if (squarePanelSpec) { specializationCount = 2u; }
        if (singleNnSpec) { specializationCount = 6u; }
        if (pointBatchSpec || code == gemmNtShallowPanelSpirv) { specializationCount = 4u; }
        if (scalarSpec)
        {
            if (code == convolutionDxPatchFoldSpirv) { specializationCount = 8u; }
            else if (code == convolutionDxStride2PackedSpirv) { specializationCount = 9u; }
            else if (code == convolutionPointDwSubgroupSpirv) { specializationCount = 5u; }
            else if (code == convolutionPatchPanelSpirv) { specializationCount = 9u; }
            else
            {
                specializationCount = spec[11] ? 12u : 11u;
                if (spec[12] || spec[13]) { specializationCount = 14u; }
            }
        }
        if (convolutionSpec)
        {
            if (code == depthwisePlaneSpirv) { specializationCount = 5u; }
            else if (code == convolutionDwPadPairedSpirv || code == convolutionDwPairedSpirv) { specializationCount = 9u; }
            else if (code == convolutionDwRowAlignedSpirv) { specializationCount = 9u; }
            else if (code == convolutionDxStridePackedPhaseSpirv || f43Spec) { specializationCount = 6u; }
            else if (padSpec && code != padLocalSpirv) { specializationCount = 10u; }
            else
            {
                specializationCount = 11u;
            }
        }
        if (code == convolutionDxSplitChannelsSpirv) { specializationCount = 5u; }
        if (specializationCount)
        {
            for (uint32_t i = 0; i < specializationCount; ++i) { map[i] = { i, i * uint32_t(sizeof(uint32_t)), sizeof(uint32_t) }; }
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
        else if (code == gemmBf16WorkgroupSingleNnSpirv) { shaderName = "gemm_bf16_workgroup_single_nn"; }
        else if (code == gemmBf16WorkgroupCompactNnSpirv) { shaderName = "gemm_bf16_workgroup_compact_nn"; }
        else if (code == gemmBf16WorkgroupCompactWideNnSpirv) { shaderName = "gemm_bf16_workgroup_compact_wide_nn"; }
        else if (code == gemmBf16WorkgroupSingleWideNnSpirv) { shaderName = "gemm_bf16_workgroup_single_wide_nn"; }
        else if (code == gemmBf16WorkgroupStaticNtSpirv) { shaderName = "gemm_bf16_workgroup_static_nt"; }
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
// Only allocation failure can skip an optional algorithm. Always propagate
// errors from releasing the previous allocation, including pending work.
enum class PartialPolicy
{
    Required,
    TryNext,
    KeepExisting,
    AllowEmpty
};
static vkdnnError_t reservePartial(ContextHandle context, size_t bytes, PartialPolicy policy = PartialPolicy::Required)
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
static constexpr uint32_t linearVector32[] =
#include "linear_vector_spv.inc"
    ;
static constexpr uint32_t linearVector64[] =
#include "linear_vector_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary linearVector[] = { linearVector32, linearVector64 };
static constexpr uint32_t linearPanel32[] =
#include "linear_prefetch_spv.inc"
    ;
static constexpr uint32_t linearPanel64[] =
#include "linear_prefetch_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary linearPanelCode[] = { linearPanel32, linearPanel64 };

// Each partition reads a full K32 slab sequence. Only the merge writes bias.
static vkdnnError_t splitLinearPanel(ContextHandle context, vkdnnMemory_t* buffers, ConvolutionParams p, uint32_t parts)
{
    const auto& limits = context->properties.limits;
    const size_t elements = size_t(p.w) * p.k;
    const size_t bytes = elements * parts * sizeof(float);
    const uint32_t columns = (p.k - 1) / 128 + 1;
    const size_t groups = (elements + 511) / 512;
    if (groups > limits.maxComputeWorkGroupCount[0] || columns > limits.maxComputeWorkGroupCount[1] / parts || bytes > limits.maxStorageBufferRange || bytes > 64 * 1024 * 1024) { return vkdnnErrorNotSupported; }
    auto status = reservePartial(context, bytes, PartialPolicy::TryNext);
    if (status != vkdnnSuccess) { return status; }
    auto scratch = context->convolutionPartial;
    p.groups = parts;
    p.mode = ((p.c - 1) / (32 * parts) + 1) * 32;
    auto target = p;
    p.cOffset = 0;
    vkdnnMemory_t io[] = { buffers[0], buffers[1], scratch, buffers[3] };
    // Disable the panel bias and specialize on the reduction depth per partition.
    const uint32_t mode = 0xa0000000u | (p.mode << 8) | 128u;
    status = dispatchBuffers(context, io, 4, linearPanelCode, &p, sizeof(p), p.w / 128, columns * parts, mode, nullptr, p.c == parts * p.mode ? 0 : p.c);
    if (status != vkdnnSuccess) { return status; }
    vkdnnMemory_t out[] = { scratch, scratch, buffers[2], buffers[3] };
    return dispatchBuffers(context, out, 4, linearVector, &target, sizeof(target), uint32_t(groups), 1, LINEAR_VECTOR_KIND_REDUCE);
}
static vkdnnError_t shortLinearGrid(ContextHandle context, vkdnnMemory_t* buffers, ConvolutionParams p, bool bias)
{
    p.mode = VKDNN_CONVOLUTION;
    const uint32_t tiles = (p.w + 63) / 64;
    uint32_t groups = tiles * ((p.k + 63) / 64);
    uint32_t parts = 1;
    while (parts * groups < (bias ? 256u : 512u) && p.c % (parts * 64) == 0 && parts < 32) { parts *= 2; }
    // A narrow batch leaves few output tiles. Split only on complete K32 panels.
    if (bias && p.k <= 128 && p.c >= 2048 && p.c <= 8192 && p.w >= 2048 && parts <= 4 && p.c % 256 == 0)
    {
        parts = (p.k <= 32 && p.c % 512 == 0) ? 16 : 8;
    }
    if (bias && context->properties.vendorID == 0x10de && p.w % 128 == 0 && p.k % 128 == 0 && groups >= 16 && groups <= 20
        && p.c >= 4096 && p.c <= 8192 && p.c % 1024 == 0 && context->properties.limits.maxComputeSharedMemorySize >= 32768
        && context->properties.limits.maxComputeWorkGroupInvocations >= 256 && context->properties.limits.maxComputeWorkGroupSize[0] >= 256)
    {
        auto status = splitLinearPanel(context, buffers, p, 32);
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    // Odd multiples of K64 may also admit a non-power-of-two partition count.
    if (groups * parts < 128 && p.c <= 2048 && parts <= 2)
    {
        uint32_t target = std::min(32u, (256 + groups - 1) / groups);
        while (target > parts && p.c % (target * 32)) { --target; }
        parts = std::max(parts, target);
    }
    if (bias && p.c > 8192)
    {
        const auto capacity = uint32_t(16777216ull / (uint64_t(p.w) * p.k));
        parts = std::min({ 128u, p.c / 256, capacity });

        const auto& device = context->properties;
        const auto& limits = device.limits;
        if (p.w % 128 == 0 && p.k > 96 && p.k <= 128 && device.vendorID == 0x10de && limits.maxComputeSharedMemorySize >= 32768 && limits.maxComputeWorkGroupInvocations >= 256 && limits.maxComputeWorkGroupSize[0] >= 256)
        {
            // Estimate useful workgroups per wave on the 170-SM reference device.
            // Bound serial accumulation to fewer than 64 slabs and prefer fewer
            // partial writes when two divisors give the same utilization.
            constexpr uint32_t wave = 170;
            uint32_t best = 0, bestGrid = 0, bestWaves = 1;
            for (uint32_t count = 2; count <= parts; count++)
            {
                if (p.c % (count * 32) != 0 || p.c / count >= 64 * 32)
                {
                    continue;
                }
                const uint32_t grid = p.w / 128 * count;
                const uint32_t waves = (grid + wave - 1) / wave;
                if (grid * bestWaves > bestGrid * waves)
                {
                    best = count;
                    bestGrid = grid;
                    bestWaves = waves;
                }
            }
            if (best)
            {
                auto status = splitLinearPanel(context, buffers, p, best);
                if (status != vkdnnErrorNotSupported) { return status; }
            }
        }
        while (parts > 1 && p.c % (parts * 32) != 0) { --parts; }
    }
    // Round short linear reductions up to full 32-element panels and mask the final panel.
    const bool padded = bias && p.c % 64 != 0;
    // One workgroup per K32 panel keeps small output grids occupied.
    const bool splitFeature = padded && p.c < 256 && p.w % 64 == 0 && p.k >= 128 && deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Amd;
    if (splitFeature) { parts = (p.c + 31) / 32; }
    else if (padded) { parts = std::min(32u, (p.c + 255) / 256); }
    p.groups = parts;
    if (parts <= 1) { return vkdnnErrorNotSupported; }
    const auto& limits = context->properties.limits;
    size_t bytes = size_t(p.w) * p.k * parts * sizeof(float);
    if (bytes > limits.maxStorageBufferRange || bytes > 64 * 1024 * 1024 || (p.w * p.k - 1) / 512 >= limits.maxComputeWorkGroupCount[0]) { return vkdnnErrorNotSupported; }
    if (auto error = reservePartial(context, bytes, PartialPolicy::TryNext); error != vkdnnSuccess) { return error; }
    auto scratch = context->convolutionPartial;
    vkdnnMemory_t io[] = { buffers[0], buffers[1], scratch, buffers[3] };
    uint32_t fixedDepth = 0;
    uint32_t variant = p.w % 64 ? LINEAR_VECTOR_KIND_SPLIT_TAIL : LINEAR_VECTOR_KIND_SPLIT;
    if (bias && variant == LINEAR_VECTOR_KIND_SPLIT_TAIL && !padded && p.c / parts <= 256 && deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Nvidia)
    {
        fixedDepth = p.c / parts;
    }
    if (splitFeature)
    {
        variant = LINEAR_VECTOR_KIND_FEATURE;
        fixedDepth = p.c;
    }
    if (bias && p.w % 64 == 0 && p.k <= 32) { variant = padded ? LINEAR_VECTOR_KIND_COMPACT_MASKED : LINEAR_VECTOR_KIND_COMPACT; }
    auto status = dispatchBuffers(context, io, 4, linearVector, &p, sizeof(p), tiles, (p.k + 63) / 64 * parts, variant, nullptr, fixedDepth, uint32_t(fixedDepth != 0 && p.k <= 32));
    if (status != vkdnnSuccess) { return status; }
    vkdnnMemory_t out[] = { scratch, scratch, buffers[2], buffers[3] };
    return dispatchBuffers(context, out, 4, linearVector, &p, sizeof(p), (p.w * p.k - 1) / 512 + 1, 1, bias ? LINEAR_VECTOR_KIND_REDUCE : LINEAR_VECTOR_KIND_REDUCE_WIDE);
}
static vkdnnError_t linearPanel(ContextHandle context, vkdnnMemory_t* buffers, const ConvolutionParams& p, bool rows96);
vkdnnError_t vkdnn::ctcBuffers(ContextHandle context, vkdnnMemory_t* buffers, const CtcParams& p)
{
    static constexpr uint32_t code32[] =
#include "ctc_loss_spv.inc"
        ;
    static constexpr uint32_t code64[] =
#include "ctc_loss_index64_spv.inc"
        ;
    static constexpr ShaderBinary code[] = { code32, code64 };
    const auto& cap = context->properties.limits;
    const uint32_t x = std::min(p.batch, cap.maxComputeWorkGroupCount[0]);
    const uint32_t y = (p.batch - 1) / x + 1;
    const uint64_t rows = uint64_t(p.batch) * (p.backward ? p.steps + 2u : 2u);
    const uint64_t pitch = 2ull * p.capacity + 1;
    if (rows > UINT32_MAX / pitch || rows * pitch * sizeof(float) > cap.maxStorageBufferRange
        || y > cap.maxComputeWorkGroupCount[1] || cap.maxComputeWorkGroupInvocations < 128 || cap.maxComputeWorkGroupSize[0] < 128
        || cap.maxPerStageDescriptorStorageBuffers < 7 || cap.maxDescriptorSetStorageBuffers < 7 || cap.maxPerStageResources < 7)
    {
        return vkdnnErrorNotSupported;
    }
    if (auto error = reservePartial(context, size_t(rows * pitch) * sizeof(float)); error != vkdnnSuccess) { return error; }
    vkdnnMemory_t io[] = { buffers[0], buffers[1], buffers[2], buffers[3], buffers[4], buffers[5], context->convolutionPartial };
    return dispatchBuffers(context, io, 7, code, &p, sizeof(p), x, y);
}
vkdnnError_t vkdnn::spatialBuffers(ContextHandle context, vkdnnMemory_t* buffers, const SpatialParams& p)
{
    if ((p.op >= spatialValue(SpatialOperation::WarpForward) && p.op <= spatialValue(SpatialOperation::WarpBackwardFlow)) || p.op == spatialValue(SpatialOperation::WarpBackward))
    {
        static constexpr uint32_t code32[] =
#include "flow_warp_spv.inc"
            ;
        static constexpr uint32_t code64[] =
#include "flow_warp_index64_spv.inc"
            ;
        static constexpr ShaderBinary code[] = { code32, code64 };
        static constexpr uint32_t native32[] =
#include "flow_warp_atomic_spv.inc"
            ;
        static constexpr uint32_t native64[] =
#include "flow_warp_atomic_index64_spv.inc"
            ;
        static constexpr ShaderBinary nativeCode[] = { native32, native64 };
        const bool fused = p.op == spatialValue(SpatialOperation::WarpBackward);
        const bool scatter = fused || p.op == spatialValue(SpatialOperation::WarpBackwardData);
        const auto* shader = scatter && context->storageFloat32AtomicAdd ? nativeCode : code;
        vkdnnMemory_t io[] = { buffers[0], buffers[1], buffers[2], buffers[3], fused ? buffers[4] : buffers[1] };
        auto run = [&](const SpatialParams& params, uint32_t mode, const DispatchClear* clear)
        {
            const uint32_t groups = (params.count - 1) / 128 + 1;
            const auto grid = std::min(groups, context->properties.limits.maxComputeWorkGroupCount[0]);
            return dispatchBuffers(context, io, 5, shader, &params, sizeof(params), grid, (groups - 1) / grid + 1, mode, clear);
        };
        const DispatchClear clear{ 1, size_t(p.offset[1]) * 4, size_t(p.count) * 4 };
        if (scatter && p.beta != 0 && p.beta != 1)
        {
            if (auto error = run(p, FLOW_WARP_MODE_ZERO_OUTPUT, nullptr); error != vkdnnSuccess) { return error; }
        }
        auto stage = p;
        // Normalized sampling can use a different output area. Clear or scale the input gradient before scattering.
        if (p.interleaved != 0)
        {
            if (fused) { stage.count = p.count / p.c / (p.w * p.h) * p.n; }
            return run(stage, fused ? FLOW_WARP_MODE_JOINT_GRADIENT : FLOW_WARP_MODE_FORWARD_CHANNEL, fused && p.beta == 0 ? &clear : nullptr);
        }
        if (fused) { stage.count /= p.c; }
        uint32_t mode = FLOW_WARP_MODE_FORWARD;
        if (fused) { mode = FLOW_WARP_MODE_FLOW_GRADIENT_CHANNELS; }
        else if (scatter) { mode = FLOW_WARP_MODE_INPUT_GRADIENT; }
        else if (p.op == spatialValue(SpatialOperation::WarpBackwardFlow)) { mode = FLOW_WARP_MODE_FLOW_GRADIENT; }
        return run(stage, mode, scatter && p.beta == 0 ? &clear : nullptr);
    }
    if (p.op >= spatialValue(SpatialOperation::PReluForward) && p.op <= spatialValue(SpatialOperation::PReluBackwardSlope))
    {
        static constexpr uint32_t code32[] =
#include "prelu_spv.inc"
            ;
        static constexpr uint32_t code64[] =
#include "prelu_index64_spv.inc"
            ;
        static constexpr ShaderBinary code[] = { code32, code64 };
        auto stage = p;
        const uint32_t limit = context->properties.limits.maxComputeWorkGroupCount[0];
        auto run = [&](uint32_t groups, uint32_t mode, vkdnnMemory_t* io)
        {
            const auto grid = std::min(groups, limit);
            return dispatchBuffers(context, io, 4, code, &stage, sizeof(stage), grid, (groups - 1) / grid + 1, mode);
        };
        if (p.op != spatialValue(SpatialOperation::PReluBackwardSlope))
        {
            const bool vec = ((p.w | p.offset[0] | p.offset[1] | p.offset[3]) & 3u) == 0;
            uint32_t mode = vec ? PRELU_ROUTE_VECTOR_FORWARD : PRELU_ROUTE_SCALAR_FORWARD;
            if (p.op == spatialValue(SpatialOperation::PReluBackwardData)) { mode = vec ? PRELU_ROUTE_VECTOR_BACKWARD : PRELU_ROUTE_SCALAR_BACKWARD; }
            return run((p.count - 1) / (vec ? 512 : 128) + 1, mode, buffers);
        }
        stage.position = (p.count / p.c - 1) / 1024 + 1;
        if (stage.position <= 2) { return run(p.c, PRELU_ROUTE_SLOPE_GRADIENT, buffers); }
        const uint32_t groups = p.c * stage.position;
        if (auto error = reservePartial(context, size_t(groups) * sizeof(float)); error != vkdnnSuccess) { return error; }
        vkdnnMemory_t io[] = { buffers[0], buffers[1], context->convolutionPartial, buffers[3] };
        if (auto error = run(groups, PRELU_ROUTE_SLOPE_GRADIENT_TILED, io); error != vkdnnSuccess) { return error; }
        return run(p.c, PRELU_ROUTE_SLOPE_REDUCTION, io);
    }
    if (p.op == spatialValue(SpatialOperation::ConcatMany))
    {
        static constexpr uint32_t code32[] =
#include "concat_many_spv.inc"
            ;
        static constexpr uint32_t code64[] =
#include "concat_many_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary code[] = { code32, code64 };
        const auto& limits = context->properties.limits;
        if (limits.maxPerStageDescriptorStorageBuffers < 32 || limits.maxDescriptorSetStorageBuffers < 32 || limits.maxPerStageResources < 32 || limits.maxComputeWorkGroupInvocations < 128 || limits.maxComputeWorkGroupSize[0] < 128) { return vkdnnErrorNotSupported; }
        uint32_t first = (p.w - 1) / 512 + 1, rest = (p.h - 1) / 512 + 1;
        uint32_t push[] = { p.w / 4, p.h / 4, p.position / 4, first, rest, p.n };
        if (p.w == p.h && p.w < 512)
        {
            return dispatchBuffers(context, buffers, 32, code, push, sizeof(push), (p.w * p.n - 1) / 512 + 1, p.interleaved, p.c);
        }
        // Let the compiler discard unused storage bindings for multi-input joins.
        uint32_t mode = p.c;
        if (deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Nvidia)
        {
            mode |= p.interleaved << 1;
        }
        return dispatchBuffers(context, buffers, 32, code, push, sizeof(push), first + rest * (p.interleaved - 1), p.n, mode);
    }
    if (p.op == spatialValue(SpatialOperation::LinearForward))
    {
        static constexpr uint32_t code32[] =
#include "linear_forward_spv.inc"
            ;
        static constexpr uint32_t code64[] =
#include "linear_forward_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary code[] = { code32, code64 };
        const auto& limits = context->properties.limits;
        if (!context->preserveFloat32 || limits.maxComputeWorkGroupSize[0] < 128 || limits.maxComputeWorkGroupInvocations < 128 || limits.maxComputeSharedMemorySize < 12288)
        {
            return vkdnnErrorNotSupported;
        }
        ConvolutionParams stage{};
        stage.h = 1;
        stage.w = p.w;
        stage.c = p.c;
        stage.k = p.h;
        stage.n = 1;
        stage.alpha = 1;
        stage.aOffset = p.offset[0];
        stage.bOffset = p.offset[1];
        stage.cOffset = p.offset[2];
        stage.fc = p.offset[3];
        if (deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Nvidia && p.w % 4 == 0 && p.count <= 32768 && p.c <= 128 && p.c % 8 == 0)
        {
            return dispatchBuffers(context, buffers, 4, code, &stage, sizeof(stage), (p.count + 511) / 512, 1, LINEAR_KIND_BIAS_VECTOR);
        }
        const auto linearVendor = deviceVendorFromId(context->properties.vendorID);
        const bool splitLinear = linearVendor == DeviceVendor::Nvidia || linearVendor == DeviceVendor::Amd;
        const bool narrowLinear = splitLinear && p.w >= 16 && p.w < 128 && p.h <= 128 && p.c >= 1024 && p.c % 64 == 0;
        if (p.w % 4 == 0 && (p.w >= 128 || narrowLinear) && p.w <= 4096 && p.c >= 256 && (p.c <= 8192 || (p.c <= 65536 && p.h <= 128)) && (p.c % 64 == 0 || (p.c % 4 == 0 && p.c >= 1024 && p.c <= 8192 && p.h <= 32 && p.w % 64 == 0 && context->properties.vendorID == 0x10de)) && p.h >= 9 && p.h <= 8192 && ((p.offset[0] | p.offset[1] | p.offset[2] | p.offset[3]) & 3u) == 0 && limits.maxComputeSharedMemorySize >= 16384)
        {
            auto status = shortLinearGrid(context, buffers, stage, true);
            if (status != vkdnnErrorNotSupported) { return status; }
        }
        // Full output vectors allow the bias to be applied directly in the register tile.
        // A residual 32-row block leaves half of a 64-row tile idle.
        // For long sequences use three row vectors per lane instead.
        const bool rows96 = context->properties.vendorID == 0x10de && p.w % 32 == 0 && p.w % 64 != 0 && p.w >= 96 && p.h >= 8192 && p.c <= 65536 && limits.maxComputeSharedMemorySize >= 32768 && limits.maxComputeWorkGroupInvocations >= 256 && limits.maxComputeWorkGroupSize[0] >= 256 && (p.w - 1) / 96 < limits.maxComputeWorkGroupCount[0] && (p.h - 1) / 128 < limits.maxComputeWorkGroupCount[1];
        if ((rows96 || (p.w % 64 == 0 && p.w >= 128)) && p.c % 32 == 0 && p.c >= 128 && p.h >= 128 && p.h <= UINT32_MAX - 64 && ((p.offset[0] | p.offset[1] | p.offset[2] | p.offset[3]) & 3) == 0 && limits.maxComputeSharedMemorySize >= 16384)
        {
            return linearPanel(context, buffers, stage, rows96);
        }
        // For short batches, split the reduction across workgroups and reuse
        // each weight across rows. Keep the tiled path if scratch is unavailable.
        if (p.h <= 8 && p.w >= 512 && p.w <= 16384 && p.c >= 256 && p.c <= 65536)
        {
            uint32_t width = p.c >= 8192 ? 128 : 32;
            // Increase parallelism for short, low-depth batches with very few tiles.
            if (p.h > 1 && uint64_t(p.c) * p.w <= 1048576) { width = 16; }
            stage.kh = width;
            const uint32_t slices = (p.c + width - 1) / width;
            const uint32_t groups = (p.w + 127) / 128;
            const size_t bytes = size_t(p.h) * p.w * slices * sizeof(float);
            if (bytes <= limits.maxStorageBufferRange && bytes <= 128 * 1024 * 1024 && slices <= limits.maxComputeWorkGroupCount[1] && (p.w * p.h + 15) / 16 <= limits.maxComputeWorkGroupCount[0])
            {
                if (auto error = reservePartial(context, bytes, PartialPolicy::AllowEmpty); error != vkdnnSuccess) { return error; }
                if (auto scratch = context->convolutionPartial)
                {
                    stage.groups = slices;
                    vkdnnMemory_t partial[] = { buffers[0], buffers[1], scratch, buffers[3] };
                    vkdnnMemory_t finalBuffers[] = { scratch, buffers[1], buffers[2], buffers[3] };
                    uint32_t variant = p.h == 1 ? LINEAR_KIND_REDUCE : LINEAR_KIND_PANEL;
                    if (p.h == 8) { variant = LINEAR_KIND_WIDE; }
                    auto status = dispatchBuffers(context, partial, 4, code, &stage, sizeof(stage), groups, slices, variant);
                    if (status != vkdnnSuccess) { return status; }
                    return dispatchBuffers(context, finalBuffers, 4, code, &stage, sizeof(stage), (p.w * p.h + 15) / 16, 1, LINEAR_KIND_GROUP_REDUCE);
                }
            }
        }
        // Split long reductions for narrow outputs whose leading dimension is not vector-aligned.
        if (context->properties.vendorID == 0x10de && p.w < 128 && p.w % 4 != 0 && p.h <= 128 && p.c >= 1024 && p.c <= 32768 && !(p.w >= 16 && p.h >= 16 && p.h <= 64 && p.c >= 4096 && p.c <= 16384))
        {
            stage.kh = 32;
            stage.groups = (p.c - 1) / stage.kh + 1;
            const uint32_t rows = (p.h + 7) / 8;
            const size_t bytes = size_t(p.count) * stage.groups * sizeof(float);
            if (bytes <= limits.maxStorageBufferRange && rows * stage.groups <= limits.maxComputeWorkGroupCount[1])
            {
                if (auto status = reservePartial(context, bytes, PartialPolicy::TryNext); status == vkdnnSuccess)
                {
                    auto scratch = context->convolutionPartial;
                    vkdnnMemory_t partial[] = { buffers[0], buffers[1], scratch, buffers[3] };
                    auto result = dispatchBuffers(context, partial, 4, code, &stage, sizeof(stage), 1, rows * stage.groups, LINEAR_KIND_ROW_PANEL);
                    if (result != vkdnnSuccess) { return result; }
                    vkdnnMemory_t out[] = { scratch, buffers[1], buffers[2], buffers[3] };
                    return dispatchBuffers(context, out, 4, code, &stage, sizeof(stage), (p.count + 15) / 16, 1, LINEAR_KIND_GROUP_REDUCE);
                }
                else if (status != vkdnnErrorNotSupported) { return status; }
            }
        }
        const bool narrowOutput = p.w >= 16 && p.w <= 128 && p.h >= 16 && p.h <= 512;
        const bool partialOutput = p.w > 128 && p.w < 256 && p.w % 64 != 0 && p.h >= 256 && p.h <= 768 && p.c <= 256;
        if (splitLinear && (narrowOutput || partialOutput)
            && p.c >= 192 && (p.c <= 1024 || (p.h <= 64 && p.w % 4 != 0 && p.c >= 4096 && p.c <= 16384))
            && limits.maxComputeSharedMemorySize >= 32 * (65 + 33) * sizeof(float))
        {
            static constexpr uint32_t split32[] =
#include "gemm_split_narrow_spv.inc"
                ;
            static constexpr uint32_t split64[] =
#include "gemm_split_narrow_index64_spv.inc"
                ;
            static constexpr ShaderBinary split[] = { split32, split64 };
            const bool compact = p.w <= 32 && p.h <= 32 && p.c >= 4096;
            const uint32_t depth = p.c >= 4096 ? 128 : 64;
            const uint32_t slices = (p.c - 1) / depth + 1;
            const uint32_t tileRows = compact ? 32 : 64, tileColumns = compact ? 16 : 32;
            const uint32_t gx = (p.w - 1) / tileRows + 1, gy = (p.h - 1) / tileColumns + 1;
            const size_t bytes = size_t(p.count) * slices * sizeof(float);
            if (auto status = reservePartial(context, bytes, PartialPolicy::TryNext); status == vkdnnSuccess)
            {
                auto scratch = context->convolutionPartial;
                uint32_t work[] = { p.w, p.h, p.c, p.w, p.c, p.offset[0], p.offset[1], 0, 0, depth, 0, 0 };
                vkdnnMemory_t io[] = { buffers[0], buffers[1], scratch };
                const uint32_t variant = compact ? SPLIT_NARROW_COMPACT : SPLIT_NARROW_NORMAL;
                auto result = dispatchBuffers(context, io, 3, split, work, sizeof(work), gx, gy * slices, variant);
                if (result != vkdnnSuccess) { return result; }
                work[6] = p.offset[3];
                work[7] = p.offset[2];
                work[9] = slices;
                vkdnnMemory_t out[] = { scratch, buffers[3], buffers[2] };
                return dispatchBuffers(context, out, 3, split, work, sizeof(work), (p.count - 1) / 128 + 1, 1, SPLIT_NARROW_MERGE);
            }
            else if (status != vkdnnErrorNotSupported) { return status; }
        }
        // Preserve vector weight loads when only the input's reduction pitch has a tail.
        if ((linearVendor == DeviceVendor::Nvidia || (linearVendor == DeviceVendor::Amd && p.c < 256)) && p.w >= 64 && p.w % 64 == 0 && p.h >= 128
            && p.c >= 96 && p.c <= 8192 && p.c % 32 != 0 && ((p.offset[0] | p.offset[2] | p.offset[3]) & 3u) == 0
            && limits.maxComputeSharedMemorySize >= 16384 && p.w / 64 <= limits.maxComputeWorkGroupCount[0]
            && (p.h - 1) / 64 < limits.maxComputeWorkGroupCount[1])
        {
            if (p.w % 128 == 0 && p.c >= 512 && p.h >= 512 && limits.maxComputeSharedMemorySize >= 32768
                && limits.maxComputeWorkGroupInvocations >= 256 && limits.maxComputeWorkGroupSize[0] >= 256)
            {
                const uint32_t rows = (p.h - 1) / 128 + 1;
                const uint64_t panels = uint64_t(p.w / 128) * rows;
                if (panels >= 128)
                {
                    return dispatchBuffers(context, buffers, 4, linearPanelCode, &stage, sizeof(stage), p.w / 128, rows, (p.c << 8) | 128u, nullptr, p.c);
                }
                auto status = splitLinearPanel(context, buffers, stage, panels < 40 ? 4 : 2);
                if (status != vkdnnErrorNotSupported) { return status; }
            }
            if (linearVendor == DeviceVendor::Amd && uint64_t(p.h) * p.w <= 131072)
            {
                auto status = shortLinearGrid(context, buffers, stage, true);
                if (status != vkdnnErrorNotSupported) { return status; }
            }
            stage.mode = VKDNN_CONVOLUTION;
            return dispatchBuffers(context, buffers, 4, linearVector, &stage, sizeof(stage), p.w / 64, (p.h - 1) / 64 + 1, LINEAR_VECTOR_KIND_FEATURE, nullptr, p.c);
        }
        uint32_t kind = LINEAR_ROUTE_PADDED;
        if (p.c % 24 == 0 && p.offset[1] % 4 == 0)
        {
            // Complete depth panels need only the row bound check for a partial output tile.
            kind = LINEAR_KIND_BASE;
            if (p.h % 64 == 0) { kind = LINEAR_ROUTE_TAIL; }
        }
        return dispatchBuffers(context, buffers, 4, code, &stage, sizeof(stage), (p.w - 1) / 64 + 1, (p.h - 1) / 64 + 1, kind);
    }
    if (p.op == spatialValue(SpatialOperation::L1LossMean) || (p.op >= spatialValue(SpatialOperation::IndexedCrossEntropyForward) && p.op <= spatialValue(SpatialOperation::IndexedCrossEntropyBackward)))
    {
        static constexpr uint32_t code32[] =
#include "loss_mean_spv.inc"
            ;
        static constexpr uint32_t code64[] =
#include "loss_mean_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary code[] = { code32, code64 };
        const auto& limits = context->properties.limits;
        if (!context->preserveFloat32 || limits.maxComputeWorkGroupInvocations < 128 || limits.maxComputeWorkGroupSize[0] < 128)
        {
            return vkdnnErrorNotSupported;
        }
        uint32_t mode = p.c >= 128 ? LOSS_INDEXED_CHANNEL_REDUCTION : LOSS_INDEXED_SCALAR;
        if (p.op == spatialValue(SpatialOperation::L1LossMean))
        {
            mode = LOSS_L1_PARTIAL;
        }
        uint32_t groups = (p.count - 1) / 128 + 1;
        if (mode == LOSS_INDEXED_CHANNEL_REDUCTION)
        {
            groups = p.count;
        }
        groups = std::min(groups, 4096u);
        if (p.op == spatialValue(SpatialOperation::IndexedCrossEntropyBackward))
        {
            return dispatchBuffers(context, buffers, 4, code, &p, sizeof(p), groups, 1, mode);
        }
        size_t bytes = groups * 2 * sizeof(float);
        auto& scratch = context->convolutionPartial;
        if (auto error = reservePartial(context, bytes); error != vkdnnSuccess) { return error; }
        auto stage = p;
        stage.interleaved = groups;
        vkdnnMemory_t io[] = { buffers[0], buffers[1], buffers[2], scratch };
        auto status = dispatchBuffers(context, io, 4, code, &stage, sizeof(stage), groups, 1, mode);
        if (status != vkdnnSuccess)
        {
            return status;
        }
        const uint32_t finish = p.op == spatialValue(SpatialOperation::L1LossMean) && deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Amd ? LOSS_MERGE_COMPENSATED : LOSS_MERGE;
        return dispatchBuffers(context, io, 4, code, &stage, sizeof(stage), 1, 1, finish);
    }
    if (deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Nvidia)
    {
        if (p.op == spatialValue(SpatialOperation::PrependTokenBackward) && p.position && p.beta == 0 && ((p.w | p.offset[0] | p.offset[1] | p.offset[2]) & 3u) == 0)
        {
            const auto& limits = context->properties.limits;
            const uint32_t groups = (p.h * (p.w / 4) - 1) / 128 + 1;
            const uint32_t batches = p.n + p.interleaved;
            if (groups <= limits.maxComputeWorkGroupCount[0] && batches <= limits.maxComputeWorkGroupCount[1])
            {
                return dispatchBuffers(context, buffers, 4, spatialSpirv, &p, sizeof(p), groups, batches, SPATIAL_VECTOR_TAIL_COPY);
            }
        }
        const bool token = p.op >= spatialValue(SpatialOperation::PrependTokenForward) && p.op <= spatialValue(SpatialOperation::FirstTokenBackward) && ((p.w | p.offset[0] | p.offset[1] | p.offset[2]) & 3u) == 0;
        const bool pad = (p.op == spatialValue(SpatialOperation::ReflectPadForward) && ((p.c | p.offset[1]) & 3u) == 0) || (p.op == spatialValue(SpatialOperation::ReflectPadBackward) && ((p.w | p.offset[1]) & 3u) == 0);
        if (token || pad)
        {
            const uint32_t groups = (p.count - 1) / 256 + 1;
            const uint32_t grid = std::min(groups, context->properties.limits.maxComputeWorkGroupCount[0]);
            uint32_t route;
            switch (p.op)
            {
            case SPATIAL_PREPEND_TOKEN_FORWARD: route = SPATIAL_VECTOR_PREPEND_TOKEN; break;
            case SPATIAL_PREPEND_TOKEN_BACKWARD: route = SPATIAL_VECTOR_PREPEND_BACKWARD; break;
            case SPATIAL_FIRST_TOKEN_FORWARD: route = SPATIAL_VECTOR_FIRST_TOKEN; break;
            case SPATIAL_FIRST_TOKEN_BACKWARD: route = SPATIAL_VECTOR_FIRST_BACKWARD; break;
            case SPATIAL_REFLECT_PAD_FORWARD: route = SPATIAL_VECTOR_REFLECT; break;
            case SPATIAL_REFLECT_PAD_BACKWARD: route = SPATIAL_VECTOR_REFLECT_BACKWARD; break;
            default: return vkdnnErrorInvalidValue;
            }
            return dispatchBuffers(context, buffers, 4, spatialSpirv, &p, sizeof(p), grid, (groups - 1) / grid + 1, route);
        }
    }
    if (p.op == spatialValue(SpatialOperation::ReflectPadForward) && p.w >= 32 && p.w <= 512)
    {
        const uint32_t rows = p.count / p.c;
        const uint32_t grid = std::min(rows, context->properties.limits.maxComputeWorkGroupCount[0]);
        auto stage = p;
        stage.op = uint32_t(CONV_OP_MERGE);
        return dispatchBuffers(context, buffers, 4, spatialSpirv, &stage, sizeof(stage), grid, (rows - 1) / grid + 1);
    }
    if (p.op == spatialValue(SpatialOperation::ConcatForward) || p.op == spatialValue(SpatialOperation::ConcatBackward))
    {
        const uint32_t groups = (p.count - 1) / 512 + 1;
        const uint32_t grid = std::min(groups, context->properties.limits.maxComputeWorkGroupCount[0]);
        const uint32_t config = uint32_t(p.op == spatialValue(SpatialOperation::ConcatBackward)) | (uint32_t(p.beta != 0) << 1);
        return dispatchBuffers(context, buffers, 4, concatChannelsSpirv, &p, sizeof(p), grid, (groups - 1) / grid + 1, config);
    }
    if (p.op == spatialValue(SpatialOperation::SpatialNormalize) && p.w % 2 == 0 && p.h % 2 == 0 && p.w * p.h * p.c >= 1024)
    {
        auto q = p;
        uint32_t area = p.w * p.h * p.c / 4;
        q.position = (area - 1) / 256 + 1;
        uint32_t groups = q.position * p.n;
        auto limit = context->properties.limits.maxComputeWorkGroupCount[0];
        if (groups <= limit)
        {
            // The pooled output is not live until the sampling dispatch; use its prefix for phase sums.
            q.op = spatialValue(SpatialOperation::WindowMergeForward);
            auto status = dispatchBuffers(context, buffers, 4, spatialSpirv, &q, sizeof(q), groups, 1);
            if (status != vkdnnSuccess) { return status; }
            q.op = spatialValue(SpatialOperation::WindowMergeBackward);
            return dispatchBuffers(context, buffers, 4, spatialSpirv, &q, sizeof(q), p.n, 1);
        }
    }
    auto count = p.count;
    if ((p.op == spatialValue(SpatialOperation::BlurPoolBackward) || p.op == spatialValue(SpatialOperation::ApsBackward)) && p.w % 2 == 0 && p.h % 2 == 0) { count /= 4; }
    if (p.op == spatialValue(SpatialOperation::BilinearForward) && p.c == 2 * p.w && p.n == 2 * p.h) { count /= 4; }
    if (p.op == spatialValue(SpatialOperation::BilinearForward) && p.c == 4ull * p.w && p.n == 4ull * p.h) { count /= 4; }
    if (p.c == 8ull * p.w && p.n == 8ull * p.h)
    {
        if (p.op == spatialValue(SpatialOperation::BilinearForward))
        {
            count /= 8;
        }
        if (p.op == spatialValue(SpatialOperation::BilinearBackward))
        {
            count *= 16;
        }
    }
    auto groups = (count - 1) / 64 + 1;
    auto limit = context->properties.limits.maxComputeWorkGroupCount[0];
    return dispatchBuffers(context, buffers, 4, spatialSpirv, &p, sizeof(p), std::min(groups, limit), (groups - 1) / limit + 1);
}
vkdnnError_t vkdnn::rmsBuffers(ContextHandle context, vkdnnMemory_t* buffers, const RmsParams& p, uint32_t count)
{
    if (count <= context->properties.limits.maxComputeWorkGroupCount[0] && p.width >= 32)
    {
        if (p.mode == RMS_MODE_SCALE_GRADIENT && p.width % 4 == 0 && p.width >= 256 && p.rows >= 512 && deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Nvidia)
        {
            return dispatchBuffers(context, buffers, 4, rmsSpirv, &p, sizeof(p), p.width / 4, 1, RMS_SCALE_GRADIENT_STRIP);
        }
        return dispatchBuffers(context, buffers, 4, rmsSpirv, &p, sizeof(p), count, 1, RMS_COOPERATIVE);
    }
    return dispatchBuffers(context, buffers, 4, rmsSpirv, &p, sizeof(p), (count - 1) / 64 + 1, 1);
}

vkdnnError_t vkdnn::layerRows(ContextHandle context, vkdnnMemory_t* buffers, const LayerRowsParams& p)
{
    const auto& limits = context->properties.limits;
    uint32_t groups = p.rows + (p.backward ? (p.width + 1) / 2 : 0);
    if (!context->preserveFloat32 || limits.maxPerStageDescriptorStorageBuffers < 7 || limits.maxDescriptorSetStorageBuffers < 7 || limits.maxPerStageResources < 7 || groups > limits.maxComputeWorkGroupCount[0])
    {
        return vkdnnErrorNotSupported;
    }
    static constexpr uint32_t code32[] =
#include "layer_rows_spv.inc"
        ;
    static constexpr uint32_t code64[] =
#include "layer_rows_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary code[] = { code32, code64 };
    if (!p.backward && p.stats && p.width >= 384 && p.width <= 2048 && context->properties.vendorID == 0x1002
        && context->arithmeticSubgroupSupported && limits.maxComputeSharedMemorySize >= 256 * sizeof(float))
    {
        static constexpr uint32_t compact32[] =
#include "layer_subgroup_spv.inc"
            ;
        static constexpr uint32_t compact64[] =
#include "layer_subgroup_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary compact[] = { compact32, compact64 };
        return dispatchBuffers(context, buffers, 7, compact, &p, sizeof(p), groups, 1, p.width <= 1024 ? 8 : 16);
    }
    // Keep one row per subgroup only for tensors with at least 32 MiB per full output.
    // Wider strips amortize shuffles while preserving the original summation order.
    if (!p.backward && !p.stats && context->batchTrainPlaneSupported && context->firstDwShuffleSupported && (p.width == 768 || p.width == 1536) && uint64_t(p.rows) * p.width >= 8388608 && context->properties.vendorID == 0x10de)
    {
        uint32_t span = p.width / 192;

        static constexpr uint32_t warp32[] =
#include "layer_warp_spv.inc"
            ;
        static constexpr uint32_t warp64[] =
#include "layer_warp_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary warp[] = { warp32, warp64 };
        return dispatchBuffers(context, buffers, 7, warp, &p, sizeof(p), (p.rows + 3) / 4, 1, span);
    }
    // A wave owns a strip of complete rows and emits one pair of column partials.
    // Intermediate tensors fit the cache better with the existing separate passes.
    const uint64_t elements = uint64_t(p.rows) * p.width;
    const bool largeStrip = elements >= 16u * 1024 * 1024 && p.width <= 1024;
    const bool smallStrip = p.width >= 320 && elements <= (p.width > 1024 ? 3u : 5u) * 1024 * 1024;
    if (p.backward && p.stats && (largeStrip || smallStrip) && context->properties.vendorID == 0x1002 && context->layerStripSupported
        && p.width >= 64 && p.width <= 1536 && p.width % 32 == 0 && p.rows >= 1024)
    {
        static constexpr uint32_t strip32[] =
#include "layer_gradient_strip_spv.inc"
            ;
        static constexpr uint32_t strip64[] =
#include "layer_gradient_strip_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary strip[] = { strip32, strip64 };
        uint32_t stripRows = 8;
        if (p.width <= 128) { stripRows = 32; }
        else if (p.width <= 256) { stripRows = 16; }
        else if (p.width > 1024) { stripRows = 4; }
        const uint32_t parts = (p.rows + stripRows - 1) / stripRows;
        const size_t bytes = size_t(parts) * p.width * 2 * sizeof(float);
        if (bytes <= limits.maxStorageBufferRange && bytes <= 64ull * 1024 * 1024)
        {
            auto status = reservePartial(context, bytes, PartialPolicy::TryNext);
            if (status != vkdnnSuccess && status != vkdnnErrorNotSupported) { return status; }
            if (status == vkdnnSuccess)
            {
                auto stage = p;
                stage.stats = stripRows;    // The strip kernel always uses saved statistics.
                auto scratch = context->convolutionPartial;
                vkdnnMemory_t io[] = { buffers[0], buffers[1], buffers[2], scratch, buffers[4], buffers[5], buffers[6] };
                status = dispatchBuffers(context, io, 7, strip, &stage, sizeof(stage), (parts + 1) / 2, 1, (p.width + 63) / 64);
                if (status != vkdnnSuccess) { return status; }
                io[0] = scratch;
                io[3] = buffers[3];
                stage.backward = LAYER_STAGE_MERGE_PARAMETERS;
                return dispatchBuffers(context, io, 7, strip, &stage, sizeof(stage), p.width / 4, 1, (p.width + 63) / 64);
            }
        }
    }
    // Distribute long columns across the device before reducing the partials.
    const bool narrowRows = p.width >= 64 && p.width <= 256 && p.rows >= 32768;
    const bool wideRows = p.width >= 384 && p.width <= 2048 && p.rows >= 2048 && p.rows <= 65536;
    if (p.backward && (narrowRows || wideRows) && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeWorkGroupInvocations >= 256)
    {
        const uint32_t parts = (p.rows + 255) / 256;
        const size_t bytes = size_t(parts) * p.width * 2 * sizeof(float);
        if (bytes <= limits.maxStorageBufferRange && bytes <= 64ull * 1024 * 1024 && (p.width + 31) / 32 <= limits.maxComputeWorkGroupCount[1])
        {
            auto allocation = reservePartial(context, bytes, PartialPolicy::TryNext);
            if (allocation != vkdnnSuccess && allocation != vkdnnErrorNotSupported) { return allocation; }
            if (allocation == vkdnnSuccess)
            {
                auto stage = p;
                auto scratch = context->convolutionPartial;
                vkdnnMemory_t partial[] = { buffers[0], buffers[1], buffers[2], scratch, buffers[4], buffers[5], buffers[6] };
                stage.backward = LAYER_STAGE_PARTIAL_PARAMETERS;    // Partial sums of dScale and dBias.
                auto status = dispatchBuffers(context, partial, 7, code, &stage, sizeof(stage), parts, (p.width + 31) / 32, 256);
                if (status != vkdnnSuccess) { return status; }
                partial[0] = scratch;
                partial[3] = buffers[3];
                stage.backward = LAYER_STAGE_MERGE_PARAMETERS;    // Merge the parameter gradients.
                status = dispatchBuffers(context, partial, 7, code, &stage, sizeof(stage), p.width, 1, 256);
                if (status != vkdnnSuccess) { return status; }
                stage.backward = LAYER_STAGE_INPUT_GRADIENT;    // Compute dX independently per row.
                uint32_t dxLanes = 64;
                if (p.width >= 1536) { dxLanes = 256; }
                else if (p.width >= 1024) { dxLanes = 128; }
                return dispatchBuffers(context, buffers, 7, code, &stage, sizeof(stage), p.rows, 1, dxLanes);
            }
        }
    }
    uint32_t lanes = 64;
    if (p.backward || p.width >= 1024) { lanes = 256; }
    else if (p.width >= 384) { lanes = 128; }
    // Prefer compact groups when a full row fits in the six cached values per lane.
    if (!p.backward && p.rows >= 4096 && ((p.stats && p.width <= 64 * 6) || p.width == 64 * 6)) { lanes = 64; }

    if (limits.maxComputeWorkGroupSize[0] < lanes || limits.maxComputeWorkGroupInvocations < lanes) { lanes = 64; }
    return dispatchBuffers(context, buffers, 7, code, &p, sizeof(p), groups, 1, lanes);
}
bool vkdnn::useRmsBackwardDx(ContextHandle context, uint32_t rows, uint32_t width)
{
    const auto& limits = context->properties.limits;
    // Match the old cooperative route and keep one dy*scale product per lane.
    return width >= 32 && width <= 64 && rows <= limits.maxComputeWorkGroupCount[0]
        && limits.maxPerStageDescriptorStorageBuffers >= rmsBackwardDxBindings
        && limits.maxDescriptorSetStorageBuffers >= rmsBackwardDxBindings
        && limits.maxPerStageResources >= rmsBackwardDxBindings;
}

vkdnnError_t vkdnn::rmsBackwardDxBuffers(ContextHandle context, vkdnnMemory_t* buffers,
    const RmsBackwardDxParams& p, uint32_t rows)
{
    return dispatchBuffers(context, buffers, rmsBackwardDxBindings, rmsBackwardDxSpirv, &p, sizeof(p), rows, 1);
}

static bool useExtendedActivationVectors(uint32_t mode, uint32_t count, uint32_t offsets, float alpha)
{
    return (mode == VKDNN_ACTIVATION_RELU || mode == VKDNN_ACTIVATION_CLIPPED_RELU || mode == VKDNN_ACTIVATION_ELU
               || (mode >= VKDNN_ACTIVATION_LEAKY_RELU && mode <= VKDNN_ACTIVATION_GELU_ERF))
        && ((count | offsets) & 3u) == 0 && alpha != 0;
}

static vkdnnError_t dispatchExtendedActivationBackward(ContextHandle context, vkdnnMemory_t* buffers, const ActivationBackwardParams& params, bool packed = false)
{
    struct Push
    {
        uint32_t count, xOffset, dyOffset, dxOffset, nan;
        float alpha, beta, coef;
    } push{ params.count / 4, params.xOffset / 4, params.dyOffset / 4, params.dxOffset / 4,
        params.nan == VKDNN_PROPAGATE_NAN ? 1u : 0u, params.alpha, params.beta, params.activationCoef };
    const auto& limits = context->properties.limits;
    const uint32_t spec = params.mode;
    if (packed)
    {
        const uint32_t groups = (push.count - 1) / 64 + 1;
        const uint32_t x = std::min(groups, limits.maxComputeWorkGroupCount[0]);
        return dispatchBuffers(context, buffers, 3, activationExtendedBackwardBfloat16Spirv, &push, sizeof(push), x, (groups - 1) / x + 1, spec);
    }
    const bool largeGroup = params.mode == VKDNN_ACTIVATION_ELU || params.mode == VKDNN_ACTIVATION_CLIPPED_RELU || params.mode == VKDNN_ACTIVATION_RELU || params.mode == VKDNN_ACTIVATION_SILU || params.mode == VKDNN_ACTIVATION_HARDSWISH;
    constexpr uint32_t wideLanes = 512;
    uint32_t wideGroups = (push.count - 1u) / wideLanes + 1u;
    const bool savedOutput = params.mode == VKDNN_ACTIVATION_SIGMOID || params.mode == VKDNN_ACTIVATION_TANH;
    if ((largeGroup || savedOutput) && wideGroups <= limits.maxComputeWorkGroupCount[0] && limits.maxComputeWorkGroupInvocations >= wideLanes && limits.maxComputeWorkGroupSize[0] >= wideLanes)
    {
        return dispatchBuffers(context, buffers, 3, activationExtendedBackwardWideSpirv, &push, sizeof(push), wideGroups, 1, spec);
    }
    constexpr uint32_t pairLanes = 128;
    constexpr uint32_t vectorsPerGroup = 2 * pairLanes;
    uint32_t pairGroups = (push.count - 1u) / vectorsPerGroup + 1u;
    if (largeGroup && pairGroups <= limits.maxComputeWorkGroupCount[0]
        && limits.maxComputeWorkGroupInvocations >= pairLanes && limits.maxComputeWorkGroupSize[0] >= pairLanes)
    {
        return dispatchBuffers(context, buffers, 3, activationExtendedBackwardPairSpirv, &push, sizeof(push), pairGroups, 1, spec);
    }
    uint32_t groups = (push.count - 1u) / 64u + 1u;
    uint32_t groupsX = std::min(groups, limits.maxComputeWorkGroupCount[0]);
    uint32_t groupsY = (groups - 1u) / groupsX + 1u;
    return dispatchBuffers(context, buffers, 3, activationExtendedBackwardSpirv, &push, sizeof(push), groupsX, groupsY, spec);
}

vkdnnError_t vkdnn::activationBackwardBuffers(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t y,
    vkdnnMemory_t dy, vkdnnMemory_t dx, const ActivationBackwardParams& params, bool packed)
{
    if (packed)
    {
        vkdnnMemory_t buffers[] = { x, dy, dx };
        auto derivative = params;
        if (params.mode == ACT_SIGMOID || params.mode == ACT_TANH)
        {
            buffers[0] = y;
            derivative.xOffset = params.yOffset;
        }
        return dispatchExtendedActivationBackward(context, buffers, derivative, true);
    }
    // Sigmoid and tanh differentiate the saved, unscaled forward output.
    if ((params.mode == VKDNN_ACTIVATION_SIGMOID || params.mode == VKDNN_ACTIVATION_TANH)
        && deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Amd
        && params.alpha == 1 && params.beta == 0
        && ((params.count | params.yOffset | params.dyOffset | params.dxOffset) & 3u) == 0)
    {
        auto saved = params;
        saved.xOffset = params.yOffset;
        vkdnnMemory_t buffers[] = { y, dy, dx };
        return dispatchExtendedActivationBackward(context, buffers, saved);
    }
    if (useExtendedActivationVectors(params.mode, params.count, params.xOffset | params.dyOffset | params.dxOffset, params.alpha))
    {
        vkdnnMemory_t buffers[] = { x, dy, dx };
        return dispatchExtendedActivationBackward(context, buffers, params);
    }
    vkdnnMemory_t buffers[] = { x, y, dy, dx };
    uint32_t groups = (params.count - 1u) / 256u + 1u;
    uint32_t groupsX = std::min(groups, context->properties.limits.maxComputeWorkGroupCount[0]);
    const bool vectorAdam = params.mode == ACT_BACKWARD_ADAM && deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Amd
        && ((params.count | params.xOffset | params.yOffset | params.dyOffset | params.dxOffset) & 3u) == 0;
    return dispatchBuffers(context, buffers, 4, backwardSpirv, &params, sizeof(params), groupsX, (groups - 1u) / groupsX + 1u,
        vectorAdam ? BACKWARD_VECTOR_ADAM : BACKWARD_VECTOR_STANDARD);
}

#include "basic_training_backend.h"
#include "matrix_data_loss_backend.h"

static vkdnnError_t batchWindowBegin(ContextHandle);
static vkdnnError_t batchWindowEnd(ContextHandle, double*);

namespace vkdnn
{
struct RouteCandidates
{
    std::array<RoutePlan, 16> plans{};
    int count = 0;
    constexpr void add(uint32_t algorithm) { plans.at(count++) = { algorithm }; }
    constexpr const RoutePlan& operator[](int i) const { return plans[i]; }
    constexpr int index(const RoutePlan& plan) const
    {
        for (int i = 0; i < count; ++i)
        {
            if (plans[i].algorithm == plan.algorithm) { return i; }
        }
        return -1;
    }
#ifdef VKDNN_TUNING_LOG
    void log(const vkdnnContext::RouteKey&, const std::vector<std::array<double, 3>>&, const std::vector<bool>&, int) const {}
#endif
};

struct ConvolutionCandidates
{
    std::array<ConvolutionPlan, 16> plans{};
    int count = 0;
    constexpr void add(uint32_t algorithm, uint32_t partitionCount = 0) { plans.at(count++) = { algorithm, partitionCount }; }
    constexpr const ConvolutionPlan& operator[](int i) const { return plans[i]; }
    constexpr int index(const ConvolutionPlan& plan) const
    {
        for (int i = 0; i < count; ++i)
        {
            if (plans[i].algorithm == plan.algorithm && plans[i].partitionCount == plan.partitionCount) { return i; }
        }
        return -1;
    }
#ifdef VKDNN_TUNING_LOG
    void log(const vkdnnContext::RouteKey& key, const std::vector<std::array<double, 3>>& samples, const std::vector<bool>& eligible, int selected) const
    {
        for (int i = 0; i < count; ++i)
        {
            const auto& plan = plans[i];
            std::fprintf(stderr, "VKCONV,op=%u,dims=%u:%u:%u:%u,algorithm=%u,partitions=%u,eligible=%d,median_us=%.4f,selected=%d\n", key[0], key[1], key[2], key[3], key[4], plan.algorithm, plan.partitionCount, int(eligible[i]), samples[i][1], int(i == selected));
        }
    }
#endif
};

// Trial order breaks timing ties. Cache the plan independently of its slot.
struct GemmCandidates
{
    std::array<GemmPlan, 14> plans{};
    int count = 0;
    constexpr void add(GemmAlgorithm algorithm, uint32_t slices = 0, uint32_t columns = 0)
    {
        plans.at(count++) = { algorithm, slices, columns };
    }
    constexpr const GemmPlan& operator[](int i) const { return plans[i]; }
    constexpr int index(const GemmPlan& plan) const
    {
        for (int i = 0; i < count; ++i)
        {
            const auto& candidate = plans[i];
            if (candidate.algorithm == plan.algorithm && candidate.slices == plan.slices && candidate.columns == plan.columns) { return i; }
        }
        return -1;
    }
#ifdef VKDNN_TUNING_LOG
    void log(const vkdnnContext::RouteKey& key, const std::vector<std::array<double, 3>>& samples, const std::vector<bool>& eligible, int selected) const
    {
        for (int i = 0; i < count; ++i)
        {
            const auto& plan = plans[i];
            std::fprintf(stderr, "VKGEMM,op=%u,dims=%u:%u:%u,algorithm=%d,slices=%u,columns=%u,eligible=%d,median_us=%.4f,selected=%d\n", key[0], key[1], key[2], key[3], int(plan.algorithm), plan.slices, plan.columns, int(eligible[i]), samples[i][1], int(i == selected));
        }
    }
#endif
};

static GemmCandidates makeMainGemmCandidates(bool scalar, bool vector, bool edge, bool splitEdge, uint32_t maxSlices,
    bool maskedBatch, bool maskedVector, bool narrowSplit, bool wantsSlices)
{
    GemmCandidates routes;
    routes.add(GemmAlgorithm::Default);
    if (scalar) { routes.add(GemmAlgorithm::ScalarPanel); }
    if (vector) { routes.add(GemmAlgorithm::VectorPanel); }
    if (edge) { routes.add(GemmAlgorithm::EdgePanel); }
    if (splitEdge)
    {
        routes.add(GemmAlgorithm::SplitEdge, maxSlices);
        routes.add(GemmAlgorithm::SplitEdge, maxSlices / 2);
        routes.add(GemmAlgorithm::SplitEdge, maxSlices, 64);
        routes.add(GemmAlgorithm::SplitEdge, maxSlices / 2, 64);
    }
    if (splitEdge && maxSlices == 4)
    {
        routes.add(GemmAlgorithm::SplitEdge, 3);
        routes.add(GemmAlgorithm::SplitEdge, 3, 64);
    }
    if (maskedBatch) { routes.add(GemmAlgorithm::MaskedBatch); }
    if (maskedVector) { routes.add(GemmAlgorithm::MaskedVector); }
    if (narrowSplit) { routes.add(GemmAlgorithm::SplitNarrow); }
    if (wantsSlices) { routes.add(GemmAlgorithm::PerBatch); }
    return routes;
}

// A cached plan must survive insertion, reordering and removal of other candidates.
static_assert([]
    {
        GemmCandidates original;
        original.add(GemmAlgorithm::Default);
        original.add(GemmAlgorithm::SplitEdge, 8);
        original.add(GemmAlgorithm::Prefetch, 0, 96);
        GemmCandidates changed;
        changed.add(GemmAlgorithm::Default);
        changed.add(GemmAlgorithm::SplitEdge, 4);
        changed.add(GemmAlgorithm::Prefetch, 0, 128);
        if (changed.index(original[1]) != -1 || changed.index(original[2]) != -1) { return false; }
        changed.add(GemmAlgorithm::SplitEdge, 8);
        return changed.index(original[1]) == 3 && changed.index(original[0]) == 0;
    }());
}    //namespace vkdnn

// First-use trials write only private storage. Include dispatch, dependencies and submission
// in the timed batch, and warm both pipelines before comparing their median costs.
template <class Dispatch, class Candidates, class Cache>
static vkdnnError_t measureCandidates(ContextHandle context, const Candidates& candidates, Cache& cache, const vkdnnContext::RouteKey& key, vkdnnMemory_t output, size_t offset, size_t bytes, bool readsOutput, Dispatch dispatch, int repetitions, bool allowTuning, int batchIndex, bool allowSmallerBatch, bool timeGpu)
{
    const int variants = candidates.count;
    auto found = cache.find(key);
    if (found != cache.end())
    {
        const int index = candidates.index(found->second);
        if (index >= 0) { return dispatch(index, output, offset); }
        cache.erase(found);
    }
    if (batchIndex >= 0)
    {
        auto searchCached = [&](bool ignoreTrailingVariants) -> int
        {
            int largerSelected = -1;
            uint32_t largerBatch = UINT32_MAX;
            int smallerSelected = -1;
            uint32_t smallerBatch = 0;
            for (const auto& entry : cache)
            {
                bool same = true;
                for (size_t i = 0; i < key.size(); ++i)
                {
                    if (int(i) == batchIndex) { continue; }
                    if (ignoreTrailingVariants && i == 19) { continue; }
                    if (entry.first[i] != key[i])
                    {
                        same = false;
                        break;
                    }
                }
                if (!same) { continue; }
                const int index = candidates.index(entry.second);
                if (index < 0) { continue; }
                const uint32_t cachedBatch = entry.first[batchIndex];
                if (cachedBatch >= key[batchIndex] && cachedBatch < largerBatch)
                {
                    largerBatch = cachedBatch;
                    largerSelected = index;
                }
                else if (cachedBatch < key[batchIndex] && cachedBatch > smallerBatch)
                {
                    smallerBatch = cachedBatch;
                    smallerSelected = index;
                }
            }
            if (largerSelected >= 0) { return largerSelected; }
            if (allowSmallerBatch && smallerSelected >= 0) { return smallerSelected; }
            return -1;
        };
        int cached = searchCached(false);
        if (cached < 0 && !allowTuning && key[0] >= MEASURED_CONVOLUTION_FORWARD && key[0] <= MEASURED_CONVOLUTION_BACKWARD_FILTER)
        {
            cached = searchCached(true);
        }
        if (cached >= 0)
        {
            cache.emplace(key, candidates[cached]);
            return dispatch(cached, output, offset);
        }
    }
    if (!allowTuning || (timeGpu && context->windowActive)) { return dispatch(0, output, offset); }
    vkdnnMemory_t scratch = nullptr;
    auto status = allocateMemory(context, &scratch, bytes);
    if (status == vkdnnErrorMemoryAllocation) { return dispatch(0, output, offset); }
    if (status != vkdnnSuccess) { return status; }
    std::vector<std::array<double, 3>> samples(variants);
    std::vector<bool> eligible(variants, true);

    for (int round = -1; round < 3 && status == vkdnnSuccess; ++round)
    {
        for (int i = 0; i < variants && status == vkdnnSuccess; ++i)
        {
            int variant = (round + 1 + i) % variants;
            if (!eligible[variant]) { continue; }
            if (readsOutput) { status = copyDtoD(context, scratch, 0, output, offset * sizeof(float), bytes); }
            if (status == vkdnnSuccess) { status = synchronizeContext(context); }
            bool timed = false;
            if (timeGpu && round >= 0 && status == vkdnnSuccess && !context->windowActive)
            {
                const auto opened = batchWindowBegin(context);
                if (opened == vkdnnSuccess) { timed = true; }
                else if (opened != vkdnnErrorNotSupported) { status = opened; }
            }
            auto start = std::chrono::steady_clock::now();
            int iterations = round < 0 ? 1 : repetitions;
            for (int j = 0; j < iterations && status == vkdnnSuccess; ++j) { status = dispatch(variant, scratch, 0); }
            double gpuTime = 0;
            if (timed)
            {
                const auto ended = batchWindowEnd(context, &gpuTime);
                if (status == vkdnnSuccess) { status = ended; }
            }
            if (status == vkdnnErrorNotSupported || status == vkdnnErrorMemoryAllocation)
            {
                eligible[variant] = false;
                status = synchronizeContext(context);
                continue;
            }
            if (status == vkdnnSuccess) { status = synchronizeContext(context); }
            // Keep the same repetition count across variants. A millisecond-scale warmup
            // already spans a useful timing interval and needs no long submission batch.
            if (round < 0 && key[0] >= MEASURED_CONVOLUTION_FORWARD && key[0] <= MEASURED_CONVOLUTION_BACKWARD_FILTER && std::chrono::steady_clock::now() - start >= std::chrono::milliseconds(2)) { repetitions = std::min(repetitions, 2); }
            if (round >= 0)
            {
                const double us = timed ? gpuTime : std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
                samples[variant][round] = us / iterations;
            }
        }
    }
    auto released = freeMemory(context, scratch);
    if (status != vkdnnSuccess) { return status; }
    if (released != vkdnnSuccess) { return released; }
    for (auto& sample : samples) { std::sort(std::begin(sample), std::end(sample)); }
    int selected = -1;
    for (int i = 0; i < variants; ++i)
    {
        if (eligible[i] && (selected < 0 || samples[i][1] < samples[selected][1])) { selected = i; }
    }
    if (selected < 0) { return dispatch(0, output, offset); }
    cache.emplace(key, candidates[selected]);
#ifdef VKDNN_TUNING_LOG
    candidates.log(key, samples, eligible, selected);
    std::fprintf(stderr, "VKROUTE,op=%u,dims=%u:%u:%u:%u,base_us=%.4f,alternative_us=%.4f,third_us=%.4f,fourth_us=%.4f,selected=%d\n", key[0], key[1], key[2], key[3], key[4], samples[0][1], samples[1][1], variants > 2 ? samples[2][1] : 0.0, variants > 3 ? samples[3][1] : 0.0, selected);
#endif
    return dispatch(selected, output, offset);
}

template <class Dispatch>
static vkdnnError_t measuredRoute(ContextHandle context, const vkdnnContext::RouteKey& key, vkdnnMemory_t output, size_t offset, size_t bytes, bool readsOutput, Dispatch dispatch, int variants = 2, int repetitions = 32, bool allowTuning = true, int batchIndex = -1, bool allowSmallerBatch = true, bool timeGpu = false)
{
    RouteCandidates candidates;
    for (int i = 0; i < variants; ++i) { candidates.add(uint32_t(i)); }
    return measureCandidates(context, candidates, context->measuredRoutes, key, output, offset, bytes, readsOutput, [&](int index, vkdnnMemory_t out, size_t targetOffset)
        {
            return dispatch(candidates[index].algorithm, out, targetOffset);
        },
        repetitions, allowTuning, batchIndex, allowSmallerBatch, timeGpu);
}

template <class Dispatch>
static vkdnnError_t measuredGemm(ContextHandle context, const vkdnnContext::RouteKey& key, vkdnnMemory_t output, size_t offset, size_t bytes, bool readsOutput, const GemmCandidates& candidates, Dispatch dispatch, int repetitions, int batchIndex, bool timeGpu = false)
{
    return measureCandidates(context, candidates, context->gemmRoutes, key, output, offset, bytes, readsOutput, [&](int slot, vkdnnMemory_t out, size_t targetOffset)
        {
            return dispatch(candidates[slot], out, targetOffset);
        },
        repetitions, true, batchIndex, true, timeGpu);
}

template <class Dispatch>
static vkdnnError_t measuredConvolution(ContextHandle context, const vkdnnContext::RouteKey& key, vkdnnMemory_t output, size_t offset, size_t bytes, bool readsOutput, const ConvolutionCandidates& candidates, Dispatch dispatch, int repetitions, bool allowTuning = true, int batchIndex = -1, bool allowSmallerBatch = true, bool timeGpu = false)
{
    return measureCandidates(context, candidates, context->convolutionRoutes, key, output, offset, bytes, readsOutput, [&](int slot, vkdnnMemory_t out, size_t targetOffset)
        {
            return dispatch(candidates[slot], out, targetOffset);
        },
        repetitions, allowTuning, batchIndex, allowSmallerBatch, timeGpu);
}

static vkdnnError_t linearPanel(ContextHandle context, vkdnnMemory_t* buffers, const ConvolutionParams& p, bool rows96)
{
    static constexpr uint32_t extended32[] =
#include "linear_row_tail_spv.inc"
        ;
    static constexpr uint32_t extended64[] =
#include "linear_row_tail_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary extended[] = { extended32, extended64 };
    const auto& limits = context->properties.limits;
    const bool resources = limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeWorkGroupInvocations >= 256;
    if (rows96)
    {
        return dispatchBuffers(context, buffers, 4, linearPanelCode, &p, sizeof(p), (p.w - 1) / 96 + 1, (p.k - 1) / 128 + 1, 0x40000000u | (p.c << 8) | 128u);
    }
    const bool tail = resources && limits.maxComputeSharedMemorySize >= 17408 && p.k <= 512 && (p.k - 1) / 68 < (p.k - 1) / 64;
    const bool prefetch = resources && limits.maxComputeSharedMemorySize >= 32768 && p.c <= 65536 && p.k >= 256 && !tail && p.w % 128 == 0;

    // Direct buffer addresses help shallow reductions and large grids.
    // Mid-sized grids can instead reuse prefetched weights across row panels.
    const auto vendor = deviceVendorFromId(context->properties.vendorID);
    const uint32_t columns = (p.k - 1) / 128 + 1;
    const uint64_t panels = uint64_t(p.w / 128) * columns;
    // Reuse input panels across output tiles in strips of eight sequence tiles.
    const bool deepSequence = p.w >= 768 && p.w <= 1024 && p.c >= 2560 && p.c <= 4096 && p.k >= 12288;
    const bool wideSequence = p.w >= 2048 && p.w <= 4096 && p.c >= 512 && p.c <= 1024 && p.c % 32 == 0 && p.k >= 4096;
    if (vendor == DeviceVendor::Nvidia && prefetch && (deepSequence || wideSequence) && p.k <= 32768 && p.k % 64 == 0)
    {
        constexpr uint32_t groupSequenceTiles = 1u << 27;
        return dispatchBuffers(context, buffers, 4, linearPanelCode, &p, sizeof(p), p.w / 128, columns, groupSequenceTiles | (p.c << 8) | 128u);
    }
    // Shift only incomplete row panels. Keep the existing path for small
    // grids where the extra shared storage reduces parallelism.
    if (vendor == DeviceVendor::Nvidia && resources && context->preserveFloat32 && limits.maxComputeSharedMemorySize >= 49152
        && p.w % 256 == 0 && p.w >= 2048 && p.c >= 512 && p.c <= 1024 && p.k % 128 != 0 && p.k % 4 == 0
        && panels >= 1680 && panels <= 2380 && p.w / 256 <= limits.maxComputeWorkGroupCount[0] && columns <= limits.maxComputeWorkGroupCount[1])
    {
        static constexpr uint32_t linear32[] =
#include "linear_double_buffer_spv.inc"
            ;
        static constexpr uint32_t linear64[] =
#include "linear_double_buffer_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary linearWide[] = { linear32, linear64 };
        return dispatchBuffers(context, buffers, 4, linearWide, &p, sizeof(p), p.w / 256, columns);
    }
    const bool shallowWide = p.w >= 512 && p.c >= 128 && p.c < 256 && panels >= 1024;
    const bool prefetchGrid = p.k % 128 == 0 && p.c <= 1024 && panels >= 832 && panels <= 1360;
    const bool deepWide = p.w >= 2048 && p.c >= 512 && p.c <= 2048 && panels >= 832 && !prefetchGrid;
    if (vendor == DeviceVendor::Nvidia && !rows96 && !tail && p.w % 128 == 0 && p.k >= 1024 && p.k % 64 == 0 && p.c % 16 == 0
        && (shallowWide || deepWide) && buffers[0]->address && buffers[1]->address
        && limits.maxComputeSharedMemorySize >= 2 * 16 * (136 + 128) * sizeof(float) && context->preserveFloat32)
    {
        struct PanelParams
        {
            GemmParams gemm;
            alignas(8) VkDeviceAddress inputA, inputB;
        };
        static_assert(sizeof(PanelParams) == 88);
        GemmParams gemm{};
        gemm.m = p.w;
        gemm.n = p.k;
        gemm.k = p.c;
        gemm.lda = p.w;
        gemm.ldb = p.c;
        gemm.ldc = p.w;
        gemm.aOffset = p.aOffset;
        gemm.bOffset = p.bOffset;
        gemm.cOffset = p.cOffset;
        gemm.alpha = 1.0f;
        gemm.beta = 0.0f;
        gemm.strideA = p.fc;
        const PanelParams panel{ gemm, buffers[0]->address, buffers[1]->address };
        uint32_t mode = GEMM_SHORT_PANEL_FULL;
        if (p.k % 128 != 0) { mode = GEMM_SHORT_PANEL_TAIL; }
        else if (deepWide) { mode = GEMM_SHORT_PANEL_PREFETCH; }
        return dispatchBuffers(context, buffers, 4, gemmNnShortRowAddressBiasSpirv, &panel, sizeof(panel), p.w / 128, columns, mode);
    }
    if (prefetch && vendor == DeviceVendor::Nvidia && p.c >= 512 && p.c % 64 == 0 && panels >= 64 && panels <= 85)
    {
        auto status = splitLinearPanel(context, buffers, p, 2);
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    // Compare the 64-row kernel with an overlapping last 128-row panel.
    const bool shifted = vendor == DeviceVendor::Nvidia && resources && limits.maxComputeSharedMemorySize >= 32768 && p.c <= 65536 && p.w % 128 == 64 && p.k >= 2048;
    GemmAlgorithm alternative = GemmAlgorithm::LinearPrefetch;
    if (tail) { alternative = GemmAlgorithm::LinearTail; }
    else if (shifted) { alternative = GemmAlgorithm::LinearShifted; }
    auto run = [&](GemmPlan plan, vkdnnMemory_t out, size_t offset)
    {
        auto stage = p;
        stage.cOffset = uint32_t(offset);
        vkdnnMemory_t io[] = { buffers[0], buffers[1], out, buffers[3] };
        if (plan.algorithm == GemmAlgorithm::LinearTail)
        {
            return dispatchBuffers(context, io, 4, extended, &stage, sizeof(stage), p.w / 64, (p.k - 1) / 68 + 1);
        }
        if (plan.algorithm == GemmAlgorithm::LinearShifted)
        {
            return dispatchBuffers(context, io, 4, linearPanelCode, &stage, sizeof(stage), p.w / 128 + 1, columns, 0x10000000u | (p.c << 8) | 128u);
        }
        if (plan.algorithm == GemmAlgorithm::LinearPrefetch)
        {
            // Smaller grids benefit from more column tiles. Specialize on the
            // reduction length and tile width so the row count can still vary.
            const bool fullWave = vendor == DeviceVendor::Nvidia && p.k % 128 == 0 && panels >= 128 && panels <= 170;
            const uint32_t tile = panels <= 256 && !fullWave ? 96 : 128;
            return dispatchBuffers(context, io, 4, linearPanelCode, &stage, sizeof(stage), p.w / 128, (p.k - 1) / tile + 1, (p.c << 8) | tile);
        }
        stage.mode = VKDNN_CONVOLUTION;
        return dispatchBuffers(context, io, 4, linearVector, &stage, sizeof(stage), p.w / 64, (p.k - 1) / 64 + 1, p.k < 512 ? LINEAR_VECTOR_KIND_ROW_REMAP : LINEAR_VECTOR_DEFAULT);
    };
    if (prefetch && vendor == DeviceVendor::Nvidia && p.w >= 2048 && p.c >= 512 && prefetchGrid)
    {
        return run({ alternative }, buffers[2], p.cOffset);
    }
    if (tail || prefetch || shifted)
    {
        const uint32_t variantMask = uint32_t(tail) | (uint32_t(prefetch) << 1) | (uint32_t(shifted) << 2);
        GemmCandidates routes;
        routes.add(GemmAlgorithm::LinearVector);
        routes.add(alternative);
        return measuredGemm(context, { MEASURED_GEMM_LINEAR, p.w, p.k, p.c, uint32_t(context->asynchronous), variantMask }, buffers[2], p.cOffset, size_t(p.k) * p.w * sizeof(float), false, routes, run, 16, 1);
    }
    return run({ GemmAlgorithm::LinearVector }, buffers[2], p.cOffset);
}
static constexpr uint32_t poolMaxOverlapSpirv32[] =
#include "pool_max_overlap_spv.inc"
    ;
static constexpr uint32_t poolMaxOverlapSpirv64[] =
#include "pool_max_overlap_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary poolMaxOverlapSpirv[] = { poolMaxOverlapSpirv32, poolMaxOverlapSpirv64 };
static constexpr uint32_t poolBackwardWideSpirv32[] =
#include "pool_backward_wide_spv.inc"
    ;
static constexpr uint32_t poolBackwardWideSpirv64[] =
#include "pool_backward_wide_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary poolBackwardWideSpirv[] = { poolBackwardWideSpirv32, poolBackwardWideSpirv64 };

static constexpr uint32_t reversePoolBackwardPairSpirv32[] =
#include "reverse_pool_backward_pair_spv.inc"
    ;
static constexpr uint32_t reversePoolBackwardPairSpirv64[] =
#include "reverse_pool_backward_pair_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary reversePoolBackwardPairSpirv[] = { reversePoolBackwardPairSpirv32, reversePoolBackwardPairSpirv64 };

static constexpr uint32_t poolPairSpirv32[] =
#include "pool_pair_spv.inc"
    ;
static constexpr uint32_t poolPairSpirv64[] =
#include "pool_pair_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary poolPairSpirv[] = { poolPairSpirv32, poolPairSpirv64 };
static constexpr uint32_t softmaxLongRowSpirv32[] =
#include "softmax_long_row_spv.inc"
    ;
static constexpr uint32_t softmaxLongRowSpirv64[] =
#include "softmax_long_row_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary softmaxLongRowSpirv[] = { softmaxLongRowSpirv32, softmaxLongRowSpirv64 };
static bool useSoftmaxLongRow(ContextHandle context, uint32_t rows, uint32_t width, float alpha, float beta)
{
    const auto& limits = context->properties.limits;
    return context->softmaxSubgroupSupported && width >= 8192 && width <= 20 * 1024 && alpha == 1 && beta == 0 && rows <= limits.maxComputeWorkGroupCount[0] && limits.maxComputeWorkGroupSize[0] >= 1024 && limits.maxComputeWorkGroupInvocations >= 1024;
}
static constexpr uint32_t softmaxForwardSpirv32[] =
#include "softmax_subgroup_forward_spv.inc"
    ;
static constexpr uint32_t softmaxForwardSpirv64[] =
#include "softmax_subgroup_forward_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary softmaxForwardSpirv[] = { softmaxForwardSpirv32, softmaxForwardSpirv64 };
static constexpr uint32_t softmaxBackwardSpirv32[] =
#include "softmax_subgroup_backward_spv.inc"
    ;
static constexpr uint32_t softmaxBackwardSpirv64[] =
#include "softmax_subgroup_backward_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary softmaxBackwardSpirv[] = { softmaxBackwardSpirv32, softmaxBackwardSpirv64 };

static constexpr uint32_t scalarSoftmaxForwardSpirv32[] =
#include "softmax_scalar_forward_spv.inc"
    ;
static constexpr uint32_t scalarSoftmaxForwardSpirv64[] =
#include "softmax_scalar_forward_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary scalarSoftmaxForwardSpirv[] = { scalarSoftmaxForwardSpirv32, scalarSoftmaxForwardSpirv64 };
static constexpr uint32_t scalarSoftmaxBackwardSpirv32[] =
#include "softmax_scalar_backward_spv.inc"
    ;
static constexpr uint32_t scalarSoftmaxBackwardSpirv64[] =
#include "softmax_scalar_backward_index64_spv.inc"
    ;
static constexpr vkdnn::ShaderBinary scalarSoftmaxBackwardSpirv[] = { scalarSoftmaxBackwardSpirv32, scalarSoftmaxBackwardSpirv64 };

vkdnnError_t vkdnn::bf16SoftmaxGradientBuffers(ContextHandle context, vkdnnMemory_t y, vkdnnMemory_t dy, vkdnnMemory_t dx, const ConvolutionParams& params)
{
    if (!context->softmaxSubgroupSupported) { return vkdnnErrorNotSupported; }
    static constexpr uint32_t code32[] =
#include "softmax_gradient_bf16_spv.inc"
        ;
    static constexpr uint32_t code64[] =
#include "softmax_gradient_bf16_index64_spv.inc"
        ;
    static constexpr ShaderBinary code[] = { code32, code64 };
    vkdnnMemory_t buffers[] = { y, dy, dx };
    const uint32_t pairs = params.n / 2;
    const uint32_t groups = (pairs - 1) / 4 + 1;
    const uint32_t gx = std::min(groups, context->properties.limits.maxComputeWorkGroupCount[0]);
    uint32_t push[] = { pairs, params.aOffset, params.bOffset, params.cOffset };
    return dispatchBuffers(context, buffers, 3, code, push, sizeof(push), gx, (groups - 1) / gx + 1, params.count / params.n);
}

static constexpr uint32_t softmaxLanes = 32, softmaxRowsPerGroup = 8, softmaxRegistersPerLane = 8;
static constexpr uint32_t softmaxVectorWidth = 4;

static bool useSoftmaxStrips(ContextHandle context, uint32_t rows, uint32_t length, bool channel, float alpha)
{
    const auto vendor = deviceVendorFromId(context->properties.vendorID);
    return (vendor == DeviceVendor::Amd || (channel && vendor == DeviceVendor::Nvidia)) && context->arithmeticSubgroupSupported && alpha != 0
        && rows >= (channel ? 128u : 512u) && length >= 2 && length <= (channel ? 1024u : 256u);
}

static vkdnnError_t dispatchSoftmaxStrips(ContextHandle context, vkdnnMemory_t* buffers, bool forward, bool logMode,
    uint32_t rows, uint32_t length, uint32_t spatial, uint32_t a, uint32_t b, uint32_t c, float alpha, float beta)
{
    static constexpr uint32_t strips32[] =
#include "softmax_strips_spv.inc"
        ;
    static constexpr uint32_t strips64[] =
#include "softmax_strips_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary strips[] = { strips32, strips64 };
    // Split channels between lanes while keeping neighboring spatial sites
    // contiguous. Instance rows use the whole workgroup for one reduction.
    uint32_t parts = 64;
    if (spatial > 1)
    {
        parts = 1;
        while (length > parts * 16) { parts *= 2; }
    }
    const uint32_t columns = 64 / parts;
    const uint32_t tiles = (rows - 1) / columns + 1;
    const uint32_t gx = std::min(tiles, context->properties.limits.maxComputeWorkGroupCount[0]);
    const uint32_t config = length | (parts << 11) | (uint32_t(logMode) << 18) | (uint32_t(forward) << 19);
    struct Push
    {
        uint32_t rows, spatial, a, b, c;
        float alpha, beta;
    } push{ rows, spatial, a, b, c, alpha, beta };
    return dispatchBuffers(context, buffers, 3, strips, &push, sizeof(push), gx, (tiles - 1) / gx + 1, config);
}

static bool useSoftmaxSubgroup(ContextHandle context, uint32_t rows, uint32_t width, uint32_t offsets)
{
    // Amortize a full subgroup over enough columns and dispatch enough groups to fill a large GPU.
    // NVIDIA can use half a subgroup for short rows or three vec4 strips per lane.
    const bool nvidia = deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Nvidia;
    return context->softmaxSubgroupSupported && width >= (nvidia ? softmaxLanes / 2 : softmaxLanes)
        && width <= softmaxLanes * (nvidia ? 12 : softmaxRegistersPerLane)
        && ((width | offsets) % softmaxVectorWidth == 0 || width % softmaxVectorWidth != 0) && rows >= 512;
}

static vkdnnError_t dispatchSoftmaxSubgroup(ContextHandle context, vkdnnMemory_t* buffers, bool backward, bool logMode,
    uint32_t rows, uint32_t width, uint32_t a, uint32_t b, uint32_t c, float alpha, float beta)
{
    const uint32_t packing = width % softmaxVectorWidth == 0 ? softmaxVectorWidth : 1;
    struct Push
    {
        uint32_t rows, inputOffset, gradientOffset, outputOffset;
        float alpha, beta;
    } push{ rows, a / packing, b / packing, c / packing, alpha, beta };
    // Overlap independent reductions for short unaligned rows. Four-row groups require a full final quartet.
    const bool paired = (backward || !logMode) && packing == 1 && width > softmaxLanes && width <= (backward ? 3u : 2u) * softmaxLanes
        && deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Nvidia;
    const bool quad = paired && !backward && width > softmaxLanes + softmaxLanes / 2 && rows % 4 == 0;
    uint32_t groupRows = paired ? 2 * softmaxRowsPerGroup : softmaxRowsPerGroup;
    if (quad) { groupRows *= 2; }
    uint32_t groups = (rows - 1) / groupRows + 1;
    uint32_t groupsX = std::min(groups, context->properties.limits.maxComputeWorkGroupCount[0]);
    uint32_t groupsY = (groups - 1) / groupsX + 1;
    const bool tail = !backward && !logMode && packing == 1 && width > 8 * softmaxLanes && width <= 9 * softmaxLanes - 7 && deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Nvidia;
    uint32_t spec = (uint32_t(quad) << 16) | (width << 3) | (uint32_t(paired || tail) << 2) | (uint32_t(logMode) << 1) | uint32_t(beta != 0);
    if (packing == 1)
    {
        if (backward)
        {
            return dispatchBuffers(context, buffers, 3, scalarSoftmaxBackwardSpirv, &push, sizeof(push), groupsX, groupsY, spec);
        }
        return dispatchBuffers(context, buffers, 2, scalarSoftmaxForwardSpirv, &push, sizeof(push), groupsX, groupsY, spec);
    }
    if (backward)
    {
        return dispatchBuffers(context, buffers, 3, softmaxBackwardSpirv, &push, sizeof(push), groupsX, groupsY, spec);
    }
    return dispatchBuffers(context, buffers, 2, softmaxForwardSpirv, &push, sizeof(push), groupsX, groupsY, spec);
}
static vkdnnError_t dispatchExtendedActivationForward(ContextHandle context, vkdnnMemory_t* buffers, const ComputeParams& params)
{
    struct Push
    {
        uint32_t count, xOffset, yOffset, nan;
        float coef;
    } push{ params.count / 4, params.xOffset / 4, params.yOffset / 4,
        params.nan == VKDNN_PROPAGATE_NAN ? 1u : 0u, params.activationCoef };
    uint32_t vectorsPerGroup = 256;

    if (push.count >= 2097152 && params.mode == VKDNN_ACTIVATION_RELU) { vectorsPerGroup = 2048; }
    uint32_t groups = (push.count - 1u) / vectorsPerGroup + 1u;
    uint32_t groupsX = std::min(groups, context->properties.limits.maxComputeWorkGroupCount[0]);
    uint32_t groupsY = (groups - 1u) / groupsX + 1u;
    uint32_t spec = ACT_FORWARD_ELU;
    if (params.mode == VKDNN_ACTIVATION_CLIPPED_RELU) { spec = ACT_FORWARD_CLIPPED_RELU; }
    if (params.mode == VKDNN_ACTIVATION_SIGMOID) { spec = ACT_FORWARD_SIGMOID; }
    if (params.mode == VKDNN_ACTIVATION_RELU) { spec = ACT_FORWARD_RELU; }
    if (params.mode == VKDNN_ACTIVATION_SILU) { spec = ACT_FORWARD_SILU; }
    if (params.mode == VKDNN_ACTIVATION_HARDSWISH) { spec = ACT_FORWARD_HARDSWISH; }
    if (params.mode == VKDNN_ACTIVATION_HARDSIGMOID) { spec = ACT_FORWARD_HARDSIGMOID; }
    if (params.mode == VKDNN_ACTIVATION_GELU_ERF) { spec = ACT_FORWARD_GELU_ERF; }
    if (vectorsPerGroup == 2048)
    {
        spec = ACT_FORWARD_RELU_WIDE;
        // Omit bounds checks only when the dispatch covers full strips without grid padding.
        if (params.mode == VKDNN_ACTIVATION_RELU && deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Nvidia
            && push.count % vectorsPerGroup == 0 && groupsY == 1) { spec = ACT_FORWARD_RELU_WIDE_FULL; }
    }
    return dispatchBuffers(context, buffers, 2, activationExtendedForwardSpirv, &push, sizeof(push), groupsX, groupsY, spec);
}

vkdnnError_t vkdnn::computeBuffers(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t y, const ComputeParams& params, bool packedActivation)
{
    vkdnnMemory_t buffers[] = { x, y };
    const auto vendor = deviceVendorFromId(context->properties.vendorID);
    if (packedActivation)
    {
        static constexpr uint32_t code32[] =
#include "activation_unary_bf16_spv.inc"
            ;
        static constexpr uint32_t code64[] =
#include "activation_unary_bf16_index64_spv.inc"
            ;
        static constexpr ShaderBinary code[] = { code32, code64 };
        // runtimeCompute counts offsets in 32-bit words, with two BF16 pairs per invocation.
        struct Push
        {
            uint32_t count, src, dst, nan;
            float coef;
        } push{ params.count / 4, params.xOffset / 2, params.yOffset / 2, params.nan, params.activationCoef };
        const uint32_t groups = (push.count - 1) / 128 + 1;
        const uint32_t gx = std::min(groups, context->properties.limits.maxComputeWorkGroupCount[0]);
        return dispatchBuffers(context, buffers, 2, code, &push, sizeof(push), gx, (groups - 1) / gx + 1, params.mode);
    }
    const bool amdPair = vendor == DeviceVendor::Amd && (params.mode == VKDNN_ACTIVATION_ABS || params.mode == VKDNN_ACTIVATION_HARDSIGMOID || params.mode == VKDNN_ACTIVATION_TANH || params.mode == VKDNN_ACTIVATION_SIGMOID || params.mode == VKDNN_ACTIVATION_HARDSWISH);
    if (params.op == COMPUTE_ACTIVATION_FORWARD && (vendor == DeviceVendor::Amd || vendor == DeviceVendor::Nvidia) && context->preserveFloat32
        && (amdPair
            || (params.mode >= VKDNN_ACTIVATION_LEAKY_RELU && params.mode <= VKDNN_ACTIVATION_SIN_PLUS)
            || (params.mode >= VKDNN_ACTIVATION_ZIGZAG && params.mode <= VKDNN_ACTIVATION_SOFTPLUS))
        && params.alpha == 1 && params.beta == 0 && ((params.count | params.xOffset | params.yOffset) & 3u) == 0
        && context->properties.limits.maxComputeWorkGroupSize[0] >= 128 && context->properties.limits.maxComputeWorkGroupInvocations >= 128)
    {
        static constexpr uint32_t unary32[] =
#include "activation_unary_vector_spv.inc"
            ;
        static constexpr uint32_t unary64[] =
#include "activation_unary_vector_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary unary[] = { unary32, unary64 };
        const uint32_t lanes = amdPair ? 2u : 4u;
        const uint32_t variant = params.mode;
        struct Push
        {
            uint32_t count, xOffset, yOffset, pair;
            float coef;
        } push{ params.count / lanes, params.xOffset / lanes, params.yOffset / lanes, amdPair ? 1u : 0u, params.activationCoef };
        const uint32_t groups = (push.count - 1) / 128 + 1;
        const uint32_t gx = std::min(groups, context->properties.limits.maxComputeWorkGroupCount[0]);
        return dispatchBuffers(context, buffers, 2, unary, &push, sizeof(push), gx, (groups - 1) / gx + 1, variant);
    }
    if (params.op == COMPUTE_ACTIVATION_FORWARD && params.mode == VKDNN_ACTIVATION_SIN_STEP && params.alpha != 0
        && (vendor == DeviceVendor::Amd || vendor == DeviceVendor::Nvidia) && context->preserveFloat32)
    {
        static constexpr uint32_t sine32[] =
#include "activation_sine_step_spv.inc"
            ;
        static constexpr uint32_t sine64[] =
#include "activation_sine_step_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary sine[] = { sine32, sine64 };
        struct Push
        {
            uint32_t count, a, b;
            float alpha, beta;
        } push{ params.count, params.xOffset, params.yOffset, params.alpha, params.beta };
        const uint32_t blocks = (params.count - 1) / 64 + 1;
        const uint32_t gx = std::min(blocks, context->properties.limits.maxComputeWorkGroupCount[0]);
        return dispatchBuffers(context, buffers, 2, sine, &push, sizeof(push), gx, (blocks - 1) / gx + 1,
            vendor == DeviceVendor::Nvidia ? SINE_REDUCTION_QUADRANT : SINE_REDUCTION_POLYNOMIAL);
    }
    if (params.op == COMPUTE_ACTIVATION_FORWARD && (params.mode == VKDNN_ACTIVATION_SIGMOID || params.mode == VKDNN_ACTIVATION_RELU || params.mode == VKDNN_ACTIVATION_CLIPPED_RELU || params.mode == VKDNN_ACTIVATION_ELU || params.mode == VKDNN_ACTIVATION_SILU || params.mode == VKDNN_ACTIVATION_HARDSWISH || params.mode == VKDNN_ACTIVATION_HARDSIGMOID || params.mode == VKDNN_ACTIVATION_GELU_ERF)
        && context->properties.limits.maxComputeWorkGroupSize[0] >= 256 && context->properties.limits.maxComputeWorkGroupInvocations >= 256
        && params.alpha == 1 && params.beta == 0 && ((params.count | params.xOffset | params.yOffset) & 3u) == 0)
    {
        return dispatchExtendedActivationForward(context, buffers, params);
    }
    uint32_t groups = (params.count + 63u) / 64u;
    uint32_t groupsY = 1;
    if (params.op == COMPUTE_REVERSE_POOLING_BACKWARD && params.alpha == 1 && params.beta == 0 && context->preserveFloat32
        && params.kw == 2 && params.kh == 2 && params.sw == 2 && params.sh == 2 && params.pw == 0 && params.ph == 0
        && params.ow == 2 * params.w && params.oh == 2 * params.h
        && params.ow % 4 == 0 && params.xOffset % 4 == 0 && params.yOffset % 2 == 0)
    {
        constexpr uint32_t lanes = 128;
        const uint32_t pairs = params.count / 2;
        const uint32_t pairGroups = (pairs + lanes - 1) / lanes;
        const auto& limits = context->properties.limits;
        if (pairGroups <= limits.maxComputeWorkGroupCount[0] && limits.maxComputeWorkGroupInvocations >= lanes && limits.maxComputeWorkGroupSize[0] >= lanes)
        {
            const uint32_t push[] = { pairs, params.ow / 4, params.xOffset / 4, params.yOffset / 2 };
            return dispatchBuffers(context, buffers, 2, reversePoolBackwardPairSpirv, push, sizeof(push), pairGroups, 1);
        }
    }
    // Reuse the four-window reduction for large max-pooling windows, including padded edges.
    if (params.op == COMPUTE_POOLING_FORWARD && params.mode == VKDNN_POOLING_MAX && !params.nan && params.alpha == 1 && params.beta == 0 && context->preserveFloat32
        && params.sh >= 8 && params.sw >= 8 && params.sh <= 16 && params.sw <= 16 && params.kh <= params.sh + 2 && params.kw <= params.sw + 2
        && params.kh * params.kw >= 64 && params.h <= 65535 && params.w <= 65535 && params.ph < params.kh && params.pw < params.kw)
    {
        const auto& limits = context->properties.limits;
        const uint32_t area = params.oh * params.ow;
        const uint32_t planes = params.count / area;
        const uint32_t tiles = (area - 1) / 4 + 1;
        if (tiles <= limits.maxComputeWorkGroupCount[0] && planes <= limits.maxComputeWorkGroupCount[1] && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeWorkGroupInvocations >= 256)
        {
            uint32_t push[] = { params.w, params.h, params.xOffset, 0, params.yOffset, 0, POOL_OVERLAP_MAX_CELL_FORWARD, params.oh, params.ow, params.ph, params.pw };
            vkdnnMemory_t io[] = { x, x, y };
            return dispatchBuffers(context, io, 3, poolMaxOverlapSpirv, push, sizeof(push), tiles, planes, params.sh | (params.sw << 8) | (params.kh << 16) | (params.kw << 24));
        }
    }
    // Small valid windows share workgroups across planes, including rows with an odd output width.
    if (params.op == COMPUTE_POOLING_FORWARD && params.mode == VKDNN_POOLING_MAX && params.nan == NAN_SUPPRESS && params.alpha == 1 && params.beta == 0 && params.kw == params.kh && params.sw == 2 && params.sh == 2
        && params.pw == 0 && params.ph == 0 && context->preserveFloat32 && params.ow * params.oh <= 128
        && (params.kw == 3 || (params.kw == 2 && params.w % 4 == 2 && params.h % 2 == 0 && params.xOffset % 2 == 0)))
    {
        const auto& limits = context->properties.limits;
        const uint32_t groups = (params.count - 1) / (params.kw == 2 ? 256 : 64) + 1;
        if (groups <= limits.maxComputeWorkGroupCount[0])
        {
            uint32_t push[] = { params.count, params.w, params.xOffset, params.ow, params.yOffset, params.oh, params.h };
            vkdnnMemory_t io[] = { x, x, y };
            return dispatchBuffers(context, io, 3, poolPairSpirv, push, sizeof(push), groups, 1, params.kw == 2 ? 16 + params.ow : params.kw);
        }
    }
    if (params.op == COMPUTE_POOLING_FORWARD && params.mode == VKDNN_POOLING_MAX && params.nan == NAN_SUPPRESS && params.alpha == 1 && params.beta == 0 && params.kw == 3 && params.kh == 3 && params.sw == 2 && params.sh == 2 && params.pw == params.ph && params.pw <= 1 && context->preserveFloat32)
    {
        const auto& limits = context->properties.limits;
        const uint32_t area = params.ow * params.oh;
        const uint32_t planes = params.count / area;
        if (planes <= limits.maxComputeWorkGroupCount[1] && (area - 1) / 256 + 1 <= limits.maxComputeWorkGroupCount[0] && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeWorkGroupInvocations >= 256)
        {
            uint32_t push[11] = { params.w, params.h, params.xOffset, params.ow, params.yOffset, params.oh, params.pw ? POOL_OVERLAP_MAX_3X3_PADDED_FORWARD : POOL_OVERLAP_MAX_3X3_VALID_FORWARD };
            vkdnnMemory_t io[] = { x, x, y };
            return dispatchBuffers(context, io, 3, poolMaxOverlapSpirv, push, sizeof(push), (area - 1) / 256 + 1, planes);
        }
    }
    if (params.op == COMPUTE_POOLING_FORWARD && params.mode == VKDNN_POOLING_MAX && params.nan == NAN_SUPPRESS && params.alpha == 1 && (params.beta == 0 || params.beta == 1)
        && params.kh == 5 && params.kw == 5 && params.sh == 1 && params.sw == 1 && params.ph == 2 && params.pw == 2
        && params.w <= 24 && params.h <= 24 && params.w == params.ow && params.h == params.oh)
    {
        const auto& limits = context->properties.limits;
        const uint32_t planes = params.count / (params.w * params.h);
        if (planes <= limits.maxComputeWorkGroupCount[0] && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeWorkGroupInvocations >= 256)
        {
            uint32_t push[11] = { params.w, params.h, params.xOffset, 0, params.yOffset, uint32_t(params.beta == 1), POOL_OVERLAP_MAX_5X5_FORWARD };
            vkdnnMemory_t io[] = { x, x, y };
            return dispatchBuffers(context, io, 3, poolMaxOverlapSpirv, push, sizeof(push), planes, 1);
        }
    }
    if (params.op == COMPUTE_POOLING_FORWARD && (vendor == DeviceVendor::Amd || (vendor == DeviceVendor::Nvidia && params.kh == 3 && params.kw == 3 && params.sh == 1 && params.sw == 1 && params.ph == 1 && params.pw == 1)) && context->preserveFloat32
        && !params.nan && params.alpha == 1 && params.beta == 0 && params.mode <= VKDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING
        && params.kh >= 2 && params.kh <= 5 && params.kw >= 2 && params.kw <= 5
        && params.sh <= 2 && params.sw <= 2 && (params.kh > params.sh || params.kw > params.sw)
        && params.ph < params.kh && params.pw < params.kw && params.h <= 65535 && params.w <= 65535)
    {
        const uint32_t area = params.oh * params.ow;
        const uint32_t planes = params.count / area;
        const bool pairColumns = vendor == DeviceVendor::Nvidia && params.ow % 2 == 0 && params.ow <= 4095;
        const uint32_t blocks = (area - 1) / (pairColumns ? 128 : 64) + 1;
        const auto& limits = context->properties.limits;
        if (blocks <= limits.maxComputeWorkGroupCount[0] && planes <= limits.maxComputeWorkGroupCount[1])
        {
            static constexpr uint32_t window32[] =
#include "pool_window_spv.inc"
                ;
            static constexpr uint32_t window64[] =
#include "pool_window_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary window[] = { window32, window64 };
            uint32_t geometry = params.sh | (params.sw << 4) | (params.kh << 8) | (params.kw << 12) | (params.mode << 16);
            if (pairColumns) { geometry |= params.ow << 20; }
            uint32_t push[] = { params.h, params.w, params.oh, params.ow, params.ph, params.pw, params.xOffset, params.yOffset };
            return dispatchBuffers(context, buffers, 2, window, push, sizeof(push), blocks, planes, geometry);
        }
    }
    if (params.op == COMPUTE_POOLING_FORWARD && params.mode != VKDNN_POOLING_MAX && params.nan == NAN_SUPPRESS && params.alpha == 1 && params.beta == 0 && context->preserveFloat32 && params.kw == 1 && params.kh == 1 && params.sw == 1 && params.sh == 1 && params.pw == 0 && params.ph == 0 && params.w == params.ow && params.h == params.oh && ((params.count | params.xOffset | params.yOffset) & 3u) == 0)
    {
        // A single sample per output needs no window traversal.
        const uint32_t groups = (params.count - 1) / 512 + 1;
        const uint32_t grid = std::min(groups, context->properties.limits.maxComputeWorkGroupCount[0]);
        uint32_t push[] = { params.count, 0, 0, params.xOffset, 0, params.yOffset, params.nan, 0 };
        vkdnnMemory_t io[] = { x, x, y };
        return dispatchBuffers(context, io, 3, channelElementwiseSpirv, push, sizeof(push), grid, (groups - 1) / grid + 1, CHANNEL_AVERAGE_SINGLE);
    }
    if (params.op == COMPUTE_POOLING_FORWARD && params.alpha == 1 && params.beta == 0 && params.nan == NAN_SUPPRESS && params.kw == 2 && params.kh == 2 && params.sw == 2 && params.sh == 2 && params.pw == 0 && params.ph == 0 && params.w == 2 * params.ow && params.h == 2 * params.oh && params.w % 4 == 0 && params.xOffset % 4 == 0 && params.yOffset % 2 == 0 && (params.count / 2 + 63) / 64 <= context->properties.limits.maxComputeWorkGroupCount[0])
    {
        uint32_t push[] = { params.count / 2, params.w, params.xOffset / 4, 0, params.yOffset / 2, 0, uint32_t(params.mode == VKDNN_POOLING_MAX) };
        vkdnnMemory_t io[] = { x, x, y };
        // Specialize the paired row stride for aligned max pooling.
        uint32_t window = 0;
        if (vendor == DeviceVendor::Nvidia && params.mode == VKDNN_POOLING_MAX) { window = 0x80000000u | (params.w / 4); }
        return dispatchBuffers(context, io, 3, poolPairSpirv, push, sizeof(push), (push[0] + 63) / 64, 1, window);
    }
    if (params.op == COMPUTE_POOLING_FORWARD && params.mode != VKDNN_POOLING_MAX && params.ph == 0 && params.pw == 0 && params.kh == params.h && params.kw == params.w && params.nan == NAN_SUPPRESS && params.alpha == 1 && params.beta == 0 && context->preserveFloat32 && params.h * params.w >= 32)
    {
        const auto& limits = context->properties.limits;
        if (params.count <= limits.maxComputeWorkGroupCount[0] && limits.maxComputeWorkGroupSize[0] >= 128 && limits.maxComputeWorkGroupInvocations >= 128)
        {
            const uint32_t area = params.h * params.w;
            uint32_t push[] = { params.count, area, params.xOffset, 0, params.yOffset, 0, 0 };
            vkdnnMemory_t io[] = { x, x, y };
            uint32_t variant = ((area | params.xOffset) & 3) == 0 ? POOL_AVG_GLOBAL_FORWARD_VECTOR : POOL_AVG_GLOBAL_FORWARD_TAIL;
            if (variant == POOL_AVG_GLOBAL_FORWARD_VECTOR && area >= 8192 && context->properties.vendorID == 0x10de && limits.maxComputeWorkGroupSize[0] >= 512 && limits.maxComputeWorkGroupInvocations >= 512)
            {
                static constexpr uint32_t large32[] =
#include "pool_plane_reduce_spv.inc"
                    ;
                static constexpr uint32_t large64[] =
#include "pool_plane_reduce_index64_spv.inc"
                    ;
                static constexpr vkdnn::ShaderBinary large[] = { large32, large64 };
                return dispatchBuffers(context, io, 3, large, push, sizeof(push), params.count, 1);
            }
            // Four planes per workgroup amortize the reduction barriers on medium windows.
            if (area <= 1024)
            {
                variant = variant == POOL_AVG_GLOBAL_FORWARD_VECTOR ? POOL_AVG_SHORT_FORWARD_VECTOR : POOL_AVG_SHORT_FORWARD_TAIL;
            }
            return dispatchBuffers(context, io, 3, poolBackwardWideSpirv, push, sizeof(push), area <= 1024 ? (params.count + 3) / 4 : params.count, 1, variant);
        }
    }
    if (params.op == COMPUTE_POOLING_FORWARD && params.mode != VKDNN_POOLING_MAX && params.ph == 0 && params.pw == 0 && params.kh == params.h && params.kw == params.w && params.h * params.w >= 64 && params.count <= context->properties.limits.maxComputeWorkGroupCount[0])
    {
        auto p = params;
        p.op = COMPUTE_POOLING_BACKWARD_WIDE;
        return dispatchBuffers(context, buffers, 2, forwardSpirv, &p, sizeof(p), p.count, 1);
    }
    if (params.op == COMPUTE_ACTIVATION_FORWARD) { groups = (params.count - 1u) / 256u + 1u; }
    if (params.op == COMPUTE_REVERSE_POOLING_UPSAMPLE) { groups = (params.count / 4 + 63) / 64; }
    if (params.op == COMPUTE_PERMUTE_GENERAL)
    {
        static constexpr uint32_t code32[] =
#include "layout_transpose_spv.inc"
            ;
        static constexpr uint32_t code64[] =
#include "layout_transpose_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary code[] = { code32, code64 };
        const auto& limits = context->properties.limits;
        auto p = params;
        // A cyclic rotation of three axes is a matrix transpose after
        // folding the two contiguous axes, in either direction.
        if (context->properties.vendorID == 0x1002 && p.beta == 0 && !p.sh
            && p.w > 1 && p.h > 1 && p.c > 1 && limits.maxComputeSharedMemorySize >= 8192)
        {
            uint32_t width = 0;
            if (p.sw == 1 && p.kw == p.c && p.kh == p.c * p.w) { width = p.h * p.w; }
            if (p.kh == 1 && p.sw == p.h && p.kw == p.c * p.h) { width = p.w; }
            if (width && p.count >= 262144)
            {
                const uint32_t height = p.count / width;
                const uint32_t channels = std::min(width, height);
                const uint32_t span = std::max(width, height);
                const uint32_t gx = (span + 63) / 64;
                if (channels < 16 && gx <= limits.maxComputeWorkGroupCount[0])
                {
                    // Fold the two contiguous axes into one plane for the channel packer.
                    p.w = width;
                    p.h = height;
                    p.outputC = channels;
                    const uint32_t route = width < height ? LAYOUT_ROUTE_CHANNEL_PACK : LAYOUT_ROUTE_CHANNEL_PLANAR;
                    return dispatchBuffers(context, buffers, 2, code, &p, sizeof(p), gx, 1, route, nullptr, static_cast<uint32_t>(p.outputC));
                }
            }
            if (width >= 16 && p.count / width >= 16 && p.count >= 262144
                && limits.maxComputeWorkGroupInvocations >= 256 && limits.maxComputeWorkGroupSize[0] >= 256)
            {
                const uint32_t height = p.count / width;
                uint32_t gx = (width + 31) / 32, gy = (height + 31) / 32;
                if (gx <= limits.maxComputeWorkGroupCount[0] && gy <= limits.maxComputeWorkGroupCount[1])
                {
                    static constexpr uint32_t tile32[] =
#include "layout_matrix_tile_spv.inc"
                        ;
                    static constexpr uint32_t tile64[] =
#include "layout_matrix_tile_index64_spv.inc"
                        ;
                    static constexpr vkdnn::ShaderBinary tile[] = { tile32, tile64 };
                    uint32_t push[] = { width, height, p.xOffset, p.yOffset };
                    return dispatchBuffers(context, buffers, 2, tile, push, sizeof(push), gx, gy);
                }
            }
        }
        bool wide = p.mode && p.beta == 0 && ((p.w | p.xOffset | p.yOffset) & 3u) == 0;
        p.mode = uint32_t(wide);
        uint32_t tiles = (p.count - 1) / (wide ? 256 : 64) + 1;
        uint32_t gx = std::min(tiles, limits.maxComputeWorkGroupCount[0]);
        uint32_t gy = (tiles - 1) / gx + 1;
        if (gy > limits.maxComputeWorkGroupCount[1] || limits.maxComputeSharedMemorySize < 8192) { return vkdnnErrorNotSupported; }
        return dispatchBuffers(context, buffers, 2, code, &p, sizeof(p), gx, gy);
    }
    if (context->preserveFloat32 && params.alpha == 1 && params.beta == 0 && (params.op == COMPUTE_BLOCK_LAYOUT || params.op == COMPUTE_PERMUTE_4D))
    {
        const auto& limits = context->properties.limits;
        static constexpr uint32_t layoutSpirv32[] =
#include "layout_transpose_spv.inc"
            ;
        static constexpr uint32_t layoutSpirv64[] =
#include "layout_transpose_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary layoutSpirv[] = { layoutSpirv32, layoutSpirv64 };
        auto p = params;
        const uint32_t plane = params.h * params.w;
        if (p.op == COMPUTE_BLOCK_LAYOUT && p.mode == VKDNN_SPACE_TO_DEPTH && p.kw == 2 && p.sh && ((p.ow | p.xOffset | p.yOffset) & 3u) == 0)
        {
            uint32_t tiles = (p.count / 4 - 1) / 64 + 1;
            uint32_t gx = std::min(tiles, limits.maxComputeWorkGroupCount[0]);
            uint32_t gy = (tiles - 1) / gx + 1;
            if (gy <= limits.maxComputeWorkGroupCount[1])
            {
                return dispatchBuffers(context, buffers, 2, layoutSpirv, &p, sizeof(p), gx, gy, LAYOUT_ROUTE_BLOCK);
            }
        }
        if (p.op == COMPUTE_BLOCK_LAYOUT && p.mode == VKDNN_SPACE_TO_DEPTH && p.kw == 8 && p.ow >= 16 && (p.count / 8 + 63) / 64 <= limits.maxComputeWorkGroupCount[0])
        {
            if (p.ow % 32 == 0 && p.sh != 0)
            {
                p.op = COMPUTE_PERMUTE_WIDE;
                return dispatchBuffers(context, buffers, 2, layoutSpirv, &p, sizeof(p), p.count / 512, 2);
            }
            p.op = COMPUTE_PERMUTE_VECTOR;
            return dispatchBuffers(context, buffers, 2, layoutSpirv, &p, sizeof(p), (p.count / 8 + 63) / 64, 1);
        }
        // Thin matrix transposes waste most of a square tile. Assign a lane
        // to each spatial position and move all its channels together.
        if (p.op == COMPUTE_PERMUTE_4D && p.kw == p.h && p.kh == 1 && p.sw == plane && p.sh == plane * p.c && std::min(p.w, p.h) >= 2 && std::min(p.w, p.h) <= 8 && std::max(p.w, p.h) >= 64)
        {
            const auto gx = (std::max(p.w, p.h) - 1) / 64 + 1, gy = p.count / plane;
            if (gx <= limits.maxComputeWorkGroupCount[0] && gy <= limits.maxComputeWorkGroupCount[1])
            {
                p.outputC = std::min(p.w, p.h);
                const uint32_t route = p.w < p.h ? LAYOUT_ROUTE_CHANNEL_PACK : LAYOUT_ROUTE_CHANNEL_PLANAR;
                return dispatchBuffers(context, buffers, 2, layoutSpirv, &p, sizeof(p), gx, gy, route, nullptr, static_cast<uint32_t>(p.outputC));
            }
        }
        if (p.op == COMPUTE_PERMUTE_4D && p.kw == p.h && p.kh == 1 && p.sw == plane && p.sh == plane * p.c && limits.maxComputeSharedMemorySize >= 8192)
        {
            uint32_t tilesX = (p.w - 1) / 32 + 1, tilesY = (p.h - 1) / 32 + 1;
            uint64_t tiles = uint64_t(p.count / plane) * tilesX * tilesY;
            if (tiles <= limits.maxComputeWorkGroupCount[0])
            {
                p.op = COMPUTE_PERMUTE_SPATIAL;
                p.ow = tilesX;
                p.oh = tilesY;
                return dispatchBuffers(context, buffers, 2, layoutSpirv, &p, sizeof(p), uint32_t(tiles), 1);
            }
        }
        // Map one workgroup to a contiguous row when the row has a scalar tail.
        // Process two strips of a channel pair. Specialize the contiguous span for indexing.
        if (p.op == COMPUTE_PERMUTE_4D && p.kw == 1 && p.w >= 32 && p.w <= 256 && p.sh != 0 && p.w % 4 != 0 && (p.h == 2 || p.c == 2) && p.kh == p.w * p.c && p.sw == p.w && p.sh == plane * p.c)
        {
            const uint32_t gx = (p.sh / 2 - 1) / 128 + 1, gy = p.count / p.sh;
            if (gx <= limits.maxComputeWorkGroupCount[0] && gy <= limits.maxComputeWorkGroupCount[1])
            {
                p.outputC = p.w;
                return dispatchBuffers(context, buffers, 2, layoutSpirv, &p, sizeof(p), gx, gy, LAYOUT_ROUTE_PAIR, nullptr, static_cast<uint32_t>(p.outputC));
            }
        }
        if (p.op == COMPUTE_PERMUTE_4D && p.kw == 1 && p.w >= 64 && p.w <= 512 && p.w % 4 != 0 && p.count % p.w == 0)
        {
            const uint32_t rows = p.count / p.w;
            const uint32_t gx = std::min(rows, limits.maxComputeWorkGroupCount[0]);
            const uint32_t gy = (rows - 1) / gx + 1;
            if (gy <= limits.maxComputeWorkGroupCount[1])
            {
                p.op = COMPUTE_PERMUTE_TAIL;
                return dispatchBuffers(context, buffers, 2, layoutSpirv, &p, sizeof(p), gx, gy);
            }
        }
        if (p.op == COMPUTE_PERMUTE_4D && p.kw == 1 && ((p.w | p.xOffset | p.yOffset) & 3u) == 0 && (p.count / 4 + 63) / 64 <= limits.maxComputeWorkGroupCount[0])
        {
            p.op = COMPUTE_ELEMENTWISE_VECTOR;
            return dispatchBuffers(context, buffers, 2, layoutSpirv, &p, sizeof(p), (p.count / 4 + 63) / 64, 1);
        }
        if (p.op == COMPUTE_PERMUTE_4D && p.kw == 1 && p.w % 4 == 0 && (p.count / 4 + 63) / 64 <= limits.maxComputeWorkGroupCount[0])
        {
            p.op = COMPUTE_PERMUTE_VECTOR_ALIGNED;
            return dispatchBuffers(context, buffers, 2, layoutSpirv, &p, sizeof(p), (p.count / 4 + 63) / 64, 1);
        }
        if (p.op == COMPUTE_PERMUTE_4D && p.sh == plane * p.c)
        {
            uint32_t columns = 0;
            if (p.kw == p.h * p.c && p.kh == 1 && p.sw == p.h)
            {
                columns = p.w;
            }
            if (p.kw == p.c && p.kh == p.w * p.c && p.sw == 1)
            {
                columns = plane;
            }
            if (columns > 0 && columns % 32 == 0 && (p.sh / columns) % 32 == 0 && p.count / 1024 <= limits.maxComputeWorkGroupCount[0] && limits.maxComputeSharedMemorySize >= 8192)
            {
                p.op = COMPUTE_PERMUTE_ROWS;
                p.w = columns;
                p.h = p.sh / columns;
                return dispatchBuffers(context, buffers, 2, layoutSpirv, &p, sizeof(p), p.count / 1024, 1);
            }
        }
    }
    if (params.op == COMPUTE_BLOCK_LAYOUT && params.mode == VKDNN_SPACE_TO_DEPTH && params.kw == 2 && !params.sh && params.alpha == 1 && params.beta == 0 && ((params.w | params.xOffset) & 3u) == 0 && params.yOffset % 2 == 0 && deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Nvidia)
    {
        uint32_t count = (params.count - 1) / 512 + 1;
        uint32_t grid = std::min(count, context->properties.limits.maxComputeWorkGroupCount[0]);
        return dispatchBuffers(context, buffers, 2, forwardSpirv, &params, sizeof(params), grid, (count - 1) / grid + 1, POWER_VECTOR_PAIR);
    }
    if (params.op == COMPUTE_BLOCK_LAYOUT && params.mode == VKDNN_SPACE_TO_DEPTH && params.kw == 2 && (params.count / 4 + 63) / 64 <= context->properties.limits.maxComputeWorkGroupCount[0])
    {
        auto p = params;
        p.op = COMPUTE_POOLING_FORWARD_PAIR;
        return dispatchBuffers(context, buffers, 2, forwardSpirv, &p, sizeof(p), (params.count / 4 + 63) / 64, 1);
    }
    if ((params.op == COMPUTE_ACTIVATION_FORWARD || (params.op >= COMPUTE_REVERSE_POOLING_FORWARD && params.op <= COMPUTE_POWER)) && groups > context->properties.limits.maxComputeWorkGroupCount[0])
    {
        auto limit = context->properties.limits.maxComputeWorkGroupCount[0];
        groupsY = (groups - 1) / limit + 1;
        groups = limit;
    }
    if (params.op == COMPUTE_POWER && deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Nvidia && ((params.count | params.xOffset | params.yOffset) & 3u) == 0)
    {
        const uint32_t count = (params.count - 1) / 256 + 1;
        const uint32_t grid = std::min(count, context->properties.limits.maxComputeWorkGroupCount[0]);
        return dispatchBuffers(context, buffers, 2, forwardSpirv, &params, sizeof(params), grid, (count - 1) / grid + 1, POWER_VECTOR_ALIGNED);
    }
    // Copy and scale contiguous tensors, including partial final vectors.
    if (params.op == COMPUTE_ELEMENTWISE && params.alpha != 0 && params.beta == 0 && params.c == params.outputC && params.h == params.oh && params.w == params.ow && uint64_t(params.n) * params.c * params.h * params.w == params.count && context->preserveFloat32 && context->properties.limits.maxComputeWorkGroupSize[0] >= 128 && context->properties.limits.maxComputeWorkGroupInvocations >= 128)
    {
        const uint32_t count = (params.count - 1) / 512 + 1;
        const uint32_t grid = std::min(count, context->properties.limits.maxComputeWorkGroupCount[0]);
        uint32_t push[] = { params.count, 0, 0, params.xOffset, 0, params.yOffset, 0, 0 };
        std::memcpy(push + 7, &params.alpha, sizeof(float));
        vkdnnMemory_t io[] = { x, x, y };
        return dispatchBuffers(context, io, 3, channelElementwiseSpirv, push, sizeof(push), grid, (count - 1) / grid + 1, ((params.count | params.xOffset | params.yOffset) & 3u) == 0 ? CHANNEL_SCALE_VECTOR : CHANNEL_SCALE);
    }
    if (params.op == COMPUTE_ELEMENTWISE && params.alpha != 0 && (params.beta != 0 || params.alpha == 1) && params.c == params.outputC && params.h == params.oh && params.w == params.ow && uint64_t(params.n) * params.c * params.h * params.w == params.count && params.count % 512 == 0 && params.count / 512 <= context->properties.limits.maxComputeWorkGroupCount[0])
    {
        auto p = params;
        p.op = params.beta == 0 ? 22 : 23;
        return dispatchBuffers(context, buffers, 2, forwardSpirv, &p, sizeof(p), params.count / 512, 1);
    }
    if (params.op == COMPUTE_ELEMENTWISE && params.alpha == 1 && params.beta == 1 && params.n == 1 && params.c == params.outputC && params.h == 1 && params.w == 1 && (params.oh * params.ow) % 256 == 0 && params.count / 256 <= context->properties.limits.maxComputeWorkGroupCount[0])
    {
        auto run = [&](bool specialized, vkdnnMemory_t out, size_t offset)
        {
            auto p = params;
            p.yOffset = uint32_t(offset);
            if (specialized) { p.op = COMPUTE_SOFTMAX_BACKWARD; }
            vkdnnMemory_t args[] = { x, out };
            return dispatchBuffers(context, args, 2, forwardSpirv, &p, sizeof(p), specialized ? params.count / 256 : groups, 1);
        };
        if (groups > context->properties.limits.maxComputeWorkGroupCount[0]) { return run(true, y, params.yOffset); }
        return measuredRoute(context, { MEASURED_ROUTE_SOFTMAX_BACKWARD, params.count, params.c, params.oh, params.ow, uint32_t(context->asynchronous) }, y, params.yOffset, size_t(params.count) * 4, true, run, 2, 32, true, 1);
    }
    if (params.op == COMPUTE_SOFTMAX_FORWARD || params.op == COMPUTE_SOFTMAX_LOG_FORWARD)
    {
        uint32_t spatial = params.h * params.w;
        const bool channelMode = params.mode == VKDNN_SOFTMAX_MODE_CHANNEL && spatial > 1;
        const uint32_t length = channelMode ? params.c : params.c * spatial;
        if (useSoftmaxStrips(context, params.count, length, channelMode, params.alpha))
        {
            vkdnnMemory_t io[] = { x, x, y };
            return dispatchSoftmaxStrips(context, io, true, params.op == COMPUTE_SOFTMAX_LOG_FORWARD, params.count, length,
                channelMode ? spatial : 1u, params.xOffset, 0, params.yOffset, params.alpha, params.beta);
        }
        // One invocation per spatial position keeps adjacent reads contiguous in NCHW.
        if (params.mode == VKDNN_SOFTMAX_MODE_CHANNEL && spatial >= 256 && params.c <= 32 && params.alpha == 1 && params.beta == 0)
        {
            ComputeParams channel = params;
            channel.op = params.op == COMPUTE_SOFTMAX_FORWARD ? COMPUTE_SOFTMAX_CHANNEL_FORWARD : COMPUTE_SOFTMAX_CHANNEL_LOG;
            uint32_t tiles = (params.count - 1) / 64 + 1;
            uint32_t gridX = std::min(tiles, context->properties.limits.maxComputeWorkGroupCount[0]);
            return dispatchBuffers(context, buffers, 2, forwardSpirv, &channel, sizeof(channel), gridX, (tiles - 1) / gridX + 1);
        }
        if (!channelMode && params.alpha != 0 && (params.nan == VKDNN_SOFTMAX_ACCURATE || vendor == DeviceVendor::Nvidia))
        {
            uint32_t width = params.c * spatial;
            if (params.nan == VKDNN_SOFTMAX_ACCURATE && useSoftmaxLongRow(context, params.count, width, params.alpha, params.beta))
            {
                uint32_t push[] = { width, params.xOffset, 0, params.yOffset, 0 };
                vkdnnMemory_t io[] = { x, x, y };
                return dispatchBuffers(context, io, 3, softmaxLongRowSpirv, push, sizeof(push), params.count, 1);
            }
            if (useSoftmaxSubgroup(context, params.count, width, params.xOffset | params.yOffset))
            {
                return dispatchSoftmaxSubgroup(context, buffers, false, params.nan == VKDNN_SOFTMAX_LOG, params.count, width, params.xOffset, 0, params.yOffset, params.alpha, params.beta);
            }
        }
        const auto& properties = context->properties;
        groups = params.count;
        uint32_t limit = properties.limits.maxComputeWorkGroupCount[0];
        if (groups > limit)
        {
            groupsY = (groups - 1u) / limit + 1u;
            groups = limit;
        }
    }
    return dispatchBuffers(context, buffers, 2, forwardSpirv, &params, sizeof(params), groups, groupsY);
}

static bool pointPanelGeometry(const ConvolutionParams& p)
{
    return p.op <= uint32_t(ConvolutionOperation::BackwardData) && p.groups == 1 && p.kh == 1 && p.kw == 1 && p.sh == 1 && p.sw == 1
        && p.ph == 0 && p.pw == 0 && p.h == p.oh && p.w == p.ow;
}

static bool pointPanelGrid(ContextHandle context, const ConvolutionParams& p, uint32_t& groupsX, uint32_t& groupsY)
{
    if (!pointPanelGeometry(p)) { return false; }
    const bool dx = p.op == uint32_t(ConvolutionOperation::BackwardData);
    const uint32_t reduction = dx ? p.k : p.c, outputs = dx ? p.c : p.k;
    const uint64_t area = uint64_t(p.h) * p.w;
    const auto& limits = context->properties.limits;
    const uint32_t panelReduction = dx ? std::min(reduction, 128u) : reduction;
    if (!area || !reduction || !outputs || !p.n || area > UINT32_MAX - 63 || outputs > UINT32_MAX - 15
        || !context->preserveFloat32 || uint64_t(panelReduction) * (64 + 16) * sizeof(float) > limits.maxComputeSharedMemorySize
        || limits.maxComputeWorkGroupSize[0] < 128 || limits.maxComputeWorkGroupInvocations < 128)
    {
        return false;
    }
    const uint64_t groups = ((area + 63) / 64) * ((uint64_t(outputs) + 15) / 16) * p.n;
    groupsX = uint32_t(std::min(groups, uint64_t(limits.maxComputeWorkGroupCount[0])));
    const uint64_t rows = (groups - 1) / groupsX + 1;
    if (rows > limits.maxComputeWorkGroupCount[1] || groupsX * rows > UINT32_MAX) { return false; }
    groupsY = uint32_t(rows);
    return true;
}

static bool pointBatchResources(ContextHandle context)
{
    const auto& limits = context->properties.limits;
    return context->preserveFloat32 && limits.maxComputeSharedMemorySize >= 8320 && limits.maxComputeWorkGroupInvocations >= 256
        && limits.maxComputeWorkGroupSize[0] >= 16 && limits.maxComputeWorkGroupSize[1] >= 16;
}

static bool pointBatchGrid(ContextHandle context, const ConvolutionParams& p, uint32_t& groupsX, uint32_t& groupsY)
{
    if (!pointPanelGeometry(p) || !pointBatchResources(context)) { return false; }
    const uint64_t area = uint64_t(p.h) * p.w;
    const bool dx = p.op == uint32_t(ConvolutionOperation::BackwardData);
    const uint32_t reduction = dx ? p.k : p.c, outputs = dx ? p.c : p.k;
    if (!area || area % 128 || !p.n || !outputs || !reduction || area > UINT32_MAX || outputs > UINT32_MAX - 31 || reduction > UINT32_MAX - 7) { return false; }
    // The historical dx variant targeted long spatial planes, not short dispatches already served by batched GEMM.
    if (dx && (area < 2048 || p.n < 2 || p.c < 32 || p.k < 32)) { return false; }
    const uint64_t gy = ((uint64_t(outputs) + 31) / 32) * p.n;
    const auto& limits = context->properties.limits;
    if (area / 128 > limits.maxComputeWorkGroupCount[0] || gy > limits.maxComputeWorkGroupCount[1]) { return false; }
    groupsX = uint32_t(area / 128);
    groupsY = uint32_t(gy);
    return true;
}

static uint32_t pointFilterBlock(const ConvolutionParams& p)
{
    return p.groups > 1 && p.fc >= 64 && p.k / p.groups >= 64 ? 64 : 32;
}

static uint32_t pointFilterParts(ContextHandle context, const ConvolutionParams& p)
{
    // Increase parallelism when few channel tiles share a long reduction.
    if (p.groups == 1 && p.count <= 8192 && deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Nvidia)
    {
        const uint64_t extent = uint64_t(p.n) * p.oh * p.ow;
        for (uint32_t parts = 512; parts > 32; parts /= 2)
        {
            if (extent >= parts * 512 && extent % (parts * 32) == 0) { return parts; }
        }
    }
    return p.groups > 1 && pointFilterBlock(p) == 32 && p.count < 16384 && uint64_t(p.n) * p.oh * p.ow >= 16384 ? 256 : 32;
}

static uint32_t pointFilterMergeGroups(ContextHandle context, const ConvolutionParams& p)
{
    if (pointFilterBlock(p) == 64) { return (p.count - 1) / 64 + 1; }
    return p.groups > 1 && pointFilterParts(context, p) == 32 ? (p.count - 1) / 4 + 1 : p.count;
}

static bool pointBatchFilterGrid(ContextHandle context, const ConvolutionParams& p, uint32_t& gx, uint32_t& gy, uint64_t& bytes, uint32_t& finalRows)
{
    const uint64_t area = uint64_t(p.oh) * p.ow, extent = uint64_t(p.n) * area;

    if (!pointBatchResources(context) || !p.c || !p.k || !p.n || !p.count || !p.groups || !p.fc || p.kh != 1 || p.kw != 1 || p.sh != 1 || p.sw != 1 || p.ph != 0 || p.pw != 0
        || p.h != p.oh || p.w != p.ow || !area || area > UINT32_MAX - 31 || extent > UINT32_MAX
        || (p.groups == 1 && (area % 32 || extent < pointFilterParts(context, p) * 512 || extent % (pointFilterParts(context, p) * 32)))
        || (p.groups > 1 && (p.fc < 8 || p.k / p.groups < 8 || extent < 1024)))
    {
        return false;
    }
    const auto& limits = context->properties.limits;
    const uint32_t block = pointFilterBlock(p);
    const uint64_t tilesX = (uint64_t(p.fc) + block - 1) / block, tilesY = ((uint64_t(p.k / p.groups) + block - 1) / block) * p.groups * pointFilterParts(context, p);
    const uint64_t elements = uint64_t(p.count) * pointFilterParts(context, p);
    bytes = elements * sizeof(float);
    const uint32_t maxX = limits.maxComputeWorkGroupCount[0];
    const uint32_t mergeGroups = pointFilterMergeGroups(context, p);
    finalRows = (mergeGroups - 1) / maxX + 1;
    if (tilesX > maxX || tilesY > limits.maxComputeWorkGroupCount[1] || finalRows > limits.maxComputeWorkGroupCount[1]
        || elements > UINT32_MAX || bytes > limits.maxStorageBufferRange)
    {
        return false;
    }
    gx = uint32_t(tilesX);
    gy = uint32_t(tilesY);
    return true;
}

static vkdnnError_t convolutionPointBatchFilter(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t dy, vkdnnMemory_t dst, const ConvolutionParams& p)
{
    uint32_t gx, gy, finalRows;
    uint64_t bytes;
    if (!pointBatchFilterGrid(context, p, gx, gy, bytes, finalRows)) { return vkdnnErrorNotSupported; }
    if (auto error = reservePartial(context, bytes); error != vkdnnSuccess) { return error; }
    const uint32_t inputs[] = { p.oh * p.ow, p.c, p.k, p.n, pointFilterParts(context, p), p.aOffset, p.bOffset, p.groups, pointFilterBlock(p) };
    vkdnnMemory_t partial[] = { x, dy, context->convolutionPartial };
    const auto status = dispatchBuffers(context, partial, 3, convolutionPointBatchFilterSpirv,
        inputs, sizeof(inputs), gx, gy);
    if (status != vkdnnSuccess) { return status; }
    auto merge = p;
    merge.op = p.groups > 1 && pointFilterParts(context, p) == 32 ? CONV_OP_MERGE_COMPACT : CONV_OP_REDUCE;
    merge.nan = pointFilterParts(context, p);
    merge.aOffset = 0;
    vkdnnMemory_t outputs[] = { context->convolutionPartial, dy, dst };
    // Wide tiles write partition-major partials. Narrow tiles keep each weight's splits together.
    const auto* code = pointFilterBlock(p) == 64 ? convolutionDwStridePackedMergeSpirv : convolutionSpirv;
    return dispatchBuffers(context, outputs, 3, code, &merge, sizeof(merge), std::min(pointFilterMergeGroups(context, p), context->properties.limits.maxComputeWorkGroupCount[0]), finalRows);
}

vkdnnError_t vkdnn::checkPointPanel(ContextHandle context, const ConvolutionParams& p)
{
    uint32_t groupsX, groupsY;
    if (p.nan == CONV_ALGO_POINT_BATCH) { return pointBatchGrid(context, p, groupsX, groupsY) ? vkdnnSuccess : vkdnnErrorNotSupported; }
    if (p.nan == CONV_ALGO_POINT_BATCH_FILTER)
    {
        uint64_t bytes;
        uint32_t rows;
        return pointBatchFilterGrid(context, p, groupsX, groupsY, bytes, rows) ? vkdnnSuccess : vkdnnErrorNotSupported;
    }
    return pointPanelGrid(context, p, groupsX, groupsY) ? vkdnnSuccess : vkdnnErrorNotSupported;
}

static vkdnnError_t convolutionDwStrideDirectWide(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y,
    const ConvolutionParams& p, bool& selected)
{
    const bool point = p.kh == 1 && p.kw == 1 && !p.ph && !p.pw && p.c % 64 == 0 && p.k % 64 == 0 && uint64_t(p.n) * p.oh * p.ow >= 4096;
    if (p.groups != 1 || (!point && (p.kh != 3 || p.kw != 3)) || p.sh != 2 || p.sw != 2 || p.dh != 1 || p.dw != 1
        || p.c < 32 || p.k < 32 || p.fc != p.c || !p.n || !p.h || !p.w || !p.oh || !p.ow || !p.count
        || std::max({ p.h, p.w, p.oh, p.ow, p.ph, p.pw }) > INT32_MAX / 2 || !context->preserveFloat32)
    {
        return vkdnnErrorNotSupported;
    }
    const auto& limits = context->properties.limits;
    constexpr uint32_t channelTile = 64, sharedBytes = 16384;
    if (limits.maxComputeWorkGroupInvocations < 128 || limits.maxComputeWorkGroupSize[0] < 128 || limits.maxComputeSharedMemorySize < sharedBytes)
    {
        return vkdnnErrorNotSupported;
    }
    const uint64_t inputArea = uint64_t(p.h) * p.w, gradArea = uint64_t(p.oh) * p.ow;
    if (inputArea > UINT32_MAX || gradArea > UINT32_MAX - 15 || uint64_t(p.n) * gradArea > UINT32_MAX - 15
        || uint64_t(p.n) * inputArea > UINT32_MAX / p.c || uint64_t(p.n) * gradArea > UINT32_MAX / p.k)
    {
        return vkdnnErrorNotSupported;
    }
    const uint64_t tiles = ((uint64_t(p.c) + channelTile - 1) / channelTile) * ((uint64_t(p.k) + 63) / 64) * (point ? 1 : 9);
    const uint64_t reduction = uint64_t(p.n) * gradArea;
    // Reduce adjacent taps together when the number of independent channel
    // tiles is small. Each extra partition requires a full filter in scratch.
    const bool useChannelVector = tiles < 64 && reduction >= 4096 && p.c % channelTile == 0 && p.k % channelTile == 0
        && limits.maxComputeWorkGroupInvocations >= 256 && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeSharedMemorySize >= 17024;
    // A partial output tile needs complete input tiles for the transposed merge.
    const bool vectorTile = ((p.c % 32 == 0 && p.k % 64 == 0) || (p.c % 64 == 0 && p.k >= 64 && !point)) && limits.maxComputeSharedMemorySize >= 17408;
    if (point && !vectorTile) { return vkdnnErrorNotSupported; }
    uint32_t parts = 8;
    if (tiles < 64 && reduction >= 4096) { parts = vectorTile ? 32 : 16; }
    if (point) { parts = 32; }
    else if (context->properties.vendorID == 0x10de && vectorTile && tiles >= 320 && reduction <= 4096) { parts = 4; }
    // Avoid a large partial tensor when the reduction is short.
    if (uint64_t(p.count) * parts * sizeof(float) > 256ull * 1024 * 1024) { return vkdnnErrorNotSupported; }
    const bool shortStride = p.c % 32 == 0 && p.k % 32 == 0 && p.ow % 8 == 0 && reduction <= 16 * 128 && reduction % (16 * 16) == 0;
    if (!shortStride && p.count >= 65536 && (reduction + 255) / 256 < parts && (!vectorTile || reduction < 512)) { return vkdnnErrorNotSupported; }
    const uint64_t partialGroups = tiles * parts, finalGroups = (uint64_t(p.count) + 63) / 64;
    const uint64_t elements = uint64_t(p.count) * parts;
    const uint32_t limit = limits.maxComputeWorkGroupCount[0];
    auto shapeFits = [&](uint64_t groups, uint32_t invocations)
    {
        const uint64_t rows = (groups - 1) / limit + 1;
        return rows <= limits.maxComputeWorkGroupCount[1] && rows * std::min(groups, uint64_t(limit)) <= UINT32_MAX / invocations;
    };
    if (elements > UINT32_MAX || elements * sizeof(float) > limits.maxStorageBufferRange
        || !shapeFits(partialGroups, 1) || !shapeFits(finalGroups, 64))
    {
        return vkdnnErrorNotSupported;
    }
    const size_t bytes = size_t(elements) * sizeof(float);
    if (context->convolutionPartial && context->convolutionPartial->size >= bytes
        && context->convolutionPartial->size > limits.maxStorageBufferRange)
    {
        return vkdnnErrorNotSupported;
    }
    selected = true;
    if (auto error = reservePartial(context, bytes); error != vkdnnSuccess) { return error; }
    auto stage = p;
    stage.cOffset = parts;
    vkdnnMemory_t scratch = context->convolutionPartial;
    vkdnnMemory_t stageBuffers[] = { x, w, scratch, scratch };
    auto dispatchStage = [&](uint64_t groups, const vkdnn::ShaderBinary* code, uint32_t bindings = 3)
    {
        return dispatchBuffers(context, stageBuffers, bindings, code, &stage, sizeof(stage),
            uint32_t(std::min(groups, uint64_t(limit))), uint32_t((groups - 1) / limit + 1), code == convolutionDwStrideTransposeMergeSpirv ? parts : 0);
    };
    stage.op = uint32_t(CONV_OP_FUSED_PAIR);
    const auto* code = useChannelVector ? convolutionDwStrideChannelVectorSpirv : convolutionDwStrideDirectWideSpirv;
    // Each vector holds four adjacent channels. A half tile omits the upper stores.
    if (vectorTile)
    {
        code = convolutionDwStrideVectorPartialSpirv;
    }
    auto status = dispatchStage(partialGroups, code);
    if (status != vkdnnSuccess) { return status; }
    stage = p;
    stage.op = uint32_t(CONV_OP_FUSED);
    stage.nan = parts;
    stageBuffers[0] = scratch;
    stageBuffers[2] = y;
    if (point) { return dispatchStage(finalGroups, convolutionDwStridePackedMergeSpirv); }
    if (vectorTile && parts > 8) { return dispatchStage(finalGroups, convolutionDwStrideTapMergeSpirv); }
    if (vectorTile) { return dispatchStage(finalGroups / 9, convolutionDwStrideTransposeMergeSpirv); }
    if (useChannelVector) { return dispatchStage(finalGroups, convolutionDwStrideTapMergeSpirv); }
    return dispatchStage(finalGroups, convolutionDwStridePackedMergeSpirv);
}

// Rebuild the panel on every call because the filter may have changed. A null panel selects direct loads.
static vkdnnError_t packStrideWeights(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, const ConvolutionParams& params, uint32_t offset, vkdnnMemory_t& panel)
{
    auto stage = params;
    stage.aOffset = offset;
    const auto& limits = context->properties.limits;
    const uint64_t pairs = uint64_t(params.c) * params.k;
    const uint64_t packedBytes = pairs * 9 * sizeof(float);
    auto& scratch = context->convolutionPartial;
    if (!scratch || scratch->size < packedBytes)
    {
        vkdnnMemory_t replacement = nullptr;
        auto status = allocateMemory(context, &replacement, size_t(packedBytes));
        if (status == vkdnnSuccess)
        {
            if (scratch)
            {
                status = freeMemory(context, scratch);
                if (status != vkdnnSuccess)
                {
                    freeMemory(context, replacement);
                    return status;
                }
            }
            scratch = replacement;
        }
        else if (status != vkdnnErrorMemoryAllocation) { return status; }
    }
    if (scratch && scratch->size >= packedBytes && scratch->size <= limits.maxStorageBufferRange)
    {
        vkdnnMemory_t packing[] = { x, w, scratch };
        stage.op = uint32_t(CONV_OP_FUSED_LONG);
        auto status = dispatchBuffers(context, packing, 3, convolutionDxStrideWeightPanelSpirv, &stage, sizeof(stage), uint32_t(pairs / 128), 1);
        if (status != vkdnnSuccess) { return status; }

        panel = scratch;
    }
    return vkdnnSuccess;
}

// DIRECT and GATHER use the same private panels during Find and execution.
// Unsupported geometry or insufficient scratch leaves the original route available.
// Stride two allows two adjacent input samples to be read together.
// Keep arbitrary strides and offsets on the general spatial panel.
static vkdnnError_t stridePair(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& params)
{
    const auto& limits = context->properties.limits;
    const bool halo = params.kh == 4 && params.ph == 1 && params.pw == 1;
    const bool pair = params.kh == 2 && params.ph == 0 && params.pw == 0;
    const uint64_t area = uint64_t(params.oh) * params.ow;
    if ((!halo && !pair) || params.kh != params.kw || params.sh != 2 || params.sw != 2 || params.dh != 1 || params.dw != 1 || params.groups != 1 || params.mode != VKDNN_CROSS_CORRELATION || params.fc != params.c || params.h != 2ull * params.oh || params.w != 2ull * params.ow || params.n > 32 || area < 512 || area > 262144 || params.c > 1024 || params.k > 2048 || x == y || w == y
        || !context->preserveFloat32 || limits.maxComputeWorkGroupInvocations < 128 || limits.maxComputeWorkGroupSize[0] < 128 || limits.maxComputeSharedMemorySize < 16896 || x->size > limits.maxStorageBufferRange || w->size > limits.maxStorageBufferRange || y->size > limits.maxStorageBufferRange)
    {
        return vkdnnErrorNotSupported;
    }
    if (halo && (params.c < 16 || params.c % 4 || params.k < 32 || params.k % 4 || params.ow % 4))
    {
        return vkdnnErrorNotSupported;
    }
    if (pair && (params.c < 64 || params.c % 16 || params.k < 64 || params.k % 64))
    {
        return vkdnnErrorNotSupported;
    }
    auto stage = params;
    const uint32_t offsets = params.aOffset | params.bOffset | params.cOffset;
    if (params.op < uint32_t(ConvolutionOperation::BackwardFilter))
    {
        const bool back = params.op == uint32_t(ConvolutionOperation::BackwardData);
        const uint32_t columns = back ? params.c * 4 : params.k;
        const uint32_t groups = params.n * ((columns + 63) / 64);
        if ((halo && back) || params.ow % 4 || area % 64 || offsets % 4 || area / 64 > limits.maxComputeWorkGroupCount[0] || groups > limits.maxComputeWorkGroupCount[1])
        {
            return vkdnnErrorNotSupported;
        }
        static constexpr uint32_t code32[] =
#include "stride_pair_image_spv.inc"
            ;
        static constexpr uint32_t code64[] =
#include "stride_pair_image_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary code[] = { code32, code64 };
        vkdnnMemory_t io[] = { x, w, y };
        uint32_t path = halo ? STRIDE_PAIR_IMAGE_HALO : STRIDE_PAIR_IMAGE_BASE;
        if (back)
        {
            path = STRIDE_PAIR_IMAGE_BACKWARD;
            std::swap(io[0], io[1]);
            std::swap(stage.aOffset, stage.bOffset);
        }
        return dispatchBuffers(context, io, 3, code, &stage, sizeof(stage), uint32_t(area / 64), groups, path);
    }
    const uint32_t rows = halo ? params.c / 4 : params.c / 16;
    const uint32_t cols = (params.k + 63) / 64;
    const uint32_t samples = uint32_t(area * params.n);
    const bool tail = params.ow % 4 || samples % 32 || offsets % 4;
    if (samples < 4096 || (tail && (halo || params.aOffset % 2)) || params.count % 64 || params.count / 64 > limits.maxComputeWorkGroupCount[0])
    {
        return vkdnnErrorNotSupported;
    }
    uint32_t parts = std::max(1u, 4096 / (rows * cols));
    if (halo)
    {
        parts = 384;
    }
    if (tail)
    {
        parts = 128;
    }
    parts = std::min(parts, samples / 64);
    uint64_t bytes = uint64_t(params.count) * parts * 4;
    if (rows > limits.maxComputeWorkGroupCount[0] || cols * parts > limits.maxComputeWorkGroupCount[1] || bytes > limits.maxStorageBufferRange || (context->convolutionPartial && context->convolutionPartial->size > limits.maxStorageBufferRange))
    {
        return vkdnnErrorNotSupported;
    }
    auto& scratch = context->convolutionPartial;
    if (auto error = reservePartial(context, bytes); error != vkdnnSuccess) { return error; }
    static constexpr uint32_t product32[] =
#include "stride_pair_filter_spv.inc"
        ;
    static constexpr uint32_t product64[] =
#include "stride_pair_filter_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary product[] = { product32, product64 };
    static constexpr uint32_t remainder32[] =
#include "stride_pair_tail_spv.inc"
        ;
    static constexpr uint32_t remainder64[] =
#include "stride_pair_tail_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary remainder[] = { remainder32, remainder64 };
    stage.mode = parts;
    stage.fc = 0;
    vkdnnMemory_t io[] = { x, w, scratch, scratch };
    auto status = dispatchBuffers(context, io, tail ? 3 : 4, tail ? remainder : product, &stage, sizeof(stage), rows, cols * parts,
        halo ? STRIDE_PAIR_FILTER_HALO : STRIDE_PAIR_FILTER_BASE);
    if (status != vkdnnSuccess)
    {
        return status;
    }
    if (halo)
    {
        io[2] = y;
        return dispatchBuffers(context, io, 4, product, &stage, sizeof(stage), (params.count / 4 + 127) / 128, 1, STRIDE_PAIR_FILTER_TAIL);
    }
    vkdnnMemory_t merge[] = { scratch, scratch, y };
    return dispatchBuffers(context, merge, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), params.count / 64, 1, PATCH_MERGE_PARTIALS);
}
static vkdnnError_t convolutionSpatialPanel(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& params)
{
    const bool directForward = params.op == uint32_t(ConvolutionOperation::Forward) && params.nan <= uint32_t(CONV_ALGO_FORWARD_LOCAL);
    const bool gatherBackward = (params.op == uint32_t(ConvolutionOperation::BackwardData) || params.op == uint32_t(ConvolutionOperation::BackwardFilter)) && (params.nan == uint32_t(CONV_ALGO_DIRECT) || params.nan == uint32_t(CONV_ALGO_GATHER));
    if ((directForward || gatherBackward) && params.alpha != 0 && params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION && params.c == params.fc && context->preserveFloat32)
    {
        const auto& limits = context->properties.limits;
        const bool dilated = params.kh == 3 && params.kw == 3 && params.sh == 1 && params.sw == 1 && params.dh > 1 && params.dw > 1 && params.dh < params.h && params.dw < params.w && params.ph == params.dh && params.pw == params.dw && params.h == params.oh && params.w == params.ow && params.c >= 64 && params.k >= 64;
        const bool nonOverlapping = params.kh == 2 && params.kw == 2 && params.dh == 1 && params.dw == 1 && params.ph == 0 && params.pw == 0 && params.sh == 2 && params.sw == 2 && params.h == params.oh * uint64_t(2) && params.w == params.ow * uint64_t(2) && params.c >= 64 && params.k >= 64;
        const bool sameFivePanel = !directForward && params.kh == 5 && params.kw == 5 && params.dh == 1 && params.dw == 1 && params.sh == 1 && params.sw == 1 && params.ph == 2 && params.pw == 2 && params.h > 2 && params.w > 2 && params.c >= 64 && params.k >= 64;
        // Pointwise planes with a partial spatial tile cannot use the aligned batch route.
        const bool unalignedPoint = params.kh == 1 && params.kw == 1 && params.ph == 0 && params.pw == 0 && params.sh == 1 && params.sw == 1 && params.c >= 96 && params.k >= 96 && (!directForward || params.c >= 128) && (params.h * uint64_t(params.w)) % 32 != 0 && (params.op != uint32_t(ConvolutionOperation::BackwardData) || params.h * uint64_t(params.w) >= 1024);
        const bool rgbFilter = params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.c == 3 && params.k >= 32 && params.kh == params.kw && (params.kh == 4 || params.kh == 7) && params.sh == 2 && params.sw == 2 && params.dh == 1 && params.dw == 1 && params.ph == 3 && params.pw == 3;
        const bool strideTwo4x4 = params.kh == 4 && params.kw == 4 && params.sh == 2 && params.sw == 2 && params.dh == 1 && params.dw == 1 && params.ph == 1 && params.pw == 1 && params.h == uint64_t(params.oh) * 2 && params.w == uint64_t(params.ow) * 2 && params.c >= 16 && params.k >= 32;
        const uint64_t area = uint64_t(params.oh) * params.ow;
        if ((dilated || strideTwo4x4 || nonOverlapping || sameFivePanel || unalignedPoint || rgbFilter) && area >= 128 && limits.maxComputeWorkGroupInvocations >= 64 && limits.maxComputeWorkGroupSize[0] >= 64 && limits.maxComputeSharedMemorySize >= 8320 && area * params.n <= UINT32_MAX - 63 && params.c <= UINT32_MAX - 63 && params.k <= UINT32_MAX - 63 && x->size <= limits.maxStorageBufferRange && w->size <= limits.maxStorageBufferRange && y->size <= limits.maxStorageBufferRange)
        {
            const bool dw = params.op == uint32_t(ConvolutionOperation::BackwardFilter);
            const uint64_t rows = params.op == uint32_t(ConvolutionOperation::BackwardData) ? params.c : params.k;
            const uint64_t cols = dw ? params.c : area;
            const uint64_t planes = dw ? params.kh * params.kw : params.n;
            uint64_t grid = ((rows + 63) / 64) * ((cols + 63) / 64) * planes;
            // Specialization IDs match convolution_spatial_panel.comp.
            uint32_t path = SPATIAL_PATH_FORWARD;
            if (params.op == uint32_t(ConvolutionOperation::BackwardData)) { path = SPATIAL_PATH_INPUT_GRAD; }
            else if (dw) { path = SPATIAL_PATH_FILTER_GRAD; }
            if (dw && params.c <= 32) { path = SPATIAL_PATH_NARROW_FILTER; }
            // Pack all RGB taps into the column dimension, reusing dY across taps.
            if (rgbFilter)
            {
                path = SPATIAL_PATH_RGB;
                grid = ((rows + 63) / 64) * ((uint64_t(params.c) * params.kh * params.kw + 63) / 64);
            }
            if ((strideTwo4x4 || nonOverlapping) && params.op == uint32_t(ConvolutionOperation::BackwardData))
            {
                grid *= 4;
                path = SPATIAL_PATH_INPUT_GRAD_PARITY;
            }
            uint32_t partitions = 1;
            if (dw)
            {
                // Partition long spatial reductions until there are enough independent panels.
                while (grid * partitions < (params.count < (1u << 20) && !strideTwo4x4 ? 2048u : 8192u) && partitions < (rgbFilter ? 1024u : 256u) && area * params.n >= uint64_t(partitions) * 512 && uint64_t(params.count) * 8 * partitions <= limits.maxStorageBufferRange) { partitions *= 2; }
                grid *= partitions;
            }
            const uint64_t limit = limits.maxComputeWorkGroupCount[0];
            const uint64_t merge = (uint64_t(params.count) + 63) / 64;
            const uint64_t weightCount = uint64_t(params.c) * params.k * params.kh * params.kw;
            uint64_t packGroups = (weightCount + 63) / 64;
            if (directForward) { packGroups = ((params.c + 15) / 16) * uint64_t((params.k + 15) / 16) * params.kh * params.kw; }
            if (grid <= limit && (dw || (weightCount * sizeof(float) <= limits.maxStorageBufferRange && packGroups <= limit)) && (partitions == 1 || merge <= limit))
            {
                auto stage = params;
                stage.groups = partitions;
                vkdnnMemory_t output = y;
                if (partitions > 1 || !dw)
                {
                    const size_t bytes = (dw ? size_t(params.count) * partitions : size_t(weightCount)) * sizeof(float);
                    if (auto error = reservePartial(context, bytes, PartialPolicy::TryNext); error != vkdnnSuccess) { return error; }
                    if (dw)
                    {
                        output = context->convolutionPartial;
                    }
                    else
                    {
                        vkdnnMemory_t packing[] = { x, w, context->convolutionPartial, x };
                        auto status = dispatchBuffers(context, packing, 4, convolutionSpatialPanelSpirv, &stage, sizeof(stage), uint32_t(packGroups), 1, SPATIAL_PATH_PACK + params.op);
                        if (status != vkdnnSuccess)
                        {
                            return status;
                        }
                    }
                }
                vkdnnMemory_t panels[] = { x, w, output, dw ? x : context->convolutionPartial };
                auto status = dispatchBuffers(context, panels, 4, convolutionSpatialPanelSpirv, &stage, sizeof(stage), uint32_t(grid), 1, path);
                if (status != vkdnnSuccess || partitions == 1)
                {
                    return status;
                }
                vkdnnMemory_t buffers[] = { output, w, y, w };
                return dispatchBuffers(context, buffers, 4, convolutionSpatialPanelSpirv, &stage, sizeof(stage), uint32_t(merge), 1, SPATIAL_PATH_MERGE);
            }
        }
    }

    return vkdnnErrorNotSupported;
}

static vkdnnError_t foldStridePatches(ContextHandle context, vkdnnMemory_t scratch, vkdnnMemory_t y, const ConvolutionParams& stage, uint32_t dilation = 1)
{
    const uint32_t top = stage.ph % stage.sh, left = stage.pw % stage.sw;
    const uint32_t geometry = stage.kh | (stage.kw << 8) | (top << 16) | (left << 17) | ((2u - stage.sh) << 18) | ((2u - stage.sw) << 19) | ((dilation - 1) << 20);
    const uint64_t sites = dilation > 1 ? uint64_t(stage.n) * stage.h * stage.w : uint64_t(stage.n) * ((stage.h + top + stage.sh - 1) / stage.sh) * ((stage.w + left + stage.sw - 1) / stage.sw);
    vkdnnMemory_t io[] = { scratch, y };
    return dispatchBuffers(context, io, 2, convolutionDxPatchFoldSpirv, &stage, sizeof(stage), uint32_t((sites + 63) / 64), stage.c, geometry);
}

// Project dY onto filter taps before summing the overlapping patches.
// Channel tails are masked inside each group, leaving one dense matrix for the fold.
static vkdnnError_t projectInputPatches(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& p)
{
    const auto& limits = context->properties.limits;
    const uint64_t tokens = uint64_t(p.n) * p.oh * p.ow;
    const uint64_t pitch = (tokens + 63) / 64 * 64;
    const uint32_t taps = p.kh * p.kw;
    const uint64_t tiles = (uint64_t(p.fc) * taps + 63) / 64;
    const uint64_t sites = p.dh > 1 ? uint64_t(p.n) * p.h * p.w : uint64_t(p.n) * ((p.h + p.ph % p.sh + p.sh - 1) / p.sh) * ((p.w + p.pw % p.sw + p.sw - 1) / p.sw);
    if (!tokens || pitch / 64 > limits.maxComputeWorkGroupCount[0] || tiles * p.groups > limits.maxComputeWorkGroupCount[1]
        || (sites + 63) / 64 > limits.maxComputeWorkGroupCount[0] || p.c > limits.maxComputeWorkGroupCount[1]
        || tokens * p.k > UINT32_MAX - p.bOffset || uint64_t(p.k) * p.fc * taps > UINT32_MAX - p.aOffset
        || uint64_t(p.n) * p.c * p.h * p.w > UINT32_MAX - p.cOffset) { return vkdnnErrorNotSupported; }
    const uint64_t bytes = pitch * tiles * 64 * p.groups * sizeof(float);
    if (bytes > 256ull * 1024 * 1024 && (p.groups == 1 || taps != 9)) { return vkdnnErrorNotSupported; }
    if (taps < 6 && p.groups == 1)
    {
        if (p.kh != p.kw && p.sh == 1 && p.sw == 1 && tokens >= 32768 && p.k < 64 && deviceVendorFromId(context->properties.vendorID) != DeviceVendor::Amd) { return vkdnnErrorNotSupported; }
        if (p.kh == 2 && p.kw == 2 && p.sh == 2 && p.sw == 2 && p.k <= 256) { return vkdnnErrorNotSupported; }
    }
    if (p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1 && p.n <= 16 && p.oh * uint64_t(p.ow) <= 16384 && tokens >= 16384) { return vkdnnErrorNotSupported; }
    // Preserve direct panels when a large matrix has little channel reuse.
    if (p.groups == 1 && p.kh != p.kw && p.fc >= 16)
    {
        if (p.sh == 1 && p.sw == 1 && p.k < 32 && bytes >= 64ull * 1024 * 1024 && deviceVendorFromId(context->properties.vendorID) != DeviceVendor::Amd) { return vkdnnErrorNotSupported; }
        if (p.dh == 1 && p.sh == 2 && p.sw == 2 && bytes >= 96ull * 1024 * 1024) { return vkdnnErrorNotSupported; }
    }
    if (p.fc <= 3 && p.k <= 32 && tokens >= 262144) { return vkdnnErrorNotSupported; }
    if (p.dh == 1 && p.sh == 1 && p.sw == 1 && p.fc >= 128 && tokens < 256 && taps >= 6 && taps < 25) { return vkdnnErrorNotSupported; }
    // Fold batches while their intermediate rows still fit in cache.
    uint32_t batch = p.n;
    while (batch > 1 && bytes * batch > 48ull * 1024 * 1024 * p.n) { batch = (batch + 1) / 2; }
    const uint64_t chunkPitch = (uint64_t(batch) * p.oh * p.ow + 63) / 64 * 64;
    if (chunkPitch * tiles * 64 * p.groups * sizeof(float) > std::min<uint64_t>(256ull * 1024 * 1024, limits.maxStorageBufferRange)) { return vkdnnErrorNotSupported; }
    if (auto status = reservePartial(context, chunkPitch * tiles * 64 * p.groups * sizeof(float), PartialPolicy::TryNext); status != vkdnnSuccess) { return status; }
    vkdnnMemory_t pack[] = { x, w, context->convolutionPartial };
    for (uint32_t start = 0; start < p.n; start += batch)
    {
        auto stage = p;
        stage.n = std::min(batch, p.n - start);
        stage.bOffset += start * p.k * p.oh * p.ow;
        stage.cOffset += start * p.c * p.h * p.w;
        stage.groups = (stage.n * p.oh * p.ow + 63) / 64 * 64;
        const bool narrow = taps == 4 && p.groups == 1 && p.k >= 256 && uint64_t(stage.n) * p.oh * p.ow < 512 && p.fc * taps % 64 == 0 && stage.groups / 32 <= limits.maxComputeWorkGroupCount[0]
            && tiles * 2 <= limits.maxComputeWorkGroupCount[1] && deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Nvidia;
        const bool halfColumns = taps == 5 && p.groups == 1 && p.k >= 256 && p.k % 16 == 0 && stage.groups <= 384 && p.fc * taps % 64 == 0 && tiles * 2 <= limits.maxComputeWorkGroupCount[1] && deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Nvidia;
        uint32_t variant = DX_PROJECTION_FULL_TILE;
        if (narrow) { variant = DX_PROJECTION_NARROW_TILE; }
        if (halfColumns) { variant = DX_PROJECTION_HALF_COLUMNS; }
        const auto status = dispatchBuffers(context, pack, 3, convolutionDxStride2PackedSpirv, &stage, sizeof(stage), stage.groups / (narrow ? 32 : 64), uint32_t(tiles * p.groups) * ((narrow || halfColumns) ? 2 : 1), variant, nullptr, p.groups);
        if (status != vkdnnSuccess) { return status; }
        if (auto folded = foldStridePatches(context, context->convolutionPartial, y, stage, p.dh); folded != vkdnnSuccess) { return folded; }
    }
    return vkdnnSuccess;
}

// Pad channel tiles independently inside each group. External strides stay dense.
static vkdnnError_t convolutionPaddedPanel(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& p, bool fold = false)
{
    const auto& limits = context->properties.limits;
    const uint32_t width = p.fc * p.kh * p.kw;
    const uint32_t filters = p.k / p.groups;
    const bool grouped = p.groups > 1;
    const uint32_t rows = (width + 63) / 64 * 64, cols = p.op == uint32_t(ConvolutionOperation::BackwardData) ? (filters + 31) / 32 * 32 : (filters + 63) / 64 * 64;
    const uint64_t tokens = uint64_t(p.n) * p.oh * p.ow;
    const uint32_t maxOffset = std::max({ p.aOffset, p.bOffset, p.cOffset });
    if (tokens > 65536 || std::max({ uint64_t(p.n) * p.c * p.h * p.w, tokens * p.k, uint64_t(width) * p.k }) > UINT32_MAX - maxOffset
        || limits.maxComputeWorkGroupInvocations < 128 || limits.maxComputeWorkGroupSize[0] < 128 || limits.maxComputeSharedMemorySize < 16896
        || std::max(rows, cols) * p.groups > limits.maxComputeWorkGroupCount[1]) { return vkdnnErrorNotSupported; }
    uint32_t slices = 1;
    const bool wideGradient = p.op == uint32_t(ConvolutionOperation::BackwardFilter) && !grouped && tokens <= 640 && width >= 4096 && filters >= 64 && deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Nvidia;
    if (p.op == uint32_t(ConvolutionOperation::BackwardFilter) && !wideGradient)
    {
        while (slices < 16 && uint64_t(rows) * cols / 4096 * slices * p.groups < 320 && slices * 64 <= tokens) { slices *= 2; }
    }
    const uint32_t alignment = std::max(64u, slices * 32);
    const uint32_t pitch = uint32_t((tokens + alignment - 1) / alignment * alignment);
    const uint64_t matrix = uint64_t(pitch) * (rows + cols);
    const uint64_t panelSize = matrix + uint64_t(rows) * cols * slices;
    // Read dY and filters directly on long dense reductions. Only the
    // per-tap output matrix is needed by the final overlap sum.
    const bool projectFold = fold && p.c >= 8 && tokens >= 256;
    const bool projectDx = context->properties.vendorID == 0x1002 && p.op == uint32_t(ConvolutionOperation::BackwardData) && !grouped
        && p.kh == 3 && p.kw == 3 && p.ph == 1 && p.pw == 1 && p.sh == 2 && p.sw == 2
        && p.dh == 1 && p.dw == 1 && p.fc == p.c && p.c >= 32 && p.k >= 96 && tokens >= 2048;
    const uint64_t bytes = (projectDx || projectFold ? uint64_t(pitch) * rows : panelSize * p.groups) * sizeof(float);
    if (bytes > 256ull * 1024 * 1024 || bytes > limits.maxStorageBufferRange || uint64_t(rows) * cols / 64 > limits.maxComputeWorkGroupCount[0] || cols / 64 * slices * p.groups > limits.maxComputeWorkGroupCount[1]) { return vkdnnErrorNotSupported; }
    auto& scratch = context->convolutionPartial;
    if (auto error = reservePartial(context, bytes, PartialPolicy::TryNext); error != vkdnnSuccess) { return error; }
    auto stage = p;
    // Grouped transforms use the two unit dilation fields for the
    // group count and scratch distance. External tensor strides stay global.
    if (grouped)
    {
        stage.dh = p.groups;
        stage.dw = uint32_t(panelSize);
    }
    stage.groups = pitch;
    stage.mode = slices;
    stage.fc = pitch * rows;
    stage.nan = uint32_t(matrix);
    vkdnnMemory_t pack[] = { x, w, scratch }, io[] = { scratch, scratch, scratch }, unpack[] = { scratch, scratch, y };
    auto transform = [&](uint32_t mode, uint32_t gx, uint32_t gy)
    {
        return dispatchBuffers(context, (mode == PATCH_PACK_INPUT || mode == PATCH_PACK_GRADIENT || mode == PATCH_PACK_FILTER || mode == PATCH_GROUP_INPUT || mode == PATCH_GROUP_GRADIENT || mode == PATCH_GROUP_FILTER) ? pack : unpack, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), gx, gy * p.groups, mode);
    };
    if (projectDx || projectFold)
    {
        if (auto e = dispatchBuffers(context, pack, 3, convolutionDxStride2PackedSpirv, &stage, sizeof(stage), pitch / 64, rows / 64, DX_PROJECTION_FULL_TILE, nullptr, 1); e != vkdnnSuccess) { return e; }
        if (projectFold) { return foldStridePatches(context, scratch, y, stage); }
        // Only odd axes have a clipped parity at the trailing boundary.
        const uint32_t merge = ((p.h | p.w) & 1u) ? PATCH_FOLD_STRIDE_ODD : PATCH_FOLD_STRIDE;
        return transform(merge, pitch / 64, p.c);
    }
    // Adjacent lanes read contiguous taps. Each stores one vector of output positions.
    if (wideGradient && rows == width && p.ow % 4 == 0 && pitch == tokens && !p.ph && !p.pw && p.dh == 1 && p.dw == 1)
    {
        if (auto e = dispatchBuffers(context, pack, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), rows / 64, pitch / 4, PATCH_PACK_VECTOR); e != vkdnnSuccess) { return e; }
    }
    else if (wideGradient && rows == width)
    {
        if (auto e = dispatchBuffers(context, pack, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), rows / 16, pitch / 16, PATCH_PACK_TRANSPOSE); e != vkdnnSuccess) { return e; }
    }
    else if (p.op != uint32_t(ConvolutionOperation::BackwardData))
    {
        if (auto e = transform(grouped ? PATCH_GROUP_INPUT : PATCH_PACK_INPUT, pitch / 64, rows); e != vkdnnSuccess) { return e; }
    }
    if (p.op != uint32_t(ConvolutionOperation::Forward))
    {
        if (auto e = transform(grouped ? PATCH_GROUP_GRADIENT : PATCH_PACK_GRADIENT, pitch / 64, cols); e != vkdnnSuccess) { return e; }
    }
    if (p.op != uint32_t(ConvolutionOperation::BackwardFilter))
    {
        if (auto e = transform(grouped ? PATCH_GROUP_FILTER : PATCH_PACK_FILTER, rows / 64, cols); e != vkdnnSuccess) { return e; }
    }

    {
        const uint32_t input = 0, grad = input + stage.fc, filter = input + stage.nan;
        if (p.op == uint32_t(ConvolutionOperation::BackwardFilter))
        {
            if (wideGradient && rows == width && p.cOffset % 4 == 0)
            {
                GemmParams direct{ rows, filters, pitch, pitch, pitch, rows, 1, 0, input, grad, p.cOffset, p.alpha, p.beta, 0, 0, 0, 1 };
                vkdnnMemory_t output[] = { scratch, scratch, y };
                return dispatchBuffers(context, output, 3, gemmTnRegisterTileSpirv, &direct, sizeof(direct), rows / 64, cols / 64, GEMM_TN_REGISTER_DIRECT);
            }
            GemmParams g{ rows, cols, pitch / slices, pitch, pitch, rows, 1, 0, input, grad, filter, 1, 0, uint32_t(panelSize), 0, 0, p.groups };
            const uint32_t route = grouped ? GEMM_TN_REGISTER_BATCH_GROUP : GEMM_TN_REGISTER_SPLIT;
            if (auto e = dispatchBuffers(context, io, 3, gemmTnRegisterTileSpirv, &g, sizeof(g), rows / 64, cols / 64 * slices * p.groups, route); e != vkdnnSuccess) { return e; }
        }
        else
        {
            const bool dx = p.op == uint32_t(ConvolutionOperation::BackwardData);
            GemmParams g{ pitch, cols, rows, pitch, rows, pitch, 0, 0, input, filter, grad, 1, 0, uint32_t(panelSize), 0, 0, p.groups };
            if (dx) { g = { pitch, rows, cols, pitch, rows, pitch, 0, 1, grad, filter, input, 1, 0, uint32_t(panelSize), 0, 0, p.groups }; }
            uint32_t route = grouped ? GEMM_BETA_SPECIAL : GEMM_BETA_FIXED;
            if (dx) { route = grouped ? GEMM_NT_REGISTER_BATCH_GROUP : GEMM_NT_REGISTER_FIXED_PANEL; }
            if (auto e = dispatchBuffers(context, io, 3, dx ? gemmNtRegisterTileSpirv : gemmNnVectorPanelSpirv, &g, sizeof(g), pitch / 64, g.n / 64 * p.groups, route); e != vkdnnSuccess) { return e; }
        }
    }
    if (fold) { return foldStridePatches(context, scratch, y, stage); }
    if (p.op == uint32_t(ConvolutionOperation::BackwardFilter)) { return transform(grouped ? PATCH_GROUP_DW : PATCH_MERGE_DW, rows / 64, filters); }

    if (grouped)
    {
        if (p.op == uint32_t(ConvolutionOperation::Forward)) { return transform(PATCH_GROUP_FORWARD, pitch / 64, filters); }
        return transform(PATCH_GROUP_DX, uint32_t((uint64_t(p.n) * p.h * p.w + 63) / 64), p.fc);
    }
    if (p.op == uint32_t(ConvolutionOperation::Forward)) { return transform(PATCH_STORE_OUTPUT, pitch / 64, p.k); }
    return transform(p.kh == 1 ? PATCH_EXPAND_POINT : PATCH_FOLD_STRIDE, pitch / 64, p.c);
}
// Pack patches and output gradients in disjoint regions. Overlapping 3x3 and 5x5 patches
// also use a partial filter gradient per reduction slice.
static vkdnnError_t convolutionPatchPanel(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& params, bool wideTile = false, bool fold = false)
{
    static constexpr uint32_t code32[] =
#include "gemm_patch_tile_spv.inc"
        ;
    static constexpr uint32_t code64[] =
#include "gemm_patch_tile_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary patchCode[] = { code32, code64 };

    const auto& limits = context->properties.limits;
    const uint64_t rawFeatures = uint64_t(params.c) * params.kh * params.kw;
    const bool paddedFeatureTail = std::getenv("VKDNN_EXPERIMENT_PAD_FEATURE") != nullptr && params.op == uint32_t(ConvolutionOperation::Forward) && params.sh == 2 && params.kh == 3;
    const uint64_t features = paddedFeatureTail ? (rawFeatures + 31) / 32 * 32 : rawFeatures;
    const uint64_t tokens = uint64_t(params.n) * params.oh * params.ow;
    uint32_t slices = params.kh == 5 && params.op == uint32_t(ConvolutionOperation::BackwardFilter) ? 4 : 1;
    if (params.kh == 3 && params.sh == 1 && params.op == uint32_t(ConvolutionOperation::BackwardFilter))
    {
        slices = 2;
    }
    // Fill the device when small patch filters leave few independent output tiles.
    if (params.sh == 2 && params.op == uint32_t(ConvolutionOperation::BackwardFilter))
    {
        const uint64_t blocks = features * params.k / 4096;
        const uint32_t targetGroups = params.kh == 3 && tokens >= 2048 && features * params.k >= 262144 ? 640 : 256;
        while (slices < 32 && slices * blocks < targetGroups && slices * 64 <= tokens)
        {
            slices *= 2;
        }
    }
    if (wideTile && params.op == uint32_t(ConvolutionOperation::BackwardFilter))
    {
        slices = 4;
    }
    const uint32_t alignment = std::max(64u, slices * 32);
    const uint64_t stride = (tokens + alignment - 1) / alignment * alignment;
    const uint32_t imageOffset = params.op == uint32_t(ConvolutionOperation::BackwardData) ? params.cOffset : params.aOffset;
    uint32_t filterOffset = params.cOffset;
    if (params.op != uint32_t(ConvolutionOperation::BackwardFilter)) { filterOffset = params.op == uint32_t(ConvolutionOperation::Forward) ? params.bOffset : params.aOffset; }
    const uint32_t outputOffset = params.op == uint32_t(ConvolutionOperation::Forward) ? params.cOffset : params.bOffset;
    // Small spatial grids still fill a panel when the filter is wide.
    const bool smallPanel = params.sh == 2 && (params.kh != 2 || (params.op == uint32_t(ConvolutionOperation::Forward) && params.c >= 192 && params.k >= 256));
    uint32_t minTokens = smallPanel ? 32 : 128;
    if (params.sh == 2 && params.kh == 3 && params.op == uint32_t(ConvolutionOperation::Forward)) { minTokens = 1; }
    const uint32_t featureAlignment = params.sh == 2 && params.kh == 3 && params.op == uint32_t(ConvolutionOperation::Forward) ? 32 : 64;
    if (params.sh == 2 && params.kh != 2 && (UINT32_MAX - imageOffset) / params.n / params.c / params.h < params.w) { return vkdnnErrorNotSupported; }
    if ((features < 256 && params.kh != 1) || (!paddedFeatureTail && params.k < (params.kh <= 5 ? 64u : 256u)) || (paddedFeatureTail && params.k < 32) || tokens < minTokens || features % featureAlignment || (!paddedFeatureTail && params.k % 64) || filterOffset % 4
        || limits.maxComputeWorkGroupInvocations < 128 || limits.maxComputeWorkGroupSize[0] < 128 || limits.maxComputeSharedMemorySize < 16896
        || features > limits.maxComputeWorkGroupCount[1] || params.k > limits.maxComputeWorkGroupCount[1]
        || stride / 16 > limits.maxComputeWorkGroupCount[0] || features / 64 > limits.maxComputeWorkGroupCount[0]
        || tokens > (UINT32_MAX - imageOffset) / features || params.k > (UINT32_MAX - filterOffset) / features || tokens > (UINT32_MAX - outputOffset) / params.k
        || stride > limits.maxStorageBufferRange / sizeof(float) / (features + params.k)) { return vkdnnErrorNotSupported; }
    uint32_t panels = params.kh == 3 && params.sh == 1 && params.op == uint32_t(ConvolutionOperation::Forward) && features % (4 * 32) == 0 ? 4 : 1;
    // A short spatial grid may benefit from additional independent channel reductions.
    if (params.kh == 3 && params.sh == 2 && params.op == uint32_t(ConvolutionOperation::Forward) && features % (2 * 32) == 0 && features <= 768 && tokens >= 2048 && tokens <= 8192) { panels = 2; }
    if (wideTile && params.op == uint32_t(ConvolutionOperation::Forward))
    {
        panels = 4;
    }
    const uint64_t extra = slices > 1 ? features * params.k * slices : 0;
    const uint64_t bytes = (stride * (features + params.k * panels) + extra) * sizeof(float);
    // Bound the staging cost of downsampling. Larger problems keep the direct paths.
    if (params.sh == 2 && params.kh != 2 && bytes > 256ull * 1024 * 1024) { return vkdnnErrorNotSupported; }
    if (bytes > limits.maxStorageBufferRange || params.k / 64 * panels > limits.maxComputeWorkGroupCount[1] || (slices > 1 && (features * params.k / 64 > limits.maxComputeWorkGroupCount[0] || params.k / 64 * slices > limits.maxComputeWorkGroupCount[1])))
    {
        return vkdnnErrorNotSupported;
    }
    auto& scratch = context->convolutionPartial;
    if (auto error = reservePartial(context, bytes, PartialPolicy::TryNext); error != vkdnnSuccess) { return error; }
    auto stage = params;
    const uint32_t pitch = uint32_t(stride), featureCount = uint32_t(features), offset = pitch * featureCount;
    stage.groups = pitch;
    stage.fc = offset;
    vkdnnMemory_t pack[] = { x, w, scratch };
    if (params.op != uint32_t(ConvolutionOperation::BackwardData))
    {
        uint32_t packMode = params.kh == 3 ? PATCH_PACK_3X3 : PATCH_TRANSPOSE_INPUT;
        if (params.kh == 5)
        {
            packMode = PATCH_PACK_5X5;
        }
        auto status = dispatchBuffers(context, pack, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), packMode != PATCH_TRANSPOSE_INPUT ? pitch / 64 : pitch / 16, packMode != PATCH_TRANSPOSE_INPUT ? featureCount / params.kh : featureCount / 16, packMode);
        if (status != vkdnnSuccess) { return status; }
    }
    if (params.op != uint32_t(ConvolutionOperation::Forward))
    {
        auto status = dispatchBuffers(context, pack, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), pitch / 64, params.k, PATCH_PACK_OUTPUT);
        if (status != vkdnnSuccess) { return status; }
    }
    if (params.op == uint32_t(ConvolutionOperation::BackwardFilter))
    {
        GemmParams g{ featureCount, params.k, pitch, pitch, pitch, featureCount, 1, 0, 0, offset, params.cOffset, params.alpha, params.beta };
        if (slices > 1)
        {
            g.k = pitch / slices;
            g.cOffset = offset + pitch * params.k;
            g.alpha = 1;
            g.beta = 0;
            vkdnnMemory_t io[] = { scratch, scratch, scratch };
            auto status = wideTile ? dispatchBuffers(context, io, 3, patchCode, &g, sizeof(g), featureCount / 128, params.k / 64 * slices, GEMM_PATCH_TRANSPOSE_A) : dispatchBuffers(context, io, 3, gemmTnRegisterTileSpirv, &g, sizeof(g), featureCount / 64, params.k / 64 * slices, GEMM_TN_REGISTER_SPLIT);
            if (status != vkdnnSuccess)
            {
                return status;
            }
            stage.fc = g.cOffset;
            stage.mode = slices;
            vkdnnMemory_t reduce[] = { scratch, scratch, y };
            return dispatchBuffers(context, reduce, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), params.count / 64, 1, PATCH_MERGE_PARTIALS);
        }
        vkdnnMemory_t matrices[] = { scratch, scratch, y };

        return dispatchBuffers(context, matrices, 3, gemmTnRegisterTileSpirv, &g, sizeof(g), featureCount / 64, params.k / 64, uint32_t(params.beta == 0));
    }
    const bool dx = params.op == uint32_t(ConvolutionOperation::BackwardData);
    GemmParams g{ pitch, params.k, featureCount, pitch, featureCount, pitch, 0, 0, 0, params.bOffset, offset, 1, 0 };
    if (dx) { g = { pitch, featureCount, params.k, pitch, featureCount, pitch, 0, 1, offset, params.aOffset, 0, 1, 0 }; }
    if (panels > 1)
    {
        g.k /= panels;
        stage.mode = panels;
    }
    vkdnnMemory_t matrices[] = { scratch, dx ? x : w, scratch };
    vkdnnError_t status;
    if (wideTile)
    {
        uint32_t route = GEMM_PATCH_DEEP_K16;
        if (params.op == uint32_t(ConvolutionOperation::BackwardData)) { route = GEMM_PATCH_TRANSPOSE_B; }
        if (params.op == uint32_t(ConvolutionOperation::BackwardFilter)) { route = GEMM_PATCH_TRANSPOSE_A; }
        status = dispatchBuffers(context, matrices, 3, patchCode, &g, sizeof(g), pitch / 128, g.n / 64 * panels, route);
    }
    else
    {
        uint32_t route = paddedFeatureTail ? GEMM_BETA_TAIL_ACCUMULATE : GEMM_BETA_FIXED;
        if (panels > 1) { route = GEMM_BETA_MASKED; }
        status = dispatchBuffers(context, matrices, 3, dx ? gemmNtRegisterTileSpirv : gemmNnVectorPanelSpirv, &g, sizeof(g), (pitch + 63) / 64, (g.n + 63) / 64 * panels, route);
    }
    if (status != vkdnnSuccess) { return status; }
    stage.fc = dx ? 0 : offset;
    vkdnnMemory_t unpack[] = { scratch, scratch, y };
    if (fold) { return foldStridePatches(context, scratch, y, stage); }
    if (dx && params.sh == 2 && params.kh != 2)
    {
        return dispatchBuffers(context, unpack, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), pitch / 64, params.c, params.kh == 1 ? PATCH_EXPAND_POINT : PATCH_FOLD_STRIDE);
    }
    if (dx && params.kh >= 3 && params.kh <= 5)
    {
        return dispatchBuffers(context, unpack, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), pitch / 64, params.c, params.kh == 3 ? PATCH_FOLD_3X3 : PATCH_FOLD_5X5);
    }
    uint32_t outputMode = dx ? PATCH_TRANSPOSE_OUTPUT : PATCH_STORE_OUTPUT;
    if (panels > 1) { outputMode = PATCH_MERGE_OUTPUT; }
    return dispatchBuffers(context, unpack, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), dx ? pitch / 16 : pitch / 64, dx ? featureCount / 16 : params.k, outputMode);
}

// Pad output channels to one 64-column panel. Each forward reduction
// processes 64 input channels and all three horizontal taps.
static vkdnnError_t convolutionLinePanel(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& params)
{
    const auto& limits = context->properties.limits;
    // Pad only the packed matrices. External tensors keep their original strides.
    const uint32_t paddedChannels = (params.c + 63) / 64 * 64;
    const uint32_t features = paddedChannels * 3;
    const bool dx = params.op == uint32_t(ConvolutionOperation::BackwardData), dw = params.op == uint32_t(ConvolutionOperation::BackwardFilter);
    const uint32_t slices = dw ? 4 : 1;
    const uint32_t panels = params.op == uint32_t(ConvolutionOperation::Forward) ? paddedChannels / 64 : 1;
    const uint32_t align = std::max(64u, slices * 32);
    const uint32_t pitch = ((params.n * params.oh * params.ow + align - 1) / align) * align;
    const uint32_t dyOffset = pitch * features;
    const uint32_t wOffset = dyOffset + pitch * 64 * panels;
    const size_t bytes = (wOffset + slices * features * 64) * sizeof(float);
    if (bytes > limits.maxStorageBufferRange || limits.maxComputeSharedMemorySize < 16896 || limits.maxComputeWorkGroupInvocations < 128 || limits.maxComputeWorkGroupSize[0] < 128)
    {
        return vkdnnErrorNotSupported;
    }
    auto& scratch = context->convolutionPartial;
    if (auto error = reservePartial(context, bytes, PartialPolicy::TryNext); error != vkdnnSuccess) { return error; }

    auto p = params;
    p.groups = pitch;
    p.fc = dyOffset;
    p.nan = wOffset;    // Unused selector slot carries the packed filter offset.
    vkdnnMemory_t pack[] = { x, w, scratch };
    auto status = dispatchBuffers(context, pack, 3, convolutionPatchPanelSpirv, &p, sizeof(p), pitch / 64, dx ? 64 : paddedChannels, PATCH_HORIZONTAL_INPUT);
    if (status != vkdnnSuccess)
    {
        return status;
    }
    status = dispatchBuffers(context, pack, 3, convolutionPatchPanelSpirv, &p, sizeof(p), dw ? pitch / 64 : features / 64, 64, dw ? PATCH_HORIZONTAL_GRADIENT : PATCH_HORIZONTAL_FILTER);
    if (status != vkdnnSuccess)
    {
        return status;
    }
    vkdnnMemory_t matrices[] = { scratch, scratch, scratch };
    if (dw)
    {
        GemmParams g{ features, 64, pitch / slices, pitch, pitch, features, 1, 0, 0, dyOffset, wOffset, 1, 0 };
        status = dispatchBuffers(context, matrices, 3, gemmTnRegisterTileSpirv, &g, sizeof(g), features / 64, slices, GEMM_TN_REGISTER_SPLIT);
        p.mode = slices;
        p.fc = wOffset;
    }
    else if (dx)
    {
        GemmParams g{ pitch, features, 64, pitch, features, pitch, 0, 1, dyOffset, wOffset, 0, 1, 0 };
        status = dispatchBuffers(context, matrices, 3, gemmNtRegisterTileSpirv, &g, sizeof(g), pitch / 64, features / 64, GEMM_NT_REGISTER_FIXED_PANEL);
    }
    else
    {
        GemmParams g{ pitch, 64, features / panels, pitch, features, pitch, 0, 0, 0, wOffset, dyOffset, 1, 0 };
        status = dispatchBuffers(context, matrices, 3, gemmNnVectorPanelSpirv, &g, sizeof(g), pitch / 64, panels, GEMM_BETA_MASKED);
        p.mode = panels;
    }
    if (status != vkdnnSuccess)
    {
        return status;
    }
    vkdnnMemory_t unpack[] = { scratch, scratch, y };
    uint32_t outputMode = dx ? PATCH_HORIZONTAL_DX : PATCH_HORIZONTAL_FORWARD;
    if (dw) { outputMode = PATCH_HORIZONTAL_DW; }
    return dispatchBuffers(context, unpack, 3, convolutionPatchPanelSpirv, &p, sizeof(p), dw ? features / 64 : pitch / 64, dx ? params.c : params.k, outputMode);
}
// Pointwise convolution maps each image directly to a column-major spatial matrix.
// For dW, reduce per-image products after the GEMM so beta is applied only once.
static vkdnnError_t convolutionPointMatrix(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& params)
{
    const auto& limits = context->properties.limits;
    if (limits.maxComputeSharedMemorySize < 16896 || limits.maxComputeWorkGroupSize[0] < 128 || limits.maxComputeWorkGroupInvocations < 128)
    {
        return vkdnnErrorNotSupported;
    }
    const bool channelTail = (params.c | params.k) % 64 != 0;
    const uint32_t area = params.h * params.w;
    if (params.op <= uint32_t(ConvolutionOperation::BackwardData))
    {
        const bool back = params.op == uint32_t(ConvolutionOperation::BackwardData);
        const uint32_t columns = back ? params.c : params.k;
        const uint32_t depth = back ? params.k : params.c;
        GemmParams g{ area, columns, depth, area, depth, area, 0, 0, params.aOffset, params.bOffset, params.cOffset, params.alpha, params.beta };
        if (back)
        {
            g.ldb = columns;
            g.aOffset = params.bOffset;
            g.bOffset = params.aOffset;
            g.transb = 1;
        }
        vkdnnMemory_t io[] = { back ? w : x, back ? x : w, y };
        uint32_t variant;
        if (back)
        {
            variant = params.beta == 0 ? GEMM_NT_REGISTER_SPLIT_PANEL : GEMM_NT_REGISTER_ACCUMULATE;
            if (channelTail) { variant = params.beta == 0 ? GEMM_NT_REGISTER_TAIL_NARROW : GEMM_NT_REGISTER_TAIL_WIDE; }
        }
        else
        {
            variant = params.beta == 0 ? GEMM_BETA_WIDE : GEMM_BETA_ACCUMULATE;
            if (channelTail) { variant = params.beta == 0 ? GEMM_BETA_TAIL : GEMM_BETA_TAIL_ACCUMULATE; }
        }
        return dispatchBuffers(context, io, 3, back ? gemmNtRegisterTileSpirv : gemmNnVectorPanelSpirv, &g, sizeof(g), (area + 63) / 64, params.n * ((columns + 63) / 64), variant);
    }

    uint32_t parts = 1;
    const uint32_t tiles = ((params.c + 63) / 64) * ((params.k + 63) / 64) * params.n;
    while (parts < 32 && parts * tiles < 320 && parts * 128 <= area) { parts *= 2; }
    if (parts * params.n * ((params.k + 63) / 64) > limits.maxComputeWorkGroupCount[1]) { return vkdnnErrorNotSupported; }
    const size_t bytes = size_t(parts) * params.n * params.c * params.k * sizeof(float);
    if (bytes > 256ull * 1024 * 1024 || bytes > limits.maxStorageBufferRange || (params.count + 63) / 64 > limits.maxComputeWorkGroupCount[0])
    {
        return vkdnnErrorNotSupported;
    }
    auto& scratch = context->convolutionPartial;
    if (auto error = reservePartial(context, bytes, PartialPolicy::TryNext); error != vkdnnSuccess) { return error; }

    GemmParams g{ params.c, params.k, (area + parts * 32 - 1) / (parts * 32) * 32, area, area, params.c, 1, 0, params.aOffset, params.bOffset, 0, 1, 0 };
    g.batches = 1;
    g.strideA = parts;
    uint32_t mode = channelTail ? GEMM_TN_REGISTER_MASKED_IMAGE : GEMM_TN_REGISTER_IMAGE_REDUCTION;
    if (parts > 1) { mode = GEMM_TN_REGISTER_PARTITION_IMAGE; }
    vkdnnMemory_t matrices[] = { x, w, scratch };
    auto status = dispatchBuffers(context, matrices, 3, gemmTnRegisterTileSpirv, &g, sizeof(g), (params.c + 63) / 64, parts * params.n * ((params.k + 63) / 64), mode);
    if (status != vkdnnSuccess)
    {
        return status;
    }
    auto stage = params;
    stage.fc = 0;
    stage.mode = parts * params.n;
    vkdnnMemory_t reduce[] = { scratch, scratch, y };
    return dispatchBuffers(context, reduce, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), (params.count + 63) / 64, 1, PATCH_MERGE_PARTIALS);
}
// Consecutive tile indices cycle through dilation residues before moving four samples.
static uint32_t winogradExtent(uint32_t length, uint32_t spacing)
{
    return length / (4 * spacing) * spacing + std::min(length % (4 * spacing), spacing);
}
// Use direct vector tiles or fused Winograd transforms for small channel counts.
static bool flatSpatialTile(const ConvolutionParams& p)
{
    if (p.op > uint32_t(ConvolutionOperation::BackwardData) || p.c < 16 || p.c > 128 || p.k < 16)
    {
        return false;
    }
    if (p.dh >= 2 && p.dh <= 8 && p.dw >= 2 && p.dw <= 8)
    {
        return p.k <= 128;
    }
    return p.op == uint32_t(ConvolutionOperation::Forward) && p.dh == 1 && p.dw == 1 && p.k >= 64 && p.k <= 256 && p.c <= 32;
}
static bool splitSpatialTile(const ConvolutionParams& p)
{
    if (p.op != uint32_t(ConvolutionOperation::BackwardData) || p.c <= 16 || p.c > 64 || p.k < 64 || p.k > 512 || p.h < 3 || p.w < 3 || !p.n)
    {
        return false;
    }
    const uint64_t tiles = ((uint64_t(p.w) + 1) / 2 * ((uint64_t(p.h) + 1) / 2) + 31) / 32;
    return tiles * ((p.c + 15) / 16) * p.n < 170;
}
static vkdnnError_t narrowConvolution(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& params, bool query)
{
    const auto& limits = context->properties.limits;
    const bool dw = params.op == uint32_t(ConvolutionOperation::BackwardFilter);
    const bool capable = limits.maxComputeWorkGroupInvocations >= 256 && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeSharedMemorySize >= 32768;
    const bool narrowOutput = params.op == uint32_t(ConvolutionOperation::BackwardData) && params.c >= 4 && params.c <= 16 && params.k >= 64 && params.k <= 512 && params.h >= 16 && params.w >= 16;
    const bool splitOutput = splitSpatialTile(params);
    const bool spatialFlat = capable && context->properties.vendorID == 0x10de && flatSpatialTile(params);
    const bool slim = spatialFlat || (capable && context->properties.vendorID == 0x10de && (narrowOutput || splitOutput));
    if (!context->preserveFloat32 || params.mode != VKDNN_CROSS_CORRELATION || params.groups != 1 || params.fc != params.c || params.kh != 3 || params.kw != 3 || params.sh != 1 || params.sw != 1 || params.ph != params.dh || params.pw != params.dw || (!spatialFlat && (params.dh != 1 || params.dw != 1)) || params.alpha == 0
        || (!slim && (params.c < 16 || params.k < 16 || std::min(params.c, params.k) > 64 || params.c > 256 || params.k > 256 || params.h < 16 || params.w < 16 || params.w % 4)) || params.h > 1024 || params.w > 1024 || params.n > 256 || params.h != params.oh || params.w != params.ow
        || (params.op == uint32_t(ConvolutionOperation::BackwardData) ? params.bOffset : params.aOffset) % 4 || (dw ? params.bOffset : params.cOffset) % 4 || x == y || w == y
        || limits.maxComputeWorkGroupInvocations < 128 || limits.maxComputeWorkGroupSize[0] < 128 || limits.maxComputeSharedMemorySize < 10240
        || x->size > limits.maxStorageBufferRange || w->size > limits.maxStorageBufferRange || y->size > limits.maxStorageBufferRange || (context->convolutionPartial && context->convolutionPartial->size > limits.maxStorageBufferRange))
    {
        return vkdnnErrorNotSupported;
    }
    auto t = params;
    t.nan = WINOGRAD_WEIGHTS_FORWARD;
    vkdnnMemory_t buffers[] = { x, w, y };
    if (params.op == uint32_t(ConvolutionOperation::BackwardData))
    {
        t.nan = WINOGRAD_WEIGHTS_DX;
        std::swap(t.c, t.k);
        std::swap(t.aOffset, t.bOffset);
        std::swap(buffers[0], buffers[1]);
    }
    const uint32_t blocks = slim ? (t.k + 15) / 16 : (t.k + 31) / 32;
    // F(2,3) uses 32 spatial tiles per group and pads the reduction to eight channels.
    const bool fused = slim || (!dw && capable && t.h % 8 == 0 && ((context->properties.vendorID == 0x1002 && t.w % 16 == 0) || (context->properties.vendorID == 0x10de && t.w == 16)));
    const uint32_t filterStride = slim ? 64 : 128;
    const uint32_t vectors = fused ? blocks * ((t.c + 7) / 8) * 8 * filterStride : blocks * ((t.c + 3) / 4) * 288;
    uint32_t tiles = ((t.w + 31) / 32) * ((t.h + 3) / 4);
    if (slim) { tiles = (((t.w + 2 * t.dw - 1) / (2 * t.dw) * t.dw) * ((t.h + 2 * t.dh - 1) / (2 * t.dh) * t.dh) + 31) / 32; }
    else if (fused) { tiles = (t.w / 16) * (t.h / 8); }
    const uint32_t weightGroups = fused ? (vectors + 1023) / 1024 : (vectors + 127) / 128;
    const uint32_t samples = t.h * t.w * t.n;
    const uint32_t parts = std::min(512u, samples / 256);
    if (dw && (t.k % 4 || samples % 16 || samples < 8192 || blocks * parts > limits.maxComputeWorkGroupCount[1] || (t.count + 127) / 128 > limits.maxComputeWorkGroupCount[0]))
    {
        return vkdnnErrorNotSupported;
    }
    if (!dw && (tiles > limits.maxComputeWorkGroupCount[0] || weightGroups > limits.maxComputeWorkGroupCount[0] || blocks * t.n > limits.maxComputeWorkGroupCount[1]))
    {
        return vkdnnErrorNotSupported;
    }
    uint32_t slices = 1;
    // Interleave eight-channel slabs across up to two waves. Unit strides
    // are implicit here, so sh and sw carry the slice count and scratch offset.
    if (slim && (splitOutput || spatialFlat) && blocks * t.n * tiles < 170)
    {
        slices = std::min(8u, 340u / (blocks * t.n * tiles));
        if (slices > 1)
        {
            t.sh = slices;
            t.sw = vectors * 4;
            t.count = t.n * t.k * t.h * t.w;
        }
    }
    uint64_t size = dw ? uint64_t(t.count) * parts * 4 : uint64_t(vectors) * 16;
    if (slices > 1)
    {
        size += uint64_t(slices) * t.count * 4;
    }
    if (size > limits.maxStorageBufferRange)
    {
        return vkdnnErrorNotSupported;
    }
    if (query)
    {
        return vkdnnSuccess;
    }
    auto& scratch = context->convolutionPartial;
    if (auto error = reservePartial(context, size); error != vkdnnSuccess) { return error; }

    if (dw)
    {
        static constexpr uint32_t product32[] =
#include "narrow_filter_spv.inc"
            ;
        static constexpr uint32_t product64[] =
#include "narrow_filter_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary product[] = { product32, product64 };
        t.mode = parts;
        vkdnnMemory_t io[] = { x, w, scratch, scratch };
        auto status = dispatchBuffers(context, io, 4, product, &t, sizeof(t), (t.c * 3 + 31) / 32, blocks * parts, NARROW_PATH_FILTER);
        if (status != vkdnnSuccess)
        {
            return status;
        }
        io[2] = y;
        return dispatchBuffers(context, io, 4, product, &t, sizeof(t), (t.count + 127) / 128, 1, NARROW_PATH_MERGE);
    }
    static constexpr uint32_t code32[] =
#include "narrow_image_spv.inc"
        ;
    static constexpr uint32_t code64[] =
#include "narrow_image_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary code[] = { code32, code64 };
    static constexpr uint32_t flat32[] =
#include "narrow_flat_spv.inc"
        ;
    static constexpr uint32_t flat64[] =
#include "narrow_flat_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary flat[] = { flat32, flat64 };
    static constexpr uint32_t fused32[] =
#include "narrow_fused_spv.inc"
        ;
    static constexpr uint32_t fused64[] =
#include "narrow_fused_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary transformed[] = { fused32, fused64 };
    vkdnnMemory_t io[] = { buffers[0], buffers[1], buffers[2], scratch };
    const auto* kernelCode = fused ? transformed : code;
    if (slim) { kernelCode = flat; }
    const uint32_t filterRoute = slim ? NARROW_PATH_FILTER_SLIM : NARROW_PATH_FILTER;
    auto status = dispatchBuffers(context, io, 4, kernelCode, &t, sizeof(t), weightGroups, 1, filterRoute);
    if (status != vkdnnSuccess)
    {
        return status;
    }
    if (slices > 1)
    {
        status = dispatchBuffers(context, io, 4, kernelCode, &t, sizeof(t), tiles, blocks * t.n * slices, NARROW_PATH_SLICED);
        if (status != vkdnnSuccess)
        {
            return status;
        }
        return dispatchBuffers(context, io, 4, kernelCode, &t, sizeof(t), (t.count + 255) / 256, 1, NARROW_PATH_MERGE);
    }
    const uint32_t forwardRoute = slim ? NARROW_PATH_FORWARD_SLIM : NARROW_PATH_FORWARD;
    return dispatchBuffers(context, io, 4, kernelCode, &t, sizeof(t), tiles, blocks * params.n, forwardRoute);
}
namespace vkdnn
{
// dX is a forward transform with exchanged axes and complementary padding.
static ConvolutionParams winogradImageParams(const ConvolutionParams& params, vkdnnMemory_t* buffers, uint32_t dilationH, uint32_t dilationW)
{
    auto transformed = params;
    transformed.op = CONV_OP_WINOGRAD;
    transformed.nan = WINOGRAD_WEIGHTS_FORWARD;
    if (params.op == uint32_t(ConvolutionOperation::BackwardData))
    {
        transformed.nan = WINOGRAD_WEIGHTS_DX;
        transformed.c = transformed.fc = params.k;
        transformed.k = params.c;
        transformed.h = params.oh;
        transformed.w = params.ow;
        transformed.oh = params.h;
        transformed.ow = params.w;
        transformed.ph = 2 * dilationH - params.ph;
        transformed.pw = 2 * dilationW - params.pw;
        std::swap(transformed.aOffset, transformed.bOffset);
        std::swap(buffers[0], buffers[1]);
    }

    return transformed;
}
// Image and filter transforms share geometry and device requirements.
// Channel thresholds, alias rules, and temporary sizes remain direction-specific.
static bool supportsWinogradTransform(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& p, bool grouped = false, bool packImages = false)
{
    const auto& limits = context->properties.limits;
    // Forward and filter transforms mask partial 4x4 tiles. A long axis can supply enough
    // work even when the other axis spans only one complete tile.
    // For dX the transform also masks partial tiles along a short spatial axis.
    const bool thinTransform = p.op != uint32_t(ConvolutionOperation::BackwardData) && (!grouped || packImages) && p.dh == 1 && p.dw == 1 && p.oh >= 4 && p.ow >= 4;
    // Fused tiles mask the short axis, but small reductions favor the existing direct path.
    const bool strip = context->properties.vendorID == 0x1002 && p.op == uint32_t(ConvolutionOperation::Forward) && !grouped && p.c >= 96 && p.c <= 256 && p.k >= 64 && p.k <= 256
        && p.dh == 1 && p.dw == 1 && p.ph == 1 && p.pw == 1 && std::min(p.oh, p.ow) == 3 && std::max(p.oh, p.ow) >= 96;
    return p.mode == VKDNN_CROSS_CORRELATION && (grouped || (p.groups == 1 && p.fc == p.c)) && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1
        && p.dh >= 1 && p.dw >= 1 && p.dh <= 16 && p.dw <= 16 && p.ph <= p.dh && p.pw <= p.dw
        && p.c <= 2048 && p.k <= 2048 && p.n <= (p.op == uint32_t(ConvolutionOperation::Forward) ? 256u : 64u) && p.h <= 2048 && p.w <= 2048 && p.oh <= 2048 && p.ow <= 2048 && (strip || thinTransform || (p.oh >= 16 && p.ow >= 16) || (p.op == uint32_t(ConvolutionOperation::BackwardData) && p.dh == 1 && p.dw == 1 && p.oh >= 3 && p.ow >= 3 && p.oh * p.ow >= 96))
        && context->preserveFloat32 && limits.maxComputeSharedMemorySize >= 16384 && limits.maxComputeWorkGroupInvocations >= 128 && limits.maxComputeWorkGroupSize[0] >= 128
        && x->size <= limits.maxStorageBufferRange && w->size <= limits.maxStorageBufferRange && y->size <= limits.maxStorageBufferRange;
}
}    //namespace vkdnn
static vkdnnError_t wideFilter(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& params, bool query)
{
    const auto& limits = context->properties.limits;
    const uint64_t capacity = limits.maxStorageBufferRange / 4, gridLimit = uint64_t(limits.maxComputeWorkGroupCount[0]) * limits.maxComputeWorkGroupCount[1];
    const bool grouped = params.groups > 1;
    if (grouped && (params.op != uint32_t(ConvolutionOperation::BackwardFilter) || params.nan != uint32_t(CONV_ALGO_WINOGRAD) || !vkdnn::groupTransform(params.n, params.c, params.k, params.h, params.w, params.groups) || params.fc != params.c / params.groups || params.dh != 1 || params.dw != 1 || params.ph != 1 || params.pw != 1)) { return vkdnnErrorNotSupported; }
    // F(2,3) keeps both transforms dyadic on the stride-one reduction.
    const bool shortTransform = context->properties.vendorID == 0x1002 && params.dh == 1 && params.dw == 1
        && params.ph == 1 && params.pw == 1 && params.h == params.oh && params.w == params.ow;
    const uint32_t components = shortTransform ? 16 : 36;
    const bool wideGeometry = params.c >= 32 && params.k >= (shortTransform ? 16u : 32u) && (grouped || uint64_t(params.oh) * params.ow * params.n >= 256) && supportsWinogradTransform(context, x, w, y, params, grouped);
    if (!wideGeometry) { return vkdnnErrorNotSupported; }
    const uint64_t wideTiles = shortTransform ? uint64_t((params.oh + 1) / 2) * ((params.ow + 1) / 2) * params.n : uint64_t(winogradExtent(params.oh, params.dh)) * winogradExtent(params.ow, params.dw) * params.n;
    const uint32_t wideBlocks = uint32_t((wideTiles + 31) / 32);
    const uint32_t wideParts = std::max(1u, (wideBlocks + 23) / 24);
    const uint32_t widePasses = (wideBlocks + wideParts - 1) / wideParts;
    const uint64_t wideTransforms = uint64_t(wideParts) * widePasses * 32 * (params.c + params.k);
    // A partial 64-channel panel can cost more than several compact panels.
    // Keep the full tile when neither axis saves any work.
    const uint32_t inputs = params.fc, outputs = params.k / params.groups;
    const auto blocks = [&](uint32_t rows, uint32_t cols)
    {
        return uint64_t((inputs + rows - 1) / rows) * ((outputs + cols - 1) / cols);
    };
    uint32_t rows = 64, cols = 64;
    if (shortTransform || (grouped && context->properties.vendorID == 0x10de))
    {
        const auto full = blocks(rows, cols);
        // Compact 40-channel tiles must not add workgroups. The 32-channel tiles halve
        // the products per group, so permit up to 50% more groups.
        if (blocks(40, 40) <= full)
        {
            rows = 40;
            cols = 40;
        }
        else if (blocks(40, 48) <= full)
        {
            rows = 40;
            cols = 48;
        }
        else if (blocks(48, 40) <= full)
        {
            rows = 48;
            cols = 40;
        }
        else if (blocks(64, 32) * 2 <= full * 3) { cols = 32; }
        else if (blocks(32, 64) * 2 <= full * 3) { rows = 32; }
    }
    const uint64_t wideGrid = uint64_t(wideParts) * components * params.groups * blocks(rows, cols);
    const uint64_t wideElements = wideTransforms * components + uint64_t(params.fc) * params.k * components * wideParts;
    const bool wideEligible = wideElements <= capacity && wideGrid <= gridLimit && (wideTransforms + 63) / 64 <= gridLimit && (params.count / 9 + 63) / 64 <= gridLimit && (!context->convolutionPartial || context->convolutionPartial->size <= limits.maxStorageBufferRange);
    if (!wideEligible)
    {
        return vkdnnErrorNotSupported;
    }
    if (query)
    {
        return vkdnnSuccess;
    }
    static constexpr uint32_t transformShort32[] =
#include "winograd_filter_transform_f23_spv.inc"
        ;
    static constexpr uint32_t transformShort64[] =
#include "winograd_filter_transform_f23_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary transformShort[] = { transformShort32, transformShort64 };
    static constexpr uint32_t transform32[] =
#include "winograd_filter_transform_spv.inc"
        ;
    static constexpr uint32_t transform64[] =
#include "winograd_filter_transform_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary transform[] = { transform32, transform64 };
    static constexpr uint32_t productShort32[] =
#include "winograd_filter_product_f23_spv.inc"
        ;
    static constexpr uint32_t productShort64[] =
#include "winograd_filter_product_f23_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary productShort[] = { productShort32, productShort64 };
    static constexpr uint32_t product32[] =
#include "winograd_filter_product_spv.inc"
        ;
    static constexpr uint32_t product64[] =
#include "winograd_filter_product_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary product[] = { product32, product64 };
    static constexpr uint32_t foldShort32[] =
#include "winograd_filter_fold_f23_spv.inc"
        ;
    static constexpr uint32_t foldShort64[] =
#include "winograd_filter_fold_f23_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary foldShort[] = { foldShort32, foldShort64 };
    static constexpr uint32_t fold32[] =
#include "winograd_filter_fold_spv.inc"
        ;
    static constexpr uint32_t fold64[] =
#include "winograd_filter_fold_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary fold[] = { fold32, fold64 };
    auto& scratch = context->convolutionPartial;
    const size_t bytes = size_t(wideElements) * sizeof(float);
    if (auto error = reservePartial(context, bytes); error != vkdnnSuccess) { return error; }
    vkdnnMemory_t io[] = { x, w, scratch, scratch };
    auto stage = params;
    auto runStage = [&](const vkdnn::ShaderBinary* code, uint64_t groups, uint32_t variant)
    {
        const uint32_t width = uint32_t(std::min<uint64_t>(groups, limits.maxComputeWorkGroupCount[0]));
        return dispatchBuffers(context, io, 4, code, &stage, sizeof(stage), width, uint32_t((groups - 1) / width + 1), variant);
    };
    stage.fc = wideParts * widePasses * 32;
    const uint32_t transformSpec = (params.dh == 1 && params.dw == 1 && params.ph == 1 && params.pw == 1) ? (params.ow | (params.oh << 12)) : 0u;
    auto status = runStage(shortTransform ? transformShort : transform, (wideTransforms + 63) / 64, shortTransform ? 0 : transformSpec);
    if (status != vkdnnSuccess)
    {
        return status;
    }
    // The transform reads all channels. The product and inverse transform
    // use mode for convolution groups and groups for reduction partitions.
    stage.mode = params.groups;
    stage.groups = wideParts;
    stage.cOffset = uint32_t(wideTransforms * components);
    // The short transform also fills all 128 lanes in a 64x32 or 32x64 product.
    const bool fullPanel = (rows == 64 && cols == 64) || (shortTransform && rows * cols == 2048);
    const uint32_t completeFlag = (inputs % rows == 0 && outputs % cols == 0 && fullPanel) ? (1u << 24) : 0u;
    status = runStage(shortTransform ? productShort : product, wideGrid, widePasses | (rows << 8) | (cols << 16) | completeFlag);
    if (status != vkdnnSuccess)
    {
        return status;
    }
    io[2] = y;
    stage.fc = stage.cOffset;
    stage.cOffset = params.cOffset;
    return runStage(shortTransform ? foldShort : fold, (params.count / 9 + 63) / 64, 0);
}
// Three non-overlapping matrices share the partial buffer. The 36 components
// are independent batches with an individual transformed kernel matrix.
// Enough spatial tiles amortize the filter transform without a padded border.
static bool amdValidWinograd(const ConvolutionParams& p)
{
    // Full channel panels amortize the input transform across more filters on shorter images.
    const uint64_t sites = uint64_t(p.n) * p.oh * p.ow;
    const bool wide = p.c % 32 == 0 && p.k > 128 && p.k <= 256 && p.k % 32 == 0 && sites >= 2048;
    return p.op == uint32_t(ConvolutionOperation::Forward) && p.mode == VKDNN_CROSS_CORRELATION && p.groups == 1
        && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1 && !p.ph && !p.pw
        && p.oh >= 8 && p.ow >= 8
        && ((p.c >= 32 && p.c <= 96 && p.k >= 48) || (p.c >= 16 && p.c < 32 && p.c % 8 == 0 && p.k == 32))
        && ((p.k <= 128 && sites >= 8192) || wide) && p.alpha == 1 && p.beta == 0;
}

static vkdnnError_t wideImage(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& params, bool query, bool packImages = false)
{
    const auto& limits = context->properties.limits;
    const uint32_t groups = params.groups;
    const bool grouped = groups > 1;
    if (!groups || (grouped && !packImages && (!vkdnn::groupImageGeometry(params.n, params.c, params.k, params.h, params.w, groups) || params.fc != params.c / groups || params.dh != 1 || params.dw != 1 || params.ph != 1 || params.pw != 1))) { return vkdnnErrorNotSupported; }
    if (params.op > uint32_t(ConvolutionOperation::BackwardData) || params.alpha == 0 || params.c < (params.dh == 1 && params.dw == 1 ? 8u : 64u) || params.k < (params.dh == 1 && params.dw == 1 ? 16u : 64u) || params.n < 1 || x == y || w == y || !supportsWinogradTransform(context, x, w, y, params, grouped, packImages)
        || (context->convolutionPartial && context->convolutionPartial->size > limits.maxStorageBufferRange))
    {
        return vkdnnErrorNotSupported;
    }
    vkdnnMemory_t buffers[] = { x, w, y };
    auto t = winogradImageParams(params, buffers, params.dh, params.dw);
    // Each group owns an independent matrix in every transform component.
    t.c /= groups;
    t.k /= groups;
    // Flatten groups and batches for F(2,3). Path 6 masks partial tiles
    // and needs only the transformed filters in scratch. Keep the existing
    // NVIDIA eligibility independent from the AMD stride-one geometry.
    const bool nvidiaGrouped = grouped && t.c <= 128 && t.k <= 128 && context->properties.vendorID == 0x10de;
    const bool nvidiaValid = !grouped && params.op == uint32_t(ConvolutionOperation::Forward) && context->properties.vendorID == 0x10de
        && t.dh == 1 && t.dw == 1 && t.ph == 0 && t.pw == 0 && t.c <= 128 && t.k <= 128 && t.oh >= 32 && t.ow >= 32;
    const bool denseValid = deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Amd && amdValidWinograd(params);
    const bool shortPlane = context->properties.vendorID == 0x1002 && t.dh == 1 && t.dw == 1 && t.ph == 1 && t.pw == 1 && t.h == t.oh && t.w == t.ow && uint64_t(t.h) * t.w <= 256 && std::max(t.c, t.k) > 256 && t.c <= 512 && t.k <= 512 && !grouped;
    packImages = packImages || shortPlane;
    const bool amdFused = context->properties.vendorID == 0x1002 && t.dh == 1 && t.dw == 1
        && t.ph == 1 && t.pw == 1 && t.h == t.oh && t.w == t.ow && t.c <= 512 && t.k <= 256;
    if ((nvidiaGrouped || nvidiaValid || amdFused || denseValid || packImages) && limits.maxComputeSharedMemorySize >= 32768 && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeWorkGroupInvocations >= 256)
    {
        // Four extra output channels can eliminate an entire pass over the input tiles.
        const bool extended = amdFused && params.op == uint32_t(ConvolutionOperation::BackwardData) && t.h * t.w >= 2048 && t.k <= 5 * 36 && (t.k + 35) / 36 < (t.k + 31) / 32;
        const uint32_t panel = extended ? 36 : 32;
        const uint32_t blocks = (t.k + panel - 1) / panel;
        uint64_t count = uint64_t(groups) * blocks * ((t.c + 7) / 8) * 8 * panel;
        const uint32_t imagesPerGrid = packImages ? params.n : 1;
        uint64_t tiles = (uint64_t((t.ow + 1) / 2) * ((t.oh + 1) / 2) * imagesPerGrid + 31) / 32;
        if (count * 64 <= limits.maxStorageBufferRange && (count + 255) / 256 <= limits.maxComputeWorkGroupCount[0] && tiles <= limits.maxComputeWorkGroupCount[0] && uint64_t(blocks) * params.n * groups <= limits.maxComputeWorkGroupCount[1])
        {
            if (query)
            {
                return vkdnnSuccess;
            }
            if (auto error = reservePartial(context, count * 64); error != vkdnnSuccess)
            {
                return error;
            }
            static constexpr uint32_t f32[] =
#include "narrow_fused_spv.inc"
                ;
            static constexpr uint32_t f64[] =
#include "narrow_fused_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary fused[] = { f32, f64 };
            vkdnnMemory_t io[] = { buffers[0], buffers[1], buffers[2], context->convolutionPartial };
            static constexpr uint32_t stream32[] =
#include "narrow_stream_filter_spv.inc"
                ;
            static constexpr uint32_t stream64[] =
#include "narrow_stream_filter_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary streamed[] = { stream32, stream64 };
            // Paths 5 and 6 must agree on the transformed filter layout.
            // Narrow output panels benefit from streaming when enough independent tiles hide load latency.
            const bool streamForward = params.op == uint32_t(ConvolutionOperation::Forward) && (t.k >= 48 || (t.k >= 20 && t.c <= 80 && tiles * blocks * params.n * groups >= 192));
            const bool streamGradient = params.op == uint32_t(ConvolutionOperation::BackwardData) && (t.k > 40 || t.c <= 64);
            const bool streamFilter = packImages || ((denseValid || amdFused) && (streamForward || streamGradient));
            static constexpr uint32_t extended32[] =
#include "narrow_extended_spv.inc"
                ;
            static constexpr uint32_t extended64[] =
#include "narrow_extended_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary wider[] = { extended32, extended64 };
            const vkdnn::ShaderBinary* shader = fused;
            if (extended) { shader = wider; }
            else if (streamFilter) { shader = streamed; }
            auto status = dispatchBuffers(context, io, 4, shader, &t, sizeof(t), uint32_t((count + 255) / 256), 1, NARROW_PATH_GROUP_FILTER);
            if (status != vkdnnSuccess)
            {
                return status;
            }
            const bool specializeTransform = deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Amd
                && t.c >= 8 && (t.c >= 48 || t.k <= 32 || grouped)
                && (params.n > 1 || t.k > 32);
            return dispatchBuffers(context, io, 4, shader, &t, sizeof(t), uint32_t(tiles), blocks * (params.n / imagesPerGrid) * groups, NARROW_PATH_GROUP_FORWARD, nullptr, packImages ? imagesPerGrid : uint32_t(specializeTransform), 0, specializeTransform);
        }
    }
    if (packImages) { return vkdnnErrorNotSupported; }
    if (grouped && !vkdnn::groupImageGeometry(params.n, params.c, params.k, params.h, params.w, groups, false))
    {
        return vkdnnErrorNotSupported;
    }
    // Unit stride is implicit in the transform. Pass the group count in sh.
    t.sh = groups;
    const uint32_t m = (winogradExtent(t.oh, t.dh) * winogradExtent(t.ow, t.dw) * params.n + 63) / 64 * 64;
    const uint32_t n = (t.k + 63) / 64 * 64, k = (t.c + 31) / 32 * 32;
    const uint64_t size = (uint64_t(m) * k + uint64_t(n) * k + uint64_t(m) * n) * 36 * 4 * groups;
    const uint64_t grid = uint64_t(limits.maxComputeWorkGroupCount[0]) * limits.maxComputeWorkGroupCount[1];
    if (size > limits.maxStorageBufferRange || (uint64_t(m) + n) * k * 36 * groups > UINT32_MAX || m / 64 > limits.maxComputeWorkGroupCount[0] || n / 64 * 36 * groups > limits.maxComputeWorkGroupCount[1] || std::max({ uint64_t(m) * k, uint64_t(n) * k, uint64_t(m) * n }) * groups / 64 > grid)
    {
        return vkdnnErrorNotSupported;
    }
    if (query)
    {
        return vkdnnSuccess;
    }
    auto& scratch = context->convolutionPartial;
    if (auto error = reservePartial(context, size); error != vkdnnSuccess) { return error; }
    static constexpr uint32_t code32[] =
#include "winograd_image_spv.inc"
        ;
    static constexpr uint32_t code64[] =
#include "winograd_image_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary code[] = { code32, code64 };
    t.n = params.n;
    t.groups = m;
    t.fc = k;
    t.mode = n;
    vkdnnMemory_t io[] = { buffers[0], buffers[1], buffers[2], scratch };
    auto stage = [&](uint32_t count, uint32_t route)
    {
        uint32_t blocks = (count + 63) / 64 * groups;
        auto width = std::min(blocks, limits.maxComputeWorkGroupCount[0]);

        return dispatchBuffers(context, io, 4, code, &t, sizeof(t), width, (blocks - 1) / width + 1, route);
    };
    auto status = stage(m * k, grouped ? WINOGRAD_IMAGE_GROUP_INPUT : WINOGRAD_IMAGE_INPUT);
    if (status != vkdnnSuccess)
    {
        return status;
    }
    status = stage(n * k, grouped ? WINOGRAD_IMAGE_GROUP_FILTER : WINOGRAD_IMAGE_FILTER);
    if (status != vkdnnSuccess)
    {
        return status;
    }
    GemmParams p{};
    p.m = m;
    p.n = n;
    p.k = k;
    p.lda = m;
    p.ldb = n;
    p.ldc = m;
    p.alpha = 1;
    p.bOffset = m * k * 36 * groups;
    p.cOffset = p.bOffset + n * k * 36 * groups;
    vkdnnMemory_t mat[] = { scratch, scratch, scratch };
    status = dispatchBuffers(context, mat, 3, gemmNtRegisterTileSpirv, &p, sizeof(p), m / 64, n / 64 * 36 * groups, GEMM_NT_REGISTER_SAMPLED_INPUT);
    if (status != vkdnnSuccess)
    {
        return status;
    }
    return stage(m * t.k, grouped ? WINOGRAD_IMAGE_GROUP_OUTPUT : WINOGRAD_IMAGE_OUTPUT);
}
// Bound the K reduction per workgroup without multiplying scratch traffic on wide grids.
static uint32_t patchParts(uint64_t blocks, uint32_t depth)
{
    if (depth <= 96 || blocks >= 320 || (blocks >= 160 && depth < 320))
    {
        return 1;
    }
    if (blocks <= 64 && depth >= 320)
    {
        return 8;
    }
    if (blocks <= 128 && depth >= 896)
    {
        return 8;
    }
    if (blocks <= 128 || depth >= 384)
    {
        return 4;
    }
    return 2;
}
// Scalar loads admit incomplete channels. Filter partials are owned by
// (partition, image) or a cross-image partition. The merge applies alpha and beta once.
static vkdnnError_t convolutionScalarPanel(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& params, bool general = false, bool batchPanel = false)
{
    const bool batchFilter = batchPanel && params.op == uint32_t(ConvolutionOperation::BackwardFilter);
    const bool batchForward = batchPanel && params.op == uint32_t(ConvolutionOperation::Forward);
    const bool spatial = general || params.kh == 3;
    const bool sampled = params.sh == 2 && params.kh == 1;
    if (context->properties.vendorID == 0x10de && params.op == uint32_t(ConvolutionOperation::BackwardFilter) && spatial && !general && params.kh == 3 && params.kw == 3 && params.sh == 1 && params.sw == 1 && params.ph == 1 && params.pw == 1 && params.dh == 1 && params.dw == 1 && params.groups > 1 && params.k / params.groups >= 8 && params.k / params.groups <= 96 && params.fc >= 8 && params.fc <= 128 && params.w >= 32 && ((params.fc >= 16 && params.k / params.groups >= 12) || (params.groups >= 8 && uint64_t(params.n) * params.h * params.w > 32768)))
    {
        const uint32_t panels = (params.k / params.groups + 15) / 16, rows = (params.fc + 15) / 16;
        const uint32_t slices = std::min({ 64u, (params.n * params.h * ((params.w + 31) / 32) + 7) / 8, (640u + rows * panels * params.groups - 1) / (rows * panels * params.groups) });
        const uint64_t bytes = uint64_t(slices) * params.count * 4;
        if (slices && bytes <= context->properties.limits.maxStorageBufferRange && slices * params.groups * panels <= context->properties.limits.maxComputeWorkGroupCount[1] && (params.count + 63) / 64 <= context->properties.limits.maxComputeWorkGroupCount[0])
        {
            if (auto error = reservePartial(context, bytes, PartialPolicy::AllowEmpty); error != vkdnnSuccess)
            {
                return error;
            }
            auto scratch = context->convolutionPartial;
            if (scratch && scratch->size >= bytes)
            {
                static constexpr uint32_t stripe32[] =
#include "group_filter_strip_spv.inc"
                    ;
                static constexpr uint32_t stripe64[] =
#include "group_filter_strip_index64_spv.inc"
                    ;
                static constexpr vkdnn::ShaderBinary strip[] = { stripe32, stripe64 };
                vkdnnMemory_t io[] = { x, w, scratch };
                auto e = dispatchBuffers(context, io, 3, strip, &params, sizeof(params), rows, slices * params.groups * panels);
                if (e != vkdnnSuccess)
                {
                    return e;
                }
                auto reduce = params;
                reduce.fc = 0;
                reduce.mode = slices;
                vkdnnMemory_t merge[] = { scratch, scratch, y };
                return dispatchBuffers(context, merge, 3, convolutionPatchPanelSpirv, &reduce, sizeof(reduce), (params.count + 63) / 64, 1, PATCH_MERGE_PARTIALS);
            }
        }
    }
    const auto& code = convolutionScalarSpirv;
    auto stageParams = params;
    if (spatial)
    {
        stageParams.c = params.fc * params.kh * params.kw;
        stageParams.fc = params.groups;
    }
    const uint32_t groupsY = params.groups * ((params.k / params.groups + 63) / 64);
    const auto area = params.oh * params.ow;
    const auto columns = params.op == uint32_t(ConvolutionOperation::Forward) ? params.k : params.c;
    // Large grouped patches already provide enough independent work.
    // A split requires one merge workgroup per 64 output values.
    const auto patchBlocks = uint64_t(params.n) * groupsY * ((area + 63) / 64);
    const bool groupedSplit = (params.fc >= 64 || (params.fc >= 32 && patchBlocks < 224)) && area <= 4096 && uint64_t(params.count) <= uint64_t(context->properties.limits.maxComputeWorkGroupCount[0]) * 64;
    // Combine short planes to keep 64-site tiles full. Long planes already
    // have enough independent tiles without remapping their image index.
    const bool packValid = deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Amd && params.groups == 1 && params.fc >= 32 && params.k >= 32 && params.kh == 3 && params.kw == 3 && params.sh == 1 && params.sw == 1 && !params.ph && !params.pw && params.dh == 1 && params.dw == 1 && area <= 768;
    const bool packBand = general && deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::Forward)
        && params.groups == 1 && params.kh == 1 && params.kw == 7 && !params.ph && params.pw == 3 && params.dh == 1 && params.dw == 1 && params.sh == 1 && params.sw == 1
        && params.c >= 128 && params.c <= 256 && params.k >= 96 && params.k <= 160 && params.n >= 2 && params.n <= 4 && area >= 2048 && area <= 4096;
    const bool packImages = packBand || (batchForward && params.n > 1 && (packValid || area <= 384 || (area <= 768 && stageParams.c >= 1536)));
    uint32_t generalParts = general ? patchParts(patchBlocks, stageParams.c) : 1;
    if (packImages)
    {
        const uint32_t grid = groupsY * ((params.n * area + 63) / 64);
        generalParts = std::min({ 32u, (720u + grid - 1) / grid, (stageParams.c + 63) / 64 });
    }
    if (packBand) { generalParts = 4; }
    // With enough output tiles a split only adds scratch traffic and a merge.
    // A sampled 3x3 patch has a deeper reduction than a dense 1x1 projection.
    const bool splitDense = params.groups == 1 ? params.fc > 32 && patchBlocks < 320 : groupedSplit;
    if (batchForward && area < 4 && (!packImages || generalParts <= 1)) { return vkdnnErrorNotSupported; }
    const bool splitPatch = spatial && params.op == uint32_t(ConvolutionOperation::Forward) && (general ? generalParts > 1 : splitDense);
    const bool narrow = splitPatch || (!spatial && !sampled && params.op <= uint32_t(ConvolutionOperation::BackwardData) && (params.op == uint32_t(ConvolutionOperation::BackwardData) || params.c >= 256) && params.n * ((area + 63) / 64) * ((columns + 63) / 64) < 160);
    if (params.op <= uint32_t(ConvolutionOperation::BackwardData) && !narrow)
    {
        vkdnnMemory_t io[] = { x, w, y };
        const auto cols = params.op == uint32_t(ConvolutionOperation::Forward) ? params.k : params.c;
        uint32_t variant = params.op == uint32_t(ConvolutionOperation::Forward) ? POINT_VARIANT_FORWARD : POINT_VARIANT_DX;
        if (variant == POINT_VARIANT_FORWARD && params.c % 32 == 0 && params.k % 64 == 0) { variant = POINT_VARIANT_ALIGNED; }
        if (sampled) { variant = POINT_VARIANT_SAMPLED_FORWARD; }
        if (spatial) { variant = general ? POINT_VARIANT_GENERAL_FORWARD : POINT_VARIANT_PATCH_FORWARD; }
        // A complete reduction tile and aligned filter rows allow four-wide weight reads.
        if (variant == POINT_VARIANT_PATCH_FORWARD && params.sh == 2 && params.c % 32 == 0 && params.groups == 1 && params.bOffset % 4 == 0) { variant = POINT_VARIANT_SPATIAL_POINT; }
        return dispatchBuffers(context, io, 3, code, &stageParams, sizeof(params), (area + 63) / 64, params.n * (spatial ? groupsY : (cols + 63) / 64), variant);
    }
    uint32_t chunks = 1;
    if (params.op == uint32_t(ConvolutionOperation::BackwardFilter))
    {
        const uint32_t blocks = ((stageParams.c + 63) / 64) * groupsY * params.n;
        while (chunks < 32 && chunks * blocks < 320 && chunks * 128 <= area) { chunks *= 2; }
        // Split long spatial reductions on mid-sized grids to limit the time per workgroup.
        const uint32_t minBlocks = area >= 896 ? 320u : 512u;
        if (!general && context->properties.vendorID == 0x10de && params.groups == 1 && params.sh == 2 && params.kh == 3 && area >= 768 && blocks >= minBlocks && blocks < 1024)
        {
            chunks = 2;
        }
        if (params.groups > 1 && params.fc >= 96 && area >= 1024 && params.k / params.groups >= 64) { chunks = 4; }
    }
    if (general && deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.groups > 1 && params.n <= 2 && params.kh == 7 && params.kw == 7 && params.fc >= 64 && params.k / params.groups >= 32 && area >= 512 && area <= 1024) { chunks = std::max(chunks, 2u); }
    // On short grouped planes one image cannot fill a reduction tile.
    // Combine images before accumulating the weight gradients.
    const bool amdFilter = general && params.dh == 1 && params.dw == 1 && deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Amd
        && params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.sh == 1 && params.sw == 1;
    // Split long reductions over three independent spatial partitions per image.
    const bool groupedPanel = amdFilter && params.groups > 1 && params.n <= 4 && params.fc >= 64 && params.fc <= 128
        && params.k / params.groups > 32 && params.k / params.groups <= 48 && params.kh == 7 && params.kw == 7
        && area >= 512 && area <= 1024 && context->properties.limits.maxComputeSharedMemorySize >= 16 * (32 + 12) * 4 * sizeof(float)
        && uint64_t(params.n) * 3 * params.groups <= context->properties.limits.maxComputeWorkGroupCount[1];
    const bool shortGroupedPlane = amdFilter && params.groups > 1 && params.n >= 16 && area <= 32 && params.kh * params.kw >= 36;
    // Spread long planes from small batches over more workgroups.
    const bool longPlane = amdFilter && params.groups == 1 && params.n == 2 && area >= 3000 && area <= 4096
        && params.c >= 80 && params.kh * params.kw >= 12;
    if (longPlane) { chunks = 8; }
    // Split long valid 8x8 reductions while retaining the four-tap input reuse.
    if (amdFilter && params.groups == 1 && params.n == 2 && params.kh == 8 && params.kw == 8 && !params.ph && !params.pw
        && params.c >= 64 && params.k >= 64 && area >= 1024 && area <= 2048)
    {
        chunks = 2;
    }
    uint32_t parts = narrow ? 4 : params.n * chunks;
    const bool crossImage = batchFilter && (shortGroupedPlane || params.n == 1 || uint64_t(parts) * params.count >= 4ull * 1024 * 1024 || uint64_t(parts) * groupsY > context->properties.limits.maxComputeWorkGroupCount[1]);
    // Stage a short plane in LDS. Large filters also amortize multiple
    // gradient strips over the same padded input.
    const auto& tileLimits = context->properties.limits;
    const bool amdStrideFilter = crossImage && deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Amd
        && params.groups == 1 && params.sh == 2 && params.sw == 2 && params.kh >= 5 && params.kw >= 5;
    const bool smallGroupPlane = general && params.op == uint32_t(ConvolutionOperation::BackwardFilter)
        && deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Amd && params.groups > 1
        && params.k / params.groups >= 4 && params.k / params.groups <= 8 && params.sh == 1 && params.sw == 1
        && params.dh == 1 && params.dw == 1 && params.ph > 0 && params.kh >= 8 && params.kw >= 8 && params.kh <= 11 && params.kw <= 11
        && area > 144 && area <= 512 && params.ow <= 32 && params.n >= 16 && params.c <= tileLimits.maxComputeWorkGroupCount[0]
        && params.ph < params.kh && params.pw < params.kw
        && ((params.h + 2ull * params.ph) * (params.w + 2ull * params.pw) + 8ull * area) * sizeof(float) <= tileLimits.maxComputeSharedMemorySize;
    const bool wideGroup = general && params.op == uint32_t(ConvolutionOperation::BackwardFilter)
        && deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Amd && params.groups > 1
        && params.k / params.groups <= 36 && params.k / params.groups >= 24 && params.sh == 2 && params.sw == 2
        && params.dh == 1 && params.dw == 1 && !params.ph && !params.pw && params.kh >= 9 && params.kw >= 9
        && params.kh <= 11 && params.kw <= 11 && area > 144 && params.ow <= 32 && params.n >= 16 && params.c <= tileLimits.maxComputeWorkGroupCount[0]
        && (uint64_t(params.h) * params.w + 36ull * params.ow) * sizeof(float) <= tileLimits.maxComputeSharedMemorySize;
    const bool groupPlane = wideGroup || smallGroupPlane;
    // A full strip also pays off for small batches with many output filters,
    // or a compact filter panel with enough images to fill the device.
    const bool denseStrip = general && params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.sh == 1 && params.sw == 1
        && params.c >= 16 && params.n >= 4 && ((params.k >= 64 && params.kh * params.kw >= 81) || (params.n >= 16 && params.k <= 24 && params.kh * params.kw >= 64));
    const bool stripTile = groupPlane || (deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Amd && params.groups == 1 && (denseStrip || (batchFilter && params.n >= 16 && params.kh * params.kw >= 81)) && params.sh <= 2 && params.sw <= 2 && params.dh == 1 && params.dw == 1 && params.kh <= 11 && params.kw <= 11 && area > 80 && area <= 144 && params.k >= 16 && params.c && params.c <= tileLimits.maxComputeWorkGroupCount[0] && (2 * (params.h + 2ull * params.ph) * (params.w + 2ull * params.pw) + 32 * 33) * sizeof(float) <= tileLimits.maxComputeSharedMemorySize);
    const bool singlePlane = groupPlane || (stripTile && (params.n < 16 || params.c < 16));
    const bool planeTile = stripTile || (amdStrideFilter && params.n >= 32 && params.dh == 1 && params.dw == 1 && params.kh <= 11 && params.kw <= 11 && params.kh * params.kw >= 49 && area <= 80 && params.k >= 16 && params.c && params.c <= tileLimits.maxComputeWorkGroupCount[0] && (2 * (params.h + 2ull * params.ph) * (params.w + 2ull * params.pw) + 32 * area) * sizeof(float) <= tileLimits.maxComputeSharedMemorySize);
    if (crossImage || stripTile)
    {
        // Bound scratch traffic by splitting the entire batch, independent of image boundaries.
        const uint32_t tiles = ((stageParams.c + 63) / 64) * groupsY;
        const uint32_t depthTiles = params.n * ((area + 31) / 32);
        parts = std::min({ 128u, (640u + tiles - 1) / tiles, (depthTiles + 3) / 4 });
        if (planeTile)
        {
            const uint32_t panels = groupPlane ? 1 : (params.k + 31) / 32;
            const uint64_t grid = uint64_t(singlePlane ? params.c : (params.c + 1) / 2) * panels;
            parts = std::min(params.n, uint32_t(1 + 2047 / grid));
            // Limit merge traffic on multi-panel strips and preserve even batch splits.
            if (stripTile && !singlePlane) { parts = std::min(parts, 32u); }
            if (uint64_t(parts) * panels > tileLimits.maxComputeWorkGroupCount[1]) { return vkdnnErrorNotSupported; }
        }
        else if (amdStrideFilter && params.n >= 64)
        {
            parts = std::min(64u, parts * 2);
        }
        if (uint64_t(parts) * groupsY > context->properties.limits.maxComputeWorkGroupCount[1]) { return vkdnnErrorNotSupported; }
    }
    if (groupedPanel) { parts = 3 * params.n; }
    if (splitPatch)
    {
        parts = patchBlocks >= 224 ? 2 : 4;
        if (params.fc >= 160 && patchBlocks < 256) { parts = 8; }
        if (general)
        {
            parts = generalParts;
        }
    }
    if (batchForward || packBand)
    {
        const auto& limits = context->properties.limits;
        if (uint64_t(groupsY) * parts * (packImages ? 1 : params.n) > limits.maxComputeWorkGroupCount[1]
            || (packImages && (area * params.n + 63) / 64 > limits.maxComputeWorkGroupCount[0])
            || params.count > uint64_t(limits.maxComputeWorkGroupCount[0]) * 64) { return vkdnnErrorNotSupported; }
    }
    const size_t bytes = size_t(params.count) * parts * sizeof(float);
    if (bytes <= 256ull * 1024 * 1024 && bytes <= context->properties.limits.maxStorageBufferRange && (params.count + 63) / 64 <= context->properties.limits.maxComputeWorkGroupCount[0])
    {
        auto& scratch = context->convolutionPartial;
        if (auto error = reservePartial(context, bytes, PartialPolicy::AllowEmpty); error != vkdnnSuccess) { return error; }
        if (scratch && scratch->size >= bytes)
        {
            vkdnnMemory_t partial[] = { x, w, scratch };
            auto stage = stageParams;
            stage.groups = parts;
            vkdnnError_t status;
            if (packImages)
            {
                status = dispatchBuffers(context, partial, 3, code, &stage, sizeof(stage), (area * params.n + 63) / 64, groupsY * parts, POINT_VARIANT_BATCH_FORWARD);
            }
            else if (narrow)
            {
                uint32_t variant = params.op == uint32_t(ConvolutionOperation::Forward) ? POINT_VARIANT_SPLIT_FORWARD : POINT_VARIANT_SPLIT_DX;
                if (splitPatch) { variant = POINT_VARIANT_PATCH_SPLIT_FORWARD; }
                status = dispatchBuffers(context, partial, 3, code, &stage, sizeof(stage), (area + 63) / 64, params.n * (splitPatch ? groupsY : (columns + 63) / 64) * parts, general ? POINT_VARIANT_GENERAL_SPLIT_FORWARD : variant);
            }
            else if (groupedPanel)
            {
                stage = params;
                stage.groups = parts;
                status = dispatchBuffers(context, partial, 3, convolutionDwGroupPanelSpirv, &stage, sizeof(stage), (stageParams.c + 127) / 128, parts * params.groups);
            }
            else if (planeTile)
            {
                stage = params;
                stage.groups = parts;
                status = dispatchBuffers(context, partial, 3, convolutionDwPlaneTileSpirv, &stage, sizeof(stage), singlePlane ? params.c : (params.c + 1) / 2, groupPlane ? parts : parts * ((params.k + 31) / 32));
            }
            else if (crossImage)
            {
                status = dispatchBuffers(context, partial, 3, code, &stage, sizeof(stage), (stage.c + 63) / 64, parts * groupsY, POINT_VARIANT_GENERAL_BATCH_DW);
            }
            else
            {
                // A reduction partition contains all images, in batch order.
                stage = stageParams;
                stage.groups = chunks;
                stage.count = params.count * params.n;
                uint32_t variant = params.c % 64 == 0 && params.k % 64 == 0 ? POINT_VARIANT_ALIGNED_DW : POINT_VARIANT_DW;
                if (chunks > 1) { variant = POINT_VARIANT_SPLIT_DW; }
                if (sampled) { variant = POINT_VARIANT_SAMPLED_DW; }
                if (spatial) { variant = general ? POINT_VARIANT_GENERAL_DW : POINT_VARIANT_PATCH_DW; }
                status = dispatchBuffers(context, partial, 3, code, &stage, sizeof(stage), (stageParams.c + 63) / 64, parts * groupsY, variant);
            }
            if (status != vkdnnSuccess)
            {
                return status;
            }
            stage = params;
            stage.fc = 0;
            stage.mode = parts;
            vkdnnMemory_t reduce[] = { scratch, scratch, y };
            return dispatchBuffers(context, reduce, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), (params.count + 63) / 64, 1, uint32_t(PATCH_MERGE_PARTIALS));
        }
    }

    return vkdnnErrorNotSupported;
}

#if defined(VKDNN_WINDOW_TIMING) && defined(_WIN32)
static thread_local bool forcePhaseForward = false;
static thread_local uint64_t phaseDispatches = 0;
// Diagnostic build only. Return the previous interval's actual dispatch count.
extern "C" __declspec(dllexport) uint64_t vkDiagnosticForcePhaseForward(int enabled)
{
    const auto previous = phaseDispatches;
    phaseDispatches = 0;
    forcePhaseForward = enabled != 0;
    return previous;
}
#endif

static uint32_t pointDirection(uint32_t operation, uint32_t forward, uint32_t inputGradient)
{
    return operation == uint32_t(ConvolutionOperation::Forward) ? forward : inputGradient;
}

static vkdnnError_t convolutionCandidate(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& params, const ConvolutionPlan& plan, int implementation = -1, bool scalarOutput = false, bool allowTuning = true)
{
    const uint32_t routeCode = uint32_t(plan.algorithm);
    uint32_t splits = plan.partitionCount ? plan.partitionCount : routeCode;
    const ConvolutionRoutes routes{ params, context->properties.limits, context->preserveFloat32, deviceVendorFromId(context->properties.vendorID) };
    // A valid vertical filter walks contiguous output planes, including partial channel panels.
    if (routes.vendor == DeviceVendor::Amd && routes.panel() && routes.unitStride() && routes.workgroup(0)
        && params.op == uint32_t(ConvolutionOperation::Forward) && params.alpha == 1 && params.beta == 0
        && params.kw == 1 && params.kh >= 6 && params.kh <= 11 && !params.ph && !params.pw && params.dh == 1 && params.dw == 1
        && params.ow == params.w && params.n && params.groups && params.fc >= 16 && params.fc <= 64
        && params.k / params.groups >= 16 && params.k / params.groups <= 96)
    {
        const uint64_t sites = uint64_t(params.ow) * params.oh;
        const uint64_t panels = uint64_t(params.n) * params.groups * ((params.k / params.groups + 7) / 8);
        if (sites >= 4 && (sites + 511) / 512 <= routes.limits.maxComputeWorkGroupCount[0] && panels <= routes.limits.maxComputeWorkGroupCount[1]
            && uint64_t(params.h) * params.w <= (UINT32_MAX - params.aOffset) / params.n / params.c
            && uint64_t(params.k) * params.fc * params.kh <= UINT32_MAX - params.bOffset
            && sites <= (UINT32_MAX - params.cOffset) / params.n / params.k)
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionHorizontalVectorSpirv, &params, sizeof(params), uint32_t((sites + 511) / 512), uint32_t(panels));
        }
    }
    // Accumulate each sampled site in registers when enough sites can fill the GPU.
    if (routes.vendor == DeviceVendor::Amd && routes.panel() && routes.workgroup(0) && params.op == uint32_t(ConvolutionOperation::Forward)
        && params.groups == 1 && params.kh == 1 && (params.kw == 1 || (params.kw <= 11 && params.k <= 16)) && params.sh == 2 && params.sw == 2 && !params.ph && !params.pw && params.dw == 1
        && params.n && params.h && params.w && params.oh && params.ow && params.alpha == 1 && params.beta == 0
        && params.c >= 8 && params.c <= 64 && params.k >= 8 && params.k <= 32 && uint64_t(params.n) * params.oh * params.ow >= 1024
        && params.n <= routes.limits.maxComputeWorkGroupCount[1] && uint64_t(params.h) * params.w <= (UINT32_MAX - params.aOffset) / params.n / params.c
        && params.c * params.k * params.kw <= UINT32_MAX - params.bOffset && uint64_t(params.oh) * params.ow <= (UINT32_MAX - params.cOffset) / params.n / params.k)
    {
        const uint32_t tiles = (params.oh * params.ow + 127) / 128;
        if (tiles <= routes.limits.maxComputeWorkGroupCount[0])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionHorizontalVectorSpirv, &params, sizeof(params), tiles, params.n);
        }
    }
    // Each gradient contributes to four stride phases. Share the weights across four images.
    const uint64_t phaseArea = uint64_t(params.h) * params.w;
    const bool shortPhasePlane = params.groups == 1 && params.c >= 96 && params.c <= 160 && params.c % 4 == 0 && params.k >= 48 && params.k <= 80
        && params.h % 2 == 0 && params.w % 2 == 0 && phaseArea >= 256 && phaseArea <= 512;
    const bool shortPhaseReduction = params.groups && params.fc >= 16 && params.fc <= 32 && params.k / params.groups >= 8 && params.k / params.groups <= 40
        && phaseArea >= 128 && phaseArea <= 8192;
    const bool squarePhase = params.kh == 5 && params.kw == 5 && params.ph == 2 && params.pw == 2 && (shortPhasePlane || shortPhaseReduction);
    const bool validPhase = params.kh == 5 && params.kw == 5 && !params.ph && !params.pw && params.groups == 1
        && params.c >= 16 && params.c <= 32 && params.k >= 32 && params.k <= 64 && phaseArea >= 1024 && phaseArea <= 4096;
    const bool tallPhase = params.kh == 9 && params.kw == 4 && params.ph == 4 && params.pw == 1 && params.groups == 1
        && params.c >= 64 && params.c <= 128 && params.k >= 16 && params.k <= 48 && phaseArea >= 512 && phaseArea <= 2048;
    if (routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::BackwardData) && (squarePhase || tallPhase || validPhase)
        && params.n >= 32 && params.n <= 128 && params.n % 4 == 0 && params.mode == VKDNN_CROSS_CORRELATION && context->preserveFloat32
        && params.alpha == 1 && params.beta == 0 && params.sh == 2 && params.sw == 2
        && params.dh == 1 && params.dw == 1 && params.oh && params.ow && routes.workgroup(0)
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.cOffset) / params.w
        && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - params.aOffset
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.bOffset) / params.ow)
    {
        const uint32_t sites = (params.n / 4) * ((params.h + 1) / 2) * ((params.w + 1) / 2);
        const uint32_t channelTile = 3;
        const uint32_t panels = params.groups * ((params.fc + channelTile - 1) / channelTile);
        if ((sites + 127) / 128 <= routes.limits.maxComputeWorkGroupCount[0] && panels <= routes.limits.maxComputeWorkGroupCount[1])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionDxPhaseQuadSpirv, &params, sizeof(params), (sites + 127) / 128, panels);
        }
    }
    // Reuse each vertical sample across eight adjacent output channels.
    const bool groupedTriplet = params.kh == 3 && params.groups > 1 && params.fc >= 8 && params.fc <= 32 && params.fc % 8 == 0
        && params.k / params.groups >= 8 && params.k / params.groups <= 16 && (params.k / params.groups) % 8 == 0
        && (params.op == uint32_t(ConvolutionOperation::Forward) || params.op == uint32_t(ConvolutionOperation::BackwardData));
    const bool verticalFive = params.kh == 5 && params.groups == 1 && params.op == uint32_t(ConvolutionOperation::Forward)
        && params.fc >= 16 && params.fc <= 48 && params.k >= 8 && params.k <= 48 && params.k % 8 == 0;
    if (routes.vendor == DeviceVendor::Amd && routes.panel() && routes.unitStride() && routes.workgroup(0)
        && (groupedTriplet || verticalFive) && params.kw == 1 && params.ph == params.kh / 2 && !params.pw && params.dh == 1 && params.dw == 1
        && params.n && params.h && params.w && params.w % 4 == 0 && params.h == params.oh && params.w == params.ow
        && params.alpha == 1 && params.beta == 0 && uint64_t(params.n) * (std::max(params.c, params.k) / 8) <= routes.limits.maxComputeWorkGroupCount[1])
    {
        const bool dx = params.op == uint32_t(ConvolutionOperation::BackwardData);
        const uint32_t in = dx ? params.k : params.c;
        const uint32_t out = dx ? params.c : params.k;
        const uint32_t srcOffset = dx ? params.bOffset : params.aOffset;
        const uint32_t filterOffset = dx ? params.aOffset : params.bOffset;
        const uint64_t area = uint64_t(params.h) * params.w;
        if (area <= (UINT32_MAX - srcOffset) / params.n / in && area <= (UINT32_MAX - params.cOffset) / params.n / out
            && uint64_t(params.k) * params.fc * params.kh <= UINT32_MAX - filterOffset && (area + 511) / 512 <= routes.limits.maxComputeWorkGroupCount[0])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionHorizontalVectorSpirv, &params, sizeof(params), uint32_t((area + 511) / 512), params.n * (out / 8));
        }
    }
    // Four adjacent sites share filter loads on aligned, long reductions.
    const bool vectorGradient = params.k > 48 && params.k <= 96 && params.c >= 48 && params.w % 8 == 0
        && (params.bOffset | params.cOffset) % 4 == 0 && uint64_t(params.h) * params.w >= 16384;
    const uint32_t gradientSites = vectorGradient ? 512 : 128;
    if (routes.vendor == DeviceVendor::Amd && params.groups == 1 && params.dh == 1 && params.dw == 1 && context->preserveFloat32 && params.mode == VKDNN_CROSS_CORRELATION && routes.workgroup(0)
        && params.op == uint32_t(ConvolutionOperation::BackwardData) && params.alpha == 1 && params.beta == 0
        && params.kh == 3 && params.kw == 3 && params.ph == 1 && params.pw == 1 && params.sh == 2 && params.sw == 2
        && params.c >= 24 && params.c <= 96 && params.c % 8 == 0 && params.k >= 16
        && (vectorGradient || (params.k <= 48 && ((params.k <= 32 && uint64_t(params.n) * params.h * params.w >= 65536) || (params.c <= 32 && uint64_t(params.h) * params.w >= 16384))))
        && params.n && params.w && params.h && params.w % 2 == 0 && params.h % 2 == 0 && params.ow == params.w / 2 && params.oh == params.h / 2
        && uint64_t(params.n) * (params.c / 8) <= routes.limits.maxComputeWorkGroupCount[1]
        && uint64_t(params.c) * params.k * 9 <= UINT32_MAX - params.aOffset
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.bOffset) / params.ow
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.cOffset) / params.w
        && (params.oh * params.ow - 1) / gradientSites < routes.limits.maxComputeWorkGroupCount[0])
    {
        vkdnnMemory_t io[] = { x, w, y };
        return dispatchBuffers(context, io, 3, convolutionDxPhaseQuadSpirv, &params, sizeof(params), (params.oh * params.ow - 1) / gradientSites + 1, params.n * (params.c / 8));
    }
    auto dispatchPointPlane = [&]()
    {
        static constexpr uint32_t point32[] =
#include "point_plane_vector_spv.inc"
            ;
        static constexpr uint32_t point64[] =
#include "point_plane_vector_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary pointPlane[] = { point32, point64 };
        vkdnnMemory_t io[] = { x, w, y };
        return dispatchBuffers(context, io, 3, pointPlane, &params, sizeof(params), (params.h * params.w + 127) / 128, params.n * ((params.k + 63) / 64));
    };
    // Multiple images fill the 128-pixel vector grid even on short planes.
    if (routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::Forward) && params.groups == 1
        && params.fc == params.c && params.dh == 1 && params.dw == 1 && context->preserveFloat32
        && params.alpha == 1 && params.beta == 0 && params.mode == VKDNN_CROSS_CORRELATION
        && params.kh == 1 && params.kw == 1 && routes.unitStride() && !params.ph && !params.pw
        && params.n >= 4 && params.n <= 128 && params.c >= 128 && params.c <= 256 && params.k >= 128 && params.k <= 256
        && (params.c | params.k) % 64 == 0 && (params.aOffset | params.cOffset) % 4 == 0 && x != y && w != y
        && params.h && params.w && params.h == params.oh && params.w == params.ow && routes.workgroup(6272))
    {
        const auto area = uint64_t(params.h) * params.w;
        if (area % 4 == 0 && area <= 16384 && area * params.n >= 8192
            && area * params.n * params.c <= UINT32_MAX - params.aOffset && area * params.n * params.k <= UINT32_MAX - params.cOffset
            && params.c * params.k <= UINT32_MAX - params.bOffset && (area + 127) / 128 <= routes.limits.maxComputeWorkGroupCount[0]
            && params.n * (params.k / 64) <= routes.limits.maxComputeWorkGroupCount[1])
        {
            return dispatchPointPlane();
        }
    }
    // Aligned stride-two depthwise gradients write complete pairs of rows.
    if (routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::BackwardData) && routes.panel() && routes.workgroup(16896)
        && params.groups == params.c && params.c == params.k && params.fc == 1 && params.kh == 1 && params.kw == 1
        && params.sh == 2 && params.sw == 2 && !params.ph && !params.pw && params.n && params.k && params.oh && params.ow
        && params.h % 2 == 0 && params.w % 4 == 0 && params.h / 2 == params.oh && params.w / 2 == params.ow
        && params.alpha == 1 && params.beta == 0 && params.cOffset % 4 == 0 && params.k <= UINT32_MAX - params.aOffset
        && uint64_t(params.oh) * params.ow <= (UINT32_MAX - params.bOffset) / params.k / params.n
        && uint64_t(params.h) * params.w <= (UINT32_MAX - params.cOffset) / params.c / params.n)
    {
        const uint32_t gx = (params.oh * params.ow / 2 - 1) / 128 + 1;
        const uint32_t gy = params.n * params.c;
        if (gx <= routes.limits.maxComputeWorkGroupCount[0] && gy <= routes.limits.maxComputeWorkGroupCount[1])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), gx, gy, POINT_VARIANT_DEPTHWISE_EXPAND_ROWS);
        }
    }
    // Reuse four adjacent samples across two output rows. For short reductions
    // this avoids the transform and its rounding error on large feature maps.
    const bool slidingDx = params.op == uint32_t(ConvolutionOperation::BackwardData) && params.c >= 8 && params.c <= 48
        && params.k >= 8 && params.k <= 32 && (phaseArea >= 16384 || (params.n >= 16 && phaseArea >= 1024))
        && params.kh == 3 && params.kw == 3 && params.ph == 1 && params.pw == 1 && params.h == params.oh && params.w == params.ow
        && params.h % 2 == 0 && params.w % 4 == 0;
    // Small valid images and single-image wide filters are cheaper on the existing patch path.
    const bool slidingForward = params.op == uint32_t(ConvolutionOperation::Forward) && params.c >= 3 && params.k >= 16
        && params.kh == params.kw && params.ph == params.pw && params.ph <= params.kh / 2 && params.oh && params.ow
        && params.h >= params.oh && params.w >= params.ow
        && (phaseArea >= 768 || (phaseArea >= 384 && params.n >= 32 && params.c <= 16 && params.ph))
        && (params.ph || params.n >= 2)
        && ((params.kh == 3 && params.c <= 32 && params.k <= 64)
            || (params.kh >= 4 && params.kh <= 5 && params.c <= 8 && params.k <= 128 && phaseArea >= 2048 && params.n >= 2 && phaseArea * params.n >= 16384));
    if (routes.vendor == DeviceVendor::Amd && (slidingDx || slidingForward) && routes.dense() && routes.unitStride() && x != y && w != y
        && params.alpha == 1 && params.beta == 0 && params.n && routes.workgroup(0))
    {
        const uint32_t outputs = slidingDx ? params.c : params.k;
        const uint32_t depth = slidingDx ? params.k : params.c;
        const uint64_t tiles = ((uint64_t(params.ow) + 3) / 4) * ((uint64_t(params.oh) + 1) / 2);
        const uint64_t gx = (tiles + 127) / 128;
        const uint64_t gy = uint64_t(params.n) * ((outputs + 3) / 4);
        const auto inputOffset = slidingDx ? params.bOffset : params.aOffset;
        const auto weightOffset = slidingDx ? params.aOffset : params.bOffset;
        if (gx <= routes.limits.maxComputeWorkGroupCount[0] && gy <= routes.limits.maxComputeWorkGroupCount[1]
            && phaseArea <= (UINT32_MAX - inputOffset) / depth / params.n && phaseArea <= (UINT32_MAX - params.cOffset) / outputs / params.n
            && depth * outputs * params.kh * params.kw <= UINT32_MAX - weightOffset)
        {
            auto stage = params;
            stage.aOffset = weightOffset;
            stage.bOffset = inputOffset;
            vkdnnMemory_t io[] = { slidingDx ? x : w, slidingDx ? w : x, y };
            return dispatchBuffers(context, io, 3, convolutionSlidingRowsSpirv, &stage, sizeof(stage), uint32_t(gx), uint32_t(gy));
        }
    }
    // F(2x2, 3x3) keeps four filters and a single spatial tile in registers.
    if (routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::Forward)
        && params.nan == CONV_ALGO_DIRECT && routes.dense() && routes.unitStride() && params.alpha == 1 && params.beta == 0
        && params.kh == 3 && params.kw == 3 && params.ph == 1 && params.pw == 1
        && params.c >= 16 && params.c <= 48 && params.k >= 4 && params.k <= 16 && params.k % 4 == 0
        && params.oh == params.h && params.ow == params.w && params.h >= 32 && params.w >= 32 && params.h % 2 == 0 && params.w % 2 == 0
        && uint64_t(params.h) * params.w >= 4096 && routes.workgroup(0)
        && uint64_t(params.n) * (params.k / 4) <= routes.limits.maxComputeWorkGroupCount[1]
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.aOffset) / params.w
        && uint64_t(params.k) * params.fc * 9 <= UINT32_MAX - params.bOffset
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.cOffset) / params.ow)
    {
        const uint64_t tiles = (uint64_t(params.oh) * params.ow + 511) / 512;
        if (tiles <= routes.limits.maxComputeWorkGroupCount[0])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionNarrowWinogradSpirv, &params, sizeof(params), uint32_t(tiles), params.n * (params.k / 4));
        }
    }
    if (routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::BackwardData) && routes.dense() && routes.unitStride()
        && params.kh == 1 && params.kw == 3 && !params.ph && !params.pw && params.alpha == 1 && params.beta == 0
        && params.c >= 16 && params.c <= 32 && params.c % 8 == 0 && params.k >= 32 && params.k <= 64 && params.n >= 16
        && params.w >= 4 && params.w % 4 == 0 && params.h && params.ow == params.w - 2 && params.oh == params.h && routes.workgroup(0)
        && uint64_t(params.n) * (params.c / 8) <= routes.limits.maxComputeWorkGroupCount[1]
        && uint64_t(params.n) * params.k * params.h <= (UINT32_MAX - params.bOffset) / params.ow
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.cOffset) / params.w
        && params.k * params.c * 3 <= UINT32_MAX - params.aOffset)
    {
        const uint32_t tiles = (params.h * params.w - 1) / 512 + 1;
        if (tiles <= routes.limits.maxComputeWorkGroupCount[0])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionHorizontalVectorSpirv, &params, sizeof(params), tiles, params.n * (params.c / 8));
        }
    }
    // Horizontal subsampling shares eleven samples across three columns and six filters.
    // Vertical subsampling keeps the contiguous four-column, eight-filter layout.
    // The Y grid repeats the batch for each input-channel partition.
    auto splitForwardChannels = [&](const vkdnn::ShaderBinary* kernel, uint64_t tiles, uint64_t panels, uint32_t parts) -> vkdnnError_t
    {
        const uint64_t bytes = uint64_t(params.count) * parts * sizeof(float);
        if (!params.count || !tiles || tiles > routes.limits.maxComputeWorkGroupCount[0] || panels * parts > routes.limits.maxComputeWorkGroupCount[1]
            || bytes > routes.limits.maxStorageBufferRange || (params.count - 1) / 64 >= routes.limits.maxComputeWorkGroupCount[0]) { return vkdnnErrorNotSupported; }
        if (auto error = reservePartial(context, size_t(bytes), PartialPolicy::AllowEmpty); error != vkdnnSuccess) { return error; }
        auto scratch = context->convolutionPartial;
        if (!scratch || scratch->size < bytes) { return vkdnnErrorNotSupported; }
        auto stage = params;
        stage.cOffset = 0;
        vkdnnMemory_t partial[] = { x, w, scratch };
        auto status = dispatchBuffers(context, partial, 3, kernel, &stage, sizeof(stage), uint32_t(tiles), uint32_t(panels * parts));
        if (status != vkdnnSuccess) { return status; }
        stage = params;
        stage.fc = 0;
        stage.mode = parts;
        vkdnnMemory_t merge[] = { scratch, scratch, y };
        return dispatchBuffers(context, merge, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), (params.count + 63) / 64, 1, PATCH_MERGE_PARTIALS);
    };
    const bool deepBand = routes.unitStride() && params.c >= 128 && params.c <= 256 && params.k >= 96 && params.k <= 160
        && params.k % 8 == 0 && params.w % 4 == 0 && params.n >= 2 && params.n <= 4 && uint64_t(params.h) * params.w >= 2048 && uint64_t(params.h) * params.w <= 4096;
    const bool horizontalStep = params.sh == 1 && params.sw == 2 && params.c >= 8 && params.c <= 24
        && params.k <= 120 && params.k % 6 == 0 && params.ow % 3 == 0;
    const bool verticalStep = params.nan == CONV_ALGO_DIRECT && params.sh == 2 && params.sw == 1 && params.c >= 24 && params.c <= 48
        && params.k <= 96 && params.k % 8 == 0 && params.ow == params.w && params.w % 4 == 0;
    const uint32_t filterBlock = horizontalStep ? 6 : 8;
    if (routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::Forward)
        && routes.dense() && params.alpha == 1 && params.beta == 0 && (horizontalStep || verticalStep || deepBand)
        && params.kh == 1 && params.kw == 7 && !params.ph && params.pw == 3
        && (deepBand || params.n >= 16) && params.k >= 48 && params.w >= 32 && params.oh >= 24 && routes.workgroup(0)
        && uint64_t(params.n) * (params.k / filterBlock) <= routes.limits.maxComputeWorkGroupCount[1]
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.aOffset) / params.w
        && uint64_t(params.k) * params.fc * params.kw <= UINT32_MAX - params.bOffset
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.cOffset) / params.ow)
    {
        const uint32_t sites = 128 * (horizontalStep ? 3 : 4);
        const uint64_t tiles = (uint64_t(params.oh) * params.ow + sites - 1) / sites;
        if (deepBand)
        {
            auto status = splitForwardChannels(convolutionHorizontalVectorSpirv, tiles, params.n * (params.k / filterBlock), 8);
            if (status != vkdnnErrorNotSupported) { return status; }
        }
        else if (tiles <= routes.limits.maxComputeWorkGroupCount[0])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionHorizontalVectorSpirv, &params, sizeof(params), uint32_t(tiles), params.n * (params.k / filterBlock));
        }
    }
    // Short reductions can keep an entire sliding row in registers.
    const bool smallStrideFilter = params.sh == 2 && params.sw == 2 && params.kh == params.kw
        && ((params.kh == 3 && params.groups > 1 && !params.ph && !params.pw) || (params.kh == 5 && params.ph == 2 && params.pw == 2));
    const bool largeUnitFilter = routes.unitStride() && params.kh >= 7 && params.kh <= 11 && params.kw >= 5 && params.kw <= 11
        && params.ph == params.kh / 2 && params.pw == params.kw / 2 && params.groups == 1;
    if (routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::Forward) && context->preserveFloat32
        && params.mode == VKDNN_CROSS_CORRELATION && params.alpha == 1 && params.beta == 0 && (smallStrideFilter || largeUnitFilter)
        && params.fc >= 8 && params.fc <= 24 && params.groups && params.k / params.groups >= 16 && params.k / params.groups <= 48
        && (params.k / params.groups) % 8 == 0 && params.n >= 8 && params.dh == 1 && params.dw == 1 && params.h && params.w && params.oh && params.ow >= 12
        && uint64_t(params.oh) * params.ow >= 256 && routes.workgroup(0) && params.k / 8 <= routes.limits.maxComputeWorkGroupCount[0]
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.aOffset) / params.w
        && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - params.bOffset
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.cOffset) / params.ow)
    {
        const uint64_t tiles = (uint64_t(params.n) * params.oh * ((params.ow + 3) / 4) + 127) / 128;
        if (tiles <= routes.limits.maxComputeWorkGroupCount[1])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionBatchPairSpirv, &params, sizeof(params), params.k / 8, uint32_t(tiles));
        }
    }
    // Complete four-column strips reuse overlapping samples. Pair images for other narrow planes.
    if (routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::Forward)
        && context->preserveFloat32 && params.mode == VKDNN_CROSS_CORRELATION && params.alpha == 1 && params.beta == 0
        && params.kh == 5 && params.kw == 5 && routes.unitStride() && !params.ph && !params.pw && params.dh == 1 && params.dw == 1
        && params.groups && params.k && params.n >= 8 && params.fc >= 8 && params.fc <= 64 && params.h && params.w && params.oh && params.ow && routes.workgroup(0)
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.aOffset) / params.w
        && uint64_t(params.k) * params.fc * 25 <= UINT32_MAX - params.bOffset
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.cOffset) / params.ow)
    {
        const auto filters = params.k / params.groups;
        const auto area = uint64_t(params.oh) * params.ow;
        const bool quad = params.ow % 4 == 0 && filters % 8 == 0;
        const bool pair = params.ow % 4 != 0 && params.nan == CONV_ALGO_DIRECT && params.groups > 1 && params.n >= 32 && params.n % 2 == 0
            && uint64_t(params.n) * params.groups >= 256 && params.fc >= 48 && filters >= 16 && filters <= 48 && filters % 16 == 0 && area >= 32 && area <= 64;
        const uint32_t sitesPerLane = quad ? 4 : 2;
        const uint32_t panel = quad ? 8 : 16;
        const uint64_t tiles = (uint64_t(params.n) * area / sitesPerLane + 127) / 128;
        if ((quad || pair) && params.k / panel <= routes.limits.maxComputeWorkGroupCount[0] && tiles <= routes.limits.maxComputeWorkGroupCount[1])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionBatchPairSpirv, &params, sizeof(params), params.k / panel, uint32_t(tiles));
        }
    }
    // Pair images to reuse the same filter across both spatial planes.
    // Limit inactive lanes on small planes and retain other algorithm candidates.
    if (routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::Forward)
        && params.nan == CONV_ALGO_DIRECT && routes.dense() && params.alpha == 1 && params.beta == 0
        && params.kh == 5 && params.kw == 5 && params.sh == 2 && params.sw == 2 && params.ph == 2 && params.pw == 2
        && params.n >= 32 && params.n % 2 == 0 && params.c >= 32 && params.c <= 64 && params.k >= 80 && params.k <= 128 && params.k % 16 == 0
        && params.w && params.h && uint64_t(params.oh) * params.ow >= 112 && uint64_t(params.oh) * params.ow <= 128
        && routes.workgroup(0) && params.n / 2 <= routes.limits.maxComputeWorkGroupCount[1]
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.aOffset) / params.w
        && uint64_t(params.k) * params.fc * 25 <= UINT32_MAX - params.bOffset
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.cOffset) / params.ow)
    {
        vkdnnMemory_t io[] = { x, w, y };
        return dispatchBuffers(context, io, 3, convolutionBatchPairSpirv, &params, sizeof(params), params.k / 16, params.n / 2);
    }
    // Reuse one filter panel across two images on large, shallow planes.
    if (routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::Forward)
        && params.nan == CONV_ALGO_DIRECT && routes.dense() && params.alpha == 1 && params.beta == 0
        && params.kh == 6 && params.sh == 2 && params.ph == 2 && params.pw == 2
        && ((params.kw == 5 && params.sw == 1) || (params.kw == 6 && params.sw == 2))
        && params.n >= 16 && params.n % 2 == 0 && params.c >= 3 && params.c <= 8 && params.k >= 48 && params.k <= 64
        && params.h && params.w && uint64_t(params.oh) * params.ow >= 1536 && routes.workgroup(0)
        && uint64_t(params.n / 2) * ((params.k + 15) / 16) <= routes.limits.maxComputeWorkGroupCount[1]
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.aOffset) / params.w
        && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - params.bOffset
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.cOffset) / params.ow)
    {
        const uint64_t tiles = (uint64_t(params.oh) * params.ow + 127) / 128;
        if (tiles <= routes.limits.maxComputeWorkGroupCount[0])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionShallowPairSpirv, &params, sizeof(params), uint32_t(tiles), params.n / 2 * ((params.k + 15) / 16));
        }
    }
    if (routes.vendor == DeviceVendor::Amd && routes.dense() && params.op == uint32_t(ConvolutionOperation::BackwardFilter)
        && params.alpha == 1 && params.beta == 0 && params.kh == 3 && params.kw == 3 && params.sh == 2 && params.sw == 2
        && params.ph == 1 && params.pw == 1 && params.c >= 256 && params.k >= 256 && params.c % 64 == 0 && params.k % 64 == 0
        && params.n && params.h && params.w && params.oh && params.ow && params.n <= 128 && params.oh <= 128 && params.ow <= 128
        && uint64_t(params.n) * params.oh * params.ow >= 512 && uint64_t(params.n) * params.oh * params.ow <= 2048
        && params.count <= UINT32_MAX - params.cOffset && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.bOffset) / params.ow)
    {
        auto status = convolutionPatchPanel(context, x, w, y, params);
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    // A 16-site strip reuses the odd input columns for both outer taps.
    if (routes.vendor == DeviceVendor::Amd && routes.dense() && params.op == uint32_t(ConvolutionOperation::BackwardFilter)
        && params.alpha == 1 && params.beta == 0 && params.sh == 2 && params.sw == 2 && params.kh == 1 && params.kw == 3 && !params.ph && params.pw == 1
        && params.c >= 128 && params.c % 32 == 0 && params.k >= 256 && params.k % 64 == 0 && params.w && params.w % 32 == 0
        && !((params.aOffset | params.bOffset) % 4) && params.n >= 8 && params.n <= 128 && params.h && params.ow && params.oh
        && uint64_t(params.n) * params.oh * params.ow >= 2048 && uint64_t(params.n) * params.oh * params.ow <= 16384
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.aOffset) / params.w
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.bOffset) / params.ow
        && params.count <= UINT32_MAX - params.cOffset && routes.workgroup(8192))
    {
        constexpr uint32_t slices = 12;
        const auto bytes = uint64_t(params.count) * slices * sizeof(float);
        const auto& limits = routes.limits;
        if (bytes <= limits.maxStorageBufferRange && bytes <= 256ull * 1024 * 1024 && params.c / 32 <= limits.maxComputeWorkGroupCount[0]
            && params.k / 64 <= limits.maxComputeWorkGroupCount[1] / slices && params.count / 64 <= limits.maxComputeWorkGroupCount[0])
        {
            if (auto error = reservePartial(context, size_t(bytes), PartialPolicy::AllowEmpty); error != vkdnnSuccess) { return error; }
            auto scratch = context->convolutionPartial;
            if (scratch && scratch->size >= bytes)
            {
                auto stage = params;
                stage.groups = slices;
                vkdnnMemory_t io[] = { x, w, scratch };
                auto status = dispatchBuffers(context, io, 3, convolutionDwHorizontalStripSpirv, &stage, sizeof(stage), params.c / 32, params.k / 64 * slices);
                if (status != vkdnnSuccess) { return status; }
                stage = params;
                stage.mode = slices;
                stage.fc = 0;
                vkdnnMemory_t merge[] = { scratch, scratch, y };
                return dispatchBuffers(context, merge, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), params.count / 64, 1, PATCH_MERGE_PARTIALS);
            }
        }
    }
    // With two filter rows and vertical stride two, each dX row uses just one dY row.
    const bool horizontalStrip = params.kh == 2 && params.kw >= 6 && params.kw <= 12 && !params.ph
        && params.pw < params.kw && params.fc >= 4 && params.fc <= 8 && params.k >= 8 && params.k <= 48;
    const bool verticalStrip = params.kh >= 8 && params.kh <= 10 && params.kh % 2 == 0 && params.kw == 2
        && params.ph == params.kh / 2 - 1 && !params.pw && params.fc >= 32 && params.fc <= 42 && params.k >= 32 && params.k <= 96;
    if (routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::BackwardData)
        && params.nan == CONV_ALGO_DX_GATHER && context->preserveFloat32 && params.mode == VKDNN_CROSS_CORRELATION
        && params.alpha == 1 && params.beta == 0 && params.groups == 1 && params.dh == 1 && params.dw == 1
        && params.sh == 2 && params.sw == 1 && (horizontalStrip || verticalStrip)
        && params.n >= 16 && params.h && params.w && params.oh && params.ow && routes.workgroup(0)
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.cOffset) / params.w
        && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - params.aOffset
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.bOffset) / params.ow)
    {
        const uint32_t span = horizontalStrip ? 4 : 2;
        const uint64_t sites = uint64_t(params.n) * ((params.h + 1) / 2) * ((params.w + span - 1) / span);
        const uint64_t gx = ((sites + 127) / 128) * 2;
        if (gx <= routes.limits.maxComputeWorkGroupCount[0])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionDxNarrowPairSpirv, &params, sizeof(params), uint32_t(gx), (params.fc + 13) / 14);
        }
    }
    const bool shortSquarePair = params.sh == 2 && params.sw == 2 && params.kh == params.kw && params.groups
        && ((params.kh == 7 && params.groups > 1 && params.fc >= 8 && params.fc <= 32 && params.k / params.groups >= 8 && params.k / params.groups <= 24)
            || (params.kh == 4 && params.groups == 1 && params.c >= 32 && params.c <= 96 && params.k >= 32 && params.k <= 96))
        && params.ph == (params.kh - 1) / 2 && params.pw == params.ph && phaseArea >= 256 && phaseArea <= 4096;
    if (routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::BackwardData)
        && (shortSquarePair || params.nan == CONV_ALGO_DX_GATHER || (params.groups > 1 && params.nan == CONV_ALGO_GATHER)) && context->preserveFloat32 && params.mode == VKDNN_CROSS_CORRELATION
        && params.alpha == 1 && params.beta == 0 && params.dh == 1 && params.dw == 1
        && params.n >= 16 && params.n % 2 == 0 && params.groups && std::max(params.sh, params.sw) == 2
        && (shortSquarePair || (params.fc >= 12 && params.fc <= 128 && params.k / params.groups >= 12 && params.k / params.groups <= 128))
        && params.h && params.w && params.ph <= UINT32_MAX - params.h && params.pw <= UINT32_MAX - params.w && params.oh && params.ow && routes.workgroup(0))
    {
        const uint32_t shortSide = std::min(params.kh, params.kw), longSide = std::max(params.kh, params.kw);
        const bool strip = params.groups == 1 && ((params.kh > params.kw && params.sh == 2) || (params.kw > params.kh && params.sw == 2)) && shortSide <= 2 && longSide >= 7 && longSide <= 11 && uint64_t(params.h) * params.w >= 256;
        const bool grouped = params.groups > 1 && shortSide >= 5 && longSide <= 7;
        const bool asymmetric = std::min(params.sh, params.sw) == 1 && (strip || grouped);
        const bool square = grouped && params.sh == 2 && params.sw == 2 && shortSide == 5 && longSide == 5 && params.fc % 16 == 0 && params.k / params.groups <= 32;
        // Pair images across stride phases for large filters with a short reduction.
        const bool pairedPhases = params.groups == 1 && params.sh == 2 && params.sw == 2 && shortSide >= 4
            && longSide >= 8 && longSide <= 9 && params.k <= 48 && params.ph < params.kh && params.pw < params.kw;
        if ((shortSquarePair || pairedPhases || (params.fc <= 64 && (asymmetric || square)))
            && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.cOffset) / params.w
            && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - params.aOffset
            && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.bOffset) / params.ow)
        {
            const uint64_t sites = uint64_t((params.h - 1) / params.sh + 1) * ((params.w - 1) / params.sw + 1);
            const uint64_t pairsPerGrid = params.n / 2;
            const uint64_t gx = ((sites * pairsPerGrid + 127) / 128) * params.sh * params.sw;
            // Match the reduced register panel in convolution_dx_phase_pair.
            const uint32_t block = phasePairChannels(params);
            const uint64_t gy = uint64_t(params.groups) * ((params.fc + block - 1) / block);
            if (gx <= UINT32_MAX / 128 && gx <= routes.limits.maxComputeWorkGroupCount[0] && gy <= routes.limits.maxComputeWorkGroupCount[1])
            {
                vkdnnMemory_t io[] = { x, w, y };
                return dispatchBuffers(context, io, 3, convolutionDxPhasePairSpirv, &params, sizeof(params), uint32_t(gx), uint32_t(gy));
            }
        }
    }
    // A lane owns all four stride residues and reuses the gradient across one small filter group.
    if (routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::BackwardData)
        && params.groups > 1 && params.fc >= 8 && params.fc <= 16 && params.k / params.groups >= 16 && params.k / params.groups <= 32
        && params.mode == VKDNN_CROSS_CORRELATION && params.alpha == 1 && params.beta == 0 && context->preserveFloat32
        && params.kh == 3 && params.kw == 3 && params.sh == 2 && params.sw == 2 && params.dh == 1 && params.dw == 1 && !params.ph && !params.pw
        && params.n && params.oh && params.ow && params.h % 2 == 0 && params.w % 2 == 0 && routes.workgroup(0)
        && uint64_t(params.h) * params.w >= 1024 && uint64_t(params.n) * params.groups <= routes.limits.maxComputeWorkGroupCount[1]
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.cOffset) / params.w
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.bOffset) / params.ow
        && uint64_t(params.k) * params.fc * 9 <= UINT32_MAX - params.aOffset && (params.h * params.w - 1) / 512 < routes.limits.maxComputeWorkGroupCount[0])
    {
        vkdnnMemory_t io[] = { x, w, y };
        return dispatchBuffers(context, io, 3, convolutionDxPhaseQuadSpirv, &params, sizeof(params), (params.h * params.w - 1) / 512 + 1, params.n * params.groups);
    }
    // For a single input channel, compute all four stride phases in one lane.
    if (routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::BackwardData)
        && routes.dense() && params.alpha == 1 && params.beta == 0 && params.c == 1 && params.groups == 1
        && params.mode == VKDNN_CROSS_CORRELATION && params.dh == 1 && params.dw == 1 && context->preserveFloat32
        && params.sh == 2 && params.sw == 2 && params.kh == 3 && params.kw == 3 && params.ph == 1 && params.pw == 1
        && params.k >= 16 && params.k <= 96 && params.h % 2 == 0 && params.w % 2 == 0 && params.n && params.h && params.w
        && uint64_t(params.oh) * params.ow >= 4096 && routes.workgroup(0)
        && uint64_t(params.n) * params.h <= (UINT32_MAX - params.cOffset) / params.w
        && params.k * 9 <= UINT32_MAX - params.aOffset && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.bOffset) / params.ow
        && params.n <= routes.limits.maxComputeWorkGroupCount[1] && (params.oh * params.ow - 1) / 128 < routes.limits.maxComputeWorkGroupCount[0])
    {
        vkdnnMemory_t io[] = { x, w, y };
        return dispatchBuffers(context, io, 3, convolutionDxPhaseQuadSpirv, &params, sizeof(params), (params.oh * params.ow - 1) / 128 + 1, params.n);
    }
    // Two horizontal residues share the same transformed input. Each occupies half a 32-filter panel.
    const bool pairedColumns = params.groups == 1 && params.c == 16 && params.k >= 24 && params.k <= 48 && params.n >= 32
        && params.kh == 11 && params.kw == 11 && params.sh == 2 && params.sw == 2 && params.ph == 5 && params.pw == 5
        && params.w % 2 == 0 && params.h % 2 == 0 && params.dh == 1 && params.dw == 1 && uint64_t(params.h) * params.w >= 2048
        && params.mode == VKDNN_CROSS_CORRELATION && routes.panel();
    // A complete filter panel fits in registers for RGB or narrow valid stride-two convolutions.
    const bool rgbBand = params.c == 3 && params.k >= 32 && params.k <= 64 && params.k % 16 == 0
        && params.kh == params.kw && (params.kh == 3 || params.kh == 7) && params.ph == params.kh / 2 && params.pw == params.ph
        && uint64_t(params.oh) * params.ow >= 16384;
    const bool validBand = params.c >= 12 && params.c <= 20 && params.k == 8 && params.kh == 7 && params.kw == 5 && !params.ph && !params.pw
        && params.n >= 16 && uint64_t(params.oh) * params.ow >= 1024;
    if (routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::Forward)
        && params.groups == 1 && params.sh == 2 && params.sw == 2 && (rgbBand || validBand)
        && params.dh == 1 && params.dw == 1 && params.mode == VKDNN_CROSS_CORRELATION && context->preserveFloat32
        && params.alpha == 1 && params.beta == 0 && params.n && params.w && params.ow && routes.workgroup(0)
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.aOffset) / params.w
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.cOffset) / params.ow
        && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - params.bOffset)
    {
        const auto tiles = (params.ow * params.oh - 1) / 64 + 1;
        const auto panels = params.n * ((params.k + 15) / 16);
        if (tiles <= routes.limits.maxComputeWorkGroupCount[0] && panels <= routes.limits.maxComputeWorkGroupCount[1])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionStrideBandSpirv, &params, sizeof(params), tiles, panels);
        }
    }
    // A single full channel panel can reuse each coefficient across four images.
    if (routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::BackwardData)
        && params.nan == CONV_ALGO_GATHER && routes.dense() && params.alpha == 1 && params.beta == 0
        && !pairedColumns && params.c == 16 && params.k >= 24 && params.k <= 48 && params.n >= 32 && params.n % 4 == 0
        && params.sh == 2 && params.sw == 2 && params.kh == params.kw && params.kh == 11
        && params.ph == params.kh / 2 && params.pw == params.kw / 2 && params.h && params.w && params.oh && params.ow
        && routes.workgroup(0) && uint64_t(params.h) * params.w >= 2048
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.cOffset) / params.w
        && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - params.aOffset
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.bOffset) / params.ow)
    {
        const uint64_t sites = uint64_t((params.h + 1) / 2) * ((params.w + 1) / 2) * (params.n / 4);
        const uint64_t gx = ((sites + 127) / 128) * 4;
        if (gx <= routes.limits.maxComputeWorkGroupCount[0])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionDxPhaseQuadSpirv, &params, sizeof(params), uint32_t(gx), 1);
        }
    }
    // On small planes a deep dX reduction needs multiple channel slices.
    const bool shortImageDx = routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::BackwardData)
        && params.nan == CONV_ALGO_DX_GATHER && params.groups == 1 && params.sh == 1 && params.sw == 1
        && params.kh == 3 && params.kw == 3 && params.ph == 1 && params.pw == 1
        && params.dh == 1 && params.dw == 1 && params.mode == VKDNN_CROSS_CORRELATION && context->preserveFloat32
        && params.k >= 256 && params.k <= 512 && params.c >= 128 && params.c <= 256 && params.n >= 8 && params.n <= 32 && uint64_t(params.h) * params.w <= 256 && params.alpha == 1 && params.beta == 0;
    const bool splitImageDx = shortImageDx && params.k > 256;
    if (shortImageDx && !splitImageDx)
    {
        auto status = wideImage(context, x, w, y, params, false, true);
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    // The entire horizontal footprint fits in one cooperative load. Leave
    // wider channel reductions to the existing panel candidates.
    if (routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::Forward)
        && params.nan == CONV_ALGO_DIRECT && routes.dense() && params.alpha == 1 && params.beta == 0
        && params.kh == 1 && params.kw >= 5 && params.kw <= 9 && params.sh == 1 && params.sw == 2
        && !params.ph && params.pw == params.kw / 2 && params.n >= 8 && params.h >= 16 && params.oh == params.h
        && params.ow >= 40 && params.ow <= 48 && params.w && params.fc >= 8 && params.fc <= 16
        && params.k >= 96 && params.k <= 112 && routes.workgroup(128 * sizeof(float))
        && params.oh <= routes.limits.maxComputeWorkGroupCount[0] && params.n <= routes.limits.maxComputeWorkGroupCount[1]
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.aOffset) / params.w
        && uint64_t(params.k) * params.fc * params.kw <= UINT32_MAX - params.bOffset
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.cOffset) / params.ow)
    {
        vkdnnMemory_t io[] = { x, w, y };
        return dispatchBuffers(context, io, 3, convolutionHorizontalRowSpirv, &params, sizeof(params), params.oh, params.n);
    }
    // Two output rows share one input patch. Horizontal stride two nearly
    // doubles the footprint, so keep that case on the existing candidates.
    if (routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::Forward)
        && params.nan == CONV_ALGO_DIRECT && routes.dense() && params.alpha == 1 && params.beta == 0
        && params.kh == 6 && params.kw >= 5 && params.kw <= 6 && params.sh == 2 && params.sw == 1
        && params.ph <= 3 && params.pw <= 3 && params.n >= 8 && params.fc >= 3 && params.fc <= 6
        && params.k >= 56 && params.k <= 64 && params.ow >= 80 && params.ow <= 96 && params.oh >= 32
        && params.h && params.w && routes.workgroup(16384)
        && params.n <= routes.limits.maxComputeWorkGroupCount[1]
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.aOffset) / params.w
        && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - params.bOffset
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.cOffset) / params.ow)
    {
        const uint64_t tiles = ((uint64_t(params.oh) + 1) / 2) * ((params.ow + 47) / 48);
        if (tiles <= routes.limits.maxComputeWorkGroupCount[0])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionShallowPatchSpirv, &params, sizeof(params), uint32_t(tiles), params.n);
        }
    }
    // Two small images from the same group share a single filter panel.
    if (routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::Forward)
        && params.nan == CONV_ALGO_DIRECT && routes.panel() && params.alpha == 1 && params.beta == 0
        && params.groups > 1 && params.fc >= 4 && params.fc <= 8 && params.k / params.groups >= 8 && params.k / params.groups <= 12
        && params.kh == 5 && params.kw == 5 && params.sh == 2 && params.sw == 2 && params.dh == 1 && params.dw == 1
        && params.ph == 2 && params.pw == 2 && params.oh == 4 && params.ow >= 7 && params.ow <= 8
        && params.n >= 16 && params.h && params.w && routes.workgroup(4096)
        && params.groups <= routes.limits.maxComputeWorkGroupCount[0] && (params.n - 1) / 2 < routes.limits.maxComputeWorkGroupCount[1]
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.aOffset) / params.w
        && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - params.bOffset
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.cOffset) / params.ow)
    {
        vkdnnMemory_t io[] = { x, w, y };
        return dispatchBuffers(context, io, 3, convolutionGroupPairSpirv, &params, sizeof(params), params.groups, (params.n - 1) / 2 + 1);
    }
    // The complete group fits in one register panel. Lanes share the input
    // patch and read the same coefficient for each output channel.
    if (routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::Forward)
        && params.nan == CONV_ALGO_DIRECT && routes.panel() && params.alpha == 1 && params.beta == 0
        && params.groups > 1 && params.fc >= 8 && params.fc <= 16 && params.k / params.groups >= 20 && params.k / params.groups <= 24
        && params.kh == params.kw && params.sh == params.sw && !params.ph && !params.pw && params.dh == 1 && params.dw == 1
        && ((params.kh == 5 && params.sh == 1) || (params.kh == 3 && params.sh == 2))
        && params.n >= 16 && params.h && params.w && params.oh >= 16 && params.ow >= 10 && routes.workgroup(2048)
        // Require at least three quarters of the 12-column lanes to carry useful work.
        && params.ow >= 9 * ((uint64_t(params.ow) + 11) / 12)
        && uint64_t(params.n) * params.groups <= routes.limits.maxComputeWorkGroupCount[1]
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.aOffset) / params.w
        && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - params.bOffset
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.cOffset) / params.ow)
    {
        const uint64_t tiles = ((uint64_t(params.oh) + 4) / 5) * ((uint64_t(params.ow) + 11) / 12);
        if (tiles <= routes.limits.maxComputeWorkGroupCount[0])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionGroupPatchSpirv, &params, sizeof(params), uint32_t(tiles), params.n * params.groups);
        }
    }
    // Keep the padded plane resident across all output columns. Stride two
    // benefits on narrow planes where a row needs at most four windows.
    const bool validRows = routes.unitStride() && !params.ph && !params.pw && params.kh == 5 && params.kw == 5 && params.ow <= 12;
    const bool paddedRows = params.sh == 2 && params.sw == 2 && params.kh == params.kw && (params.kh == 5 || params.kh == 7)
        && params.ph == params.kh / 2 && params.pw == params.kw / 2 && params.w <= 8 && params.h <= 16;
    // A fifth filter per wave avoids a second mostly empty 32-filter panel.
    const bool pairedStripe = params.groups == 1 && params.k > 32 && params.k <= 40 && params.kh == 5 && params.kw == 5
        && params.sh == 2 && params.sw == 2 && params.ph == 2 && params.pw == 2 && params.oh % 2 == 0
        && params.n >= 32 && params.fc >= 16 && params.fc <= 48 && params.h >= 24 && params.h <= 64
        && params.w >= 24 && params.w <= 48 && routes.limits.maxComputeWorkGroupInvocations >= 256
        && routes.limits.maxComputeWorkGroupSize[0] >= 256 && routes.limits.maxComputeSharedMemorySize >= 18432;
    // A small padded plane can be reused across all gradient rows without reloading the halo.
    const bool smallPlane = params.groups == 1 && params.n >= 32 && params.k >= 8 && params.k <= 40 && params.kh == params.kw
        && params.kh >= 7 && params.kh <= 11 && params.kh % 2 == 1 && params.sh == 2 && params.sw == 2
        && params.ph == params.kh / 2 && params.pw == params.kw / 2 && params.h <= 24 && params.w <= 16
        && routes.limits.maxComputeWorkGroupInvocations >= 256 && routes.limits.maxComputeWorkGroupSize[0] >= 256
        && routes.limits.maxComputeSharedMemorySize >= 32768;
    // A single output panel can mask missing filters while keeping all waves active.
    const bool tailWave = smallPlane && context->waveRowShuffleSupported && params.fc >= 48 && params.w > 8
        && params.k > 16 && params.k <= 32 && params.kh == 9;
    const bool planeStripe = smallPlane && !tailWave;
    // With at most four output channels, both input planes and all gradient rows fit in 32 KiB.
    const bool narrowStripe = params.groups == 1 && params.n >= 8 && params.k >= 2 && params.k <= 4
        && params.kh == 11 && params.kw == 11 && params.sh == 2 && params.sw == 2 && params.ph == 5 && params.pw == 5
        && params.h <= 48 && params.w <= 28 && routes.limits.maxComputeSharedMemorySize >= 32768
        && routes.limits.maxComputeWorkGroupInvocations >= 256 && routes.limits.maxComputeWorkGroupSize[0] >= 256;
    const bool wideStripe = params.groups == 1 && params.n >= 8 && params.k >= 8 && params.k <= 32
        && params.kh == 7 && params.kw == 7 && params.sh == 2 && params.sw == 2 && params.ph == 3 && params.pw == 3
        && params.oh % 2 == 0 && params.h >= 20 && params.w > 16 && params.w <= 64 && routes.limits.maxComputeSharedMemorySize >= 32768
        && routes.limits.maxComputeWorkGroupInvocations >= 256 && routes.limits.maxComputeWorkGroupSize[0] >= 256;
    const bool mixedStripe = params.groups == 1 && params.k >= 16 && params.k <= 40
        && params.kh >= 5 && params.kh <= 11 && params.kw >= 5 && params.kw <= 11
        && (params.kh != params.kw || params.kh % 2 == 0) && params.sh == 2 && params.sw == 2
        && params.ph == (params.kh - 1) / 2 && params.pw == (params.kw - 1) / 2 && params.w <= 48 && params.h <= 48
        // Each workgroup covers floor(32 / kh) input channels and one or more images.
        && uint64_t(params.n) * ((uint64_t(params.fc) + 32 / params.kh - 1) / (32 / params.kh)) >= 32
        && routes.limits.maxComputeSharedMemorySize >= 32768 && routes.limits.maxComputeWorkGroupInvocations >= 256
        && routes.limits.maxComputeWorkGroupSize[0] >= 256;
    const bool horizontalStride = params.groups == 1 && params.fc >= 48 && params.k >= 64 && params.k <= 128
        && params.kh >= 4 && params.kh <= 6 && params.kw >= 7 && params.kw <= 9 && params.sh == 1 && params.sw == 2
        && params.ph == (params.kh - 1) / 2 && params.pw == (params.kw - 1) / 2 && params.w <= 48 && params.h <= 48
        && routes.limits.maxComputeSharedMemorySize >= 32768 && routes.limits.maxComputeWorkGroupInvocations >= 256
        && routes.limits.maxComputeWorkGroupSize[0] >= 256;
    // Five waves share the input band across one short output panel.
    const bool fiveWaveRows = pairedStripe && context->waveRowShuffleSupported && params.n >= 96
        && params.fc <= 32 && routes.limits.maxComputeWorkGroupInvocations >= 320
        && routes.limits.maxComputeWorkGroupSize[0] >= 320 && routes.limits.maxComputeSharedMemorySize >= 32768;
    const bool stripeRows = (pairedStripe && !fiveWaveRows) || planeStripe || narrowStripe || wideStripe || mixedStripe || horizontalStride;
    // Each wave caches at most 64 gradients. Taller planes reuse the same input tile storage.
    const bool unitWaveRows = context->waveRowShuffleSupported && params.groups == 1 && params.n >= 16
        && ((params.fc >= 64 && params.k >= 32 && params.k % 16 == 0) || (params.fc >= 32 && params.fc < 64 && params.k >= 64 && params.k <= 96))
        && params.sh == 1 && params.sw == 1 && params.kh == 7 && params.kw == 7
        && params.ph == 3 && params.pw == 3 && params.w >= 9 && params.w <= 16 && params.h <= 16;
    const bool strideWaveRows = context->waveRowShuffleSupported && params.groups == 1 && params.n >= 32 && params.fc >= 48
        && params.k >= 64 && params.k % 32 == 0 && params.sh == 2 && params.sw == 2 && params.kh == params.kw
        && (params.kh == 5 || params.kh == 7) && params.ph == params.kh / 2 && params.pw == params.kw / 2
        && params.w >= 6 && params.w <= 16 && params.h <= 32 && params.ow <= 8 && params.oh <= 16
        && routes.limits.maxComputeWorkGroupInvocations >= 256 && routes.limits.maxComputeWorkGroupSize[0] >= 256
        && routes.limits.maxComputeSharedMemorySize >= 20160;
    // One 16-filter panel per group keeps short grouped reductions independent.
    // A padded 3x3 plane fits one subgroup. Two waves cover one complete filter group.
    const bool shortGroupRows = params.kh == 3 && params.kw == 3 && params.ph == 1 && params.pw == 1
        && params.groups > 1 && params.k / params.groups == 16 && params.h <= 8 && params.w <= 8 && params.fc <= 32;
    const bool groupWaveRows = context->waveRowShuffleSupported && params.groups > 1 && params.k % params.groups == 0
        && params.k / params.groups >= 8 && params.k / params.groups <= 16 && params.fc >= 16
        && routes.unitStride() && (shortGroupRows || (params.kh == 9 && params.kw == 9 && params.ph == 4 && params.pw == 4 && params.h <= 16 && params.w > 8 && params.w <= 16));
    const bool squareWaveRows = context->waveRowShuffleSupported && params.groups == 1 && routes.unitStride()
        && params.kh == 11 && params.kw == 11 && params.ph == 5 && params.pw == 5 && params.n <= 16 && params.fc >= 16 && params.fc <= 32 && params.k >= 32 && params.k <= 64
        && params.h >= 12 && params.h <= 20 && params.w >= 20 && params.w <= 28 && routes.limits.maxComputeSharedMemorySize >= 5 * (30 * 39 + 31) * sizeof(float);
    const bool tallWaveRows = context->waveRowShuffleSupported && params.groups == 1 && params.n >= 16 && params.fc <= 32
        && params.k >= 64 && params.sh == 1 && params.sw == 2 && params.kh == 11 && params.kw >= 5 && params.kw <= 9
        && params.ph == 5 && params.kw == 2 * params.pw + 1 && params.h <= 24 && params.w >= 10 && params.w <= 24
        && routes.limits.maxComputeWorkGroupInvocations >= 256 && routes.limits.maxComputeWorkGroupSize[0] >= 256
        && routes.limits.maxComputeSharedMemorySize >= 5 * (34 * 33 + 31) * sizeof(float);
    // Seven waves cover up to 56 filters. Stage the entire padded plane once per input channel.
    const bool longRows = context->waveRowShuffleSupported && params.groups == 1 && params.kh == 10 && params.kw == 2
        && params.sh == 2 && params.sw == 1 && params.ph == 4 && !params.pw && params.k <= 56 && params.n >= 16
        && params.w >= 16 && params.w <= 24 && params.h >= 16 && params.h <= 36 && params.k >= 48
        && routes.limits.maxComputeWorkGroupInvocations >= 448 && routes.limits.maxComputeWorkGroupSize[0] >= 448
        && routes.limits.maxComputeSharedMemorySize >= 6 * (44 * 25 + 31) * sizeof(float);
    // A short rectangular filter fits one gradient plane in a wave.
    const bool rectangularRows = context->waveRowShuffleSupported && routes.unitStride() && params.groups == 1
        && params.kh == 5 && params.kw == 3 && params.ph == 2 && params.pw == 1 && params.h <= 8 && params.w <= 8
        && params.c >= 64 && params.k >= 128 && params.k % 32 == 0 && params.n >= 16
        && routes.limits.maxComputeWorkGroupInvocations >= 256 && routes.limits.maxComputeWorkGroupSize[0] >= 256;
    const bool wideWaveRows = rectangularRows || longRows || fiveWaveRows || unitWaveRows || strideWaveRows || tailWave || groupWaveRows || tallWaveRows || squareWaveRows;
    const bool wholePlane = (validRows || paddedRows) && params.groups && params.k / params.groups % 32 == 0
        && uint64_t(params.oh) * params.ow <= 64;
    if (routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::BackwardFilter)
        && routes.panel() && (wholePlane || stripeRows || wideWaveRows) && params.mode == VKDNN_CROSS_CORRELATION
        && params.dh == 1 && params.dw == 1 && params.groups && params.fc >= 8
        && params.c / params.groups == params.fc && params.n >= 8 && params.n <= 512
        && params.oh && params.ow
        && params.k && params.count && params.alpha != 0 && routes.workgroup(17408)
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.aOffset) / params.w
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.bOffset) / params.ow
        && params.count <= UINT32_MAX - params.cOffset && (params.count - 1) / 64 < routes.limits.maxComputeWorkGroupCount[0])
    {
        // A subgroup owns eight filters. Each lane supplies one spatial gradient.
        const bool denseWaveRows = validRows && params.groups == 1 && params.fc >= 128 && params.n >= 32 && params.k % 32 == 0 && params.h <= 8 && params.w <= 16 && routes.limits.maxComputeSharedMemorySize >= 12 * 8 * 17 * sizeof(float);
        const bool validWaveRows = validRows && params.groups > 1 && params.k / params.groups == 32 && params.fc >= 48 && params.n >= 32 && params.h <= 20 && params.w <= 12 && routes.limits.maxComputeSharedMemorySize >= 12 * 20 * 13 * sizeof(float);
        const bool waveRows = (denseWaveRows || validWaveRows || paddedRows) && !stripeRows && context->waveRowShuffleSupported;
        const auto channelBlock = ((waveRows || wideWaveRows) ? 64 : 32) / params.kh;
        const auto blocks = (params.fc + channelBlock - 1) / channelBlock;
        auto panels = stripeRows ? 1u : params.k / 32;
        if (waveRows) { panels = params.k / 16; }
        if (horizontalStride) { panels = (params.k + 31) / 32; }
        auto target = paddedRows && !stripeRows ? 512u : 1024u;
        // Large 5x5 panels benefit from another batch split. Keep short reductions on the smaller grid.
        if (waveRows && params.kh == 5 && blocks * panels >= 128 && params.n >= 32) { target = 704u; }
        if (wideWaveRows)
        {
            const auto threads = wideRowThreads(params, routes.limits);
            panels = (params.k + threads / 8 - 1) / (threads / 8);
            target = threads == 512 ? 256u : 512u;
            if (unitWaveRows) { target = 768u; }
            if (groupWaveRows) { panels = params.groups; }
        }
        if (planeStripe) { target = 384u; }
        auto maxParts = stripeRows ? 64u : 32u;
        if (fiveWaveRows || longRows) { maxParts = 128u; }
        if (tallWaveRows || squareWaveRows)
        {
            maxParts = 64u;
            target = 768u;
        }
        const auto parts = std::min({ params.n, maxParts, 1 + (target - 1) / (blocks * panels) });
        const auto bytes = uint64_t(parts) * params.count * sizeof(float);
        if (blocks <= routes.limits.maxComputeWorkGroupCount[0] && parts * panels <= routes.limits.maxComputeWorkGroupCount[1]
            && bytes <= routes.limits.maxStorageBufferRange && bytes <= 256ull * 1024 * 1024)
        {
            if (auto error = reservePartial(context, size_t(bytes), PartialPolicy::AllowEmpty); error != vkdnnSuccess) { return error; }
            auto scratch = context->convolutionPartial;
            if (scratch && scratch->size >= bytes)
            {
                auto stage = params;
                stage.groups = parts;
                vkdnnMemory_t io[] = { x, w, scratch };
                const auto* shader = stripeRows ? convolutionDwStripeSpirv : convolutionDwSlidingRowsSpirv;
                if (waveRows) { shader = convolutionDwWaveRowsSpirv; }
                if (wideWaveRows) { shader = convolutionDwWaveRowsWideSpirv; }
                auto status = dispatchBuffers(context, io, 3, shader, &stage, sizeof(stage), blocks, parts * panels);
                if (status != vkdnnSuccess) { return status; }
                stage = params;
                stage.fc = 0;
                stage.mode = parts;
                vkdnnMemory_t reduce[] = { scratch, scratch, y };
                return dispatchBuffers(context, reduce, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), (params.count + 63) / 64, 1, PATCH_MERGE_PARTIALS);
            }
        }
    }
    // A tap reduction avoids padding both channel axes to a dense matrix tile.
    const bool depthwiseFilter = params.fc == 1 && params.c == params.groups && params.k == params.c && params.kh * params.kw >= 9;
    const bool smallGroupFilter = params.groups >= 32 && params.fc && params.fc <= 8 && params.k >= params.groups
        && params.k / params.groups <= 5 && params.n >= 4 && params.kh * params.kw >= 7
        && uint64_t(params.n) * params.oh * params.ow <= 65536;
    if (routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::BackwardFilter) && routes.panel()
        && (depthwiseFilter || smallGroupFilter)
        && params.mode == VKDNN_CROSS_CORRELATION && params.dh == 1 && params.dw == 1
        && params.c && params.n && params.n <= 128 && uint64_t(params.oh) * params.ow >= 64)
    {
        const auto& limits = context->properties.limits;
        if (params.count <= limits.maxComputeWorkGroupCount[0] && limits.maxComputeWorkGroupInvocations >= 256
            && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeSharedMemorySize >= 4096
            && uint64_t(params.h) * params.w <= (UINT32_MAX - params.aOffset) / params.c / params.n
            && uint64_t(params.oh) * params.ow <= (UINT32_MAX - params.bOffset) / params.k / params.n
            && params.count <= UINT32_MAX - params.cOffset && x->size <= limits.maxStorageBufferRange
            && w->size <= limits.maxStorageBufferRange && y->size <= limits.maxStorageBufferRange)
        {
            // Split batches on small grids to keep the GPU occupied while bounding merge traffic.
            const bool filterRow = params.kh == 3 && params.kw == 3;
            const bool fullFilter = depthwiseFilter && filterRow && params.sh == 2 && params.sw == 2 && context->depthwiseFilterSubgroupSupported;
            const auto* kernel = fullFilter ? convolutionDwDepthwise3Spirv : convolutionDwStride2DepthwiseSpirv;
            auto blocks = filterRow ? params.count / 3 : params.count;
            if (fullFilter) { blocks = params.c; }
            const bool largeDepthwise = fullFilter && params.n >= 32 && params.oh * params.ow >= 512 && params.c >= 64;
            const auto parts = largeDepthwise ? 4u : std::min({ params.n, 32u, (2048u + blocks - 1) / blocks });
            if (parts > 1 && uint64_t(parts) * params.count * sizeof(float) <= limits.maxStorageBufferRange)
            {
                const auto bytes = size_t(parts) * params.count * sizeof(float);
                if (auto error = reservePartial(context, bytes, PartialPolicy::AllowEmpty); error != vkdnnSuccess) { return error; }
                auto& scratch = context->convolutionPartial;
                if (scratch && scratch->size >= bytes)
                {
                    vkdnnMemory_t buffers[] = { x, w, scratch };
                    if (auto error = dispatchBuffers(context, buffers, 3, kernel, &params, sizeof(params), blocks, parts); error != vkdnnSuccess) { return error; }
                    auto stage = params;
                    stage.fc = 0;
                    stage.mode = parts;
                    vkdnnMemory_t reduce[] = { scratch, scratch, y };
                    return dispatchBuffers(context, reduce, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), (params.count + 63) / 64, 1, uint32_t(PATCH_MERGE_PARTIALS));
                }
            }
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, kernel, &params, sizeof(params), blocks, 1);
        }
    }
    // Keep dedicated 3x3 and square stride-two kernels. Project overlapping patches with enough channel reuse.
    const bool narrowPlane = params.groups == 1 && params.fc <= 16 && params.k <= 16
        && uint64_t(params.n) * params.oh * params.ow >= 32768 && params.kh == params.kw && (params.kh <= 5 || ((params.h | params.w) & 1u));
    // Rectangular stride phases need fewer channels per tile to amortize partial filter blocks.
    const bool rectangularWindow = params.groups && params.fc > 8 && params.fc <= 16
        && params.k / params.groups >= 6 && params.k / params.groups <= 16
        && params.kh != params.kw && (params.kh & 1u) && (params.kw & 1u)
        && std::min(params.kh, params.kw) >= 3 && std::max(params.kh, params.kw) <= 9
        && uint64_t(params.n) * params.h * params.w >= 32768;
    const bool wideFilterWindow = params.groups == 1 && params.fc >= 32 && params.fc <= 64 && params.k >= 3 && params.k <= 8
        && params.kh == 11 && params.kw == 11 && params.ph == 5 && params.pw == 5
        && params.n >= 8 && uint64_t(params.n) * params.h * params.w >= 16384;
    // Short stride-two reductions fit a single 16-channel panel per group.
    const bool narrowGroupGradient = params.groups > 1 && params.fc >= 12 && params.fc <= 16 && params.k / params.groups == 8 && params.kh == 5 && params.kw == 5 && params.ph == 2 && params.pw == 2 && params.n >= 16 && params.w >= 96 && params.w <= 128 && params.h >= 32 && params.h <= 64;
    const bool shortWindow = params.groups && params.fc >= 12 && params.fc <= 16 && params.kh == params.kw
        && (params.kh == 3 || params.kh == 5) && params.k / params.groups >= 16 && params.k / params.groups <= 24
        && params.n >= 16 && params.w >= 48 && params.w <= 96 && params.h >= 32 && params.h <= 96;
    const bool fewChannelWindow = routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::BackwardData)
        && context->preserveFloat32 && params.mode == VKDNN_CROSS_CORRELATION && (rectangularWindow || wideFilterWindow || shortWindow || narrowGroupGradient)
        && params.sh == 2 && params.sw == 2 && params.alpha == 1 && params.beta == 0 && params.dh == 1 && params.dw == 1;
    // Reuse each gradient across adjacent channels when the per-group reduction is short.
    if (routes.vendor == DeviceVendor::Amd && routes.panel() && !fewChannelWindow && routes.workgroup(16896)
        && params.op == uint32_t(ConvolutionOperation::BackwardData) && params.groups && params.fc > 8 && params.fc % 2 == 0 && params.kh * params.kw >= 9
        && params.k && params.k / params.groups <= 4 && params.kh <= 11 && params.kw <= 11 && params.sh <= 2 && params.sw <= 2
        && params.dh == 1 && params.dw == 1 && params.n && params.c && params.w && params.ow && params.h && params.oh
        && uint64_t(params.n) * params.c / 2 <= routes.limits.maxComputeWorkGroupCount[1]
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.cOffset) / params.w
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.bOffset) / params.ow
        && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - params.aOffset)
    {
        const uint32_t tiles = (params.h * params.w - 1) / 128 + 1;
        if (tiles <= routes.limits.maxComputeWorkGroupCount[0])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), tiles, params.n * (params.c / 2), POINT_VARIANT_GROUPED_INPUT_GRADIENT);
        }
    }
    // Pack images to fill the last transform tile on short rows.
    const bool packedForward = params.op == uint32_t(ConvolutionOperation::Forward) && params.c >= 16 && params.c <= 48
        && params.k >= 32 && params.k <= 48 && params.k >= params.c && params.c % 16 == 0 && params.k % 16 == 0;
    const bool packedGradient = params.op == uint32_t(ConvolutionOperation::BackwardData)
        && params.c >= 48 && params.c <= 128 && params.c % 16 == 0 && params.k >= 48 && params.k <= 64 && params.k % 16 == 0;
    if (routes.vendor == DeviceVendor::Amd && (packedForward || packedGradient) && params.groups == 1
        && params.kh == 3 && params.kw == 3 && routes.unitStride() && params.ph == 1 && params.pw == 1
        && params.dh == 1 && params.dw == 1 && params.mode == VKDNN_CROSS_CORRELATION && context->preserveFloat32
        && params.n >= 32 && uint64_t(params.h) * params.w >= 256 && uint64_t(params.h) * params.w <= 8192
        && params.alpha == 1 && params.beta == 0)
    {
        auto status = wideImage(context, x, w, y, params, false, true);
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    // Split dX and sampled forward filters into subfilters before the shared inverse transform.
    const bool pairDx = params.op == uint32_t(ConvolutionOperation::BackwardData);
    const bool phaseDx = pairDx && params.sh == 2 && params.sw == 2 && params.groups == 1 && params.dh == 1 && params.dw == 1
        && params.kh >= 3 && params.kw >= 3 && (params.kh * params.kw >= 25 || (params.kh == 5 && params.kw == 3 && params.c >= 24 && params.c <= 48 && params.k >= 24 && params.k <= 48 && params.n <= 8)) && params.c >= 14 && params.c <= 256 && params.k >= 20 && params.k <= 128
        && (params.ph || params.pw) && (params.kh * params.kw >= 49 || uint64_t(params.h) * params.w >= 1024)
        && uint64_t(params.n) * params.h * params.w >= 4096;
    // Use sampled pairs on aligned valid 3x3 filters with a deep channel reduction.
    const bool validSamples = params.groups == 1 && params.kh == 3 && params.kw == 3 && !params.ph && !params.pw && params.n >= 32 && params.c >= 64 && params.c <= 96 && params.k >= 96 && params.k <= 128 && params.c % 32 == 0 && params.k % 32 == 0 && uint64_t(params.oh) * params.ow >= 192 && uint64_t(params.oh) * params.ow <= 256;
    const bool alignedSamples = params.kh == 3 && params.kw == 3 && !params.ph && !params.pw
        && params.groups == 1 && params.c >= 64 && params.c <= 128 && params.k >= 64 && params.k <= 128
        && params.c % 32 == 0 && params.k % 32 == 0 && params.n <= 8 && uint64_t(params.oh) * params.ow >= 1024;
    // Interleave stride phases for short output panels and wide rectangular filters.
    const bool shortSamples = params.groups == 1 && params.n >= 16 && params.c >= 16 && params.c <= 32
        && params.k >= 12 && params.k <= 16 && params.kh == params.kw && params.kh >= 7 && params.kh <= 9;
    const bool evenSamples = params.groups == 1 && params.n <= 4 && params.c >= 24 && params.c <= 64
        && params.k >= 96 && params.k <= 160 && params.kh == 4 && params.kw == 6;
    // Deep stride-two reductions benefit from independent channel slices even
    // when the input plane is too small for the usual sampled grid.
    const uint64_t sampledSites = uint64_t(params.n) * params.oh * params.ow;
    const bool deepSamples = params.op == uint32_t(ConvolutionOperation::Forward) && params.groups == 1
        && params.sh == 2 && params.sw == 2 && params.n >= 4 && sampledSites >= 512 && sampledSites <= 8192
        && ((params.kh == 3 && params.kw == 3 && params.c >= 256 && params.k >= 256)
            || (params.c >= 80 && params.c <= 128 && params.k >= 64 && params.k <= 256
                && params.kh >= 5 && params.kw >= 5 && (params.kh != params.kw || (params.k <= 96 && params.c > params.k))));
    // Four interleaved 3x3 subfilters cover a stride-two 5x5 window.
    const bool interleaved = params.op == uint32_t(ConvolutionOperation::Forward) && params.groups == 1
        && params.kh == 5 && params.kw == 5 && params.sh == 2 && params.sw == 2
        && params.c >= 32 && params.c <= 128 && params.k >= 48 && params.k <= 256
        && (params.c | params.k) % 8 == 0 && uint64_t(params.n) * params.h * params.w >= 4096;
    // Narrow input channels leave room to transform two rows of six taps.
    const bool shortSeven = params.op == uint32_t(ConvolutionOperation::Forward) && params.groups == 1
        && params.sh == 2 && params.sw == 2 && params.kh == 7 && params.kw == 7 && params.c >= 64 && params.c <= 128
        && params.k >= 64 && params.k <= 128 && params.n >= 32 && uint64_t(params.h) * params.w <= 256;
    const bool shallowPhases = params.op == uint32_t(ConvolutionOperation::Forward) && params.groups > 1
        && params.sh == 2 && params.sw == 2 && params.kh >= 8 && params.kw >= 4 && params.kw < params.kh
        && params.fc <= 4 && params.k / params.groups >= 16 && params.k / params.groups <= 32 && sampledSites >= 8192;
    const uint32_t transformSlices = routes.amdForwardTransformSlices();
    const bool spatialTriplets = transformSlices && routes.unitStride();
    const bool widePhases = (transformSlices && !spatialTriplets) || shallowPhases || shortSeven || (params.op == uint32_t(ConvolutionOperation::Forward) && params.groups == 1 && params.sh == 2 && params.sw == 2 && params.kh >= 10 && params.kh <= 11 && params.kw >= 5 && params.kw <= 11 && params.c >= 8 && params.c <= 16 && (params.k == 32 || (params.k >= 64 && params.k <= 192)) && sampledSites >= 1024);
    const bool phaseForward = widePhases || interleaved || deepSamples || (params.op == uint32_t(ConvolutionOperation::Forward) && params.sh == 2 && params.sw == 2 && params.kh >= 3 && params.kw >= 3 && params.c >= 4 && params.c <= 128 && (params.k >= 24 || shortSamples) && params.k <= 192 && (params.n >= 8 || params.k >= 32) && (validSamples || alignedSamples || params.kh * params.kw > 9 || (params.n >= 32 && params.k <= 32)) && uint64_t(params.n) * params.h * params.w >= 4096);
    // Combine short output planes so a workgroup can span image boundaries.
    // Use a half-width filter panel for short groups with enough channels
    // to amortize the transform. The two panels together occupy 32 KiB.
    const bool slimGroups = params.op == uint32_t(ConvolutionOperation::Forward) && params.groups > 1 && routes.unitStride()
        && params.fc >= 16 && params.fc <= 32 && params.k / params.groups >= 8 && params.k / params.groups <= 16
        && params.n >= 8 && params.kh == params.kw && params.kh >= 7 && params.kh <= 11
        && params.h <= 24 && params.w <= 24 && uint64_t(params.n) * params.h * params.w >= 512
        && routes.limits.maxComputeSharedMemorySize >= 32768;
    // Interleave the four sampling phases of stride-two filters and keep
    // up to 36 outputs per group in a single transformed filter panel.
    // One 36-filter panel replaces two partially occupied 32-filter panels.
    // Interleaved filters use 32 channels per panel, including the tail.
    const bool extendedSample = !widePhases && !interleaved && phaseForward && params.groups == 1 && params.k > 32 && params.k <= 36
        && params.c >= 12 && params.c <= 128 && params.kh >= 5 && params.kw >= 4 && params.n >= 16 && uint64_t(params.h) * params.w <= 4096;
    const bool sampledGroups = extendedSample || (phaseForward && params.groups > 1 && params.n >= 16 && params.fc >= 6 && params.fc <= 12 && params.k / params.groups >= 28 && params.k / params.groups <= 36 && params.kh == params.kw && params.kh >= 7);
    const bool shallowGroupPairs = params.op == uint32_t(ConvolutionOperation::Forward) && routes.unitStride() && params.groups > 1 && params.kh == 5 && params.kw == 8 && !params.ph && !params.pw && params.n >= 16 && params.fc >= 4 && params.fc <= 8 && params.k / params.groups >= 32 && params.k / params.groups <= 48 && uint64_t(params.oh) * params.ow >= 768 && uint64_t(params.oh) * params.ow <= 1536;
    // For valid 3x3 dX the groups already supply independent workgroups.
    // One transform per tile can write the inverse transform directly.
    const bool groupedValidDx = pairDx && params.groups > 1 && routes.unitStride()
        && params.kh == 3 && params.kw == 3 && !params.ph && !params.pw
        && params.fc >= 32 && params.k / params.groups >= 32 && params.n >= 8
        && uint64_t(params.h) * params.w <= 512;
    const bool groupedPairs = shallowPhases || groupedValidDx || shallowGroupPairs || sampledGroups || slimGroups || (params.groups > 1 && routes.unitStride() && params.fc >= 6 && params.k / params.groups >= 8 && params.kh * params.kw >= 16 && uint64_t(params.n) * params.h * params.w >= 512 && (pairDx ? params.fc >= 20 : params.k / params.groups >= 20) && (params.kh * params.kw >= 36 || uint64_t(params.h) * params.w >= 1024));
    // Valid filters can use paired Winograd tiles even when a small batch
    // leaves too few output sites for the general selection threshold.
    const uint64_t validSites = uint64_t(params.n) * params.oh * params.ow;
    // Short padded planes with a deep reduction need more independent
    // workgroups. The last depth panel is zero-filled by the transform.
    const bool paddedPairs = routes.dense() && routes.unitStride() && params.op == uint32_t(ConvolutionOperation::Forward)
        && params.kh == params.kw && params.kh >= 6 && params.kh <= 11 && params.ph == (params.kh - 1) / 2 && params.pw == params.ph
        && params.c >= 24 && params.c <= 112 && params.k >= 32 && params.k <= 96
        && params.c * ((params.kh + 1) / 2) * ((params.kw + 1) / 2) >= 640
        && uint64_t(params.n) * ((params.oh + 2) / 3) * ((params.ow + 2) / 3) * ((params.k + 31) / 32) <= 3072;
    // A single packed grid amortizes the filter transform on shallow input planes.
    const bool shallowPairs = routes.dense() && routes.unitStride() && params.op == uint32_t(ConvolutionOperation::Forward)
        && params.c <= 3 && params.kh == 11 && params.kw == 11 && params.k >= 48 && params.k <= 96
        && params.n >= 4 && validSites >= 32768;
    const bool widePairs = params.kh == 5 && params.kw >= 9 && params.kw <= 11 && params.c >= 32 && params.k >= 96;
    const bool validPairs = routes.dense() && routes.unitStride() && !params.ph && !params.pw
        && params.n <= 4 && params.c >= 8 && params.c <= 112 && params.k >= 80 && params.k <= 192
        && (widePairs || (params.kh >= 6 && params.kh <= 8 && (params.kw == params.kh || (params.kw == 3 && params.c <= 48))))
        && validSites >= 2048 && validSites <= 8192 && params.op == uint32_t(ConvolutionOperation::Forward);
    // F(2,3) needs fewer subfilters on short rectangles, even with a partial edge tile.
    const bool rectangularGradient = pairDx && params.kh == 3 && params.kw == 5 && params.ph == 1 && params.pw == 2
        && params.n <= 4 && params.c >= 96 && params.c <= 128 && params.k >= 80 && params.k <= 128 && validSites >= 4096;
    const bool shortForward = params.op == uint32_t(ConvolutionOperation::Forward) && params.kh == 5 && params.ph == 2
        && ((params.kw == 3 && params.pw == 1 && params.c >= 96 && params.c <= 160 && params.k >= 128 && params.k <= 256
                && params.h <= 8 && params.w <= 8 && params.n >= 16)
            || (params.kw == 5 && params.pw == 2 && params.c >= 24 && params.c <= 40 && params.k >= 48 && params.k <= 64
                && params.n >= 32 && uint64_t(params.h) * params.w >= 192 && uint64_t(params.h) * params.w <= 320));
    // A valid 3x5 window needs only two transformed 3x3 blocks.
    const bool validRectangle = !pairDx && params.kh == 3 && params.kw == 5 && !params.ph && !params.pw
        && params.c >= 32 && params.c <= 96 && params.k >= 32 && params.k <= 128 && params.n >= 8;
    const bool rectangularTiles = routes.unitStride() && params.groups == 1 && (validRectangle || rectangularGradient || shortForward || (validPairs && widePairs));
    const bool groupedTriplets = groupedPairs && routes.unitStride() && params.kh == params.kw && params.ph == params.kh / 2 && params.pw == params.ph
        && ((pairDx && params.kh == 9 && params.n >= 4 && params.n <= 16 && params.fc <= 32 && params.k / params.groups <= 16 && params.h <= 16 && params.w <= 16)
            || (!pairDx && params.kh == 7 && params.n <= 4 && params.fc >= 64 && params.fc <= 128 && params.k / params.groups >= 32 && params.k / params.groups <= 64 && validSites >= 1024 && validSites <= 4096));
    const bool deepGroupGradient = groupedPairs && pairDx && routes.unitStride() && params.kh == 7 && params.kw == 7 && params.ph == 3 && params.pw == 3 && params.n <= 4 && params.fc >= 64 && params.fc <= 128 && params.k / params.groups >= 32 && params.k / params.groups <= 64 && validSites >= 1024 && validSites <= 4096;
    const bool horizontalTriplets = params.op == uint32_t(ConvolutionOperation::Forward) && routes.unitStride() && params.groups == 1 && params.kh == 3 && params.kw == 5 && params.ph == 1 && params.pw == 2 && params.n <= 4 && params.c >= 96 && params.c <= 128 && params.k >= 80 && params.k <= 128 && validSites >= 4096 && validSites <= 8192;
    // F(2,3) reduces filter panels for large windows. Avoid the extra output
    // tiles on long planes and the merge overhead on tiny valid outputs.
    const auto shortSide = std::min(params.kh, params.kw);
    const auto longSide = std::max(params.kh, params.kw);
    const bool largeWindowForward = params.op == uint32_t(ConvolutionOperation::Forward)
        && params.c >= 16 && params.k >= 12 && validSites >= 1024 && validSites <= 32768
        && ((shortSide >= 6 && longSide >= 7 && longSide <= 10 && params.c <= 112 && params.k <= 144
                && (params.k <= 32 || (!params.ph && !params.pw && params.c >= 32)))
            || (shortSide >= 3 && shortSide <= 5 && longSide >= 7 && longSide <= 9 && params.c <= 64 && params.k <= 128));
    const bool paddedWindowGradient = pairDx && params.kh == params.kw && params.kh >= 6 && params.kh <= 9
        && params.ph && params.pw && params.c >= 24 && params.c <= 112 && params.k >= 12 && params.k <= 48;
    const bool windowTriplets = routes.unitStride() && params.groups == 1 && (largeWindowForward || paddedWindowGradient);
    // Split deep centered filters across the batch when a small spatial
    // grid would otherwise leave most compute units idle.
    // A large grid can write complete 3x3 results without a second dispatch.
    const bool singlePass = routes.dense() && routes.unitStride() && params.kh == 3 && params.kw == 3
        && ((pairDx && params.ph == 1 && params.pw == 1 && params.c >= 32 && params.c <= 64
                && params.k >= 16 && params.k <= 32 && uint64_t(params.h) * params.w >= 16384)
            || (!pairDx && params.n >= 16 && params.c % 32 == 0 && params.k % 32 == 0
                && params.c >= 64 && params.c <= 128 && params.k >= 64 && params.k <= 128
                && uint64_t(params.h) * params.w >= 256 && uint64_t(params.h) * params.w <= 1024
                && ((params.c > params.k && params.ph == 1 && params.pw == 1) || (params.c < params.k && !params.ph && !params.pw))));
    // Split long channel reductions across a small batch of 3x3 images.
    const bool largeReduction = routes.dense() && routes.unitStride() && !pairDx && params.kh == 3 && params.kw == 3
        && params.ph == 1 && params.pw == 1 && params.c >= 384 && params.k >= 128 && params.n <= 4;
    const bool deepPlane = (splitImageDx || routes.dense()) && routes.unitStride() && params.kh == 3 && params.kw == 3
        && params.ph == 1 && params.pw == 1 && params.n >= 8 && uint64_t(params.h) * params.w <= 256
        && std::min(params.c, params.k) >= 128 && std::max(params.c, params.k) > 256;
    // A 9x9 filter decomposes into complete 3x3 blocks without padded taps.
    const bool compactTriplets = slimGroups && params.kh == 9 && params.ph == 4 && params.pw == 4 && params.fc % 8 == 0;
    // Four 3x3 subfilters keep full channel panels for medium depth groups.
    const bool balancedGroups = groupedPairs && routes.unitStride() && params.kh == 5 && params.kw == 5
        && params.ph == 2 && params.pw == 2 && params.fc % 8 == 0 && params.fc >= 24 && params.fc <= 32
        && params.k / params.groups >= 24 && params.k / params.groups <= 32 && (params.k / params.groups) % 8 == 0;
    const bool triplets = spatialTriplets || largeReduction || singlePass || balancedGroups || compactTriplets || groupedValidDx || deepPlane || windowTriplets || horizontalTriplets || deepGroupGradient || groupedTriplets || rectangularTiles || (routes.dense() && routes.unitStride() && params.op == uint32_t(ConvolutionOperation::Forward) && params.kh == 5 && params.kw == 5 && !params.ph && !params.pw && params.oh % 2 == 0 && params.ow % 2 == 0 && params.n >= 8 && params.c >= 64 && params.c <= 192 && params.k >= 32 && params.k <= 96 && validSites >= 2048 && validSites <= 18432);
    // Split the reduction when small batches or short planes leave too few output tiles.
    const bool shortPlaneGradient = params.kh == 5 && params.kw == 5 && params.c >= 24 && params.c <= 48
        && params.k >= 48 && params.k <= 80 && params.n >= 32 && params.ph == 2 && params.pw == 2
        && uint64_t(params.h) * params.w >= 192 && uint64_t(params.h) * params.w <= 384;
    const bool smallBatchGradient = params.kh == 6 && params.kw == 6 && params.c >= 64 && params.c <= 128
        && params.k >= 32 && params.k <= 48 && params.n <= 2 && params.ph == 2 && params.pw == 2
        && uint64_t(params.h) * params.w >= 2048 && uint64_t(params.h) * params.w <= 4096;
    const bool splitGradient = pairDx && routes.unitStride() && params.groups == 1 && (shortPlaneGradient || smallBatchGradient);
    const bool splitValid = !pairDx && routes.unitStride() && params.groups == 1 && !params.ph && !params.pw
        && params.kh == 10 && params.kw == 10 && params.c >= 16 && params.c <= 32 && params.k >= 64 && params.k <= 96
        && params.n <= 4 && validSites >= 1024 && validSites <= 4096;
    const bool splitGroupGradient = groupedPairs && pairDx && params.kh == 9 && params.kw == 9 && params.n >= 4 && params.n <= 16
        && params.fc >= 16 && params.fc <= 32 && params.k / params.groups >= 8 && params.k / params.groups <= 16
        && params.h <= 16 && params.w <= 16;
    // Two spatial panels amortize the long reduction for dense valid 2x2 filters.
    const bool splitTwoByTwo = !pairDx && params.groups == 1 && routes.unitStride() && params.kh == 2 && params.kw == 2 && !params.ph && !params.pw
        && params.n >= 2 && params.n <= 4 && params.c >= 256 && params.c % 8 == 0 && params.k >= 128 && validSites >= 4096 && validSites <= 8192;
    const bool packedPlane = splitTwoByTwo || splitValid || splitGradient || shallowPairs || triplets || paddedPairs || validPairs || groupedPairs || (routes.unitStride() && params.n >= 4 && params.kh * params.kw > 9 && params.c >= 4 && params.c <= 256 && params.k >= 12 && params.k <= 256 && uint64_t(params.h) * params.w < 512 && uint64_t(params.n) * params.h * params.w >= 2048);
    // Small batches with a single output panel per group can share transformed
    // filters across the spatial tiles without splitting the channel reduction.
    const bool compactGroupedForward = groupedPairs && params.nan == CONV_ALGO_DIRECT && params.n <= 4
        && params.fc >= 8 && params.fc <= 32 && params.k / params.groups <= 32
        && params.kh == params.kw && params.kh >= 5 && params.kh <= 10 && params.ph == (params.kh - 1) / 2 && params.pw == params.ph
        && uint64_t(params.h) * params.w >= 2048;
    // A shallow grid can amortize channel reduction across multiple workgroups.
    // Keep the sampled filter depth constant for aligned panels. Three slices
    // balance register use and output traffic on the larger spatial grids.
    const bool alignedGrid = params.c >= 32 && params.c <= 96 && params.k >= 64 && params.k <= 128
        && (params.c | params.k) % 32 == 0 && params.kh >= 3 && params.kh <= 5
        && ((!params.ph && !params.pw) || params.kh == 4) && sampledSites >= 4096 && sampledSites <= 16384;
    const bool shallowGrid = params.kh >= 9 && params.c >= 16 && params.c <= 24 && params.k == 32
        && params.n >= 16 && sampledSites >= 16384;
    const bool fixedSample = phaseForward && params.groups == 1 && params.kh == params.kw && (alignedGrid || shallowGrid);
    const bool splitSampled = widePhases || interleaved || fixedSample || deepSamples || (phaseForward && params.groups == 1 && params.kh == params.kw && params.kh % 2 == 1 && params.ph == params.kh / 2 && params.pw == params.ph && params.c >= 32 && params.c <= 112 && params.k <= 96 && ((params.kh == 5 && params.n == 1 && params.c % 8 == 0) || (params.kh >= 7 && params.n >= 16)) && uint64_t(params.n) * ((params.oh + 2) / 3) * ((params.ow + 2) / 3) * ((params.k + 31) / 32) <= 4096);
    if (routes.vendor == DeviceVendor::Amd && (pairDx || (params.op == uint32_t(ConvolutionOperation::Forward) && (((validSamples || alignedSamples || shortSamples || evenSamples) && phaseForward) || splitValid || triplets || paddedPairs || splitSampled || sampledGroups || slimGroups || params.nan == CONV_ALGO_FORWARD_LOCAL || shallowGroupPairs || compactGroupedForward || (validPairs && params.nan == CONV_ALGO_DIRECT))))
        && (routes.panel() || splitImageDx) && (phaseForward || phaseDx || routes.unitStride()) && (params.groups == 1 || groupedPairs) && params.dh == 1 && params.dw == 1
        && params.kh >= 2 && params.kw >= 2 && params.kh <= 11 && params.kw <= 11 && (spatialTriplets || largeReduction || singlePass || groupedValidDx || deepPlane || phaseForward || params.kh * params.kw > 9 || (params.kh == 2 && params.kw == 2)) && (packedPlane || phaseForward || phaseDx || (uint64_t(params.n) * params.oh * params.ow >= 5500 && uint64_t(params.h) * params.w >= 160))
        && params.ph < params.kh && params.pw < params.kw && params.mode == VKDNN_CROSS_CORRELATION && params.n
        && params.alpha == 1 && params.beta == 0 && params.k >= 8 && (packedPlane || phaseForward || params.c >= 8) && params.k <= 512 && params.c <= 512 && (pairDx || groupedPairs || params.k >= 12)
        && params.h && params.w && params.oh && params.ow && params.h <= 65535 && params.w <= 65535
        && routes.limits.maxComputeWorkGroupInvocations >= 256 && routes.limits.maxComputeWorkGroupSize[0] >= 256
        && routes.limits.maxComputeSharedMemorySize >= 16384)
    {
        auto t = params;
        t.nan = WINOGRAD_WEIGHTS_FORWARD;
        if (pairDx)
        {
            std::swap(t.aOffset, t.bOffset);
            std::swap(t.c, t.k);
            std::swap(t.h, t.oh);
            std::swap(t.w, t.ow);
            t.ph = t.kh - 1 - t.ph;
            t.pw = t.kw - 1 - t.pw;
            t.nan = WINOGRAD_WEIGHTS_DX;
        }
        // Each group has independent weights. Keep its tiles together across images.
        t.c /= params.groups;
        t.k /= params.groups;
        t.fc = t.c;
        // Split dX into four disjoint spatial phases, each with dense gradient samples.
        const uint32_t step = phaseDx ? 2 : 1;
        t.groups = groupedPairs ? params.groups : step * step;
        // Pack both horizontal residues when a single residue occupies half a panel.
        const bool shortColumns = params.c >= 14 && params.c <= 16 && params.k >= 24 && params.k <= 48 && params.n >= 16
            && params.kh == 8 && params.kw == 8 && params.ph == 3 && params.pw == 3 && phaseArea >= 512 && phaseArea <= 4096;
        const bool mergeColumns = phaseDx && (pairedColumns || shortColumns);
        if (mergeColumns) { t.groups = step; }
        const bool columnTriplets = phaseDx && pairedColumns;
        const bool phaseTriplets = phaseDx && params.kh == 5 && params.kw == 5 && params.c >= 32 && params.c <= 96
            && params.k >= 32 && params.k <= 96 && uint64_t(params.h) * params.w >= 16384;
        if (widePhases)
        {
            // Each residue uses one subfilter per three taps on its axis.
            auto phaseBlocks = [](uint32_t extent)
            {
                return (extent + 5) / 6 + (extent + 4) / 6;
            };
            t.c *= phaseBlocks(t.kh) * phaseBlocks(t.kw);
        }
        else if (columnTriplets || phaseTriplets)
        {
            t.c *= ((t.kh + 5) / 6) * ((t.kw + 5) / 6);
        }
        else if (interleaved) { t.c *= 4; }
        else if (triplets) { t.c *= ((t.kh + 2) / 3) * ((t.kw + 2) / 3); }
        else if (phaseForward)
        {
            // Each output site consumes both even and odd input samples.
            auto pairsPerAxis = [](uint32_t extent)
            {
                return (extent + 3) / 4 + (extent + 2) / 4;
            };
            t.c *= pairsPerAxis(t.kh) * pairsPerAxis(t.kw);
        }
        else
        {
            t.c *= ((t.kh + 2 * step - 1) / (2 * step)) * ((t.kw + 2 * step - 1) / (2 * step));
        }
        uint32_t panelWidth = slimGroups && !compactTriplets ? 16 : 32;
        if (sampledGroups) { panelWidth = 36; }
        const uint32_t blocks = (t.k + panelWidth - 1) / panelWidth;
        const uint64_t pairs = uint64_t((t.c + 7) / 8) * 8 * blocks * panelWidth * t.groups;
        const uint32_t imagesPerGrid = (packedPlane || phaseDx || phaseForward) ? t.n : 1;
        const uint32_t tileSide = (phaseTriplets || widePhases || columnTriplets || interleaved || triplets) ? 2 * step : 3 * step;
        const uint32_t leadingColumn = mergeColumns && t.pw % 2 == 0 ? 1 : 0;
        const uint64_t tiles = (uint64_t((t.ow + leadingColumn + tileSide - 1) / tileSide) * ((t.oh + tileSide - 1) / tileSide) * imagesPerGrid + 31) / 32;
        if (tiles <= routes.limits.maxComputeWorkGroupCount[0] && uint64_t(blocks) * t.n * t.groups <= routes.limits.maxComputeWorkGroupCount[1]
            && pairs * 64 <= routes.limits.maxStorageBufferRange && pairs <= uint64_t(routes.limits.maxComputeWorkGroupCount[0]) * 256
            && uint64_t(t.n) * params.groups * t.fc * t.h <= (UINT32_MAX - t.aOffset) / t.w && uint64_t(t.n) * params.groups * t.k * t.oh <= (UINT32_MAX - t.cOffset) / t.ow
            && uint64_t(params.groups) * t.fc * t.k * t.kh * t.kw <= UINT32_MAX - t.bOffset)
        {
            // A small grid leaves compute units idle during long channel reductions.
            // Interleave channel slices and merge them after the inverse transform.
            const uint64_t outputs = uint64_t(t.n) * t.groups * t.k * t.oh * t.ow;
            uint32_t slices = paddedPairs ? 8 : 2;
            if (deepPlane && !pairDx) { slices = 4; }
            else if (deepGroupGradient) { slices = 3; }
            else if (triplets && !deepPlane) { slices = horizontalTriplets ? 6 : 4; }
            if (splitSampled)
            {
                slices = tiles * blocks <= 32 ? 12 : 8;
                if (params.kh == 5 || (params.kh == 7 && params.k > 64)) { slices = 4; }
            }
            if (validPairs && params.kw == 3 && params.kh == 7) { slices = 4; }
            // Tail channels are zero-filled in the sampled transform.
            const bool splitTail = (extendedSample && tiles * blocks <= 512) || (phaseForward && params.groups == 1 && params.kh == 5 && params.kw == 5 && params.c >= 64 && params.c <= 96 && params.k >= 64 && params.k <= 96 && params.c % 8 != 0 && tiles * blocks <= 512);
            if (splitTail || splitGradient || splitValid || splitGroupGradient) { slices = 4; }
            // A large tile grid already covers the device. Limit partial writes on short reductions.
            if (extendedSample && tiles >= 128 && params.c <= 32) { slices = 2; }
            if (groupedTriplets) { slices = 2; }
            if (compactTriplets || (shortForward && params.kw == 5) || (validPairs && widePairs)) { slices = 3; }
            const bool splitSampledValid = phaseForward && params.groups == 1 && !params.ph && !params.pw && params.kh == 5 && params.kw == 5 && params.n >= 16 && params.c >= 24 && params.c <= 40 && params.k >= 48 && params.k <= 64 && tiles * blocks <= 128;
            if (splitSampledValid) { slices = 4; }
            if (deepSamples) { slices = params.c <= 128 && params.c % 32 == 0 ? 8 : 6; }
            if (fixedSample) { slices = params.c >= 96 ? 4 : 3; }
            if (interleaved) { slices = params.c <= 48 ? 2 : 3; }
            if (widePhases) { slices = shortSeven ? 6 : 3; }
            if ((interleaved && params.c <= 48 && tiles * blocks >= 192) || (widePhases && tiles * blocks >= 192)) { slices = 1; }
            if (transformSlices) { slices = transformSlices; }
            const uint64_t splitBytes = pairs * 64 + outputs * slices * sizeof(float);
            const bool splitShortGrid = phaseForward && (shortSamples || evenSamples) && tiles * blocks <= 128;
            const bool splitGroups = !shallowPhases && !(validSamples && phaseForward) && slices > 1 && !singlePass && !balancedGroups && !groupedValidDx && (splitTwoByTwo || splitSampledValid || splitGroupGradient || splitValid || splitGradient || splitTail || splitShortGrid || triplets || paddedPairs || splitSampled || (groupedPairs && pairDx && t.c >= 640 && tiles * blocks * t.groups <= 96) || (validPairs && t.c >= 256 && (tiles * blocks * t.groups <= 192 || (params.kw == 3 && params.kh == 7))))
                && (triplets || paddedPairs || splitTail || splitValid || splitGradient || t.c % 8 == 0)
                && splitBytes <= routes.limits.maxStorageBufferRange && (outputs + 255) / 256 <= routes.limits.maxComputeWorkGroupCount[0]
                && blocks * t.groups * slices <= routes.limits.maxComputeWorkGroupCount[1];
            if (auto error = reservePartial(context, splitGroups ? splitBytes : pairs * 64); error != vkdnnSuccess) { return error; }
            static constexpr uint32_t pair32[] =
#include "narrow_pairs_spv.inc"
                ;
            static constexpr uint32_t pair64[] =
#include "narrow_pairs_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary paired[] = { pair32, pair64 };
            static constexpr uint32_t phase32[] =
#include "narrow_phase_spv.inc"
                ;
            static constexpr uint32_t phase64[] =
#include "narrow_phase_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary phases[] = { phase32, phase64 };
            static constexpr uint32_t columns32[] =
#include "narrow_phase_columns_spv.inc"
                ;
            static constexpr uint32_t columns64[] =
#include "narrow_phase_columns_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary columnPhases[] = { columns32, columns64 };
            static constexpr uint32_t interleavedTiles32[] =
#include "narrow_interleaved_spv.inc"
                ;
            static constexpr uint32_t interleavedTiles64[] =
#include "narrow_interleaved_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary interleavedTiles[] = { interleavedTiles32, interleavedTiles64 };
            static constexpr uint32_t wideTiles32[] =
#include "narrow_wide_phases_spv.inc"
                ;
            static constexpr uint32_t wideTiles64[] =
#include "narrow_wide_phases_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary wideTiles[] = { wideTiles32, wideTiles64 };
            static constexpr uint32_t columnTiles32[] =
#include "narrow_column_triplets_spv.inc"
                ;
            static constexpr uint32_t columnTiles64[] =
#include "narrow_column_triplets_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary columnTiles[] = { columnTiles32, columnTiles64 };
            static constexpr uint32_t phaseTiles32[] =
#include "narrow_phase_triplets_spv.inc"
                ;
            static constexpr uint32_t phaseTiles64[] =
#include "narrow_phase_triplets_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary phaseTiles[] = { phaseTiles32, phaseTiles64 };
            static constexpr uint32_t alignedTiles32[] =
#include "narrow_aligned_pairs_spv.inc"
                ;
            static constexpr uint32_t alignedTiles64[] =
#include "narrow_aligned_pairs_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary alignedTiles[] = { alignedTiles32, alignedTiles64 };
            static constexpr uint32_t sampled32[] =
#include "narrow_sampled_spv.inc"
                ;
            static constexpr uint32_t sampled64[] =
#include "narrow_sampled_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary sampled[] = { sampled32, sampled64 };
            static constexpr uint32_t packed32[] =
#include "narrow_packed_spv.inc"
                ;
            static constexpr uint32_t packed64[] =
#include "narrow_packed_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary packed[] = { packed32, packed64 };
            static constexpr uint32_t grouped32[] =
#include "narrow_grouped_spv.inc"
                ;
            static constexpr uint32_t grouped64[] =
#include "narrow_grouped_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary grouped[] = { grouped32, grouped64 };
            static constexpr uint32_t slimGrouped32[] =
#include "narrow_grouped_slim_spv.inc"
                ;
            static constexpr uint32_t slimGrouped64[] =
#include "narrow_grouped_slim_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary slimGrouped[] = { slimGrouped32, slimGrouped64 };
            static constexpr uint32_t sampledGrouped32[] =
#include "narrow_grouped_sampled_spv.inc"
                ;
            static constexpr uint32_t sampledGrouped64[] =
#include "narrow_grouped_sampled_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary sampledGrouped[] = { sampledGrouped32, sampledGrouped64 };
            static constexpr uint32_t tripletShader32[] =
#include "narrow_triplets_spv.inc"
                ;
            static constexpr uint32_t tripletShader64[] =
#include "narrow_triplets_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary tripletShader[] = { tripletShader32, tripletShader64 };
            const auto* shader = phaseDx ? phases : paired;
            if (mergeColumns) { shader = columnPhases; }
            if (phaseForward) { shader = sampled; }
            if (packedPlane) { shader = packed; }
            if (splitTwoByTwo || splitValid || splitGradient || groupedPairs || validPairs || paddedPairs) { shader = slimGroups ? slimGrouped : grouped; }
            if (sampledGroups) { shader = sampledGrouped; }
            if (triplets) { shader = tripletShader; }
            // Every lane loads and stores a complete horizontal pair. No partial images or channel panels.
            if (singlePass && !pairDx && params.ph == 1 && params.pw == 1 && (t.w | t.h | t.aOffset | t.cOffset) % 2 == 0
                && uint64_t(t.n) * t.h * t.w % 128 == 0)
            {
                shader = alignedTiles;
            }
            if (interleaved) { shader = interleavedTiles; }
            if (widePhases) { shader = wideTiles; }
            if (columnTriplets) { shader = columnTiles; }
            if (phaseTriplets) { shader = phaseTiles; }
            vkdnnMemory_t io[] = { pairDx ? w : x, pairDx ? x : w, y, context->convolutionPartial };
            const bool specializeFilter = largeReduction || phaseTriplets || (singlePass && params.ph == 1) || balancedGroups || groupedValidDx || deepGroupGradient || (deepPlane && pairDx) || (fixedSample && shader == sampled);
            // Specialize packed spatial indexing. Sampled forward tiles usually benefit
            // from the generic loop on strided inputs.
            const bool specializeGradient = pairDx && (params.sh == 1 || params.c <= 64 || params.k % 32 == 0)
                && (params.n > 1 || params.k <= 32) && (params.ph || params.kh == params.kw);
            const bool specializeForward = !pairDx && routes.unitStride() && params.kh <= 7 && params.kw <= 8
                && (params.kh != 4 || phaseArea >= 1024) && (phaseArea >= 512 || params.kh <= 5);
            const bool specializeTransform = transformSlices || specializeGradient || specializeForward;
            const uint32_t filterSide = specializeFilter ? t.kh : 0;
            const uint32_t filterChannels = specializeFilter ? t.fc : 0;
            auto result = dispatchBuffers(context, io, 4, shader, &t, sizeof(t), uint32_t((pairs + 255) / 256), 1, splitGroups ? NARROW_PATH_FILTER : NARROW_PATH_GROUP_FILTER, nullptr, filterSide, filterChannels, specializeTransform);
            if (result != vkdnnSuccess) { return result; }
            if (splitGroups)
            {
                t.sh = slices;
                t.sw = uint32_t(pairs * 16);
                t.count = uint32_t(outputs);
                result = dispatchBuffers(context, io, 4, shader, &t, sizeof(t), uint32_t(tiles), blocks * t.groups * t.sh, NARROW_PATH_SLICED, nullptr, filterSide, filterChannels, specializeTransform);
                if (result != vkdnnSuccess) { return result; }
                return dispatchBuffers(context, io, 4, shader, &t, sizeof(t), (t.count + 255) / 256, 1, NARROW_PATH_MERGE);
            }
            return dispatchBuffers(context, io, 4, shader, &t, sizeof(t), uint32_t(tiles), blocks * (t.n / imagesPerGrid) * t.groups, NARROW_PATH_GROUP_FORWARD, nullptr, filterSide, filterChannels, specializeTransform);
        }
    }
    if (splitImageDx)
    {
        auto status = wideImage(context, x, w, y, params, false, true);
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    // Fold groups into the batch while retaining a separate filter base per group.
    const bool groupedPoint = params.groups > 1 && params.fc >= 16 && params.fc <= 32 && params.fc % 8 == 0
        && params.k / params.groups == 12 && params.n >= 16;
    // A short reduction fits in registers. Each lane reuses dY across eight input channels.
    if (routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::BackwardData)
        && params.kh == 1 && params.kw == 1 && routes.unitStride() && !params.ph && !params.pw
        && (groupedPoint || (params.groups == 1 && (params.k == 16 || params.k == 24))) && params.c >= 16 && params.c % 8 == 0 && params.alpha == 1 && params.beta == 0
        && params.h == params.oh && params.w == params.ow && params.n && params.h && params.w && routes.workgroup(12288)
        && routes.limits.maxComputeWorkGroupInvocations >= 256 && routes.limits.maxComputeWorkGroupSize[0] >= 256)
    {
        const uint64_t spatial = uint64_t(params.h) * params.w;
        const uint64_t panels = uint64_t(params.n) * (params.c / 8);
        if (((groupedPoint && spatial >= 2048) || spatial >= 16384) && spatial % 256 == 0 && spatial / 256 <= routes.limits.maxComputeWorkGroupCount[0]
            && panels <= routes.limits.maxComputeWorkGroupCount[1] && spatial <= (UINT32_MAX - params.cOffset) / params.n / params.c
            && spatial <= (UINT32_MAX - params.bOffset) / params.n / params.k && params.c <= (UINT32_MAX - params.aOffset) / params.k)
        {
            struct ShortPanel
            {
                uint32_t area, channels, outputs, groups, srcOffset, weightOffset, dstOffset;
                float alpha, beta;
            } panel{ uint32_t(spatial), params.fc, params.k / params.groups, params.groups, params.aOffset, params.bOffset, params.cOffset, params.alpha, params.beta };
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionPointDxTransposeSpirv, &panel, sizeof(panel), uint32_t(spatial / 256), uint32_t(panels));
        }
    }
    // Pack complete channel panels across images so short tile rows do not waste a workgroup.
    const bool validGradient = !params.ph && !params.pw && params.c >= 64 && params.c <= 96 && params.k >= 64 && params.k <= 192
        && params.n >= 8 && params.w >= 12 && params.w <= 24 && params.h >= 16 && params.h <= 48;
    const bool wideGradient = params.ph == 1 && params.pw == 1 && params.c > 256 && params.c <= 512 && params.k >= 128 && params.k <= 256
        && params.n <= 4 && params.w >= 24 && params.w <= 64 && params.h >= 24 && params.h <= 64;
    if (routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::BackwardData) && params.groups == 1
        && params.kh == 3 && params.kw == 3 && routes.unitStride() && params.dh == 1 && params.dw == 1
        && params.mode == VKDNN_CROSS_CORRELATION && params.alpha == 1 && params.beta == 0
        && params.c % 32 == 0 && params.k % 32 == 0 && (validGradient || wideGradient))
    {
        auto status = wideImage(context, x, w, y, params, false, true);
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    // Stride-parity tiles pay off on wide input gradients. Grouped unit
    // stride uses the same window when a complete group fits in a tile.
    const bool strideWindow = params.sh == 2 && params.sw == 2 && params.fc >= 32 && params.kh * params.kw >= 12
        && (params.fc >= 96 || params.groups > 1 || uint64_t(params.h) * params.w >= 16384);
    const bool groupWindow = params.groups > 1 && routes.unitStride() && params.fc >= 16 && params.fc <= 32 && params.kh * params.kw >= 16;
    const bool regularDx = (strideWindow || groupWindow) && params.groups && params.fc >= 8 && params.fc <= 128
        && params.k / params.groups >= 12 && params.k / params.groups <= 48 && params.kh <= 11 && params.kw <= 11;
    // A horizontal kernel with vertical stride two contributes only to even rows.
    const bool rowDx = params.groups == 1 && params.kh == 1 && params.kw >= 5 && params.kw <= 9
        && params.sh == 2 && params.sw == 1 && !params.ph && params.pw < params.kw && params.fc >= 16 && params.fc <= 64
        && params.k >= 32 && params.k <= 128 && params.w % 16 == 0 && params.fc % 16 == 0
        && uint64_t(params.n) * params.h * params.w >= 65536 && context->preserveFloat32 && params.mode == VKDNN_CROSS_CORRELATION;
    const bool compactDx = routes.unitStride() && params.groups > 1 && params.fc >= 8 && params.fc <= 16
        && params.k / params.groups >= 8 && params.k / params.groups <= 64 && params.kh >= 2 && params.kw >= 2
        && params.kh <= 3 && params.kw <= 3 && params.h <= 16 && params.w <= 8;
    if (routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::BackwardData)
        && ((params.nan == CONV_ALGO_GATHER && routes.panel() && (compactDx || regularDx)) || fewChannelWindow || rowDx)
        && params.alpha == 1 && params.beta == 0 && params.groups && params.dh == 1 && params.dw == 1
        && params.n && params.h && params.w && params.oh && params.ow && params.c && routes.workgroup(18432)
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.cOffset) / params.w
        && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - params.aOffset
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.bOffset) / params.ow)
    {
        const uint32_t tileWidth = fewChannelWindow ? 12u : 8u;
        uint64_t gx = uint64_t((params.w - 1) / (tileWidth * params.sw) + 1) * ((params.h - 1) / (8 * params.sh) + 1) * params.sh * params.sw;
        if (rowDx) { gx = uint64_t((params.w - 1) / 16 + 1) * ((params.oh - 1) / 4 + 1); }
        const uint32_t block = (compactDx || fewChannelWindow || rowDx) ? 16u : 32u;
        const uint64_t gy = uint64_t(params.n) * params.groups * ((params.fc + block - 1) / block);
        if (gx <= routes.limits.maxComputeWorkGroupCount[0] && gy <= routes.limits.maxComputeWorkGroupCount[1])
        {
            auto stage = params;
            std::swap(stage.aOffset, stage.bOffset);
            std::swap(stage.c, stage.k);
            std::swap(stage.h, stage.oh);
            std::swap(stage.w, stage.ow);
            stage.fc = stage.c / stage.groups;
            if (compactDx || rowDx)
            {
                // Transpose the channel axes and reverse the filter along the sampled axes.
                stage.ph = params.kh - 1 - params.ph;
                stage.pw = params.kw - 1 - params.pw;
            }
            vkdnnMemory_t io[] = { w, x, y };
            const auto* window = (compactDx || rowDx) ? convolutionForwardGroup4Spirv : convolutionForwardWindowSpirv;
            if (fewChannelWindow) { window = convolutionDxWideWindowSpirv; }
            return dispatchBuffers(context, io, 3, window, &stage, sizeof(stage), uint32_t(gx), uint32_t(gy));
        }
    }
    if (routes.vendor == DeviceVendor::Amd && params.nan == CONV_ALGO_DIRECT && amdValidWinograd(params))
    {
        auto status = wideImage(context, x, w, y, params, false);
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    // Flatten short tile rows across the batch without mixing filter groups.
    if (routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::Forward)
        && params.nan == CONV_ALGO_DIRECT && params.groups > 1 && params.groups <= 16 && params.n >= 8 && params.n <= 64
        && params.kh == 3 && params.kw == 3 && routes.unitStride() && !params.ph && !params.pw && params.dh == 1 && params.dw == 1
        && params.fc >= 48 && params.fc <= 96 && params.k / params.groups >= 48 && params.k / params.groups <= 96
        && params.oh >= 8 && params.ow >= 8 && params.oh <= 24 && params.ow <= 24 && params.alpha == 1 && params.beta == 0)
    {
        auto status = wideImage(context, x, w, y, params, false, true);
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    // Horizontal filters reuse neighboring samples across four output columns.
    const bool channelSlices = params.kh == 3 && params.kw == 3 && params.sh == 2 && params.sw == 2 && !params.ph && !params.pw
        && params.fc >= 8 && params.fc <= 128 && params.groups && params.k / params.groups <= 4
        && (params.groups == 1 || params.fc >= 16);
    const bool fewFilters = params.groups && params.k / params.groups <= 4 && params.fc >= 16 && params.kh * params.kw >= 12
        && params.kh >= 2 && params.kw >= 2 && params.kh <= 11 && params.kw <= 11 && params.sh <= 2 && params.sw <= 2
        && params.mode == VKDNN_CROSS_CORRELATION;
    const bool strip = params.kh == 1 && params.kw >= 3 && params.kw <= 11 && params.sh <= 2 && params.sw <= 2
        && params.groups && params.fc >= 8 && params.fc <= 32 && params.k / params.groups >= 16 && params.k / params.groups <= 128
        && params.ow >= 12 && (params.fc <= 24 || params.sh > 1 || params.groups > 1);
    const bool compactGroup = params.groups > 1 && params.fc >= 8 && params.fc <= 32
        && params.k / params.groups >= 8 && params.k / params.groups <= 32 && params.kh >= 2 && params.kw >= 2
        && params.kh <= 3 && params.kw <= 3 && params.ow <= 8 && params.oh <= 16 && routes.unitStride();
    if (routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::Forward) && context->preserveFloat32
        && params.mode == VKDNN_CROSS_CORRELATION && ((params.nan == CONV_ALGO_DIRECT && (strip || compactGroup || fewFilters || channelSlices)) || (channelSlices && params.nan == CONV_ALGO_FORWARD_PANEL_BATCH))
        && params.alpha == 1 && params.beta == 0 && params.dh == 1 && params.dw == 1
        && params.n && params.h && params.w && params.oh && params.ow && params.c && routes.workgroup(5504)
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.aOffset) / params.w
        && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - params.bOffset
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.cOffset) / params.ow)
    {
        uint64_t gx = strip ? ((uint64_t(params.ow) + 15) / 16) * ((uint64_t(params.oh) + 3) / 4) : ((uint64_t(params.ow) + 7) / 8) * ((uint64_t(params.oh) + 7) / 8);
        // Match the 60 spatial lanes in smallOutput for large stride-two windows.
        if (fewFilters && params.kh == 11 && params.kw == 11 && params.sh == 2 && params.sw == 2)
        {
            gx = ((uint64_t(params.ow) + 11) / 12) * ((uint64_t(params.oh) + 4) / 5);
            // Long reductions over a few filters leave too few spatial workgroups.
            // Partition input channels only when the partial grid fits in scratch.
            constexpr uint32_t parts = 4;
            const uint64_t images = uint64_t(params.n) * params.groups;
            if (params.fc >= 32 && gx * images <= 512)
            {
                auto status = splitForwardChannels(convolutionForwardGroup4Spirv, gx, images, parts);
                if (status != vkdnnErrorNotSupported) { return status; }
            }
        }
        if (channelSlices) { gx = (uint64_t(params.ow) * params.oh + 15) / 16; }
        const uint64_t gy = uint64_t(params.n) * params.groups * ((params.k / params.groups + 15) / 16);
        if (gx <= routes.limits.maxComputeWorkGroupCount[0] && gy <= routes.limits.maxComputeWorkGroupCount[1])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionForwardGroup4Spirv, &params, sizeof(params), uint32_t(gx), uint32_t(gy));
        }
    }
    // Share a window across filters when direct sampling would reload overlapping patches.
    const auto windowArea = uint64_t(params.h) * params.w;
    // Wide filters with few input channels reuse the same patch across multiple filter blocks.
    // Use a 12-column tile when a group has at most sixteen output filters.
    const bool narrowPlaneWindow = params.groups == 1 && routes.unitStride() && params.n >= 32
        && params.fc >= 16 && params.fc <= 32 && params.k >= 9 && params.k <= 16
        && params.kh == params.kw && ((params.kh == 5 && !params.ph && !params.pw) || (params.kh == 9 && params.ph == 4 && params.pw == 4)) && windowArea >= 384 && windowArea <= 1024;
    const bool shortGroupWindow = params.groups > 1 && params.fc >= 8 && params.fc <= 32 && params.k / params.groups >= 9
        && params.k / params.groups <= 16 && params.sh == 2 && params.sw == 2 && params.kh >= 3 && params.kw >= 3
        && params.kh <= 11 && params.kw <= 11 && params.kh * params.kw >= 21 && params.n >= 4;
    const bool pointTailWindow = params.groups == 1 && params.kh == 1 && params.kw == 1 && routes.unitStride()
        && !params.ph && !params.pw && params.c >= 96 && params.c <= 160 && params.k > 128 && params.k <= 144
        && params.c % 4 != 0 && windowArea >= 2048;
    const bool shallowWindow = params.groups == 1 && routes.unitStride() && params.n >= 4 && windowArea >= 384
        && params.k >= 48 && params.k <= 192 && params.kh <= 11 && params.kw <= 11
        && ((params.fc <= 4 && params.kh >= 9 && params.kw >= 9)
            || (params.fc <= 32 && params.k >= 96 && windowArea < 1024 && std::min(params.kh, params.kw) == 3 && std::max(params.kh, params.kw) >= 5));
    const bool singleBlockWindow = params.groups && params.fc <= 56
        && params.k / params.groups >= 9 && params.k / params.groups <= 32 && params.kh <= 11 && params.kw <= 11
        && params.kh >= 2 && params.kw >= 2 && params.kh * params.kw >= 16 && params.sh <= 2 && params.sw <= 2
        && (windowArea >= 192 || params.fc <= 8) && (params.kh * params.kw > 16 || windowArea <= 1024)
        && (params.sh == 1 || params.fc <= 8 || params.k / params.groups >= 16 || params.kh * params.kw > 25);
    if (routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::Forward) && params.nan == CONV_ALGO_DIRECT
        && routes.panel() && params.alpha == 1 && params.beta == 0 && params.groups && params.fc && params.dh == 1 && params.dw == 1
        && (singleBlockWindow || shallowWindow || shortGroupWindow || narrowPlaneWindow || pointTailWindow)
        && params.n && params.h && params.w && params.oh && params.ow && params.c && routes.workgroup(18432)
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.aOffset) / params.w
        && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - params.bOffset
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - params.cOffset) / params.ow)
    {
        const bool wideTile = shortGroupWindow || narrowPlaneWindow;
        const uint32_t columns = wideTile ? 12 : 8;
        const uint32_t panel = wideTile ? 16 : 32;
        // One padded plane fits in 32 rows, with two output sites per lane.
        const bool smallBand = !wideTile && params.kh == 8 && params.kw == 8 && params.fc <= 2 && params.sh == 2 && params.sw == 2 && params.k / params.groups >= 16 && params.k / params.groups <= 24 && params.ow <= 13 && params.oh <= 13;
        const uint64_t gx = smallBand ? 1 : ((uint64_t(params.ow) + columns - 1) / columns) * ((uint64_t(params.oh) + 7) / 8);
        const uint64_t gy = uint64_t(params.n) * params.groups * ((params.k / params.groups + panel - 1) / panel);
        if (gx <= routes.limits.maxComputeWorkGroupCount[0] && gy <= routes.limits.maxComputeWorkGroupCount[1])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, wideTile ? convolutionDxWideWindowSpirv : convolutionForwardWindowSpirv, &params, sizeof(params), uint32_t(gx), uint32_t(gy));
        }
    }
    // Try one output-channel panel per workgroup alongside the regular projection.
    const uint64_t registerArea = uint64_t(params.h) * params.w;
    const bool narrowOutput = params.k <= 24 && registerArea >= 1024 && (params.fc <= 8 || params.k <= 16 || params.sh == 2);
    const bool registerForward = params.op == uint32_t(ConvolutionOperation::Forward) && params.nan == CONV_ALGO_FORWARD_LOCAL && (params.fc <= 8 || params.kh * params.kw != 9 || params.sh != 1) && (narrowOutput || params.fc == 1 || (std::min(params.kh, params.kw) == 1 && params.n >= 4 && params.fc % 2 == 0));
    const bool registerDx = params.op == uint32_t(ConvolutionOperation::BackwardData) && params.nan == CONV_ALGO_DX_GATHER && params.k <= 32 && registerArea <= 16384 && (params.k <= 16 || registerArea >= 512);
    const bool denseForward = params.op == uint32_t(ConvolutionOperation::Forward) && params.nan == CONV_ALGO_DIRECT && routes.unitStride()
        && ((params.k <= 16 && ((params.fc <= 8 && params.kh * params.kw <= 25) || params.kh * params.kw == 4)) || (registerArea < 128 && params.k <= 48 && params.kh * params.kw <= 25));
    const bool denseDx = params.op == uint32_t(ConvolutionOperation::BackwardData) && params.nan == CONV_ALGO_GATHER
        && registerArea > 16384 && params.sh == 2 && params.sw == 2 && params.kh * params.kw >= 10 && params.k > 4 && params.k <= 32 && params.fc >= 16;
    const uint32_t groupFilters = params.groups ? params.k / params.groups : 0;
    // Short planes favor the shared panel unless a narrow group can reuse padded inputs.
    const bool shortKernel = params.kh * params.kw <= 9;
    const bool narrowGroup = groupFilters <= 8 && (registerArea >= 256 || (params.ph && params.pw && routes.unitStride()));
    const bool groupForward = params.op == uint32_t(ConvolutionOperation::Forward) && params.nan == CONV_ALGO_DIRECT
        && (narrowGroup || (params.fc <= 2 && registerArea >= 1024) || (shortKernel && params.fc <= 16 && groupFilters <= 16 && registerArea >= 256));
    const bool groupDx = params.op == uint32_t(ConvolutionOperation::BackwardData) && params.nan == CONV_ALGO_GATHER
        && (narrowGroup || (params.fc <= 8 && registerArea >= 256 && (params.sh == 2 || params.fc == 8))
            || (shortKernel && groupFilters <= 16 && registerArea >= 256));
    const bool groupedRegister = params.groups > 1 && params.fc >= 2 && groupFilters > 4 && groupFilters <= 32
        && (params.fc > 8 || groupFilters > 8) && (groupForward || groupDx);
    if (routes.vendor == DeviceVendor::Amd && context->preserveFloat32 && params.alpha != 0 && params.mode == VKDNN_CROSS_CORRELATION && routes.workgroup(16896)
        && (groupedRegister || ((registerForward || registerDx || denseForward || denseDx) && params.groups == 1 && params.k <= 64))
        && params.fc >= 1 && params.fc <= 32 && params.k >= 1 && params.kh * params.kw >= 4 && (!registerDx || params.k > 4)
        && params.kh <= 11 && params.kw <= 11 && params.sh <= 2 && params.sw <= 2 && params.dh == 1 && params.dw == 1
        && params.n && params.h && params.w && params.oh && params.ow && params.c
        && uint64_t(params.n) * params.groups <= routes.limits.maxComputeWorkGroupCount[1])
    {
        const bool dx = params.op == uint32_t(ConvolutionOperation::BackwardData);
        const uint32_t panels = ((dx ? params.fc : params.k / params.groups) + 7) / 8;
        const auto inputArea = uint64_t(params.h) * params.w;
        const auto outputArea = uint64_t(params.oh) * params.ow;
        const auto tiles = ((dx ? inputArea : outputArea) + 127) / 128;
        if (uint64_t(panels) * params.n * params.groups <= routes.limits.maxComputeWorkGroupCount[1] && tiles <= routes.limits.maxComputeWorkGroupCount[0]
            && inputArea <= (UINT32_MAX - (dx ? params.cOffset : params.aOffset)) / params.c / params.n
            && outputArea <= (UINT32_MAX - (dx ? params.bOffset : params.cOffset)) / params.k / params.n
            && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - (dx ? params.aOffset : params.bOffset))
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), uint32_t(tiles), params.n * params.groups * panels, pointDirection(params.op, POINT_VARIANT_SCALAR_LINE, POINT_VARIANT_GROUPED_INPUT_GRADIENT));
        }
    }
    // Keep a whole group in registers before considering patch projection.
    if (routes.vendor == DeviceVendor::Amd && routes.panel() && routes.workgroup(16896)
        && params.op <= uint32_t(ConvolutionOperation::BackwardData) && params.groups > 1
        && params.fc >= 2 && params.fc <= 8 && params.k / params.groups >= 1 && params.k / params.groups <= 8
        && params.kh <= 11 && params.kw <= 11 && params.sh <= 2 && params.sw <= 2 && params.dh == 1 && params.dw == 1
        && params.n && params.h && params.w && params.oh && params.ow && params.c
        && uint64_t(params.n) * params.groups <= routes.limits.maxComputeWorkGroupCount[1])
    {
        const bool dx = params.op == uint32_t(ConvolutionOperation::BackwardData);
        const auto inputArea = uint64_t(params.h) * params.w;
        const auto outputArea = uint64_t(params.oh) * params.ow;
        const auto tiles = ((dx ? inputArea : outputArea) + 127) / 128;
        if (tiles <= routes.limits.maxComputeWorkGroupCount[0]
            && inputArea <= (UINT32_MAX - (dx ? params.cOffset : params.aOffset)) / params.c / params.n
            && outputArea <= (UINT32_MAX - (dx ? params.bOffset : params.cOffset)) / params.k / params.n
            && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - (dx ? params.aOffset : params.bOffset))
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), uint32_t(tiles), params.n * params.groups, pointDirection(params.op, POINT_VARIANT_SCALAR_LINE, POINT_VARIANT_GROUPED_INPUT_GRADIENT));
        }
    }
    const bool amdLargeInputGradient = routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::BackwardData) && routes.panel()
        && routes.workgroup(16896) && routes.unitStride() && params.dh == 1 && params.dw == 1
        && params.kh >= 5 && params.kw >= 5 && params.kh * params.kw >= 64 && params.kh <= 11 && params.kw <= 11
        && params.ph < params.kh && params.pw < params.kw && params.alpha == 1 && params.beta == 0;
    const bool amdDenseInputGradient = amdLargeInputGradient && params.groups == 1 && params.c >= 16 && params.c <= 32
        && params.k >= 8 && params.k <= 16 && uint64_t(params.n) * params.oh * params.ow >= 8192
        && params.n <= 256 && params.h <= 1024 && params.w <= 1024;
    const bool amdGroupInputGradient = amdLargeInputGradient && params.groups > 1 && params.groups <= 64 && params.fc >= 16 && params.fc <= 512 && params.k / params.groups >= 4 && params.k / params.groups <= 16
        && params.n && params.n <= 32 && params.h && params.w && params.oh && params.ow
        && params.h <= 256 && params.w <= 256 && params.oh <= 256 && params.ow <= 256;
    const bool unitProjection = routes.unitStride() && !amdDenseInputGradient && !amdGroupInputGradient && !narrowPlane && params.fc >= 8 && params.groups && params.k / params.groups >= 8
        && params.kh * params.kw >= 3 && (params.kh != 3 || params.kw != 3);
    const bool rectangularProjection = params.sh == 2 && params.sw == 2 && params.kh != params.kw
        && params.fc >= 8 && params.groups && params.k / params.groups >= 8
        && (params.kh == 1 || params.kw == 1 || (std::min(params.kh, params.kw) == 3 && std::max(params.kh, params.kw) >= 5));
    const bool smallGroupedProjection = routes.unitStride() && params.groups >= 8 && params.kh == 3 && params.kw == 3
        && params.fc >= 8 && params.k / params.groups >= 8 && uint64_t(params.oh) * params.ow <= 128;
    const bool lowChannelProjection = routes.unitStride() && params.groups == 1 && params.fc >= 4 && params.fc < 8
        && params.k >= 32 && params.kh * params.kw >= 12;
    const bool groupedStrideProjection = params.sh == 2 && params.sw == 2 && params.groups > 1 && params.fc >= 2
        && params.k / params.groups >= 4 && params.kh * params.kw >= 8 && (params.kh != 3 || params.kw != 3)
        && uint64_t(params.n) * params.oh * params.ow * params.c * params.kh * params.kw <= 64ull * 1024 * 1024;
    const bool narrowStrideProjection = params.sh == 2 && params.sw == 2 && params.groups == 1 && params.fc >= 2 && params.fc < 4
        && params.k >= 16 && params.kh * params.kw >= 25;
    const bool amdSmallInputProjection = params.groups && params.fc >= 1 && params.fc <= 8
        && params.k / params.groups >= 4 && params.kh * params.kw >= 3
        && ((params.sh == 1 && params.sw == 1) || (params.sh == 2 && params.sw == 2))
        && (params.kh != 3 || params.kw != 3) && ((params.h | params.w) & 1u) == 0;
    const bool amdShortStrideProjection = params.sh == 2 && params.sw == 2 && params.kh >= 2 && params.kw >= 2
        && (params.kh != 3 || params.kw != 3) && params.n <= 16 && params.fc >= 4 && params.groups && params.k / params.groups >= 4;
    const uint32_t projectedChannels = params.groups ? params.k / params.groups : 0;
    const uint32_t projectedTaps = params.kh * params.kw;
    const bool amdTailProjection = params.groups && params.fc >= 3 && projectedChannels >= 4
        && (routes.unitStride() || (params.sh == 2 && params.sw == 2))
        && (projectedTaps <= 4 || params.groups > 1 || params.sh == 2 || params.k >= 16);
    const bool amdNarrowGroupProjection = routes.unitStride() && params.groups > 1
        && params.fc >= 4 && projectedChannels >= 1 && projectedChannels < 4 && projectedTaps >= 3;
    if (routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::BackwardData) && params.mode == VKDNN_CROSS_CORRELATION && context->preserveFloat32
        && params.alpha == 1 && params.beta == 0 && params.groups && params.groups <= 64
        && !amdGroupInputGradient && (params.fc >= 4 || groupedStrideProjection || narrowStrideProjection || amdSmallInputProjection || amdTailProjection) && params.fc <= 512 && (projectedChannels >= 4 || amdNarrowGroupProjection)
        && (amdNarrowGroupProjection || amdTailProjection || amdSmallInputProjection || amdShortStrideProjection || smallGroupedProjection || lowChannelProjection || groupedStrideProjection || narrowStrideProjection || unitProjection || rectangularProjection || (params.sh == 1 && params.sw == 2) || (params.sh == 2 && params.sw == 1)
            || (params.sh == 2 && params.sw == 2 && params.kh >= 5 && params.kw >= 5 && !(params.kh % 2) && !(params.kw % 2)
                && params.kh * params.kw < 49)
            || (params.sh == 1 && params.sw == 1 && !params.ph && !params.pw && params.groups > 1
                && params.fc >= 16 && params.k / params.groups >= 16 && params.kh >= 3 && params.kw >= 3 && params.kh <= 5 && params.kw <= 5))
        && params.dh == 1 && params.dw == 1 && params.kh <= 11 && params.kw <= 11 && params.ph < params.kh && params.pw < params.kw
        && params.n && params.n <= 256 && params.h && params.w && params.h <= 65535 && params.w <= 65535
        && routes.workgroup(8192) && x->size <= routes.limits.maxStorageBufferRange
        && w->size <= routes.limits.maxStorageBufferRange && y->size <= routes.limits.maxStorageBufferRange)
    {
        // A large padded 3x3 gradient expands to nine planes per channel.
        // Let Find time the native kernels, including non-fused Winograd.
        const uint64_t spatialSites = uint64_t(params.h) * params.w;
        const bool transformDx = params.kh == 3 && params.kw == 3 && routes.unitStride()
            && params.ph == 1 && params.pw == 1 && params.fc >= 16 && projectedChannels >= 16
            && projectedChannels <= 128 && spatialSites * params.n >= 2048 && (spatialSites >= 128 || params.fc >= 128);
        if (!transformDx)
        {
            const auto status = projectInputPatches(context, x, w, y, params);
            if (status != vkdnnErrorNotSupported) { return status; }
        }
    }
    // One workgroup covers a single stride parity, 16 local channels and an 8x8 gradient tile.
    const auto& latticeLimits = routes.limits;
    if (routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::BackwardData) && params.mode == VKDNN_CROSS_CORRELATION && context->preserveFloat32
        && params.alpha == 1 && params.beta == 0 && params.sh == 2 && params.sw == 2 && params.dh == 1 && params.dw == 1
        && params.kh >= 5 && params.kw >= 5 && params.kh <= 12 && params.kw <= 12
        && (params.kh * params.kw >= 49 || (params.kh * params.kw >= 30 && params.fc < 32 && params.groups && params.k / params.groups >= 4))
        && params.ph < params.kh && params.pw < params.kw && params.fc >= 4 && params.groups && params.n
        && params.h && params.w && params.oh && params.ow && params.k
        && latticeLimits.maxComputeWorkGroupSize[0] >= 64 && latticeLimits.maxComputeWorkGroupInvocations >= 64
        && latticeLimits.maxComputeSharedMemorySize >= 2980 && params.count <= UINT32_MAX - params.cOffset
        && uint64_t(params.k) * params.fc <= (UINT32_MAX - params.aOffset) / params.kh / params.kw
        && uint64_t(params.n) * params.k <= (UINT32_MAX - params.bOffset) / params.oh / params.ow
        && x->size <= latticeLimits.maxStorageBufferRange && w->size <= latticeLimits.maxStorageBufferRange && y->size <= latticeLimits.maxStorageBufferRange)
    {
        const uint64_t gx = ((uint64_t(params.h) + 15) / 16) * ((uint64_t(params.w) + 15) / 16) * 4;
        const uint64_t gy = ((uint64_t(params.fc) + 15) / 16) * params.groups * params.n;
        if (gx <= latticeLimits.maxComputeWorkGroupCount[0] && gy <= latticeLimits.maxComputeWorkGroupCount[1])
        {
            static constexpr uint32_t lattice32[] =
#include "convolution_dx_lattice_spv.inc"
                ;
            static constexpr uint32_t lattice64[] =
#include "convolution_dx_lattice_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary lattice[] = { lattice32, lattice64 };
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, lattice, &params, sizeof(params), uint32_t(gx), uint32_t(gy));
        }
    }
    // Reuse each gradient across a small patch or a strip of larger filters.
    const uint64_t reductionSites = uint64_t(params.n) * params.oh * params.ow;
    // Keep the 64-feature tile busy across images. A second output block
    // pays off primarily for short reductions or compact input patches.
    const bool shortPlane = uint64_t(params.oh) * params.ow <= 144 && params.fc <= 56 && params.k <= 96;
    const bool compactFilter = params.fc <= 16 && params.k >= 128 && reductionSites <= 8192;
    const bool panelGradient = params.k >= 25 && params.k <= 256 && params.fc >= 3 && params.kh * params.kw >= 12 && reductionSites >= 1024 && (params.k <= 32 || reductionSites <= 1536 || shortPlane || compactFilter);
    const bool narrowGradient = reductionSites >= 2048 && params.count <= 524288 && params.k >= 7 && params.k <= 48 && (params.kh * params.kw != 9 || params.dh > 1) && ((params.kh == 1 && params.kw >= 5 && params.dh == 1 && params.k > 32) || (params.k <= 16 && (params.kh > 1 || params.dh > 1)) || (params.k <= 24 && ((params.kh >= 5 && params.kw >= 5) || (params.fc <= 8 && params.kh > 1) || (params.kh == params.kw && !params.ph && !params.pw && params.dh == 1))) || (params.kh >= 9 && params.kw >= 9 && params.sh == 2 && params.fc >= 32 && params.k <= 32) || (params.dh > 1 && params.fc <= 16 && params.kh == 1 && params.k <= 32));
    if (routes.vendor == DeviceVendor::Nvidia && routes.panel() && params.op == uint32_t(ConvolutionOperation::BackwardFilter) && routes.workgroup(16896) && params.groups == 1 && (panelGradient || narrowGradient) && params.c && params.kh <= 11 && params.kw <= 11 && params.sh <= 2 && params.sw <= 2 && params.dw == params.dh && params.dh <= 4 && params.n && params.h && params.w && params.oh && params.ow && params.count >= 512 && params.count <= 1048576 && params.kh * params.kw >= 4
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.aOffset) / params.w && reductionSites <= (UINT32_MAX - params.bOffset) / params.k && params.count <= UINT32_MAX - params.cOffset)
    {
        const uint32_t blocks = panelGradient ? (params.k + 31) / 32 : 1;
        const uint32_t tiles = (params.c * params.kh * params.kw + 63) / 64;
        uint32_t parts = std::min({ params.kh == 1 ? 1024u : 256u, (2048u + tiles * blocks - 1) / (tiles * blocks), uint32_t((reductionSites + 127) / 128) });
        const bool prepad = !panelGradient && (((params.kh * params.kw >= 64 && params.c >= 16) || (params.kh != params.kw && params.c >= 64) || (params.c <= 4 && params.kh <= 5 && params.kw <= 5)) && params.kh >= 5 && params.kw >= 5 && (params.ph || params.pw) && params.oh <= 1024 && params.ow <= 1024 && uint64_t(params.n) * params.c <= routes.limits.maxComputeWorkGroupCount[1]);
        const uint32_t height = (params.oh - 1) * params.sh + (params.kh - 1) * params.dh + 1;
        const uint32_t width = (params.ow - 1) * params.sw + (params.kw - 1) * params.dw + 1;
        const uint64_t extra = prepad ? uint64_t(height) * width * params.n * params.c : 0;
        uint64_t bytes = (uint64_t(parts) * params.count + extra) * sizeof(float);
        if ((!prepad || (height * width + 127) / 128 <= routes.limits.maxComputeWorkGroupCount[0]) && tiles <= routes.limits.maxComputeWorkGroupCount[0] && parts * blocks <= routes.limits.maxComputeWorkGroupCount[1] && bytes <= std::min<uint64_t>(routes.limits.maxStorageBufferRange, 128ull << 20) && (params.count + 63) / 64 <= routes.limits.maxComputeWorkGroupCount[0])
        {
            if (auto err = reservePartial(context, bytes, PartialPolicy::AllowEmpty); err != vkdnnSuccess) { return err; }
            if (auto scratch = context->convolutionPartial; scratch && scratch->size >= bytes)
            {
                auto stage = params;
                stage.mode = parts;
                // This dense kernel uses the group specialization for output-channel blocks.
                stage.groups = blocks;
                stage.fc = 0;
                vkdnnMemory_t partial[] = { x, w, scratch }, merge[] = { scratch, scratch, y };
                if (prepad)
                {
                    auto e = dispatchBuffers(context, partial, 3, convolutionScalarSpirv, &params, sizeof(params), (height * width + 127) / 128, params.n * params.c, uint32_t(POINT_VARIANT_SCALAR_WIDE));
                    if (e != vkdnnSuccess) { return e; }
                    partial[0] = scratch;
                    stage.aOffset = 0;
                    stage.h = height;
                    stage.w = width;
                    stage.ph = 0;
                    stage.pw = 0;
                    stage.fc = uint32_t(extra);
                }
                const uint32_t variant = prepad ? POINT_VARIANT_SCALAR_VECTOR_TAIL : POINT_VARIANT_SCALAR_DEPTHWISE_PACKED;
                auto status = dispatchBuffers(context, partial, 3, convolutionScalarSpirv, &stage, sizeof(stage), tiles, parts * blocks, variant);
                if (status != vkdnnSuccess) { return status; }
                return dispatchBuffers(context, merge, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), (params.count + 63) / 64, 1, uint32_t(PATCH_MERGE_PARTIALS));
            }
        }
    }
    const bool narrowPatch = params.kh == 3 && params.kw == 3 && params.ph <= 1 && params.pw <= 1
        && params.sh == params.sw && params.fc && params.fc <= 8 && params.groups && (params.fc >= 2 || params.groups == 1)
        && params.k / params.groups <= 64 && params.k / params.groups >= 2
        && reductionSites >= (params.groups > 1 ? 2048u : 16384u);
    const bool squareFilter = params.groups == 1 && params.fc <= 2 && params.k <= 96 && params.kh == params.kw && (params.kh == 4 || params.kh == 5) && reductionSites >= 4096;
    const bool rectPatch = params.kh >= 2 && params.kw >= 2 && params.kh * params.kw <= 25 && params.kh * params.kw >= 10 && params.fc <= 8 && params.groups && params.k / params.groups <= 16 && reductionSites >= 4096;
    const bool lineFilter = ((params.groups == 1 && params.fc <= 24 && params.k <= 16 && reductionSites >= 16384) || (params.groups > 1 && params.fc == 1 && params.k == params.groups && reductionSites >= 1024))
        && std::min(params.kh, params.kw) == 1 && (params.kh + params.kw == 6 || params.kh + params.kw == 8);
    const bool stripFilter = ((params.kh >= 5 && params.kw >= 5) || (params.groups == params.c && params.groups == params.k && params.kh >= 2 && params.kw >= 2 && (params.kh != params.kw || (!params.ph && !params.pw && reductionSites <= 8192)))) && params.kh <= 11 && params.kw <= 11
        && ((params.groups >= 4 && params.fc <= 4 && params.k / params.groups <= 3)
            || (params.groups == 1 && params.fc <= 64 && params.k <= 4))
        && reductionSites >= 1024;
    if (routes.vendor == DeviceVendor::Nvidia && params.op == uint32_t(ConvolutionOperation::BackwardFilter) && routes.panel() && context->pointDwSubgroupSupported
        && (rectPatch || narrowPatch || stripFilter || lineFilter || squareFilter) && params.dh == 1 && params.dw == 1 && params.sh <= 2 && params.sw <= 2
        && params.n && params.c && params.k && params.oh && params.ow
        && uint64_t(params.h) * params.w <= (UINT32_MAX - params.aOffset) / params.c / params.n
        && uint64_t(params.oh) * params.ow <= (UINT32_MAX - params.bOffset) / params.k / params.n
        && params.count <= UINT32_MAX - params.cOffset && params.count <= 65536 && routes.workgroup(512))
    {
        uint32_t span = stripFilter && params.groups == 1 ? 2048 : 512;
        if (narrowPatch && params.groups == 1 && params.fc <= 4 && params.k >= 48 && params.sh == 2 && reductionSites >= 131072) { span = 1024; }
        const uint32_t parts = std::min(1024u, (params.n * params.oh * params.ow - 1) / span + 1);
        const uint32_t tiles = (params.k / params.groups + 3) / 4;
        const uint32_t strips = params.k * params.fc * params.kh * ((params.kw + 3) / 4);
        const uint32_t blocks = ((stripFilter ? strips : params.c * tiles) * parts + 3) / 4;
        const uint64_t bytes = uint64_t(params.count) * parts * sizeof(float);
        const uint32_t gx = std::min(blocks, routes.limits.maxComputeWorkGroupCount[0]);
        const uint32_t gy = (blocks - 1) / gx + 1;
        if (gy <= routes.limits.maxComputeWorkGroupCount[1] && bytes <= routes.limits.maxStorageBufferRange)
        {
            if (auto error = reservePartial(context, bytes, PartialPolicy::AllowEmpty); error != vkdnnSuccess) { return error; }
            if (auto scratch = context->convolutionPartial; scratch && scratch->size >= bytes)
            {
                auto stage = params;
                stage.nan = parts;
                vkdnnMemory_t partial[] = { x, w, scratch };
                uint32_t kind = stripFilter ? 1 : params.kh * params.kw;
                if (!stripFilter && (rectPatch || narrowPatch)) { kind += params.kw * 32; }
                auto status = dispatchBuffers(context, partial, 3, convolutionPointDwSubgroupSpirv, &stage, sizeof(stage), gx, gy, kind);
                if (status != vkdnnSuccess) { return status; }
                stage.op = uint32_t(CONV_OP_REDUCE);
                vkdnnMemory_t finalBuffers[] = { scratch, w, y };
                return dispatchBuffers(context, finalBuffers, 3, convolutionPointDwSubgroupSpirv, &stage, sizeof(stage), (params.count + 15) / 16, 1);
            }
        }
    }
    // Split shallow launch grids across four channel slices per 32 output sites.
    if (routes.vendor == DeviceVendor::Nvidia && params.op == uint32_t(ConvolutionOperation::Forward) && routes.panel() && routes.workgroup(16896)
        && params.groups == 1 && params.c >= 4 && params.c <= 32 && params.k >= 4 && params.k <= 32
        && params.kh == params.kw && params.kh >= 3 && params.kh <= 5 && params.sh == params.sw && params.sh <= 2
        && params.dh == 1 && params.dw == 1 && params.n && params.oh && params.ow && params.h && params.w
        && params.c * params.k <= 128 && reductionSites <= 16384
        && (params.kh != 3 || reductionSites <= 2048) && (params.kh != 5 || params.sh == 1)
        && uint64_t(params.h) * params.w <= (UINT32_MAX - params.aOffset) / params.c / params.n
        && params.count <= UINT32_MAX - params.cOffset && params.k * params.c * params.kh * params.kw <= UINT32_MAX - params.bOffset)
    {
        const uint32_t gx = (params.oh * params.ow - 1) / 32 + 1;
        const uint32_t gy = params.n * params.k;
        if (gx <= routes.limits.maxComputeWorkGroupCount[0] && gy <= routes.limits.maxComputeWorkGroupCount[1])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), gx, gy, uint32_t(POINT_VARIANT_SCALAR_POINT));
        }
    }
    // Reuse a sampled value across a short output vector, including edge tiles.
    if (routes.vendor == DeviceVendor::Nvidia && params.op == uint32_t(ConvolutionOperation::Forward) && routes.panel() && routes.workgroup(16896) && params.groups && params.fc >= 1 && params.fc <= 24 && params.k / params.groups <= 8 && params.k && params.c
        && params.n && params.h && params.w && params.oh && params.ow && params.kh <= 11 && params.kw <= 11 && params.sh <= 2 && params.sw <= 2 && params.dw == params.dh && params.dw <= 4 && (params.dh == 1 || params.fc > 8)
        && (params.groups == 1 || (params.k == params.groups && params.fc > 1) || (params.fc <= 5 && params.kh * params.kw >= 30) || (params.groups == params.c && params.k == params.c && params.kh == 3 && params.kw == 3 && params.sh == 2 && params.sw == 2 && params.w % 2))
        && (params.kh * params.kw * params.fc <= 320 || params.k == params.groups) && (params.fc <= 8 || params.kh * params.kw <= 16 || params.k == params.groups) && reductionSites >= 1024
        && uint64_t(params.n) * params.groups <= routes.limits.maxComputeWorkGroupCount[1] && (uint64_t(params.oh) * params.ow + 127) / 128 <= routes.limits.maxComputeWorkGroupCount[0]
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - params.aOffset) / params.w && reductionSites <= (UINT32_MAX - params.cOffset) / params.k && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - params.bOffset)
    {
        vkdnnMemory_t io[] = { x, w, y };
        return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), (params.oh * params.ow + 127) / 128, params.n * params.groups, uint32_t(POINT_VARIANT_SCALAR_DEPTHWISE));
    }
    if (routes.vendor == DeviceVendor::Nvidia && params.op == uint32_t(ConvolutionOperation::BackwardData) && routes.panel() && routes.workgroup(16896) && params.groups == 1 && params.kh == 1 && params.kw == 1 && !params.ph && !params.pw && params.sh == 1 && params.sw == 1 && params.c >= 8 && params.c <= 16 && params.k >= 16 && params.k <= 32 && params.n && params.h == params.oh && params.w == params.ow && reductionSites >= 8192 && params.c % 8 == 0
        && uint64_t(params.n) * (params.c / 8) <= routes.limits.maxComputeWorkGroupCount[1] && (uint64_t(params.h) * params.w + 127) / 128 <= routes.limits.maxComputeWorkGroupCount[0]
        && params.c * params.k <= UINT32_MAX - params.aOffset && reductionSites <= (UINT32_MAX - params.bOffset) / params.k && reductionSites <= (UINT32_MAX - params.cOffset) / params.c)
    {
        vkdnnMemory_t io[] = { x, w, y };
        return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), (params.h * params.w + 127) / 128, params.n * (params.c / 8), uint32_t(POINT_VARIANT_SCALAR_VECTOR));
    }
    const bool smallForward = params.op == uint32_t(ConvolutionOperation::Forward) && params.groups && params.k / params.groups >= 2 && params.k / params.groups <= 4 && params.fc <= 4 && (params.kh >= 6 || (params.groups > 1 && params.kh == 2 && params.kw == 2));
    // Amortize padding across a large spatial grid. Short planes retain the direct path.
    const bool largeKernel = params.kh >= 3 && params.kw >= 3 && params.k <= 48 && params.fc <= 128 && (params.kh * params.kw >= 25 || (params.dh > 1 && params.k >= 16) || (params.fc <= 48 && params.dh == 1 && ((params.sh == 1 && params.kh * params.kw > 9) || params.k >= 48)));
    const bool wideStride = params.sh == 2 && params.kh >= 3 && params.kw >= 3 && params.n <= 32 && ((params.kh > params.kw && params.kh >= 7) || (params.fc >= 64 && params.k >= 48 && params.kh == 3 && params.kw == 3 && params.n >= 8));
    const bool multiTile = params.op == uint32_t(ConvolutionOperation::Forward) && params.groups == 1 && ((params.fc >= 2 && params.fc <= 8 && params.k > 64 && params.k <= 128 && params.kh * params.kw >= 25) || (params.sh == 2 && params.sw == 2 && params.kh == 1 && params.fc >= 128 && params.fc <= 256 && params.k >= 256 && params.k <= 512 && params.kw <= 3 && reductionSites <= 8192 && params.oh * params.ow <= 256)) && reductionSites >= 2048 && params.n <= 256 && params.oh <= 1024 && params.ow <= 1024;
    const bool tileForward = multiTile || (params.op == uint32_t(ConvolutionOperation::Forward) && params.groups == 1 && params.fc >= 8 && params.fc <= 128 && params.k >= 8 && params.k <= 64 && (reductionSites >= 8192 || (reductionSites >= 4096 && params.kh * params.kw >= 36 && params.fc >= 64)) && params.n <= 256 && params.oh <= 1024 && params.ow <= 1024 && ((params.fc >= 64 && params.kh * params.kw >= 16 && params.kh * params.kw < 25 && params.sh == 1 && params.sw == 1 && params.k > 48 && params.dh == 1) || largeKernel || wideStride || (params.sh == 2 && params.kh >= 3 && params.kw > params.kh && params.fc <= 32)));
    const bool largeDx = params.op == uint32_t(ConvolutionOperation::BackwardData) && params.groups == 1 && params.c >= 16 && params.c <= 64 && params.k >= 8 && params.k <= 48 && (params.c <= 40 || uint64_t(params.oh) * params.ow >= 384)
        && reductionSites >= 8192 && params.n <= 256 && params.h <= 1024 && params.w <= 1024 && params.kh >= 5 && params.kw >= 5 && (params.kh > 5 || params.kw > 5 || params.h * uint64_t(params.w) >= 256)
        && params.sh == 1 && params.sw == 1 && params.ph < params.kh && params.pw < params.kw;
    const bool tileDx = params.op == uint32_t(ConvolutionOperation::BackwardData) && params.groups == 1 && params.c >= 8 && params.c >= params.k && uint64_t(params.oh) * params.ow >= 4096 && params.c <= 16 && params.k <= 16 && params.sh == 1 && params.sw == 1
        && params.h == params.oh && params.w == params.ow && params.kh == 5 && params.kw == 5;
    if ((routes.vendor == DeviceVendor::Nvidia || amdDenseInputGradient) && routes.panel() && routes.workgroup(16896) && (smallForward || tileForward || tileDx || largeDx)
        && (multiTile || (params.kh >= 2 && params.kw >= 2)) && params.kh <= 11 && params.kw <= 11 && params.h && params.w && params.oh && params.ow
        && params.sh <= 2 && params.sw <= 2 && params.dh == params.dw && (params.dh == 1 || (tileForward && params.dh <= 4)) && params.n && params.c && params.k && params.groups
        && uint64_t(params.n) * params.c <= (UINT32_MAX - (params.op == uint32_t(ConvolutionOperation::BackwardData) ? params.cOffset : params.aOffset)) / params.h / params.w
        && uint64_t(params.n) * params.k <= (UINT32_MAX - (params.op == uint32_t(ConvolutionOperation::BackwardData) ? params.bOffset : params.cOffset)) / params.oh / params.ow
        && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - (params.op == uint32_t(ConvolutionOperation::BackwardData) ? params.aOffset : params.bOffset))
    {
        uint32_t channels = params.op == uint32_t(ConvolutionOperation::BackwardData) ? params.c : params.k / params.groups;
        uint64_t gy = uint64_t(params.n) * params.groups * ((channels + 15) / 16);
        uint64_t gx = (uint64_t(params.oh) * params.ow + 127) / 128;
        if (tileForward || largeDx)
        {
            gy = multiTile ? params.n * ((params.k + 31) / 32) : params.n;
            gx = (uint64_t(largeDx ? params.h : params.oh) * (largeDx ? params.w : params.ow) + 63) / 64;
        }
        if (gx <= routes.limits.maxComputeWorkGroupCount[0] && gy <= routes.limits.maxComputeWorkGroupCount[1])
        {
            vkdnnMemory_t io[] = { x, w, y };
            if (!tileForward && !largeDx) { return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), uint32_t(gx), uint32_t(gy), pointDirection(params.op, POINT_VARIANT_DW_PACKED, POINT_VARIANT_DW_COMPACT)); }
            auto tiled = params;
            if (largeDx)
            {
                // dX is a unit-stride correlation with flipped, transposed filters.
                std::swap(io[0], io[1]);
                std::swap(tiled.aOffset, tiled.bOffset);
                std::swap(tiled.c, tiled.k);
                std::swap(tiled.h, tiled.oh);
                std::swap(tiled.w, tiled.ow);
                tiled.ph = tiled.kh - 1 - params.ph;
                tiled.pw = tiled.kw - 1 - params.pw;
            }
            const uint32_t area = ((tiled.oh - 1) * tiled.sh + (tiled.kh - 1) * tiled.dh + 1) * ((tiled.ow - 1) * tiled.sw + (tiled.kw - 1) * tiled.dw + 1);
            const uint32_t planes = tiled.n * tiled.c;
            const bool combine = tileForward && tiled.c * tiled.kh * tiled.kw >= 1536 && tiled.oh * tiled.ow < 192 && tiled.n > 1 && gx * gy < 640;
            if (combine)
            {
                gx = (uint64_t(tiled.n) * tiled.oh * tiled.ow + 63) / 64;
                gy = 1;
            }
            const uint64_t grid = gx * gy;
            uint32_t parts = 1;
            if ((tileForward || (largeDx && tiled.k > 48)) && tiled.c * tiled.kh * tiled.kw >= 1536 && grid < 640 && uint64_t(tiled.count) <= uint64_t(routes.limits.maxComputeWorkGroupCount[0]) * 64)
            {
                parts = uint32_t(std::min<uint64_t>(16, (1024 + grid - 1) / grid));
                if (tileForward && tiled.k <= 32 && tiled.kh != tiled.kw) { parts = 6; }
            }
            const uint64_t extra = parts > 1 ? uint64_t(parts) * tiled.count : 0;
            const uint64_t bytes = (uint64_t(area) * planes + extra) * sizeof(float);
            if ((!combine || parts > 1) && gy * parts <= routes.limits.maxComputeWorkGroupCount[1] && bytes <= UINT32_MAX && bytes <= routes.limits.maxStorageBufferRange && planes <= routes.limits.maxComputeWorkGroupCount[1] && (area + 127) / 128 <= routes.limits.maxComputeWorkGroupCount[0])
            {
                if (auto e = reservePartial(context, bytes, PartialPolicy::AllowEmpty); e != vkdnnSuccess) { return e; }
                if (auto scratch = context->convolutionPartial; scratch && scratch->size >= bytes)
                {
                    vkdnnMemory_t prep[] = { io[0], io[1], scratch };
                    auto status = dispatchBuffers(context, prep, 3, convolutionScalarSpirv, &tiled, sizeof(tiled), (area + 127) / 128, planes, uint32_t(POINT_VARIANT_SCALAR_WIDE));
                    if (status != vkdnnSuccess) { return status; }
                    io[0] = scratch;
                    tiled.aOffset = 0;
                    tiled.h = (tiled.oh - 1) * tiled.sh + (tiled.kh - 1) * tiled.dh + 1;
                    tiled.w = (tiled.ow - 1) * tiled.sw + (tiled.kw - 1) * tiled.dw + 1;
                    tiled.ph = 0;
                    tiled.pw = 0;
                    if (parts > 1)
                    {
                        const uint32_t pointMerge = combine ? POINT_VARIANT_SCALAR_MERGE : POINT_VARIANT_SCALAR_REDUCE;
                        const uint32_t splitVariant = largeDx ? POINT_VARIANT_SCALAR_VECTOR_MERGE : pointMerge;
                        io[2] = scratch;
                        tiled.groups = parts;
                        tiled.cOffset = area * planes;
                        status = dispatchBuffers(context, io, 3, convolutionScalarSpirv, &tiled, sizeof(tiled), uint32_t(gx), uint32_t(gy) * parts, splitVariant);
                        if (status != vkdnnSuccess) { return status; }
                        auto reduce = params;
                        reduce.fc = tiled.cOffset;
                        reduce.mode = parts;
                        vkdnnMemory_t merge[] = { scratch, scratch, y };
                        return dispatchBuffers(context, merge, 3, convolutionPatchPanelSpirv, &reduce, sizeof(reduce), (params.count + 63) / 64, 1, uint32_t(PATCH_MERGE_PARTIALS));
                    }
                    return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &tiled, sizeof(tiled), uint32_t(gx), uint32_t(gy), largeDx ? POINT_VARIANT_PADDED_INPUT_GRADIENT : POINT_VARIANT_DW_REDUCE);
                }
            }
        }
    }
    if ((routes.vendor == DeviceVendor::Nvidia || routes.vendor == DeviceVendor::Amd) && routes.panel() && routes.workgroup(20992) && params.op <= uint32_t(ConvolutionOperation::BackwardData)
        && params.groups == params.c && params.c == params.k && params.fc == 1 && !(params.op == uint32_t(ConvolutionOperation::BackwardData) && params.kh == 1 && params.kw == 1) && (params.op != uint32_t(ConvolutionOperation::Forward) || uint64_t(params.oh) * params.ow > 32 || !params.ph || params.kh >= 5)
        && !(params.kh == 3 && params.kw == 3 && params.sh == params.sw && (params.ph || params.pw || uint64_t(params.oh) * params.ow < 64))
        && !routes.depthwisePlane()
        && params.kh <= 11 && params.kw <= 11 && params.sh <= 2 && params.sw <= 2 && params.dh == 1 && params.dw == 1
        && params.n && params.c && params.h && params.w && params.oh && params.ow
        && uint64_t(params.n) * params.c <= routes.limits.maxComputeWorkGroupCount[1]
        && uint64_t(params.h) * params.w <= (UINT32_MAX - (params.op == uint32_t(ConvolutionOperation::BackwardData) ? params.cOffset : params.aOffset)) / params.c / params.n
        && uint64_t(params.oh) * params.ow <= (UINT32_MAX - (params.op == uint32_t(ConvolutionOperation::BackwardData) ? params.bOffset : params.cOffset)) / params.k / params.n
        && uint64_t(params.k) * params.kh * params.kw <= UINT32_MAX - (params.op == uint32_t(ConvolutionOperation::BackwardData) ? params.aOffset : params.bOffset))
    {
        const uint32_t area = params.op == uint32_t(ConvolutionOperation::Forward) ? params.oh * params.ow : params.h * params.w;
        const uint32_t gx = (area - 1) / 128 + 1;
        if (gx <= routes.limits.maxComputeWorkGroupCount[0])
        {
            vkdnnMemory_t io[] = { x, w, y };
            uint32_t variant = params.op == uint32_t(ConvolutionOperation::Forward) && !params.ph && !params.pw ? POINT_VARIANT_SCALAR_VECTOR_TAIL_BASE : pointDirection(params.op, POINT_VARIANT_SCALAR_LINE_TAIL, POINT_VARIANT_SCALAR_DEPTHWISE_DX);
            if (variant == POINT_VARIANT_SCALAR_LINE_TAIL && params.oh * params.ow > 32 && params.oh * params.ow <= 128 && (params.oh * params.sh + params.kh) * (params.ow * params.sw + params.kw) <= 1024) { variant = POINT_VARIANT_SCALAR_DEPTHWISE_VECTOR; }
            if (variant == POINT_VARIANT_SCALAR_LINE_TAIL && area <= 32) { return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), 1, (params.n * params.c + 3) / 4, POINT_VARIANT_SCALAR_TAIL); }
            return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), gx, params.n * params.c, variant);
        }
    }
    // Clip sampled cells at odd boundaries and incomplete four-column strips.
    const bool clippedPoint = routes.vendor == DeviceVendor::Amd && params.sh == 2 && (params.h % 2 != 0 || params.w % 4 != 0);
    if ((routes.vendor == DeviceVendor::Nvidia || clippedPoint) && params.op == uint32_t(ConvolutionOperation::BackwardData) && routes.panel() && routes.workgroup(16896)
        && params.groups == params.c && params.c == params.k && params.fc == 1 && params.kh == 1 && params.kw == 1
        && params.sh == params.sw && (params.sh == 1 || params.sh == 2) && !params.ph && !params.pw && params.n && params.k && params.oh && params.ow
        && (params.h + 1ull * params.sh - 1) / params.sh == params.oh && (params.w + 1ull * params.sw - 1) / params.sw == params.ow && params.k <= UINT32_MAX - params.aOffset
        && uint64_t(params.oh) * params.ow <= (UINT32_MAX - params.bOffset) / params.k / params.n
        && uint64_t(params.h) * params.w <= (UINT32_MAX - params.cOffset) / params.c / params.n)
    {
        const uint32_t gx = (params.oh * params.ow - 1) / 128 + 1;
        const uint32_t gy = params.n * params.c;
        if (gx <= routes.limits.maxComputeWorkGroupCount[0] && gy <= routes.limits.maxComputeWorkGroupCount[1])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), gx, gy, uint32_t(POINT_VARIANT_SCALAR_GROUP));
        }
    }
    // Small groups can reuse each spatial load across all destination channels.
    const bool groupedLine = params.op == uint32_t(ConvolutionOperation::Forward) && std::min(params.kh, params.kw) == 1
        && std::max(params.kh, params.kw) >= 3 && std::max(params.kh, params.kw) <= 7
        && params.sh <= 2 && params.sw <= 2;
    const bool groupedSquare = (params.kh == 3 || (params.kh == 5 && params.op == uint32_t(ConvolutionOperation::Forward))) && params.kh == params.kw && params.ph == params.kh / 2 && params.pw == params.ph
        && params.sh == params.sw && (params.sh == 1 || (params.op == uint32_t(ConvolutionOperation::Forward) && params.sh == 2));
    const bool shortGroup = params.groups > 1 && params.c != params.groups && params.fc <= 8 && params.k / params.groups <= 8 && params.sh <= 2 && params.sw <= 2 && params.kh <= 11 && params.kw <= 11 && (params.kh * params.kw <= 3 || (params.op == uint32_t(ConvolutionOperation::BackwardData) && params.k == params.groups && params.fc <= 4 && params.kh * params.kw <= 36) || (params.op == uint32_t(ConvolutionOperation::Forward) && params.fc <= 2 && params.k / params.groups <= 3 && !params.ph && !params.pw));
    if (routes.vendor == DeviceVendor::Nvidia && routes.panel() && routes.workgroup(16896)
        && params.op <= uint32_t(ConvolutionOperation::BackwardData) && params.groups > 1 && (groupedLine || groupedSquare || shortGroup) && params.dh == 1 && params.dw == 1
        && params.fc >= 1 && params.fc <= 8 && params.k / params.groups >= 1 && (params.k / params.groups <= 4 || shortGroup)
        && (shortGroup || (params.fc >= 2 && params.k / params.groups >= 2) || (params.n > 64 && params.kh == 3 && params.kw == 3 && params.sh == 1))
        && params.n && params.h && params.w && params.oh && params.ow
        && uint64_t(params.n) * params.groups <= routes.limits.maxComputeWorkGroupCount[1]
        && uint64_t(params.n) * params.c * params.h <= (UINT32_MAX - (params.op == uint32_t(ConvolutionOperation::Forward) ? params.aOffset : params.cOffset)) / params.w
        && uint64_t(params.n) * params.k * params.oh <= (UINT32_MAX - (params.op == uint32_t(ConvolutionOperation::Forward) ? params.cOffset : params.bOffset)) / params.ow
        && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - (params.op == uint32_t(ConvolutionOperation::Forward) ? params.bOffset : params.aOffset))
    {
        const uint64_t sites = params.op == uint32_t(ConvolutionOperation::Forward) ? uint64_t(params.oh) * params.ow : uint64_t(params.h) * params.w;
        if (sites && (sites + 127) / 128 <= routes.limits.maxComputeWorkGroupCount[0])
        {
            vkdnnMemory_t io[] = { x, w, y };
            if (shortGroup) { return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), uint32_t((sites + 127) / 128), params.n * params.groups, params.op == uint32_t(ConvolutionOperation::Forward) ? POINT_VARIANT_SCALAR_LINE : POINT_VARIANT_GROUPED_INPUT_GRADIENT); }
            return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), uint32_t((sites + 127) / 128), params.n * params.groups, (groupedLine || params.kh == 5) ? POINT_VARIANT_SCALAR_LINE : pointDirection(params.op, POINT_VARIANT_DW_DIRECT, POINT_VARIANT_DW_WIDE));
        }
    }
    // Keep the point and 3x3 specializations on short reductions. Large batches
    // and unpadded groups benefit from the general per-tap panel.
    const uint64_t filterSites = uint64_t(params.n) * params.oh * params.ow;
    const bool longPoint = params.kh == 1 && params.kw == 1 && params.groups == 1 && params.sh == 1 && params.sw == 1 && params.n >= 32 && filterSites >= 1024;
    const bool strideFilter = params.kh == 3 && params.kw == 3 && params.dh == 1 && ((params.sh == 2 && params.sw == 2 && filterSites >= 1024) || params.groups > 1 || (params.ph == 0 && params.pw == 0));
    const bool otherFilter = params.kh * params.kw >= 2 && (params.kh != 3 || params.kw != 3 || params.dh > 1);
    // Padding pays off for aligned long reductions or wide stride-two panels.
    const bool wideStridePointFilter = params.sh == 2 && params.sw == 2 && params.c >= 256 && params.k >= 256;
    const bool longAlignedPoint = params.sh == 1 && params.sw == 1 && filterSites >= 16384;
    if (routes.vendor == DeviceVendor::Nvidia && routes.panel() && params.op == uint32_t(ConvolutionOperation::BackwardFilter)
        && params.kh == 1 && params.kw == 1 && params.groups == 1
        && params.c >= 64 && params.k >= 64 && params.n >= 8 && params.c % 64 == 0 && params.k % 64 == 0 && (wideStridePointFilter || longAlignedPoint))
    {
        auto status = convolutionPaddedPanel(context, x, w, y, params);
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    if (routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::BackwardFilter) && routes.dense()
        && params.alpha == 1 && params.beta == 0 && params.sh == 2 && params.sw == 2
        && std::min(params.kh, params.kw) == 1 && std::max(params.kh, params.kw) <= 5
        && params.fc >= 128 && params.k >= 128 && filterSites >= 2048 && filterSites <= 16384)
    {
        auto status = convolutionPaddedPanel(context, x, w, y, params);
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    // Reduce across images for large filters with subsampled gradients.
    const bool amdFilterPanel = routes.vendor == DeviceVendor::Amd && params.groups == 1 && params.alpha == 1 && params.beta == 0
        && params.dh == 1 && ((params.kh >= 5 && params.kw >= 5) || (params.kh != params.kw && std::min(params.kh, params.kw) >= 1 && params.kh * params.kw >= 5)) && (params.sh == 2 || params.sw == 2) && params.fc >= 8 && params.k >= 8 && (params.fc > 16 || params.k > 16 || params.kh * params.kw > 25);
    const bool amdUnitFilterPanel = routes.vendor == DeviceVendor::Amd && routes.unitStride() && params.dh == 1 && params.dw == 1
        && params.alpha == 1 && params.beta == 0 && params.groups && params.groups <= 16 && params.fc >= 8
        && params.k / params.groups >= 8 && params.kh * params.kw >= 3 && (params.kh != 3 || params.kw != 3);
    const bool amdFilterTail = routes.vendor == DeviceVendor::Amd && params.groups && (params.groups <= 16 || (params.groups <= 64 && params.fc >= 8 && params.kh * params.kw <= 9 && routes.unitStride()))
        && params.dh == 1 && params.dw == 1 && params.fc >= 2 && params.k / params.groups >= 4
        && params.alpha == 1 && params.beta == 0 && (params.groups > 1 || (params.kh * params.kw >= 25 && params.k <= 8));
    const bool amdDenseFilter = routes.vendor == DeviceVendor::Amd && routes.dense() && params.alpha == 1 && params.beta == 0
        && params.k >= 16 && params.fc >= 2;
    if ((routes.vendor == DeviceVendor::Nvidia || amdDenseFilter || amdFilterPanel || amdUnitFilterPanel || amdFilterTail) && routes.panel() && params.op == uint32_t(ConvolutionOperation::BackwardFilter) && routes.workgroup(16896)
        && params.groups && params.groups <= 64 && params.fc && params.fc <= 512 && params.k / params.groups >= 4
        && params.kh <= 11 && params.kw <= 11 && (amdDenseFilter || longPoint || strideFilter || otherFilter || amdFilterTail || (params.kh == 1 && params.kw == 1 && params.sh == 2 && params.sw == 2))
        && params.dh == params.dw && params.dh >= 1 && params.dh <= 4 && params.sh && params.sw && params.sh <= 2 && params.sw <= 2
        && params.n <= 256 && params.h <= 65535 && params.w <= 65535 && uint64_t(params.oh) * params.ow <= 1048576
        && uint64_t(params.n) * params.c * params.h * params.w <= UINT32_MAX - params.aOffset
        && uint64_t(params.n) * params.k * params.oh * params.ow <= UINT32_MAX - params.bOffset
        && params.count <= UINT32_MAX - params.cOffset
        && params.n && params.oh && params.ow && params.ph < params.kh * params.dh && params.pw < params.kw * params.dw
        // Keep the dedicated non-overlapping and halo pair kernels for dense stride two.
        && !(params.groups == 1 && params.kh == params.kw && (params.kh == 2 || (params.kh == 4 && params.ph)) && params.sh == 2 && params.sw == 2 && params.dh == 1))
    {
        // Very short output planes waste most of each 32-site tile. Pack across images instead.
        if (params.groups == 1 && ((params.dh == 1 && params.n >= 4 && params.oh * params.ow <= 16 && params.count >= 65536) || (params.kh >= 5 && params.kw >= 5 && params.fc >= 256 && filterSites <= 256)))
        {
            auto status = convolutionPaddedPanel(context, x, w, y, params);
            if (status != vkdnnErrorNotSupported) { return status; }
        }
        if (params.count <= uint64_t(routes.limits.maxComputeWorkGroupCount[0]) * 64)
        {
            auto status = convolutionScalarPanel(context, x, w, y, params, true, true);
            if (status != vkdnnErrorNotSupported) { return status; }
        }
    }
    const bool amdForwardPanel = routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::Forward) && params.alpha == 1 && params.beta == 0
        && params.groups && (params.fc >= 2 || (params.fc == 1 && params.kh >= 4 && params.kw >= 4)) && params.k / params.groups >= 4 && params.dh == 1 && params.dw == 1
        && (params.groups > 1 || ((params.kh * params.kw >= 3 || (params.kh * params.kw == 2 && params.fc >= 16 && params.k >= 64)) && (params.kh != 3 || params.kw != 3 || (!params.ph && !params.pw))));
    if ((routes.vendor == DeviceVendor::Nvidia || amdForwardPanel) && routes.panel() && params.op <= uint32_t(ConvolutionOperation::BackwardData) && routes.workgroup(params.op == uint32_t(ConvolutionOperation::BackwardData) ? 8192 : 16896)
        && params.groups && params.groups <= 64 && params.fc && params.fc <= 512 && (params.k / params.groups >= 2)
        && params.kh <= 11 && params.kw <= 11 && params.kh && params.kw
        && params.dh == params.dw && params.dh >= 1 && params.dh <= 4 && params.sh && params.sw && params.sh <= 2 && params.sw <= 2 && params.ph < params.kh * params.dh && params.pw < params.kw * params.dw
        && params.n <= 256 && params.h <= 65535 && params.w <= 65535)
    {
        // Preserve the dense point and padded unit-stride 3x3 specializations.
        const bool point = params.kh == 1 && params.kw == 1;
        const bool paddedThree = params.kh == 3 && params.kw == 3 && params.dh == 1 && (params.ph || params.pw);
        const bool project = point ? true : params.groups > 1 || !paddedThree || (params.sh == 2 && params.sw == 2 && filterSites >= 8192);
        if (params.op == uint32_t(ConvolutionOperation::BackwardData) && project && !(params.groups == 1 && (point && params.sh == 2 && params.c >= 128 && params.k >= 128)))
        {
            auto status = projectInputPatches(context, x, w, y, params);
            if (status != vkdnnErrorNotSupported) { return status; }
        }
        const bool usePointPanel = params.sh == 2 || (params.groups > 1 && params.fc >= 8) || (params.n >= 32 && params.fc >= 64 && params.sh == 1 && params.sw == 1);
        const bool forward = point ? usePointPanel : !paddedThree || (amdForwardPanel && params.groups >= 8 && (params.k / params.groups > 8 || !routes.groupTile())) || ((params.groups > 1 || (params.n >= 32 && params.fc <= 32)) && params.sh == 2 && params.sw == 2);
        // The halo pair kernel skips invalid taps even for non-finite weights.
        const bool haloPair = params.groups == 1 && params.kh == 4 && params.kw == 4 && params.sh == 2 && params.sw == 2 && params.ph == 1 && params.pw == 1 && params.dh == 1 && params.h == 2 * params.oh && params.w == 2 * params.ow;
        // Small padded inputs use the direct kernel, which skips out-of-image products.
        const bool smallPadded = (params.ph || params.pw) && params.fc <= 3 && params.k <= 16 && params.kh <= 5;
        const bool narrowFive = params.kh == 5 && params.kw == 5 && params.sh == 1 && params.sw == 1 && params.dh == 1 && params.ph == 2 && params.pw == 2 && params.fc <= 16 && params.k <= 24;
        const bool largeDilated = params.kh == 3 && params.kw == 3 && params.dh > 1 && params.fc >= 64 && params.oh * uint64_t(params.ow) >= 4096;
        if (params.op == uint32_t(ConvolutionOperation::Forward) && forward && !haloPair && !smallPadded && !narrowFive && !largeDilated)
        {
            const uint64_t area = uint64_t(params.oh) * params.ow;
            const uint64_t panels = uint64_t(params.n) * params.groups * ((params.k / params.groups + 63) / 64);
            const uint64_t tiles = (area + 63) / 64;
            // Only the cross-image shader can read planes shorter than a vec4.
            const bool shortPlane = area > 0 && area < 4 && params.n > 1 && panels <= 256 && params.fc * params.kh * params.kw >= 128;
            if ((area >= 4 || shortPlane) && tiles <= routes.limits.maxComputeWorkGroupCount[0]
                && panels <= routes.limits.maxComputeWorkGroupCount[1]
                && uint64_t(params.n) * params.c * params.h * params.w <= UINT32_MAX - params.aOffset
                && uint64_t(params.k) * params.fc * params.kh * params.kw <= UINT32_MAX - params.bOffset
                && params.count <= UINT32_MAX - params.cOffset)
            {
                auto status = convolutionScalarPanel(context, x, w, y, params, true, true);
                if (status != vkdnnErrorNotSupported) { return status; }
            }
        }
    }
    // Rectangular dX uses a separate parity origin on each axis.
    if (routes.vendor == DeviceVendor::Amd && routes.dense() && params.op == uint32_t(ConvolutionOperation::BackwardData)
        && params.sh == 2 && params.sw == 2 && params.kh != params.kw && params.kh && params.kw
        && params.kh <= 11 && params.kw <= 11 && params.ph <= params.kh / 2 && params.pw <= params.kw / 2
        && params.c >= 4 && params.k >= 8 && params.n && params.h && params.w && params.oh && params.ow
        && (32ull * 1024 * 1024) / params.n / params.oh / params.ow / params.c / params.kh >= params.kw)
    {
        const uint64_t sites = uint64_t(params.n) * ((uint64_t(params.h) + params.ph % 2 + 1) / 2) * ((uint64_t(params.w) + params.pw % 2 + 1) / 2);
        if ((sites + 63) / 64 <= routes.limits.maxComputeWorkGroupCount[0])
        {
            auto status = convolutionPaddedPanel(context, x, w, y, params, true);
            if (status != vkdnnErrorNotSupported) { return status; }
        }
    }
    // Tile the four stride phases independently, including unpadded input borders.
    if (routes.vendor == DeviceVendor::Amd && routes.panel() && params.op == uint32_t(ConvolutionOperation::BackwardData) && routes.workgroup(6144)
        && params.sh == 2 && params.sw == 2 && params.dh == 1 && params.dw == 1
        && params.kh == params.kw && (params.kh == 5 || (params.kh == 3 && params.ph == 0))
        && params.ph == params.pw && params.ph <= params.kh / 2 && params.n && params.groups && params.fc
        && params.k && params.k % params.groups == 0 && uint64_t(params.fc) * params.groups == params.c
        && params.h && params.w && params.oh && params.ow && params.k / params.groups >= 8
        && (params.fc >= 4 || (params.fc >= 3 && params.kh == 5 && (params.ph == 0 || (params.groups == 1 && params.k > 32)))))
    {
        const bool narrow = params.groups > 1 && params.fc <= 16 && params.fc % 4 == 0 && params.k / params.groups <= 32;
        const bool smallGrid = !narrow && params.fc >= 16 && uint64_t(params.n) * params.h * params.w <= 8192;
        uint32_t channels = smallGrid || params.fc <= 16 ? 16 : 32;
        if (narrow) { channels = 4; }
        uint32_t sites = smallGrid ? 32 : 64;
        if (narrow) { sites = 128; }
        const uint64_t gx = (((uint64_t(params.h) + 1) / 2) * ((uint64_t(params.w) + 1) / 2) * params.n + sites - 1) / sites;
        const uint64_t gy = ((uint64_t(params.fc) + channels - 1) / channels) * params.groups * 4;
        const auto& limits = routes.limits;
        if (gx <= limits.maxComputeWorkGroupCount[0] && gy <= limits.maxComputeWorkGroupCount[1]
            && (UINT32_MAX - params.aOffset) / params.k / params.fc / params.kh >= params.kw
            && (UINT32_MAX - params.bOffset) / params.n / params.k / params.oh >= params.ow
            && (UINT32_MAX - params.cOffset) / params.n / params.c / params.h >= params.w
            && x->size <= limits.maxStorageBufferRange && w->size <= limits.maxStorageBufferRange && y->size <= limits.maxStorageBufferRange)
        {
            static constexpr uint32_t phase32[] =
#include "convolution_dx_phase_strip_spv.inc"
                ;
            static constexpr uint32_t phase64[] =
#include "convolution_dx_phase_strip_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary phase[] = { phase32, phase64 };
            vkdnnMemory_t io[] = { x, w, y };
            // For even padding each 2x2 tap group shares a dY coordinate. Bound
            // the projected patch matrix before falling back to the phase kernel.
            const uint64_t tokens = uint64_t(params.n) * params.oh * params.ow;
            const bool foldChannels = params.c >= 8 || (params.ph == 2 && params.k > 32);
            if (routes.dense() && foldChannels && params.k >= 32 && params.ph % 2 == 0
                && tokens * params.c * params.kh * params.kw <= 16ull * 1024 * 1024)
            {
                // Short, aligned reductions can use the existing packed GEMM.
                const bool aligned = params.k % 64 == 0 && params.c % 64 == 0 && tokens < 256;
                auto status = aligned ? convolutionPatchPanel(context, x, w, y, params, false, true) : convolutionPaddedPanel(context, x, w, y, params, true);
                if (status != vkdnnErrorNotSupported) { return status; }
            }
            uint32_t route = DX_PHASE_DEFAULT32;
            if (narrow) { route = DX_PHASE_NARROW; }
            else if (smallGrid) { route = DX_PHASE_SMALL16; }
            else if (channels == 16) { route = DX_PHASE_DEFAULT16; }
            // Transpose the taps once so adjacent channels load consecutive coefficients.
            const uint32_t rows = params.k * params.fc, taps = params.kh * params.kw;
            const size_t bytes = size_t(rows) * taps * sizeof(float);
            if (params.fc >= 32 && params.k >= 64 && bytes <= limits.maxStorageBufferRange && bytes <= 64ull * 1024 * 1024
                && limits.maxComputeWorkGroupInvocations >= 256 && limits.maxComputeWorkGroupSize[0] >= 256 && (rows + 31) / 32 <= limits.maxComputeWorkGroupCount[0])
            {
                auto status = reservePartial(context, bytes, PartialPolicy::TryNext);
                if (status != vkdnnSuccess && status != vkdnnErrorNotSupported) { return status; }
                if (status == vkdnnSuccess)
                {
                    static constexpr uint32_t tile32[] =
#include "layout_matrix_tile_spv.inc"
                        ;
                    static constexpr uint32_t tile64[] =
#include "layout_matrix_tile_index64_spv.inc"
                        ;
                    static constexpr vkdnn::ShaderBinary tile[] = { tile32, tile64 };
                    uint32_t push[] = { rows, taps, params.aOffset, 0 };
                    vkdnnMemory_t pack[] = { x, context->convolutionPartial };
                    status = dispatchBuffers(context, pack, 2, tile, push, sizeof(push), (rows + 31) / 32, 1);
                    if (status != vkdnnSuccess) { return status; }
                    io[0] = pack[1];
                    uint32_t packedRoute = DX_PHASE_DEFAULT32_PACKED;
                    if (route == DX_PHASE_NARROW) { packedRoute = DX_PHASE_NARROW_PACKED; }
                    else if (route == DX_PHASE_SMALL16) { packedRoute = DX_PHASE_SMALL16_PACKED; }
                    else if (route == DX_PHASE_DEFAULT16) { packedRoute = DX_PHASE_DEFAULT16_PACKED; }
                    return dispatchBuffers(context, io, 3, phase, &params, sizeof(params), uint32_t(gx), uint32_t(gy), packedRoute);
                }
            }
            return dispatchBuffers(context, io, 3, phase, &params, sizeof(params), uint32_t(gx), uint32_t(gy), route);
        }
    }
    if (routes.vendor == DeviceVendor::Amd && params.op <= uint32_t(ConvolutionOperation::BackwardData) && params.kh == 3 && params.kw == 3
        && params.sh == 2 && params.sw == 2 && params.ph == 1 && params.pw == 1 && params.dh == 1 && params.dw == 1
        && params.mode == VKDNN_CROSS_CORRELATION && params.alpha != 0 && params.n && params.groups && params.fc && params.k && params.c)
    {
        const auto& limits = context->properties.limits;
        const bool dx = params.op == uint32_t(ConvolutionOperation::BackwardData);
        const uint64_t area = uint64_t(params.oh) * params.ow;
        const uint32_t kg = params.k / params.groups;
        // The forward transform trades arithmetic for LDS traffic. Use it on
        // compact grids, where the existing panel setup dominates execution.
        const bool smallOutput = area <= 128 && params.k >= 16 && params.k < 40 && params.c <= 128;
        const bool compactForward = !dx && params.groups == 1 && (params.c <= 64 || smallOutput) && params.k <= 96
            && area <= (1u << 23) / params.n / params.c / params.k;
        // A narrow reduction can still amortize the paired prefetch when
        // the spatial grid is large enough to reuse each filter panel.
        bool denseForward = !dx && routes.dense() && !compactForward && area >= 256
            && params.c >= 16 && params.k >= 24;
        // Split the nine taps between two half waves. For medium planes
        // the shorter reduction needs enough batches to fill the device.
        const bool splitTaps = area >= 1024 || (area >= 512 && (kg > 32 || area * params.n >= 6144));
        const bool longGrid = splitTaps && params.fc >= 96 && kg <= 64;
        bool wideDx = dx && routes.dense() && area >= 256 && (longGrid || (params.fc >= 128 && kg <= 48));
#if defined(VKDNN_WINDOW_TIMING) && defined(_WIN32)
        if (!dx && routes.dense() && std::getenv("VKDNN_TEST_DENSE")) { denseForward = true; }
        if (forcePhaseForward || std::getenv("VKDNN_DISABLE_DENSE")) { denseForward = false; }
        if (dx && std::getenv("VKDNN_EXPERIMENT_PHASE_DX_WIDE")) { wideDx = true; }
        if (std::getenv("VKDNN_DISABLE_WIDE")) { wideDx = false; }
#endif
        if (denseForward && routes.workgroup(9216))
        {
            // A short output tile also avoids computing mostly masked channels.
            const uint64_t channelBlocks = (uint64_t(params.k) + 63) / 64;
            const bool halfTail = (params.k - 1) % 64 < 32;
            const bool longReduction = params.c >= 128 || (params.c >= 96 && halfTail);
            const bool shortPanel = params.k < 40 || (longReduction && (area + 63) / 64 <= 192 / params.n / channelBlocks);
            const uint32_t panel = shortPanel ? 32 : 64;
            const uint64_t blocks = (area + panel - 1) / panel;
            const uint64_t gy = (uint64_t(params.k) + panel - 1) / panel;
            if (blocks && blocks <= limits.maxComputeWorkGroupCount[0] / params.n && gy <= limits.maxComputeWorkGroupCount[1]
                && uint64_t(params.h) * params.w <= (UINT32_MAX - params.aOffset) / params.c / params.n
                && params.k <= (UINT32_MAX - params.bOffset) / params.c / 9 && params.count <= UINT32_MAX - params.cOffset
                && x->size <= limits.maxStorageBufferRange && w->size <= limits.maxStorageBufferRange && y->size <= limits.maxStorageBufferRange)
            {
                vkdnnMemory_t io[] = { x, w, y };
                // Amortize the filter transpose across spatial blocks. Retain the
                // original panel for short reductions and scratch allocation limits.
                if (shortPanel && longReduction && blocks * params.n >= 64 && blocks * params.n * gy >= 512)
                {
                    static constexpr uint32_t packed32[] =
#include "convolution_stride2_dense_packed_spv.inc"
                        ;
                    static constexpr uint32_t packed64[] =
#include "convolution_stride2_dense_packed_index64_spv.inc"
                        ;
                    static constexpr vkdnn::ShaderBinary packed[] = { packed32, packed64 };
                    const uint64_t depth = ((uint64_t(params.c) + 1) / 2) * 18;
                    const uint64_t bytes = depth * gy * 32 * sizeof(float);
                    const uint64_t packGrid = (depth + 7) / 8;
                    if (bytes <= limits.maxStorageBufferRange && packGrid <= limits.maxComputeWorkGroupCount[0])
                    {
                        auto status = reservePartial(context, size_t(bytes), PartialPolicy::TryNext);
                        if (status == vkdnnSuccess)
                        {
                            vkdnnMemory_t tensors[] = { x, w, y, context->convolutionPartial };
                            status = dispatchBuffers(context, tensors, 4, packed, &params, sizeof(params), uint32_t(packGrid), uint32_t(gy), STRIDE2_STAGE_PACK_FILTER);
                            if (status != vkdnnSuccess) { return status; }
                            return dispatchBuffers(context, tensors, 4, packed, &params, sizeof(params), uint32_t(blocks * params.n), uint32_t(gy), STRIDE2_STAGE_PRODUCT);
                        }
                        if (status != vkdnnErrorNotSupported) { return status; }
                    }
                }
                const auto& shader = shortPanel ? convolutionStride2DenseShortSpirv : convolutionStride2DenseSpirv;
                return dispatchBuffers(context, io, 3, shader, &params, sizeof(params), uint32_t(blocks * params.n), uint32_t(gy));
            }
        }
        // Reuse a gradient quad across channels within one group. Depthwise
        // and long dense reductions waste most lanes or stall on barriers.
        const uint32_t groupPanelLimit = kg <= 64 ? 96 : 80;
        const bool groupedInput = dx && params.groups > 1 && params.fc >= 8 && params.fc <= groupPanelLimit && kg <= 96;
        const bool compactInput = dx && params.groups == 1 && ((area <= 128 && params.fc >= 64 && kg >= 128) || (params.fc <= 8 && kg <= 8));
        bool usePhase = wideDx || (routes.panel() && (compactForward || groupedInput || compactInput))
            || (compactForward && params.nan == uint32_t(CONV_ALGO_FORWARD_PANEL_BATCH) && params.k < 16 && context->preserveFloat32);
#if defined(VKDNN_WINDOW_TIMING) && defined(_WIN32)
        const bool forced = dx ? std::getenv("VKDNN_EXPERIMENT_PHASE_DX") != nullptr : forcePhaseForward && params.groups == 1;
        usePhase = forced || wideDx || (usePhase && !std::getenv("VKDNN_DISABLE_AMD_PHASE"));
#endif
        if (usePhase)
        {
            const uint64_t tiles = ((uint64_t(params.oh) + 1) / 2) * ((uint64_t(params.ow) + 1) / 2);
            const uint32_t panel = wideDx && !longGrid ? 32 : 16;
            const bool longDx = wideDx && longGrid;
            const uint32_t span = wideDx ? 32 : 16;
            const uint64_t blocks = dx ? (area + span - 1) / span : (tiles + 7) / 8;
            const uint64_t gy = dx ? params.groups * ((uint64_t(params.fc) + panel - 1) / panel) : (uint64_t(params.k) + 7) / 8;
            const uint32_t lanes = dx && !longDx ? 128u : 64u;
            const uint32_t inputRoom = UINT32_MAX - (dx ? params.bOffset : params.aOffset);
            const uint32_t weightRoom = UINT32_MAX - (dx ? params.aOffset : params.bOffset);
            const bool fitsInput = dx ? area <= inputRoom / params.k / params.n : uint64_t(params.h) * params.w <= inputRoom / params.c / params.n;
            uint32_t requiredShared = 6400u;
            if (longDx) { requiredShared = 2176u; }
            else if (dx) { requiredShared = 52u * lanes; }
            if (blocks && blocks <= limits.maxComputeWorkGroupCount[0] / params.n && gy <= limits.maxComputeWorkGroupCount[1]
                && limits.maxComputeSharedMemorySize >= requiredShared
                && lanes <= limits.maxComputeWorkGroupInvocations && lanes <= limits.maxComputeWorkGroupSize[0]
                && fitsInput && params.k <= weightRoom / params.fc / 9 && params.count <= UINT32_MAX - params.cOffset
                && x->size <= limits.maxStorageBufferRange && w->size <= limits.maxStorageBufferRange && y->size <= limits.maxStorageBufferRange)
            {
                vkdnnMemory_t io[] = { x, w, y };
                const auto gx = uint32_t(blocks * params.n);
                const vkdnn::ShaderBinary* dxShader = convolutionDxStride2PhaseSpirv;
                if (longDx) { dxShader = convolutionDxStride2PhaseLongSpirv; }
                else if (wideDx) { dxShader = convolutionDxStride2PhaseWideSpirv; }
                const auto status = dx ? dispatchBuffers(context, io, 3, dxShader, &params, sizeof(params), gx, uint32_t(gy)) : dispatchBuffers(context, io, 3, convolutionStride2WinogradSpirv, &params, sizeof(params), gx, uint32_t(gy));
#if defined(VKDNN_WINDOW_TIMING) && defined(_WIN32)
                if (status == vkdnnSuccess && !dx && forcePhaseForward) { ++phaseDispatches; }
                if (status == vkdnnSuccess && std::getenv("VKDNN_TRACE_AMD_PHASE"))
                {
                    static thread_local uint32_t previousCount = 0, previousSelector = 0;
                    if (previousCount != params.count || previousSelector != params.nan)
                    {
                        std::fprintf(stderr, "AMD_PHASE op=%u count=%u fc=%u kg=%u selector=%u\n", params.op, params.count, params.fc, kg, params.nan);
                        previousCount = params.count;
                        previousSelector = params.nan;
                    }
                }
#endif
                return status;
            }
        }
    }
    if (context->properties.vendorID == 0x1002 && std::getenv("VKDNN_EXPERIMENT_S2_BLOCK256")
        && params.op == uint32_t(ConvolutionOperation::Forward) && params.groups == 1 && params.kh == 3 && params.kw == 3
        && params.sh == 2 && params.sw == 2 && params.ph == 1 && params.pw == 1
        && params.dh == 1 && params.dw == 1 && params.c && params.k
        && context->properties.limits.maxComputeWorkGroupInvocations >= 256)
    {
        const uint64_t gx = uint64_t(params.n) * ((uint64_t(params.oh) * params.ow + 63) / 64);
        const uint64_t gy = (uint64_t(params.k) + 63) / 64;
        if (gx && gx <= context->properties.limits.maxComputeWorkGroupCount[0] && gy <= context->properties.limits.maxComputeWorkGroupCount[1])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionStrideForwardBlockSpirv, &params, sizeof(params), uint32_t(gx), uint32_t(gy), uint32_t(STRIDE_BLOCK_NARROW));
        }
    }
    if (context->properties.vendorID == 0x1002 && std::getenv("VKDNN_EXPERIMENT_S2_BLOCK512")
        && params.op == uint32_t(ConvolutionOperation::Forward) && params.groups == 1 && params.kh == 3 && params.kw == 3
        && params.sh == 2 && params.sw == 2 && params.ph == 1 && params.pw == 1
        && params.dh == 1 && params.dw == 1 && params.c && params.k
        && context->properties.limits.maxComputeWorkGroupInvocations >= 512)
    {
        const uint64_t gx = uint64_t(params.n) * ((uint64_t(params.oh) * params.ow + 63) / 64);
        const uint64_t gy = (uint64_t(params.k) + 127) / 128;
        if (gx && gx <= context->properties.limits.maxComputeWorkGroupCount[0] && gy <= context->properties.limits.maxComputeWorkGroupCount[1])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionStrideForwardBlockSpirv, &params, sizeof(params), uint32_t(gx), uint32_t(gy), uint32_t(STRIDE_BLOCK_WIDE));
        }
    }
    static constexpr uint32_t groupPlaneSpirv32[] =
#include "group_plane_spv.inc"
        ;
    static constexpr uint32_t groupPlaneSpirv64[] =
#include "group_plane_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary groupPlaneSpirv[] = { groupPlaneSpirv32, groupPlaneSpirv64 };
    if (context->properties.vendorID == 0x1002
        && (params.nan == uint32_t(CONV_ALGO_STRIDE2_PROTOTYPE) || (params.nan == uint32_t(CONV_ALGO_FORWARD_PANEL_BATCH) && params.k < 16)
            || (std::getenv("VKDNN_EXPERIMENT_S2_PROTO") != nullptr))
        && params.op == uint32_t(ConvolutionOperation::Forward) && params.groups == 1 && params.kh == 3 && params.kw == 3
        && params.sh == 2 && params.sw == 2 && params.ph == 1 && params.pw == 1 && params.mode == VKDNN_CROSS_CORRELATION)
    {
        vkdnnMemory_t io[] = { x, w, y };
        const uint64_t tiles = (uint64_t(params.oh) * params.ow + 63) / 64;
        const uint64_t gridX = uint64_t(params.n) * tiles, gridY = (params.k + 1) / 2;
        if (gridX && gridX <= context->properties.limits.maxComputeWorkGroupCount[0]
            && gridY <= context->properties.limits.maxComputeWorkGroupCount[1])
        {
            return dispatchBuffers(context, io, 3, convolutionStride2ProtoSpirv, &params, sizeof(params), uint32_t(gridX), uint32_t(gridY));
        }
        return vkdnnErrorNotSupported;
    }
    if (context->properties.vendorID == 0x10de && params.groups == 1 && flatSpatialTile(params) && (params.dh > 1 || params.nan == uint32_t(CONV_ALGO_FORWARD_PANEL_WIDE)))
    {
        auto status = narrowConvolution(context, x, w, y, params, false);
        if (status != vkdnnErrorNotSupported && status != vkdnnErrorMemoryAllocation)
        {
            return status;
        }
    }
    // Keep DIRECT and GATHER independent from the transform candidate.
    if (params.groups > 1 && params.alpha != 0 && ((params.op == uint32_t(ConvolutionOperation::Forward) && params.nan == uint32_t(CONV_ALGO_FORWARD_PANEL_WIDE)) || (params.op == uint32_t(ConvolutionOperation::BackwardData) && params.nan == uint32_t(CONV_ALGO_FORWARD_PANEL))))
    {
        return wideImage(context, x, w, y, params, false);
    }
    // Grouped Winograd reads all channels but reduces only within each group.
    if (params.groups > 1 && params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.nan == uint32_t(CONV_ALGO_WINOGRAD) && params.alpha != 0)
    {
        return wideFilter(context, x, w, y, params, false);
    }
    if (context->properties.vendorID == 0x1002 && params.kh == 3 && params.sh == 2 && params.c % 128 == 0 && params.k % 64 == 0 && uint64_t(params.n) * params.oh * params.ow % 128 == 0 && params.c >= 128 && params.k >= 128 && uint64_t(params.n) * params.oh * params.ow >= 1024 && x != y && w != y && routes.strideMatrix())
    {
        auto status = convolutionPatchPanel(context, x, w, y, params, true);
        if (status != vkdnnErrorNotSupported)
        {
            return status;
        }
    }
    // A lane reuses the two halo values across four adjacent sites.
    const bool fourSites = params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.w % 4 == 0 && (params.fc <= 8 || context->properties.vendorID == 0x1002) && routes.groupPlane() && routes.workgroup(16384);
    if (fourSites || routes.groupFilterPair())
    {
        vkdnnMemory_t io[] = { x, w, y };
        return dispatchBuffers(context, io, 3, groupPlaneSpirv, &params, sizeof(params), params.fc / 2 * 3, params.k / 2,
            fourSites ? GROUP_PLANE_FILTER_PAIR_WIDE : GROUP_PLANE_FILTER_PAIR);
    }
    // One 32x8 output patch shares eight RGB filters across 64 lanes.
    const bool rgbUnit = params.kw == 5 && params.sh == 1 && params.ph == 2 && params.h == params.oh && params.w == params.ow;
    const bool rgbStride = params.kw == 3 && params.sh == 2 && params.ph == 1 && params.h == 2ull * params.oh && params.w == 2ull * params.ow;
    if (context->properties.vendorID == 0x1002 && params.op == uint32_t(ConvolutionOperation::Forward) && params.nan <= uint32_t(CONV_ALGO_FORWARD_LOCAL) && params.alpha != 0 && params.groups == 1 && params.c == 3 && params.fc == 3 && params.mode == VKDNN_CROSS_CORRELATION && (rgbUnit || rgbStride) && params.kh == params.kw && params.sh == params.sw && params.dh == 1 && params.dw == 1 && params.ph == params.pw && params.ow % 32 == 0 && params.oh % 8 == 0 && params.k >= (rgbStride ? 16u : 24u) && routes.workgroup(10240) && context->preserveFloat32)
    {
        const uint64_t tiles = uint64_t(params.oh / 8) * (params.ow / 32), panels = uint64_t(params.n) * ((params.k + 7) / 8);
        const uint32_t room = UINT32_MAX - std::max({ params.aOffset, params.bOffset, params.cOffset });
        if (tiles <= routes.limits.maxComputeWorkGroupCount[0] && panels <= routes.limits.maxComputeWorkGroupCount[1] && params.count <= room && params.k <= room / 75)
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionFirstFwdSpirv, &params, sizeof(params), uint32_t(tiles), uint32_t(panels), rgbStride ? 5 : 4);
        }
    }
    // Winograd F(2,3) for the four parity classes of a stride-two filter.
    if (params.op == uint32_t(ConvolutionOperation::Forward) && params.nan == uint32_t(CONV_ALGO_FORWARD_WINOGRAD) && params.kh == 5)
    {
        if (!vkdnn::phaseWinogradGeometry(params) || !routes.workgroup(10240) || !context->preserveFloat32) { return vkdnnErrorNotSupported; }
        const uint64_t blocks = uint64_t(params.n) * (params.oh / 8) * (params.ow / 16) * ((params.k + 7) / 8);
        const uint32_t limit = routes.limits.maxComputeWorkGroupCount[0];
        const uint64_t gy = (blocks + limit - 1) / limit;
        const uint32_t room = UINT32_MAX - std::max({ params.aOffset, params.bOffset, params.cOffset });
        if (blocks && gy <= routes.limits.maxComputeWorkGroupCount[1] && gy * limit <= UINT32_MAX && room / params.n / params.c / params.h >= params.w && room / 75 >= params.k && room >= params.count)
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionFirstFwdSpirv, &params, sizeof(params), uint32_t(std::min<uint64_t>(blocks, limit)), uint32_t(gy), params.c);
        }
        return vkdnnErrorNotSupported;
    }
    if (routes.groupTile())
    {
        const uint32_t filters = params.op == uint32_t(ConvolutionOperation::Forward) ? params.k / params.groups : params.fc;
        // With just two gradients per group use the extra lanes for spatial positions.
        const bool pairInput = params.op == uint32_t(ConvolutionOperation::BackwardData) && params.sh == 1 && filters == 2;
        const uint32_t height = pairInput ? 16 : 4;
        const uint64_t gridX = uint64_t((params.w + 16 - 1) / 16) * ((params.h + height - 1) / height);
        uint32_t variant = GROUP_PLANE_TILED;
        uint32_t span = 32;
        if (pairInput)
        {
            span = 2;
            variant = GROUP_PLANE_DX_PAIR;
        }
        else if (filters <= 8)
        {
            if (params.op == uint32_t(ConvolutionOperation::Forward)) { variant = GROUP_PLANE_FORWARD_8; }
            else if (params.sh == 2) { variant = GROUP_PLANE_DX_STRIDE2; }
            else
            {
                variant = GROUP_PLANE_DX_STRIDE1;
            }
            span = 8;
        }
        else if (params.op == uint32_t(ConvolutionOperation::BackwardData) && params.sh == 2)
        {
            // The 32-channel tile must also sample the expanded gradient lattice.
            variant = GROUP_PLANE_DX_STRIDE2_EXPANDED;
        }
        else if (params.op == uint32_t(ConvolutionOperation::Forward) && filters <= 16)
        {
            variant = GROUP_PLANE_FORWARD_16;
            span = 16;
        }
        else if (params.op == uint32_t(ConvolutionOperation::Forward) && filters <= 24)
        {
            variant = GROUP_PLANE_FORWARD_24;
            span = 24;
        }
        const uint64_t gridY = uint64_t(params.n) * params.groups * ((filters + span - 1) / span);
        const uint64_t room = UINT32_MAX - std::max({ params.aOffset, params.bOffset, params.cOffset });
        if (gridX <= routes.limits.maxComputeWorkGroupCount[0] && gridY <= routes.limits.maxComputeWorkGroupCount[1] && room / params.n / params.c / params.h >= params.w && room / params.n / params.k / params.oh >= params.ow && room / params.fc / 9 >= params.k)
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, groupPlaneSpirv, &params, sizeof(params), uint32_t(gridX), uint32_t(gridY), variant);
        }
    }
    // Process four channels at a time within each symmetric group.
    // A long reduction with few channel pairs needs more parallel work than one group per filter tap.
    const bool splitPlane = context->properties.vendorID == 0x10de && params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.groups >= 8 && params.fc >= 8 && params.w >= 32 && uint64_t(params.n) * params.h * params.w > 32768 && routes.implicitPanel();
    if (!splitPlane && routes.groupPlane())
    {
        vkdnnMemory_t buffers[] = { x, w, y };
        uint32_t gx = params.op == uint32_t(ConvolutionOperation::BackwardFilter) ? params.fc * 3 : ((params.w + 15) / 16) * ((params.h + 15) / 16);
        uint32_t gy = params.op == uint32_t(ConvolutionOperation::BackwardFilter) ? params.k : params.n * params.k / 4;
        return dispatchBuffers(context, buffers, 3, groupPlaneSpirv, &params, sizeof(params), gx, gy, GROUP_PLANE_BASE);
    }
    static constexpr uint32_t smallCode32[] =
#include "stride3_small_input_spv.inc"
        ;
    static constexpr uint32_t smallCode64[] =
#include "stride3_small_input_index64_spv.inc"
        ;
    static constexpr vkdnn::ShaderBinary smallCode[] = { smallCode32, smallCode64 };
    if (routes.phaseGradient() && !routes.lineGradient() && !routes.generalPatch())
    {
        vkdnnMemory_t io[] = { x, w, y };
        const bool tail = params.fc % 4 != 0;

        const bool phased = !tail && params.k / params.groups % 4 == 0 && params.sh <= 5 && params.sw <= 5 && params.h >= params.sh && params.w >= params.sw;
        uint32_t positions = params.h * params.w;

        if (phased) { positions = ((params.h + params.sh - 1) / params.sh * params.sh) * ((params.w + params.sw - 1) / params.sw * params.sw); }
        const uint32_t planes = params.n * params.c / (tail ? 1 : 4);
        uint32_t variant = STRIDE3_SMALL_VECTOR;
        if (tail) { variant = STRIDE3_SMALL_CHANNEL; }
        else if (phased) { variant = STRIDE3_SMALL_VECTOR_DX; }
        if ((positions - 1) / 128 < routes.limits.maxComputeWorkGroupCount[0]) { return dispatchBuffers(context, io, 3, smallCode, &params, sizeof(params), (positions - 1) / 128 + 1, planes, variant); }
    }
    if (routes.lineGradient())
    {
        vkdnnMemory_t io[] = { x, w, y };
        if (params.op == uint32_t(ConvolutionOperation::BackwardFilter)) { return dispatchBuffers(context, io, 3, smallCode, &params, sizeof(params), params.k * params.c * ((params.kw + 3) / 4), 1, STRIDE3_SMALL_DW); }
        const uint32_t span = 8 * params.sw;
        return dispatchBuffers(context, io, 3, smallCode, &params, sizeof(params), (params.w + params.pw + span - 1) / span, params.n * params.c, STRIDE3_SMALL_LINE_DX, nullptr, params.sw);
    }
    const bool implicit = routes.implicitPanel();
    // A full spatial tile covers sixteen columns. Each input gradient lane writes one 2x2 cell.
    const bool shortRows = routes.vendor == DeviceVendor::Nvidia && routes.dense() && params.op == uint32_t(ConvolutionOperation::Forward) && params.sh == 2 && params.sw == 2 && params.kh == 3 && params.kw == 3 && params.ph == 1 && params.pw == 1 && params.h == params.oh * 2 && params.w == params.ow * 2 && params.oh % 4 == 0 && params.ow % 16 == 0 && params.c % 16 == 0 && params.k % 8 == 0 && params.k >= 16 && params.k <= 32 && params.c <= 64 && params.n <= 128 && params.oh <= 128 && params.ow <= 128 && params.oh && params.ow && params.c && params.n && routes.workgroup(20992) && params.count <= UINT32_MAX - params.cOffset && uint64_t(params.n) * params.c * params.h * params.w <= UINT32_MAX - params.aOffset && params.c * params.k * 9 <= UINT32_MAX - params.bOffset;
    if (shortRows || (routes.strideRows() && (!routes.strideMatrix() || (params.op == uint32_t(ConvolutionOperation::Forward) && uint64_t(params.n) * params.oh * params.ow >= 16384))))
    {
        auto dispatchRows = [&]() -> vkdnnError_t
        {
            static constexpr uint32_t denseCode32[] =
#include "stride3_rows_spv.inc"
                ;
            static constexpr uint32_t denseCode64[] =
#include "stride3_rows_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary denseCode[] = { denseCode32, denseCode64 };
            const bool small = params.c == 3;
            const bool smallShader = small && params.op != uint32_t(ConvolutionOperation::BackwardData);
            const auto* code = smallShader ? smallCode : denseCode;
            const uint32_t outputs = small ? 32 : 64, inputs = small ? 4 : 16;
            vkdnnMemory_t io[] = { x, w, y };
            if (shortRows) { return dispatchBuffers(context, io, 3, code, &params, sizeof(params), params.ow / 16 * (params.oh / 4), params.n, STRIDE3_ROWS_VECTOR); }
            if (params.op == uint32_t(ConvolutionOperation::Forward))
            {
                uint32_t mode = params.beta == 0 ? STRIDE3_ROWS_BASE : STRIDE3_ROWS_PAIR;
                if (smallShader) { mode = STRIDE3_SMALL_BASE; }
                return dispatchBuffers(context, io, 3, code, &params, sizeof(params), params.ow / 16 * ((params.oh + 3) / 4), params.n * ((params.k + outputs - 1) / outputs), mode);
            }
            if (params.op == uint32_t(ConvolutionOperation::BackwardData))
            {
                return dispatchBuffers(context, io, 3, code, &params, sizeof(params), params.ow / 16 * ((params.oh + 7) / 8), params.n * ((params.c + 3) / 4), STRIDE3_ROWS_DX);
            }
            const uint32_t partitions = small ? 512 : 256;
            const size_t bytes = size_t(params.count) * partitions * 4;
            if (bytes > context->properties.limits.maxStorageBufferRange) return vkdnnErrorNotSupported;
            auto& scratch = context->convolutionPartial;
            if (auto error = reservePartial(context, bytes, PartialPolicy::TryNext); error != vkdnnSuccess) { return error; }
            auto stage = params;
            stage.nan = partitions;
            vkdnnMemory_t partial[] = { x, w, scratch };
            auto status = dispatchBuffers(context, partial, 3, code, &stage, sizeof(stage), partitions, ((params.c + inputs - 1) / inputs) * ((params.k + 31) / 32), smallShader ? STRIDE3_SMALL_DW_PARTIAL : STRIDE3_ROWS_DW_PARTIAL);
            if (status != vkdnnSuccess) return status;
            vkdnnMemory_t reduce[] = { scratch, w, y };
            if (small)
            {
                // Divide each filter coefficient among independent partial sums.
                return dispatchBuffers(context, reduce, 3, code, &stage, sizeof(stage), (params.count + 15) / 16, 1, STRIDE3_SMALL_DW_MERGE);
            }
            return dispatchBuffers(context, reduce, 3, convolutionDwStridePackedMergeSpirv, &stage, sizeof(stage), (params.count + 63) / 64, 1);
        };
        auto result = dispatchRows();
        if (result != vkdnnErrorNotSupported)
        {
            return result;
        }
    }
    // With unit accumulation, untouched positions already contain the correct result.
    if (context->properties.vendorID == 0x10de && params.kh == 1 && params.op == uint32_t(ConvolutionOperation::BackwardData) && params.sh == 2 && params.sw == 2 && params.n <= 16 && params.c <= 512 && params.k <= 512 && uint64_t(params.n) * params.oh * params.ow <= 65536 && routes.strideMatrix() && routes.workgroup(16896) && params.beta == 1 && params.oh * params.ow >= 64 && params.oh * params.ow <= 2048 && (params.c % 64 != 0 || params.k % 64 != 0 || params.oh * params.ow < 256) && std::isfinite(params.alpha) && x != y && w != y)
    {
        const auto room = UINT32_MAX - std::max({ params.aOffset, params.bOffset, params.cOffset });
        if (room / params.n / std::max(params.c, params.k) / params.h >= params.w && room / params.c >= params.k)
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), (params.oh * params.ow + 63) / 64, params.n * ((params.c + 63) / 64), uint32_t(POINT_VARIANT_BETA_MERGE));
        }
    }
    if (routes.sampledPoint())
    {
        const bool back = params.op == uint32_t(ConvolutionOperation::BackwardData);
        const uint32_t area = params.oh * params.ow;
        const uint32_t cols = back ? params.c : params.k, depth = back ? params.k : params.c;
        if ((area + 63) / 64 <= routes.limits.maxComputeWorkGroupCount[0] && uint64_t(params.n) * cols / 64 <= routes.limits.maxComputeWorkGroupCount[1])
        {
            GemmParams g{ area, cols, depth, area, depth, area, 0, 0, params.aOffset, params.bOffset, params.cOffset, params.alpha, params.beta };
            if (back)
            {
                g.ldb = cols;
                g.aOffset = params.bOffset;
                g.bOffset = params.aOffset;
                g.transb = 1;
            }
            // Mode 9 uses strideA for the sampled row width.
            g.strideA = params.ow;
            if (back)
            {
                // Accumulation can scatter directly into odd-sized input planes.
                g.strideB = params.w;
                g.strideC = params.h * params.w;
            }
            vkdnnMemory_t io[] = { back ? w : x, back ? x : w, y };
            return dispatchBuffers(context, io, 3, back ? gemmNtRegisterTileSpirv : gemmNnVectorPanelSpirv, &g, sizeof(g), (area + 63) / 64, params.n * cols / 64, back ? GEMM_NT_REGISTER_SCALAR_ADDRESS : GEMM_BETA_BIAS_PANEL);
        }
    }
    // Keep the reduction dense. Expand the stride-two lattice only once.
    if (routes.strideMatrix() && params.kh == 1 && params.op == uint32_t(ConvolutionOperation::BackwardData) && params.n <= 16 && params.c <= 512 && params.k <= 512 && routes.workgroup(16896) && (params.c % 64 || params.k % 64))
    {
        const auto area = uint64_t(params.oh) * params.ow;
        const auto tokens = area * params.n;
        const auto room = UINT32_MAX - std::max({ params.aOffset, params.bOffset, params.cOffset });
        if (area >= 64 && tokens <= 65536 && room / params.n / params.c / params.h >= params.w && room / params.k >= std::max<uint64_t>(tokens, params.c))
        {
            // At beta=1 unsampled cells already hold the required accumulated gradient.
            if (context->properties.vendorID == 0x10de && tokens * params.c >= 512 * 1024 && params.beta == 1 && std::isfinite(params.alpha) && x != y && w != y)
            {
                vkdnnMemory_t io[] = { x, w, y };
                return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), uint32_t((area + 63) / 64), params.n * ((params.c + 63) / 64), uint32_t(POINT_VARIANT_BETA_MERGE));
            }
            const size_t bytes = size_t(tokens) * params.c * 4;
            if (bytes <= routes.limits.maxStorageBufferRange)
            {
                if (auto error = reservePartial(context, bytes, PartialPolicy::AllowEmpty); error != vkdnnSuccess) { return error; }
                auto scratch = context->convolutionPartial;
                if (scratch && scratch->size >= bytes)
                {
                    vkdnnMemory_t io[] = { x, w, scratch };
                    auto status = dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), uint32_t((area + 63) / 64), params.n * ((params.c + 63) / 64), uint32_t(POINT_VARIANT_SAMPLED_INPUT));
                    if (status != vkdnnSuccess) { return status; }
                    auto stage = params;
                    stage.groups = uint32_t(tokens);
                    vkdnnMemory_t expand[] = { scratch, scratch, y };
                    return dispatchBuffers(context, expand, 3, convolutionPatchPanelSpirv, &stage, sizeof(stage), uint32_t((tokens + 63) / 64), params.c, PATCH_EXPAND_POINT);
                }
            }
        }
    }
    // The wider pointwise input gradient tile needs enough independent spatial blocks.
    const auto widePoint = [&]()
    {
        if (context->properties.vendorID == 0x1002) { return params.c >= 128; }
        if (context->properties.vendorID != 0x10de || params.c > 256) { return false; }
        if (params.c <= 128) { return true; }
        const uint32_t grid = ((params.h * params.w + 127) / 128) * params.n * (params.c / 64);
        // Prefer a well-filled first wave or at least two full waves.
        return (grid >= 80 && grid <= 128) || grid >= 340;
    };
    if (params.op == uint32_t(ConvolutionOperation::BackwardData) && routes.pointScalar() && widePoint() && params.c % 64 == 0 && params.k % 8 == 0 && params.k >= 256 && params.aOffset % 4 == 0 && params.c >= 64 && x != y && w != y)
    {
        vkdnnMemory_t io[] = { x, w, y };
        return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), (params.h * params.w + 127) / 128, params.n * (params.c / 64), uint32_t(POINT_VARIANT_SCALAR_SPATIAL));
    }
    const bool general = routes.generalPatch() || amdGroupInputGradient;
    // Gather one stride phase directly from dY and the original rectangular filter.
    if (general && params.op == uint32_t(ConvolutionOperation::BackwardData) && params.groups == 1 && params.sh == 2 && params.sw <= 2 && params.dh == 1 && params.dw == 1 && context->properties.vendorID == 0x10de)
    {
        const bool centered = params.kh * params.kw == 15 && params.ph == params.kh / 2 && params.pw == params.kw / 2;
        const uint32_t plane = ((params.h + 1) / 2) * ((params.w + params.sw - 1) / params.sw);
        const uint32_t tiles = (plane + 63) / 64, panels = params.n * ((params.c + 31) / 32);
        if (centered && params.sw == 1 && params.c <= 4 && params.k <= 128)
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), ((plane + 15) / 16) * 2, params.n, uint32_t(POINT_VARIANT_IMPLICIT_DX));
        }
        const bool phaseWork = (centered && params.c <= 64 && params.k <= 96)
            || (params.c >= 8 && params.k >= 16 && tiles * panels * 4 >= 128);
        if (params.sw == 2 && phaseWork && tiles * panels * 4 >= 64 && panels <= routes.limits.maxComputeWorkGroupCount[1])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), tiles * 4, panels, uint32_t(POINT_VARIANT_SCALAR_TILE));
        }
        // Without horizontal decimation, distribute successive 16-element slabs among three groups.
        if (params.sw == 1 && params.c >= 16 && params.c <= 64 && params.k >= 32 && params.k <= 128 && (centered || tiles * panels >= 32) && (params.count + 63) / 64 <= routes.limits.maxComputeWorkGroupCount[0])
        {
            constexpr uint32_t parts = 3;
            const size_t bytes = size_t(params.count) * parts * sizeof(float);
            if (bytes <= routes.limits.maxStorageBufferRange)
            {
                if (auto err = reservePartial(context, bytes, PartialPolicy::AllowEmpty); err != vkdnnSuccess)
                {
                    return err;
                }
                auto scratch = context->convolutionPartial;
                if (scratch && scratch->size >= bytes)
                {
                    vkdnnMemory_t io[] = { x, w, scratch };
                    auto err = dispatchBuffers(context, io, 3, convolutionScalarSpirv, &params, sizeof(params), tiles * 2, panels * parts, uint32_t(POINT_VARIANT_SCALAR_TILE));
                    if (err != vkdnnSuccess)
                    {
                        return err;
                    }
                    auto merge = params;
                    merge.fc = 0;
                    merge.mode = parts;
                    vkdnnMemory_t out[] = { scratch, scratch, y };
                    return dispatchBuffers(context, out, 3, convolutionPatchPanelSpirv, &merge, sizeof(merge), (params.count + 63) / 64, 1, uint32_t(PATCH_MERGE_PARTIALS));
                }
            }
        }
    }

    if (routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::Forward) && routes.pointScalar()
        && params.c >= 64 && params.k >= 64 && (params.h * params.w) % 4 == 0
        && params.aOffset % 4 == 0 && params.cOffset % 4 == 0 && x != y && w != y)
    {
        return dispatchPointPlane();
    }
    // Short vertical reductions can finish in one pass without a partial buffer.
    if (general && routes.vendor == DeviceVendor::Amd && params.op == uint32_t(ConvolutionOperation::Forward) && params.kh == 7 && params.kw == 1
        && params.sh == 1 && params.sw == 1 && params.dh == 1 && params.dw == 1
        && params.c >= 16 && params.c <= 32 && params.k >= 32 && params.h * params.w >= 1024 && x != y && w != y)
    {
        static constexpr uint32_t vertical32[] =
#include "vertical_patch_spv.inc"
            ;
        static constexpr uint32_t vertical64[] =
#include "vertical_patch_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary vertical[] = { vertical32, vertical64 };
        vkdnnMemory_t io[] = { x, w, y };
        return dispatchBuffers(context, io, 3, vertical, &params, sizeof(params), (params.h * params.w + 63) / 64, params.n * ((params.k + 31) / 32));
    }
    if ((general && params.op != uint32_t(ConvolutionOperation::BackwardData)) || implicit || routes.pointScalar())
    {
        auto result = convolutionScalarPanel(context, x, w, y, params, general);
        if (result != vkdnnErrorNotSupported) { return result; }
    }
    // Reverse the taps and transpose channels within each group. With
    // unit stride and same padding, dX then uses the forward patch sampler.
    if ((general && params.op == uint32_t(ConvolutionOperation::BackwardData)) || routes.groupInputPanel())
    {
        auto stage = params;
        stage.op = uint32_t(CONV_OP_DIRECT);
        std::swap(stage.aOffset, stage.bOffset);
        std::swap(stage.c, stage.k);
        if (general)
        {
            std::swap(stage.h, stage.oh);
            std::swap(stage.w, stage.ow);
            // Reverse the padding origin together with the taps.
            stage.ph = (stage.kh - 1) * stage.dh - params.ph;
            stage.pw = (stage.kw - 1) * stage.dw - params.pw;
        }
        const auto taps = params.kh * params.kw;
        stage.fc = stage.c / stage.groups;
        const uint64_t elements = uint64_t(stage.k) * stage.fc * taps;
        const uint32_t tiles = (stage.oh * stage.ow + 63) / 64;
        const uint32_t panels = stage.n * stage.groups * ((stage.k / stage.groups + 63) / 64);
        // Short input gradients have too few tiles to occupy the GPU.
        // Keep disjoint partials before the transposed filters in the same scratch buffer.
        uint32_t parts = general ? patchParts(tiles * panels, stage.fc * taps) : 4;
        // Keep the merge short once roughly two workgroups per SM are in flight.
        if (general && context->properties.vendorID == 0x10de && stage.fc * taps >= 768 && tiles * panels >= 48 && tiles * panels <= 80)
        {
            parts = (320 + tiles * panels - 1) / (tiles * panels);
        }
        const bool split = (general ? parts > 1 : tiles * panels < 128 && stage.fc >= 32) && uint64_t(panels) * parts <= routes.limits.maxComputeWorkGroupCount[1] && (params.count + 63) / 64 <= routes.limits.maxComputeWorkGroupCount[0]
            && (elements + uint64_t(params.count) * parts) * sizeof(float) <= routes.limits.maxStorageBufferRange;
        const uint32_t filterOffset = split ? params.count * parts : 0;
        const size_t bytes = (elements + filterOffset) * sizeof(float);
        if ((elements + 63) / 64 <= routes.limits.maxComputeWorkGroupCount[0] && bytes <= routes.limits.maxStorageBufferRange && (UINT32_MAX - std::max({ stage.aOffset, stage.bOffset, stage.cOffset })) / stage.n / std::max(stage.c, stage.k) / stage.h >= stage.w && UINT32_MAX - stage.bOffset >= elements)
        {
            if (auto error = reservePartial(context, bytes, PartialPolicy::AllowEmpty); error != vkdnnSuccess) { return error; }
            auto scratch = context->convolutionPartial;
            if (scratch && scratch->size >= bytes)
            {
                vkdnnMemory_t io[] = { x, x, scratch };
                auto transform = params;
                transform.cOffset = filterOffset;
                auto status = dispatchBuffers(context, io, 3, convolutionPatchPanelSpirv, &transform, sizeof(transform), uint32_t((elements + 63) / 64), 1, uint32_t(PATCH_TRANSPOSE_GROUP_FILTER));
                if (status != vkdnnSuccess) { return status; }
                stage.bOffset = filterOffset;
                stage.c = stage.fc * taps;
                stage.fc = stage.groups;
                vkdnnMemory_t back[] = { w, scratch, split ? scratch : y };
                if (!split) { return dispatchBuffers(context, back, 3, convolutionScalarSpirv, &stage, sizeof(stage), tiles, panels, general ? POINT_VARIANT_GENERAL_DX : POINT_VARIANT_PATCH_FORWARD); }
                stage.groups = parts;
                status = dispatchBuffers(context, back, 3, convolutionScalarSpirv, &stage, sizeof(stage), tiles, panels * parts, general ? POINT_VARIANT_GENERAL_SPLIT_DX : POINT_VARIANT_PATCH_SPLIT_FORWARD);
                if (status != vkdnnSuccess) { return status; }
                auto reduce = params;
                reduce.fc = 0;
                reduce.mode = parts;
                vkdnnMemory_t merge[] = { scratch, scratch, y };
                return dispatchBuffers(context, merge, 3, convolutionPatchPanelSpirv, &reduce, sizeof(reduce), (params.count + 63) / 64, 1, uint32_t(PATCH_MERGE_PARTIALS));
            }
        }
    }
    const bool amdGroupedStrideInput = context->properties.vendorID == 0x1002 && params.op == uint32_t(ConvolutionOperation::BackwardData) && params.sh == 2 && params.sw == 2 && routes.groupTile();
    if (routes.groupPanel() && !amdGroupedStrideInput)
    {
        auto result = convolutionPaddedPanel(context, x, w, y, params);
        if (result != vkdnnErrorNotSupported) { return result; }
    }
    const bool preferPhase = params.kh == 1 && params.k >= 192 && uint64_t(params.oh) * params.ow <= 256 && routes.strideTail();
    if (!preferPhase && routes.strideMatrix())
    {
        const uint32_t alignment = params.op == uint32_t(ConvolutionOperation::Forward) && params.kh == 3 ? 32 : 64;
        const bool pad = params.c % alignment || params.k % 64;
        auto status = pad ? convolutionPaddedPanel(context, x, w, y, params) : convolutionPatchPanel(context, x, w, y, params);
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    if (routes.strideTail())
    {
        const auto& limits = routes.limits;
        const uint64_t tiles = (uint64_t(params.oh) * params.ow + 63) / 64;
        const uint64_t groups = tiles * ((params.c + 31) / 32) * params.n * 4;
        const uint64_t gx = std::min<uint64_t>(groups, limits.maxComputeWorkGroupCount[0]);
        const uint64_t gy = (groups + gx - 1) / gx;
        if (gy <= limits.maxComputeWorkGroupCount[1] && gx * gy <= UINT32_MAX && x->size <= limits.maxStorageBufferRange && w->size <= limits.maxStorageBufferRange && y->size <= limits.maxStorageBufferRange)
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionDxStrideOrderedPhaseSpirv, &params, sizeof(params), uint32_t(gx), uint32_t(gy), params.kh);
        }
    }

    if (routes.depthwiseStride())
    {
        vkdnnMemory_t io[] = { x, w, y };
        if (params.op != uint32_t(ConvolutionOperation::BackwardFilter))
        {
            return dispatchBuffers(context, io, 3, depthwisePlaneSpirv, &params, sizeof(params), (params.oh * params.ow + 127) / 128, params.n * params.c, DEPTHWISE_PLANE_STRIDE);
        }
        return dispatchBuffers(context, io, 3, depthwisePlaneSpirv, &params, sizeof(params), 3, params.c, DEPTHWISE_PLANE_STRIDE);
    }
    if (routes.depthwisePlane())
    {
        vkdnnMemory_t buffers[] = { x, w, y };
        uint32_t gx = params.op == uint32_t(ConvolutionOperation::BackwardFilter) ? params.kh : ((params.w + 15) / 16) * ((params.h + 15) / 16);
        uint32_t gy = params.op == uint32_t(ConvolutionOperation::BackwardFilter) ? params.c : params.n * params.c;
        return dispatchBuffers(context, buffers, 3, depthwisePlaneSpirv, &params, sizeof(params), gx, gy, DEPTHWISE_PLANE_BASE);
    }
    if (routes.pointMatrix())
    {
        auto status = convolutionPointMatrix(context, x, w, y, params);
        if (status != vkdnnErrorNotSupported)
        {
            return status;
        }
    }
    if (routes.linePanel())
    {
        auto status = convolutionLinePanel(context, x, w, y, params);
        if (status != vkdnnErrorNotSupported)
        {
            return status;
        }
    }
    if (routes.rgbStride())
    {
        auto rgb = [&]() -> vkdnnError_t
        {
            const auto& limits = context->properties.limits;
            if (limits.maxComputeWorkGroupInvocations < 128 || limits.maxComputeWorkGroupSize[0] < 128 || limits.maxComputeSharedMemorySize < (1760 + 64 * 49 + 16 * 64) * sizeof(float) || ((params.ow + 15) / 16) * ((params.oh + 3) / 4) > limits.maxComputeWorkGroupCount[0] || (params.n + 3) * (params.k / 64) > limits.maxComputeWorkGroupCount[1])
            {
                return vkdnnErrorNotSupported;
            }
            const uint64_t image = uint64_t(params.n) * 3 * params.h * params.w, features = uint64_t(params.n) * params.k * params.oh * params.ow, weights = 147 * params.k;
            if ((params.op == uint32_t(ConvolutionOperation::BackwardData) ? weights : image) > UINT32_MAX - params.aOffset || (params.op == uint32_t(ConvolutionOperation::Forward) ? weights : features) > UINT32_MAX - params.bOffset || params.count > UINT32_MAX - params.cOffset)
            {
                return vkdnnErrorNotSupported;
            }
            static constexpr uint32_t code32[] =
#include "convolution_rgb_seven_spv.inc"
                ;
            static constexpr uint32_t code64[] =
#include "convolution_rgb_seven_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary code[] = { code32, code64 };
            if (params.op == uint32_t(ConvolutionOperation::BackwardFilter))
            {
                const uint32_t partitions = 224;
                const size_t bytes = size_t(params.count) * partitions * 4;
                if (bytes > limits.maxStorageBufferRange || params.count / 16 > limits.maxComputeWorkGroupCount[0] || partitions > limits.maxComputeWorkGroupCount[0]) return vkdnnErrorNotSupported;
                auto& scratch = context->convolutionPartial;
                if (auto error = reservePartial(context, bytes, PartialPolicy::TryNext); error != vkdnnSuccess) { return error; }

                auto p = params;
                p.groups = partitions;
                vkdnnMemory_t buffers[] = { x, w, scratch };
                auto status = dispatchBuffers(context, buffers, 3, code, &p, sizeof(p), partitions, 3 * (params.k / 64), RGB_SEVEN_PARTIAL);
                if (status != vkdnnSuccess)
                {
                    return status;
                }
                vkdnnMemory_t reduce[] = { scratch, w, y };
                return dispatchBuffers(context, reduce, 3, code, &p, sizeof(p), params.count / 16, 1, RGB_SEVEN_REDUCE);
            }
            vkdnnMemory_t io[] = { x, w, y };
            uint32_t direction = RGB_SEVEN_FORWARD;
            if (params.op == uint32_t(ConvolutionOperation::BackwardData)) { direction = RGB_SEVEN_DX; }
            if (params.op == uint32_t(ConvolutionOperation::BackwardFilter)) { direction = RGB_SEVEN_PARTIAL; }
            return dispatchBuffers(context, io, 3, code, &params, sizeof(params), ((params.ow + 15) / 16) * (params.op == uint32_t(ConvolutionOperation::Forward) ? (params.oh + 3) / 4 : (params.oh + 7) / 8), params.op == uint32_t(ConvolutionOperation::Forward) ? params.n * (params.k / 64) : params.n, direction);
        };
        auto status = rgb();
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    if (routes.rgbCrop())
    {
        const auto& limits = context->properties.limits;
        const uint64_t area = uint64_t(params.oh) * params.ow;
        const uint64_t tiles = (area + 127) / 128;
        const uint64_t panels = uint64_t(params.n) * (params.k / 16);
        if (tiles <= limits.maxComputeWorkGroupCount[0] && panels <= limits.maxComputeWorkGroupCount[1] && limits.maxComputeWorkGroupInvocations >= 128 && limits.maxComputeWorkGroupSize[0] >= 128 && uint64_t(params.h) * params.w <= (UINT32_MAX - params.aOffset) / 3 / params.n && params.k <= (UINT32_MAX - params.bOffset) / 48 && params.count <= UINT32_MAX - params.cOffset)
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionCropRgbSpirv, &params, sizeof(params), uint32_t(tiles), uint32_t(panels));
        }
    }
    if (routes.patchThree() || routes.patchFive() || routes.patchDisjoint())
    {
        auto status = convolutionPatchPanel(context, x, w, y, params);
        if (status != vkdnnErrorNotSupported)
        {
            return status;
        }
    }
    if (routes.patchVector())
    {
        const auto& limits = context->properties.limits;
        const uint64_t area = uint64_t(params.oh) * params.ow, tiles = (area + 63) / 64;
        const uint64_t panels = uint64_t(params.n) * (params.op == uint32_t(ConvolutionOperation::Forward) ? params.k / 32 : params.c);
        const uint32_t imageOffset = params.op == uint32_t(ConvolutionOperation::Forward) ? params.aOffset : params.cOffset;
        const uint32_t weightOffset = params.op == uint32_t(ConvolutionOperation::Forward) ? params.bOffset : params.aOffset;
        const uint32_t outputOffset = params.op == uint32_t(ConvolutionOperation::Forward) ? params.cOffset : params.bOffset;
        if (area <= (UINT32_MAX - imageOffset) / 16 / params.c / params.n && area <= (UINT32_MAX - outputOffset) / params.k / params.n && params.k <= (UINT32_MAX - weightOffset) / 16 / params.c && area % 4 == 0 && tiles <= limits.maxComputeWorkGroupCount[0] && panels <= limits.maxComputeWorkGroupCount[1])
        {
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionPatchSmallSpirv, &params, sizeof(params), uint32_t(tiles), uint32_t(panels), params.op == uint32_t(ConvolutionOperation::Forward) ? PATCH_SMALL_FORWARD : PATCH_SMALL_BACKWARD);
        }
    }
    if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && (params.nan == uint32_t(CONV_ALGO_DIRECT) || params.nan == uint32_t(CONV_ALGO_GATHER)) && params.alpha != 0 && params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION && params.c == params.fc && params.c <= 8 && params.kw == 4 && params.kh == 4 && params.sh == 4 && params.sw == 4 && params.ph == 0 && params.pw == 0 && params.dh == 1 && params.dw == 1 && params.h == uint64_t(params.oh) * 4 && params.w == uint64_t(params.ow) * 4 && params.aOffset % 4 == 0 && params.k % 32 == 0 && context->preserveFloat32)
    {
        const auto& limits = context->properties.limits;
        const uint64_t area = uint64_t(params.oh) * params.ow;
        const uint64_t grid = uint64_t(params.c) * (params.k / 32);
        constexpr uint64_t perPlane = 16;
        const uint64_t total = perPlane * params.n;
        if (area >= 256 && area % 16 == 0 && grid <= limits.maxComputeWorkGroupCount[0] && total <= limits.maxComputeWorkGroupCount[1] && params.count / 64 <= limits.maxComputeWorkGroupCount[0] && total * params.count <= limits.maxStorageBufferRange / sizeof(float) && area <= (UINT32_MAX - params.aOffset) / 16 / params.c / params.n && area <= (UINT32_MAX - params.bOffset) / params.k / params.n && params.count <= UINT32_MAX - params.cOffset)
        {
            size_t bytes = size_t(total) * params.count * sizeof(float);
            auto& scratch = context->convolutionPartial;
            if (auto error = reservePartial(context, bytes, PartialPolicy::AllowEmpty); error != vkdnnSuccess) { return error; }
            if (scratch)
            {
                auto stage = params;
                stage.groups = uint32_t(perPlane);
                vkdnnMemory_t io[] = { x, w, scratch };
                auto status = dispatchBuffers(context, io, 3, convolutionDwPatchSmallSpirv, &stage, sizeof(stage), uint32_t(grid), uint32_t(total));
                if (status != vkdnnSuccess) { return status; }
                stage.groups = uint32_t(total);
                vkdnnMemory_t merge[] = { scratch, w, y, w };
                return dispatchBuffers(context, merge, 4, convolutionSpatialPanelSpirv, &stage, sizeof(stage), params.count / 64, 1, uint32_t(SPATIAL_PATH_MERGE));
            }
        }
    }
    if (params.op <= uint32_t(ConvolutionOperation::BackwardFilter) && params.alpha != 0 && params.kh == params.kw)
    {
        // Keep the spatial panel available for small channels and memory pressure.
        const bool direct = params.op == uint32_t(ConvolutionOperation::Forward) ? params.nan <= uint32_t(CONV_ALGO_FORWARD_LOCAL) : (params.nan == uint32_t(CONV_ALGO_DIRECT) || params.nan == uint32_t(CONV_ALGO_GATHER));
        if (direct && params.dh > 1 && params.dw > 1 && params.ph == params.dh && params.pw == params.dw && params.c >= 64 && params.k >= 64 && x != y && w != y)
        {
            auto wide = params.op == uint32_t(ConvolutionOperation::BackwardFilter) ? wideFilter(context, x, w, y, params, false) : wideImage(context, x, w, y, params, false);
            if (wide != vkdnnErrorNotSupported && wide != vkdnnErrorMemoryAllocation)
            {
                return wide;
            }
        }
        if (direct && params.sh == 2 && params.sw == 2)
        {
            auto paired = stridePair(context, x, w, y, params);
            if (paired != vkdnnErrorNotSupported && paired != vkdnnErrorMemoryAllocation)
            {
                return paired;
            }
        }
        auto status = convolutionSpatialPanel(context, x, w, y, params);
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    if (params.op <= uint32_t(ConvolutionOperation::BackwardData) && params.nan == CONV_ALGO_POINT_BATCH)
    {
        uint32_t groupsX, groupsY;
        if (!pointBatchGrid(context, params, groupsX, groupsY)) { return vkdnnErrorNotSupported; }
        if (params.alpha == 0)
        {
            auto fallback = params;
            fallback.nan = uint32_t(params.op == uint32_t(ConvolutionOperation::BackwardData) ? VKDNN_CONVOLUTION_BWD_DATA_ALGO_GATHER : 0);
            return convolutionCandidate(context, x, w, y, fallback, 1, 0);
        }
        const bool dx = params.op == uint32_t(ConvolutionOperation::BackwardData);
        PointBatchParams p{ params.h * params.w, dx ? params.k : params.c, dx ? params.c : params.k, params.n, uint32_t(dx),
            params.aOffset, params.bOffset, params.cOffset, params.alpha, params.beta };
        vkdnnMemory_t buffers[] = { x, w, y };
        if (dx)
        {
            std::swap(buffers[0], buffers[1]);
            std::swap(p.srcOffset, p.weightOffset);
        }
        // Combine two output panels only when enough spatial tiles remain to fill the device.
        if (!dx && context->properties.vendorID == 0x10DE && context->properties.limits.maxComputeSharedMemorySize >= 12288
            && p.outputs > 32 && p.outputs <= 64 && p.channels >= 128 && uint64_t(groupsX) * p.batches >= 256)
        {
            return dispatchBuffers(context, buffers, 3, convolutionPointWideSpirv, &p, sizeof(p), groupsX, p.batches);
        }
        return dispatchBuffers(context, buffers, 3, convolutionPointBatchSpirv, &p, sizeof(p), groupsX, groupsY);
    }
    if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.nan == CONV_ALGO_POINT_BATCH_FILTER)
    {
        if (params.alpha == 0)
        {
            auto fallback = params;
            fallback.nan = CONV_ALGO_GATHER;
            return convolutionCandidate(context, x, w, y, fallback, 1, 0);
        }
        return convolutionPointBatchFilter(context, x, w, y, params);
    }
    if (params.op <= uint32_t(ConvolutionOperation::BackwardData) && params.nan == CONV_ALGO_POINT_PANEL)
    {
        if (!pointPanelGeometry(params)) { return vkdnnErrorNotSupported; }
        if (params.alpha == 0)
        {
            auto fallback = params;
            fallback.nan = uint32_t(params.op == uint32_t(ConvolutionOperation::BackwardData) ? VKDNN_CONVOLUTION_BWD_DATA_ALGO_GATHER : 0);
            return convolutionCandidate(context, x, w, y, fallback, 1, 0);
        }
        uint32_t groupsX, groupsY;
        if (!pointPanelGrid(context, params, groupsX, groupsY)) { return vkdnnErrorNotSupported; }
        const bool dx = params.op == uint32_t(ConvolutionOperation::BackwardData);
        const uint32_t area = params.h * params.w;
        const uint32_t reduction = dx ? params.k : params.c, outputs = dx ? params.c : params.k;
        struct
        {
            uint32_t area, channels, outputs, batches, transposeWeights, totalChannels, srcOffset, weightOffset, dstOffset;
            float alpha, beta;
        } panel{ uint32_t(area), reduction, outputs, params.n, uint32_t(dx), reduction, params.aOffset, params.bOffset, params.cOffset, params.alpha, params.beta };
        vkdnnMemory_t buffers[] = { x, w, y };
        if (dx)
        {
            std::swap(buffers[0], buffers[1]);
            std::swap(panel.srcOffset, panel.weightOffset);
        }
        if (dx && reduction > 128)
        {
            panel.channels = 128;
        }
        // Transposed dX tile. It keeps a 16-channel weight panel and a 64-position
        // dY panel in shared memory, so each weight element is reused across four
        // contiguous output positions. Keep the original panel for tiny reductions
        // where its lower launch overhead wins.
        if (dx && area >= 256 && params.k >= 32 && params.c >= 16
            && params.k <= UINT32_MAX - 31 && params.c <= UINT32_MAX - 31
            && context->properties.limits.maxComputeWorkGroupInvocations >= 256
            && context->properties.limits.maxComputeWorkGroupSize[0] >= 256)
        {
            const uint32_t gx = (area + 63) / 64;
            const uint32_t gy = ((params.c + 31) / 32) * params.n;
            if (gx <= context->properties.limits.maxComputeWorkGroupCount[0]
                && gy <= context->properties.limits.maxComputeWorkGroupCount[1])
            {
                struct DxPanel
                {
                    uint32_t area, channels, outputs, batches, srcOffset, weightOffset, dstOffset;
                    float alpha, beta;
                } d{ area, params.c, params.k, params.n, params.aOffset, params.bOffset, params.cOffset, params.alpha, params.beta };
                vkdnnMemory_t dxBuffers[] = { x, w, y };
                return dispatchBuffers(context, dxBuffers, 3, convolutionPointDxTransposeSpirv,
                    &d, sizeof(d), gx, gy);
            }
        }
        return dispatchBuffers(context, buffers, 3, convolutionPointPanelSpirv,
            &panel, sizeof(panel), groupsX, groupsY, panel.channels);
    }
    auto chooseImplementation = [&](int variants = 2, bool outputParityMatters = false, uint32_t inputFlags = 0)
    {
        // Trial scratch starts at zero; preserve the caller's scalar/paired choice.
        const bool oddOutput = outputParityMatters && params.cOffset % 2 != 0;
        // Winograd filter transforms and reductions are independent of beta.
        // Share their measured implementation across overwrite and accumulation.
        const bool filterTransform = params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.nan == uint32_t(CONV_ALGO_WINOGRAD);
        const uint32_t flags = uint32_t(!filterTransform && params.beta != 0) | (uint32_t(oddOutput) << 1) | inputFlags;
        // Bound tuning work for large image batches; all variants retain three timed samples.
        const bool longReduction = params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.nan == uint32_t(CONV_ALGO_WINOGRAD) && uint64_t(params.n) * params.oh * params.ow >= 65536 && params.c >= 32 && params.k >= 32;
        const int repetitions = longReduction ? 2 : 32;
        // Find uses candidate 1 for DIRECT/GATHER. Reuse its measurements when
        // the caller executes the corresponding public algorithm.
        uint32_t route = params.nan;
        if (params.op == uint32_t(ConvolutionOperation::Forward) && route == CONV_ALGO_DIRECT) { route = CONV_ALGO_FORWARD_LOCAL; }
        const uint32_t measuredKind = params.op == uint32_t(ConvolutionOperation::Forward) ? MEASURED_CONVOLUTION_FORWARD : (params.op == uint32_t(ConvolutionOperation::BackwardData) ? MEASURED_CONVOLUTION_BACKWARD_DATA : MEASURED_CONVOLUTION_BACKWARD_FILTER);
        ConvolutionCandidates routes;
        for (uint32_t i = 0; i < variants; ++i) { routes.add(i); }
        return measuredConvolution(context, { measuredKind, params.n, params.c, params.h, params.w, params.k, route, splits, flags, params.ph, params.pw, params.kh, params.sh, params.sw, params.kw, params.dh, params.dw, params.groups, params.mode, uint32_t(variants) }, y, params.cOffset, size_t(params.count) * 4, params.beta != 0, routes, [&](const ConvolutionPlan& specialized, vkdnnMemory_t out, size_t offset)
            {
                auto p = params;
                p.cOffset = uint32_t(offset);
                const auto base = ConvolutionPlan{ route, splits };
                return convolutionCandidate(context, x, w, out, p, base, int(specialized.algorithm), oddOutput, allowTuning);
            },
            repetitions, allowTuning, allowTuning ? -1 : 1, true, allowTuning);
    };
    vkdnnMemory_t buffers[] = { x, w, y };
    bool fullFive = params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION && params.kh == 5 && params.kw == 5 && params.ph == 4 && params.pw == 4 && params.sh == 1 && params.sw == 1 && params.dh == 1 && params.dw == 1 && params.alpha != 0;
    if (params.op == uint32_t(ConvolutionOperation::BackwardData) && (params.nan == uint32_t(CONV_ALGO_DIRECT) || params.nan == uint32_t(CONV_ALGO_GATHER)) && params.alpha != 0 && params.groups == 1 && params.k == 1 && params.kh == 1 && params.kw == 1 && params.ph == 0 && params.pw == 0 && params.sh == 1 && params.sw == 1 && params.h * params.w % 256 == 0)
    {
        auto stage = params;
        stage.op = uint32_t(CONV_OP_IMPLICIT_DX);
        uint32_t groups = params.count / 256, limit = context->properties.limits.maxComputeWorkGroupCount[0];
        if ((groups - 1) / limit < context->properties.limits.maxComputeWorkGroupCount[1])
        {
            vkdnnMemory_t dxBuffers[] = { x, w, y, y };
            return dispatchBuffers(context, dxBuffers, 4, convolutionImplicitBackwardSpirv, &stage, sizeof(stage), std::min(limit, groups), (groups - 1) / limit + 1);
        }
    }
    if (params.op == uint32_t(ConvolutionOperation::BackwardData) && (params.nan == uint32_t(CONV_ALGO_DIRECT) || params.nan == uint32_t(CONV_ALGO_GATHER)) && params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION && ((params.c == 3 && (params.kh == 3 || params.kh == 5)) || (params.c == 1 && params.kh == 3 && params.k >= 32)) && params.kw == params.kh && params.ph == params.kh / 2 && params.pw == params.ph && params.sh == 1 && params.sw == 1 && params.dh == 1 && params.dw == 1 && params.alpha != 0 && params.w % 4 == 0 && uint64_t(params.w) * params.h % 64 == 0)
    {
        // Eight channel slices reduce four adjacent pixels per lane and all three input planes.
        if (context->preserveFloat32 && (routes.vendor == DeviceVendor::Nvidia || routes.vendor == DeviceVendor::Amd) && params.k >= 32 && params.k <= 128 && context->properties.limits.maxComputeWorkGroupInvocations >= 128 && context->properties.limits.maxComputeWorkGroupSize[0] >= 128)
        {
            const uint32_t outputsPerGroup = 16 * 4 * params.c;
            uint32_t tiles = params.count / outputsPerGroup, limit = context->properties.limits.maxComputeWorkGroupCount[0];
            if (tiles && (tiles - 1) / limit < context->properties.limits.maxComputeWorkGroupCount[1])
            {
                vkdnnMemory_t buffers[] = { x, w, y };
                return dispatchBuffers(context, buffers, 3, convolutionDxRgbWindowSpirv, &params, sizeof(params), std::min(limit, tiles), (tiles - 1) / limit + 1, params.kh, nullptr, params.c);
            }
        }
    }
    if (params.op == uint32_t(ConvolutionOperation::BackwardData) && (params.nan == uint32_t(CONV_ALGO_DIRECT) || params.nan == uint32_t(CONV_ALGO_GATHER)) && params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION && params.c == 3 && params.kh == 5 && params.kw == 5 && params.ph == 2 && params.pw == 2 && params.sh == 1 && params.sw == 1 && params.dh == 1 && params.dw == 1 && params.alpha != 0 && params.w % 32 == 0 && params.h % 8 == 0)
    {
        if (implementation < 0) { return chooseImplementation(4); }
        if (implementation >= 2)
        {
            auto stage = params;
            const bool paired = implementation == 3;
            stage.op = paired ? CONV_OP_DX_PAIRED : CONV_OP_DX_RGB_WINDOW;
            uint32_t groups = params.count / (paired ? 48 : 24), limit = context->properties.limits.maxComputeWorkGroupCount[0];
            if ((groups - 1) / limit >= context->properties.limits.maxComputeWorkGroupCount[1]) { return vkdnnErrorNotSupported; }
            vkdnnMemory_t dxBuffers[] = { x, w, y, y };
            return dispatchBuffers(context, dxBuffers, 4, convolutionImplicitBackwardSpirv, &stage, sizeof(stage), std::min(limit, groups), (groups - 1) / limit + 1);
        }
    }
    if (params.op == uint32_t(ConvolutionOperation::BackwardData) && params.n > 1 && params.alpha != 0 && params.groups == 1 && params.kh == 1 && params.kw == 1 && params.sh == 1 && params.sw == 1 && params.ph == 0 && params.pw == 0 && params.c >= 32 && params.k >= 32 && params.h == params.oh && params.w == params.ow && (params.nan == uint32_t(CONV_ALGO_DIRECT) || params.nan == uint32_t(CONV_ALGO_GATHER)))
    {
        uint32_t area = params.h * params.w;
        GemmParams g{ area, params.c, params.k, area, params.c, area, 0, 1, params.bOffset, params.aOffset, params.cOffset, params.alpha, params.beta, area * params.k, 0, area * params.c, params.n };
        if (uint64_t((params.c + 15) / 16) * params.n <= context->properties.limits.maxComputeWorkGroupCount[1] && (area + 15) / 16 <= context->properties.limits.maxComputeWorkGroupCount[0])
        {
            auto status = gemmBuffers(context, w, x, y, g);
            if (status != vkdnnErrorNotSupported) { return status; }
        }
    }
    if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && (params.nan == uint32_t(CONV_ALGO_DIRECT) || params.nan == uint32_t(CONV_ALGO_GATHER)) && params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION && params.alpha != 0
        && params.kh == params.sh && params.kw == params.sw && params.ph == 0 && params.pw == 0 && params.dh == 1 && params.dw == 1)
    {
        uint64_t columns = uint64_t(params.fc) * params.kh * params.kw;
        uint64_t tiles = ((columns + 15) / 16) * ((uint64_t(params.k) + 15) / 16);
        if (tiles <= context->properties.limits.maxComputeWorkGroupCount[0])
        {
            if (implementation < 0) { return chooseImplementation(); }
            if (implementation == 1)
            {
                auto tiled = params;
                tiled.op = uint32_t(CONV_OP_TILED_INPUT);
                return dispatchBuffers(context, buffers, 3, convolutionTileSpirv, &tiled, sizeof(tiled), uint32_t(tiles), 1);
            }
        }
    }
    // A stride-two RGB input has four disjoint parity classes. One lane
    // gathers all three channel gradients for a single pixel without atomics.
    if (params.op == uint32_t(ConvolutionOperation::BackwardData) && params.groups > 1 && params.mode == VKDNN_CROSS_CORRELATION && params.alpha != 0
        && params.kh == 3 && params.kw == 3 && params.sh == 2 && params.sw == 2
        && params.ph == 1 && params.pw == 1 && params.dh == 1 && params.dw == 1
        && context->properties.vendorID == 0x1002 && !std::getenv("VKDNN_EXPERIMENT_SKIP_GROUPED_DX") && params.fc > 0 && params.c % params.fc == 0
        && params.k % params.groups == 0)
    {
        uint64_t gridX = uint64_t(params.n) * ((uint64_t(params.h) * params.w + 63) / 64);
        // Each group owns its partial four-channel tile.
        const uint64_t gridY = uint64_t(params.groups) * ((uint64_t(params.fc) + 3) / 4);
        if (gridX <= context->properties.limits.maxComputeWorkGroupCount[0]
            && gridY <= context->properties.limits.maxComputeWorkGroupCount[1])
        {
            return dispatchBuffers(context, buffers, 3, convolutionDxStride2GroupedSpirv,
                &params, sizeof(params), uint32_t(gridX), uint32_t(gridY));
        }
    }
    if (params.op == uint32_t(ConvolutionOperation::BackwardData) && (params.nan == uint32_t(CONV_ALGO_DIRECT) || params.nan == uint32_t(CONV_ALGO_GATHER)) && params.alpha != 0 && params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION
        && params.kh == params.kw && (params.kh == 4 || params.kh == 7) && params.sh == 2 && params.sw == 2 && params.dh == 1 && params.dw == 1 && params.ph == params.pw && params.ph == 3
        && params.c == 3 && params.fc == 3 && params.k % 8 == 0 && params.h % 2 == 0 && params.w % 2 == 0
        && context->preserveFloat32)
    {
        const auto& limits = context->properties.limits;
        const uint64_t area = uint64_t(params.oh) * params.ow;
        // Pair both output phases so all twelve RGB components share the input reads.
        if (params.kh == 4 && params.aOffset % 4 == 0 && params.k >= 64 && params.oh == params.h / 2 + 2 && params.ow == params.w / 2 + 2)
        {
            const uint64_t tiles = (uint64_t((params.h / 2 + 2) / 2) * (params.w / 2 + 1) + 31) / 32;
            if (limits.maxComputeWorkGroupSize[0] >= 128 && limits.maxComputeWorkGroupInvocations >= 128 && limits.maxComputeSharedMemorySize >= 9216 && tiles * params.n <= limits.maxComputeWorkGroupCount[0] && params.k <= (UINT32_MAX - params.aOffset) / 48 && area <= (UINT32_MAX - params.bOffset) / params.k / params.n && params.count <= UINT32_MAX - params.cOffset)
            {
                return dispatchBuffers(context, buffers, 3, convolutionDxCropRgbSpirv, &params, sizeof(params), uint32_t(tiles * params.n), 1);
            }
        }
        const uint64_t grid = ((uint64_t(params.h / 2) * (params.w / 2) + 31) / 32) * 4 * params.n;
        if (grid && grid <= limits.maxComputeWorkGroupCount[0] && limits.maxComputeWorkGroupSize[0] >= 32 && limits.maxComputeWorkGroupInvocations >= 32
            && params.k <= (UINT32_MAX - params.aOffset) / 147 && area <= (UINT32_MAX - params.bOffset) / params.k / params.n && params.count <= UINT32_MAX - params.cOffset)
        {
            return dispatchBuffers(context, buffers, 3, convolutionDxStrideRgbSpirv, &params, sizeof(params), uint32_t(grid), 1, params.kh);
        }
    }
    if (params.op == uint32_t(ConvolutionOperation::BackwardData) && (params.nan == uint32_t(CONV_ALGO_DIRECT) || params.nan == uint32_t(CONV_ALGO_GATHER)) && params.alpha != 0 && params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION
        && params.kh == 3 && params.kw == 3 && params.sh == 2 && params.sw == 2 && params.dh == 1 && params.dw == 1 && params.ph == 1 && params.pw == 1
        && params.c == 3 && params.fc == 3 && params.k % 8 == 0 && params.h == uint64_t(params.oh) * 2 && params.w == uint64_t(params.ow) * 2
        && uint64_t(params.oh) * params.ow % 32 == 0 && context->preserveFloat32)
    {
        const auto& limits = context->properties.limits;
        const uint64_t area = uint64_t(params.oh) * params.ow;
        const uint64_t grid = params.count / 3 / 32;
        if (grid && grid <= limits.maxComputeWorkGroupCount[0] && limits.maxComputeWorkGroupSize[0] >= 32 && limits.maxComputeWorkGroupInvocations >= 32
            && params.k <= (UINT32_MAX - params.aOffset) / 27 && area <= (UINT32_MAX - params.bOffset) / params.k / params.n && params.count <= UINT32_MAX - params.cOffset)
        {
            return dispatchBuffers(context, buffers, 3, convolutionDxStrideRgbSpirv, &params, sizeof(params), uint32_t(grid), 1);
        }
    }
    if (params.op == uint32_t(ConvolutionOperation::BackwardData) && (params.nan == uint32_t(CONV_ALGO_DIRECT) || params.nan == uint32_t(CONV_ALGO_GATHER)) && params.alpha != 0 && params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION && params.kh == 3 && params.kw == 3 && params.ph == 1 && params.pw == 1 && params.sh == 2 && params.sw == 2 && params.dh == 1 && params.dw == 1 && params.h == params.oh * 2 && params.w == params.ow * 2 && params.c % 16 == 0 && params.k % 16 == 0 && params.oh * params.ow % 16 == 0)
    {
        const auto& limits = context->properties.limits;
        const uint64_t area = uint64_t(params.oh) * params.ow;
        // Split spatial tiles when the full phase grid leaves too few workgroups.
        const uint64_t fullGroups = uint64_t(params.count) / 2048;
        const bool compactPhase = fullGroups >= 128 && fullGroups <= 352;
        const uint64_t phaseGroups = compactPhase ? fullGroups * 2 : fullGroups;
        const uint32_t limit = limits.maxComputeWorkGroupCount[0];
        const uint64_t phaseX = std::min<uint64_t>(phaseGroups, limit);
        uint64_t phaseY = 0;
        if (phaseX) { phaseY = (phaseGroups - 1) / phaseX + 1; }
        // Short reductions can also amortize packing when the phase grid fills the device.
        const bool shortPacked = params.k % 64 == 0 && params.count / 1024 >= 256 && params.count / 1024 <= limit
            && limits.maxComputeSharedMemorySize >= 16384 && context->properties.vendorID == 0x10de;
        const bool phaseEligible = params.ow % 2 == 0 && area % 64 == 0 && params.c % 32 == 0 && (params.k >= 128 || shortPacked) && phaseX && phaseY <= limits.maxComputeWorkGroupCount[1]
            && phaseX * phaseY <= UINT32_MAX && context->preserveFloat32 && limits.maxComputeSharedMemorySize >= 12288
            && limits.maxComputeWorkGroupSize[0] >= 128 && limits.maxComputeWorkGroupInvocations >= 128
            && uint64_t(params.h) == uint64_t(params.oh) * 2 && uint64_t(params.w) == uint64_t(params.ow) * 2
            && (uint64_t(UINT32_MAX) + 1 - params.aOffset) / params.c / 9 >= params.k
            && (uint64_t(UINT32_MAX) + 1 - params.bOffset) / params.n / params.k >= area
            && uint64_t(params.cOffset) + params.count <= uint64_t(UINT32_MAX) + 1
            && x->size <= limits.maxStorageBufferRange && w->size <= limits.maxStorageBufferRange && y->size <= limits.maxStorageBufferRange;
        if (phaseEligible)
        {
            if (implementation < 0) { return chooseImplementation(2, true, uint32_t(context->asynchronous) << 2); }
            if (implementation == 1)
            {
                auto stage = params;
                // Repack on every call. Bound temporary storage to twice the output size and preserve the direct fallback.
                const uint64_t pairs = uint64_t(params.c) * params.k;
                const uint64_t packedBytes = pairs * 9 * sizeof(float);
                const uint32_t packedGroups = params.count / 1024;
                if (params.k % 64 == 0 && packedGroups >= 256 && packedGroups <= limit && pairs / 128 <= limit
                    && packedBytes <= uint64_t(params.count) * 2 * sizeof(float) && packedBytes <= limits.maxStorageBufferRange && limits.maxComputeSharedMemorySize >= 16384)
                {
                    vkdnnMemory_t scratch = nullptr;
                    auto status = packStrideWeights(context, x, w, params, params.aOffset, scratch);
                    if (status != vkdnnSuccess)
                    {
                        return status;
                    }
                    if (scratch)
                    {
                        vkdnnMemory_t packed[] = { scratch, w, y };
                        stage.op = uint32_t(CONV_OP_FUSED_TAIL);
                        stage.aOffset = 0;
                        return dispatchBuffers(context, packed, 3, convolutionDxStridePackedPhaseSpirv, &stage, sizeof(stage), packedGroups, 1);
                    }
                }
                stage.op = uint32_t(CONV_OP_FUSED_WIDE);
                if (compactPhase) { return dispatchBuffers(context, buffers, 3, convolutionDxStrideCompactPhaseSpirv, &stage, sizeof(stage), uint32_t(phaseX), uint32_t(phaseY)); }
                return dispatchBuffers(context, buffers, 3, convolutionDxStrideOrderedPhaseSpirv, &stage, sizeof(stage), uint32_t(phaseX), uint32_t(phaseY));
            }
        }
        auto stage = params;
        stage.op = CONV_OP_DX_STRIDE2;
        uint32_t groups = params.count / 256;
        if (params.oh * params.ow % 32 == 0 && params.k >= 128)
        {
            stage.op = uint32_t(CONV_OP_DW_PACKED);
            groups /= 2;
        }
        vkdnnMemory_t dxBuffers[] = { x, w, y, y };
        if ((groups - 1) / limit < context->properties.limits.maxComputeWorkGroupCount[1]) { return dispatchBuffers(context, dxBuffers, 4, convolutionImplicitBackwardSpirv, &stage, sizeof(stage), std::min(limit, groups), (groups - 1) / limit + 1); }
    }
    bool sameFive = params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION && params.kh == 5 && params.kw == 5 && params.ph == 2 && params.pw == 2 && params.sh == 1 && params.sw == 1 && params.dh == 1 && params.dw == 1 && params.alpha != 0;
    bool strideTwoFive = params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION && params.kh == 5 && params.kw == 5 && params.ph == 2 && params.pw == 2 && params.sh == 2 && params.sw == 2 && params.dh == 1 && params.dw == 1 && params.alpha != 0;
    if ((sameFive || strideTwoFive) && !(sameFive && params.k == 1 && params.w % 4 == 0) && params.op == uint32_t(ConvolutionOperation::BackwardData) && (params.nan == uint32_t(CONV_ALGO_DIRECT) || params.nan == uint32_t(CONV_ALGO_GATHER)))
    {
        bool fourSlices = strideTwoFive && params.c == 3 && params.k >= 32 && params.k <= 128
            && params.w % 32 == 0 && params.h % 2 == 0 && params.ow == params.w / 2 && params.oh == params.h / 2;
        uint64_t fourSliceGroups = uint64_t(params.n) * params.c * (params.ow / 16) * params.oh;
        if (fourSlices && fourSliceGroups <= context->properties.limits.maxComputeWorkGroupCount[0])
        {
            if (implementation < 0) { return chooseImplementation(3); }
            if (implementation == 2) { return dispatchBuffers(context, buffers, 3, convolutionDxSplitChannelsSpirv, &params, sizeof(params), uint32_t(fourSliceGroups), 1); }
        }
        uint64_t groups = uint64_t(params.n) * ((params.c + 3) / 4) * ((params.w + 31) / 32) * ((params.h + 7) / 8);
        bool splitChannels = false;
        if (strideTwoFive)
        {
            splitChannels = params.k >= 32 && params.ow % 32 == 0;
            groups = uint64_t(params.n) * params.c * ((params.ow + 31) / 32) * (splitChannels ? params.oh : (params.oh + 1) / 2);
        }
        uint32_t limit = context->properties.limits.maxComputeWorkGroupCount[0];
        uint64_t rows = (groups - 1) / limit + 1;
        if (rows <= context->properties.limits.maxComputeWorkGroupCount[1])
        {
            if (implementation < 0) { return chooseImplementation(); }
            if (implementation == 1) { return dispatchBuffers(context, buffers, 3, convolutionDirectTiledSpirv, &params, sizeof(params), uint32_t(std::min<uint64_t>(groups, limit)), uint32_t(rows), uint32_t(splitChannels)); }
        }
    }
    if (params.op == uint32_t(ConvolutionOperation::Forward) && params.nan <= uint32_t(CONV_ALGO_FORWARD_LOCAL) && params.kh == 5 && params.kw == 5 && ((params.ph == 2 && params.pw == 2) || (params.ph == 0 && params.pw == 0)) && params.sh == 1 && params.sw == 1 && params.dh == 1 && params.dw == 1 && params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION && params.alpha != 0)
    {
        uint64_t tiles = uint64_t(params.n) * ((params.k + 15) / 16) * ((params.ow + 31) / 32) * ((params.oh + 1) / 2);
        uint32_t limit = context->properties.limits.maxComputeWorkGroupCount[0];
        uint64_t rows = (tiles - 1) / limit + 1;
        if (rows <= context->properties.limits.maxComputeWorkGroupCount[1])
        {
            if (implementation < 0) { return chooseImplementation(); }
            if (implementation == 1) { return dispatchBuffers(context, buffers, 3, convolutionDirectTiledSpirv, &params, sizeof(params), uint32_t(std::min<uint64_t>(tiles, limit)), uint32_t(rows)); }
        }
    }
    uint64_t fiveGroups = uint64_t(params.n) * params.k * params.oh * ((uint64_t(params.ow) + 15) / 16);
    if (fullFive && params.op == uint32_t(ConvolutionOperation::Forward) && params.nan == uint32_t(CONV_ALGO_DIRECT) && fiveGroups <= context->properties.limits.maxComputeWorkGroupCount[0])
    {
        if (implementation < 0) { return chooseImplementation(); }
        if (implementation == 1) { return dispatchBuffers(context, buffers, 3, convolutionDirectTiledSpirv, &params, sizeof(params), uint32_t(fiveGroups), 1); }
    }
    if (params.op == uint32_t(ConvolutionOperation::BackwardData) && (params.nan == uint32_t(CONV_ALGO_DIRECT) || params.nan == uint32_t(CONV_ALGO_GATHER)) && params.k == 1 && params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION
        && params.kh == 5 && params.kw == 5 && ((params.ph == 4 && params.pw == 4) || (params.ph == 2 && params.pw == 2)) && params.sh == 1 && params.sw == 1 && params.dh == 1 && params.dw == 1
        && params.w % 4 == 0 && params.alpha != 0 && (uint64_t(params.count) + 63) / 64 <= context->properties.limits.maxComputeWorkGroupCount[0])
    {
        if (implementation < 0) { return chooseImplementation(); }
        if (implementation != 0)
        {
            auto direct = params;
            direct.op = uint32_t(CONV_OP_DIRECT_TILE);
            return dispatchBuffers(context, buffers, 3, convolutionSpirv, &direct, sizeof(direct), ((params.count / 4 - 1) / 64) + 1, 1);
        }
    }
    if (params.nan == uint32_t(CONV_ALGO_DIRECT_FALLBACK) && params.alpha != 0)
    {
        auto stage = params;
        stage.op = uint32_t(CONV_OP_GATHER);
        uint64_t groups = (uint64_t(params.count) + 63) / 64;
        uint32_t limit = context->properties.limits.maxComputeWorkGroupCount[0];
        uint64_t rows = (groups - 1) / limit + 1;
        if (rows > context->properties.limits.maxComputeWorkGroupCount[1]) { return vkdnnErrorNotSupported; }
        vkdnnMemory_t fusedBuffers[] = { x, w, y, y };
        return dispatchBuffers(context, fusedBuffers, 4, convolutionImplicitBackwardSpirv, &stage, sizeof(stage), uint32_t(std::min(groups, uint64_t(limit))), uint32_t(rows));
    }
    if (params.nan == uint32_t(CONV_ALGO_FFT) || params.nan == uint32_t(CONV_ALGO_FUSED_TRANSFORM))
    {
        uint64_t width = 1, height = 1;
        uint64_t firstWidth = params.w, firstHeight = params.h, secondWidth = params.kw, secondHeight = params.kh;
        if (params.op == uint32_t(ConvolutionOperation::BackwardData))
        {
            firstWidth = params.ow;
            firstHeight = params.oh;
        }
        if (params.op == uint32_t(ConvolutionOperation::BackwardFilter))
        {
            secondWidth = params.ow;
            secondHeight = params.oh;
        }
        if (params.nan == uint32_t(CONV_ALGO_FUSED_TRANSFORM))
        {
            if (params.kh > 5 || params.kw > 5) { return vkdnnErrorNotSupported; }
            firstWidth = 8 + params.kw - 1;
            firstHeight = 8 + params.kh - 1;
            if (params.op == uint32_t(ConvolutionOperation::BackwardFilter))
            {
                secondWidth = 8;
                secondHeight = 8;
            }
        }
        while (width < firstWidth + secondWidth - 1) { width *= 2; }
        while (height < firstHeight + secondHeight - 1) { height *= 2; }
        if (width * height > 1024) { return vkdnnErrorNotSupported; }
        uint64_t planes = uint64_t(params.n) * params.k;
        if (params.op == uint32_t(ConvolutionOperation::BackwardData)) { planes = uint64_t(params.n) * params.c; }
        if (params.op == uint32_t(ConvolutionOperation::BackwardFilter)) { planes = uint64_t(params.k) * params.c; }
        if (params.nan == uint32_t(CONV_ALGO_FUSED_TRANSFORM) && params.op == uint32_t(ConvolutionOperation::Forward)) { planes *= uint64_t((params.oh + 7) / 8) * ((params.ow + 7) / 8); }
        if (params.nan == uint32_t(CONV_ALGO_FUSED_TRANSFORM) && params.op == uint32_t(ConvolutionOperation::BackwardData)) { planes *= uint64_t((params.h + 7) / 8) * ((params.w + 7) / 8); }
        uint32_t limit = context->properties.limits.maxComputeWorkGroupCount[0];
        uint64_t rows = (planes - 1) / limit + 1;
        if (rows > context->properties.limits.maxComputeWorkGroupCount[1]) { return vkdnnErrorNotSupported; }
        return dispatchBuffers(context, buffers, 3, convolutionFftSpirv, &params, sizeof(params), uint32_t(std::min(planes, uint64_t(limit))), uint32_t(rows));
    }
    if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.nan == uint32_t(CONV_ALGO_WINOGRAD) && params.alpha != 0)
    {
        uint64_t tiles = uint64_t((params.oh + 1) / 2) * ((params.ow + 1) / 2);
        uint64_t transformedTiles = tiles * params.n * (uint64_t(params.c) + params.k);
        uint32_t partitions = 32;
        if (tiles * params.n >= 2048) { partitions = 128; }
        uint64_t blocks = (tiles * params.n + 31) / 32;
        const auto& limits = context->properties.limits;
        bool padPaired = (params.ph == 2 || params.pw == 2) && blocks >= 32 && limits.maxComputeSharedMemorySize >= 49152 && limits.maxComputeWorkGroupInvocations >= 128 && limits.maxComputeWorkGroupSize[0] >= 128;
        if ((params.ph == 2 || params.pw == 2) && blocks >= 32)
        {
            if (implementation < 0) { return chooseImplementation(3); }
            if (implementation == 1) { partitions = padPaired ? uint32_t((blocks + 3) / 4) : 16; }
            if (implementation == 2) { partitions = 32; }
        }
        if (blocks > 0)
        {
            uint64_t blocksPerPartition = (blocks + partitions - 1) / partitions;
            partitions = uint32_t(std::max<uint64_t>(2, (blocks + blocksPerPartition - 1) / blocksPerPartition));
        }
        bool extraPaired = params.ph < 2 && params.pw < 2 && blocks >= 32 && limits.maxComputeSharedMemorySize >= 49152 && limits.maxComputeWorkGroupInvocations >= 128 && limits.maxComputeWorkGroupSize[0] >= 128;
        const bool shortSpan = blocks <= 128;
        const uint64_t fusedPartitions = (blocks + (shortSpan ? 1 : 3)) / (shortSpan ? 2 : 4);
        bool fused = blocks >= 32 && params.fc == params.c && params.groups == 1
            && params.kh == 3 && params.kw == 3 && params.sh == 1 && params.sw == 1
            && params.ph == 1 && params.pw == 1 && params.dh == 1 && params.dw == 1
            && params.mode == VKDNN_CROSS_CORRELATION && limits.maxComputeSharedMemorySize >= 36864;

        // A component panel requires complete 32-sample blocks and eight-channel vectors.
        const bool componentPanel = context->properties.vendorID == 0x10de && blocks < 32 && params.ph == 1 && params.pw == 1
            && limits.maxComputeSharedMemorySize >= 36864 && partitions > 1 && uint64_t(partitions) * 32 == tiles * params.n && params.c % 8 == 0 && params.k % 8 == 0 && limits.maxComputeWorkGroupInvocations >= 128 && limits.maxComputeWorkGroupSize[0] >= 128;
        // Combine four blocks before writing partial filters when at least two partitions remain.
        if (componentPanel && partitions >= 8 && partitions % 4 == 0) { partitions /= 4; }

        // Full channel panels allow each input transform to serve multiple channel blocks.
        uint32_t passes = blocks >= 8 ? 8u : 4u;
        const bool longPanel = blocks >= 512 && params.c % 64 == 0 && params.k % 64 == 0;
        if (longPanel)
        {
            // Bound partial writes by assigning several complete blocks to each panel.
            for (uint32_t width = 48; width >= 8; --width)
            {
                if (blocks % width == 0 && (blocks / width) * (params.c / 64) * (params.k / 64) * 16 >= 512)
                {
                    passes = width;
                    break;
                }
            }
        }
        const uint64_t productGroups = uint64_t(params.c / 64) * (params.k / 64) * 16 * (blocks / passes);
        const uint64_t partialElements = uint64_t(params.c) * params.k * 16 * (blocks / passes);
        const uint64_t transformedElements = transformedTiles * 16;
        const uint64_t capacity = limits.maxStorageBufferRange / sizeof(float);
        const uint64_t gridLimit = uint64_t(limits.maxComputeWorkGroupCount[0]) * limits.maxComputeWorkGroupCount[1];
        const bool productEligible = blocks >= 4 && blocks % passes == 0 && tiles * params.n == blocks * 32
            && (longPanel || (params.c >= 128 && params.k >= 128)) && params.c % 64 == 0 && params.k % 64 == 0 && params.ph == 1 && params.pw == 1 && params.kh == 3 && params.kw == 3 && params.groups == 1
            && params.mode == VKDNN_CROSS_CORRELATION && params.sh == 1 && params.sw == 1 && params.dh == 1 && params.dw == 1
            && context->properties.vendorID == 0x10de && limits.maxComputeSharedMemorySize >= 16384 && limits.maxComputeWorkGroupInvocations >= 128 && limits.maxComputeWorkGroupSize[0] >= 128
            && productGroups > 0 && productGroups <= gridLimit && productGroups <= UINT32_MAX - limits.maxComputeWorkGroupCount[0] && (longPanel || partialElements <= uint64_t(params.count) * partitions)
            && transformedElements <= capacity && partialElements <= capacity - transformedElements
            && (!context->convolutionPartial || context->convolutionPartial->size <= limits.maxStorageBufferRange);
        bool paired = fused && limits.maxComputeSharedMemorySize >= 49152
            && limits.maxComputeWorkGroupInvocations >= 128 && limits.maxComputeWorkGroupSize[0] >= 128;
        int extraIndex = 1 + int(fused) + int(paired);

        // Keep all existing algorithms in the measured set, including the original unfused implementation.
        const int productIndex = extraIndex + int(extraPaired);
        // F(4,3) reduces the number of transformed components per output pixel.
        // Keep F(2,3) and the other candidates in the measured set.
        const bool narrow = narrowConvolution(context, x, w, y, params, true) == vkdnnSuccess;
        const bool wideEligible = wideFilter(context, x, w, y, params, true) == vkdnnSuccess;
        const int wideIndex = productIndex + int(productEligible);
        const bool useProduct = productEligible && implementation == productIndex;
        if (useProduct)
        {
            partitions = uint32_t(blocks / passes);
        }
        const int narrowIndex = wideIndex + int(wideEligible);
        if ((fused || extraPaired || productEligible || wideEligible || narrow) && implementation < 0)
        {
            return chooseImplementation(narrowIndex + int(narrow), false, (uint32_t(productEligible) << 2) | ((uint32_t(narrow) << 4) | (uint32_t(wideEligible) << 3)));
        }
        if ((wideEligible && implementation == wideIndex) || (narrow && implementation == narrowIndex))
        {
            auto status = implementation == narrowIndex ? narrowConvolution(context, x, w, y, params, false) : wideFilter(context, x, w, y, params, false);
            if (status == vkdnnErrorMemoryAllocation || status == vkdnnErrorNotSupported)
            {
                return convolutionCandidate(context, x, w, y, params, splits, 0);
            }
            return status;
        }
        extraPaired = extraPaired && implementation == extraIndex;
        if (extraPaired)
        {
            partitions = uint32_t((blocks + 3) / 4);
        }
        fused = fused && implementation != 0 && !extraPaired && !useProduct;
        paired = paired && implementation == 2 && !useProduct;
        padPaired = (padPaired && implementation == 1) || extraPaired;
        if (fused) { partitions = uint32_t(fusedPartitions); }

        // Fused kernels read the image and dY directly. Only reserve their partial filters.
        const uint64_t partialBase = fused || padPaired ? 0 : transformedElements;
        const uint64_t elements = partialBase + (useProduct ? partialElements : uint64_t(params.count) * partitions);
        if (elements > UINT32_MAX) { return vkdnnErrorNotSupported; }
        const size_t bytes = size_t(elements) * sizeof(float);
        if (bytes > context->properties.limits.maxStorageBufferRange) { return vkdnnErrorNotSupported; }
        if (auto error = reservePartial(context, bytes); error != vkdnnSuccess) { return error; }
        auto stage = params;

        vkdnnMemory_t transformedBuffers[] = { x, w, context->convolutionPartial, context->convolutionPartial };
        uint32_t limit = context->properties.limits.maxComputeWorkGroupCount[0];
        auto dispatchStage = [&](uint64_t elements)
        {
            uint64_t groups = (elements + 63) / 64, rows = (groups - 1) / limit + 1;
            if (rows > context->properties.limits.maxComputeWorkGroupCount[1]) { return vkdnnErrorNotSupported; }
            const vkdnn::ShaderBinary* code = convolutionImplicitBackwardSpirv;

            if (stage.op == uint32_t(CONV_OP_DW_PRODUCT))
            {
                code = convolutionDwProductSpirv;
            }
            if (stage.op == uint32_t(CONV_OP_DW_FOLD))
            {
                code = convolutionDwFoldSpirv;
            }
            if (componentPanel && stage.op == uint32_t(CONV_OP_PRODUCT_OUTPUT))
            {
                code = convolutionDwComponentBlockSpirv;
            }
            if (padPaired && stage.op == uint32_t(CONV_OP_PRODUCT_OUTPUT))
            {
                code = convolutionDwPadPairedSpirv;
            }
            if (fused && stage.op == uint32_t(CONV_OP_PRODUCT_OUTPUT))
            {
                code = shortSpan ? convolutionDwWinogradFusedSpirv : convolutionDwFusedSpirv;
                if (paired)
                {
                    code = shortSpan ? convolutionDwWinogradFusedPairedSpirv : convolutionDwPairedSpirv;
                }
            }
            return dispatchBuffers(context, transformedBuffers, 4, code, &stage, sizeof(stage), uint32_t(std::min(groups, uint64_t(limit))), uint32_t(rows), stage.op == uint32_t(CONV_OP_DW_PRODUCT) ? passes : 0);
        };
        stage.op = uint32_t(CONV_OP_TRANSFORM_INPUT);
        auto status = vkdnnSuccess;
        if (!fused && !padPaired) { status = dispatchStage(transformedTiles); }
        if (status != vkdnnSuccess) { return status; }
        stage.op = useProduct ? CONV_OP_DW_PRODUCT : CONV_OP_PRODUCT_OUTPUT;
        stage.groups = partitions;
        stage.cOffset = uint32_t(partialBase);
        const uint32_t outputBlocks = (paired || padPaired) ? (params.k + 15) / 16 : (params.k + 7) / 8;
        status = dispatchStage(useProduct ? productGroups * 64 : uint64_t((params.c + 7) / 8) * outputBlocks * partitions * 64);
        if (status != vkdnnSuccess) { return status; }
        stage = params;
        stage.op = useProduct ? CONV_OP_DW_FOLD : CONV_OP_FOLD_OUTPUT;
        // The filter reduction uses fc for the partial buffer offset in floats.
        if (!useProduct) { stage.fc = uint32_t(partialBase); }
        stage.groups = partitions;
        transformedBuffers[2] = y;
        return dispatchStage(useProduct ? params.count / 9 : params.count);
    }
    if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.nan == CONV_ALGO_POINT_DW_SUBGROUP)
    {
        if (params.alpha == 0)
        {
            auto fallback = params;
            fallback.nan = CONV_ALGO_GATHER;
            return convolutionCandidate(context, x, w, y, fallback, 1, 0);
        }
        const uint64_t area = uint64_t(params.oh) * params.ow, reduction = uint64_t(params.n) * area;
        if (!context->pointDwSubgroupSupported || !params.groups || !params.fc || params.kh != 1 || params.kw != 1 || params.sh != 1 || params.sw != 1
            || params.ph != 0 || params.pw != 0 || !area || area % 32 || params.h != params.oh || params.w != params.ow
            || !reduction || reduction > UINT32_MAX || params.count > UINT32_MAX - 15)
        {
            return vkdnnErrorNotSupported;
        }
        constexpr uint32_t spatialChunk = 256;
        const uint32_t parts = uint32_t((reduction + spatialChunk - 1) / spatialChunk);
        const uint64_t groups = ((uint64_t(params.fc) + 7) / 8) * ((uint64_t(params.k / params.groups) + 7) / 8) * params.groups * parts;
        const uint64_t finalGroups = (uint64_t(params.count) + 15) / 16;
        const uint32_t maxX = context->properties.limits.maxComputeWorkGroupCount[0];
        const uint32_t maxY = context->properties.limits.maxComputeWorkGroupCount[1];
        const uint64_t rows = (groups - 1) / maxX + 1, finalRows = (finalGroups - 1) / maxX + 1;
        const uint64_t elements = uint64_t(params.count) * parts;
        const uint64_t bytes = elements * sizeof(float);
        if (elements > UINT32_MAX || bytes > context->properties.limits.maxStorageBufferRange || rows > maxY || finalRows > maxY
            || groups > UINT32_MAX || finalGroups > UINT32_MAX)
        {
            return vkdnnErrorNotSupported;
        }
        if (auto error = reservePartial(context, bytes); error != vkdnnSuccess) { return error; }
        auto stage = params;
        stage.nan = parts;
        vkdnnMemory_t partialBuffers[] = { x, w, context->convolutionPartial };
        auto status = dispatchBuffers(context, partialBuffers, 3, convolutionPointDwSubgroupSpirv,
            &stage, sizeof(stage), uint32_t(std::min(groups, uint64_t(maxX))), uint32_t(rows));
        if (status != vkdnnSuccess) { return status; }
        stage.op = uint32_t(CONV_OP_REDUCE);
        vkdnnMemory_t finalBuffers[] = { context->convolutionPartial, w, y };
        return dispatchBuffers(context, finalBuffers, 3, convolutionPointDwSubgroupSpirv,
            &stage, sizeof(stage), uint32_t(std::min(finalGroups, uint64_t(maxX))), uint32_t(finalRows));
    }
    if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.nan == uint32_t(CONV_ALGO_DW_WIDE) && params.alpha != 0)
    {
        bool selected = false;
        auto status = convolutionDwStrideDirectWide(context, x, w, y, params, selected);
        if (selected) { return status; }
    }
    if ((params.op == uint32_t(ConvolutionOperation::BackwardData) || params.op == uint32_t(ConvolutionOperation::BackwardFilter)) && (params.nan == uint32_t(CONV_ALGO_DX_GATHER) || params.nan == uint32_t(CONV_ALGO_DX_PACKED) || params.nan == uint32_t(CONV_ALGO_DW_DIRECT) || params.nan == uint32_t(CONV_ALGO_DW_WIDE) || params.nan == uint32_t(CONV_ALGO_DW_SLIM)) && params.alpha != 0)
    {
        uint64_t indexElements = 0;
        if (params.nan == uint32_t(CONV_ALGO_DW_SLIM)) { indexElements = uint64_t(params.kh) * params.kw * params.oh * params.ow; }
        bool deterministic = params.nan == uint32_t(CONV_ALGO_DX_PACKED) || params.nan == uint32_t(CONV_ALGO_DW_WIDE);
        uint32_t partitions = 32;
        if (params.op == uint32_t(ConvolutionOperation::BackwardData)) { partitions = 8; }
        else if (deterministic && params.count >= 65536)
        {
            uint64_t reduction = uint64_t(params.n) * params.oh * params.ow;
            partitions = uint32_t(std::min<uint64_t>(32, (reduction + 255) / 256));
        }
        if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.nan == uint32_t(CONV_ALGO_DW_WIDE) && params.groups == 1 && params.kh == 1 && params.kw == 1 && params.sh == 1 && params.sw == 1 && params.ph == 0 && params.pw == 0 && params.c % 4 == 0 && params.k % 2 == 0 && params.oh * params.ow % 64 == 0)
        {
            uint64_t reduction = uint64_t(params.n) * params.oh * params.ow;
            if (reduction % 256 == 0) { partitions = uint32_t(std::min<uint64_t>(partitions, reduction / 256)); }
        }
        const uint64_t reduction = uint64_t(params.n) * params.oh * params.ow;
        bool shortStrideDw = params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.nan == uint32_t(CONV_ALGO_DW_WIDE) && params.groups == 1 && params.kh == 3 && params.kw == 3
            && params.sh == 2 && params.sw == 2 && params.c % 32 == 0 && params.k % 32 == 0 && params.ow % 8 == 0
            && reduction <= 16 * 128 && reduction % (16 * 16) == 0;
        if (shortStrideDw)
        {
            partitions = 16;
        }
        uint64_t partialElements = params.count;
        if (deterministic) { partialElements *= partitions; }
        if (indexElements + partialElements > UINT32_MAX) { return vkdnnErrorNotSupported; }
        size_t bytes = size_t(indexElements + partialElements) * sizeof(uint32_t);
        if (bytes > context->properties.limits.maxStorageBufferRange) { return vkdnnErrorNotSupported; }
        if (auto error = reservePartial(context, bytes); error != vkdnnSuccess) { return error; }
        uint32_t limit = context->properties.limits.maxComputeWorkGroupCount[0];
        auto stage = params;
        vkdnnMemory_t partialBuffers[] = { x, w, context->convolutionPartial, context->convolutionPartial };
        auto dispatchStage = [&](uint64_t groups)
        {
            uint64_t rows = (groups - 1) / limit + 1;
            if (rows > context->properties.limits.maxComputeWorkGroupCount[1]) { return vkdnnErrorNotSupported; }
            return dispatchBuffers(context, partialBuffers, 4, convolutionImplicitBackwardSpirv, &stage, sizeof(stage), uint32_t(std::min(groups, uint64_t(limit))), uint32_t(rows));
        };
        stage.op = CONV_OP_CLEAR_GRADIENT;
        auto status = dispatchStage((uint64_t(params.count) + 63) / 64);
        if (status != vkdnnSuccess) { return status; }
        if (indexElements)
        {
            stage.op = uint32_t(CONV_OP_PARTIAL);
            stage.nan = CONV_ALGO_DW_DIRECT;
            status = dispatchStage((indexElements + 63) / 64);
            if (status != vkdnnSuccess) { return status; }
        }
        stage = params;
        stage.op = uint32_t(CONV_OP_DW_VECTOR);
        stage.cOffset = partitions;
        uint64_t groups = uint64_t((params.k + 15) / 16) * ((params.fc * params.kh * params.kw + 15) / 16);
        if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.nan == uint32_t(CONV_ALGO_DW_WIDE) && params.groups == 1 && params.kh == 3 && params.kw == 3 && params.sh == 2 && params.sw == 2 && params.c % 32 == 0 && params.k % 32 == 0 && params.ow % 8 == 0 && (params.n * params.oh * params.ow) % (partitions * 16) == 0)
        {
            stage.op = uint32_t(CONV_OP_DW_GROUP);
            groups = uint64_t(params.k / 32) * (params.c / 32) * 9;
        }
        if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.nan == uint32_t(CONV_ALGO_DW_WIDE) && params.groups == 1 && params.kh == 1 && params.kw == 1 && params.sh == 1 && params.sw == 1 && params.ph == 0 && params.pw == 0 && params.c % 4 == 0 && params.k % 2 == 0 && params.oh * params.ow % 64 == 0 && uint64_t(params.n) * params.oh * params.ow >= partitions * 256 && (params.n * params.oh * params.ow) % (partitions * 64) == 0)
        {
            stage.op = uint32_t(CONV_OP_DW_PANEL_WIDE);
            groups = uint64_t(params.c / 4) * (params.k / 2);
        }
        if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.nan == uint32_t(CONV_ALGO_DW_WIDE) && params.groups == 1 && params.c == 3 && params.kh == 3 && params.kw == 3 && params.sh == 2 && params.sw == 2 && params.k % 4 == 0
            && (uint64_t(params.oh) * params.ow) % 64 == 0 && reduction % (partitions * 64) == 0)
        {
            stage.op = uint32_t(CONV_OP_RGB_PANEL);
            groups = uint64_t(params.k / 4) * 9;
        }
        if (params.op == uint32_t(ConvolutionOperation::BackwardData))
        {
            stage.op = uint32_t(CONV_OP_DW_ROWS);
            groups = uint64_t(params.n) * ((params.c + 15) / 16) * ((params.h * params.w + 15) / 16);
            partitions = 8;
        }
        // An incomplete 32-channel tile can still use full 16-channel panels. Keep the original 32 reduction partitions.
        const bool slim = params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.nan == uint32_t(CONV_ALGO_DW_WIDE) && params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION && params.kh == 3 && params.kw == 3 && params.sh == 2 && params.sw == 2 && params.ph == 1 && params.pw == 1 && params.dh == 1 && params.dw == 1 && params.c == params.fc && params.c % 16 == 0 && params.c % 32 != 0 && params.k % 32 == 0 && partitions == 32 && reduction <= UINT32_MAX && reduction % (32 * 32) == 0 && uint64_t(params.n) * params.h * params.w <= (UINT32_MAX - params.aOffset) / params.c && reduction <= (UINT32_MAX - params.bOffset) / params.k && params.count <= UINT32_MAX - params.cOffset && params.ow % 32 == 0 && context->properties.limits.maxComputeSharedMemorySize >= 6272 && context->preserveFloat32 && params.count / 16 / 32 <= limit / 32;
        const bool rgbPanel = stage.op == uint32_t(CONV_OP_RGB_PANEL) && params.mode == VKDNN_CROSS_CORRELATION && params.ph == 1 && params.pw == 1 && params.dh == 1 && params.dw == 1
            && partitions == 32 && params.k % 16 == 0 && reduction <= UINT32_MAX && reduction % (32 * 64 * 2) == 0 && params.fc == params.c
            && uint64_t(params.n) * params.h * params.w <= (UINT32_MAX - params.aOffset) / params.c && reduction <= (UINT32_MAX - params.bOffset) / params.k
            && params.count <= UINT32_MAX - params.cOffset && context->preserveFloat32 && context->properties.limits.maxComputeSharedMemorySize >= 16 * 3 * 72 * sizeof(float)
            && params.k / 16 <= limit / (9 * 32);
        if (rgbPanel)
        {
            status = dispatchBuffers(context, partialBuffers, 3, convolutionDwStrideRgbPanelSpirv, &stage, sizeof(stage), params.k / 16 * 9 * 32, 1);
        }
        else if (slim)
        {
            status = dispatchBuffers(context, partialBuffers, 3, convolutionDwStrideSlimSpirv, &stage, sizeof(stage), params.count / 16 / 32 * 32, 1);
        }
        else
        {
            status = dispatchStage(groups * partitions);
        }
        if (status != vkdnnSuccess) { return status; }
        stage = params;
        if (deterministic)
        {
            stage.op = uint32_t(CONV_OP_REDUCE);
            stage.nan = partitions;
            stage.aOffset = 0;
            vkdnnMemory_t finalBuffers[] = { context->convolutionPartial, w, y };
            uint32_t finalGroups = params.count;
            if (slim || rgbPanel)
            {
                stage.op = uint32_t(CONV_OP_MERGE_COMPACT);
                finalGroups /= 4;
            }
            if (partitions < 32) { finalGroups = (params.count + 63) / 64; }
            uint32_t rows = (finalGroups - 1) / limit + 1;
            if (rows > context->properties.limits.maxComputeWorkGroupCount[1]) { return vkdnnErrorNotSupported; }
            return dispatchBuffers(context, finalBuffers, 3, convolutionSpirv, &stage, sizeof(stage), std::min(limit, finalGroups), rows);
        }
        stage.op = uint32_t(CONV_OP_MERGE);
        partialBuffers[0] = context->convolutionPartial;
        partialBuffers[2] = y;
        return dispatchStage((uint64_t(params.count) + 63) / 64);
    }
    const uint32_t route = plan.algorithm;
    if (params.op != uint32_t(ConvolutionOperation::Bias)) { splits = plan.partitionCount; }
    if (splits == 0) { splits = 1; }
    const bool directGradientRoute = route == CONV_ALGO_DIRECT_FALLBACK
        || route == CONV_ALGO_DX_GATHER || route == CONV_ALGO_DX_PACKED
        || route == CONV_ALGO_DW_DIRECT || route == CONV_ALGO_DW_WIDE
        || route == CONV_ALGO_DW_SLIM || route == CONV_ALGO_WINOGRAD;
    if ((params.op == uint32_t(ConvolutionOperation::BackwardData) || params.op == uint32_t(ConvolutionOperation::BackwardFilter)) && (route == CONV_ALGO_GATHER || directGradientRoute))
    {
        splits = 1;
    }
    if (params.op == uint32_t(ConvolutionOperation::BackwardData) && route == CONV_ALGO_DX_SPLIT2)
    {
        splits = 2;
    }
    if (params.op == uint32_t(ConvolutionOperation::BackwardData) && route == CONV_ALGO_DX_SPLIT3)
    {
        splits = 3;
    }
    bool tiledFilter = params.op == uint32_t(ConvolutionOperation::BackwardFilter) && route == CONV_ALGO_DW_TILED;
    bool fiveChannelTile = params.op == uint32_t(ConvolutionOperation::BackwardFilter) && (route == CONV_ALGO_DW_FIVE_CHANNEL32 || route == CONV_ALGO_DW_FIVE_CHANNEL64);
    bool firstDwTarget = params.op == uint32_t(ConvolutionOperation::BackwardFilter) && route == CONV_ALGO_DW_FIVE_CHANNEL64
        && params.c == 3 && params.fc == 3 && params.kh == 5 && params.kw == 5
        && params.ph == 2 && params.pw == 2 && params.sh == 2 && params.sw == 2
        && params.dh == 1 && params.dw == 1 && params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION && params.alpha != 0
        && params.w == 2 * uint64_t(params.ow);
    const uint64_t ownerGroups = ((uint64_t(params.k) + 3) / 4) * 5 * 64;
    bool firstDwOwners = firstDwTarget && params.ow <= 64 && params.oh <= 64 && context->preserveFloat32
        && context->properties.limits.maxComputeWorkGroupInvocations >= 384
        && context->properties.limits.maxComputeWorkGroupSize[0] >= 384
        && context->properties.limits.maxComputeSharedMemorySize >= 25600
        && ownerGroups <= context->properties.limits.maxComputeWorkGroupCount[0];
    bool firstDwShuffle = firstDwTarget && params.ow % 64 == 0 && context->firstDwShuffleSupported;
    if ((firstDwOwners || firstDwShuffle) && implementation < 0 && params.alpha != 0)
    {
        return chooseImplementation(firstDwOwners && firstDwShuffle ? 3 : 2);
    }
    firstDwOwners = firstDwOwners && implementation == (firstDwShuffle ? 2 : 1);
    firstDwShuffle = firstDwShuffle && implementation == 1;
    bool fiveTapFilter = params.op == uint32_t(ConvolutionOperation::BackwardFilter) && route == CONV_ALGO_DW_FIVE_TAP;
    bool channelTile = params.op == uint32_t(ConvolutionOperation::BackwardFilter) && (route == CONV_ALGO_DW_THREE_TAP32 || route == CONV_ALGO_DW_THREE_TAP8 || route == CONV_ALGO_DW_THREE_TAP64);
    bool matrixTile = params.op == uint32_t(ConvolutionOperation::BackwardFilter) && (route == CONV_ALGO_DW_MATRIX_TILE32 || route == CONV_ALGO_DW_MATRIX_TILE64);
    if (matrixTile)
    {
        if (route == CONV_ALGO_DW_MATRIX_TILE64) { splits = 64; }
        else
        {
            splits = 32;
        }
    }
    if (tiledFilter)
    {
        splits = 8;
    }
    if (fiveTapFilter)
    {
        splits = 32;
    }
    if (fiveChannelTile)
    {
        if (route == CONV_ALGO_DW_FIVE_CHANNEL64) { splits = 64; }
        else
        {
            splits = 32;
        }
    }
    if (channelTile)
    {
        if (route == CONV_ALGO_DW_THREE_TAP8) { splits = 8; }
        else if (route == CONV_ALGO_DW_THREE_TAP64) { splits = 64; }
        else
        {
            splits = 32;
        }
    }
    if (params.op == uint32_t(ConvolutionOperation::BackwardData) && (splits == 2 || splits == 3))
    {
        auto specialized = params;
        specialized.op = uint32_t(CONV_OP_DX_SPLIT);
        uint32_t count = params.count;
        if (splits == 3)
        {
            specialized.op = uint32_t(CONV_OP_DX_SPLIT_WIDE);
            count = params.n * ((params.c + 1) / 2) * params.h * params.w;
        }
        return dispatchBuffers(context, buffers, 3, convolutionSpirv, &specialized,
            sizeof(specialized), (count + 63u) / 64u, 1);
    }
    if (splits > 1 && params.alpha != 0 && !(params.op == uint32_t(ConvolutionOperation::BackwardData) && (params.nan == uint32_t(CONV_ALGO_FORWARD_PANEL_WIDE) || params.nan == uint32_t(CONV_ALGO_FORWARD_PANEL))))
    {
        bool pairedFive = sameFive && params.op == uint32_t(ConvolutionOperation::BackwardFilter) && (splits == 8 || splits == 32 || splits == 64) && !fiveTapFilter && !fiveChannelTile && !tiledFilter && !channelTile && !matrixTile;
        uint64_t fiveBlocks = uint64_t((params.k + 3) / 4) * params.c * 5;
        pairedFive = pairedFive && fiveBlocks * splits <= context->properties.limits.maxComputeWorkGroupCount[0];
        uint64_t owners = uint64_t((params.k + 3) / 4) * params.c;
        bool batchSpan = sameFive && params.op == uint32_t(ConvolutionOperation::BackwardFilter)
            && (params.nan == CONV_ALGO_DW_SPLIT8 || params.nan == CONV_ALGO_DW_SPLIT32 || params.nan == CONV_ALGO_DW_SPLIT64)
            && owners * params.n <= context->properties.limits.maxComputeWorkGroupCount[0] && uint64_t(params.count) * params.n <= UINT32_MAX;
        bool wideSpan = pairedFive && fiveBlocks * 256 <= context->properties.limits.maxComputeWorkGroupCount[0] && uint64_t(params.count) * 256 <= UINT32_MAX;

        // Reuse eight adjacent gradients across all five rows, with enough tiles per partition.
        constexpr uint32_t vectorSplits = 16;
        const auto& limits = context->properties.limits;
        const uint64_t pixels = uint64_t(params.n) * params.oh * params.ow;
        const bool vectorFive = batchSpan && params.c == 3 && params.k >= 32 && params.k <= 128 && params.w % 8 == 0 && params.ow == params.w && params.oh == params.h
            && context->preserveFloat32 && context->properties.vendorID == 0x10de && (params.aOffset | params.bOffset) % 4 == 0
            && pixels >= 65536 && pixels <= (UINT32_MAX - params.aOffset) / params.c && pixels <= (UINT32_MAX - params.bOffset) / params.k
            && owners * vectorSplits <= limits.maxComputeWorkGroupCount[0] && (uint64_t(params.count) + 63) / 64 <= limits.maxComputeWorkGroupCount[0]
            && uint64_t(params.count) * vectorSplits * sizeof(float) <= limits.maxStorageBufferRange
            && (!context->convolutionPartial || context->convolutionPartial->size <= limits.maxStorageBufferRange);
        int batchVariant = 1 + int(pairedFive) + int(wideSpan);
        if ((pairedFive || batchSpan) && implementation < 0) { return chooseImplementation(batchVariant + int(batchSpan), false, uint32_t(vectorFive) << 2); }
        if (wideSpan && implementation == 2) { splits = 256; }
        bool useBatchSpan = batchSpan && implementation == batchVariant;
        if (useBatchSpan)
        {
            splits = vectorFive ? vectorSplits : params.n;
            fiveBlocks = owners;
        }
        uint64_t strideTwoBlocks = uint64_t((params.k + 3) / 4) * params.c;
        bool pairedStrideTwo = strideTwoFive && params.op == uint32_t(ConvolutionOperation::BackwardFilter)
            && (params.nan == CONV_ALGO_DW_SPLIT8 || params.nan == CONV_ALGO_DW_SPLIT32 || params.nan == CONV_ALGO_DW_SPLIT64)
            && strideTwoBlocks * std::max(splits, 32u) <= context->properties.limits.maxComputeWorkGroupCount[0]
            && uint64_t(params.count) * std::max(splits, 32u) <= UINT32_MAX;
        uint64_t spatialPairs = uint64_t(params.n) * params.oh * ((params.ow + 1u) / 2u);
        uint64_t strideTwoPartitions = std::max(splits, 32u);
        bool rowStrideTwo = pairedStrideTwo && spatialPairs >= strideTwoPartitions * 64u
            && 5 * strideTwoBlocks * strideTwoPartitions <= context->properties.limits.maxComputeWorkGroupCount[0];
        const uint64_t packedElements = uint64_t(params.count) * strideTwoPartitions;
        const uint64_t packedGroups = (uint64_t(params.count) + 63) / 64;
        const bool alignedRowStrideTwo = rowStrideTwo && params.ow % 8 == 0 && 2 * uint64_t(params.ow) == params.w
            && spatialPairs <= UINT32_MAX / 2 && (params.aOffset | params.bOffset) % 4 == 0 && context->preserveFloat32
            && packedElements * sizeof(float) <= limits.maxStorageBufferRange && packedGroups <= limits.maxComputeWorkGroupCount[0]
            && (!context->convolutionPartial || context->convolutionPartial->size <= limits.maxStorageBufferRange);
        if (pairedStrideTwo && implementation < 0)
        {
            return chooseImplementation(2 + 2 * int(rowStrideTwo) + int(alignedRowStrideTwo), false, uint32_t(alignedRowStrideTwo) << 2);
        }
        if (pairedStrideTwo && implementation > 0) { splits = std::max(splits, 32u); }
        size_t bytes = size_t(params.count) * splits * sizeof(float);
        if (bytes > context->properties.limits.maxStorageBufferRange) { return vkdnnErrorNotSupported; }
        if (auto error = reservePartial(context, bytes); error != vkdnnSuccess) { return error; }
        auto partialParams = params;
        partialParams.op = uint32_t(CONV_OP_PARTIAL_REDUCE);
        if (tiledFilter) { partialParams.op = uint32_t(CONV_OP_DW_TILED); }
        if (fiveTapFilter) { partialParams.op = uint32_t(CONV_OP_DW_FIVE_TAP); }
        if (channelTile) { partialParams.op = uint32_t(CONV_OP_DW_CHANNEL_TILE); }
        if (fiveChannelTile) { partialParams.op = uint32_t(CONV_OP_DW_FIVE_CHANNEL); }
        if (params.op == uint32_t(ConvolutionOperation::Bias)) { partialParams.op = uint32_t(CONV_OP_BIAS_ROWS); }
        partialParams.nan = splits;
        partialParams.cOffset = 0;
        vkdnnMemory_t partialBuffers[] = { x, w, context->convolutionPartial };
        uint32_t partialGroups = params.count * splits;
        if (tiledFilter) { partialGroups /= 3; }
        if (fiveTapFilter) { partialGroups /= 5; }
        if (channelTile) { partialGroups = ((params.k + 3) / 4) * params.fc * 3 * splits; }
        if (fiveChannelTile) { partialGroups = ((params.k + 3) / 4) * params.fc * 5 * splits; }
        if (matrixTile) { partialGroups = ((params.k + 15) / 16) * ((params.fc * 9 + 31) / 32) * splits; }
        const vkdnn::ShaderBinary* shader = convolutionSpirv;
        uint32_t rowsPerGroup = 1;
        if (pairedStrideTwo && implementation > 0)
        {
            partialGroups = uint32_t(strideTwoBlocks * splits);
            shader = convolutionDirectTiledSpirv;
            if (rowStrideTwo && implementation >= 2)
            {
                partialParams.op = uint32_t(CONV_OP_DX_COMPACT);
                partialGroups *= 5;
                if (alignedRowStrideTwo && implementation == 4)
                {
                    // Share each vector of output gradients across the five rows of the filter.
                    if (context->properties.vendorID == 0x10de && params.c == 3 && params.k >= 32 && uint64_t(params.n) * params.oh * params.ow >= uint64_t(splits) * 512)
                    {
                        rowsPerGroup = 5;
                        partialGroups /= rowsPerGroup;
                    }
                    shader = convolutionDwRowAlignedSpirv;
                }
                else if (implementation == 3)
                {
                    shader = convolutionDwRowReduceSpirv;
                }
            }
        }
        if ((pairedFive && implementation > 0) || useBatchSpan)
        {
            if (useBatchSpan) { partialParams.op = uint32_t(CONV_OP_BATCH_SPAN); }
            partialGroups = uint32_t(fiveBlocks * splits);
            shader = convolutionDirectTiledSpirv;
        }

        // The 3x3 split path reduces adjacent spatial pairs. The 5x5 path keeps the selected partition layout.
        const bool rgbFilter = params.op == uint32_t(ConvolutionOperation::BackwardFilter) && (params.c == 1 || params.c == 3) && params.k >= 32 && params.k <= 128 && params.w % 32 == 0 && params.h % 8 == 0
            && params.n > 0 && params.n <= UINT32_MAX / (params.oh * params.ow) && uint64_t(params.n) * params.oh * params.ow <= UINT32_MAX - 65536 && context->properties.vendorID == 0x10de;
        if (useBatchSpan && vectorFive)
        {
            rowsPerGroup = 5;
            partialParams.op = uint32_t(CONV_OP_DX_COMPACT);
            shader = convolutionDwRowAlignedSpirv;
        }
        else if (rgbFilter && sameFive && shader == convolutionDirectTiledSpirv && (partialParams.op == uint32_t(CONV_OP_PARTIAL_REDUCE) || partialParams.op == uint32_t(CONV_OP_BATCH_SPAN)))
        {
            shader = convolutionDwRgbWindowSpirv;
        }
        if (rgbFilter && params.nan == CONV_ALGO_DW_SPLIT32 && splits == 32 && partialParams.op == uint32_t(CONV_OP_PARTIAL_REDUCE) && params.kh == 3 && params.kw == 3 && params.ph == 1 && params.pw == 1 && params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION
            && params.sh == 1 && params.sw == 1 && params.dh == 1 && params.dw == 1 && params.oh == params.h && params.ow == params.w)
        {
            const uint32_t work = ((params.k + 3) / 4) * params.c * splits;
            if (work <= context->properties.limits.maxComputeWorkGroupCount[0])
            {
                partialGroups = work;
                shader = convolutionDwRgbWindowSpirv;
                partialParams.op = uint32_t(CONV_OP_BATCH_SPAN);
            }
        }
        if (fullFive && params.op == uint32_t(ConvolutionOperation::BackwardFilter) && (splits == 8 || splits == 32 || splits == 64) && partialParams.op == uint32_t(CONV_OP_PARTIAL_REDUCE))
        {
            if (implementation < 0) { return chooseImplementation(); }
            if (implementation == 1)
            {
                shader = convolutionDirectTiledSpirv;
            }
        }
        if (matrixTile || fiveChannelTile)
        {
            shader = convolutionDwSpirv;
        }
        if (firstDwOwners)
        {
            partialGroups = uint32_t(ownerGroups);
            shader = convolutionFirstDwSpirv;
        }
        else if (firstDwShuffle)
        {
#ifdef VKDNN_WINDOW_TIMING
            if (!context->firstDwShuffleReported)
            {
                std::fprintf(stderr, "FIRST_DW_SHUFFLE explicit132 independent pipeline op16; original64split/64lane/20sum/merge\n");
                context->firstDwShuffleReported = true;
            }
#endif
            shader = convolutionDwShuffleSpirv;
        }
        vkdnnError_t status;
        const bool splitRoute = params.nan == CONV_ALGO_DW_SPLIT8 || params.nan == CONV_ALGO_DW_SPLIT32 || params.nan == CONV_ALGO_DW_SPLIT64;
        if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && splitRoute && (splits == 8 || splits == 32 || splits == 64) && params.kw == 3 && params.kh == 3 && params.fc == 1 && params.c == params.k && params.groups == params.c && params.mode == VKDNN_CROSS_CORRELATION && params.sw == 1 && params.sh == 1 && params.dw == 1 && params.dh == 1 && params.ph == 1 && params.pw == 1 && params.h == params.oh && params.w == params.ow && params.c <= context->properties.limits.maxComputeWorkGroupCount[1] && context->properties.limits.maxComputeWorkGroupInvocations >= 128 && context->properties.limits.maxComputeWorkGroupSize[0] >= 128 && context->preserveFloat32 && uint64_t(params.n) * params.h * params.w >= 16384 && uint64_t(params.n) * params.h * params.w <= 1048576)
        {
            status = dispatchBuffers(context, partialBuffers, 3, depthwisePlaneSpirv, &params, sizeof(params), 3 * splits, params.c, DEPTHWISE_PLANE_FILTER_GRADIENT);
        }
        else
        {
            status = dispatchBuffers(context, partialBuffers, 3, shader,
                &partialParams, sizeof(partialParams), partialGroups, 1, shader == convolutionDwRowAlignedSpirv ? rowsPerGroup : 0);
        }
        if (status != vkdnnSuccess) { return status; }
        auto finalParams = params;
        finalParams.op = uint32_t(CONV_OP_REDUCE);
        finalParams.nan = splits;
        finalParams.aOffset = 0;
        bool compactMerge = partialParams.op == uint32_t(CONV_OP_DX_COMPACT) && (splits == 32 || splits == 64);
        if (compactMerge) { finalParams.op = uint32_t(CONV_OP_MERGE_COMPACT); }
        vkdnnMemory_t finalBuffers[] = { context->convolutionPartial, w, y };
        uint32_t mergeGroups = (params.count + 63u) / 64u, mergeGroupsY = 1;
        if (shader == convolutionDwRowAlignedSpirv)
        {
            finalParams.op = uint32_t(CONV_OP_FUSED);
            return dispatchBuffers(context, finalBuffers, 3, convolutionDwStridePackedMergeSpirv,
                &finalParams, sizeof(finalParams), mergeGroups, 1);
        }
        if (splits >= 32)
        {
            mergeGroups = compactMerge ? (params.count + 3) / 4 : params.count;
            uint32_t limit = context->properties.limits.maxComputeWorkGroupCount[0];
            if (mergeGroups > limit)
            {
                mergeGroupsY = (mergeGroups - 1) / limit + 1;
                mergeGroups = limit;
            }
        }
        return dispatchBuffers(context, finalBuffers, 3, convolutionSpirv,
            &finalParams, sizeof(finalParams), mergeGroups, mergeGroupsY);
    }
    uint32_t groups = (params.count + 63u) / 64u, groupsY = 1;
    if ((params.op == uint32_t(ConvolutionOperation::Forward) && (params.nan == uint32_t(CONV_ALGO_FORWARD_WINOGRAD) || params.nan == uint32_t(CONV_ALGO_FORWARD_PANEL_WIDE))) || (params.op == uint32_t(ConvolutionOperation::BackwardData) && (params.nan == uint32_t(CONV_ALGO_FORWARD_PANEL_WIDE) || params.nan == uint32_t(CONV_ALGO_FORWARD_PANEL))))
    {
        auto transformed = winogradImageParams(params, buffers, 1, 1);
        uint64_t batches = transformed.count / (uint64_t(transformed.k) * transformed.oh * transformed.ow);
        uint64_t tiles = batches * transformed.k * ((uint64_t(transformed.oh) + 1) / 2) * ((uint64_t(transformed.ow) + 1) / 2);
        if ((tiles + 63) / 64 > context->properties.limits.maxComputeWorkGroupCount[0]) { return vkdnnErrorNotSupported; }
        const bool usePanelTransform = params.op == uint32_t(ConvolutionOperation::Forward) ? params.nan == CONV_ALGO_FORWARD_PANEL_WIDE : params.nan == CONV_ALGO_FORWARD_PANEL;
        if (usePanelTransform && params.alpha != 0)
        {
            transformed.n = uint32_t(batches);
            uint64_t inputTiles = batches * transformed.fc * ((uint64_t(transformed.oh) + 1) / 2) * ((uint64_t(transformed.ow) + 1) / 2);
            uint64_t kernelTiles = uint64_t(transformed.k) * transformed.fc;
            bool snapshotInput = buffers[0] == buffers[2];
            uint64_t padTiles = ((uint64_t(transformed.ow) + 1) / 2) * ((uint64_t(transformed.oh) + 1) / 2);
            uint64_t padGroups = batches * ((transformed.k + 15) / 16) * ((padTiles + 15) / 16);
            bool localInput = ((params.op == uint32_t(ConvolutionOperation::Forward) && params.nan == uint32_t(CONV_ALGO_FORWARD_PANEL_WIDE)) || (params.op == uint32_t(ConvolutionOperation::BackwardData) && params.nan == uint32_t(CONV_ALGO_FORWARD_PANEL))) && !snapshotInput
                && params.groups == 1 && padGroups <= context->properties.limits.maxComputeWorkGroupCount[0]
                && params.kh == 3 && params.kw == 3 && params.sh == 1 && params.sw == 1
                && params.ph == 1 && params.pw == 1 && params.dh == 1 && params.dw == 1
                && params.mode == VKDNN_CROSS_CORRELATION && context->properties.limits.maxComputeSharedMemorySize >= 24584u
                && context->properties.limits.maxComputeWorkGroupInvocations >= 256
                && context->properties.limits.maxComputeWorkGroupSize[0] >= 256;
            transformed.groups = snapshotInput ? 1 : 0;
            bool padLocal = !snapshotInput && padGroups <= context->properties.limits.maxComputeWorkGroupCount[0] && context->properties.limits.maxComputeSharedMemorySize >= 24584 && context->properties.limits.maxComputeWorkGroupInvocations >= 256 && context->properties.limits.maxComputeWorkGroupSize[0] >= 256;
            bool dxF43 = false;
            uint64_t f43Tiles = uint64_t(transformed.ow / 4) * (transformed.oh / 4);
            uint64_t f43Groups = batches * ((transformed.k + 7) / 8) * ((f43Tiles + 15) / 16);
#ifdef VKDNN_HXGD_F43
            // F(4,3) uses rounded thirds. Keep the dyadic F(2,3) candidates for short AMD reductions.
            dxF43 = !(routes.vendor == DeviceVendor::Amd && params.k < 16) && localInput && params.op == uint32_t(ConvolutionOperation::BackwardData) && context->preserveFloat32 && f43Tiles >= 16
                && (transformed.ow | transformed.oh) % 4 == 0 && transformed.k % 2 == 0
                && context->properties.limits.maxComputeSharedMemorySize >= 27656u
                && context->properties.limits.maxComputeWorkGroupInvocations >= 288
                && context->properties.limits.maxComputeWorkGroupSize[0] >= 288
                && f43Groups <= context->properties.limits.maxComputeWorkGroupCount[0];
#endif
            int padIndex = 1 + int(localInput) + int(dxF43);
            const uint64_t registerGroups = batches * ((uint64_t(transformed.k) + 3) / 4) * ((padTiles + 63) / 64);
            const bool canRegister = (params.op == uint32_t(ConvolutionOperation::Forward) || params.op == uint32_t(ConvolutionOperation::BackwardData)) && localInput && padLocal && transformed.fc <= 4
                && registerGroups <= context->properties.limits.maxComputeWorkGroupCount[0];
            const int registerIndex = padIndex + 2 * int(padLocal);
            const int imageIndex = registerIndex + int(canRegister);
            const bool narrow = narrowConvolution(context, x, w, y, params, true) == vkdnnSuccess;
            // Preserve other public algorithms for Find. Small Winograd images
            // otherwise spend more time measuring alternatives than executing this tile.
            const bool preferSmall = context->properties.vendorID == 0x1002 && params.w % 16 == 0 && params.h % 8 == 0 && std::max(params.c, params.k) <= 64 && context->properties.limits.maxComputeSharedMemorySize >= 32768 && padLocal;
            const bool preferSlim = context->properties.vendorID == 0x10de && params.op == uint32_t(ConvolutionOperation::BackwardData) && params.c >= 4 && params.k >= 64 && params.k <= 512 && context->properties.limits.maxComputeSharedMemorySize >= 32768 && ((params.c <= 16 && padLocal && params.h >= 16 && params.w >= 16) || splitSpatialTile(params));
            if (narrow && (preferSmall || preferSlim))
            {
                auto status = narrowConvolution(context, x, w, y, params, false);
                if (status != vkdnnErrorMemoryAllocation && status != vkdnnErrorNotSupported)
                {
                    return status;
                }
            }
            // Narrow channel tiles and wide transforms can both fit. Let the
            // tuner compare them when their eligibility overlaps.
            const bool wide = wideImage(context, x, w, y, params, true) == vkdnnSuccess;
            const bool imageEligible = narrow || wide;
            if ((localInput || padLocal || imageEligible) && implementation < 0)
            {
                return chooseImplementation(imageIndex + int(narrow) + int(wide), canRegister && transformed.ow % 2 == 0, (uint32_t(narrow) << 4) | (uint32_t(localInput) << 5) | (uint32_t(padLocal) << 6) | (uint32_t(canRegister) << 7) | (uint32_t(dxF43) << 8));
            }
            if (imageEligible && implementation >= imageIndex)
            {
                auto status = narrow && implementation == imageIndex ? narrowConvolution(context, x, w, y, params, false) : wideImage(context, x, w, y, params, false);
                if (status == vkdnnErrorMemoryAllocation || status == vkdnnErrorNotSupported)
                {
                    return convolutionCandidate(context, x, w, y, params, splits, 0);
                }
                return status;
            }
            const bool registerTile = canRegister && implementation == registerIndex;
            bool transposeKernel = padLocal && implementation == padIndex + 1;
            padLocal = padLocal && (implementation == padIndex || transposeKernel);
            localInput = padLocal || (localInput && implementation != 0);
            dxF43 = dxF43 && implementation == 2;
            uint64_t elements = dxF43 ? kernelTiles * 36 : inputTiles * (snapshotInput ? 32 : 16) + kernelTiles * 16;
            uint32_t limit = context->properties.limits.maxComputeWorkGroupCount[0];
            if (elements > UINT32_MAX || (inputTiles + 63) / 64 > limit || (kernelTiles + 63) / 64 > limit) { return vkdnnErrorNotSupported; }
            size_t bytes = size_t(elements) * sizeof(float);
            if (bytes > context->properties.limits.maxStorageBufferRange) { return vkdnnErrorNotSupported; }
            if (auto error = reservePartial(context, bytes); error != vkdnnSuccess) { return error; }
            auto stage = transformed;
            stage.op = uint32_t(CONV_OP_TRANSFORM);
            stage.cOffset = 0;
            vkdnnMemory_t transformBuffers[] = { buffers[0], buffers[1], context->convolutionPartial };
            auto status = vkdnnSuccess;
            if (dxF43)
            {
                status = dispatchBuffers(context, transformBuffers, 3, convolutionDxF43WeightsSpirv,
                    &stage, sizeof(stage), uint32_t((kernelTiles + 63) / 64), 1);
                if (status != vkdnnSuccess) { return status; }
                vkdnnMemory_t productBuffers[] = { context->convolutionPartial, buffers[1], buffers[2], buffers[0] };
                return dispatchBuffers(context, productBuffers, 4, convolutionDxF43Spirv,
                    &transformed, sizeof(transformed), uint32_t(f43Groups), 1);
            }
            if (!localInput) { status = dispatchBuffers(context, transformBuffers, 3, convolutionTileSpirv, &stage, sizeof(stage), uint32_t((inputTiles + 63) / 64), 1); }
            if (status != vkdnnSuccess) { return status; }
            stage.op = uint32_t(CONV_OP_PRODUCT);

            // A full 16x16 dX panel transforms one filter per lane directly into shared memory.
            const bool localWeights = padLocal && transformed.nan == WINOGRAD_WEIGHTS_DX && transformed.c % 16 == 0 && transformed.k % 16 == 0
                && transformed.c >= 128 && transformed.k >= 128 && context->properties.vendorID == 0x10de && context->properties.limits.maxComputeSharedMemorySize >= 32776;
            if (!localWeights)
            {
                status = dispatchBuffers(context, transformBuffers, 3, convolutionTileSpirv, &stage, sizeof(stage), uint32_t((kernelTiles + 63) / 64), 1);
                if (status != vkdnnSuccess) { return status; }
            }
            transformed.op = uint32_t(CONV_OP_FOLD);
            vkdnnMemory_t productBuffers[] = { context->convolutionPartial, buffers[1], buffers[2], buffers[0] };
            if (localInput)
            {
                if (registerTile)
                {
                    if (!scalarOutput && (transformed.ow | transformed.cOffset) % 2 == 0)
                    {
                        return dispatchBuffers(context, productBuffers, 4, padLocalRegisterVec2Spirv, &transformed, sizeof(transformed), uint32_t(registerGroups), 1, PAD_REGISTER_TILE_2X2);
                    }
                    return dispatchBuffers(context, productBuffers, 4, padLocalRegisterSpirv, &transformed, sizeof(transformed), uint32_t(registerGroups), 1, PAD_REGISTER_TILE_2X2);
                }
                if (padLocal)
                {
                    uint32_t layout = transposeKernel ? PAD_WEIGHTS_TRANSPOSED : PAD_WEIGHTS_STANDARD;
                    if (localWeights) { layout = transposeKernel ? PAD_WEIGHTS_LOCAL_TRANSPOSED : PAD_WEIGHTS_LOCAL; }
                    return dispatchBuffers(context, productBuffers, 4, padLocalSpirv, &transformed, sizeof(transformed), uint32_t(padGroups), 1, layout);
                }
                if (params.op == uint32_t(ConvolutionOperation::BackwardData)) { return dispatchBuffers(context, productBuffers, 4, convolutionDxLocalSpirv, &transformed, sizeof(transformed), uint32_t(padGroups), 1); }
                return dispatchBuffers(context, productBuffers, 4, convolutionFwdLocalSpirv, &transformed, sizeof(transformed), uint32_t(padGroups), 1);
            }
            uint64_t spatialTiles = ((uint64_t(transformed.oh) + 1) / 2) * ((uint64_t(transformed.ow) + 1) / 2);
            tiles = batches * ((transformed.k + 3) / 4) * ((spatialTiles + 15) / 16) * 64;
            if (tiles / 64 > limit) { return vkdnnErrorNotSupported; }
            return dispatchBuffers(context, productBuffers, 4, convolutionWinogradSpirv, &transformed, sizeof(transformed), uint32_t(tiles / 64), 1);
        }
        return dispatchBuffers(context, buffers, 3, convolutionTileSpirv, &transformed, sizeof(transformed), uint32_t((tiles + 63) / 64), 1);
    }
    if (params.op == uint32_t(ConvolutionOperation::Forward) && (params.nan == uint32_t(CONV_ALGO_FORWARD_LOCAL) || params.nan == uint32_t(CONV_ALGO_FORWARD_STRIDE2) || params.nan == uint32_t(CONV_ALGO_FORWARD_PANEL_BATCH)))
    {
        constexpr uint32_t stridePanelSpatial = 64, stridePanelOutputs = 32;
        const auto& limits = context->properties.limits;
        const uint64_t area = uint64_t(params.oh) * params.ow;
        const uint64_t plane = uint64_t(params.h) * params.w;
        const uint64_t spatialGroups = (area + stridePanelSpatial - 1) / stridePanelSpatial * params.n;
        const uint64_t xLimit = UINT32_MAX - params.aOffset;
        const uint64_t wLimit = UINT32_MAX - params.bOffset;
        if (params.nan == uint32_t(CONV_ALGO_FORWARD_LOCAL) && params.alpha != 0 && params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION
            && params.kh == 3 && params.kw == 3 && params.sh == 2 && params.sw == 2 && params.dh == 1 && params.dw == 1 && params.ph == 1 && params.pw == 1
            && params.c == 3 && params.fc == 3 && params.k % 8 == 0 && params.h == uint64_t(params.oh) * 2 && params.w == uint64_t(params.ow) * 2
            && area % 32 == 0 && context->preserveFloat32)
        {
            const uint64_t grid = params.count / 8 / 32;
            if (grid && grid <= limits.maxComputeWorkGroupCount[0] && limits.maxComputeWorkGroupSize[0] >= 32 && limits.maxComputeWorkGroupInvocations >= 32
                && params.k <= wLimit / 27 && plane <= xLimit / 3 / params.n && params.count <= UINT32_MAX - params.cOffset)
            {
                return dispatchBuffers(context, buffers, 3, convolutionStrideForwardRgbSpirv, &params, sizeof(params), uint32_t(grid), 1);
            }
        }
        if (params.nan == uint32_t(CONV_ALGO_FORWARD_LOCAL) && params.mode == VKDNN_CROSS_CORRELATION && params.groups == 1 && params.alpha != 0 && params.fc == params.c
            && params.kh == 3 && params.kw == 3 && params.ph == 1 && params.pw == 1 && params.sh == 2 && params.sw == 2 && params.dh == 1 && params.dw == 1
            && params.h == 2 * uint64_t(params.oh) && params.w == 2 * uint64_t(params.ow)
            && area <= UINT32_MAX && plane <= UINT32_MAX && params.n && params.c >= 16
            && plane <= xLimit / params.n / params.c && params.k && params.k <= wLimit / 9 / params.c
            && params.count <= UINT32_MAX - params.cOffset && spatialGroups && spatialGroups <= limits.maxComputeWorkGroupCount[0]
            && (params.k + stridePanelOutputs - 1) / stridePanelOutputs <= limits.maxComputeWorkGroupCount[1] && context->preserveFloat32
            && limits.maxComputeWorkGroupInvocations >= 128 && limits.maxComputeWorkGroupSize[0] >= 128
            && limits.maxComputeSharedMemorySize >= 16 * (stridePanelSpatial + stridePanelOutputs) * sizeof(float)
            && x->size <= limits.maxStorageBufferRange && w->size <= limits.maxStorageBufferRange && y->size <= limits.maxStorageBufferRange)
        {
            if (params.nan == uint32_t(CONV_ALGO_DIRECT) && std::getenv("VKDNN_EXPERIMENT_TAIL_PANEL") && routes.vendor == DeviceVendor::Amd && params.c >= 16 && params.k >= 32 && spatialGroups <= limits.maxComputeWorkGroupCount[0])
            {
                auto stage = params;
                return dispatchBuffers(context, buffers, 3, convolutionStrideForwardPanelSpirv, &stage, sizeof(stage), uint32_t(spatialGroups), (params.k + 31) / 32);
            }
            if (implementation < 0) { return chooseImplementation(); }
            const bool usePanel = implementation == 1;
            if (usePanel)
            {
                auto stage = params;
                stage.op = uint32_t(CONV_OP_SCALAR_WIDE);
                const uint64_t panels = spatialGroups * (params.k / stridePanelOutputs);
                uint32_t lanes = 0;
                const bool amdWideBlock = routes.vendor == DeviceVendor::Amd && params.c >= 32;
                if ((amdWideBlock || (area % stridePanelSpatial == 0 && params.c >= 128))
                    && params.c % 32 == 0 && params.k % 64 == 0
                    && panels <= 336 && limits.maxComputeSharedMemorySize >= 12288) { lanes = 128; }
                else if (area % stridePanelSpatial == 0 && params.c < 128 && params.c % 32 == 0 && params.k % 64 == 0
                    && panels >= 512 && limits.maxComputeSharedMemorySize >= 8192 && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeWorkGroupInvocations >= 256) { lanes = 256; }
                if (lanes && params.c % 32 == 0 && limits.maxComputeSharedMemorySize >= 32 * (stridePanelSpatial + lanes / 4) * sizeof(float))
                {
                    const uint64_t pairs = uint64_t(params.c) * params.k;
                    const uint64_t bytes = pairs * 9 * sizeof(float);
                    if (pairs / 128 <= limits.maxComputeWorkGroupCount[0] && bytes <= limits.maxStorageBufferRange && bytes <= plane * params.n * params.c * 2 * sizeof(float))
                    {
                        vkdnnMemory_t panel = nullptr;
                        auto status = packStrideWeights(context, w, x, params, params.bOffset, panel);
                        if (status != vkdnnSuccess)
                        {
                            return status;
                        }
                        if (panel)
                        {
                            vkdnnMemory_t packed[] = { x, panel, y };
                            stage.op = uint32_t(CONV_OP_SCALAR_TAIL);
                            stage.bOffset = 0;
                            return dispatchBuffers(context, packed, 3, convolutionStrideForwardPackedSpirv, &stage, sizeof(stage), uint32_t(spatialGroups), params.k / (lanes / 4), lanes);
                        }
                    }
                }
                if (lanes) { return dispatchBuffers(context, buffers, 3, convolutionStrideForwardBlockSpirv, &stage, sizeof(stage), uint32_t(spatialGroups), params.k / (lanes / 4), lanes); }
                // The generic panel masks reads and stores for the final partial channel tile.
                const uint32_t outputBlocks = (params.k + stridePanelOutputs - 1) / stridePanelOutputs;
                return dispatchBuffers(context, buffers, 3, convolutionStrideForwardPanelSpirv,
                    &stage, sizeof(stage), uint32_t(spatialGroups), outputBlocks);
            }
        }
        if (params.nan == uint32_t(CONV_ALGO_FORWARD_LOCAL) && params.groups == 1 && params.alpha != 0 && params.kh == 3 && params.kw == 3 && params.sh == 2 && params.sw == 2 && params.c % 8 == 0 && params.k % 8 == 0 && params.oh * params.ow % 64 == 0)
        {
            uint64_t groups = uint64_t(params.n) * (params.oh * params.ow / 64) * (params.k / 8);
            if (groups <= context->properties.limits.maxComputeWorkGroupCount[0])
            {
                auto stage = params;
                // Three resident tap rows, each holding 3 x C x 8 weights in 1024 shared elements.
                stage.op = params.c <= 1024 / (3 * 8) ? CONV_OP_IMPLICIT_DX_WIDE : CONV_OP_DX_WIDE;
                vkdnnMemory_t tiledBuffers[] = { x, w, y, y };
                return dispatchBuffers(context, tiledBuffers, 4, convolutionImplicitBackwardSpirv, &stage, sizeof(stage), uint32_t(groups), 1, stage.op == CONV_OP_IMPLICIT_DX_WIDE ? params.c : 0);
            }
        }
        if (params.nan == uint32_t(CONV_ALGO_FORWARD_LOCAL) && params.groups == 1 && params.alpha != 0 && params.kh == 1 && params.kw == 1 && params.sh == 1 && params.sw == 1 && params.ph == 0 && params.pw == 0 && params.c % 8 == 0 && params.k % 2 == 0 && params.h * params.w % 128 == 0)
        {
            auto stage = params;
            stage.op = uint32_t(CONV_OP_DX_PACKED);
            uint64_t groups = uint64_t(params.n) * (params.h * params.w / 128) * ((params.k + 7) / 8);
            uint32_t limit = context->properties.limits.maxComputeWorkGroupCount[0];
            if (groups <= limit)
            {
                vkdnnMemory_t pointBuffers[] = { x, w, y, y };
                return dispatchBuffers(context, pointBuffers, 4, convolutionImplicitBackwardSpirv, &stage, sizeof(stage), uint32_t(groups), 1);
            }
        }
        auto tiled = params;
        tiled.op = uint32_t(CONV_OP_DW_PANEL);
        uint64_t batches = params.count / (uint64_t(params.k) * params.oh * params.ow);
        uint64_t tileGroups = batches * ((uint64_t(params.oh) * params.ow + 15) / 16) * ((uint64_t(params.k) + 15) / 16);
        if (tileGroups > context->properties.limits.maxComputeWorkGroupCount[0]) { return vkdnnErrorNotSupported; }
        if (params.nan == uint32_t(CONV_ALGO_FORWARD_PANEL_BATCH) && params.alpha != 0)
        {
            uint64_t elements = uint64_t(params.oh) * params.ow * params.kh * params.kw;
            if (elements > UINT32_MAX) { return vkdnnErrorNotSupported; }
            size_t bytes = size_t(elements) * sizeof(uint32_t);
            if (bytes > context->properties.limits.maxStorageBufferRange) { return vkdnnErrorNotSupported; }
            if (auto error = reservePartial(context, bytes); error != vkdnnSuccess) { return error; }
            auto indexed = params;
            indexed.op = uint32_t(CONV_OP_EXPANDED_PANEL);
            indexed.count = uint32_t(elements);
            vkdnnMemory_t indexBuffers[] = { x, w, context->convolutionPartial };
            uint32_t limit = context->properties.limits.maxComputeWorkGroupCount[0];
            uint32_t indexGroups = uint32_t((elements + 63) / 64), indexRows = (indexGroups - 1) / limit + 1;
            if (indexRows > context->properties.limits.maxComputeWorkGroupCount[1]) { return vkdnnErrorNotSupported; }
            auto status = dispatchBuffers(context, indexBuffers, 3, convolutionTileSpirv, &indexed, sizeof(indexed), std::min(indexGroups, limit), indexRows);
            if (status != vkdnnSuccess) { return status; }
            vkdnnMemory_t indexedBuffers[] = { x, w, y, context->convolutionPartial };
            return dispatchBuffers(context, indexedBuffers, 4, convolutionPrecompSpirv, &tiled, sizeof(tiled), uint32_t(tileGroups), 1);
        }
        if (params.nan == uint32_t(CONV_ALGO_FORWARD_STRIDE2) && params.alpha != 0)
        {
            uint64_t elements = batches * params.oh * params.ow * params.fc * params.kh * params.kw;
            if (elements > UINT32_MAX) { return vkdnnErrorNotSupported; }
            size_t bytes = size_t(elements) * sizeof(float);
            if (bytes > context->properties.limits.maxStorageBufferRange) { return vkdnnErrorNotSupported; }
            if (auto error = reservePartial(context, bytes); error != vkdnnSuccess) { return error; }
            auto expanded = params;
            expanded.op = uint32_t(CONV_OP_EXPANDED);
            expanded.count = uint32_t(elements);
            expanded.cOffset = 0;
            vkdnnMemory_t expandBuffers[] = { x, w, context->convolutionPartial };
            uint32_t limit = context->properties.limits.maxComputeWorkGroupCount[0];
            uint32_t expandGroups = uint32_t((elements + 63) / 64);
            uint32_t expandRows = (expandGroups - 1) / limit + 1;
            if (expandRows > context->properties.limits.maxComputeWorkGroupCount[1]) { return vkdnnErrorNotSupported; }
            auto status = dispatchBuffers(context, expandBuffers, 3, convolutionTileSpirv, &expanded, sizeof(expanded), std::min(expandGroups, limit), expandRows);
            if (status != vkdnnSuccess) { return status; }
            buffers[0] = context->convolutionPartial;
            tiled.aOffset = 0;
        }
        return dispatchBuffers(context, buffers, 3, convolutionTileSpirv, &tiled, sizeof(tiled), uint32_t(tileGroups), 1);
    }
    bool pair3x3 = params.kh == 3 && params.kw == 3 && params.sh == 1 && params.sw == 1 && params.ph <= 1 && params.pw <= 1;
    bool pair5x5 = params.kh == 5 && params.kw == 5 && params.sh == 2 && params.sw == 2 && params.ph == 2 && params.pw == 2;
    bool firstTile = pair5x5 && params.c == 3;
    auto direct = params;
    if (params.op == uint32_t(ConvolutionOperation::Forward) && (pair3x3 || pair5x5)
        && params.dh == 1 && params.dw == 1 && params.groups == 1
        && params.mode == VKDNN_CROSS_CORRELATION && params.k % 2 == 0 && !firstTile && params.alpha != 0)
    {
        if (implementation < 0 && groups <= context->properties.limits.maxComputeWorkGroupCount[0]) { return chooseImplementation(); }
        direct.gamma = float(implementation != 0);
        if (implementation != 0) { groups = (params.count / 2 + 63u) / 64u; }
    }
    if (params.op == uint32_t(ConvolutionOperation::Forward) && pair5x5 && params.c == 3 && params.groups == 1
        && params.dh == 1 && params.dw == 1 && params.mode == VKDNN_CROSS_CORRELATION)
    {
        auto tiled = params;
        tiled.op = uint32_t(CONV_OP_DW_COMPACT);
        uint32_t batches = params.count / (params.k * params.oh * params.ow);
        groups = batches * ((params.oh * params.ow + 31) / 32) * ((params.k + 31) / 32);
        if (groups <= context->properties.limits.maxComputeWorkGroupCount[0])
        {
            if (params.fc == 3 && params.oh % 4 == 0 && params.ow % 8 == 0 && params.h == 2 * params.oh && params.w == 2 * params.ow
                && context->properties.limits.maxComputeWorkGroupInvocations >= 64
                && context->properties.limits.maxComputeWorkGroupSize[0] >= 64
                && context->properties.limits.maxComputeSharedMemorySize >= 3532)
            {
                if (implementation < 0 && params.alpha != 0) { return chooseImplementation(); }
                if (implementation != 0) { return dispatchBuffers(context, buffers, 3, convolutionFirstFwdSpirv,
                    &tiled, sizeof(tiled), groups, 1); }
            }
            return dispatchBuffers(context, buffers, 3, convolutionTileSpirv, &tiled,
                sizeof(tiled), groups, 1);
        }
        groups = (params.count + 63u) / 64u;
        if (params.k % 2 == 0)
        {
            direct.gamma = 1;
            groups = (params.count / 2 + 63u) / 64u;
        }
    }
    if (params.op == CONV_OP_POOL && params.mode != VKDNN_POOLING_MAX && params.ph == 0 && params.pw == 0 && params.kh == params.h && params.kw == params.w && params.nan == NAN_SUPPRESS && params.alpha == 1 && params.beta == 0 && context->preserveFloat32)
    {
        const auto& limits = context->properties.limits;
        const uint32_t area = params.h * params.w;
        bool wide = ((area | params.aOffset | params.cOffset) & 3) == 0;
        uint32_t count = wide ? params.count / 4 : params.count;
        uint32_t blocks = (count - 1) / 128 + 1;
        if (blocks <= limits.maxComputeWorkGroupCount[0] && limits.maxComputeWorkGroupSize[0] >= 128 && limits.maxComputeWorkGroupInvocations >= 128)
        {
            uint32_t push[] = { count, wide ? area / 4 : area, params.aOffset, params.bOffset, params.cOffset, 0, 0 };
            return dispatchBuffers(context, buffers, 3, poolBackwardWideSpirv, push, sizeof(push), blocks, 1,
                wide ? POOL_AVG_GLOBAL_DX_VECTOR : POOL_AVG_GLOBAL_DX_SCALAR);
        }
    }
    if (params.op == CONV_OP_POOL && params.mode != VKDNN_POOLING_MAX && params.nan == NAN_SUPPRESS && params.oh == 1 && params.ow == 1 && params.kh == params.h && params.kw == params.w && params.ph == 0 && params.pw == 0 && (params.h * params.w) % 512 == 0 && params.count / 512 <= context->properties.limits.maxComputeWorkGroupCount[0])
    {
        direct.op = uint32_t(CONV_OP_BATCH_SPAN);
        groups = params.count / 512;
        groupsY = 1;
    }
    if (params.op == CONV_OP_POOL && params.mode != VKDNN_POOLING_MAX && params.nan == NAN_SUPPRESS && params.alpha == 1
        && (params.beta == 0 || params.beta == 1) && context->preserveFloat32
        && params.kw == 2 && params.kh >= 2 && params.kh <= 8 && params.sw == 2 && params.sh == params.kh && params.ph == 0 && params.pw == 0
        && params.h == params.kh * params.oh && params.w == 2 * params.ow && params.w % 4 == 0
        && params.aOffset % 4 == 0 && params.bOffset % 2 == 0 && params.cOffset % 4 == 0)
    {
        constexpr uint32_t lanes = 128;
        const auto& limits = context->properties.limits;
        // Each invocation distributes two adjacent output gradients across the entire window height.
        const uint32_t pairs = params.count / (4 * params.kh);
        uint32_t groups = (pairs + lanes - 1) / lanes;
        if (groups <= limits.maxComputeWorkGroupCount[0] && limits.maxComputeWorkGroupInvocations >= lanes && limits.maxComputeWorkGroupSize[0] >= lanes)
        {
            uint32_t push[] = { pairs, params.w / 4, params.aOffset / 4, params.bOffset / 2, params.cOffset / 4,
                uint32_t(params.beta != 0), params.kh };
            const uint32_t mode = params.kh == 2 ? POOL_AVG_DX_2X2 : POOL_AVG_DX_VERTICAL;
            return dispatchBuffers(context, buffers, 3, poolBackwardWideSpirv, push, sizeof(push), groups, 1, mode);
        }
    }
    // Specialize the window geometry and share maximum indices within each tile.
    if (params.op == CONV_OP_POOL && params.mode <= VKDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING && !params.nan && params.alpha == 1 && (params.beta == 0 || params.beta == 1) && context->preserveFloat32
        && (params.sh > 2 || params.sw > 2) && params.kh <= params.sh + 2 && params.kw <= params.sw + 2 && params.sh <= 16 && params.sw <= 16
        && params.h <= 65535 && params.w <= 65535 && params.ph < params.kh && params.pw < params.kw)
    {
        const auto& limits = context->properties.limits;
        const uint32_t planes = params.count / (params.h * params.w);
        // Pair neighboring stride cells only when enough independent workgroups remain.
        const bool aligned = params.mode == VKDNN_POOLING_MAX && params.sh >= 12 && params.sw >= 12 && params.kh * params.kw >= 196;
        uint32_t columns = (params.w + 15) / 16, rows = (params.h + 15) / 16;
        uint32_t variant = params.mode == VKDNN_POOLING_MAX ? POOL_OVERLAP_MAX_TILE_BACKWARD : POOL_OVERLAP_AVERAGE_TILE_BACKWARD;
        if (aligned)
        {
            columns = (params.w + params.pw + params.sw - 1) / params.sw;
            rows = (params.h + params.ph + params.sh - 1) / params.sh;
            const uint32_t pairedColumns = (columns + 1) / 2, pairedRows = (rows + 1) / 2;
            variant = POOL_OVERLAP_MAX_CELL_BACKWARD;
            if (uint64_t(pairedColumns) * pairedRows * planes >= 512)
            {
                columns = pairedColumns;
                rows = pairedRows;
                variant = POOL_OVERLAP_MAX_PAIRED_BACKWARD;
            }
        }
        const uint32_t tiles = columns * rows;
        if (tiles <= limits.maxComputeWorkGroupCount[0] && planes <= limits.maxComputeWorkGroupCount[1] && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeWorkGroupInvocations >= 256)
        {
            uint32_t push[] = { params.w, params.h, params.aOffset, params.bOffset, params.cOffset, uint32_t(params.beta != 0), variant, params.oh, params.ow, params.ph, params.pw };
            return dispatchBuffers(context, buffers, 3, poolMaxOverlapSpirv, push, sizeof(push), tiles, planes, params.sh | (params.sw << 8) | (params.kh << 16) | (params.kw << 24));
        }
    }
    const bool smallValid = params.op == CONV_OP_POOL && deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Nvidia
        && params.mode == VKDNN_POOLING_MAX && params.nan == NAN_SUPPRESS && params.alpha == 1 && params.beta == 0 && params.kw == 3 && params.kh == 3
        && params.sw == 2 && params.sh == 2 && !params.ph && !params.pw && params.h <= 16 && params.w <= 16
        && params.count / (params.h * params.w) % 4 == 0;
    if (!smallValid && params.op == CONV_OP_POOL && params.mode == VKDNN_POOLING_MAX && params.nan == NAN_SUPPRESS && params.alpha == 1 && params.beta == 0 && params.kw == 3 && params.kh == 3 && params.sw == 2 && params.sh == 2 && ((params.pw == 1 && params.ph == 1 && (params.w + 1) / 2 == params.ow && (params.h + 1) / 2 == params.oh) || (params.pw == 0 && params.ph == 0 && (params.w - 1) / 2 == params.ow && (params.h - 1) / 2 == params.oh)) && context->preserveFloat32)
    {
        const auto& limits = context->properties.limits;
        const uint32_t planes = params.count / (params.h * params.w);
        const uint32_t tiles = ((params.ow + 16 - params.pw) / 16) * ((params.oh + 16 - params.ph) / 16);
        if (tiles <= limits.maxComputeWorkGroupCount[0] && planes <= limits.maxComputeWorkGroupCount[1] && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeWorkGroupInvocations >= 256)
        {
            uint32_t push[11] = { params.w, params.h, params.aOffset, params.bOffset, params.cOffset, 0, params.pw == 0 ? POOL_OVERLAP_MAX_3X3_VALID_BACKWARD : POOL_OVERLAP_MAX_3X3_PADDED_BACKWARD };
            return dispatchBuffers(context, buffers, 3, poolMaxOverlapSpirv, push, sizeof(push), tiles, planes);
        }
    }
    if (params.op == CONV_OP_POOL && params.mode == VKDNN_POOLING_MAX && params.nan == NAN_SUPPRESS && params.alpha == 1 && (params.beta == 0 || params.beta == 1)
        && params.kh == 5 && params.kw == 5 && params.sh == 1 && params.sw == 1 && params.ph == 2 && params.pw == 2
        && params.w <= 24 && params.h <= 24 && params.w == params.ow && params.h == params.oh)
    {
        const auto& limits = context->properties.limits;
        const uint32_t planes = params.count / (params.w * params.h);
        if (planes <= limits.maxComputeWorkGroupCount[0] && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeWorkGroupInvocations >= 256)
        {
            uint32_t push[11] = { params.w, params.h, params.aOffset, params.bOffset, params.cOffset, uint32_t(params.beta == 1), POOL_OVERLAP_MAX_5X5_BACKWARD };
            return dispatchBuffers(context, buffers, 3, poolMaxOverlapSpirv, push, sizeof(push), planes, 1);
        }
    }
    // Reuse each overlapping window's winner or scaled gradient within a tile.
    if (params.op == CONV_OP_POOL && context->preserveFloat32
        && (deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Amd || deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Nvidia)
        && params.mode <= VKDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING && !params.nan && params.alpha == 1 && params.beta == 0
        && params.kh >= 2 && params.kh <= 5 && params.kw >= 2 && params.kw <= 5
        && params.sh <= 2 && params.sw <= 2 && (params.kh > params.sh || params.kw > params.sw)
        && params.ph < params.kh && params.pw < params.kw && params.h <= 65535 && params.w <= 65535)
    {
        const auto& limits = context->properties.limits;
        const uint32_t planes = params.count / (params.h * params.w);
        const bool compact = smallValid || (params.h <= 8 && params.w <= 8 && planes % 4 == 0);
        const bool dense = deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Nvidia && !compact
            && params.mode == VKDNN_POOLING_MAX && params.sh == 1 && params.sw == 1 && params.kh == 3 && params.kw == 3
            && params.ph == 1 && params.pw == 1 && params.h <= 16 && params.w <= 32;
        const bool plane = smallValid || dense || (deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Nvidia && !compact && params.mode == VKDNN_POOLING_MAX && params.sh == 2 && params.sw == 2 && params.kh == 3 && params.kw == 5 && params.ph == 1 && params.pw == 2 && params.h <= 32 && params.w <= 32);
        const uint32_t tiles = plane ? 1 : ((params.h + 15) / 16) * ((params.w + 15) / 16);
        const uint32_t batches = compact ? planes / 4 : planes;
        if (tiles <= limits.maxComputeWorkGroupCount[0] && batches <= limits.maxComputeWorkGroupCount[1]
            && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeWorkGroupInvocations >= 256
            && limits.maxComputeSharedMemorySize >= (dense ? 18 * 34 : 4 * 12 * 12) * 8)
        {
            static constexpr uint32_t tile32[] =
#include "pool_gradient_tile_spv.inc"
                ;
            static constexpr uint32_t tile64[] =
#include "pool_gradient_tile_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary tile[] = { tile32, tile64 };
            const uint32_t geometry = params.sh | (params.sw << 4) | (params.kh << 8) | (params.kw << 12) | (params.mode << 16) | (uint32_t(compact) << 18);
            uint32_t push[] = { params.h, params.w, params.oh, params.ow, params.ph, params.pw, params.aOffset, params.bOffset, params.cOffset };
            static constexpr uint32_t plane32[] =
#include "pool_gradient_plane_spv.inc"
                ;
            static constexpr uint32_t plane64[] =
#include "pool_gradient_plane_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary planeCode[] = { plane32, plane64 };
            return dispatchBuffers(context, buffers, 3, plane ? planeCode : tile, push, sizeof(push), tiles, batches, geometry);
        }
    }
    if (params.op == CONV_OP_POOL && params.mode == VKDNN_POOLING_MAX && params.alpha == 1 && params.beta == 0 && !params.nan && context->preserveFloat32
        && deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Nvidia && params.kw == 2 && params.kh == 2
        && params.sw == 2 && params.sh == 2 && !params.pw && !params.ph && params.w == 2 * params.ow && params.h == 2 * params.oh
        && ((params.w | params.aOffset | params.cOffset) & 3) == 0 && params.bOffset % 2 == 0 && (params.count / 8 + 63) / 64 <= context->properties.limits.maxComputeWorkGroupCount[0])
    {
        uint32_t push[] = { params.count / 8, params.w, params.aOffset / 4, params.bOffset / 2, params.cOffset / 4, 1, 1 };
        return dispatchBuffers(context, buffers, 3, poolPairSpirv, push, sizeof(push), (push[0] + 63) / 64, 1, 0xc0000000u | (params.w / 4));
    }
    if (params.op == CONV_OP_POOL && params.mode != VKDNN_POOLING_MAX && params.alpha == 1 && params.beta == 0 && params.nan == NAN_SUPPRESS && params.kw == 2 && params.kh == 2 && params.sw == 2 && params.sh == 2 && params.pw == 0 && params.ph == 0 && params.w == 2 * params.ow && params.h == 2 * params.oh && params.w % 4 == 0 && params.aOffset % 4 == 0 && params.bOffset % 2 == 0 && params.cOffset % 2 == 0 && (params.count / 8 + 63) / 64 <= context->properties.limits.maxComputeWorkGroupCount[0])
    {
        uint32_t push[] = { params.count / 8, params.w, params.aOffset / 4, params.bOffset / 2, params.cOffset / 2, 1, 0 };
        return dispatchBuffers(context, buffers, 3, poolPairSpirv, push, sizeof(push), (push[0] + 63) / 64, 1);
    }
    if (params.op == CONV_OP_POOL && (params.mode == VKDNN_POOLING_MAX || params.nan == NAN_SUPPRESS) && params.kh == 2 && params.kw == 2
        && params.sh == 2 && params.sw == 2 && params.ph == 0 && params.pw == 0)
    {
        uint32_t windows = (params.count / (params.h * params.w)) * ((params.h + 1) / 2) * ((params.w + 1) / 2);
        groups = (windows + 63u) / 64u;
    }
    if ((params.op == uint32_t(ConvolutionOperation::BackwardFilter) || params.op == uint32_t(ConvolutionOperation::Bias)) && params.count <= 65535)
    {
        groups = params.count;
    }
    if (params.op == CONV_OP_SOFTMAX_BACKWARD)
    {
        groups = params.n;
        if (params.mode == VKDNN_SOFTMAX_MODE_CHANNEL) { groups *= params.h * params.w; }
        uint32_t spatial = params.h * params.w;
        const bool channel = params.mode == VKDNN_SOFTMAX_MODE_CHANNEL && spatial > 1;
        const uint32_t length = channel ? params.c : params.c * spatial;
        if (useSoftmaxStrips(context, groups, length, channel, params.alpha))
        {
            return dispatchSoftmaxStrips(context, buffers, false, params.nan == VKDNN_SOFTMAX_LOG, groups, length,
                channel ? spatial : 1u, params.aOffset, params.bOffset, params.cOffset, params.alpha, params.beta);
        }
        if (!channel && params.alpha != 0 && (params.nan == VKDNN_SOFTMAX_ACCURATE || deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Nvidia))
        {
            uint32_t width = params.c * spatial;
            if (params.nan == VKDNN_SOFTMAX_ACCURATE && useSoftmaxLongRow(context, groups, width, params.alpha, params.beta))
            {
                uint32_t push[] = { width, params.aOffset, params.bOffset, params.cOffset, 1 };
                return dispatchBuffers(context, buffers, 3, softmaxLongRowSpirv, push, sizeof(push), groups, 1);
            }
            if (useSoftmaxSubgroup(context, groups, width, params.aOffset | params.bOffset | params.cOffset))
            {
                return dispatchSoftmaxSubgroup(context, buffers, true, params.nan == VKDNN_SOFTMAX_LOG, groups, width, params.aOffset, params.bOffset, params.cOffset, params.alpha, params.beta);
            }
        }
        const auto& properties = context->properties;
        uint32_t limit = properties.limits.maxComputeWorkGroupCount[0];
        if (groups > limit)
        {
            groupsY = (groups - 1u) / limit + 1u;
            groups = limit;
        }
    }
    return dispatchBuffers(context, buffers, 3, convolutionSpirv, &direct, sizeof(direct), groups, groupsY);
}

static constexpr uint32_t biasChunkElements = 2048;
static constexpr uint32_t biasPartialCapacity = 32768;

static vkdnnError_t convolutionCandidate(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y,
    const ConvolutionParams& params, uint32_t route, int implementation,
    bool scalarOutput, bool allowTuning)
{
    uint32_t partitions = 1;
    if (params.op == uint32_t(ConvolutionOperation::Bias)) { partitions = route; }
    if (params.op == uint32_t(ConvolutionOperation::BackwardFilter)) { partitions = filterPartitions(route); }
    const ConvolutionPlan plan{ route, partitions };
    return convolutionCandidate(context, x, w, y, params, plan, implementation, scalarOutput, allowTuning);
}

static vkdnnError_t convolutionBiasChunks(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t y,
    const ConvolutionParams& params, uint32_t planeElements, uint32_t chunksPerPlane, uint32_t chunksPerChannel)
{
    if (!context->biasPartial)
    {
        auto status = allocateMemory(context, &context->biasPartial, biasPartialCapacity * sizeof(float));
        if (status != vkdnnSuccess) { return status; }
    }
    const uint32_t chunk[] = { planeElements, params.k, params.aOffset, chunksPerPlane, chunksPerChannel };
    vkdnnMemory_t partial[] = { x, x, context->biasPartial };
    auto status = dispatchBuffers(context, partial, 3, convolutionBiasChunkSpirv,
        chunk, sizeof(chunk), chunksPerChannel, params.k);
    if (status != vkdnnSuccess) { return status; }
    const struct
    {
        uint32_t chunksPerChannel, outputOffset;
        float alpha, beta;
    } merge{ chunksPerChannel, params.cOffset, params.alpha, params.beta };
    vkdnnMemory_t output[] = { context->biasPartial, y };
    return dispatchBuffers(context, output, 2, convolutionBiasMergeSpirv,
        &merge, sizeof(merge), params.k, 1);
}
vkdnnError_t vkdnn::convolutionBuffers(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& params,
    std::vector<std::pair<uint32_t, double>>* timings, bool fastFind, bool bestOnly, bool forwardTuning)
{
#if defined(VKDNN_GPU_LABELS) || defined(VKDNN_STAGE_PROFILE)
    struct LabelScope
    {
        std::string previous = std::move(convolutionLabel);
        ~LabelScope() { convolutionLabel = std::move(previous); }
    } labelScope;
    convolutionLabel = "conv;direction=" + std::to_string(params.op) + ";selector=" + std::to_string(params.nan)
        + ";find=" + std::to_string(timings != nullptr);
#endif
    if (!timings)
    {
        if (params.op == CONV_OP_ELEMENTWISE && params.mode <= VKDNN_OP_TENSOR_MUL && params.gamma == 1 && params.delta == 1 && params.beta == 0 && params.c == params.k && context->preserveFloat32 && context->properties.limits.maxComputeWorkGroupSize[0] >= 128 && context->properties.limits.maxComputeWorkGroupInvocations >= 128)
        {
            bool plane = params.h == 1 && params.w == 1;
            if (!plane && params.h == 1 && params.w == params.ow && params.oh > 1 && params.n == 1 && params.mode == VKDNN_OP_TENSOR_ADD)
            {
                uint32_t groups = (params.count - 1) / 512 + 1;
                uint32_t grid = std::min(groups, context->properties.limits.maxComputeWorkGroupCount[0]);
                vkdnnMemory_t io[] = { x, w, y };
                uint32_t push[] = { params.count, params.ow, params.c, params.aOffset, params.bOffset, params.cOffset, params.nan, params.oh };
                return dispatchBuffers(context, io, 3, channelElementwiseSpirv, push, sizeof(push), grid, (groups - 1) / grid + 1, CHANNEL_ADD_ROWS);
            }
            if (plane || (params.h == params.oh && params.w == params.ow))
            {
                uint32_t width = plane ? params.oh * params.ow : 1;
                uint32_t cycle = params.n * params.c * params.h * params.w;
                uint32_t groups = (params.count - 1) / 512 + 1;
                uint32_t grid = std::min(groups, context->properties.limits.maxComputeWorkGroupCount[0]);
                vkdnnMemory_t io[] = { x, w, y };
                uint32_t push[] = { params.count, width, cycle, params.aOffset, params.bOffset, params.cOffset, params.nan, 0 };
                const bool add = params.mode == VKDNN_OP_TENSOR_ADD;
                uint32_t variant = add ? CHANNEL_ADD : CHANNEL_MULTIPLY;
                if (!plane && cycle == params.count && ((params.count | params.aOffset | params.bOffset | params.cOffset) & 3u) == 0)
                {
                    variant = add ? CHANNEL_ADD_VECTOR : CHANNEL_MULTIPLY_VECTOR;
                    // When the right operand is reused, start near the end visited last.
                    // The low bit records direction. The rest is only a locality hint:
                    // collisions and concurrent updates cannot affect indexing or results.
                    if (params.count >= 4194304)
                    {
                        const uintptr_t key = (reinterpret_cast<uintptr_t>(w) ^ uintptr_t(params.bOffset)) & ~uintptr_t(1);
                        const uintptr_t prev = context->denseInputHint.load(std::memory_order_relaxed);
                        const uint32_t reverse = uint32_t(prev == key);
                        context->denseInputHint.store(key | reverse, std::memory_order_relaxed);
                        push[7] = reverse;
                    }
                }

                return dispatchBuffers(context, io, 3, channelElementwiseSpirv, push, sizeof(push), grid, (groups - 1) / grid + 1, variant);
            }
        }
        if (params.op == CONV_OP_ELEMENTWISE && params.mode == VKDNN_OP_TENSOR_MUL && params.gamma == 1 && params.delta == 1 && params.beta == 0 && params.c == params.k && ((params.h == params.oh && params.w == params.ow) || (params.h == 1 && params.w == 1)) && uint64_t(params.n) * params.k * params.oh * params.ow == params.count && params.count % 512 == 0 && params.count / 512 <= context->properties.limits.maxComputeWorkGroupCount[0])
        {
            auto mul = params;
            mul.op = CONV_OP_MULTIPLY_VECTOR;
            vkdnnMemory_t io[] = { x, w, y };
            return dispatchBuffers(context, io, 3, convolutionSpirv, &mul, sizeof(mul), params.count / 512, 1);
        }
        if (params.op == CONV_OP_ELEMENTWISE && params.mode == VKDNN_OP_TENSOR_ADD && params.gamma == 1 && params.delta == 1 && params.beta == 0 && params.c == params.k && params.h == params.oh && params.w == params.ow && uint64_t(params.n) * params.c * params.h * params.w == params.count && params.count >= 512 && params.count % 512 == 0 && params.count / 512 <= context->properties.limits.maxComputeWorkGroupCount[0])
        {
            auto sum = params;
            sum.op = CONV_OP_ADD_VECTOR;
            vkdnnMemory_t buffers[] = { x, w, y };
            return dispatchBuffers(context, buffers, 3, convolutionSpirv, &sum, sizeof(sum), params.count / 512, 1);
        }
        // Same-shape ADD with PROPAGATE_NAN: the old destination is not an input.
        if (params.op == CONV_OP_ELEMENTWISE && params.mode == VKDNN_OP_TENSOR_ADD && params.nan == NAN_PROPAGATE && params.gamma == 0 && params.delta == 1 && params.beta == 0 && params.c == params.k && params.h == params.oh && params.w == params.ow && uint64_t(params.n) * params.c * params.h * params.w == params.count && params.count % 512 == 0 && params.count / 512 <= context->properties.limits.maxComputeWorkGroupCount[0])
        {
            auto run = [&](bool specialized, vkdnnMemory_t out, size_t offset)
            {
                if (!specialized)
                {
                    auto p = params;
                    p.cOffset = uint32_t(offset);
                    return convolutionCandidate(context, x, w, out, p, 1);
                }
                ComputeParams copy{};
                copy.op = COMPUTE_COPY;
                copy.alpha = params.delta;
                copy.beta = 0.0f;
                copy.xOffset = params.bOffset;
                copy.yOffset = uint32_t(offset);
                vkdnnMemory_t buffers[] = { w, out };
                return dispatchBuffers(context, buffers, 2, forwardSpirv, &copy, sizeof(copy), params.count / 512, 1);
            };
            if (params.count / 64 > context->properties.limits.maxComputeWorkGroupCount[0]) { return run(true, y, params.cOffset); }
            ConvolutionCandidates routes;
            routes.add(ELEMENTWISE_GENERAL);
            routes.add(ELEMENTWISE_COPY);
            return measuredConvolution(context, { 5, params.count, params.c, params.oh, params.ow, uint32_t(context->asynchronous) }, y, params.cOffset, size_t(params.count) * 4, false, routes, [&](const ConvolutionPlan& plan, vkdnnMemory_t out, size_t offset)
                {
                    return run(plan.algorithm == ELEMENTWISE_COPY, out, offset);
                },
                32, 1);
        }
        if (context->properties.vendorID == 0x1002 && params.op == uint32_t(ConvolutionOperation::Bias) && params.oh == 1 && params.ow == 1
            && params.count == params.k && params.k >= 1024 && params.k % 16 == 0 && params.n >= 16 && params.n <= 128
            && params.alpha == 1 && params.beta == 0 && context->preserveFloat32
            && context->properties.limits.maxComputeWorkGroupSize[0] >= 256 && context->properties.limits.maxComputeWorkGroupInvocations >= 256
            && context->properties.limits.maxComputeSharedMemorySize >= 1024 && params.k / 16 <= context->properties.limits.maxComputeWorkGroupCount[0])
        {
            static constexpr uint32_t reduce32[] =
#include "bias_column_reduce_spv.inc"
                ;
            static constexpr uint32_t reduce64[] =
#include "bias_column_reduce_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary columns[] = { reduce32, reduce64 };
            uint32_t push[] = { params.n, params.k, params.aOffset, params.cOffset };
            vkdnnMemory_t io[] = { x, y };
            return dispatchBuffers(context, io, 2, columns, push, sizeof(push), params.k / 16, 1);
        }
        if (params.op == uint32_t(ConvolutionOperation::Bias) && params.oh == 1 && params.ow == 1 && params.count == params.k && params.k >= 1024 && params.n <= 128 && params.alpha == 1 && params.beta == 0 && context->preserveFloat32 && context->properties.limits.maxComputeWorkGroupSize[0] >= 128 && context->properties.limits.maxComputeWorkGroupInvocations >= 128 && (params.k - 1) / 128 < context->properties.limits.maxComputeWorkGroupCount[0])
        {
            uint32_t push[] = { params.k, params.n, 0, params.aOffset, 0, params.cOffset, 0, 0 };
            vkdnnMemory_t io[] = { x, x, y };
            return dispatchBuffers(context, io, 3, channelElementwiseSpirv, push, sizeof(push), (params.k - 1) / 128 + 1, 1, CHANNEL_ROW_SUM);
        }
        // Bound the second reduction and the temporary buffer for long linear bias gradients.
        const bool splitBias = params.n <= 65536 || (params.n <= 1048576 && uint64_t(params.n) * params.k <= 256ull * 1024 * 1024 && (params.n - 1) / 64 < context->properties.limits.maxComputeWorkGroupCount[1]);
        if (params.op == uint32_t(ConvolutionOperation::Bias) && params.oh == 1 && params.ow == 1 && params.k == params.count && params.k >= 64 && params.k <= 4096 && params.n >= 1024 && splitBias && params.alpha == 1 && params.beta == 0 && context->preserveFloat32 && context->properties.limits.maxComputeWorkGroupSize[0] >= 128 && context->properties.limits.maxComputeWorkGroupInvocations >= 128)
        {
            uint32_t parts = (params.n + 63) / 64;
            const bool longRows = params.n > 65536;
            const uint32_t intermediate = longRows ? (parts + 63) / 64 : 0;
            size_t bytes = size_t(parts + intermediate) * params.k * sizeof(float);
            if (bytes <= context->properties.limits.maxStorageBufferRange)
            {
                if (auto error = reservePartial(context, bytes, PartialPolicy::AllowEmpty); error != vkdnnSuccess) { return error; }
                if (auto scratch = context->convolutionPartial)
                {
                    uint32_t push[] = { params.k, params.n, 0, params.aOffset, 0, 0, 0, 0 };
                    vkdnnMemory_t buffers[] = { x, x, scratch };
                    auto status = dispatchBuffers(context, buffers, 3, channelElementwiseSpirv, push, sizeof(push), (params.k + 31) / 32, parts, longRows && params.k % 32 == 0 && params.n % 64 == 0 ? CHANNEL_ROW_SUM_ALIGNED : CHANNEL_ROW_SUM_TILE);
                    if (status != vkdnnSuccess) { return status; }
                    uint32_t finalOffset = 0;
                    if (longRows)
                    {
                        finalOffset = parts * params.k;
                        uint32_t reduce[] = { params.k, parts, 0, 0, 0, finalOffset, 0, 0 };
                        vkdnnMemory_t partials[] = { scratch, scratch, scratch };
                        status = dispatchBuffers(context, partials, 3, channelElementwiseSpirv, reduce, sizeof(reduce), (params.k + 31) / 32, intermediate, CHANNEL_ROW_SUM_TILE);
                        if (status != vkdnnSuccess) { return status; }
                        parts = intermediate;
                    }
                    uint32_t finalPush[] = { params.k, parts, 0, finalOffset, 0, params.cOffset, 0, 0 };
                    vkdnnMemory_t out[] = { scratch, scratch, y };
                    return dispatchBuffers(context, out, 3, channelElementwiseSpirv, finalPush, sizeof(finalPush), (params.k + 7) / 8, 1, CHANNEL_ROW_SUM_FINAL);
                }
            }
        }
        const uint32_t biasChannels = params.k >= 8192 && params.n <= 512 ? 32 : 8;
        // Reduce adjacent channels together for row-major linear gradients.
        if (params.op == uint32_t(ConvolutionOperation::Bias) && params.oh == 1 && params.ow == 1 && params.count == params.k && params.k >= 512 && params.n >= 128 && params.alpha == 1 && params.beta == 0 && context->preserveFloat32 && (params.k - 1) / biasChannels < context->properties.limits.maxComputeWorkGroupCount[0] && context->properties.limits.maxComputeWorkGroupInvocations >= 256 && context->properties.limits.maxComputeWorkGroupSize[0] >= 256)
        {
            static constexpr uint32_t code32[] =
#include "convolution_bias_rows_spv.inc"
                ;
            static constexpr uint32_t code64[] =
#include "convolution_bias_rows_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary code[] = { code32, code64 };
            vkdnnMemory_t buffers[] = { x, w, y };
            return dispatchBuffers(context, buffers, 3, code, &params, sizeof(params), (params.k - 1) / biasChannels + 1, 1, biasChannels);
        }
        if (params.op == uint32_t(ConvolutionOperation::Bias) && params.alpha != 0 && params.count <= 8 && context->biasChunkSupported && context->preserveFloat32)
        {
            const auto& limits = context->properties.limits;
            const uint32_t planeElements = params.oh * params.ow;
            const uint32_t chunksPerPlane = (planeElements + biasChunkElements - 1) / biasChunkElements;
            const uint64_t chunksPerChannel = uint64_t(params.n) * chunksPerPlane;
            // Leave short or already wide reductions on the original dispatch.
            if (planeElements >= biasChunkElements && uint64_t(params.n) * planeElements >= 256 * 1024
                && chunksPerChannel * params.count <= biasPartialCapacity
                && chunksPerChannel <= limits.maxComputeWorkGroupCount[0]
                && params.k <= std::min(limits.maxComputeWorkGroupCount[0], limits.maxComputeWorkGroupCount[1])
                && limits.maxComputeWorkGroupInvocations >= 128 && limits.maxComputeWorkGroupSize[0] >= 128
                && limits.maxComputeSharedMemorySize >= 4 * sizeof(float) && limits.maxStorageBufferRange >= biasPartialCapacity * sizeof(float))
            {
                return convolutionBiasChunks(context, x, y, params, planeElements, chunksPerPlane, uint32_t(chunksPerChannel));
            }
        }
        const int implementation = -1;
        const bool allowTuning = forwardTuning;
        uint32_t candidate = uint32_t(CONV_ALGO_DIRECT);
        if ((params.op == uint32_t(ConvolutionOperation::BackwardData) || params.op == uint32_t(ConvolutionOperation::BackwardFilter)) && params.nan) { candidate = params.nan; }
        if (params.op == uint32_t(ConvolutionOperation::Forward) && (params.nan == CONV_ALGO_POINT_PANEL || params.nan == CONV_ALGO_POINT_BATCH)) { candidate = params.nan; }
        if (params.op == uint32_t(ConvolutionOperation::Bias) && params.count <= 256 && uint64_t(params.n) * params.oh * params.ow >= 8192)
        {
            candidate = 32;
            if (params.count <= 8 && uint64_t(params.n) * params.oh * params.ow >= 65536) { candidate = 64; }
        }
        if (params.op == uint32_t(ConvolutionOperation::Bias) && candidate > 1 && params.alpha != 0 && uint64_t(params.oh) * params.ow == 2u * 64 * candidate)
        {
            return measuredRoute(context, { MEASURED_ROUTE_CONVOLUTION_POINT, params.n, params.k, params.oh, params.ow, candidate, uint32_t(params.beta != 0), uint32_t(context->asynchronous) }, y, params.cOffset, size_t(params.count) * 4, params.beta != 0, [&](bool specialized, vkdnnMemory_t out, size_t offset)
                {
                    auto p = params;
                    p.cOffset = uint32_t(offset);
                    p.mode = uint32_t(specialized);
                    return convolutionCandidate(context, x, w, out, p, candidate);
                },
                2, 32, true, 1);
        }
#if defined(VKDNN_PROFILE) && defined(VKDNN_TRACE_CONVOLUTION)
        activeConvolution = "gpu.executed;op=" + std::to_string(params.op) + ";selector=" + std::to_string(params.nan)
            + ";candidate=" + std::to_string(candidate) + ";n=" + std::to_string(params.n) + ";c=" + std::to_string(params.c)
            + ";h=" + std::to_string(params.h) + ";w=" + std::to_string(params.w) + ";k=" + std::to_string(params.k);
        auto sequence = ++convolutionSequence;
        activeConvolution += ";id=" + std::to_string(sequence);
        std::fflush(stdout);
        std::fprintf(stderr, "VKEXEC,%llu\n", static_cast<unsigned long long>(sequence));
        firstConvolutionStage = true;
#ifdef VKDNN_H8_FINITE_PROBE
        static thread_local bool foundNonfinite = false;
        bool probe = !foundNonfinite && params.op == uint32_t(ConvolutionOperation::BackwardData) && params.nan == uint32_t(CONV_ALGO_FORWARD_PANEL);
        auto inspect = [&](const char* name, vkdnnMemory_t memory, size_t offset, size_t count)
        {
            std::vector<float> values(count);
            auto status = copyDtoH(context, values.data(), memory, offset * sizeof(float), count * sizeof(float));
            if (status != vkdnnSuccess) { return status; }
            auto bad = std::find_if(values.begin(), values.end(), [](float value)
                {
                    return !std::isfinite(value);
                });
            if (bad != values.end()) { foundNonfinite = true; }
            std::fprintf(stderr, "VKH8,%llu,%s,%zu,%td\n", static_cast<unsigned long long>(sequence), name, count, bad == values.end() ? ptrdiff_t(-1) : bad - values.begin());
            return status;
        };
        if (probe)
        {
            auto status = inspect("dy", w, params.bOffset, size_t(params.n) * params.k * params.oh * params.ow);
            if (status == vkdnnSuccess) { status = inspect("weights", x, params.aOffset, size_t(params.k) * params.fc * params.kh * params.kw); }
            if (status == vkdnnSuccess && params.beta != 0) { status = inspect("dx_before", y, params.cOffset, params.count); }
            if (status != vkdnnSuccess)
            {
                activeConvolution.clear();
                return status;
            }
        }
#endif
        auto result = convolutionCandidate(context, x, w, y, params, candidate, implementation, false, allowTuning);
#ifdef VKDNN_H8_FINITE_PROBE
        if (probe && result == vkdnnSuccess) { result = inspect("dx", y, params.cOffset, params.count); }
#endif
        activeConvolution.clear();
        return result;
#else
        return convolutionCandidate(context, x, w, y, params, candidate, implementation, false, allowTuning);
#endif
    }
    uint64_t length = params.n * uint64_t(params.oh) * params.ow;
    uint32_t splits = 1;
    if (params.count <= 256 && (params.op == uint32_t(ConvolutionOperation::BackwardFilter) || params.op == uint32_t(ConvolutionOperation::Bias)) && length >= 8192) { splits = 32; }
    bool winogradBackward = (params.op == uint32_t(ConvolutionOperation::BackwardData) || params.op == uint32_t(ConvolutionOperation::BackwardFilter)) && params.kh == 3 && params.kw == 3
        && params.sh == 1 && params.sw == 1 && params.dh == 1 && params.dw == 1
        && params.ph <= 2 && params.pw <= 2 && params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION
        && params.h >= 3 && params.w >= 3 && params.oh == params.h + 2 * params.ph - 2 && params.ow == params.w + 2 * params.pw - 2;
    if (params.op <= uint32_t(ConvolutionOperation::Bias) && params.alpha != 0)
    {
#ifdef VKDNN_TUNING_LOG
        auto findStart = std::chrono::steady_clock::now();
#endif
        vkdnnContext::ConvolutionChoice choice;
        {
            if (!context->tuningQueries)
            {
                uint32_t familyCount = 0;
                vkGetPhysicalDeviceQueueFamilyProperties(context->physical, &familyCount, nullptr);
                std::vector<VkQueueFamilyProperties> families(familyCount);
                vkGetPhysicalDeviceQueueFamilyProperties(context->physical, &familyCount, families.data());
                uint32_t bits = families[context->family].timestampValidBits;
                if (bits)
                {
                    VkQueryPoolCreateInfo query{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
                    query.queryType = VK_QUERY_TYPE_TIMESTAMP;
                    query.queryCount = 2;
                    auto result = vkCreateQueryPool(context->device, &query, nullptr, &context->tuningQueries);
                    if (result == VK_ERROR_DEVICE_LOST) { return vkdnnErrorDeviceLost; }
                    if (result == VK_ERROR_OUT_OF_DEVICE_MEMORY || result == VK_ERROR_OUT_OF_HOST_MEMORY) { return vkdnnErrorMemoryAllocation; }
                    if (result != VK_SUCCESS) { return vkdnnErrorUnknown; }
                    context->tuningTimestampMask = UINT64_MAX >> (64 - bits);
                }
            }
            // A tensor may occupy a small slice of a much larger allocation.
            // Preserve its offset for algorithm eligibility, but omit unrelated trailing storage.
            const size_t outputBytes = (size_t(params.cOffset) + params.count) * sizeof(float);
            const size_t previousScratch = context->convolutionPartial ? context->convolutionPartial->size : 0;
            auto& temporary = context->findTemporary;
            auto status = vkdnnSuccess;
            if (temporary && temporary->size < outputBytes)
            {
                status = freeMemory(context, temporary);
                if (status != vkdnnSuccess) { return status; }
                temporary = nullptr;
            }
            if (!temporary) { status = allocateMemory(context, &temporary, outputBytes); }
            if (status != vkdnnSuccess) { return status; }
            auto trial = params;
            trial.alpha = 1;
            trial.beta = 0;
#ifdef VKDNN_VERIFY_AUTOTUNE
            std::vector<float> reference(params.count), actual(params.count);
            float referenceMax = 1.0f;
#endif
            double fastest = std::numeric_limits<double>::max();
            std::vector<uint32_t> candidates{ CONV_ALGO_DIRECT, CONV_ALGO_DW_SPLIT8, CONV_ALGO_DW_SPLIT32, CONV_ALGO_DW_SPLIT64 };
            if (params.op == uint32_t(ConvolutionOperation::BackwardData)) { candidates = { uint32_t(CONV_ALGO_DIRECT) }; }
            if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.groups > 1)
            {
                auto transform = trial;
                transform.nan = uint32_t(CONV_ALGO_WINOGRAD);
                if (wideFilter(context, x, w, temporary, transform, true) == vkdnnSuccess) { candidates.push_back(uint32_t(CONV_ALGO_WINOGRAD)); }
            }
            if (winogradBackward && (params.ph == 2 || params.pw == 2)) { candidates.push_back(params.op == uint32_t(ConvolutionOperation::BackwardData) ? uint32_t(CONV_ALGO_FORWARD_PANEL) : uint32_t(CONV_ALGO_WINOGRAD)); }
            else if (winogradBackward && params.op == uint32_t(ConvolutionOperation::BackwardData)) { candidates = { uint32_t(CONV_ALGO_DIRECT), uint32_t(CONV_ALGO_DX_SPLIT2), uint32_t(CONV_ALGO_DX_SPLIT3), uint32_t(CONV_ALGO_FORWARD_PANEL_WIDE), uint32_t(CONV_ALGO_FORWARD_PANEL) }; }
            if ((params.op == uint32_t(ConvolutionOperation::BackwardData) || params.op == uint32_t(ConvolutionOperation::BackwardFilter)) && params.groups == 1)
            {
                if (params.op == uint32_t(ConvolutionOperation::BackwardData))
                {
                    candidates.push_back(uint32_t(CONV_ALGO_DX_GATHER));
                    candidates.push_back(uint32_t(CONV_ALGO_DX_PACKED));
                }
                else
                {
                    candidates.push_back(uint32_t(CONV_ALGO_DW_DIRECT));
                    candidates.push_back(uint32_t(CONV_ALGO_DW_WIDE));
                    candidates.push_back(uint32_t(CONV_ALGO_DW_SLIM));
                    if (params.kh == 1 && params.kw == 1 && params.sh == 1 && params.sw == 1 && params.ph == 0 && params.pw == 0) { candidates.push_back(CONV_ALGO_POINT_DW_SUBGROUP); }
                }
            }
            if (params.op == uint32_t(ConvolutionOperation::Forward))
            {
                candidates = { uint32_t(CONV_ALGO_DIRECT) };
                if (params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION && params.dh == 1 && params.dw == 1)
                {
                    candidates.push_back(uint32_t(CONV_ALGO_FORWARD_LOCAL));
                    const bool amdStride3x3 = context->properties.vendorID == 0x1002 && params.kh == 3 && params.kw == 3
                        && params.sh == 2 && params.sw == 2 && params.ph == 1 && params.pw == 1;
                    if (!amdStride3x3) { candidates.push_back(uint32_t(CONV_ALGO_FORWARD_STRIDE2)); }
                    candidates.push_back(uint32_t(CONV_ALGO_FORWARD_PANEL_BATCH));
                    if (std::getenv("VKDNN_EXPERIMENT_S2_PROTO")) { candidates.push_back(uint32_t(CONV_ALGO_STRIDE2_PROTOTYPE)); }
                    if (vkdnn::phaseWinogradGeometry(params)) { candidates.push_back(uint32_t(CONV_ALGO_FORWARD_WINOGRAD)); }
                    if (params.kh == 3 && params.kw == 3 && params.sh == 1 && params.sw == 1)
                    {
                        candidates.push_back(uint32_t(CONV_ALGO_FORWARD_WINOGRAD));
                        candidates.push_back(uint32_t(CONV_ALGO_FORWARD_PANEL_WIDE));
                    }
                }
            }
            if (params.op < uint32_t(ConvolutionOperation::BackwardFilter) && params.groups > 1 && wideImage(context, x, w, temporary, trial, true) == vkdnnSuccess)
            {
                candidates.push_back(params.op == uint32_t(ConvolutionOperation::Forward) ? uint32_t(CONV_ALGO_FORWARD_PANEL_WIDE) : uint32_t(CONV_ALGO_FORWARD_PANEL));
            }
            if (checkPointPanel(context, params) == vkdnnSuccess)
            {
                candidates.push_back(CONV_ALGO_POINT_PANEL);
            }
            uint32_t pointGroupsX, pointGroupsY;
            if (pointBatchGrid(context, params, pointGroupsX, pointGroupsY)) { candidates.push_back(CONV_ALGO_POINT_BATCH); }
            if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.kh == 1 && params.kw == 1 && params.sh == 1 && params.sw == 1 && params.ph == 0 && params.pw == 0
                && (params.groups == 1 || deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Nvidia))
            {
                if (params.groups > 1 && params.fc <= 32 && params.k / params.groups <= 32 && uint64_t(params.oh) * params.ow % 32 == 0)
                {
                    candidates.push_back(CONV_ALGO_POINT_DW_SUBGROUP);
                }
                candidates.push_back(CONV_ALGO_POINT_BATCH_FILTER);
            }
            if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.kh == 5 && params.kw == 5 && params.sh == 2 && params.sw == 2
                && params.dh == 1 && params.dw == 1 && params.ph == 2 && params.pw == 2
                && params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION)
            {
                candidates.push_back(uint32_t(CONV_ALGO_DW_FIVE_TAP));
                candidates.push_back(uint32_t(CONV_ALGO_DW_FIVE_CHANNEL32));
                candidates.push_back(uint32_t(CONV_ALGO_DW_FIVE_CHANNEL64));
            }
            if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.kh == 3 && params.kw == 3 && params.sh == 1 && params.sw == 1
                && params.dh == 1 && params.dw == 1 && params.ph <= 1 && params.pw <= 1
                && params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION && params.h >= 3 && params.w >= 3
                && params.oh == params.h + 2 * params.ph - 2 && params.ow == params.w + 2 * params.pw - 2)
            {
                candidates.push_back(uint32_t(CONV_ALGO_DW_TILED));
                candidates.push_back(uint32_t(CONV_ALGO_DW_THREE_TAP32));
                candidates.push_back(uint32_t(CONV_ALGO_DW_THREE_TAP8));
                candidates.push_back(uint32_t(CONV_ALGO_DW_THREE_TAP64));
                candidates.push_back(uint32_t(CONV_ALGO_DW_MATRIX_TILE32));
                candidates.push_back(uint32_t(CONV_ALGO_DW_MATRIX_TILE64));
                candidates.push_back(uint32_t(CONV_ALGO_WINOGRAD));
                if (!fastFind) { candidates.push_back(uint32_t(CONV_ALGO_DIRECT_FALLBACK)); }
            }
            if (!fastFind && params.groups == 1 && params.mode == VKDNN_CROSS_CORRELATION && params.sh == 1 && params.sw == 1 && params.dh == 1 && params.dw == 1)
            {
                candidates.push_back(uint32_t(CONV_ALGO_FFT));
                // Tiled FFT computes a transform pair per image tile and channel pair.
                // Limit the cost of a single search dispatch. Explicit FFT remains available.
                const uint64_t imageTiles = uint64_t(params.n) * ((params.oh + 7) / 8) * ((params.ow + 7) / 8);
                constexpr uint64_t transformPairBudget = 1ull << 22;
                if (params.op != uint32_t(ConvolutionOperation::BackwardFilter) || imageTiles <= transformPairBudget / params.c / params.k) { candidates.push_back(uint32_t(CONV_ALGO_FUSED_TRANSFORM)); }
            }
            const bool timedBatch = context->asynchronous && !context->windowActive && context->properties.limits.timestampComputeAndGraphics && context->tuningQueries;
            // The completion submission can dominate a single short dispatch.
            // Retain a time margin until a batch amortizes that submission.
            constexpr double shortTrialUs = 256.0;
            // Do not discard a thin plane's non-fused transform on one timestamp.
            // It must still pass the same numerical comparison as every other route.
            const auto shortSide = std::min(params.h, params.w);
            const bool thinForward = params.op == uint32_t(ConvolutionOperation::Forward) && shortSide >= 4 && shortSide < 16 && params.c >= 64 && params.k >= 64;
            const bool verifyPlane = fastFind && params.n <= 16 && params.c <= 256 && params.k <= 256 && uint64_t(params.h) * params.w <= 128 * 128;
            const uint32_t transform = params.op == uint32_t(ConvolutionOperation::Forward) ? uint32_t(CONV_ALGO_FORWARD_PANEL_WIDE) : (params.op == uint32_t(ConvolutionOperation::BackwardData) ? uint32_t(CONV_ALGO_FORWARD_PANEL) : uint32_t(CONV_ALGO_WINOGRAD));
            auto measureBatch = [&](uint32_t candidate, int iterations, double& us)
            {
                auto measured = batchWindowBegin(context);
                if (measured != vkdnnSuccess) { return measured; }
                for (int i = 0; i < iterations && measured == vkdnnSuccess; ++i)
                {
                    measured = convolutionCandidate(context, x, w, temporary, trial, params.op == uint32_t(ConvolutionOperation::Forward) ? 1 : candidate);
                }
                const auto ended = batchWindowEnd(context, &us);
                if (measured != vkdnnSuccess) { return measured; }
                us /= iterations;
                return ended;
            };
            // Use direct accumulation for wide unpadded filters. The transformed
            // path introduces rounding during its input and output transforms.
            const bool directPatch = deviceVendorFromId(context->properties.vendorID) == DeviceVendor::Amd
                && params.op != uint32_t(ConvolutionOperation::BackwardData) && params.groups == 1 && params.c >= 32 && params.k >= 32
                && params.kh == 3 && params.kw == 3 && params.sh == 1 && params.sw == 1 && !params.ph && !params.pw && params.dh == 1 && params.dw == 1;
            for (uint32_t candidate : candidates)
            {
                if (directPatch && candidate == transform) { continue; }
                uint64_t candidateGroups = uint64_t(params.count) * filterPartitions(candidate);
                if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && candidate == uint32_t(CONV_ALGO_DW_TILED)) { candidateGroups = uint64_t(params.count) / 3 * 8; }
                if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && candidate == uint32_t(CONV_ALGO_DW_FIVE_TAP)) { candidateGroups = uint64_t(params.count) / 5 * 32; }
                if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && candidate == uint32_t(CONV_ALGO_DW_FIVE_CHANNEL32)) { candidateGroups = uint64_t((params.k + 3) / 4) * params.fc * 5 * 32; }
                if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && candidate == uint32_t(CONV_ALGO_DW_FIVE_CHANNEL64)) { candidateGroups = uint64_t((params.k + 3) / 4) * params.fc * 5 * 64; }
                if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && candidate == uint32_t(CONV_ALGO_DW_THREE_TAP32)) { candidateGroups = uint64_t((params.k + 3) / 4) * params.fc * 3 * 32; }
                if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && candidate == uint32_t(CONV_ALGO_DW_THREE_TAP8)) { candidateGroups = uint64_t((params.k + 3) / 4) * params.fc * 3 * 8; }
                if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && candidate == uint32_t(CONV_ALGO_DW_THREE_TAP64)) { candidateGroups = uint64_t((params.k + 3) / 4) * params.fc * 3 * 64; }
                if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && candidate == uint32_t(CONV_ALGO_DW_MATRIX_TILE32)) { candidateGroups = uint64_t((params.k + 15) / 16) * ((params.fc * 9 + 31) / 32) * 32; }
                if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && candidate == uint32_t(CONV_ALGO_DW_MATRIX_TILE64)) { candidateGroups = uint64_t((params.k + 15) / 16) * ((params.fc * 9 + 31) / 32) * 64; }
                // Only per-coefficient and tap kernels use this one-dimensional grid.
                // Transforms and panel kernels validate their own dispatch dimensions.
                const bool filterGrid = filterPartitions(candidate) > 1 || candidate == CONV_ALGO_DW_TILED
                    || candidate == CONV_ALGO_DW_FIVE_TAP || candidate == CONV_ALGO_DW_FIVE_CHANNEL32 || candidate == CONV_ALGO_DW_FIVE_CHANNEL64
                    || candidate == CONV_ALGO_DW_THREE_TAP32 || candidate == CONV_ALGO_DW_THREE_TAP8 || candidate == CONV_ALGO_DW_THREE_TAP64
                    || candidate == CONV_ALGO_DW_MATRIX_TILE32 || candidate == CONV_ALGO_DW_MATRIX_TILE64;
                if (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && filterGrid)
                {
                    if (candidate == uint32_t(CONV_ALGO_DW_FIVE_CHANNEL32) || candidate == uint32_t(CONV_ALGO_DW_FIVE_CHANNEL64))
                    {
                        const uint64_t filterGroups = uint64_t((params.k + 1) / 2) * params.fc * 5;
                        if (filterGroups * (candidate == uint32_t(CONV_ALGO_DW_FIVE_CHANNEL32) ? 32 : 64) > 65535)
                        {
                            continue;
                        }
                    }
                    else if (candidateGroups > 65535)
                    {
                        continue;
                    }
                }
                if (filterGrid && candidateGroups > context->properties.limits.maxComputeWorkGroupCount[0]) { continue; }
                trial.nan = candidate;
                uint32_t candidateSplits = candidate;
                if (params.op == uint32_t(ConvolutionOperation::Forward)) { candidateSplits = 1; }
                status = convolutionCandidate(context, x, w, temporary, trial, candidateSplits);
                if (status == vkdnnErrorNotSupported)
                {
                    status = vkdnnSuccess;
                    continue;
                }
                if (status != vkdnnSuccess) { break; }
                double contenderUs = 0;
                // Measure in the caller's execution mode. Switching to synchronous
                // submissions can trigger another route search inside the timed call.
                if (timedBatch)
                {
                    status = measureBatch(candidate, 1, contenderUs);
                    if (status != vkdnnSuccess) { break; }
                    if (fastFind && bestOnly && candidate != uint32_t(CONV_ALGO_DIRECT) && !(verifyPlane && thinForward && candidate == transform) && contenderUs > std::max(shortTrialUs, fastest * 1.6)) { continue; }
                }
                else if (fastFind && bestOnly)
                {
                    // Drain the untimed warmup before reusing the synchronous timestamp pair.
                    status = synchronizeContext(context);
                    if (status != vkdnnSuccess) { break; }
                    const bool asynchronous = context->asynchronous;
                    context->asynchronous = false;
                    context->tuning = true;
                    context->tuningMicroseconds = 0;
                    const auto start = std::chrono::steady_clock::now();
                    status = convolutionCandidate(context, x, w, temporary, trial, candidateSplits);
                    context->tuning = false;
                    context->asynchronous = asynchronous;
                    if (status != vkdnnSuccess) { break; }
                    contenderUs = context->tuningQueries ? context->tuningMicroseconds : std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
                    if (candidate != uint32_t(CONV_ALGO_DIRECT) && contenderUs >= fastest) { continue; }
                }
#ifdef VKDNN_VERIFY_AUTOTUNE
                status = copyDtoH(context, actual.data(), temporary, size_t(params.cOffset) * sizeof(float), actual.size() * sizeof(float));
                if (status != vkdnnSuccess) { break; }
                if (candidate == uint32_t(CONV_ALGO_DIRECT))
                {
                    reference = actual;
                    referenceMax = 1.0f;
                    for (float value : reference)
                    {
                        if (std::isfinite(value)) { referenceMax = std::max(referenceMax, std::abs(value)); }
                    }
                }
                bool valid = true;
                const float toleranceBase = 0.005f * referenceMax;
                for (size_t index = 0; index < actual.size(); ++index)
                {
                    if (std::isnan(reference[index]))
                    {
                        if (!std::isnan(actual[index])) { valid = false; }
                    }
                    else if (std::isinf(reference[index]))
                    {
                        if (actual[index] != reference[index]) { valid = false; }
                    }
                    else if (!std::isfinite(actual[index]) || std::abs(actual[index] - reference[index]) > toleranceBase + 0.005f * std::abs(reference[index]))
                    {
                        if (valid) { std::fprintf(stderr, "VKAUTOTUNE,mismatch,index=%zu,reference=%.9g,actual=%.9g\n", index, reference[index], actual[index]); }
                        valid = false;
                    }
                }
                if (!valid)
                {
                    std::fprintf(stderr, "VKAUTOTUNE,rejected,op=%u,count=%u,splits=%u,numerical_mismatch\n", params.op, params.count, candidate);
                    continue;
                }
#endif
                double best = contenderUs;
                if (timedBatch && !fastFind)
                {
                    std::array<double, 3> samples{ contenderUs, 0, 0 };
                    const int iterations = contenderUs >= 2000.0 ? 1 : 4;
                    for (int i = iterations == 1 ? 1 : 0; i < 3 && status == vkdnnSuccess; ++i) { status = measureBatch(candidate, iterations, samples[i]); }
                    if (status != vkdnnSuccess) { break; }
                    std::sort(samples.begin(), samples.end());
                    best = samples[1];
                }
                else if (!timedBatch && (!fastFind || !bestOnly))
                {
                    double samples[3]{};
                    bool asynchronous = context->asynchronous;
                    context->asynchronous = false;
                    context->tuning = true;
                    auto measure = [&](int iterations, double& sample)
                    {
                        context->tuningMicroseconds = 0;
                        auto start = std::chrono::steady_clock::now();
                        for (int iteration = 0; iteration < iterations; ++iteration)
                        {
                            auto measured = convolutionCandidate(context, x, w, temporary, trial, candidateSplits);
                            if (measured != vkdnnSuccess) { return measured; }
                        }
                        auto measured = synchronizeContext(context);
                        if (measured != vkdnnSuccess) { return measured; }
                        double elapsed = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
                        sample = (context->tuningQueries ? context->tuningMicroseconds : elapsed) / iterations;
                        return vkdnnSuccess;
                    };
                    status = measure(1, samples[0]);
                    // Keep three samples; a single slow invocation already provides a long timing window.
                    constexpr double longSampleUs = 2000.0;
                    if (!fastFind)
                    {
                        int iterations = samples[0] >= longSampleUs ? 1 : 4;
                        int firstRepeat = iterations == 1 ? 1 : 0;
                        for (int repeat = firstRepeat; status == vkdnnSuccess && repeat < 3; ++repeat)
                        {
                            status = measure(iterations, samples[repeat]);
                        }
                        std::sort(std::begin(samples), std::end(samples));
                    }
                    context->tuning = false;
                    context->asynchronous = asynchronous;
                    if (status != vkdnnSuccess) { break; }
                    best = samples[fastFind ? 0 : 1];
                }
                choice.microseconds.emplace(candidate, best);
#ifdef VKDNN_TUNING_LOG
                std::fprintf(stderr, "VKAUTOTUNE,candidate,op=%u,n=%u,c=%u,h=%u,w=%u,k=%u,count=%u,splits=%u,us=%.3f\n",
                    params.op, params.n, params.c, params.h, params.w, params.k, params.count, candidate, best);
#endif
                if (best < fastest)
                {
                    fastest = best;
                    splits = candidate;
                }
            }
            // Single-dispatch timestamps omit dependencies and overestimate short
            // kernels differently. Compare near ties in asynchronous batches on private output.
            // A first dispatch may include a scheduling stall. Keep the direct
            // panel in the final even if that one timestamp was an outlier.
            auto direct = params;
            direct.nan = CONV_ALGO_DIRECT;
            const ConvolutionRoutes routes{ direct, context->properties.limits, context->preserveFloat32, deviceVendorFromId(context->properties.vendorID) };
            // Bound transform verification by area so thin planes also qualify when the
            // first timing would otherwise eliminate it from a close comparison.
            const bool verifyTransform = verifyPlane && (thinForward || winogradBackward || (params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.groups > 1)) && choice.microseconds.count(transform);
            // A packed dX implementation can win a noisy first sample on
            // aligned stride-two inputs that bypass the padded panel.
            const bool verifyGather = params.op == uint32_t(ConvolutionOperation::BackwardData) && params.groups == 1 && params.kh == 3 && params.kw == 3 && params.sh == 2 && params.sw == 2 && splits != 1;
            // Recheck the direct panel if a cold first sample would leave only a packed backward algorithm.
            const bool verifyPanel = routes.vendor == DeviceVendor::Nvidia && params.op != uint32_t(ConvolutionOperation::Forward) && params.groups == 1
                && (splits == uint32_t(CONV_ALGO_DX_GATHER) || splits == uint32_t(CONV_ALGO_DX_PACKED) || splits == uint32_t(CONV_ALGO_DW_DIRECT) || splits == uint32_t(CONV_ALGO_DW_WIDE) || splits == uint32_t(CONV_ALGO_DW_SLIM)) && params.kh <= 11 && params.kw <= 11 && params.sh <= 2 && params.sw <= 2;
            const bool verifyDirect = fastFind && (verifyPanel || verifyGather || routes.phaseGradient() || routes.lineGradient() || routes.depthwisePlane() || routes.depthwiseStride() || routes.pointMatrix() || routes.pointScalar() || routes.strideMatrix() || routes.groupPanel() || routes.generalPatch() || routes.implicitPanel());
            if (status == vkdnnSuccess && timedBatch && (fastest < shortTrialUs || verifyTransform || (verifyDirect && (fastest < 512 || splits != 1))))
            {
                std::vector<uint32_t> finalists;
                for (auto& item : choice.microseconds)
                {
                    if ((verifyTransform && item.first == transform) || (verifyDirect && item.first == uint32_t(CONV_ALGO_DIRECT)) || item.second <= std::max(shortTrialUs, fastest * 1.6))
                    {
                        finalists.push_back(item.first);
                    }
                }
                if (finalists.size() > 1)
                {
                    // Keep three independent samples. For longer fast-Find trials,
                    // target about half a millisecond per sample instead of 16 launches.
                    int batch = fastest < shortTrialUs ? 16 : 4;
                    // Short grouped filter trials can underestimate the cost of repeatedly reading a large plane.
                    if (fastFind && fastest >= 64.0 && !(verifyTransform && params.op == uint32_t(ConvolutionOperation::BackwardFilter) && params.groups > 1)) { batch = fastest >= 128.0 ? 4 : 8; }
                    // A single-dispatch runner-up can overtake the batched winner.
                    // Verify every such contender before allowing it to win.
                    for (size_t i = 0; i < finalists.size(); ++i)
                    {
                        const auto candidate = finalists[i];
                        trial.nan = candidate;
                        std::array<double, 3> times{};
                        for (auto& us : times)
                        {
                            status = measureBatch(candidate, batch, us);
                            if (status != vkdnnSuccess)
                            {
                                break;
                            }
                        }
                        if (status != vkdnnSuccess)
                        {
                            break;
                        }
                        std::sort(times.begin(), times.end());
                        choice.microseconds.at(candidate) = times[1];
                        if (i + 1 == finalists.size())
                        {
                            const auto best = std::min_element(choice.microseconds.begin(), choice.microseconds.end(), [](const auto& a, const auto& b)
                                {
                                    return a.second < b.second;
                                });
                            if (std::find(finalists.begin(), finalists.end(), best->first) == finalists.end()) { finalists.push_back(best->first); }
                        }
                    }
                }
            }
            // Trial kernels can require far more scratch than the selected algorithm.
            // Discard only growth from the search. Normal execution still reuses its workspace.
            auto released = freeMemory(context, temporary);
            if (released == vkdnnSuccess) { temporary = nullptr; }
            auto& scratch = context->convolutionPartial;
            if (released == vkdnnSuccess && scratch && scratch->size > previousScratch)
            {
                released = freeMemory(context, scratch);
                if (released == vkdnnSuccess) { scratch = nullptr; }
            }
            if (status != vkdnnSuccess) { return status; }
            if (released != vkdnnSuccess) { return released; }
            // The batched final can change the order of close candidates.
            if (!choice.microseconds.empty())
            {
                const auto winner = std::min_element(choice.microseconds.begin(), choice.microseconds.end(), [](const auto& a, const auto& b)
                    {
                        return a.second < b.second;
                    });
                splits = winner->first;
                fastest = winner->second;
            }
            choice.candidate = splits;
#ifdef VKDNN_TUNING_LOG
            double findUs = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - findStart).count();
            std::fprintf(stderr, "VKAUTOTUNE,selected,op=%u,n=%u,c=%u,h=%u,w=%u,k=%u,count=%u,splits=%u,us=%.3f,find_wall_us=%.3f\n",
                params.op, params.n, params.c, params.h, params.w, params.k, params.count, splits, fastest, findUs);
#endif
        }
        timings->assign(choice.microseconds.begin(), choice.microseconds.end());
        std::sort(timings->begin(), timings->end(), [](const auto& first, const auto& second)
            {
                return first.second < second.second;
            });
    }
    return vkdnnSuccess;
}

vkdnnError_t vkdnn::bf16GemmBuffers(ContextHandle context, vkdnnMemory_t a, vkdnnMemory_t b, vkdnnMemory_t c, const GemmParams& params)
{
    const auto& limits = context->properties.limits;
    // A narrow output can still occupy many cooperative groups along the reduction axis.
    // Short FP32 partials also avoid accumulating an entire long dot product in a single matrix accumulator.
    constexpr uint32_t panelDepth = 32, maxPanelDepth = 1024;
    constexpr uint64_t partialBudget = 128ull * 1024 * 1024;
    const uint64_t elements = uint64_t(params.m) * params.n;
    if (context->bf16WorkgroupDepth && params.batches == 1 && params.k >= 2048 && params.k % panelDepth == 0
        && (params.k >= 8192 || (params.k >= 4096 && elements <= 65536) || elements <= 16384) && elements <= uint64_t(limits.maxComputeWorkGroupCount[0]) * 32
        && limits.maxComputeWorkGroupInvocations >= 256 && limits.maxComputeWorkGroupSize[0] >= 256)
    {
        uint32_t depth = elements <= 16384 ? 256 : maxPanelDepth;
        while (params.k % depth != 0) { depth -= panelDepth; }
        const uint32_t parts = params.k / depth;
        const uint64_t columns = (uint64_t(params.n) + 63) / 64;
        const uint64_t bytes = elements * parts * sizeof(float);
        if (columns * parts <= limits.maxComputeWorkGroupCount[1] && (uint64_t(params.m) + 63) / 64 <= limits.maxComputeWorkGroupCount[0]
            && bytes <= partialBudget && bytes <= limits.maxStorageBufferRange)
        {
            const auto reserved = reservePartial(context, size_t(bytes), PartialPolicy::KeepExisting);
            if (reserved == vkdnnSuccess)
            {
                auto partial = params;
                partial.k = depth;
                partial.strideA = params.transa ? depth : depth * params.lda;
                partial.strideB = params.transb ? depth * params.ldb : depth;
                partial.cOffset = 0;
                partial.ldc = params.m;
                partial.strideC = uint32_t(elements);
                partial.batches = parts;
                partial.alpha = 1;
                partial.beta = 0;
                vkdnnMemory_t inputs[] = { a, b, context->convolutionPartial };
                auto status = dispatchBuffers(context, inputs, 3, gemmBf16WorkgroupSpirv, &partial, sizeof(partial), (params.m + 63) / 64, uint32_t(columns * parts));
                if (status != vkdnnSuccess) { return status; }
                auto merge = params;
                merge.lda = params.m;
                merge.transa = GEMM_MERGE_PITCHED_SUM;
                merge.transb = parts;
                vkdnnMemory_t outputs[] = { context->convolutionPartial, c };
                return dispatchBuffers(context, outputs, 2, gemmMergeSpirv, &merge, sizeof(merge), uint32_t((elements + 31) / 32), 1);
            }
            if (reserved != vkdnnErrorNotSupported) { return reserved; }
        }
    }
    const uint32_t minimumExtent = context->bf16WorkgroupDepth ? 16 : 32;
    const bool cooperative = context->bf16CooperativeSupported && params.k >= 16 && params.m >= minimumExtent && params.n >= minimumExtent;
    if (!cooperative && (limits.maxComputeWorkGroupInvocations < 256 || limits.maxComputeWorkGroupSize[0] < 16 || limits.maxComputeWorkGroupSize[1] < 16 || limits.maxComputeSharedMemorySize < 2 * 16 * 17 * sizeof(float)))
    {
        return vkdnnErrorNotSupported;
    }
    const uint32_t tile = cooperative ? 64 : 16;
    const uint32_t groupsX = (params.m + tile - 1) / tile, columnTiles = (params.n + tile - 1) / tile;
    if (groupsX > limits.maxComputeWorkGroupCount[0] || columnTiles > limits.maxComputeWorkGroupCount[1]) { return vkdnnErrorNotSupported; }
    const uint32_t maxBatches = limits.maxComputeWorkGroupCount[1] / columnTiles;
    vkdnnMemory_t buffers[] = { a, b, c };
    const auto* code = cooperative ? gemmBf16CooperativeSpirv : gemmBf16Spirv;
    if (cooperative && context->bf16WorkgroupDepth)
    {
        code = gemmBf16WorkgroupSpirv;
        const uint64_t groups = uint64_t(groupsX) * columnTiles * params.batches;
        // Larger K tiles reduce staging iterations but hurt short reductions and highly occupied grids.
        if (context->bf16WorkgroupDepth >= 128 && params.k >= 128 && params.k % 128 == 0 && groups <= 256)
        {
            code = gemmBf16WorkgroupDeepKSpirv;
        }
        else if (context->bf16WorkgroupDepth >= 64 && params.k >= 128 && params.k % 64 == 0 && params.m >= 64 && params.n >= 64)
        {
            // Long NT reductions benefit from smaller K panels at intermediate grid sizes.
            const bool narrowNt = params.transa == 0 && params.transb != 0 && params.batches == 1
                && groups >= 512 && groups <= 768 && params.k >= 2048 && params.m % tile == 0 && params.n % tile == 0;
            // Double the row tile while the compact NT grid remains sufficiently occupied.
            constexpr uint32_t ntRows = 128;
            if (narrowNt && context->bf16WorkgroupDepth >= ntRows && params.m % ntRows == 0 && groups <= 672)
            {
                return dispatchBuffers(context, buffers, 3, gemmBf16WorkgroupStaticNtSpirv, &params, sizeof(params), params.m / ntRows, columnTiles);
            }
            if (!narrowNt)
            {
                code = gemmBf16WorkgroupWideKSpirv;
            }
        }
    }
    // Full tiles and 16-byte addresses keep every undefined-clamp access in bounds.
    constexpr uint32_t inputAlign = 16 / sizeof(uint16_t), outputAlign = 16 / sizeof(float);
    if ((params.transa | params.transb) == 0 && params.m % tile == 0 && params.n % tile == 0
        && (params.lda | params.ldb | params.aOffset | params.bOffset | params.strideA | params.strideB) % inputAlign == 0
        && (params.ldc | params.cOffset | params.strideC) % outputAlign == 0)
    {
        // Specialize complete single-matrix tiles and leading dimensions on intermediate grids.
        const uint64_t singleGroups = uint64_t(groupsX) * columnTiles;
        if ((code == gemmBf16WorkgroupDeepKSpirv || code == gemmBf16WorkgroupWideKSpirv) && params.batches == 1 && singleGroups <= 336)
        {
            // Small grids expose four times as many independent cooperative tiles at 32x32.
            // Limit full unrolling to short reductions on the new paths.
            if (context->bf16CompactTile && singleGroups <= 64 && params.k <= 1024)
            {
                constexpr uint32_t compactTile = 32;
                const auto* compact = singleGroups <= 40 ? gemmBf16WorkgroupCompactWideNnSpirv : gemmBf16WorkgroupCompactNnSpirv;
                return dispatchBuffers(context, buffers, 3, compact, &params, sizeof(params), params.m / compactTile, params.n / compactTile);
            }
            if (params.k >= 512 && (singleGroups >= 176 || params.k <= 1152))
            {
                const auto* single = singleGroups >= 176 && params.k <= 1152 ? gemmBf16WorkgroupSingleWideNnSpirv : gemmBf16WorkgroupSingleNnSpirv;
                return dispatchBuffers(context, buffers, 3, single, &params, sizeof(params), groupsX, columnTiles);
            }
        }
        if (code == gemmBf16WorkgroupDeepKSpirv)
        {
            code = gemmBf16WorkgroupStaticNnSpirv;
        }
        else if (code == gemmBf16WorkgroupWideKSpirv)
        {
            // A wider column panel reduces the number of groups. The final column tile uses constant clamping.
            constexpr uint32_t panelRows = 128, panelColumns = 144;
            const uint32_t panelCount = (params.n - 1) / panelColumns + 1;
            const uint64_t panelGroups = uint64_t(params.m / panelRows) * panelCount;
            if (context->bf16ColumnPanel && params.batches == 1 && params.m % panelRows == 0 && params.k >= 1024 && panelGroups >= 864 && panelGroups <= 1016 && uint64_t(params.n) * 10 >= uint64_t(panelCount) * panelColumns * 9)
            {
                // Complete square panels can specialize both leading dimensions and omit the tail clamp.
                if (params.n % panelRows == 0)
                {
                    return dispatchBuffers(context, buffers, 3, gemmBf16WorkgroupFullPanelSpirv, &params, sizeof(params), params.m / panelRows, params.n / panelRows);
                }
                return dispatchBuffers(context, buffers, 3, gemmBf16WorkgroupColumnPanelSpirv, &params, sizeof(params), params.m / panelRows, panelCount);
            }
            // Larger accumulators improve reuse only when the compact grid is sufficiently occupied.
            constexpr uint32_t largeTile = 128;
            const uint64_t largeGroups = uint64_t(params.m / largeTile) * (params.n / largeTile);
            if (context->bf16WorkgroupDepth >= largeTile && params.batches == 1 && params.m % largeTile == 0 && params.n % largeTile == 0
                && params.k >= 1536 && largeGroups >= 240 && largeGroups <= 336)
            {
                return dispatchBuffers(context, buffers, 3, gemmBf16WorkgroupLargeTileSpirv, &params, sizeof(params), params.m / largeTile, params.n / largeTile);
            }
            code = gemmBf16WorkgroupFullTileSpirv;
        }
    }
    for (uint32_t batch = 0; batch < params.batches;)
    {
        auto slice = params;
        slice.batches = std::min(maxBatches, params.batches - batch);
        slice.aOffset += batch * params.strideA;
        slice.bOffset += batch * params.strideB;
        slice.cOffset += batch * params.strideC;
        auto status = dispatchBuffers(context, buffers, 3, code, &slice, sizeof(slice), groupsX, columnTiles * slice.batches);
        if (status != vkdnnSuccess) { return status; }
        batch += slice.batches;
    }
    return vkdnnSuccess;
}

// The accumulator belongs to the stream. Only logical columns are converted:
// padding and neighbouring halfwords may belong to other tensor views.
vkdnnError_t vkdnn::bf16GemmNarrowBuffers(ContextHandle context, vkdnnMemory_t a, vkdnnMemory_t b, vkdnnMemory_t c, const GemmParams& params)
{
    auto& acc = context->bf16Accumulator;
    const uint32_t plane = params.m * params.n;
    const uint32_t count = plane * params.batches;
    const size_t bytes = size_t(count) * sizeof(float);
    if (!acc || acc->size < bytes)
    {
        if (acc)
        {
            auto status = freeMemory(context, acc);
            if (status != vkdnnSuccess) { return status; }
            acc = nullptr;
        }
        auto status = allocateMemory(context, &acc, bytes);
        if (status != vkdnnSuccess) { return status; }
    }
    auto convert = [&](bool store)
    {
        vkdnnMemory_t io[] = { store ? acc : c, store ? c : acc };
        auto span = [&](uint32_t wide, uint32_t packed, uint32_t length)
        {
            ConvertDataParams p{ length, wide, packed, VKDNN_DATA_FLOAT, VKDNN_DATA_BFLOAT16 };
            if (!store)
            {
                std::swap(p.srcOffset, p.dstOffset);
                std::swap(p.srcType, p.dstType);
            }
            return convertDataBuffers(context, io, p);
        };
        if (params.ldc == params.m && (params.batches == 1 || params.strideC == plane))
        {
            return span(0, params.cOffset, count);
        }
        const uint32_t length = params.ldc == params.m ? plane : params.m;
        for (uint32_t batch = 0; batch < params.batches; ++batch)
        {
            for (uint32_t col = 0; col < plane / length; ++col)
            {
                auto status = span(batch * plane + col * length, params.cOffset + batch * params.strideC + col * params.ldc, length);
                if (status != vkdnnSuccess) { return status; }
            }
        }
        return vkdnnSuccess;
    };
    if (params.beta != 0)
    {
        auto status = convert(false);
        if (status != vkdnnSuccess) { return status; }
    }
    auto p = params;
    p.ldc = p.m;
    p.strideC = plane;
    p.cOffset = 0;
    auto status = bf16GemmBuffers(context, a, b, acc, p);
    if (status != vkdnnSuccess) { return status; }
    return convert(true);
}

static bool compactSplitReduction(const GemmParams& p)
{
    return p.transa && !p.transb && p.m >= 16 && p.n >= 16 && p.m <= 64 && p.n <= 64
        && p.k >= 2048 && p.k <= 8192;
}

bool vkdnn::useThinBatchedGemm(ContextHandle context, const GemmParams& p)
{
    const auto vendor = deviceVendorFromId(context->properties.vendorID);
    const bool supportedVendor = vendor == DeviceVendor::Nvidia || vendor == DeviceVendor::Amd;
    return supportedVendor && context->preserveFloat32
        && p.alpha != 0 && p.beta == 0
        && ((p.transa + p.transb <= 1 && std::min(p.m, p.n) >= 32 && std::min(p.m, p.n) <= 256
                && std::max(p.m, p.n) > 4096 && std::max(p.m, p.n) <= 8192 && p.k >= 32 && p.k <= 1024)
            || compactSplitReduction(p) || (p.transa + p.transb <= 1 && std::min({ p.m, p.n, p.k }) >= 64 && std::max({ p.m, p.n, p.k }) <= 1024)
            || (std::min({ p.m, p.n, p.k }) <= 64 && std::max({ p.m, p.n, p.k }) <= 4096 && p.transa + p.transb <= 1 && p.k <= 2048));
}

static constexpr uint32_t gemmEdgePanel32[] =
#include "gemm_edge_panel_spv.inc"
    ;
static constexpr uint32_t gemmEdgePanel64[] =
#include "gemm_edge_panel_index64_spv.inc"
    ;
static constexpr ShaderBinary gemmEdgePanel[] = { gemmEdgePanel32, gemmEdgePanel64 };

static vkdnnError_t splitEdgeGemm(ContextHandle context, vkdnnMemory_t a, vkdnnMemory_t b, vkdnnMemory_t c, const GemmParams& p, uint32_t slices, uint32_t tileRows)
{
    static constexpr uint32_t code32[] =
#include "gemm_split_edge_spv.inc"
        ;
    static constexpr uint32_t code64[] =
#include "gemm_split_edge_index64_spv.inc"
        ;
    static constexpr ShaderBinary code[] = { code32, code64 };
    const uint32_t batches = std::max(1u, p.batches);
    const uint32_t elements = p.m * p.n * batches;
    const auto status = reservePartial(context, size_t(elements) * slices * sizeof(float), PartialPolicy::KeepExisting);
    if (status != vkdnnSuccess) { return status; }
    auto scratch = context->convolutionPartial;
    vkdnnMemory_t inputs[] = { a, b, scratch };
    const uint32_t work[] = { p.m, p.n, p.k, p.lda, p.ldb, p.aOffset, p.bOffset, slices, p.strideA, p.strideB, batches };
    const bool scalarRows = !p.transa && ((p.m | p.lda | p.aOffset | p.strideA) & 3u) != 0;
    uint32_t variant = GEMM_PANEL_NORMAL;
    if (p.transa && p.transb) { variant = GEMM_PANEL_TRANSPOSE_AB; }
    else if (p.transa) { variant = GEMM_PANEL_TRANSPOSE_A; }
    else if (p.transb) { variant = GEMM_PANEL_TRANSPOSE_B; }
    vkdnnError_t result;
    if (tileRows == 64)
    {
        auto stage = p;
        stage.cOffset = 0;
        stage.strideC = p.m * p.n;
        const uint32_t fullTiles = (p.m | p.n) % 64 == 0 ? 64 : 0;
        result = dispatchBuffers(context, inputs, 3, gemmEdgePanel, &stage, sizeof(stage), (p.m + 63) / 64, ((p.n + 63) / 64) * slices * batches, variant, nullptr, slices, p.m > 96 && p.m < 128 && !p.transa && p.lda == p.m ? p.m : fullTiles);
    }
    else
    {
        if (scalarRows) { variant += GEMM_PANEL_SCALAR_ROWS; }
        result = dispatchBuffers(context, inputs, 3, code, work, sizeof(work), (p.m + 127) / 128, ((p.n + 63) / 64) * slices * batches, variant, nullptr,
            scalarRows && p.m > 96 && p.m <= 128 && p.n % 64 == 0 && p.lda == p.m ? p.m : 0);
    }
    if (result != vkdnnSuccess) { return result; }
    auto merge = p;
    merge.n *= batches;
    merge.transa = GEMM_MERGE_VECTOR_SUM;
    merge.transb = slices;
    vkdnnMemory_t outputs[] = { scratch, c };
    // Short splits stream the planes once. Long splits use four independent reductions.
    if (slices >= 32 && (elements + 63) / 64 <= context->properties.limits.maxComputeWorkGroupCount[0])
    {
        merge.transa = GEMM_MERGE_PARALLEL_SUM;
        return dispatchBuffers(context, outputs, 2, gemmMergeSpirv, &merge, sizeof(merge), (elements + 63) / 64, 1);
    }
    return dispatchBuffers(context, outputs, 2, gemmMergeSpirv, &merge, sizeof(merge), (elements + 255) / 256, 1, slices >= 2 && slices <= 4 ? slices : 0);
}

static vkdnnError_t splitNarrowGemm(ContextHandle context, vkdnnMemory_t a, vkdnnMemory_t b, vkdnnMemory_t c, const GemmParams& params)
{
    const auto& limits = context->properties.limits;
    const uint32_t splitBatches = std::max(params.batches, 1u);
    const uint64_t outputCount = uint64_t(params.m) * params.n;
    const bool rowVector = params.m == 4 && !params.transa && params.transb && params.lda == 4 && ((params.aOffset | params.strideA) & 3u) == 0;
    const bool compact = params.m <= 32 && params.n <= 32;
    const uint32_t tileRows = compact ? 32 : 64;
    uint32_t tileCols = compact ? 16 : 32;
    if (rowVector) { tileCols = 128; }
    const uint32_t gx = (params.m - 1) / tileRows + 1, gy = (params.n - 1) / tileCols + 1;
    const uint64_t grid = uint64_t(gx) * gy * splitBatches;
    // Very small grids need more independent reductions to occupy a full wave.
    const uint64_t maxSlices = grid <= 4 && params.k >= 4096 ? 128 : 48;
    const uint32_t target = uint32_t(std::clamp(680 / grid, uint64_t(2), maxSlices));
    const uint32_t depth = (params.k + target * 32 - 1) / (target * 32) * 32;
    const uint32_t slices = (params.k - 1) / depth + 1;
    const uint64_t elements = outputCount * splitBatches;
    const uint64_t bytes = elements * slices * sizeof(float);
    if (slices > 1 && bytes <= std::min<uint64_t>(limits.maxStorageBufferRange, 64ull * 1024 * 1024)
        && gx <= limits.maxComputeWorkGroupCount[0] && uint64_t(gy) * splitBatches * slices <= limits.maxComputeWorkGroupCount[1]
        && (elements + 255) / 256 <= limits.maxComputeWorkGroupCount[0])
    {
        if (auto status = reservePartial(context, size_t(bytes), PartialPolicy::TryNext); status == vkdnnSuccess)
        {
            static constexpr uint32_t narrow32[] =
#include "gemm_split_narrow_spv.inc"
                ;
            static constexpr uint32_t narrow64[] =
#include "gemm_split_narrow_index64_spv.inc"
                ;
            static constexpr ShaderBinary narrow[] = { narrow32, narrow64 };
            auto scratch = context->convolutionPartial;
            vkdnnMemory_t io[] = { a, b, scratch };
            const uint32_t push[] = { params.m, params.n, params.k, params.lda, params.ldb,
                params.aOffset, params.bOffset, params.strideA, params.strideB, depth, 0, 0 };
            const uint32_t variant = splitNarrowRoute(params, compact);
            auto result = dispatchBuffers(context, io, 3, narrow, push, sizeof(push), gx, gy * splitBatches * slices, variant, nullptr, rowVector);
            if (result != vkdnnSuccess) { return result; }
            auto merge = params;
            merge.transa = GEMM_MERGE_COLUMN_SUM;
            merge.transb = slices;
            merge.m = uint32_t(outputCount);
            merge.n = splitBatches;
            vkdnnMemory_t out[] = { scratch, c };
            return dispatchBuffers(context, out, 2, gemmMergeSpirv, &merge, sizeof(merge), uint32_t((elements + 255) / 256), 1);
        }
        else if (status != vkdnnErrorNotSupported) { return status; }
    }
    return vkdnnErrorNotSupported;
}

static vkdnnError_t gemmDefault(ContextHandle context, vkdnnMemory_t a, vkdnnMemory_t b, vkdnnMemory_t c, const GemmParams& params)
{
    const auto& properties = context->properties;
    if (properties.limits.maxComputeWorkGroupInvocations < 256
        || properties.limits.maxComputeWorkGroupSize[0] < 16 || properties.limits.maxComputeWorkGroupSize[1] < 16
        || properties.limits.maxComputeSharedMemorySize < 7168)
    {
        return vkdnnErrorNotSupported;
    }
    if (params.m == 1 && params.n == 1 && params.batches > 1 && params.transa == 0 && params.transb == 0 && params.lda == 1 && params.ldb == params.k && params.strideA == params.k && params.strideB == params.k && params.strideC == 1 && params.alpha == 1 && params.beta == 0 && context->preserveFloat32 && properties.limits.maxComputeWorkGroupSize[0] >= 128)
    {
        vkdnnMemory_t io[] = { a, b, c };
        uint32_t push[] = { params.batches, params.k, 0, params.aOffset, params.bOffset, params.cOffset, 0, 0 };
        uint32_t dots = 1;
        if (params.batches >= 1024 && params.k <= 128) { dots = params.k <= 64 ? 8 : 4; }
        const uint32_t groups = (params.batches - 1) / dots + 1;
        const uint32_t x = std::min(groups, properties.limits.maxComputeWorkGroupCount[0]);
        uint32_t mode = CHANNEL_DOT_REDUCE;
        if (dots > 1) { mode = dots == 8 ? CHANNEL_DOT_REDUCE_16 : CHANNEL_DOT_REDUCE_32; }
        return dispatchBuffers(context, io, 3, channelElementwiseSpirv, push, sizeof(push), x, (groups - 1) / x + 1, mode);
    }
    // The generic batched kernel flattens column tiles and batches into Y.
    if (params.batches > 1)
    {
        const uint32_t capacity = properties.limits.maxComputeWorkGroupCount[1] / ((params.n - 1) / 16 + 1);
        if (!capacity) { return vkdnnErrorNotSupported; }
        if (params.batches > capacity)
        {
            auto part = params;
            for (uint32_t remaining = params.batches; remaining;)
            {
                part.batches = std::min(remaining, capacity);
                auto status = gemmBuffers(context, a, b, c, part);
                if (status != vkdnnSuccess) { return status; }
                remaining -= part.batches;
                if (!remaining) { break; }
                part.aOffset += part.batches * params.strideA;
                part.bOffset += part.batches * params.strideB;
                part.cOffset += part.batches * params.strideC;
            }
            return vkdnnSuccess;
        }
    }
    constexpr uint32_t outputTile = 64, reductionTile = 32, lanes = 128;
    constexpr uint32_t sharedBytes = 2 * outputTile * reductionTile * sizeof(float);
    constexpr uint32_t nnSharedBytes = sharedBytes + 4 * reductionTile * sizeof(float);
    const uint32_t groupsM = (params.m + outputTile - 1) / outputTile, groupsN = (params.n + outputTile - 1) / outputTile;
    const auto& limits = properties.limits;
    // Vector tiles require all three views to remain 16-byte aligned. For large
    // scalar views retain register blocking without copying the operands.
    if (params.batches <= 1 && params.transa == 0 && params.transb <= 1 && params.alpha != 0.0f
        && ((params.aOffset | params.bOffset | params.cOffset | params.lda | params.ldb | params.ldc) & 3u) != 0
        && (params.m | params.n) % 128 == 0 && params.k % 8 == 0 && params.k >= 256 && uint64_t(groupsM) * groupsN >= 256
        && groupsM / 2 <= limits.maxComputeWorkGroupCount[0] && groupsN / 2 <= limits.maxComputeWorkGroupCount[1]
        && limits.maxComputeSharedMemorySize >= sharedBytes && limits.maxComputeWorkGroupSize[0] >= 256 && context->preserveFloat32)
    {
        static constexpr uint32_t scalar32[] =
#include "gemm_scalar_panel_spv.inc"
            ;
        static constexpr uint32_t scalar64[] =
#include "gemm_scalar_panel_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary scalarPanel[] = { scalar32, scalar64 };
        vkdnnMemory_t buffers[] = { a, b, c };
        return dispatchBuffers(context, buffers, 3, scalarPanel, &params, sizeof(params), groupsM / 2, groupsN / 2, params.transb);
    }
    // Keep full panels on the regular GEMM path when they fill the measured grid.
    // The earlier linear-layer paths are still useful for tails and small grids.
    const uint64_t tiles = uint64_t(groupsM) * groupsN;
    const bool fullPanels = properties.vendorID == 0x10de && params.k % reductionTile == 0
        && (params.m | params.n) % 128 == 0 && groupsM >= 4 && groupsN >= 4
        && limits.maxComputeSharedMemorySize >= 2 * sharedBytes;
    const bool preferVector = properties.vendorID == 0x10de && (params.m | params.n) % outputTile == 0
        && groupsM >= 4 && groupsN >= 4 && tiles >= 256 && tiles <= 288 && params.k >= 512 && params.k <= 1536
        && limits.maxComputeSharedMemorySize >= nnSharedBytes;
    const bool preferSquare = fullPanels && tiles / 4 >= 496 && tiles / 4 <= 672 && params.k >= 512 && params.k <= 2048;
    constexpr uint32_t ntPanelColumns = 104;
    constexpr uint64_t ntInputLimit = 80ull * 1024 * 1024 / sizeof(float);
    // Keep a single wave of 104-column panels for aligned NT products. Longer
    // reductions stop benefiting once the inputs outgrow the measured cache window.
    constexpr uint64_t ntColumnInputLimit = 88ull * 1024 * 1024 / sizeof(float);
    // A 128-panel grid with a long, narrow reduction leaves the 5090
    // under-occupied in the column schedule. The regular prefetch panel keeps
    // more independent 128x128 tiles active for this range of shapes.
    const bool narrowLongGrid = tiles / 4 == 128 && params.n <= 1024 && params.k >= 3584 && params.k <= 4608;
    const bool preferColumn = fullPanels && !narrowLongGrid
        && tiles / 4 >= 128 && tiles / 4 <= 168 && params.k >= 1024 && params.k <= 7168
        && uint64_t(params.m) + params.n <= ntColumnInputLimit / params.k && uint64_t(groupsM / 2) * ((uint64_t(params.n) + ntPanelColumns - 1) / ntPanelColumns) <= 170;
    // A four-plane split assigns two whole panels per group in the third
    // plane and eight in the last. Keep it within two waves on this grid.
    const uint64_t splitTiles = tiles / 4;
    const uint64_t splitGroups = 2 * splitTiles + (splitTiles + 1) / 2 + (splitTiles + 7) / 8;
    const uint32_t partitions = splitGroups <= 2 * 170 ? 4 : 5;
    if (preferColumn && splitTiles * 5 <= 4 * 170 && params.k >= 3584 && params.k <= 4608
        && params.batches <= 1 && !params.transa && params.transb == 1 && params.alpha == 1 && params.beta == 0
        && params.lda == params.m && params.ldb == params.n && params.ldc == params.m
        && ((params.aOffset | params.bOffset | params.cOffset) & 3u) == 0 && context->preserveFloat32
        && limits.maxComputeSharedMemorySize >= 48 * 1024 && limits.maxComputeWorkGroupSize[0] >= 256
        && limits.maxComputeWorkGroupInvocations >= 256)
    {
        const uint32_t elements = params.m * params.n;
        const size_t bytes = size_t(elements) * partitions * sizeof(float);
        if (bytes <= limits.maxStorageBufferRange && elements / 1024 <= limits.maxComputeWorkGroupCount[0]
            && groupsN / 2 * partitions <= limits.maxComputeWorkGroupCount[1])
        {
            if (auto error = reservePartial(context, bytes, PartialPolicy::AllowEmpty); error != vkdnnSuccess) { return error; }
            if (auto scratch = context->convolutionPartial)
            {
                static constexpr uint32_t merge32[] =
#include "gemm_nt_column_merge_spv.inc"
                    ;
                static constexpr uint32_t merge64[] =
#include "gemm_nt_column_merge_index64_spv.inc"
                    ;
                static constexpr vkdnn::ShaderBinary merge[] = { merge32, merge64 };
                static constexpr uint32_t split32[] =
#include "gemm_nt_split_panel_spv.inc"
                    ;
                static constexpr uint32_t split64[] =
#include "gemm_nt_split_panel_index64_spv.inc"
                    ;
                static constexpr vkdnn::ShaderBinary split[] = { split32, split64 };
                vkdnnMemory_t io[] = { a, b, scratch };
                static constexpr uint32_t tall32[] =
#include "gemm_nt_split_tall_spv.inc"
                    ;
                static constexpr uint32_t tall64[] =
#include "gemm_nt_split_tall_index64_spv.inc"
                    ;
                static constexpr vkdnn::ShaderBinary tallSplit[] = { tall32, tall64 };
                // The tall path schedules groups of eight 256x128 tiles.
                // Only the second half of the columns needs a fourth partial plane.
                const bool tall = partitions == 4 && groupsM % 4 == 0 && groupsN % 4 == 0 && splitTiles % 16 == 0;
                auto status = dispatchBuffers(context, io, 3, tall ? tallSplit : split, &params, sizeof(params), groupsM / (tall ? 4 : 2), groupsN / 2 * partitions, partitions);
                if (status != vkdnnSuccess) { return status; }
                vkdnnMemory_t out[] = { scratch, c };
                return dispatchBuffers(context, out, 2, merge, &params, sizeof(params), elements / 1024, 1, tall ? 3u : partitions);
            }
        }
    }
    // For one wave of 128 by 128 panels, skip the bias load and the split reduction.
    // A compact NN matrix can share the bias-free prefetch kernel even when
    // the feature pitch ends between K32 slabs. NT reads adjacent output columns directly from each reduction row.
    const bool alignedPanel = params.k % 32 == 0 && params.k <= 8192 && params.n % 64 == 0
        && params.bOffset % 4 == 0 && tiles >= 512 && tiles <= 672;
    const bool partialPanel = params.k % 32 != 0 && params.k <= 8192 && params.n >= 512
        && uint64_t(params.m / 128) * ((params.n - 1) / 128 + 1) >= 128;
    // Keep the split NT path when full panels cannot fill a wave.
    const bool alignedTranspose = params.n % 128 == 0 && params.bOffset % 4 == 0 && params.k >= 4096
        && uint64_t(params.m / 128) * (params.n / 128) >= 170;
    const bool transposePanel = params.transb && params.ldb == params.n && (params.n % 4 != 0 || alignedTranspose)
        && params.k % 32 == 0 && params.k <= 8192 && params.n >= 512 && uint64_t(params.m) * params.n >= 128 * 128 * 128;
    // TN has a compact K-major left operand and a scalar output pitch.
    const bool transposeLeft = params.transa && !params.transb && params.lda == params.k && params.ldb == params.k
        && params.k % 32 == 0 && params.k <= 8192 && params.m % 4 != 0 && params.m >= 512 && params.n >= 512
        && uint64_t(params.m) * params.n >= 128 * 128 * 128 && ((params.aOffset | params.bOffset) & 3u) == 0;
    const bool packedRows = !params.transa && params.lda == params.m && params.m % 128 == 0
        && ((params.aOffset | params.cOffset) & 3u) == 0
        && (transposePanel || (!params.transb && params.ldb == params.k && (alignedPanel || partialPanel)));
    if (deviceVendorFromId(properties.vendorID) == DeviceVendor::Nvidia && params.batches <= 1
        && params.beta == 0 && params.alpha == 1 && context->preserveFloat32 && params.k >= 512
        && (packedRows || transposeLeft) && params.ldc == params.m
        && params.n >= 256 && (params.m - 1) / 128 < limits.maxComputeWorkGroupCount[0]
        && (params.n - 1) / 128 < limits.maxComputeWorkGroupCount[1] && limits.maxComputeSharedMemorySize >= 32768
        && limits.maxComputeWorkGroupInvocations >= 256 && limits.maxComputeWorkGroupSize[0] >= 256)
    {
        ConvolutionParams stage{};
        stage.w = params.m;
        stage.k = params.n;
        stage.c = params.k;
        stage.aOffset = params.aOffset;
        stage.bOffset = params.bOffset;
        stage.cOffset = params.cOffset;
        vkdnnMemory_t inputs[] = { a, b, c, a };
        constexpr uint32_t disableBias = 1u << 31;
        uint32_t pitch = transposePanel ? params.n : 0;
        if (transposeLeft) { pitch = 0u - params.m; }
        const uint64_t panelCount = uint64_t(params.m / 128) * (params.n / 128);
        if (transposePanel && alignedTranspose && panelCount >= 192 && panelCount <= 256 && params.k % 64 == 0
            && context->convolutionPartial != a && context->convolutionPartial != b && context->convolutionPartial != c)
        {
            constexpr uint32_t slices = 5;
            const uint32_t depth = ((params.k - 1) / (32 * slices) + 1) * 32;
            const size_t bytes = size_t(params.m) * params.n * sizeof(float) * slices;
            if (bytes <= limits.maxStorageBufferRange && params.n / 128 * slices <= limits.maxComputeWorkGroupCount[1]
                && params.m * params.n / 256 <= limits.maxComputeWorkGroupCount[0]
                && reservePartial(context, bytes, PartialPolicy::KeepExisting) == vkdnnSuccess)
            {
                stage.groups = slices;
                stage.cOffset = 0;
                inputs[2] = context->convolutionPartial;
                constexpr uint32_t splitDepth = 1u << 29;
                auto result = dispatchBuffers(context, inputs, 4, linearPanelCode, &stage, sizeof(stage), params.m / 128, params.n / 128 * slices,
                    disableBias | splitDepth | (depth << 8) | 128u, nullptr, params.k, pitch);
                if (result != vkdnnSuccess) { return result; }
                auto merge = params;
                merge.transa = GEMM_MERGE_VECTOR_SUM;
                merge.transb = slices;
                vkdnnMemory_t outputs[] = { inputs[2], c };
                return dispatchBuffers(context, outputs, 2, gemmMergeSpirv, &merge, sizeof(merge), params.m * params.n / 256, 1);
            }
        }
        return dispatchBuffers(context, inputs, 4, linearPanelCode, &stage, sizeof(stage), (params.m - 1) / 128 + 1, (params.n - 1) / 128 + 1,
            disableBias | (params.k << 8) | 128u, nullptr, partialPanel ? params.k : 0, pitch);
    }
    // Choose the register footprint by grid occupancy for full FP32 NN blocks.
    if (properties.vendorID == 0x10de && params.batches <= 1 && !params.transa && !params.transb && params.alpha != 0 && params.beta == 0
        && (params.m | params.n) % 64 == 0 && params.k % 16 == 0 && params.k >= 128 && params.k <= 2048 && tiles >= 256 && tiles <= 736
        && groupsM >= 2 && groupsN >= 4 && params.lda == params.m && params.ldb == params.k && params.ldc == params.m
        && ((params.aOffset | params.bOffset | params.cOffset) & 3u) == 0 && limits.maxComputeSharedMemorySize >= nnSharedBytes
        && limits.maxComputeWorkGroupSize[0] >= 128 && limits.maxComputeWorkGroupInvocations >= 128 && context->preserveFloat32
        && (params.k % 32 != 0 || groupsM <= 3 || tiles >= 512))
    {
        vkdnnMemory_t io[] = { a, b, c };
        const bool reuse = (tiles >= 512 && tiles <= 672) || (tiles < 336 && params.k >= 1536 && params.alpha == 1);
        const auto* code = reuse ? gemmNnReuseSpirv : gemmNnPackedSpirv;
        // Split enough K ranges to occupy another wave on medium grids.
        uint32_t parts = 1;
        if (params.alpha == 1 && params.k >= 960)
        {
            if ((tiles >= 432 && tiles <= 464) || (tiles >= 512 && tiles <= 672)) { parts = 3; }
            else if ((tiles >= 336 && tiles <= 416) || (reuse && tiles < 336)) { parts = 2; }
        }
        if (parts > 1 && groupsN <= limits.maxComputeWorkGroupCount[1] / parts
            && context->convolutionPartial != a && context->convolutionPartial != b && context->convolutionPartial != c)
        {
            const uint32_t count = params.m * params.n;
            const size_t bytes = size_t(count) * parts * sizeof(float);
            if (bytes <= limits.maxStorageBufferRange && count / 512 <= limits.maxComputeWorkGroupCount[0])
            {
                if (auto status = reservePartial(context, bytes, PartialPolicy::AllowEmpty); status != vkdnnSuccess) { return status; }
                if (auto scratch = context->convolutionPartial; scratch && scratch->size >= bytes)
                {
                    auto g = params;
                    g.batches = parts;
                    vkdnnMemory_t inputs[] = { a, b, scratch };
                    auto status = dispatchBuffers(context, inputs, 3, code, &g, sizeof(g), groupsM, groupsN * parts, 1);
                    if (status != vkdnnSuccess) { return status; }
                    ConvolutionParams merge{};
                    merge.w = params.m;
                    merge.k = params.n;
                    merge.cOffset = params.cOffset;
                    merge.groups = parts;
                    vkdnnMemory_t out[] = { scratch, scratch, c, c };
                    return dispatchBuffers(context, out, 4, linearVector, &merge, sizeof(merge), count / 512, 1, LINEAR_VECTOR_KIND_REDUCE_WIDE);
                }
            }
        }
        if (reuse) { return dispatchBuffers(context, io, 3, gemmNnDirectSpirv, &params, sizeof(params), groupsM, groupsN, GEMM_NN_BLOCK_SPLIT_ENABLED); }
        if (groupsM <= 3 && params.k % 32 == 0) { return dispatchBuffers(context, io, 3, gemmNnVectorPanelSpirv, &params, sizeof(params), groupsM, groupsN, GEMM_BETA_FIXED); }
        return dispatchBuffers(context, io, 3, code, &params, sizeof(params), groupsM, groupsN, GEMM_NN_BLOCK_SPLIT_DISABLED);
    }
    const bool splitLinear = properties.vendorID == 0x10de && params.m <= 128 && params.n >= 32 && params.n <= 64
        && params.k >= 3072 && params.k <= 5120 && limits.maxComputeWorkGroupInvocations >= 256 && limits.maxComputeWorkGroupSize[0] >= 256;
    const bool narrowNnLinear = properties.vendorID == 0x10de && params.m >= 32 && params.m < 128 && params.k >= 512;
    if (!splitLinear && !preferVector && params.batches <= 1 && !params.transa && !params.transb && params.alpha == 1 && params.beta == 0 && params.lda == params.m && params.ldb == params.k && params.ldc == params.m && (narrowNnLinear ? params.m % 4 == 0 : params.m >= 128 && params.m % 64 == 0) && params.m <= 4096 && params.k >= 256 && params.k <= 8192 && params.k % 32 == 0 && params.n >= 16 && params.n <= 8192 && ((params.aOffset | params.bOffset | params.cOffset) & 3u) == 0 && limits.maxComputeSharedMemorySize >= 16384 && limits.maxComputeWorkGroupSize[0] >= 128 && context->preserveFloat32)
    {
        ConvolutionParams p{};
        p.w = params.m;
        p.c = params.k;
        p.k = params.n;
        p.aOffset = params.aOffset;
        p.bOffset = params.bOffset;
        p.cOffset = params.cOffset;
        vkdnnMemory_t io[] = { a, b, c, c };
        auto status = shortLinearGrid(context, io, p, false);
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    // Large TN grids amortize the panel loads. Use a narrower tile for odd multiples of 64 rows.
    // Reuse the TN tile and merge kernels while keeping vendor thresholds independent.
    auto splitTn = [&](uint32_t tiles, uint32_t parts, bool& dispatched, bool wide = false) -> vkdnnError_t
    {
        const uint64_t elements = uint64_t(params.m) * params.n;
        const size_t bytes = size_t(elements) * parts * sizeof(float);
        if (bytes <= limits.maxStorageBufferRange && (elements + 255) / 256 <= limits.maxComputeWorkGroupCount[0])
        {
            if (auto err = reservePartial(context, bytes, PartialPolicy::AllowEmpty); err != vkdnnSuccess)
            {
                return err;
            }
            if (auto scratch = context->convolutionPartial)
            {
                auto g = params;
                g.cOffset = 0;
                vkdnnMemory_t io[] = { a, b, scratch };
                dispatched = true;
                vkdnnError_t status;
                if (wide)
                {
                    static constexpr uint32_t wide32[] =
#include "gemm_tn_double_buffer_spv.inc"
                        ;
                    static constexpr uint32_t wide64[] =
#include "gemm_tn_double_buffer_index64_spv.inc"
                        ;
                    static constexpr vkdnn::ShaderBinary widePanel[] = { wide32, wide64 };
                    g.strideA = params.k;
                    g.k = (params.k + 16 * parts - 1) / (16 * parts) * 16;
                    status = dispatchBuffers(context, io, 3, widePanel, &g, sizeof(g), params.m / 256, tiles * parts);
                }
                else
                {
                    g.k /= parts;
                    status = dispatchBuffers(context, io, 3, gemmTnSquarePanelSpirv, &g, sizeof(g), params.m / 128, tiles * parts, GEMM_TN_SQUARE_WIDE_WRITE);
                }
                if (status != vkdnnSuccess)
                {
                    return status;
                }
                auto merge = params;
                merge.transa = GEMM_MERGE_VECTOR_SUM;
                merge.transb = parts;
                vkdnnMemory_t out[] = { scratch, c };
                return dispatchBuffers(context, out, 2, gemmMergeSpirv, &merge, sizeof(merge), uint32_t((elements + 255) / 256), 1);
            }
        }
        return vkdnnSuccess;
    };
    const bool squareTn = params.m % 128 == 0;
    const uint32_t tileRows = squareTn ? 128 : 64;
    if (properties.vendorID == 0x1002 && context->preserveFloat32 && params.batches <= 1 && params.transa == 1 && !params.transb && params.alpha == 1 && params.beta == 0
        && params.lda == params.k && params.ldb == params.k && params.ldc == params.m && params.m % 64 == 0 && params.k % 16 == 0
        && params.m >= tileRows * 3 && params.k >= 128 && params.n >= 768 && ((params.aOffset | params.bOffset | params.cOffset | params.n) & 3u) == 0
        && limits.maxComputeSharedMemorySize >= (squareTn ? 32768u : 12288u) && limits.maxComputeWorkGroupSize[0] >= 128 && limits.maxComputeWorkGroupInvocations >= 128
        && params.m / tileRows <= limits.maxComputeWorkGroupCount[0] && (params.n + 127) / 128 <= limits.maxComputeWorkGroupCount[1])
    {
        vkdnnMemory_t io[] = { a, b, c };
        if (squareTn)
        {
            // Four slices fill a small grid. Larger grids already hide the reduction latency.
            const uint32_t tiles = (params.n + 127) / 128;
            const uint64_t blocks = uint64_t(tiles) * (params.m / 128);
            if (blocks >= 48 && blocks <= 85 && params.k >= 1024 && params.k <= 4096 && params.k % 64 == 0 && tiles <= limits.maxComputeWorkGroupCount[1] / 4)
            {
                bool dispatched = false;
                const auto status = splitTn(tiles, 4, dispatched);
                if (dispatched || status != vkdnnSuccess) { return status; }
            }
            return dispatchBuffers(context, io, 3, gemmTnSquarePanelSpirv, &params, sizeof(params), params.m / 128, (params.n + 127) / 128, params.n % 128 ? 2 : 1);
        }
        static constexpr uint32_t tn32[] =
#include "gemm_tn_stripe_spv.inc"
            ;
        static constexpr uint32_t tn64[] =
#include "gemm_tn_stripe_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary stripe[] = { tn32, tn64 };
        return dispatchBuffers(context, io, 3, stripe, &params, sizeof(params), params.m / 64, (params.n + 127) / 128);
    }
    // A partial final column tile is inexpensive once enough TN panels are available.
    if (properties.vendorID == 0x10de && params.batches <= 1 && params.transa == 1 && !params.transb && params.alpha == 1 && params.beta == 0 && params.lda == params.k && params.ldb == params.k && params.ldc == params.m && params.m >= 384 && ((params.m <= 4096 && params.n >= 1024) || (params.n >= 112 && params.n <= 128 && params.m >= 8192 && params.m <= 20480)) && params.n <= 1048576 && params.m % 128 == 0 && params.k % 16 == 0 && params.k >= 128 && params.k <= 4096 && ((params.aOffset | params.bOffset | params.cOffset | params.n) & 3u) == 0 && limits.maxComputeSharedMemorySize >= 32768 && limits.maxComputeWorkGroupSize[0] >= 128 && limits.maxComputeWorkGroupInvocations >= 128 && context->preserveFloat32)
    {
        const uint64_t elements = uint64_t(params.m) * params.n;
        const uint32_t tiles = (params.n + 127) / 128;
        const uint32_t blocks = tiles * (params.m / 128);
        // Just above two waves, another split reduces idle workgroups.
        const bool canSplit = params.k >= 1024 && params.k % 64 == 0;
        const bool extra = blocks > 340 && blocks <= 460 && canSplit;
        if (elements >= 256 * 128 * 128 && !extra)
        {
            vkdnnMemory_t io[] = { a, b, c };
            return dispatchBuffers(context, io, 3, gemmTnSquarePanelSpirv, &params, sizeof(params), params.m / 128, tiles, params.n % 128 ? 2 : 1);
        }
        // Split K evenly without changing either input's leading dimension.
        if (canSplit && (extra || (elements >= 48 * 128 * 128 && elements <= 160 * 128 * 128)))
        {
            const uint32_t parts = tiles * (params.m / 128) <= 85 ? 4 : 2;
            bool dispatched = false;
            const auto status = splitTn(tiles, parts, dispatched);
            if (dispatched || status != vkdnnSuccess) { return status; }
        }
    }
    // A transposed weight matrix may have an incomplete final row tile.
    if (!preferSquare && params.batches <= 1 && params.transa == 1 && params.transb == 0 && params.alpha == 1 && params.beta == 0 && params.lda == params.k && params.ldb == params.k && params.ldc == params.m && params.m >= 32 && params.m <= 2048 && params.n >= 256 && params.n <= 1048576 && (params.n + 63) / 64 <= limits.maxComputeWorkGroupCount[1] && params.k >= 64 && params.k <= 4096 && ((params.aOffset | params.bOffset | params.cOffset | params.m | params.n | params.k) & 3u) == 0 && limits.maxComputeSharedMemorySize >= 16384 && limits.maxComputeWorkGroupSize[0] >= 128 && context->preserveFloat32)
    {
        auto g = params;
        g.batches = 1;
        vkdnnMemory_t io[] = { a, b, c };
        return dispatchBuffers(context, io, 3, gemmTnRegisterTileSpirv, &g, sizeof(g), (g.m + 63) / 64, (g.n + 63) / 64, GEMM_TN_REGISTER_MASKED_IMAGE);
    }
    // A tall TN product with few columns benefits from independent depth slices.
    if (params.batches <= 1 && params.transa == 1 && !params.transb && params.alpha == 1 && params.beta == 0
        && params.lda == params.k && params.ldb == params.k && params.ldc == params.m && params.m >= 512 && params.m <= 65536 && params.m % 4 == 0 && params.n <= 128 && ((params.m % 64 == 0 && params.n >= 16 && params.n % 4 == 0) || (properties.vendorID == 0x10de && params.n >= 9 && params.n <= 32)) && params.k >= 768 && params.k <= 16384 && params.k % 4 == 0
        && ((params.aOffset | params.bOffset | params.cOffset) & 3u) == 0 && limits.maxComputeSharedMemorySize >= 16896 && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeWorkGroupInvocations >= 256 && context->preserveFloat32)
    {
        const uint32_t elements = params.m * params.n;
        // Five slices fill three waves of 170 workgroups on the RTX 5090.
        // A fourth wave or a short reduction makes the wider tile less effective.
        constexpr uint32_t slices = 5;
        const uint32_t wideGroups = elements / (256 * 128) * slices;
        if (deviceVendorFromId(properties.vendorID) == DeviceVendor::Nvidia && params.m % 256 == 0 && params.n % 128 == 0
            && params.k % 16 == 0 && params.k >= 3968 && params.k <= 4608 && wideGroups >= 480 && wideGroups <= 510
            && limits.maxComputeSharedMemorySize >= 49152 && params.m / 256 <= limits.maxComputeWorkGroupCount[0] && slices <= limits.maxComputeWorkGroupCount[1])
        {
            bool dispatched = false;
            const auto status = splitTn(params.n / 128, slices, dispatched, true);
            if (dispatched || status != vkdnnSuccess) { return status; }
        }
        const uint32_t parts = elements <= 524288 ? 8 : 4;
        const size_t bytes = size_t(elements) * parts * sizeof(float);
        if (bytes <= limits.maxStorageBufferRange && bytes <= 64ull * 1024 * 1024 && (elements + 255) / 256 <= limits.maxComputeWorkGroupCount[0])
        {
            if (auto error = reservePartial(context, bytes, PartialPolicy::TryNext); error != vkdnnSuccess)
            {
                if (error != vkdnnErrorNotSupported) { return error; }
            }
            else
            {
                auto g = params;
                // Mode 11 masks the padded last slice and incomplete columns.
                g.k = ((params.k + parts * 32 - 1) / (parts * 32)) * 32;
                g.cOffset = 0;
                g.batches = 1;
                g.strideA = parts;
                auto scratch = context->convolutionPartial;
                vkdnnMemory_t io[] = { a, b, scratch };
                auto status = dispatchBuffers(context, io, 3, gemmTnRegisterTileSpirv, &g, sizeof(g), (g.m + 63) / 64, (g.n + 63) / 64 * parts, g.m % 64 || g.n % 64 || g.k * parts != params.k ? GEMM_TN_REGISTER_PARTITION_IMAGE : GEMM_TN_REGISTER_SPLIT);
                if (status != vkdnnSuccess) { return status; }
                auto merge = params;
                merge.transa = GEMM_MERGE_VECTOR_SUM;
                merge.transb = parts;
                vkdnnMemory_t out[] = { scratch, c };
                return dispatchBuffers(context, out, 2, gemmMergeSpirv, &merge, sizeof(merge), (elements + 255) / 256, 1);
            }
        }
    }
    if (params.batches <= 1 && params.transa == 0 && params.transb == 1 && params.alpha == 1 && params.beta == 0 && params.lda == params.m && params.ldb == params.n && params.ldc == params.m && params.m >= 512 && params.n >= 512 && (params.k >= 17 || (properties.vendorID == 0x10de && params.k >= 9)) && params.k <= 128 && ((params.aOffset | params.bOffset | params.cOffset | params.m | params.n) & 3u) == 0 && limits.maxComputeSharedMemorySize >= 16384 && limits.maxComputeWorkGroupSize[0] >= 128 && limits.maxComputeWorkGroupInvocations >= 128 && context->preserveFloat32 && (params.m - 1) / 64 < limits.maxComputeWorkGroupCount[0] && (params.n - 1) / 64 < limits.maxComputeWorkGroupCount[1])
    {
        vkdnnMemory_t io[] = { a, b, c };
        if (properties.vendorID == 0x1002 && params.m % 128 == 0 && params.n % 128 == 0 && params.k % 16 == 0 && uint64_t(params.m) * params.n >= 4194304
            && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeWorkGroupInvocations >= 256)
        {
            // Short reductions spend a larger fraction of their time writing the output.
            const uint32_t mode = params.k >= 48 && params.k <= 80 ? GEMM_NT_SQUARE_WIDE_WRITE : GEMM_NT_SQUARE_BETA_WRITE;
            return dispatchBuffers(context, io, 3, gemmNtSquarePanelSpirv, &params, sizeof(params), params.m / 128, params.n / 128, mode);
        }
        // For complete depth slabs and column tiles, only the row tail needs masking.
        const bool amdHalfPanel = properties.vendorID == 0x1002 && params.m % 128 == 0 && params.n % 128 == 64;
        const bool amdRowTail = properties.vendorID == 0x1002 && params.m % 64 != 0 && params.k >= 96;
        const bool fullColumns = (properties.vendorID == 0x10de || amdHalfPanel || amdRowTail) && params.n % 64 == 0 && params.k % 32 == 0 && uint64_t(params.m) * params.n <= 2097152;
        uint32_t variant = GEMM_NT_REGISTER_TAIL_NARROW;
        if (amdHalfPanel && fullColumns && params.k > 32 && params.k <= 80)
        {
            return dispatchBuffers(context, io, 3, gemmNtShallowPanelSpirv, &params, sizeof(params), params.m / 64, params.n / 64);
        }
        if (fullColumns) { variant = params.m % 64 == 0 ? GEMM_NT_REGISTER_FIXED_PANEL : GEMM_NT_REGISTER_SPLIT_PANEL; }
        return dispatchBuffers(context, io, 3, gemmNtRegisterTileSpirv, &params, sizeof(params), (params.m + 63) / 64, (params.n + 63) / 64, variant);
    }
    if (!preferColumn && params.batches <= 1 && params.transa == 0 && params.transb == 1 && params.alpha == 1 && params.beta == 0 && params.lda == params.m && params.ldb == params.n && params.ldc == params.m && params.m >= 64 && params.n >= 64 && params.k >= 256 && params.k <= 1048576 && uint64_t(params.m) * params.n <= 2621440 && ((params.aOffset | params.bOffset | params.cOffset | params.m | params.n) & 3u) == 0 && limits.maxComputeSharedMemorySize >= 16384 && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeWorkGroupInvocations >= 256 && context->preserveFloat32)
    {
        uint32_t elements = params.m * params.n;
        static constexpr uint32_t panel32[] =
#include "gemm_nt_prefetch_spv.inc"
            ;
        static constexpr uint32_t panel64[] =
#include "gemm_nt_prefetch_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary panel[] = { panel32, panel64 };
        const bool alignedPanel = params.m % 128 == 0 && params.n % 128 == 0 && limits.maxComputeSharedMemorySize >= 32768;
        const bool tailMPanel = properties.vendorID == 0x10de && !alignedPanel && params.m >= 1024 && params.m % 128 == 64 && params.n % 128 == 0 && params.k >= 4096 && params.k <= 16384 && limits.maxComputeSharedMemorySize >= 32768;
        const bool singlePanel = alignedPanel && elements >= 1048576 && params.k <= 8192 && params.k > 512;
        // Two waves can use a half-depth slab to reduce shared storage.
        const uint32_t panels = elements / (128 * 128);
        const bool twoWaves = properties.vendorID == 0x10de && alignedPanel && panels >= 30 && panels <= 112 && params.k >= 4096 && params.k <= 8192 && params.k % 32 == 0;
        const bool middleWave = properties.vendorID == 0x10de && alignedPanel && panels >= 86 && panels <= 112 && params.k >= 2048 && params.k < 4096 && params.k % 16 == 0;
        const bool splitWave = twoWaves || middleWave || (alignedPanel && properties.vendorID == 0x10de && panels >= 16 && panels <= 85 && ((params.k >= 2048 && params.k <= 8192 && params.k % 64 == 0) || (elements >= 1048576 && params.k > 512 && params.k < 2048 && params.k % 16 == 0)));
        const bool amdPanels = properties.vendorID == 0x1002 && alignedPanel && params.k % 8 == 0;
        // Keep all K slabs complete. Small output grids need more slices to fill the GPU.
        const bool amdSquareSplit = amdPanels && panels >= 32 && params.k >= 1024 && params.k <= 16384 && params.k % 16 == 0;
        if (amdPanels && !amdSquareSplit && panels >= 128 && params.k >= 1024 && params.k <= 16384
            && params.m / 128 <= limits.maxComputeWorkGroupCount[0] && params.n / 64 <= limits.maxComputeWorkGroupCount[1])
        {
            static constexpr uint32_t nt32[] =
#include "gemm_nt_row_panel_spv.inc"
                ;
            static constexpr uint32_t nt64[] =
#include "gemm_nt_row_panel_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary rowPanel[] = { nt32, nt64 };
            vkdnnMemory_t io[] = { a, b, c };
            return dispatchBuffers(context, io, 3, rowPanel, &params, sizeof(params), params.m / 128, params.n / 64);
        }
        const bool amdSplit = amdSquareSplit || (amdPanels && panels >= 64 && panels < 128 && params.k >= 2048 && params.k <= 8192);
        // Full 256 by 128 tiles can fill three waves with fewer depth slices
        // on the RTX 5090. Keep the direct panel if scratch cannot grow.
        const uint32_t mediumSlices = panels < 128 ? 9 : 7;
        const uint32_t mediumGroups = panels / 2 * mediumSlices;
        bool mediumWide = false;
        if (deviceVendorFromId(properties.vendorID) == DeviceVendor::Nvidia && singlePanel && (params.m % 256 == 0 || params.n % 256 == 0)
            && params.k >= 5120 && (mediumSlices == 7 || params.k >= 7168) && params.k % 16 == 0 && mediumGroups >= 480 && mediumGroups <= 510
            && limits.maxComputeSharedMemorySize >= 49152)
        {
            const size_t bytes = size_t(elements) * mediumSlices * sizeof(float);
            if (bytes <= limits.maxStorageBufferRange && params.n / 64 * mediumSlices <= limits.maxComputeWorkGroupCount[1])
            {
                const auto status = reservePartial(context, bytes, PartialPolicy::KeepExisting);
                if (status != vkdnnSuccess && status != vkdnnErrorNotSupported) { return status; }
                mediumWide = status == vkdnnSuccess;
            }
        }
        if (singlePanel && !splitWave && !amdSplit && !mediumWide)
        {
            vkdnnMemory_t io[] = { a, b, c };
            // A compact panel increases parallelism below 128 full workgroups.
            const uint32_t columns = params.n % 96 == 0 && elements <= 128 * 128 * 128 ? 96 : 128;
            if (properties.vendorID == 0x1002 && params.k % 32 == 0 && params.k >= 2048)
            {
                // The RX 7900 XTX benefits from 88 columns until the grid
                // exceeds 192 groups. Prefer 104 over 128 just past that
                // boundary, but retain the existing full 96-column tiles.
                constexpr uint32_t compactColumns = 88;
                const uint32_t rows = params.m / 128;
                const uint32_t compact = (params.n + compactColumns - 1) / compactColumns;
                const uint32_t wide = (params.n + ntPanelColumns - 1) / ntPanelColumns;
                const uint64_t groups = uint64_t(rows) * compact;
                if (groups >= 160 && groups <= 192 && compact <= limits.maxComputeWorkGroupCount[1] && rows <= limits.maxComputeWorkGroupCount[0])
                {
                    return dispatchBuffers(context, io, 3, gemmNtCompactPanelSpirv, &params, sizeof(params), rows, compact, GEMM_BETA_FIXED);
                }
                if (groups > 192 && columns == 128 && uint64_t(rows) * wide <= 192 && wide <= limits.maxComputeWorkGroupCount[1] && rows <= limits.maxComputeWorkGroupCount[0])
                {
                    return dispatchBuffers(context, io, 3, gemmNtColumnPanelSpirv, &params, sizeof(params), rows, wide, GEMM_BETA_FIXED);
                }
            }
            return dispatchBuffers(context, io, 3, panel, &params, sizeof(params), params.m / 128, params.n / columns, columns);
        }
        if (elements >= 1048576 && params.k <= 512)
        {
            vkdnnMemory_t io[] = { a, b, c };
            return dispatchBuffers(context, io, 3, gemmNtRegisterTileSpirv, &params, sizeof(params), (params.m + 63) / 64, (params.n + 63) / 64, GEMM_NT_REGISTER_TAIL_NARROW);
        }
        // Split the reduction when output tiles alone cannot occupy the device.
        // Prefer whole depth slabs to avoid padding each partial independently.
        uint32_t parts = elements <= 196608 ? 32 : 4;
        const bool narrow = elements < 16384 && params.k >= 8192 && params.m % 32 == 0;
        if (narrow) { parts = 64; }
        if (elements >= 131072 && params.k < 2048 && elements <= 196608) { parts = 8; }
        if (amdSquareSplit)
        {
            // Prefer two even slices on large grids. Four absorb an uneven slab or a long reduction.
            if (panels >= 128) { parts = params.k <= 8192 && params.k % 32 == 0 ? 2 : 4; }
            else
            {
                parts = panels <= 48 || panels >= 96 ? 8 : 4;
            }
        }
        else if (!amdSplit && params.k % 32 == 0 && params.k >= 4096)
        {
            uint32_t slabs = params.k / 32;
            for (uint32_t n = parts; n >= parts / 2; --n)
            {
                if (slabs % n == 0)
                {
                    parts = n;
                    break;
                }
            }
        }
        if (splitWave) { parts = std::min(8u, ((twoWaves || middleWave) ? 340u : 170u) / panels); }
        if (!amdSquareSplit && elements > 1048576 && params.k < 2048) { parts = 2; }
        if (!amdSquareSplit && params.k > 8192)
        {
            // Preserve enough independent reductions to limit rounding near cancellation.
            const uint32_t depth = elements <= 65536 && params.k <= 32768 ? 128 : 512;
            parts = std::min({ (params.k + depth - 1) / depth, 1024u, 33554432u / elements });
            parts = std::min(parts, limits.maxComputeWorkGroupCount[1] / ((params.n + 63) / 64));
            if (parts < 2) { parts = 2; }
            // Limit partial writes on mid-sized grids. Preserve the original
            // partition count for longer or wider reductions.
            if (properties.vendorID == 0x10de && alignedPanel && params.k <= 16384 && panels >= 24 && panels <= 48)
            {
                parts = std::min(parts, 340u / panels);
            }
        }
        const uint32_t panelGrid = tailMPanel ? ((params.m + 127) / 128) * (params.n / 128) : panels;
        if (properties.vendorID == 0x10de && ((alignedPanel && params.k > 8192) || tailMPanel) && panelGrid >= 56 && panelGrid <= 128 && params.k <= 16384)
        {
            parts = std::max(2u, 340u / panelGrid);
        }
        // Long NT reductions are sensitive to cancellation. Size the grid in
        // waves and round the slice depth to a complete FP32 vector, as in
        // cuBLAS SGEMM. A half-width row tail uses the smaller tile grid.
        // Small, nearly square outputs need the extra parallelism of shorter slices.
        const bool rectangularGrid = std::max(params.m, params.n) >= 2 * std::min(params.m, params.n);
        const bool longGrid = properties.vendorID == 0x10de && params.k % 16 == 0
            && ((alignedPanel && panels >= 32 && params.k > 8192 && (panels > 85 || params.k >= 16384))
                || (rectangularGrid && params.k >= 32768 && elements >= 32768 && elements <= 196608 && params.m % 32 == 0 && params.n % 32 == 0));
        if (longGrid)
        {
            uint32_t grid = ((params.m + 127) / 128) * ((params.n + 127) / 128);
            if (params.m % 128 == 64 && params.m >= 128 && params.n % 128 == 0) { grid = params.m / 64 * (params.n / 128); }
            uint32_t waves = grid <= 8 ? 1 : 2;
            if (grid > 48) { waves = params.k < 16384 && grid <= 112 ? 6 : 8; }
            parts = std::max(2u, 170 * waves / grid);
        }
        // Merge four interleaved sums in registers when enough tiles remain.
        bool fold = properties.vendorID == 0x10de && alignedPanel && panels >= 32 && params.k > 8192 && parts >= 12;
        if (longGrid) { fold = alignedPanel && panels >= 32 && parts >= 8 && parts % 4 == 1; }
        // A 32 by 96 strip avoids half-empty column tiles. Target four
        // waves of work without increasing the scratch allocation for tails.
        const bool fullStrip = narrow && properties.vendorID == 0x10de && params.n % 96 == 0 && params.k >= 32768;
        if (fullStrip) { parts = 672 / ((params.m / 32) * (params.n / 96)); }
        // Wide tiles trade extra partial writes for independent K slices.
        // Retain the folded path when the larger scratch buffer is unavailable.
        if (mediumWide) { parts = mediumSlices; }
        const uint32_t wideTiles = panels * parts / 2;
        const bool swapWide = mediumWide && params.m % 256 != 0;
        bool wideNt = mediumWide || (longGrid && alignedPanel && params.m % 256 == 0 && panels > 85 && params.k <= 32768 && wideTiles >= 480 && wideTiles <= 680 && limits.maxComputeSharedMemorySize >= 49152);
        if (wideNt && fold)
        {
            const size_t wideBytes = size_t(elements) * parts * sizeof(float);
            wideNt = wideBytes <= limits.maxStorageBufferRange;
            if (wideNt)
            {
                const auto status = reservePartial(context, wideBytes, PartialPolicy::KeepExisting);
                if (status != vkdnnSuccess && status != vkdnnErrorNotSupported) { return status; }
                wideNt = status == vkdnnSuccess;
                if (wideNt) { fold = false; }
            }
        }
        const uint32_t physical = fold ? 4 + parts % 4 : parts;
        size_t bytes = size_t(elements) * physical * sizeof(float);
        if (bytes <= limits.maxStorageBufferRange && uint64_t((params.n + 63) / 64) * parts <= limits.maxComputeWorkGroupCount[1])
        {
            if (auto error = reservePartial(context, bytes, PartialPolicy::AllowEmpty); error != vkdnnSuccess) { return error; }
            if (auto scratch = context->convolutionPartial)
            {
                auto g = params;
                g.strideA = params.k;
                if (fold) { g.strideB = parts; }
                g.k = (g.k + parts - 1) / parts;
                if (longGrid || mediumWide) { g.k = (g.k + 3) / 4 * 4; }
                g.cOffset = 0;
                vkdnnMemory_t io[] = { a, b, scratch };
                uint32_t mode = (g.n % 64 == 0 && g.k % 32 == 0 && g.k * parts == params.k) ? GEMM_NT_REGISTER_SAMPLED_INPUT : GEMM_NT_REGISTER_MASKED_PANEL;
                if (narrow) { mode = fullStrip ? GEMM_NT_REGISTER_SMALL_GRADIENT_WIDE : GEMM_NT_REGISTER_SMALL_GRADIENT; }
                // Full 128x128 panels can prefetch the next slab without changing the reduction boundaries.
                const bool usePanel = amdSplit || splitWave || (((alignedPanel && params.k > 8192) || tailMPanel) && elements >= 24 * 128 * 128);
                const bool shortSlab = !longGrid && properties.vendorID == 0x10de && usePanel && (params.k >= 4096 || middleWave) && params.k <= 16384 && panelGrid * parts >= 240 && panelGrid * parts <= 340;
                const uint32_t panelMode = 128 | 256 | (fold ? 1024u : 0u) | (shortSlab ? 512u : 0u) | (tailMPanel ? 2048u : 0u);
                vkdnnError_t status;
                // Exchange operands for full 128 by 96 tiles, keeping split-K boundaries unchanged.
                const bool exchange = (!longGrid || params.m < 128) && properties.vendorID == 0x10de && (params.k >= 32768 || (params.k >= 12288 && (params.m / 96) * (params.n / 128) * parts <= 170)) && params.m % 96 == 0 && params.m % 128 != 0 && params.n % 128 == 0 && limits.maxComputeSharedMemorySize >= 28672 && params.m / 96 * parts <= limits.maxComputeWorkGroupCount[1] && params.n / 128 <= limits.maxComputeWorkGroupCount[0] && (elements + 63) / 64 <= limits.maxComputeWorkGroupCount[0];
                // When only the second dimension fits the wide tile, restore
                // the original order in the partial-sum merge.
                if (swapWide || exchange)
                {
                    std::swap(g.m, g.n);
                    g.ldc = g.m;
                    std::swap(g.lda, g.ldb);
                    std::swap(g.aOffset, g.bOffset);
                    std::swap(io[0], io[1]);
                }
                if (wideNt)
                {
                    static constexpr uint32_t wide32[] =
#include "gemm_nt_double_buffer_spv.inc"
                        ;
                    static constexpr uint32_t wide64[] =
#include "gemm_nt_double_buffer_index64_spv.inc"
                        ;
                    static constexpr vkdnn::ShaderBinary widePanel[] = { wide32, wide64 };
                    status = dispatchBuffers(context, io, 3, widePanel, &g, sizeof(g), g.m / 256, g.n / 128 * parts);
                }
                else if (amdSquareSplit)
                {
                    // strideA holds the original K. The kernel distributes leftover slabs across the first slices.
                    g.k = params.k / (16 * parts) * 16;
                    g.strideB = parts;
                    const uint32_t writeMode = g.k * parts == params.k ? GEMM_NT_SQUARE_BETA_WRITE : GEMM_NT_SQUARE_BETA_WRITE_WIDE;
                    status = dispatchBuffers(context, io, 3, gemmNtSquarePanelSpirv, &g, sizeof(g), g.m / 128, g.n / 128 * parts, writeMode);
                }
                else if (exchange)
                {
                    status = dispatchBuffers(context, io, 3, panel, &g, sizeof(g), g.m / 128, g.n / 96 * parts, 96 | 256);
                }
                else
                {
                    const uint32_t columnTiles = fullStrip ? g.n / 96 : (g.n + 63) / 64;
                    status = usePanel ? dispatchBuffers(context, io, 3, panel, &g, sizeof(g), (g.m + 127) / 128, (g.n / 128) * physical, panelMode) : dispatchBuffers(context, io, 3, gemmNtRegisterTileSpirv, &g, sizeof(g), narrow ? g.m / 32 : (g.m + 63) / 64, columnTiles * parts, mode);
                }
                if (status != vkdnnSuccess) { return status; }
                auto merge = params;
                merge.transa = GEMM_MERGE_VECTOR_SUM;
                if (parts >= 64 && elements <= 65536 && properties.vendorID == 0x10de && (elements + 63) / 64 <= limits.maxComputeWorkGroupCount[0])
                {
                    merge.transa = GEMM_MERGE_PARALLEL_SUM;
                }
                if (exchange || swapWide)
                {
                    merge.transa = GEMM_MERGE_PARALLEL_TRANSPOSE;
                }
                merge.transb = physical;
                vkdnnMemory_t out[] = { scratch, c };
                return dispatchBuffers(context, out, 2, gemmMergeSpirv, &merge, sizeof(merge), (merge.transa == GEMM_MERGE_PARALLEL_SUM || merge.transa == GEMM_MERGE_PARALLEL_TRANSPOSE) ? (elements + 63) / 64 : (elements + 255) / 256, 1);
            }
        }
    }
    // Long narrow products need independent reduction ranges, including scalar output tails.
    const uint32_t thinAxis = std::min(params.m, params.n);
    const uint64_t outputCount = uint64_t(params.m) * params.n;
    const uint32_t splitBatches = std::max(params.batches, 1u);
    const bool narrowTail = thinAxis <= 128 && ((params.m | params.n) & 3u) != 0;
    const bool singleReduction = splitBatches == 1 && (narrowTail || (params.transa && thinAxis <= 128)) && params.k >= 2048;
    const bool batchedReduction = splitBatches > 1 && compactSplitReduction(params) && params.strideC == outputCount;
    const bool vectorReduction = params.m == 4 && !params.transa && params.transb && params.lda == 4 && ((params.aOffset | params.strideA) & 3u) == 0
        && params.k >= 512 && params.n >= 64 && (splitBatches == 1 || params.strideC == outputCount);
    // Keep compact batched reductions parallel when the output has too few tiles.
    const auto reductionVendor = deviceVendorFromId(properties.vendorID);
    const bool amdBatchReduction = reductionVendor == DeviceVendor::Amd && splitBatches > 1 && (batchedReduction || vectorReduction);
    if ((reductionVendor == DeviceVendor::Nvidia || amdBatchReduction) && context->preserveFloat32 && params.alpha == 1 && params.beta == 0
        && params.transa + params.transb <= 1 && params.ldc == params.m && params.k <= 16384
        && outputCount <= 131072 && (vectorReduction || (thinAxis >= 16 && (singleReduction || batchedReduction)))
        && limits.maxComputeWorkGroupInvocations >= 128 && limits.maxComputeWorkGroupSize[0] >= 128
        && limits.maxComputeSharedMemorySize >= 32 * (65 + 33) * sizeof(float)
        && context->convolutionPartial != a && context->convolutionPartial != b && context->convolutionPartial != c)
    {
        const auto status = splitNarrowGemm(context, a, b, c, params);
        if (status != vkdnnErrorNotSupported) { return status; }
    }
    const bool thinSplit = params.transb ? (thinAxis <= 32 || ((params.m | params.n) & 3u) != 0) : (params.m % 4 != 0 && params.k >= 4096);
    if (properties.vendorID == 0x10de && params.batches <= 1 && params.alpha == 1 && params.beta == 0
        && !params.transa && params.transb <= 1 && thinAxis >= 16 && thinAxis <= 128 && thinSplit
        && params.ldc == params.m && context->convolutionPartial != a && context->convolutionPartial != b && context->convolutionPartial != c
        && params.k >= 512 && params.k <= 16384 && params.k % 16 == 0 && outputCount <= 131072 && context->preserveFloat32)
    {
        const uint32_t xTiles = (params.m + 31) / 32, yTiles = (params.n + 31) / 32;
        const uint32_t tileBudget = params.transb && params.k >= 4096 ? 640 : 256;
        uint32_t parts = std::min(32u, std::max(4u, tileBudget / (xTiles * yTiles)));
        while (parts > 1 && params.k % (parts * 16) != 0) { --parts; }
        const size_t bytes = size_t(outputCount) * parts * sizeof(float);
        if (parts > 1 && bytes <= limits.maxStorageBufferRange && xTiles <= limits.maxComputeWorkGroupCount[0]
            && yTiles * parts <= limits.maxComputeWorkGroupCount[1] && (outputCount + 255) / 256 <= limits.maxComputeWorkGroupCount[0])
        {
            if (auto status = reservePartial(context, bytes, PartialPolicy::TryNext); status == vkdnnSuccess)
            {
                auto scratch = context->convolutionPartial;
                auto chunk = params;
                chunk.k /= parts;
                chunk.strideA = chunk.k * params.lda;
                chunk.strideB = params.transb ? chunk.k * params.ldb : chunk.k;
                chunk.strideC = uint32_t(outputCount);
                chunk.ldc = params.m;
                chunk.cOffset = 0;
                chunk.batches = parts;
                vkdnnMemory_t io[] = { a, b, scratch };
                auto result = dispatchBuffers(context, io, 3, gemmBatchTailSpirv, &chunk, sizeof(chunk), xTiles, yTiles * parts, gemmBatchTailRoute(0, params.transb));
                if (result != vkdnnSuccess) { return result; }
                auto merge = params;
                merge.transa = GEMM_MERGE_VECTOR_SUM;
                merge.transb = parts;
                vkdnnMemory_t out[] = { scratch, c };
                return dispatchBuffers(context, out, 2, gemmMergeSpirv, &merge, sizeof(merge), uint32_t((outputCount + 255) / 256), 1);
            }
            else if (status != vkdnnErrorNotSupported) { return status; }
        }
    }
    // Reuse the scalar-masked batch tile for single matrices with an unaligned output axis.
    if (properties.vendorID == 0x10de && params.batches <= 1 && params.alpha == 1 && params.beta == 0
        && params.transa == 0 && params.transb <= 1 && std::min(params.m, params.n) >= 16
        && thinAxis <= 128 && (params.m % 4 != 0 || (params.transb && (params.n % 4 != 0 || (thinAxis <= 32 && params.k < 512))))
        && (params.transb || (params.n >= 1024 && params.k >= 128))
        && params.k >= 64 && params.k <= 4096 && (params.m + 31) / 32 <= limits.maxComputeWorkGroupCount[0]
        && (params.n + 31) / 32 <= limits.maxComputeWorkGroupCount[1] && context->preserveFloat32)
    {
        vkdnnMemory_t io[] = { a, b, c };
        return dispatchBuffers(context, io, 3, gemmBatchTailSpirv, &params, sizeof(params), (params.m + 31) / 32, (params.n + 31) / 32, gemmBatchTailRoute(0, params.transb));
    }
    // Small weight gradients leave too few output tiles for long reductions.
    // Split K into independent partial matrices before applying alpha and beta.
    if (params.batches <= 1 && params.transa == 0 && params.transb == 1 && params.alpha != 0 && params.k >= 4096 && params.k <= 65536 && params.lda == params.m && params.ldb == params.n
        && params.m >= 32 && params.n >= 32 && (params.m | params.n) % 32 == 0 && uint64_t(params.m) * params.n <= 163840
        && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeSharedMemorySize >= 8320 && context->preserveFloat32)
    {
        const size_t elements = size_t(params.m) * params.n;
        const size_t bytes = elements * 32 * sizeof(float);
        if (bytes <= limits.maxStorageBufferRange)
        {
            if (auto error = reservePartial(context, bytes, PartialPolicy::AllowEmpty); error != vkdnnSuccess) { return error; }
            if (auto scratch = context->convolutionPartial)
            {
                vkdnnMemory_t inputs[] = { a, b, scratch };
                auto status = dispatchBuffers(context, inputs, 3, gemmSplitNnSpirv, &params, sizeof(params), params.m / 32, params.n, GEMM_SPLIT_NN_WIDE);
                if (status != vkdnnSuccess) { return status; }
                auto merge = params;
                merge.transa = GEMM_MERGE_THIRTY_TWO_PLANES;
                vkdnnMemory_t out[] = { scratch, c };
                return dispatchBuffers(context, out, 2, gemmMergeSpirv, &merge, sizeof(merge), uint32_t(elements / 256), 1);
            }
        }
    }
    // Small output grids need independent K ranges to occupy the device.
    const bool smallOutput = params.batches <= 1 && params.transa <= 1 && params.transb == 0 && params.alpha != 0
        && params.m >= 4 && params.n >= 4 && params.m <= 256 && params.n <= 256 && uint64_t(params.m) * params.n <= 16384
        && params.k >= 2048 && params.k <= 131072 && limits.maxComputeWorkGroupInvocations >= 256
        && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeWorkGroupSize[1] >= 8
        && limits.maxComputeSharedMemorySize >= (32 * 17 + 16 * 32) * sizeof(float) && context->preserveFloat32;
    const uint32_t minDepth = !params.transa && uint64_t(params.m) * params.n >= 4096 ? 6144 : 12288;
    // A K32 panel amortizes the merge on wider outputs even at medium reduction depths.
    const bool vectorA = !params.transa && ((params.m | params.lda | params.aOffset) & 3u) == 0;
    const bool panel = smallOutput && properties.vendorID == 0x10de && params.m >= 16 && params.n >= 16
        && limits.maxComputeSharedMemorySize >= 32 * (17 + 9) * 4 * sizeof(float)
        && (params.m <= 128 || params.k < 6144 || (vectorA && params.m <= 160 && params.n <= 96))
        && (params.k >= 12288 ? (params.m >= 32 && params.n >= 32) || params.m * params.n >= 1536 : params.m * params.n >= 3072 || (params.m >= 64 && params.n >= 32 && params.k >= 6144));
    const bool rectangular = panel || (smallOutput && params.k >= minDepth && params.m >= 32 && params.n >= (params.transa ? 24u : 16u) && limits.maxComputeSharedMemorySize >= 16 * (17 + 9) * 4 * sizeof(float));
    // Dense row-major linear layers with an unaligned leading dimension.
    if (params.batches <= 1 && params.alpha == 1 && params.beta == 0 && params.ldc == params.m && params.lda == (params.transa ? params.k : params.m) && params.ldb == (params.transb ? params.n : params.k) && context->preserveFloat32 && limits.maxComputeWorkGroupSize[0] >= 128 && params.n >= 32 && params.n <= 512 && std::max({ params.aOffset, params.bOffset, params.cOffset }) <= UINT32_MAX - 65536 * 512 && a->size <= limits.maxStorageBufferRange && b->size <= limits.maxStorageBufferRange && c->size <= limits.maxStorageBufferRange)
    {
        ConvolutionParams p{};
        p.n = 1;
        p.alpha = 1;
        p.h = 1;
        p.cOffset = params.cOffset;
        if (!params.transa && params.transb && params.m >= 4096 && params.m <= 65536 && params.m % 4 != 0 && params.k >= 64 && params.k <= 512 && params.k % 32 == 0 && params.n % 4 == 0 && params.bOffset % 4 == 0 && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeSharedMemorySize >= 32 * 49 * 16)
        {
            static constexpr uint32_t weights32[] =
#include "linear_weight_spv.inc"
                ;
            static constexpr uint32_t weights64[] =
#include "linear_weight_index64_spv.inc"
                ;
            static constexpr vkdnn::ShaderBinary weights[] = { weights32, weights64 };
            p.w = params.m;
            p.c = params.n;
            p.k = params.k;
            p.aOffset = params.bOffset;
            p.bOffset = params.aOffset;
            vkdnnMemory_t io[] = { b, a, c };
            return dispatchBuffers(context, io, 3, weights, &p, sizeof(p), (params.m + 63) / 64, (params.n + 127) / 128);
        }
        // A third row tile often adds more padding than reuse for dense TN.
        if ((!rectangular || params.m > 128) && params.transa && !params.transb && (params.k % 4 != 0 || uint64_t(params.m) * params.n <= 16384) && params.k >= 4096 && params.k <= 65536 && params.m >= 64 && params.m <= 512 && limits.maxComputeSharedMemorySize >= 16896)
        {
            const auto& code = convolutionScalarSpirv;
            p.w = params.k;
            p.c = params.m;
            p.k = params.n;
            p.groups = 48;
            p.count = params.m * params.n;
            p.aOffset = params.aOffset;
            p.bOffset = params.bOffset;
            const size_t bytes = size_t(p.count) * p.groups * sizeof(float);
            auto& scratch = context->convolutionPartial;
            if (bytes <= limits.maxStorageBufferRange)
            {
                if (auto error = reservePartial(context, bytes, PartialPolicy::AllowEmpty); error != vkdnnSuccess) { return error; }
                if (scratch && scratch->size >= bytes)
                {
                    vkdnnMemory_t io[] = { a, b, scratch };
                    auto status = dispatchBuffers(context, io, 3, code, &p, sizeof(p), (params.m + 63) / 64, ((params.n + 63) / 64) * p.groups, POINT_VARIANT_SPLIT_DW);
                    if (status != vkdnnSuccess)
                    {
                        return status;
                    }
                    p.mode = p.groups;
                    vkdnnMemory_t merged[] = { scratch, scratch, c };
                    return dispatchBuffers(context, merged, 3, convolutionPatchPanelSpirv, &p, sizeof(p), (p.count + 63) / 64, 1, PATCH_MERGE_PARTIALS);
                }
            }
        }
    }
    if (smallOutput)
    {
        const bool compact = panel && (params.m - 1) % 64 < 32;
        const uint32_t rowTile = compact ? 32 : 64;
        const uint32_t rows = rectangular ? (params.m + rowTile - 1) / rowTile : (params.m + 15) / 16;
        const uint32_t cols = rectangular ? (params.n + 31) / 32 : (params.n + 15) / 16;
        // Keep enough independent tiles for long reductions without excessive scratch traffic.
        // Base the default split count on the original 64-row grid.
        const uint32_t blocks = (compact ? (params.m + 63) / 64 : rows) * cols;
        const uint32_t depth = rectangular || blocks >= 16 ? 128 : 96;
        // Bound the length of each partial sum even when many output tiles share the grid.
        const uint32_t maxDepth = panel && !compact ? 1024 : 896;
        const uint32_t budget = rectangular ? std::max(656u / blocks, (params.k + maxDepth - 1) / maxDepth) : std::max(16u, 2048u / blocks);
        uint32_t parts = std::min({ 256u, (params.k + depth - 1) / depth, budget });
        if (panel && params.k < 12288)
        {
            // Use whole K32 steps to avoid a padded half step in every other partition.
            const uint32_t slabs = (params.k + 31) / 32;
            uint32_t perPart = 4;
            // Keep a single row of wide panels within two waves of workgroups.
            if (rows == 1 && cols >= 5 && slabs >= 272 && cols * ((slabs + 4) / 5) <= 336) { perPart = 5; }
            else if (rows == 1 && cols >= 4 && !compact && slabs >= 192 && slabs < 208) { perPart = 5; }
            else if (rows == 1 && cols == 3 && slabs >= 272) { perPart = 6; }
            else if ((params.m * params.n < 4096 && slabs < 160) || slabs <= 96 || (cols <= 2 && params.k % 64 != 0 && (!params.transa || slabs >= 160))) { perPart = 3; }
            else if (slabs < 192 && cols > 2 && params.m <= 128) { perPart = 5; }
            else if ((slabs >= 272 && rows > 1) || (compact && cols >= 4 && (slabs >= 224 || rows == 1))) { perPart = 6; }
            parts = (slabs + perPart - 1) / perPart;
        }
        else if (panel && cols >= 4 && ((compact && rows >= 3 && (params.transa == 0 || params.k <= 65536)) || (params.transa == 0 && params.k > 65536 && rows >= 2)))
        {
            // Compact panels have half as many lanes, so allow more independent groups.
            parts = std::min({ 256u, (params.k + 95) / 96, std::max(1312u / (rows * cols), (params.k + 895) / 896) });
        }
        // Reuse A across the full output width when a 32-row grid avoids a mostly empty tile.
        // The wide panel keeps the same 4 by 4 register tile and K16 split boundaries.
        const bool wide = smallOutput && properties.vendorID == 0x10de && params.n > 96 && params.n <= 128
            && params.k >= 12288 && params.m > 64 && params.m <= 160 && ((params.m - 1) % 64 < 32 || (params.transa && params.m <= 128 && params.k >= 65536))
            && limits.maxComputeSharedMemorySize >= 32 * (9 + 33) * 4 * sizeof(float);
        // A tall panel reuses B across both halves of a dense row tile.
        // Three 48- or 56-column tiles avoid a nearly empty third 64-column tile.
        const bool narrowColumns = vectorA && params.n > 128 && params.n <= 168;
        uint32_t tileColumns = 64;
        if (narrowColumns) { tileColumns = params.n <= 144 ? 48 : 56; }
        // With a single column tile, amortize twice as many merge inputs over a longer K.
        const bool singleColumnTile = !params.transa && params.n > 48 && params.n <= 64;
        const bool tall = panel && params.m > 96 && params.m <= 128 && (singleColumnTile || (params.n > 96 && params.n <= 128) || narrowColumns)
            && params.k >= (singleColumnTile ? 49152u : 20480u)
            && limits.maxComputeSharedMemorySize >= 32 * (33 + tileColumns / 4 + 1) * 4 * sizeof(float);
        uint32_t gridX = rows, gridY = cols;
        if (tall)
        {
            gridX = 1;
            gridY = (params.n + tileColumns - 1) / tileColumns;
        }
        else if (wide)
        {
            gridX = (params.m + 31) / 32;
            gridY = 1;
        }
        if (wide || tall) { parts = std::min((params.k + 95) / 96, 336u / (gridX * gridY)); }
        // Panel producers write four consecutive rows at once, including a padded tail.
        // Only the scratch leading dimension changes. The final merge uses the caller's ldc.
        const uint32_t pitch = (panel || wide) ? (params.m + 3) / 4 * 4 : params.m;
        const uint32_t elements = pitch * params.n;
        const size_t bytes = size_t(elements) * parts * sizeof(float);
        if ((elements + 31) / 32 <= limits.maxComputeWorkGroupCount[0] && gridX <= limits.maxComputeWorkGroupCount[0] && gridY * parts <= limits.maxComputeWorkGroupCount[1] && bytes <= limits.maxStorageBufferRange)
        {
            if (auto error = reservePartial(context, bytes, PartialPolicy::AllowEmpty); error != vkdnnSuccess) { return error; }
            if (auto scratch = context->convolutionPartial; scratch && scratch->size >= bytes)
            {
                vkdnnMemory_t inputs[] = { a, b, scratch };
                const auto* code = rectangular ? gemmSplitRectSpirv : gemmSplitSmallSpirv;
                if (tall)
                {
                    if (narrowColumns) { code = tileColumns == 48 ? gemmSplitTallVectorSpirv : gemmSplitTallTailSpirv; }
                    else
                    {
                        code = params.transa ? gemmSplitTallTnSpirv : gemmSplitTallSpirv;
                    }
                }
                else if (wide) { code = gemmSplitWideSpirv; }
                else if (panel && vectorA) { code = compact ? gemmVectorCompactSpirv : gemmVectorPanelSpirv; }
                else if (panel) { code = compact ? gemmSplitCompactSpirv : gemmSplitPanelSpirv; }
                auto split = params;
                split.ldc = pitch;
                auto status = dispatchBuffers(context, inputs, 3, code, &split, sizeof(split), gridX, gridY * parts, params.transa);
                if (status != vkdnnSuccess) { return status; }
                auto merge = params;
                merge.lda = pitch;
                merge.transa = GEMM_MERGE_PITCHED_SUM;
                merge.transb = parts;
                vkdnnMemory_t out[] = { scratch, c };
                return dispatchBuffers(context, out, 2, gemmMergeSpirv, &merge, sizeof(merge), (elements + 31) / 32, 1);
            }
        }
    }
    if (params.batches <= 1 && params.beta == 0 && params.alpha != 0 && params.m % 64 == 0 && params.m >= 512 && params.n >= 128 && params.k >= 512 && params.transa == 1 && params.transb == 0 && params.k % 32 == 0 && params.n % 64 != 0 && ((params.aOffset | params.bOffset | params.cOffset | params.lda | params.ldb | params.ldc) & 3) == 0 && limits.maxComputeSharedMemorySize >= 16896 && limits.maxComputeWorkGroupSize[0] >= 128 && limits.maxComputeWorkGroupInvocations >= 128 && context->preserveFloat32 && params.m / 64 <= limits.maxComputeWorkGroupCount[0] && (params.n - 1) / 64 < limits.maxComputeWorkGroupCount[1])
    {
        vkdnnMemory_t io[] = { a, b, c };
        return dispatchBuffers(context, io, 3, gemmTnRegisterTileSpirv, &params, sizeof(params), params.m / 64, (params.n - 1) / 64 + 1, GEMM_TN_REGISTER_DIRECT);
    }
    if (params.batches <= 1 && params.k <= UINT32_MAX - 32 && params.beta == 0 && params.m % 64 == 0 && params.m >= 512 && params.n % 64 == 0 && params.n >= 512 && params.k >= 512 && params.transa == 0 && params.transb == 1 && params.k % 32 != 0 && params.alpha != 0 && limits.maxComputeSharedMemorySize >= 16384 && limits.maxComputeWorkGroupSize[0] >= 128 && limits.maxComputeWorkGroupInvocations >= 128 && params.m / 64 <= limits.maxComputeWorkGroupCount[0] && params.n / 64 <= limits.maxComputeWorkGroupCount[1] && ((params.aOffset | params.bOffset | params.cOffset | params.lda | params.ldb | params.ldc) & 3) == 0 && context->preserveFloat32)
    {
        vkdnnMemory_t io[] = { a, b, c };
        if (params.m % 128 == 0 && params.ldc == params.m && limits.maxComputeSharedMemorySize >= 32768 && limits.maxComputeWorkGroupInvocations >= 256 && limits.maxComputeWorkGroupSize[0] >= 256)
        {
            const bool full = params.n % 128 == 0;
            const bool compact = params.n % 96 == 0;
            if (full || compact)
            {
                static constexpr uint32_t prefetch32[] =
#include "gemm_nt_prefetch_spv.inc"
                    ;
                static constexpr uint32_t prefetch64[] =
#include "gemm_nt_prefetch_index64_spv.inc"
                    ;
                static constexpr vkdnn::ShaderBinary prefetch[] = { prefetch32, prefetch64 };
                GemmCandidates routes;
                routes.add(GemmAlgorithm::RegisterTile);
                if (full) { routes.add(GemmAlgorithm::Prefetch, 0, 128); }
                if (compact) { routes.add(GemmAlgorithm::Prefetch, 0, 96); }
                auto runPanel = [&](GemmPlan plan, vkdnnMemory_t out, size_t offset)
                {
                    auto p = params;
                    p.cOffset = uint32_t(offset);
                    vkdnnMemory_t dst[] = { a, b, out };
                    if (plan.algorithm == GemmAlgorithm::RegisterTile)
                    {
                        return dispatchBuffers(context, dst, 3, gemmNtRegisterTileSpirv, &p, sizeof(p), p.m / 64, p.n / 64, GEMM_NT_REGISTER_DEPTH_TAIL);
                    }
                    const uint32_t columns = plan.columns;
                    return dispatchBuffers(context, dst, 3, prefetch, &p, sizeof(p), p.m / 128, p.n / columns, columns);
                };
                const uint32_t variantMask = uint32_t(full) | (uint32_t(compact) << 1);
                return measuredGemm(context, { MEASURED_GEMM_BATCH_PANEL, params.m, params.n, params.k, params.lda, params.ldb, uint32_t(context->asynchronous), variantMask }, c, params.cOffset, size_t(params.m) * params.n * sizeof(float), false, routes, runPanel, 16, 2);
            }
        }
        return dispatchBuffers(context, io, 3, gemmNtRegisterTileSpirv, &params, sizeof(params), params.m / 64, params.n / 64, GEMM_NT_REGISTER_DEPTH_TAIL);
    }
    // Complete output tiles with a final half slab of K. TN mode 5 masks the last vector loads.
    if (params.batches <= 1 && params.transb == 0 && params.transa <= 1 && params.alpha != 0 && params.beta == 0
        && (params.m | params.n) % 64 == 0 && params.k % 32 == 16 && params.k >= 128 && params.k <= 2048
        && groupsM >= 4 && groupsN >= 4 && tiles >= 256 && params.lda == (params.transa ? params.k : params.m)
        && params.ldb == params.k && params.ldc == params.m && ((params.aOffset | params.bOffset | params.cOffset) & 3u) == 0
        && groupsM <= limits.maxComputeWorkGroupCount[0] && groupsN <= limits.maxComputeWorkGroupCount[1]
        && limits.maxComputeWorkGroupSize[0] >= lanes && limits.maxComputeSharedMemorySize >= nnSharedBytes && context->preserveFloat32)
    {
        auto g = params;
        g.batches = 1;
        vkdnnMemory_t io[] = { a, b, c };
        return dispatchBuffers(context, io, 3, params.transa ? gemmTnRegisterTileSpirv : gemmNnTailSpirv, &g, sizeof(g), groupsM, groupsN, params.transa ? GEMM_TN_REGISTER_MASKED_IMAGE : GEMM_BETA_FIXED);
    }
    // A wide NN grid can saturate the device even when it spans only two or three row tiles.
    const uint32_t minRowTiles = params.transa == 0 && params.transb == 0 ? 2 : 4;
    if (params.batches <= 1 && params.alpha != 0.0f
        && (params.m | params.n) % outputTile == 0 && params.k % reductionTile == 0 && params.k >= 4 * reductionTile
        && ((params.aOffset | params.bOffset | params.cOffset | params.lda | params.ldb | params.ldc) & 3u) == 0
        && uint64_t(groupsM) * groupsN >= 256 && groupsM >= minRowTiles && groupsN >= 4
        && groupsM <= limits.maxComputeWorkGroupCount[0] && groupsN <= limits.maxComputeWorkGroupCount[1]
        && limits.maxComputeWorkGroupSize[0] >= lanes && context->preserveFloat32)
    {
        vkdnnMemory_t buffers[] = { a, b, c };
        if (params.transa == 0 && params.transb == 0 && limits.maxComputeSharedMemorySize >= nnSharedBytes)
        {
            // The square panel trades registers for reuse on well occupied grids.
            const uint64_t squareGroups = uint64_t(groupsM / 2) * (groupsN / 2);
            if (groupsM >= 4 && (groupsM | groupsN) % 2 == 0 && params.k >= 512 && ((squareGroups >= 256 && squareGroups <= 336) || squareGroups >= 832)
                && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeSharedMemorySize >= 2 * sharedBytes)
            {
                // Medium grids share the TN panel's K16 reduction with contiguous A loads.
                if (squareGroups <= 336)
                {
                    // More column panels improve occupancy until the grid spills into another wave.
                    constexpr uint32_t panelColumns = 104;
                    const uint32_t columnGroups = (params.n + panelColumns - 1) / panelColumns;
                    if (params.k <= 4096 && uint64_t(groupsM / 2) * columnGroups <= 330 && columnGroups <= limits.maxComputeWorkGroupCount[1])
                    {
                        // A 256-row tile reuses the same B panel for both halves.
                        constexpr uint32_t tallPanelBytes = 2 * 16 * (256 + panelColumns) * sizeof(float);
                        if (groupsM % 4 == 0 && limits.maxComputeSharedMemorySize >= tallPanelBytes)
                        {
                            return dispatchBuffers(context, buffers, 3, gemmNnTallColumnPanelSpirv, &params, sizeof(params), groupsM / 4, columnGroups, uint32_t(params.beta == 0.0f));
                        }
                        return dispatchBuffers(context, buffers, 3, gemmNnColumnPanelSpirv, &params, sizeof(params), groupsM / 2, columnGroups, uint32_t(params.beta == 0.0f));
                    }
                    return dispatchBuffers(context, buffers, 3, gemmTnSquarePanelSpirv, &params, sizeof(params), groupsM / 2, groupsN / 2, uint32_t(params.beta == 0.0f));
                }
                // Two K16 buffers store 136 rows of A and 128 columns of B.
                constexpr uint32_t panelRows = 136;
                constexpr uint32_t rowPanelBytes = 2 * 16 * (panelRows + 128) * sizeof(float);
                const uint32_t tallGroups = (params.m + panelRows - 1) / panelRows;
                // Prefer 136 rows only when they save a wave. Otherwise the 128-thread
                // address kernel can process complete 128-row tiles without extra strips.
                constexpr uint64_t gridLimit = 1020;
                const bool useTallRows = squareGroups > gridLimit && uint64_t(tallGroups) * (groupsN / 2) <= gridLimit;
                const bool useAddressPanels = properties.vendorID == 0x10de && params.beta == 0.0f && a->address && b->address;
                if (limits.maxComputeSharedMemorySize >= rowPanelBytes && (useTallRows || useAddressPanels))
                {
                    const uint32_t rowGroups = useTallRows ? tallGroups : groupsM / 2;
                    const uint32_t tailRows = params.m % panelRows;
                    // Address panels distribute the remainder across complete 128- and 136-row tiles.
                    // A longer last tile also benefits when the compressed grid saves a wave.
                    if (!useTallRows || (params.k >= 3072 && (useAddressPanels || (tailRows != 0 && tailRows <= 16))))
                    {
                        // Use a single K step when at least one eighth of the panels have 128 rows.
                        // Keep two steps on grids dominated by 136-row panels and when C is read.
                        const uint32_t extendedPanels = (params.m - rowGroups * 128) / 8;
                        uint32_t panelMode = GEMM_SHORT_PANEL_BETA;
                        if (params.beta == 0.0f)
                        {
                            panelMode = (rowGroups - extendedPanels) * 8 >= rowGroups ? GEMM_SHORT_PANEL_FULL : GEMM_SHORT_PANEL_TAIL;
                        }
                        if (a->address && b->address)
                        {
                            struct PanelParams
                            {
                                GemmParams gemm;
                                alignas(8) VkDeviceAddress inputA, inputB;
                            };
                            static_assert(sizeof(PanelParams) == 88);
                            const PanelParams panel{ params, a->address, b->address };
                            // Carry both input fragments across iterations on full panels with a 16 KiB B column stride multiple.
                            constexpr uint32_t strideAlignment = 16 * 1024 / sizeof(float);
                            if (!useTallRows && params.ldb % strideAlignment == 0) { panelMode = GEMM_SHORT_PANEL_PREFETCH; }
                            return dispatchBuffers(context, buffers, 3, gemmNnShortRowAddressSpirv, &panel, sizeof(panel), rowGroups, groupsN / 2, panelMode);
                        }
                        return dispatchBuffers(context, buffers, 3, gemmNnShortRowPanelSpirv, &params, sizeof(params), rowGroups, groupsN / 2, panelMode);
                    }
                    return dispatchBuffers(context, buffers, 3, gemmNnRowPanelSpirv, &params, sizeof(params), rowGroups, groupsN / 2, uint32_t(params.beta == 0.0f));
                }
                return dispatchBuffers(context, buffers, 3, gemmNnSquarePanelSpirv, &params, sizeof(params), groupsM / 2, groupsN / 2, uint32_t(params.beta == 0.0f));
            }
            // Packing four B columns pays off on smaller grids.
            constexpr uint32_t vectorPanelMaxGroups = 448;
            if (groupsM >= 4 && uint64_t(groupsM) * groupsN <= vectorPanelMaxGroups)
            {
                return dispatchBuffers(context, buffers, 3, gemmNnVectorPanelSpirv,
                    &params, sizeof(params), groupsM, groupsN, params.beta == 0.0f ? GEMM_BETA_FIXED : GEMM_BETA_DEFAULT);
            }
            const auto* tile = gemmNnRegisterTileSpirv;
            // On AMD wide grids the K16 loads lose throughput at 2 KiB column strides.
            if (context->properties.vendorID == 0x1002 && groupsM <= 6 && groupsN >= 96 && params.k >= 256 && params.k <= 768 && params.ldb == params.k)
            {
                tile = params.ldb % 512 == 0 ? gemmNnPlainSpirv : gemmNnK16Spirv;
            }
            return dispatchBuffers(context, buffers, 3, tile,
                &params, sizeof(params), groupsM, groupsN, uint32_t(params.beta == 0.0f));
        }
        if (params.transa == 1 && params.transb == 0 && limits.maxComputeSharedMemorySize >= sharedBytes)
        {
            // The larger register tile needs complete panels and enough work to fill the grid.
            // Keep the smaller TN tile for short reductions and grids with a costly partial wave.
            const uint64_t squareGroups = uint64_t(groupsM / 2) * (groupsN / 2);
            if ((groupsM | groupsN) % 2 == 0 && params.k >= 512 && ((squareGroups >= 256 && squareGroups <= 336) || (squareGroups >= 496 && squareGroups <= 672))
                && limits.maxComputeSharedMemorySize >= 2 * sharedBytes)
            {
                return dispatchBuffers(context, buffers, 3, gemmTnSquarePanelSpirv, &params, sizeof(params), groupsM / 2, groupsN / 2, uint32_t(params.beta == 0.0f));
            }
            uint32_t tnMode = params.beta == 0 ? GEMM_TN_REGISTER_OVERWRITE : GEMM_TN_REGISTER_DEFAULT;
            if (params.m % 64 || params.n % 64) { tnMode = GEMM_TN_REGISTER_DIRECT; }
            return dispatchBuffers(context, buffers, 3, gemmTnRegisterTileSpirv,
                &params, sizeof(params), groupsM, groupsN, tnMode);
        }
        if (params.transa == 0 && params.transb == 1 && limits.maxComputeSharedMemorySize >= sharedBytes)
        {
            // Wider column panels reuse A while preserving the original K order.
            const uint64_t wideGroups = uint64_t(groupsM) * (groupsN / 2);
            if (groupsN % 2 == 0 && params.k >= 1024 && wideGroups >= 256 && wideGroups <= 336 && limits.maxComputeSharedMemorySize >= sharedBytes + sharedBytes / 2)
            {
                // The K8 prefetch path loses throughput on larger input working sets.
                if (groupsM % 2 == 0 && limits.maxComputeWorkGroupSize[0] >= 256 && (preferColumn || uint64_t(params.m) + params.n <= ntInputLimit / params.k))
                {
                    // Keep the smaller K8 panels for longer reductions and grids requiring another wave.
                    const uint32_t columnGroups = (params.n + ntPanelColumns - 1) / ntPanelColumns;
                    if ((preferColumn || (params.k <= 4608 && uint64_t(groupsM / 2) * columnGroups <= 170)) && columnGroups <= limits.maxComputeWorkGroupCount[1] && limits.maxComputeSharedMemorySize >= 2 * sharedBytes)
                    {
                        return dispatchBuffers(context, buffers, 3, gemmNtColumnPanelSpirv, &params, sizeof(params), groupsM / 2, columnGroups, uint32_t(params.beta == 0.0f));
                    }
                    return dispatchBuffers(context, buffers, 3, gemmNtSquarePanelSpirv, &params, sizeof(params), groupsM / 2, groupsN / 2, params.beta == 0.0f ? GEMM_NT_SQUARE_BETA_WRITE : GEMM_NT_SQUARE_DIRECT_WRITE);
                }
                return dispatchBuffers(context, buffers, 3, gemmNtWidePanelSpirv, &params, sizeof(params), groupsM, groupsN / 2, uint32_t(params.beta == 0.0f));
            }
            return dispatchBuffers(context, buffers, 3, gemmNtRegisterTileSpirv,
                &params, sizeof(params), groupsM, groupsN, uint32_t(params.beta == 0.0f));
        }
    }
    const auto& original = params;
    // Divide contiguous NT reductions into independent batches, then merge each output once.
    if (params.batches > 1 && params.transa == 0 && params.transb == 1 && params.alpha != 0 && params.beta == 0
        && params.k >= 256 && params.k <= 4096 && params.k % 4 == 0 && params.m >= 32 && params.n >= 32
        && params.m <= 256 && params.n <= 256 && params.ldc == params.m && params.lda == params.m && params.ldb == params.n
        && params.strideA == params.m * params.k && params.strideB == params.n * params.k && params.strideC == params.m * params.n
        && limits.maxComputeWorkGroupSize[0] >= 256 && context->preserveFloat32)
    {
        const uint64_t elements = uint64_t(params.strideC) * params.batches;
        uint32_t parts = 2;
        while (parts < 32 && params.k % (parts * 2) == 0 && params.k / parts >= 128 && elements * parts < 2097152) { parts *= 2; }
        // A chunk below the split threshold cannot recursively allocate the same scratch buffer.
        const uint64_t bytes = elements * parts * sizeof(float);
        if (elements <= 262144 && bytes <= limits.maxStorageBufferRange && params.k / parts < 256)
        {
            if (auto error = reservePartial(context, size_t(bytes), PartialPolicy::AllowEmpty); error != vkdnnSuccess) { return error; }
            if (auto scratch = context->convolutionPartial)
            {
                auto chunk = params;
                chunk.k /= parts;
                chunk.strideA /= parts;
                chunk.strideB /= parts;
                chunk.batches *= parts;
                chunk.alpha = 1;
                chunk.cOffset = 0;
                auto error = gemmBuffers(context, a, b, scratch, chunk);
                if (error != vkdnnSuccess) { return error; }
                auto merge = params;
                merge.transa = GEMM_MERGE_COLUMN_SUM;
                merge.transb = parts;
                merge.m = params.strideC;
                merge.n = params.batches;
                vkdnnMemory_t out[] = { scratch, c };
                return dispatchBuffers(context, out, 2, gemmMergeSpirv, &merge, sizeof(merge), uint32_t((elements + 255) / 256), 1);
            }
        }
    }
    const uint32_t skinnyColumns = params.k % 32 == 0 && params.k >= 128 && params.batches > 1 ? 8 : 32;
    const uint64_t wideTileGroups = uint64_t((params.m + 31u) / 32u) * (params.n / 32u) * params.batches;
    // The 32x32 tile reuses inputs across more columns, but needs enough workgroups to fill the device.
    const bool preferWideBatchTile = skinnyColumns == 8 && wideTileGroups >= 512
        && properties.limits.maxComputeSharedMemorySize >= 8320;
    if (!(params.batches > 1 && params.n > 256) && !preferWideBatchTile && params.alpha != 0 && params.transa == 0 && params.transb <= 1 && params.m >= 32 && params.m <= 64 && params.n >= 128 && params.n % 32 == 0 && params.k >= 32 && ((params.m | params.aOffset | params.cOffset | params.lda | params.ldc | params.strideA | params.strideC) & 1) == 0 && uint64_t(params.n / skinnyColumns) * std::max(1u, params.batches) <= properties.limits.maxComputeWorkGroupCount[1])
    {
        static constexpr uint32_t code32[] =
#include "gemm_skinny_spv.inc"
            ;
        static constexpr uint32_t code64[] =
#include "gemm_skinny_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary code[] = { code32, code64 };
        vkdnnMemory_t buffers[] = { a, b, c };
        return dispatchBuffers(context, buffers, 3, code, &params, sizeof(params), (params.m + 15) / 16, params.n / skinnyColumns * std::max(1u, params.batches));
    }
    constexpr uint32_t narrowSplits = 32, narrowColumns = 16;
    constexpr size_t partialCapacity = size_t(4) * 1024 * 64 * sizeof(float);
    const uint64_t outputElements = uint64_t(params.m) * params.n;
    const uint32_t columnTiles = params.n / 4 + uint32_t(params.n % 4 != 0);
    if (params.batches <= 1 && params.alpha != 0 && params.transa == 0 && params.transb == 0 && params.n <= narrowColumns && params.k >= 512 && params.m % 32 == 0 && ((params.aOffset | params.lda) & 3) == 0
        && outputElements <= partialCapacity / (narrowSplits * sizeof(float)) && partialCapacity <= properties.limits.maxStorageBufferRange
        && params.m / 32 <= properties.limits.maxComputeWorkGroupCount[0] && columnTiles * narrowSplits <= properties.limits.maxComputeWorkGroupCount[1]
        && (outputElements + 255) / 256 <= properties.limits.maxComputeWorkGroupCount[0])
    {
        static constexpr uint32_t code32[] =
#include "gemm_narrow_output_nn_spv.inc"
            ;
        static constexpr uint32_t code64[] =
#include "gemm_narrow_output_nn_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary code[] = { code32, code64 };
        if (!context->gemmPartial)
        {
            auto status = allocateMemory(context, &context->gemmPartial, partialCapacity);
            if (status != vkdnnSuccess) { return status; }
        }
        vkdnnMemory_t buffers[] = { a, b, context->gemmPartial };
        auto status = dispatchBuffers(context, buffers, 3, code, &params, sizeof(params), params.m / 32, columnTiles * narrowSplits, params.n);
        if (status != vkdnnSuccess) { return status; }
        auto merge = params;
        merge.transa = GEMM_MERGE_THIRTY_TWO_PLANES;
        vkdnnMemory_t out[] = { context->gemmPartial, c };
        return dispatchBuffers(context, out, 2, gemmMergeSpirv, &merge, sizeof(merge), uint32_t((outputElements + 255) / 256), 1);
    }
    const uint32_t tnGroups = params.k / 4 <= 32 ? params.m / 2 + params.m % 2 : params.m;
    if (params.batches <= 1 && params.alpha != 0 && params.transa == 1 && params.transb == 0 && params.n <= 8 && params.k >= 64 && ((params.aOffset | params.bOffset | params.k | params.lda | params.ldb) & 3) == 0 && tnGroups <= properties.limits.maxComputeWorkGroupCount[0])
    {
        static constexpr uint32_t code32[] =
#include "gemm_narrow_output_tn_spv.inc"
            ;
        static constexpr uint32_t code64[] =
#include "gemm_narrow_output_tn_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary code[] = { code32, code64 };
        vkdnnMemory_t buffers[] = { a, b, c };
        return dispatchBuffers(context, buffers, 3, code, &params, sizeof(params), tnGroups, 1, params.n);
    }
    if (params.batches <= 1 && params.alpha != 0 && params.transa == 0 && params.transb == 1 && params.k > 0 && params.k <= 16 && params.m >= 64 && params.n >= 64 && ((params.aOffset | params.cOffset | params.m | params.n | params.lda | params.ldc) & 3) == 0 && params.n / 4 <= properties.limits.maxComputeWorkGroupCount[1] && (params.m / 4 + 63) / 64 <= properties.limits.maxComputeWorkGroupCount[0])
    {
        static constexpr uint32_t code32[] =
#include "gemm_short_reduction_nt_spv.inc"
            ;
        static constexpr uint32_t code64[] =
#include "gemm_short_reduction_nt_index64_spv.inc"
            ;
        static constexpr vkdnn::ShaderBinary code[] = { code32, code64 };
        vkdnnMemory_t buffers[] = { a, b, c };
        return dispatchBuffers(context, buffers, 3, code, &params, sizeof(params), (params.m / 4 + 63) / 64, params.n / 4, params.k);
    }
    if (params.batches > 1)
    {
        vkdnnMemory_t buffers[] = { a, b, c };
        const auto& cap = properties.limits;
        // Keep thin products batched when their output or reduction fits a short tile.
        if (useThinBatchedGemm(context, params)
            && std::min({ params.m, params.n, params.k }) < 32 && cap.maxComputeSharedMemorySize >= 4224
            && (params.m + 31) / 32 <= cap.maxComputeWorkGroupCount[0]
            && uint64_t((params.n + 31) / 32) * params.batches <= cap.maxComputeWorkGroupCount[1])
        {
            return dispatchBuffers(context, buffers, 3, gemmBatchTailSpirv, &params, sizeof(params), (params.m + 31) / 32, ((params.n + 31) / 32) * params.batches, gemmBatchTailRoute(params.transa, params.transb));
        }
        // Mask only the last column tile when both operands support vector loads.
        const bool nvidiaBatch = deviceVendorFromId(properties.vendorID) == DeviceVendor::Nvidia && params.batches >= 32;
        const bool columnsTail = nvidiaBatch && !params.transa && !params.transb && params.n >= 64 && params.n <= 256
            && params.n % 32 != 0 && params.m <= 128 && params.k <= 256;
        const bool compactNt = nvidiaBatch && !params.transa && params.transb && params.m >= 64 && params.n >= 64;
        // Each workgroup owns a complete attention tile. Specialize the two operand layouts.
        if (context->preserveFloat32 && params.alpha != 0 && params.beta == 0 && params.transa + params.transb <= 1
            && (params.m | params.k) % 32 == 0 && (params.n % 32 == 0 || columnsTail) && params.k >= 32 && params.k <= 4096
            && (columnsTail || ((compactNt || std::max(params.m, params.n) >= 256) && std::min({ params.m, params.n, params.k }) <= 64))
            && ((params.aOffset | params.bOffset | params.cOffset | params.lda | params.ldb | params.ldc | params.strideA | params.strideB | params.strideC) & 3u) == 0
            && cap.maxComputeSharedMemorySize >= 9216 && cap.maxComputeWorkGroupSize[0] >= 64 && params.m / 32 <= cap.maxComputeWorkGroupCount[0])
        {
            static constexpr uint32_t panel32[] =
#include "gemm_batch_panel_spv.inc"
                ;
            static constexpr uint32_t panel64[] =
#include "gemm_batch_panel_index64_spv.inc"
                ;
            static constexpr ShaderBinary panel[] = { panel32, panel64 };
            const uint32_t variant = batchPanelRoute(params, columnsTail, false);
            return dispatchBuffers(context, buffers, 3, panel, &params, sizeof(params), params.m / 32, ((params.n + 31) / 32) * params.batches, variant);
        }
        // NN attention panels use 40 columns when they waste less work than 32-column tiles.
        if (properties.vendorID == 0x1002 && context->preserveFloat32 && !params.transa && !params.transb && params.alpha == 1 && params.beta == 0
            && params.m >= 64 && params.m <= 512 && params.n >= 128 && params.n <= 512 && params.k >= 32 && params.k <= 512
            && cap.maxComputeSharedMemorySize >= 8192 && cap.maxComputeWorkGroupInvocations >= 64 && cap.maxComputeWorkGroupSize[0] >= 64
            && (params.n + 39) / 40 * 40 < (params.n + 31) / 32 * 32 && uint64_t((params.n + 39) / 40) * params.batches <= cap.maxComputeWorkGroupCount[1])
        {
            static constexpr uint32_t nn32[] =
#include "gemm_batch_strip_spv.inc"
                ;
            static constexpr uint32_t nn64[] =
#include "gemm_batch_strip_index64_spv.inc"
                ;
            static constexpr ShaderBinary strip[] = { nn32, nn64 };
            const bool aligned = ((params.aOffset | params.cOffset | params.strideA | params.strideC | params.lda | params.ldc) & 3u) == 0 && params.m % 64 == 0;
            const bool wide = aligned && params.m <= 128 && params.k >= 128;
            const bool square = params.m >= 128 && params.k <= 64 && params.k % 8 == 0 && (params.m + 39) / 40 * 40 < (params.m + 31) / 32 * 32;
            const uint32_t rows = wide ? 64 : 40;
            const uint32_t gx = (params.m + rows - 1) / rows;
            if ((wide || square) && gx <= cap.maxComputeWorkGroupCount[0])
            {
                return dispatchBuffers(context, buffers, 3, strip, &params, sizeof(params), gx, (params.n + 39) / 40 * params.batches, wide ? GEMM_BATCH_STRIP_WIDE_TILE : GEMM_BATCH_STRIP_BASE);
            }
        }
        // Minimize padding on unaligned attention products with short head dimensions.
        if ((properties.vendorID == 0x10de || (properties.vendorID == 0x1002 && params.transa == 1)) && context->preserveFloat32 && params.alpha != 0 && params.beta == 0 && params.m >= 64 && params.n >= 64 && params.m <= 4096 && params.n <= 4096 && params.k >= 16 && cap.maxComputeSharedMemorySize >= 6720 && cap.maxComputeWorkGroupInvocations >= 64 && cap.maxComputeWorkGroupSize[0] >= 64)
        {
            uint32_t mode = GEMM_NT_TAIL_WIDE_B, gx = 0, gy = 0;
            const bool alignedA = ((params.lda | params.strideA | params.aOffset) & 3u) == 0;
            const bool alignedB = ((params.ldb | params.strideB | params.bOffset) & 3u) == 0;
            const bool alignedC = ((params.ldc | params.strideC | params.cOffset) & 3u) == 0;
            if (params.transa == 1 && !params.transb && params.k % 16 == 0 && params.k <= 128 && params.m >= 128 && params.n >= 96 && alignedA && alignedB
                && ((properties.vendorID == 0x10de && params.k > 64 && params.n % 32 != 0) || (params.k <= 64 && params.n >= 128 && uint64_t((params.m + 39) / 40) * ((params.n + 39) / 40) * 1600 < uint64_t((params.m + 31) / 32) * ((params.n + 31) / 32) * 1024)))
            {
                mode = GEMM_NT_TAIL_PACKED_TAIL;
                gx = (params.m + 39) / 40;
                gy = (params.n + 39) / 40;
            }
            if (!params.transa && params.transb <= 1 && params.k >= 128 && params.k <= 512 && cap.maxComputeSharedMemorySize >= 8256)
            {
                bool swap = params.transb && params.n % 64 == 0 && params.n <= 128 && params.m >= 128 && alignedB;
                uint32_t rows = swap ? params.n : params.m, cols = swap ? params.m : params.n;
                if (rows % 64 == 0 && rows <= 128 && cols >= 128 && cols <= 512 && (swap || (alignedA && alignedC)) && (cols + 39) / 40 * 40 < (cols + 31) / 32 * 32 && (params.transb || params.batches >= 256))
                {
                    mode = params.transb ? GEMM_NT_TAIL_WIDE_DEPTH : GEMM_NT_TAIL_COLUMN_MAJOR;
                    if (swap)
                    {
                        mode = GEMM_NT_TAIL_SWAP_INPUTS;
                    }
                    gx = rows / 64;
                    gy = (cols + 39) / 40;
                    // Split the row tile to expose more work on small NT batches.
                    if (params.transb && uint64_t(gx) * gy * params.batches <= 1360)
                    {
                        mode = swap ? GEMM_NT_TAIL_HALF_PANEL_SWAP : GEMM_NT_TAIL_HALF_PANEL;
                        gx *= 2;
                    }
                }
            }
            if (gx != 0 && gx <= cap.maxComputeWorkGroupCount[0] && uint64_t(gy) * params.batches <= cap.maxComputeWorkGroupCount[1])
            {
                static constexpr uint32_t short32[] =
#include "gemm_batch_nt_tail_spv.inc"
                    ;
                static constexpr uint32_t short64[] =
#include "gemm_batch_nt_tail_index64_spv.inc"
                    ;
                static constexpr ShaderBinary code[] = { short32, short64 };
                vkdnnMemory_t io[] = { a, b, c, c };
                if (mode == GEMM_NT_TAIL_SWAP_INPUTS || mode == GEMM_NT_TAIL_HALF_PANEL_SWAP)
                {
                    std::swap(io[0], io[1]);
                }
                return dispatchBuffers(context, io, 4, code, &params, sizeof(params), gx, gy * params.batches, mode);
            }
        }
        // Handle unaligned attention matrices without padding the full batch.
        if (params.alpha != 0 && params.beta == 0 && context->preserveFloat32 && params.transa + params.transb <= 1 && params.m >= 32 && params.n >= 32 && params.k >= 32 && std::max({ params.m, params.n, params.k }) <= 4096 && ((params.m | params.n | params.k) & 31u) != 0 && cap.maxComputeSharedMemorySize >= 6400)
        {
            const bool nt = params.transb != 0;
            const bool wideA = nt && params.m % 64 == 0 && (params.aOffset | params.lda | params.strideA | params.cOffset | params.ldc | params.strideC) % 4 == 0;
            const bool wideB = nt && params.n % 64 == 0 && (params.bOffset | params.ldb | params.strideB) % 4 == 0;
            // Read aligned NN or NT rows in vectors while masking the opposite panel.
            // For longer unaligned NN panels, pack complete 64-row blocks.
            // Smaller batches need enough columns to amortize edge masking.
            const bool longPanel = !nt && params.m % 64 == 0 && params.m <= 128 && params.n >= 128 && params.n <= 512 && params.k >= 128 && params.k <= 512
                && params.batches >= 32 && (params.batches >= 128 || params.n >= 256);
            const bool packedRows = !params.transa && !wideA && !wideB && params.m % 32 == 0 && ((params.n <= 64 && params.k <= 64) || longPanel) && (params.aOffset | params.lda | params.strideA | params.cOffset | params.ldc | params.strideC) % 4 == 0;
            const uint32_t rows = wideA ? 64 : 32;
            const uint32_t cols = (wideB && !wideA) || packedRows ? 64 : 32;
            uint32_t gx = (params.m + rows - 1) / rows;
            uint64_t gy = uint64_t((params.n + cols - 1) / cols) * params.batches;
            if (gx <= cap.maxComputeWorkGroupCount[0] && gy <= cap.maxComputeWorkGroupCount[1])
            {
                if (wideA || wideB || packedRows)
                {
                    static constexpr uint32_t packed32[] =
#include "gemm_batch_nt_tail_spv.inc"
                        ;
                    static constexpr uint32_t packed64[] =
#include "gemm_batch_nt_tail_index64_spv.inc"
                        ;
                    static constexpr vkdnn::ShaderBinary packed[] = { packed32, packed64 };
                    const bool first = wideA || packedRows;
                    vkdnnMemory_t io[] = { first ? a : b, first ? b : a, c, c };
                    uint32_t mode = wideA ? GEMM_NT_TAIL_WIDE_A : GEMM_NT_TAIL_WIDE_B;
                    if (packedRows) { mode = params.transb ? GEMM_NT_TAIL_PACKED_NT : GEMM_NT_TAIL_PACKED_NN; }
                    return dispatchBuffers(context, io, 4, packed, &params, sizeof(params), gx, uint32_t(gy), mode);
                }
                const bool small = params.m <= 64 && params.n <= 64 && params.k <= 64;
                const bool shortRows = params.m <= 64 && params.n >= 128 && params.k >= 128 && !nt && (params.transa != 0 || gx * gy < 512);
                if (small || shortRows || (nt && params.k >= 64) || std::max({ params.m, params.n, params.k }) > 256)
                {
                    return dispatchBuffers(context, buffers, 3, gemmBatchTailSpirv, &params, sizeof(params), gx, uint32_t(gy), gemmBatchTailRoute(params.transa, params.transb));
                }
            }
        }
        if (params.n >= 128 && params.m >= 32 && params.k >= 32 && properties.limits.maxComputeSharedMemorySize >= 8320)
        {
            const uint32_t groupsX = (params.m + 31) / 32, groupsY = ((params.n + 31) / 32) * params.batches;
            const auto& limits = properties.limits;
            // The packed TN kernel targets short reductions with enough output tiles to fill the device.
            if (params.transa == 1 && params.transb == 0 && params.k <= 64 && uint64_t(groupsX) * groupsY >= 2048
                && limits.maxComputeWorkGroupInvocations >= 128 && limits.maxComputeWorkGroupSize[0] >= 128
                && groupsX <= limits.maxComputeWorkGroupCount[0] && groupsY <= limits.maxComputeWorkGroupCount[1])
            {
                if (((params.k | params.lda | params.ldb | params.strideA | params.strideB | params.aOffset | params.bOffset) & 1u) == 0)
                {
                    if (((params.m | params.ldc | params.strideC | params.cOffset) & 1u) == 0)
                    {
                        static constexpr uint32_t vectorEpilogue32[] =
#include "gemm_batched_tn_vec2_epilogue_spv.inc"
                            ;
                        static constexpr uint32_t vectorEpilogue64[] =
#include "gemm_batched_tn_vec2_epilogue_index64_spv.inc"
                            ;
                        static constexpr vkdnn::ShaderBinary vectorEpilogue[] = { vectorEpilogue32, vectorEpilogue64 };
                        return dispatchBuffers(context, buffers, 3, vectorEpilogue, &params, sizeof(params), groupsX, groupsY);
                    }
                    static constexpr uint32_t vectorLoad32[] =
#include "gemm_batched_tn_vec2_load_spv.inc"
                        ;
                    static constexpr uint32_t vectorLoad64[] =
#include "gemm_batched_tn_vec2_load_index64_spv.inc"
                        ;
                    static constexpr vkdnn::ShaderBinary vectorLoad[] = { vectorLoad32, vectorLoad64 };
                    return dispatchBuffers(context, buffers, 3, vectorLoad, &params, sizeof(params), groupsX, groupsY);
                }
                static constexpr uint32_t code32[] =
#include "gemm_batched_tn_row_pair_spv.inc"
                    ;
                static constexpr uint32_t code64[] =
#include "gemm_batched_tn_row_pair_index64_spv.inc"
                    ;
                static constexpr vkdnn::ShaderBinary code[] = { code32, code64 };
                return dispatchBuffers(context, buffers, 3, code, &params, sizeof(params), groupsX, groupsY);
            }
            if (params.transa == 0 && params.transb == 0 && uint64_t(groupsX) * groupsY >= 512)
            {
                static constexpr uint32_t code32[] =
#include "gemm_batched_nn_row_pair_spv.inc"
                    ;
                static constexpr uint32_t code64[] =
#include "gemm_batched_nn_row_pair_index64_spv.inc"
                    ;
                static constexpr vkdnn::ShaderBinary code[] = { code32, code64 };
                return dispatchBuffers(context, buffers, 3, code, &params, sizeof(params), groupsX, groupsY);
            }
            if (params.transa == 0 && params.transb == 1 && uint64_t(groupsX) * groupsY >= 512)
            {
                static constexpr uint32_t code32[] =
#include "gemm_batched_nt_row_pair_spv.inc"
                    ;
                static constexpr uint32_t code64[] =
#include "gemm_batched_nt_row_pair_index64_spv.inc"
                    ;
                static constexpr vkdnn::ShaderBinary code[] = { code32, code64 };
                return dispatchBuffers(context, buffers, 3, code, &params, sizeof(params), groupsX, groupsY);
            }
            return dispatchBuffers(context, buffers, 3, gemmBatchSpirv, &params, sizeof(params), groupsX, groupsY);
        }
        return dispatchBuffers(context, buffers, 3, gemmSpirv, &params, sizeof(params), (params.m + 15) / 16, ((params.n + 15) / 16) * params.batches);
    }
    auto run = [&](GemmPlan plan, vkdnnMemory_t out, size_t offset)
    {
        const bool split = plan.algorithm == GemmAlgorithm::SplitFour;
        auto params = original;
        params.cOffset = uint32_t(offset);
        vkdnnMemory_t c = out;
        vkdnnMemory_t buffers[] = { a, b, c };
        const bool splitNn = params.transa == 0;
        if (split)
        {
            // Bounded shape gate permits one fixed-capacity allocation, never resize/free in flight.
            if (partialCapacity > properties.limits.maxStorageBufferRange) { return vkdnnErrorNotSupported; }
            if (!context->gemmPartial)
            {
                auto status = allocateMemory(context, &context->gemmPartial, partialCapacity);
                if (status != vkdnnSuccess) { return status; }
            }
            // The existing dispatch barriers serialize partial writes, merge reads and the next reuse.
            vkdnnMemory_t partialBuffers[] = { a, b, context->gemmPartial };
            const auto* splitShader = splitNn ? gemmSplitNnSpirv : gemmSplitSpirv;
            auto status = dispatchBuffers(context, partialBuffers, 3, splitShader,
                &params, sizeof(params), (params.m + 31u) / 32u, 4 * ((params.n + 31u) / 32u));
            if (status != vkdnnSuccess) { return status; }
            vkdnnMemory_t finalBuffers[] = { context->gemmPartial, c };
            auto merge = params;
            merge.transa = GEMM_MERGE_FOUR_PLANES;
            return dispatchBuffers(context, finalBuffers, 2, gemmMergeSpirv,
                &merge, sizeof(merge), (params.m * params.n + 255u) / 256u, 1);
        }
        if (params.transa == 0 && params.transb == 1 && params.alpha != 0 && params.k > 0 && params.k <= 8 && params.m >= 64 && params.n >= 64)
        {
            params.transa = GEMM_OP_SHORT_DEPTH;
            return dispatchBuffers(context, buffers, 3, gemmSpirv, &params, sizeof(params), (params.m + 63u) / 64u, (params.n + 15u) / 16u);
        }
        if (params.transa <= 1 && params.transb <= 1 && params.m <= 16 && params.k >= 128)
        {
            return dispatchBuffers(context, buffers, 3, gemmSpirv, &params, sizeof(params), (params.m + 3u) / 4u, params.n);
        }
        if (params.transa <= 1 && params.transb <= 1 && params.m >= 128 && params.n >= 32 && params.k >= 32)
        {
            if (params.transa == 1 && params.transb == 0 && properties.limits.maxComputeSharedMemorySize >= 8320)
            {
                return dispatchBuffers(context, buffers, 3, gemmTnSpirv, &params, sizeof(params), (params.m + 31u) / 32u, (params.n + 31u) / 32u);
            }
            return dispatchBuffers(context, buffers, 3, gemmSpirv, &params, sizeof(params), (params.m + 31u) / 32u, (params.n + 31u) / 32u);
        }
        return dispatchBuffers(context, buffers, 3, gemmSpirv, &params, sizeof(params), (params.m + 15u) / 16u, (params.n + 15u) / 16u);
    };
    // Four partial planes must fit the bounded scratch allocation. Both kernels mask tile tails.
    if (params.alpha != 0 && params.m && params.n && params.transa <= 1 && params.transb == 0 && params.k >= 4 && params.k <= UINT32_MAX / 4 && uint64_t(params.m) * params.n <= 1024 * 64 && properties.limits.maxComputeSharedMemorySize >= 8320 && properties.limits.maxStorageBufferRange >= 1024 * 1024 && 4 * ((params.n + 31) / 32) <= properties.limits.maxComputeWorkGroupCount[1])
    {
        size_t bytes = (size_t(params.n - 1) * params.ldc + params.m) * sizeof(float);
        GemmCandidates routes;
        routes.add(GemmAlgorithm::Direct);
        routes.add(GemmAlgorithm::SplitFour, 4);
        return measuredGemm(context, { MEASURED_GEMM_GENERAL, params.m, params.n, params.k, params.transa, params.lda, params.ldb, params.ldc, uint32_t(params.beta != 0), uint32_t(context->asynchronous) }, c, params.cOffset, bytes, params.beta != 0, routes, run, 32, 2);
    }
    return run({ GemmAlgorithm::Direct }, c, params.cOffset);
}

vkdnnError_t vkdnn::gemmBuffers(ContextHandle context, vkdnnMemory_t a, vkdnnMemory_t b, vkdnnMemory_t c, const GemmParams& params)
{
    const auto& limits = context->properties.limits;
    const auto vendor = deviceVendorFromId(context->properties.vendorID);
    const bool amd = vendor == DeviceVendor::Amd;
    const uint32_t minOutput = amd ? 8 : 32;
    const uint32_t minDepth = amd ? 4 : 16;
    if ((!amd && vendor != DeviceVendor::Nvidia) || !context->preserveFloat32 || params.alpha != 1 || params.beta != 0
        || params.transa + params.transb > 1 || params.m < minOutput || params.n < minOutput || params.k < minDepth || a == c || b == c)
    {
        return gemmDefault(context, a, b, c, params);
    }

    const uint32_t batches = std::max(params.batches, 1u);
    const uint32_t scalarX = (params.m - 1) / 128 + 1, scalarY = (params.n - 1) / 128 + 1;
    const uint32_t panelX = (params.m - 1) / 32 + 1, panelY = (params.n - 1) / 32 + 1;
    const bool scalar = std::min(params.m, params.n) >= 96 && std::max(params.m, params.n) >= 512 && params.k >= 96 && params.k <= 8192
        && (((params.m | params.n) & 127u) || (params.k & 7u))
        && uint64_t(scalarX) * scalarY * batches >= 16
        && scalarX <= limits.maxComputeWorkGroupCount[0] && uint64_t(scalarY) * batches <= limits.maxComputeWorkGroupCount[1]
        && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeWorkGroupInvocations >= 256 && limits.maxComputeSharedMemorySize >= 16384;
    const bool tail = (params.n & 31u) != 0;
    const bool vector = (params.m | params.k) % 32 == 0 && (!tail || (!params.transa && !params.transb))
        && (std::max(params.m, params.n) <= 1024 || (std::min(params.m, params.n) <= 256 && std::max(params.m, params.n) <= 8192 && params.k <= 1024)) && params.k <= 4096
        && ((params.aOffset | params.bOffset | params.cOffset | params.lda | params.ldb | params.ldc
                | params.strideA | params.strideB | params.strideC)
               & 3u)
            == 0
        && panelX <= limits.maxComputeWorkGroupCount[0] && uint64_t(panelY) * batches <= limits.maxComputeWorkGroupCount[1]
        && limits.maxComputeWorkGroupSize[0] >= 64 && limits.maxComputeWorkGroupInvocations >= 64 && limits.maxComputeSharedMemorySize >= 9216;
    const bool maskedBatch = (batches > 1 || amd) && params.ldc == params.m && params.k <= 2048
        && (std::max(params.m, params.n) <= 1024 || (std::min(params.m, params.n) <= 256 && std::max(params.m, params.n) <= 8192))
        && (params.m - 1) / 64 + 1 <= limits.maxComputeWorkGroupCount[0]
        && uint64_t((params.n - 1) / 32 + 1) * batches <= limits.maxComputeWorkGroupCount[1]
        && limits.maxComputeWorkGroupSize[0] >= 128 && limits.maxComputeWorkGroupInvocations >= 128
        && limits.maxComputeSharedMemorySize >= 32 * (65 + 33) * sizeof(float);
    const uint32_t edgeX = (params.m - 1) / 64 + 1, edgeY = (params.n - 1) / 64 + 1;
    const bool amdSquareBatch = amd && batches > 1 && std::max(params.m, params.n) <= 1024 && std::min(params.m, params.n) > 512;
    const bool largeAligned = amd && batches == 1 && !params.transa && !params.transb && params.k <= 4096 && params.m % 64 == 0 && params.n % 64 == 0;
    const bool edge = params.k >= 16 && (largeAligned || params.k <= 2048) && (largeAligned || amdSquareBatch || ((params.m | params.n | params.k) & 31u) || (std::min(params.m, params.n) <= 512 && (batches > 1 || std::max(params.m, params.n) <= 1024)))
        && (amd || uint64_t(edgeX) * edgeY * batches >= 16u) && edgeX <= limits.maxComputeWorkGroupCount[0]
        && uint64_t(edgeY) * batches <= limits.maxComputeWorkGroupCount[1]
        && limits.maxComputeWorkGroupSize[0] >= 128 && limits.maxComputeWorkGroupInvocations >= 128 && limits.maxComputeSharedMemorySize >= 8192;
    // Split dense output planes when a short grid leaves too few independent tiles.
    // Each split spans complete K8 slabs except for the last slab of the product.
    const bool oddPanel = ((params.m | params.n | params.k) & 3u) != 0;
    const bool largeTail = edge && oddPanel && batches == 1 && ((params.aOffset | (params.transa ? params.k : params.m) | params.lda) & 3u) == 0
        && params.m >= 160 && params.n >= 160 && params.k >= 128;
    const auto shortAxis = std::min(params.m, params.n);
    const bool denseBatch = batches == 1 || uint64_t(params.m) * params.n == params.strideC;
    const bool narrowTail = edge && oddPanel && !params.transa && shortAxis >= 64 && shortAxis <= 256
        && params.k >= 192 && params.k <= 1024 && (batches == 1 || denseBatch);
    // The split panel reads transposed A in vec4 units and writes packed rows.
    const bool vectorTranspose = params.transa && ((params.k | params.m | params.lda | params.aOffset | params.strideA) & 3u) == 0;
    const uint64_t batchTiles = uint64_t(edgeX) * edgeY * batches;
    const bool deepBatch = denseBatch && (edge || batches > 1) && (!params.transa || vectorTranspose) && shortAxis >= 64 && shortAxis <= 512
        && params.k >= 192 && params.k <= 4096 && batchTiles <= 512;
    const bool deepSingle = batches == 1 && (!params.transa || vectorTranspose) && params.k >= 4096 && params.k <= 16384
        && shortAxis >= 64 && shortAxis <= 256 && std::max(params.m, params.n) <= 512;
    uint32_t maxSlices = 8;
    // Fit the split grid to one wave of square tiles on medium products.
    if (largeTail && params.k <= 512 && uint64_t(edgeX) * edgeY <= 64)
    {
        constexpr uint32_t waveGroups = 170;
        maxSlices = 2 * ((waveGroups + edgeX * edgeY - 1) / (edgeX * edgeY));
    }
    if (narrowTail || deepBatch) { maxSlices = 4; }
    if (deepBatch && batchTiles <= 128) { maxSlices = 6; }
    if (deepBatch && batchTiles < 64) { maxSlices = std::min(32u, uint32_t(340 / batchTiles)); }
    if (deepSingle) { maxSlices = std::min(64u, params.k / 128); }
    const uint64_t splitElements = uint64_t(params.m) * params.n * batches;
    const bool splitEdge = (largeTail || narrowTail || deepBatch || deepSingle) && params.ldc == params.m
        && splitElements <= std::min<uint64_t>(limits.maxStorageBufferRange, 64ull * 1024 * 1024) / (maxSlices * sizeof(float))
        && uint64_t(edgeY) * batches * maxSlices <= limits.maxComputeWorkGroupCount[1] && (splitElements + 255) / 256 <= limits.maxComputeWorkGroupCount[0]
        && limits.maxComputeWorkGroupSize[0] >= 256 && limits.maxComputeWorkGroupInvocations >= 256 && limits.maxComputeSharedMemorySize >= 12288
        && context->convolutionPartial != a && context->convolutionPartial != b && context->convolutionPartial != c;
    const bool maskedVector = maskedBatch && !params.transb
        && ((params.k | params.ldb | params.bOffset | params.strideB) & 3u) == 0;
    // Batch small output grids across depth and merge only tightly packed planes.
    const bool splitBatch = amd && denseBatch && batches > 1 && batchTiles <= 128;
    const bool narrowSplit = (batches == 1 || splitBatch) && params.ldc == params.m && shortAxis <= (amd ? 256u : 128u)
        && params.k >= (amd ? 32u : 128u) && params.k <= (amd ? 8192u : 2048u) && uint64_t(params.m) * params.n <= 131072
        && limits.maxComputeWorkGroupSize[0] >= 128 && limits.maxComputeWorkGroupInvocations >= 128
        && limits.maxComputeSharedMemorySize >= 32 * (65 + 33) * sizeof(float)
        && context->convolutionPartial != a && context->convolutionPartial != b && context->convolutionPartial != c;
    const bool ordinaryBatch = params.m <= 256 && params.n <= 256 && params.k <= 256;
    const uint32_t narrow = std::min({ params.m, params.n, params.k });
    const uint32_t wide = std::max({ params.m, params.n, params.k });
    const bool wantsSlices = batches > 1 && !ordinaryBatch && !(wide <= 4096 && narrow <= 160)
        && !compactSplitReduction(params);
    const uint64_t elements = uint64_t(batches - 1) * params.strideC + uint64_t(params.n - 1) * params.ldc + params.m;
    const auto routes = makeMainGemmCandidates(scalar, vector, edge, splitEdge, maxSlices,
        maskedBatch, maskedVector, narrowSplit, wantsSlices);
    if (routes.count == 1 || elements > std::min<uint64_t>(limits.maxStorageBufferRange / sizeof(float), 16 * 1024 * 1024u))
    {
        return gemmDefault(context, a, b, c, params);
    }

    return measuredGemm(context, { MEASURED_GEMM_BATCHED, params.m, params.n, params.k, params.lda, params.ldb, params.ldc, params.transa, params.transb, params.strideA, params.strideB, params.strideC, batches, params.aOffset & 3u, params.bOffset & 3u, params.cOffset & 3u, uint32_t(context->asynchronous), uint32_t(splitEdge), uint32_t(narrowSplit) }, c, params.cOffset, size_t(elements) * sizeof(float), false, routes, [&](GemmPlan plan, vkdnnMemory_t out, size_t offset)
        {
            auto p = params;
            p.cOffset = uint32_t(offset);
            vkdnnMemory_t io[] = { a, b, out };
            const auto choice = plan.algorithm;
            if (choice == GemmAlgorithm::Default) { return gemmDefault(context, a, b, out, p); }
            if (choice == GemmAlgorithm::ScalarPanel)
            {
                static constexpr uint32_t code32[] =
#include "gemm_scalar_panel_spv.inc"
                    ;
                static constexpr uint32_t code64[] =
#include "gemm_scalar_panel_index64_spv.inc"
                    ;
                static constexpr ShaderBinary code[] = { code32, code64 };
                uint32_t route = GEMM_PANEL_SCALAR_ROWS;
                if (p.transa && p.transb) { route = GEMM_PANEL_SCALAR_ROWS_TRANSPOSE_AB; }
                else if (p.transa) { route = GEMM_PANEL_SCALAR_ROWS_TRANSPOSE_A; }
                else if (p.transb) { route = GEMM_PANEL_SCALAR_ROWS_TRANSPOSE_B; }
                return dispatchBuffers(context, io, 3, code, &p, sizeof(p), scalarX, scalarY * batches, route);
            }
            if (choice == GemmAlgorithm::VectorPanel)
            {
                static constexpr uint32_t code32[] =
#include "gemm_batch_panel_spv.inc"
                    ;
                static constexpr uint32_t code64[] =
#include "gemm_batch_panel_index64_spv.inc"
                    ;
                static constexpr ShaderBinary code[] = { code32, code64 };
                const uint32_t variant = batchPanelRoute(p, tail, true);
                return dispatchBuffers(context, io, 3, code, &p, sizeof(p), panelX, panelY * batches, variant);
            }
            if (choice == GemmAlgorithm::EdgePanel)
            {
                uint32_t route = GEMM_PANEL_NORMAL;
                if (p.transa && p.transb) { route = GEMM_PANEL_TRANSPOSE_AB; }
                else if (p.transa) { route = GEMM_PANEL_TRANSPOSE_A; }
                else if (p.transb) { route = GEMM_PANEL_TRANSPOSE_B; }
                // A full K slab permits vector loads even when the transposed input ends on a partial row tile.
                if (amd && !p.transb && p.k % 16 == 0 && p.n % 64 == 0
                    && ((p.aOffset | p.bOffset | p.lda | p.ldb | p.strideA | p.strideB) & 3u) == 0)
                {
                    if (p.transa) { route = GEMM_PANEL_PACKED_TRANSPOSE_A; }
                    else if (p.m % 64 == 0 && ((p.cOffset | p.ldc | p.strideC) & 3u) == 0) { route = GEMM_PANEL_PACKED; }
                }
                return dispatchBuffers(context, io, 3, gemmEdgePanel, &p, sizeof(p), edgeX, edgeY * batches, route, nullptr, 1, (p.m | p.n) % 64 == 0 ? 64 : 0);
            }
            if (choice == GemmAlgorithm::SplitEdge)
            {
                const auto status = splitEdgeGemm(context, a, b, out, p, plan.slices, plan.columns);
                if (status == vkdnnErrorNotSupported && out == c) { return gemmDefault(context, a, b, out, p); }
                return status;
            }
            if (choice == GemmAlgorithm::MaskedBatch || choice == GemmAlgorithm::MaskedVector)
            {
                static constexpr uint32_t tile32[] =
#include "gemm_split_narrow_spv.inc"
                    ;
                static constexpr uint32_t tile64[] =
#include "gemm_split_narrow_index64_spv.inc"
                    ;
                static constexpr ShaderBinary tile[] = { tile32, tile64 };
                const uint32_t work[] = { p.m, p.n, p.k, p.lda, p.ldb,
                    p.aOffset, p.bOffset, p.strideA, p.strideB, p.k, p.cOffset, p.strideC };
                return dispatchBuffers(context, io, 3, tile, work, sizeof(work), (p.m - 1) / 64 + 1,
                    ((p.n - 1) / 32 + 1) * batches, directNarrowRoute(p, choice == GemmAlgorithm::MaskedVector));
            }
            if (choice == GemmAlgorithm::SplitNarrow)
            {
                return splitNarrowGemm(context, a, b, out, p);
            }
            if (choice != GemmAlgorithm::PerBatch) { return vkdnnErrorNotSupported; }
            p.batches = 1;
            for (uint32_t batch = 0; batch < batches; ++batch)
            {
                const auto status = gemmDefault(context, a, b, out, p);
                if (status != vkdnnSuccess) { return status; }
                p.aOffset += params.strideA;
                p.bOffset += params.strideB;
                p.cOffset += params.strideC;
            }
            return vkdnnSuccess;
        },
        16, -1, true);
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
        // The NN panel can load its two read-only matrices by device address.
        VkPhysicalDeviceBufferDeviceAddressFeatures addresses{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES };
        if (context->properties.vendorID == 0x10de && std::min(app.apiVersion, context->properties.apiVersion) >= VK_API_VERSION_1_2)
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

#ifdef VKDNN_WINDOW_TIMING
vkdnnError_t vkdnn::windowBegin(ContextHandle handle) { return batchWindowBegin(handle); }
vkdnnError_t vkdnn::windowEnd(ContextHandle handle, double* microseconds) { return batchWindowEnd(handle, microseconds); }
#endif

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

#include "absmax_backend.h"
#include "training_steps_backend.h"

#include "indexing_backend.h"
#include "local_attention_backend.h"
#include "moe_backend.h"
#include "roi_align_backend.h"
#include "routing_embedding_backend.h"
#include "training_backend.h"
