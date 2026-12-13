#pragma once

#include "../core/roi_align_internal.h"

namespace
{
vkdnnStatus_t roiAlign(vkdnnHandle_t handle, vkdnnTensorView features, vkdnnTensorView boxes, vkdnnTensorView output, float spatialScale, bool backward)
{
    return guarded([&]
        {
            if (!handles.count(handle)) { return VKDNN_STATUS_NOT_INITIALIZED; }
            const auto nf = viewCount(features), nb = viewCount(boxes), no = viewCount(output);
            if (!nf || !nb || !no || boxes.w != 4 || boxes.c != 1 || boxes.n != features.n
                || output.c != features.c || output.w != output.h || output.n != int64_t(features.n) * boxes.h)
            {
                return VKDNN_STATUS_BAD_PARAM;
            }
            RoiAlignParams params{};
            params.backward = backward;
            params.count = no;
            params.width = features.w;
            params.height = features.h;
            params.channels = features.c;
            params.boxCount = boxes.h;
            params.roiSize = output.w;
            params.spatialScale = spatialScale;
            const void* addresses[] = { backward ? output.gradient : features.data, boxes.data, backward ? features.gradient : output.data };
            const uint32_t counts[] = { backward ? no : nf, nb, backward ? nf : no };
            return mapStatus(runtimeRoiAlign(handle->device, params, addresses, counts));
        });
}
}    //namespace

vkdnnStatus_t vkdnnRoiAlignForwardEx(vkdnnHandle_t handle, vkdnnTensorView features, vkdnnTensorView boxes, vkdnnTensorView output, float spatialScale)
{
    return roiAlign(handle, features, boxes, output, spatialScale, false);
}

vkdnnStatus_t vkdnnRoiAlignBackwardEx(vkdnnHandle_t handle, vkdnnTensorView features, vkdnnTensorView boxes, vkdnnTensorView output, float spatialScale)
{
    return roiAlign(handle, features, boxes, output, spatialScale, true);
}
