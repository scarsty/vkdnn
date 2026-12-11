#pragma once

#include "compute_internal.h"

struct RoiAlignParams
{
    uint32_t backward, count, width, height, channels, boxCount, roiSize;
    uint32_t offset[3];
    float spatialScale;
};

vkdnnError_t runtimeRoiAlign(int device, RoiAlignParams params, const void* const* addresses, const uint32_t* counts);
