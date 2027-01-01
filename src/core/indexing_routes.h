#pragma once
#include "device_vendor.h"
#include "indexing_internal.h"

namespace vkdnn
{
struct IndexingRouteFlags
{
    uint32_t tileMode = INDEX_VECTOR_SCALAR;
    bool nearestPairs = false, duplicateRows = false, vectorRows = false;
    bool vectorClear = false, atomicGradient = false, embeddingRows = false;
    uint32_t embeddingMode = EMBEDDING_SCALAR, rowsPerGroup = 1;
    bool singleBranch = false, fusedPair = false;
};

struct Bf16IndexingPlan
{
    uint32_t jobs, height, elements = 1;
};

IndexingRouteFlags classifyIndexingRoutes(DeviceVendor vendor, bool preserveFloat32, bool atomicAdd, uint32_t limit, const IndexingParams& p, uint32_t clearElements);
Bf16IndexingPlan planBf16Indexing(const IndexingParams& p, DeviceVendor vendor);
}    //namespace vkdnn
