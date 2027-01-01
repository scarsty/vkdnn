#include "indexing_routes.h"

namespace vkdnn
{
Bf16IndexingPlan planBf16Indexing(const IndexingParams& p)
{
    if (p.op == IndexingParams::EmbedForward)
    {
        const uint32_t elements = ((p.input[0] | p.offset[0] | p.offset[2]) & 7u) == 0 ? 8 : 1;
        return { p.count / elements, elements };
    }
    const bool duplicate = p.op == IndexingParams::NearestForward && p.output[0] == 2 * p.input[0] && p.output[1] == 2 * p.input[1] && p.offset[2] % 2 == 0;
    return { duplicate ? p.count / 4 : p.count, p.input[1] };
}

IndexingRouteFlags classifyIndexingRoutes(DeviceVendor vendor, bool preserveFloat32, bool atomicAdd, uint32_t limit, const IndexingParams& p, uint32_t clearElements)
{
    IndexingRouteFlags flags;
    const bool nvidia = vendor == DeviceVendor::Nvidia;
    const bool aligned = ((p.offset[0] | p.offset[2] | p.input[0]) & 3u) == 0;
    switch (p.op)
    {
    case IndexingParams::TileForward:
    case IndexingParams::TileBackward:
        if (nvidia && aligned && (p.op == IndexingParams::TileForward || p.value == 0))
        {
            flags.tileMode = p.op == IndexingParams::TileForward ? INDEX_VECTOR_SUM : INDEX_VECTOR_REDUCE;
        }
        break;
    case IndexingParams::NearestForward:
        flags.nearestPairs = p.output[0] == 2 * p.input[0] && p.offset[2] % 2 == 0;
        flags.duplicateRows = flags.nearestPairs && p.output[1] == 2 * p.input[1];
        flags.vectorRows = flags.duplicateRows && nvidia && p.input[0] % 2 == 0 && p.offset[0] % 2 == 0 && p.offset[2] % 4 == 0;
        break;
    case IndexingParams::EmbedBackward:
        flags.vectorClear = nvidia && clearElements && (clearElements - 1) / 256 < limit && p.offset[2] % 4 == 0 && clearElements % 4 == 0;
        flags.atomicGradient = atomicAdd;
        flags.embeddingRows = flags.atomicGradient && p.input[0] >= 64 && p.input[0] <= 1024;
        break;
    case IndexingParams::EmbedForward:
        flags.embeddingRows = p.input[0] >= 64 && p.input[0] <= 1024;
        if (!flags.embeddingRows || !nvidia) { break; }
        if (aligned && p.input[0] <= 128)
        {
            flags.rowsPerGroup = p.input[0] <= 64 ? 4 : 2;
            flags.embeddingMode = flags.rowsPerGroup == 4 ? EMBEDDING_FOUR_ROWS : EMBEDDING_TWO_ROWS;
        }
        else if (aligned) { flags.embeddingMode = EMBEDDING_VECTOR; }
        else if (p.input[0] >= 256 && p.input[0] <= 320) { flags.embeddingMode = EMBEDDING_VECTOR_UNROLLED; }
        break;
    case IndexingParams::RouteBackward:
        flags.singleBranch = preserveFloat32 && vendor == DeviceVendor::Amd;
        break;
    case IndexingParams::RoutePairBackward:
        flags.fusedPair = preserveFloat32;
        break;
    }
    return flags;
}
}    //namespace vkdnn
