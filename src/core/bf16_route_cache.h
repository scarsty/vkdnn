#pragma once
#include <array>
#include <cstdint>

namespace vkdnn
{
struct Bf16ConvolutionFlags
{
    bool patch;
    bool dw;
    bool dx;
    uint32_t kg;
    uint32_t depth;
    bool sparseGroup;
    bool scalar;
    uint32_t plane;
    uint32_t sites;
    uint32_t taps;
    uint32_t inputChannels;
    uint32_t outputChannels;
    uint32_t rowWidth;
    bool packedPatch;
    bool subgroupPatch;
    bool packedProduct;
    bool directProduct;
    bool patchDx;
    bool tiledDx;
    bool parityFold;
    uint32_t patchLimit;
    bool phases;
    bool wideFilter;
    bool tripleFilter;
    bool wideForward;
    bool tiledForward;
    uint32_t rowTile;
    bool product;
    bool fold;
    bool widePhase = false;
};

enum class Bf16ConvRoute
{
    Product,
    Fold,
    Direct
};

struct Bf16ConvPlan
{
    Bf16ConvolutionFlags flags;
    std::array<Bf16ConvRoute, 3> routes{};
    uint32_t count = 0;
};

enum class Bf16GemmRoute
{
    DenseBlock,
    Block,
    Warp,
    WideTn,
    ShallowNt,
    SingleTn,
    StaticNt,
    SingleNt,
    Split,
    Compact,
    General
};

struct Bf16GemmPlan
{
    uint64_t elements, grid;
    uint32_t side, squareParts;
    bool narrowGradient, splitBatch;
    // Only block, split and compact may decline before the terminal route.
    std::array<Bf16GemmRoute, 4> routes{};
    unsigned count = 0;
};

// One immutable candidate list per operation and stream. Runtime serializes access
// to a stream's context. Never cache scratch availability or a dispatch outcome.
template <class Plan, std::size_t N>
struct Bf16RouteCache
{
    using Key = std::array<uint32_t, N>;
    Key key{};
    Plan plan{};
    bool valid = false;

    template <class Build>
    Plan lookup(const Key& input, Build build)
    {
        if (!valid || key != input)
        {
            plan = build();
            key = input;
            valid = true;
        }
        return plan;
    }
};
}    // namespace vkdnn
