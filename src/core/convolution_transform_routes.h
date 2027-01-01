#pragma once
#include "context_internal.h"
#include <optional>
namespace vkdnn
{
struct NarrowTransformPlan
{
    ConvolutionParams stage;
    uint64_t bytes;
    uint32_t blocks, parts, tiles, weightGroups, slices;
    bool dw, slim, fused;
};
struct FilterTransformPlan
{
    uint64_t elements, grid, transforms;
    uint32_t parts, passes, components, rows, cols;
    bool shortTransform;
};
enum class ImageTransformKernel
{
    Matrix,
    Fused,
    Extended,
    Streamed
};
struct ImageTransformPlan
{
    ConvolutionParams stage;
    ImageTransformKernel kernel;
    uint64_t bytes;
    uint32_t filterGroups = 0, tiles = 0, imageGroups = 0, specialization = 0;
    bool specialize = false;
    uint32_t m = 0, n = 0, k = 0;
};
std::optional<NarrowTransformPlan> planNarrowTransform(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& params);
std::optional<FilterTransformPlan> planFilterTransform(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& params);
std::optional<ImageTransformPlan> planImageTransform(ContextHandle context, vkdnnMemory_t x, vkdnnMemory_t w, vkdnnMemory_t y, const ConvolutionParams& params, bool packImages);
}    //namespace vkdnn
