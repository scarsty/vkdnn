#pragma once
#include "operator_dispatch.h"
#include <array>
namespace vkdnn
{
// A zero count leaves the caller's generic specialization unchanged.
uint32_t specializeConvolutionShader(std::array<uint32_t, 14>& spec, const ShaderBinary* code, const void* params, const VkPhysicalDeviceProperties& properties, uint32_t tileExtent, uint32_t secondSpecialization);
}    //namespace vkdnn
