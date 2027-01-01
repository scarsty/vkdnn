#pragma once
#include "operator_dispatch.h"
#include <array>
namespace vkdnn
{
uint32_t specializeGemmShader(std::array<uint32_t, 14>& spec, const ShaderBinary* code, const void* params, const VkPhysicalDeviceProperties& properties, uint32_t tileExtent, uint32_t thirdSpecialization);
}
