#pragma once

static VkPhysicalDeviceShaderAtomicFloatFeaturesEXT storageFloat32AtomicAddFeatures(VkPhysicalDevice physical)
{
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT atomic{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT };
    uint32_t count = 0;
    if (vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, nullptr) != VK_SUCCESS || !count) { return atomic; }
    std::vector<VkExtensionProperties> extensions(count);
    if (vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, extensions.data()) != VK_SUCCESS) { return atomic; }
    const auto found = std::any_of(extensions.begin(), extensions.begin() + count, [](const auto& ext)
        {
            return std::strcmp(ext.extensionName, VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME) == 0;
        });
    if (found)
    {
        VkPhysicalDeviceFeatures2 features{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &atomic };
        vkGetPhysicalDeviceFeatures2(physical, &features);
        const auto supported = atomic.shaderBufferFloat32AtomicAdd;
        atomic = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT };
        atomic.shaderBufferFloat32AtomicAdd = supported;
    }
    return atomic;
}
