#pragma once
#include <cstdint>
namespace vkdnn
{
inline constexpr uint32_t kVendorIdNvidia = 0x10de;
inline constexpr uint32_t kVendorIdAmd = 0x1002;

enum class DeviceVendor : uint8_t
{
    Unknown,
    Nvidia,
    Amd,
    Other
};

constexpr bool isNvidiaVendor(uint32_t vendorId) { return vendorId == kVendorIdNvidia; }
constexpr bool isAmdVendor(uint32_t vendorId) { return vendorId == kVendorIdAmd; }

constexpr DeviceVendor deviceVendorFromId(uint32_t vendorId)
{
    if (vendorId == kVendorIdNvidia) { return DeviceVendor::Nvidia; }
    if (vendorId == kVendorIdAmd) { return DeviceVendor::Amd; }
    return vendorId ? DeviceVendor::Other : DeviceVendor::Unknown;
}

}    //namespace vkdnn
