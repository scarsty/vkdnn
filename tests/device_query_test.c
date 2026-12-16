#include "vkdnn/vkdnn.h"

#include <stdio.h>
#include <string.h>

#define CHECK(condition) \
    do \
    { \
        if (!(condition)) \
        { \
            fprintf(stderr, "Check failed at line %d: %s\n", __LINE__, #condition); \
            return 1; \
        } \
    } while (0)

int main(void)
{
    int count = -1;
    int repeatedCount = -1;
    vkdnnDeviceProp properties;
    vkdnnDeviceProp original;
    memset(&properties, 0x5a, sizeof(properties));
    memcpy(&original, &properties, sizeof(original));
    CHECK(vkGetDeviceCount(NULL) == vkdnnErrorInvalidValue);
    CHECK(vkGetDeviceProperties(NULL, 0) == vkdnnErrorInvalidValue);
    CHECK(vkGetDeviceProperties(&properties, -1) == vkdnnErrorInvalidDevice);
    unsigned char luid[8], originalLuid[8];
    memset(luid, 0x5a, sizeof(luid));
    memcpy(originalLuid, luid, sizeof(luid));
    CHECK(vkGetDeviceLuid(NULL, 0) == vkdnnErrorInvalidValue);
    CHECK(vkGetDeviceLuid(luid, -1) == vkdnnErrorInvalidDevice);
    CHECK(memcmp(luid, originalLuid, sizeof(luid)) == 0);
    CHECK(memcmp(&properties, &original, sizeof(properties)) == 0);

    vkdnnError_t status = vkGetDeviceCount(&count);
    if (status == vkdnnErrorNotSupported)
    {
        CHECK(count == -1);
        fprintf(stderr, "SKIP: Vulkan 1.2 driver unavailable: %s\n", vkGetErrorString(status));
        return 77;
    }
    if (status != vkdnnSuccess)
    {
        fprintf(stderr, "Device enumeration failed: %s\n", vkGetErrorString(status));
        return 1;
    }
    CHECK(count >= 0);
    CHECK(vkGetDeviceCount(&repeatedCount) == vkdnnSuccess);
    CHECK(count == repeatedCount);
    CHECK(vkGetDeviceProperties(&properties, count) == vkdnnErrorInvalidDevice);
    CHECK(vkGetDeviceLuid(luid, count) == vkdnnErrorInvalidDevice);
    CHECK(memcmp(luid, originalLuid, sizeof(luid)) == 0);
    CHECK(memcmp(&properties, &original, sizeof(properties)) == 0);
    printf("Vulkan compute devices: %d\n", count);
    if (count == 0)
    {
        fprintf(stderr, "SKIP: no eligible Vulkan compute devices\n");
        return 77;
    }
    for (int device = 0; device < count; ++device)
    {
        vkdnnDeviceProp repeated;
        CHECK(vkGetDeviceProperties(&properties, device) == vkdnnSuccess);
        CHECK(vkGetDeviceProperties(&repeated, device) == vkdnnSuccess);
        CHECK(memcmp(&properties, &repeated, sizeof(properties)) == 0);
        memcpy(luid, originalLuid, sizeof(luid));
        status = vkGetDeviceLuid(luid, device);
        if (status == vkdnnSuccess)
        {
            unsigned char repeatedLuid[8];
            CHECK(vkGetDeviceLuid(repeatedLuid, device) == vkdnnSuccess);
            CHECK(memcmp(luid, repeatedLuid, sizeof(luid)) == 0);
        }
        else
        {
            CHECK(status == vkdnnErrorNotSupported);
            CHECK(memcmp(luid, originalLuid, sizeof(luid)) == 0);
        }
        CHECK(memchr(properties.name, '\0', sizeof(properties.name)) != NULL);
        CHECK(properties.name[0] != '\0');
        CHECK(properties.apiVersion >= ((1u << 22) | (2u << 12)));
        CHECK(properties.deviceType >= VKDNN_DEVICE_TYPE_OTHER && properties.deviceType <= VKDNN_DEVICE_TYPE_CPU);
        CHECK(properties.maxStorageBufferRange > 0);
        CHECK(properties.maxComputeSharedMemorySize > 0);
        CHECK(properties.maxComputeWorkGroupInvocations > 0);
        for (int axis = 0; axis < 3; ++axis)
        {
            CHECK(properties.maxComputeWorkGroupSize[axis] > 0);
            CHECK(properties.maxComputeWorkGroupCount[axis] > 0);
        }
        printf("[%d] %s | type=%d vendor=0x%04x device=0x%04x | device-local memory=%llu MiB\n",
            device, properties.name, (int)properties.deviceType, (unsigned)properties.vendorId,
            (unsigned)properties.deviceId, (unsigned long long)(properties.totalGlobalMem / (1024 * 1024)));
    }
    return 0;
}
