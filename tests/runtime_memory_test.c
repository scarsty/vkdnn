#include "vkdnn/vkdnn.h"

#include <stdint.h>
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
#define OK(call) CHECK((call) == vkdnnSuccess)
#define INVALID(call) CHECK((call) == vkdnnErrorInvalidValue)

int main(void)
{
    int count = 0;
    vkdnnError_t status = vkGetDeviceCount(&count);
    if (status == vkdnnErrorNotSupported || (status == vkdnnSuccess && !count)) { return 77; }
    CHECK(status == vkdnnSuccess);
    void* allocationA = NULL;
    void* allocationB = NULL;
    unsigned char input[1031];
    unsigned char output[1031];
    unsigned char expected[1031];
    for (size_t i = 0; i < sizeof(input); ++i) { input[i] = (unsigned char)(i * 37); }
    CHECK(vkSetDevice(-1) == vkdnnErrorInvalidDevice);
    CHECK(vkSetDevice(count) == vkdnnErrorInvalidDevice);
    OK(vkSetDevice(0));
    int device = -1;
    OK(vkGetDevice(&device));
    CHECK(device == 0);
    INVALID(vkGetDevice(NULL));
    INVALID(vkMalloc(NULL, 1));
    INVALID(vkMalloc(&allocationA, SIZE_MAX));
    CHECK(allocationA == NULL);
    OK(vkMalloc(&allocationA, 0));
    CHECK(allocationA == NULL);
    OK(vkFree(NULL));
    OK(vkMalloc(&allocationA, sizeof(input)));
    OK(vkMalloc(&allocationB, sizeof(input)));
    unsigned char* a = (unsigned char*)allocationA;
    unsigned char* b = (unsigned char*)allocationB;
    OK(vkMemcpy(a, input, sizeof(input), vkdnnMemcpyHostToDevice));
    OK(vkMemcpy(output, a, sizeof(output), vkdnnMemcpyDeviceToHost));
    CHECK(memcmp(input, output, sizeof(input)) == 0);
    OK(vkMemset(b, 0x12a, sizeof(input)));
    memset(expected, 0x2a, sizeof(expected));
    OK(vkMemcpy(b + 4, a, 1024, vkdnnMemcpyDeviceToDevice));
    memcpy(expected + 4, input, 1024);
    OK(vkMemcpy(b + 3, a + 1, 1019, vkdnnMemcpyDeviceToDevice));
    OK(vkMemcpy(b + 3, a + 1, 1019, vkdnnMemcpyDefault));
    memcpy(expected + 3, input + 1, 1019);
    OK(vkMemcpy(b + 7, input + 5, 13, vkdnnMemcpyDefault));
    memcpy(expected + 7, input + 5, 13);
    OK(vkMemset(b + 1029, 0xab, 2));
    memset(expected + 1029, 0xab, 2);
    OK(vkMemcpy(b + 30, b + 3, 7, vkdnnMemcpyDeviceToDevice));
    memcpy(expected + 30, expected + 3, 7);
    INVALID(vkMemcpy(b + 3, b + 4, 10, vkdnnMemcpyDeviceToDevice));
    INVALID(vkMemcpy(b + 1030, input, 2, vkdnnMemcpyHostToDevice));
    INVALID(vkMemcpy(output, b + 1032, 1, vkdnnMemcpyDefault));
    INVALID(vkMemset(input, 0, 1));
    INVALID(vkFree(b + 1));
    CHECK(vkMemcpy(b, input, 1, vkdnnMemcpyDeviceToHost) == vkdnnErrorInvalidMemcpyDirection);
    CHECK(vkMemcpy(b, input, 1, (enum vkdnnMemcpyKind)99) == vkdnnErrorInvalidMemcpyDirection);
    INVALID(vkMemcpy(b, NULL, 1, vkdnnMemcpyHostToDevice));
    OK(vkMemcpy(NULL, NULL, 0, vkdnnMemcpyDefault));
    OK(vkMemcpy(output, b, sizeof(output), vkdnnMemcpyDefault));
    CHECK(memcmp(output, expected, sizeof(output)) == 0);
    OK(vkMemcpy(output, input, sizeof(output), vkdnnMemcpyHostToHost));
    CHECK(memcmp(output, input, sizeof(output)) == 0);
    OK(vkMemcpy(output, input, sizeof(output), vkdnnMemcpyDefault));
    INVALID(vkMemcpy(output + 1, output, 3, vkdnnMemcpyHostToHost));
    OK(vkDeviceSynchronize());
    OK(vkMemcpy2D(b + 8, 32, a + 4, 24, 12, 7, vkdnnMemcpyDeviceToDevice));
    for (size_t row = 0; row < 7; ++row) { memcpy(expected + 8 + row * 32, input + 4 + row * 24, 12); }
    OK(vkMemcpy(output, b, sizeof(output), vkdnnMemcpyDeviceToHost));
    CHECK(memcmp(output, expected, sizeof(output)) == 0);
    INVALID(vkMemcpy2D(b, 8, a, 24, 12, 7, vkdnnMemcpyDeviceToDevice));
    INVALID(vkMemcpy2D(b, 32, a, 24, 12, SIZE_MAX, vkdnnMemcpyDeviceToDevice));
    INVALID(vkMemcpy2D(b + 1024, 32, a, 24, 12, 2, vkdnnMemcpyDeviceToDevice));
    INVALID(vkMemcpy2D(b + 8, 32, b, 24, 12, 7, vkdnnMemcpyDeviceToDevice));
    CHECK(vkMemcpy2D(b + 1, 32, a, 24, 12, 7, vkdnnMemcpyDeviceToDevice) == vkdnnErrorNotSupported);
    OK(vkMemcpy2D(NULL, 0, NULL, 0, 0, 7, vkdnnMemcpyDeviceToDevice));
    OK(vkMemcpy(output, b, sizeof(output), vkdnnMemcpyDeviceToHost));
    CHECK(memcmp(output, expected, sizeof(output)) == 0);
    // Queue compute first so the upload can append to a live command buffer.
    vkdnnStream_t reader = NULL;
    OK(vkStreamCreate(&reader));
    OK(vkMemcpy2DAsync(b, 32, a, 32, 32, 32, vkdnnMemcpyDeviceToDevice, NULL));
    memset(expected, 0x5c, 1024);
    OK(vkMemcpy(b, expected, 1024, vkdnnMemcpyHostToDevice));
    OK(vkSetCurrentStream(reader));
    OK(vkMemcpy(output, b, 16, vkdnnMemcpyDeviceToHost));
    CHECK(memcmp(output, expected, 16) == 0);
    OK(vkSetCurrentStream(NULL));

    // Source storage may be reused immediately. Force staging growth and
    // reuse, then verify that a partial write preserves adjacent bytes.
    OK(vkMemcpy2DAsync(b, 32, a, 32, 32, 32, vkdnnMemcpyDeviceToDevice, reader));
    memcpy(expected, input, 1024);
    OK(vkMemcpyAsync(a, input, 64, vkdnnMemcpyDefault, reader));
    memset(input, 0, 64);
    OK(vkMemcpyAsync(a + 64, input + 64, 960, vkdnnMemcpyHostToDevice, reader));
    OK(vkMemcpyAsync(a + 29, input, 9, vkdnnMemcpyHostToDevice, reader));
    memset(expected + 29, 0, 9);
    OK(vkStreamSynchronize(reader));
    OK(vkMemcpy(output, a, 1024, vkdnnMemcpyDeviceToHost));
    CHECK(memcmp(output, expected, 1024) == 0);
    INVALID(vkMemcpyAsync(a, input, 4, vkdnnMemcpyHostToDevice, (vkdnnStream_t)(uintptr_t)1));
    INVALID(vkMemcpyAsync(a + 1028, input, 4, vkdnnMemcpyHostToDevice, reader));
    OK(vkStreamDestroy(reader));
    if (count > 1)
    {
        void* other = NULL;
        OK(vkSetDevice(1));
        OK(vkMalloc(&other, 8));
        CHECK(vkMemcpy(other, a, 8, vkdnnMemcpyDeviceToDevice) == vkdnnErrorNotSupported);
        OK(vkSetDevice(0));
        OK(vkFree(other));
        OK(vkSetDevice(1));
        OK(vkDeviceReset());
        OK(vkSetDevice(0));
    }
    OK(vkFree(a));
    OK(vkFree(b));
    for (int i = 0; i < 8; ++i)
    {
        OK(vkMalloc(&allocationA, 1));
        OK(vkMemcpy(allocationA, input, 1, vkdnnMemcpyHostToDevice));
        OK(vkMemcpy(output, allocationA, 1, vkdnnMemcpyDeviceToHost));
        CHECK(output[0] == input[0]);
        OK(vkFree(allocationA));
    }
    OK(vkMalloc(&allocationA, 32));
    OK(vkDeviceReset());
    INVALID(vkFree(allocationA));
    OK(vkMalloc(&allocationA, 4));
    OK(vkMemcpy(allocationA, input, 4, vkdnnMemcpyDefault));
    OK(vkMemcpy(output, allocationA, 4, vkdnnMemcpyDefault));
    CHECK(memcmp(input, output, 4) == 0);
    OK(vkFree(allocationA));
    OK(vkDeviceReset());
    puts("PASS: CUDA-style device selection, malloc/free, memcpy directions/default, offsets, memset and reset");
    return 0;
}
