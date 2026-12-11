#include "vkdnn/vkdnn.h"
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace
{
using Type = vkdnnDataType_t;
constexpr Type f32 = VKDNN_DATA_FLOAT, f16 = VKDNN_DATA_HALF, bf16 = VKDNN_DATA_BFLOAT16;

void require(bool pass, const char* what)
{
    if (!pass)
    {
        std::fprintf(stderr, "%s\n", what);
        std::exit(1);
    }
}

struct Buffer
{
    void* memory = nullptr;
    explicit Buffer(size_t size) { require(vkdnnMalloc(&memory, size) == vkdnnSuccess, "allocate"); }
    ~Buffer() { require(vkdnnFree(memory) == vkdnnSuccess, "release"); }
    void* at(size_t offset) const { return static_cast<uint8_t*>(memory) + offset; }
    void upload(const std::vector<uint8_t>& bytes) const
    {
        require(vkdnnMemcpy(memory, bytes.data(), bytes.size(), vkdnnMemcpyHostToDevice) == vkdnnSuccess, "upload");
    }
    std::vector<uint8_t> download(size_t size) const
    {
        std::vector<uint8_t> result(size);
        require(vkdnnMemcpy(result.data(), memory, size, vkdnnMemcpyDeviceToHost) == vkdnnSuccess, "download");
        return result;
    }
};

uint32_t fp16ToFp32(uint32_t bits)
{
    uint32_t sign = (bits & 0x8000u) << 16;
    int exponent = int(bits >> 10) & 31;
    uint32_t fraction = bits & 1023u;
    if (exponent == 31)
    {
        if (fraction) { return 0x7fffffffu; }
        return sign | 0x7f800000u;
    }
    float magnitude = std::ldexp(float(fraction + (exponent ? 1024u : 0u)), (exponent ? exponent : 1) - 25);
    uint32_t result;
    std::memcpy(&result, &magnitude, sizeof(result));
    return sign | result;
}

uint32_t fp32ToBf16(uint32_t bits)
{
    uint32_t top = bits >> 16;
    uint32_t remainder = bits & 0xffffu;
    if ((top & 0x7fffu) > 0x7f80u || ((top & 0x7fffu) == 0x7f80u && remainder)) { return 0x7fffu; }
    return top + (remainder > 0x8000u || (remainder == 0x8000u && (top & 1u)));
}

uint32_t roundEven(double value)
{
    auto floor = uint32_t(value);
    auto remainder = value - floor;
    return floor + (remainder > 0.5 || (remainder == 0.5 && (floor & 1u)));
}

uint32_t fp32ToFp16(uint32_t bits)
{
    uint32_t sign = (bits >> 16) & 0x8000u;
    uint32_t exponent = (bits >> 23) & 255u, fraction = bits & 0x7fffffu;
    if (exponent == 255u)
    {
        if (fraction) { return 0x7fffu; }
        return sign | 0x7c00u;
    }
    const double value = exponent ? std::ldexp(double(0x800000u | fraction), int(exponent) - 150) : std::ldexp(double(fraction), -149);
    if (value >= 65520.0) { return sign | 0x7c00u; }
    if (value < 0x1p-14) { return sign | roundEven(std::ldexp(value, 24)); }
    int e;
    const double significand = std::frexp(value, &e);
    return sign | (uint32_t(e + 13) * 1024u + roundEven(std::ldexp(significand, 11)));
}

uint32_t reference(uint32_t bits, Type source, Type destination)
{
    if (source == destination) { return bits; }
    if (source == f16) { bits = fp16ToFp32(bits); }
    if (source == bf16) { bits <<= 16; }
    if (destination == bf16) { return fp32ToBf16(bits); }
    if (destination == f16) { return fp32ToFp16(bits); }
    return bits;
}

size_t elementSize(Type type) { return type == f32 ? 4u : 2u; }

void write(std::vector<uint8_t>& bytes, size_t offset, size_t size, uint32_t bits)
{
    for (size_t j = 0; j < size; ++j) { bytes[offset + j] = uint8_t(bits >> (8 * j)); }
}

void equal(const std::vector<uint8_t>& got, const std::vector<uint8_t>& expected, const char* label, Type source, Type destination,
    size_t count, size_t srcOffset, size_t dstOffset)
{
    for (size_t i = 0; i < got.size(); ++i)
    {
        if (got[i] != expected[i])
        {
            std::fprintf(stderr, "%s %d->%d count=%zu offsets=%zu/%zu byte=%zu actual=%02x expected=%02x\n", label,
                int(source), int(destination), count, srcOffset, dstOffset, i, unsigned(got[i]), unsigned(expected[i]));
            std::exit(1);
        }
    }
}

void run(vkdnnHandle_t handle, Type source, Type destination, const std::vector<uint32_t>& bits, size_t srcOffset, size_t dstOffset, bool alias = false)
{
    const size_t srcSize = elementSize(source), dstSize = elementSize(destination);
    const size_t srcEnd = (srcOffset + bits.size()) * srcSize, dstEnd = (dstOffset + bits.size()) * dstSize;
    std::vector<uint8_t> input((alias && dstEnd > srcEnd ? dstEnd : srcEnd) + srcSize, 0x5a);
    std::vector<uint8_t> initial(dstEnd + dstSize, 0xa5);
    for (size_t i = 0; i < bits.size(); ++i) { write(input, (srcOffset + i) * srcSize, srcSize, bits[i]); }
    if (alias) { initial = input; }
    auto expected = initial;
    for (size_t i = 0; i < bits.size(); ++i) { write(expected, (dstOffset + i) * dstSize, dstSize, reference(bits[i], source, destination)); }
    Buffer src(input.size()), dst(initial.size());
    src.upload(input);
    if (!alias) { dst.upload(initial); }
    const auto& output = alias ? src : dst;
    require(vkdnnConvertDataEx(handle, bits.size(), src.at(srcOffset * srcSize), source, output.at(dstOffset * dstSize), destination)
            == VKDNN_STATUS_SUCCESS,
        "conversion dispatch");
    equal(output.download(initial.size()), expected, "destination or canary", source, destination, bits.size(), srcOffset, dstOffset);
    if (!alias) { equal(src.download(input.size()), input, "source modified", source, destination, bits.size(), srcOffset, dstOffset); }
}

void expectRejected(vkdnnHandle_t handle, Type source, Type destination)
{
    Buffer storage(32);
    const std::vector<uint8_t> initial(32, 0x5a);
    storage.upload(initial);
    require(vkdnnConvertDataEx(handle, 4, storage.at(0), source, storage.at(0), destination) == VKDNN_STATUS_NOT_SUPPORTED,
        "overlap must reject before quad dispatch");
    if (source != f32 && destination != f32)
    {
        require(vkdnnConvertDataEx(handle, 1, storage.at(0), source, storage.at(2), destination) == VKDNN_STATUS_NOT_SUPPORTED,
            "distinct halfwords in the same word must reject");
    }
    require(storage.download(initial.size()) == initial, "rejected conversion modified storage");
}

constexpr std::array directions{ std::array{ f32, bf16 }, std::array{ f16, f32 }, std::array{ f16, bf16 },
    std::array{ bf16, f16 }, std::array{ bf16, f32 }, std::array{ f32, f16 } };

void exhaustive(vkdnnHandle_t handle)
{
    std::vector<uint32_t> packed(65536);
    for (uint32_t i = 0; i < packed.size(); ++i) { packed[i] = (i * 31483u + 0x3c00u) & 0xffffu; }
    std::vector<uint32_t> wide;
    wide.reserve(65536 * 8);
    for (uint32_t i = 0; i < 65536u; ++i)
    {
        const uint32_t start = ((i * 31483u) & 0xffffu) << 16;
        for (uint32_t tail : { 0u, 1u, 0x7fffu, 0x8000u, 0x8001u, 0xfffeu, 0xffffu }) { wide.push_back(start | tail); }
        wide.push_back(start | ((i * 34799u) & 0xffffu));
    }
    for (auto [source, destination] : directions)
    {
        const auto& seed = source == f32 ? wide : packed;
        run(handle, source, destination, seed, 4, 8);
        run(handle, source, destination, seed, 3, 1);
    }
    // Exactly one exceptional lane per quad, surrounded by ordinary normals.
    for (uint32_t lane = 0; lane < 4; ++lane)
    {
        std::vector<uint32_t> isolated(65536 * 4);
        for (size_t i = 0; i < packed.size(); ++i)
        {
            const std::array normal{ 0x3c00u, 0xc755u, 0x07ffu, 0x7bfeu };
            for (size_t j = 0; j < normal.size(); ++j) { isolated[i * 4 + j] = normal[j]; }
            isolated[i * 4 + lane] = packed[i];
        }
        run(handle, f16, f32, isolated, 4, 8);
    }
}

std::vector<uint32_t> makeSamples(Type type, size_t count)
{
    constexpr std::array wide{ 0x00000000u, 0x80000000u, 0x00000001u, 0x807fffffu, 0x00800000u,
        0x3f808000u, 0x3f818000u, 0x33000000u, 0x33000001u, 0x387fc000u, 0x477ff000u,
        0x7f800000u, 0xff800000u, 0xff800001u, 0x7fc00000u, 0x7fffffffu, 0xffffffffu };
    constexpr std::array narrow{ 0x0000u, 0x8000u, 0x0001u, 0x8001u, 0x007fu, 0x0080u, 0x03ffu, 0x0400u, 0x3300u, 0x3301u,
        0x3880u, 0x3c00u, 0x4780u, 0x7bffu, 0x7c00u, 0xfc00u, 0x7c01u, 0xfe00u, 0x7f80u, 0xff80u, 0x7f81u, 0xffc0u };
    std::vector<uint32_t> bits(count);
    for (size_t i = 0; i < count; ++i)
    {
        if (type == f32) { bits[i] = wide[i % wide.size()]; }
        else
        {
            bits[i] = narrow[i % narrow.size()];
        }
    }
    return bits;
}

void boundaries(vkdnnHandle_t handle)
{
    for (auto [source, destination] : directions)
    {
        for (size_t count : { 1u, 2u, 3u, 4u, 5u, 508u, 511u, 512u, 513u, 516u })
        {
            const auto bits = makeSamples(source, count);
            for (auto offsets : { std::array{ 4u, 8u }, std::array{ 1u, 8u }, std::array{ 2u, 8u }, std::array{ 4u, 1u }, std::array{ 4u, 2u } })
            {
                run(handle, source, destination, bits, offsets[0], offsets[1]);
            }
        }
        auto alias = makeSamples(source, 16);
        run(handle, source, destination, alias, 4, 52, true);
        run(handle, source, destination, alias, 52, 4, true);
        alias.pop_back();
        run(handle, source, destination, alias, 1, 53, true);
        run(handle, source, destination, alias, 53, 1, true);
        expectRejected(handle, source, destination);
    }
    for (Type type : { f32, f16, bf16 })
    {
        const auto bits = makeSamples(type, 17);
        run(handle, type, type, bits, 1, 1, true);
        run(handle, type, type, bits, 1, 53, true);
    }
}

void sizes(vkdnnHandle_t handle, bool probe)
{
    for (auto [source, destination] : directions)
    {
        size_t limit = ((4u * 1024u * 1024u) / (elementSize(source) + elementSize(destination))) & ~size_t(3u);
        if (probe)
        {
            run(handle, source, destination, makeSamples(source, 516), 4, 8);
            run(handle, source, destination, makeSamples(source, 516), 1, 8);
            run(handle, source, destination, makeSamples(source, limit + 4), 4, 8);
            run(handle, source, destination, makeSamples(source, 640000), 0, 0);
            run(handle, source, destination, makeSamples(source, 2560000), 0, 0);
            continue;
        }
        for (size_t count : { size_t(640000), limit, limit + 4, size_t(2560000) })
        {
            run(handle, source, destination, makeSamples(source, count), 4, 8);
        }
    }
}
}    //namespace

int main(int argc, char** argv)
{
    bool probe = false, allowPhysical = false;
    int requested = -1;
    for (int i = 1; i < argc; ++i)
    {
        if (std::strcmp(argv[i], "--dispatch-probe") == 0) { probe = true; }
        else if (std::strcmp(argv[i], "--allow-physical-gpu") == 0) { allowPhysical = true; }
        else if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc)
        {
            const char* value = argv[++i];
            const char* end = value + std::strlen(value);
            const auto result = std::from_chars(value, end, requested);
            require(result.ec == std::errc{} && result.ptr == end && requested >= 0, "invalid Vulkan device ordinal");
        }
        else
        {
            require(false, "usage: vkdnn_convert_bits_test [--dispatch-probe] [--allow-physical-gpu [--device N]]");
        }
    }
    require(requested < 0 || allowPhysical, "--device requires --allow-physical-gpu");
    int devices = 0;
    const auto status = vkdnnGetDeviceCount(&devices);
    if (status == vkdnnErrorNoDevice || (status == vkdnnSuccess && devices == 0))
    {
        std::puts("SKIP: no Vulkan compute device");
        return 77;
    }
    require(status == vkdnnSuccess, "enumerate Vulkan compute devices");
    require(requested < devices, "Vulkan device ordinal out of range");
    int selected = -1, rank = 0;
    vkdnnDeviceProp chosen{};
    for (int i = 0; i < devices; ++i)
    {
        vkdnnDeviceProp props{};
        require(vkdnnGetDeviceProperties(&props, i) == vkdnnSuccess, "query device identity");
        if (!allowPhysical)
        {
            require(props.deviceType == VKDNN_DEVICE_TYPE_CPU, "physical Vulkan device found; explicitly pass --allow-physical-gpu or pin a CPU ICD");
            if (selected < 0)
            {
                selected = i;
                chosen = props;
            }
            continue;
        }
        if (requested >= 0 && requested != i) { continue; }
        int priority = 0;
        if (props.deviceType == VKDNN_DEVICE_TYPE_DISCRETE_GPU) { priority = 2; }
        if (props.deviceType == VKDNN_DEVICE_TYPE_INTEGRATED_GPU) { priority = 1; }
        if (priority > rank)
        {
            rank = priority;
            selected = i;
            chosen = props;
        }
    }
    require(selected >= 0, "--allow-physical-gpu requested but no matching physical GPU found");
    std::printf("%s Vulkan ICD: %s (ordinal %d)\n", allowPhysical ? "Physical GPU" : "CPU", chosen.name, selected);
    require(vkdnnSetDevice(selected) == vkdnnSuccess, "select Vulkan device");
    vkdnnHandle_t handle{};
    require(vkdnnCreate(&handle) == VKDNN_STATUS_SUCCESS, "create handle");
    for (auto mode : { vkdnnExecutionAsynchronous, vkdnnExecutionSynchronous })
    {
        require(vkdnnSetExecutionMode(mode) == vkdnnSuccess, "execution mode");
        if (!probe)
        {
            exhaustive(handle);
            boundaries(handle);
        }
        sizes(handle, probe);
        if (probe) { break; }
    }
    require(vkdnnDestroy(handle) == VKDNN_STATUS_SUCCESS, "destroy handle");
    require(vkdnnDeviceReset() == vkdnnSuccess, "reset Vulkan device");
    std::puts("PASS: conversion bit patterns, guards, aliases and fallback");
}
