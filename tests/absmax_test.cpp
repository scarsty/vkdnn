#include "vkdnn/vkdnn.h"
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace
{
void check(bool condition, const char* message)
{
    if (condition) { return; }
    std::fprintf(stderr, "AbsMax: %s\n", message);
    std::exit(1);
}

class Buffer
{
    float* data_;
    size_t size_;

public:
    explicit Buffer(const std::vector<float>& values) : size_(values.size())
    {
        void* buffer = nullptr;
        check(vkdnnMalloc(&buffer, size_ * sizeof(float)) == vkdnnSuccess, "allocate");
        data_ = static_cast<float*>(buffer);
        check(vkdnnMemcpy(data_, values.data(), size_ * sizeof(float), vkdnnMemcpyHostToDevice) == vkdnnSuccess, "upload");
    }
    ~Buffer() { check(vkdnnFree(data_) == vkdnnSuccess, "free"); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    float* at(size_t offset) const { return data_ + offset; }
    void expect(const std::vector<float>& expected) const
    {
        std::vector<float> values(size_);
        check(vkdnnMemcpy(values.data(), data_, size_ * sizeof(float), vkdnnMemcpyDeviceToHost) == vkdnnSuccess, "download");
        check(values == expected, "output or guard value differs");
    }
};

void batch(vkdnnHandle_t dnn, vkblasHandle_t blas, bool inplace)
{
    constexpr int rows = 131;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const int winners[] = { 63, 130, 0, 0, 68, 67 };
    constexpr int columns = int(sizeof(winners) / sizeof(*winners));
    std::vector<float> x(rows * columns + 2, -0.0f);
    std::vector<float> y(rows * columns + 4, nan);
    const auto row = [&](int col, int r) -> float&
    {
        return x[1 + col * rows + r];
    };
    x.front() = x.back() = 321.0f;
    y.front() = y[1] = y[y.size() - 2] = y.back() = -123.0f;
    row(0, 0) = nan;
    row(0, 63) = -19.0f;
    row(0, 64) = 19.0f;
    row(0, 65) = nan;
    row(1, 130) = -20.0f;
    for (int r = 0; r < rows; ++r) { row(2, r) = nan; }
    row(3, 0) = nan;
    row(3, 1) = 0.0f;
    row(4, 68) = -inf;
    row(4, 69) = inf;
    row(5, 67) = std::numeric_limits<float>::denorm_min();
    const Buffer input(x), output(y);
    const auto& destination = inplace ? input : output;
    const size_t offset = inplace ? 1 : 2;
    for (int c = 0; c < columns; ++c)
    {
        int index = -1;
        check(vkblasIsamax(blas, rows, input.at(1 + c * rows), 1, &index) == VKBLAS_STATUS_SUCCESS, "scalar dispatch");
        check(index == winners[c] + 1, "one-based scalar index");
    }
    check(vkdnnAbsMaxForwardEx(dnn, rows, columns, input.at(1), destination.at(offset)) == VKDNN_STATUS_SUCCESS, "batch dispatch");
    auto expected = inplace ? x : y;
    for (int c = 0; c < columns; ++c)
    {
        for (int r = 0; r < rows; ++r) { expected[offset + c * rows + r] = (r == winners[c]) ? 1.0f : 0.0f; }
    }
    destination.expect(expected);
    check(vkdnnAbsMaxForwardEx(dnn, rows, columns, input.at(1), input.at(2)) == VKDNN_STATUS_NOT_SUPPORTED, "partial overlap accepted");
    check(vkdnnAbsMaxForwardEx(dnn, rows, columns, input.at(3), output.at(2)) == VKDNN_STATUS_BAD_PARAM, "short input accepted");
    check(vkdnnAbsMaxForwardEx(dnn, 0, columns, input.at(1), output.at(2)) == VKDNN_STATUS_BAD_PARAM, "empty shape accepted");
}

void stride(vkblasHandle_t blas)
{
    const Buffer input({ 77.0f, -1.0f, 99.0f, -7.0f, 100.0f, 7.0f });
    int result = -1;
    check(vkblasIsamax(blas, 3, input.at(1), 2, &result) == VKBLAS_STATUS_SUCCESS && result == 2, "nonunit increment");
    check(vkblasIsamax(blas, 0, nullptr, 1, &result) == VKBLAS_STATUS_SUCCESS && result == 0, "empty vector");
    check(vkblasIsamax(blas, 3, input.at(1), 2, reinterpret_cast<int*>(input.at(0))) == VKBLAS_STATUS_INVALID_VALUE, "device result accepted");
}

void chained(vkdnnHandle_t dnn, vkblasHandle_t blas)
{
    const Buffer input({ 5.0f, -12.0f, 11.0f }), output({ 99.0f, 77.0f, 66.0f });
    check(vkdnnAbsMaxForwardEx(dnn, 3, 1, input.at(0), output.at(0)) == VKDNN_STATUS_SUCCESS, "queued batch dispatch");
    int index = 0;
    check(vkblasIsamax(blas, 3, output.at(0), 1, &index) == VKBLAS_STATUS_SUCCESS && index == 2, "scalar waits for pending output");
    float sum = 0;
    check(vkblasSasum(blas, 3, output.at(0), 1, &sum) == VKBLAS_STATUS_SUCCESS && sum == 1.0f, "float and integer results share scratch safely");
}

void largeGrid(vkdnnHandle_t dnn)
{
    constexpr int columns = 65537;
    const Buffer input(std::vector<float>(columns, -10.0f)), output(std::vector<float>(columns, -20.0f));
    check(vkdnnAbsMaxForwardEx(dnn, 1, columns, input.at(0), output.at(0)) == VKDNN_STATUS_SUCCESS, "large grid dispatch");
    output.expect(std::vector<float>(columns, 1.0f));
}
}    //namespace

int main()
{
    int deviceCount = 0;
    auto deviceStatus = vkdnnGetDeviceCount(&deviceCount);
    if (deviceStatus == vkdnnErrorNoDevice || (deviceStatus == vkdnnSuccess && deviceCount == 0)) { return 77; }
    check(deviceStatus == vkdnnSuccess && vkdnnSetDevice(0) == vkdnnSuccess, "device initialization");
    vkdnnHandle_t dnn = nullptr;
    vkblasHandle_t blas = nullptr;
    check(vkdnnCreate(&dnn) == VKDNN_STATUS_SUCCESS && vkblasCreate(&blas) == VKBLAS_STATUS_SUCCESS, "create handles");
    batch(dnn, blas, false);
    stride(blas);
    chained(dnn, blas);
    largeGrid(dnn);
    check(vkdnnSetExecutionMode(vkdnnExecutionSynchronous) == vkdnnSuccess, "set synchronous mode");
    batch(dnn, blas, true);
    check(vkdnnDestroy(dnn) == VKDNN_STATUS_SUCCESS && vkblasDestroy(blas) == VKBLAS_STATUS_SUCCESS, "destroy handles");
    check(vkdnnDeviceReset() == vkdnnSuccess, "reset device");
    return 0;
}
