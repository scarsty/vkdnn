# vkdnn

[简体中文](README.md) | English

## Project Overview

vkdnn is a Vulkan-based deep learning compute library for inference and training frameworks. Its matrix and neural network interfaces follow the design of cuBLAS and cuDNN, respectively, without depending on either library or promising API or binary compatibility. The calling framework is responsible for model construction, training workflows, and optimizers.

The core compute functionality for common FP32 inference and training workloads is largely in place. It includes device queries, device memory management and data transfer, general and batched matrix multiplication (GEMM), and forward and backward operations for convolution, activation, pooling, normalization, Softmax, and local attention.

The library also provides flat FP32 training helpers for thresholded sign, scalar addition, elementwise division, maximum and its backward pass, zero-limit, L1 and KL log-variance gradients, AdaDelta, RMSProp, and reparameterization with caller-supplied noise. See `vkdnn.h` for thresholds, accumulation, and aliasing rules. These helpers do not yet have standalone performance results.

On an RTX 5090, all 12,000 numerical checks across 2,000 convolution shapes passed with strict FP32 and TF32 disabled. Excluding algorithm selection time, vkdnn was faster than cuDNN in 95.65% of cases, tied or up to 10% slower in 2.37%, and more than 10% slower in 1.98%.

## Development Roadmap

In addition to FP32, the library now supports regular and batched matrix multiplication with BF16 inputs and FP32 accumulation and output. Next steps include broader low-precision operator coverage and validation of convolution and full training workflows, while continuing to check FP32 correctness and performance. See the [matrix operations guide (in Chinese)](docs/BLAS.md) for current support and the [development plan (in Chinese)](PLAN.md) for upcoming milestones.

## Technical Direction

vkdnn uses Vulkan Compute and targets GPUs from multiple vendors. It maintains general-purpose implementations that can be tested independently and selects optimized paths based on device capabilities and workload size, not hard-coded model names or input shapes. Development and validation currently focus on Windows. Support for other platforms and devices depends on testing.

## Building

Both shared and static library builds are available. CMake builds a shared library by default. On Windows, you can also build directly from the Visual Studio solution.

### CMake

Install CMake 3.20 or later, C11 and C++17 compilers, and the Vulkan SDK. From the repository root, run:

```sh
cmake -S . -B build
cmake --build build --config Debug
ctest --test-dir build -C Debug --output-on-failure
```

To install, run `cmake --install build --config Debug --prefix <install-dir>`. Use `#include <vkdnn/vkdnn.h>` for the public C and C++ API.

Function prefixes follow the owning API. The runtime uses `vk`, DNN uses `vkdnn` and BLAS uses `vkblas`. Handles, descriptors and algorithm queries follow the same rule. See [API naming](DEVELOPMENT.md#命名与签名).

### Visual Studio

On Windows, open the [solution](vkdnn.sln) in Visual Studio 2026. Install Desktop development with C++, the Windows SDK, and the Vulkan SDK. Select an x64 configuration and build the solution. Use the CMake instructions above to run tests.

## Contributing

Bug reports, test cases, and suggestions are welcome. When reporting an issue, include the device, driver, build configuration, and minimal steps to reproduce it. New features should include reference results and boundary tests. Performance changes should include reproducible comparisons, indicate which workloads benefit, and report any regressions.

The author has access to a limited set of devices and can only guarantee performance on devices they have tested personally. For operators with a cuDNN counterpart, the usual expectation is to match or slightly outperform cuDNN under identical test conditions. Changes that take more than 1.10 times as long as cuDNN are generally not accepted. See the [development standards (in Chinese)](DEVELOPMENT.md) for details.

## References

[Projects and references](docs/REFERENCES.md) lists the sources used for algorithm design, API conventions, benchmarks and model shapes.

## License

The project has not yet selected an open-source license. Access to the source does not grant an open-source license. Third-party materials remain subject to their respective licenses.
