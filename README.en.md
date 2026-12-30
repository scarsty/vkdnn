# vkdnn

[简体中文](README.md) | English

## Project Overview

vkdnn is a Vulkan-based deep learning compute library for inference and training frameworks. Its matrix and neural network interfaces follow the design of cuBLAS and cuDNN, respectively, without depending on either library or promising API or binary compatibility. The calling framework is responsible for model construction, training workflows, and optimizers.

The core compute functionality for common FP32 inference and training workloads is largely in place. It includes device queries, device memory management and data transfer, general and batched matrix multiplication (GEMM), and forward and backward operations for convolution, activation, pooling, normalization, Softmax, and local attention.

## FP32

The training helper subset of [other.csv](tests/other.csv) covers 16 FP32 APIs for elementwise operations, loss gradients, forward and backward reparameterization, axis reductions, gradient clipping, and optimizer updates. Both GPUs include these 95 cases, using PyTorch CUDA and PyTorch ROCm respectively. Some helpers combine multiple operations.

Both GPUs were tested in strict FP32. NVIDIA references were CUDA Runtime/cuBLAS 13.4.0, cuDNN 9.20 and PyTorch 2.12.0+cu132. AMD matrix multiplication used rocBLAS 5.8.0 with MIOpen 3.6.2 for AddMM bias operations. AMD convolution and other operators used ROCm 10.1, MIOpen 3.6.1 and PyTorch 2.14.0+rocm10.1.0.

The [convolution list](tests/conv.csv) covers 1,500 shapes in three directions. The RTX 5090 suite includes β=0 and β=1 (9,000 cases). The RX 7900 XTX suite includes only β=0 (4,500 cases), the only value supported by MIOpen 3.6.1 for 2D convolution.

Each case must pass numerical checks in all three rounds. Each of the three time ratios must be at most 1.10 for a case to pass. The worst ratio is the largest per-case median among numerically valid cases in the row. The faster column requires strictly lower times in all three rounds. NVIDIA uses the test tolerances and AMD convolution requires zero error. For elements that differ from MIOpen, VKDNN must exactly match a CPU reference accumulated in FP64 and rounded to FP32. A shape counts only if every tested combination meets the column criterion.

The [matrix suite](tests/matrix.csv) covers 1,650 cases, with 525 MM, 525 BMM and 600 AddMM cases. In [other.csv](tests/other.csv), `group` matches the table rows and `suite` identifies 888 base cases (`base`), 95 training helpers (`training_helpers`) and 545 network and training cases (`network`).

## Performance results

The complete FP32 and BF16 tables are in [NVIDIA performance results](docs/NVIDIA_PERFORMANCE.en.md) and [AMD performance results](docs/AMD_PERFORMANCE.en.md). Convolution failure details are in [AMD notes](docs/AMD.md).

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
