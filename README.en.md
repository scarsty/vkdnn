# vkdnn

[简体中文](README.md) | English

## Project Overview

vkdnn is a Vulkan-based deep learning compute library for inference and training frameworks. Its matrix and neural network interfaces follow the design of cuBLAS and cuDNN, respectively, without depending on either library or promising API or binary compatibility. The calling framework is responsible for model construction, training workflows, and optimizers.

The core compute functionality for common FP32 inference and training workloads is largely in place. It includes device queries, device memory management and data transfer, general and batched matrix multiplication (GEMM), and forward and backward operations for convolution, activation, pooling, normalization, Softmax, and local attention.

The library also provides flat FP32 training helpers for thresholded sign, scalar addition, elementwise division, maximum and its backward pass, zero-limit, L1 and KL log-variance gradients, AdaDelta, RMSProp, and reparameterization with caller-supplied noise. See `vkdnn.h` for thresholds, accumulation, and aliasing rules. These helpers do not yet have standalone performance results.

RTX 5090 and RX 7900 XTX were tested with strict FP32 comparisons. The NVIDIA reference libraries are CUDA Runtime/cuBLAS 13.4.0 and cuDNN 9.20. The AMD reference libraries are ROCm 10.1, MIOpen 3.6.1 and rocBLAS 5.7.0. A case passes when its numerical result meets the established tolerance and its time ratio is at most 1.10. AMD convolution tasks are sampled from the original 12,000 tasks and must pass all three rounds with zero error. For β=1 the MIOpen time includes a separate addition on the same stream. Reference timings varied between runs. The tuned sample does not estimate full-suite performance.

| RTX 5090 operator group | Cases | Passed | Pass rate | Faster than reference |
|---|---:|---:|---:|---:|
| Convolution | 12,000 | 11,762 | 98.0% | 11,478 (95.7%) |
| Matrix operations | 296 | 254 | 85.8% | 175 (59.1%) |
| Normalization | 66 | 48 | 72.7% | 39 (59.1%) |
| Activation | 6 | 6 | 100% | 4 (66.7%) |
| Pooling | 2 | 2 | 100% | 2 (100%) |
| Tensor concatenation | 26 | 26 | 100% | 23 (88.5%) |
| Tensor transforms | 4 | 4 | 100% | 4 (100%) |
| Elementwise operations | 2 | 1 | 50.0% | 1 (50.0%) |
| Reduction operations | 2 | 2 | 100% | 2 (100%) |
| Non-convolution total | 404 | 343 | 85.0% | 250 (61.9%) |

RTX 5090 still trails the reference on large-channel 3×3 stride-2 forward convolutions, some 1×1 input gradients, large NT matrix products, full-output LayerNorm and some AddMM weight gradients. See the [convolution report](docs/CONVOLUTION.md) and [non-convolution report](docs/NOT_CONVOLUTION.md).

| RX 7900 XTX operator group | Cases | Passed | Pass rate | Faster than reference |
|---|---:|---:|---:|---:|
| Convolution (batch 1) | 100 | 85 | 85.0% | 74 (74.0%) |
| Convolution (batch 2) | 100 | 83 | 83.0% | 75 (75.0%) |
| Convolution (batch 3) | 100 | 87 | 87.0% | 77 (77.0%) |
| Convolution sample total | 300 | 255 | 85.0% | 226 (75.3%) |
| Matrix operations | 296 | 232 | 78.4% | 192 (64.9%) |
| Normalization | 66 | 51 | 77.3% | 47 (71.2%) |
| Activation | 6 | 3 | 50.0% | 2 (33.3%) |
| Pooling | 2 | 2 | 100% | 2 (100%) |
| Tensor concatenation | 26 | 26 | 100% | 26 (100%) |
| Tensor transforms | 4 | 4 | 100% | 4 (100%) |
| Elementwise operations | 2 | 2 | 100% | 2 (100%) |
| Reduction operations | 2 | 2 | 100% | 2 (100%) |
| Non-convolution total | 404 | 322 | 79.7% | 277 (68.6%) |

On the RX 7900 XTX, 196/230 (85.2%) of the 3×3 cases passed, compared with 59/70 (84.3%) for other filters. The main gap was in stride-1 input gradients (44/62). At stride 2, 67/71 passed. Forward cases 20270, 21238 and 21560 and input gradient 21187 exceeded the limit in all three rounds. All eight BatchNorm cases missed the target. Some AddMM gradients, batched matrix products and the Softmax input gradient also remain slow.

[All three batches](docs/AMD.md#combined300) were retested together on one build. The 300 tasks cover 282 shape IDs. The original 12,000 tasks include 73.8% 3×3 filters and no 5×5 filters. The convolution rows count only cases that passed or beat MIOpen in all three rounds.

The AMD non-convolution results cover one round. LayerNorm saves the mean and inverse standard deviation with StatsEx. The NVIDIA test also outputs the full normalized tensor. See the [AMD measurements](docs/AMD.md#other).

## Development Roadmap

In addition to FP32, the library now supports regular and batched matrix multiplication with BF16 inputs and FP32 accumulation and output. Current work focuses on closing the known slow cases and expanding matched tests on both GPUs. See the [matrix operations guide](docs/BLAS.md) and the [development standards](DEVELOPMENT.md) for current support and constraints.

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
