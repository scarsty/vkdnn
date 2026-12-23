# vkdnn

[简体中文](README.md) | English

## Project Overview

vkdnn is a Vulkan-based deep learning compute library for inference and training frameworks. Its matrix and neural network interfaces follow the design of cuBLAS and cuDNN, respectively, without depending on either library or promising API or binary compatibility. The calling framework is responsible for model construction, training workflows, and optimizers.

The core compute functionality for common FP32 inference and training workloads is largely in place. It includes device queries, device memory management and data transfer, general and batched matrix multiplication (GEMM), and forward and backward operations for convolution, activation, pooling, normalization, Softmax, and local attention.

The training helper subset of [other.csv](tests/other.csv) covers 16 FP32 APIs for elementwise operations, loss gradients, forward and backward reparameterization, axis reductions, gradient clipping, and optimizer updates. Both GPUs include these 95 cases, using PyTorch CUDA and PyTorch ROCm respectively. Some helpers combine multiple operations.

Both GPUs were tested in strict FP32. NVIDIA references were CUDA Runtime/cuBLAS 13.4.0, cuDNN 9.20 and PyTorch 2.12.0+cu132. AMD references were ROCm 10.1, MIOpen 3.6.1 and rocBLAS 5.7.0. The AMD tests use PyTorch 2.14.0+rocm10.1.0.

Both GPUs used the convolution shape list in [conv1000.csv](tests/conv1000.csv) across all three directions. The RTX 5090 ran both β=0 (overwrite) and β=1 (accumulate) for every shape, totaling 6,000 cases. For the RX 7900 XTX table, all 1,000 shapes with β=0 in all three directions are counted, totaling 3,000 cases. The AMD run used only β=0 because MIOpen 3.6.1 supports only β=0 for 2D convolution.

Each case must pass numerical checks and take at most 1.10× the reference time in all three rounds. The faster column requires strictly lower times in all three rounds. NVIDIA uses the test tolerances and AMD convolution requires zero error. A shape counts only if every tested combination meets the column criterion.

The [matrix suite](tests/matrix.csv) covers 1,000 cases, with 300 MM, 300 BMM and 400 AddMM cases. In [other.csv](tests/other.csv), `group` matches the table rows and `suite` identifies 888 base cases (`base`), 95 training helpers (`training_helpers`) and 145 network and training cases (`network`).

### NVIDIA RTX 5090

#### Convolution

| Operator | Cases | Passed | Pass rate | Faster than reference | Worst ratio |
|---|---:|---:|---:|---:|---:|
| Convolution forward | 2000 | 1879 | 94.0% | 1765 (88.3%) | 1.397× |
| Convolution input gradient (dX) | 2000 | 1941 | 97.1% | 1907 (95.4%) | 1.369× |
| Convolution weight gradient (dW) | 2000 | 1830 | 91.5% | 1677 (83.9%) | 1.394× |
| **Convolution total** | **6000** | **5650** | **94.2%** | **5349 (89.2%)** | **1.397×** |
| Shapes passing all three directions (β=0 and β=1) | 1000 | 835 | 83.5% | 731 (73.1%) | 1.397× |

#### Matrix multiplication

| Operator | Cases | Passed | Pass rate | Faster than reference | Worst ratio |
|---|---:|---:|---:|---:|---:|
| MM | 300 | 244 | 81.3% | 223 (74.3%) | 12.36× |
| BMM | 300 | 191 | 63.7% | 170 (56.7%) | 28.63× |
| AddMM | 400 | 333 | 83.2% | 260 (65.0%) | 49.01× |
| **Matrix multiplication total** | **1000** | **768** | **76.8%** | **653 (65.3%)** | **49.01×** |

#### Other operators

| Category | Cases | Passed | Pass rate | Faster than reference | Worst ratio (three-round median) |
|---|---:|---:|---:|---:|---:|
| Pooling (cuDNN) | 102 | 102 | 100.0% | 99 (97.1%) | 1.06× |
| Softmax (cuDNN) | 122 | 122 | 100.0% | 113 (92.6%) | 1.09× |
| Normalization | 76 | 76 | 100.0% | 73 (96.1%) | 1.01× |
| Activation | 444 | 444 | 100.0% | 441 (99.3%) | 1.04× |
| Tensor concatenation | 26 | 26 | 100.0% | 25 (96.2%) | 1.04× |
| Tensor transforms | 76 | 76 | 100.0% | 72 (94.7%) | 1.01× |
| Elementwise operations | 42 | 42 | 100.0% | 40 (95.2%) | 0.98× |
| Reduction operations | 42 | 42 | 100.0% | 42 (100.0%) | 0.89× |
| Training helpers | 95 | 95 | 100.0% | 89 (93.7%) | 1.03× |
| Attention | 26 | 26 | 100.0% | 25 (96.2%) | 1.03× |
| MoE | 33 | 33 | 100.0% | 30 (90.9%) | 1.02× |
| Embedding | 9 | 9 | 100.0% | 7 (77.8%) | 1.03× |
| Dropout | 8 | 8 | 100.0% | 7 (87.5%) | 1.01× |
| Losses | 13 | 13 | 100.0% | 13 (100.0%) | 0.64× |
| Training utilities | 14 | 14 | 100.0% | 12 (85.7%) | 1.03× |
| **Other total** | **1128** | **1128** | **100.0%** | **1088 (96.5%)** | **1.09×** |

Pooling and Softmax (including LogSoftmax) use cuDNN directly. All other categories use PyTorch CUDA.

For the RTX 5090, the worst time ratio is the largest per-case median in each row. Each case uses three ratios, one per round, calculated as VKDNN time divided by the reference time in that round. The pass and faster counts still require all three rounds to meet their respective criteria.

The RTX 5090 convolution table uses the latest three measurements for each case. Forward and weight-gradient convolutions account for most remaining misses. See the [convolution report](docs/CONVOLUTION.md) and [non-convolution report](docs/NOT_CONVOLUTION.md).

### AMD RX 7900 XTX

#### Convolution

| Operator | Cases | Passed | Pass rate | Faster than reference | Worst ratio |
|---|---:|---:|---:|---:|---:|
| Convolution forward (β=0) | 1000 | 480 | 48.0% | 451 (45.1%) | 9.81× |
| Convolution input gradient (dX, β=0) | 1000 | 561 | 56.1% | 510 (51.0%) | 9.90× |
| Convolution weight gradient (dW, β=0) | 1000 | 775 | 77.5% | 748 (74.8%) | 9.86× |
| **Convolution total** | **3000** | **1816** | **60.5%** | **1709 (57.0%)** | **9.90×** |
| Shapes passing all three directions (β=0) | 1000 | 318 | 31.8% | 285 (28.5%) | 9.90× |

#### Matrix multiplication

| Operator | Cases | Passed | Pass rate | Faster than reference | Worst ratio |
|---|---:|---:|---:|---:|---:|
| MM | 300 | 229 | 76.3% | 205 (68.3%) | 8.09× |
| BMM | 300 | 170 | 56.7% | 143 (47.7%) | 21.66× |
| AddMM | 400 | 333 | 83.2% | 296 (74.0%) | 4.02× |
| **Matrix multiplication total** | **1000** | **732** | **73.2%** | **644 (64.4%)** | **21.66×** |

#### Other operators

| Category | Cases | Passed | Pass rate | Faster than reference | Worst ratio |
|---|---:|---:|---:|---:|---:|
| Pooling (MIOpen) | 102 | 102 | 100.0% | 100 (98.0%) | 1.08× |
| Softmax (MIOpen) | 122 | 122 | 100.0% | 121 (99.2%) | 1.07× |
| Normalization | 76 | 76 | 100.0% | 76 (100.0%) | 0.90× |
| Activation | 444 | 427 | 96.2% | 418 (94.1%) | 2.26× |
| Tensor concatenation | 26 | 26 | 100.0% | 26 (100.0%) | 0.96× |
| Tensor transforms | 76 | 76 | 100.0% | 76 (100.0%) | 0.95× |
| Elementwise operations | 42 | 42 | 100.0% | 42 (100.0%) | 0.91× |
| Reduction operations | 42 | 39 | 92.9% | 39 (92.9%) | 1.78× |
| Training helpers | 95 | 95 | 100.0% | 94 (98.9%) | 1.03× |
| Attention | 26 | 25 | 96.2% | 25 (96.2%) | 1.19× |
| MoE | 33 | 33 | 100.0% | 33 (100.0%) | 0.55× |
| Embedding | 9 | 9 | 100.0% | 9 (100.0%) | 0.99× |
| Dropout | 8 | 8 | 100.0% | 8 (100.0%) | 0.93× |
| Losses | 13 | 13 | 100.0% | 13 (100.0%) | 0.41× |
| Training utilities | 14 | 14 | 100.0% | 14 (100.0%) | 0.68× |
| **Other total** | **1128** | **1107** | **98.1%** | **1094 (97.0%)** | **2.26×** |

Pooling and Softmax (including LogSoftmax) use MIOpen directly. The remaining 904 cases use PyTorch ROCm. For other operators, the worst ratio is the largest single-round ratio among numerically valid cases.

AMD convolution uses a fixed minimum valid MIOpen time per case, retaining existing historical baselines. The worst ratio is the largest of the three-round peak times divided by their respective baselines across valid cases. Matrix multiplication uses rocBLAS.

On the RX 7900 XTX, forward convolutions and input gradients remain the main bottlenecks, especially with large square kernels and rectangular kernels with different strides on each axis. Some matrix products and AddMM gradients also miss the target. Among other operators, 17 activation, 3 spatial mean and 1 attention case missed the target. See the [AMD performance report](docs/AMD.md).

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
