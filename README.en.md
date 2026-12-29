# vkdnn

[简体中文](README.md) | English

## Project Overview

vkdnn is a Vulkan-based deep learning compute library for inference and training frameworks. Its matrix and neural network interfaces follow the design of cuBLAS and cuDNN, respectively, without depending on either library or promising API or binary compatibility. The calling framework is responsible for model construction, training workflows, and optimizers.

The core compute functionality for common FP32 inference and training workloads is largely in place. It includes device queries, device memory management and data transfer, general and batched matrix multiplication (GEMM), and forward and backward operations for convolution, activation, pooling, normalization, Softmax, and local attention.

## FP32

The training helper subset of [other.csv](tests/other.csv) covers 16 FP32 APIs for elementwise operations, loss gradients, forward and backward reparameterization, axis reductions, gradient clipping, and optimizer updates. Both GPUs include these 95 cases, using PyTorch CUDA and PyTorch ROCm respectively. Some helpers combine multiple operations.

Both GPUs were tested in strict FP32. NVIDIA references were CUDA Runtime/cuBLAS 13.4.0, cuDNN 9.20 and PyTorch 2.12.0+cu132. AMD matrix multiplication used rocBLAS 5.8.0 with MIOpen 3.6.2 for AddMM bias operations. AMD convolution and other operators used ROCm 10.1, MIOpen 3.6.1 and PyTorch 2.14.0+rocm10.1.0.

Both GPUs used the convolution shape list in [conv1000.csv](tests/conv1000.csv) across all three directions. The RTX 5090 ran both β=0 (overwrite) and β=1 (accumulate) for every shape, totaling 6,000 cases. For the RX 7900 XTX table, all 1,000 shapes with β=0 in all three directions are counted, totaling 3,000 cases. The AMD run used only β=0 because MIOpen 3.6.1 supports only β=0 for 2D convolution.

Each case must pass numerical checks in all three rounds. Each of the three time ratios must be at most 1.10 for a case to pass. The worst ratio is the largest per-case median among numerically valid cases in the row. The faster column requires strictly lower times in all three rounds. NVIDIA uses the test tolerances and AMD convolution requires zero error. For elements that differ from MIOpen, VKDNN must exactly match a CPU reference accumulated in FP64 and rounded to FP32. A shape counts only if every tested combination meets the column criterion.

The [matrix suite](tests/matrix.csv) covers 1,000 cases, with 300 MM, 300 BMM and 400 AddMM cases. In [other.csv](tests/other.csv), `group` matches the table rows and `suite` identifies 888 base cases (`base`), 95 training helpers (`training_helpers`) and 145 network and training cases (`network`).

### NVIDIA RTX 5090

#### Convolution

| Operator | Cases | Passed | Pass rate | Faster than reference | Worst ratio |
|---|---:|---:|---:|---:|---:|
| Convolution forward | 2000 | 1888 | 94.4% | 1790 (89.5%) | 1.401× |
| Convolution input gradient (dX) | 2000 | 1953 | 97.7% | 1919 (96.0%) | 1.340× |
| Convolution weight gradient (dW) | 2000 | 1841 | 92.1% | 1688 (84.4%) | 1.408× |
| **Convolution total** | **6000** | **5682** | **94.7%** | **5397 (90.0%)** | **1.408×** |
| Shapes passing all three directions (β=0 and β=1) | 1000 | 842 | 84.2% | 741 (74.1%) | 1.408× |

#### Matrix multiplication

| Operator | Cases | Passed | Pass rate | Faster than reference | Worst ratio |
|---|---:|---:|---:|---:|---:|
| MM | 300 | 276 | 92.0% | 255 (85.0%) | 1.39× |
| BMM | 300 | 271 | 90.3% | 244 (81.3%) | 1.30× |
| AddMM | 400 | 357 | 89.3% | 277 (69.3%) | 1.32× |
| **Matrix multiplication total** | **1000** | **904** | **90.4%** | **776 (77.6%)** | **1.39×** |

#### Other operators

| Category | Cases | Passed | Pass rate | Faster than reference | Worst ratio  |
|---|---:|---:|---:|---:|---:|
| Pooling (cuDNN) | 102 | 102 | 100.0% | 99 (97.1%) | 1.05× |
| Softmax (cuDNN) | 122 | 122 | 100.0% | 115 (94.3%) | 1.09× |
| Normalization | 76 | 76 | 100.0% | 74 (97.4%) | 1.00× |
| Activation | 444 | 444 | 100.0% | 443 (99.8%) | 1.00× |
| Tensor concatenation | 26 | 26 | 100.0% | 24 (92.3%) | 1.06× |
| Tensor transforms | 76 | 76 | 100.0% | 73 (96.1%) | 1.01× |
| Elementwise operations | 42 | 42 | 100.0% | 41 (97.6%) | 0.99× |
| Reduction operations | 42 | 42 | 100.0% | 42 (100.0%) | 0.84× |
| Training helpers | 95 | 95 | 100.0% | 93 (97.9%) | 1.01× |
| Attention | 26 | 26 | 100.0% | 25 (96.2%) | 0.98× |
| MoE | 33 | 33 | 100.0% | 30 (90.9%) | 1.02× |
| Embedding | 9 | 9 | 100.0% | 7 (77.8%) | 1.01× |
| Dropout | 8 | 8 | 100.0% | 6 (75.0%) | 0.98× |
| Losses | 13 | 13 | 100.0% | 13 (100.0%) | 0.62× |
| Training utilities | 14 | 14 | 100.0% | 12 (85.7%) | 1.01× |
| **Other total** | **1128** | **1128** | **100.0%** | **1097 (97.3%)** | **1.09×** |

Pooling and Softmax (including LogSoftmax) use cuDNN directly. All other categories use PyTorch CUDA.

For the RTX 5090, the worst time ratio is the largest per-case median in each row. Each case uses three ratios, one per round, calculated as VKDNN time divided by the reference time in that round.

The RTX 5090 convolution table uses the latest three measurements for each case. Forward and weight-gradient convolutions account for most remaining misses. See the [convolution report](docs/CONVOLUTION.md) and [non-convolution report](docs/NOT_CONVOLUTION.md).

### AMD RX 7900 XTX

#### Convolution

| Operator | Cases | Passed | Pass rate | Faster than reference | Worst ratio |
|---|---:|---:|---:|---:|---:|
| Convolution forward (β=0) | 1000 | 916 | 91.6% | 856 (85.6%) | 1.53× |
| Convolution input gradient (dX, β=0) | 1000 | 906 | 90.6% | 861 (86.1%) | 1.53× |
| Convolution weight gradient (dW, β=0) | 1000 | 971 | 97.1% | 959 (95.9%) | 1.38× |
| **Convolution total** | **3000** | **2793** | **93.1%** | **2676 (89.2%)** | **1.53×** |
| Shapes passing all three directions (β=0) | 1000 | 856 | 85.6% | 789 (78.9%) | 1.53× |

#### Matrix multiplication

| Operator | Cases | Passed | Pass rate | Faster than reference | Worst ratio |
|---|---:|---:|---:|---:|---:|
| MM | 300 | 271 | 90.3% | 248 (82.7%) | 1.30× |
| BMM | 300 | 264 | 88.0% | 236 (78.7%) | 1.34× |
| AddMM | 400 | 358 | 89.5% | 325 (81.3%) | 1.30× |
| **Matrix multiplication total** | **1000** | **893** | **89.3%** | **809 (80.9%)** | **1.34×** |

#### Other operators

| Category | Cases | Passed | Pass rate | Faster than reference | Worst ratio |
|---|---:|---:|---:|---:|---:|
| Pooling (MIOpen) | 102 | 102 | 100.0% | 99 (97.1%) | 1.01× |
| Softmax (MIOpen) | 122 | 119 | 97.5% | 118 (96.7%) | 1.01× |
| Normalization | 76 | 76 | 100.0% | 76 (100.0%) | 0.86× |
| Activation | 444 | 441 | 99.3% | 435 (98.0%) | 1.11× |
| Tensor concatenation | 26 | 26 | 100.0% | 26 (100.0%) | 0.94× |
| Tensor transforms | 76 | 76 | 100.0% | 76 (100.0%) | 0.94× |
| Elementwise operations | 42 | 42 | 100.0% | 42 (100.0%) | 0.86× |
| Reduction operations | 42 | 40 | 95.2% | 40 (95.2%) | 1.58× |
| Training helpers | 95 | 95 | 100.0% | 95 (100.0%) | 0.98× |
| Attention | 26 | 26 | 100.0% | 25 (96.2%) | 1.07× |
| MoE | 33 | 33 | 100.0% | 33 (100.0%) | 0.52× |
| Embedding | 9 | 9 | 100.0% | 9 (100.0%) | 0.85× |
| Dropout | 8 | 8 | 100.0% | 8 (100.0%) | 0.85× |
| Losses | 13 | 13 | 100.0% | 13 (100.0%) | 0.37× |
| Training utilities | 14 | 14 | 100.0% | 14 (100.0%) | 0.60× |
| **Other total** | **1128** | **1120** | **99.3%** | **1109 (98.3%)** | **1.58×** |

Pooling and Softmax (including LogSoftmax) use MIOpen directly. The remaining 904 cases use PyTorch ROCm.

AMD convolution uses the latest three measurements per case. Each ratio divides VKDNN time by MIOpen time from the same round. Matrix multiplication uses rocBLAS.

On the RX 7900 XTX, forward convolutions and input gradients remain the main bottlenecks, especially with large square kernels and rectangular kernels with different strides on each axis. Some matrix products and AddMM gradients also miss the target. One activation case and two spatial mean cases exceeded the timing threshold. Three Softmax cases failed the numerical comparison with MIOpen. See the [AMD performance report](docs/AMD.md).

## BF16

BF16 support covers GEMM, batched GEMM, convolution in all three directions and selected training operators with FP32 accumulation. See the [training guide](docs/CNN_OPERATORS.md) and [matrix operations guide](docs/BLAS.md).

Callers supply BF16 data. Specify storage types through tensor and filter descriptors or the GEMM Ex type arguments. Linear projection uses `vkdnnLinearForwardBFloat16`. FP32 inputs retain their precision.

The tables use the FP32 case lists and β settings as coverage targets. A dash means no BF16 benchmark result is available. The same three-round rules apply with BF16 numerical tolerances. Unsupported cases count toward the planned total and are reported separately. Speedup is the geometric mean of matched vkdnn FP32 time divided by BF16 time on the same GPU, including conversions inside the API.

### NVIDIA RTX 5090

References are cuBLAS 13.4, cuDNN 9.20 and PyTorch 2.12.0+cu132. Both convolution backends use v7 queries. MM, BMM and AddMM matrix gradients use cuBLAS with 24 output samples per case per round. AddMM forward and bias gradients use PyTorch CUDA. Matrix speedups use 999 matched cases. One AddMM weight gradient failed the separate FP32 check.

Pass rates use the full list. Unsupported cases and numerical mismatches count against the rate. The numerical column counts agreement with the reference in all three rounds. All 179 convolution mismatches matched the independent CPU FP64 result exactly after rounding to BF16 on recheck. They remain excluded from performance passes. [Benchmark details](docs/BLAS.md#rtx-5090-实测)

#### Convolution

| Operator | Planned | Unsupported | Numerical passes | Passed | Pass rate | Faster than reference | Worst ratio | Speedup vs FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Convolution forward | 2000 | 0 | 1996 | 353 | 17.65% | 285 | 33.071× | — |
| Convolution input gradient (dX) | 2000 | 0 | 1909 | 782 | 39.10% | 684 | 94.242× | — |
| Convolution weight gradient (dW) | 2000 | 0 | 1916 | 695 | 34.75% | 657 | 275.300× | — |
| **Convolution total** | **6000** | **0** | **5821** | **1830** | **30.50%** | **1626** | **275.300×** | — |
| Shapes passing all three directions (β=0 and β=1) | 1000 | 0 | 916 | 36 | 3.60% | 19 | — | — |

#### Matrix multiplication

| Operator | Planned | Unsupported | Numerical passes | Passed | Pass rate | Faster than reference | Worst ratio | Speedup vs FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MM | 300 | 0 | 300 | 108 | 36.00% | 85 | 27.053× | 1.00× |
| BMM | 300 | 0 | 300 | 131 | 43.67% | 92 | 12.792× | 1.25× |
| AddMM | 400 | 0 | 400 | 77 | 19.25% | 54 | 31.214× | 0.82× |
| **Matrix multiplication total** | **1000** | **0** | **1000** | **316** | **31.60%** | **231** | **31.214×** | **0.99×** |

#### Other operators

| Operator | Planned | Unsupported | Numerical passes | Passed | Pass rate | Faster than reference | Worst ratio | Speedup vs FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pooling (cuDNN) | 102 | 0 | 102 | 4 | 3.92% | 4 | 7.258× | — |
| Softmax (cuDNN) | 122 | 0 | 122 | 34 | 27.87% | 31 | 17.419× | — |
| Normalization | 76 | 4 | 72 | 7 | 9.21% | 7 | 5.622× | — |
| Activation | 444 | 60 | 384 | 19 | 4.28% | 15 | 16.854× | — |
| Tensor concatenation | 26 | 26 | 0 | 0 | 0.00% | 0 | — | — |
| Tensor transforms | 76 | 76 | 0 | 0 | 0.00% | 0 | — | — |
| Elementwise operations | 42 | 21 | 21 | 0 | 0.00% | 0 | 8.668× | — |
| Reduction operations | 42 | 42 | 0 | 0 | 0.00% | 0 | — | — |
| Training helpers | 95 | 90 | 5 | 5 | 5.26% | 5 | 0.585× | — |
| Attention | 26 | 6 | 20 | 11 | 42.31% | 10 | 2.345× | — |
| MoE | 33 | 27 | 6 | 0 | 0.00% | 0 | 3.244× | — |
| Embedding | 9 | 0 | 9 | 6 | 66.67% | 6 | 6.250× | — |
| Dropout | 8 | 0 | 8 | 1 | 12.50% | 0 | 19.953× | — |
| Losses | 13 | 13 | 0 | 0 | 0.00% | 0 | — | — |
| Training utilities | 14 | 11 | 3 | 0 | 0.00% | 0 | 1.770× | — |
| **Other total** | **1128** | **376** | **752** | **87** | **7.71%** | **78** | **19.953×** | — |

### AMD RX 7900 XTX

Planned BF16 references are rocBLAS / MIOpen / PyTorch ROCm.

#### Convolution

| Operator | Planned | Unsupported | Numerically correct | Passed | Pass rate | Faster than reference | Worst ratio | Speedup vs FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Convolution forward (β=0) | 1000 | — | — | — | — | — | — | — |
| Convolution input gradient (dX, β=0) | 1000 | — | — | — | — | — | — | — |
| Convolution weight gradient (dW, β=0) | 1000 | — | — | — | — | — | — | — |
| **Convolution total** | **3000** | — | — | — | — | — | — | — |
| Shapes passing all three directions (β=0) | 1000 | — | — | — | — | — | — | — |

#### Matrix multiplication

| Operator | Planned | Unsupported | Numerically correct | Passed | Pass rate | Faster than reference | Worst ratio | Speedup vs FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MM | 300 | — | — | — | — | — | — | — |
| BMM | 300 | — | — | — | — | — | — | — |
| AddMM | 400 | — | — | — | — | — | — | — |
| **Matrix multiplication total** | **1000** | — | — | — | — | — | — | — |

#### Other operators

| Operator | Planned | Unsupported | Numerically correct | Passed | Pass rate | Faster than reference | Worst ratio | Speedup vs FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pooling (MIOpen) | 102 | — | — | — | — | — | — | — |
| Softmax (MIOpen) | 122 | — | — | — | — | — | — | — |
| Normalization | 76 | — | — | — | — | — | — | — |
| Activation | 444 | — | — | — | — | — | — | — |
| Tensor concatenation | 26 | — | — | — | — | — | — | — |
| Tensor transforms | 76 | — | — | — | — | — | — | — |
| Elementwise operations | 42 | — | — | — | — | — | — | — |
| Reduction operations | 42 | — | — | — | — | — | — | — |
| Training helpers | 95 | — | — | — | — | — | — | — |
| Attention | 26 | — | — | — | — | — | — | — |
| MoE | 33 | — | — | — | — | — | — | — |
| Embedding | 9 | — | — | — | — | — | — | — |
| Dropout | 8 | — | — | — | — | — | — | — |
| Losses | 13 | — | — | — | — | — | — | — |
| Training utilities | 14 | — | — | — | — | — | — | — |
| **Other total** | **1128** | — | — | — | — | — | — | — |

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
