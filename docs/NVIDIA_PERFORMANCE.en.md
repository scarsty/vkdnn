# NVIDIA RTX 5090 performance results

[简体中文](NVIDIA_PERFORMANCE.md) · [Project overview](../README.en.md)

## FP32

### Convolution

| Operator | Cases | Passed | Faster than reference | Worst ratio |
|---|---:|---:|---:|---:|
| Convolution forward | 3000 | 2624 (87.5%) | 2482 (82.7%) | 8.330× |
| Convolution input gradient (dX) | 3000 | 2665 (88.8%) | 2586 (86.2%) | 32.028× |
| Convolution weight gradient (dW) | 3000 | 2544 (84.8%) | 2304 (76.8%) | 23.507× |
| **Convolution total** | **9000** | **7833 (87.0%)** | **7372 (81.9%)** | **32.028×** |
| Shapes passing all three directions (β=0 and β=1) | 1500 | 1121 (74.7%) | 976 (65.1%) | 32.028× |

### Matrix multiplication

| Operator | Cases | Passed | Faster than reference | Worst ratio |
|---|---:|---:|---:|---:|
| MM | 525 | 369 (70.3%) | 318 (60.6%) | 12.073× |
| BMM | 525 | 440 (83.8%) | 400 (76.2%) | 11.562× |
| AddMM | 600 | 484 (80.7%) | 369 (61.5%) | 9.497× |
| **Matrix multiplication total** | **1650** | **1293 (78.4%)** | **1087 (65.9%)** | **12.073×** |

### Other operators

| Category | Cases | Passed | Faster than reference | Worst ratio  |
|---|---:|---:|---:|---:|
| Pooling (cuDNN) | 102 | 102 (100.0%) | 99 (97.1%) | 1.054× |
| Softmax (cuDNN) | 122 | 120 (98.4%) | 115 (94.3%) | 1.110× |
| Normalization | 166 | 162 (97.6%) | 156 (94.0%) | 1.192× |
| Activation | 444 | 444 (100.0%) | 441 (99.3%) | 1.001× |
| Tensor concatenation | 26 | 26 (100.0%) | 23 (88.5%) | 1.049× |
| Tensor transforms | 76 | 76 (100.0%) | 74 (97.4%) | 1.039× |
| Elementwise operations | 42 | 42 (100.0%) | 41 (97.6%) | 0.999× |
| Reduction operations | 42 | 42 (100.0%) | 42 (100.0%) | 0.843× |
| Training helpers | 95 | 95 (100.0%) | 91 (95.8%) | 1.025× |
| Attention | 106 | 97 (91.5%) | 87 (82.1%) | 1.186× |
| MoE | 113 | 113 (100.0%) | 109 (96.5%) | 1.021× |
| Embedding | 69 | 69 (100.0%) | 54 (78.3%) | 1.087× |
| Dropout | 58 | 56 (96.6%) | 55 (94.8%) | 0.985× |
| Losses | 53 | 53 (100.0%) | 53 (100.0%) | 0.947× |
| Training utilities | 14 | 14 (100.0%) | 12 (85.7%) | 1.025× |
| **Other total** | **1528** | **1511 (98.9%)** | **1452 (95.0%)** | **1.192×** |

Pooling and Softmax (including LogSoftmax) use cuDNN directly. All other categories use PyTorch CUDA.

For the RTX 5090, the worst time ratio is the largest per-case median in each row. Each case uses three ratios, one per round, calculated as VKDNN time divided by the reference time in that round.

The RTX 5090 convolution table uses the latest three measurements for each case. Forward and weight-gradient convolutions account for most remaining misses. See the [convolution report](CONVOLUTION.md) and [non-convolution report](NOT_CONVOLUTION.md).

## BF16

BF16 support covers GEMM, batched GEMM, convolution in all three directions and selected training operators with FP32 accumulation. See the [training guide](CNN_OPERATORS.md) and [matrix operations guide](BLAS.md).

Callers supply BF16 data. Specify storage types through tensor and filter descriptors or the GEMM Ex type arguments. Linear projection uses `vkdnnLinearForwardBFloat16`. FP32 inputs retain their precision.

The tables use the FP32 case lists and β settings as coverage targets. A dash means no BF16 benchmark result is available. The same three-round rules apply with BF16 numerical tolerances. Speedups include internal conversions and use matched cases passing numerical checks at both precisions. Each time is the median of three rounds. The geometric mean uses individual FP32/BF16 time ratios. Total speedup divides the sum of FP32 times by the sum of BF16 times.

References are cuBLAS 13.4, cuDNN 9.20 and PyTorch 2.12.0+cu132. Convolution uses vkdnn static queries and cuDNN v7 queries. Each cuDNN query starts with Tensor Core math enabled and runs the selected algorithm with the math mode returned for that direction. MM, BMM and AddMM matrix gradients use cuBLAS with 24 output samples per case per round. AddMM forward and bias gradients use PyTorch CUDA. Both speedup columns show vkdnn first and the reference library in parentheses. Each compares BF16 with its own FP32 baseline. Reference timings used live submissions for FP32 and CUDA Graph replay for BF16, which can inflate speedups for short operations. Speedups use matching FP32 results from the same GPU.

All planned cases contribute to the denominator. In three-round checks, 239 convolution cases and 26 other cases exceeded the BF16 comparison tolerance. They are excluded from passes and wins. [Benchmark details](BLAS.md#rtx-5090-实测)

### Convolution

| Operator | Planned | Numerical passes | Passed | Faster than reference | Worst ratio | Geometric mean vs FP32 | Total speedup vs FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Convolution forward | 3000 | 2988 | 1751 (58.37%) | 1475 (49.17%) | 8.758× | 1.26× (2.46×) | 2.24× (1.30×) |
| Convolution input gradient (dX) | 3000 | 2974 | 1785 (59.50%) | 1596 (53.20%) | 176.915× | 1.09× (2.13×) | 0.90× (2.85×) |
| Convolution weight gradient (dW) | 3000 | 2799 | 1737 (57.90%) | 1574 (52.47%) | 8.936× | 1.24× (1.96×) | 3.95× (2.34×) |
| **Convolution total** | **9000** | **8761** | **5273 (58.59%)** | **4645 (51.61%)** | **176.915×** | **1.19× (2.18×)** | **1.56× (1.93×)** |
| Shapes passing all three directions (β=0 and β=1) | 1500 | 1380 | 497 (33.13%) | 367 (24.47%) | — | — | — |

### Matrix multiplication

| Operator | Planned | Numerical passes | Passed | Faster than reference | Worst ratio | Geometric mean vs FP32 | Total speedup vs FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| MM | 525 | 525 | 387 (73.71%) | 311 (59.24%) | 3.010× | 2.38× (2.62×) | 2.83× (3.02×) |
| BMM | 525 | 525 | 379 (72.19%) | 330 (62.86%) | 3.358× | 2.43× (3.16×) | 2.19× (4.97×) |
| AddMM | 600 | 600 | 465 (77.50%) | 377 (62.83%) | 8.231× | 2.12× (2.31×) | 2.95× (2.72×) |
| **Matrix multiplication total** | **1650** | **1650** | **1231 (74.61%)** | **1018 (61.70%)** | **8.231×** | **2.30× (2.66×)** | **2.63× (3.44×)** |

### Other operators

| Operator | Planned | Numerical passes | Passed | Faster than reference | Worst ratio | Geometric mean vs FP32 | Total speedup vs FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pooling (cuDNN) | 102 | 102 | 92 (90.20%) | 81 (79.41%) | 1.604× | 1.07× (2.06×) | 1.23× (1.54×) |
| Softmax (cuDNN) | 122 | 122 | 100 (81.97%) | 76 (62.30%) | 1.304× | 1.20× (2.13×) | 1.52× (1.43×) |
| Normalization | 166 | 151 | 139 (83.73%) | 131 (78.92%) | 1.954× | 1.04× (1.08×) | 1.62× (1.52×) |
| Activation | 444 | 438 | 422 (95.05%) | 369 (83.11%) | 1.223× | 1.26× (3.32×) | 1.50× (2.67×) |
| Tensor concatenation | 26 | 26 | 26 (100.00%) | 26 (100.00%) | 0.705× | 2.12× (1.76×) | 3.62× (2.00×) |
| Tensor transforms | 76 | 75 | 67 (88.16%) | 64 (84.21%) | 1.765× | 1.41× (1.38×) | 1.38× (1.25×) |
| Elementwise operations | 42 | 42 | 42 (100.00%) | 40 (95.24%) | 1.084× | 1.36× (2.07×) | 1.55× (1.56×) |
| Reduction operations | 42 | 42 | 31 (73.81%) | 27 (64.29%) | 1.836× | 1.11× (3.95×) | 1.43× (3.91×) |
| Training helpers | 95 | 95 | 79 (83.16%) | 71 (74.74%) | 1.654× | 1.07× (1.12×) | 1.37× (1.04×) |
| Attention | 106 | 106 | 44 (41.51%) | 41 (38.68%) | 12.586× | 0.82× (1.04×) | 0.94× (1.10×) |
| MoE | 113 | 113 | 66 (58.41%) | 65 (57.52%) | 8.446× | 1.14× (1.39×) | 1.07× (1.41×) |
| Embedding | 69 | 69 | 56 (81.16%) | 50 (72.46%) | 1.505× | 0.93× (0.85×) | 0.86× (0.81×) |
| Dropout | 58 | 58 | 54 (93.10%) | 44 (75.86%) | 1.473× | 1.08× (1.07×) | 1.10× (1.13×) |
| Losses | 53 | 49 | 48 (90.57%) | 47 (88.68%) | 1.218× | 1.00× (0.96×) | 0.99× (0.99×) |
| Training utilities | 14 | 14 | 10 (71.43%) | 10 (71.43%) | 1.839× | 1.27× (1.37×) | 1.39× (1.59×) |
| **Other total** | **1528** | **1502** | **1276 (83.51%)** | **1142 (74.74%)** | **12.586×** | **1.14× (1.80×)** | **1.16× (1.46×)** |
