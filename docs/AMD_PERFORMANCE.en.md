# AMD RX 7900 XTX performance results

[简体中文](AMD_PERFORMANCE.md) · [Project overview](../README.en.md)

## FP32

### Convolution

| Operator | Cases | Passed | Faster than reference | Worst ratio |
|---|---:|---:|---:|---:|
| Convolution forward (β=0) | 1500 | 1107 (73.8%) | 1032 (68.8%) | 17.288× |
| Convolution input gradient (dX, β=0) | 1500 | 1129 (75.3%) | 1063 (70.9%) | 51.524× |
| Convolution weight gradient (dW, β=0) | 1500 | 1335 (89.0%) | 1304 (86.9%) | 30.281× |
| **Convolution total** | **4500** | **3571 (79.4%)** | **3399 (75.5%)** | **51.524×** |
| Shapes passing all three directions (β=0) | 1500 | 998 (66.5%) | 916 (61.1%) | 51.524× |

### Matrix multiplication

| Operator | Cases | Passed | Faster than reference | Worst ratio |
|---|---:|---:|---:|---:|
| MM | 525 | 350 (66.7%) | 304 (57.9%) | 4.816× |
| BMM | 525 | 303 (57.7%) | 267 (50.9%) | 12.124× |
| AddMM | 600 | 474 (79.0%) | 417 (69.5%) | 1.906× |
| **Matrix multiplication total** | **1650** | **1127 (68.3%)** | **988 (59.9%)** | **12.124×** |

### Other operators

| Category | Cases | Passed | Faster than reference | Worst ratio |
|---|---:|---:|---:|---:|
| Pooling (MIOpen) | 102 | 102 (100.0%) | 99 (97.1%) | 1.01× |
| Softmax (MIOpen) | 122 | 119 (97.5%) | 118 (96.7%) | 1.01× |
| Normalization | 166 | 164 (98.8%) | 164 (98.8%) | 3.914× |
| Activation | 444 | 441 (99.3%) | 435 (98.0%) | 1.11× |
| Tensor concatenation | 26 | 26 (100.0%) | 26 (100.0%) | 0.94× |
| Tensor transforms | 76 | 76 (100.0%) | 76 (100.0%) | 0.94× |
| Elementwise operations | 42 | 42 (100.0%) | 42 (100.0%) | 0.86× |
| Reduction operations | 42 | 40 (95.2%) | 40 (95.2%) | 1.58× |
| Training helpers | 95 | 95 (100.0%) | 95 (100.0%) | 0.98× |
| Attention | 106 | 84 (79.2%) | 82 (77.4%) | 5.529× |
| MoE | 113 | 109 (96.5%) | 107 (94.7%) | 1.445× |
| Embedding | 69 | 69 (100.0%) | 69 (100.0%) | 0.850× |
| Dropout | 58 | 56 (96.6%) | 56 (96.6%) | 0.850× |
| Losses | 53 | 52 (98.1%) | 51 (96.2%) | 1.829× |
| Training utilities | 14 | 14 (100.0%) | 14 (100.0%) | 0.60× |
| **Other total** | **1528** | **1489 (97.4%)** | **1474 (96.5%)** | **5.529×** |

Pooling and Softmax (including LogSoftmax) use MIOpen directly. The remaining 1,304 cases use PyTorch ROCm.

The AMD convolution table uses all 4,500 planned cases as the denominator. Of these, 4,451 completed three rounds. Three failed during vkdnn algorithm selection and 46 were incomplete. These 49 cases and 82 numerical mismatches do not count as passes or wins. The worst ratio uses only numerically verified cases. [Failure details](AMD.md)

Among the added network cases, 22 attention cases missed the target. Two small Dropout forward cases failed the retained fraction check and count as failures. See the [AMD performance report](AMD.md).

## BF16

BF16 support covers GEMM, batched GEMM, convolution in all three directions and selected training operators with FP32 accumulation. See the [training guide](CNN_OPERATORS.md) and [matrix operations guide](BLAS.md).

Callers supply BF16 data. Specify storage types through tensor and filter descriptors or the GEMM Ex type arguments. Linear projection uses `vkdnnLinearForwardBFloat16`. FP32 inputs retain their precision.

The tables use the FP32 case lists and β settings as coverage targets. A dash means no BF16 benchmark result is available. The same three-round rules apply with BF16 numerical tolerances. Speedups include internal conversions and use matched cases passing numerical checks at both precisions. Each time is the median of three rounds. The geometric mean uses individual FP32/BF16 time ratios. Total speedup divides the sum of FP32 times by the sum of BF16 times.

Planned BF16 references are rocBLAS / MIOpen / PyTorch ROCm.

### Convolution

| Operator | Planned | Numerical passes | Passed | Faster than reference | Worst ratio | Geometric mean vs FP32 | Total speedup vs FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Convolution forward (β=0) | 1500 | — | — | — | — | — | — |
| Convolution input gradient (dX, β=0) | 1500 | — | — | — | — | — | — |
| Convolution weight gradient (dW, β=0) | 1500 | — | — | — | — | — | — |
| **Convolution total** | **4500** | — | — | — | — | — | — |
| Shapes passing all three directions (β=0) | 1500 | — | — | — | — | — | — |

### Matrix multiplication

| Operator | Planned | Numerical passes | Passed | Faster than reference | Worst ratio | Geometric mean vs FP32 | Total speedup vs FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| MM | 525 | — | — | — | — | — | — |
| BMM | 525 | — | — | — | — | — | — |
| AddMM | 600 | — | — | — | — | — | — |
| **Matrix multiplication total** | **1650** | — | — | — | — | — | — |

### Other operators

| Operator | Planned | Numerical passes | Passed | Faster than reference | Worst ratio | Geometric mean vs FP32 | Total speedup vs FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pooling (MIOpen) | 102 | — | — | — | — | — | — |
| Softmax (MIOpen) | 122 | — | — | — | — | — | — |
| Normalization | 166 | — | — | — | — | — | — |
| Activation | 444 | — | — | — | — | — | — |
| Tensor concatenation | 26 | — | — | — | — | — | — |
| Tensor transforms | 76 | — | — | — | — | — | — |
| Elementwise operations | 42 | — | — | — | — | — | — |
| Reduction operations | 42 | — | — | — | — | — | — |
| Training helpers | 95 | — | — | — | — | — | — |
| Attention | 106 | — | — | — | — | — | — |
| MoE | 113 | — | — | — | — | — | — |
| Embedding | 69 | — | — | — | — | — | — |
| Dropout | 58 | — | — | — | — | — | — |
| Losses | 53 | — | — | — | — | — | — |
| Training utilities | 14 | — | — | — | — | — | — |
| **Other total** | **1528** | — | — | — | — | — | — |
