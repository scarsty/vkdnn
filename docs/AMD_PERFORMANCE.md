# AMD RX 7900 XTX 性能统计 / Performance results

[项目首页 / Project overview](../README.md)

## FP32

### 卷积 / Convolution

| 算子<br>Operator | 测试项数<br>Cases | 达标项数<br>Passed | 快于对照<br>Faster than reference | 最慢项倍率<br>Worst ratio |
|---|---:|---:|---:|---:|
| 卷积前向（β=0）<br>Convolution forward (β=0) | 1500 | 1107 (73.8%) | 1032 (68.8%) | 17.288× |
| 卷积输入梯度 dX（β=0）<br>Convolution input gradient (dX, β=0) | 1500 | 1129 (75.3%) | 1063 (70.9%) | 51.524× |
| 卷积权重梯度 dW（β=0）<br>Convolution weight gradient (dW, β=0) | 1500 | 1335 (89.0%) | 1304 (86.9%) | 30.281× |
| **卷积合计<br>Convolution total** | **4500** | **3571 (79.4%)** | **3399 (75.5%)** | **51.524×** |

### 矩阵乘 / Matrix multiplication

| 算子<br>Operator | 测试项数<br>Cases | 达标项数<br>Passed | 快于对照<br>Faster than reference | 最慢项倍率<br>Worst ratio |
|---|---:|---:|---:|---:|
| MM | 525 | 381 (72.6%) | 317 (60.4%) | 1.537× |
| BMM | 525 | 347 (66.1%) | 290 (55.2%) | 1.624× |
| AddMM | 600 | 485 (80.8%) | 417 (69.5%) | 1.510× |
| **矩阵乘合计<br>Matrix multiplication total** | **1650** | **1213 (73.5%)** | **1024 (62.1%)** | **1.624×** |

### 其他算子 / Other operators

| 类别<br>Category | 测试项数<br>Cases | 达标项数<br>Passed | 快于对照<br>Faster than reference | 最慢项倍率<br>Worst ratio |
|---|---:|---:|---:|---:|
| 池化（MIOpen）<br>Pooling (MIOpen) | 102 | 102 (100.0%) | 99 (97.1%) | 1.01× |
| Softmax（MIOpen）<br>Softmax (MIOpen) | 122 | 119 (97.5%) | 118 (96.7%) | 1.01× |
| 归一化<br>Normalization | 166 | 165 (99.4%) | 165 (99.4%) | 1.163× |
| 激活<br>Activation | 444 | 441 (99.3%) | 435 (98.0%) | 1.11× |
| 张量拼接<br>Tensor concatenation | 26 | 26 (100.0%) | 26 (100.0%) | 0.94× |
| 张量变换<br>Tensor transforms | 76 | 76 (100.0%) | 76 (100.0%) | 0.94× |
| 逐元素运算<br>Elementwise operations | 42 | 42 (100.0%) | 42 (100.0%) | 0.86× |
| 统计运算<br>Reduction operations | 42 | 42 (100.0%) | 42 (100.0%) | 0.815× |
| 训练辅助<br>Training helpers | 95 | 95 (100.0%) | 95 (100.0%) | 0.98× |
| 注意力<br>Attention | 106 | 106 (100.0%) | 105 (99.1%) | 1.070× |
| MoE | 113 | 112 (99.1%) | 108 (95.6%) | 1.057× |
| Embedding | 69 | 69 (100.0%) | 69 (100.0%) | 0.850× |
| Dropout | 58 | 56 (96.6%) | 56 (96.6%) | 0.850× |
| 损失<br>Losses | 53 | 53 (100.0%) | 52 (98.1%) | 0.998× |
| 训练工具<br>Training utilities | 14 | 14 (100.0%) | 14 (100.0%) | 0.60× |
| **其他合计<br>Other total** | **1528** | **1518 (99.3%)** | **1502 (98.3%)** | **1.163×** |

池化和 Softmax（含 LogSoftmax）直接对照 MIOpen，其余 1304 项均对照 PyTorch ROCm。

矩阵乘 1,650 项现已由两份 AMD 逐项三轮结果合成。amd-matrix43 的 1,000 项与 matrixAMD31 的 650 项按清单的 ID、N、算子和方向一一对应且无重复。合成明细保存在 amd-matrix-synthesized.csv，达标仍按三轮倍率中位数不超过 1.1× 计算。

Pooling and Softmax (including LogSoftmax) use MIOpen directly. The remaining 1,304 cases use PyTorch ROCm.

AMD 卷积按计划的 4500 项计算比例，4451 项完成三轮。3 项在 vkdnn 选型时执行失败，46 项未完成。这 49 项及 82 项数值未通过的结果均不计入达标或快于对照，最慢倍率只统计数值通过项。详见[失败记录](AMD.md)。

The AMD convolution table uses all 4,500 planned cases as the denominator. Of these, 4,451 completed three rounds. Three failed during vkdnn algorithm selection and 46 were incomplete. These 49 cases and 82 numerical mismatches do not count as passes or wins. The worst ratio uses only numerically verified cases. [Failure details](AMD.md)

两项小张量 Dropout 前向未通过保留比例检查，已计入未达标项。详见 [AMD 性能报告](AMD.md)。

Two small Dropout forward cases failed the retained fraction check and count as failures. See the [AMD performance report](AMD.md).

## BF16

支持 BF16 矩阵乘与批量矩阵乘、卷积三向及多种训练算子，采用 FP32 累加。详见[混合精度训练](CNN_OPERATORS.md)和[矩阵运算说明](BLAS.md)。

BF16 support covers GEMM, batched GEMM, convolution in all three directions and selected training operators with FP32 accumulation. See the [training guide](CNN_OPERATORS.md) and [matrix operations guide](BLAS.md).

调用方准备 BF16 数据。张量和滤波器通过描述符指定存储类型，矩阵乘通过 Ex 接口指定类型，线性投影使用 `vkdnnLinearForwardBFloat16`。FP32 输入保持原精度。

Callers supply BF16 data. Specify storage types through tensor and filter descriptors or the GEMM Ex type arguments. Linear projection uses `vkdnnLinearForwardBFloat16`. FP32 inputs retain their precision.

RX 7900 XTX 在 Windows 上以 PyTorch 2.14.0+rocm10.1.0（HIP 7.16.26385）为 BF16 对照，测试程序通过 PyTorch 调用算子。百分比以计划项数为分母，只有数值通过的项目参与三轮性能判定和最慢倍率统计。缺少匹配的 FP32 计时时，加速比留空。

The BF16 reference on Windows is PyTorch 2.14.0+rocm10.1.0 (HIP 7.16.26385) on the RX 7900 XTX. Percentages use planned counts. Only numerically valid cases contribute to three-round performance results and worst ratios. A dash indicates unavailable data.

卷积有 4,262 项完成计时，其中 467 项超出容差。31420 的 dW 执行失败后出现 Vulkan 设备丢失，共缺少 238 项。其他算子有 1,100 项完成计时，其中 2 项超出容差，另有 163 项测试程序未覆盖、265 项执行失败或不支持。

Convolution produced 4,262 timings with 467 tolerance failures. A dW failure on 31420 followed by Vulkan device loss left 238 cases without timings. Other operators produced 1,100 timings with two tolerance failures. The harness lacked coverage for 163 cases and 265 failed or were unsupported.

### 卷积 / Convolution

| 算子<br>Operator | 计划项数<br>Planned | 数值通过<br>Numerical passes | 达标项数<br>Passed | 快于对照<br>Faster than reference | 最慢项倍率<br>Worst ratio | 相对 FP32 几何平均加速比<br>Geometric mean vs FP32 | 相对 FP32 总耗时加速比<br>Total speedup vs FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 卷积前向（β=0）<br>Convolution forward (β=0) | 1500 | 1421 | 922 (61.47%) | 878 (58.53%) | 36.049× | — | — |
| 卷积输入梯度 dX（β=0）<br>Convolution input gradient (dX, β=0) | 1500 | 1082 | 971 (64.73%) | 953 (63.53%) | 533.141× | — | — |
| 卷积权重梯度 dW（β=0）<br>Convolution weight gradient (dW, β=0) | 1500 | 1292 | 1169 (77.93%) | 1157 (77.13%) | 32.722× | — | — |
| **卷积合计<br>Convolution total** | **4500** | **3795** | **3062 (68.04%)** | **2988 (66.40%)** | **533.141×** | — | — |

### 矩阵乘 / Matrix multiplication

| 算子<br>Operator | 计划项数<br>Planned | 数值通过<br>Numerical passes | 达标项数<br>Passed | 快于对照<br>Faster than reference | 最慢项倍率<br>Worst ratio | 相对 FP32 几何平均加速比<br>Geometric mean vs FP32 | 相对 FP32 总耗时加速比<br>Total speedup vs FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| MM | 525 | 525 | 297 (56.57%) | 291 (55.43%) | 5.224× | — | — |
| BMM | 525 | 525 | 263 (50.10%) | 250 (47.62%) | 6.139× | — | — |
| AddMM | 600 | 600 | 210 (35.00%) | 194 (32.33%) | 10.247× | — | — |
| **矩阵乘合计<br>Matrix multiplication total** | **1650** | **1650** | **770 (46.67%)** | **735 (44.55%)** | **10.247×** | — | — |

### 其他算子 / Other operators

| 算子<br>Operator | 计划项数<br>Planned | 数值通过<br>Numerical passes | 达标项数<br>Passed | 快于对照<br>Faster than reference | 最慢项倍率<br>Worst ratio | 相对 FP32 几何平均加速比<br>Geometric mean vs FP32 | 相对 FP32 总耗时加速比<br>Total speedup vs FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 池化<br>Pooling | 102 | 102 | 85 (83.33%) | 70 (68.63%) | 2.396× | — | — |
| Softmax<br>Softmax | 122 | 122 | 87 (71.31%) | 82 (67.21%) | 2.853× | — | — |
| 归一化<br>Normalization | 166 | 122 | 89 (53.61%) | 86 (51.81%) | 3.328× | — | — |
| 激活<br>Activation | 444 | 384 | 233 (52.48%) | 219 (49.32%) | 5.232× | — | — |
| 张量拼接<br>Tensor concatenation | 26 | 26 | 26 (100.00%) | 26 (100.00%) | 0.268× | — | — |
| 张量变换<br>Tensor transforms | 76 | 0 | 0 (0.00%) | 0 (0.00%) | — | — | — |
| 逐元素运算<br>Elementwise operations | 42 | 21 | 7 (16.67%) | 5 (11.90%) | 2.151× | — | — |
| 统计运算<br>Reduction operations | 42 | 42 | 31 (73.81%) | 30 (71.43%) | 2.694× | — | — |
| 训练辅助<br>Training helpers | 95 | 5 | 5 (5.26%) | 5 (5.26%) | 0.522× | — | — |
| 注意力<br>Attention | 106 | 98 | 53 (50.00%) | 50 (47.17%) | 45.608× | — | — |
| MoE | 113 | 46 | 39 (34.51%) | 38 (33.63%) | 1.785× | — | — |
| Embedding | 69 | 69 | 60 (86.96%) | 60 (86.96%) | 3.864× | — | — |
| Dropout | 58 | 58 | 52 (89.66%) | 52 (89.66%) | 5.132× | — | — |
| 损失<br>Losses | 53 | 0 | 0 (0.00%) | 0 (0.00%) | — | — | — |
| 训练工具<br>Training utilities | 14 | 3 | 2 (14.29%) | 2 (14.29%) | 2.552× | — | — |
| **其他合计<br>Other total** | **1528** | **1098** | **769 (50.33%)** | **725 (47.45%)** | **45.608×** | — | — |
