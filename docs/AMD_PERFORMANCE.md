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
| 三向均达标的形状（β=0）<br>Shapes passing all three directions (β=0) | 1500 | 998 (66.5%) | 916 (61.1%) | 51.524× |

### 矩阵乘 / Matrix multiplication

| 算子<br>Operator | 测试项数<br>Cases | 达标项数<br>Passed | 快于对照<br>Faster than reference | 最慢项倍率<br>Worst ratio |
|---|---:|---:|---:|---:|
| MM | 525 | 350 (66.7%) | 304 (57.9%) | 4.816× |
| BMM | 525 | 303 (57.7%) | 267 (50.9%) | 12.124× |
| AddMM | 600 | 474 (79.0%) | 417 (69.5%) | 1.906× |
| **矩阵乘合计<br>Matrix multiplication total** | **1650** | **1127 (68.3%)** | **988 (59.9%)** | **12.124×** |

### 其他算子 / Other operators

| 类别<br>Category | 测试项数<br>Cases | 达标项数<br>Passed | 快于对照<br>Faster than reference | 最慢项倍率<br>Worst ratio |
|---|---:|---:|---:|---:|
| 池化（MIOpen）<br>Pooling (MIOpen) | 102 | 102 (100.0%) | 99 (97.1%) | 1.01× |
| Softmax（MIOpen）<br>Softmax (MIOpen) | 122 | 119 (97.5%) | 118 (96.7%) | 1.01× |
| 归一化<br>Normalization | 166 | 164 (98.8%) | 164 (98.8%) | 3.914× |
| 激活<br>Activation | 444 | 441 (99.3%) | 435 (98.0%) | 1.11× |
| 张量拼接<br>Tensor concatenation | 26 | 26 (100.0%) | 26 (100.0%) | 0.94× |
| 张量变换<br>Tensor transforms | 76 | 76 (100.0%) | 76 (100.0%) | 0.94× |
| 逐元素运算<br>Elementwise operations | 42 | 42 (100.0%) | 42 (100.0%) | 0.86× |
| 统计运算<br>Reduction operations | 42 | 40 (95.2%) | 40 (95.2%) | 1.58× |
| 训练辅助<br>Training helpers | 95 | 95 (100.0%) | 95 (100.0%) | 0.98× |
| 注意力<br>Attention | 106 | 84 (79.2%) | 82 (77.4%) | 5.529× |
| MoE | 113 | 109 (96.5%) | 107 (94.7%) | 1.445× |
| Embedding | 69 | 69 (100.0%) | 69 (100.0%) | 0.850× |
| Dropout | 58 | 56 (96.6%) | 56 (96.6%) | 0.850× |
| 损失<br>Losses | 53 | 52 (98.1%) | 51 (96.2%) | 1.829× |
| 训练工具<br>Training utilities | 14 | 14 (100.0%) | 14 (100.0%) | 0.60× |
| **其他合计<br>Other total** | **1528** | **1489 (97.4%)** | **1474 (96.5%)** | **5.529×** |

池化和 Softmax（含 LogSoftmax）直接对照 MIOpen，其余 1304 项均对照 PyTorch ROCm。

Pooling and Softmax (including LogSoftmax) use MIOpen directly. The remaining 1,304 cases use PyTorch ROCm.

AMD 卷积按计划的 4500 项计算比例，4451 项完成三轮。3 项在 vkdnn 选型时执行失败，46 项未完成。这 49 项及 82 项数值未通过的结果均不计入达标或快于对照，最慢倍率只统计数值通过项。详见[失败记录](AMD.md)。

The AMD convolution table uses all 4,500 planned cases as the denominator. Of these, 4,451 completed three rounds. Three failed during vkdnn algorithm selection and 46 were incomplete. These 49 cases and 82 numerical mismatches do not count as passes or wins. The worst ratio uses only numerically verified cases. [Failure details](AMD.md)

新增网络算子中，注意力有 22 项未达标。两项小张量 Dropout 前向未通过保留比例检查，已计入未达标项。详见 [AMD 性能报告](AMD.md)。

Among the added network cases, 22 attention cases missed the target. Two small Dropout forward cases failed the retained fraction check and count as failures. See the [AMD performance report](AMD.md).

## BF16

支持 BF16 矩阵乘与批量矩阵乘、卷积三向及多种训练算子，采用 FP32 累加。详见[混合精度训练](CNN_OPERATORS.md)和[矩阵运算说明](BLAS.md)。

BF16 support covers GEMM, batched GEMM, convolution in all three directions and selected training operators with FP32 accumulation. See the [training guide](CNN_OPERATORS.md) and [matrix operations guide](BLAS.md).

调用方准备 BF16 数据。张量和滤波器通过描述符指定存储类型，矩阵乘通过 Ex 接口指定类型，线性投影使用 `vkdnnLinearForwardBFloat16`。FP32 输入保持原精度。

Callers supply BF16 data. Specify storage types through tensor and filter descriptors or the GEMM Ex type arguments. Linear projection uses `vkdnnLinearForwardBFloat16`. FP32 inputs retain their precision.

下表沿用 FP32 清单和 β 设置，计划项数表示目标覆盖范围。“—”表示尚无 BF16 性能实测结果。达标和快于对照沿用三轮规则，数值检查采用 BF16 容差。加速比仅统计两种精度均通过数值校验的配对项，计入接口内部转换时间。每项取三轮耗时中位数。几何平均加速比取各项 FP32 耗时与 BF16 耗时之比的几何平均，总耗时加速比用各项 FP32 耗时之和除以对应的 BF16 耗时之和。

The tables use the FP32 case lists and β settings as coverage targets. A dash means no BF16 benchmark result is available. The same three-round rules apply with BF16 numerical tolerances. Speedups include internal conversions and use matched cases passing numerical checks at both precisions. Each time is the median of three rounds. The geometric mean uses individual FP32/BF16 time ratios. Total speedup divides the sum of FP32 times by the sum of BF16 times.

计划对照 rocBLAS / MIOpen / PyTorch ROCm 的 BF16 实现。

Planned BF16 references are rocBLAS / MIOpen / PyTorch ROCm.

### 卷积 / Convolution

| 算子<br>Operator | 计划项数<br>Planned | 数值通过<br>Numerical passes | 达标项数<br>Passed | 快于对照<br>Faster than reference | 最慢项倍率<br>Worst ratio | 相对 FP32 几何平均加速比<br>Geometric mean vs FP32 | 相对 FP32 总耗时加速比<br>Total speedup vs FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 卷积前向（β=0）<br>Convolution forward (β=0) | 1500 | — | — | — | — | — | — |
| 卷积输入梯度 dX（β=0）<br>Convolution input gradient (dX, β=0) | 1500 | — | — | — | — | — | — |
| 卷积权重梯度 dW（β=0）<br>Convolution weight gradient (dW, β=0) | 1500 | — | — | — | — | — | — |
| **卷积合计<br>Convolution total** | **4500** | — | — | — | — | — | — |
| 三向均达标的形状（β=0）<br>Shapes passing all three directions (β=0) | 1500 | — | — | — | — | — | — |

### 矩阵乘 / Matrix multiplication

| 算子<br>Operator | 计划项数<br>Planned | 数值通过<br>Numerical passes | 达标项数<br>Passed | 快于对照<br>Faster than reference | 最慢项倍率<br>Worst ratio | 相对 FP32 几何平均加速比<br>Geometric mean vs FP32 | 相对 FP32 总耗时加速比<br>Total speedup vs FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| MM | 525 | — | — | — | — | — | — |
| BMM | 525 | — | — | — | — | — | — |
| AddMM | 600 | — | — | — | — | — | — |
| **矩阵乘合计<br>Matrix multiplication total** | **1650** | — | — | — | — | — | — |

### 其他算子 / Other operators

| 算子<br>Operator | 计划项数<br>Planned | 数值通过<br>Numerical passes | 达标项数<br>Passed | 快于对照<br>Faster than reference | 最慢项倍率<br>Worst ratio | 相对 FP32 几何平均加速比<br>Geometric mean vs FP32 | 相对 FP32 总耗时加速比<br>Total speedup vs FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 池化（MIOpen）<br>Pooling (MIOpen) | 102 | — | — | — | — | — | — |
| Softmax（MIOpen）<br>Softmax (MIOpen) | 122 | — | — | — | — | — | — |
| 归一化<br>Normalization | 166 | — | — | — | — | — | — |
| 激活<br>Activation | 444 | — | — | — | — | — | — |
| 张量拼接<br>Tensor concatenation | 26 | — | — | — | — | — | — |
| 张量变换<br>Tensor transforms | 76 | — | — | — | — | — | — |
| 逐元素运算<br>Elementwise operations | 42 | — | — | — | — | — | — |
| 统计运算<br>Reduction operations | 42 | — | — | — | — | — | — |
| 训练辅助<br>Training helpers | 95 | — | — | — | — | — | — |
| 注意力<br>Attention | 106 | — | — | — | — | — | — |
| MoE | 113 | — | — | — | — | — | — |
| Embedding | 69 | — | — | — | — | — | — |
| Dropout | 58 | — | — | — | — | — | — |
| 损失<br>Losses | 53 | — | — | — | — | — | — |
| 训练工具<br>Training utilities | 14 | — | — | — | — | — | — |
| **其他合计<br>Other total** | **1528** | — | — | — | — | — | — |
