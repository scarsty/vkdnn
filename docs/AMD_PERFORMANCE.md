# AMD RX 7900 XTX 性能统计 / Performance results

[项目首页 / Project overview](../README.md)

## FP32

### 卷积 / Convolution

| 算子<br>Operator | 测试项数<br>Cases | 达标项数<br>Passed | 快于对照<br>Faster than reference | 最慢项倍率<br>Worst ratio |
|---|---:|---:|---:|---:|
| 卷积前向（β=0）<br>Convolution forward (β=0) | 1485 | 1107 (74.5%) | 1032 (69.5%) | 26.589× |
| 卷积输入梯度 dX（β=0）<br>Convolution input gradient (dX, β=0) | 1483 | 1129 (76.1%) | 1063 (71.7%) | 235.534× |
| 卷积权重梯度 dW（β=0）<br>Convolution weight gradient (dW, β=0) | 1483 | 1338 (90.2%) | 1306 (88.1%) | 2.677× |
| **卷积合计<br>Convolution total** | **4451** | **3574 (80.3%)** | **3401 (76.4%)** | **235.534×** |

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


AMD 卷积有效分母为 4451 项。49 项执行失败或未完成，82 项数值未通过。三轮中位倍率超过 10× 的项目有 386 项（前向 77、dX 224、dW 85），超过 2× 的项目有 1171 项（前向 410、dX 480、dW 281）。详见[失败记录](AMD.md)。

The AMD convolution denominator is 4,451 valid cases. 49 cases failed or were incomplete, and 82 cases failed numerical validation. 386 cases have a three-round median ratio above 10x (77 forward, 224 dX, and 85 dW), and 1,171 are above 2x (410 forward, 480 dX, and 281 dW). [Failure details](AMD.md)

两项小张量 Dropout 前向未通过保留比例检查，已计入未达标项。详见 [AMD 性能报告](AMD.md)。

Two small Dropout forward cases failed the retained fraction check and count as failures. See the [AMD performance report](AMD.md).

## BF16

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
