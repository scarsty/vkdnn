# AMD MIOpen 与 Vulkan 优化研究

## 范围与验收标准

AMD 对照使用 RX 7900 XTX、ROCm 10.1、MIOpen 3.6.1，要求相同的 FP32 形状、批量、布局和计算方向。验收标准为 `vkdnn <= 1.1 * MIOpen`。

本地参考源码包括 ROCm 文档、Composable Kernel 和 MIOpen。MIOpen 为 MIT 许可证。AMD 的 HIP 汇编不能直接移植到 Vulkan SPIR-V，可借鉴的是分块尺寸、步幅感知加载、布局约束和选型规则。

## 研究目标与达标门槛

研究持续到当前 100 项卷积清单在同一常驻进程、同一 Release、同一 RX 7900 XTX 上完成双轮批量复测，并满足每一个前向、输入梯度和权重梯度形状都不超过 MIOpen 的 1.10 倍。不得用中位数、平均值或总和掩盖单项超线。重点形状 21236、21384、21841 必须先通过数值检查，所有 GPU 改动启用 Vulkan validation layers。

阶段性门槛是前向、dX、dW 的每个项目逐项 ratio 都降至 1.10 或更低，同时保持已有达标项不掉线。任何候选必须在至少两轮单进程批量测试中逐项提速或保持正确性，且 100 项数值检查全部通过，才允许正式接入。

## MIOpen 选型与缓存

MIOpen 3.6.1 会把 Find 结果保存到数据库，键包含空间尺寸、通道数、批量、卷积核、步幅、填充、布局、数据类型和计算方向。记录包括候选耗时、工作空间和最终 solver。

| 方向 | 记录数 | Winograd 最优 | GEMM 最优 | Direct 最优 |
| --- | ---: | ---: | ---: | ---: |
| 前向 | 1306 | 1036（79.3%） | 270（20.7%） | 少量 |
| 输入梯度 | 1294 | 964（74.5%） | 309（23.9%） | 21（1.6%） |
| 权重梯度 | 1300 | 806（62.0%） | 399（30.7%） | 95（7.3%） |

全局 AMD 算法黑名单已关闭，vkdnn 保留适用候选并自动选择。

## 可借鉴的实现

- MIOpen Winograd solver 展示了不同变换粒度的选择方法。
- stride2 solver 展示了对齐分块和适用条件检查。
- implicit-GEMM solver 使用 `M=K`、`N=N*OH*OW`、`Kgemm=C*R*S` 的映射。
- Composable Kernel 的加载器显式处理输入、权重、输出和滤波器步幅。
- Direct solver 提供小规模和边界形状的安全回退。

## Vulkan 实现约束

1. 分块参数必须由 M、N、K 和设备限制共同决定。
2. 加载器必须显式处理 stride、padding、尾部和布局。
3. 选择内核前检查 workgroup、共享内存、存储范围和下标宽度。
4. 不假定 HIP 的 wave size 等于 Vulkan subgroup size。
5. 新路由必须先通过数值校验，再按 1.1 倍 MIOpen 规则验收。

## 当前攻关目标

| 优先级 | 形状 | 当前情况 | 目标 |
| --- | --- | --- | --- |
| 1 | 21236、21384、21841 | 旧结果分别约 1.22、1.40、1.77 倍 | 全部不超过 1.1 倍 |
| 2 | 56×56、C128、K256、5×5 stride2 | 约为 MIOpen 的 11 倍 | 先降到 2 倍以内，再达到 1.1 倍 |
| 3 | 对应输入梯度 | 约为 MIOpen 的 4 倍 | 不超过 1.1 倍 |
| 4 | 5×5 stride1 前向和输入梯度 | 合成形状约 13 至 16 倍 | 先覆盖网络常见形状 |
| 5 | 分组 3×3 前向和输入梯度 | 约 2.8 倍 | 不超过 1.1 倍 |

## 2026-12-19 实测与修复

最新 DLL 已在 RX 7900 XTX 上复测三个形状。发现 3×3 stride2 的某些候选会因计时优势被选中，但不适用于矩形布局。公开前向查询现在优先使用已验证正确的 implicit-precomputed 路由，三项均通过数值校验：

- 21236：`check 0/230000 maxerr 0`
- 21384：`check 0/300472 maxerr 0`
- 21841：`check 0/13872 maxerr 0`

自动选型数值复核已做成 CMake 选项 `VKDNN_VERIFY_AUTOTUNE`，默认关闭。AMD 与 NVIDIA 统一只按性能选型，不因数值复核限制候选。已确认存在布局错误的 3×3 stride2 路由仍通过形状约束保护，避免选择已知错误内核。

### 2026-12-20 实际验证

本轮只收紧 AMD 自动查找中的 3×3 stride=2 前向候选：仅在单组、FP32、无 dilation 且 `C/K >= 16`、批量输出空间至少 256 个元素时加入 precomputed 候选 20；NVIDIA 路由未改动。Release（clang-cl/Ninja）在 RX 7900 XTX 上启用 `VK_LAYER_KHRONOS_validation` 实测，`convolution_query_test`、`convolution_test`、`cnn_backward_test`、`gemm_test` 通过，日志保存在 `local-rerun-20261219/amd-stride3x3-release-batch100-20261220.log`。现有 `cnn_forward_test` 仍在 AMD 上于既有第 168 行断言失败，故本轮不宣称整套回归通过；未观察到 validation 报错。性能基准为单进程、多 case、10 warmup/51 samples×5 calls，结果同日志，未包含 MIOpen 对照，不能据此宣称达标。

### 2026-12-20 batch100 真实对照

将 `build/release-amd-ninja/vkdnn.dll` 复制到 `C:\project\experiments\amd862\local-rerun-20261219\vkdnn.dll`，用现有 `batch100_main.cpp`、`conv63/dx63/dw63` 重新编译 `batch100_iter2.exe`，并在单进程中完成 100 项（`BATCH_COMPLETE tasks=100`）。命令使用 VS 18 `vcvars64.bat`、`cl /O2 /EHsc /std:c++17 /MT`，链接当前 `build\release-amd-ninja\vkdnn.lib`；运行时启用 `VK_LAYER_KHRONOS_validation`。日志：`C:\project\experiments\amd862\local-rerun-20261219\batch100_iter2.log`。

按每项全部时间行的中位数解析（每项通常 90 个样本，21841 为 30 个），基线与 iter2 都是同一 harness 格式、同一 100 项 CSV、同一 Vulkan/MIOpen DLL 机制；但 baseline 使用 `local-rerun-20261219/vkdnn.dll`（2026-12-19 22:39:51），iter2 使用当前 Release DLL（2026-12-20 02:04:56 前复制）。完整 100 项结果：baseline fwd 34 项/达标 9/快于 9/median 2.5713/mean 3.5367，dx 33/16/12/1.1169/1.2927，dw 33/32/31/0.3555/0.4200；iter2 fwd 34/9/9/2.4976/3.5663，dx 33/14/10/1.2163/1.3302，dw 33/33/32/0.3185/0.3247。合计 baseline 100/57/52/0.9681/1.7676，iter2 100/56/51/0.9627/1.7587。报告此前只有 34 个，是把有 34 个方向配对 ID 误当成项目总数；真实 harness 通过 `BATCH_COMPLETE tasks=100`，方向分布为 fwd 34、dx 33、dw 33。按完整 100 项判断，iter2 仅 dw 改善，fwd mean 变差、dx 变差，达标数下降 57→56，故已回退候选 20，源码恢复无该 AMD-only 改动。完整 iter2 原始日志仍保留在 `C:\project\experiments\amd862\local-rerun-20261219\batch100_iter2.log`，本仓库不纳入该外部 harness 目录。


详见 [candidate23-selector-noise-report.md](../candidate23-selector-noise-report.md)。单进程显式 dX 候选探针确认 21236、21384、21841 均应保留 public algo 100，未加入形状硬编码。

### candidate15 形状分档候选

在单进程 validation 批量探针中，AMD、单组、3×3 stride=2 前向的 min(C,K)≥16 形状优先 candidate15，较小通道块保留 candidate23。21 个单组形状两轮均通过与 candidate23 的逐元素比较，最大误差为 0。两轮 Vulkan warm 窗口总和由 candidate23 的 10087.1/10094.8 µs 降至分档候选的 3660.1/3665.9 µs。该改动已完成 Release 构建和 validation 正确性验证，仍需 MIOpen 10.1 可用环境下的完整 batch100 双轮对照才能更新达标数。
