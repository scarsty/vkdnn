# Cooperative Matrix 与卷积攻关记录

## 当前设备与工具链

RTX 5090 的 Vulkan 设备报告包含以下能力

- `VK_KHR_cooperative_matrix`
- `VK_NV_cooperative_matrix`
- `VK_NV_cooperative_matrix2`
- `VK_KHR_pipeline_executable_properties`
- `VK_EXT_subgroup_size_control`

设备的 subgroup 固定为 32。`cooperativeMatrix` feature 为开启状态，计算阶段支持 cooperative matrix。

Vulkan SDK 1.4.363.1 自带的 DXC 可以把 FP32 cooperative matrix 代码编译为 SPIR-V 1.6。16×16×16 的探针已经生成以下指令

- `OpTypeCooperativeMatrixKHR`
- `OpCooperativeMatrixLoadKHR`
- `OpCooperativeMatrixMulAddKHR`
- `OpCooperativeMatrixStoreKHR`

这说明 Vulkan 路线具备尝试矩阵指令的编译基础，不需要 CUDA 工具链。实际内核仍需确认设备支持的矩阵形状、输入类型和累加类型，并通过 Vulkan feature 查询完成运行时筛选。

进一步通过 `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR` 查询了 RTX 5090 的实际矩阵规格。设备提供 16×16×16 的 FP16 矩阵，以及 FP16 输入、FP32 累加的规格。没有发现 A、B 均为 FP32 且结果为 FP32 的 subgroup 规格。当前项目暂不采用 FP16，因此 cooperative matrix 暂时不能直接解决 FP32 卷积的算力瓶颈。它仍可作为未来低精度路径，或者在允许 TF32/FP16 时重新评估。

## 重点形状的路由缺口

20251 的形状为 N=8、输入 31×97、27→91、3×3、stride=2，输出空间为 16×49，面积为 784。

当前 `convolution_stride_forward_panel.comp` 使用 64 个空间位置作为一个面板，正式路由要求输出面积是 64 的整数倍。20251 因此不会进入该面板路径，自动选型只剩隐式 GEMM 和 DIRECT。两者都正确，但都没有覆盖奇数宽度尾部。

这个问题属于算法族缺口，继续改变同一内核的线程数或面板大小不能解决。后续应单独设计主体与尾部的隐式 GEMM 路径

1. 主体区域按完整 64 位置面板计算。
2. 尾部区域使用边界安全的短面板，或者单独启动尾部 kernel。
3. 只有在尾部工作量足够小时才采用该分拆，避免额外 dispatch 抵消收益。

已先完成一个功能性验证版本。面板内核现在可以安全处理空间、输入通道和输出通道尾部，20251 已能进入该候选路径，卷积功能测试通过。实测选型时间约为 26.6 μs，历史版本约为 26.9 μs，cuDNN 约为 20.2 μs。这个版本解决了覆盖问题，尚未解决性能差距，因此后续重点转向权重复用和矩阵布局。

## 1×1 输入梯度的设计方向

1×1 dX 的矩阵关系为

```text
dX[N,C,S] = W[K,C]ᵀ × dY[N,K,S]
```

现有路径仍按原始 `K×C` 权重布局读取。下一版应评估以下两条路径

- 将权重预打包为适合 `C×K` 读取的块布局，并按权重版本缓存
- 以 cooperative matrix 计算 `C×S` 输出块，使空间维度读取连续，并让一个工作组复用权重块

预打包成本必须计入首次调用和训练场景的摊销成本。只有在权重被重复使用足够多次时才启用缓存。

21569 的形状为 N=5、9×95、160→256、1×1。自动选型仍以 gather 为主，实测约 32.7 μs。现有 point-panel 虽然有输入梯度分支，但其共享内存需求是

```text
K × (64 + 16) × sizeof(float)
```

该形状需要约 80 KiB，超过 RTX 5090 当前计算工作组的共享内存上限，因此运行时明确拒绝 point-panel。问题不是选型缓存漏选，而是 point-panel 的归约维度没有分块。

下一版应把归约维度切成 64 或 128 的块，让一个空间面板分多次累加，或者使用转置权重的专用 GEMM。前者改动较小，后者更接近 cuDNN 的数据流。两者都要把额外合并和权重读取成本计入基准。

已实现单次 dispatch 的 128 项归约分块。它消除了多次提交，21569 的 point-panel 从双 dispatch 约 48 μs 降到约 44.4 μs，但仍慢于 gather 的约 32.3 μs，因此自动选型继续保留 gather。该路径已经通过 21569 的数值检查和卷积功能测试，作为大归约形状的可用后备路径保留。

## 下一阶段验收条件

- 重点形状的稳定中位数低于 cuDNN，目标为至少快 5%。
- 重点形状的 20 个邻近规格没有超过 cuDNN 10%。
- 数值检查全部通过。
- 首次调用、重复调用和训练权重更新分别测量。
- 运行时不支持 cooperative matrix 时自动回退到现有路径。

在完成 pipeline executable properties 查询和设备矩阵规格查询前，不继续进行普通 SIMT 内核的参数微调。
