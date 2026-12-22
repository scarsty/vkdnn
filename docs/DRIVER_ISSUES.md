# 疑似硬件驱动相关问题

## Windows RTX 5090 长进程中部分 FP32 GEMM 耗时突增

2026-12-15，暂缓专项。已确认一个算子族，即单批 FP32 GEMM 内部的 Split-K 计算。NN、TN 及多条分块路径均观察到。批量矩阵乘法和平均池化反向有过耗时波动，缺少同管线替换证据，未归入同一问题。尚未确定驱动或硬件故障。

### 触发范围和计时

Windows 11，RTX 5090。同一进程按固定次序执行 595 个测试条目，每项预热 12 次，丢弃首窗，每窗 8 次，取 15 窗 GPU 时间中位数。超过历史同项 Vulkan 时间的 1.8 倍即触发。分配、上传、下载均在计时外。首轮成绩保留，末尾回放单列。与 cuBLAS 的 1.10 倍性能目标分开统计。

使用相同实验程序和 DLL，关闭窗口之间的硬件监控。下表仅列不替换管线的两轮。每轮 595 项，单位为次数及相对历史耗时倍数。

| 驱动 | 正序触发 | 正序最大 | 逆序触发 | 逆序最大 |
|---|---:|---:|---:|---:|
| 617.42 | 18 | 12.18× | 23 | 15.97× |
| 621.47，更新并重启 | 21 | 13.95× | 24 | 17.99× |

621.47 的 NN 68×83×53202 历史时间 30.256 μs，正序 33.176 μs，逆序 544.344 μs。TN 11×13×4097 也从 5.188 升至 10.060 μs。小输出矩阵同样可能触发。两轮触发项的 135 次末尾回放有 3 次仍超阈值。不同轮次的触发数量会变化，不据此比较驱动版本优劣。

### 管线替换实验

617.42 上保持输入、地址、分块、SPIR-V 及专用化常量不变。对 48 个进入分阶段实验的触发项，只换合并管线后 44 个仍慢，只换计算管线后 0 个仍慢。交换测试次序的子集含 21 个触发项，连同回放 84 次全输出逐位一致。621.47 上同一诊断程序正序触发 8 次，首次只换合并管线后仍有 8 个慢项，只换计算管线后均恢复，切回原实例又均变慢。该诊断程序的逆序和另一轮交换次序实验没有触发。

两个备用实例长时间交替使用时曾同时降速。621.47 上仅对相关计算管线设置 VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT，正序和逆序仍触发 23 和 21 次。未引入自动轮换、重建、等待或重试。正常性能验收继续记录首测和复测，避免把间歇慢项固化为形状规则。

### 同算法 CUDA 对照

独立实验用 CUDA 13.2 改写 32×32、64×32、32×128 分块及合并核，沿用分段数、K16/K32 边界、每线程 4×4 累加和奇偶分离。覆盖 595 个条目中的 269 个，其余 326 个由 cuBLAS 维持混合负载。按正序、逆序、正序各运行一次，使用 CUDA Graph 事件计时。三轮改写核各抽查 24 个位置对照 CPU 双精度，均通过。其余 cuBLAS 条目每轮有 6 项抽查超差，未计入改写核的结果。

269 项中，各自三轮最大耗时除以中位数的最大值为 1.1653 以内。NN 68×83×53202 分别为 28.216、28.160、28.164 μs。另选该项、TN 45×80×19253 和 NN 144×110×21288，固定输入各连续 600 轮，每项最大值与中位数之比均低于 1.11。该对照未复现多倍降速。两种后端的提交、编译和指令生成不同，无法由此确定 Vulkan 驱动内部原因。

如实际训练出现持续影响，再采集每条管线累计调用次数、GPU 调度事件、编译行为和驱动版本。优先用未使用过的同代码实例与原实例进行交替对照。

### Vulkan SDK 1.4.363.1 更新后复验

2026-12-15，驱动仍为 621.47。重启开发环境后，VULKAN_SDK 与 glslc 都指向 1.4.363.1。与上一轮同源构建相比，436 个 SPIR-V 生成文件逐字节一致。沿用原探针（SHA-256 前缀 381f9216d3a7），加载新版 SDK 构建的 DLL（1a9c27617276）。本次 DLL 还包含后续算子改动，不能将触发次数差异归因于 SDK。阈值仍为历史同项耗时的 1.8 倍。

|顺序|首测条目|触发|最慢相对历史|最大异常条目|回放仍超阈值|
|---|---:|---:|---:|---|---:|
|正序|595|17|13.97×|NN 104×157×115021|3/51|
|逆序|595|25|16.55×|NN 68×83×53202|2/75|

两轮数值抽查均通过。升级 SDK 后仍可复现，暂缓专项。以上倍数仅比较历史 Vulkan 耗时，不能用作相对 cuBLAS 的速度比。

### 长程触发率汇总与暂缓决定

2026-12-15，确认暂时搁置此专项。正常性能验收继续保留首测和回放记录，不引入自动管线轮换或重试。若实际训练中固定形状反复出现持续降速，再恢复排查。

仅汇总未替换管线的三组正逆序首测。每轮 595 个条目，耗时超过同项历史 Vulkan 值的 1.8 倍计为一次触发。

|环境|正序触发|逆序触发|合计|触发率|
|---|---:|---:|---:|---:|
|驱动 617.42|18|23|41/1190|3.45%|
|驱动 621.47|21|24|45/1190|3.78%|
|驱动 621.47，SDK 1.4.363.1|17|25|42/1190|3.53%|
|合计|56|72|128/3570|3.59%|

新版 SDK 两轮中，42 次首测触发各回放三次，仍超阈值 5/126（3.97%）。回放只覆盖首测异常的条目，单独统计。各轮重复使用同一组测试，3.59% 描述长程混合测试中的条目触发率，不能据此推算实际训练中每次 GEMM 调用的异常概率。

<a id="study50-timing"></a>
## 大批量回放中的计时异常

2026-12-16，RTX 5090，交付版 `2457f7732437`。下表列出 [453 个方向复验](NOT_CONVOLUTION.md#study50-batch)中超过两倍的非 LayerNorm 方向。比值为 vkdnn 耗时除以 PyTorch CUDA 耗时。独立进程按正序、逆序、正序回放，输入和种子相同。

|编号|批量|方向|复验|独立回放 1|独立回放 2|独立回放 3|
|---|---:|---|---:|---:|---:|---:|
|836258|128|AddMM 前向|8.79|0.85|0.89|0.93|
|836393|128|AddMM 权重梯度|4.64|0.82|0.82|0.81|
|836500|128|拼接前向|2.04|0.41|0.41|0.41|
|836500|128|拼接输入梯度|2.37|0.48|0.48|0.49|
|836532|64|AddMM 前向|32.03|1.11|1.10|1.10|
|836605|32|AddMM 前向|2.37|1.11|1.11|1.14|

836532 在同一进程前两轮的 Vulkan 计时中位数为 11,859 至 11,893 微秒，第三轮降至 415 和 442 微秒。三轮 CUDA 中位数均在 369 至 390 微秒。三次独立回放均未重现该量级的差距。另见[卷积输入梯度的回放结果](CONVOLUTION.md#study50-conv)。这些记录无法确认是否与已知的 Split-K 慢态同源，也无法判定为驱动或硬件故障。未据此禁用算法。

## RTX 5090 分类前向与电源管理

2026-12-22，Windows，驱动 621.47。用同一 DLL 和相同顺序对 296 项矩阵运算各测三轮。NVIDIA 全局电源管理从最优功耗改为最高性能优先，Windows 保持平衡。超过对照两倍的项目分别为 8 项和 9 项。两次均在第三轮相同位置连续出现 4 个输出宽度为 1000 的 AddMM 前向慢项。最高性能模式下这 4 项为 PyTorch CUDA 的 7.69 至 12.76 倍。约 10 毫秒一次的采样在其中 3 项的 Vulkan 窗口内记录到 2730 至 2745 MHz，另一项没有采样点。主机计时也显示延迟增加。单独回放这 4 项或连同相邻项目回放 11 项，均未重现。现有证据不支持单纯用降频解释。

输入为 16×1536、输出宽度为 1000 的案例在完整序列中曾升至约 102 微秒。保持同一进程和设备，逐一替换输入、权重、偏置、输出缓冲区，或全部换新，仍为 101 至 102 微秒。空闲 150 毫秒后为 21.5 微秒，正常约 9 微秒。另一次实验对大批量前向交替使用相同着色器的新旧管线资源，新实例较快，原实例随后也恢复。针对上述 4 个分类前向的管线切换实验未稳定触发异常，无法据此认定根因。

正式版本对带尾块的短归约按分段深度特化，并减少短批量的每线程输出数。9 个输出宽度为 1000 的案例三轮全部达标。同次全表中，展平输入 12608×3072、输出宽度 768 的 AddMM 前向仍有一轮耗时达到对照的 2.49 倍。保留所有测量值，未在正式路径自动重建管线或插入等待。

## RTX 5090 上 AddMM 反向的管线切换对照

2026-12-22，驱动 621.47。诊断版在同一进程中按原顺序运行 178 项矩阵测试，共三轮，534 次数值检查全部通过。第 1 轮有两项超过对照的 1.75 倍。下表给出三轮 Vulkan 耗时与 cuBLAS 耗时之比。诊断版在异常后插入了额外调度，不能用这组结果代替正式验收或估计日常发生概率。

| 项目 | 批量 | SGEMM 的 M × N × K | 第 1 轮 | 第 2 轮 | 第 3 轮 |
| --- | ---: | --- | ---: | ---: | ---: |
| 836632 输入梯度 | 128 | 192 × 100352 × 576 | 5.92 | 0.88 | 0.89 |
| 836653 权重梯度 | 64 | 1152 × 384 × 12544 | 25.09 | 1.00 | 0.94 |

权重梯度首次测得 4473.60 微秒，cuBLAS 为 178.30 微秒。保持着色器、布局、描述符资源和输入不变，仅交替绑定以相同参数预建的 VkPipeline。下表按实际顺序记录每次回放的单次耗时，取三组各 16 次调度均值的中位数。所有回放输出与初始 Vulkan 输出逐位一致。

| 绑定方式 | 原管线 | 仅换合并 | 原管线 | 仅换计算 | 原管线 | 仅换计算 | 原管线 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 耗时（微秒） | 1227.82 | 1234.61 | 1233.44 | 177.06 | 1241.08 | 176.99 | 177.58 |

另一次更换整套计算资源时，原实例和新实例交替测得约 1227、177、1229、177、1227 微秒。本次只换计算管线也能重现差异，仅换合并管线未见改善。原管线随后恢复，无法确定首次极端延迟的全部来源，也无法确认驱动内部原因。输入梯度首次为 3043.07 微秒，首次回放已降到 549.41 微秒，没有复现同等幅度的交替差距。正式库保持原有管线管理方式。

### 连续使用备用计算管线

同一诊断版在独立进程中重跑 178 项三轮。534 次数值检查全部通过。第 1 轮再次出现上述两项异常。权重梯度首测 4446.16 微秒，对照为 178.56 微秒。触发后改为每窗连续调度 32 次，先切备用管线，再切回原管线，然后连续使用备用管线五窗，最后切回原管线。每窗结束时下载结果并与原输出逐位比对，全部相同。

| 项目 | 备用首窗 | 原管线 | 备用连续五窗的单次耗时范围 | 再次切回原管线 |
| --- | ---: | ---: | ---: | ---: |
| 输入梯度（微秒） | 484.83 | 534.61 | 457.69～469.94 | 528.83 |
| 权重梯度（微秒） | 176.11 | 1221.33 | 176.39～178.85 | 1255.96 |

权重梯度在备用管线上连续 160 次调度保持正常，原管线在同一时段内仍偏慢。输入梯度的主要延迟在首测后已经消退。这组结果只能验证短期切换效果。此前两个实例长期轮换也曾同时降速。

### 仅依靠 Vulkan 窗口计时触发切换

诊断版对单条 SGEMM 命令按 2MNK 估算运算量。仅对不少于 20 亿次浮点运算的项目，在前两个窗口的吞吐率均低于 12 TFLOP/s 时，余下八个窗口切换到预建的备用计算管线。每窗 16 次调度。阈值仅用于本机诊断，触发判断不读取 cuBLAS 时间。178 项三轮共 534 次数值检查全部通过。首轮触发 3 次，另外两轮没有触发。切换后的输出与切回原管线再执行一次的结果逐位一致。

下表单位为微秒，窗口值为单次调度耗时，均值包括最初 32 次慢调度。对照为同轮 cuBLAS 中位耗时。

| 项目 | 首两窗 | 切换后八窗范围 | 全部 160 次均值 | 对照 |
| --- | ---: | ---: | ---: | ---: |
| 输入梯度 192×100352×192 | 3798、3796 | 160.84～161.60 | 888.37 | 193.20 |
| 权重梯度 1152×384×12544 | 7479、7482 | 177.96～185.06 | 1641.89 | 181.59 |
| 权重梯度 768×1536×6272 | 4203、4126 | 239.34～255.72 | 1032.11 | 216.33 |

三个项目切换后均明显加快，计入检测期间的耗时后，平均仍为对照的 4.60、9.04、4.77 倍。与上次独立进程只有第二项重复触发，不能用两次总耗时之差估计稳定收益。正式版本未加入额外计时、管线副本或自动切换。后续需验证能否在更少调度内发现退化，并测量常规训练时的计时和同步开销。

## RTX 5090 长程异常的资料核查

2026-12-22，Windows 驱动 621.47。本机 vulkaninfo 报告支持 VK_EXT_pipeline_creation_feedback、VK_KHR_pipeline_executable_properties 和 VK_EXT_memory_budget，pipelineExecutableInfo 为 true。正式库保持原管线，不自动轮换。

| 待查因素 | 资料与适用边界 | 现有证据和验证方式 |
| --- | --- | --- |
| 管线编译 | [Vulkan 管线规范](https://docs.vulkan.org/spec/latest/chapters/pipelines.html)中 VkPipelineCreationFeedback 的 duration 只计创建时间。捕获统计或内部表示可能影响创建时间和缓存，规范要求不改变最终编译出的管线。能否取到机器码取决于实现。 | 旧实例在新实例创建后仍反复偏慢，单次创建耗时无法解释。可对照两实例的寄存器、共享内存等静态统计。统计相同也不能排除运行时差异。 |
| 驱动后台工作 | [NVIDIA GPU Trace Overview](https://docs.nvidia.com/nsight-graphics/UserGuide/gpu-trace-overview.html) 介绍 Background Compiles 状态。[NVIDIA 管线建议](https://developer.nvidia.com/blog/advanced-api-performance-pipeline-state-objects/)指出运行时编译可能造成停顿。 | 公开资料没有确认本例发生了后台重编译。需同时记录异常时段和编译活动。不能从 DX12 的后台处理接口推断 Vulkan 提供相同控制。 |
| GPU 调度和计时 | [Vulkan 查询规范](https://docs.vulkan.org/spec/latest/chapters/queries.html)允许在逻辑上更晚的阶段记录时间戳。[NVIDIA GPU Trace 的 Compute 行](https://docs.nvidia.com/nsight-graphics/UserGuide/gpu-trace-ui.html#compute-row)支持在 Blackwell 上查看 Vulkan 与 CUDA 计算的硬件起止事件。 | 时间戳窗口包含调度之间的间隔。采用 Hardware Event System 对齐慢窗，区分单次计算拉长和两次计算之间空闲。若出现空闲，可用 [Microsoft GPUView](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/using-gpuview) 核对提交队列及系统活动。 |
| 显存压力 | [NVIDIA Vulkan 建议](https://developer.nvidia.com/blog/vulkan-dos-donts/)指出超出系统给定的显存预算可能造成分配迁移和停顿。 | 替换输入与输出缓冲区未消除已观测的分类前向异常。尚缺同一时间的 heapUsage、heapBudget 和迁移事件，不能排除驻留问题。 |

优先比较异常窗口内的硬件计算时间与窗口总时间。若单次计算确实拉长，再比较执行单元利用率、内存吞吐和 warp 停顿。当前未采集上述硬件事件，不能据此归因于特定驱动机制。

### 不提交 CUDA 计算的对照

使用同一正式 DLL 和矩阵清单的 178 个 MM、BMM 及 AddMM 反向相关条目，保持种子与三轮次序。独立进程用 CPU 生成输入，不初始化 PyTorch CUDA，不创建 cuBLAS 句柄，仅向 Vulkan 提交计算。每项十个窗口，每窗 16 次。534 次记录齐全，每项三轮预热后的输出摘要一致。跨轮一致性只检查重复性，正式数值验收仍使用原配对测试。

MM 权重梯度的 SGEMM 尺寸为 768×1536×6272，单位为微秒。主机时间包含窗口提交和等待。

| 测量方式 | 第一轮 | 第二轮 | 第三轮 |
| --- | ---: | ---: | ---: |
| 与 cuBLAS 交替时的 Vulkan GPU 时间 | 4392.21 | 253.12 | 255.58 |
| 单独执行 Vulkan 的 GPU 时间 | 4143.88 | 251.45 | 248.80 |
| 单独执行 Vulkan 的主机时间 | 4162.95 | 260.72 | 258.17 |

首轮配对测试的 cuBLAS 为 215.88 微秒，Vulkan 耗时为其 20.35 倍。单独执行时同一项目仍有尖峰，因此本进程交替提交 CUDA 和 Vulkan 计算并非复现的必要条件。单独执行时另有两项输入梯度超过自身三轮最低耗时的 8 倍。无法排除系统调度、其他进程、驱动内部状态和显存驻留等因素。两次进程的预热、间隔和数据下载不同，不以异常次数判断哪种运行方式更快。

## RTX 5090 硬件计数器与长程复现

2026-12-22，Windows 驱动 621.47，Nsight Graphics 2026.4.0，未锁频。以下定点采集补充前面的资料核查。正式库没有新增管线副本、自动切换、等待或重试。

### 同一输入的正常与异常窗口

用同一诊断 DLL 分进程回放固定序列，按 vkQueueSubmit 的序号触发 GPU Trace，每次采 12 次提交，Hardware Event System 缓冲区为 10000 KiB。计数器按各自的整个采集区间汇总。最初按时间触发的长采集报告事件丢失，未用于下表。四次定点采集未报告事件丢失。导出时进程暂停的窗口不用于计时，表中时间来自触发前的相邻窗口，每窗 16 次计算。

| 指标 | 输入梯度正常 | 输入梯度异常 | 权重梯度正常 | 权重梯度异常 |
| --- | ---: | ---: | ---: | ---: |
| 触发提交序号 | 4237 | 4953 | 5242 | 3969 |
| 单次耗时（微秒） | 89.64 | 2129.63 | 189.15 | 6814.86 |
| GPC 时钟（MHz） | 2661 | 2894 | 2447 | 2894 |
| SM 吞吐占峰值 | 42.82% | 5.43% | 61.58% | 4.69% |
| FMA 管线吞吐占峰值 | 33.64% | 1.82% | 54.08% | 1.80% |
| 每周期等待 L1TEX 长依赖的 warp 采样值 | 1.37 | 9.15 | 0.52 | 9.67 |
| 线程私有与全局内存访问的 sector 计数比 | 0 | 36.82 | 0 | 64.49 |
| L2 命中率 | 99.999% | 99.998% | 98.573% | 99.663% |

输入梯度为 836670、N=32，权重梯度为 836653、N=64。两组内的全局内存 sector 计数相差均不到 0.02%。比值使用 L1TEX 的 mem_local_realtime.sum 除以 mem_global_realtime.sum。这里的 local 指 NVIDIA 硬件的线程私有存储，不是 Vulkan 的工作组共享内存。两条路径都出现大量额外的线程私有读写，伴随长依赖等待增加和算术吞吐下降。单纯降频或主机提交间隔无法解释这些差异。

[NVIDIA 性能分析指南](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)列出寄存器溢出、动态索引的数组等可能来源。硬件采样没有给出逐指令溢出计数或异常时的机器码，因此暂不能确认发生了运行时重编译或确定是哪条指令产生了额外访存。

### 定位边界和未采用的处理

- 在单独的统计构建中，每窗查询 VK_KHR_pipeline_executable_properties。5340 个窗口中，同一实例的静态统计保持不变。输入梯度的三轮首窗约 88、2106、89 微秒，均为 150 个寄存器、26368 字节二进制、17408 字节共享内存。权重梯度对应的计算管线报告 122 个寄存器。静态统计无法识别本次慢态。
- 在相邻调度间插时间戳时，首个计算阶段有时仅报告约 1 微秒，不能据此认定后面的合并慢。诊断版将两步分开提交并各自等待队列完成，836653 异常后回放 16 次，计算阶段主机耗时中位数约 1319 微秒，合并阶段约 72 微秒，均含提交和等待。额外同步改变了负载，只用于定位。
- 仅在两个相关着色器外层归约循环标记不展开，534 次输出摘要与基线相同，仍出现约 30 倍于历史同项最低中位数的慢项。此改动未保留。
- 仅重复同一输入梯度 60 组没有复现超过历史同项最低中位数两倍的尖峰。保留混合形状及运行顺序，不能用单项热循环宣告修复。应进一步对齐异常窗口的指令级私有读写和实际执行代码，再评估无需切换管线的处理方式。

独立复现程序使用与正式验收相同的 DLL。复测 178 项三轮，534 次预热输出摘要与同种子基线一致。4 次超过同项历史三轮最低中位数的两倍，最大为 25.01 倍。此阈值用于诊断，不等同于 cuBLAS 达标率，也不能外推为训练中的发生概率。

### 对原始 GPU Trace 的逐窗口复核

使用 Nsight Graphics 2026.4 的只读分析接口复核五份定点轨迹。每份选取六次计算提交，每次包含 16 次算子调用。按提交时长除以 16，表中列出各组的中位数。上一表取触发前相邻窗口，本表使用采集区间内的提交。跨进程只比较模块哈希和工作量，不把相同模块哈希等同于相同机器码。

| 计算和采集阶段 | 单次耗时（微秒） | 每活跃线程寄存器数估计 | 私有与全局访存 sector 比 |
| --- | ---: | ---: | ---: |
| 836670 输入梯度正常，六窗 | 88.88 | 152 | 0 |
| 同一输入梯度异常，前四窗 | 2130.02 | 32 | 48.38 |
| 同一输入梯度异常，后两窗 | 610.23 | 48 | 13.93 |
| 836653 权重梯度正常，六窗 | 182.88 | 89.50 | 0 |
| 同一权重梯度异常，第一窗 | 6905.15 | 37.46 | 90.39 |
| 同一权重梯度异常，第二至五窗 | 4912.49 | 42.54 | 64.29 |
| 同一权重梯度异常，第六窗 | 3236.95 | 48.60 | 40.81 |

- 输入梯度两份轨迹的模块哈希均为 0x93f0a86f56422ca2。每份只有一个计算管线实例。慢轨迹的 96 次调度中，前 64 次估计为 32，后 32 次为 48，分界处未更换 VkPipeline。正常轨迹 96 次均为 152。权重梯度的计算和合并模块哈希分别为 0xfd620807fc41d6e9 和 0xa2d7c8a3d0b1177f，快慢轨迹一致。
- 取完整落在提交窗口内、活跃 warp 数大于 1 的样本。将 tpc__sm_rf_registers_allocated_shader_cs_queue_sync_realtime.avg.per_cycle_elapsed 除以 tpc__warps_active_shader_cs_queue_sync_realtime.avg.per_cycle_elapsed，再除以 32，取窗内中位数。这是硬件采样推算的平均分配量，受分配粒度和并发影响。权重梯度还混有合并调度，不能解释为编译器报告的单个内核寄存器数。
- [Nsight Graphics Compute 时间线](https://docs.nvidia.com/nsight-graphics/UserGuide/gpu-trace-ui.html#compute-row)的硬件事件区间可能重叠。按时间区间并集计算，输入梯度和权重梯度两份慢轨迹各窗口的覆盖率均超过 99.94%。调度之间空白不足以解释数十倍退化，覆盖率本身不能表示算术单元忙碌程度。
- 综合判断为运行时寄存器分配量降低、私有访存激增与退化同步出现。优先验证寄存器溢出及驱动对同一模块采用不同执行方式的可能性。当前轨迹缺少逐指令 SASS 计数，不能确认驱动重编译。[NVIDIA 对 DX12 后台优化的说明](https://developer.nvidia.com/blog/in-game-gpu-profiling-for-dx12-using-setbackgroundprocessingmode/)仅作机制参考，未找到适用于本例的 Vulkan 等效控制。下一步可向驱动团队提供上述模块哈希、提交序号和第 64 至 65 次调度的分界，核对当时实际运行的机器码和寄存器限制。

### NVIDIA Profile Inspector 隐藏标志对照

2026-12-22，RTX 5090，Windows 驱动 621.47。依据 [Profile Inspector 参考表](https://github.com/Orbmu2k/nvidiaProfileInspector/blob/98b37491d3fcf3352fb7c084af11a618a3640f67/nvidiaProfileInspector/Reference.xml#L18253)中的 DISABLE_OPTIMIZED_SHADER_RECOMPILE，仅给独立复现程序设置 0x00313536 = 0x1000。NVAPI 保存后新会话读回成功。第二组结束后删除临时配置并确认关联消失。未改全局配置。

每组独立启动进程，178 项三轮。单项某轮的十窗耗时中位数超过历史同项三轮最低中位数的两倍，记为一次尖峰。累计 GPU 时间包含全部 5340 个计时窗口，未剔除异常。

| 配置 | 尖峰次数 | 最大相对耗时 | 累计 GPU 时间 |
| --- | ---: | ---: | ---: |
| 初始 | 3/534 | 30.23 倍 | 23.841 秒 |
| 设定标志 | 4/534 | 23.35 倍 | 24.071 秒 |
| 恢复后 | 3/534 | 13.05 倍 | 24.648 秒 |

三组共 1602 次预热输出摘要与参考一致。10 次尖峰中有 9 次发生在第二轮逆序执行时。此标志未消除异常，配置读回也不能证明 Vulkan 驱动实际采用了它。暂不推荐启用。后续可交换首轮与第二轮顺序，区分运行时长与形状顺序的影响。

### 同版本 Studio 与 Game Ready 对照

2026-12-22，RTX 5090，Game Ready 和 Studio 均为 621.47。两份安装包与当前驱动目录中的 `nvoglv64.dll`、`nvgpucomp64.dll`、`nvlddmkm.sys`、`nv-vk64.json`、`nvapi64_impl.dll`、`nvwgf2umx.dll` 逐文件核对，SHA-256 均一致。此次切换未改变 Vulkan 驱动和 GPU 编译器的二进制文件。

沿用上节的尖峰定义、VKDNN 二进制和输入顺序。Game Ready 取上节初始及恢复后两组。Studio 串行启动两个独立进程，未设置临时标志。相对耗时均以历史同项 VKDNN 计时为基准。

| 驱动 | 尖峰次数 | 最大相对耗时 | 相对耗时中位数 | 累计 GPU 时间 |
| --- | ---: | ---: | ---: | ---: |
| Game Ready A1 | 3/534 | 30.23 倍 | 1.010 倍 | 23.841 秒 |
| Game Ready A2 | 3/534 | 13.05 倍 | 1.012 倍 | 24.648 秒 |
| Studio S1 | 5/534 | 24.95 倍 | 1.000 倍 | 24.884 秒 |
| Studio S2 | 5/534 | 23.25 倍 | 1.001 倍 | 24.326 秒 |

Studio 的 1068 次预热输出摘要均与参考一致。10 次尖峰中，7 次出现在第二轮逆序，3 次出现在第三轮乱序。同版本 Studio 未消除异常。两组样本不足以判断哪个渠道更稳定，也不能据此估算实际训练中的发生率。后续驱动对照应选用核心组件有变化的版本。

## 可供发布的英文 Issue

### [Vulkan][Windows][RTX 5090] Intermittent 20–30× slowdown when reusing FP32 compute pipelines

We see intermittent slowdowns in a Vulkan compute workload on a GeForce RTX 5090 running Windows x64 with driver 621.47. The same FP32 matrix operation can run at normal speed, slow down for many consecutive dispatches, and recover within the same process. We expect comparable GPU execution times when repeating a warmed-up operation with the same inputs and pipeline.

#### Steps to reproduce

1. Extract `RTX5090-Vulkan-Repro.zip`. Ensure Vulkan device 0 is the RTX 5090 and run one benchmark process at a time. We used PowerShell 7, Python 3.13, NumPy and PyTorch 2.12.0+cu132. PyTorch prepares CPU inputs only. The replay checks that CUDA remains uninitialized.
2. From the extracted directory, run the following commands.

```powershell
python -u replay.py > run.jsonl
python check.py run.jsonl
```

3. Keep all 178 cases in the default order across three passes (forward, reverse, seeded shuffle). Repeat in a fresh process if needed. The affected cases vary between runs. Repeating a single affected input in isolation did not reliably reproduce the slowdown.

#### Observed behavior

Each observation is the median of ten GPU timestamp windows, each covering 16 calls. The checker flags observations above twice the lowest of the three medians for the same case in `reference.jsonl`.

Across two runs per driver package, we saw 6 flagged observations out of 1,068 with Game Ready (maximum 30.23×) and 10 out of 1,068 with Studio (maximum 24.95×). Both packages used identical Vulkan driver and GPU compiler binaries. All warm-up output hashes matched the reference. For example, weight gradient case 836653 (N=64) took 4,481 µs per call versus a reference of 180 µs. Host timing was 4,507 µs per call.

#### Evidence from Nsight Graphics 2026.4

For input gradient case 836670 (N=32), we compared two GPU traces of the same workload. Each window contained 16 calls.

| Trace interval | Median GPU time per call | Estimated registers per active thread | Local/global memory sector ratio |
| --- | ---: | ---: | ---: |
| Normal, all six windows | 88.88 µs | 152 | 0 |
| Slow, first four windows | 2,130.02 µs | 32 | 48.38 |
| Slow, last two windows | 610.23 µs | 48 | 13.93 |

The register estimates come from sampled hardware counters. Local memory here means thread-private memory. In a separate run, `VK_KHR_pipeline_executable_properties` reported 150 registers for the same input-gradient pipeline across fast and slow passes. The traces suggest a change in register usage, but we have no instruction-level evidence confirming spills or recompilation.

Could the NVIDIA driver team check whether the executed machine code or register allocation changes while a Vulkan compute pipeline remains bound to the same workload? In particular, what trace or diagnostic would let us compare the code executing immediately before and after the transition between dispatches 64 and 65 in the slow capture?
