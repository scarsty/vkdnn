# 开发标准

## API 风格

本工程的公开 API 以 **CUDA Runtime、cuBLAS 和 cuDNN** 为形式参考。目标是让熟悉这些库的使用者能够直观迁移调用方式，而不是设计一套无关的新风格。

| 模块 | 参考对象 | 应保持接近的形式 |
| --- | --- | --- |
| 基础运行时 | CUDA Runtime | 当前设备、内存分配/释放、复制方向枚举、内存填充、同步、设备重置与错误查询 |
| 矩阵与 BLAS | cuBLAS | 计算句柄、运算/转置枚举、维度、leading dimension、alpha/beta、数据类型和批处理参数 |
| 神经网络算子 | cuDNN | 计算句柄、张量/算子描述符、前向/反向接口、算法及 workspace 查询与传入方式 |

### 命名与签名

1. 有对应接口时，优先沿用其去掉原库前缀后的函数名、大小写、参数顺序、参数类型形态和枚举形式，仅替换为本工程前缀。基础运行时现用 `vkdnn` 前缀，例如 `cudaMemcpy` 对应 `vkdnnMemcpy`。
2. 基础运行时使用 `vkdnnError_t` 返回状态，成功为 `vkdnnSuccess`，错误使用 `vkdnnError...` 命名；复制方向使用 `vkdnnMemcpyKind`，不另建按方向拆分的公开复制函数。
3. 保持 CUDA 风格的 `vkdnnMalloc(void**, size_t)`、`vkdnnFree(void*)`、`vkdnnMemcpy(void*, const void*, size_t, enum vkdnnMemcpyKind)`、`vkdnnMemset(void*, int, size_t)`。不向这些接口增加 Vulkan 对象、显式上下文或独立 offset 参数。
4. 运行时以当前设备与隐式上下文管理资源；矩阵和 DNN 层按各自参考库使用显式计算句柄/描述符，不将运行时的隐式风格强套到所有模块。
5. 矩阵层统一使用 `vkblas` / `VKBLAS_` 前缀和 `vkblasStatus_t`，DNN 层使用 `vkdnn` / `VKDNN_` 前缀和 `vkdnnStatus_t`；运行时保留 `vkdnnError_t`。三个状态类型不能混用，运行时错误字符串函数不接收 DNN/BLAS 状态。
6. 公开头文件保持 C 兼容并提供 C ABI，C++ 类型与 Vulkan 实现细节留在内部。资源所有权、线程安全、同步和错误语义必须有明确契约。

### 参考依据与兼容边界

- 开发接口前先核对本机 SDK 头文件或对应官方文档，确认函数签名、枚举和相关语义；记录影响实现的参考版本。运行时现已参考本机 CUDA 13.2。
- 参考的是 API 形式与可合理实现的语义，不引入 CUDA/cuBLAS/cuDNN 作为 Vulkan 实现的运行依赖，不复制其实现源码。
- ncnn 等开源项目仅用于理解算法、优化策略与 Vulkan 使用方式；本工程自行编写 shader、调度和运行时实现，不将其源码直接加入编译，也不通过引入其内部类型、宏或框架包装成自己的实现。本地参考快照不属于功能实现；若实际复用受许可保护的代码，仍须如实注明来源并遵守许可，不能仅改名后声称原创。
- 不承诺二进制 ABI、错误码数值、结构体布局或全部功能兼容。不得将“风格接近”描述为“直接兼容”。
- Vulkan 无法等价实现的功能应明确说明限制或返回不支持，不静默降级为不同语义。必要签名偏离必须在变更说明和文档中解释。
- 设备属性如实报告 Vulkan 能力，不虚构 CUDA SM、compute capability 等参数。返回的设备指针仅用于显存标识与字节偏移，不可由 CPU 解引用；`MemcpyDefault` 不意味着支持 CUDA managed memory。
- 未实现的接口不得返回伪成功；实际支持范围以公开头文件、README 和测试为准，不为模仿参考库而一次性铺开大量无实现声明。

### CCCC 矩阵转换、D2D 复制与概率损失

- `vkdnnConvertDataEx` 接收同一当前设备的连续 FP32、FP16 或 BF16 区间，长度单位为元素；三种类型可互转。缩窄按 CUDA 的最近偶数舍入，不采用 CCCC 主机 BF16 构造器的截断；FP32→FP16 以 `__float2half_rn` 为参考，原 `cuda_convert` 表没有这一项。16 位目标以两个半字为一组处理，保留未覆盖的半字，既不需要 `storageBuffer16BitAccess`，也不使用主机中转；异型区间不能共享同一 32 位字。FP64、FP8、FP4 与跨设备异型转换不支持。
- `vkdnnMemcpy` 同设备一维 D2D 使用 `vkCmdCopyBuffer`，支持任意字节偏移与长度，拒绝重叠。主机传输和 memset 仍用 staging；二维复制的对齐与同步约定不变。
- `vkdnnCrossEntropyForwardEx` 直接接收概率而非 logits，覆盖 CUDA `cross_entropy` 和 `cross_entropy2` 的逐元素 FP32 公式，按原 CUDA 运算顺序应用偏置与缩放，不裁剪、不掩蔽、不归约。支持与任一输入完全同址，拒绝部分重叠。设备需提供 FP32 NaN/Inf/符号零保留；FP32 次正规数的通用算术仍由设备浮点能力决定。此接口不参与 CCCC 同名图训练操作。
- CCCC `repeat` 复用一维 D2D，不处理按半字节打包的 FP4；`scaleCol` 和 `sumAbsCol` 复用现有 FP32 `vkblasSscal` 和 `vkblasSasum`。`vkdnn.matrix_data_loss` 覆盖奇数偏移与尾数、边界转换、D2D 列周期、BLAS 列偏移和逐元素损失，同步与异步两种执行模式均纳入检查。

## 变更与验证

### FP32 AbsMax 推理

`vkdnnAbsMaxForwardEx` 按 CCCC 列主序为每列生成一个 one-hot，单次 GPU 分派，不逐列回读。`vkblasIsamax` 复用该归约，只同步读回一个 `int`；其索引从 1 开始，CCCC `Matrix::indexColMaxAbs` 转为从 0 开始。等绝对值取最小下标。CUDA 13.2 的 cuBLAS 文档规定索引和平局，但未约定 NaN；本机 `sm_120` FP32 `iamax_kernel` 的指令表明 NaN 不参与比较，初始为幅值 +0、下标 0，所以全 NaN 或无非零幅值时选第一行。Vulkan 使用 FP32 位模式比较，保证上述特殊值规则，不依赖浮点控制。AbsMax 是推理算子；CCCC 各后端均无反向规格，不提供反向或直通估计。

`vkdnn.absmax` 覆盖奇数行、跨工作组网格、原地、偏移、平局、NaN/∞/次正规数及标量步幅。独立性能对照见 `tests/absmax_benchmark.cu`：从 VS x64 命令行用 `nvcc -std=c++17 -O3 -arch=sm_120 -Iinclude tests\absmax_benchmark.cu <vkdnn.lib> -lcublas -o absmax_benchmark.exe` 构建，使用开启 `VKDNN_WINDOW_TIMING` 的 Release vkdnn DLL。以相同 `rows columns iterations` 分别运行 `cuda` / `vulkan`（批量 GPU 核，传输不计时）；`cublas-check` 另外核对真实 cuBLAS 索引（不计入 CUDA 批量时间）。RTX 5090 上固定 50 列，两次 Vulkan/CUDA GPU 配对：400 行为 3.004/6.656 和 2.937/6.749 µs（0.451/0.435 倍），12800 行为 34.957/36.926 和 34.974/36.935 µs（约 0.947 倍），51200 行为 134.172/141.390 和 133.914/141.324 µs（约 0.948 倍），三种签名均通过 1.10 倍门槛。

### FP32 ROI Align

前后向沿用 CCCC CUDA 的半像素坐标和每格中心单点双线性采样。底层反向只累加特征梯度，框架调用负责先按旧梯度权重清零或缩放。RTX 5090 的 B50/C50/H32、每图 8 个 ROI、输出 7×7：前向 Vulkan 8.507/8.510 对 CCCC CUDA 10.642/10.715 µs（0.799/0.794 倍）；反向启用设备 FP32 原子加后为 17.447/18.503 对 19.364/19.354 µs（0.901/0.956 倍），均达标。整数 CAS 回退原耗时约 49.6 µs；该差值包含原子读、重试及管线差异，未单独拆分。没有相应设备能力时仍保留 CAS 回退。

### CCCC 新增 FP32 训练原语验收

RTX 5090 Release，在 B50/C50 的方形 NCHW 签名上预热并作 Vulkan/CUDA/CUDA/Vulkan 双配对；下表为两次每调用 GPU 窗口中位数（µs），非整网耗时。BatchNorm、LRN、Dropout、ELU 和 Clipped ReLU 对照 cuDNN；GroupNorm 和 Leaky ReLU 对照 CCCC CUDA。GroupNorm 使用 G=5，基准包含 CUDA 的归一化、仿射与反向参数梯度清零，不包含前向准备或额外的旧梯度累加。对齐的 GroupNorm 前向改为 128 线程组及 vec4 连续访存，仍用两遍中心化方差，不改变反向管线；H16 从约 12.96 降至 3.64 µs，H32 从约 49.85 降至 7.12 µs。未细分线程组大小和向量访存各自的收益。CCCC CUDA 的仿射反向为每个元素原子累加同一通道参数，Vulkan 为每通道归约后单次写回；未单独测量原子争用占比。所有配对均 ≤1.10 倍才达标。

| 签名 | Vulkan | CUDA | 配对倍率 | 达标 |
| --- | ---: | ---: | ---: | --- |
| BatchNorm H32 训练 | 16.126 / 16.126 | 18.230 / 18.217 | 0.885 / 0.885 | 是 |
| BatchNorm H32 反向 | 13.693 / 13.709 | 28.114 / 28.118 | 0.487 / 0.488 | 是 |
| BatchNorm H16 推理 | 2.526 / 2.548 | 2.437 / 2.431 | 1.037 / 1.048 | 是 |
| BatchNorm H32 推理 | 5.894 / 5.900 | 4.920 / 4.925 | 1.198 / 1.198 | 否 |
| BatchNorm H16 训练 | 13.309 / 13.303 | 5.985 / 5.982 | 2.224 / 2.224 | 否 |
| BatchNorm H16 反向 | 11.642 / 11.823 | 10.018 / 9.986 | 1.162 / 1.184 | 否 |
| GroupNorm H16 前向 | 3.641 / 3.646 | 7.298 / 7.296 | 0.499 / 0.500 | 是 |
| GroupNorm H16 反向 | 47.564 / 51.875 | 432.490 / 432.340 | 0.110 / 0.120 | 是 |
| GroupNorm H32 前向 | 7.121 / 7.120 | 30.113 / 30.009 | 0.236 / 0.237 | 是 |
| GroupNorm H32 反向 | 201.375 / 186.748 | 1531.003 / 1537.256 | 0.132 / 0.121 | 是 |
| Dropout H16 前后向配对 | 5.024 / 5.250 | 10.527 / 10.512 | 0.477 / 0.499 | 是 |
| Dropout H32 前后向配对 | 11.759 / 11.754 | 14.685 / 14.680 | 0.801 / 0.801 | 是 |
| Dropout H32 单独反向 | 5.814 / 5.810 | 4.855 / 4.851 | 1.198 / 1.198 | 否 |
| LRN H32 前向 | 19.974 / 20.002 | 7.493 / 7.501 | 2.666 / 2.667 | 否 |
| LRN H32 反向 | 25.819 / 25.723 | 8.450 / 8.449 | 3.056 / 3.044 | 否 |
| ELU H32 前向 | 7.104 / 7.086 | 4.739 / 4.747 | 1.499 / 1.493 | 否 |
| Clipped ReLU H32 前向 | 6.731 / 6.713 | 4.605 / 4.611 | 1.462 / 1.456 | 否 |
| Leaky ReLU H32 前向 | 6.806 / 6.808 | 9.859 / 9.853 | 0.690 / 0.691 | 是 |
| Leaky ReLU H32 反向 | 5.833 / 5.814 | 10.435 / 10.440 | 0.559 / 0.557 | 是 |

BatchNorm H32 已把每通道一个长归约分成多个并行分片，训练从 491–507 降至约 16 µs，反向从 329–346 降至约 14 µs。推理对齐时走 vec4，非对齐仍走标量。Dropout 将 reserve 从每元素 4 字节压至约 1 字节并复用四路 Philox 输出；同版本同种子可重放，不承诺跨版本随机序列一致。LRN 反向通过共享块复用邻域，避免多次重算；已测收益不等于已确认剩余瓶颈。ELU/Clipped ReLU 的向量化前向因特殊值语义差异未保留。基准入口 `vkdnn_training_primitives_bench`，配置 `VKDNN_WINDOW_TIMING=ON`、`VKDNN_TRAINING_CUDNN_BENCH=ON`；固定 FP32 和 `NVIDIA_TF32_OVERRIDE=0`。原始记录在隔离构建目录 `build\coverage-joint` 的 `frozen-*.tsv`、`group-norm-*.tsv`（前向优化前）和 `group-vec-*.tsv`（优化后）。GroupNorm 对照需额外传 `VKDNN_BENCH_CCCC_LIBRARY`，使用 `--case group-norm-forward` 或 `--case group-norm-backward`。

同一基准也对照 CCCC CUDA 的基础训练、逐元素概率交叉熵和五种异型转换（`flat-paired-*.tsv`），两种形状均为 B50/C50、FP32 输入，转换精度以用例名称为准。随机噪声、状态初始化及传输不计时；同一窗口内保留迭代状态。H16/H32 共 26 个签名中 7 个通过：两个形状的 AdaDelta、Reparam 反向，以及 H32 的 FP32→BF16、FP16→BF16、BF16→FP16。CCCC 的 `cuda_convert` 不提供 FP32→FP16，不拿不等价入口验收该方向。

| H32 签名 | Vulkan（µs） | CCCC CUDA（µs） | 配对倍率 | 达标 |
| --- | ---: | ---: | ---: | --- |
| L1 反向 | 10.752 / 10.758 | 8.259 / 8.282 | 1.302 / 1.299 | 否 |
| KL 对数方差反向 | 10.579 / 10.567 | 7.408 / 7.405 | 1.428 / 1.427 | 否 |
| AdaDelta | 11.259 / 11.256 | 11.751 / 11.722 | 0.958 / 0.960 | 是 |
| RMSProp | 10.609 / 10.711 | 8.552 / 8.556 | 1.241 / 1.252 | 否 |
| Reparam 前向 | 10.590 / 10.596 | 8.254 / 8.273 | 1.283 / 1.281 | 否 |
| Reparam 反向 | 10.993 / 10.979 | 12.739 / 12.703 | 0.863 / 0.864 | 是 |
| 交叉熵 | 10.531 / 10.549 | 7.781 / 7.791 | 1.353 / 1.354 | 否 |
| 二元交叉熵 | 10.601 / 10.608 | 8.704 / 8.689 | 1.218 / 1.221 | 否 |
| FP32→BF16 | 6.012 / 6.010 | 6.440 / 6.471 | 0.934 / 0.929 | 是 |
| FP16→FP32 | 10.535 / 10.529 | 6.295 / 6.322 | 1.674 / 1.665 | 否 |
| BF16→FP32 | 10.483 / 10.527 | 6.307 / 6.320 | 1.662 / 1.666 | 否 |
| FP16→BF16 | 6.093 / 6.102 | 6.289 / 6.310 | 0.969 / 0.967 | 是 |
| BF16→FP16 | 6.029 / 6.016 | 6.299 / 6.349 | 0.957 / 0.948 | 是 |

上表是改动前基线。扩宽原来每线程写一个输出，相邻线程分别取同一打包字；现在每线程取一个打包字并写最多两个输出，保留奇数偏移、尾元素、NaN 和次正规数语义。RTX 5090 同 GPU 双配对结果如下，日志为 `build\structure-verified\performance\convert-*.tsv`：

| 扩宽签名 | Vulkan（µs） | CCCC CUDA（µs） | 配对倍率 | 达标 |
| --- | ---: | ---: | ---: | --- |
| H16 FP16→FP32 | 2.680 / 2.677 | 2.133 / 2.129 | 1.257 / 1.257 | 否 |
| H16 BF16→FP32 | 2.738 / 2.739 | 2.139 / 2.129 | 1.280 / 1.287 | 否 |
| H32 FP16→FP32 | 6.484 / 6.509 | 6.325 / 6.296 | 1.025 / 1.034 | 是 |
| H32 BF16→FP32 | 6.325 / 6.301 | 6.330 / 6.327 | 0.999 / 0.996 | 是 |

两条 H32 签名从约 10.5 µs 降到 6.3–6.5 µs；缩窄对照未见可重复回退，更新后基础训练和转换为 9/26 达标。按打包字分工同时改变了线程数和输出映射，不能把全部收益归因于减少重复读取；H16 剩余差距未归因。交叉熵对照只覆盖正常概率，Vulkan 对非法、非有限和次正规值维持 CUDA 表达式语义；未量化特殊值处理在正常概率上的开销。

RouteSelect 的样本内分组候选将路由索引从逐元素除法改成组级定位，前向 20.934/20.934 µs，旧版约 20.85 µs；两种共享梯度反向 21.208–21.464 µs，也没有改善，已撤回。不能把差距直接归因于逐元素除法。基准不含 CCCC 的路由 ID 校验及主机同步。

最终版本以相同 RTX 5090 LUID、同签名做两轮独立进程配对（原始数据见 `build\structure-verified\performance\final-training-*.tsv`、`final-indexing-*.log`）。72 个复测签名中，34 个双配对均 ≤1.10 倍，38 个至少一对超线，涉及 19 个算子家族（转换按方向分别计）。其中 37 个两对均超线，Embedding 累加反向一过一不过（0.976/1.122 倍）；Embedding 前向和覆盖反向本次两对均过，历史上出现过单对超线，不视为跨运行保证。另有前期 ROI Align、AbsMax 和 MoE 的 11 个不同签名通过各自的对照，不计作最终版全量复测。逐签名耗时、倍率和判定见 [新增 Vulkan 算子性能报表](docs/NEW_OPERATOR_PERFORMANCE.md)。

LRN 对齐前向在支持 FP32 特殊值保留的设备上采用 vec4，保持邻域累加顺序并为非对齐等情况保留标量路径。上一版 H16 前向 3.874/3.932 µs，对 cuDNN 7.141/7.085 µs（0.543/0.555 倍，达标）；H32 9.563/9.573 µs，对 7.448/7.436 µs（1.284/1.288 倍，未达标），旧 H32 约 20 µs。vec4 减少了单输出的索引工作和标量加载指令，未拆分两项收益，也未定位剩余硬件瓶颈。

本轮从正式工作树重新构建并复测上述 72 个签名：48 个达标、24 个两对都超线；13 个签名因优化过线。Embedding 累加反向本次也过线，但实现和 Vulkan 耗时基本不变，不记为优化收益。双配完整表、未合入候选及 Debug 回归见[新增 Vulkan 算子性能报表](docs/NEW_OPERATOR_PERFORMANCE.md)。

- BatchNorm 空间训练在固定 32-lane 子组、支持 FP32 特殊值保留、对齐且平面／批次能完整映射时，以逐平面统计加融合归并／应用替代三段流程。子组能力缓存于上下文；大平面、非对齐和不满足能力的设备仍走原路径。保留样本运行方差、原更新权重、保存统计和 β 语义。
- LRN 五项邻域反向只在对齐、单空间块且有足够工作组时改为寄存器复用，保留任意前向输出、不对齐、其他窗口及大空间原路径。两次大空间根式候选均未达到 1.10 倍，不纳入正式库。
- 最近邻在横向倍率为 2、目的地址满足对齐时用成对位拷贝及精确倒数整除；任意其他正整数倍率保持旧调度。ELU、Clipped ReLU 前向和 L1、KL、重参数化、RMSProp 增加对齐 vec4 路径，保留公开别名与 α/β 限制。CE/BCE 候选未通过原有数值验收，保留标量实现。

默认不打印逐候选形状、计时和选核结果。需要这些诊断时，构建时开启 `-DVKDNN_TUNING_LOG=ON`；该开关不改变选核策略，也不依赖 `VKDNN_WINDOW_TIMING`。数值不匹配和候选拒绝信息不受此开关影响。

卷积 Find 保留原候选集和逐候选数值校验。校验通过后先测一次：单次达到 2 ms 的候选使用三次单次样本取中位数；更短的候选继续使用三组、每组四次的均值取中位数，首次探测不计入结果。支持 GPU timestamp 时按 GPU 计时，否则按原同步墙钟计时。

句柄可显式通过 `vkdnnSetConvolutionFindFast` 开启快速 Find：不搜索 FFT 家族，其余候选预热后只计时一次。前向只请求一个结果时，先计时，再对有机会超过当前最快已验证结果的候选做完整读回及数值校验；基准结果总是读回。前向多结果、反向及完整模式保留原校验流程。此设置不影响实际执行指定 FFT 算法，且不影响其他句柄。默认仍使用完整选型。

使用同一嵌入版 CCCC Release DLL 开关快速 Find，四个内置分割网络（FP32、batch 50）的首轮训练段由 14.51–17.40 s 降至 2.78–3.34 s，随后两轮耗时接近。快速模式下 `seg/gsa` 的 51 次内部选型墙钟合计 5.30 s，含预评估；仍高于前次相同配方 cuDNN 9.14 的 0.477 s。

快速前向只校验有机会胜出的候选后，`seg/gsa` 51 次选型 ABBA 的两次均值由 5.29 s 降至 4.96 s（约 6%），其中前向由 2.17 s 降至 1.89 s。无诊断的四个内置分割首轮训练段和热轮没有明显变化，因此该收益不等同于整网训练提速。尝试合并预热和计时导致选型及热轮回退，未保留。

`VKDNN_TUNING_LOG` 的 `find_wall_us` 记录内部选型墙钟，包含临时缓冲区、逐候选数值校验/读回及计时，不包含公开接口的结果转换。RTX 5090、FP32、batch 50 的内置 `seg/gsa` 诊断覆盖预评估和首轮训练，共 51 次选型：前向 3.87 s、反向数据 3.07 s、反向滤波 13.80 s；cuDNN 9.14 同配方 51 次 FindEx 的 Nsight API 区间合计 0.477 s，无重叠。非采集运行的首轮训练段旧 Vulkan / 新 Vulkan / CUDA 分别为 44.62 / 17.02 / 0.18 s，预评估不在首轮训练段内。FFT tiling（307）和 FFT 滤波梯度（308）在该次 Vulkan 诊断中均未胜出；不据此删除通用 Find 的候选。

### 批量 GEMM：长归约与窄输出

长归约、窄输出的批量 GEMM 在 32×32 通用分块能产生至少 512 个工作组、且共享内存足够时，优先用通用分块复用更多列的输入；工作量较小时保留原窄分块。阈值根据 RTX 5090 上的交叉点选取，不按网络名、固定张量形状或固定 batch 分流。

FP32 注意力（宽度 50、256 tokens），同 GPU 上按原版/新版/新版/原版逐进程对照：batch 50 的完整前向由 86.98–87.48 µs 降到 66.87–66.98 µs，完整反向由 184.48–185.23 µs 降到 143.66–143.92 µs；不含投影和传输。batch 32 同向改善，batch 8/16 保留原路径。Debug `vkdnn.gemm` 验证 NN/NT、尾行、带 padding 的批步幅，以及 β=0 不读取 NaN 输出、非零 β 累加。

### 1×1 点卷积权重梯度：子组分片（309）

`VKDNN_CONVOLUTION_BWD_FILTER_ALGO_POINT_DW_SUBGROUP` 用四个 32-lane 子组计算 8×8 的权重块，按空间与 batch 合并后的归约维分片，再由独立 dispatch 汇总和应用 α/β。仅支持 FP32 NCHW、groups=1、1×1、stride=1、无 padding、单平面元素数对齐到 32；通道和归约分片按描述符计算并处理尾部。要求 compute 子组算术、FP32 NaN/Inf 保留能力和足够工作组/缓冲区资源。沿用上下文已有权重梯度暂存；不足扩容前同步，Find 仍与既有候选竞争，非适用描述符走原候选。

RTX 5090 隔离版按实际 GSA H16/C50/K50/B50 签名做 Vulkan/cuDNN ABBA；fast Find 两次均选 309。β=0：12.208/12.232 µs 对 29.784/25.752 µs，最差 0.475×；β=1：12.440/12.446 µs 对 30.570/26.708 µs，最差 0.466×（非训练活跃签名）。隔离 Debug 同步验证覆盖非整块通道与归约、NaN 和 β=0/1。生产同配置 fast Find 再次两次均选 309：β=0 为 12.252/12.198 µs 对 27.932/28.856 µs，最差 0.439×；β=1 为 12.464/12.430 µs 对 28.484/29.682 µs，最差 0.438×。生产 Debug 同步验证通过实际签名与非整块通道/归约，无 Vulkan 同步错误；整网仍待验证。原始记录在调用工程 `temp/gsa-conv-b50/point-dw-production/run-production-fast-find` 和 `run-production-sync`。

### 1×1 点卷积前向及输入梯度：共享面板（310）

310 将完整通道归约的输入和权重配对暂存至共享内存，在 64 个空间位置 ×16 个输出通道的 tile 上复用。适用于 FP32 NCHW、groups=1、1×1、stride=1、无 padding；根据方向使用 C 或 K 计算共享容量，要求设备支持 FP32 NaN/Inf 保留及 128 线程，按实际网格和设备限制选用。生产 fast Find 仍与旧候选实测竞争，v7 启发式不变。310 无调用方 workspace；dx 对输入/权重描述符和各自元素偏移一起换位，沿用既有 α=0、β、重叠和 NaN 语义。

RTX 5090 隔离 B50：前向 β=0 为 7.022/7.040 µs 对严格 FP32 cuDNN 26.382/25.300 µs，最差 0.278×；dx β=0 为 7.554/7.572 µs 对 30.320/31.464 µs，最差 0.249×。β=1 分别最差 0.315×/0.289×。生产复验仍需两轮真实 fast Find 自动选中 310、各配对 ≤1.10×，且两个 Vulkan 中位数分别不超过前向 β=0/1 的 18.225/15.851 µs、dx 的 21.580/21.804 µs；B8 对无 310 的生产基线做回归。Debug 另覆盖不同缓冲偏移、奇数通道/空间尾块、`requested=1` 快速选型与回放、双 β、NaN 和别名。生产两次 fast Find 都选 310。B50 前向 β=0/1 为 7.084–7.114 / 7.902–7.988 µs，配对最差 0.296×/0.534×；dx β=0/1 为 7.622–7.680 / 8.572–8.626 µs，最差 0.360×/0.410×。全部低于上述绝对预算。B8 相对无 310 的生产基线，两方向、两种 β 均加快 11%–35%；B50、B8 和异形 Debug 同步验证通过。整网待测。原始记录：调用工程 `temp/gsa-conv-b50/point-panel-production` 的 `run-Validate-20261210-040355-673` 和 `run-Benchmark-20261210-040356-550`。

### RGB 前向：Winograd 寄存器 tile 生产验收未通过

候选只在 selector 22 的原 `localInput && padLocal` 资格下追加：C≤4、无输入快照，按 `N×ceil(K/4)×ceil(tiles/64)` 检查 x 网格；保留旧变体索引，复用 op21 转置权重 `[component][K][C]` 和 spec=2。B50 两次真实 fast Find 都选算法 7、内部变体 4；β=0 为 231.834/231.864 µs 对严格 FP32 cuDNN 210.298/212.870 µs，即 **1.102407×/1.089228×**，第一配对超过 1.10×，撤回候选，不宣称达标。距平价仍差约 19–22 µs，未作硬件瓶颈归因。B8 两个新窗口 38.286/38.340 µs，对原生产 45.826/47.602 µs。Debug 同步与验证层通过 C3/K50 和 C4/K7 的奇数尾块、互异偏移、NaN、双 β；后者数值回放择中旧变体，不外推为 C4 新变体已择中。CMake/MSBuild 生成 pad_local 一致，其余模块未变。完整证据在调用工程 `temp/gsa-conv-b50/rgb-register-production`，生产保留原 Winograd 及 310。

### RGB 前向：Winograd R4 对齐 vec2 输出

新候选在原 selector 22 的 `localInput && padLocal` 条件内追加内部变体 4：仅前向、C≤4、无输入快照且 `N×ceil(K/4)×ceil(tiles/64)` 适合 x 网格；原变体 0–3、op21 转置权重布局、公开 Find 按实测选型保持不变。R4 在行宽和调用者输出元素偏移均为偶数时成对读写输出，奇宽或奇偏移走同一变体的标量模块。β=0 仍不读旧输出；β≠0 保持累加与 NaN 处理。公开 Find 的临时输出保留调用者偏移；内部计时 scratch 的物理偏移为零，另传调用者奇偶并按 β 是否为零及偶宽下的偏移奇偶区分缓存。

隔离版 RTX 5090，B50/C3/K50/H128/β=0：标量 R4 231.760/231.970 µs，vec2 R4 223.796/223.902 µs，对严格 FP32 cuDNN 211.418/211.782 µs（1.05855×/1.05723×），均通过 1.10×，距平价仍差 12.378/12.120 µs，未实测硬件瓶颈。生产 A 保留已通过 RMS/反池化/TN 的原始 DLL；B 只添加 RGB，54 个旧 shader 字节不变，标量和 vec2 的 CMake/MSBuild 产物均与各自冻结模块一致。新增 `vkdnn.convolution_register_tile` 覆盖偶宽同形奇偶偏移、公开 fast Find 与回放、奇宽/通道尾、双 β、NaN/Inf。生产 RTX 5090 双配通过：原 Vulkan 279.268/279.312 µs，新 Vulkan 223.946/223.926 µs，对严格 FP32 cuDNN 213.000/212.366 µs（1.05139×/1.05443×），距平价 10.946/11.560 µs。两次自然 fast Find 均选算法 7、selector 22、内部变体 4；Debug A/B 各 4 个形状通过且无同步错误，B 记录了同形奇偶偏移×双 β 的四个独立缓存项。未部署、未跑整网。隔离证据及正式入口见调用工程 `temp/gsa-conv-b50/rgb-register-vec2` 和 `temp/gsa-conv-b50/rgb-register-vec2-production`。

### 平均池化反向：vec4 行对写回

新增 128 线程的 `pool_backward_wide`，与曾尝试的两次 vec2 扩展不同：每线程从两行各读写一个 vec4、复用一个 vec2 上游梯度，保持按位输入 NaN 掩码，β=0 不读旧输出。仅用于无 padding、2×2/s2 的完整窗口、忽略 NaN、α=1、β=0/1；要求 FP32 NaN/Inf 保留、宽度和 x/dy/dx 偏移向量对齐、工作组与 x 网格满足设备上限。不满足则回退，前向、其他算子和 RGB 选路不变。

RTX 5090 生产复验：H64 B50 β=0 从 23.460–23.524 降至 15.070–15.100 µs，对 strict FP32 cuDNN 21.008–21.524 µs，配对最差 0.717×；β=1 从 31.076–31.108 降至 17.892–17.922 µs，对 24.754–24.838 µs，最差 0.724×。两项双配对均通过 1.10×；B8/B32 目标均加快，其他池化/插值控制未见两对均超过 2% 的回退。Debug CNN backward 同步及验证层通过，覆盖对齐偏移、宽度回退、NaN/Inf 和双 β。CMake/MSBuild 生成字节与隔离新 shader 一致，310 基线的原模块逐个字节一致。记录：调用工程 `temp/gsa-pool-wide/production`、`temp/gsa-nonconv-b50/pool-production-042302-*`。未测整网或归因到硬件瓶颈。

### 平均反池化反向：行对向量化

反池化反向将高分辨率梯度归约到低分辨率，与普通池化反向的 vec4 散写是不同路径。对完整 2×2/s2、无 padding、α=1、β=0（含 −0），在输入宽度与偏移按 vec4、输出按 vec2 对齐且支持 FP32 特殊值保留、128 线程及 x 网格时，读取两行 vec4 并写出一对低分辨率结果。沿原顺序跳过输入 NaN、从 +0 开始累加，保留两次 0.25 乘法，不读旧输出；其他情况保留原路径。两套 SPIR-V 生成器不重复添加已有 `NoContraction`。

RTX 5090 隔离冻结 B50 两配：原 Vulkan 19.912/19.806 µs，新 Vulkan 7.298/7.274 µs，strict FP32 CUDA 18.740/18.864 µs，倍率 0.389×/0.386×。隔离 A/B Debug 同步各 13 项及 53 项控制通过。正式复验 B50 两配：原 Vulkan 19.842/19.920 µs，新 Vulkan 7.254/7.236 µs，strict FP32 CUDA 18.934/19.418 µs（0.383×/0.373×），节省 12.588/12.684 µs。Debug A/B 同步各 13 项，53 项控制均通过；B50 β=1 回退与原版持平，B8/B32 的同项提高。正式验收通过并保留，未部署、未混入 RMS。证据见调用工程 `temp/gsa-reverse-pool-pair-044215`，正式构建与逐对脚本见 `temp/gsa-reverse-pool-pair-production`。
### RMSNorm 反向行融合（2026-12-10）

保留 dscale 和原入口的地址、偏移、容量及重叠验证。宽度 32–64、原协作网格可用、且设备的单阶段存储缓冲区数、每集合存储缓冲区数和单阶段资源数均至少为 5 时，RMSNorm 反向把缩放梯度点积及 dx 合并为单次分派，原 FP32 运算/归约顺序保留，无新增全局 scratch。同步和异步描述符容量均足够，位于同一分配但不重叠的张量仍允许。其他情况用旧路径；不改 RMS 前向、LayerNorm、反池化和 GEMM。新增 `vkdnn.rms_backward` 覆盖融合边界、原回退、同一分配中不同 offset、重叠拒绝及 guard。

隔离 RTX 5090 B50：原 Vulkan 53.302/53.268 µs，新 Vulkan 45.996/46.212 µs，strict FP32 CUDA 51.956/51.872 µs，0.885×/0.891×，各省 7.306/7.056 µs。隔离 A/B Debug 同步各通过 16 项，输出逐位一致。正式 A 保留已验收的反池化 DLL，B 仅叠加 RMS；53 个旧 shader 完全一致，新 shader 的 CMake、MSBuild 与冻结隔离模块一致。正式 SwiftShader CPU 同步验证 A/B 各过 16 项、逐位一致，并确认目标分派从三次降至两次。正式 RTX 5090 双配验收通过：原 Vulkan 53.252/53.310 µs，新 Vulkan 46.174/46.308 µs，对 strict FP32 CUDA 51.978/51.856 µs（0.888×/0.893×），各省 7.078/7.002 µs。前向控制 7.606→7.574、7.584→7.576 µs；A/B Debug 各 16 项、输出逐位一致，无 Vulkan 同步验证错误。已确认减少分派和逻辑中间访存，但没有测得各自硬件成本。证据见调用工程 `temp/gsa-rms-dx-fusion-044349` 与 `temp/gsa-rms-dx-production`。

### 等形连续乘法：加权交叉熵反向候选未保留（2026-12-10）

候选仅优化等形连续 FP32、传播 NaN、α1=α2=1/β=±0 的张量乘法；差分、`weight.d()` 和两次分派均不变。隔离四配通过；正式 RTX 5090 Debug A/B 均通过真实签名、尾部、不对齐向量偏移、同址/部分重叠、回退及 NaN/Inf/±0，同步层无错误。两套构建的新模块与隔离 SPIR-V 相同，56 个旧模块不变。

正式完整梯度四配的新 Vulkan/CUDA（µs）：14.576/13.534（1.07699×）、14.568/14.598（0.99794×）、14.558/14.534（1.00165×）、14.534/12.976（1.12007×）；四个绝对时间均 ≤14.9556 µs，但第四配超 1.10×，未达整体平价。原 Vulkan 四窗 15.232–15.334 µs。55 个控制签名/220 个配对中有一个超线（`sigmoid_ce_dx` 7.496/6.710 µs，1.11714×）。不重跑、不归因于未测硬件成本，撤回本步，保留通过验收的 RGB/RMS/反池化/TN。正式日志见调用工程 `temp/gsa-ce-flat-production`。

### 算子性能验收：同语义不超过 1.10×

按实际网络的算子签名逐项验收：卷积、激活等对 cuDNN，GEMM 对 cuBLAS。固定数据类型、数学模式、转置、布局、步幅、alpha/beta、原地语义和批量；纯 FP32 对照不启用 TF32。RTX 5090 Release 预热后做原版/候选/候选/原版交叉，按 GPU 窗口中位数比较，两轮候选均须 ≤1.10×，已有达标签名不得产生可重复退化；正确性单独用 Debug GPU 与参考结果验证。CPU 提交、选型、传输和完整轮另列，不代替算子验收。先按实际调用次数乘以单次超预算时间排序，再用匹配签名复测历史未达标项，不用算子平均掩盖慢项。

首批为 GSA 注意力 FP32、D50/T256/batch 50。批量 32×32 分块改为连续 32 行线程复用同列的 B 值，每线程仍算 4 个输出，单输出归约顺序、共享容量和非批量 TN 不变。前/反向整块 66.86–66.99/143.82–143.96 → 62.62–62.86/134.68–134.93 µs；六个 GEMM 都有收益，batch 32 同向改善，batch 8/16 未见可重复退化。Debug 同步验证通过，新增 TN 的行、列及 K 尾块回归。转置 B 的填充、异或重排、内循环换布局，以及完全展开、显式 FMA、128 线程与双累加器均未作为生产改动保留。

| 未达标签名 | 当前 Vulkan GPU 耗时（µs） | 预算（µs，约） |
| --- | ---: | ---: |
| GEMM NT `dK/dV` | 17.53–17.72 | 16.0–16.3 |
| GEMM NN `Y/dQ` | 25.53–25.70 | 18.6–18.7 |
| GEMM TN `scores/dP` | 24.59–24.67 | 18.6–18.9 |
| softmax 前向 / 反向 | 12.55–12.57 / 13.03–13.04 | 约 8 / 9.5（CUDA 窗口有波动） |

第二轮只改 NT 的 B 协作加载：每 32 个线程从单个归约位置连续读取 32 列，改为从四个归约位置各连续读取八列，减少同一共享内存 bank 上的不同地址写入；共享布局、归约顺序和 NN/TN 路径不变。无门槛时 batch 8 回退，因此只在至少 512 个工作组时使用新加载顺序。最终 batch 50 的 `dK/dV` 从约 36 降至约 28.0 µs，完整反向从约 135 降至约 119 µs，仍未过 1.10×；batch 32 同向改善，batch 8/16 未见可重复回退。Debug GEMM/注意力同步验证通过。四列及十六列的方案未保留。后续优先测试改变 NT 的输入复用和输出分块，随后对照 NN/TN、softmax。卷积的历史超预算项独立复测，不把其他模型或 batch 的数据算进 GSA。原始四批 ABBA 记录在调用工程 `temp\gsa-attention-opt` 的 `1p1-pair-*` 和 `1p1-nt-pair-*`；本轮不部署训练 DLL。

NT 专用行对微核保留 32×32 输出分块，同一线程计算相邻两行和四列，通过 `vec2`/`vec4` 共享加载提高输入复用；沿用 512 工作组门槛和八列协作加载。batch 50 的 `dK/dV` 从 27.91–28.16 降至 17.53–17.72 µs；配对复核最差为严格 FP32 cuBLAS 的 1.212×，**尚未验收**。batch 32 从 22.39–22.42 降至 13.74–13.90 µs；batch 8/16 未见可重复退化。Debug 同步验证覆盖奇数尾块、padding、NaN 和双 β。移除整块 K/N 保护及尾行提前跳过两种候选均无可重复收益，已撤回；剩余差距没有归因于具体硬件瓶颈。原始记录在调用工程 `temp/gsa-attention-opt/nt-dataflow` 和 `temp/gsa-attention-opt/nt-dataflow-r2`。未部署。

第三轮（RTX 5090，batch 50）未保留新实现。按两列分组遍历输出块，dK/dV 为 17.635–17.811 µs，同场原版为 17.464–17.653 µs。独立探针的两段 Split-K 由同场单段 16.565–16.675 µs 上升到 18.984–19.005 µs；部分积单测 16.371–16.485 µs，合并单测 2.403 µs。探针不是生产路径，不跨探针比较绝对耗时。两项均测 batch 8/16/32/50；结果只排除这两个候选，不能据此判定硬件瓶颈。原始数据：调用工程 `temp/gsa-attention-opt/nt-dataflow-r3`。

第四轮（RTX 5090，GSA NT 行对）：单独特化 K 未见稳定收益；组合特化 K、lda、ldb 和列块数后，实际 vkdnn 路径两组 batch 50 ABBA 的 dK/dV 为 17.341–17.509 µs，同场原版 17.579–17.707 µs，候选最差仍为严格 FP32 cuBLAS 的 1.200×。batch 32 无收益，8/16 走原路。不同描述符交错的 Debug 同步验证通过；首次创建特化管线为 40.160–46.194 ms。收益不足以保留变体缓存，已撤回并重建，不计为生产提速。原始数据：调用工程 `temp/gsa-attention-opt/nt-dataflow-r4`。

NT 寄存器分发隔离试验未保留：B50 的 dK/dV 从 17.507–17.715 µs 退至 26.040–26.341 µs，同场严格 FP32 cuBLAS 14.621–15.267 µs，最差 1.793×；B32 回退约 49%。四批 ABBA/BAAB 未通过；Debug GEMM 和 local_attention 同步验证通过。只能排除这版寄存器分发，不能据此认定 shuffle 是唯一瓶颈。原始数据：`temp/gsa-attention-opt/nt-register-distribution/run-20261210-035440-919`。

实际 GSA FP32 batch 50 的 NN 路径采用 32×32 输出块、每线程相邻两行 × 四列，B 由线程按列连续协作加载。`Y` 从 25.624–25.731 降至 16.432–16.483 µs，同场严格 FP32 cuBLAS 为 16.939–17.003 µs（最差 0.973×）；`dQ` 从 25.693–25.829 降至 16.605–16.648 µs，cuBLAS 为 16.936–17.051 µs（最差 0.983×）。相同输出分工改用跨列加载更慢，未保留。batch 32 改善但未稳定过线，batch 8/16 保持旧路。Debug GEMM、local_attention 同步验证通过；不能据此把差距归因于特定硬件单元。复核记录在调用工程 `temp/gsa-attention-opt/nn-row-pair`。

TN 同样采用行对输出所有权，并将末个 K 分块的计算限于有效归约项。当前 32–64 长归约、至少 2048 个 32×32 输出块及满足设备资源时才选用；不列举固定网络形状。生产 ABBA 与补测中 batch 50 `scores` 从 24.685–24.781 降至 18.739–18.893 µs，同场严格 FP32 cuBLAS 为 16.952–18.872 µs（最差 1.114×）；`dP` 从 24.661–24.888 降至 18.891–19.059 µs，对 17.125–17.616 µs（最差 1.103×）。有可重复收益，但两项都未达 1.10× 验收；batch 32 两项实测最差不超过 1.013×，batch 8/16 仍用原路径。Debug GEMM/注意力同步验证通过。仅省去最后一次共享内存屏障的候选未改善，已排除。证据在调用工程 `temp/gsa-attention-opt/tn-prepared`，未部署。
TN 大网格路径新增 K 轴 `vec2` 读取；仅在偶数 K、A/B leading dimension、批步幅和起始偏移均成对对齐时使用。若 M 和 C 的 leading dimension、批步幅、偏移也均为偶数，则对每列成对输出；β=0 不读取旧值。奇数 M 或 C 不对齐时继续标量写回；A/B 不对齐时保留现有标量行对核。≥2048 工作组及原设备限制不变，B8/B16 普通 `gemm_batch` 不变。

隔离联合候选首轮 B50 达到平价，但 B16 自身 CUDA 窗口倍率控制判失败，记录保留。随后单独冻结协议，B8/B16 逐路 dispatch 哈希、网格、push constants 和输出逐位一致；相邻窗口用双方 CUDA 中位数算术平均作共同分母，无新增跨线或重复 ≥2% Vulkan 回退。B32 快 9%–11%；B50 `scores` 16.837–16.976 µs 对 17.099–17.344 µs（最差 0.992×），`dP` 16.883–17.056 µs 对 17.248–20.600 µs（最差 0.979×），对旧 Vulkan 均省至少 1.89 µs。原始窗口：调用工程 `temp/gsa-attention-opt/tn-control-validation/run-20261210-050542-681`。正式版 Debug 同步验证通过并记录四条真实 GPU dispatch。B50 `scores` 16.795–16.912 µs 对严格 FP32 cuBLAS 16.912–17.355 µs（最差 0.997×），`dP` 16.869–16.987 µs 对 17.437–17.589 µs（最差 0.974×），八对均低于 1.00× 且对冻结生产基线快 1.901–2.099 µs。B8/B16 的 dispatch 和八路输出逐位一致；共享参考无新增跨线，无重复 ≥2% Vulkan 回退，B32 加速 9%–11%。保留优化。正式记录：`temp/gsa-attention-opt/tn-vec2-production/run-20261210-051241-942`。未运行整训。

### 算子优化的形状与命名约定

- 新增或改写的微核按算法和数据流命名，例如 Winograd 局部融合、分片归约；不要把网络名或输入张量尺寸写进文件名、模块名或选择条件。
- 张量维度来自描述符或由描述符生成的特化常量，网格和索引由实际尺寸推导。保留必要的核尺寸、步长、对齐、工作组资源和索引上限；性能适用范围用可解释的工作量条件表达，与通用路径实测选优。
- 迁移旧专用实现时，不把改名当作形状泛化，也不直接删除依赖固定布局的保护条件。先改索引、分片和资源计算，再验证原形状、范围内相邻形状和回退分支。

本轮三个 Winograd shader 按算法重命名，生成的四个 SPIR-V 模块字节不变。5×5/s2 按核行拆分的权重梯度改用实际空间配对数判断是否足以给每个分片至少一个工作组的工作量，保留设备网格限制和选优。四个内置形状及额外矩形奇数尺寸和小工作量回退在 Debug 同步验证下通过；两轮算子配对中 H128/K64 的权重梯度约 33 µs，仍为 cuDNN 的约 1.20×。未测整网。

### 下一轮目标：清零生产算子的固定输入形状

范围为 `src/core` 的算子分发、特化参数、工作区和自动选核，以及 `src/ops` 的生产 shader。测试和实验描述符可以保留具体形状；卷积核尺寸、stride、Winograd 变换阶数、工作组和向量宽度等算法常量不属于待清理项。单点性能白名单不能改写成等价的单点区间。

| 待验收 | 已知入口 | 清理要求 |
| --- | --- | --- |
| GEMM | `gemmBuffers`、窄输出 NN/TN、短归约 NT、末级归并 | 由 M/N/K 推导索引、尾块、分片、工作区及网格；覆盖 N/K 两侧相邻尺寸。 |
| 直接卷积 | `convolutionCandidate`、直接分块与分通道 dx | 清理 RGB 5×5/s1 和 s2、首层条带、3×3/s2 及 stage 51 的单形状选路；宿主和 shader 不得分别推断不同网格。 |
| Winograd | 局部融合前向/dx、F(4,3)、融合与配对 dw | 清理 N/C/K、H/W、tile 数、权重偏移、分片数与网格的固定网络值；按描述符推导并验证最后一片。 |
| 其余算子和诊断 | 全量扫描 `src/core`、`src/ops` | 检查别名、宏、派生常量和形状表，不只查显式等号；逐项记录是已迁移、算法必要还是不可达旧代码。 |

**验收顺序：** 先记录各路径基线；逐族迁移并记录文件、旧限制、新条件与实际选路；每族验证原形状、相邻及尾块形状和回退，覆盖双 β、NaN 语义、48/64 等分块边界以及尺寸/资源上限。以 Debug 同步 validation 和参考结果验证正确性，以两轮 Release 算子配对确认原有签名不发生可重复退化；已有 Vulkan/CUDA ≤1.10× 的签名不得因改造掉线。最终逐一复查固定形状命中，仅当所有生产路径均无固定输入形状、相关回归通过时关闭目标。未完成的项目标为未验收，不测整网或替换训练 DLL。

**首批验收（2026-12-08）。** 三条 GEMM 微核改用描述符特化列数或归约长度，按实际尺寸计算尾列、分片写入与归并网格；保留固定容量的共享临时缓冲，按实际部分和大小判断是否适用。直接动态索引曾使 1024×8×1024 TN 约从 6.3 升至 9.2 µs，特化后回到 6.24–6.34 µs。5×5/s2 两路 dx 改用整组宽度对齐与通道工作量选路，由宿主传入分路特化并完整处理奇数 K；四个内置形状的双 β 最差 1.032×，矩形、奇数 K 和非整组宽度通过 Debug 同步验证。配对记录位于调用工程 `experiments/builtin-operator-matrix/shape-cleanup-gemm` 和 `shape-cleanup-direct-dx`。上述两处已验收；RGB s1、首层、3×3/s2、Winograd 和其余审计仍未关闭。

**后续迁移。** 3×3/s2 的短归约、RGB 权重梯度和常驻权重前向分别按分片工作量、实际输出平面和共享容量选路；RGB 5×5/s1 的输入梯度由四个实现实测选优；首层 5×5/s2 的条带按描述符计算批步幅和行列，保留条带容量及 shuffle 的行对齐约束。Winograd 权重梯度由实际图块和通道推导分片。局部 F(2,3) 合并重复实现，F(4,3) 由描述符特化尺寸，要求空间为四的倍数且输出通道为偶数（`vec2` 权重布局），不足整组的图块和通道屏蔽写入。共享权重转置加载作为独立候选参与选优，不再用网络形状决定。偏置梯度以每空间分片的工作量选择向量归约，批循环读取描述符。编译期开关 `VKDNN_HXGD_F43` 保留原名以兼容现有构建配置。

**Winograd 验证。** 两个原始形状、矩形奇数通道、矩形 F(4,3) 末块和原大形状均通过 Debug 同步验证；前向、dx、dw 的双 β 输出与 CUDA 逐元素比较，最大绝对误差为 5.341e-5。两轮 GPU 窗口中位数比值取较差值，五个形状的最差项为 1.075×。用相同配置重测旧扫描库，N50/H32 前向由约 88–90 µs 降至约 80–81 µs，dx 约 73–75 µs、dw 约 93–95 µs，后两者与旧库接近。记录位于调用工程 `experiments/builtin-operator-matrix/shape-cleanup-winograd-final`。

**直接卷积验证。** 最终库复测四个 RGB 5×5/s1、四个 3×3/s2、首层显式 132 及两个矩形边界。所有形状通过 Debug 同步验证、双 β 数值抽查以及与 CUDA 的 Debug 输出逐元素比较，最大绝对误差为 8.535e-5。H64 RGB s1 的 dx 由旧扫描库约 127–163 µs 降至 85–104 µs；首层显式 132 的 dw 由旧实验库约 156–159 µs 降至约 137–138 µs。RGB s1 的 dx 仍为 1.83–3.69×，首层显式 132 的 dw 最差为 1.58×；3×3/s2 RGB C3/K64 的前向及 dw 最差分别为 1.47×、1.86×。这些是性能待办，不是固定形状例外。记录位于 `experiments/builtin-operator-matrix/shape-cleanup-direct-final`。正式覆盖数不变，未测整网，未替换训练 DLL。

**固定形状清理验收。** 复查生产分发、shader 与构建注册，合并重复的局部融合模块，移除未注册的旧前向 shader 和诊断中的 H8 过滤。保留描述符间的相等关系、广播单维、RGB 三通道数据流、核尺寸、分片粒度、向量对齐和设备容量约束；它们不是完整输入形状白名单。最终 13 项 Release CTest 全部通过。此处关闭的是固定形状清理，不是 CUDA 性能目标。

### RGB 5×5/s2 权重梯度：四通道核行归约（2026-12-09）

RGB 5×5/s2 权重梯度：核行路由保留原树，新候选在独立模块中合并四个输出通道的共享归约，避免影响前向及 dx 的共享内存占用。两轮窗口中 N8/H128/W128/K64 的 dw（β=0/1）由 32.860/33.146、32.960/33.216 降至 31.854/32.084、31.888/32.092 µs；相对严格 FP32 cuDNN 最差 1.153×，未过 1.10×。目标及 W126/K63 邻形状的 Debug 同步验证通过，三方向双 β 完整输出与同场旧库逐位相同。证据：调用工程 `experiments/builtin-operator-matrix/rgb-dw-window-20261209-a`。

### 3×3/s2 双位置输入梯度：分块判定 NaN（2026-12-09）

以前一轮边界分支优化为基线。K 特化的窗口接近基线，不保留。改为在协作加载时判定 NaN，工作组遇到 NaN 后使用原逐乘保护；两个位置均有效且尚无 NaN 时使用不收缩的 FP32 乘积。未限制乘加收缩的版本虽更快，但与基线不逐位相同，未采用。

最终 Release A/B/B/A、五窗中位数、双 β：H16/C256/K384 由 182–184 降至 159–161 µs；H32/C128/K256 由 185–187 降至 162–165 µs；H64/C64/K128 由 179–182 降至 162–166 µs。Debug 同步验证及 Release 卷积回归通过，三形状双 β 完整 dx 与基线逐位相同，另测矩形输入、非整 64 通道的末片以及权重和梯度 NaN 的传播边界。原始记录：`experiments/builtin-operator-matrix/stride-dx-precise-20261209-004949`。尚未达到 cuDNN 的 1.10×，不计新增达标签名。

### 3×3/s2 双位置输入梯度：移出内循环边界分支（2026-12-09）

stage 49 的两个输出位置是否有效在同一个 tap 内不随归约通道变化。将双有效、单有效及双无效的判断移到内层归约之外；无效位置仍跳过乘法，保持 padding 和 NaN 语义、有效位置累加顺序以及原工作组屏障。

同配置新旧库 A/B/B/A、五个 GPU 窗口中位数：H16/C256/K384 由约 195–197 降至 183–184 µs，H32/C128/K256 由 227–232 降至 186–188 µs，H64/C64/K128 由 194–198 降至 178–182 µs。三形状双 β 输出在新旧 Release 和新 Debug 间逐位相同；Debug 同步验证及 Release `vkdnn.cnn_backward`、`vkdnn.convolution` 通过。三项输入梯度仍慢于 cuDNN，正式台账不变。原始记录位于调用工程 `experiments/builtin-operator-matrix/stride-dx-valid-20261209-002715`；未测整网，未替换训练 DLL。

### 首层 owners dw 双缓冲条带（2026-12-07）

正式最新owners/stripe先非提权Nsight stage采样；owners真实每lane50batch×10sum，
循环两屏障，不是4096长链。仅dw改双slot条带及shared门槛5632→6144B，
保持128lane/64行partial/原求和树与FP32控制，普通寄存器预取不是真async。
ABBA双beta完整调用下降6.364447%/7.251653%，全部窗口分离；同轮strict dw
V/C=1.772161/1.789162，fwd=1.548256/1.427393，均未达1.10。
候选double/异常partial、Debug sync、97步、固定训练84项及43bin replay通过；
正式双配置重建、各三项相关CTest及各13公开验证完整退出0，27模块与候选一致。
GPUAV旧阻塞未解决，未部署普通DLL/测整网吞吐。报告与实际源、trace、窗口见调用工程
`experiments\hxgd-first-dw-pingpong-20261207-1635\report.md`。

### 首层stripe收尾合入（2026-12-07）

正式前向已从K8 patch供数改为4×8输出条带，仍K8权重及原tap归约次序；仅前向shader和
core shared门槛3072→3532B改变，owners dw及非首层不动。ABBA两beta所有窗口分离，
实测下降8.1100%/6.9155%，不因最终1.10目标未达而丢弃部分改善。
同轮strict fwd V/C=1.545563/1.438724；owners dw=1.877511/1.924509，四项仍未达。
正式Debug/Release CMake Tools构建及每配置相关五项测试通过，正式全量double/六异常/97步
退出0，Debug普通+sync通过，格式校验通过；全部27个候选生成模块与正式SPIR-V字一致。
GPUAV旧未退出测试为1510 Debug-fwd-sequence PID72556/shell18694，97行写完但无退出，
最后日志executing public algo=3，已停止。普通sync完整退出0；只能记录GPUAV特定退出阻塞，
不能证明具体析构/API根因或宣称全面通过。旧backward GPUAV Find device lost仍未解决。
保护DLL未部署，完整收尾证据见调用工程
`experiments\hxgd-first-fwd-stripe-20261207-1610\report.md`。

### 首层 K8/owners 正式整合及新 SIMT GEMM 否决（2026-12-07）

已在当前非首层组合上最小整合 `src/ops/convolution_first_fwd.comp`（2303 K8）和
`src/ops/convolution_first_dw.comp`（1809 owners），core独立路由保留旧shader及能力回退。
owners复用 `cmake/vkdnn.cmake` 脚本模式的 NoContraction/preserve生成链，
需FP32 preserve/128lane/5632B shared/12480组；前向精确目标需64lane/3072B。
generated不手搬，九个非首层模块未改，普通保护DLL不部署。
Debug CMake Tools 11项、Release相关5项通过；两配置全量double、异常/97步及固定六步
84项和43bin replay通过。Debug普通+sync通过；前向GPUAV+sync 97步检查点写完但进程
>40分钟不退出，已停止并留证，不报通过。既有完整backward GPUAV Find device lost未修。
本轮strict完整fwd双β V/C=1.669/1.545、dw=1.895/1.928，均未达≤1.10。
隔离新16×16/K32 dw SIMT GEMM完整ABBA慢344.55%/340.83%，失败不合入，不训练。
完整源码身份、窗口、验证限制见调用工程
`experiments\hxgd-first-production-20261207-1510\report.md`。

### 1310 合入后测试收尾（2026-12-07）

`experiments\hxgd-production-closeout-20261207-1450` 保存隔离复现及错误插桩证据。
`vkdnn-before.cpp` SHA256 为 D85934F8…27A5，与合入前 before.csv 一致；
before.csv 中除 core 外的全部现有源码均逐项哈希相同。复制工程至隔离目录，
仅该目录恢复旧 core，fwd/dx generated 改回由原 convolution_fwd_local.comp 生成；
相同 VS18/x64、Vulkan SDK 1.4.363、WINDOW_TIMING=ON，CMake Tools 实际构建
Debug/Release，两配置旧 convolution_test.cpp:67 均复现。
这是首个 shape 的 CROSS_CORRELATION、groups=1、dilation=1 已支持
IMPLICIT_GEMM，却仍要求 NOT_SUPPORTED 的过时测试，不是 Find 排序问题。
公共测试按已支持描述符检查 SUCCESS/零 workspace，其余检查 NOT_SUPPORTED/输出不变，
不改实现或数值阈值。正式 Debug/Release 经 CMake Tools 显式列出全部测试，各 11/11 通过；
空参数调用曾因工具额外空测试发现返回 -1，最终显式列表调用均返回 0。

完整 backward GPUAV+sync 仍不能宣称通过：未插桩旧 core 同配置复现 Find:270；
仅隔离错误路径插桩进一步证实旧版和现版同为 H32 dw selector=308、stage=31
在 vkWaitForFences 返回 VK_ERROR_DEVICE_LOST(-4)，不是返回算法数量、排序或数值比较断言。
对应 convolution_implicit_backward.comp 的 SHA256 699D03DD…37F9 与 before.csv 一致，
该路径不涉及新 paired/fused shader。无 VUID 不能当作通过；这是同配置基线失败。
额外逐候选打印的插桩两次通过，说明插桩会扰动复现，不能拿这两次覆盖原始失败。
已确定设备丢失位置，但尚无驱动/设备故障转储，不能进一步断言是 TDR、驱动缺陷或
shader 越界；未通过关闭候选、放宽断言或修改超时掩盖失败。
正式 core/shader 未回退覆盖，设置/preset 原字节恢复，两保护 40AF DLL 未变；
无部署、提交、git diff、提权或并发 GPU。

### 1310 非首层组合正式源码合入（2026-12-07，未部署）

按用户授权将 `C:\project\will-extension2\experiments\hxgd-h32-dx-index-final-20261207-1310\B`
的已验收非首层组合合入：H32 fwd/dx producer 分类 F、H16 fwd/dx 局部融合、
H32/H16 dw paired、H16 原 50 片 fallback，以及 H32 dx F(4,3) 最终整数地址提取。
用户接受历史 strict algo5 H32 dx 约 1.11–1.13；不将其写成已达到 ≤1.10。
合入前正式 git status 为空；按读取/脚本逐块对照，没有整份覆盖 core。
隔离基线附带的首层 microtile、original_shuffle 和改写 shuffle 均未合入，
正式首层前向及现有 subgroup shuffle dw 原文件/路由保留，故不宣称整个 DLL 与隔离 B 等价。

所有新 include 均由 CMake 从 GLSL 生成，不搬运 generated。
`cmake/vkdnn.cmake` 的脚本模式重现 F43 的 glslc -O、逐 OpFMul/FAdd/FSub
NoContraction、FP32 SignedZeroInfNanPreserve、SPIR-V 1.5 重组及 Vulkan 1.2 验证。
九个非首层生成模块逐字节匹配 1310 B，Debug/Release 共用该可复现生成链。
`VKDNN_HXGD_F43=OFF` 可编译关闭 F43；设备不支持 FP32 preserve、288 lane、
27656 B shared 或 1400 个 X 工作组时回原分类 F23，H16 和 paired 仍各按资源门槛回退。
库不解析实验 INI；实验驱动使用绝对 INI 路径，编译控制不是运行时 INI 项。

本轮使用现有 CMake Tools Build/CTest（Debug 优先），不是手动 MSBuild 替代。
两配置各 10/11 测试通过；唯一失败仍为旧 convolution_test.cpp:67 的
IMPLICIT_GEMM NotSupported 断言，未改阈值或修无关断言。
新增正式前向/dx H16 全量 double/alpha-beta 回归。五目标 Debug/Release 完成
全量独立 double、异常、97 步/累计及资源合同；Debug 实际加载 Khronos/GPUAV/sync，
无 VUID/Validation Error/SYNC-HAZARD。旧 H16 fwd 驱动同时开 contracts+semantics 会在
pending free 后使用空输入（error=3），保留失败证据；正确地将两种模式分进程重跑均通过。
最终完整 backward 套件在额外 GPUAV 插桩下 Find:270 返回失败（无 VUID）；
普通+同步 validation 完整套件通过，五目标独立 GPUAV+sync 合同通过，
不将其写成完整 Find 套件 GPUAV 全通过。编译 OFF 已实际构建并通过全量 dx double，
API dump 为 40/3200 分类 F23；恢复 ON 后由 CMake Tools 重建成功。
Release API dump 核验实际新路由，非仅检查 DLL 中存在模块。

复用 1310 固定 300 样本/初权/loss_weight，原 F23 参考与正式 Release 六步 trajectory、
paired 共 84 项零超阈值/NaN/Inf；独立 replay 全 43 bin 哈希相同。
首层不同明确限制为原阈值数值等价，不要求对隔离 1310 训练逐位相同。
证据目录：`C:\project\will-extension2\experiments\hxgd-production-merge-20261207-1430`，
包括 module-match.csv、route-*、两配置目标日志、fixed-training、格式及保护库身份。
仅更新正式源码和诊断构建；两普通保护 40AF DLL 未替换，无部署、提交、提权、
并发 GPU、整网吞吐测试或失败候选晋级。历史累计数学误差限制继续有效。

### H32 dx单分量4×4消费候选实际失败（2026-12-03，未接回生产）

主工程`experiments\hxgd-dx-consume4x4-20261203-1810\report.md`：隔离1708预变换dx核心，原256lane每lane四分量2×2=16sum→单分量4×4=16sum；工作组16channel×16tile×16分量、C8/C50顺序、24KiB shared与global生产布局不变，源码操作数读取减半但异常mask消费/输出所有权重排成本整体计入。原生产dx无-O，A/B同选项；串行ABBA每版两进程30热256连续10窗口，GPU117.081975→139.147075µs（慢18.8459%，范围分离）。全2560000独立double原阈值及原production bitwise均通过，Debug真实validation无VUID；只有限输入，不冒称预变换binding支持通用异常fallback。性能未过≥10%门槛，停止，不接回独立生产融合pipeline、不训练、不盲试第二候选。源码/SPIRV/exe/INI/40窗口/bin/恢复身份隔离保留；两保护40AF及CF709/Debug诊断DLL和生产源码不变，H32 fwd/dw、首层shuffle、FC/copy均不动，无部署/git diff/check/提交/提权/代理/并行GPU。

### 首层dw packed同组织CUDA/Vulkan配对诊断已执行（2026-12-03）

主工程`experiments\hxgd-packed-simt-pair-20261203-1722\report.md`：原packed shader、隔离core/generated及原merge保持，独立CUDA float SIMT移植64lane/64split/20sum/50position及两六级shared树。V/C/C/V各两进程30热256连续10窗口，核心V/C238.879/234.145µs，完整partial+merge241.899/237.086µs，范围重叠，无CUDA显著领先；历史strict92µs不作同算法证据。全部240000partial及3750输出独立double原阈值通过、跨端bitwise一致，Debug实际普通/同步validation无VUID。原SPIRV无NoContraction/denorm控制；CUDA fmad允许、FTZfalse而实际SASS为FMUL/FADD无FFMA，不宣称机器指令等价。CUDA core40寄存器/5120B声明shared/零spill，V资源未知，不推硬件归因。CPU pack及上传成本明确窗外单列，非生产优化。唯一下一建议为独立新的外积所有权组织研究，未实施；所有生产源、两40AF/当前CF709/Debug诊断DLL保持，无部署/提交/提权/并行GPU，旧优化全部保留。

### 首层dw / H32dx 三层成本诊断（2026-12-03，非生产提速）

主工程`experiments\hxgd-cost-decomposition-20261203-1708\report.md`：独立core原字节副本及诊断shader，两个串行反序进程30热256连续10窗口。首层dw预pack核心/原shuffle partial/完整partial+merge GPU266.040/259.588/263.006µs；H32dx同Winograd预变换核心/原localInput/stage21+核心118.869/121.042/122.854µs。核心范围重叠；每次prepare的完整替代307.713/136.888µs稳定更慢，不把packing免费或层差称exclusive加载成本。全3750/2560000独立double原阈值、变体前后全bitwise一致、Debug实际GPU明确加载validation无VUID。最终两layout SPIRV逐字节匹配生产；早期宏/绑定/编译模式错误留证并全部重跑。未取得寄存器/spill/SASS，不归因硬件；唯一下一建议仅首层packed同结构双后端移植诊断，未实施。生产源/两保护40AF/当前CF709及Debug诊断DLL均未改，无部署/提交或第二生产优化，保留首层shuffle与H32全部融合。

### 正式卷积对照目标：strict FP32 cuDNN（2026-12-03）

后续以固定FP32、不使用TF32/Tensor Core的cuDNN为卷积优化对照，旧默认CUDA结果不作strict基线。本轮仅基线，不改kernel/默认shape门槛/框架/cuBLAS默认。复用现有独立operator harness FMA路径，Find前CUDNN_FMA_MATH、仅成功math3候选、同descriptor实际execution及窗口前后math3/compute FLOAT查询，无fallback；配置非硬件指令trace，本轮无指令级证据。

主工程`experiments\hxgd-strict-fp32-20261203-1638\report.md`保存全证据：当前CF709DFF…7EAE9、串行V/C/C/V两进程每版、30热256连续10窗口。V/strict C完整GPU均值µs首层dw259.857/92.319，H32 fwd121.119/102.113、dx121.299/69.356、dw152.233/122.500；首层fwd及H16/H8三方向/残差beta1完整表、算法差异、原始CSV/INI/hash保留。dw全权重及fwd/dx各513样本独立double原阈值0失败，非全量/长期累计/全训练证明；H32 dw与H8范围重叠不作稳定胜负结论。仅隔离harness和直接文档改变，两40AF保护DLL、诊断DLL、框架默认、原后端源码/首层shuffle/H32三融合均保持，无部署或kernel优化。

### 首层dw subgroup shuffle空间复用已实施并保留（2026-12-03）

主工程`experiments\hxgd-first-dw-shuffle-20261203-1604\report.md`：唯一独立shader/pipeline，仅精确首层132目标，运行时查询compute subgroup BASIC/BALLOT/SHUFFLE及size能力；ballot保证交换源活跃，shuffle真实logical lane身份验证邻接，不假定local lane等于subgroup invocation。E/O跨q复用及边缘direct halo，保持64lane/64split/20sum/50项、原树/partial/merge、padding跳乘、NaN规范化及alpha/beta，不改原dw shader和H32/FC/copy。

本轮完整串行ABBA每版两进程30热256调用10窗口，GPU **347.5860125→260.4197375µs，下降25.077613%**，范围[341.0105,350.93125]/[251.08125,265.617375]分离，Find独立均选132。Debug优先全3750独立double原阈值、42 alpha/beta组合、padding/非有限/有限overflow、97beta0/逐调用beta1及独立变化X/dy、pending free/reset/同步、两配置显式validation通过，已比较快照全bitwise一致。六步本轮A/B轨迹、paired84项及独立replay（含最终DLL）全bitwise，非长期收敛或整网性能证明。两配置backward/forward/gemm/window_validation通过，新增首层双padding边缘稀疏double回归；历史累计数学和旧convolution断言未修。最终诊断Release CF709DFF…7EAE9 /Debug6C60210B…0E679，preset原字节恢复，两保护40AF库未写，无普通DLL部署。限制、所有原始窗口/源码/INI/DLL/训练/hash见报告；未测CUDA或声称整网稳定1.2。

### 首层dw唯一行环候选已实施，性能失败撤回（2026-12-02）

主工程`experiments\hxgd-first-dw-execute-20261202-0800\report.md`：原132异步有界NGFX成功，960QMD/两个shader规范化SPIRV身份对应op16+8。partial占99.5524%采样，Wait33.4745%/Long Scoreboard28.9665%；实际register/shared分配、spill/bank/occupancy未取得，不作硬件根因结论。唯一独立75存80tap×K16/128lane/128连续片/行环候选包含指数guard及sticky、异常旧132拓扑重算，完整ABBA各两进程30热256连续10窗口，GPU **344.5087375→969.754075µs，回退181.488964%**，范围完全分离，已撤回，不扫描第二候选。

初次scratch片数赋值误入分支造成1875输出失败已定位修复，失败CSV保留；修复后Debug全3750 double原abs2e-4/rel.003及alpha.7/beta0/.5/1通过，候选显式validation无VUID，Release四性能进程前后全量通过。3601输出非bitwise、max A/B差.000396729，原判据0失败。**因性能硬失败提前止损，候选异常/overflow/guard阈值、97步变化累计、生命周期及非目标H32专项未完整验收，未运行短训练，不能称全矩阵通过。** GLSL/C++格式和SPIRV验证通过；源/CMake/preset原字节恢复、删除新shader，保留旧全部优化和脏修改。恢复Debug/Release backward/forward/gemm/window_validation及首层显式层专项均通过，旧convolution67预存断言未修。最终诊断Release DA142FA8…6FA95 /Debug F9445094…78FAD，两保护40AF库未写，preset恢复；完整失败产物和限制见报告。无部署/提交/提权/并行GPU或整网1.2声明。

### 首层dw数据流研究：唯一行环外积候选，未实施（2026-12-02）

主工程`experiments\hxgd-first-dw-research-20261202-0741\report.md`：真实API/Find/core/op16→8链核清131/132为本库扩展枚举及selector，32/64片、partial.nan为片数。历史2026-12-01选132、完整343.209µs/默认CUDA85.131µs，不是本轮新测。旧4K×5tap已有二维复用，partial960KB；源级读取1.392454GB非DRAM计数，无硬件证据不认定根因。

比较三架构后唯一待授权候选：全C3×25tap存80×K16输出所有权、128lane10sum、64空间样本整行、5行输入环驻留、128个连续25行分片、512CTA、partial1.92MB确定性merge。CPU精确请求82.604MB；含保守指数异常guard为12,924B shared/29,696 CTA级barrier（merge另计），代价约2.94GB shared操作数读取、1600项长链和73.24%输出利用。非新Split-K或重复259/260微块，报告含已有失败/一手来源及完整成本。

归约顺序改变不承诺bitwise；padding必须跳过，alpha/beta、NaN/Inf/finite-overflow需保守guard及异常权重按旧132拓扑重算，不以零乘Inf替代。具体Debug全3750 double原阈值/异常/累计/生命周期/validation、完整串行ABBA≥10%且范围分离、真实六步84项回放及停止标准见报告，均为未来验收而非已通过。仅文档/CPU模型，无实现/编译/GPU实验；两保护40AF库未写、原脏修改保留，未git diff/check/提交/提权/部署。

### H32 dx局部Winograd融合与本轮累计整网评估（2026-12-02）

主工程`experiments\hxgd-dx-local-20261202-0040\report.md`：先核论文4.2及真实op1交换通道/输入权重、2-padding、stage21翻转8-tap映射，独立dx宏SPIR-V复用16通道×16tile/256lane/24KiB局部融合，精确N50/C50/K50/HW32/3×3s1p1d1/cross-correlation/selector5门槛。保留小权重变换及原scratch容量/生命周期，去掉stage20，不改变既有fwd/dw/FC/copy。完整串行ABBA各两进程、30热256连续10窗口：GPU185.898825→121.24030625µs，下降约34.78%，范围[179.1545,190.456125]/[118.88325,125.2735]分离；H16/H8重叠，保留候选。

Debug优先全2560000 dx double原abs2e-4/rel.003、alpha beta/尾通道/padding/异常/overflow/97beta0/逐调用97beta1、独立变化dy及权重稀疏序列、pending free/reset和最终两配置显式validation通过。全92.16MB累计检查点四版bitwise一致；历史97倍数学参考仍82失败、dw旧4失败未修。新增现有backward全目标double及beta0/.5/1，两配置forward/backward/window_validation、普通Release forward/backward/gemm通过；旧convolution第67断言未修。当前含fwd+dw的A对dx B六步真实record训练、paired84项及独立replay全部bitwise一致，不承诺长期数学/收敛或落盘计时性能。

隔离普通Release F2C8C918…627232关闭WINDOW_TIMING/PROFILE/LABELS，与同份当前框架默认CUDA串行V/C/C/V/V/C各三进程、batch50/2000groups/20epoch。epoch3–19 trained V/C=.128494865/.120881618s、整epoch=.167052549/.152163959s，比1.062981/1.097846；最慢V/最快C轮均值比1.206227/1.201947，**不能称稳定≤1.2**。完整120epoch保留，C末轮4行NaN不剔除、不专项追查，V无非有限；shuffle不确定、默认CUDA允许TF32非strict，不宣称精度或收敛等价。最终诊断Release CB14F8…4F4BC/Debug515FE7…28013，preset恢复，两40AF保护DLL未写入；无部署/git diff/check/提交/提权/并行GPU。早期快照被reset重建覆盖和paired缺x/y别名均定位修正重跑、失败证据保留，完整报告含身份/限制。

### H32前向局部输入Winograd变换已实验并保留（2026-12-02）

主工程`experiments\hxgd-fwd-local-20261202-0024\report.md`：独立shader精确N50/C50/K50/HW32/3×3s1p1d1/cross-correlation/selector22及24KiB/256lane能力门槛。输入局部变换→四分量2×2外积→逆变换输出片上完成，保留stage21小权重变换，跳过stage20全40.96MB输入变换写出。16通道×16空间tile/256lane/3200CTA，输入变换重复4次而非13块读全量变换；原C50顺序、异常direct fallback、alpha/beta、scratch容量偏移与生命周期保留。其他fwd/dx/dw及既有dw融合、FC/copy不变。

完整串行ABBA每版两进程30热256连续10窗口，Find均真实selected7，完整两dispatch及权重变换GPU186.5470625→121.2670625µs（下降34.99385%，范围[179.80125,190.8015]/[117.5075,124.336375]分离）；H16/H8重叠，不称严格零退化或整网收益。两配置全2560000输出double原阈值、alpha beta/异常/overflow/97beta0/逐调用97beta1/变化输入/pending free/reset及显式目标validation通过；全量检查点A/B bitwise一致。历史97倍数学前向本seed仍80失败、dw旧4失败未修，不称长期数学标准通过。

复制既有持久record300真实增强样本/初权重隔离回放，A为本轮含dw融合baseline，真实Net六步batch50连续active/backward/update及配对B，400输出/2273536梯度权重84项全bitwise一致、原阈值失败0、NaNInf0，独立replay再次通过。步骤含Find/落盘不可当训练速度，非will完整调度/长训。首次paired缺record别名失败已保留并修正重跑。现有cnn_forward新增目标double及非零beta回归，两配置forward/backward/window_validation通过；旧convolution断言不修。preset逐字节恢复，保护两40AF库未写；诊断Release B32560…3B6E3/Debug1057D8…93A43保留。未测driver寄存器/spill/bank，无CUDA补测或生产部署。

### H32 dw shared vec2 存储读取实验已撤回（2026-12-02）

主工程`experiments\hxgd-dw-vec2-20261202-0002\report.md`：唯一候选left/right改shared vec2[2048]，生产阶段每lane独占相邻通道对并一次完整写入，消费两个Workgroup v2float OpLoad替代四个标量load，真实glslc/spirv-val通过；36KiB shared/原三处barrier/result/数学补偿不变。SPIR-V不等于机器码向量证据，未测bank/spill/register根因。Debug优先及两配置22500全量原阈值/特殊值/生命周期/显式validation通过，single与累计检查点及变化序列baseline/candidate/恢复全bitwise一致；历史97倍数学及ideal FP32仍4失败，未放宽。

完整串行A/B/B/A各两进程30热256连续10窗口，融合→原32 GPU150.1345125→205.43025625µs，回退36.8308%，范围[148.488125,153.75625]/[203.22625,210.947875]分离；H16/H8范围重叠。仅撤回本步shader，保留既有融合；源/tests/CMake/preset全hash恢复，重建Debug/Release、cnn_backward/window_validation及完整显式层复验通过。按性能失败停止条件未跑六步真实训练，旧84项不能冒充候选训练覆盖；未采长trace/CUDA或部署。两保护DLL40AF…6825不变。完整所有窗口/INI/候选/DLL/失败日志保留报告目录。

### H32 dw 真实训练短回归与融合后热点取证（2026-12-01）

主工程`experiments\hxgd-train-profile-20261201-2330\report.md`：真实HXGD图像经原DataPreparerImage2增强后录制300样本，batch50六步真实Net forward/backward/SGD更新；相同初权重、每batch输入/标签及顺序哈希验证。A为去融合但保留NN/TN split及copy的241856…04D78，B为当前EFD931…F2A6，框架同份。各自演进轨迹与逐步同A权重配对两类对照，完整400输出、2273536梯度/更新权重84项全bitwise一致，max差0、原阈值0失败、NaN/Inf0；独立持久record回放再次完全一致。仅六步harness真实框架图，不冒称will完整调度、长期收敛或训练性能收益；步骤计时含Find/回读/落盘不可比较吞吐。

Nsight2026.4合法有界完整fusion→32采集，960QMD无重叠，仅两目标shader，捕获SPIR-V与当前generated一致；融合占97.779684%采样，Wait22.972619%、Long Scoreboard19.381910%、MIO12.529938%、Short9.323736%。548/556行shared相邻第二float读取合计20.299316%总样本且MIO集中，非墙钟/可扣除收益；真实寄存器/shared分配/spill/bank/cache仍缺失。唯一下一候选仅融合乘积内层相邻shared对vec2读取表达，保留数学/补偿/同步，本轮不实施、不盲改shader。保护两40AF库、诊断两库、preset及旧源文件哈希均未变；仅隔离harness构建运行，无生产资源改动或新增validation声明。初次遗漏extra/lr训练证据保留但排除最终结论，修正后全重跑。

### H32 dw 数值口径核清，恢复局部变换融合（2026-12-01）

详见主工程 `experiments\hxgd-dw-numeric-20261201-2316\report.md`。六版baseline/candidate及最终Debug/Release全部22500元素single和累计1/2/16/32/64/97次bitwise一致；每步实际FP32旧目的+CPU double贡献原abs2e-4/rel.003全通过，忠实FP32相加0 bit mismatch。历史97倍数学真值及ideal FP32仍4项失败：四项加法舍入误差为0，根因是允许范围内单次卷积误差重复传播，不是加法实现错误或仅正常舍入；完整失败位置/分解保留，未放宽阈值、不称该端到端标准通过。修正逐调用测试语义并新增现有cnn_backward目标97次测试。seed固定97步变化稀疏输入/混合幅值/小梯度对独立double、忠实FP32、数学累计及ideal FP32均通过，不冒称稠密训练。

真实Net每batch backward(clear_d=true)将keepWeight置0，卷积W.d()首次beta0，同图共享权重后续beta1，下一batch重置；前向graph不改变此反向路径。恢复精确独立融合shader/host/CMake，原stage32补偿和资源生命周期不变。Debug/Release目标语义/NaNInf/overflow/alpha0/非零beta/pending free/reset及显式层通过，cnn_backward/window_validation通过；旧convolution第67行仍失败。新完整串行ABBA GPU209.893294→149.318506µs（下降28.86%，范围分离），H16/H8重叠；不宣称全网收益或追平cuDNN。36KiB shared缺乏驱动资源/寄存器证据，不增加盲目优化实验。诊断产物仅build\stage30-deferred，主保护DLL和build\Release均40AF…6825未写入，preset恢复，旧脏修改保留；确定训练缺参考未执行。

### H32 dw 局部变换融合有性能收益，但未满足累计验收，已撤回（2026-12-01）

独立shader精确selector305/N50/C50/K50/H32/3×3s1p1门槛，64线程、8×8通道块、100slice及每32样本补偿/逆变换顺序不变；NCHW空间tile协作加载，16分量只在CTA共享，36KiB shared，不全量落地81.92MB变换；scratch维持原90.92MB容量/偏移及生命周期，最终原stage32仅一次alpha/beta与异常direct fallback。完整串行ABBA各两进程，GPU210.6565875→152.3127µs（下降27.6962%，范围分离），H16/H8范围重叠。但baseline/candidate两配置97次beta1原门槛同样4项失败、max0.135881，依用户“正确性不满足即撤回”要求恢复本轮源码/CMake/preset并重建Debug/Release，不豁免、不称全验收或保留优化。

22500全输出double、非零beta、padding/尾通道、97次beta0、NaN/Inf/alpha0、有限输入溢出、pending free/reset重建及目标显式validation通过；cnn_backward/window_validation候选及恢复两配置通过，旧convolution第67行均预存失败。独立溢出bench初次构建失败且运行旧exe，日志如实保留；修正后overflow-fixed-*才是有效溢出证据。所有原src/tests/CMake/preset哈希恢复一致，保护DLL40AF…6825不变；完整设计/资源/性能范围及失败源码见主工程`experiments\hxgd-dw-fused-f898b27c8c0f46d2addd3f3b704c3493\report.md`。无CUDA/训练或硬件计数结论。

### H32 dw stage30 CTA映射实验已撤回（2026-12-01）

仅精确N50/C50/K50/H32/3×3s1p1/cross-correlation及100分片，将每slice的7×7通道块改为紧凑2×2边缘收缩/蛇形映射，全部4900组双射枚举通过；只借鉴CTA局部性概念，不改shared地址、数学、累加顺序、异常、资源或同步。真实Find每进程选algo5/305，完整29→30→32串行ABBA，各版两进程/30预热/256连续/10窗口：H32 GPU201.5433375→202.0393375µs（+0.24610%），区间重叠，无收益，撤回并重建Debug/Release。H16/H8最小非目标回归区间重叠，不宣称零退化。

目标全22500权重CPU double原阈值、非零beta、边界/尾部、NaN/Inf、alpha0、97次beta0、pending free/reset重建及显式validation通过；97次beta1累计baseline与candidate Debug同样4项失败，max0.135881，日志保留，不称全验收通过。候选/恢复两配置cnn_backward与window_validation通过，旧convolution第67行均预存失败。全部原src/tests/CMake/preset哈希恢复一致，先前优化和脏修改保留，生产保护DLL40AF…6825不变。完整模型、真实映射、原始窗口/INI/源码/失败证据：主工程`experiments\hxgd-conv-cta-swizzle-0ba5f3bfa3914d5f9da899e7c3b460b1\report.md`。未采硬件计数、未测CUDA/训练，不声称bank/cache根因。

### 首层C3隐式加载地址常量化实验已撤回（2026-12-01）

真实Find选择公开algo3/selector1的专门op14，并非已有selector23的偏移预计算op15。唯一地址常量化假设以独立宏SPIR-V、精确N50/C3/H128/K50/5×5/s2p2/H64门槛隔离，保留原32×32/K8/shared/顺序及同步，无im2col/partial/bias融合。正式完整前向串行ABBA各两进程、30预热/256连续/10窗口，GPU187.010400→186.800300µs（-0.11235%），区间高度重叠，不满足保留条件，已恢复本轮源码/CMake/preset并重建Debug/Release，先前优化保留。初版误接未获选selector23的测量明确无效且留证，不混入正式结论。

目标10240000输出随机double原阈值、非零beta、边界/通道与归约尾部、Inf/NaN/alpha0在baseline及候选Debug/Release通过；cnn_forward/window_validation通过。旧convolution测试第67行NotSupported断言在候选与恢复均失败，不称全套通过。默认CUDA同批补测80.665725µs，非PEDANTIC，未全网训练或采硬件根因。完整全部进程GPU/host范围、失败证据及限制见主工程`experiments\hxgd-conv-first-address-013a6dc5a44844169a532328014ea6b0\report.md`；生产保护DLL40AF…6825不变。

### NN前向固定四路Split-K（2026-12-01）

新增独立`gemm_split_nn.comp`/pipeline，不改变原TN/通用GEMM资源。仅NN、n=50、(m,k)=(1024,1024)/(1024,800)/(128,800)、shared≥8320B启用；不扩大到其他NN。32×32输出/线程2×2/K32，A按NN列主序连续M合作加载，B连续K；四段尾零填，复用四路merge仅施加一次alpha/beta。复用原context首次固定1MiB gemmPartial及锁/队列/barrier/32批64槽/free/reset，不逐调用分配。alpha0/K0和范围外原路径保留，错误原样返回。

Debug/Release原4e-5 double判据、门槛/offset/ld/NaNC/随机alpha beta/同步目标、初版奇数跨段、97次NN/TN交替累计及pending free/reset重建、显式validation通过。三前向完整ABBA GPU30.584955/24.327975/24.274390→12.634755/11.511240/9.689211µs；两批范围分离，保留三个精确形状。非目标短项范围重叠且部分均值上升，不声称严格零回退。框架六大FC随机原阈值通过，默认CUDA参考允许TF32非strict。完整范围、身份及限制见主工程`experiments\hxgd-nn-splitk4-1924617821b740119b25db72516dd341\report.md`；原TN/gemm shader和preset不变，生产训练DLL未部署。

### H32前向Winograd两路C分片实验已撤回（2026-12-01）

仅N50/C50/K50/H32公开algo7试验独立两路C25 partial及合并逆变换，不改dw/stage30或FC。原10400组已不少，两路额外87.04MB partial、174.08MB读写及shared块7→8；完整路径串行ABBA为185.749275→266.491363µs，回退43.47%，故撤回候选，恢复源码/preset逐字节一致并重建Debug/Release。两配置前反向/window_validation及显式layer目标语义、跨批、pending free/reset通过；97次beta1累计原阈值失败保留，不能宣称全部累计数值验收通过。公开前向原本拒绝输入输出别名，不扩大契约。生产DLL未替换，旧stage22/stage30/独立TN/FC四路/异步copy保持。完整模型、限制、原始窗口及失败证据见主工程`experiments\hxgd-conv-csplit2-c5e61f0070b646b2a65840810ebc1ec5\report.md`。

### 固定四路大FC TN Split-K（2026-12-01）

仅TN且800<=m<=1024、32<=n<=64、1024<=k<=4096、shared>=8320B使用独立gemm_split/gemm_merge管线。保持32×32/256线程/K32布局，四段FP32 partial，第二dispatch合并并施加alpha/beta一次；beta0不读C。其余保留原路径，零alpha/K由原入口转k=0。门槛约束索引和scratch容量，首次命中分配固定1MiB context内部资源，不逐调用allocate/free或增长；复用原dispatch barrier、32批/64槽及reset/free完成边界，destroyContext按convolutionPartial标准销毁，错误直接返回。

Debug/Release GEMM原4e-5判据、window validation及显式layer通过，新增尾部/ld/offset、门槛、同步模式、97次交替形状累计、pending free回读及reset/recreate覆盖。两套六项串行ABBA大dx约28→14µs完整路径，CUDA同组织四路/当前TN/严格cuBLAS亦同场验证；非目标短算子区间重叠，不宣称严格零回退或全网收益。完整范围、资源限制及身份见主工程`experiments\hxgd-splitk4-c999656fcb864a30a1d937ec31d775ed\report.md`。旧gemm/gemm_tn/copy及此前脏修改不覆盖，生产训练DLL未替换。

### 独立大矩阵TN GEMM管线（2026-12-01）

`gemm_tn.comp`独立编译与缓存，只用于TN且m>=128/n>=32/k>=32、shared容量>=8320B；容量不足沿用原GEMM。K32连续加载与32×32输出微块不改变alpha/beta、offset/ld及尾块语义；零alpha/K仍走原路径。原gemm.comp及SPIR-V保持不变，不能将TN shared资源重新合入通用shader而影响NT、小M或copy。复用compute缓存与原同步/reset生命周期。Debug/Release随机double、门槛边界、大TN pending-reset重建及validation通过；同场ABBA dx改善，非目标路径未见可分辨系统性回退，详细范围与限制见主工程 `experiments\hxgd-fc-round3-9c2fc5bcbad04b43b399ff83059b863a\report.md`。

### 默认队列二维复制（2026-12-01）

`vkdnnMemcpy2D` 保持同步；`vkdnnMemcpy2DAsync` 参考本机CUDA 13.2签名，仅支持NULL默认stream、同设备D2D、四字节对齐且不重叠的范围。复用计算队列顺序与执行模式，free/reset/同步复制仍为完成边界；不支持的stream返回NotSupported。框架可使用异步入口避免每次拼接都排空队列，不得把同步API静默改成异步。Debug/Release GEMM和window_validation、实际框架validation已验证，详细证据在主工程 `experiments\hxgd-fc-copy-2a0062babace461e8fe1d1d7f76ecb44\report.md`。

- 优先做最小、完整的变更；公开 API 调整应同步更新实现、全部直接调用方、测试及文档。
- 使用现有 CMake 构建与测试，验证 C 头文件调用、动态库导出和真实 GPU 行为；无可用设备时明确标记 GPU 测试跳过。
- Vulkan 资源与同步改动应在 validation layers 下验证；错误参数、边界范围和资源生命周期需有针对性测试。
- 修改 C/C++ 头文件或源文件、CUDA 文件后，仅对本次修改文件执行 clang-format；本机规则为 `C:\project\_clang-format`，并用 `--dry-run --Werror` 校验。保持原编码与 BOM，不手工覆盖格式化结果。
- 本工程的 GLSL `.comp` 文件同样纳入 clang-format，按 C++ 语言模式及相同规则整理。可通过标准输入配合 `--assume-filename=shader.cpp` 强制采用 C++ 格式，再写回原文件；校验时使用同一语言模式和 `--dry-run --Werror`。保持 GLSL 语义、编码与 BOM，格式化后重新编译 shader 并运行相关测试；第三方只读参考快照不批量整理。
- GLSL 格式化必须覆盖 `RemoveSemicolon: false`（其余规则继承本机规则文件）：C++ 的分号移除会破坏 GLSL interface block 声明。使用 `--style="{BasedOnStyle: InheritParentConfig, RemoveSemicolon: false}"` 并将 `--assume-filename` 指向项目内的 `.cpp` 路径，使其继承 `C:\project\_clang-format`；格式化与严格校验使用相同参数。
- C++ 禁止嵌套或连续串联三元条件表达式；多分支使用 `if/else` 或 `switch`。
- 不静默吞掉错误，不更改与任务无关的行为，不覆盖他人的工作区变更。

### 首层前向内部块（2026-12-07）

固定 128×128 → 64×64、pad2、stride2 的 stripe 路径按工作组区分 84/128 个完全内部块；边缘仍跳过无效 tap，K8 与 alpha/beta 后处理不变。双 β ABBA 的 GPU 均值下降 10.89% / 8.91%；未部署默认 DLL。证据：主工程 experiments\hxgd-first-fwd-interior-r1\report.md。

### 首层 dW 双 batch 条带（2026-12-07）

首层 132 路径每次发布两条输入，共享内存门槛为 7168 字节；128 线程、10 sum、64 split 和归约顺序不变。完整入口 β0/β1 耗时分别下降 3.97%/4.62%，同场严格 FP32 cuDNN 比值仍为 1.6652×/1.7366×，未达到 1.10×，未部署普通 DLL。证明与回归见主工程 experiments\hxgd-first-dw-pairpub-r1\report.md。

### 首层前向内部块常量 tap（2026-12-07）

保留 K8、原累加顺序与边缘路径，只展开内部块寻址。完整前向双 β ABBA 下降 14.27% / 11.90%；同轮 strict FP32 均值比 1.165 / 1.130，仍未达到范围目标。横向 F(2,3) 候选因全 +Inf 输入失败未合入。证据：主工程 experiments\hxgd-first-fwd-constant-r1\report.md。

### 首层 dW 三输入通道共享 dY（2026-12-07）

精确形状的 132 路径将三个 C owner 合为 384 线程工作组，25,600 字节 shared、4160 组；保留每 lane 10 sum、双 batch 发布及原归约顺序。完整入口 β0/β1 比 pairpub 快 1.95%/6.73%，同轮 strict FP32 比值 1.645×/1.600×，仍高于 1.10×。不改常量前向、不部署普通 DLL。计数、尾组与同步证明、逐位检查与回归见主工程 experiments\hxgd-first-dw-c3pub-r1\report.md。

### CCCC FP32 索引算子

- 因果注意力使用 CCCC CUDA 的有限掩码值 `-1e9`，条件为 `k - q > pos_offset`；反向沿用按 K 维分组的 softmax backward，并按前向保存的偏移将被常数覆盖的分数梯度清零（包括整行都被覆盖的情况）。独立掩码管线每工作组处理一行，仅遍历需要写入的后缀，避免每个元素求行列坐标；行网格超限时保留原标量路径。RTX 5090 的 50×257×263 签名，部分掩码 Vulkan 6.926/6.961 对 CUDA 12.169/12.293 µs（0.569/0.566 倍），全掩码 7.286/7.283 对 12.396/13.907 µs（0.588/0.524 倍），两种均达标。
- Embedding 的有效 ID 按 CUDA 向零截断。反向在设备已启用 `VK_EXT_shader_atomic_float` 的 storage-buffer FP32 atomic add 时，每个有效元素执行一次 `OpAtomicFAddEXT`；其他设备保留原 32 位整数 CAS 回退。两条路径的重复 ID 累加顺序均不定。CUDA 对无效 ID 未做越界检查，Vulkan 输出零且忽略其梯度。Tile 对 WHCN 四轴取模，反向对所有副本求和，Tile/Embedding 只在 `keepWeight == 0` 时覆盖旧梯度，与 CCCC CUDA 一致。
- RouteSelect 保留 CCCC 原有的主机端 ID 校验，按分支分派。共享梯度的第一个分支应用 `keepWeight`，后续只累加。最近邻按独立整数高宽比例复制，反向求块内梯度和，并在 `beta == 0` 时不读取旧梯度。反平均池化包含除法和 NaN 过滤，不能作为等价替代。RTX 5090 的最近邻前向为 Vulkan 58.221/58.342 对 CUDA 43.166/49.747 µs（1.349/1.173 倍，未达标）；行分块候选为 60.064/64.395 µs，无收益，已撤回。反向两个 β 为 11.38–11.61 对 15.13–15.97 µs，均达标。RouteSelect 两分支前向 20.851/20.846 对 14.502/13.834 µs（1.438/1.507 倍）；共享梯度反向为 21.12–21.30 对 14.45–15.89 µs，均未达标。上述 RouteSelect 时间不包含框架主机校验，尚未归因 GPU 残余差距。
- Embedding 反向覆盖模式使用 Vulkan `vkCmdFillBuffer` 清零 dW 视图，不写同一分配的相邻元素。填充与 scatter 在同一命令缓冲区：先排序先前使用该范围的命令，再将写入对原子累加和后续读取可见；计时窗口包含清零。累加模式不填充，公开 `vkdnnMemset` 路径不变。8192×257 权重、B16/T257、重复 ID 的覆盖反向从约 330 µs（CAS）降至约 25 µs（原生原子加、标量清零），再降至约 14.50 µs（设备填充）。最终两次 Vulkan 14.502/14.501 对 CUDA 14.418/16.577 µs（1.006/0.875 倍），但另一批匹配测试中约 14.50 对 12.35–14.49 µs，一对达到 1.174 倍；保留明确的 Vulkan 加速，不将该签名记作稳定通过。
- `vkdnn.indexing` 覆盖错位与全掩码、softmax 梯度、重复 ID、同步/异步清零与累加交替、非整数 Tile 尺寸、共享梯度路由、非对称最近邻比例及非零缓冲偏移。

#### Release CUDA 对照基准（Windows）

在 Visual Studio 18 2026 x64 的单独构建目录 `build\indexing-cuda-release` 配置 `VKDNN_INDEXING_CUDA_BENCH=ON`、`VKDNN_WINDOW_TIMING=ON`、`BUILD_TESTING=OFF`、`VKDNN_CCCC_ROOT=C:\project\cccc` 和 `CMAKE_CUDA_ARCHITECTURES=120-real`（RTX 5090，其他 GPU 请改为相应架构），选择 CUDA 13.2 toolset。用 CMake Tools 选择 Release 并构建 `vkdnn_indexing_cuda_bench`。该目标直接编译本机 CCCC 的 `cccc-cuda/cuda_functions.cu`，不复制源码，不使用旧 DLL，不给 `vkdnn` 增加 CUDA 依赖。记录该源文件的 SHA-256，避免不同 CCCC 工作树混用。运行时确保 CUDA 13.2 的 `bin\x64` 在 `PATH`。

```powershell
$env:PATH = "$env:CUDA_PATH\bin\x64;$env:PATH"
$env:NVIDIA_TF32_OVERRIDE = '0'
$bench = '.\build\indexing-cuda-release\Release\vkdnn_indexing_cuda_bench.exe'
& $bench --help
# 先核对 NVIDIA adapter 的 LUID；用相同选项逐进程串行 Vulkan / CUDA / CUDA / Vulkan。
$devices = & $bench --devices-only --backend both --vk-device 0 --cuda-device 0
if ($LASTEXITCODE) { throw 'Vulkan/CUDA GPU identity check failed' }
$devices
$luid = [regex]::Match(($devices -join "`n"), '\bluid=([0-9a-f]{16})\b').Groups[1].Value
if (!$luid) { throw 'No adapter LUID was reported' }
foreach ($backend in 'vkdnn', 'cuda', 'cuda', 'vkdnn') {
    & $bench --backend $backend --vk-device 0 --cuda-device 0 --expect-luid $luid --warmup 8 --samples 7 --calls 16
    if ($LASTEXITCODE) { throw "Benchmark failed: $backend" }
}
```

- 合跑要求 Vulkan/CUDA LUID 相同；分开跑时 `--expect-luid` 锁定同一 GPU。每个后端单独与 CPU 检查一次（有限二进制分数，梯度加和无舍入误差）；随后只给 GPU 常驻数据计时。预热、分配、窗口前恢复输入输出、传输、读回和检查都不纳入计时。窗口内重复调用，累加型梯度不在窗口内部额外归零；算子语义要求的归零仍在窗口内。
- `gpu_us` 为每个完整算子的 GPU 窗口中位数，`wall_us` 为独立的提交到完成墙钟中位数；两者均按窗口调用数归一。Vulkan 时间从首个 dispatch 到队列尾，CUDA event 区间围住同一非阻塞流的实际调用，不是 CUDA Graph。两者均可能含队列空闲，不能直接归因于单 kernel 或硬件瓶颈。正式门槛按两对各签名的 `Vulkan gpu_us / CUDA gpu_us <= 1.10`，不是墙钟比值或跨算子平均。
- 用实际 CCCC FP32 标量 CUDA 核，无 cuBLAS/cuDNN、TF32 或 Tensor Core；固定 α=1。最近邻覆盖奇数输入和非对称整数倍率，β=0 时只比较有限旧梯度：CCCC CUDA 仍读取旧值，NaN/Inf 与 Vulkan 不等价。Embedding 覆盖重复及词表边界，含向零截断的分数 ID；截断后越界或非有限 ID 不计时，CUDA 无安全检查。Tile/Embedding 的 CUDA β=0 计入 CCCC 使用的 `cudaMemsetAsync`，Vulkan 的内部清零或覆盖计入同一窗口。Tile 叠加所有四轴；RouteSelect 计两分支和共享梯度，第一分支应用 β，后续 β=1，不含框架额外的主机 ID 校验。Causal 使用固定 `-1e9`（包括全掩码）；CCCC CUDA 没有等价的清零梯度入口，不比较 causal backward、其他掩码值或会引发 CUDA 整数溢出的偏移。所选形状是隔离合成签名，并非整网验收。

### CCCC 全局 MoE 分组、时间嵌入

`vkdnnMoeGlobalGroupForwardEx` 使用 CCCC CUDA 的 FP32 NCHW 裁剪特征、严格 `>` 路由、每批计数、EMA 和空簇选最远样本规则。CUDA 同一更新 kernel 会读写其他线程正在原地修改的质心；CPU fallback 则按组顺序观察已部分更新的质心。Vulkan 固定为整个更新开始前的共同快照，并在下一分派提交，不依赖跨组执行顺序。归约与 CUDA 的 FP32 原子累加顺序可能不同，特别接近的路由分数不保证逐位一致。空池化格沿用 CUDA 的 NaN、第 0 组默认路由行为。调用方拥有缓冲区，普通分派不回读输入、计数或质心。

`vkdnnSinTimeEmbedForwardEx` 预处理已在主机的 `base` 标量；张量数据、频率、角度及三角函数均在 GPU。对调度器常见时间步先将角度折到 `[-π/4, π/4]`，再用多项式避免驱动原生三角函数降角误差；非常大的角度使用驱动实现。奇数宽度尾元素固定为零，无时间梯度。

独立回归 `vkdnn.routing_embedding` 与 CCCC `cccc-test --vulkan-routing-embedding <隔离构建目录>` 不需要 CUDA 或硬件 Vulkan。若要单独比较 FP32 性能，Windows x64 配置 `VKDNN_MOE_GLOBAL_GROUP_CUDA_BENCH=ON`、`VKDNN_WINDOW_TIMING=ON` 和 `VKDNN_CCCC_ROOT`，用支持 CUDA 13.2 的 VS 工具集构建 Release 目标 `vkdnn_moe_global_group_cuda_bench`。执行时传同一 Windows 适配器的 Vulkan/CUDA 序号，输出 1/2/4 级模式及冻结/更新两种设定的 Vulkan/CUDA GPU 窗口与墙钟（µs/次）。对照直接编译 CCCC `cuda_functions.cu`；定时输入确保各组都有样本，从而不比较 CUDA 的空簇数据竞争，也不含初始化/诊断/保存传输。基准不参与功能回归。RTX 5090 上 B50/C50/H16/G4 的两次独立复测，grid=1 冻结为 Vulkan 29.063/28.999 对 CUDA 1470.724/1479.550 µs（约 0.020 倍）；grid=4 更新为 265.465/268.146 对 3125.626/3127.925 µs（0.085/0.086 倍）。其余四项为 0.022–0.065 倍，均达标。CUDA 参考的特征提取和输出复制由每裁剪一个线程串行执行；这里比较的是 CCCC 当前 CUDA 实现，不是 CUDA 该算法的性能上限。
