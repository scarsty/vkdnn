# 基本 CNN 算子与接口清单

## BF16 与混合精度

- `vkdnnSetTensor4dDescriptor` 和 `vkdnnSetFilter4dDescriptor` 可以指定 `VKDNN_DATA_BFLOAT16`。同一次卷积的输入、滤波器、输出以及对应反向张量类型须一致。卷积计算类型和宿主 α/β 用 FP32。激活、池化、Softmax、SetTensor、AddTensor、OpTensor、卷积偏置梯度、BatchNorm、LRN 和 Dropout 同样按描述符读写。BatchNorm 参数、统计量和参数梯度保持 FP32，Dropout 掩码格式不变。
- 调用方负责准备 BF16 输入。`vkdnnLinearForwardBFloat16` 接收 BF16 输入和权重，偏置与输出为 FP32。FP32 接口不会自动降低输入精度。
- `BFloat16` 后缀的训练接口使用 BF16 激活和激活梯度，覆盖 LayerNorm、RMSNorm、普通及流式和区间 SDPA、专家线性层、Embedding 和 AdamW 梯度输入。权重梯度、归一化参数、注意力概率、统计量、临时工作区和 AdamW 主参数及一二阶矩用 FP32。索引和掩码沿用原接口。完整参数类型见 [vkdnn.h](../include/vkdnn/vkdnn.h)。
- 设备启用 BF16 协作矩阵和 16 位存储后，逐元素训练接口直接读取和写回 BF16。包括 Sign、ElementDiv、AddNumber、MatrixMax 前反向、ZeroLimit、L1LossBackward、KlLvBackward、重参数化前反向、AdaDelta 和 RMSProp。优化器的平方均值保留 FP32。共享梯度先按操作数顺序在 FP32 中累计，最后舍入一次。
- 32 线程子组支持算术操作时，按轴归约、SwiGLU 前反向、广播加法反向、梯度累加、裁剪、反缩放检查和 Adam 更新也有直接访问 BF16 的接口。Adam 的梯度和输出更新量用 BF16，两个矩用 FP32。全局范数是设备上的 FP32 标量，非有限值标志为 int32，调用方在开始检查前清零。未启用所需设备功能时，以上直接接口返回不支持。
- `vkdnnPermuteNdBFloat16` 支持 1 至 6 维置换，按输出顺序合并相邻的连续轴。能折叠成矩阵转置的布局使用分块转置或通道重排。β 非零时在 FP32 中累加原目标值。
- PReLU 的激活、输入梯度和输出梯度使用 BF16，斜率及其梯度使用 FP32。通道拼接使用 BF16，反向累加时先在 FP32 中计算。满足对齐和通道布局要求的多路拼接可直接复制整块数据。
- 全局平均池化支持直接归约及反向传播，使用 FP32 累加。支持的连续 NCHW 广播加法直接计算两项之和，按描述符处理 NaN。其他配置继续使用通用路径。
- GroupNorm 使用 BF16 输入、输出和数据梯度。按通道的仿射参数及其梯度、每组均值和标准差倒数均使用 FP32。
- 局部注意力的 Q、K、V、输出及相应梯度为 BF16。全局 token 索引、偏置及偏置梯度为 FP32。令 E 为偏置元素数，D 为 Q 元素数，调用方提供的 FP32 工作区前向至少为 2E+1 个元素，反向至少为 2E+1+D 个元素。反向复用最后 D 个元素累加 K、V 的梯度，重复索引在舍入前累加。
- MoE 的门控、重排、分发反向、组合和负载均衡支持 BF16，路由表与选块结果使用 int32。Embedding 仍使用 FP32 索引。因果掩码、Tile、最近邻和双线性插值、反射填充、块布局及 token 变换直接读写 BF16。RoPE 的正弦余弦表、类别 token 及其梯度保留 FP32。
- 逐元素交叉熵、幂运算和绝对值最大位置的独热输出使用 BF16。L1 平均损失输出 FP32。索引交叉熵接收 BF16 logits 和 int32 标签，前向写入两个 FP32 数值，分别为平均损失和有效标签数，反向读取这两个数值并写入 BF16 梯度。
- 线性投影、矩阵乘和单组无填充步长 1 的 1×1 卷积前向及输入梯度可走 BF16 GEMM。是否使用协作矩阵取决于设备和尺寸。对齐且输出较大的 NVIDIA 线性投影可在协作矩阵写回之前加上 FP32 偏置，省去单独读写输出的步骤。
- 在支持 BF16 工作组协作矩阵的 NVIDIA 设备上，部分 1×1 卷积可直接用 Tensor Core 计算前向、输入梯度和权重梯度。对更大的卷积核，隐式 GEMM 在工作组内按需收集输入块，避免在显存中展开整张图。分块计算使用 FP32 暂存部分和，归约完成后合并 α、β 并舍入到 BF16。每次分派的部分和缓冲需求上限为 64 MiB。
- 部分步幅为 2 的输入梯度按行列奇偶拆成四组，每组只读取与该组相交的卷积核位置。大卷积核的权重梯度可在 64 个输出通道间共享输入块。小型逐通道卷积的权重梯度则在多个卷积核位置间复用输出梯度。
- 在临时缓冲允许时，部分输入梯度先按批次将输出梯度和权重相乘，再把各个卷积核位置的贡献累加到对应的输入像素。部分大通道权重梯度把输入块和输出梯度按批次和空间位置连续排列，使用 Tensor Core 做矩阵乘。这两条路径各自最多申请 64 MiB 临时空间。
- 对齐且长度为 8 的倍数时，部分 NVIDIA 激活前反向每个线程一次读写 8 个 BF16 元素。短行 Softmax 可在一个子组中同时处理两行，行宽为奇数时共享边界字也只写一次。均值池化反向可为相邻输入复用重叠窗口的输出梯度。
- 需要转换的路径在 GPU 上将 BF16 展开到可复用的 FP32 临时缓冲后计算，窄输出在最终写回时舍入。切换流或销毁句柄时释放临时缓冲。当前实现可能增加峰值显存和转换时间。
- 数值回归见 [bf16_training_test.cpp](../tests/bf16_training_test.cpp) 和 [gemm_test.cpp](../tests/gemm_test.cpp)。

## 范围和状态

目标是先支持类似 LeNet 的链式二维分类 CNN：卷积 → 偏置 → 激活 → 池化 → 全连接 → Softmax。目前实现 FP32 SGEMM、直接卷积、AddTensor、ReLU/Sigmoid/tanh、Pooling、Softmax 的真实 Vulkan 前向，以及激活、池化、卷积输入/权重/bias 和 Softmax 反向。新增 SetTensor 和 OpTensor ADD/MUL。组网、损失及参数更新由 cccc 等上层负责；本库不提供完整训练框架。

- DNN 和 BLAS 接口均见 [vkdnn.h](../include/vkdnn/vkdnn.h)。DNN 的句柄、描述符、查询与计算函数均以 `vkdnn` 开头，BLAS 函数均以 `vkblas` 开头。状态类型分别为 `vkdnnStatus_t` 和 `vkblasStatus_t`。
- 底层设备与内存仍由 [vkdnn.h](../include/vkdnn/vkdnn.h) 的 CUDA Runtime 风格接口提供，返回 `vkdnnError_t`。
- 不支持的算法、精度及布局返回对应层错误，不伪装成功。
- 初步面向 FP32、二维张量/卷积。枚举只是参考接口子集，声明 DOUBLE/HALF、算法或布局并不代表支持。

### TensorView 扩展命名（2026-11-26）

标准描述符接口继续使用 `vkdnnActivationForward/Backward`、`vkdnnPoolingForward/Backward`
及 `vkdnnConvolutionForward/BackwardData/BackwardFilter`，名称和参数组织参考 cuDNN。
TensorView 便捷层新增 `vkdnnActivationForwardEx/BackwardEx` 和
`vkdnnPoolingForwardEx/BackwardEx`，以方向明确的入口替代末尾的 backward 标志。
这些 Ex 是本库扩展，不代表 cuDNN 存在同签名接口，也不承诺 ABI 兼容。
卷积 TensorView 使用 `vkdnnConvolutionForwardEx/BackwardDataEx/BackwardFilterEx`。
旧 Execute C 导出及公开方向枚举已删除，不保留兼容包装；旧调用方需迁移并重新链接。
cccc 使用激活、池化和卷积 Ex，不再自行设置卷积描述符或按方向统一分发。
卷积三个方向共享库内的 ConvolutionDescriptors，统一校验和准备张量、滤波器及卷积描述符；
各方向独立处理别名输出并调用对应标准算子，不使用带方向标志的 Impl。
卷积 Ex 末尾新增对应方向的 algorithm 参数，属于 ABI 变更，调用方必须同步更新并重新链接。
TensorView 显式选优使用 vkdnnFindConvolutionForwardAlgorithmViewEx、
vkdnnFindConvolutionBackwardDataAlgorithmViewEx 和 vkdnnFindConvolutionBackwardFilterAlgorithmViewEx；
这三个入口共享同一描述符准备对象，返回标准算法性能结果，不保存 cccc 类型或算法缓存。
cccc 仅负责 Matrix 适配、首次或 batch 数变化时显式 Find，以及在各方向 method 中缓存结果。

前向卷积执行使用调用方传入的算法枚举。部分算法默认会实测内部实现，并按形状缓存结果。检测等对首次延迟敏感的场景可在初始化句柄后调用 `vkdnnSetConvolutionForwardTuning(handle, 0)`。此时 `vkdnnConvolutionForward` 和 `vkdnnConvolutionForwardEx` 使用所传算法的默认实现，并按当前输入检查适用条件。设置为 `1` 可恢复内部实测。显式 Find 和反向卷积沿用各自的选型行为。

三个 FindEx 每次使用传入的真实显存输入重新执行所有适用候选，不读取形状计时缓存。
在临时输出上以直接算法作数值基准，通过后预热并计时，返回按实测毫秒升序排列的结果；
每个候选测三组、每组四次取中位数，支持GPU时间戳时累计全部变换/merge dispatch时间，
否则使用执行完成的主机时间。保留输入和调用方输出，不因requested较小就只测一个候选。
无输入数据的静态查询只返回一个候选，time 为 NaN。实际测量使用 Find。
显式前向还支持 IMPLICIT_GEMM（16×16 输出块，归约块 16）及融合 WINOGRAD。
两者都要求 FP32、单组、互相关、膨胀 1，调用方工作区为 0。Find 对适用候选实测。

融合 WINOGRAD 支持步幅 1 的 3×3。步幅 2 的 5×5 另要求填充 2、输入通道 1～3、
输入高宽分别等于输出高宽的两倍、输出高为 8 的倍数且宽为 16 的倍数。输出通道可以有尾块。
按行列奇偶拆成 3×3、3×2、2×3、2×2，补零后用 F(2,3) 变换，合并四组结果再逆变换。
变换改变 FP32 舍入顺序。非有限输出在应用 α、β 前逐像素直接重算，避免相邻窗口受污染。
α 为零时只处理原输出，β 为零时不读原输出。该扩展只适用于前向，WINOGRAD_NONFUSED 不接受这类 5×5。

AMD 的 DIRECT 前向在三通道 RGB 输入、单组互相关、膨胀 1 时另有两个候选范围。
输出高是 8 的倍数、宽是 32 的倍数，5×5 步幅 1、填充 2 至少需要 24 个输出通道，
3×3 步幅 2、填充 1 至少需要 16 个输出通道且输入高宽均为偶数。
每个工作组共享 8 个滤波器，每个线程计算 4 个相邻位置。最后一组允许不足 8 个输出通道。
边界处若补零与非有限权重相乘产生 NaN，则按实际覆盖的输入逐点重算。

显式BWD_DATA_ALGO_WINOGRAD（4）复用融合变换，通过通道转置、空间翻转的权重读取
计算输入梯度。限制与专用3x3 dx相同（stride/dilation1、padding0/1、groups1、互相关），
workspace0；已加入反向Find测速，不能认为它等价于非融合Winograd。
显式FWD_ALGO_IMPLICIT_PRECOMP_GEMM（1）预计算KH*KW*OH*OW个空间uint索引，
batch/channel共享，隐式GEMM直接读取原输入，不完整展开输入矩阵。
FWD_ALGO_GEMM（2）保留原有窗口展开再分块GEMM；两者内部复用scratch，
均不是cuDNN私有kernel的复刻。显式FWD_ALGO_WINOGRAD_NONFUSED（7）与
BWD_DATA_ALGO_WINOGRAD_NONFUSED（5）执行独立输入变换、权重变换、归约与逆变换。
采用分量主序/tile连续布局；原始4x4 patch也保留在scratch以支持异常值精确局部回退。
非融合限制与对应融合候选相同，alpha0跳过变换。上述候选均纳入对应方向Find。
workspace查询返回外部需求0，不代表无内部显存分配；首次执行可能增长共享scratch，
计时时需预热。变换权重每次重新生成，不跨调用缓存，避免训练更新权重后使用旧数据。
反向 Find 校验候选并测速，结果由 cccc 的 method 保存，后续调用不重新选优。
当前 split scratch 仍由内部运行时管理，不能把这一实现描述为完全外部 workspace 管理。

新增 FP32 连续 NCHW 反向候选：`BWD_FILTER_ALGO_TILE_5X5_32/64`（131/132）
用于 5x5、stride2、pad2、dilation1、groups1、cross-correlation，固定复用五个横向 tap
和两个输出通道，split32/64 后合并。支持奇数输出通道尾部，padding 跳过无效乘积，
保留 alpha/beta、NaN 和缓冲偏移语义。`BWD_DATA_ALGO_PAIR_3X3`（103）用于
3x3、stride1、dilation1、pad0/1、groups1、cross-correlation，同时计算两个输入通道，
支持奇数输入通道尾部。Find 与原通用/专用候选做数值比较并测速，执行时使用显式算法；
不支持形状返回 NOT_SUPPORTED。算法枚举为本库扩展，不代表 cuDNN 存在对应枚举。
新增候选不扩大外部 workspace 契约，split scratch 仍由运行时管理；受工作组数量限制。

`BWD_FILTER_ALGO_MATRIX_3X3_32/64`（259/260）是独立编译的共享内存矩阵分块候选，
支持 FP32 连续 NCHW、3x3、stride1、dilation1、pad0/1、groups1、cross-correlation。
每组计算16输出通道x32滤波器列，每次归约16个batch/空间样本，64线程各持有8个累加器。
共享存储使用33/17行距，跳过无效padding乘积；支持通道、滤波器列和归约尾部。
split32/64的partial由既有归约路径合并，保持alpha/beta、NaN和偏移语义；alpha0不读取输入。
Find执行数值对照后测速，原算法保留，不保证每个形状或设备都选择矩阵候选。
独立shader由CMake及原生MSBuild生成，不增加公共卷积shader的共享数组。

## 最小前向算子集

### 隐式矩阵反向候选与编号迁移（2026-11-27）

dx/dw ALGO_0 现为真实16x16分块隐式矩阵乘部分和加整数CAS浮点原子累加，
Find标记NON_DETERMINISTIC；dx分8片、dw分32片。ALGO_1使用相同分块矩阵结构，
部分和固定顺序合并，标记DETERMINISTIC。dw ALGO_3另生成空间索引表，仍为原子合并。
所有候选先产生scratch梯度，再且仅再应用一次alpha/beta；alpha0走原有不读输入路径。
新候选支持FP32连续NCHW、groups1、矩形核、stride/dilation、padding和核翻转；
groups>1明确NOT_SUPPORTED，保留GATHER支持原有分组范围。
旧确定性基线迁为dx/dw GATHER=100，dx DIRECT_3X3/PAIR_3X3迁为102/103，
不再占用官方FFT的2/3；调用方须重编译并清除旧数字算法缓存。
静态查询按设备、精度和卷积参数返回一个未计时的候选。
ALGO_1最终merge受工作组数量限制，超限明确拒绝，Find跳过不支持候选。
外部workspace仍为0，内部scratch不为0；Find计入初始化、索引、主矩阵与merge。
已实现三个方向FFT/FFT_TILING：前向4/5、dx2/3、dw2/6，dw非融合Winograd为5；均接入真实Find。
FFT支持FP32连续NCHW、groups1、互相关、stride1/dilation1。完整FFT补零radix2面积不超过1024，
前向输出/dx输入空间与dw核面积也不超过1024；分块FFT支持1至5矩形核、8x8空间分块。
dw非融合Winograd支持3x3、padding0/1，先变换输入与梯度，再按32样本块逆映射并补偿累加。
非有限变换恢复直接公式的局部异常语义。外部workspace0、内部scratch不为0，生命周期不等同cuDNN。
两类新实现尚慢于已有专用算法，Find如实计时排序；未声明性能收益。Debug Validation与Release回归通过。
历史记录中的ALGO_0基线指迁移前的GATHER。
dw融合Winograd=4现已实现并接入Find，支持条件同非融合版本；单dispatch在寄存器内完成输入/梯度变换、
32样本块归约与逆映射，不落地全局变换缓冲。alpha0不读输入、beta0不读旧输出，异常变换恢复直接公式语义。
该枚举在参考cuDNN头文件中注明未实现，本库提供自有实现，不宣称对应cuDNN实现兼容。
跨tile、scalars、NaN、空输入与不支持范围测试通过，Debug Validation、Release和原生VS构建通过。
当前清单算法种类已补齐，但数据类型、布局、分组及大核等支持限制保持不变，尚未作性能优化。
后续首轮优化已将dw非融合Winograd的scratch改为分量/样本/通道排列，
每线程复用16分量归约输出九权重，使用可分离逆映射和K*C线程dispatch；32样本块及补偿累加保留。
完整Debug Validation、两次Release数值回归和原生VS构建通过。H32仍约7.1ms，尚远慢于cuDNN同算法。
参考CUTLASS隐式GEMM/优化iterator、Caffe im2col以及Chetlur等cuDNN论文，
只参考算法结构，自行编写Vulkan shader，不引入其源码或CUDA运行依赖。
Debug卷积、C ABI查询、TensorView回归在Validation配置下通过，Release卷积通过；
新通用候选不保证胜出，RTX5090首层仍由旧DIRECT/GATHER/tile132更快。

### 已实现的精确范围

- `src/ops/forward.cpp` 与独立编写的 `forward.comp`：FP32 或 BF16 连续 NCHW、正 N/C/H/W，支持 batch。NHWC、HALF/DOUBLE 不支持；通用张量描述符按元素计数，上限为 `INT_MAX`。卷积输入、滤波器及输出各自仍限制为 `INT_MAX/4` 个元素。设备绑定与分派上限见[大张量寻址和批量分派](NOT_CONVOLUTION.md#addressing-858)。
- 激活支持 `RELU`、`SIGMOID`、`TANH`、`GELU_TANH` 及下表中的模式；`IDENTITY` 仍返回 `NOT_SUPPORTED`。标准描述符接口的 alpha=0 不读取或校验输入地址，可传 NULL；beta=0 不读旧输出，二者均零写零。宿主 scalar 通过运行时桥接检查，设备 scalar 拒绝。NaN 选项仅用于 ReLU 和 Clipped ReLU：`NOT_PROPAGATE_NAN` 将输入 NaN 的前向值和局部导数视为 0，`PROPAGATE_NAN` 传播。其余模式遵循公式和下表的分支比较；Vulkan 超越函数不保证与 CUDA 位一致。

| 激活模式 | 前向值 | 反向使用的局部导数 |
| --- | --- | --- |
| `CLIPPED_RELU` | `min(max(x,0),coef)` | `0 < x < coef` 时为 1，否则为 0；零上限合法 |
| `ELU` | `x > 0 ? x : coef*expm1(x)` | `x > 0 ? 1 : coef*exp(x)` |
| `LEAKY_RELU` | `x >= 0 ? x : coef*x` | `x >= 0 ? 1 : coef`；含 ±0，NaN 按 CUDA 比较进入负支 |
| `SELU` | `lambda*ELU(x)`，`lambda=1.0507009873554805`，ELU 系数 `1.6732632423543772` | 上述 ELU 导数乘 `lambda` |
| `SIN` / `COS` | `sin(x)` / `cos(x)` | `cos(x)` / `-sin(x)` |
| `SIN_PLUS` | `0.5*x + 0.5*sin(x)` | `0.5 + 0.5*cos(x)` |
| `SIN_STEP` | `round(256*sin(64*pi*x))/256`，半数远离零 | `cos(x)`（CCCC 替代梯度，不乘频率，也不对取整求导） |
| `ZIGZAG` | `x - 2*floor((x-1)/2) - 2` | `abs(x) > 0.99 ? -100 : 1`（CUDA 读取原始 x，不读取 y；NaN 进入值为 1 的分支） |
| `ABS` | `abs(x)`，`abs(-0)=+0` | `sign(x)`；两个零点均取 0 |
| `SOFTPLUS` | `max(x,0) + log1p(exp(-abs(x)))`；正/负无穷分别为正无穷/0 | 稳定计算 `sigmoid(x)`；正/负无穷分别为 1/0 |

描述符 `coef` 对前三项分别表示非负截断上限、ELU 负半轴倍率、Leaky ReLU 负半轴斜率，后两种系数可为零或负数。非有限或超出 FP32 有限范围的系数返回 `BAD_PARAM`；其他模式的系数必须为 0。TensorView 接口 `vkdnnActivationForwardEx/BackwardEx` 对前三项分别默认使用 6、1.6732632423543772、0.02；显式设置可调用 `vkdnnActivationForwardExWithCoef/BackwardExWithCoef(handle, input, output, kind, coef, alpha, beta)`。所有新模式同样应用 alpha/beta，不模拟 CCCC 某些 CUDA 包装器忽略混合系数的行为。Sigmoid 对 ±∞ 输出 1/0，tanh 对 ±∞ 输出 ±1；两者均传播 NaN。
- `vkdnnAddTensor` 实现 `C=alpha*A+beta*C`，A 每轴维度必须等于 C 或 1，支持 1/C/1/1 bias、任意逐轴广播和同形残差。FP32 连续 NCHW，维度上限与 tensor setter 相同；失败 setter 保留旧设置。alpha=0 不访问/校验 A（可 NULL 或与 C 重叠），仍校验描述符/广播和输出；beta=0 不读旧 C。实际使用的 A 与 C 重叠返回 NOT_SUPPORTED，含原地；同分配非重叠范围允许。复用现有运行时桥的设备、offset、容量、storage-buffer/dispatch 上限检查；参数/能力检查失败不写输出。NaN 输入/非零系数对应的旧输出及 NaN scalar 传播，Inf 遵循 FP32 运算；不走 CPU 计算。
- 二维最大池化、平均池化含/不含 padding；不支持 MAX_DETERMINISTIC。正窗口/stride，非负 padding 且 padding 小于相应窗口；输出使用 `floor((input+2*pad-window)/stride)+1`，非正输出拒绝。边界 max 忽略 padding；average 的分母分别为完整窗口面积或有效输入数。非传播模式忽略 NaN（平均时按零贡献，仍计分母）；全 NaN 的 max 为负无穷。
- Softmax 支持 FAST/ACCURATE/LOG，FAST 复用稳定 ACCURATE 实现，不承诺更快。INSTANCE 对每个 N 的 C/H/W 归约，CHANNEL 对每个 N/H/W 的 C 归约。减最大值后指数求和；LOG 直接用 `x-max-log(sum)`。组内 NaN、正无穷或全部负无穷使整组输出 NaN；有限值与负无穷混合可用。
- SoftmaxBackward 使用未缩放的前向 y：普通模式为 `y*(dy-sum(y*dy))`，LOG 为 `dy-exp(y)*sum(dy)`，最后应用 alpha/beta。alpha=0 跳过输入，beta=0 不读取旧输出，实际输入/输出重叠不支持。当前每个输出单独归约，是正确性基线，不适合大维度高吞吐训练。
- SetTensor 使用宿主 float 常数逐元素覆盖，包括 NaN/Inf，不读取旧输出，不等同于字节 Memset。
- OpTensor 支持 FP32 ADD/MUL：`C=op(alpha1*A,alpha2*B)+beta*C`。A 必须与 C 同形，B 每轴等于 C 或 1；标量均为宿主 float。零系数跳过对应输入地址，beta=0 不读取旧 C；实际输入/输出重叠不支持。NOT_PROPAGATE_NAN 将缩放后的 NaN 操作数视作零，PROPAGATE_NAN 传播；不承诺与所有 cuDNN 版本的 NaN 细节相同。
- 所有前向执行 `y=alpha*op(x)+beta*y`，alpha/beta 指向宿主 float；beta=0 不读取旧 y（即使旧值 NaN）。支持已登记分配内 4 字节对齐 offset，校验容量/设备；拒绝重叠输入输出（含原地），允许同一分配内不重叠范围。不接受宿主或外部 Vulkan 指针。
- 句柄绑定创建时当前设备，调用时必须是同一当前设备；描述符跨设备纯宿主对象，可修改/复用，失败的 setter 保留旧状态。未初始化/空/未知描述符返回 BAD_PARAM。销毁后禁止复用，重复销毁报错；地址之后可能被分配器复用，不承诺识别任意陈旧指针。
- DNN 调用全局串行化，运行时分配查找与真实 compute 提交在运行时锁内完成，避免与 free/reset 竞争。调用同步完成，不持有跨调用 Vulkan 引用；DeviceReset 后旧设备指针失效，句柄可配合新分配继续用。调用方须保证宿主参数存活，不得并发修改宿主 alpha/beta。
- 不走 CPU 计算或中转；复用运行时 VkBuffer、queue、command pool/fence。shader 由 CMake 使用 Vulkan SDK `glslc` 构建为嵌入式 SPIR-V，部署只需动态库及 Vulkan loader。每次调用创建/销毁 pipeline/descriptor 资源，无缓存；softmax 每归约组单 invocation，正确性基线而非性能优化实现。

`tests/cnn_forward_test.cpp` 在实际 GPU 与 CPU 参考间对照，覆盖 batch、非整工作组长度、padding/stride、三种池化、两种 softmax 模式/算法、alpha/beta、beta=0 的 NaN 旧输出、NaN 规则、越界/对齐/重叠/宿主指针、非法/不支持参数、资源生命周期。容差为 `3e-5 * max(1,abs(reference))`。

偏置/tanh 本轮验证（2026-11-24）：同一测试新增 16 种逐轴广播（含多 batch、空间广播、1/C/1/1、同形残差）、零/非零 alpha/beta、NaN/Inf scalar/input、零输入访问、非重叠同分配与重叠拒绝、错误不写输出；tanh 与 double `std::tanh` 对照，覆盖正负/零/近零/极大有限值/Inf/NaN 和两种 NaN 选项。Windows / RTX 5090 的 Debug、Release 各六项 CTest（runtime memory、device query、CNN stub、CNN forward、GEMM、convolution）全部通过。使用 `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`、`VK_LAYER_VALIDATE_SYNC=1`，未见 validation/synchronization 错误；loader 日志确认 validation DLL 加载。单设备，跨设备 bias/tanh 分支明确跳过。IDE CMake build 无法配置且 diagnostics 为空，按授权改用 CLI build/CTest；两配置 DLL 的 AddTensor/ActivationForward/SetActivationDescriptor C 导出已核对。修改的 C/C++ 及 shader 均通过指定 clang-format dry-run/Werror（shader C++ 模式、RemoveSemicolon=false）。未做跨厂商、性能或完整模型验证。

2026-11-24 在 Windows / NVIDIA GeForce RTX 5090 上，Debug、Release 的四个测试程序全部通过，启用 `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation` 和 `VK_LAYER_VALIDATE_SYNC=1`，无 validation 错误。CMake IDE build/CTest 工具均因无法配置项目失败（诊断为空），因此使用实际 CMake CLI 构建、直接执行测试程序；不是将工具失败当作测试通过。

| 网络用途 | 参考接口 | 本工程接口 | 关联描述符/参数 |
| --- | --- | --- | --- |
| 张量形状、布局与 dtype | cuDNN Create/Set/DestroyTensorDescriptor | `vkdnnCreateTensorDescriptor`、`vkdnnSetTensor4dDescriptor`、`vkdnnDestroyTensorDescriptor` | NCHW/NHWC、N/C/H/W |
| 卷积权重 | cuDNN FilterDescriptor | `vkdnnCreateFilterDescriptor`、`vkdnnSetFilter4dDescriptor`、`vkdnnDestroyFilterDescriptor` | K/C/H/W |
| 二维卷积 | cuDNN ConvolutionForward | `vkdnnConvolutionForward` | padding、stride、dilation、groups、alpha/beta、algorithm、workspace |
| 卷积输出形状/临时显存 | cuDNN GetConvolution2dForwardOutputDim / GetConvolutionForwardWorkspaceSize | 同名替换前缀 | 已实现；DIRECT workspace=0 |
| 偏置广播、残差加法 | cuDNN AddTensor | `vkdnnAddTensor` | bias 可用 1/C/1/1 描述，残差使用匹配的形状 |
| ReLU 等激活 | cuDNN ActivationForward | `vkdnnActivationForward` | activation descriptor，mode、NaN 规则、coef |
| 最大/平均池化 | cuDNN PoolingForward | `vkdnnPoolingForward` | pooling descriptor、窗口、padding、stride |
| 池化输出形状 | cuDNN GetPooling2dForwardOutputDim | `vkdnnGetPooling2dForwardOutputDim` | N/C/H/W 输出 |
| 全连接 | cuBLAS Sgemm | `vkblasSgemm` | 列主序、transa/transb、M/N/K、lda/ldb/ldc、alpha/beta |
| 分类概率/LogSoftmax | cuDNN SoftmaxForward | `vkdnnSoftmaxForward` | algorithm（含 LOG）、INSTANCE/CHANNEL mode |

计算句柄分别使用 `vkdnnCreate/Destroy`、`vkblasCreate/Destroy`（均已实现）。BLAS 的 `vkblasSetPointerMode` 当前只支持 HOST；filter/convolution/activation/pooling 描述符均已实现。

### 二维卷积与 Sigmoid 补充

- Filter 为连续 FP32 K/Cg/KH/KW；输入 N/C/H/W，输出 N/K/OH/OW。正 group count 必须整除 C 和 K，filter Cg=C/groups；支持普通、分组与 depthwise（含 multiplier）卷积。
- 正 stride/dilation、非负对称 padding，输出 `floor((input+2*pad-(dilation*(kernel-1)+1))/stride)+1`。有效核大于 padded 输入返回 BAD_PARAM；使用 64 位检查尺寸，元素数超过 INT_MAX/4、padded 坐标超过 INT_MAX 返回 NOT_SUPPORTED。失败不修改查询输出或已有描述符设置。CONVOLUTION 翻转核的两个空间轴，CROSS_CORRELATION 不翻转。
- `convolution.comp` 为独立编写的直接卷积，每 invocation 一个输出元素，FP32 顺序累加，不走 CPU、im2col 或 GEMM。新增 cuDNN 同名 `DIRECT=3` 枚举用于如实表达算法；保留 `IMPLICIT_GEMM=0` 但返回 NOT_SUPPORTED，不能把直接卷积冒称 implicit GEMM。DIRECT workspace 查询返回 0，执行时 optional workspace pointer/size 被忽略，不访问。
- `y=alpha*conv(x,w)+beta*y`，宿主 float scalar；alpha=0 不访问/校验 x 和 w，允许 NULL，仍校验形状及输出。beta=0 不读取旧 y。实际输入/权重须本设备登记、容量足够、4 字节对齐；允许 x/w 别名，拒绝 y 与实际输入/权重重叠，允许同分配不重叠区间。当前设备必须匹配句柄。32 位索引、Vulkan storage buffer range、push constant 与 dispatch 上限均检查，不支持时明确返回错误；无分块 dispatch 或性能承诺。
- 复用 GEMM 的三 buffer 运行时桥接/所有权与 alias 检查、通用 Vulkan pipeline/barrier/fence 提交。NaN 输入/权重（有效采样处）及 NaN scalar 传播；padding 不读取输入。两种 mode、矩形/batch/groups/depthwise、stride/dilation/padding、alpha/beta、零访问、NaN 旧输出、非法参数/容量/对齐/别名/生命周期由 `tests/convolution_test.cpp` 与 double CPU 参考验证（容差 `5e-5*max(1,abs(reference))`）；Sigmoid 在现有 forward 测试覆盖大正负值、0、NaN、Inf 和 alpha/beta。
- 算法参考：2026-11-24 阅读上游 [ncnn convolution Vulkan](https://github.com/Tencent/ncnn/blob/master/src/layer/vulkan/convolution_vulkan.cpp) 的有效核/stride/padding 与路径组织、[sigmoid shader](https://github.com/Tencent/ncnn/blob/master/src/layer/vulkan/shader/sigmoid.comp) 的指数激活思路；未复制、编译其源码或使用其内部类型/宏。签名核对本机 CUDA 13.2 所附 cuDNN 9.14 `cudnn_cnn.h`/`cudnn_ops.h`；不是 ABI 兼容实现。
- 2026-11-24 Windows / NVIDIA GeForce RTX 5090：Debug、Release 六项 CTest（runtime memory、device query、CNN stub、CNN forward/Sigmoid、GEMM、convolution）全部通过。启用 `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`、`VK_LAYER_VALIDATE_SYNC=1`、`VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT`，无 validation/synchronization 错误；loader 日志确认 Khronos validation DLL 实际加载。单 GPU，跨设备测试明确跳过。IDE CMake build/CTest 无法配置（诊断为空），使用 CLI 构建与 CTest。C/C++ 及 `.comp` 按指定规则格式化并通过 dry-run/Werror；新增卷积/描述符与激活 C 符号已核对 DLL exports。未做跨厂商或性能验证。

### 激活反向

- `vkdnnActivationBackward(handle, activationDesc, alpha, yDesc, y, dyDesc, dy, xDesc, x, beta, dxDesc, dx)` 参数顺序已核对本机 CUDA 13.2 所附 cuDNN 9.14 `cudnn_ops.h`；语义参照 NVIDIA [ActivationBackward 文档](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/cudnn-ops-library.html#cudnnactivationbackward)。传统描述符接口在 cuDNN 9.0 起 deprecated，并非 backend graph API。
- 同步 GPU 执行 `dx = alpha * (dy * derivative) + beta * dx`。支持同形 FP32 或 BF16 连续 NCHW、正维度及 batch；继承 tensor 元素数、32 位索引、storage buffer、dispatch/push constant 上限。独立原创 `backward.comp`，复用运行时分配/锁、四 buffer dispatch、barrier/fence，无 CPU 算子实现或 ncnn 源码依赖。
- ReLU 使用原始 x：x>0 导数为 1，否则为 0，包括 +0/-0（明确采用零点导数 0）。Sigmoid 使用 `y*(1-y)`，tanh 使用 `1-y*y`，y 必须是**未作 alpha/beta 缩放的激活输出**；不能把混合旧输出后的前向结果直接传入，也不自动反算缩放。调用方负责 x/y 对应关系，库不验证数值一致性。Sigmoid/tanh 不读取 x 的值，其他已支持激活不读取 y 的值，但 alpha 非零时仍校验全部 x/y/dy 地址。ELU/SELU 直接由 x 计算，不依赖已舍入或缩放的 y。
- ReLU 的 x 为 NaN 时，PROPAGATE_NAN 产生 NaN；NOT_PROPAGATE_NAN 将其导数视为零。Sigmoid/tanh 的 y 为 NaN 始终传播（与当前前向一致）；dy 为 NaN、NaN scalar、beta 非零时旧 dx 为 NaN 均传播。未用于导数的输入值不影响结果。其余 Inf/零乘 Inf 等按 FP32 算术，包括零导数乘无穷 dy 可产生 NaN；不屏蔽上游梯度的异常值。
- alpha/beta 为宿主 float；alpha=0 不读取也不校验 x/y/dy 地址，可为 NULL 或与 dx 重叠，但仍校验全部描述符及形状；beta=0 不读旧 dx，二者均零写零。输出始终须有效。实际输入必须容量足够、4 字节对齐、本设备登记分配；允许输入互相别名和同分配非重叠范围，拒绝任意实际输入与 dx 重叠（含原地）。这是有意沿用本库前向的更严格限制，**不同于 cuDNN 允许 dy==dx**，不宣称完整语义兼容。
- 句柄固定创建设备、当前设备一致、指针 free/reset 生命周期、描述符注册/初始化/失败 setter 保留规则与前向一致；参数/能力检查失败不写输出。DeviceReset 后可用原句柄和新分配继续计算。
- `tests/activation_backward_test.cpp` 使用 CPU 参考及实际 GPU 前向目标的小规模中心有限差分（避开 ReLU 零点），覆盖三种激活、随机、多 batch、1/63/64/65/256 元素、alpha/beta、NaN/Inf、零点、offset、容量/对齐/重叠、描述符与生命周期。跨设备仅在多 GPU 时验证。
- 2026-11-24 Windows / RTX 5090：CMake 生成的工程由 MSBuild 完成 Debug/Release 构建，两配置七个当前测试程序均直接执行通过；IDE CMake build/CTest 工具仍报无法配置、diagnostics 为空，故不宣称 IDE CTest 成功。启用 `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`、`VK_LAYER_VALIDATE_SYNC=1`，未见 validation/synchronization 错误，loader 日志确认 validation DLL 加载。初次同时设置旧 `VK_LAYER_ENABLES` 出现弃用设置警告，去掉旧设置后复验无警告。根原生 VS 解决方案 Debug/Release 构建通过（显式设置已安装的 Vulkan SDK 路径）；两配置 DLL 的 `vkdnnActivationBackward` C 导出已核对。修改 C/C++ 与 shader 均通过指定 clang-format 严格检查。单 GPU 跳过跨设备；未做跨厂商、性能或完整训练验证。

### LeNet 现在还缺什么

- 经典 LeNet-5 常用 tanh/缩放 tanh；一些教学变体用 sigmoid，现代变体用 ReLU。Sigmoid/ReLU/tanh 已可用；缩放 tanh 可由调用方安排输入缩放及输出 alpha（尚无独立通用输入 scale 算子）。不将 sigmoid 冒充经典模型的等价替换。原版 C3 的非规则稀疏连接也不是普通 groups 的同义词，可由调用方构造带零权重的稠密核表达。
- 最大和平均池化（含/不含 padding）已可用；原版可训练下采样的系数/偏置不等于普通平均池化，仍缺对应逐通道算术。FC 可通过列主序 `vkblasSgemm` 完成；连续 NCHW 每个样本 flatten 只需矩阵视图，不需要复制；布局转换/非连续重排尚无接口，须正确安排权重及 GEMM 转置/leading dimension。
- 卷积、bias、sigmoid/ReLU/tanh、池化、FC、softmax 已有前向积木；网络示例、预训练参数、权重加载、图像归一化/尺寸处理、显存与布局衔接仍未实现。没有端到端模型准确率验证，不能将算子测试宣称为完整 LeNet 已跑通。
- 激活、卷积、池化及 Softmax 反向已实现；损失/初始梯度、优化器/参数更新与自动微分属于上层职责，完整训练仍需在 cccc 等调用工程验证。

### SGEMM 实现与限制

- `src/ops/gemm.cpp`、独立编写的 `gemm.comp` 实现列主序 `C=alpha*op(A)*op(B)+beta*C`。FP32 N/T/C（实数 C=T）、矩形及尾 tile、lda/ldb/ldc padding 均支持。16×16 工作组协作加载 shared-memory tiles；所有 invocation 参加 barrier，越界加载补零、越界输出不写。无 CPU 矩阵计算/中转。
- 宿主 scalar pointer mode 默认 HOST。DEVICE 返回 `NOT_SUPPORTED`，保留 HOST 状态；不是悄悄读取设备 scalar。k=0 不访问 alpha/A/B；alpha=0 不访问 A/B；beta=0 不读取旧 C。m/n=0 在校验枚举、维度、leading dimension、当前设备后成功，不要求任何指针。非空输出始终要求有效 C，包含 beta=1 情况。
- 负维度、非法枚举、过小 leading dimension、空/宿主矩阵、容量不足或非 4 字节对齐 offset 返回 `INVALID_VALUE`。容量按最后一个实际元素检查，不要求最后一列 padding 也在分配内。只接受运行时登记的本设备分配；句柄固定创建设备，调用时该设备必须为当前设备。
- 允许 A/B 互相别名和分配内 offset，拒绝 C 与实际使用的 A/B 范围重叠（`NOT_SUPPORTED`，范围包含列间 padding）；允许同一分配内不重叠范围。32 位 shader 索引、Vulkan storage-buffer range/dispatch 限制超出时返回 `NOT_SUPPORTED`。
- 复用运行时分配、队列、同步、shader 编译链及通用 descriptor/pipeline dispatch；每次调用创建 pipeline，无缓存，不承诺优化性能。调用同步、运行时全局锁保护提交与 free/reset；调用方须串行化同一个 BLAS 句柄的访问和销毁，保证宿主 scalar 存活，禁止复用已销毁句柄。DeviceReset 后须使用新分配，句柄可继续使用。没有 batch、异步或低精度支持。
- `tests/gemm_test.cpp` 使用 double 累加 CPU 参考，覆盖九种 N/T/C 组合、矩形/尾 tile、整 tile、padding 和 offset、alpha/beta、零访问、退化维度、非法参数、别名和 reset 后复用，容差 `4e-5*max(1,abs(reference))`。多设备归属测试仅在至少两设备时运行。
- 算法参考：2026-11-24 阅读 [Tencent/ncnn GEMM Vulkan 调度](https://github.com/Tencent/ncnn/blob/master/src/layer/vulkan/gemm_vulkan.cpp) 与 [GEMM shader](https://github.com/Tencent/ncnn/blob/master/src/layer/vulkan/shader/gemm.comp) 的分块/shared-memory/转置组织；本实现自行编写，未复制或编译其源码，不采用 ncnn packing、广播 C、类型或宏。接口签名核对本机 CUDA 13.2 `cublas_api.h`；列主序/leading dimension/零 beta 语义参考 [cuBLAS GEMM 文档](https://docs.nvidia.com/cuda/cublas/index.html#cublas-t-gemm)。
- 2026-11-24 Windows / RTX 5090：Debug 和 Release 的 GEMM、CNN forward/stub、runtime memory、device query 五个程序均通过；启用 `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`、`VK_LAYER_VALIDATE_SYNC=1`，无 validation 错误。已从 loader 日志确认 validation DLL 实际加载；四个 BLAS C 符号经 DLL exports 验证。单设备环境跳过跨设备测试。IDE build/CTest 仍无法配置项目（诊断为空），改用 CMake CLI 构建及直接执行测试程序。C/C++ 和新 shader 均通过规定 clang-format 严格检查。

Flatten 对连续存储通常只是形状解释，不需要独立 GPU kernel；若涉及重排或非连续布局，则需后续布局转换接口，不能仅靠 reshape 冒充转换。全连接使用列主序 GEMM，不能沿用早期计划中的 row-major GEMM 假设；框架需通过矩阵视图及转置参数表达其布局。

### 池化与卷积反向（2026-11-24）

- `vkdnnPoolingBackward` 与 `vkdnnConvolutionBackwardData/Filter/Bias` 均为真实 Vulkan FP32 连续 NCHW，同步提交；复用 `convolution.comp`、三 buffer compute bridge、资源 barrier/fence，无 CPU 计算回退，无浮点 atomic。未新增 shader，因此两套工程的 shader 清单不变；CMake 新增 `vkdnn.cnn_backward` 测试。
- 每线程拥有一个 dx、dw 或 db，按固定次序 gather 归约。卷积支持现有 batch、groups/depthwise（含 multiplier）、矩形核、padding/stride/dilation 与 CONVOLUTION 核翻转。shape 必须与对应前向匹配，db 必须 `[1,K,1,1]`；坐标/元素范围沿用前向限制，越界或溢出不提交计算。
- 两个 backward workspace 查询成功写入零，`nullptr,0` 真正可用；可选 workspace 地址/大小完全忽略。保留已有 `ALGO_0` 枚举，但有**明确实现偏离**：NVIDIA 的 [cuDNN 8.9 算法说明](https://docs.nvidia.com/deeplearning/cudnn/archives/cudnn-890/api/index.html#cudnnConvolutionBwdDataAlgo_t) 将 data/filter ALGO_0 定义为隐式矩阵乘积加 atomic、非确定性；这里是本库零 workspace gather baseline，**不声称实现了 cuDNN ALGO_0 的内部算法或跨设备位精确兼容**。函数签名/参数顺序核对本机 CUDA 13.2 附带 cuDNN 9.14 `cudnn_cnn.h` / `cudnn_ops.h`。
- `out = alpha * gradient + beta * out`，宿主 float scalars；alpha=0 不验证或读取任何输入地址，beta=0 不读旧输出（可含 NaN）。NaN scalar、参与运算的 NaN/product/reduction 产生 NaN；padding 不产生乘积。描述符仍须合法。输入可以互相别名，任何被访问输入与输出实际范围重叠返回 NOT_SUPPORTED；未登记、释放后、非 float 对齐、容量不足、设备归属/当前设备错误返回 BAD_PARAM。错误不写输出；查询错误不写 size。
- Pool max 在 x 上重算 winner，**首个行优先最大值**获得全部 dy，含多个 `-Inf` 的并列；全 NaN 且 NOT_PROPAGATE 时无 winner。y 的描述符及地址范围仍校验，但不读取数值；调用方传匹配的未缩放前向结果，不能通过修改 y 改变导数。前向最大值与该选择一致，不更改现有前向。
- Pool average include 使用完整 `kh*kw`，exclude 使用有效坐标数，重叠窗口相加。NOT_PROPAGATE 时 NaN 输入按前向的忽略规则不接收梯度，但仍计入除数；PROPAGATE 时含 NaN 的窗口给其**所有覆盖输入**贡献 NaN（人为定义的不可导规则，不作有限差分断言）。max ties 与 NaN 行为是本库明确约定，不宣称 cuDNN/PyTorch 同值选择相同。
- 测试 `cnn_backward_test.cpp`：独立 double CPU 参考、全部小尺寸输入/权重/bias 的 CPU 中心差分，并抽样使用**真实 GPU 前向目标**中心差分；pool max 避开不可导点，ties/NaN/Inf 单独断言。覆盖 batch、矩形、groups/depthwise、翻转、padding/stride/dilation、overlap、退化单元素、大 stride、alpha/beta、beta0 旧 NaN、输入 NaN、offset、容量/对齐/重叠/shape/算法/句柄错误。
- 性能限制：直接 gather，不做 tiling/subgroup/GEMM/im2col 优化；dw/db 单线程串行归约，pool 对每个覆盖窗口重扫有效核。每调用建立 pipeline 并同步，适合正确性基线，不是高吞吐训练实现，无性能承诺。
- 实测 Windows / NVIDIA GeForce RTX 5090：Debug、Release 各 8 个测试程序全部直接运行通过（runtime_memory、device_query、cnn_stub、cnn_forward、gemm、convolution、activation_backward、cnn_backward）。`VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`、`VK_LAYER_VALIDATE_SYNC=1` 下无 validation warning/error、VUID 或同步 hazard；loader 日志确认 Khronos validation DLL 加载。日志位于 `build/pool_conv_backward_{Debug,Release}_validation.log`。原生 VS 工程两配置构建通过，并用同一新测试程序实际加载原生 DLL 再验通过；六个新增实现的 C 导出及 Vulkan/CRT 依赖已用 dumpbin 核对，无 CUDA/HIP 运行依赖。指定规则 C/C++ 与 GLSL 严格格式校验通过，`git diff --check` 通过。IDE CMake build/CTest 仍报无法配置，diagnostics 为空，使用已有 CMake 配置 CLI 构建及直接 exe 回退，**不宣称 IDE CTest 成功**。单 GPU 跳过跨设备测试；无跨厂商/性能验证。

#### 可核实源码检索与许可证

2026-11-24 检索 GitHub：ncnn 中 `pooling backward` 仅命中工具 proto/无关测试，**本次未找到可直接参考的 Vulkan pooling/conv backward 实现，不等于全 GitHub 没有源码**。MIOpen 猜测路径 `src/kernels/MIOpenConvBwdWrW.cl` 不存在，未将其作为已核实来源。下列 PyTorch CPU 实现实际读取，仅参考数学，**没有复制实现、加入第三方编译单元或 CUDA/HIP 依赖**：

| 来源 | 已核实发现 |
| --- | --- |
| [NaiveDilatedConvolution.cpp](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/NaiveDilatedConvolution.cpp) | dx 是 weight/dy 矩阵乘积再 col2im；dw 是 dy 与 im2col(x) 乘积；db 是 batch/spatial sum。本库从同一链式法则直接 gather，不分配 columns。 |
| [MaxPoolKernel.cpp](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cpu/MaxPoolKernel.cpp) | forward 保存 argmax，backward 将 dy 加回 winner；本库为零 workspace 重算 winner，采用本文 ties/NaN 规则。 |
| [AvgPoolKernel.cpp](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cpu/AvgPoolKernel.cpp) | backward 对窗口有效元素加 dy/divisor，include/exclude 区分分母；本库采用前向已有完整核面积语义。 |
| [PyTorch LICENSE](https://github.com/pytorch/pytorch/blob/main/LICENSE) | BSD-style 三条款（保留版权/许可/免责、不使用名称背书）；仅算法阅读，无代码移植或再分发。项目自身许可证仍待确定。 |

数学推导：对每个前向有效连接 `y[j] += x[i]*w[t]`，有 `dx[i] += dy[j]*w[t]`、`dw[t] += dy[j]*x[i]`，bias 为 `db[k] += dy[n,k,h,w]`。卷积翻转只改变连接所使用的权重坐标，groups 只限制连接集合。pool average 的局部导数是 `1/divisor`，max 是确定的 winner 指示函数；逆向枚举连接后每个线程只写自己的输出。

## 训练所需反向算子

| 梯度 | 接口与状态 |
| --- | --- |
| 卷积输入梯度 | `vkdnnConvolutionBackwardData`、对应 workspace 查询 |
| 卷积权重梯度 | `vkdnnConvolutionBackwardFilter`、对应 workspace 查询 |
| bias 梯度 | `vkdnnConvolutionBackwardBias` |
| 激活输入梯度 | `vkdnnActivationBackward` 支持本页列出的全部激活模式 |
| 池化输入梯度 | `vkdnnPoolingBackward` |
| Softmax 输入梯度 | `vkdnnSoftmaxBackward` |
| 全连接输入/权重梯度 | 复用 `vkblasSgemm`，调整转置和维度 |

分类交叉熵/损失归约、标签处理、初始输出梯度及参数更新仍需框架或后续扩展算子提供；SoftmaxBackward 本身不是交叉熵损失。当前集合不等于完整训练框架，也不能单独完成端到端训练。

### BatchNorm / GroupNorm / LRN / Dropout

接口见统一公开头文件 [vkdnn.h](../include/vkdnn/vkdnn.h)。描述符接口支持连续 FP32 或 BF16 NCHW；不需要 CUDA 运行时。参数和统计量支持显存分配内的四字节对齐偏移。参与同一调用的缓冲区范围不能重叠，Dropout 输入输出精确同址除外。计算遵循句柄设备的执行模式；直到完成前保留缓冲区。

- BatchNorm 使用 cuDNN 9.14 的描述符接口和统计量约定。Per-activation 归约 N，保存 `1×C×H×W`；Spatial 归约 N/H/W，保存 `1×C×1×1`。Spatial Persistent 等同 Spatial，不提供 cuDNN 的持久化实现。较长的 Spatial 训练及反向归约按通道分片，再合并统计量并并行回写；分片大小与张量形状无关，暂存由设备上下文管理。Spatial 推理在空间平面和输入输出偏移满足四元素对齐时可用 vec4 读写，其他情况保留标量路径。训练及反向使用总体方差；运行方差按样本方差更新。训练的运行统计和保存统计各自成对可选，反向不传保存统计时重新归约。无样本方差定义的单样本统计仅支持不更新运行统计。支持 alpha/beta 混合（反向分别用于数据和参数）。
- GroupNorm 按样本分组，要求 `C % groups == 0`。前向保存 `N×groups` 个均值和总体逆标准差；反向读取原输入和保存统计，覆盖 dx、dscale 和 dbias，不需要保存全张量 `X_hat`。通道参数和梯度均为 C 个元素。
- LRN 仅支持跨通道模式。偶数窗口前向右侧比左侧多一个通道，反向使用对应的逆窗口；反向 y 必须是未混合的前向输出（前向 alpha=1、beta=0）。
- Dropout 使用 Philox4x32-10 生成掩码并按 `1/(1-p)` 缩放。描述符在前向成功后推进计数；同版本重新 Set 并传入相同 seed 可重放序列。当前实现使用每个计数块的四路输出，而旧实现为每元素使用新计数块的首路，因此不保证跨版本随机序列相同。外部 RNG states 大小为 0，Set 传 NULL/0。设备 reserve 大小通过 `vkdnnDropoutGetReserveSpaceSize` 查询；当前为 4 字节缩放因子加每 4 元素 4 字节的保留位，反向不重抽随机数、不修改 reserve，即使 p=0 也需要 reserve。反向必须使用匹配前向的 reserve，最后一次反向完成前不得覆盖或释放；可多次读取同一份 reserve，重叠的前后向对使用独立区域。reserve 格式不与旧版 vkdnn 或 cuDNN 互通；上层决定推理逻辑。

`vkdnn.training_primitives` 覆盖两种 BatchNorm 归约、运行方差和权重、保存/重算反向、GroupNorm 分组及参数梯度、偶数 LRN 窗口的有限差分、Dropout 掩码复用及种子重置。性能验收应在相同 NCHW/FP32 形状测量正反向 GPU 窗口，排除描述符/缓冲区构造和传输；BatchNorm/LRN/Dropout 可对照 cuDNN 9.14，GroupNorm 对照 cccc 两阶段 CUDA 路径；Dropout 不比较掩码位模式。这里不宣称 CUDA 性能达标。

### ROI Align（CCCC FP32）

`vkdnnRoiAlignForwardEx` / `vkdnnRoiAlignBackwardEx` 使用连续 `[B,C,H,W]` 特征、`[B,1,R,4]` 框 `(x1,y1,x2,y2)` 和 `[B*R,C,K,K]` 输出（`batch * R + box`）。先按 `spatialScale` 缩放坐标，再在每个 bin 的中心减 `0.5` 取一个双线性样本。仅在样本严格超出 `[-1,W] × [-1,H]` 时返回 0；其余样本负坐标钳到 0，最右/最下端复用末列/末行。不调整退化或反向框。精确落在边界上的结果按上述开闭区间处理；对跨后端因 FP32 运算舍入差异落到边界不同侧的坐标不保证逐位一致。

反向仅向现有 `features.gradient` 累加 `output.gradient`，不清零、不缩放旧梯度，也不计算框梯度。重叠 RoI 使用原子累加，舍入顺序未指定。设备支持且启用 `VK_EXT_shader_atomic_float` 的 `shaderBufferFloat32AtomicAdd` 时，反向使用原生 FP32 原子加；其他设备保留整数 CAS 回退，前向不受影响。输入和写入区间不得重叠，同一个显存分配内不相交的 FP32 子区间可用。

可选基准以 `-DVKDNN_WINDOW_TIMING=ON -DVKDNN_ROI_ALIGN_CUDA_LIBRARY=<已有 CCCC CUDA 库路径>` 启用 `vkdnn_roi_align_bench`，不为 vkdnn 库增加 CUDA 依赖。依次用 `vulkan|cuda` 和 `forward|backward` 指定后端、方向（`|` 表示选项），后可附加 batch、每图框数、窗口内调用数和采样窗口数。使用设备计时窗口，上传和反向窗口前清零均不计入；两端的提交间隙都可能计入。每次独立运行只初始化所选后端，便于同一适配器串行交叉比较。

## 后续扩展（本轮不声明接口）

| 能力 | 参考方向 | 用途 |
| --- | --- | --- |
| 张量变换 | cuDNN TransformTensor | 布局/stride 转换 |
| reduction / elementwise | cuDNN ReduceTensor / OpTensor | 损失、统计与组合算子 |
| AXPY / scale | cuBLAS Saxpy / Sscal | 简单权重更新等基础向量操作 |
| batched GEMM | cuBLAS SgemmStridedBatched | 批处理矩阵工作负载 |

## 参考与兼容边界

- BLAS 参数形式核对本机 CUDA 13.2 的 `cublas_api.h`，使用常见公开名称 Sgemm，不暴露 cuBLAS 内部版本后缀 `_v2`。
- DNN 参数形式核对本机 CUDA 13.2 include 中 cuDNN 9.14.0 的 `cudnn_ops.h`，及 NVIDIA 官方 [cuDNN CNN API](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/cudnn-cnn-library.html) 与 [cuDNN Ops API](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/cudnn-ops-library.html)（2026-11-24）。
- 阅读本地 ncnn Vulkan ReLU 调度、Pooling padding 处理与 Softmax 的 max/exp/sum 归约组织作为算法参考；这里使用自行编写的单 shader 路径，无 ncnn 源码、内部类型或宏参与构建。
- 参考的是传统描述符式接口；其中若干 API 已被当前 cuDNN 标记 deprecated。本工程为清晰表达基本算子保留该风格，不声称实现 cuDNN backend graph API。
- 运行时已有 `vkGetErrorString(vkdnnError_t)`，因此不新增同名但状态类型不同的 cuDNN 错误字符串函数；不要将 DNN/BLAS 状态强制转换为运行时错误码。
- 不引入 CUDA、cuBLAS、cuDNN 链接或运行依赖，不承诺 ABI/完整枚举/数值语义兼容。实现前仍须逐项明确布局、别名、NaN、线程安全和资源生命周期。
