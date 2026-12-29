# BLAS 支持范围

`vkblasSgemm` 与 `vkblasSscal` 使用同步 FP32 Vulkan compute；句柄绑定创建时的当前设备，标量仅支持 HOST pointer mode，无 CUDA 运行依赖，不承诺 cuBLAS ABI 兼容。

## BF16 GEMM

`vkblasGemmEx` 与 `vkblasGemmStridedBatchedEx` 采用 CUDA 13.2 cuBLAS 的参数顺序。A/B 同为 BF16 时，C 可以为 BF16 或 FP32。A/B 同为 FP32 时，C 为 FP32。累加和宿主 α/β 均为 FP32。只接受 `VKBLAS_COMPUTE_32F` 和 `VKBLAS_GEMM_DEFAULT`。BF16 输出使用流内复用的 FP32 累加缓冲，β 非零时先读取已有 C，最后一次写回时舍入到最近偶数，跳过列与批间的填充。

调用方负责准备 BF16 输入，并在 Ex 接口中指定类型。FP32 GEMM 和批量 GEMM 保持 FP32 计算。

- 矩阵按列存储，支持 N/T/C、带补齐的主维度、子视图及正或零批步长；步长单位为各矩阵的元素数。BF16 输入输出至少按 2 字节对齐，FP32 输出按 4 字节对齐。两份输入可互相重叠，输出不能与有效输入重叠；批量输出片必须互不重叠。
- `α=±0` 或 `K=0` 不访问 A/B，`K=0` 也不读取 α；`β=±0` 不读旧 C。空输出不访问矩阵；不支持的类型组合或超设备限制的视图返回错误。浮点累加次序、次正规数和特殊值的表现可能随设备与路径而异。
- 没有原生 BF16 扩展时，通用路径按位加载并在工作组内将 BF16 展开为 FP32，不生成整张 FP32 临时矩阵。符合设备能力与工作量条件时使用子组或工作组协作矩阵，非整块用掩码或张量寻址处理。工作组路径使用 Vulkan 1.3 下的可选扩展；不提高通用路径的 Vulkan 1.2 基线。构建 BF16 shader 已验证 Vulkan SDK 1.4.363.0。

### 复现与 cuBLAS 的对照

```powershell
cmake -S . -B build-bf16 -DVKDNN_WINDOW_TIMING=ON -DVKDNN_BF16_CUDA_BENCH=ON
cmake --build build-bf16 --config Release --target vkdnn_bf16_gemm_bench
.\build-bf16\Release\vkdnn_bf16_gemm_bench.exe --backend both --cuda-timing graph
```

CUDA 工具包仅用于可选基准目标，运行基准前需让 CUDA DLL 可被找到。测试在同一 GPU 上使用相同的 BF16 输入、列主序和转置，FP32 累加与输出，α=1、β=0，不包含分配及显存传输。Vulkan 使用连续提交 GPU 窗口，包含队列空隙；CUDA 默认用事件包围图重放，排除逐次 CPU 提交。可用 `--cuda-timing stream` 另测 CUDA 普通提交，两端墙钟耗时也单列输出。基准校对抽样结果；较小矩阵、补齐、零访问和批步长另由 Debug 数值回归覆盖。

### RTX 5090 实测

#### 完整矩阵清单

[矩阵清单](../tests/matrix.csv)按算子、编号、批量和方向区分 1,000 项。MM、BMM 和 AddMM 的 dX、dW 用 BF16 输入、FP32 累加和输出，每轮抽查 24 点与 CPU 双精度点积的误差，包含首尾元素。AddMM 前向含 FP32 偏置，CUDA 端以 PyTorch 的矩阵乘和偏置加法组合计算。偏置梯度使用 BF16 归约。前向和偏置梯度均比对完整输出。三轮均不超过对照耗时的 1.10 倍才达标。FP32 加速比按各自三轮耗时中位数相除后取几何平均。

长 K、小输出矩阵可将归约拆为多个 BF16 协作矩阵乘，独立计算 FP32 部分和，再由归并内核应用 α、β 和输出步幅。仅当设备支持工作组协作矩阵、K 可按面板均分且临时空间不超过 128 MiB 时考虑该路径。临时缓冲复用当前流的部分和存储。

#### 独立 GEMM 样例

Windows，RTX 5090，驱动 621.47，CUDA 运行时报告 `13050`，cuBLAS 报告 `130400`。Release 基准使用 `--backend both --warmup 12 --samples 11`。每轮丢弃首个窗口，取其后 11 个窗口的中位数。两端每项每轮各抽查 24 个输出值，均通过。时间按一次调用计算，批量行计整批。

表中耗时与倍率分别取三轮中位数。倍率为同轮 vkdnn 耗时除以 cuBLAS 图重放耗时。“最大倍率”给出优化后三轮中的最大倍率，用于判定是否每轮都达标（≤1.10×）或都更快（<1×）。

| GEMM (M×N×K) | 原倍率 | vkdnn (µs) | cuBLAS (µs) | 当前倍率 | 最大倍率 | 相对 vkdnn FP32 加速比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 256³ NN | 3.289× | 2.073 | 2.465 | 0.842× | 1.0019× | 2.25× |
| 512³ NN | 1.534× | 4.625 | 5.692 | 0.813× | 0.8142× | 2.19× |
| 1024³ NN | 1.235× | 15.803 | 14.447 | 1.095× | 1.0963× | 3.92× |
| 2048³ NN | 1.003× | 99.950 | 99.650 | 1.004× | 1.0049× | 2.56× |
| 4096³ NN | 1.025× | 680.328 | 632.424 | 1.076× | 1.0951× | 3.13× |
| 4096×1024×2048 NN | 0.997× | 99.964 | 100.156 | 0.998× | 1.0001× | 2.57× |
| 2048×4096×1024 TN | 1.086× | 112.994 | 104.386 | 1.083× | 1.0843× | 2.71× |
| 2048×1024×4096 NT | 1.046× | 108.324 | 103.226 | 1.048× | 1.0501× | 2.68× |
| 50×256×256 NT，批量 50 | 0.849× | 7.196 | 9.215 | 0.781× | 0.7812× | 2.94× |
| 256×256×50 TN，批量 50 | 0.941× | 7.193 | 8.149 | 0.883× | 0.8843× | 1.87× |

同卡以 `--backend vkdnn --precision fp32` 复测相同形状，以两种精度各自的三轮耗时中位数相除，几何平均加速比为 2.63×。这 10 项中，达标项由 7 项增至 10 项，三轮均快于 cuBLAS 的由 2 项增至 3 项。对于对齐、整块的单矩阵 NN，工作组较少时将输出块从 64×64 缩小到 32×32，让更多工作组并行执行 BF16 协作矩阵乘加。中等规模保留 64×64，按网格和归约长度选择 K 分块。更大的方阵、转置及批量路径保持原选择。小矩阵的 Vulkan 窗口容易受提交间隙影响。上述结果不代表端到端训练速度或 Tensor Core 利用率。

另用 Nsight Systems 2025.6.3 的 GB20x 指标集以 20 kHz 采样，只运行 Vulkan 后端。从首个 Vulkan 工作负载开始到最后一个结束，256³、512³、1024³ NN 的 `Tensor Active [Throughput %]` 均值依次为 3.1%、16.6%、46.1%，相同形状 FP32 对照均为 0%。这些结果支持三个 BF16 路径实际使用 Tensor Core。该指标覆盖整张卡，包含工作负载之间的间隙，不能当作单个内核执行期间的利用率。性能表使用未开启分析器的数据。

## vkblasSscal

签名核对本机 CUDA 13.2 `cublas_api.h` 的 `cublasSscal_v2`：

```c
vkblasStatus_t vkblasSscal(vkblasHandle_t handle, int n,
                         const float* alpha, float* x, int incx);
```

- 原地执行 `x[i * incx] = *alpha * x[i * incx]`，`0 <= i < n`，不改动间隔元素。
- 依照 BLAS SCAL 快速返回约定，`n <= 0` 或 `incx <= 0` 成功且不访问 alpha/x；仍检查句柄与当前设备。负步长不是反向遍历。
- 非空调用要求宿主 alpha 与当前设备运行时分配的 x，支持 4 字节对齐子视图。完整跨度 `(n-1)*incx+1` 必须落在同一分配内；末尾不要求额外 stride padding。alpha 为 1 也不跳过范围验证。
- alpha 为零仍读取并乘以原始 x，不作为 memset：NaN/Inf 参与 IEEE 浮点乘法。非正规数与精确浮点行为取决于 Vulkan 设备，不保证跨设备逐位一致。
- 复用 GEMM 的 registry、device/range validation、descriptor、同步与 shader 构建路径，不增加构建目标。shader 用独立分支处理向量，二维 dispatch 覆盖较长向量。
- 超过 32 位 shader 索引、设备 storage-buffer 或 dispatch 上限返回 `NOT_SUPPORTED`；不支持设备标量、64 位整数接口或异步调用。当前复用 16×16 工作组与 GEMM shared-memory 能力门槛，未作性能优化。
- 参数及地址错误返回 `INVALID_VALUE`，空句柄返回 `NOT_INITIALIZED`；释放后的地址不可复用。句柄生命周期与串行化契约沿用 SGEMM。

参考：[cuBLAS SCAL](https://docs.nvidia.com/cuda/cublas/index.html#cublas-t-scal) 与其链接的 Netlib SCAL。
`tests/gemm_test.cpp` 验证 GPU 数值、正步长、子视图/保护元素、跨工作组及二维 dispatch、空操作、错误参数、释放后地址和 reset 后重建，并保留 SGEMM 回归。
