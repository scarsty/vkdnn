# BLAS 支持范围

`vkblasSgemm` 与 `vkblasSscal` 使用同步 FP32 Vulkan compute；句柄绑定创建时的当前设备，标量仅支持 HOST pointer mode，无 CUDA 运行依赖，不承诺 cuBLAS ABI 兼容。

## BF16 GEMM

`vkblasGemmEx` 与 `vkblasGemmStridedBatchedEx` 采用 CUDA 13.2 cuBLAS 的参数顺序。支持 A/B 同为 BF16 或同为 FP32，C、累加和宿主 α/β 均为 FP32；只接受 `VKBLAS_COMPUTE_32F` 和 `VKBLAS_GEMM_DEFAULT`。既有 SGEMM 接口和默认路径不变。当前不支持 BF16 输出、设备标量或自动格式转换。

- 矩阵按列存储，支持 N/T/C、带补齐的主维度、子视图及正或零批步长；步长单位为各矩阵的元素数。BF16 输入至少按 2 字节对齐，FP32 输出按 4 字节对齐。两份输入可互相重叠，输出不能与有效输入重叠；批量输出片必须互不重叠。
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

Windows、驱动 617.42、Vulkan SDK 1.4.363.0；基准用 CUDA 13.2 SDK 构建，运行时自报 `13040`、cuBLAS 自报 `130400`。Release 按 CUDA → Vulkan → Vulkan → CUDA 串行交叉运行；每轮先预热 12 次，丢弃首个窗口，取 11 个窗口的中位数。每个窗口重复相同 GEMM，表中每一项为一次 GEMM 调用（批量行计整批）的 GPU 窗口平均耗时，两次配对分别列出。

| GEMM (M×N×K) | vkdnn (µs) | cuBLAS 图重放 (µs) | Vulkan / cuBLAS | 两次均 ≤1.10× |
| --- | ---: | ---: | ---: | :---: |
| 256³ NN | 5.834 / 5.835 | 2.453 / 2.464 | 2.379× / 2.368× | 否 |
| 512³ NN | 9.783 / 9.784 | 5.631 / 5.649 | 1.737× / 1.732× | 否 |
| 1024³ NN | 21.977 / 22.087 | 14.315 / 14.340 | 1.535× / 1.540× | 否 |
| 2048³ NN | 114.176 / 113.988 | 99.054 / 98.960 | 1.153× / 1.152× | 否 |
| 4096³ NN | 881.472 / 832.232 | 625.568 / 625.944 | 1.409× / 1.330× | 否 |
| 50×256×256 NT，批量 50 | 7.571 / 7.265 | 9.098 / 9.063 | 0.832× / 0.802× | 是 |
| 256×256×50 TN，批量 50 | 7.444 / 7.468 | 8.034 / 8.040 | 0.927× / 0.929× | 是 |

这两种批量形状在 GPU 窗口内快于 cuBLAS，不能直接等同于端到端加速。CUDA 改为实时提交时，事件窗口分别测得 6.814、8.689、16.469、100.792、629.192、10.467 和 10.361 µs（按表顺序）；该口径可能计入 CPU 供给空隙。把双方重复次数限制为 32、消除 Vulkan 的跨批分提交后，前三种方阵仍为 2.214×、1.689×、1.535×，所以差距不只来自跨批提交。

工作组矩阵替代手工子组 staging 后，七个形状均缩短；例如 4096³ 由约 5269 µs 降至 832–881 µs。隔离对照中，更大的 K 分块对小方阵有收益，但 128 深度不利于大方阵和短 K 的 TN；扩大输出块在大方阵上也无收益。已有证据表明矩阵分块和输入装载路径影响实际速度，但尚未将剩余差距拆到显存、寄存器或矩阵流水线，不据此宣称硬件已饱和。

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
