# vkdnn 参考项目与资料

本页记录 vkdnn 开发中参考过的项目、具体用途和可追溯的版本。感谢各项目作者和维护者。第三方材料的版权和许可条款以各自上游为准。下列项目涵盖算法研究、实验和测试，运行 vkdnn 所需的依赖见[构建说明](../README.md#构建方法)。

## 算法与实现

| 项目 | 参考内容 | vkdnn 记录 |
|---|---|---|
| [Tencent/ncnn](https://github.com/Tencent/ncnn/tree/master/src/layer/vulkan) | Vulkan 算子调度、GEMM 分块、共享内存与转置读取。 | [算子说明](CNN_OPERATORS.md) |
| [crafcat7/ncnn-MoE-Runtime](https://github.com/crafcat7/ncnn-MoE-Runtime/tree/ce987bd7a067ecc9fbe0bcf86f7cc016f0a92ed6/src/kernels/vulkan) | 分组查询共享 K/V、分段结果合并、同分时稳定选块。vkdnn 另行实现训练梯度。 | [分组查询与选块](NOT_CONVOLUTION.md#study42) |
| [732857315/nncoss](https://github.com/732857315/nncoss/tree/b027a960d81923c2d5ad686f8131b8fc47b58992/crates/nncoss-gpu-kernels/src) | 逐行可见区间、注意力裁剪、分组 SwiGLU 与投影融合。 | [区间注意力与门控](NOT_CONVOLUTION.md#study49) |
| [GIBEREZ/ncnn-cuda](https://github.com/GIBEREZ/ncnn-cuda/tree/8e1a3413b8f1e6d93735c49a87a9d17046a1e8b1/src/layer/cuda) | 通道重排、Softmax、内积归约、窄矩阵分块和池化窗口复用。重叠池化前向的邻居交换候选经测试未采用。 | [通道与池化](NOT_CONVOLUTION.md#study48)、[投影与反向](NOT_CONVOLUTION.md#study49) |
| [PyTorch](https://github.com/pytorch/pytorch/tree/134179474539648ba7dee1317959529fbd0e7f89/aten/src/ATen/native) | 卷积及池化反向语义、CUDA 注意力选型、GQA、分块 Softmax 及梯度。另用于精度与性能对照。 | [CNN 反向](CNN_OPERATORS.md)、[注意力](NOT_CONVOLUTION.md#study45) |
| [NVIDIA/CUTLASS](https://github.com/NVIDIA/cutlass/tree/f7b19de32c5d1f3cedfc735c2849f12b537522ee) | SIMT 矩阵乘法、线程输出分块、隐式 GEMM 卷积与流水调度。 | [开发记录](../DEVELOPMENT.md) |
| [oneDNN](https://github.com/uxlfoundation/oneDNN/blob/0d59840a18e60823a427631571d2b5799fa11a59/src/gpu/intel/gemmstone/README.md) | Intel GPU 的工作组遍历、分段归约与内核选型。 | [GEMM 分块与复用实验](#gemm-refs67) |
| [OpenBLAS](https://github.com/OpenMathLib/OpenBLAS/blob/e4a2fad16213d5b69f0aa36e9b9bf220edc7f17f/driver/level3/level3.c) | CPU SGEMM 的面板打包、寄存器分块和广播复用。 | [GEMM 分块与复用实验](#gemm-refs67) |
| [ROCm/rocBLAS](https://github.com/ROCm/rocm-libraries/blob/develop/projects/rocblas/library/src/tensile_host.cpp) 与 [Tensile](https://github.com/ROCm/rocm-libraries/blob/develop/shared/tensile/Tensile/Common.py) | 按问题规格和设备选核，联合研究寄存器分块、归约深度、预取距离和工作组遍历顺序。 | [矩阵运算](BLAS.md) |

<a id="ncnn-alignment"></a>
### ncnn 的分配和视图对齐

[Tencent/ncnn 默认分配器](https://github.com/Tencent/ncnn/blob/388f0917d41b934ce084b347cbf273923a570aef/src/allocator.h#L25-L73)按构建选项将 CPU 分配起点对齐到 16、32 或 64 字节。[Mat::row_range 和 Mat::range](https://github.com/Tencent/ncnn/blob/388f0917d41b934ce084b347cbf273923a570aef/src/mat.h#L1745-L1783)直接对原指针加偏移。[VkBlobAllocator](https://github.com/Tencent/ncnn/blob/388f0917d41b934ce084b347cbf273923a570aef/src/allocator.cpp#L662-L681)另行考虑 Vulkan 设备的缓冲区偏移和映射要求。用于检查[矩阵视图的对齐条件](NOT_CONVOLUTION.md#study58-gemm)，vkdnn 以实际视图地址和列跨度决定能否做向量访问。

### Vulkan Cooperative Matrix 的输入精度

[《Vulkan Cooperative Matrix 简明教程》](https://zhuanlan.zhihu.com/p/2016340043019596072)及其[配套示例](https://github.com/futz12/cm_gemm_example/blob/0824f98f3932caa09b00d44d977565da85745a4b/main.cpp)可用于理解设备属性查询和子组矩阵分块。示例使用 FP16 输入、FP32 累加。选择路径时需同时核对 A、B、累加器和输出的类型。vkdnn 已有 BF16 输入、FP32 累加的协作矩阵实现。

在 RTX 5090 上实查 KHR、NV 和 NV 灵活尺寸接口，当前驱动均未列出 A、B 同为 FP32 的配置，严格 FP32 GEMM 继续使用标量乘加。教程第 6.8 节在计算与下一块加载之间设置了屏障，交替缓冲本身不能证明访存与计算已重叠。本次仅作技术对照。

<a id="gemm-cutlass147"></a>
### CUTLASS 4.2 的 SIMT SGEMM 对照

使用 [NVIDIA CUTLASS 4.2.0](https://github.com/NVIDIA/cutlass/tree/v4.2.0) 的 [GemmSplitKParallel](https://github.com/NVIDIA/cutlass/blob/v4.2.0/include/cutlass/gemm/device/gemm_splitk_parallel.h) 在独立 CUDA 实验中对照严格 FP32 cuBLAS。参考 [MmaMultistage](https://github.com/NVIDIA/cutlass/blob/v4.2.0/include/cutlass/gemm/threadblock/mma_multistage.h) 的异步搬运分组、[线程级乘加](https://github.com/NVIDIA/cutlass/blob/v4.2.0/include/cutlass/gemm/thread/mma_sm50.h) 的交替遍历和[工作组映射](https://github.com/NVIDIA/cutlass/blob/v4.2.0/include/cutlass/gemm/threadblock/threadblock_swizzle.h)。对应的 Vulkan 实验分别验证乘加顺序、布局和搬运时机。默认构建不依赖 CUTLASS。

另用 [Gemm 的串行 Split-K](https://github.com/NVIDIA/cutlass/blob/v4.2.0/include/cutlass/gemm/kernel/gemm.h) 和 [Semaphore](https://github.com/NVIDIA/cutlass/blob/v4.2.0/include/cutlass/semaphore.h) 对照分段写回。独立实验通过 [VK_NV_cuda_kernel_launch](https://docs.vulkan.org/refpages/latest/refpages/source/VK_NV_cuda_kernel_launch.html) 启动自行编译的 SM120 模块，验证设备地址、工作区与同步开销。该扩展不属于默认构建的运行要求。

已归档的 SM120 CUBIN 实验 使用上述 CUTLASS 4.2.0 的串行 Split-K、[SIMT 线程映射](https://github.com/NVIDIA/cutlass/blob/v4.2.0/include/cutlass/gemm/threadblock/default_mma_core_sm80.h) 和多级流水。构建时在私有副本调整向量访问宽度、整块预取条件及 NT 写回，保留原版权和 [BSD-3-Clause 许可](https://github.com/NVIDIA/cutlass/blob/v4.2.0/LICENSE.txt)。见[实测范围与限制](NOT_CONVOLUTION.md#gemm-sm120)。

<a id="gemm55"></a>
### 严格 FP32 GEMM 调研

以下资料用于[调度与预取研究](NOT_CONVOLUTION.md#study55-gemm)，本轮仅作分析与候选设计。

- Osama 等，[Stream-K: Work-centric Parallel Decomposition for Dense Matrix-Matrix Multiplication on the GPU](https://arxiv.org/abs/2301.03598)，第 5.2 节。对照 [CUTLASS 的 Stream-K 分块选择](https://github.com/NVIDIA/cutlass/blob/3608c7be74ef2b3e3710a14b732470a570fe33bb/include/cutlass/gemm/threadblock/threadblock_swizzle_streamk.h)，分析最后一整批与剩余工作合并的条件和归约代价。
- [CLBlast 的 GEMM 路径说明](https://github.com/CNugteren/CLBlast/blob/e040b54eb94db94d22131658d96ccbe0711ec5aa/doc/details_gemm.md)及[主循环](https://github.com/CNugteren/CLBlast/blob/e040b54eb94db94d22131658d96ccbe0711ec5aa/src/kernels/level3/xgemm_part3.opencl)。比较通用直接计算、预排布、独立缓存 A/B 和循环展开。
- [yzhaiustc 的 SGEMM Kernel 11](https://github.com/yzhaiustc/Optimizing-SGEMM-on-NVIDIA-Turing-GPUs/blob/a5c0d6ce593553cdf87848821b1433d7930d0cc4/include/kernel11.cuh)。对照全局内存预取、共享内存双缓冲和寄存器交替加载。

## 早期实验与实现对照

以下来源用于核对算法、设计候选或构建独立实验。候选是否进入正式库以对应实验的验收结论为准。

- [Alibaba/MNN](https://github.com/alibaba/MNN/tree/master/source/backend/vulkan) 的 Vulkan 缓冲区与图像两种存储方式、矩阵乘法、转置卷积和训练图中的卷积梯度。
- [MegEngine](https://github.com/MegEngine/MegEngine/blob/47952c075d868665e1116214bea760d786144081/dnn/src/cuda/conv_bias/matmul/inplace_matmul_impl.cu) 的卷积分块与线程内输出复用，[BVLC/Caffe](https://github.com/BVLC/caffe/blob/18c795ebe8401cb82c9f8350664de665f1ec8733/src/caffe/util/im2col.cu) 的 im2col、col2im 空间映射及存储开销。
- [NVIDIA CUDA Samples](https://github.com/NVIDIA/cuda-samples/blob/9c688d7ff78455ed42e345124d1495aad6bf66de/Samples/2_Concepts_and_Techniques/convolutionSeparable/convolutionSeparable.cu) 的连续输入读取与分块边缘覆盖。
- [Lei Mao 的 CUDA-GEMM-Optimization](https://github.com/leimao/CUDA-GEMM-Optimization/tree/747e49b418bca18557581969c78333443055fd43) 的向量化读写，[Simon Boehm 的 SGEMM_CUDA](https://github.com/siboehm/SGEMM_CUDA/tree/5a7dcc513d951ba764d51bc9d587b3163f3a894d) 及[配套文章](https://siboehm.com/articles/22/CUDA-MMM)的线程束分块。后者的基准框架注明参考 [wangzyon/NVIDIA_SGEMM_PRACTICE](https://github.com/wangzyon/NVIDIA_SGEMM_PRACTICE)。
- [Cedric Nugteren 的 OpenCL SGEMM 教程](https://cnugteren.github.io/tutorial/pages/page8.html)介绍二维寄存器分块和输入复用。

## 接口、规范与性能基准

- [Khronos Vulkan](https://docs.vulkan.org/spec/latest/index.html) 提供计算、同步、设备限制和扩展的规范依据。
- [CUDA Runtime](https://docs.nvidia.com/cuda/cuda-runtime-api/)、[cuBLAS](https://docs.nvidia.com/cuda/cublas/) 和 [cuDNN](https://docs.nvidia.com/deeplearning/cudnn/) 用于核对接口与语义。cuBLAS、cuDNN 也用于 NVIDIA 性能对照。通过 cuBLAS 13.4.0 的 SGEMM 输入输出观察长归约的分段边界，用于评估 Vulkan 权重梯度分段与 FP32 舍入误差的关系。使用 [PyTorch Profiler](https://docs.pytorch.org/docs/stable/profiler.html) 记录 cuBLAS 13.4.0 的 SIMT SGEMM 内核名称、网格、线程数与共享内存用量，作为 Vulkan 双缓冲分块和归约段数的参考。
- [rocBLAS](https://rocm.docs.amd.com/projects/rocBLAS/en/latest/) 和 [MIOpen](https://rocm.docs.amd.com/projects/MIOpen/en/latest/) 用于 AMD 设备的矩阵乘法与神经网络算子对照。

## 模型与测试形状

下列项目提供网络定义、推理图或预处理参数。具体输入尺寸、去重方法和反向测试范围见[卷积报告](CONVOLUTION.md)与[非卷积报告](NOT_CONVOLUTION.md)。从推理图提取的形状只用于构造样本，梯度由 vkdnn 单独验证。

### 网络定义

- XPixelGroup/BasicSR（[v1.4.2](https://github.com/XPixelGroup/BasicSR/tree/v1.4.2)）
- milesial/Pytorch-UNet（[master](https://github.com/milesial/Pytorch-UNet/tree/master)）
- nagadomi/nunif（[master](https://github.com/nagadomi/nunif/tree/master)）
- nagadomi/waifu2x（[master](https://github.com/nagadomi/waifu2x/tree/master)）
- pytorch/vision（[v0.27.0](https://github.com/pytorch/vision/tree/v0.27.0)）
- ultralytics/ultralytics（[v8.2.0](https://github.com/ultralytics/ultralytics/tree/v8.2.0)、[v8.3.0](https://github.com/ultralytics/ultralytics/tree/v8.3.0)）
- ultralytics/yolov5（[v7.0](https://github.com/ultralytics/yolov5/tree/v7.0)）
- xinntao/Real-ESRGAN（[v0.3.0](https://github.com/xinntao/Real-ESRGAN/tree/v0.3.0)）

### nihui 的 ncnn 推理项目

- nihui/cain-ncnn-vulkan（[f9c08e9143](https://github.com/nihui/cain-ncnn-vulkan/tree/f9c08e9143c390f7f0efac3834ecdeae045d4e26)）
- nihui/ifrnet-ncnn-vulkan（[3592a70355](https://github.com/nihui/ifrnet-ncnn-vulkan/tree/3592a70355ec011fe7cefb3a9ba08b63d82a2b6d)）
- nihui/ncnn-android-mobilenetssd（[9d4d95de5a](https://github.com/nihui/ncnn-android-mobilenetssd/tree/9d4d95de5a876741015a957a534365c612bb7c57)）
- nihui/ncnn-android-nanodet（[321276bf9f](https://github.com/nihui/ncnn-android-nanodet/tree/321276bf9fd465896dd685d64ab0bb08dd68179b)）
- nihui/ncnn-android-ppocrv5（[458269b48a](https://github.com/nihui/ncnn-android-ppocrv5/tree/458269b48a434a4301070f83f7ce90e8fd11180f)）
- nihui/ncnn-android-rvm（[9af4074c8d](https://github.com/nihui/ncnn-android-rvm/tree/9af4074c8d11c4e2f2093e7030358106fef3d6ae)）
- nihui/ncnn-android-scrfd（[35c1c26867](https://github.com/nihui/ncnn-android-scrfd/tree/35c1c2686715a91f18ca080182df3353e5f2831d)）
- nihui/ncnn-android-yolo11（[8199a1118e](https://github.com/nihui/ncnn-android-yolo11/tree/8199a1118e6f6197594c316ee20795a5696e3e41)）
- nihui/realcugan-ncnn-vulkan（[395302c5c7](https://github.com/nihui/realcugan-ncnn-vulkan/tree/395302c5c70f1bff604c974e92e0a87e45c9f9ee)）
- nihui/realsr-ncnn-vulkan（[b7f890ee27](https://github.com/nihui/realsr-ncnn-vulkan/tree/b7f890ee2704ccea76c73d9fd4d5b3298dd1beca)）
- nihui/rife-ncnn-vulkan（[a7532fc3f9](https://github.com/nihui/rife-ncnn-vulkan/tree/a7532fc3f9f8f008cd6eecd6f2ffe2a9698e0cf7)）
- nihui/srmd-ncnn-vulkan（[40604fa98b](https://github.com/nihui/srmd-ncnn-vulkan/tree/40604fa98b86985e6887cc65c49cb30440cee94a)）

<a id="rocblas-gfx1100"></a>
### rocBLAS 与 Tensile 的 FP32 GEMM 选核

复核 [ROCm/rocm-libraries 的 rocBLAS 目录](https://github.com/ROCm/rocm-libraries/tree/fd9535b9d1f1e691795d80020595acecf86bc6a6/projects/rocblas)。[SGEMM 入口](https://github.com/ROCm/rocm-libraries/blob/fd9535b9d1f1e691795d80020595acecf86bc6a6/projects/rocblas/library/src/blas3/rocblas_gemm_imp.hpp#L194)调用内部 GEMM 模板。[Tensile 分支](https://github.com/ROCm/rocm-libraries/blob/fd9535b9d1f1e691795d80020595acecf86bc6a6/projects/rocblas/library/src/tensile_host.cpp#L1582-L1659)按问题和设备选择解，并由适配器启动内核。参考 [Tensile 参数定义](https://github.com/ROCm/rocm-libraries/blob/fd9535b9d1f1e691795d80020595acecf86bc6a6/shared/tensile/Tensile/Common.py)与[工作组映射](https://github.com/ROCm/rocm-libraries/blob/fd9535b9d1f1e691795d80020595acecf86bc6a6/shared/tensile/Tensile/KernelWriterAssembly.py#L4227)，在 Vulkan 端分别测试寄存器分块、预取距离、列宽与工作组排列。

公开源码版本与 Windows 实测版本不同。实测通过 rocBLAS 内部日志确认 Tensile 后端，再通过 [Tensile 调试输出](https://github.com/ROCm/rocm-libraries/blob/fd9535b9d1f1e691795d80020595acecf86bc6a6/shared/tensile/Tensile/Source/lib/source/Debug.cpp#L108-L130)核对获选内核。解编号仅对当时的库和设备有效。[RX 7900 XTX 结果](NOT_CONVOLUTION.md#amd-gemm62)。

<a id="gemm-refs67"></a>
### oneDNN 与 OpenBLAS 的 GEMM 分块和数据复用

- oneDNN 的 NVIDIA 矩阵乘法实现调用 [cuBLAS](https://github.com/uxlfoundation/oneDNN/blob/0d59840a18e60823a427631571d2b5799fa11a59/src/gpu/nvidia/cudnn_matmul_impl.hpp#L436-L463) 或 [cuBLASLt](https://github.com/uxlfoundation/oneDNN/blob/0d59840a18e60823a427631571d2b5799fa11a59/src/gpu/nvidia/cudnn_matmul_lt_impl.hpp#L745-L761)。可直接研究算法的是 Intel GPU 的 [GEMMstone 选型器](https://github.com/uxlfoundation/oneDNN/blob/0d59840a18e60823a427631571d2b5799fa11a59/src/gpu/intel/gemmstone/selector/kernel_selector.cpp)和[自动调优方法](https://github.com/uxlfoundation/oneDNN/blob/0d59840a18e60823a427631571d2b5799fa11a59/src/gpu/intel/gemmstone/doc/algorithms/multiopt.md)。其中按多组问题筛选少量通用策略的做法适用于 vkdnn。Intel 指令、并发工作组数和缓存参数需要按目标设备重新测量。
- 参考[工作组遍历](https://github.com/uxlfoundation/oneDNN/blob/0d59840a18e60823a427631571d2b5799fa11a59/src/gpu/intel/gemm/jit/walk_orders.hpp#L70-L156)和 [Stream-K 负载均衡](https://github.com/uxlfoundation/oneDNN/blob/0d59840a18e60823a427631571d2b5799fa11a59/src/gpu/intel/gemmstone/doc/algorithms/stream_k.md)，在 Vulkan 实验中测试分带蛇形遍历、让一部分工作组从相同 K 位置开始，以及为跨输出块的工作组减少计算量。实验沿用固定顺序的独立归约，未引入跨工作组自旋等待。
- OpenBLAS 的 [Level 3 驱动](https://github.com/OpenMathLib/OpenBLAS/blob/e4a2fad16213d5b69f0aa36e9b9bf220edc7f17f/driver/level3/level3.c#L347-L422)分块并打包输入，[Skylake-X SGEMM](https://github.com/OpenMathLib/OpenBLAS/blob/e4a2fad16213d5b69f0aa36e9b9bf220edc7f17f/kernel/x86_64/sgemm_kernel_16x4_skylakex.c#L92-L117)把 B 的标量广播给多个 A 向量。vkdnn 的计算块也在多次 FMA 间复用操作数。另测将这种复用扩展到 Vulkan 子组，在 RTX 5090 上显式交换数据比直接读取共享内存慢。

上述资料用于算法研究和独立的 Vulkan 实验，未新增运行时依赖。正式实现和性能基线见[严格 FP32 GEMM](NOT_CONVOLUTION.md#gemm-panel64)。

<a id="gemm-compiler-references"></a>
### Vulkan 编译器和 Blackwell 指令调度

- [Mesa NVK](https://docs.mesa3d.org/drivers/nvk.html) 支持消费级 Blackwell，要求 Linux 6.6 或更高版本。本次从 [Mesa 镜像的固定提交](https://github.com/chaotic-cx/mesa-mirror/tree/96936b0eae6189538a40c5fe9db19b942601c15d/src/nouveau/compiler/nak) 核对 NAK。其 [编译流程](https://github.com/chaotic-cx/mesa-mirror/blob/96936b0eae6189538a40c5fe9db19b942601c15d/src/nouveau/compiler/nak/api.rs#L499-L555) 在寄存器分配前后分别调度，之后计算指令依赖。[SM120 延迟模型](https://github.com/chaotic-cx/mesa-mirror/blob/96936b0eae6189538a40c5fe9db19b942601c15d/src/nouveau/compiler/nak/sm120_instr_latencies.rs#L8-L21) 使用 SM100 数据并为消费级芯片补偿。适合参考依赖分析，另基于 Mesa 提交 `69fc6b4` 构建 Windows 离线编译器并完成 [GEMM 对照实验](NOT_CONVOLUTION.md#gemm-sm120)，已归档。该提交的 NAK IR 和编码器中未找到显式 LDGSTS 操作。
- [Shaderc](https://github.com/google/shaderc)、[Slang](https://github.com/shader-slang/slang)、[DXC](https://github.com/microsoft/DirectXShaderCompiler/blob/main/docs/SPIR-V.rst) 用于[同一 NT 算法的前端对照](NOT_CONVOLUTION.md#gemm-compiler-study)。[LLVM SPIR-V](https://llvm.org/docs/SPIRVUsage.html) 和 [clspv](https://github.com/google/clspv) 只查阅了目标环境和输出格式，未计时。
- [Vulkan SPIR-V 环境](https://docs.vulkan.org/spec/latest/appendices/spirvenv.html#spirvenv-capabilities)、[SPIR-V 指令语法](https://github.com/KhronosGroup/SPIRV-Headers/blob/main/include/spirv/unified1/spirv.core.grammar.json) 用于核对异步复制所需的能力。[管线二进制](https://docs.vulkan.org/refpages/latest/refpages/source/VkPipelineBinaryDataKHR.html)和[着色器对象二进制](https://docs.vulkan.org/refpages/latest/refpages/source/vkGetShaderBinaryDataEXT.html)用于回读和复用驱动产物。另查阅 [VK_NV_cuda_kernel_launch](https://docs.vulkan.org/refpages/latest/refpages/source/VK_NV_cuda_kernel_launch.html) 和 [VK_NVX_binary_import](https://docs.vulkan.org/refpages/latest/refpages/source/VK_NVX_binary_import.html) 的输入要求。

### AMD MIOpen 卷积

对照 ROCm 官方仓库提交 [234a0bfa](https://github.com/ROCm/rocm-libraries/tree/234a0bfa2b8ce85a419f02a19628e0fff500038d/projects/miopen) 中的 [Winograd RxS 求解器](https://github.com/ROCm/rocm-libraries/blob/234a0bfa2b8ce85a419f02a19628e0fff500038d/projects/miopen/src/solver/conv/conv_winoRxS.cpp#L520-L570)及其[架构和内核选择](https://github.com/ROCm/rocm-libraries/blob/234a0bfa2b8ce85a419f02a19628e0fff500038d/projects/miopen/src/solver/conv/conv_winoRxS.cpp#L894-L945)，参考 gfx11 FP32 F(2,3) [步幅 1](https://github.com/ROCm/rocm-libraries/blob/234a0bfa2b8ce85a419f02a19628e0fff500038d/projects/miopen/src/kernels/Conv_Winograd_v30_3_1_gfx11_fp32_f2x3_stride1.inc)和[步幅 2](https://github.com/ROCm/rocm-libraries/blob/234a0bfa2b8ce85a419f02a19628e0fff500038d/projects/miopen/src/kernels/Conv_Winograd_v30_3_1_gfx11_fp32_f2x3_stride2.inc)的分块思路。vkdnn 独立编写 Vulkan 着色器和调度，未复制 AMD 汇编，无 MIOpen 运行依赖。

Windows MIOpen 3.6.1 的诊断日志在 5×5 步幅 2 前向及部分 3×3 步幅 1 前向、输入梯度上选中 ConvBinWinogradRxSf2x3g1。开发分支源码用于理解算法，不能据此认定与实测二进制逐行一致。计时关闭诊断日志。
