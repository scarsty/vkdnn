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
| [ROCm/rocBLAS](https://github.com/ROCm/rocm-libraries/blob/develop/projects/rocblas/library/src/tensile_host.cpp) 与 [Tensile](https://github.com/ROCm/rocm-libraries/blob/develop/shared/tensile/Tensile/Common.py) | 按问题规格和设备选核，联合研究寄存器分块、归约深度、预取距离和工作组遍历顺序。 | [矩阵运算](BLAS.md) |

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
- [CUDA Runtime](https://docs.nvidia.com/cuda/cuda-runtime-api/)、[cuBLAS](https://docs.nvidia.com/cuda/cublas/) 和 [cuDNN](https://docs.nvidia.com/deeplearning/cudnn/) 用于核对接口与语义。cuBLAS、cuDNN 也用于 NVIDIA 性能对照。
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
