# vkdnn

简体中文 | [English](README.en.md)

## 项目定位

vkdnn 是基于 Vulkan 的深度学习计算库，为推理和训练框架提供底层计算能力。矩阵运算和神经网络接口分别参考 cuBLAS 和 cuDNN 设计，不依赖这两个库，也不承诺接口或二进制兼容。模型组织、训练流程和优化器由调用框架负责。

常见 FP32 推理和训练所需的核心计算功能已基本具备，包括设备查询、显存管理和数据传输、通用矩阵乘法（GEMM）和批量矩阵乘法，以及卷积、激活、池化、归一化、Softmax 和局部注意力等算子的前向与反向计算。

## FP32

[其他算子清单](tests/other.csv)中的训练辅助部分覆盖 16 个 FP32 接口，包括逐元素运算、损失梯度、重参数化前后向、按轴归约、梯度裁剪和优化器更新。两张显卡都统计这 95 项，分别对照 PyTorch CUDA 和 PyTorch ROCm，部分操作由多个算子组合实现。

两张显卡均采用严格 FP32 测试。NVIDIA 对照库为 CUDA Runtime/cuBLAS 13.4.0、cuDNN 9.20 和 PyTorch 2.12.0+cu132，AMD 矩阵乘对照 rocBLAS 5.8.0，AddMM 偏置使用 MIOpen 3.6.2。AMD 卷积和其他算子使用 ROCm 10.1、MIOpen 3.6.1 和 PyTorch 2.14.0+rocm10.1.0。

[卷积清单](tests/conv.csv)包含 1500 个形状，每个形状覆盖三个方向。RTX 5090 测 β=0 和 β=1，共 9000 项。MIOpen 3.6.1 的二维卷积接口仅支持 β=0，RX 7900 XTX 按此设置统计 4500 项。

每项须通过三轮数值检查。每轮耗时倍率均不超过 1.10 才达标。最慢项倍率取该行数值通过项中最大的三轮倍率中位数。“快于对照”要求三轮均严格快于对照。NVIDIA 按测试容差校验，AMD 卷积要求零误差。与 MIOpen 不一致的元素由 CPU 用 FP64 累加并舍入到 FP32，VKDNN 输出须与该参考值完全一致。按形状统计时，该形状的所有受测组合均须满足对应列的条件。

[矩阵乘清单](tests/matrix.csv)包含 MM、BMM 和 AddMM 共 1650 项，分别为 525、525 和 600 项。[其他算子清单](tests/other.csv)按 `group` 对应表格各行，按 `suite` 分为基础算子（`base`，888 项）、训练辅助（`training_helpers`，95 项）和网络与训练接口（`network`，545 项）。

## 性能统计

NVIDIA RTX 5090 和 AMD RX 7900 XTX 的完整 FP32、BF16 性能表已分别移至 [NVIDIA 性能统计](docs/NVIDIA_PERFORMANCE.md) 和 [AMD 性能统计](docs/AMD_PERFORMANCE.md)。卷积失败记录见 [AMD 专项记录](docs/AMD.md)。

## 技术方向

项目以 Vulkan 计算为基础，面向不同厂商的 GPU。优先维护可验证的通用实现，再根据设备能力和工作量启用优化，不按固定模型或固定输入尺寸指定实现。开发和验证目前以 Windows 为主，其他平台与设备的支持范围以实测为准。

## 构建方法

支持动态库和静态库构建。CMake 默认生成动态库；Windows 也可直接使用 Visual Studio 解决方案。

### CMake

需要 CMake 3.20 或更高版本、支持 C11 和 C++17 的编译器，以及 Vulkan SDK。在仓库根目录执行：

```sh
cmake -S . -B build
cmake --build build --config Debug
ctest --test-dir build -C Debug --output-on-failure
```

安装时运行 `cmake --install build --config Debug --prefix <安装目录>`。公开 C/C++ 接口统一使用 `#include <vkdnn/vkdnn.h>`。

函数前缀按所属库划分。基础运行时使用 `vk`，DNN 使用 `vkdnn`，BLAS 使用 `vkblas`。句柄、描述符和算法查询沿用所属库的前缀。详见[接口命名](DEVELOPMENT.md#命名与签名)。

vkdnn 的 GEMM 使用 Vulkan 和 SPIR-V，构建与运行无需 CUDA 工具链。RTX 5090 上两项严格 FP32 大矩阵测试的耗时比 cuBLAS 高约 5%～6%，现阶段接受这一差距，暂停专项优化。详见[测试与实验结论](docs/NOT_CONVOLUTION.md#gemm-sm120)。

### Visual Studio

在 Windows 上，可用 Visual Studio 2026 打开[解决方案](vkdnn.sln)。安装 C++ 桌面开发工具、Windows SDK 和 Vulkan SDK 后，选择 x64 配置并生成解决方案。测试使用上述 CMake 方式运行。

## 参与开发

欢迎提交问题报告、测试用例和改进建议。报告问题时，请注明设备、驱动、构建配置和最小复现步骤。新增功能应附参考结果和边界测试；性能改动应提供可复现的对照基准，并说明受益范围及可能的退化。

作者可用于验证的设备有限，只能对自己实际测试过的设备上的性能作出保证。对于有 cuDNN 对照的算子，在相同测试条件下，通常要求耗时与 cuDNN 持平或略低；耗时超过 cuDNN 的 1.10 倍的改动通常不予接受。具体要求见[开发标准](DEVELOPMENT.md)。

## 参考项目

[参考项目与资料](docs/REFERENCES.md)列出了算法与实现来源、接口规范、对照库和测试模型。

## 许可证

本项目尚未选定开源许可证。代码可见不代表已获得开源许可；第三方材料适用各自的许可证。
