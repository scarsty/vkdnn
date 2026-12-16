# vkdnn

简体中文 | [English](README.en.md)

## 项目定位

vkdnn 是基于 Vulkan 的深度学习计算库，为推理和训练框架提供底层计算能力。矩阵运算和神经网络接口分别参考 cuBLAS 和 cuDNN 设计，不依赖这两个库，也不承诺接口或二进制兼容。模型组织、训练流程和优化器由调用框架负责。

常见 FP32 推理和训练所需的核心计算功能已基本具备，包括设备查询、显存管理和数据传输、通用矩阵乘法（GEMM）和批量矩阵乘法，以及卷积、激活、池化、归一化、Softmax 和局部注意力等算子的前向与反向计算。

另提供连续 FP32 训练辅助算子：阈值符号、加常数、逐元素除法、逐元素最大值及反向、zero-limit、L1 与 KL 的 log-variance 梯度、AdaDelta、RMSProp，以及使用调用方提供噪声的重参数化前后向。接口的阈值、梯度累加和别名规则见 `vkdnn.h`；这些算子没有独立的性能验收数据。

在 RTX 5090 上用严格 FP32 测试 2,000 种卷积形状，关闭 TF32，不计选型时间。12,000 项数值均通过。95.65% 快于 cuDNN，2.37% 持平或慢 10% 以内，1.98% 慢超过 10%。

## 开发路线

在现有 FP32 基础上，已支持 BF16 输入、FP32 累加和输出的矩阵乘法及其批量形式。下一步将扩展低精度算子覆盖，并验证卷积和完整训练流程，同时持续检查 FP32 的正确性和性能。当前能力见[矩阵运算说明](docs/BLAS.md)，后续里程碑见[开发计划](PLAN.md)。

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

Windows x64 的 Release 构建可选用 [SM120 FP32 GEMM](tools/sm120/README.md)，默认构建无需 CUDA 工具链。

### Visual Studio

在 Windows 上，可用 Visual Studio 2026 打开[解决方案](vkdnn.sln)。安装 C++ 桌面开发工具、Windows SDK 和 Vulkan SDK 后，选择 x64 配置并生成解决方案。测试使用上述 CMake 方式运行。

## 参与开发

欢迎提交问题报告、测试用例和改进建议。报告问题时，请注明设备、驱动、构建配置和最小复现步骤。新增功能应附参考结果和边界测试；性能改动应提供可复现的对照基准，并说明受益范围及可能的退化。

作者可用于验证的设备有限，只能对自己实际测试过的设备上的性能作出保证。对于有 cuDNN 对照的算子，在相同测试条件下，通常要求耗时与 cuDNN 持平或略低；耗时超过 cuDNN 的 1.10 倍的改动通常不予接受。具体要求见[开发标准](DEVELOPMENT.md)。

## 参考项目

[参考项目与资料](docs/REFERENCES.md)列出了算法与实现来源、接口规范、对照库和测试模型。

## 许可证

本项目尚未选定开源许可证。代码可见不代表已获得开源许可；第三方材料适用各自的许可证。
