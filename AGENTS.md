# 工程智能体指引

## 必须遵循的开发约定

- 修改本工程前阅读 [DEVELOPMENT.md](DEVELOPMENT.md)，其为工程开发标准；项目目标与进度见 [README.md](README.md) 和 [PLAN.md](PLAN.md)。
- **公开 API 风格模仿 CUDA Runtime、cuBLAS 和 cuDNN**：基础运行时参考 CUDA，矩阵计算参考 cuBLAS，神经网络算子参考 cuDNN。
- 有对应 API 时，除工程前缀外，函数名称、大小写、签名、参数顺序及枚举形式尽量保持一致。先核对本机 SDK 头文件或官方文档，不凭记忆另创接口。
- 基础运行时使用 `vkdnnError_t`、`vkdnnSuccess`、`vkdnnError...` 和 `vkdnnMemcpyKind`；复制统一为带方向枚举的 `vkMemcpy`。
- 保持 CUDA 风格的当前设备、隐式运行时上下文与 `void*` 显存地址，不重新向基础内存 API 增加显式上下文、内存句柄或 offset 参数。BLAS/DNN 层仍参考各自库的显式句柄和描述符模式。
- 底层只用 Vulkan 实现，不添加 CUDA/cuBLAS/cuDNN 运行依赖；不宣称 ABI 兼容，不虚构 Vulkan 无法提供的 CUDA 能力。必要偏离应明确说明并测试。
- ncnn 仅作算法和 Vulkan 实践参考，自行实现本工程 shader 与调度；不得直接编译 ncnn 源码或引入其内部类型/宏依赖。已有 third_party/ncnn 是参考快照，不是已实现算子，不能把下载源码当作完成功能。
- API 变更同步更新实现、调用方、测试及文档；保留 C ABI，验证动态库导出。
- 修改 C/C++ 或 CUDA 代码后，使用 `C:\project\_clang-format` 格式化本次修改文件，并通过 `--dry-run --Werror`；保留编码和 BOM，禁止嵌套三元表达式。
- 自有 `.comp` shader 也必须使用上述规则按 C++ 模式 clang-format（标准输入配合 `--assume-filename=shader.cpp`），同模式严格校验，并重新编译及测试；不批量改动第三方参考快照。
- GLSL 必须单独覆盖 `RemoveSemicolon: false`，避免 C++ 格式化删除 buffer block 的必要分号；具体继承命令见 DEVELOPMENT.md。
- GPU 相关改动需运行实际测试，资源/同步改动应启用 Vulkan validation layers；设备不可用时报告跳过，不能冒充通过。
- 优化按 [正式接入和达标分开验收](DEVELOPMENT.md#正式接入和达标分开验收)：对最新正式 Vulkan 的同场提速明显超过波动、正确性与回归通过，就接入，不等待追平 CUDA。CUDA 对标门槛只决定是否记作达标。
- 算子文件、构建模块和宿主符号按算法或数据流命名，不用输入张量尺寸命名。不得新增固定输入形状白名单、写死的张量地址步幅或网格；迁移旧实现按 DEVELOPMENT.md 的清理清单逐项验收，不能以改名、默认回退或放宽校验代替泛化。

## 已确认决策

- 基础运行时函数用 `vk`，DNN 层用 `vkdnn`，BLAS 层用 `vkblas`，包括各层的控制、查询和计算函数；基础 CNN 接口与桩状态见 [docs/CNN_OPERATORS.md](docs/CNN_OPERATORS.md)。BLAS 使用 cuBLAS 风格列主序 GEMM，不沿用早期 row-major 草案。

- 基础运行时接口已参考本机 CUDA 13.2，由显式上下文与分方向复制接口调整为 CUDA Runtime 风格；后续工作不得无故退回旧形式。
- 工程构建为动态库，直接链接 Vulkan 加载器；Windows 运行时依赖 `vulkan-1.dll`，不使用手动加载作为默认路径。
- 当前运行时复制为同步；同设备一维 D2D 直接使用 Vulkan 字节粒度复制，重叠拒绝。主机传输与 memset 仍使用 staging，二维复制保留现有对齐限制。
- CCCC 的设备转换扩展支持 FP32、FP16 与 BF16，缩窄按 CUDA round-to-nearest-even；概率交叉熵扩展仅 FP32、逐元素、不归约、不裁剪、不跳过零标签。不能与图训练交叉熵或 logits BCE 混用。
