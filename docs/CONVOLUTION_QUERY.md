# 卷积算法查询子集

卷积查询声明位于统一公共头 [vkdnn.h](../include/vkdnn/vkdnn.h)。接口参数顺序和性能结构字段参考本机 CUDA v13.2 include 中的 `cudnn_cnn.h`，math/determinism 枚举参考同目录 `cudnn_graph.h`、`cudnn_ops.h`。仅参考 API 形式，无 CUDA/cuDNN 运行依赖，**不提供 cuDNN ABI 兼容性**。

## 静态查询

- `vkdnnGetConvolutionForwardAlgorithm` 查询前向。
- `vkdnnGetConvolutionBackwardDataAlgorithm` 查询输入梯度。
- `vkdnnGetConvolutionBackwardFilterAlgorithm` 查询权重梯度。

三个接口都根据描述符返回一个候选。请求数量须为正，成功时仅填写首项并返回数量 1。时间为 NaN，表示没有试跑。当前调用方工作空间为零，临时缓冲由库管理。显式执行仍遵循调用方指定的算法。

默认候选为前向 DIRECT、反向 GATHER。NVIDIA 的 BF16 连续 NCHW 卷积还根据分组、滤波器、步长及填充选择适用的点卷积、Winograd 或隐式矩阵乘路径。分组卷积的权重较少且归约较长时，权重梯度优先使用分片归约。

## 实测查询

`vkdnnFindConvolutionForwardAlgorithmEx`、`vkdnnFindConvolutionBackwardDataAlgorithmEx` 和 `vkdnnFindConvolutionBackwardFilterAlgorithmEx` 使用实际设备数据测量可用算法。返回时间单位为毫秒。可用 `vkdnnSetConvolutionFindFast` 缩小搜索范围。接口参数和限制见[公共头文件](../include/vkdnn/vkdnn.h)，回归测试见[卷积查询测试](../tests/convolution_query_test.c)。
