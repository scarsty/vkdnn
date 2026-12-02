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

## 变更与验证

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
