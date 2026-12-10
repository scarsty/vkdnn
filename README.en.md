# vkdnn

[简体中文](README.md) | English

vkdnn is a deep learning compute library built on Vulkan Compute. It provides matrix operations in the style of cuBLAS and neural network operators in the style of cuDNN, giving inference and training frameworks a compute backend that can run on GPUs from different vendors.

## What vkdnn provides

- **Vulkan 1.2 runtime:** device discovery, memory allocation, data transfer, command submission, synchronization, and error reporting.
- **FP32 BLAS:** tiled column-major SGEMM, including strided batches, transpose modes, padded leading dimensions, and host-side alpha and beta. Device scalar pointer mode is not supported. `vkblasSasum` and `vkblasSdot` reduce contiguous or positive-stride device vectors on the GPU, including views with offsets. Only the final FP32 scalar is copied back. These vector reductions currently use a single workgroup and are not tuned for large vectors.
- **FP32 neural network operators:** 2D convolution on contiguous NCHW tensors, including batch, groups, depthwise convolution, padding, stride, dilation, and filter flipping; convolution gradients for inputs, weights, and bias; max and average pooling and their backward paths; ReLU, Sigmoid, Tanh, and GELU with the tanh approximation; and stable Softmax and LogSoftmax with backward support. Softmax FAST uses the stable implementation.
- **Tensor operations:** `AddTensor` for bias, per-axis broadcasting, and residual addition; `SetTensor` for constant fills; and `OpTensor` for broadcast ADD and MUL.

vkdnn handles compute and data movement. The calling framework, such as cccc, handles model construction, automatic differentiation, losses, and parameter updates. vkdnn uses Vulkan Compute and SPIR-V without depending on CUDA, cuBLAS, or cuDNN. Its API follows their conventions but does not promise source compatibility, ABI compatibility, or identical execution semantics.

See the [CNN operator checklist](docs/CNN_OPERATORS.md) for the supported layouts, aliasing and NaN rules, and remaining LeNet gaps. Unsupported combinations return an error. See the [development plan](PLAN.md) for milestones and acceptance criteria.

## Public interfaces

The single public header, [vkdnn.h](include/vkdnn/vkdnn.h), exposes a C ABI for the runtime, BLAS, DNN, and extensions. DNN handles and descriptors follow cuDNN conventions for tensors, filters, convolutions, activations, and pooling.

The TensorView extensions include `vkdnnActivationForwardEx` / `vkdnnActivationBackwardEx`, `vkdnnPoolingForwardEx` / `vkdnnPoolingBackwardEx`, and `vkdnnConvolutionForwardEx` / `vkdnnConvolutionBackwardDataEx` / `vkdnnConvolutionBackwardFilterEx`. These are vkdnn interfaces, not cuDNN signatures. Callers pass a native vkdnn DNN handle, library enums, and contiguous FP32 NCHW views containing dimensions, data pointers, and, where needed, gradient pointers. The library manages descriptors and uses a temporary device output for supported aliasing cases, copying back only on success. The calculation is `alpha * result + beta * old_destination`. Pooling and convolution are 2D only, backward calls require valid gradient pointers, and the current device must match the handle's device. No cccc dependency is required.

Convolution TensorView Ex calls take an explicit algorithm for the requested direction. Use `vkdnnFindConvolutionForwardAlgorithmViewEx`, `vkdnnFindConvolutionBackwardDataAlgorithmViewEx`, or `vkdnnFindConvolutionBackwardFilterAlgorithmViewEx` to select an algorithm, and cache the result in the caller. Execution does not invoke Find implicitly. Eligibility and workspace requirements depend on the algorithm and descriptor. The explicit algorithm argument is an ABI change; callers using the old Execute interfaces or public convolution-direction enum must migrate, rebuild, and relink. There are no compatibility wrappers for those interfaces.

`VKDNN_ACTIVATION_GELU_TANH` and `VKDNN_HELPER_GELU_TANH` denote GELU with the tanh approximation, not the separate Tanh activation. The FP32 forward and backward paths support alpha/beta accumulation and have CPU-reference and GPU finite-difference tests. Backward convolution Find uses the same algorithm eligibility checks as execution.

## Scope and technical approach

The initial focus is single-machine, single-GPU compute for contiguous, dense FP32 tensors. vkdnn keeps a baseline path for supported devices and checks device features and limits before enabling optimized paths. The C++17 host code builds GLSL compute shaders into embedded SPIR-V with the Vulkan SDK's `glslc`; no shader files or shader compiler are needed at runtime. The compute backend does not require a graphics queue or a window. Windows is the primary development platform; other platforms require validation on actual devices before support is claimed.

| Area | Initial focus | Further work |
| --- | --- | --- |
| Runtime | Device queries, buffers, data transfer, command submission, and synchronization | Memory pools, pipeline caching, async execution, and multi-queue evaluation |
| Matrix operations | FP32 GEMM with transpose, leading dimensions, and alpha/beta | Broader batched GEMM and vector coverage, and lower-precision matrix multiplication |
| Tensor utilities | Shapes, strides, layouts, and validation of contiguous storage | Broader broadcasting, layout conversion, and explicit support for noncontiguous layouts |
| Inference operators | Elementwise operations, activation, reduction, Softmax, convolution, and pooling | Normalization, operator fusion, and more convolution algorithms |
| Training primitives | Backward operations for supported forward operators | Broader normalization gradient support and mixed precision |

The roadmap is not a guarantee of feature support. FP16, BF16, subgroup optimizations, and cooperative matrix paths depend on device capabilities. Storage, arithmetic, and accumulation precision must be validated separately. Multi-GPU execution, distributed communication, sparsity, quantized deployment, model format parsing, and a complete reimplementation of the cuDNN and cuBLAS APIs are outside the initial scope.

The pinned [ncnn reference snapshot](third_party/ncnn/README.md) retains its upstream BSD-3-Clause license and is not built into this library. vkdnn's shaders and dispatch code are implemented independently.

## Build and use

### Native Visual Studio solution

Open [vkdnn.sln](vkdnn.sln) in Visual Studio 2026. Install Desktop development with C++ (v145), the Windows SDK, and the Vulkan SDK. If the IDE cannot see `VULKAN_SDK` after installation, restart it. This build does not require CMake.

Select an x64 configuration and build the solution:

| Configuration | Output |
| --- | --- |
| `Debug` / `Release` | `vkdnn.dll` and the `vkdnn.lib` import library |
| `DebugStatic` / `ReleaseStatic` | Static `vkdnn.lib`; no `vkdnn.dll` required |

To embed the library in another DLL, map the vkdnn project configuration in the consuming solution to `ReleaseEmbedded`. This builds a static library whose objects retain the Windows `VKDNN_API` export annotations. Enable **Use Library Dependency Inputs** on the project reference or link the archive with `/WHOLEARCHIVE` so the final DLL exports the API. The regular static configurations do not retain these annotations.

The native [vkdnn project](src/vkdnn.vcxproj) uses Visual Studio's default output and intermediate directories. A solution build normally writes outputs to `x64/<configuration>/` relative to that solution. [vkdnn.shaders.targets](src/vkdnn.shaders.targets) compiles `.comp` files into SPIR-V headers under the intermediate `generated/` directory before C++ compilation and uses Windows PowerShell for variants that need floating-point controls applied. Actual shader compilations appear as `Compiling shader` in the build output. Unchanged inputs are skipped on incremental builds; use Rebuild to see all shader compilations. Keep the native project and [CMakeLists.txt](CMakeLists.txt) in sync when adding or removing build inputs. The native solution builds the library; use the CMake test targets to run tests.

### CMake build and tests

Requirements are CMake 3.20 or later, C11 and C++17 compilers, and a Vulkan SDK with headers, the loader link library, and `glslc`. The build uses `find_package(Vulkan REQUIRED)` and `Vulkan::Vulkan`; it does not download the headers. On Windows, set `VULKAN_SDK` to the SDK root, or specify the shader compiler with `-DVKDNN_GLSLC=<absolute-path>`. Restart the terminal if it has not picked up the SDK environment.

```powershell
cmake -S . -B build
cmake --build build --config Debug
ctest --test-dir build -C Debug --output-on-failure
```

The runtime implementation is in [src/core/vkdnn.cpp](src/core/vkdnn.cpp), and tests are in [tests/](tests/). Set `-DBUILD_TESTING=OFF` to disable tests. CMake builds a shared library by default and does not yet provide an install export. On Windows, a multi-configuration build produces `build/Debug/vkdnn.dll` or `build/Release/vkdnn.dll` plus the `vkdnn.lib` import library. Put the DLL in the application directory or on the system DLL search path. Consumers should not define the internal `VKDNN_BUILDING_LIBRARY` macro.

For static linking, configure a separate build directory with `-DVKDNN_BUILD_STATIC=ON`. Linking the CMake target `vkdnn` propagates `VKDNN_STATIC` and the Vulkan link dependency. When linking manually, define `VKDNN_STATIC` in the consumer and link both the static `vkdnn.lib` and the SDK's `vulkan-1.lib`.

Both static and shared builds need a compatible driver and a Vulkan loader at runtime (`vulkan-1.dll` on Windows, the Vulkan loader shared library on Linux). vkdnn links to the loader rather than loading it manually with `LoadLibrary` or `dlopen`. A missing loader is a system loading error, not a vkdnn status code. Device tests report the actual device; a missing compatible loader or driver, or the absence of a suitable device, is a skip rather than a GPU pass.

### Runtime API

| API | Purpose |
| --- | --- |
| `vkdnnGetDeviceCount` / `vkdnnGetDeviceProperties` | Enumerate compute devices and query names, device types, memory capacity, and compute limits. |
| `vkdnnGetDeviceLuid` | Return the 8-byte adapter identifier when the driver supplies a valid LUID, for example to correlate Windows memory statistics. |
| `vkdnnSetDevice` / `vkdnnGetDevice` / `vkdnnDeviceReset` | Set or query the current device, or release its runtime resources. |
| `vkdnnMalloc` / `vkdnnFree` | Allocate or release device memory owned by a context. |
| `vkdnnMemcpy(dst, src, count, kind)` | Synchronous copies supporting `HostToHost`, `HostToDevice`, `DeviceToHost`, `DeviceToDevice`, and `Default`. |
| `vkdnnMemcpy2D(dst, dpitch, src, spitch, width, height, kind)` | Same-device synchronous 2D copy for `DeviceToDevice` or `Default`; all row regions are copied in one GPU submission. |
| `vkdnnMemset` / `vkdnnDeviceSynchronize` | Fill bytes or wait for device work to finish. |
| `vkdnnGetErrorString` | Return the static message for a runtime error code. |

The runtime was checked against the CUDA 13.2 Runtime headers and uses names such as `vkdnnError_t`, `vkdnnSuccess`, `vkdnnErrorInvalidValue`, and `vkdnnDeviceProp`. It no longer exposes public context and memory handles or separate HtoD, DtoH, and DtoD copy functions. Error code values and device properties are not CUDA-compatible; reported Vulkan properties do not invent CUDA-specific hardware metrics such as SM counts.

`vkdnnMalloc(void**, size_t)` returns a reserved, inaccessible host virtual address backed by a Vulkan buffer. It supports byte offsets but cannot be dereferenced on the CPU and is not a Vulkan device address. `vkdnnMemcpyDefault` infers copy direction from the registered address ranges; it does not imply support for managed memory or unified virtual addressing. An explicit direction inconsistent with the pointers returns an error. Cross-device copies are not supported. `vkdnnFree(NULL)` succeeds, zero-size allocation returns `NULL`, and zero-length copying is a no-op.

The current device is thread-local and defaults to device 0. Device contexts are created on demand and shared by threads in the same process; runtime calls are serialized internally. `vkdnnFree` uses the owning device. `vkdnnDeviceReset()` releases all allocations and context resources for the current device. Coordinate with other threads, reset every device you used before unloading the library, and never reuse pointers after free or reset. The initial runtime allocates its own buffers; interoperability with external Vulkan devices, buffers, and command streams is not part of this interface.

Device discovery requires Vulkan 1.2 and a nonempty compute queue and can include software devices. The first successful query caches properties, keeping indices stable for the process; the temporary Vulkan instance is then destroyed. Failed queries leave outputs unchanged, and an incompatible driver yields `vkdnnErrorNotSupported`. Reported device memory is total capacity in device-local heaps, not available memory.

Device allocations use device-local buffers. Host transfers use host-visible staging, with flush and invalidate for non-coherent memory. Byte offsets and lengths need not be aligned for 1D transfers. Four-byte-aligned device copies use GPU transfer commands; unaligned copies use staging, and unaligned uploads preserve neighboring bytes. `vkdnnMemset` also uses staging and is not yet optimized. Synchronous 2D copies require four-byte-aligned offsets, pitches, and row widths. The runtime checks copy direction, capacity, pitches, integer overflow, and overlap before submitting the copy. Host and unaligned 2D transfers are not supported. `vkdnnMemcpy2DAsync` is a separate entry point for aligned, nonoverlapping same-device copies on the default stream. The exact contracts are in the public header.

Compute is asynchronous by default. Use `vkdnnSetExecutionMode(vkdnnExecutionSynchronous)` to switch to synchronous compute. This is a vkdnn extension, not a CUDA API, and the selected mode is shared by threads using the same device. Commands can be submitted in batches using a bounded set of in-flight resources; slot reuse may wait. Batching is not operator fusion or command replay. Mode changes, explicit synchronization, synchronous copies, free, reset, and host-scalar reductions are completion boundaries at which execution errors can surface. Coordinate mode changes across threads. A context recreated after reset starts in asynchronous mode.

```c
void* device = NULL;
vkdnnError_t error = vkdnnSetDevice(0);
if (error == vkdnnSuccess) error = vkdnnMalloc(&device, sizeof(float) * 256);
if (error == vkdnnSuccess) error = vkdnnMemset(device, 0, sizeof(float) * 256);
if (device != NULL) {
    vkdnnError_t cleanup = vkdnnFree(device);
    if (error == vkdnnSuccess) error = cleanup;
}
vkdnnError_t cleanup = vkdnnDeviceReset();
if (error == vkdnnSuccess) error = cleanup;
/* Check error with vkdnnGetErrorString(error). */
```

## Correctness and performance

Validate against CPU references before tuning. Tests cover boundary sizes, unaligned dimensions and addresses, invalid parameters, each copy direction, and allocation and reset behavior. Define error tolerances per operator and data type, and specify behavior for NaN, Inf, and reductions. Use Vulkan validation layers to check resource usage, synchronization, and lifetimes.

Measure GPU execution time separately from end-to-end latency and record warm-up, repetitions, device, driver, and build configuration. Check multiple matrix or convolution shapes; a single size does not establish overall performance or parity with cuBLAS or cuDNN. The [forward performance notes](docs/FORWARD_PERFORMANCE.md) and [backward performance notes](docs/BACKWARD_PERFORMANCE.md) record warm-call measurements and validation on an RTX 5090, including pipeline and descriptor reuse, vectorized activation, workgroup-parallel Softmax, and pooling and convolution baselines. These measurements are neither comparisons against ncnn nor end-to-end training results.

## Contributing

See [PLAN.md](PLAN.md) for the development order, repository structure, milestones, and open decisions. New operators should document their parameter constraints, include CPU-reference tests, and supply representative benchmarks. Optimized paths should retain a verifiable general path or report unsupported cases explicitly. See [DEVELOPMENT.md](DEVELOPMENT.md) for API conventions and verification requirements, and [AGENTS.md](AGENTS.md) for contributor agent guidelines.

## License

A license has not yet been selected. This repository does not currently grant an open-source license. Before public release, select a license, add a `LICENSE` file, and check the licensing requirements of dependencies and reference implementations.
