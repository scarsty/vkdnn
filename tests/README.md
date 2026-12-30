# Performance test lists

The repository keeps three authoritative performance lists.

| File | Scope | Runner |
| --- | --- | --- |
| `conv.csv` | 1500 convolution shapes. NVIDIA measurements expand each shape to forward, input-gradient, weight-gradient, and β=0/1 cases. | `expand_conv.py` plus the resident convolution benchmark |
| `matrix.csv` | 175 MM, 175 BMM and 150 AddMM shapes. MM and BMM cover forward, input gradient, and weight gradient. AddMM also covers bias gradient. | Matrix comparison harness |
| `other.csv` | 1528 cases covering pooling, Softmax, normalization, activation, tensor transforms, training helpers, attention, MoE, embedding, dropout, loss, and tools | Non-convolution comparison harness |

Run `python tests/validate_lists.py` from the repository root to check list
structure and required groups. The validator does not claim a performance
result. Measurement programs must use a single resident Vulkan process and
the matching CUDA or ROCm reference process for each list.

`expand_conv.py nvidia` emits both beta values. `expand_conv.py amd` emits
the beta-zero cases used by the AMD comparison.

For AMD convolution, `amd_conv_compare.cpp` checks outputs before and after
timing. Finite values that differ from MIOpen are checked against a direct
CPU convolution accumulated in FP64 and rounded once to FP32. The generated
inputs are multiples of 2^-10, so FP64 can represent the products and sums
exactly for these shapes. `REFERENCE` reports the original differences and
each implementation's errors separately. `CHECK` requires zero VKDNN errors
and rejects non-finite outputs from either implementation.

The last 500 entries of `conv.csv` include 200 network layers, 100 edge
cases and 200 high-workload convolutions. The source column identifies the network or workload.

In `matrix.csv`, buffers describe logical tensors. After converting each stage
to column-major BLAS dimensions, use `transpose` to select physical storage
for A and B. Empty fields use the original stage layout. Add `ld_padding` to
each physical leading dimension and skip `offset` elements at the beginning
of each allocation. Both quantities are in elements. Batch strides include
padding. A runner that ignores these fields cannot count the layout cases.

The additional network cases in `other.csv` pair forward and backward calls
for 200 shapes across attention, MoE, embedding, dropout, normalization and loss.
