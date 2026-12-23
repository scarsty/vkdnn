# Performance test lists

The repository keeps three authoritative performance lists.

| File | Scope | Runner |
| --- | --- | --- |
| `conv1000.csv` | Convolution shapes. NVIDIA measurements expand each shape to forward, input-gradient, weight-gradient, and β=0/1 cases. | `expand_conv.py` plus the resident convolution benchmark |
| `matrix.csv` | 100 distinct shapes per operation. MM and BMM cover forward, input gradient, and weight gradient. AddMM also covers bias gradient. | Matrix comparison harness |
| `other.csv` | Pooling, Softmax, normalization, activation, tensor transforms, training helpers, attention, MoE, embedding, dropout, loss, and tools | Non-convolution comparison harness |

Run `python tests/validate_lists.py` from the repository root to check list
structure and required groups. The validator does not claim a performance
result. Measurement programs must use a single resident Vulkan process and
the matching CUDA or ROCm reference process for each list.

`expand_conv.py nvidia` emits both beta values. `expand_conv.py amd` emits
the beta-zero cases used by the AMD comparison.
