#include "shader_constants.h"
#ifndef VKDNN_INDEXING_GLSL
#define VKDNN_INDEXING_GLSL

// Offsets and extents in the push constants are unsigned 32-bit element counts.
// Widen the validated array subscript before SPIR-V scales it by ArrayStride.
// Shared memory, local arrays and workgroup coordinates keep their native types.
#ifdef VKDNN_INDEX64
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_64bit_indexing : require
#define VKDNN_INDEX(value) uint64_t(uint(value))
#else
#define VKDNN_INDEX(value) (value)
#endif

#endif
