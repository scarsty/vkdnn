#pragma once
#include "compute_internal.h"
#include "device_vendor.h"

namespace vkdnn
{
template <class Params>
bool isSpatialMean(const Params& p)
{
    return p.mode != VKDNN_POOLING_MAX && p.nan == VKDNN_NOT_PROPAGATE_NAN && !p.ph && !p.pw
        && p.kh == p.h && p.kw == p.w && p.alpha == 1 && p.beta == 0;
}

template <class... Pointers>
inline bool bf16PackedBuffers(uint32_t vendor, uint32_t count, Pointers... addresses)
{
    return isNvidiaVendor(vendor) && count % 4 == 0 && ((reinterpret_cast<uintptr_t>(addresses) | ...) % 8 == 0);
}

inline bool bf16LayerNormRows(uint32_t vendor, const RmsParams& p)
{
    return isNvidiaVendor(vendor) && p.width % 32 == 0 && p.width <= 2048;
}

inline bool bf16LinearTiles(uint32_t vendor, uint32_t rows, uint32_t cols, uint32_t depth)
{
    if (!isNvidiaVendor(vendor)) { return false; }
    const uint64_t elements = uint64_t(rows) * cols;
    const bool fullTiles = cols % 64 == 0 && elements >= 1024 * 1024 && depth >= 128 && depth <= 4096 && depth % 64 == 0;
    const bool compactTiles = (elements < 1024 * 1024 && (depth <= 1024 || (depth <= 2048 && elements >= 32768)))
        || (rows >= 128 && cols % 64 && depth >= 32 && depth <= 1024 && depth % 8 == 0);
    const bool splitTiles = depth > 2048 && depth <= 32768 && depth % 32 == 0 && cols % 8 == 0 && elements >= 32768 && elements <= 524288;
    const bool longProjection = (rows | cols) % 128 == 0 && depth > 4096 && depth <= 6144 && depth % 32 == 0
        && elements >= 96ull * 128 * 128 && elements < 128ull * 128 * 128;
    return fullTiles || compactTiles || splitTiles || longProjection;
}

inline bool bf16LongFilterRows(const ConvolutionParams& p)
{
    return p.groups == 1 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1 && p.kh == 3 && p.kw == 3
        && p.n == 1 && p.c >= 128 && p.c <= 192 && p.k >= 64 && p.k <= 256 && (p.c | p.k) % 32 == 0
        && p.oh >= 112 && p.ow >= 112 && p.oh <= 256 && p.ow <= 256 && ((p.ph == 1 && p.pw == 1) || (!p.ph && !p.pw && p.ow >= 224));
}

inline bool bf16DilatedFilterRows(const ConvolutionParams& p)
{
    const uint64_t sites = uint64_t(p.n) * p.oh * p.ow;
    // Larger 7x7 reductions already use the long row path.
    return p.groups == 1 && p.kh == p.kw && (p.kh == 5 || (p.kh == 7 && sites < 16384)) && p.sh == 1 && p.sw == 1
        && p.dh == p.dw && p.dh >= 2 && p.dh <= 3 && p.c == 32 && p.k >= 16 && p.k <= 32
        && p.ow >= 14 && sites >= 8192;
}

inline bool bf16SmallStrideFilterRows(const ConvolutionParams& p)
{
    return p.groups == 1 && p.kh == 3 && p.kw == 3 && p.sh == 2 && p.sw == 2
        && p.dh == 1 && p.dw == 1 && p.c >= 16 && p.c <= 32 && p.k >= 32 && p.k <= 64
        && (p.c | p.k) % 8 == 0 && p.w == 2 * p.ow && p.h == 2 * p.oh && p.ow % 2 == 0
        && p.ow >= 32 && p.ow <= 128 && uint64_t(p.n) * p.oh * p.ow >= 65536
        && uint64_t(p.n) * p.c * p.h * p.w <= 32ull * 1024 * 1024;
}

inline bool bf16AlignedInputFilterRows(const ConvolutionParams& p)
{
    const uint64_t sites = uint64_t(p.n) * p.oh * p.ow;
    return p.groups == 1 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1
        && p.kh == p.kw && (p.kw == 4 || p.kw == 5) && p.w % 8 == 0 && p.ow % 8 != 0
        && p.ow >= 40 && p.ow <= 64 && (p.c == 32 || p.c == 64) && p.k == 32
        && sites >= 16384 && sites <= 65536;
}

inline bool bf16FilterRows(const ConvolutionParams& p)
{
    // Matching stride and dilation use only the even rows and columns.
    if (p.groups == 1 && p.sh == 2 && p.sw == 2 && p.dh == 2 && p.dw == 2
        && p.kh == p.kw && (p.kh == 5 || p.kh == 7) && p.ph == p.kh - 1 && p.pw == p.kw - 1
        && p.h == 2 * p.oh && p.w == 2 * p.ow && p.ow % 2 == 0 && p.ow >= 16 && p.ow <= 32
        && p.c >= 16 && p.c <= 32 && p.k >= 12 && p.k <= 32 && (p.c | p.k) % 4 == 0
        && uint64_t(p.n) * p.oh * p.ow >= 16384 && uint64_t(p.n) * p.oh * p.ow <= 65536) { return true; }
    if (bf16AlignedInputFilterRows(p)) { return true; }
    if (p.groups == 1 && p.sh == 2 && p.sw == 1 && p.dh == 1 && p.dw == 1 && p.w == p.ow
        && p.kh >= 7 && p.kh <= 9 && p.kw == 3 && p.ow >= 96 && p.ow <= 192
        && p.c >= 32 && p.c <= 48 && p.k >= 16 && p.k <= 32 && (p.c | p.k) % 8 == 0
        && p.n <= 8 && uint64_t(p.n) * p.oh * p.ow >= 16384) { return true; }
    if (p.groups == 1 && p.kh == 1 && (p.kw == 5 || p.kw == 7) && p.sh == 1 && p.sw == 1
        && p.dh == 1 && p.dw == 1 && p.n >= 32 && p.c >= 32 && p.c <= 64
        && p.k >= 64 && p.k <= 128 && p.ow >= 16 && p.ow <= 32 && uint64_t(p.n) * p.oh * p.ow >= 32768) { return true; }
    if (p.groups == 1 && p.kh == 1 && (p.kw == 5 || p.kw == 7) && p.sh == 2 && p.sw == 1
        && p.dh == 1 && p.dw == 1 && p.c >= 32 && p.c <= 64 && p.k >= 64 && p.k <= 128
        && p.ow >= 32 && p.ow <= 64 && uint64_t(p.n) * p.oh * p.ow >= 32768) { return true; }
    if (p.groups == 1 && p.kh == 1 && (p.kw == 5 || p.kw == 7) && p.sh == 1 && p.sw == 2
        && p.dh == 1 && p.dw == 1 && p.w == 2 * p.ow && p.ow % 2 == 0
        && p.c >= 12 && p.c <= 32 && p.k >= 64 && p.k <= 128 && p.ow >= 32 && p.ow <= 64
        && uint64_t(p.n) * p.oh * p.ow >= 32768 && uint64_t(p.n) * p.c * p.h * p.w <= 32ull * 1024 * 1024) { return true; }
    if (bf16LongFilterRows(p) || bf16DilatedFilterRows(p) || bf16SmallStrideFilterRows(p)) { return true; }
    if (p.groups == 1 && p.kh >= 3 && p.kh <= 5 && p.kw >= 5 && p.kw <= 9 && p.sw == 1 && p.sh <= 2
        && p.dh == 1 && p.dw == 1 && ((p.c >= 64 && p.c <= 128 && p.k >= 16 && p.k <= 32) || (p.c >= 16 && p.c <= 32 && p.k <= 16)) && p.ow >= 16 && p.ow <= 32 && p.n >= 8) { return true; }
    // Aligned rows also support tall filters with a shorter horizontal reduction.
    const bool tall = p.kw == 5 && p.sh == 1 && p.dh == 1 && p.dw == 1
        && p.w == p.ow && p.ow % 8 == 0 && p.ow >= 32 && p.ow <= 96;
    if (p.groups == 1 && (p.kh == p.kw || tall) && p.kh >= 7 && p.kh <= 11 && p.sh == p.sw
        && p.c >= 16 && p.c <= 32 && p.k >= 16 && p.k <= 32 && p.ow >= 20 && uint64_t(p.n) * p.oh * p.ow >= 16384
        && (p.sh == 1 || (p.sh == 2 && p.dw == 1 && p.dh == 1 && p.w == 2 * p.ow && p.h == 2 * p.oh && p.ow % 8 == 0))) { return true; }
    // Reuse the gradient strip across columns when one channel axis fits a single tile.
    if (p.groups == 1 && p.n == 1 && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1
        && p.dh == 1 && p.dw == 1 && p.ow >= 128 && p.oh >= 128 && p.w == p.ow && p.h == p.oh
        && ((p.c >= 32 && p.c <= 128 && p.k >= 4 && p.k < 24)
            || (p.c >= 16 && p.c < 32 && p.k >= 96 && p.k <= 128))) { return true; }
    // On large valid convolutions, reuse each gradient strip across three input columns.
    if (p.groups == 1 && p.n == 1 && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1
        && p.w == p.ow + 2 && p.h == p.oh + 2 && p.ow >= 128 && uint64_t(p.oh) * p.ow >= 49152
        && p.c >= 32 && p.c <= 128 && p.k >= 64 && p.k <= 128 && (p.c | p.k) % 32 == 0) { return true; }
    // One packed copy serves all five filter rows and both column parities.
    if (p.groups == 1 && p.kh == 5 && p.kw == 5 && p.sh == 2 && p.sw == 2 && p.dh == 1 && p.dw == 1
        && p.w == 2 * p.ow && p.h == 2 * p.oh && p.ow % 8 == 0 && p.ow >= 32 && p.c >= 32 && p.c <= 64
        && p.k >= 32 && p.k <= 128 && (p.c | p.k) % 32 == 0 && uint64_t(p.n) * p.oh * p.ow >= 65536
        && uint64_t(p.n) * p.c * p.h * p.w <= 48ull * 1024 * 1024) { return true; }
    const bool small = p.c <= 128 && p.k <= 128;
    const bool shortBatch = p.n <= 8 && p.w >= 56 && p.w <= 112 && p.c >= 512 && p.c <= 768 && p.k >= 384 && p.k <= 512;
    const bool wideFive = p.kh == 5 && (shortBatch || (p.c <= 256 && p.k <= 128 && p.w >= 112));
    // For full 256-channel tiles, amortize partial filter writes over a long batch.
    const bool wideThree = p.kh == 3 && p.c >= 128 && p.k >= 128
        && ((p.c <= 256 && p.k <= 256 && (p.c < 256 || p.k < 256 || p.n >= 64))
            || (p.c == p.k && p.c > 256 && p.c <= 384 && p.n >= 64));
    return p.groups == 1 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1
        && p.kh == p.kw && (p.kh == 3 || p.kh == 5) && p.c >= 24 && p.k >= 24
        && (small || ((wideFive || wideThree) && (p.c | p.k) % 32 == 0))
        && ((p.w % 8 == 0 && p.ow % 8 == 0 && p.ow >= 32) || (p.kh == 5 && p.ow >= 24 && p.ow < 32)) && (p.kh == 5 || (p.w == p.ow && p.h == p.oh))
        && uint64_t(p.n) * p.oh * p.ow >= (p.kh == 5 ? (p.c >= 512 ? 24576u : 32768u) : 49152u);
}

inline bool bf16StemGradient(const ConvolutionParams& p)
{
    return p.groups == 1 && p.sh == p.sw && (p.sh == 1 || p.sh == 2) && p.dh == 1 && p.dw == 1 && p.kh == 3 && p.kw == 3
        && p.c >= 1 && p.c <= 4 && (p.k == 32 || p.k == 64) && p.n <= 4 && uint64_t(p.oh) * p.ow >= (p.sh == 2 ? 512u : 4096u)
        && uint64_t(p.oh) * p.ow * p.n <= 262144;
}

// One 64-pixel tile spans the row and both halo columns.
inline bool bf16DeepRows(const ConvolutionParams& p)
{
    if (p.groups != 1 || p.kh != 3 || p.kw != 3 || p.sh != 1 || p.sw != 1 || p.dh != 1 || p.dw != 1
        || p.ph != 1 || p.pw != 1 || p.w < 48 || p.w > 60 || p.h < 24 || p.h > 56
        || (p.c | p.k) % 64 != 0) { return false; }
    const auto smaller = std::min(p.c, p.k), larger = std::max(p.c, p.k);
    if (smaller < 256 || larger > 2048 || larger > 2 * smaller) { return false; }
    const bool asymmetric = smaller != larger && p.n <= 16;
    const bool longBatch = p.h <= 32 && p.n >= 32 && larger == 256;
    if (!(asymmetric || longBatch || (smaller == larger && larger >= 768))) { return false; }
    // Bound the packed image and filter for either direction.
    return (64ull * p.n * (p.h + 3) + 9ull * smaller) * larger <= 64ull * 1024 * 1024;
}

inline bool bf16PaddedRows(const ConvolutionParams& p, bool dx)
{
    if (!dx && bf16DeepRows(p)) { return true; }
    if (!dx && p.groups == 1 && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1
        && p.dh == 1 && p.dw == 1 && p.ph == 1 && p.pw == 1 && p.ow >= 48 && p.ow <= 64
        && p.oh >= 24 && p.oh <= 64 && uint64_t(p.n) * p.oh * p.ow <= 16384
        && (p.c == 64 || p.c == 128) && p.k == 64) { return true; }
    return !dx && p.n == 1 && p.groups == 1 && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1
        && p.dh == 1 && p.dw == 1 && p.ph == 1 && p.pw == 1 && p.ow >= 80 && p.ow <= 160 && p.oh >= 80 && p.oh <= 160
        && ((p.c == 64 && p.k == 32) || ((p.c == 64 || p.c == 192) && p.k == 64));
}

inline bool bf16LinearRows(const ConvolutionParams& p, bool dx)
{
    // Flatten valid 3x3 convolutions to avoid a partial matrix at every row end.
    return !dx && p.n == 1 && p.groups == 1 && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1
        && !p.ph && !p.pw && p.w == p.ow + 2 && p.h == p.oh + 2 && p.ow >= 48 && p.ow <= 160 && p.oh >= 48 && p.oh <= 160
        && (p.ow * p.oh < 16384 || std::min(p.c, p.k) == 64)
        && p.c >= 64 && p.c <= 256 && p.k >= 64 && p.k <= 256 && (p.c | p.k) % 64 == 0;
}

inline bool bf16NarrowFilterRows(const ConvolutionParams& p, bool dx)
{
    return !dx && p.groups == 1 && p.kh == 5 && p.kw == 5 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1
        && p.ow >= 48 && p.ow <= 60 && p.oh >= 24 && p.oh <= 64 && p.n >= 4 && p.n <= 16 && p.c == 64 && p.k == 32;
}

inline bool bf16ThreePlaneGradient(const ConvolutionParams& p)
{
    return p.n == 1 && p.groups == 1 && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1
        && p.dh == 1 && p.dw == 1 && p.k == 3 && p.c % 4 == 0 && p.c >= 64 && p.c <= 128
        && p.h >= 96 && p.w >= 96 && p.h <= 1024 && p.w <= 1024;
}

inline bool bf16WideGradientRows(const ConvolutionParams& p, bool dx)
{
    if (dx && p.groups == 1 && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1
        && p.c == 32 && p.k == 64 && p.ph == p.pw && p.ph <= 1 && p.n <= 4 && p.ow >= 64 && p.ow <= 160
        && p.w <= (p.ow + 63) / 64 * 64 && p.h >= 64 && p.h <= 160)
    {
        return true;
    }
    if (dx && bf16DeepRows(p)) { return true; }
    if (dx && p.n == 1 && p.groups == 1 && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1
        && p.dh == 1 && p.dw == 1 && p.ph == p.pw && p.ph <= 1 && p.w >= 144 && p.w <= 192 && p.h >= 80 && p.h <= 160
        && p.w <= (p.ow + 63) / 64 * 64 && p.c >= 192 && p.c <= 384 && p.c % 64 == 0 && p.k == 192) { return true; }
    if (dx && p.groups == 1 && p.n == 1 && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1
        && p.dh == 1 && p.dw == 1 && p.ph == 1 && p.pw == 1 && p.w >= 96 && p.w <= 160 && p.h >= 96 && p.h <= 160
        && p.c == 64 && p.k >= 64 && p.k <= 128 && p.k % 64 == 0) { return true; }
    // Pack the transposed filter once across a short batch of deep gradients.
    if (dx && p.groups == 1 && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1
        && p.dh == 1 && p.dw == 1 && p.ph == 1 && p.pw == 1 && p.h == 28 && (p.w == 28 || p.w == 56)
        && p.c == p.k && p.c >= 1536 && p.c <= 2048 && p.c % 64 == 0 && p.n <= 224 / p.w) { return true; }
    return dx && p.groups == 1 && p.kh == 5 && p.kw == 5 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1
        && p.w == p.ow && p.h == p.oh && p.w >= 48 && p.w <= 60 && p.h >= 24 && p.h <= 64 && p.n <= 32
        && p.c >= 64 && p.c <= 512 && p.k >= 128 && p.k <= 512 && (p.c | p.k) % 64 == 0
        && uint64_t(p.n) * p.h * p.w * p.c <= 16ull * 1024 * 1024
        && (64ull * p.n * (p.h + 5) + 25ull * p.c) * p.k <= 64ull * 1024 * 1024;
}

inline bool bf16SlidingRows(const ConvolutionParams& p, bool dx)
{
    // Reuse a four-row gradient window for small aligned channel tails.
    if (dx && p.groups == 1 && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1
        && p.ph == 1 && p.pw == 1 && p.ow >= 28 && p.oh >= 28 && (p.c | p.k) % 8 == 0
        && p.c >= 16 && p.c <= 24 && p.k >= 24 && p.k <= 32 && uint64_t(p.n) * p.oh * p.ow >= 98304)
    {
        return true;
    }
    if (dx && p.groups == 1 && p.n == 1 && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1
        && p.dh == 1 && p.dw == 1 && p.c == 48 && p.k == 24 && p.oh >= 128 && p.ow >= 128)
    {
        return true;
    }
    if (bf16PaddedRows(p, dx) || bf16WideGradientRows(p, dx) || bf16LinearRows(p, dx) || bf16NarrowFilterRows(p, dx)) { return false; }
    if (p.groups == 1 && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1 && p.dh == 2 && p.dw == 2
        && p.h == p.oh && p.w == p.ow && p.h % 8 == 0 && p.w >= 32 && p.h >= 32
        && (p.c | p.k) % 32 == 0 && p.c >= 32 && p.k >= 32 && p.c <= 256 && p.k <= 256) { return true; }
    const uint64_t sites = uint64_t(p.n) * p.oh * p.ow;
    const bool singleImage = p.n == 1 && p.kh == 3 && p.w == p.ow && p.h == p.oh && p.ow >= 48
        && p.c >= 64 && p.k >= 64 && p.c <= 128 && p.k <= 128 && ((p.c | p.k) & 31u) == 0;
    const bool narrow = p.c == 32 || p.k == 32;
    const bool narrowGradient = dx && p.ow >= 128 && p.kh == 3 && p.c == 32 && p.k >= 64 && p.k <= 128;
    const bool padded = ((!dx && p.kh == 3 && p.k == 3 && p.c == 64 && sites > 32768) || (p.c >= 32 && p.k >= 32) || (!dx && p.kh == 3 && p.c >= 4 && p.k >= 96)) && p.c <= 128 && p.k <= 128 && sites >= 16384;
    const uint32_t limit = p.kh == 3 ? 512 : 256;
    if (dx && p.kh == 5 && p.c >= 256 && p.k >= 256 && p.w <= 64) { return false; }
    return p.groups == 1 && p.kh == p.kw && (p.kh >= 3 && p.kh <= 5) && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1
        && p.h >= p.oh && p.w >= p.ow && p.h - p.oh <= 4 && p.w - p.ow <= 4 && p.w >= 24 && sites >= (singleImage ? 8192u : narrow ? (narrowGradient ? 32768u : 65536u) :
                                                                                                                                     16384u)
        && p.c <= limit && p.k <= limit && ((p.c >= 64 || p.k >= 64) || (p.c == 48 && p.k == 48 && sites >= 32768)) && (padded || ((p.c | p.k) & 31u) == 0);
}

inline bool bf16WideSampledRows(const ConvolutionParams& p, bool dx)
{
    if (!dx && p.groups == 1 && p.kh == 3 && p.kw == 3 && p.sh == 2 && p.sw == 2 && p.ph == 1 && p.pw == 1
        && p.dh == 1 && p.dw == 1 && p.h == 2 * p.oh && p.w == 2 * p.ow && p.ow >= 24 && p.ow <= 30
        && p.oh >= 24 && p.oh <= 32 && p.n >= 32 && p.n <= 64 && p.c >= 128 && p.c <= 384
        && p.k == 384 && p.c % 64 == 0)
    {
        return (4ull * p.n * 32 * ((p.oh + 1) / 2 * 2 + 3) + 9ull * p.k) * p.c <= 96ull * 1024 * 1024;
    }
    if (!dx && p.groups == 1 && p.sh == 2 && p.sw == 2 && p.dh == 1 && p.dw == 1
        && p.ow >= 48 && p.ow <= 64 && p.oh >= 16 && p.oh <= 64 && p.n <= 32
        && p.kh >= 5 && p.kh <= 9 && p.kw == 1 && p.c == 64 && p.k == 64 && !p.pw)
    {
        return (2ull * p.n * 64 * (p.oh + p.kh) + uint64_t(p.kh) * p.kw * p.k) * p.c <= 96ull * 1024 * 1024;
    }
    // Two padded output rows fit one 64-column fragment on each parity plane.
    if (!dx && p.groups == 1 && p.kh == 5 && p.kw == 5 && p.sh == 2 && p.sw == 2 && p.dh == 1 && p.dw == 1
        && p.h == 2 * p.oh && p.w == 2 * p.ow && p.ow >= 24 && p.ow <= 30 && p.oh >= 16 && p.oh <= 32
        && p.n >= 32 && p.n <= 64 && p.c >= 128 && p.k >= 128 && p.c <= 256 && p.k <= 256 && (p.c | p.k) % 64 == 0)
    {
        const uint64_t sites = 4ull * p.n * 32 * ((p.oh + 1) / 2 * 2 + 5);
        return (sites + 25ull * p.k) * p.c <= 96ull * 1024 * 1024;
    }
    // Four packed parity planes share a 16-column pitch for short stride-two rows.
    if (!dx && p.groups == 1 && p.kh == 3 && p.kw == 3 && p.sh == 2 && p.sw == 2 && p.ph == 1 && p.pw == 1
        && p.dh == 1 && p.dw == 1 && p.h == 2 * p.oh && p.w == 2 * p.ow && p.oh >= 7 && p.oh <= 14 && p.ow >= 12 && p.ow <= 14
        && p.c == p.k && p.c >= 512 && p.c <= 1024 && p.c % 64 == 0 && p.n >= 32)
    {
        return (4ull * p.n * 16 * ((p.oh + 3) / 4 * 4 + 3) + 9ull * p.k) * p.c <= 96ull * 1024 * 1024;
    }
    if (!dx && p.groups == 1 && p.n == 1 && p.kh == 5 && p.kw == 5 && p.sh == 2 && p.sw == 2
        && p.dh == 1 && p.dw == 1 && p.h == 2 * p.oh && p.w == 2 * p.ow && p.c == 64 && p.k == 64
        && p.ow >= 96 && p.ow <= 128 && p.oh >= 96 && p.oh <= 128) { return true; }
    // Stride two uses four planes, one for each input parity.
    if (!dx && p.groups == 1 && p.kh == 5 && p.kw == 5 && p.sh == 2 && p.sw == 2 && p.dh == 1 && p.dw == 1
        && p.h == 2 * p.oh && p.w == 2 * p.ow && p.ow >= 48 && p.ow <= 124 && p.oh >= 24 && p.oh <= 64
        && p.n <= 32 && p.c >= 192 && p.k >= 192 && p.c <= 768 && p.k <= 768 && (p.c | p.k) % 64 == 0)
    {
        const uint64_t pitch = (p.ow + 67) / 64 * 64;
        return (4ull * p.n * pitch * (p.oh + 5) + 25ull * p.k) * p.c <= 96ull * 1024 * 1024;
    }
    return false;
}

inline bool bf16SampledRows(const ConvolutionParams& p, bool dx)
{
    if (bf16WideSampledRows(p, dx)) { return false; }
    // Four output rows amortize the strided loads over a large spatial grid.
    return !dx && p.groups == 1 && p.sh == 2 && p.sw == 2 && p.dh == 1 && p.dw == 1
        && (p.kh == 3 || p.kh == 5) && p.kh == p.kw && p.c >= 32 && p.c <= 256 && p.c % 32 == 0
        && p.k >= 64 && p.k <= (p.kh == 3 ? 192u : 256u) && p.k % 64 == 0
        && p.h == 2 * p.oh && p.w == 2 * p.ow && p.ow >= 24 && uint64_t(p.n) * p.oh * p.ow >= 32768;
}

// Four padded rows fit a 64-column fragment. Bound both the image and the transposed filter.
inline bool bf16DeepGradientPanel(const ConvolutionParams& p)
{
    if (p.groups != 1 || p.kh != 3 || p.kw != 3 || p.sh != 1 || p.sw != 1 || p.dh != 1 || p.dw != 1
        || p.ph != 1 || p.pw != 1 || p.ow < 12 || p.ow > 14 || p.oh < 7 || p.oh > 16 || p.n < 32 || p.n > 128
        || p.c < 384 || p.k < 384 || p.c > 2048 || p.k > 2048 || (p.c | p.k) % 64 != 0) { return false; }
    const uint64_t pixels = uint64_t(p.n) * 16 * ((p.oh + 3) / 4 * 4 + 3);
    return (pixels + 9ull * p.c) * p.k <= 48ull * 1024 * 1024;
}

inline bool bf16CompactRows(const ConvolutionParams& p, bool dx)
{
    // Pack each group as a separate image. A vertical filter needs no horizontal halo.
    if (!dx && p.groups > 1 && p.kh >= 5 && p.kh <= 9 && p.kw == 1 && p.sh == 1 && p.sw == 1
        && p.dh == 1 && p.dw == 1 && p.ow == 7 && p.oh <= 16 && p.n >= 16
        && p.fc >= 32 && p.fc <= 128 && p.fc % 32 == 0 && (p.k / p.groups) % (p.fc % 64 ? 32 : 64) == 0)
    {
        return (uint64_t(p.n) * 8 * ((p.oh + 7) / 8 * 8 + p.kh) + uint64_t(p.kh) * (p.k / p.groups)) * p.c <= 32ull * 1024 * 1024;
    }
    if (dx && bf16DeepGradientPanel(p)) { return true; }
    if (bf16PaddedRows(p, dx) || bf16WideGradientRows(p, dx) || bf16LinearRows(p, dx) || bf16NarrowFilterRows(p, dx)) { return true; }
    if (bf16WideSampledRows(p, dx)) { return true; }
    if (!dx && p.groups == 1 && p.kh == 5 && p.kw == 5 && p.sh == 2 && p.sw == 2 && p.dh == 1 && p.dw == 1
        && p.h == 2 * p.oh && p.w == 2 * p.ow && p.ow >= 12 && (p.ow <= 14 || (p.ow >= 24 && p.ow <= 30))
        && p.oh >= 7 && p.oh <= 32 && p.n >= 4 && (((p.c | p.k) % 64 == 0 && p.c >= 512 && p.k >= 512) || (p.ow <= 14 && p.n >= 16 && p.c % 64 == 32 && p.k % 64 == 32 && p.c >= 96 && p.k >= 96 && p.c <= 192 && p.k <= 192))
        && p.c <= 1536 && p.k <= 1024)
    {
        const uint32_t rows = p.ow <= 14 ? 4 : 2;
        const uint64_t sites = uint64_t(p.n) * (64 / rows) * (((p.oh + rows - 1) / rows) * rows + p.kh);
        return (sites * 4 + 25ull * p.k) * p.c <= 96ull * 1024 * 1024;
    }
    // Fold the group axis into the batch when each group fills a 64-channel tile.
    if (dx && p.groups > 1 && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1
        && p.fc == 64 && p.k / p.groups == 64 && p.h >= 8 && p.h <= 16 && p.w >= 8 && p.w <= 14
        && p.ow <= 14 && p.n >= 4)
    {
        return (uint64_t(p.n) * 16 * ((p.h + 3) / 4 * 4 + 3) + 9ull * p.fc) * p.k <= 32ull * 1024 * 1024;
    }
    // Two rows, including their horizontal halos, fit in a 64-pixel fragment.
    if (p.groups == 1 && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1
        && p.w == p.ow && p.h == p.oh && p.ow >= 24 && p.ow <= 30 && p.oh >= 12 && p.oh <= 32 && p.n >= 4
        && (p.c | p.k) % 64 == 0 && p.c >= 256 && p.k >= 256
        && ((p.c <= 1536 && p.k <= 1536) || (!dx && p.c == p.k && p.c <= 2048 && p.n <= 8))
        && (p.n <= 16 || p.c != p.k || p.c >= 768))
    {
        const uint64_t sites = uint64_t(p.n) * 32 * ((p.oh + 1) / 2 * 2 + 3);
        return (sites + 9ull * (dx ? p.c : p.k)) * (dx ? p.k : p.c) <= 56ull * 1024 * 1024;
    }
    // Long rows use contiguous 64-pixel tiles. Reserve one extra row for the final halo load.
    if (!dx && p.groups == 1 && p.kh == 5 && p.kw == 5 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1
        && p.ow >= 48 && p.ow <= 124 && p.oh >= 24 && p.oh <= 64 && p.n >= 4 && p.n <= 16
        && (p.c | p.k) % 64 == 0 && p.c >= 256 && p.k >= 256 && p.c <= 768 && p.k <= 768 && (p.c > 256 || p.k > 256))
    {
        const uint64_t pitch = (p.ow + 67) / 64 * 64;
        return (uint64_t(p.n) * pitch * (p.oh + 5) + 25ull * p.k) * p.c <= 32ull * 1024 * 1024;
    }
    if (!dx && p.groups == 1 && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1
        && p.ow >= 12 && p.ow <= 14 && p.oh >= 7 && p.oh <= 16 && p.n >= 32 && p.n <= 128
        && (p.c | p.k) % 64 == 0 && p.c >= 512 && p.c <= 2048 && p.k >= 512 && p.k <= 1024)
    {
        return (uint64_t(p.n) * 16 * ((p.oh + 3) / 4 * 4 + 3) + 9ull * p.k) * p.c <= (p.c > 1024 ? 48ull : 32ull) * 1024 * 1024;
    }
    if (p.groups == 1 && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1
        && p.w == p.ow && p.h == p.oh && p.ow == 7 && p.oh > 8 && p.oh <= 16 && p.n >= 16 && p.n <= 64
        && p.c >= 256 && p.c <= 384 && p.k >= 64 && p.k <= 192 && (p.c | p.k) % 64 == 0) { return true; }
    // Each shifted copy covers two adjacent taps in an eight-column tile.
    if (p.groups == 1 && (p.kh == 3 || p.kh == 5) && p.kw == p.kh && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1
        && p.w == p.ow && p.h == p.oh && p.ow == 7 && p.oh == 7 && p.n >= 32 && p.n <= 128
        && (p.c | p.k) % 64 == 0 && p.c >= 384 && p.k >= 384 && p.c <= 2048 && p.k <= 1024
        && (p.kh == 3 ? (p.c >= 1024 && p.c > p.k && (dx || (p.n >= 64 && p.c <= 1024))) : (dx || p.n >= 48)))
    {
        const uint64_t sites = uint64_t(p.n) * 8 * (8 + p.kh) * ((p.kw + 1) / 2);
        return (sites + p.kh * p.kw * (dx ? p.c : p.k)) * (dx ? p.k : p.c) <= 56ull * 1024 * 1024;
    }
    // At pad two the final two zeros coincide with the next row's leading halo.
    if (p.groups == 1 && p.kh == 5 && p.kw == 5 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1
        && p.w == p.ow && p.h == p.oh && p.ow >= 12 && p.ow <= 14 && p.oh >= 7 && p.oh <= 16
        && p.n >= 16 && p.n <= 128 && (p.c | p.k) % 64 == 0 && p.c >= 128 && p.k >= (dx ? 128u : 64u) && p.c <= 1536 && p.k <= 1024)
    {
        return (uint64_t(p.n) * 16 * ((p.oh + 3) / 4 * 4 + 5) + 25ull * (dx ? p.c : p.k)) * (dx ? p.k : p.c) <= (p.c > 768 ? 48ull : 32ull) * 1024 * 1024;
    }
    // Two rows plus four halo columns fit in a fragment even for deep rectangular maps.
    if (p.groups == 1 && p.kh == 5 && p.kw == 5 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1
        && p.ph == 2 && p.pw == 2 && p.ow >= 24 && p.ow <= 28 && p.oh >= 12 && p.oh <= 16 && p.n >= 8
        && p.c > 768 && p.k >= 768 && (p.c | p.k) % 64 == 0)
    {
        return (uint64_t(p.n) * 32 * ((p.oh + 1) / 2 * 2 + 5) + 25ull * (dx ? p.c : p.k)) * (dx ? p.k : p.c) <= 48ull * 1024 * 1024;
    }
    // Fit two or four rows including the horizontal halo in one 64-pixel fragment.
    if (p.groups == 1 && p.kh == 5 && p.kw == 5 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1
        && p.ow >= 24 && p.ow <= 28 && p.oh >= 24 && p.oh <= 32 && p.n >= 8 && p.n <= 64
        && ((p.c | p.k) & 63u) == 0 && p.c >= 128 && p.k >= 128 && p.c <= 768 && p.k <= 768
        && (!dx || (p.h == p.oh && p.w == p.ow && p.c >= 256)))
    {
        return (uint64_t(p.n) * 32 * ((p.oh + 1) / 2 * 2 + 5) + 25ull * (dx ? p.c : p.k)) * (dx ? p.k : p.c) <= 32ull * 1024 * 1024;
    }
    if (p.groups != 1 || p.kh != 3 || p.kw != 3 || p.sh != 1 || p.sw != 1 || p.dh != 1 || p.dw != 1
        || p.ow < 12 || p.ow > 14 || p.oh > 32 || p.n > 128
        || ((p.c | p.k) & 63u) != 0) { return false; }
    // Four dX rows share a 16-column tile. With no padding the next row starts with two zeros.
    if (dx && p.n >= 32 && p.c == 64 && p.k >= 64 && p.k <= 128 && p.w <= 16 && p.h <= 32 && p.oh >= 12) { return true; }
    if (dx) { return p.h == p.oh && p.w == p.ow && p.n >= 32 && p.c >= 128 && p.c <= 384 && p.k >= 64 && p.k <= 192; }
    return p.oh >= 7 && p.n >= 32 && p.c >= 64 && p.c <= 384 && p.k >= 64 && p.k <= 384;
}

inline bool bf16SmallChannelForward(const ConvolutionParams& p)
{
    const uint64_t plane = uint64_t(p.oh) * p.ow;
    return p.groups == 1 && p.n == 1 && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1
        && p.dh == 1 && p.dw == 1 && p.ph == 1 && p.pw == 1 && p.c >= 16 && p.c <= 32
        && p.k >= 32 && p.k <= 128 && (p.c | p.k) % 16 == 0 && plane >= 1024 && plane <= 16384;
}

inline bool bf16WideForwardPanel(const ConvolutionParams& p)
{
    const uint64_t plane = uint64_t(p.oh) * p.ow;
    const uint64_t sites = plane * p.n;
    // Keep the existing small vector panels. Larger images amortize packing only across wide channel tiles.
    return p.kh == 3 && p.kw == 3 && p.sh == p.sw && (p.sh == 1 || (p.sh == 2 && plane <= 196 && p.c >= 1024 && p.k >= 1024 && (p.c | p.k) % 64 == 0)) && p.dh == 1 && p.dw == 1 && p.groups == 1
        && plane <= 400 && sites > 4096 && p.c >= 384 && p.k >= 384
        && sites * (9ull * p.c + p.k) > 28ull * 1024 * 1024
        && sites * (9ull * p.c + 2ull * p.k) <= 112ull * 1024 * 1024;
}

inline bool bf16LargePaddedFilter(const ConvolutionParams& p)
{
    if (p.n == 1 && p.groups == 1 && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1
        && p.ph == 1 && p.pw == 1 && p.h >= 96 && p.h <= 160 && p.w >= 96 && p.w <= 160 && p.h % 4 == 0
        && p.c >= 512 && p.c <= 768 && p.k >= 256 && p.k < p.c && (p.c | p.k) % 64 == 0) { return true; }
    // Pack each channel tile once for all nine taps. Limit long reductions on narrow output tiles.
    if (p.groups == 1 && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1
        && p.ph == 1 && p.pw == 1 && (p.h == 28 || p.h == 56) && (p.w == 28 || p.w == 56)
        && p.n >= 3 && p.n <= 64 && p.c >= 384 && p.c <= 768 && p.k >= 256 && p.k <= 768 && (p.c | p.k) % 64 == 0)
    {
        const uint32_t sites = p.n * p.h * p.w;
        return sites <= p.k * 160 && (p.h == 28 ? p.c >= 512 : (p.c != p.k && sites <= 40960));
    }
    const bool square = p.w == 14 && p.n >= 32 && p.n <= 64 && (p.c != p.k || p.c >= 1536);
    const bool rectangular = p.w == 28 && p.n >= 8 && p.n <= 16;
    const bool deep = p.h == 28 && (p.w == 28 || p.w == 56) && p.n <= 224 / p.w && p.c == p.k && p.c == 2048;
    return p.groups == 1 && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1
        && p.ph == 1 && p.pw == 1 && ((p.h == 14 && (square || rectangular)) || deep)
        && p.c >= 512 && p.c <= 2048 && p.k >= 512 && p.k <= 2048 && (p.c | p.k) % 64 == 0;
}

// Split the spatial reduction across workgroups for small, aligned 3x3 gradients.
inline bool bf16CompactFilterReduction(const ConvolutionParams& p, uint64_t sites)
{
    return p.groups == 1 && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1
        && sites >= 768 && sites <= 4096 && p.ow <= 28 && p.ow % 2 == 0 && sites % 4 == 0
        && p.c >= 64 && p.c <= 256 && p.k >= 64 && p.k <= 256 && (p.c | p.k) % 64 == 0;
}

inline bool bf16BalancedFilterPanel(const ConvolutionParams& p, uint64_t sites)
{
    if (p.groups == 1 && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1 && p.dh == 1 && p.dw == 1
        && p.oh == 7 && p.ow >= 7 && p.ow <= 14 && p.fc >= 1024 && p.k >= 1024 && (p.fc | p.k) % 64 == 0
        && sites >= 512 && sites % 4 == 0 && sites <= (256ull * 1024 * 1024) / (9ull * p.fc + p.k)) { return true; }
    return p.groups == 1 && p.kh == 5 && p.kw == 5 && p.fc == p.k && p.fc >= 512 && p.fc <= 768 && p.fc % 64 == 0
        && p.dh == 1 && p.dw == 1 && p.sh == p.sw && (p.sh == 1 || p.sh == 2)
        && sites >= (p.fc == 512 ? 16384u : 4096u) && sites % 4 == 0 && sites <= (256ull * 1024 * 1024) / (26 * p.fc);
}

inline bool bf16DepthwisePointReduction(const ConvolutionParams& p)
{
    return p.groups == p.c && p.c == p.k && p.c >= 256 && p.kh == 1 && p.kw == 1
        && !p.ph && !p.pw && p.sh == 1 && p.sw == 1 && (p.oh * p.ow) % 128 == 0
        && uint64_t(p.n) * p.oh * p.ow >= 8192;
}

template <class FilterEligibility>
ConvolutionDefaults bf16ConvolutionDefaults(uint32_t vendor, const ConvolutionParams& p, uint32_t filterCount, bool specialized, bool point, FilterEligibility filterAlgorithm)
{
    ConvolutionDefaults result;
    if (!isNvidiaVendor(vendor) || p.mode != VKDNN_CROSS_CORRELATION || p.dh != 1 || p.dw != 1) { return result; }
    if (specialized)
    {
        // Transform setup dominates short channel reductions and small images.
        const uint64_t sites = uint64_t(p.n) * p.oh * p.ow;
        const bool smallChannels = p.c <= 4 || p.k <= 32;
        const bool vectorPatches = sites % 4 == 0 && sites >= 4096 && p.c >= 32 && p.k >= 32
            && sites * (9ull * p.c + p.k) <= 28ull * 1024 * 1024;
        const bool shortWideForward = sites >= 16 && (sites <= 2048 || (sites <= 4096 && sites * (9ull * p.c + 2ull * p.k) <= 48ull * 1024 * 1024)) && p.c >= 192 && p.k >= 192 && p.groups == 1 && p.sh == 1 && p.sw == 1;
        const bool smallImage = p.n == 1 && p.groups == 1 && p.sh == 1 && p.sw == 1 && sites <= 4096 && p.c == 64 && p.k == 64;
        // Winograd transform overhead dominates short 3x3 panels with unaligned channel tails.
        const bool unalignedShortPatch = p.groups == 1 && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1
            && sites >= 512 && sites <= 8192 && (p.c % 16 != 0 || p.k % 16 != 0);
        const bool midChannel = p.groups == 1 && p.sh == 1 && p.sw == 1 && p.c >= 64 && p.c <= 128 && p.k >= 32 && p.k <= 192 && sites >= 2048 && sites < 4096;
        if (!midChannel && !smallImage && !unalignedShortPatch && !bf16CompactRows(p, false) && !bf16SlidingRows(p, false) && !shortWideForward && !bf16WideForwardPanel(p) && !bf16SmallChannelForward(p) && !vectorPatches && !smallChannels && !(sites <= 2048 && p.c <= 128))
        {
            result.forward = VKDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED;
        }
        const bool packedFilter = (p.n == 1 && p.groups == 1 && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1
                                      && sites >= 1024 && sites <= 2048 && p.c >= 384 && p.c <= 768 && p.k >= 128 && p.k < 384 && (p.c | p.k) % 64 == 0)
            || sites >= 768 && p.c >= 64 && p.k >= 128
                && ((sites <= 2048 && (p.c <= 320 || p.k >= 384)) || (sites <= 4096 && p.k >= 192 && p.c <= 128)
                    || (sites > 2048 && sites <= 4096 && p.oh * p.ow >= 256 && p.c >= 192 && p.c <= 512 && p.k >= 192 && p.k <= 512));
        const bool compactFilter = p.sh == 1 && p.sw == 1 && p.groups == 1 && ((p.n == 1 && sites <= 256) || (p.oh * p.ow <= 24 && sites <= 320)) && sites >= 32 && p.c >= 192 && p.k >= 256;
        const bool largeFilter = p.groups == 1 && p.sh == 1 && p.sw == 1 && p.oh * p.ow <= 64 && filterCount > 16u * 1024 * 1024;
        const bool longReduction = p.groups == 1 && p.sh == 1 && p.sw == 1
            && ((sites >= 65536 && p.oh * p.ow <= 1024 && p.c == p.k && p.c >= 128 && p.c <= 192)
                || (sites >= 262144 && p.n >= 64 && p.c == p.k && p.c >= 64 && p.c <= 128)
                || (p.oh * p.ow <= 256 && sites >= 16384 && p.c >= 256 && p.c <= 384 && p.k >= 128 && p.k < p.c));
        const bool singleImageFilter = p.n == 1 && p.groups == 1 && p.sh == 1 && p.sw == 1 && sites >= 128 && (sites < 768 || (sites <= 2048 && p.kh == 3 && p.kw == 3 && p.c <= 256 && p.k <= 96))
            && p.c >= 64 && p.c <= 512 && (p.k >= 64 || (p.kh == 3 && p.kw == 3 && p.k >= 48)) && p.k <= 256;
        const bool narrowInputFilter = p.groups == 1 && p.kh == 3 && p.kw == 3 && p.sh == 1 && p.sw == 1
            && p.c >= 16 && p.c < 32 && p.k >= 128 && p.k <= 192 && sites >= 4096 && sites <= 8192;
        if (!(bf16CompactFilterReduction(p, sites) || narrowInputFilter || bf16LargePaddedFilter(p) || bf16BalancedFilterPanel(p, sites) || singleImageFilter || bf16FilterRows(p) || longReduction || largeFilter || compactFilter || vectorPatches || smallChannels || packedFilter || (sites <= 4096 && p.c <= 64 && p.k <= 64)))
        {
            result.filter = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD_NONFUSED;
        }
        const bool shortGradient = sites <= 2048 && p.c >= 16 && p.c <= 128 && p.k >= 16 && p.k <= 128;
        const bool tinyGradient = p.sh == 1 && p.sw == 1 && p.oh * p.ow < 32 && sites >= 24 && sites % 8 == 0 && p.c >= 128 && p.k >= 128;
        const bool foldGradient = p.c >= 8 && p.k >= 16 && p.oh * p.ow >= 32 && sites * p.c <= (16u * 1024 * 1024) / 9;
        const bool denseGradient = p.groups == 1 && p.sh == 1 && p.sw == 1 && p.c >= 384 && (p.k >= 384 || (p.k >= 192 && sites >= 16384))
            && p.oh * p.ow >= 32 && p.oh * p.ow <= 400 && (p.oh * p.ow <= 64 || sites >= 16384 || sites * p.c > (16u * 1024 * 1024) / 9);
        const bool longGradient = p.groups == 1 && p.sh == 1 && p.sw == 1 && sites >= 16384 && p.oh * p.ow <= 4096
            && p.c >= 96 && p.c <= 256 && p.k >= 96 && p.k <= 256
            && (p.oh * p.ow <= 2048 || p.k >= 192 || sites >= 262144);
        if (!bf16ThreePlaneGradient(p) && !bf16StemGradient(p) && !bf16CompactRows(p, true) && !bf16SlidingRows(p, true) && !longGradient && !denseGradient && !tinyGradient && !shortGradient && !foldGradient) { result.data = VKDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD_NONFUSED; }
    }
    else if (point)
    {
        result.data = VKDNN_CONVOLUTION_BWD_DATA_ALGO_0;
        if (filterAlgorithm(VKDNN_CONVOLUTION_BWD_FILTER_ALGO_POINT_DW_SUBGROUP))
        {
            result.filter = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_POINT_DW_SUBGROUP;
        }
    }
    else if (bf16DepthwisePointReduction(p) && filterAlgorithm(VKDNN_CONVOLUTION_BWD_FILTER_ALGO_GATHER))
    {
        result.filter = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_GATHER;
    }
    // Short grouped filters have few independent weights. Split long spatial reductions
    // across workgroups when the filter has too little parallelism for gather.
    else if (p.groups > 1 && uint64_t(p.n) * p.oh * p.ow >= 8192
        && ((p.kh == 1 && p.kw == 1 && filterCount <= 512)
            || (uint64_t(p.kh) * p.kw == 3 && filterCount <= 288)
            || (p.kh == 2 && p.kw == 2 && filterCount <= 512 && p.k > p.groups))
        && filterAlgorithm(VKDNN_CONVOLUTION_BWD_FILTER_ALGO_SPLIT_64))
    {
        result.filter = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_SPLIT_64;
    }
    else if (p.groups > 1 && filterAlgorithm(VKDNN_CONVOLUTION_BWD_FILTER_ALGO_POINT_BATCH))
    {
        result.filter = VKDNN_CONVOLUTION_BWD_FILTER_ALGO_POINT_BATCH;
    }
    else if (p.groups == 1 && p.sh == 2 && p.sw == 2
        && p.kh == p.kw && (p.kh == 1 || p.kh == 3))
    {
        result.forward = VKDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM;
    }
    return result;
}

struct Bf16ForwardPlan
{
    bool spatialMean, reduction, activation;
};

inline Bf16ForwardPlan planBf16Forward(uint32_t vendor, const ComputeParams& p, const void* x, const void* y)
{
    const bool pool = p.op == COMPUTE_POOLING_FORWARD;
    const bool unit = p.alpha == 1 && p.beta == 0;
    const bool reduction = (pool && p.nan == VKDNN_NOT_PROPAGATE_NAN) || p.op == COMPUTE_SOFTMAX_FORWARD || p.op == COMPUTE_SOFTMAX_LOG_FORWARD;
    const bool activation = p.op == COMPUTE_ACTIVATION_FORWARD && p.mode != VKDNN_ACTIVATION_SIN_STEP && bf16PackedBuffers(vendor, p.count, x, y);
    return { pool && isSpatialMean(p), unit && reduction && isNvidiaVendor(vendor), unit && activation };
}

struct Bf16DescriptorPlan
{
    bool bias, spatialMean, softmaxGradient, reduction, tensor, pointProduct;
};

inline Bf16DescriptorPlan planBf16Descriptor(DeviceVendor vendor, const ConvolutionParams& q, const void* a, const void* b, const void* out, bool timing)
{
    Bf16DescriptorPlan plan{};
    const bool pool = q.op == CONV_OP_POOL;
    plan.spatialMean = pool && isSpatialMean(q);
    if (vendor == DeviceVendor::Nvidia && q.alpha == 1 && q.beta == 0)
    {
        const bool softmax = q.op == CONV_OP_SOFTMAX_BACKWARD;
        plan.bias = q.op == CONV_OP_BIAS && q.oh == 1 && q.ow == 1;
        plan.softmaxGradient = softmax && q.mode == VKDNN_SOFTMAX_MODE_INSTANCE && q.nan == VKDNN_SOFTMAX_ACCURATE
            && q.n && q.n % 2 == 0 && q.count / q.n <= 64
            && (reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) | reinterpret_cast<uintptr_t>(out)) % 4 == 0;
        plan.reduction = (pool && q.nan == VKDNN_NOT_PROPAGATE_NAN) || softmax;
    }
    if (!q.groups || q.alpha == 0) { return plan; }
    const bool point = q.kh == 1 && q.kw == 1 && !q.ph && !q.pw && q.sh == q.sw;
    const bool direct = q.op == CONV_OP_DIRECT && q.nan == CONV_ALGO_DIRECT;
    const bool dx = q.op == CONV_OP_DX;
    const bool filter = q.op == CONV_OP_FILTER;
    plan.pointProduct = point && q.groups == 1 && q.sh == 1 && (direct || (dx && (timing || q.nan == CONV_ALGO_DX_GATHER)));
    if (vendor != DeviceVendor::Nvidia || timing) { return plan; }
    const bool common = direct || (q.op == CONV_OP_DIRECT && q.nan == CONV_ALGO_FORWARD_LOCAL)
        || ((filter || dx) && q.nan == CONV_ALGO_GATHER);
    if (point && (q.sh == 1 || q.sh == 2 || (q.groups == 1 && (q.sh == 3 || q.sh == 4))))
    {
        plan.tensor = common || (dx && q.nan == CONV_ALGO_DX_GATHER)
            || (filter && (q.nan == CONV_ALGO_POINT_DW_SUBGROUP || q.nan == CONV_ALGO_POINT_BATCH_FILTER));
    }
    else
    {
        plan.tensor = common && q.fc && q.mode == VKDNN_CROSS_CORRELATION && (q.kh > 1 || q.kw > 1) && q.kh <= 11 && q.kw <= 11;
    }
    return plan;
}
}    //namespace vkdnn
