#include "shader_constants.h"
#ifndef VKDNN_ATTENTION_OPTIONS_GLSL
#define VKDNN_ATTENTION_OPTIONS_GLSL
// Integer mixing gives each (row,key) a reproducible draw without a mask buffer.
uint mixBits(uint x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}
float keepScale(uint r, uint j)
{
    if (p.dropout == 0)
    {
        return 1;
    }
    uint bits = mixBits(mixBits(r + p.seedLow) ^ mixBits(j + p.seedHigh + 0x9e3779b9u));
    return float(bits >> 8) * (1.0 / 16777216.0) < p.dropout ? 0 : 1 / (1 - p.dropout);
}
// Map the absolute query row to the selected broadcast layout.
uint maskRow(uint r)
{
    uint m = 0;
    if (p.mask == 2)
    {
        m = r % p.queries;
    }
    if (p.mask == 3)
    {
        m = r / p.queries / p.heads * p.queries + r % p.queries;
    }
    if (p.mask == 4)
    {
        m = r;
    }
    if (p.mask == 5)
    {
        m = r / p.queries / p.heads;
    }
    return m;
}
#endif
