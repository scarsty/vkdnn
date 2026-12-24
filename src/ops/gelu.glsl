#include "shader_constants.h"
// Normal CDF for erf GELU. Evaluate the small tail directly to avoid cancellation.
// Abramowitz and Stegun 26.2.17, absolute CDF error below 7.5e-8 in real arithmetic.
float geluNormal(float x, bool gradient)
{
    float t = 1.0 / (1.0 + 0.2316419 * abs(x));
    float density = 0.3989422804014327 * exp(-0.5 * x * x);
    float tail = density * t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
    float cdf = x < 0.0 ? tail : 1.0 - tail;
    if (x == 0.0) { cdf = 0.5; }
    if (gradient) { return cdf + x * density; }
    return x * cdf;
}
