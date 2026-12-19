#pragma once
// Cubic coefficients for exp2 on [-1/64,1/64] from Arm optimized-routines,
// math/exp2f_data.c, 2017-2018 Arm Limited. See ARM-LICENSE in this directory.
// The scale table below contains 2^(i/32) for i=0,...,31. This implementation
// handles the finite input range needed by the clamped DeepSeek gate only.
#ifdef C70_HOST
#include <cmath>
#include <cstdint>
#include <cstring>
#define C70_INLINE static inline
#define C70_TABLE static const
#else
#define C70_INLINE __device__ __forceinline__
#define C70_TABLE static __device__ __constant__
#endif

C70_TABLE double c70_pow[32] = {
    1.00000000000000000,
    1.02189714865411663,
    1.04427378242741375,
    1.06714040067682370,
    1.09050773266525769,
    1.11438674259589243,
    1.13878863475669156,
    1.16372485877757748,
    1.18920711500272103,
    1.21524735998046896,
    1.24185781207348400,
    1.26905095719173322,
    1.29683955465100964,
    1.32523664315974132,
    1.35425554693689265,
    1.38390988196383202,
    1.41421356237309515,
    1.44518080697704665,
    1.47682614593949935,
    1.50916442759342284,
    1.54221082540794074,
    1.57598084510788650,
    1.61049033194925428,
    1.64575547815396495,
    1.68179283050742900,
    1.71861929812247793,
    1.75625216037329945,
    1.79470907500310717,
    1.83400808640934243,
    1.87416763411029996,
    1.91520656139714740,
    1.95714412417540018
};
C70_INLINE double c70_madd(double x,double y,double z) {
#ifdef C70_HOST
    return x*y+z;
#else
    return __dadd_rn(__dmul_rn(x,y),z);
#endif
}
C70_INLINE float c70_mul(float a,float b) {
#ifdef C70_HOST
    return a*b;
#else
    return __fmul_rn(a,b);
#endif
}
C70_INLINE float c70_div(float a,float b) {
#ifdef C70_HOST
    return a/b;
#else
    return __fdiv_rn(a,b);
#endif
}
C70_INLINE float c70_gate(float a,float b) {
    const float x=a>10.0f ? 10.0f : a;
    const float y=b>10.0f ? 10.0f : (b< -10.0f ? -10.0f : b);
    if (x < -0x1.62e42ep6f) return c70_mul(-0.0f,y);
    const double scaled=double(-x)*0x1.71547652b82fep+5;
#ifdef C70_HOST
    const int k=int(std::nearbyint(scaled));
#else
    const int k=__double2int_rn(scaled);
#endif
    const double r=scaled-double(k);
    const double c=c70_madd(0x1.c6af84b912394p-20,r,0x1.ebfce50fac4f3p-13);
    const double q=c70_madd(c,r*r,c70_madd(0x1.62e42ff0c52d6p-6,r,1.0));
    const unsigned long long exponent=(unsigned long long)(1023+(k>>5)) << 52;
#ifdef C70_HOST
    double scale;
    std::memcpy(&scale,&exponent,8);
    const float denominator=1.0f+float(q*(scale*c70_pow[k & 31]));
#else
    const double scale=__longlong_as_double((long long)exponent);
    const float denominator=__fadd_rn(1.0f,__double2float_rn(q*(scale*c70_pow[k & 31])));
#endif
    return c70_mul(c70_div(x,denominator),y);
}
#undef C70_INLINE
#undef C70_TABLE
