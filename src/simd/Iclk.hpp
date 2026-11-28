#pragma once

#include <cstdint>
#include <cstddef>

#include <simde/arm/neon.h>
#include <simde/arm/neon/abs.h>
#include <simde/arm/neon/add.h>
#include <simde/arm/neon/cvt.h>
#include <simde/arm/neon/dup_n.h>
#include <simde/arm/neon/ext.h>
#include <simde/arm/neon/get_high.h>
#include <simde/arm/neon/get_low.h>
#include <simde/arm/neon/ld1.h>
#include <simde/arm/neon/movl.h>
#include <simde/arm/neon/mul_n.h>
#include <simde/arm/neon/set_lane.h>
#include <simde/arm/neon/types.h>
#include <simde/simde-common.h>
#include <utility>

#include "frontend/HfTracker.hpp"
#include "simd/Utils.hpp"

namespace PoolSLAM{

namespace simd{

// Do binlinear sampling on a row, and return in the format [0, 1, 2, 3], [4, 5, 6, 7], [7, 8, 9, 10]
FORCE_INLINE simde_float32x4x3_t sampleRow11(const uint8_t *rowPtr, float fx, float fxC);

// Do the inner loop of the patch IC-LK routine to find the gradients bX, bY
template <bool FindMad>
FORCE_INLINE void patchICLKStep11(
    const uint8_t *topLeft, 
    size_t stride, 
    float fx, float fy, 
    const uint8_t *patch,
    const int16_t *xGrad, 
    const int16_t *yGrad,
    float &madError,
    float &bX, float &bY
);

FORCE_INLINE simde_float32x4x3_t sampleRow11(const uint8_t *rowPtr, float fx, float fxC){
    // Load 12 raw pixels in from memory
    simde_uint8x8_t pixels07 = simde_vld1_u8(rowPtr);
    simde_uint8x8_t pixels411 = simde_vld1_u8(rowPtr + 4);

    // Extract the pixels into floats
    auto u1607 = simde_vmovl_u8(pixels07);
    auto u16411 = simde_vmovl_u8(pixels411);
    auto u3203 = simde_vmovl_u16(simde_vget_low_u16(u1607));
    auto u3247 = simde_vmovl_u16(simde_vget_high_u16(u1607));
    auto u32811 = simde_vmovl_u16(simde_vget_high_u16(u16411));

    auto f03 = simde_vcvtq_f32_u32(u3203);
    auto f47 = simde_vcvtq_f32_u32(u3247);
    auto f811 = simde_vcvtq_f32_u32(u32811);

    // get the shifted versions
    auto f14 = simde_vextq_f32(f03, f47, 1);
    auto f58 = simde_vextq_f32(f47, f811, 1);
    auto f710 = simde_vextq_f32(f47, f811, 3);

    // Interpolate
    simde_float32x4x3_t ret;
    ret.val[0] = simde_vaddq_f32(simde_vmulq_n_f32(f03, fxC), simde_vmulq_n_f32(f14, fx));
    ret.val[1] = simde_vaddq_f32(simde_vmulq_n_f32(f47, fxC), simde_vmulq_n_f32(f58, fx));
    ret.val[2] = simde_vaddq_f32(simde_vmulq_n_f32(f710, fxC), simde_vmulq_n_f32(f811, fx));

    return ret;
}

template <bool FindMad>
FORCE_INLINE void patchICLKStep11(
    const uint8_t *topLeft, 
    size_t stride, 
    float fx, float fy, 
    const uint8_t *patch,
    const int16_t *xGrad, 
    const int16_t *yGrad,
    float &madError,
    float &bX, float &bY
){
    auto fxC = 1.0f - fx;
    auto fyC = 1.0f - fy;

    simde_float32x4x3_t sampleTop, sampleBottom;
    simde_float32x4x3_t diff, madAcc, bXAcc, bYAcc;
    // Initialize accumulators
    static_for<3>([&](auto kConst){
        constexpr size_t k = decltype(kConst)::value;
        bXAcc.val[k] = simde_vdupq_n_f32(0.0f);
        bYAcc.val[k] = simde_vdupq_n_f32(0.0f);
        if constexpr(FindMad){
            madAcc.val[k] = simde_vdupq_n_f32(0.0f);
        }
    });
    sampleBottom = sampleRow11(topLeft, fx, fxC);
    static_for<11>([&](auto kConst){
        // load the sample in from memory
        constexpr size_t k = decltype(kConst)::value;
        sampleTop = sampleBottom;
        sampleBottom = sampleRow11(topLeft + stride * (k + 1), fx, fxC);

        // Interpolate the sample
        sampleTop.val[0] = simde_vaddq_f32(simde_vmulq_n_f32(sampleTop.val[0], fyC), simde_vmulq_n_f32(sampleBottom.val[0], fy));
        sampleTop.val[1] = simde_vaddq_f32(simde_vmulq_n_f32(sampleTop.val[1], fyC), simde_vmulq_n_f32(sampleBottom.val[1], fy));
        sampleTop.val[2] = simde_vaddq_f32(simde_vmulq_n_f32(sampleTop.val[2], fyC), simde_vmulq_n_f32(sampleBottom.val[2], fy));

        // Load the patch in from memory
        simde_uint8x8_t u8PatchLow = simde_vld1_u8(patch + k * 11);
        simde_uint8x8_t u8PatchHigh = simde_vld1_u8(patch + k * 11 + 3);

        simde_uint16x8_t u16PatchLow = simde_vmovl_u8(u8PatchLow);
        simde_uint16x8_t u16PatchHigh = simde_vmovl_u8(u8PatchHigh);

        simde_uint32x4_t u32PatchLow = simde_vmovl_u16(simde_vget_low_u16(u16PatchLow));
        simde_uint32x4_t u32PatchMid = simde_vmovl_u16(simde_vget_high_u16(u16PatchLow));
        simde_uint32x4_t u32PatchHigh = simde_vmovl_u16(simde_vget_high_u16(u16PatchHigh));

        simde_float32x4x3_t fPatch;
        fPatch.val[0] = simde_vcvtq_f32_u32(u32PatchLow);
        fPatch.val[1] = simde_vcvtq_f32_u32(u32PatchMid);
        fPatch.val[2] = simde_vcvtq_f32_u32(u32PatchHigh);

        // Find the diff
        diff.val[0] = simde_vsubq_f32(sampleTop.val[0], fPatch.val[0]);
        diff.val[1] = simde_vsubq_f32(sampleTop.val[1], fPatch.val[1]);
        diff.val[2] = simde_vsubq_f32(sampleTop.val[2], fPatch.val[2]);

        // Accumulate mad error if desired
        if constexpr(FindMad){
            madAcc.val[0] = simde_vaddq_f32(madAcc.val[0], simde_vabsq_f32(diff.val[0]));
            madAcc.val[1] = simde_vaddq_f32(madAcc.val[1], simde_vabsq_f32(diff.val[1]));
            madAcc.val[2] = simde_vaddq_f32(madAcc.val[2], simde_vabsq_f32(diff.val[2]));
        }

        // Load bX gradient
        simde_int16x8_t u16XGradLow = simde_vld1q_s16(xGrad + k * 11);
        simde_int16x8_t u16XGradHigh = simde_vld1q_s16(xGrad + k * 11 + 3);

        simde_int32x4_t u32XGradLow = simde_vmovl_s16(simde_vget_low_s16(u16XGradLow));
        simde_int32x4_t u32XGradMid = simde_vmovl_s16(simde_vget_high_s16(u16XGradLow));
        simde_int32x4_t u32XGradHigh = simde_vmovl_s16(simde_vget_high_s16(u16XGradHigh));

        simde_float32x4x3_t fXGrad;
        fXGrad.val[0] = simde_vcvtq_f32_s32(u32XGradLow);
        fXGrad.val[1] = simde_vcvtq_f32_s32(u32XGradMid);
        fXGrad.val[2] = simde_vcvtq_f32_s32(u32XGradHigh);

        // Accumulate bX
        bXAcc.val[0] = simde_vaddq_f32(bXAcc.val[0], simde_vmulq_f32(fXGrad.val[0], diff.val[0]));
        bXAcc.val[1] = simde_vaddq_f32(bXAcc.val[1], simde_vmulq_f32(fXGrad.val[1], diff.val[1]));
        bXAcc.val[2] = simde_vaddq_f32(bXAcc.val[2], simde_vmulq_f32(fXGrad.val[2], diff.val[2]));
        
        // Load bY gradient
        simde_int16x8_t u16YGradLow = simde_vld1q_s16(yGrad + k * 11);
        simde_int16x8_t u16YGradHigh = simde_vld1q_s16(yGrad + k * 11 + 3);

        simde_int32x4_t u32YGradLow = simde_vmovl_s16(simde_vget_low_s16(u16YGradLow));
        simde_int32x4_t u32YGradMid = simde_vmovl_s16(simde_vget_high_s16(u16YGradLow));
        simde_int32x4_t u32YGradHigh = simde_vmovl_s16(simde_vget_high_s16(u16YGradHigh));

        simde_float32x4x3_t fYGrad;
        fYGrad.val[0] = simde_vcvtq_f32_s32(u32YGradLow);
        fYGrad.val[1] = simde_vcvtq_f32_s32(u32YGradMid);
        fYGrad.val[2] = simde_vcvtq_f32_s32(u32YGradHigh);

        // Accumulate bY
        bYAcc.val[0] = simde_vaddq_f32(bYAcc.val[0], simde_vmulq_f32(fYGrad.val[0], diff.val[0]));
        bYAcc.val[1] = simde_vaddq_f32(bYAcc.val[1], simde_vmulq_f32(fYGrad.val[1], diff.val[1]));
        bYAcc.val[2] = simde_vaddq_f32(bYAcc.val[2], simde_vmulq_f32(fYGrad.val[2], diff.val[2]));

    });

    // Zero out the duplicated entries
    bXAcc.val[2] = simde_vsetq_lane_f32(0.0f, bXAcc.val[2], 0);
    bYAcc.val[2] = simde_vsetq_lane_f32(0.0f, bYAcc.val[2], 0);
    if constexpr(FindMad){
        madAcc.val[2] = simde_vsetq_lane_f32(0.0f, madAcc.val[2], 0);
    }
    
    // Horizonally reduce accumulators
    bXAcc.val[0] = simde_vaddq_f32(simde_vaddq_f32(bXAcc.val[0], bXAcc.val[1]), bXAcc.val[2]);
    bX = simde_vaddvq_f32(bXAcc.val[0]);
    bYAcc.val[0] = simde_vaddq_f32(simde_vaddq_f32(bYAcc.val[0], bYAcc.val[1]), bYAcc.val[2]);
    bY = simde_vaddvq_f32(bYAcc.val[0]);
    if constexpr(FindMad){
        madAcc.val[0] = simde_vaddq_f32(simde_vaddq_f32(madAcc.val[0], madAcc.val[1]), madAcc.val[2]);
        madError = simde_vaddvq_f32(madAcc.val[0]);
    }
}

}

}