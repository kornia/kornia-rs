#pragma METAL fp contract(off)
#include <metal_stdlib>
using namespace metal;

struct Params {
    uint src_w;
    uint src_h;
    uint dst_w;
    uint dst_h;
    float m_inv[6];
};
static_assert(sizeof(Params) == 40, "Unexpected affine parameter layout");

inline bool axis_in_bounds(float d, float s0, float gx, float len) {
    // Near a right angle, judge the row constant alone to keep edge pixels.
    float s = (fabs(d) < 1e-6f) ? s0 : (d * gx + s0);
    return (s >= 0.0f) && (s < len);
}

kernel void warp_affine_f32_bilinear(device const float *src [[buffer(0)]],
                                     device float *dst [[buffer(1)]],
                                     constant Params &params [[buffer(2)]],
                                     uint idx [[thread_position_in_grid]]) {
    ulong total = ulong(params.dst_w) * ulong(params.dst_h);
    if (ulong(idx) >= total) return;

    uint gx_u = idx % params.dst_w;
    uint gy_u = idx / params.dst_w;
    float gx = float(gx_u);
    float gy = float(gy_u);
    float sx0 = params.m_inv[1] * gy + params.m_inv[2];
    float sy0 = params.m_inv[4] * gy + params.m_inv[5];
    ulong dst_base = ulong(idx) * 3ul;

    if (!(axis_in_bounds(params.m_inv[0], sx0, gx, float(params.src_w)) &&
          axis_in_bounds(params.m_inv[3], sy0, gx, float(params.src_h)))) {
        dst[dst_base] = 0.0f;
        dst[dst_base + 1] = 0.0f;
        dst[dst_base + 2] = 0.0f;
        return;
    }

    float sx = params.m_inv[0] * gx + sx0;
    float sy = params.m_inv[3] * gx + sy0;
    // Preserve negative zero when the coordinate already lies on the boundary.
    float sx_c = sx == 0.0f ? sx : clamp(sx, 0.0f, float(params.src_w) - 1.0f);
    float sy_c = sy == 0.0f ? sy : clamp(sy, 0.0f, float(params.src_h) - 1.0f);

    // A large last index can round up to the extent in float on a near-constant axis.
    uint x0 = sx_c >= float(params.src_w) ? params.src_w - 1u : uint(sx_c);
    uint y0 = sy_c >= float(params.src_h) ? params.src_h - 1u : uint(sy_c);
    uint x1 = min(x0 + 1u, params.src_w - 1u);
    uint y1 = min(y0 + 1u, params.src_h - 1u);
    float fx = sx_c - float(x0);
    float fy = sy_c - float(y0);

    float w00 = (1.0f - fy) * (1.0f - fx);
    float w10 = (1.0f - fy) * fx;
    float w01 = fy * (1.0f - fx);
    float w11 = fy * fx;
    ulong sw = ulong(params.src_w);
    ulong b00 = (ulong(y0) * sw + ulong(x0)) * 3ul;
    ulong b10 = (ulong(y0) * sw + ulong(x1)) * 3ul;
    ulong b01 = (ulong(y1) * sw + ulong(x0)) * 3ul;
    ulong b11 = (ulong(y1) * sw + ulong(x1)) * 3ul;
    for (uint k = 0; k < 3; ++k) {
        dst[dst_base + k] = ((w00 * src[b00 + k] + w10 * src[b10 + k])
                            + w01 * src[b01 + k]) + w11 * src[b11 + k];
    }
}

kernel void zero_f32(device float *dst [[buffer(0)]],
                     constant uint &count [[buffer(1)]],
                     uint idx [[thread_position_in_grid]]) {
    if (idx >= count) return;
    ulong base = ulong(idx) * 3ul;
    dst[base] = 0.0f;
    dst[base + 1] = 0.0f;
    dst[base + 2] = 0.0f;
}
