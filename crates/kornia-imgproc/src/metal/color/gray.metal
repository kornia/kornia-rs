#pragma METAL fp contract(off)
#include <metal_stdlib>
using namespace metal;

kernel void gray_from_rgb_u8(device const uchar *src [[buffer(0)]],
                             device uchar *dst [[buffer(1)]],
                             constant uint &npixels [[buffer(2)]],
                             uint idx [[thread_position_in_grid]]) {
    if (idx >= npixels) { return; }

    const size_t offset = size_t(idx) * 3;
    const uint r = src[offset];
    const uint g = src[offset + 1];
    const uint b = src[offset + 2];
    dst[idx] = uchar((4899u * r + 9617u * g + 1868u * b + 8192u) >> 14);
}
