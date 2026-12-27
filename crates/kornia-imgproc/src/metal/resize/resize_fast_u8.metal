#pragma METAL fp contract(off)

// Match the two rounded half-adds in each CPU upscale pass.
inline uint blend(uint a, uint b) {
    return (a + ((a + b + 1) >> 1) + 1) >> 1;
}

kernel void resize_fast_u8(device const uchar *src [[buffer(0)]],
                           device uchar *dst [[buffer(1)]],
                           constant uint *params [[buffer(2)]],
                           device const uint *taps [[buffer(3)]],
                           uint i [[thread_position_in_grid]]) {
    uint sw = params[0], sh = params[1], dw = params[2], path = params[3];
    uint x = i % dw, y = i / dw;
    ulong out = ulong(i) * 3;
    if (path == 1) {
        ulong p = (ulong(2 * y) * sw + 2 * x) * 3;
        ulong q = p + ulong(sw) * 3;
        for (uint c = 0; c < 3; ++c) {
            uint sum = uint(src[p+c]) + src[p+3+c] + src[q+c] + src[q+3+c];
            dst[out+c] = uchar((sum + 2) >> 2);
        }
        return;
    }

    uint x0, x1, y0, y1, fx = 0, fy = 0;
    if (path == 2) {
        x0 = x / 2;
        y0 = y / 2;
        x1 = (x & 1) ? min(x0 + 1, sw - 1) : (x ? x0 - 1 : 0);
        y1 = (y & 1) ? min(y0 + 1, sh - 1) : (y ? y0 - 1 : 0);
    } else {
        ulong tx = ulong(x) * 2, ty = (ulong(dw) + y) * 2;
        x0 = taps[tx];
        x1 = x0 + 1;
        y0 = taps[ty];
        y1 = y0 + 1;
        fx = taps[tx + 1];
        fy = taps[ty + 1];
    }
    ulong a = ulong(y0) * sw, b = ulong(y1) * sw;
    for (uint c = 0; c < 3; ++c) {
        uint p = src[(a+x0)*3+c], q = src[(a+x1)*3+c];
        uint r = src[(b+x0)*3+c], s = src[(b+x1)*3+c];
        if (path == 2) {
            dst[out+c] = uchar(blend(blend(p, q), blend(r, s)));
        } else {
            ulong top = p * (16384 - fx) + q * fx;
            ulong bot = r * (16384 - fx) + s * fx;
            dst[out+c] = uchar((top * (16384 - fy) + bot * fy + (1u << 27)) >> 28);
        }
    }
}
