// NVRTC twin of device/src/lk_track.rs. One warp per point, one launch per level.
struct Patch {
    int base, a, b, c, d;
    __device__ Patch(float x, float y, int pitch, int pad) {
        int i = __float2int_rd(x), j = __float2int_rd(y);
        base = (j + pad) * pitch + i + pad;
        x -= i; y -= j;
        a = __float2int_rn((1-x)*(1-y)*16384);
        b = __float2int_rn(x*(1-y)*16384);
        c = __float2int_rn((1-x)*y*16384);
        d = 16384-a-b-c;
    }
    template<class T>
    __device__ int sample(const T *p, int s, int bits) {
        p += base;
        return (p[0]*a + p[1]*b + p[s]*c + p[s+1]*d + (1 << (bits-1))) >> bits;
    }
};
/// Returns the sum of all 32 lanes to every lane in the warp.
__device__ long long sum(long long v) {
    for (int i=16; i; i>>=1) v += __shfl_xor_sync(0xffffffff, v, i);
    return v;
}
extern "C" __global__ void lk_track_u8(
    const unsigned char *prev, const unsigned char *next, const short *dx, const short *dy,
    float *points, int w, int h, int pad, int win, float scale, float factor,
    unsigned long long limit, double eps2, float threshold) {
    float *p = points + 5ull*blockIdx.x;
    int lane = threadIdx.x, s = w + 2*pad, area = win*win;
    float half = (win-1)*0.5f, x = p[0]*scale-half, y = p[1]*scale-half;
    float u = p[2]*factor, v = p[3]*factor, error = -1;
    __syncthreads();
    auto valid = [=](float i, float j) { return i >= -win && j >= -win && i < w && j < h; };
    if (valid(x,y)) {
        Patch ref(x,y,s,pad);
        long long xx=0, xy=0, yy=0;
        for (int k=lane; k<area; k+=32) {
            int d = k/win*s + k%win, gx = ref.sample(dx+d,s,14), gy = ref.sample(dy+d,s,14);
            xx += gx*gx; xy += gx*gy; yy += gy*gy;
        }
        const float unit = 1.0f/1048576;
        float a=sum(xx)*unit, b=sum(xy)*unit, c=sum(yy)*unit, det=a*c-b*b;
        float eig = (c+a-sqrtf((a-c)*(a-c)+4.0f*b*b))/(2.0f*area);
        if (!(eig < threshold || det < 1.1920928955078125e-7f)) {
            float inv=1.0f/det, i=u-half, j=v-half, last_x=0, last_y=0;
            for (unsigned long long it=0;;) {
                bool last = it == limit;
                if (last && scale != 1) break;
                if (last) { i=u-half; j=v-half; }
                if (!valid(i,j)) break;
                Patch dst(i,j,s,pad);
                long long bx=0, by=0;
                for (int k=lane; k<area; k+=32) {
                    int d = k/win*s + k%win;
                    int diff = dst.sample(next+d,s,9) - ref.sample(prev+d,s,9);
                    bx += last ? abs(diff) : diff*ref.sample(dx+d,s,14);
                    by += diff*ref.sample(dy+d,s,14);
                }
                if (last) { error = float(sum(bx))/(32.0f*area); break; }
                float r=sum(bx)*unit, t=sum(by)*unit, du=(b*t-c*r)*inv, dv=(b*r-a*t)*inv;
                i+=du; j+=dv; u=i+half; v=j+half;
                if (double(du)*du + double(dv)*dv <= eps2) it=limit;
                else if (it && fabsf(du+last_x)<0.01f && fabsf(dv+last_y)<0.01f) {
                    u-=du*0.5f; v-=dv*0.5f; it=limit;
                } else { last_x=du; last_y=dv; ++it; }
            }
        }
    }
    if (!lane) { p[2]=u; p[3]=v; p[4]=error; }
}
