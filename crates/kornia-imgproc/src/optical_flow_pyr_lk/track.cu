/// Sum a warp in the same lane order as the Rust kernel to match its rounding.
__device__ float sum(float v) {
    for (int mask=16; mask; mask>>=1) v += __shfl_xor_sync(~0u, v, mask);
    return v;
}
/// Track one point per warp at one pyramid level, with FMA contraction disabled.
extern "C" __global__ void lk_track_f32(const float *prev, const float *next,
    const float *gx, const float *gy, float *points, int w, int h, unsigned mode,
    float scale, float factor, unsigned long long limit, float eps2, float threshold) {
    float3 patch[14];
    float *p = points + (size_t)blockIdx.x*5;
    if (p[4] < 0) return;
    float x=p[0]*scale, y=p[1]*scale, u=p[2]*factor, v=p[3]*factor;
    __syncthreads();
    auto valid = [=](float x, float y) {
        if (mode==2) return x>=10 && y>=10 && x<float(w)-10 && y<float(h)-10;
        return x-10>=-21 && y-10>=-21 && x-10<w && y-10<h;
    };
    auto sample = [=](const float *src, int axis, float x, float y, int k) {
        bool inside = x>=10 && y>=10 && int(x)<w-11 && int(y)<h-11;
        auto coord = [=](float c, int d, int n, float &frac) {
            if (inside || mode==3) { frac=c-floorf(c); return int(floorf(c))+d; }
            float f=c+d, end=n-1;
            if (mode==1 && n>1) {
                float period=2*end, r=fabsf(f)-floorf(fabsf(f)/period)*period;
                f=f<0 ? period-r : r;
                f=fminf(f,period-f);
            }
            if (mode!=2) f=fminf(fmaxf(f,0),end);
            frac=f-floorf(f);
            return int(f);
        };
        float a,b;
        int i=coord(x,k%21-10,w,a), j=coord(y,k/21-10,h,b);
        auto tap = [=](int u, int v) {
            if (mode==3 && axis && (u<=0 || v<=0 || u>=w-1 || v>=h-1)) {
                if (u<0 || v<0 || u>=w || v>=h) return 0.f;
                float g=0;
                for (int r=-1; r<=1; ++r) for (int c=-1; c<=1; ++c) {
                    float pixel=prev[(size_t)reflect_101(v+r,h)*w+reflect_101(u+c,w)];
                    g += pixel * ((axis==1 ? c : r) * ((axis==1 ? r : c) ? .09375f : .3125f));
                }
                return g;
            }
            if (mode==3) return src[(size_t)reflect_101(v,h)*w+reflect_101(u,w)];
            if (u>=w || v>=h) return src[(size_t)min(j,h-1)*w+min(i,w-1)];
            return src[(size_t)v*w+u];
        };
        return tap(i,j)*((1-a)*(1-b)) + tap(i+1,j)*(a*(1-b))
             + tap(i,j+1)*((1-a)*b) + tap(i+1,j+1)*(a*b);
    };
    float error = scale==1 ? -1 : 0;
    if (valid(x,y)) {
        float xx=0, xy=0, yy=0;
        for (int k=threadIdx.x; k<441; k+=32) {
            float dx=sample(gx,1,x,y,k), dy=sample(gy,2,x,y,k);
            patch[k/32]=make_float3(sample(prev,0,x,y,k),dx,dy);
            xx+=dx*dx; xy+=dx*dy; yy+=dy*dy;
        }
        float a=sum(xx), b=sum(xy), c=sum(yy), det=a*c-b*b;
        float eigen=(a+c-sqrtf((a-c)*(a-c)+4*b*b))*.5f/441;
        if (fabsf(det)<1e-7f || eigen<threshold) error=-1;
        else {
            float inv=1/det;
            for (unsigned long long it=0; (it<limit || scale==1) && valid(x+u,y+v); ) {
                float d=0, e=0;
                for (int k=threadIdx.x; k<441; k+=32) {
                    float r=sample(next,0,x+u,y+v,k)-patch[k/32].x;
                    if (it==limit) d+=fabsf(r);
                    else { d-=patch[k/32].y*r; e-=patch[k/32].z*r; }
                }
                d=sum(d);
                if (it==limit) { error=d/441; break; }
                e=sum(e);
                float du=inv*(c*d-b*e), dv=inv*(-b*d+a*e);
                u+=du; v+=dv;
                it=du*du+dv*dv<eps2 ? limit : it+1;
            }
        }
    }
    if (threadIdx.x==0) { p[2]=u; p[3]=v; p[4]=error; }
}
