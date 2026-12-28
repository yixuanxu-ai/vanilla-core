// vanilla-core's GPU kernels for the graph ops (everything but the GEMM core, which src/kernels/cuda.rs writes as PTX).
//
// This file is the source; ops.ptx next to it is what the engine embeds. Regenerate with tools/gen_ptx.sh (needs nvcc,
// only to change these kernels): the PTX is retargeted to ISA 6.0 / sm_50, so the driver JIT-compiles it for any GPU from
// Maxwell on, and users need nothing but the NVIDIA driver.
//
// All tensors are float32, contiguous, NCHW. Every reduction sums in a fixed order, so results do not depend on timing.

#include <math.h>

// Activations, shared by the elementwise kernels and the conv epilogues. Codes match ActCode in cuda.rs.
__device__ __forceinline__ float act(float x, int code, float a, float b) {
    switch (code) {
    case 0: return x;                                          // none
    case 1: return fmaxf(x, 0.0f);                             // relu (NaN -> 0, like the CPU's max)
    case 2: return isnan(x) ? x : fminf(fmaxf(x, 0.0f), 6.0f);  // relu6 (NaN passes through, like the CPU's clamp)
    case 3: return x >= 0.0f ? x : a * x;                      // leaky relu
    case 4: return x < a ? a : (x > b ? b : x);                // clip(a, b), NaN passes through
    case 5: return 1.0f / (1.0f + expf(-x));                   // sigmoid
    case 6: return tanhf(x);                                   // tanh
    case 7: return 0.5f * x * (1.0f + erff(x * 0.70710678118654752f));  // gelu (erf)
    case 8: return erff(x);                                    // erf
    case 9: return x / (1.0f + expf(-x));                      // silu
    case 10: return fminf(fmaxf(a * x + b, 0.0f), 1.0f);       // hard sigmoid
    case 11: return x * fminf(fmaxf(x * (1.0f / 6.0f) + 0.5f, 0.0f), 1.0f);  // hard swish
    default: return x;
    }
}

extern "C" __global__ void vk_unary(const float* x, float* y, unsigned n, int code, float a, float b) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) y[i] = act(x[i], code, a, b);
}

// y = act(x * scale[c] + shift[c]) over [n, c, hw]
extern "C" __global__ void vk_affine(const float* __restrict__ x, float* y, const float* __restrict__ scale, const float* __restrict__ shift,
                                     unsigned total, unsigned c, unsigned hw, int code) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        unsigned ch = (i / hw) % c;
        y[i] = act(fmaf(x[i], scale[ch], shift[ch]), code, 0.0f, 0.0f);  // (what nvcc makes of x * s + b)
    }
}

__device__ __forceinline__ float binop(float a, float b, int op) {
    switch (op) {
    case 0: return a + b;
    case 1: return a - b;
    case 2: return a * b;
    default: return a / b;
    }
}

// Broadcast binary op over (up to) 4 dims; sa/sb are element strides (0 on broadcast dims).
extern "C" __global__ void vk_binary4(const float* __restrict__ A, const float* __restrict__ B, float* Y, int op, unsigned n,
                                      unsigned o1, unsigned o2, unsigned o3,
                                      unsigned sa0, unsigned sa1, unsigned sa2, unsigned sa3,
                                      unsigned sb0, unsigned sb1, unsigned sb2, unsigned sb3) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        unsigned r = i, i3 = r % o3; r /= o3;
        unsigned i2 = r % o2; r /= o2;
        unsigned i1 = r % o1, i0 = r / o1;
        float a = A[i0 * sa0 + i1 * sa1 + i2 * sa2 + i3 * sa3];
        float b = B[i0 * sb0 + i1 * sb1 + i2 * sb2 + i3 * sb3];
        Y[i] = binop(a, b, op);
    }
}

// One input of a concat: x [outer, inner_x] -> y [outer, inner_y] at column offset `off`.
extern "C" __global__ void vk_concat_part(const float* __restrict__ x, float* y, unsigned n, unsigned inner_x, unsigned inner_y, unsigned off) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        unsigned o = i / inner_x, j = i - o * inner_x;
        y[o * inner_y + off + j] = x[i];
    }
}

// Nearest upsampling by whole factors: [planes, h, w] -> [planes, h*fh, w*fw].
extern "C" __global__ void vk_upsample(const float* __restrict__ x, float* y, unsigned n, unsigned h, unsigned w, unsigned fh, unsigned fw) {
    unsigned oh = h * fh, ow = w * fw;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        unsigned ox = i % ow, r = i / ow, oy = r % oh, p = r / oh;
        y[i] = x[(p * h + oy / fh) * w + ox / fw];
    }
}

// Spatial padding with a constant: [planes, h, w] -> [planes, oh, ow], the input at (top, left).
extern "C" __global__ void vk_pad(const float* __restrict__ x, float* y, unsigned n, unsigned h, unsigned w, unsigned oh, unsigned ow,
                                  unsigned top, unsigned left, float value) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        unsigned ox = i % ow, r = i / ow, oy = r % oh, p = r / oh;
        int iy = (int)oy - (int)top, ix = (int)ox - (int)left;
        y[i] = (iy >= 0 && iy < (int)h && ix >= 0 && ix < (int)w) ? x[(p * h + iy) * w + ix] : value;
    }
}

// Max pool, NaN-propagating (like PyTorch and the CPU kernels); padding counts as -inf.
extern "C" __global__ void vk_maxpool(const float* __restrict__ x, float* y, unsigned n, unsigned h, unsigned w, unsigned oh, unsigned ow,
                                      unsigned kh, unsigned kw, unsigned sh, unsigned sw, unsigned ph, unsigned pw) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        unsigned ox = i % ow, r = i / ow, oy = r % oh, p = r / oh;
        const float* xp = x + (size_t)p * h * w;
        int y0 = (int)(oy * sh) - (int)ph, x0 = (int)(ox * sw) - (int)pw;
        float m = -INFINITY;
        for (unsigned ky = 0; ky < kh; ky++) {
            int iy = y0 + (int)ky;
            if (iy < 0 || iy >= (int)h) continue;
            for (unsigned kx = 0; kx < kw; kx++) {
                int ix = x0 + (int)kx;
                if (ix < 0 || ix >= (int)w) continue;
                float v = xp[iy * w + ix];
                if (v > m || isnan(v)) m = v;
                if (isnan(m)) break;
            }
        }
        y[i] = m;
    }
}

// Average pool, PyTorch's divisor rules: with count_include_pad the window is clipped to the padded input, else to the input.
extern "C" __global__ void vk_avgpool(const float* __restrict__ x, float* y, unsigned n, unsigned h, unsigned w, unsigned oh, unsigned ow,
                                      unsigned kh, unsigned kw, unsigned sh, unsigned sw, unsigned ph, unsigned pw, unsigned include_pad) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        unsigned ox = i % ow, r = i / ow, oy = r % oh, p = r / oh;
        const float* xp = x + (size_t)p * h * w;
        int ys = (int)(oy * sh) - (int)ph, xs = (int)(ox * sw) - (int)pw;
        int ye = min(ys + (int)kh, (int)(h + ph)), xe = min(xs + (int)kw, (int)(w + pw));
        int count = (ye - ys) * (xe - xs);
        int y0 = max(ys, 0), x0 = max(xs, 0), y1 = min(ye, (int)h), x1 = min(xe, (int)w);
        if (!include_pad) count = (y1 - y0) * (x1 - x0);
        float s = 0.0f;
        for (int iy = y0; iy < y1; iy++)
            for (int ix = x0; ix < x1; ix++) s += xp[iy * w + ix];
        y[i] = count > 0 ? s / (float)count : 0.0f;
    }
}

// Mean over each plane of [planes, hw]: one warp per plane, lanes sum strided, then a fixed tree.
extern "C" __global__ void vk_plane_mean(const float* __restrict__ x, float* y, unsigned planes, unsigned hw) {
    unsigned warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (warp >= planes) return;
    const float* xp = x + (size_t)warp * hw;
    float s = 0.0f;
    for (unsigned j = lane; j < hw; j += 32) s += xp[j];
    for (int o = 16; o > 0; o /= 2) s += __shfl_down_sync(0xffffffffu, s, o);
    if (lane == 0) y[warp] = s / (float)hw;
}

// Softmax over rows of [rows, cols]: one warp per row (max, sum of exp, divide), fixed order.
extern "C" __global__ void vk_softmax(const float* __restrict__ x, float* y, unsigned rows, unsigned cols) {
    unsigned warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (warp >= rows) return;
    const float* xr = x + (size_t)warp * cols;
    float* yr = y + (size_t)warp * cols;
    float m = -INFINITY;
    for (unsigned j = lane; j < cols; j += 32) m = fmaxf(m, xr[j]);
    for (int o = 16; o > 0; o /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float s = 0.0f;
    for (unsigned j = lane; j < cols; j += 32) s += expf(xr[j] - m);
    for (int o = 16; o > 0; o /= 2) s += __shfl_xor_sync(0xffffffffu, s, o);
    for (unsigned j = lane; j < cols; j += 32) yr[j] = expf(xr[j] - m) / s;
}

// [rows, cols] -> [cols, rows], 32x32 tiles through shared memory.
extern "C" __global__ void vk_transpose(const float* __restrict__ x, float* y, unsigned rows, unsigned cols) {
    __shared__ float t[32][33];
    unsigned bx = blockIdx.x * 32, by = blockIdx.y * 32;
    for (unsigned j = threadIdx.y; j < 32; j += 8) {
        unsigned r = by + j, c = bx + threadIdx.x;
        if (r < rows && c < cols) t[j][threadIdx.x] = x[(size_t)r * cols + c];
    }
    __syncthreads();
    for (unsigned j = threadIdx.y; j < 32; j += 8) {
        unsigned c = bx + j, r = by + threadIdx.x;
        if (r < rows && c < cols) y[(size_t)c * rows + r] = t[threadIdx.x][j];
    }
}

// Direct grouped convolution (depthwise and other groups), one thread per output:
// y = act(conv(x) + bias + residual). w is [cout, cin/groups, kh, kw].
extern "C" __global__ void vk_gconv(const float* __restrict__ x, const float* __restrict__ wt, const float* __restrict__ bias,
                                    const float* __restrict__ res, float* y, unsigned total,
                                    unsigned cin, unsigned h, unsigned w, unsigned cout, unsigned oh, unsigned ow,
                                    unsigned kh, unsigned kw, unsigned sh, unsigned sw, unsigned ph, unsigned pw,
                                    unsigned dh, unsigned dw, unsigned groups, int code, float a, float b) {
    unsigned cig = cin / groups, cog = cout / groups;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        unsigned ox = i % ow, r = i / ow, oy = r % oh; r /= oh;
        unsigned co = r % cout, nb = r / cout, g = co / cog;
        const float* wp = wt + (size_t)co * cig * kh * kw;
        int y0 = (int)(oy * sh) - (int)ph, x0 = (int)(ox * sw) - (int)pw;
        float s = 0.0f;
        for (unsigned ci = 0; ci < cig; ci++) {
            const float* xp = x + ((size_t)nb * cin + g * cig + ci) * h * w;
            for (unsigned ky = 0; ky < kh; ky++) {
                int iy = y0 + (int)(ky * dh);
                if (iy < 0 || iy >= (int)h) continue;
                for (unsigned kx = 0; kx < kw; kx++) {
                    int ix = x0 + (int)(kx * dw);
                    if (ix < 0 || ix >= (int)w) continue;
                    s = fmaf(xp[iy * w + ix], wp[(ci * kh + ky) * kw + kx], s);
                }
            }
        }
        s += bias[co];
        if (res) s += res[i];
        y[i] = act(s, code, a, b);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Implicit-GEMM convolution: Y[b, m, p] = act2(act1(sum_k W[m, k] * X(k, n) + bias[m] + R[b, m, p])), n = b * OHW + p.
//
// The input is never copied out (no im2col): ktab[k] = (ci*H*W + dy*W + dx, dy, dx) for k = (ci, ky, kx), so a B tile is
// read straight from X. Weights come transposed, Wt [K, M], so both tile loads are coalesced. BM x BN outputs per
// 256-thread block, TM x TN per thread, BK = 8, double-buffered shared memory.
//
// Every output adds its K terms in the same order (k = 0, 1, ...) whatever the tile, so all tiles give the same bits and
// the fastest can be picked by timing. With splits > 1 (chosen from the shape only), block z sums its K range into
// ws[z, m, n] and vk_igemm_reduce adds the partials in order z = 0, 1, ... and applies the epilogue.
// ---------------------------------------------------------------------------------------------------------------------

struct ConvArgs {
    const float* x; const float* wt; const float* bias; const float* res; float* y; float* ws; const int4* ktab;
    unsigned M, N, K, CHW, H, W, OHW, OW, sh, sw, ph, pw, kc;
    int c1; float a1, b1; int c2; float a2, b2;
    // optional per-k (scale, shift) applied to each input value as it is loaded (a batch norm before the conv,
    // fused; padding stays 0), then relu if pre_relu: exactly what vk_affine computes
    const float2* ss; int pre_relu;
};

// One copy of the activation switch for the epilogues (inlined into 64 unrolled outputs it would bloat the PTX ~20x).
__device__ __noinline__ float act2(float v, int c1, float a1, float b1, int c2, float a2, float b2) {
    return act(act(v, c1, a1, b1), c2, a2, b2);
}

// act2 with the common cheap activations inline (the same values as act(), so the same bits)
__device__ __forceinline__ float act2_fast(float v, int c1, float a1, float b1, int c2, float a2, float b2) {
    if (c2 == 0) {
        if (c1 == 0) return v;
        if (c1 == 1) return fmaxf(v, 0.0f);
        if (c1 == 2) return isnan(v) ? v : fminf(fmaxf(v, 0.0f), 6.0f);
        if (c1 == 9) return v / (1.0f + expf(-v));  // silu, as act()
    }
    return act2(v, c1, a1, b1, c2, a2, b2);
}

__device__ __forceinline__ float epilogue(const ConvArgs& p, float v, unsigned m, unsigned n) {
    unsigned b = n / p.OHW, q = n - b * p.OHW;
    size_t o = ((size_t)b * p.M + m) * p.OHW + q;
    v += p.bias[m];
    if (p.res) v += p.res[o];
    if (p.c1 == 0 && p.c2 == 0) return v;
    if (p.c2 == 0 && p.c1 == 1) return fmaxf(v, 0.0f);  // the common case, inline
    return act2(v, p.c1, p.a1, p.b1, p.c2, p.a2, p.b2);
}

// A predicated load (0 where `ok` is 0): one instruction, never a branch.
__device__ __forceinline__ float ldg_if(const float* p, unsigned ok) {
    float v;
    asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %2, 0;\n mov.f32 %0, 0f00000000;\n @q ld.global.nc.f32 %0, [%1];\n}" : "=f"(v) : "l"(p), "r"(ok));
    return v;
}

// 16 bytes, or zeros where `ok` is 0 (p 16-byte aligned).
__device__ __forceinline__ float4 ldg4_if(const float* p, unsigned ok) {
    float4 v;
    asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %4, 0;\n mov.f32 %0, 0f00000000;\n mov.f32 %1, 0f00000000;\n mov.f32 %2, 0f00000000;\n mov.f32 %3, 0f00000000;\n @q ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%5];\n}"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(ok), "l"(p));
    return v;
}

// Position in the tile of a thread's i-th row (or column): with T = 8, rows t*4 + (0..3) and B/2 + t*4 + (0..3).
template <int B, int T>
__device__ __forceinline__ unsigned row_of(unsigned t, int i) {
    if (T == 8) return (i < 4) ? t * 4 + i : B / 2 + t * 4 + (i - 4);
    return t * T + i;
}

// SPLIT: blockIdx.z is the K split (partials to ws when gridDim.z > 1). Otherwise blockIdx.z picks one GEMM of a batch
// (the caller has offset the pointers) and the whole of K is done here.
// NT threads, (BM/TM) x (BN/TN).
// PRE: the input passes through the per-k affine (+ relu) of p.ss as it is loaded.
// BK: K rows per shared-memory tile (8 or 16). The fold points stay at multiples of 64 of K, so every variant adds
// the same terms in the same order: the same bits.
// ONE: a 1x1 convolution with stride 1 and no padding, the plane size a multiple of 4: B is a plain matrix per image,
// loaded 4 columns at a time (16-byte loads, no offset table). Only the loads differ: the same bits.
// WIN: the GEMM of Winograd position xi = blockIdx.z, reading B = (B^T d B)[xi] straight from the image (p.x): column
// n = (image, 2x2 output tile) with OHW tiles per image and OW per row; row k = channel. Each element is the same
// signed sum of 4 inputs that vk_wino_in forms, in the same order (the same bits), without the V buffer.
template <int BM, int BN, int TM, int TN, bool SPLIT = true, bool FOLD = true, int NT = 256, bool PRE = false, int BK = 8, bool ONE = false,
          bool WIN = false>
__device__ __forceinline__ void conv_igemm(const ConvArgs p) {
    static_assert(NT == (BM / TM) * (BN / TN), "thread count");
    static_assert(64 % BK == 0, "fold points");
    constexpr int RA = NT / BM, LA = BK / RA, RB = NT / BN, LB = BK / RB;
    constexpr int RB4 = NT / (BN / 4), LB4 = BK / RB4;
    static_assert(!ONE || (RB4 <= BK && BK % RB4 == 0), "1x1 load shape");
    static_assert(RA >= 1 && RB >= 1 && BK % RA == 0 && BK % RB == 0, "load shape");
    __shared__ __align__(16) float As[2][BK][BM];
    __shared__ __align__(16) float Bs[2][BK][BN];
    const unsigned tid = threadIdx.x, tx = tid % (BN / TN), ty = tid / (BN / TN);
    const unsigned m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const unsigned k0 = SPLIT ? blockIdx.z * p.kc : 0, kend = SPLIT ? min(p.K, k0 + p.kc) : p.K;
    const bool split = SPLIT && gridDim.z > 1;
    // A: column am of the tile, rows ak + j*RA
    const unsigned am = tid % BM, ak = tid / BM;
    const bool am_ok = m0 + am < p.M;
    // pointers that step BK rows per tile (no address multiplies in the loop); ktab has BK zero entries past K
    const float* wp = p.wt + (size_t)(k0 + ak) * p.M + m0 + am;
    const size_t wstep = (size_t)RA * p.M;
    // B: column bn (one output pixel), rows bk + j*RB
    const unsigned bn = tid % BN, bk = tid / BN, n = n0 + bn;
    const int4* tp = p.ktab + k0 + bk;
    const bool bn_ok = n < p.N;
    int iy0 = 0, ix0 = 0;
    const float* xbase = p.x;
    if (bn_ok) {
        unsigned b = n / p.OHW, q = n - b * p.OHW, oy = q / p.OW, ox = q - oy * p.OW;
        iy0 = (int)(oy * p.sh) - (int)p.ph;
        ix0 = (int)(ox * p.sw) - (int)p.pw;
        xbase = p.x + (size_t)b * p.CHW + (ptrdiff_t)iy0 * (int)p.W + ix0;
    }
    float acc[TM][TN], tot_[FOLD ? TM : 1][FOLD ? TN : 1];
    // the totals the epilogue reads: tot_, or (no fold) acc itself
    float (&tot)[TM][TN] = *reinterpret_cast<float (*)[TM][TN]>(FOLD ? (float*)tot_ : (float*)acc);
#pragma unroll
    for (int i = 0; i < TM; i++)
#pragma unroll
        for (int j = 0; j < TN; j++) acc[i][j] = tot[i][j] = 0.0f;
    // Winograd: the 4 input points of this column's element and their validity (constant over k)
    int wo[4] = {0, 0, 0, 0};
    unsigned wm[4] = {0, 0, 0, 0};
    bool wr_add = false, wc_add = false;
    const float* xw = p.x;
    if (WIN && bn_ok) {
        const unsigned xi = blockIdx.z, u = xi >> 2, v = xi & 3;
        // rows of B^T: e0 = d0 - d2, e1 = d1 + d2, e2 = d2 - d1, e3 = d1 - d3
        const int i1 = u == 0 ? 0 : u == 2 ? 2 : 1, i2 = u == 0 ? 2 : u == 1 ? 2 : u == 2 ? 1 : 3;
        const int j1 = v == 0 ? 0 : v == 2 ? 2 : 1, j2 = v == 0 ? 2 : v == 1 ? 2 : v == 2 ? 1 : 3;
        wr_add = u == 1;
        wc_add = v == 1;
        const unsigned b = n / p.OHW, r = n - b * p.OHW, ty = r / p.OW, tx = r - ty * p.OW;
        const int y0 = 2 * (int)ty - (int)p.ph, x0 = 2 * (int)tx - (int)p.pw;
        const int ys[4] = {y0 + i1, y0 + i2, y0 + i1, y0 + i2}, xs[4] = {x0 + j1, x0 + j1, x0 + j2, x0 + j2};
#pragma unroll
        for (int q = 0; q < 4; q++) {
            wm[q] = (unsigned)ys[q] < p.H && (unsigned)xs[q] < p.W;
            wo[q] = ys[q] * (int)p.W + xs[q];
        }
        xw = p.x + (size_t)b * p.CHW + (size_t)(k0 + bk) * p.H * p.W;
    }
    float la[LA], lb[ONE ? 1 : LB];
    float4 lb4[ONE ? LB4 : 1];
    // 1x1: 4 columns per thread
    const unsigned bn4 = (tid % (BN / 4)) * 4, bk4 = tid / (BN / 4), n4 = n0 + bn4;
    const bool bn4_ok = n4 < p.N;
    const float* xb4 = p.x;
    if (ONE && bn4_ok) {
        unsigned b = n4 / p.OHW, q = n4 - b * p.OHW;
        xb4 = p.x + (size_t)b * p.CHW + (size_t)(k0 + bk4) * p.OHW + q;
    }
    // predicated loads, no branches; a full tile needs no K check
    auto load = [&](unsigned kt) {
        const bool full = kt + BK <= kend;
#pragma unroll
        for (int j = 0; j < LA; j++) {
            unsigned ok = (unsigned)am_ok & (unsigned)(full | (kt + ak + j * RA < kend));
            la[j] = ldg_if(wp + j * wstep, ok);
        }
        if constexpr (WIN) {
            const size_t hw = (size_t)p.H * p.W;
#pragma unroll
            for (int j = 0; j < LB; j++) {
                const unsigned k = kt + bk + j * RB;
                const unsigned ok = (unsigned)bn_ok & (unsigned)(full | (k < kend));
                const float* q0 = xw + (size_t)(j * RB) * hw;
                float d[4];
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    d[q] = ldg_if(q0 + wo[q], ok & wm[q]);
                    if (PRE) {  // as vk_wino_in: the batch norm on real inputs only, padding stays 0
                        const float2 a = __ldg(p.ss + k);
                        float w = fmaf(d[q], a.x, a.y);
                        if (p.pre_relu) w = fmaxf(w, 0.0f);
                        d[q] = (ok & wm[q]) ? w : 0.0f;
                    }
                }
                // e[u][j1], e[u][j2] (rows of B^T d), then the column combination: vk_wino_in's operations
                const float ea = wr_add ? d[0] + d[1] : d[0] - d[1];
                const float eb = wr_add ? d[2] + d[3] : d[2] - d[3];
                lb[j] = wc_add ? ea + eb : ea - eb;
            }
            xw += (size_t)BK * hw;
            wp += (size_t)BK * p.M;
        } else if constexpr (ONE) {
#pragma unroll
            for (int j = 0; j < LB4; j++) {
                const unsigned k = kt + bk4 + j * RB4;
                unsigned ok = (unsigned)bn4_ok & (unsigned)(full | (k < kend));
                float4 v = ldg4_if(xb4 + (size_t)(j * RB4) * p.OHW, ok);
                if (PRE) {
                    const float2 a = __ldg(p.ss + k);
                    float4 w = make_float4(fmaf(v.x, a.x, a.y), fmaf(v.y, a.x, a.y), fmaf(v.z, a.x, a.y), fmaf(v.w, a.x, a.y));
                    if (p.pre_relu) w = make_float4(fmaxf(w.x, 0.0f), fmaxf(w.y, 0.0f), fmaxf(w.z, 0.0f), fmaxf(w.w, 0.0f));
                    v = ok ? w : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
                lb4[j] = v;
            }
            xb4 += (size_t)BK * p.OHW;
            wp += (size_t)BK * p.M;
        } else {
#pragma unroll
        for (int j = 0; j < LB; j++) {
            int4 t = __ldg(tp + j * RB);
            unsigned ok = (unsigned)bn_ok & (unsigned)(full | (kt + bk + j * RB < kend)) & (unsigned)((unsigned)(iy0 + t.y) < p.H) & (unsigned)((unsigned)(ix0 + t.z) < p.W);
            float v = ldg_if(xbase + t.x, ok);
            if (PRE) {
                const float2 a = __ldg(p.ss + kt + bk + j * RB);
                float w = fmaf(v, a.x, a.y);
                if (p.pre_relu) w = fmaxf(w, 0.0f);
                v = ok ? w : 0.0f;
            }
            lb[j] = v;
        }
        wp += (size_t)BK * p.M;
        tp += BK;
        }
    };
    auto store = [&](int buf) {
#pragma unroll
        for (int j = 0; j < LA; j++) As[buf][ak + j * RA][am] = la[j];
        if constexpr (ONE) {
#pragma unroll
            for (int j = 0; j < LB4; j++) *(float4*)&Bs[buf][bk4 + j * RB4][bn4] = lb4[j];
        } else {
#pragma unroll
            for (int j = 0; j < LB; j++) Bs[buf][bk + j * RB][bn] = lb[j];
        }
    };
    load(k0);
    store(0);
    __syncthreads();
    int buf = 0;
    for (unsigned kt = k0; kt < kend; kt += BK) {
        bool more = kt + BK < kend;
        if (more) load(kt + BK);
#pragma unroll
        for (int kk = 0; kk < BK; kk++) {
            float a[TM], b[TN];
            // with 8 per thread, the two groups of 4 sit half a tile apart: conflict-free 16-byte shared loads
#pragma unroll
            for (int i = 0; i < TM; i += 4) *(float4*)&a[i] = *(const float4*)&As[buf][kk][row_of<BM, TM>(ty, i)];
#pragma unroll
            for (int j = 0; j < TN; j += 4) *(float4*)&b[j] = *(const float4*)&Bs[buf][kk][row_of<BN, TN>(tx, j)];
#pragma unroll
            for (int i = 0; i < TM; i++)
#pragma unroll
                for (int j = 0; j < TN; j++) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        if (more) store(buf ^ 1);
        // two-level sum: every 64 of K (fixed positions, the same for every tile shape) the partial joins the total,
        // so rounding error grows with 64 + K/64 terms rather than K
        if (FOLD && ((kt / BK) % (64 / BK) == 64 / BK - 1 || !more)) {
#pragma unroll
            for (int i = 0; i < TM; i++)
#pragma unroll
                for (int j = 0; j < TN; j++) {
                    tot[i][j] += acc[i][j];
                    acc[i][j] = 0.0f;
                }
        }
        __syncthreads();
        buf ^= 1;
    }
    // Each thread's columns come in groups of 4 consecutive outputs; when a group lies in one image and the plane size
    // is a multiple of 4, it is one 16-byte store (and one residual load): coalesced across the warp.
    const bool vec = !split && (p.OHW & 3) == 0;
#pragma unroll
    for (int i = 0; i < TM; i++) {
        unsigned m = m0 + row_of<BM, TM>(ty, i);
        if (m >= p.M) continue;
        const float bias = p.bias[m];
#pragma unroll
        for (int j = 0; j < TN; j += 4) {
            unsigned nn = n0 + row_of<BN, TN>(tx, j);
            if (vec && nn + 3 < p.N) {
                unsigned b = nn / p.OHW, q = nn - b * p.OHW;  // q % 4 == 0, so q + 3 is in the same image
                size_t o = ((size_t)b * p.M + m) * p.OHW + q;
                float4 v = make_float4(tot[i][j] + bias, tot[i][j + 1] + bias, tot[i][j + 2] + bias, tot[i][j + 3] + bias);
                if (p.res) {
                    float4 r = __ldg((const float4*)(p.res + o));
                    v.x += r.x; v.y += r.y; v.z += r.z; v.w += r.w;
                }
                if (p.c1 | p.c2) {
                    v.x = act2(v.x, p.c1, p.a1, p.b1, p.c2, p.a2, p.b2);
                    v.y = act2(v.y, p.c1, p.a1, p.b1, p.c2, p.a2, p.b2);
                    v.z = act2(v.z, p.c1, p.a1, p.b1, p.c2, p.a2, p.b2);
                    v.w = act2(v.w, p.c1, p.a1, p.b1, p.c2, p.a2, p.b2);
                }
                *(float4*)(p.y + o) = v;
                continue;
            }
#pragma unroll
            for (int jj = j; jj < j + 4 && jj < TN; jj++) {
                unsigned n2 = n0 + row_of<BN, TN>(tx, jj);
                if (n2 >= p.N) continue;
                if (split) p.ws[((size_t)blockIdx.z * p.M + m) * p.N + n2] = tot[i][jj];
                else {
                    unsigned b = n2 / p.OHW, q = n2 - b * p.OHW;
                    p.y[((size_t)b * p.M + m) * p.OHW + q] = epilogue(p, tot[i][jj], m, n2);
                }
            }
        }
    }
}

// Plain scalar parameters (a struct parameter would need PTX ISA 8.3 with nvcc 12.4; ISA 6.0 is the target).
#define CONV_PARAMS const float* x, const float* wt, const float* bias, const float* res, float* y, float* ws, const int4* ktab, \
    unsigned M, unsigned N, unsigned K, unsigned CHW, unsigned H, unsigned W, unsigned OHW, unsigned OW, unsigned sh, unsigned sw, \
    unsigned ph, unsigned pw, unsigned kc, int c1, float a1, float b1, int c2, float a2, float b2, const float2* ss, int pre_relu
#define CONV_ARGS ConvArgs{x, wt, bias, res, y, ws, ktab, M, N, K, CHW, H, W, OHW, OW, sh, sw, ph, pw, kc, c1, a1, b1, c2, a2, b2, ss, pre_relu}

extern "C" __global__ void __launch_bounds__(256) vk_igemm_128x128(CONV_PARAMS) { conv_igemm<128, 128, 8, 8>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemm_64x128(CONV_PARAMS) { conv_igemm<64, 128, 4, 8>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemm_128x64(CONV_PARAMS) { conv_igemm<128, 64, 8, 4>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemm_64x64(CONV_PARAMS) { conv_igemm<64, 64, 4, 4>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemm_32x256(CONV_PARAMS) { conv_igemm<32, 256, 4, 8>(CONV_ARGS); }
// 16 rows of K per tile
extern "C" __global__ void __launch_bounds__(256) vk_igemm_64x128k16(CONV_PARAMS) { conv_igemm<64, 128, 4, 8, true, true, 256, false, 16>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemm_128x64k16(CONV_PARAMS) { conv_igemm<128, 64, 8, 4, true, true, 256, false, 16>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemm_64x64k16(CONV_PARAMS) { conv_igemm<64, 64, 4, 4, true, true, 256, false, 16>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemm_32x256k16(CONV_PARAMS) { conv_igemm<32, 256, 4, 8, true, true, 256, false, 16>(CONV_ARGS); }
// 1x1, stride 1, no padding, plane % 4 == 0 (where a tile cannot load 4 columns per thread: the general kernel)
extern "C" __global__ void __launch_bounds__(256) vk_igemmo_128x128(CONV_PARAMS) { conv_igemm<128, 128, 8, 8, true, true, 256, false, 8, true>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemmo_64x128(CONV_PARAMS) { conv_igemm<64, 128, 4, 8, true, true, 256, false, 8, true>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemmo_128x64(CONV_PARAMS) { conv_igemm<128, 64, 8, 4, true, true, 256, false, 8, false>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemmo_64x64(CONV_PARAMS) { conv_igemm<64, 64, 4, 4, true, true, 256, false, 8, false>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemmo_32x256(CONV_PARAMS) { conv_igemm<32, 256, 4, 8, true, true, 256, false, 8, true>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemmo_64x128k16(CONV_PARAMS) { conv_igemm<64, 128, 4, 8, true, true, 256, false, 16, true>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemmo_128x64k16(CONV_PARAMS) { conv_igemm<128, 64, 8, 4, true, true, 256, false, 16, true>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemmo_64x64k16(CONV_PARAMS) { conv_igemm<64, 64, 4, 4, true, true, 256, false, 16, true>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemmo_32x256k16(CONV_PARAMS) { conv_igemm<32, 256, 4, 8, true, true, 256, false, 16, true>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemmpo_128x128(CONV_PARAMS) { conv_igemm<128, 128, 8, 8, true, true, 256, true, 8, true>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemm1o_128x128(CONV_PARAMS) { conv_igemm<128, 128, 8, 8, true, false, 256, false, 8, true>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemmpo_64x128(CONV_PARAMS) { conv_igemm<64, 128, 4, 8, true, true, 256, true, 8, true>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemm1o_64x128(CONV_PARAMS) { conv_igemm<64, 128, 4, 8, true, false, 256, false, 8, true>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemmpo_128x64(CONV_PARAMS) { conv_igemm<128, 64, 8, 4, true, true, 256, true, 8, false>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemm1o_128x64(CONV_PARAMS) { conv_igemm<128, 64, 8, 4, true, false, 256, false, 8, false>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemmpo_64x64(CONV_PARAMS) { conv_igemm<64, 64, 4, 4, true, true, 256, true, 8, false>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemm1o_64x64(CONV_PARAMS) { conv_igemm<64, 64, 4, 4, true, false, 256, false, 8, false>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemmpo_32x256(CONV_PARAMS) { conv_igemm<32, 256, 4, 8, true, true, 256, true, 8, true>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemm1o_32x256(CONV_PARAMS) { conv_igemm<32, 256, 4, 8, true, false, 256, false, 8, true>(CONV_ARGS); }
// with a batch norm (+ relu) fused into the input loads
extern "C" __global__ void __launch_bounds__(256) vk_igemmp_128x128(CONV_PARAMS) { conv_igemm<128, 128, 8, 8, true, true, 256, true>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemmp_64x128(CONV_PARAMS) { conv_igemm<64, 128, 4, 8, true, true, 256, true>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemmp_128x64(CONV_PARAMS) { conv_igemm<128, 64, 8, 4, true, true, 256, true>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemmp_64x64(CONV_PARAMS) { conv_igemm<64, 64, 4, 4, true, true, 256, true>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemmp_32x256(CONV_PARAMS) { conv_igemm<32, 256, 4, 8, true, true, 256, true>(CONV_ARGS); }
// single-level sums: for K <= 64, where they equal the two-level ones bit for bit
extern "C" __global__ void __launch_bounds__(256) vk_igemm1_128x128(CONV_PARAMS) { conv_igemm<128, 128, 8, 8, true, false>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemm1_64x128(CONV_PARAMS) { conv_igemm<64, 128, 4, 8, true, false>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemm1_128x64(CONV_PARAMS) { conv_igemm<128, 64, 8, 4, true, false>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemm1_64x64(CONV_PARAMS) { conv_igemm<64, 64, 4, 4, true, false>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemm1_32x256(CONV_PARAMS) { conv_igemm<32, 256, 4, 8, true, false>(CONV_ARGS); }

// A batch of GEMMs, one per blockIdx.z: x, wt and y advance by xbs, wbs and ybs elements per GEMM (Winograd).
#define BATCHED(BM, BN, TM, TN) { ConvArgs q = CONV_ARGS; const size_t z = blockIdx.z; \
    q.x += z * xbs; q.wt += z * wbs; q.y += z * ybs; conv_igemm<BM, BN, TM, TN, false>(q); }
extern "C" __global__ void __launch_bounds__(256) vk_bgemm_128x128(CONV_PARAMS, unsigned xbs, unsigned wbs, unsigned ybs) BATCHED(128, 128, 8, 8)
extern "C" __global__ void __launch_bounds__(256) vk_bgemm_64x128(CONV_PARAMS, unsigned xbs, unsigned wbs, unsigned ybs) BATCHED(64, 128, 4, 8)
extern "C" __global__ void __launch_bounds__(256) vk_bgemm_128x64(CONV_PARAMS, unsigned xbs, unsigned wbs, unsigned ybs) BATCHED(128, 64, 8, 4)
extern "C" __global__ void __launch_bounds__(256) vk_bgemm_64x64(CONV_PARAMS, unsigned xbs, unsigned wbs, unsigned ybs) BATCHED(64, 64, 4, 4)
extern "C" __global__ void __launch_bounds__(256) vk_bgemm_32x256(CONV_PARAMS, unsigned xbs, unsigned wbs, unsigned ybs) BATCHED(32, 256, 4, 8)
// single-level, for K <= 64 (the same bits as the two-level ones there)
#define BATCHED1(BM, BN, TM, TN) { ConvArgs q = CONV_ARGS; const size_t z = blockIdx.z; \
    q.x += z * xbs; q.wt += z * wbs; q.y += z * ybs; conv_igemm<BM, BN, TM, TN, false, false>(q); }
extern "C" __global__ void __launch_bounds__(256) vk_bgemm1_128x128(CONV_PARAMS, unsigned xbs, unsigned wbs, unsigned ybs) BATCHED1(128, 128, 8, 8)
extern "C" __global__ void __launch_bounds__(256) vk_bgemm1_64x128(CONV_PARAMS, unsigned xbs, unsigned wbs, unsigned ybs) BATCHED1(64, 128, 4, 8)
extern "C" __global__ void __launch_bounds__(256) vk_bgemm1_128x64(CONV_PARAMS, unsigned xbs, unsigned wbs, unsigned ybs) BATCHED1(128, 64, 8, 4)
extern "C" __global__ void __launch_bounds__(256) vk_bgemm1_64x64(CONV_PARAMS, unsigned xbs, unsigned wbs, unsigned ybs) BATCHED1(64, 64, 4, 4)
extern "C" __global__ void __launch_bounds__(256) vk_bgemm1_32x256(CONV_PARAMS, unsigned xbs, unsigned wbs, unsigned ybs) BATCHED1(32, 256, 4, 8)


// Winograd GEMMs with the input transform fused (x not offset per GEMM: xbs is 0)
extern "C" __global__ void __launch_bounds__(256) vk_wgemm_128x128(CONV_PARAMS, unsigned xbs, unsigned wbs, unsigned ybs) { ConvArgs q = CONV_ARGS; const size_t z = blockIdx.z; q.wt += z * wbs; q.y += z * ybs; conv_igemm<128, 128, 8, 8, false, true, 256, false, 8, false, true>(q); }
extern "C" __global__ void __launch_bounds__(256) vk_wgemm1_128x128(CONV_PARAMS, unsigned xbs, unsigned wbs, unsigned ybs) { ConvArgs q = CONV_ARGS; const size_t z = blockIdx.z; q.wt += z * wbs; q.y += z * ybs; conv_igemm<128, 128, 8, 8, false, false, 256, false, 8, false, true>(q); }
extern "C" __global__ void __launch_bounds__(256) vk_wgemmp_128x128(CONV_PARAMS, unsigned xbs, unsigned wbs, unsigned ybs) { ConvArgs q = CONV_ARGS; const size_t z = blockIdx.z; q.wt += z * wbs; q.y += z * ybs; conv_igemm<128, 128, 8, 8, false, true, 256, true, 8, false, true>(q); }
extern "C" __global__ void __launch_bounds__(256) vk_wgemm_64x128(CONV_PARAMS, unsigned xbs, unsigned wbs, unsigned ybs) { ConvArgs q = CONV_ARGS; const size_t z = blockIdx.z; q.wt += z * wbs; q.y += z * ybs; conv_igemm<64, 128, 4, 8, false, true, 256, false, 8, false, true>(q); }
extern "C" __global__ void __launch_bounds__(256) vk_wgemm1_64x128(CONV_PARAMS, unsigned xbs, unsigned wbs, unsigned ybs) { ConvArgs q = CONV_ARGS; const size_t z = blockIdx.z; q.wt += z * wbs; q.y += z * ybs; conv_igemm<64, 128, 4, 8, false, false, 256, false, 8, false, true>(q); }
extern "C" __global__ void __launch_bounds__(256) vk_wgemmp_64x128(CONV_PARAMS, unsigned xbs, unsigned wbs, unsigned ybs) { ConvArgs q = CONV_ARGS; const size_t z = blockIdx.z; q.wt += z * wbs; q.y += z * ybs; conv_igemm<64, 128, 4, 8, false, true, 256, true, 8, false, true>(q); }
extern "C" __global__ void __launch_bounds__(256) vk_wgemm_128x64(CONV_PARAMS, unsigned xbs, unsigned wbs, unsigned ybs) { ConvArgs q = CONV_ARGS; const size_t z = blockIdx.z; q.wt += z * wbs; q.y += z * ybs; conv_igemm<128, 64, 8, 4, false, true, 256, false, 8, false, true>(q); }
extern "C" __global__ void __launch_bounds__(256) vk_wgemm1_128x64(CONV_PARAMS, unsigned xbs, unsigned wbs, unsigned ybs) { ConvArgs q = CONV_ARGS; const size_t z = blockIdx.z; q.wt += z * wbs; q.y += z * ybs; conv_igemm<128, 64, 8, 4, false, false, 256, false, 8, false, true>(q); }
extern "C" __global__ void __launch_bounds__(256) vk_wgemmp_128x64(CONV_PARAMS, unsigned xbs, unsigned wbs, unsigned ybs) { ConvArgs q = CONV_ARGS; const size_t z = blockIdx.z; q.wt += z * wbs; q.y += z * ybs; conv_igemm<128, 64, 8, 4, false, true, 256, true, 8, false, true>(q); }
extern "C" __global__ void __launch_bounds__(256) vk_wgemm_64x64(CONV_PARAMS, unsigned xbs, unsigned wbs, unsigned ybs) { ConvArgs q = CONV_ARGS; const size_t z = blockIdx.z; q.wt += z * wbs; q.y += z * ybs; conv_igemm<64, 64, 4, 4, false, true, 256, false, 8, false, true>(q); }
extern "C" __global__ void __launch_bounds__(256) vk_wgemm1_64x64(CONV_PARAMS, unsigned xbs, unsigned wbs, unsigned ybs) { ConvArgs q = CONV_ARGS; const size_t z = blockIdx.z; q.wt += z * wbs; q.y += z * ybs; conv_igemm<64, 64, 4, 4, false, false, 256, false, 8, false, true>(q); }
extern "C" __global__ void __launch_bounds__(256) vk_wgemmp_64x64(CONV_PARAMS, unsigned xbs, unsigned wbs, unsigned ybs) { ConvArgs q = CONV_ARGS; const size_t z = blockIdx.z; q.wt += z * wbs; q.y += z * ybs; conv_igemm<64, 64, 4, 4, false, true, 256, true, 8, false, true>(q); }
extern "C" __global__ void __launch_bounds__(256) vk_wgemm_32x256(CONV_PARAMS, unsigned xbs, unsigned wbs, unsigned ybs) { ConvArgs q = CONV_ARGS; const size_t z = blockIdx.z; q.wt += z * wbs; q.y += z * ybs; conv_igemm<32, 256, 4, 8, false, true, 256, false, 8, false, true>(q); }
extern "C" __global__ void __launch_bounds__(256) vk_wgemm1_32x256(CONV_PARAMS, unsigned xbs, unsigned wbs, unsigned ybs) { ConvArgs q = CONV_ARGS; const size_t z = blockIdx.z; q.wt += z * wbs; q.y += z * ybs; conv_igemm<32, 256, 4, 8, false, false, 256, false, 8, false, true>(q); }
extern "C" __global__ void __launch_bounds__(256) vk_wgemmp_32x256(CONV_PARAMS, unsigned xbs, unsigned wbs, unsigned ybs) { ConvArgs q = CONV_ARGS; const size_t z = blockIdx.z; q.wt += z * wbs; q.y += z * ybs; conv_igemm<32, 256, 4, 8, false, true, 256, true, 8, false, true>(q); }

// ---------------------------------------------------------------------------------------------------------------------
// Winograd F(2x2, 3x3) for 3x3 stride-1 convolutions: V = B^T d B per 4x4 input tile, M = U V (16 GEMMs over channels,
// U = G g G^T computed in f64 on the host), Y = A^T M A per 2x2 output tile. Fixed order everywhere.
// V and M are [16][rows][T], T = n * th * tw tiles.
// ---------------------------------------------------------------------------------------------------------------------
extern "C" __global__ void vk_wino_in(const float* __restrict__ x, float* __restrict__ V, unsigned C, unsigned H, unsigned W,
                                      unsigned th, unsigned tw, unsigned T, unsigned ph, unsigned pw, unsigned total,
                                      const float* __restrict__ pre_scale, const float* __restrict__ pre_shift, int pre_relu) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        const unsigned c = i / T, t = i - c * T;
        const unsigned b = t / (th * tw), r = t - b * th * tw, ty = r / tw, tx = r - ty * tw;
        const int y0 = (int)(2 * ty) - (int)ph, x0 = (int)(2 * tx) - (int)pw;
        const float* xp = x + ((size_t)b * C + c) * H * W;
        float d[4][4];
        const float sc = pre_scale ? __ldg(pre_scale + c) : 1.0f, sf = pre_scale ? __ldg(pre_shift + c) : 0.0f;
#pragma unroll
        for (int u = 0; u < 4; u++)
#pragma unroll
            for (int v = 0; v < 4; v++) {
                const int yy = y0 + u, xx = x0 + v;
                float val = 0.0f;
                if ((unsigned)yy < H && (unsigned)xx < W) {
                    val = __ldg(xp + yy * (int)W + xx);
                    if (pre_scale) {  // a fused batch norm (+ relu) before the conv, as vk_affine computes it
                        val = fmaf(val, sc, sf);
                        if (pre_relu) val = fmaxf(val, 0.0f);
                    }
                }
                d[u][v] = val;
            }
        float e[4][4];  // B^T d
#pragma unroll
        for (int v = 0; v < 4; v++) {
            e[0][v] = d[0][v] - d[2][v];
            e[1][v] = d[1][v] + d[2][v];
            e[2][v] = d[2][v] - d[1][v];
            e[3][v] = d[1][v] - d[3][v];
        }
        const size_t s = (size_t)C * T;
        float* vp = V + (size_t)c * T + t;
#pragma unroll
        for (int u = 0; u < 4; u++) {  // (B^T d) B
            vp[(u * 4 + 0) * s] = e[u][0] - e[u][2];
            vp[(u * 4 + 1) * s] = e[u][1] + e[u][2];
            vp[(u * 4 + 2) * s] = e[u][2] - e[u][1];
            vp[(u * 4 + 3) * s] = e[u][1] - e[u][3];
        }
    }
}

// Mb is [16][M][T], or with bmajor [16][n][M][th*tw] (as the fused GEMMs write it)
extern "C" __global__ void vk_wino_out(const float* __restrict__ Mb, const float* __restrict__ bias, const float* __restrict__ res, float* y,
                                       unsigned M, unsigned T, unsigned th, unsigned tw, unsigned OH, unsigned OW, unsigned total,
                                       int c1, float a1, float b1, int c2, float a2, float b2, int bmajor) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        const unsigned m = i / T, t = i - m * T;
        const unsigned b = t / (th * tw), r = t - b * th * tw, ty = r / tw, tx = r - ty * tw;
        const size_t s = (size_t)M * T;
        const float* mp = bmajor ? Mb + ((size_t)b * M + m) * (th * tw) + r : Mb + (size_t)m * T + t;
        float q[4][4];
#pragma unroll
        for (int u = 0; u < 16; u++) q[u / 4][u % 4] = __ldg(mp + u * s);
        float a[2][4];  // A^T q
#pragma unroll
        for (int v = 0; v < 4; v++) {
            a[0][v] = q[0][v] + q[1][v] + q[2][v];
            a[1][v] = q[1][v] - q[2][v] - q[3][v];
        }
        const float bb = bias[m];
#pragma unroll
        for (int u = 0; u < 2; u++) {
            const float o2[2] = {a[u][0] + a[u][1] + a[u][2], a[u][1] - a[u][2] - a[u][3]};
            const unsigned oy = 2 * ty + u;
#pragma unroll
            for (int v = 0; v < 2; v++) {
                const unsigned ox = 2 * tx + v;
                if (oy < OH && ox < OW) {
                    const size_t o = (((size_t)b * M + m) * OH + oy) * OW + ox;
                    float val = o2[v] + bb;
                    if (res) val += res[o];
                    y[o] = act2_fast(val, c1, a1, b1, c2, a2, b2);
                }
            }
        }
    }
}

extern "C" __global__ void vk_igemm_reduce(CONV_PARAMS, unsigned splits) {
    const ConvArgs p = CONV_ARGS;
    unsigned total = p.M * p.N;
    for (unsigned e = blockIdx.x * blockDim.x + threadIdx.x; e < total; e += gridDim.x * blockDim.x) {
        unsigned m = e / p.N, n = e - m * p.N;
        float s = 0.0f;
        for (unsigned z = 0; z < splits; z++) s += p.ws[((size_t)z * p.M + m) * p.N + n];
        unsigned b = n / p.OHW, q = n - b * p.OHW;
        p.y[((size_t)b * p.M + m) * p.OHW + q] = epilogue(p, s, m, n);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Depthwise convolution (groups == channels, one filter per channel): one block per (16x16 output tile, channel, image),
// the input tile with its halo staged in shared memory once, the kh*kw weights in registers. y = act2(conv + bias + res).
// Each output adds its kh*kw terms in the order ky, kx (as vk_gconv does), so it gives the same bits as vk_gconv.
// ---------------------------------------------------------------------------------------------------------------------
#define DW_T 32
// 32 x 32 outputs per block of 256 threads (32 lanes x 8 warps): each thread computes a column of 4 consecutive
// outputs, reading each input row it needs from shared memory once. KH, KW, S > 0: fixed filter size and stride
// (unrolled, weights in registers); 0: any. Each output adds its terms in the order ky, kx, as vk_gconv does.
template <int KH, int KW, int S>
__device__ __forceinline__ void dwconv(const float* __restrict__ x, const float* __restrict__ wt, const float* __restrict__ bias,
        const float* __restrict__ res, float* y, unsigned C, unsigned H, unsigned W, unsigned OH, unsigned OW, unsigned kh_, unsigned kw_,
        unsigned sh_, unsigned sw_, unsigned ph, unsigned pw, unsigned dh, unsigned dw, unsigned tiles_x,
        int c1, float a1, float b1, int c2, float a2, float b2) {
    extern __shared__ float tile[];
    const unsigned kh = KH ? KH : kh_, kw = KW ? KW : kw_, sh = S ? S : sh_, sw = S ? S : sw_;
    const unsigned c = blockIdx.y, nb = blockIdx.z;
    const unsigned ty0 = (blockIdx.x / tiles_x) * DW_T, tx0 = (blockIdx.x % tiles_x) * DW_T;
    const unsigned TH = (DW_T - 1) * sh + (kh - 1) * dh + 1, TW = (DW_T - 1) * sw + (kw - 1) * dw + 1;
    const int iy0 = (int)(ty0 * sh) - (int)ph, ix0 = (int)(tx0 * sw) - (int)pw;
    const float* xp = x + ((size_t)nb * C + c) * H * W;
    const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    // 4 rows x 3 column groups of loads in flight per thread before any store (TW <= 96)
    for (unsigned r0 = warp; r0 < TH; r0 += 32) {
        float v[4][3];
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const unsigned r = r0 + 8 * u;
            const int iy = iy0 + (int)r;
            const bool rok = r < TH && (unsigned)iy < H;
#pragma unroll
            for (int g = 0; g < 3; g++) {
                const unsigned q = lane + 32 * g;
                const int ix = ix0 + (int)q;
                v[u][g] = ldg_if(xp + iy * (int)W + ix, (unsigned)(rok && q < TW && (unsigned)ix < W));
            }
        }
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const unsigned r = r0 + 8 * u;
#pragma unroll
            for (int g = 0; g < 3; g++) {
                const unsigned q = lane + 32 * g;
                if (r < TH && q < TW) tile[r * TW + q] = v[u][g];
            }
        }
    }
    const float* wp = wt + (size_t)c * kh * kw;
    float wr[KH ? KH * KW : 1];
    if (KH) {
#pragma unroll
        for (int k = 0; k < KH * KW; k++) wr[k] = __ldg(wp + k);
    }
    const float b = __ldg(bias + c);
    __syncthreads();
    const unsigned ox = tx0 + lane, ly = warp * 4;
    if (ox >= OW || ty0 + ly >= OH) return;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (KH && S) {
        // input rows ly*S .. ly*S + 3*S + (KH-1)*dh; each read once, added to every output it feeds, in ky order
        const float* tp = tile + ly * S * TW + lane * S;
#pragma unroll
        for (int ky = 0; ky < KH; ky++) {
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float* rp = tp + (j * S + ky * dh) * TW;
#pragma unroll
                for (int kx = 0; kx < KW; kx++) acc[j] = fmaf(rp[kx * dw], wr[ky * KW + kx], acc[j]);
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float* tp = tile + (ly + j) * sh * TW + lane * sw;
            for (unsigned ky = 0; ky < kh; ky++)
                for (unsigned kx = 0; kx < kw; kx++) acc[j] = fmaf(tp[ky * dh * TW + kx * dw], __ldg(wp + ky * kw + kx), acc[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const unsigned oy = ty0 + ly + j;
        if (oy >= OH) break;
        // the same epilogue order as vk_gconv: + bias, + residual, act
        size_t o = (((size_t)nb * C + c) * OH + oy) * OW + ox;
        float s = acc[j] + b;
        if (res) s += res[o];
        y[o] = act2_fast(s, c1, a1, b1, c2, a2, b2);
    }
}

#define DW_PARAMS const float* __restrict__ x, const float* __restrict__ wt, const float* __restrict__ bias, const float* __restrict__ res, float* y, \
    unsigned C, unsigned H, unsigned W, unsigned OH, unsigned OW, unsigned kh, unsigned kw, unsigned sh, unsigned sw, unsigned ph, unsigned pw, \
    unsigned dh, unsigned dw, unsigned tiles_x, int c1, float a1, float b1, int c2, float a2, float b2
#define DW_ARGS x, wt, bias, res, y, C, H, W, OH, OW, kh, kw, sh, sw, ph, pw, dh, dw, tiles_x, c1, a1, b1, c2, a2, b2
extern "C" __global__ void __launch_bounds__(256) vk_dwconv(DW_PARAMS) { dwconv<0, 0, 0>(DW_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_dwconv3s1(DW_PARAMS) { dwconv<3, 3, 1>(DW_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_dwconv3s2(DW_PARAMS) { dwconv<3, 3, 2>(DW_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_dwconv5s1(DW_PARAMS) { dwconv<5, 5, 1>(DW_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_dwconv5s2(DW_PARAMS) { dwconv<5, 5, 2>(DW_ARGS); }

// ---------------------------------------------------------------------------------------------------------------------
// Grouped convolution with few channels per group (<= 16 out): one block per (16x16 output tile, group, image); the
// group's input tile (with halo) and weights staged in shared memory; each thread computes all of the group's outputs
// at its pixel, reading each input once. Each output adds its terms in vk_gconv's order (ci, ky, kx; padding adds
// 0 * w, which leaves the sum as it is for finite weights).
// ---------------------------------------------------------------------------------------------------------------------
// COG outputs per group (4, 8 or 16), 3x3 filters: unrolled; weights staged as [ci][ky][kx][co] for 16-byte loads.
template <int COG>
__device__ __forceinline__ void gconv_t(const float* __restrict__ x, const float* __restrict__ wt, const float* __restrict__ bias,
        const float* __restrict__ res, float* y, unsigned cin, unsigned H, unsigned W, unsigned cout, unsigned OH, unsigned OW,
        unsigned cig, unsigned sh, unsigned sw, unsigned ph, unsigned pw, unsigned dh, unsigned dw,
        unsigned tiles_x, int c1, float a1, float b1, int c2, float a2, float b2) {
    extern __shared__ __align__(16) float smem[];
    constexpr int KH = 3, KW = 3, KK = 9;
    const unsigned g = blockIdx.y, nb = blockIdx.z;
    const unsigned ty0 = (blockIdx.x / tiles_x) * 16, tx0 = (blockIdx.x % tiles_x) * 16;
    const unsigned TH = 15 * sh + (KH - 1) * dh + 1, TW = 15 * sw + (KW - 1) * dw + 1, TP = TH * TW;
    const int iy0 = (int)(ty0 * sh) - (int)ph, ix0 = (int)(tx0 * sw) - (int)pw;
    float* ws = smem;                       // [ci][k][COG], 16-byte aligned
    float* tile = smem + cig * KK * COG;    // [ci][TH][TW]
    const unsigned nw = COG * cig * KK;
    for (unsigned e = threadIdx.x; e < nw; e += 256) {
        const unsigned co = e % COG, r = e / COG;  // r = ci * KK + k
        const unsigned ci = r / KK, k = r - ci * KK;
        ws[e] = __ldg(wt + (size_t)g * nw + (co * cig + ci) * KK + k);
    }
    const float* xp = x + ((size_t)nb * cin + g * cig) * H * W;
    // 8 loads in flight per thread before the stores
    for (unsigned e0 = threadIdx.x; e0 < cig * TP; e0 += 256 * 8) {
        float v[8];
#pragma unroll
        for (int u = 0; u < 8; u++) {
            const unsigned e = e0 + u * 256;
            const unsigned ci = e / TP, r = e - ci * TP, ry = r / TW, rx = r - ry * TW;
            const int iy = iy0 + (int)ry, ix = ix0 + (int)rx;
            const unsigned ok = e < cig * TP && (unsigned)iy < H && (unsigned)ix < W;
            v[u] = ldg_if(xp + (size_t)ci * H * W + iy * (int)W + ix, ok);
        }
#pragma unroll
        for (int u = 0; u < 8; u++)
            if (e0 + u * 256 < cig * TP) tile[e0 + u * 256] = v[u];
    }
    __syncthreads();
    const unsigned lx = threadIdx.x % 16, ly = threadIdx.x / 16, oy = ty0 + ly, ox = tx0 + lx;
    if (oy >= OH || ox >= OW) return;
    // the two-level sum of the GEMM kernels: the partial joins the total after every 64 terms (k = ci * 9 + tap) and
    // at the end, so a dense conv here gives the same bits as vk_igemm*
    float acc[COG], tot[COG];
#pragma unroll
    for (int co = 0; co < COG; co++) acc[co] = tot[co] = 0.0f;
    const unsigned rs = dh * TW;
    const float* tp = tile + ly * sh * TW + lx * sw;
    const float4* wp = (const float4*)ws;
    unsigned k = 0;
    for (unsigned ci = 0; ci < cig; ci++, tp += TP, wp += KK * COG / 4) {
#pragma unroll
        for (int ky = 0; ky < KH; ky++)
#pragma unroll
            for (int kx = 0; kx < KW; kx++) {
                const float v = tp[ky * rs + kx * dw];
#pragma unroll
                for (int q = 0; q < COG / 4; q++) {
                    const float4 w4 = wp[(ky * KW + kx) * (COG / 4) + q];
                    acc[4 * q + 0] = fmaf(v, w4.x, acc[4 * q + 0]);
                    acc[4 * q + 1] = fmaf(v, w4.y, acc[4 * q + 1]);
                    acc[4 * q + 2] = fmaf(v, w4.z, acc[4 * q + 2]);
                    acc[4 * q + 3] = fmaf(v, w4.w, acc[4 * q + 3]);
                }
                if (++k % 64 == 0) {
#pragma unroll
                    for (int co = 0; co < COG; co++) {
                        tot[co] += acc[co];
                        acc[co] = 0.0f;
                    }
                }
            }
    }
    if (k % 64 != 0) {
#pragma unroll
        for (int co = 0; co < COG; co++) tot[co] += acc[co];
    }
#pragma unroll
    for (int co = 0; co < COG; co++) {
        const unsigned c = g * COG + co;
        const size_t o = (((size_t)nb * cout + c) * OH + oy) * OW + ox;
        float s = tot[co] + bias[c];
        if (res) s += res[o];
        y[o] = act2_fast(s, c1, a1, b1, c2, a2, b2);
    }
}

#define GCONV_PARAMS const float* __restrict__ x, const float* __restrict__ wt, const float* __restrict__ bias, const float* __restrict__ res, \
    float* y, unsigned cin, unsigned H, unsigned W, unsigned cout, unsigned OH, unsigned OW, unsigned cig, unsigned sh, unsigned sw, \
    unsigned ph, unsigned pw, unsigned dh, unsigned dw, unsigned tiles_x, int c1, float a1, float b1, int c2, float a2, float b2
#define GCONV_ARGS x, wt, bias, res, y, cin, H, W, cout, OH, OW, cig, sh, sw, ph, pw, dh, dw, tiles_x, c1, a1, b1, c2, a2, b2
extern "C" __global__ void __launch_bounds__(256) vk_gconv3_4(GCONV_PARAMS) { gconv_t<4>(GCONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_gconv3_8(GCONV_PARAMS) { gconv_t<8>(GCONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_gconv3_16(GCONV_PARAMS) { gconv_t<16>(GCONV_ARGS); }

// ---------------------------------------------------------------------------------------------------------------------
// Data movement: a slice of one axis ([outer][n] -> [outer][m], from offset `off`), and a permutation of up to 6 dims.
// ---------------------------------------------------------------------------------------------------------------------
extern "C" __global__ void vk_slice(const float* __restrict__ x, float* __restrict__ y, unsigned total, unsigned n, unsigned m, unsigned off) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        const unsigned o = i / m, r = i - o * m;
        y[i] = __ldg(x + (size_t)o * n + off + r);
    }
}

// y in row-major order of dims d0..d5 (unused leading dims 1); element (i0..i5) reads x[sum i_k * s_k]
extern "C" __global__ void vk_permute(const float* __restrict__ x, float* __restrict__ y, unsigned total,
                                      unsigned d1, unsigned d2, unsigned d3, unsigned d4, unsigned d5,
                                      unsigned s0, unsigned s1, unsigned s2, unsigned s3, unsigned s4, unsigned s5) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        unsigned r = i;
        const unsigned i5 = r % d5; r /= d5;
        const unsigned i4 = r % d4; r /= d4;
        const unsigned i3 = r % d3; r /= d3;
        const unsigned i2 = r % d2; r /= d2;
        const unsigned i1 = r % d1; r /= d1;
        y[i] = __ldg(x + (size_t)r * s0 + (size_t)i1 * s1 + (size_t)i2 * s2 + (size_t)i3 * s3 + (size_t)i4 * s4 + (size_t)i5 * s5);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 16-byte versions of the data-movement kernels (sizes and offsets in float4 units; the caller checks divisibility).
// ---------------------------------------------------------------------------------------------------------------------
extern "C" __global__ void vk_concat_part4(const float4* __restrict__ x, float4* y, unsigned n4, unsigned inner_x4, unsigned inner_y4, unsigned off4) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
        const unsigned o = i / inner_x4, j = i - o * inner_x4;
        y[(size_t)o * inner_y4 + off4 + j] = __ldg(x + i);
    }
}

extern "C" __global__ void vk_slice4(const float4* __restrict__ x, float4* __restrict__ y, unsigned total4, unsigned n4, unsigned m4, unsigned off4) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < total4; i += gridDim.x * blockDim.x) {
        const unsigned o = i / m4, r = i - o * m4;
        y[i] = __ldg(x + (size_t)o * n4 + off4 + r);
    }
}

// a op b, same shape
extern "C" __global__ void vk_binary_same4(const float4* __restrict__ a, const float4* __restrict__ b, float4* y, int op, unsigned n4) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
        const float4 p = __ldg(a + i), q = __ldg(b + i);
        y[i] = make_float4(binop(p.x, q.x, op), binop(p.y, q.y, op), binop(p.z, q.z, op), binop(p.w, q.w, op));
    }
}

// nearest upsampling, 4 outputs of a row per thread (ow % 4 == 0)
extern "C" __global__ void vk_upsample4(const float* __restrict__ x, float4* y, unsigned n4, unsigned h, unsigned w, unsigned fh, unsigned fw) {
    const unsigned oh = h * fh, ow4 = w * fw / 4;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
        const unsigned ox = (i % ow4) * 4, r = i / ow4, oy = r % oh, p = r / oh;
        const float* row = x + ((size_t)p * h + oy / fh) * w;
        y[i] = make_float4(__ldg(row + ox / fw), __ldg(row + (ox + 1) / fw), __ldg(row + (ox + 2) / fw), __ldg(row + (ox + 3) / fw));
    }
}
