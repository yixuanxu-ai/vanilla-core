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
    // A (weights [K][M], M contiguous) as float4 rows when the tile allows and M % 4 == 0 (only the loads differ)
    constexpr int AF = BK * BM / 4 / NT;
    constexpr bool AV = AF >= 1 && (BK * BM / 4) % NT == 0;
    const bool a4 = AV && (p.M & 3) == 0 && ((size_t)p.wt & 15) == 0;
    float4 la4[AV ? AF : 1];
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
        if (AV && a4) {
#pragma unroll
            for (int i = 0; i < (AV ? AF : 1); i++) {
                const unsigned f = tid + i * NT, r = f / (BM / 4), cc = (f % (BM / 4)) * 4, k = kt + r, m = m0 + cc;
                la4[i] = (k < kend && m < p.M) ? __ldg(reinterpret_cast<const float4*>(p.wt + (size_t)k * p.M + m)) : make_float4(0.f, 0.f, 0.f, 0.f);
            }
        } else {
#pragma unroll
        for (int j = 0; j < LA; j++) {
            unsigned ok = (unsigned)am_ok & (unsigned)(full | (kt + ak + j * RA < kend));
            la[j] = ldg_if(wp + j * wstep, ok);
        }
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
        if (AV && a4) {
#pragma unroll
            for (int i = 0; i < (AV ? AF : 1); i++) {
                const unsigned f = tid + i * NT;
                *reinterpret_cast<float4*>(&As[buf][f / (BM / 4)][(f % (BM / 4)) * 4]) = la4[i];
            }
        } else {
#pragma unroll
        for (int j = 0; j < LA; j++) As[buf][ak + j * RA][am] = la[j];
        }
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
    // fragments double-buffered in registers: the shared loads of step kk + 1 overlap the FMAs of step kk
    float fa[2][TM], fb[2][TN];
    auto frag = [&](int s, int kk) {
        // with 8 per thread, the two groups of 4 sit half a tile apart: conflict-free 16-byte shared loads
#pragma unroll
        for (int i = 0; i < TM; i += 4) *(float4*)&fa[s][i] = *(const float4*)&As[buf][kk][row_of<BM, TM>(ty, i)];
#pragma unroll
        for (int j = 0; j < TN; j += 4) *(float4*)&fb[s][j] = *(const float4*)&Bs[buf][kk][row_of<BN, TN>(tx, j)];
    };
    for (unsigned kt = k0; kt < kend; kt += BK) {
        bool more = kt + BK < kend;
        if (more) load(kt + BK);
        frag(0, 0);
#pragma unroll
        for (int kk = 0; kk < BK; kk++) {
            if (kk + 1 < BK) frag((kk + 1) & 1, kk + 1);
#pragma unroll
            for (int i = 0; i < TM; i++)
#pragma unroll
                for (int j = 0; j < TN; j++) acc[i][j] = fmaf(fa[kk & 1][i], fb[kk & 1][j], acc[i][j]);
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
// fused batch norm, 16 rows of K per tile (1x1 and general)
extern "C" __global__ void __launch_bounds__(256) vk_igemmpo_64x128k16(CONV_PARAMS) { conv_igemm<64, 128, 4, 8, true, true, 256, true, 16, true>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemmpo_128x64k16(CONV_PARAMS) { conv_igemm<128, 64, 8, 4, true, true, 256, true, 16, true>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemmpo_64x64k16(CONV_PARAMS) { conv_igemm<64, 64, 4, 4, true, true, 256, true, 16, true>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemmpo_32x256k16(CONV_PARAMS) { conv_igemm<32, 256, 4, 8, true, true, 256, true, 16, true>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemmp_64x128k16(CONV_PARAMS) { conv_igemm<64, 128, 4, 8, true, true, 256, true, 16>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemmp_128x64k16(CONV_PARAMS) { conv_igemm<128, 64, 8, 4, true, true, 256, true, 16>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemmp_64x64k16(CONV_PARAMS) { conv_igemm<64, 64, 4, 4, true, true, 256, true, 16>(CONV_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_igemmp_32x256k16(CONV_PARAMS) { conv_igemm<32, 256, 4, 8, true, true, 256, true, 16>(CONV_ARGS); }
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

// =====================================================================================================================
// Training: backward kernels, batch-norm statistics, optimizers. Sums over many terms accumulate in f64 (reductions over
// a batch) or in the two-level f32 scheme (GEMM-shaped ones); optimizer arithmetic rounds exactly as the CPU's does.
// =====================================================================================================================

// W [M][C][kh][kw] -> the weight table of the conv that gives dx from dy: rows (m, ky, kx), flipped taps, columns c.
extern "C" __global__ void vk_wflip(const float* __restrict__ w, float* wt, unsigned M, unsigned C, unsigned kh, unsigned kw, unsigned total) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        unsigned c = i % C, r = i / C;
        const unsigned kx = r % kw;
        r /= kw;
        const unsigned ky = r % kh, m = r / kh;
        wt[i] = w[((size_t)(m * C + c) * kh + (kh - 1 - ky)) * kw + (kw - 1 - kx)];
    }
}

// z[pl][oy*sh + oh0][ox*sw + ow0] = dy[pl][oy][ox] (z already zeroed): dy spread out for a strided conv's dx
extern "C" __global__ void vk_spread(const float* __restrict__ dy, float* z, unsigned total, unsigned oh, unsigned ow, unsigned zh, unsigned zw,
                                     unsigned sh, unsigned sw, unsigned oh0, unsigned ow0) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        const unsigned ox = i % ow, r = i / ow, oy = r % oh, pl = r / oh;
        z[((size_t)pl * zh + oy * sh + oh0) * zw + ox * sw + ow0] = dy[i];
    }
}

// dW[m][k] = sum over p = (n, oy, ox) of dy[n][m][oy][ox] * x[n][c][oy*sh - ph + ky*dh][ox*sw - pw + kx*dw], k = (c, ky, kx).
// 64x64 outputs per block, 4x4 per thread; p in steps of 16, a fresh partial every 64 of p (two-level sums). blockIdx.z
// takes p in [z*pc, (z+1)*pc), pc a multiple of 64; its sums go to out[z][M][K].
extern "C" __global__ void __launch_bounds__(256) vk_conv_dw(const float* __restrict__ x, const float* __restrict__ dy, float* out,
        unsigned M, unsigned K, unsigned P, unsigned C, unsigned H, unsigned W, unsigned OHW, unsigned OW, unsigned kh, unsigned kw,
        unsigned sh, unsigned sw, unsigned ph, unsigned pw, unsigned dh, unsigned dw, unsigned pc) {
    __shared__ __align__(16) float As[2][16][68];
    __shared__ __align__(16) float Bs[2][16][68];
    const unsigned tid = threadIdx.x, tx = tid % 16, ty = tid / 16, pl = tid % 16, rl = tid / 16;
    const unsigned m0 = blockIdx.y * 64, k0 = blockIdx.x * 64;
    const unsigned pbeg = blockIdx.z * pc, pend = min(P, pbeg + pc);
    // this thread's 4 k rows to load: (channel offset, tap offsets)
    unsigned kb[4];
    int kdy[4], kdx[4];
    bool kok[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const unsigned k = k0 + rl + 16 * j;
        kok[j] = k < K;
        const unsigned kk = kok[j] ? k : 0, c = kk / (kh * kw), r = kk % (kh * kw);
        kb[j] = c * H * W;
        kdy[j] = (int)((r / kw) * dh) - (int)ph;
        kdx[j] = (int)((r % kw) * dw) - (int)pw;
    }
    float acc[4][4], tot[4][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = tot[i][j] = 0.0f;
    float ra[4], rb[4];
    auto load = [&](unsigned p0) {
        const unsigned p = p0 + pl;
        const bool pok = p < pend;
        const unsigned pp = pok ? p : 0, n = pp / OHW, q = pp - n * OHW, oy = q / OW, ox = q - oy * OW;
        const float* dyp = dy + (size_t)n * M * OHW + q;
        const float* xp = x + (size_t)n * C * H * W;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const unsigned m = m0 + rl + 16 * j;
            ra[j] = (pok && m < M) ? __ldg(dyp + (size_t)m * OHW) : 0.0f;
            const int iy = (int)(oy * sh) + kdy[j], ix = (int)(ox * sw) + kdx[j];
            rb[j] = (pok && kok[j] && (unsigned)iy < H && (unsigned)ix < W) ? __ldg(xp + kb[j] + iy * (int)W + ix) : 0.0f;
        }
    };
    auto store = [&](int buf) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            As[buf][pl][rl + 16 * j] = ra[j];
            Bs[buf][pl][rl + 16 * j] = rb[j];
        }
    };
    int buf = 0, step = 0;
    if (pbeg < pend) {
        load(pbeg);
        store(0);
    }
    __syncthreads();
    for (unsigned p0 = pbeg; p0 < pend; p0 += 16) {
        const bool more = p0 + 16 < pend;
        if (more) load(p0 + 16);
#pragma unroll
        for (int s = 0; s < 16; s++) {
            const float4 a = *reinterpret_cast<const float4*>(&As[buf][s][ty * 4]);
            const float4 b = *reinterpret_cast<const float4*>(&Bs[buf][s][tx * 4]);
            const float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
        }
        if (++step % 4 == 0 || !more) {
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    tot[i][j] += acc[i][j];
                    acc[i][j] = 0.0f;
                }
        }
        if (more) {
            store(buf ^ 1);
            __syncthreads();
            buf ^= 1;
        }
    }
    float* o = out + (size_t)blockIdx.z * M * K;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const unsigned m = m0 + ty * 4 + i;
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const unsigned k = k0 + tx * 4 + j;
            if (k < K) o[(size_t)m * K + k] = tot[i][j];
        }
    }
}

// y[i] = sum over z of ws[z][i], in order
extern "C" __global__ void vk_sum_splits(const float* __restrict__ ws, float* y, unsigned n, unsigned splits) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float s = ws[i];
        for (unsigned z = 1; z < splits; z++) s += ws[(size_t)z * n + i];
        y[i] = s;
    }
}

// a sum in two levels: f32 partials of 64 terms, added into f64 (f64 is slow on most GPUs; this keeps one f64 add per 64)
struct Sum2 {
    float a = 0.0f;
    int n = 0;
    double t = 0.0;
    __device__ __forceinline__ void add(float v) {
        a += v;
        if (++n == 64) {
            t += (double)a;
            a = 0.0f;
            n = 0;
        }
    }
    __device__ __forceinline__ double get() const { return t + (double)a; }
};

__device__ __forceinline__ double block_sum_d(double v, double* sh) {
    for (int o = 16; o > 0; o /= 2) v += __shfl_down_sync(0xffffffffu, v, o);
    const unsigned lane = threadIdx.x % 32, wid = threadIdx.x / 32;
    __syncthreads();
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    double s = 0.0;
    if (threadIdx.x == 0)
        for (unsigned w = 0; w < blockDim.x / 32; w++) s += sh[w];
    if (threadIdx.x == 0) sh[32] = s;
    __syncthreads();
    return sh[32];
}

// out[c] = sum over n, j of x[n][c][j] (one block of 256 per channel, f64 sums)
extern "C" __global__ void vk_chan_sum(const float* __restrict__ x, float* out, unsigned N, unsigned C, unsigned plane) {
    __shared__ double sh[33];
    const unsigned c = blockIdx.x;
    Sum2 s;
    for (unsigned b = 0; b < N; b++) {
        const float* p = x + ((size_t)b * C + c) * plane;
        for (unsigned j = threadIdx.x; j < plane; j += blockDim.x) s.add(p[j]);
    }
    const double t = block_sum_d(s.get(), sh);
    if (threadIdx.x == 0) out[c] = (float)t;
}

// out[c] = sum over rows r of x[r][c] (f64 sums; one thread per column)
extern "C" __global__ void vk_col_sum(const float* __restrict__ x, float* out, unsigned rows, unsigned cols) {
    for (unsigned c = blockIdx.x * blockDim.x + threadIdx.x; c < cols; c += gridDim.x * blockDim.x) {
        double s = 0.0;
        for (unsigned r = 0; r < rows; r++) s += (double)x[(size_t)r * cols + c];
        out[c] = (float)s;
    }
}

// Batch-norm statistics of channel c (one block per channel, two passes in f64) and what follows from them: the
// per-channel scale and shift, the saved mean and 1/std, the running statistics (PyTorch momentum, unbiased variance).
extern "C" __global__ void vk_bn_stats(const float* __restrict__ x, unsigned N, unsigned C, unsigned plane, const float* gamma, const float* beta,
                                       float eps, float momentum, float* rmean, float* rvar, float* scale, float* shift, float* mean_out, float* invstd_out) {
    __shared__ double sh[33];
    const unsigned c = blockIdx.x;
    const double m = (double)N * plane;
    Sum2 s;
    for (unsigned b = 0; b < N; b++) {
        const float* p = x + ((size_t)b * C + c) * plane;
        for (unsigned j = threadIdx.x; j < plane; j += blockDim.x) s.add(p[j]);
    }
    const double mean = block_sum_d(s.get(), sh) / m;
    // second pass about the mean, split as hi + lo so x - mean is formed to f32 precision even when |mean| >> std
    const float mh = (float)mean, ml = (float)(mean - (double)mh);
    Sum2 q;
    for (unsigned b = 0; b < N; b++) {
        const float* p = x + ((size_t)b * C + c) * plane;
        for (unsigned j = threadIdx.x; j < plane; j += blockDim.x) {
            const float d = (p[j] - mh) - ml;
            q.add(d * d);
        }
    }
    const double var = block_sum_d(q.get(), sh) / m;
    if (threadIdx.x == 0) {
        const double inv = 1.0 / sqrt(var + (double)eps);
        const float sc = (float)(inv * (gamma ? (double)gamma[c] : 1.0));
        scale[c] = sc;
        shift[c] = (float)((beta ? (double)beta[c] : 0.0) - mean * (double)sc);
        mean_out[c] = (float)mean;
        invstd_out[c] = (float)inv;
        if (rmean) {
            const double unbias = m > 1.0 ? m / (m - 1.0) : 1.0, mo = (double)momentum;
            rmean[c] = (float)((1.0 - mo) * (double)rmean[c] + mo * mean);
            rvar[c] = (float)((1.0 - mo) * (double)rvar[c] + mo * var * unbias);
        }
    }
}

// sums for the batch-norm backward: dbeta[c] = sum dy', dgamma[c] = sum dy' (x - mean) / std, dy' = dy masked by a fused relu
extern "C" __global__ void vk_bn_bwd_sums(const float* __restrict__ x, const float* __restrict__ dy, const float* __restrict__ relu_out,
                                          const float* __restrict__ mean, const float* __restrict__ invstd, unsigned N, unsigned C, unsigned plane,
                                          float* dgamma, float* dbeta) {
    __shared__ double sh[33];
    const unsigned c = blockIdx.x;
    const float mu = mean[c];
    Sum2 a1, a2;
    for (unsigned b = 0; b < N; b++) {
        const size_t off = ((size_t)b * C + c) * plane;
        for (unsigned j = threadIdx.x; j < plane; j += blockDim.x) {
            float g = dy[off + j];
            if (relu_out && !(relu_out[off + j] > 0.0f)) g = 0.0f;
            a1.add(g);
            a2.add(g * (x[off + j] - mu));
        }
    }
    const double s1 = block_sum_d(a1.get(), sh);
    const double s2 = block_sum_d(a2.get(), sh);
    if (threadIdx.x == 0) {
        dbeta[c] = (float)s1;
        dgamma[c] = (float)(s2 * (double)invstd[c]);
    }
}

// dx = gamma / std * (dy' - mean(dy') - xhat * mean(dy' xhat)), as the CPU computes it
extern "C" __global__ void vk_bn_dx(const float* __restrict__ x, const float* __restrict__ dy, const float* __restrict__ relu_out,
                                    const float* __restrict__ mean, const float* __restrict__ invstd, const float* __restrict__ gamma,
                                    const float* __restrict__ dgamma, const float* __restrict__ dbeta, float m, unsigned total, unsigned C, unsigned plane, float* dx) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        const unsigned c = (i / plane) % C;
        const float inv = invstd[c], k = __fmul_rn(gamma ? gamma[c] : 1.0f, inv);
        const float mdy = __fdiv_rn(dbeta[c], m), mdyx = __fdiv_rn(dgamma[c], m);
        float g = dy[i];
        if (relu_out && !(relu_out[i] > 0.0f)) g = 0.0f;
        const float xh = __fmul_rn(__fsub_rn(x[i], mean[c]), inv);
        dx[i] = __fmul_rn(k, __fsub_rn(__fsub_rn(g, mdy), __fmul_rn(xh, mdyx)));
    }
}

// activation backward (the CPU's formulas): codes 0 relu (saved y), 1 relu6 (x), 2 leaky (x), 3 sigmoid (y), 4 tanh (y),
// 5 gelu (x), 6 silu (x)
extern "C" __global__ void vk_act_bwd(const float* __restrict__ s, const float* __restrict__ g, float* dx, unsigned n, int code, float alpha) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float v = s[i], d = g[i];
        float r;
        switch (code) {
        case 0: r = v > 0.0f ? d : 0.0f; break;
        case 1: r = (v > 0.0f && v < 6.0f) ? d : 0.0f; break;
        case 2: r = v > 0.0f ? d : __fmul_rn(alpha, d); break;
        case 3: r = __fmul_rn(__fmul_rn(d, v), __fsub_rn(1.0f, v)); break;
        case 4: r = __fmul_rn(d, __fsub_rn(1.0f, __fmul_rn(v, v))); break;
        case 5: {
            const float cdf = 0.5f * (1.0f + erff(v * 0.70710678118654752f));
            r = d * (cdf + v * 0.3989422804014327f * expf(-0.5f * v * v));
            break;
        }
        default: {
            const float sg = 1.0f / (1.0f + expf(-v));
            r = d * sg * (1.0f + v * (1.0f - sg));
        }
        }
        dx[i] = r;
    }
}

// 2-d max pooling with the in-plane argmax (windows clipped to the input; the first maximum, NaN wins, as the CPU)
extern "C" __global__ void vk_maxpool_fw(const float* __restrict__ x, float* y, unsigned* idx, unsigned total, unsigned H, unsigned W, unsigned OH, unsigned OW,
                                         unsigned kh, unsigned kw, unsigned sh, unsigned sw, unsigned ph, unsigned pw) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        const unsigned ox = i % OW, r = i / OW, oy = r % OH, pl = r / OH;
        const int ys = (int)(oy * sh) - (int)ph, xs = (int)(ox * sw) - (int)pw;
        const int y0 = max(ys, 0), y1 = min(ys + (int)kh, (int)H), x0 = max(xs, 0), x1 = min(xs + (int)kw, (int)W);
        const float* p = x + (size_t)pl * H * W;
        float m = -INFINITY;
        unsigned mi = (unsigned)(y0 * (int)W + x0);
        bool done = false;
        for (int yy = y0; yy < y1 && !done; yy++)
            for (int xx = x0; xx < x1; xx++) {
                const float v = p[yy * W + xx];
                if (v > m || isnan(v)) {
                    m = v;
                    mi = yy * W + xx;
                    if (isnan(v)) {
                        done = true;
                        break;
                    }
                }
            }
        y[i] = m;
        idx[i] = mi;
    }
}

// dx[pl][j] = sum of dy over the outputs whose argmax is j (outputs in order, as the CPU's scatter adds them).
// One thread per input element; the windows that hold it are found by stepping over the kernel taps (KH, KW, SH, SW
// given at compile time for the common pools, 0 for "read from the arguments").
template <int KH, int KW, int SH, int SW>
__device__ __forceinline__ void maxpool_bw_t(const float* __restrict__ dy, const unsigned* __restrict__ idx, float* dx, unsigned total, unsigned H,
                                             unsigned W, unsigned OH, unsigned OW, unsigned kh_, unsigned kw_, unsigned sh_, unsigned sw_, unsigned ph,
                                             unsigned pw) {
    const int kh = KH ? KH : (int)kh_, kw = KW ? KW : (int)kw_, sh = SH ? SH : (int)sh_, sw = SW ? SW : (int)sw_;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        const unsigned ix = i % W, r = i / W, iy = r % H, pl = r / H, j = iy * W + ix;
        const size_t base = (size_t)pl * OH * OW;
        float s = 0.0f;
        // outputs oy with oy*sh - ph + ky = iy for a tap ky, in increasing oy (decreasing ky)
#pragma unroll
        for (int ky = kh - 1; ky >= 0; ky--) {
            const int ty = (int)iy + (int)ph - ky;
            if (ty < 0 || ty % sh != 0 || ty / sh >= (int)OH) continue;
            const int oy = ty / sh;
#pragma unroll
            for (int kx = kw - 1; kx >= 0; kx--) {
                const int tx = (int)ix + (int)pw - kx;
                if (tx < 0 || tx % sw != 0 || tx / sw >= (int)OW) continue;
                const size_t o = base + oy * OW + tx / sw;
                if (__ldg(idx + o) == j) s += __ldg(dy + o);
            }
        }
        dx[i] = s;
    }
}

#define MPB_PARAMS const float* __restrict__ dy, const unsigned* __restrict__ idx, float* dx, unsigned total, unsigned H, unsigned W, unsigned OH, \
    unsigned OW, unsigned kh, unsigned kw, unsigned sh, unsigned sw, unsigned ph, unsigned pw
#define MPB_ARGS dy, idx, dx, total, H, W, OH, OW, kh, kw, sh, sw, ph, pw
extern "C" __global__ void vk_maxpool_bw(MPB_PARAMS) { maxpool_bw_t<0, 0, 0, 0>(MPB_ARGS); }
extern "C" __global__ void vk_maxpool_bw_k3s2(MPB_PARAMS) { maxpool_bw_t<3, 3, 2, 2>(MPB_ARGS); }
extern "C" __global__ void vk_maxpool_bw_k2s2(MPB_PARAMS) { maxpool_bw_t<2, 2, 2, 2>(MPB_ARGS); }

// dx[i] = dy[i / plane] * inv
extern "C" __global__ void vk_gap_bw(const float* __restrict__ dy, float* dx, unsigned total, unsigned plane, float inv) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) dx[i] = __fmul_rn(dy[i / plane], inv);
}

// y[r][c] += b[c]
extern "C" __global__ void vk_add_rows(float* y, const float* __restrict__ b, unsigned total, unsigned cols) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) y[i] = __fadd_rn(y[i], b[i % cols]);
}

// y = a op b, same shape (0 add, 1 sub, 2 mul, 3 div); and a += b; and y = x * s
extern "C" __global__ void vk_binary_same(const float* __restrict__ a, const float* __restrict__ b, float* y, int op, unsigned n) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) y[i] = binop(a[i], b[i], op);
}
extern "C" __global__ void vk_add_inplace(float* a, const float* __restrict__ b, unsigned n) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) a[i] = __fadd_rn(a[i], b[i]);
}
extern "C" __global__ void vk_scale(const float* __restrict__ x, float* y, unsigned n, float s) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) y[i] = __fmul_rn(x[i], s);
}

// SGD (PyTorch rules, dampening 0), rounding as the CPU kernel does: d = g + wd p; b = first ? d : mom b + d; p -= lr (nesterov ? d + mom b : b)
extern "C" __global__ void vk_sgd(float* p, const float* __restrict__ g, float* buf, unsigned n, float lr, float mom, float wd, int nesterov, int first) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float d = __fadd_rn(g[i], __fmul_rn(wd, p[i]));
        if (!buf) {
            p[i] = __fsub_rn(p[i], __fmul_rn(lr, d));
            continue;
        }
        const float bv = first ? d : __fadd_rn(__fmul_rn(mom, buf[i]), d);
        buf[i] = bv;
        const float st = nesterov ? __fadd_rn(d, __fmul_rn(mom, bv)) : bv;
        p[i] = __fsub_rn(p[i], __fmul_rn(lr, st));
    }
}

// Adam / AdamW step, rounding as the CPU kernel does
extern "C" __global__ void vk_adam(float* p, const float* __restrict__ g, float* m, float* v, unsigned n, float b1, float b2, float step_size, float bc2_sqrt,
                                   float eps, float wd, float decoupled) {
    const float c1 = __fsub_rn(1.0f, b1), c2 = __fsub_rn(1.0f, b2);
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float pv = __fmul_rn(p[i], decoupled);
        const float gi = __fadd_rn(g[i], __fmul_rn(wd, pv));
        const float mv = __fadd_rn(__fmul_rn(b1, m[i]), __fmul_rn(c1, gi));
        const float vv = __fadd_rn(__fmul_rn(b2, v[i]), __fmul_rn(__fmul_rn(c2, gi), gi));
        m[i] = mv;
        v[i] = vv;
        const float denom = __fadd_rn(__fdiv_rn(__fsqrt_rn(vv), bc2_sqrt), eps);
        p[i] = __fsub_rn(pv, __fdiv_rn(__fmul_rn(step_size, mv), denom));
    }
}

// y[pl] = (float)(sum of the plane in f64 / plane), one warp per plane (as the CPU computes it)
extern "C" __global__ void vk_gap_fw(const float* __restrict__ x, float* y, unsigned planes, unsigned hw) {
    const unsigned warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (warp >= planes) return;
    const float* xp = x + (size_t)warp * hw;
    double s = 0.0;
    for (unsigned j = lane; j < hw; j += 32) s += (double)xp[j];
    for (int o = 16; o > 0; o /= 2) s += __shfl_down_sync(0xffffffffu, s, o);
    if (lane == 0) y[warp] = (float)(s * (1.0 / (double)hw));
}

// ---------------------------------------------------------------------------------------------------------------------
// Winograd F(4x4, 3x3) for training (forward and dx of 3x3 stride-1 convs; its error, a few 1e-6, is below cuDNN's in
// training). 6x6 input tiles stepping by 4, 36 GEMMs over channels. U [36][C][M], V [36][C][T], M [36][M][T].
// B^T = [4 0 -5 0 1 0; 0 -4 -4 1 1 0; 0 4 -4 -1 1 0; 0 -2 -1 2 1 0; 0 2 -1 -2 1 0; 0 4 0 -5 0 1]
// G = [1/4 0 0; -1/6 -1/6 -1/6; -1/6 1/6 -1/6; 1/24 1/12 1/6; 1/24 -1/12 1/6; 0 0 1]
// A^T = [1 1 1 1 1 0; 0 1 -1 2 -2 0; 0 1 1 4 4 0; 0 1 -1 8 -8 1]
// ---------------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void bt6(const float d[6], float o[6]) {
    o[0] = fmaf(4.0f, d[0], fmaf(-5.0f, d[2], d[4]));
    o[1] = fmaf(-4.0f, d[1] + d[2], d[3] + d[4]);
    o[2] = fmaf(4.0f, d[1] - d[2], d[4] - d[3]);
    o[3] = fmaf(2.0f, d[3] - d[1], d[4] - d[2]);
    o[4] = fmaf(2.0f, d[1] - d[3], d[4] - d[2]);
    o[5] = fmaf(4.0f, d[1], fmaf(-5.0f, d[3], d[5]));
}

__device__ __forceinline__ void at6(const float m[6], float o[4]) {
    const float a = m[1] + m[2], b = m[1] - m[2], c = m[3] + m[4], e = m[3] - m[4];
    o[0] = m[0] + a + c;
    o[1] = fmaf(2.0f, e, b);
    o[2] = fmaf(4.0f, c, a);
    o[3] = fmaf(8.0f, e, b) + m[5];
}

__device__ __forceinline__ void g6(const float g[3], float o[6]) {
    const float s = g[0] + g[2];
    o[0] = 0.25f * g[0];
    o[1] = (-1.0f / 6.0f) * (s + g[1]);
    o[2] = (-1.0f / 6.0f) * (s - g[1]);
    o[3] = fmaf(1.0f / 24.0f, g[0], fmaf(1.0f / 12.0f, g[1], (1.0f / 6.0f) * g[2]));
    o[4] = fmaf(1.0f / 24.0f, g[0], fmaf(-1.0f / 12.0f, g[1], (1.0f / 6.0f) * g[2]));
    o[5] = g[2];
}

// U = G g G^T for each filter. flip: g is w[c][m] rotated 180 degrees (the filters of dx = conv(dy, ...)), with w [C][M][3][3]
// read as [M'=C... ]: out filter (m, c) = w[c][m] rotated. Else filter (m, c) = w[m][c].
extern "C" __global__ void vk_wino4_filter(const float* __restrict__ w, float* U, unsigned M, unsigned C, unsigned total, int flip) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        const unsigned c = i / M, m = i - c * M;  // m fastest: the 36 writes of neighbouring threads are contiguous
        float g[3][3];
        if (flip) {
            const float* p = w + ((size_t)c * M + m) * 9;  // the forward conv's weight [C_out_fwd = C][C_in_fwd = M]
#pragma unroll
            for (int u = 0; u < 9; u++) g[u / 3][u % 3] = p[8 - u];
        } else {
            const float* p = w + ((size_t)m * C + c) * 9;
#pragma unroll
            for (int u = 0; u < 9; u++) g[u / 3][u % 3] = p[u];
        }
        float t[6][3];  // G g
#pragma unroll
        for (int j = 0; j < 3; j++) {
            const float col[3] = {g[0][j], g[1][j], g[2][j]};
            float o[6];
            g6(col, o);
#pragma unroll
            for (int a = 0; a < 6; a++) t[a][j] = o[a];
        }
        const size_t s = (size_t)C * M;
        float* up = U + (size_t)c * M + m;
#pragma unroll
        for (int a = 0; a < 6; a++) {  // (G g) G^T
            float o[6];
            g6(t[a], o);
#pragma unroll
            for (int b = 0; b < 6; b++) up[(a * 6 + b) * s] = o[b];
        }
    }
}

extern "C" __global__ void vk_wino4_in(const float* __restrict__ x, float* __restrict__ V, unsigned C, unsigned H, unsigned W,
                                       unsigned th, unsigned tw, unsigned T, unsigned ph, unsigned pw, unsigned total) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        const unsigned c = i / T, t = i - c * T;
        const unsigned b = t / (th * tw), r = t - b * th * tw, ty = r / tw, tx = r - ty * tw;
        const int y0 = (int)(4 * ty) - (int)ph, x0 = (int)(4 * tx) - (int)pw;
        const float* xp = x + ((size_t)b * C + c) * H * W;
        float d[6][6];
#pragma unroll
        for (int u = 0; u < 6; u++)
#pragma unroll
            for (int v = 0; v < 6; v++) {
                const int yy = y0 + u, xx = x0 + v;
                d[u][v] = ((unsigned)yy < H && (unsigned)xx < W) ? __ldg(xp + yy * (int)W + xx) : 0.0f;
            }
        float e[6][6];
#pragma unroll
        for (int v = 0; v < 6; v++) {
            float col[6], o[6];
#pragma unroll
            for (int u = 0; u < 6; u++) col[u] = d[u][v];
            bt6(col, o);
#pragma unroll
            for (int u = 0; u < 6; u++) e[u][v] = o[u];
        }
        const size_t s = (size_t)C * T;
        float* vp = V + (size_t)c * T + t;
#pragma unroll
        for (int u = 0; u < 6; u++) {
            float o[6];
            bt6(e[u], o);
#pragma unroll
            for (int v = 0; v < 6; v++) vp[(u * 6 + v) * s] = o[v];
        }
    }
}

// tr: Mb is [36][T][M] (the GEMM was run with its operands swapped: the same sums, for few tiles)
extern "C" __global__ void vk_wino4_out(const float* __restrict__ Mb, const float* __restrict__ bias, float* y, unsigned M, unsigned T, unsigned th,
                                        unsigned tw, unsigned OH, unsigned OW, unsigned total, int tr) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        unsigned m, t;
        if (tr) {
            m = i % M;
            t = i / M;
        } else {
            m = i / T;
            t = i - m * T;
        }
        const unsigned b = t / (th * tw), r = t - b * th * tw, ty = r / tw, tx = r - ty * tw;
        const size_t s = (size_t)M * T;
        const float* mp = tr ? Mb + (size_t)t * M + m : Mb + (size_t)m * T + t;
        float q[6][6];
#pragma unroll
        for (int u = 0; u < 36; u++) q[u / 6][u % 6] = __ldg(mp + u * s);
        float a[4][6];
#pragma unroll
        for (int v = 0; v < 6; v++) {
            float col[6], o[4];
#pragma unroll
            for (int u = 0; u < 6; u++) col[u] = q[u][v];
            at6(col, o);
#pragma unroll
            for (int u = 0; u < 4; u++) a[u][v] = o[u];
        }
        const float bb = bias ? bias[m] : 0.0f;
#pragma unroll
        for (int u = 0; u < 4; u++) {
            float o4[4];
            at6(a[u], o4);
            const unsigned oy = 4 * ty + u;
#pragma unroll
            for (int v = 0; v < 4; v++) {
                const unsigned ox = 4 * tx + v;
                if (oy < OH && ox < OW) y[(((size_t)b * M + m) * OH + oy) * OW + ox] = o4[v] + bb;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// dW, fast: BM (m) x BN (k) outputs per block of 256 threads, (BM/16) x (BN/16) per thread in halves of 4 (conflict-free
// 16-byte shared loads), p in stages of 8 with the next stage's loads in flight, two-level sums (a fresh partial every 64
// of p, at absolute multiples of 64: every tile gives the same bits). blockIdx.z: p in [z*pc, (z+1)*pc), pc a multiple of 64.
// ---------------------------------------------------------------------------------------------------------------------
template <int BM, int BN>
__device__ __forceinline__ void conv_dw_t(const float* __restrict__ x, const float* __restrict__ dy, float* out,
        unsigned M, unsigned K, unsigned P, unsigned C, unsigned H, unsigned W, unsigned OHW, unsigned OW, unsigned kh, unsigned kw,
        unsigned sh, unsigned sw, unsigned ph, unsigned pw, unsigned dh, unsigned dw, unsigned pc, unsigned splits, unsigned xbs, unsigned dybs) {
    constexpr int TM = BM / 16, TN = BN / 16, LA = BM / 32, LB = BN / 32;
    // several independent problems (batch zb, strides xbs / dybs): the 36 Winograd GEMMs of a weight gradient
    const unsigned zb = blockIdx.z / splits, zs = blockIdx.z - zb * splits;
    x += (size_t)zb * xbs;
    dy += (size_t)zb * dybs;
    __shared__ __align__(16) float As[2][16][BM + 4];
    __shared__ __align__(16) float Bs[2][16][BN + 4];
    const unsigned tid = threadIdx.x, tx = tid % 16, ty = tid / 16, pl = tid % 8, rl = tid / 8;
    const unsigned m0 = blockIdx.y * BM, k0 = blockIdx.x * BN;
    const unsigned pbeg = zs * pc, pend = min(P, pbeg + pc);
    const unsigned OH = OHW / OW;
    unsigned kb[LB];
    int kdy[LB], kdx[LB];
    bool kok[LB];
#pragma unroll
    for (int j = 0; j < LB; j++) {
        const unsigned k = k0 + rl + 32 * j;
        kok[j] = k < K;
        const unsigned kk = kok[j] ? k : 0, c = kk / (kh * kw), r = kk % (kh * kw);
        kb[j] = c * H * W;
        kdy[j] = (int)((r / kw) * dh) - (int)ph;
        kdx[j] = (int)((r % kw) * dw) - (int)pw;
    }
    bool mok[LA];
#pragma unroll
    for (int j = 0; j < LA; j++) mok[j] = m0 + rl + 32 * j < M;
    float acc[TM][TN], tot[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; i++)
#pragma unroll
        for (int j = 0; j < TN; j++) acc[i][j] = tot[i][j] = 0.0f;
    // this thread's two positions in each stage of 16 (pl and pl + 8): batch index, row, column; advanced by 16 per stage
    unsigned pn[2], py[2], px[2];
#pragma unroll
    for (int e = 0; e < 2; e++) {
        const unsigned p = min(pbeg + pl + 8 * e, P - 1), q = p % OHW;
        pn[e] = p / OHW;
        py[e] = q / OW;
        px[e] = q % OW;
    }
    float ra[2][LA], rb[2][LB];
    auto load = [&](unsigned p0) {
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const bool pok = p0 + pl + 8 * e < pend;
            const float* dyp = dy + ((size_t)pn[e] * M + m0 + rl) * OHW + py[e] * OW + px[e];
            const float* xp = x + (size_t)pn[e] * C * H * W;
#pragma unroll
            for (int j = 0; j < LA; j++) ra[e][j] = (pok && mok[j]) ? __ldg(dyp + (size_t)(32 * j) * OHW) : 0.0f;
#pragma unroll
            for (int j = 0; j < LB; j++) {
                const int iy = (int)(py[e] * sh) + kdy[j], ix = (int)(px[e] * sw) + kdx[j];
                rb[e][j] = (pok && kok[j] && (unsigned)iy < H && (unsigned)ix < W) ? __ldg(xp + kb[j] + iy * (int)W + ix) : 0.0f;
            }
            // next stage: 16 positions on
            px[e] += 16;
            while (px[e] >= OW) {
                px[e] -= OW;
                if (++py[e] == OH) {
                    py[e] = 0;
                    ++pn[e];
                }
            }
        }
    };
    auto store = [&](int buf) {
#pragma unroll
        for (int e = 0; e < 2; e++) {
#pragma unroll
            for (int j = 0; j < LA; j++) As[buf][pl + 8 * e][rl + 32 * j] = ra[e][j];
#pragma unroll
            for (int j = 0; j < LB; j++) Bs[buf][pl + 8 * e][rl + 32 * j] = rb[e][j];
        }
    };
    int buf = 0;
    if (pbeg < pend) {
        load(pbeg);
        store(0);
    }
    __syncthreads();
    for (unsigned p0 = pbeg; p0 < pend; p0 += 16) {
        const bool more = p0 + 16 < pend;
        if (more) load(p0 + 16);
#pragma unroll
        for (int s = 0; s < 16; s++) {
            float av[TM], bv[TN];
#pragma unroll
            for (int h = 0; h < TM / 4; h++) {
                const float4 a = *reinterpret_cast<const float4*>(&As[buf][s][h * 64 + ty * 4]);
                av[h * 4] = a.x; av[h * 4 + 1] = a.y; av[h * 4 + 2] = a.z; av[h * 4 + 3] = a.w;
            }
#pragma unroll
            for (int h = 0; h < TN / 4; h++) {
                const float4 b = *reinterpret_cast<const float4*>(&Bs[buf][s][h * 64 + tx * 4]);
                bv[h * 4] = b.x; bv[h * 4 + 1] = b.y; bv[h * 4 + 2] = b.z; bv[h * 4 + 3] = b.w;
            }
#pragma unroll
            for (int i = 0; i < TM; i++)
#pragma unroll
                for (int j = 0; j < TN; j++) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
        }
        // fold at absolute multiples of 64 of p (pbeg is one) and at the end
        if ((p0 + 16 - pbeg) % 64 == 0 || !more) {
#pragma unroll
            for (int i = 0; i < TM; i++)
#pragma unroll
                for (int j = 0; j < TN; j++) {
                    tot[i][j] += acc[i][j];
                    acc[i][j] = 0.0f;
                }
        }
        if (more) {
            store(buf ^ 1);
            __syncthreads();
            buf ^= 1;
        }
    }
    float* o = out + (size_t)blockIdx.z * M * K;
#pragma unroll
    for (int i = 0; i < TM; i++) {
        const unsigned m = m0 + (i / 4) * 64 + ty * 4 + i % 4;
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < TN; j++) {
            const unsigned k = k0 + (j / 4) * 64 + tx * 4 + j % 4;
            if (k < K) o[(size_t)m * K + k] = tot[i][j];
        }
    }
}

#define DWG_PARAMS const float* __restrict__ x, const float* __restrict__ dy, float* out, unsigned M, unsigned K, unsigned P, unsigned C, \
    unsigned H, unsigned W, unsigned OHW, unsigned OW, unsigned kh, unsigned kw, unsigned sh, unsigned sw, unsigned ph, unsigned pw, unsigned dh, unsigned dw, unsigned pc, \
    unsigned splits, unsigned xbs, unsigned dybs
#define DWG_ARGS x, dy, out, M, K, P, C, H, W, OHW, OW, kh, kw, sh, sw, ph, pw, dh, dw, pc, splits, xbs, dybs
extern "C" __global__ void __launch_bounds__(256) vk_dw_128x128(DWG_PARAMS) { conv_dw_t<128, 128>(DWG_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_dw_64x128(DWG_PARAMS) { conv_dw_t<64, 128>(DWG_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_dw_128x64(DWG_PARAMS) { conv_dw_t<128, 64>(DWG_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_dw_64x64(DWG_PARAMS) { conv_dw_t<64, 64>(DWG_ARGS); }

// The weights of one output phase of a strided conv's dx: rows (m, ty, tx), columns c,
// value w[m][c][ry + sh (Jy-1-ty)][rx + sw (Jx-1-tx)] (the phase's taps, flipped).
extern "C" __global__ void vk_wsub(const float* __restrict__ w, float* wt, unsigned M, unsigned C, unsigned kh, unsigned kw, unsigned ry, unsigned rx,
                                   unsigned sh, unsigned sw, unsigned Jy, unsigned Jx, unsigned total) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        unsigned c = i % C, r = i / C;
        const unsigned tx = r % Jx;
        r /= Jx;
        const unsigned ty = r % Jy, m = r / Jy;
        const unsigned ky = ry + sh * (Jy - 1 - ty), kx = rx + sw * (Jx - 1 - tx);
        wt[i] = w[((size_t)(m * C + c) * kh + ky) * kw + kx];
    }
}

// dx[pl][sh*u + a][sw*v + b] = src[pl][oy][ox], u = oy + offy, v = ox + offx, for 0 <= u < U, 0 <= v < V
extern "C" __global__ void vk_scatter_phase(const float* __restrict__ src, float* dx, unsigned total, unsigned OY, unsigned OX, unsigned H, unsigned W,
                                            unsigned a, unsigned b, unsigned sh, unsigned sw, int offy, int offx, unsigned U, unsigned V) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        const unsigned ox = i % OX, r = i / OX, oy = r % OY, pl = r / OY;
        const int uu = (int)oy + offy, vv = (int)ox + offx;
        if (uu >= 0 && vv >= 0 && (unsigned)uu < U && (unsigned)vv < V) dx[((size_t)pl * H + sh * uu + a) * W + sw * vv + b] = src[i];
    }
}

// y[b][i] = sum over s of ws[b * splits + s][i], in order (n = per-batch size)
extern "C" __global__ void vk_sum_splits_b(const float* __restrict__ ws, float* y, unsigned n, unsigned splits, unsigned total) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        const unsigned b = i / n, j = i - b * n;
        const float* p = ws + (size_t)b * splits * n + j;
        float s = p[0];
        for (unsigned z = 1; z < splits; z++) s += p[(size_t)z * n];
        y[i] = s;
    }
}

// Winograd F(4x4) weight gradient, step 1: dYt[xi][m][t] = (A dY A^T) of the 4x4 tile t of dy (zero past the output).
// A = [1 0 0 0; 1 1 1 1; 1 -1 1 -1; 1 2 4 8; 1 -2 4 -8; 0 0 0 1]
__device__ __forceinline__ void a6(const float q[4], float o[6]) {
    const float e = q[0] + q[2], f = q[1] + q[3], g = fmaf(4.0f, q[2], q[0]), h = fmaf(8.0f, q[3], 2.0f * q[1]);
    o[0] = q[0];
    o[1] = e + f;
    o[2] = e - f;
    o[3] = g + h;
    o[4] = g - h;
    o[5] = q[3];
}

extern "C" __global__ void vk_wino4_dy(const float* __restrict__ dy, float* __restrict__ D, unsigned M, unsigned OH, unsigned OW,
                                       unsigned th, unsigned tw, unsigned T, unsigned total) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        const unsigned m = i / T, t = i - m * T;
        const unsigned b = t / (th * tw), r = t - b * th * tw, ty = r / tw, tx = r - ty * tw;
        const float* p = dy + ((size_t)b * M + m) * OH * OW;
        float q[4][4];
#pragma unroll
        for (int u = 0; u < 4; u++)
#pragma unroll
            for (int v = 0; v < 4; v++) {
                const unsigned yy = 4 * ty + u, xx = 4 * tx + v;
                q[u][v] = (yy < OH && xx < OW) ? __ldg(p + yy * OW + xx) : 0.0f;
            }
        float e[6][4];  // A q, column by column
#pragma unroll
        for (int v = 0; v < 4; v++) {
            const float col[4] = {q[0][v], q[1][v], q[2][v], q[3][v]};
            float o[6];
            a6(col, o);
#pragma unroll
            for (int u = 0; u < 6; u++) e[u][v] = o[u];
        }
        const size_t s = (size_t)M * T;
        float* dp = D + (size_t)m * T + t;
#pragma unroll
        for (int u = 0; u < 6; u++) {  // (A q) A^T, row by row
            float o[6];
            a6(e[u], o);
#pragma unroll
            for (int v = 0; v < 6; v++) dp[(u * 6 + v) * s] = o[v];
        }
    }
}

// step 3: dW[m][c] = G^T dU[m][c] G (dU [36][M][C]), the adjoint of the filter transform
__device__ __forceinline__ void gt6(const float u[6], float o[3]) {
    // G^T = [1/4 -1/6 -1/6 1/24 1/24 0; 0 -1/6 1/6 1/12 -1/12 0; 0 -1/6 -1/6 1/6 1/6 1]
    const float s12 = u[1] + u[2], d12 = u[2] - u[1], s34 = u[3] + u[4], d34 = u[3] - u[4];
    o[0] = fmaf(0.25f, u[0], fmaf(-1.0f / 6.0f, s12, (1.0f / 24.0f) * s34));
    o[1] = fmaf(1.0f / 6.0f, d12, (1.0f / 12.0f) * d34);
    o[2] = fmaf(-1.0f / 6.0f, s12, fmaf(1.0f / 6.0f, s34, u[5]));
}

extern "C" __global__ void vk_wino4_dfilter(const float* __restrict__ dU, float* dw, unsigned M, unsigned C, unsigned total) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        const unsigned m = i / C, c = i - m * C;
        const size_t s = (size_t)M * C;
        const float* up = dU + (size_t)m * C + c;
        float u[6][6];
#pragma unroll
        for (int a = 0; a < 36; a++) u[a / 6][a % 6] = __ldg(up + a * s);
        float t[3][6];  // G^T u
#pragma unroll
        for (int b = 0; b < 6; b++) {
            const float col[6] = {u[0][b], u[1][b], u[2][b], u[3][b], u[4][b], u[5][b]};
            float o[3];
            gt6(col, o);
#pragma unroll
            for (int a = 0; a < 3; a++) t[a][b] = o[a];
        }
        float* wp = dw + (size_t)i * 9;
#pragma unroll
        for (int a = 0; a < 3; a++) {  // (G^T u) G
            float o[3];
            gt6(t[a], o);
#pragma unroll
            for (int b = 0; b < 3; b++) wp[a * 3 + b] = o[b];
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Winograd F(2x2, 3x3) for training (convs on small images, where F(4x4) has too few tiles): error ~2e-7, as direct.
// 4x4 input tiles stepping by 2, 16 GEMMs. B^T = [1 0 -1 0; 0 1 1 0; 0 -1 1 0; 0 1 0 -1], G = [1 0 0; .5 .5 .5; .5 -.5 .5; 0 0 1],
// A^T = [1 1 1 0; 0 1 -1 -1]
// ---------------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void bt4(const float d[4], float o[4]) { o[0] = d[0] - d[2]; o[1] = d[1] + d[2]; o[2] = d[2] - d[1]; o[3] = d[1] - d[3]; }
__device__ __forceinline__ void g4(const float g[3], float o[4]) {
    const float s = g[0] + g[2];
    o[0] = g[0];
    o[1] = 0.5f * (s + g[1]);
    o[2] = 0.5f * (s - g[1]);
    o[3] = g[2];
}
__device__ __forceinline__ void at4(const float m[4], float o[2]) { o[0] = m[0] + m[1] + m[2]; o[1] = m[1] - m[2] - m[3]; }
// A = [1 0; 1 1; 1 -1; 0 -1]
__device__ __forceinline__ void a4(const float q[2], float o[4]) { o[0] = q[0]; o[1] = q[0] + q[1]; o[2] = q[0] - q[1]; o[3] = -q[1]; }
// G^T = [1 .5 .5 0; 0 .5 -.5 0; 0 .5 .5 1]
__device__ __forceinline__ void gt4(const float u[4], float o[3]) {
    o[0] = fmaf(0.5f, u[1] + u[2], u[0]);
    o[1] = 0.5f * (u[1] - u[2]);
    o[2] = fmaf(0.5f, u[1] + u[2], u[3]);
}

extern "C" __global__ void vk_wino2_filter(const float* __restrict__ w, float* U, unsigned M, unsigned C, unsigned total, int flip) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        const unsigned c = i / M, m = i - c * M;
        float g[3][3];
        const float* p = flip ? w + ((size_t)c * M + m) * 9 : w + ((size_t)m * C + c) * 9;
#pragma unroll
        for (int u = 0; u < 9; u++) g[u / 3][u % 3] = flip ? p[8 - u] : p[u];
        float t[4][3];
#pragma unroll
        for (int j = 0; j < 3; j++) {
            const float col[3] = {g[0][j], g[1][j], g[2][j]};
            float o[4];
            g4(col, o);
#pragma unroll
            for (int a = 0; a < 4; a++) t[a][j] = o[a];
        }
        const size_t s = (size_t)C * M;
        float* up = U + (size_t)c * M + m;
#pragma unroll
        for (int a = 0; a < 4; a++) {
            float o[4];
            g4(t[a], o);
#pragma unroll
            for (int b = 0; b < 4; b++) up[(a * 4 + b) * s] = o[b];
        }
    }
}

extern "C" __global__ void vk_wino2_in(const float* __restrict__ x, float* __restrict__ V, unsigned C, unsigned H, unsigned W,
                                       unsigned th, unsigned tw, unsigned T, unsigned ph, unsigned pw, unsigned total) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        const unsigned c = i / T, t = i - c * T;
        const unsigned b = t / (th * tw), r = t - b * th * tw, ty = r / tw, tx = r - ty * tw;
        const int y0 = (int)(2 * ty) - (int)ph, x0 = (int)(2 * tx) - (int)pw;
        const float* xp = x + ((size_t)b * C + c) * H * W;
        float d[4][4];
#pragma unroll
        for (int u = 0; u < 4; u++)
#pragma unroll
            for (int v = 0; v < 4; v++) {
                const int yy = y0 + u, xx = x0 + v;
                d[u][v] = ((unsigned)yy < H && (unsigned)xx < W) ? __ldg(xp + yy * (int)W + xx) : 0.0f;
            }
        float e[4][4];
#pragma unroll
        for (int v = 0; v < 4; v++) {
            const float col[4] = {d[0][v], d[1][v], d[2][v], d[3][v]};
            float o[4];
            bt4(col, o);
#pragma unroll
            for (int u = 0; u < 4; u++) e[u][v] = o[u];
        }
        const size_t s = (size_t)C * T;
        float* vp = V + (size_t)c * T + t;
#pragma unroll
        for (int u = 0; u < 4; u++) {
            float o[4];
            bt4(e[u], o);
#pragma unroll
            for (int v = 0; v < 4; v++) vp[(u * 4 + v) * s] = o[v];
        }
    }
}

extern "C" __global__ void vk_wino2_out(const float* __restrict__ Mb, const float* __restrict__ bias, float* y, unsigned M, unsigned T, unsigned th,
                                        unsigned tw, unsigned OH, unsigned OW, unsigned total, int tr) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        unsigned m, t;
        if (tr) {
            m = i % M;
            t = i / M;
        } else {
            m = i / T;
            t = i - m * T;
        }
        const unsigned b = t / (th * tw), r = t - b * th * tw, ty = r / tw, tx = r - ty * tw;
        const size_t s = (size_t)M * T;
        const float* mp = tr ? Mb + (size_t)t * M + m : Mb + (size_t)m * T + t;
        float q[4][4];
#pragma unroll
        for (int u = 0; u < 16; u++) q[u / 4][u % 4] = __ldg(mp + u * s);
        float a[2][4];
#pragma unroll
        for (int v = 0; v < 4; v++) {
            const float col[4] = {q[0][v], q[1][v], q[2][v], q[3][v]};
            float o[2];
            at4(col, o);
            a[0][v] = o[0];
            a[1][v] = o[1];
        }
        const float bb = bias ? bias[m] : 0.0f;
#pragma unroll
        for (int u = 0; u < 2; u++) {
            float o2[2];
            at4(a[u], o2);
            const unsigned oy = 2 * ty + u;
#pragma unroll
            for (int v = 0; v < 2; v++) {
                const unsigned ox = 2 * tx + v;
                if (oy < OH && ox < OW) y[(((size_t)b * M + m) * OH + oy) * OW + ox] = o2[v] + bb;
            }
        }
    }
}

extern "C" __global__ void vk_wino2_dy(const float* __restrict__ dy, float* __restrict__ D, unsigned M, unsigned OH, unsigned OW,
                                       unsigned th, unsigned tw, unsigned T, unsigned total) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        const unsigned m = i / T, t = i - m * T;
        const unsigned b = t / (th * tw), r = t - b * th * tw, ty = r / tw, tx = r - ty * tw;
        const float* p = dy + ((size_t)b * M + m) * OH * OW;
        float q[2][2];
#pragma unroll
        for (int u = 0; u < 2; u++)
#pragma unroll
            for (int v = 0; v < 2; v++) {
                const unsigned yy = 2 * ty + u, xx = 2 * tx + v;
                q[u][v] = (yy < OH && xx < OW) ? __ldg(p + yy * OW + xx) : 0.0f;
            }
        float e[4][2];
#pragma unroll
        for (int v = 0; v < 2; v++) {
            const float col[2] = {q[0][v], q[1][v]};
            float o[4];
            a4(col, o);
#pragma unroll
            for (int u = 0; u < 4; u++) e[u][v] = o[u];
        }
        const size_t s = (size_t)M * T;
        float* dp = D + (size_t)m * T + t;
#pragma unroll
        for (int u = 0; u < 4; u++) {
            float o[4];
            a4(e[u], o);
#pragma unroll
            for (int v = 0; v < 4; v++) dp[(u * 4 + v) * s] = o[v];
        }
    }
}

extern "C" __global__ void vk_wino2_dfilter(const float* __restrict__ dU, float* dw, unsigned M, unsigned C, unsigned total) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        const size_t s = (size_t)M * C;
        const float* up = dU + i;
        float u[4][4];
#pragma unroll
        for (int a = 0; a < 16; a++) u[a / 4][a % 4] = __ldg(up + a * s);
        float t[3][4];
#pragma unroll
        for (int b = 0; b < 4; b++) {
            const float col[4] = {u[0][b], u[1][b], u[2][b], u[3][b]};
            float o[3];
            gt4(col, o);
#pragma unroll
            for (int a = 0; a < 3; a++) t[a][b] = o[a];
        }
        float* wp = dw + (size_t)i * 9;
#pragma unroll
        for (int a = 0; a < 3; a++) {
            float o[3];
            gt4(t[a], o);
#pragma unroll
            for (int b = 0; b < 3; b++) wp[a * 3 + b] = o[b];
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Batch norm in chunks: grid (C, chunks), a chunk being `ppc` whole planes (or all of a small channel). Partial sums per
// chunk (two-level: f32 over 64 terms, then f64), then every block adds its channel's partials in chunk order (the same
// values in every block, deterministic) and normalises its chunk. Forward statistics in one pass, shifted by the
// channel's first value (as the CPU computes them): two reads of x and one write; backward three reads and one write.
// ---------------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ double2 block_sum_d2(double a, double b, double2* sh) {
    for (int o = 16; o > 0; o /= 2) {
        a += __shfl_down_sync(0xffffffffu, a, o);
        b += __shfl_down_sync(0xffffffffu, b, o);
    }
    const unsigned lane = threadIdx.x % 32, wid = threadIdx.x / 32;
    __syncthreads();
    if (lane == 0) sh[wid] = make_double2(a, b);
    __syncthreads();
    if (threadIdx.x == 0) {
        double2 t = make_double2(0.0, 0.0);
        for (unsigned w = 0; w < blockDim.x / 32; w++) {
            t.x += sh[w].x;
            t.y += sh[w].y;
        }
        sh[32] = t;
    }
    __syncthreads();
    return sh[32];
}

// visit the elements of chunk z of channel c: f(offset)
template <class F>
__device__ __forceinline__ void chunk_each(unsigned N, unsigned C, unsigned plane, unsigned ppc, unsigned c, unsigned z, F f) {
    const unsigned n0 = z * ppc, n1 = min(N, n0 + ppc);
    if (plane >= 128) {
        for (unsigned n = n0; n < n1; n++) {
            const size_t base = ((size_t)n * C + c) * plane;
            for (unsigned j = threadIdx.x; j < plane; j += blockDim.x) f(base + j);
        }
    } else {
        const unsigned cnt = (n1 - n0) * plane;
        for (unsigned e = threadIdx.x; e < cnt; e += blockDim.x) {
            const unsigned n = n0 + e / plane;
            f(((size_t)n * C + c) * plane + (e - (n - n0) * plane));
        }
    }
}

// partials: ws[c][z] = (sum (x - k), sum (x - k)^2), k = x of the channel's first element
extern "C" __global__ void vk_bn_part(const float* __restrict__ x, double2* ws, unsigned N, unsigned C, unsigned plane, unsigned ppc) {
    __shared__ double2 sh[33];
    const unsigned c = blockIdx.x, z = blockIdx.y;
    const float k = x[(size_t)c * plane];
    Sum2 a, b;
    chunk_each(N, C, plane, ppc, c, z, [&](size_t o) {
        const float d = x[o] - k;
        a.add(d);
        b.add(d * d);
    });
    const double2 t = block_sum_d2(a.get(), b.get(), sh);
    if (threadIdx.x == 0) ws[(size_t)c * gridDim.y + z] = t;
}

extern "C" __global__ void vk_bn_apply(const float* __restrict__ x, float* y, const double2* __restrict__ ws, unsigned N, unsigned C, unsigned plane,
                                       unsigned ppc, const float* gamma, const float* beta, float eps, float momentum, float* rmean, float* rvar,
                                       float* mean_out, float* invstd_out, int relu) {
    __shared__ float ss[2];
    const unsigned c = blockIdx.x, z = blockIdx.y;
    if (threadIdx.x == 0) {
        double s = 0.0, q = 0.0;
        for (unsigned i = 0; i < gridDim.y; i++) {
            s += ws[(size_t)c * gridDim.y + i].x;
            q += ws[(size_t)c * gridDim.y + i].y;
        }
        const double m = (double)N * plane, k = (double)x[(size_t)c * plane];
        const double mu_s = s / m, mean = k + mu_s, var = fmax(q / m - mu_s * mu_s, 0.0);
        const double inv = 1.0 / sqrt(var + (double)eps);
        const float sc = (float)(inv * (gamma ? (double)gamma[c] : 1.0));
        ss[0] = sc;
        ss[1] = (float)((beta ? (double)beta[c] : 0.0) - mean * (double)sc);
        if (z == 0) {
            mean_out[c] = (float)mean;
            invstd_out[c] = (float)inv;
            if (rmean) {
                const double unbias = m > 1.0 ? m / (m - 1.0) : 1.0, mo = (double)momentum;
                rmean[c] = (float)((1.0 - mo) * (double)rmean[c] + mo * mean);
                rvar[c] = (float)((1.0 - mo) * (double)rvar[c] + mo * var * unbias);
            }
        }
    }
    __syncthreads();
    const float sc = ss[0], sf = ss[1];
    chunk_each(N, C, plane, ppc, c, z, [&](size_t o) {
        const float v = fmaf(x[o], sc, sf);  // as vk_affine
        y[o] = relu ? fmaxf(v, 0.0f) : v;
    });
}

// backward partials: (sum dy', sum dy' (x - mean))
extern "C" __global__ void vk_bn_bpart(const float* __restrict__ x, const float* __restrict__ dy, const float* __restrict__ relu_out,
                                       const float* __restrict__ mean, double2* ws, unsigned N, unsigned C, unsigned plane, unsigned ppc) {
    __shared__ double2 sh[33];
    const unsigned c = blockIdx.x, z = blockIdx.y;
    const float mu = mean[c];
    Sum2 a, b;
    chunk_each(N, C, plane, ppc, c, z, [&](size_t o) {
        float g = dy[o];
        if (relu_out && !(relu_out[o] > 0.0f)) g = 0.0f;
        a.add(g);
        b.add(g * (x[o] - mu));
    });
    const double2 t = block_sum_d2(a.get(), b.get(), sh);
    if (threadIdx.x == 0) ws[(size_t)c * gridDim.y + z] = t;
}

extern "C" __global__ void vk_bn_bapply(const float* __restrict__ x, const float* __restrict__ dy, const float* __restrict__ relu_out,
                                        const float* __restrict__ mean, const float* __restrict__ invstd, const float* __restrict__ gamma,
                                        const double2* __restrict__ ws, unsigned N, unsigned C, unsigned plane, unsigned ppc, float* dgamma, float* dbeta,
                                        float* dx) {
    __shared__ float sv[2];
    const unsigned c = blockIdx.x, z = blockIdx.y;
    if (threadIdx.x == 0) {
        double s1 = 0.0, s2 = 0.0;
        for (unsigned i = 0; i < gridDim.y; i++) {
            s1 += ws[(size_t)c * gridDim.y + i].x;
            s2 += ws[(size_t)c * gridDim.y + i].y;
        }
        sv[0] = (float)s1;
        sv[1] = (float)(s2 * (double)invstd[c]);
        if (z == 0) {
            dbeta[c] = sv[0];
            dgamma[c] = sv[1];
        }
    }
    __syncthreads();
    if (!dx) return;
    const float mu = mean[c], inv = invstd[c], kk = __fmul_rn(gamma ? gamma[c] : 1.0f, inv), m = (float)(N * plane);
    const float mdy = __fdiv_rn(sv[0], m), mdyx = __fdiv_rn(sv[1], m);
    chunk_each(N, C, plane, ppc, c, z, [&](size_t o) {
        float g = dy[o];
        if (relu_out && !(relu_out[o] > 0.0f)) g = 0.0f;
        const float xh = __fmul_rn(__fsub_rn(x[o], mu), inv);
        dx[o] = __fmul_rn(kk, __fsub_rn(__fsub_rn(g, mdy), __fmul_rn(xh, mdyx)));
    });
}

// ---------------------------------------------------------------------------------------------------------------------
// Winograd filter transforms through shared memory: a block of 256 takes 32 (m) x 32 (c) filters; their 9 taps are read
// as contiguous rows, then each thread transforms 4 filters and the (f+2)^2 outputs of 32 consecutive m are written
// together. The same arithmetic as vk_wino{2,4}_filter / _dfilter.
// ---------------------------------------------------------------------------------------------------------------------
template <int F>
__device__ __forceinline__ void filt_t(const float* __restrict__ w, float* U, unsigned M, unsigned C, int flip) {
    // a block: 32 m x 8 c filters, one a thread (m fastest, for the writes of U [NX*NX][C][M])
    constexpr int NX = F + 2;
    __shared__ float g[8][32 * 9 + 1];
    const unsigned m0 = blockIdx.x * 32, c0 = blockIdx.y * 8, tid = threadIdx.x;
    if (flip) {
        // w [C][M][9]: 8 rows (c) of 32 x 9 contiguous taps; filter (m, c) = w[c][m] rotated
        for (unsigned e = tid; e < 8 * 32 * 9; e += 256) {
            const unsigned row = e / (32 * 9), col = e - row * (32 * 9), c = c0 + row, m = m0 + col / 9;
            if (c < C && m < M) g[row][(col / 9) * 9 + 8 - col % 9] = w[((size_t)c * M + m0) * 9 + col];
        }
    } else {
        // w [M][C][9]: 32 rows (m) of 8 x 9 contiguous taps
        for (unsigned e = tid; e < 32 * 8 * 9; e += 256) {
            const unsigned row = e / (8 * 9), col = e - row * (8 * 9), m = m0 + row, c = c0 + col / 9;
            if (m < M && c < C) g[col / 9][row * 9 + col % 9] = w[((size_t)m * C + c0) * 9 + col];
        }
    }
    __syncthreads();
    const unsigned ml = tid % 32, cl = tid / 32, m = m0 + ml, c = c0 + cl;
    if (m >= M || c >= C) return;
    float gg[3][3];
#pragma unroll
    for (int u = 0; u < 9; u++) gg[u / 3][u % 3] = g[cl][ml * 9 + u];
    float t[NX][3];
#pragma unroll
    for (int j = 0; j < 3; j++) {
        const float col[3] = {gg[0][j], gg[1][j], gg[2][j]};
        float o[NX];
        if (F == 4) g6(col, o); else g4(col, o);
#pragma unroll
        for (int a = 0; a < NX; a++) t[a][j] = o[a];
    }
    const size_t s = (size_t)C * M;
    float* up = U + (size_t)c * M + m;
#pragma unroll
    for (int a = 0; a < NX; a++) {
        float o[NX];
        if (F == 4) g6(t[a], o); else g4(t[a], o);
#pragma unroll
        for (int b = 0; b < NX; b++) up[(a * NX + b) * s] = o[b];
    }
}

template <int F>
__device__ __forceinline__ void dfilt_t(const float* __restrict__ dU, float* dw, unsigned M, unsigned C) {
    // a block: 8 m x 32 c filters, one a thread (c fastest, for the reads of dU [NX*NX][M][C])
    constexpr int NX = F + 2;
    __shared__ float g[8][32 * 9 + 1];
    const unsigned m0 = blockIdx.x * 8, c0 = blockIdx.y * 32, tid = threadIdx.x;
    const unsigned cl = tid % 32, ml = tid / 32, c = c0 + cl, m = m0 + ml;
    const size_t s = (size_t)M * C;
    if (m < M && c < C) {
        const float* up = dU + (size_t)m * C + c;
        float u[NX][NX];
#pragma unroll
        for (int a = 0; a < NX * NX; a++) u[a / NX][a % NX] = __ldg(up + a * s);
        float t[3][NX];
#pragma unroll
        for (int b = 0; b < NX; b++) {
            float col[NX], o[3];
#pragma unroll
            for (int a = 0; a < NX; a++) col[a] = u[a][b];
            if (F == 4) gt6(col, o); else gt4(col, o);
#pragma unroll
            for (int a = 0; a < 3; a++) t[a][b] = o[a];
        }
#pragma unroll
        for (int a = 0; a < 3; a++) {
            float o[3];
            if (F == 4) gt6(t[a], o); else gt4(t[a], o);
#pragma unroll
            for (int b = 0; b < 3; b++) g[ml][cl * 9 + a * 3 + b] = o[b];
        }
    }
    __syncthreads();
    // 8 rows (m) of 32 filters x 9 taps, contiguous in dw [M][C][9]
    for (unsigned e = tid; e < 8 * 32 * 9; e += 256) {
        const unsigned row = e / (32 * 9), col = e - row * (32 * 9), mm = m0 + row, cc = c0 + col / 9;
        if (mm < M && cc < C) dw[((size_t)mm * C + c0) * 9 + col] = g[row][col];
    }
}

extern "C" __global__ void __launch_bounds__(256) vk_wino4_filter_t(const float* __restrict__ w, float* U, unsigned M, unsigned C, int flip) { filt_t<4>(w, U, M, C, flip); }
extern "C" __global__ void __launch_bounds__(256) vk_wino2_filter_t(const float* __restrict__ w, float* U, unsigned M, unsigned C, int flip) { filt_t<2>(w, U, M, C, flip); }
extern "C" __global__ void __launch_bounds__(256) vk_wino4_dfilter_t(const float* __restrict__ dU, float* dw, unsigned M, unsigned C) { dfilt_t<4>(dU, dw, M, C); }
extern "C" __global__ void __launch_bounds__(256) vk_wino2_dfilter_t(const float* __restrict__ dU, float* dw, unsigned M, unsigned C) { dfilt_t<2>(dU, dw, M, C); }

// ---------------------------------------------------------------------------------------------------------------------
// Batch norm, a warp per (channel, chunk): a chunk is `len` consecutive values of the channel in (n, h, w) order, read
// as float4 when planes are a multiple of 4. Partials: two-level sums per lane, then a fixed-order warp sum in f64; the
// warps that apply a channel all add its partials the same way (deterministic, the same values everywhere).
// ---------------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ double warp_sum_d(double v) {
    for (int o = 16; o > 0; o /= 2) v += __shfl_down_sync(0xffffffffu, v, o);
    return __shfl_sync(0xffffffffu, v, 0);
}

// call f(offset of value e, e) for the values of chunk z in this lane: groups of 4 when vec
template <class F>
__device__ __forceinline__ void bn_lane_each(unsigned C, unsigned plane, unsigned cnt, unsigned len, unsigned c, unsigned z, bool vec, F f) {
    const unsigned lane = threadIdx.x % 32, e0 = z * len, e1 = min(cnt, e0 + len);
    if (vec) {
        for (unsigned e = e0 + lane * 4; e < e1; e += 128) {
            const unsigned n = e / plane;
            f(((size_t)n * C + c) * plane + (e - n * plane), 4);
        }
    } else {
        for (unsigned e = e0 + lane; e < e1; e += 32) {
            const unsigned n = e / plane;
            f(((size_t)n * C + c) * plane + (e - n * plane), 1);
        }
    }
}

// the channel's partials summed in a fixed order by every lane of the warp
__device__ __forceinline__ double2 bn_total(const double2* ws, unsigned c, unsigned chunks) {
    const unsigned lane = threadIdx.x % 32;
    double a = 0.0, b = 0.0;
    for (unsigned i = lane; i < chunks; i += 32) {
        a += ws[(size_t)c * chunks + i].x;
        b += ws[(size_t)c * chunks + i].y;
    }
    return make_double2(warp_sum_d(a), warp_sum_d(b));
}

// The lane's values of chunk z in rounds of 64 (16 float4, or 64 singles): f(offset, count) for each piece, then
// fold() after each round. The folds sit at a fixed place outside the per-value code: a per-value "fold every 64" test
// becomes predicated f64 work on every value (slow where f64 runs at 1/32 rate).
template <class F, class G>
__device__ __forceinline__ void bn_rounds(unsigned C, unsigned plane, unsigned cnt, unsigned len, unsigned c, unsigned z, bool vec, F f, G fold) {
    const unsigned lane = threadIdx.x % 32, e0 = z * len, e1 = min(cnt, e0 + len);
    const unsigned step = vec ? 128 : 32, per = vec ? 4 : 1;
    for (unsigned r = e0; r < e1; r += 64 * 32) {
#pragma unroll 4
        for (unsigned j = 0; j < 64 / 4; j++) {
            if (vec) {
                const unsigned e = r + lane * 4 + j * step;
                if (e < e1) {
                    const unsigned n = e / plane;
                    f(((size_t)n * C + c) * plane + (e - n * plane), 4);
                }
            } else {
#pragma unroll
                for (unsigned q = 0; q < 4; q++) {
                    const unsigned e = r + lane + (j * 4 + q) * step;
                    if (e < e1) {
                        const unsigned n = e / plane;
                        f(((size_t)n * C + c) * plane + (e - n * plane), 1);
                    }
                }
            }
        }
        (void)per;
        fold();
    }
}

extern "C" __global__ void vk_bn_wpart(const float* __restrict__ x, double2* ws, unsigned C, unsigned plane, unsigned cnt, unsigned len,
                                       unsigned chunks, int vec) {
    const unsigned w = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (w >= C * chunks) return;
    const unsigned c = w / chunks, z = w % chunks;
    const float k = __ldg(x + (size_t)c * plane);
    float a = 0.0f, b = 0.0f;
    double ta = 0.0, tb = 0.0;
    bn_rounds(C, plane, cnt, len, c, z, vec, [&](size_t o, int n) {
        if (n == 4) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(x + o));
            const float d[4] = {v.x - k, v.y - k, v.z - k, v.w - k};
#pragma unroll
            for (int i = 0; i < 4; i++) {
                a += d[i];
                b += d[i] * d[i];
            }
        } else {
            const float d = __ldg(x + o) - k;
            a += d;
            b += d * d;
        }
    }, [&] {
        ta += (double)a;
        tb += (double)b;
        a = b = 0.0f;
    });
    const double sa = warp_sum_d(ta), sb = warp_sum_d(tb);
    if (threadIdx.x % 32 == 0) ws[w] = make_double2(sa, sb);
}

extern "C" __global__ void vk_bn_wapply(const float* __restrict__ x, float* y, const double2* __restrict__ ws, unsigned C, unsigned plane, unsigned cnt,
                                        unsigned len, unsigned chunks, int vec, const float* gamma, const float* beta, float eps, float momentum,
                                        float* rmean, float* rvar, float* mean_out, float* invstd_out, int relu) {
    const unsigned w = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (w >= C * chunks) return;
    const unsigned c = w / chunks, z = w % chunks;
    const double2 t = bn_total(ws, c, chunks);
    const double m = (double)cnt, k = (double)__ldg(x + (size_t)c * plane);
    const double mu_s = t.x / m, mean = k + mu_s, var = fmax(t.y / m - mu_s * mu_s, 0.0);
    const double inv = 1.0 / sqrt(var + (double)eps);
    const float sc = (float)(inv * (gamma ? (double)gamma[c] : 1.0));
    const float sf = (float)((beta ? (double)beta[c] : 0.0) - mean * (double)sc);
    if (z == 0 && threadIdx.x % 32 == 0) {
        mean_out[c] = (float)mean;
        invstd_out[c] = (float)inv;
        if (rmean) {
            const double unbias = m > 1.0 ? m / (m - 1.0) : 1.0, mo = (double)momentum;
            rmean[c] = (float)((1.0 - mo) * (double)rmean[c] + mo * mean);
            rvar[c] = (float)((1.0 - mo) * (double)rvar[c] + mo * var * unbias);
        }
    }
    bn_lane_each(C, plane, cnt, len, c, z, vec, [&](size_t o, int n) {
        if (n == 4) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(x + o));
            float4 r = make_float4(fmaf(v.x, sc, sf), fmaf(v.y, sc, sf), fmaf(v.z, sc, sf), fmaf(v.w, sc, sf));
            if (relu) r = make_float4(fmaxf(r.x, 0.0f), fmaxf(r.y, 0.0f), fmaxf(r.z, 0.0f), fmaxf(r.w, 0.0f));
            *reinterpret_cast<float4*>(y + o) = r;
        } else {
            const float r = fmaf(__ldg(x + o), sc, sf);
            y[o] = relu ? fmaxf(r, 0.0f) : r;
        }
    });
}

// the masked gradient: dy where the fused relu passed, else 0
__device__ __forceinline__ float bn_g(float g, const float* relu_out, size_t o) { return (relu_out && !(__ldg(relu_out + o) > 0.0f)) ? 0.0f : g; }

extern "C" __global__ void vk_bn_wbpart(const float* __restrict__ x, const float* __restrict__ dy, const float* __restrict__ relu_out,
                                        const float* __restrict__ mean, double2* ws, unsigned C, unsigned plane, unsigned cnt, unsigned len,
                                        unsigned chunks, int vec) {
    const unsigned w = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (w >= C * chunks) return;
    const unsigned c = w / chunks, z = w % chunks;
    const float mu = mean[c];
    float a = 0.0f, b = 0.0f;
    double ta = 0.0, tb = 0.0;
    bn_rounds(C, plane, cnt, len, c, z, vec, [&](size_t o, int n) {
        if (n == 4) {
            const float4 xv = __ldg(reinterpret_cast<const float4*>(x + o)), gv = __ldg(reinterpret_cast<const float4*>(dy + o));
            float4 rv = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            if (relu_out) rv = __ldg(reinterpret_cast<const float4*>(relu_out + o));
            const float xs[4] = {xv.x, xv.y, xv.z, xv.w}, gs[4] = {gv.x, gv.y, gv.z, gv.w}, rs[4] = {rv.x, rv.y, rv.z, rv.w};
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const float g = rs[i] > 0.0f ? gs[i] : 0.0f;
                a += g;
                b += g * (xs[i] - mu);
            }
        } else {
            const float g = bn_g(__ldg(dy + o), relu_out, o);
            a += g;
            b += g * (__ldg(x + o) - mu);
        }
    }, [&] {
        ta += (double)a;
        tb += (double)b;
        a = b = 0.0f;
    });
    const double sa = warp_sum_d(ta), sb = warp_sum_d(tb);
    if (threadIdx.x % 32 == 0) ws[w] = make_double2(sa, sb);
}

extern "C" __global__ void vk_bn_wbapply(const float* __restrict__ x, const float* __restrict__ dy, const float* __restrict__ relu_out,
                                         const float* __restrict__ mean, const float* __restrict__ invstd, const float* __restrict__ gamma,
                                         const double2* __restrict__ ws, unsigned C, unsigned plane, unsigned cnt, unsigned len, unsigned chunks,
                                         int vec, float* dgamma, float* dbeta, float* dx) {
    const unsigned w = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (w >= C * chunks) return;
    const unsigned c = w / chunks, z = w % chunks;
    const double2 t = bn_total(ws, c, chunks);
    const float s1 = (float)t.x, s2 = (float)(t.y * (double)invstd[c]);
    if (z == 0 && threadIdx.x % 32 == 0) {
        dbeta[c] = s1;
        dgamma[c] = s2;
    }
    if (!dx) return;
    const float m = (float)cnt, mu = mean[c], inv = invstd[c], kk = __fmul_rn(gamma ? gamma[c] : 1.0f, inv);
    const float mdy = __fdiv_rn(s1, m), mdyx = __fdiv_rn(s2, m);
    bn_lane_each(C, plane, cnt, len, c, z, vec, [&](size_t o, int n) {
        if (n == 4) {
            const float4 xv = __ldg(reinterpret_cast<const float4*>(x + o)), gv = __ldg(reinterpret_cast<const float4*>(dy + o));
            const float xs[4] = {xv.x, xv.y, xv.z, xv.w}, gs[4] = {gv.x, gv.y, gv.z, gv.w};
            float r[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const float g = bn_g(gs[i], relu_out, o + i);
                const float xh = __fmul_rn(__fsub_rn(xs[i], mu), inv);
                r[i] = __fmul_rn(kk, __fsub_rn(__fsub_rn(g, mdy), __fmul_rn(xh, mdyx)));
            }
            *reinterpret_cast<float4*>(dx + o) = make_float4(r[0], r[1], r[2], r[3]);
        } else {
            const float g = bn_g(__ldg(dy + o), relu_out, o);
            const float xh = __fmul_rn(__fsub_rn(__ldg(x + o), mu), inv);
            dx[o] = __fmul_rn(kk, __fsub_rn(__fsub_rn(g, mdy), __fmul_rn(xh, mdyx)));
        }
    });
}

// ---------------------------------------------------------------------------------------------------------------------
// Plain GEMM, y[z] [M][N] = at[z]^T [K][M] . x[z] [K][N] for z = blockIdx.z (the batch strides in elements), M and N
// multiples of 4 and every row 16-byte aligned: float4 global loads straight into shared memory (no offset table),
// fragments double-buffered in registers, one barrier per K tile. FOLD: the two-level sums of conv_igemm (each output
// adds its k terms in order from 0 within each 64, then joins the total): the same bits as vk_bgemm_*.
// ---------------------------------------------------------------------------------------------------------------------
template <int BM, int BN, int TM, int TN, int BK, bool FOLD>
__device__ __forceinline__ void gemm_tn(const float* __restrict__ at, const float* __restrict__ x, float* __restrict__ y, unsigned M, unsigned N,
                                        unsigned K, size_t abs, size_t xbs, size_t ybs) {
    constexpr int NT = (BM / TM) * (BN / TN);
    constexpr int A4 = BK * BM / 4 / NT, B4 = BK * BN / 4 / NT;  // float4 loads a thread makes per tile
    static_assert(A4 >= 1 && B4 >= 1 && 64 % BK == 0, "tile shape");
    __shared__ __align__(16) float As[2][BK][BM];
    __shared__ __align__(16) float Bs[2][BK][BN];
    const unsigned z = blockIdx.z, tid = threadIdx.x, tx = tid % (BN / TN), ty = tid / (BN / TN);
    const unsigned m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    at += z * abs;
    x += z * xbs;
    y += z * ybs;
    // loader: float4 index f -> (row f / (B/4), column 4 * (f % (B/4)))
    float4 ra[A4], rb[B4];
    auto load = [&](unsigned kt) {
#pragma unroll
        for (int i = 0; i < A4; i++) {
            const unsigned f = tid + i * NT, r = f / (BM / 4), cc = (f % (BM / 4)) * 4, k = kt + r, m = m0 + cc;
            ra[i] = (k < K && m < M) ? __ldg(reinterpret_cast<const float4*>(at + (size_t)k * M + m)) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int i = 0; i < B4; i++) {
            const unsigned f = tid + i * NT, r = f / (BN / 4), cc = (f % (BN / 4)) * 4, k = kt + r, n = n0 + cc;
            rb[i] = (k < K && n < N) ? __ldg(reinterpret_cast<const float4*>(x + (size_t)k * N + n)) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    auto store = [&](int buf) {
#pragma unroll
        for (int i = 0; i < A4; i++) {
            const unsigned f = tid + i * NT;
            *reinterpret_cast<float4*>(&As[buf][f / (BM / 4)][(f % (BM / 4)) * 4]) = ra[i];
        }
#pragma unroll
        for (int i = 0; i < B4; i++) {
            const unsigned f = tid + i * NT;
            *reinterpret_cast<float4*>(&Bs[buf][f / (BN / 4)][(f % (BN / 4)) * 4]) = rb[i];
        }
    };
    float acc[TM][TN], tot_[FOLD ? TM : 1][FOLD ? TN : 1];
    float (&tot)[TM][TN] = *reinterpret_cast<float (*)[TM][TN]>(FOLD ? (float*)tot_ : (float*)acc);
#pragma unroll
    for (int i = 0; i < TM; i++)
#pragma unroll
        for (int j = 0; j < TN; j++) acc[i][j] = tot[i][j] = 0.0f;
    load(0);
    store(0);
    __syncthreads();
    int buf = 0;
    float fa[2][TM], fb[2][TN];
    auto frag = [&](int s, int kk) {
#pragma unroll
        for (int i = 0; i < TM; i += 4) *reinterpret_cast<float4*>(&fa[s][i]) = *reinterpret_cast<const float4*>(&As[buf][kk][row_of<BM, TM>(ty, i)]);
#pragma unroll
        for (int j = 0; j < TN; j += 4) *reinterpret_cast<float4*>(&fb[s][j]) = *reinterpret_cast<const float4*>(&Bs[buf][kk][row_of<BN, TN>(tx, j)]);
    };
    for (unsigned kt = 0; kt < K; kt += BK) {
        const bool more = kt + BK < K;
        if (more) load(kt + BK);
        frag(0, 0);
#pragma unroll
        for (int kk = 0; kk < BK; kk++) {
            if (kk + 1 < BK) frag((kk + 1) & 1, kk + 1);
#pragma unroll
            for (int i = 0; i < TM; i++)
#pragma unroll
                for (int j = 0; j < TN; j++) acc[i][j] = fmaf(fa[kk & 1][i], fb[kk & 1][j], acc[i][j]);
        }
        if (more) store(buf ^ 1);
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
#pragma unroll
    for (int i = 0; i < TM; i++) {
        const unsigned m = m0 + row_of<BM, TM>(ty, i);
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < TN; j += 4) {
            const unsigned n = n0 + row_of<BN, TN>(tx, j);
            // + 0: as the conv kernels' zero bias (-0 becomes +0), so the bits match vk_bgemm_* even for exact zeros
            if (n < N)
                *reinterpret_cast<float4*>(y + (size_t)m * N + n) =
                    make_float4(tot[i][j] + 0.0f, tot[i][j + 1] + 0.0f, tot[i][j + 2] + 0.0f, tot[i][j + 3] + 0.0f);
        }
    }
}

#define GEMM_PARAMS const float* __restrict__ at, const float* __restrict__ x, float* __restrict__ y, unsigned M, unsigned N, unsigned K, \
    unsigned abs, unsigned xbs, unsigned ybs
#define GEMM_ARGS at, x, y, M, N, K, abs, xbs, ybs
// two-level (the bits of vk_bgemm_*)
extern "C" __global__ void __launch_bounds__(256) vk_gemm_128x128(GEMM_PARAMS) { gemm_tn<128, 128, 8, 8, 8, true>(GEMM_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_gemm_64x128(GEMM_PARAMS) { gemm_tn<64, 128, 4, 8, 16, true>(GEMM_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_gemm_128x64(GEMM_PARAMS) { gemm_tn<128, 64, 8, 4, 16, true>(GEMM_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_gemm_64x64(GEMM_PARAMS) { gemm_tn<64, 64, 4, 4, 16, true>(GEMM_ARGS); }
extern "C" __global__ void __launch_bounds__(128) vk_gemm_64x128t(GEMM_PARAMS) { gemm_tn<64, 128, 8, 8, 8, true>(GEMM_ARGS); }
extern "C" __global__ void __launch_bounds__(128) vk_gemm_128x64t(GEMM_PARAMS) { gemm_tn<128, 64, 8, 8, 8, true>(GEMM_ARGS); }
// single-level
extern "C" __global__ void __launch_bounds__(256) vk_gemm1_128x128(GEMM_PARAMS) { gemm_tn<128, 128, 8, 8, 8, false>(GEMM_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_gemm1_64x128(GEMM_PARAMS) { gemm_tn<64, 128, 4, 8, 16, false>(GEMM_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_gemm1_128x64(GEMM_PARAMS) { gemm_tn<128, 64, 8, 4, 16, false>(GEMM_ARGS); }
extern "C" __global__ void __launch_bounds__(256) vk_gemm1_64x64(GEMM_PARAMS) { gemm_tn<64, 64, 4, 4, 16, false>(GEMM_ARGS); }
extern "C" __global__ void __launch_bounds__(128) vk_gemm1_64x128t(GEMM_PARAMS) { gemm_tn<64, 128, 8, 8, 8, false>(GEMM_ARGS); }
extern "C" __global__ void __launch_bounds__(128) vk_gemm1_128x64t(GEMM_PARAMS) { gemm_tn<128, 64, 8, 8, 8, false>(GEMM_ARGS); }

// ---------------------------------------------------------------------------------------------------------------------
// Tile-major Winograd transforms for the filter gradient: V^T [NX*NX][Tp][C] and D^T [NX*NX][Tp][M] (channel fastest),
// rows T..Tp-1 zero, so dU[xi] = D^T[xi]^T . V^T[xi] is a plain GEMM (vk_gemm_*) that splits K = Tp evenly. Generated
// from vk_wino{4,2}_{in,dy} with the same arithmetic per element.
// ---------------------------------------------------------------------------------------------------------------------
extern "C" __global__ void vk_wino4_in_t(const float* __restrict__ x, float* __restrict__ V, unsigned C, unsigned H, unsigned W,
                                       unsigned th, unsigned tw, unsigned T, unsigned Tp, unsigned ph, unsigned pw, unsigned total) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        const unsigned t = i / C, c = i - t * C;
        if (t >= T) {
#pragma unroll
            for (int e = 0; e < 36; e++) V[(size_t)e * C * Tp + (size_t)t * C + c] = 0.0f;
            continue;
        }
        const unsigned b = t / (th * tw), r = t - b * th * tw, ty = r / tw, tx = r - ty * tw;
        const int y0 = (int)(4 * ty) - (int)ph, x0 = (int)(4 * tx) - (int)pw;
        const float* xp = x + ((size_t)b * C + c) * H * W;
        float d[6][6];
#pragma unroll
        for (int u = 0; u < 6; u++)
#pragma unroll
            for (int v = 0; v < 6; v++) {
                const int yy = y0 + u, xx = x0 + v;
                d[u][v] = ((unsigned)yy < H && (unsigned)xx < W) ? __ldg(xp + yy * (int)W + xx) : 0.0f;
            }
        float e[6][6];
#pragma unroll
        for (int v = 0; v < 6; v++) {
            float col[6], o[6];
#pragma unroll
            for (int u = 0; u < 6; u++) col[u] = d[u][v];
            bt6(col, o);
#pragma unroll
            for (int u = 0; u < 6; u++) e[u][v] = o[u];
        }
        const size_t s = (size_t)C * Tp;
        float* vp = V + (size_t)t * C + c;
#pragma unroll
        for (int u = 0; u < 6; u++) {
            float o[6];
            bt6(e[u], o);
#pragma unroll
            for (int v = 0; v < 6; v++) vp[(u * 6 + v) * s] = o[v];
        }
    }
}

extern "C" __global__ void vk_wino4_dy_t(const float* __restrict__ dy, float* __restrict__ D, unsigned M, unsigned OH, unsigned OW,
                                       unsigned th, unsigned tw, unsigned T, unsigned Tp, unsigned total) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        const unsigned t = i / M, m = i - t * M;
        if (t >= T) {
#pragma unroll
            for (int e = 0; e < 36; e++) D[(size_t)e * M * Tp + (size_t)t * M + m] = 0.0f;
            continue;
        }
        const unsigned b = t / (th * tw), r = t - b * th * tw, ty = r / tw, tx = r - ty * tw;
        const float* p = dy + ((size_t)b * M + m) * OH * OW;
        float q[4][4];
#pragma unroll
        for (int u = 0; u < 4; u++)
#pragma unroll
            for (int v = 0; v < 4; v++) {
                const unsigned yy = 4 * ty + u, xx = 4 * tx + v;
                q[u][v] = (yy < OH && xx < OW) ? __ldg(p + yy * OW + xx) : 0.0f;
            }
        float e[6][4];  // A q, column by column
#pragma unroll
        for (int v = 0; v < 4; v++) {
            const float col[4] = {q[0][v], q[1][v], q[2][v], q[3][v]};
            float o[6];
            a6(col, o);
#pragma unroll
            for (int u = 0; u < 6; u++) e[u][v] = o[u];
        }
        const size_t s = (size_t)M * Tp;
        float* dp = D + (size_t)t * M + m;
#pragma unroll
        for (int u = 0; u < 6; u++) {  // (A q) A^T, row by row
            float o[6];
            a6(e[u], o);
#pragma unroll
            for (int v = 0; v < 6; v++) dp[(u * 6 + v) * s] = o[v];
        }
    }
}

extern "C" __global__ void vk_wino2_in_t(const float* __restrict__ x, float* __restrict__ V, unsigned C, unsigned H, unsigned W,
                                       unsigned th, unsigned tw, unsigned T, unsigned Tp, unsigned ph, unsigned pw, unsigned total) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        const unsigned t = i / C, c = i - t * C;
        if (t >= T) {
#pragma unroll
            for (int e = 0; e < 16; e++) V[(size_t)e * C * Tp + (size_t)t * C + c] = 0.0f;
            continue;
        }
        const unsigned b = t / (th * tw), r = t - b * th * tw, ty = r / tw, tx = r - ty * tw;
        const int y0 = (int)(2 * ty) - (int)ph, x0 = (int)(2 * tx) - (int)pw;
        const float* xp = x + ((size_t)b * C + c) * H * W;
        float d[4][4];
#pragma unroll
        for (int u = 0; u < 4; u++)
#pragma unroll
            for (int v = 0; v < 4; v++) {
                const int yy = y0 + u, xx = x0 + v;
                d[u][v] = ((unsigned)yy < H && (unsigned)xx < W) ? __ldg(xp + yy * (int)W + xx) : 0.0f;
            }
        float e[4][4];
#pragma unroll
        for (int v = 0; v < 4; v++) {
            const float col[4] = {d[0][v], d[1][v], d[2][v], d[3][v]};
            float o[4];
            bt4(col, o);
#pragma unroll
            for (int u = 0; u < 4; u++) e[u][v] = o[u];
        }
        const size_t s = (size_t)C * Tp;
        float* vp = V + (size_t)t * C + c;
#pragma unroll
        for (int u = 0; u < 4; u++) {
            float o[4];
            bt4(e[u], o);
#pragma unroll
            for (int v = 0; v < 4; v++) vp[(u * 4 + v) * s] = o[v];
        }
    }
}

extern "C" __global__ void vk_wino2_dy_t(const float* __restrict__ dy, float* __restrict__ D, unsigned M, unsigned OH, unsigned OW,
                                       unsigned th, unsigned tw, unsigned T, unsigned Tp, unsigned total) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += gridDim.x * blockDim.x) {
        const unsigned t = i / M, m = i - t * M;
        if (t >= T) {
#pragma unroll
            for (int e = 0; e < 16; e++) D[(size_t)e * M * Tp + (size_t)t * M + m] = 0.0f;
            continue;
        }
        const unsigned b = t / (th * tw), r = t - b * th * tw, ty = r / tw, tx = r - ty * tw;
        const float* p = dy + ((size_t)b * M + m) * OH * OW;
        float q[2][2];
#pragma unroll
        for (int u = 0; u < 2; u++)
#pragma unroll
            for (int v = 0; v < 2; v++) {
                const unsigned yy = 2 * ty + u, xx = 2 * tx + v;
                q[u][v] = (yy < OH && xx < OW) ? __ldg(p + yy * OW + xx) : 0.0f;
            }
        float e[4][2];
#pragma unroll
        for (int v = 0; v < 2; v++) {
            const float col[2] = {q[0][v], q[1][v]};
            float o[4];
            a4(col, o);
#pragma unroll
            for (int u = 0; u < 4; u++) e[u][v] = o[u];
        }
        const size_t s = (size_t)M * Tp;
        float* dp = D + (size_t)t * M + m;
#pragma unroll
        for (int u = 0; u < 4; u++) {
            float o[4];
            a4(e[u], o);
#pragma unroll
            for (int v = 0; v < 4; v++) dp[(u * 4 + v) * s] = o[v];
        }
    }
}
