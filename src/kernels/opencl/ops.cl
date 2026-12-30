// vanilla-core's OpenCL kernels (AMD Radeon / Vega and other OpenCL GPUs). Compiled by the driver at run time without
// -cl-fast-relaxed-math or -cl-mad-enable: the rounding is the source's (fma only where written).

// Activation codes, as the CPU, CUDA and Metal kernels: 0 none, 1 relu, 2 relu6, 3 leaky(a), 4 clip(a, b), 5 sigmoid,
// 6 tanh, 7 gelu (erf), 8 erf, 9 silu, 10 hard sigmoid(a, b), 11 hard swish.

// erf exactly as the CPU's (kernels::activation::erf_f32)
float erfc_abs(float ax) {
    float t = 1.0f / (1.0f + 0.5f * ax);
    float p = 0.17087277f;
    p = p * t - 0.8221522f;
    p = p * t + 1.4885159f;
    p = p * t - 1.1352039f;
    p = p * t + 0.27886807f;
    p = p * t - 0.18628806f;
    p = p * t + 0.09678418f;
    p = p * t + 0.37409196f;
    p = p * t + 1.0000237f;
    p = p * t - 1.2655122f;
    return t * exp(-ax * ax + p);
}
float erf_v(float x) {
    float ax = fabs(x), z = x * x;
    if (ax < 0.5f) return x * (1.1283791671f + z * (-0.3761264f + z * (0.11283792f + z * (-0.02686617f + z * 0.005223977f))));
    return copysign(1.0f - erfc_abs(ax), x);
}

float act(float x, uint code, float a, float b) {
    switch (code) {
    case 0: return x;
    case 1: return isnan(x) ? 0.0f : fmax(x, 0.0f);
    case 2: return isnan(x) ? x : fmin(fmax(x, 0.0f), 6.0f);
    case 3: return x >= 0.0f ? x : a * x;
    case 4: return x < a ? a : (x > b ? b : x);
    case 5: return 1.0f / (1.0f + exp(-x));
    case 6: return tanh(x);
    case 7: return 0.5f * x * (1.0f + erf_v(x * 0.70710678118654752f));
    case 8: return erf_v(x);
    case 9: return x / (1.0f + exp(-x));
    case 10: return fmin(fmax(a * x + b, 0.0f), 1.0f);
    case 11: return x * fmin(fmax(x * (1.0f / 6.0f) + 0.5f, 0.0f), 1.0f);
    default: return x;
    }
}

typedef struct { uint c1; float a1, b1; uint c2; float a2, b2; } Act2;

__kernel void unary(__global const float* x, __global float* y, uint n, uint code, float a, float b) {
    uint i = get_global_id(0);
    if (i < n) y[i] = act(x[i], code, a, b);
}

__kernel void affine(__global const float* x, __global float* y, __global const float* scale, __global const float* shift, uint total, uint c, uint hw, uint relu) {
    uint i = get_global_id(0);
    if (i >= total) return;
    uint ch = (i / hw) % c;
    y[i] = act(fma(x[i], scale[ch], shift[ch]), relu, 0.0f, 0.0f);
}

float bin(float a, float b, uint op) {
    switch (op) {
    case 0: return a + b;
    case 1: return a - b;
    case 2: return a * b;
    default: return a / b;
    }
}

__kernel void binary_same(__global const float* a, __global const float* b, __global float* y, uint op, uint n) {
    uint i = get_global_id(0);
    if (i < n) y[i] = bin(a[i], b[i], op);
}

typedef struct { uint op, n, d1, d2, d3; uint sa[4]; uint sb[4]; } Bin4;
__kernel void binary4(__global const float* a, __global const float* b, __global float* y, Bin4 p) {
    uint i = get_global_id(0);
    if (i >= p.n) return;
    uint i3 = i % p.d3, r = i / p.d3;
    uint i2 = r % p.d2; r /= p.d2;
    uint i1 = r % p.d1, i0 = r / p.d1;
    y[i] = bin(a[i0 * p.sa[0] + i1 * p.sa[1] + i2 * p.sa[2] + i3 * p.sa[3]], b[i0 * p.sb[0] + i1 * p.sb[1] + i2 * p.sb[2] + i3 * p.sb[3]], p.op);
}

__kernel void concat_part(__global const float* x, __global float* y, uint n, uint inner_x, uint inner_y, uint off) {
    uint i = get_global_id(0);
    if (i >= n) return;
    uint o = i / inner_x, r = i % inner_x;
    y[o * inner_y + off + r] = x[i];
}

__kernel void pad(__global const float* x, __global float* y, uint n, uint h, uint w, uint oh, uint ow, uint by, uint bx, float fill) {
    uint i = get_global_id(0);
    if (i >= n) return;
    uint ox = i % ow, r = i / ow;
    uint oy = r % oh, pl = r / oh;
    int iy = (int)oy - (int)by, ix = (int)ox - (int)bx;
    y[i] = (iy >= 0 && ix >= 0 && iy < (int)h && ix < (int)w) ? x[(pl * h + iy) * w + ix] : fill;
}

typedef struct { uint n, h, w, oh, ow, kh, kw, sy, sx, py, px, count_pad; } Pool;
__kernel void maxpool(__global const float* x, __global float* y, Pool p) {
    uint i = get_global_id(0);
    if (i >= p.n) return;
    uint ox = i % p.ow, r = i / p.ow;
    uint oy = r % p.oh, pl = r / p.oh;
    float m = -INFINITY;
    int nan_seen = 0;
    for (uint ky = 0; ky < p.kh; ky++) {
        int iy = (int)(oy * p.sy + ky) - (int)p.py;
        if (iy < 0 || iy >= (int)p.h) continue;
        for (uint kx = 0; kx < p.kw; kx++) {
            int ix = (int)(ox * p.sx + kx) - (int)p.px;
            if (ix < 0 || ix >= (int)p.w) continue;
            float v = x[(pl * p.h + iy) * p.w + ix];
            if (isnan(v)) nan_seen = 1;
            else if (v > m) m = v;
        }
    }
    y[i] = nan_seen ? NAN : m;
}

__kernel void avgpool(__global const float* x, __global float* y, Pool p) {
    uint i = get_global_id(0);
    if (i >= p.n) return;
    uint ox = i % p.ow, r = i / p.ow;
    uint oy = r % p.oh, pl = r / p.oh;
    float s = 0.0f;
    uint cnt = 0;
    for (uint ky = 0; ky < p.kh; ky++) {
        int iy = (int)(oy * p.sy + ky) - (int)p.py;
        for (uint kx = 0; kx < p.kw; kx++) {
            int ix = (int)(ox * p.sx + kx) - (int)p.px;
            int in = iy >= 0 && iy < (int)p.h && ix >= 0 && ix < (int)p.w;
            int padded = iy < (int)(p.h + p.py) && ix < (int)(p.w + p.px);
            if (in) { s += x[(pl * p.h + iy) * p.w + ix]; cnt++; }
            else if (p.count_pad && padded) cnt++;
        }
    }
    y[i] = s / (float)max(cnt, 1u);
}

// mean of each plane: one 64-item group per plane, partial sums reduced in a fixed tree
__kernel void plane_mean(__global const float* x, __global float* y, uint planes, uint hw) {
    __local float sh[64];
    uint pl = get_group_id(0), l = get_local_id(0);
    if (pl >= planes) return;
    __global const float* p = x + pl * hw;
    float s = 0.0f;
    for (uint k = l; k < hw; k += 64) s += p[k];
    sh[l] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint w = 32; w > 0; w >>= 1) {
        if (l < w) sh[l] += sh[l + w];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (l == 0) y[pl] = sh[0] / (float)hw;
}

__kernel void upsample_nn(__global const float* x, __global float* y, uint n, uint h, uint w, uint fh, uint fw) {
    uint i = get_global_id(0);
    if (i >= n) return;
    uint ow = w * fw, oh = h * fh;
    uint ox = i % ow, r = i / ow;
    uint oy = r % oh, pl = r / oh;
    y[i] = x[(pl * h + oy / fh) * w + ox / fw];
}

__kernel void slice(__global const float* x, __global float* y, uint n, uint ax_in, uint ax_out, uint start) {
    uint i = get_global_id(0);
    if (i >= n) return;
    uint o = i / ax_out, r = i % ax_out;
    y[i] = x[o * ax_in + start + r];
}

typedef struct { uint n; uint d[6]; uint s[6]; } Perm;
__kernel void permute6(__global const float* x, __global float* y, Perm p) {
    uint i = get_global_id(0);
    if (i >= p.n) return;
    uint r = i, src = 0;
    for (int k = 5; k >= 0; k--) {
        uint c = r % p.d[k];
        r /= p.d[k];
        src += c * p.s[k];
    }
    y[i] = x[src];
}

// softmax over the last axis: one 64-item group per row
__kernel void softmax_rows(__global const float* x, __global float* y, uint rows, uint cols) {
    __local float sh[64];
    uint row = get_group_id(0), l = get_local_id(0);
    if (row >= rows) return;
    __global const float* p = x + row * cols;
    __global float* q = y + row * cols;
    float m = -INFINITY;
    for (uint k = l; k < cols; k += 64) m = fmax(m, p[k]);
    sh[l] = m;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint w = 32; w > 0; w >>= 1) {
        if (l < w) sh[l] = fmax(sh[l], sh[l + w]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    m = sh[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    float s = 0.0f;
    for (uint k = l; k < cols; k += 64) s += exp(p[k] - m);
    sh[l] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint w = 32; w > 0; w >>= 1) {
        if (l < w) sh[l] += sh[l + w];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    s = sh[0];
    for (uint k = l; k < cols; k += 64) q[k] = exp(p[k] - m) / s;
}

// ---------------------------------------------------------------------------------------------------------------------
// Convolutions. Epilogue: v = sum + bias[o]; v += residual; v = act2(act1(v)).
// ---------------------------------------------------------------------------------------------------------------------

typedef struct {
    uint n, c, h, w, cout, oh, ow, kh, kw, sy, sx, py, px, dy, dx;
    uint groups, k, npix, has_res;
    Act2 a;
} Conv;

float epilogue(float s, uint o, uint yi, __global const float* bias, __global const float* res, const Conv* p) {
    float v = s + bias[o];
    if (p->has_res) v += res[yi];
    return act(act(v, p->a.c1, p->a.a1, p->a.b1), p->a.c2, p->a.a2, p->a.b2);
}

// the direct two-level sum (every 64 terms) of one output
float conv_one(__global const float* x, __global const float* wt, uint o, uint img, int oy, int ox, uint ci0, uint cg, const Conv* p) {
    __global const float* wo = wt + o * cg * p->kh * p->kw;
    float tot = 0.0f, part = 0.0f;
    uint cnt = 0;
    for (uint ci = 0; ci < cg; ci++) {
        __global const float* xp = x + ((img * p->c + ci0 + ci) * p->h) * p->w;
        for (uint ky = 0; ky < p->kh; ky++) {
            int iy = oy * (int)p->sy - (int)p->py + (int)(ky * p->dy);
            for (uint kx = 0; kx < p->kw; kx++) {
                int ix = ox * (int)p->sx - (int)p->px + (int)(kx * p->dx);
                float v = (iy >= 0 && ix >= 0 && iy < (int)p->h && ix < (int)p->w) ? xp[iy * p->w + ix] : 0.0f;
                part = fma(v, wo[(ci * p->kh + ky) * p->kw + kx], part);
                if (++cnt == 64) { tot += part; part = 0.0f; cnt = 0; }
            }
        }
    }
    return tot + part;
}

__kernel void conv_direct(__global const float* x, __global const float* wt, __global const float* bias, __global const float* res, __global float* y, Conv p) {
    uint i = get_global_id(0);
    uint ohw = p.oh * p.ow;
    if (i >= p.n * p.cout * ohw) return;
    uint px = i % ohw, r = i / ohw;
    uint o = r % p.cout, img = r / p.cout;
    uint cg = p.c / p.groups, og = p.cout / p.groups;
    float s = conv_one(x, wt, o, img, (int)(px / p.ow), (int)(px % p.ow), (o / og) * cg, cg, &p);
    y[i] = epilogue(s, o, i, bias, res, &p);
}

// sum of the K-split slices, in order, then the epilogue
__kernel void conv_ksum(__global const float* part, __global const float* bias, __global const float* res, __global float* y, Conv p, uint ks) {
    uint i = get_global_id(0);
    uint ohw = p.oh * p.ow, total = p.n * p.cout * ohw;
    if (i >= total) return;
    float s = 0.0f;
    for (uint z = 0; z < ks; z++) s += part[z * total + i];
    y[i] = epilogue(s, (i / ohw) % p.cout, i, bias, res, &p);
}

// ---------------------------------------------------------------------------------------------------------------------
// The dense conv / linear: implicit GEMM Y[o, j] = sum_k W[o, k] X[k, j] (j: image * oh * ow + pixel, k: channel * kh *
// kw + tap). Weights K-major, `wk` [k][cout] (coalesced tile loads); `kt` per k: its input offset from the pixel's
// (channel plane + ky * dy * w + kx * dx) and tap (ky * dy << 16 | kx * dx), so the gather has no divisions. Work group
// 16 x 16, tile 64 outputs x 64 pixels, each item 4 x 4 outputs strided by 16 (conflict-free local reads, coalesced
// writes). Tuned on a Radeon Vega (gfx90c): 100 VGPRs, two waves per SIMD; 8 x 4 and 8 x 8 items need 140-250 VGPRs,
// one wave per SIMD, and ran 1.5-3x slower; prefetching the next tile into registers cost more than it hid.
//
// Two-level sum, as the CPU, CUDA and Metal paths: a fresh partial every 64 of K, added to the total (2-3% of the time
// here; one chain over K had 4.7x the error vs float64 on a 2304-term layer). With grid z > 1 each z sums its chunk of
// K (`kchunk`, a multiple of 64) into its slice of `part`, and conv_ksum adds the slices in order: layers with fewer
// tiles than the GPU has room for.
// ---------------------------------------------------------------------------------------------------------------------
#define H_TM 64
#define H_TN 64
#define H_RM 4
#define H_RN 4
#define H_BK 16
#define HTX (H_TN / H_RN)
#define HTY (H_TM / H_RM)
#define HNT (HTX * HTY)
#define HAL (H_BK * H_TM / HNT)
#define HBL (H_BK * H_TN / HNT)
__kernel __attribute__((reqd_work_group_size(HTX, HTY, 1)))
void conv_gemm(__global const float* x, __global const float* wk, __global const float* bias, __global const float* res, __global float* y, Conv p, __global const int2* kt,
               __global float* part, uint kchunk) {
    __local float As[H_BK][H_TM];
    __local float Bs[H_BK][H_TN];
    uint tx = get_local_id(0), ty = get_local_id(1), t = ty * HTX + tx;
    uint m0 = get_group_id(1) * H_TM, n0 = get_group_id(0) * H_TN;
    uint kz = get_group_id(2), split = get_num_groups(2) > 1;
    uint kbeg = kz * kchunk, kend = min(p.k, kbeg + kchunk);
    uint ohw = p.oh * p.ow;
    // B: column t % TN, rows t / TN + (NT / TN) q
    uint bn = t % H_TN, br = t / H_TN;
    uint j = n0 + bn;
    int jv = j < p.npix;
    uint img = jv ? j / ohw : 0, pix = jv ? j % ohw : 0;
    int iy0 = (int)(pix / p.ow) * (int)p.sy - (int)p.py, ix0 = (int)(pix % p.ow) * (int)p.sx - (int)p.px;
    __global const float* xb = x + img * p.c * p.h * p.w + iy0 * (int)p.w + ix0;
    // A: column (output) t % TM, rows t / TM + (NT / TM) q
    uint am = t % H_TM, ar = t / H_TM;
    int av = m0 + am < p.cout;
    __global const float* wcol = wk + m0 + am;
    float acc[H_RM][H_RN], tot[H_RM][H_RN];
#pragma unroll
    for (int a = 0; a < H_RM; a++)
#pragma unroll
        for (int b = 0; b < H_RN; b++) { acc[a][b] = 0.0f; tot[a][b] = 0.0f; }
    for (uint k0 = kbeg; k0 < kend; k0 += H_BK) {
#pragma unroll
        for (uint q = 0; q < HAL; q++) {
            uint k = k0 + ar + (HNT / H_TM) * q;
            As[ar + (HNT / H_TM) * q][am] = (av && k < kend) ? wcol[k * p.cout] : 0.0f;
        }
#pragma unroll
        for (uint q = 0; q < HBL; q++) {
            uint k = k0 + br + (HNT / H_TN) * q;
            float v = 0.0f;
            if (jv && k < kend) {
                int2 e = kt[k];
                int iy = iy0 + (e.y >> 16), ix = ix0 + (e.y & 0xffff);
                if (iy >= 0 && ix >= 0 && iy < (int)p.h && ix < (int)p.w) v = xb[e.x];
            }
            Bs[br + (HNT / H_TN) * q][bn] = v;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
        for (uint kk = 0; kk < H_BK; kk++) {
            float av_[H_RM], bv_[H_RN];
#pragma unroll
            for (int a = 0; a < H_RM; a++) av_[a] = As[kk][ty + HTY * a];
#pragma unroll
            for (int b = 0; b < H_RN; b++) bv_[b] = Bs[kk][tx + HTX * b];
#pragma unroll
            for (int a = 0; a < H_RM; a++)
#pragma unroll
                for (int b = 0; b < H_RN; b++) acc[a][b] = fma(av_[a], bv_[b], acc[a][b]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (((k0 + H_BK - kbeg) % 64) == 0 || k0 + H_BK >= kend) {
#pragma unroll
            for (int a = 0; a < H_RM; a++)
#pragma unroll
                for (int b = 0; b < H_RN; b++) { tot[a][b] += acc[a][b]; acc[a][b] = 0.0f; }
        }
    }
    uint total = p.n * p.cout * ohw;
#pragma unroll
    for (int a = 0; a < H_RM; a++) {
        uint o = m0 + ty + HTY * a;
#pragma unroll
        for (int b = 0; b < H_RN; b++) {
            uint jj = n0 + tx + HTX * b;
            if (o >= p.cout || jj >= p.npix) continue;
            uint yi = ((jj / ohw) * p.cout + o) * ohw + jj % ohw;
            if (split) part[kz * total + yi] = tot[a][b];
            else y[yi] = epilogue(tot[a][b], o, yi, bias, res, &p);
        }
    }
}
