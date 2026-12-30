// vanilla-core's Metal kernels. Compiled at run time by the Metal framework (fast math off), so the rounding is the
// source's: no reassociation, IEEE division and square roots.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Activation codes, as the CPU and CUDA kernels: 0 none, 1 relu, 2 relu6, 3 leaky(a), 4 clip(a, b), 5 sigmoid, 6 tanh,
// 7 gelu (erf), 8 erf, 9 silu, 10 hard sigmoid(a, b), 11 hard swish.
// erf exactly as the CPU's (kernels::activation::erf_f32): the Maclaurin series below 0.5, 1 - erfc above
static float erfc_abs(float ax) {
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
    return t * precise::exp(-ax * ax + p);
}
static float erf_f(float x) {
    float ax = fabs(x), z = x * x;
    if (ax < 0.5f) return x * (1.1283791671f + z * (-0.3761264f + z * (0.11283792f + z * (-0.02686617f + z * 0.005223977f))));
    return copysign(1.0f - erfc_abs(ax), x);
}

static float act(float x, uint code, float a, float b) {
    switch (code) {
    case 0: return x;
    case 1: return isnan(x) ? 0.0f : max(x, 0.0f);                    // relu (NaN -> 0, like the CPU's max)
    case 2: return isnan(x) ? x : min(max(x, 0.0f), 6.0f);           // relu6 (NaN passes through)
    case 3: return x >= 0.0f ? x : a * x;
    case 4: return x < a ? a : (x > b ? b : x);
    case 5: return 1.0f / (1.0f + precise::exp(-x));
    case 6: return precise::tanh(x);
    case 7: return 0.5f * x * (1.0f + erf_f(x * 0.70710678118654752f));
    case 8: return erf_f(x);
    case 9: return x / (1.0f + precise::exp(-x));
    case 10: return min(max(a * x + b, 0.0f), 1.0f);
    case 11: return x * min(max(x * (1.0f / 6.0f) + 0.5f, 0.0f), 1.0f);
    default: return x;
    }
}

struct Act2 {
    uint c1; float a1, b1;
    uint c2; float a2, b2;
};

kernel void unary(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], constant uint& n [[buffer(2)]],
                  constant uint& code [[buffer(3)]], constant float& a [[buffer(4)]], constant float& b [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] = act(x[i], code, a, b);
}

// y = act(x * scale[c] + shift[c]) over [n, c, hw]
kernel void affine(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], device const float* scale [[buffer(2)]], device const float* shift [[buffer(3)]],
                   constant uint& total [[buffer(4)]], constant uint& c [[buffer(5)]], constant uint& hw [[buffer(6)]], constant uint& relu [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    if (i >= total) return;
    uint ch = (i / hw) % c;
    y[i] = act(fma(x[i], scale[ch], shift[ch]), relu, 0.0f, 0.0f);
}

static float bin(float a, float b, uint op) {
    switch (op) {
    case 0: return a + b;
    case 1: return a - b;
    case 2: return a * b;
    default: return a / b;
    }
}

kernel void binary_same(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]], device float* y [[buffer(2)]],
                        constant uint& op [[buffer(3)]], constant uint& n [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i < n) y[i] = bin(a[i], b[i], op);
}

// 4-d broadcast: output dims d1..d3 (d0 implied), element strides sa, sb (0 on broadcast axes)
struct Bin4 { uint op, n, d1, d2, d3; uint sa0, sa1, sa2, sa3, sb0, sb1, sb2, sb3; };
kernel void binary4(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]], device float* y [[buffer(2)]], constant Bin4& p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    uint i3 = i % p.d3, r = i / p.d3;
    uint i2 = r % p.d2; r /= p.d2;
    uint i1 = r % p.d1, i0 = r / p.d1;
    y[i] = bin(a[i0 * p.sa0 + i1 * p.sa1 + i2 * p.sa2 + i3 * p.sa3], b[i0 * p.sb0 + i1 * p.sb1 + i2 * p.sb2 + i3 * p.sb3], p.op);
}

// one input of a concat: x [outer, inner_x] into y [outer, inner_y] at column off
kernel void concat_part(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], constant uint& n [[buffer(2)]], constant uint& inner_x [[buffer(3)]],
                        constant uint& inner_y [[buffer(4)]], constant uint& off [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    uint o = i / inner_x, r = i % inner_x;
    y[o * inner_y + off + r] = x[i];
}

// [planes, h, w] -> [planes, oh, ow] with bg rows/cols before; fill elsewhere
kernel void pad(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], constant uint& n [[buffer(2)]], constant uint& h [[buffer(3)]], constant uint& w [[buffer(4)]],
                constant uint& oh [[buffer(5)]], constant uint& ow [[buffer(6)]], constant uint& by [[buffer(7)]], constant uint& bx [[buffer(8)]], constant float& fill [[buffer(9)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    uint ox = i % ow, r = i / ow;
    uint oy = r % oh, pl = r / oh;
    int iy = int(oy) - int(by), ix = int(ox) - int(bx);
    y[i] = (iy >= 0 && ix >= 0 && iy < int(h) && ix < int(w)) ? x[(pl * h + iy) * w + ix] : fill;
}

struct Pool { uint n, h, w, oh, ow, kh, kw, sy, sx, py, px, count_pad; };
// max over the window; NaN propagates (the CPU's order: x where x > m, then x where x is NaN)
kernel void maxpool(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], constant Pool& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    uint ox = i % p.ow, r = i / p.ow;
    uint oy = r % p.oh, pl = r / p.oh;
    float m = -INFINITY;
    bool nan_seen = false;
    for (uint ky = 0; ky < p.kh; ky++) {
        int iy = int(oy * p.sy + ky) - int(p.py);
        if (iy < 0 || iy >= int(p.h)) continue;
        for (uint kx = 0; kx < p.kw; kx++) {
            int ix = int(ox * p.sx + kx) - int(p.px);
            if (ix < 0 || ix >= int(p.w)) continue;
            float v = x[(pl * p.h + iy) * p.w + ix];
            if (isnan(v)) nan_seen = true;
            else if (v > m) m = v;
        }
    }
    y[i] = nan_seen ? NAN : m;
}

kernel void avgpool(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], constant Pool& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    uint ox = i % p.ow, r = i / p.ow;
    uint oy = r % p.oh, pl = r / p.oh;
    float s = 0.0f;
    uint cnt = 0;
    for (uint ky = 0; ky < p.kh; ky++) {
        int iy = int(oy * p.sy + ky) - int(p.py);
        for (uint kx = 0; kx < p.kw; kx++) {
            int ix = int(ox * p.sx + kx) - int(p.px);
            bool in = iy >= 0 && iy < int(p.h) && ix >= 0 && ix < int(p.w);
            // count_include_pad counts the padding inside the padded input, not past it
            bool padded = iy < int(p.h + p.py) && ix < int(p.w + p.px);
            if (in) { s += x[(pl * p.h + iy) * p.w + ix]; cnt++; }
            else if (p.count_pad && padded) cnt++;
        }
    }
    y[i] = s / float(max(cnt, 1u));
}

// mean of each plane: one SIMD group per plane, the 32 lanes' partial sums added in a fixed tree
kernel void plane_mean(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], constant uint& planes [[buffer(2)]], constant uint& hw [[buffer(3)]],
                       uint gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    uint pl = gid * nsg + sg;
    if (pl >= planes) return;
    device const float* p = x + pl * hw;
    float s = 0.0f;
    for (uint k = lane; k < hw; k += 32) s += p[k];
    s = simd_sum(s);
    if (lane == 0) y[pl] = s / float(hw);
}

// nearest upsampling of the last two dims by fh, fw
kernel void upsample(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], constant uint& n [[buffer(2)]], constant uint& h [[buffer(3)]], constant uint& w [[buffer(4)]],
                     constant uint& fh [[buffer(5)]], constant uint& fw [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    uint ow = w * fw, oh = h * fh;
    uint ox = i % ow, r = i / ow;
    uint oy = r % oh, pl = r / oh;
    y[i] = x[(pl * h + oy / fh) * w + ox / fw];
}

// x [outer, ax_in] -> y [outer, ax_out], columns start..start+ax_out
kernel void slice(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], constant uint& n [[buffer(2)]], constant uint& ax_in [[buffer(3)]],
                  constant uint& ax_out [[buffer(4)]], constant uint& start [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    uint o = i / ax_out, r = i % ax_out;
    y[i] = x[o * ax_in + start + r];
}

// y (6 dims d) from x with element strides s per output dim
struct Perm { uint n; uint d[6]; uint s[6]; };
kernel void permute6(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], constant Perm& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    uint r = i, src = 0;
    for (int k = 5; k >= 0; k--) {
        uint c = r % p.d[k];
        r /= p.d[k];
        src += c * p.s[k];
    }
    y[i] = x[src];
}

// softmax over the last axis: one SIMD group per row
kernel void softmax_rows(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], constant uint& rows [[buffer(2)]], constant uint& cols [[buffer(3)]],
                         uint gid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    uint row = gid * nsg + sg;
    if (row >= rows) return;
    device const float* p = x + row * cols;
    device float* q = y + row * cols;
    float m = -INFINITY;
    for (uint k = lane; k < cols; k += 32) m = max(m, p[k]);
    m = simd_max(m);
    float s = 0.0f;
    for (uint k = lane; k < cols; k += 32) s += precise::exp(p[k] - m);
    s = simd_sum(s);
    for (uint k = lane; k < cols; k += 32) q[k] = precise::exp(p[k] - m) / s;
}

// ---------------------------------------------------------------------------------------------------------------------
// Convolutions. Epilogue (every path): v = sum + bias[o]; v += residual; v = act2(act1(v)).
// ---------------------------------------------------------------------------------------------------------------------

struct Conv {
    uint n, c, h, w, cout, oh, ow, kh, kw, sy, sx, py, px, dy, dx;
    uint groups;      // direct kernels; 1 for the GEMM
    uint k;           // c/groups * kh * kw
    uint npix;        // n * oh * ow
    uint has_res;
    Act2 a;
};

static float epilogue(float s, uint o, uint yi, device const float* bias, device const float* res, constant Conv& p) {
    float v = s + bias[o];
    if (p.has_res) v += res[yi];
    return act(act(v, p.a.c1, p.a.a1, p.a.b1), p.a.c2, p.a.a2, p.a.b2);
}

// Implicit GEMM, Y[o, j] = sum_k W[o, k] * X[k, j] (j: image * oh * ow + pixel, k: channel * kh * kw + tap), on the 8x8
// SIMD-group matrix units. Threadgroup tile 32 outputs x 64 pixels, 4 SIMD groups of 16 x 32 (2 x 4 matrices).
//
// Two-level sum, as the CPU and CUDA paths: each 64 of K into a fresh partial, added to the running total (one chain
// over K was 4.7x the error vs float64 on a 2304-term layer; CPU plain path's own error is the single chain's). The
// total is added as `part * I + tot` on the matrix units: Metal's `thread_elements()` materialises all 64 elements of
// a matrix per thread (a quarter of the occupancy, 10x slower), and the threadgroup-memory folds cost 25-40%. The
// identity product adds 0 * x for the off-diagonal elements, which is exact for finite x but turns an inf or NaN in one
// partial into NaN along its row: a tile with any non-finite result is recomputed element by element (the direct
// two-level sum), so non-finite values land where the CPU's do.
//
// Threadgroup memory 9 KB (the 64 x 64 tile's 29 KB fitted one threadgroup per core: 6x slower). The next K tile is
// read from device memory into registers while the current one is multiplied.
#define TM 32
#define TN 64
#define BK 16
#define AS (BK + 8)
#define BS (TN + 8)
#define CS (TN + 8)

// the direct two-level sum of one output (the guard's recompute, and conv_direct's inner loop for groups = 1)
static float conv_one(device const float* x, device const float* wt, uint o, uint img, int oy, int ox, uint ci0, uint cg, constant Conv& p) {
    device const float* wo = wt + o * cg * p.kh * p.kw;
    float tot = 0.0f, part = 0.0f;
    uint cnt = 0;
    for (uint ci = 0; ci < cg; ci++) {
        device const float* xp = x + ((img * p.c + ci0 + ci) * p.h) * p.w;
        for (uint ky = 0; ky < p.kh; ky++) {
            int iy = oy * int(p.sy) - int(p.py) + int(ky * p.dy);
            for (uint kx = 0; kx < p.kw; kx++) {
                int ix = ox * int(p.sx) - int(p.px) + int(kx * p.dx);
                float v = (iy >= 0 && ix >= 0 && iy < int(p.h) && ix < int(p.w)) ? xp[iy * p.w + ix] : 0.0f;
                part = fma(v, wo[(ci * p.kh + ky) * p.kw + kx], part);
                if (++cnt == 64) { tot += part; part = 0.0f; cnt = 0; }
            }
        }
    }
    return tot + part;
}

kernel void conv_igemm(device const float* x [[buffer(0)]], device const float* wt [[buffer(1)]], device const float* bias [[buffer(2)]], device const float* res [[buffer(3)]],
                       device float* y [[buffer(4)]], constant Conv& p [[buffer(5)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh[TM * CS];   // A [32][AS] and B [16][BS] while summing; the output tile [32][CS] after
    threadgroup float* As = sh;
    threadgroup float* Bs = sh + TM * AS;
    threadgroup uint bad;
    uint m0 = tg.y * TM, n0 = tg.x * TN;
    uint khw = p.kh * p.kw, ohw = p.oh * p.ow;
    // B loads: this thread's pixel (column t % 64) and 8 consecutive k from (t / 64) * 8
    uint bn = t % TN, bk0 = (t / TN) * 8;
    uint j = n0 + bn;
    bool jv = j < p.npix;
    uint img = jv ? j / ohw : 0, pix = jv ? j % ohw : 0;
    int iy0 = int(pix / p.ow) * int(p.sy) - int(p.py), ix0 = int(pix % p.ow) * int(p.sx) - int(p.px);
    device const float* xi = x + img * p.c * p.h * p.w;
    // A loads: row t / 4, 4 consecutive k from (t % 4) * 4
    uint am = t / 4, ak0 = (t % 4) * 4;
    uint arow = m0 + am;
    bool av = arow < p.cout, a4 = (p.k % 4) == 0;
    device const float* wrow = wt + (av ? arow : 0) * p.k;
    uint sm = (sg / 2) * 16, sn = (sg % 2) * 32;
    float ra[4], rb[8];
    // the tile at k0 into registers
    auto fetch = [&](uint k0) {
        uint k = k0 + ak0;
        if (av && a4 && k + 4 <= p.k) {
            float4 v = *(device const float4*)(wrow + k);
            ra[0] = v.x; ra[1] = v.y; ra[2] = v.z; ra[3] = v.w;
        } else {
            for (uint q = 0; q < 4; q++) ra[q] = (av && k + q < p.k) ? wrow[k + q] : 0.0f;
        }
        uint kb = k0 + bk0;
        uint ci = kb / khw, r = kb % khw;
        uint ky = r / p.kw, kx = r % p.kw;
        for (uint q = 0; q < 8; q++) {
            float v = 0.0f;
            if (jv && kb + q < p.k) {
                int iy = iy0 + int(ky * p.dy), ix = ix0 + int(kx * p.dx);
                if (iy >= 0 && ix >= 0 && iy < int(p.h) && ix < int(p.w)) v = xi[(ci * p.h + iy) * p.w + ix];
            }
            rb[q] = v;
            if (++kx == p.kw) { kx = 0; if (++ky == p.kh) { ky = 0; ci++; } }
        }
    };
    simdgroup_float8x8 part[2][4], tot[2][4];
    simdgroup_float8x8 ident = simdgroup_float8x8(1.0f);
    _Pragma("unroll") for (int a = 0; a < 2; a++)
        _Pragma("unroll") for (int b = 0; b < 4; b++) { part[a][b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); tot[a][b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); }
    fetch(0);
    for (uint k0 = 0; k0 < p.k; k0 += BK) {
        for (uint q = 0; q < 4; q++) As[am * AS + ak0 + q] = ra[q];
        for (uint q = 0; q < 8; q++) Bs[(bk0 + q) * BS + bn] = rb[q];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 + BK < p.k) fetch(k0 + BK);
        _Pragma("unroll") for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 am8[2], bm8[4];
            _Pragma("unroll") for (int a = 0; a < 2; a++) simdgroup_load(am8[a], As + (sm + a * 8) * AS + kk, AS);
            _Pragma("unroll") for (int b = 0; b < 4; b++) simdgroup_load(bm8[b], Bs + kk * BS + sn + b * 8, BS);
            _Pragma("unroll") for (int a = 0; a < 2; a++)
                _Pragma("unroll") for (int b = 0; b < 4; b++) simdgroup_multiply_accumulate(part[a][b], am8[a], bm8[b], part[a][b]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((k0 + BK) % 64 == 0 || k0 + BK >= p.k) {
            _Pragma("unroll") for (int a = 0; a < 2; a++)
                _Pragma("unroll") for (int b = 0; b < 4; b++) { simdgroup_multiply_accumulate(tot[a][b], part[a][b], ident, tot[a][b]); part[a][b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); }
        }
    }
    if (t == 0) bad = 0;
    _Pragma("unroll") for (int a = 0; a < 2; a++)
        _Pragma("unroll") for (int b = 0; b < 4; b++) simdgroup_store(tot[a][b], sh + (sm + a * 8) * CS + sn + b * 8, CS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = t; e < TM * TN; e += 128)
        if (!isfinite(sh[(e / TN) * CS + e % TN])) bad = 1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool redo = bad != 0;
    // epilogue: consecutive threads on consecutive pixels (coalesced writes)
    for (uint e = t; e < TM * TN; e += 128) {
        uint mm = e / TN, nn = e % TN;
        uint o = m0 + mm, jj = n0 + nn;
        if (o >= p.cout || jj >= p.npix) continue;
        uint im = jj / ohw, px = jj % ohw;
        uint yi = (im * p.cout + o) * ohw + px;
        float s = redo ? conv_one(x, wt, o, im, int(px / p.ow), int(px % p.ow), 0, p.c, p) : sh[mm * CS + nn];
        y[yi] = epilogue(s, o, yi, bias, res, p);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Winograd F(2x2, 3x3), as the CPU's 3x3 stride-1 convs: V = B^T d B of every 4 x 4 input tile (adds only), 16 GEMMs
// M[e] = U[e] V[e] over the input channels (U = G g G^T, the filters, transformed on the host in float64), then
// Y = A^T M A per 2 x 2 output tile with the epilogue. 2.25x fewer products than the direct conv.
// ---------------------------------------------------------------------------------------------------------------------
struct Wino { uint n, c, h, w, oh, ow, th, tw, t, pad, cout; };

// V [16][c][t]: one thread per (channel, tile), consecutive threads on consecutive tiles
kernel void wino_in(device const float* x [[buffer(0)]], device float* v [[buffer(1)]], constant Wino& q [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= q.c * q.t) return;
    uint ci = i / q.t, tl = i % q.t;
    uint img = tl / (q.th * q.tw), r = tl % (q.th * q.tw);
    int y0 = int(r / q.tw) * 2 - int(q.pad), x0 = int(r % q.tw) * 2 - int(q.pad);
    device const float* xp = x + (img * q.c + ci) * q.h * q.w;
    float d[4][4];
    for (int a = 0; a < 4; a++)
        for (int b = 0; b < 4; b++) {
            int iy = y0 + a, ix = x0 + b;
            d[a][b] = (iy >= 0 && ix >= 0 && iy < int(q.h) && ix < int(q.w)) ? xp[iy * q.w + ix] : 0.0f;
        }
    float u[4][4];
    for (int b = 0; b < 4; b++) {
        u[0][b] = d[0][b] - d[2][b];
        u[1][b] = d[1][b] + d[2][b];
        u[2][b] = d[2][b] - d[1][b];
        u[3][b] = d[1][b] - d[3][b];
    }
    uint plane = q.c * q.t;
    for (int a = 0; a < 4; a++) {
        v[(a * 4 + 0) * plane + i] = u[a][0] - u[a][2];
        v[(a * 4 + 1) * plane + i] = u[a][1] + u[a][2];
        v[(a * 4 + 2) * plane + i] = u[a][2] - u[a][1];
        v[(a * 4 + 3) * plane + i] = u[a][1] - u[a][3];
    }
}

// M [16][cout][t] -> y, the 2 x 2 outputs of one (output channel, tile) per thread
kernel void wino_out(device const float* m [[buffer(0)]], device const float* bias [[buffer(1)]], device const float* res [[buffer(2)]], device float* y [[buffer(3)]],
                     constant Wino& q [[buffer(4)]], constant Conv& p [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    if (i >= q.cout * q.t) return;
    uint o = i / q.t, tl = i % q.t;
    uint img = tl / (q.th * q.tw), r = tl % (q.th * q.tw);
    uint oy0 = (r / q.tw) * 2, ox0 = (r % q.tw) * 2;
    uint plane = q.cout * q.t;
    float mm[4][4];
    for (int e = 0; e < 16; e++) mm[e / 4][e % 4] = m[e * plane + i];
    float s[2][4];
    for (int b = 0; b < 4; b++) {
        s[0][b] = mm[0][b] + mm[1][b] + mm[2][b];
        s[1][b] = mm[1][b] - mm[2][b] - mm[3][b];
    }
    for (int a = 0; a < 2; a++) {
        float r0 = s[a][0] + s[a][1] + s[a][2], r1 = s[a][1] - s[a][2] - s[a][3];
        uint oy = oy0 + a;
        if (oy >= q.oh) continue;
        uint base = ((img * q.cout + o) * q.oh + oy) * q.ow;
        if (ox0 < q.ow) y[base + ox0] = epilogue(r0, o, base + ox0, bias, res, p);
        if (ox0 + 1 < q.ow) y[base + ox0 + 1] = epilogue(r1, o, base + ox0 + 1, bias, res, p);
    }
}

// Batched GEMM C[z] = A[z] B[z] (A [M][K], B [K][N], C [M][N] row-major): the conv GEMM's tile and two-level sum with
// contiguous B loads; a tile with a non-finite result is recomputed element by element.
struct Gemm { uint m, n, k; };

static float dot_two_level(device const float* a, device const float* b, uint n, uint k) {
    float tot = 0.0f, part = 0.0f;
    for (uint q = 0; q < k; q++) {
        part = fma(a[q], b[q * n], part);
        if ((q + 1) % 64 == 0) { tot += part; part = 0.0f; }
    }
    return tot + part;
}

kernel void gemm_b(device const float* A [[buffer(0)]], device const float* B [[buffer(1)]], device float* C [[buffer(2)]], constant Gemm& g [[buffer(3)]],
                   uint3 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh[TM * CS];
    threadgroup float* As = sh;
    threadgroup float* Bs = sh + TM * AS;
    threadgroup uint bad;
    A += tg.z * g.m * g.k;
    B += tg.z * g.k * g.n;
    C += tg.z * g.m * g.n;
    uint m0 = tg.y * TM, n0 = tg.x * TN;
    uint bn = t % TN, bk0 = (t / TN) * 8;
    uint j = n0 + bn;
    bool jv = j < g.n;
    uint am = t / 4, ak0 = (t % 4) * 4;
    uint arow = m0 + am;
    bool av = arow < g.m, a4 = (g.k % 4) == 0;
    device const float* wrow = A + (av ? arow : 0) * g.k;
    uint sm = (sg / 2) * 16, sn = (sg % 2) * 32;
    float ra[4], rb[8];
    auto fetch = [&](uint k0) {
        uint k = k0 + ak0;
        if (av && a4 && k + 4 <= g.k) {
            float4 v = *(device const float4*)(wrow + k);
            ra[0] = v.x; ra[1] = v.y; ra[2] = v.z; ra[3] = v.w;
        } else {
            for (uint q = 0; q < 4; q++) ra[q] = (av && k + q < g.k) ? wrow[k + q] : 0.0f;
        }
        uint kb = k0 + bk0;
        for (uint q = 0; q < 8; q++) rb[q] = (jv && kb + q < g.k) ? B[(kb + q) * g.n + j] : 0.0f;
    };
    simdgroup_float8x8 part[2][4], tot[2][4];
    simdgroup_float8x8 ident = simdgroup_float8x8(1.0f);
    _Pragma("unroll") for (int a = 0; a < 2; a++)
        _Pragma("unroll") for (int b = 0; b < 4; b++) { part[a][b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); tot[a][b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); }
    fetch(0);
    for (uint k0 = 0; k0 < g.k; k0 += BK) {
        for (uint q = 0; q < 4; q++) As[am * AS + ak0 + q] = ra[q];
        for (uint q = 0; q < 8; q++) Bs[(bk0 + q) * BS + bn] = rb[q];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 + BK < g.k) fetch(k0 + BK);
        _Pragma("unroll") for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 am8[2], bm8[4];
            _Pragma("unroll") for (int a = 0; a < 2; a++) simdgroup_load(am8[a], As + (sm + a * 8) * AS + kk, AS);
            _Pragma("unroll") for (int b = 0; b < 4; b++) simdgroup_load(bm8[b], Bs + kk * BS + sn + b * 8, BS);
            _Pragma("unroll") for (int a = 0; a < 2; a++)
                _Pragma("unroll") for (int b = 0; b < 4; b++) simdgroup_multiply_accumulate(part[a][b], am8[a], bm8[b], part[a][b]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((k0 + BK) % 64 == 0 || k0 + BK >= g.k) {
            _Pragma("unroll") for (int a = 0; a < 2; a++)
                _Pragma("unroll") for (int b = 0; b < 4; b++) { simdgroup_multiply_accumulate(tot[a][b], part[a][b], ident, tot[a][b]); part[a][b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); }
        }
    }
    if (t == 0) bad = 0;
    _Pragma("unroll") for (int a = 0; a < 2; a++)
        _Pragma("unroll") for (int b = 0; b < 4; b++) simdgroup_store(tot[a][b], sh + (sm + a * 8) * CS + sn + b * 8, CS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = t; e < TM * TN; e += 128)
        if (!isfinite(sh[(e / TN) * CS + e % TN])) bad = 1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool redo = bad != 0;
    for (uint e = t; e < TM * TN; e += 128) {
        uint o = m0 + e / TN, jj = n0 + e % TN;
        if (o >= g.m || jj >= g.n) continue;
        C[o * g.n + jj] = redo ? dot_two_level(A + o * g.k, B + jj, g.n, g.k) : sh[(e / TN) * CS + e % TN];
    }
}

// Linear layers with few rows (batch <= 8: the classifier heads): memory-bound, so one SIMD group per output reads
// its weight row once with float4 loads (consecutive lanes on consecutive 16 bytes) for all rows at once. Each lane's
// sums fold every 64 of its terms; the lanes are added by simd_sum (a tree). 8 outputs per 256-thread threadgroup.
// The conv GEMM's 64-pixel tile ran these at 20 GB/s (one valid pixel of 64).
kernel void linear_small(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]], device const float* bias [[buffer(2)]], device float* y [[buffer(3)]],
                         constant Conv& p [[buffer(4)]], uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // p.n rows (<= 8), p.c = in features (K), p.cout = out features
    uint o = tg * 8 + sg;
    if (o >= p.cout) return;
    uint rows = p.n, k = p.c;
    device const float* wr = w + o * k;
    float tot[8], part[8];
    for (uint r = 0; r < 8; r++) { tot[r] = 0.0f; part[r] = 0.0f; }
    uint cnt = 0;
    if (k % 4 == 0) {
        for (uint q = lane * 4; q < k; q += 128) {
            float4 wv = *(device const float4*)(wr + q);
            for (uint r = 0; r < rows; r++) {
                float4 xv = *(device const float4*)(x + r * k + q);
                part[r] = fma(xv.x, wv.x, part[r]);
                part[r] = fma(xv.y, wv.y, part[r]);
                part[r] = fma(xv.z, wv.z, part[r]);
                part[r] = fma(xv.w, wv.w, part[r]);
            }
            if (++cnt == 16) { for (uint r = 0; r < 8; r++) { tot[r] += part[r]; part[r] = 0.0f; } cnt = 0; }
        }
    } else {
        for (uint q = lane; q < k; q += 32) {
            float wv = wr[q];
            for (uint r = 0; r < rows; r++) part[r] = fma(x[r * k + q], wv, part[r]);
            if (++cnt == 64) { for (uint r = 0; r < 8; r++) { tot[r] += part[r]; part[r] = 0.0f; } cnt = 0; }
        }
    }
    for (uint r = 0; r < rows; r++) {
        float s = simd_sum(tot[r] + part[r]);
        if (lane == 0) {
            float v = s + bias[o];
            y[r * p.cout + o] = act(act(v, p.a.c1, p.a.a1, p.a.b1), p.a.c2, p.a.a2, p.a.b2);
        }
    }
}

// Direct conv, one output per thread (grouped and depthwise): the group's channels and taps in order, two-level every
// 64 terms.
kernel void conv_direct(device const float* x [[buffer(0)]], device const float* wt [[buffer(1)]], device const float* bias [[buffer(2)]], device const float* res [[buffer(3)]],
                        device float* y [[buffer(4)]], constant Conv& p [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    uint ohw = p.oh * p.ow;
    if (i >= p.n * p.cout * ohw) return;
    uint px = i % ohw, r = i / ohw;
    uint o = r % p.cout, img = r / p.cout;
    uint cg = p.c / p.groups, og = p.cout / p.groups;
    float s = conv_one(x, wt, o, img, int(px / p.ow), int(px % p.ow), (o / og) * cg, cg, p);
    y[i] = epilogue(s, o, i, bias, res, p);
}
