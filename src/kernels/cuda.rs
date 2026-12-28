//! CUDA kernels, written as PTX by the engine itself.
//!
//! The PTX text is generated here (fully unrolled inner loops, explicit registers) and
//! JIT-compiled by the NVIDIA driver for the installed GPU on first use. Targets PTX ISA 6.0 /
//! sm_50, so one module runs on every GPU from Maxwell on.

use crate::kernels::conv::ConvParams;
use crate::kernels::gemm::Act;
use crate::runtime::cuda::{Arg, DevBuf, DevPtr, Gpu, Kernel, Module, Result};
use crate::tensor::Tensor;
use std::fmt::Write as _;
use std::sync::OnceLock;

/// Fused epilogue for [`sgemm`]: `act(acc + bias[row] + residual[row, col])`.
#[derive(Clone, Copy, Default)]
pub struct GpuEpilogue {
    /// Per-row bias (device pointer) or 0.
    pub bias: DevPtr,
    /// Residual with the same layout and batch stride as C, or 0.
    pub residual: DevPtr,
    pub relu: bool,
}

// ---------------------------------------------------------------------------
// SGEMM: C[b] = A * B[b] (row-major), register-tiled, optional split-K
// ---------------------------------------------------------------------------

/// One SGEMM tile configuration: `BM x BN` per 256-thread block, `TM x TN` per thread.
#[derive(Clone, Copy)]
struct Tile {
    bm: usize,
    bn: usize,
    tm: usize,
    tn: usize,
}

const BK: usize = 8;
const THREADS: usize = 256;
const BIG: Tile = Tile { bm: 128, bn: 128, tm: 8, tn: 8 };
const SMALL: Tile = Tile { bm: 64, bn: 64, tm: 4, tn: 4 };

/// PTX for `C[z] = epi(A * B[z / splits])` over the K range of split `z % splits`.
/// With `splits > 1` the caller points C at a workspace and applies the epilogue in
/// `vc_splitk_reduce`.
fn sgemm_ptx(name: &str, t: Tile) -> String {
    let (bm, bn, tm, tn) = (t.bm, t.bn, t.tm, t.tn);
    assert_eq!((bm / tm) * (bn / tn), THREADS);
    assert_eq!(bm, bn, "double buffering shares one buffer offset for A and B");
    let ea = bm * BK / THREADS; // A elements loaded per thread
    let eb = BK * bn / THREADS; // B elements loaded per thread
    let mut s = String::new();
    let w = &mut s;
    let _ = writeln!(
        w,
        ".visible .entry {name}(\n  .param .u64 pA, .param .u64 pB, .param .u64 pC, .param .u64 pBias, .param .u64 pR,\n  .param .u32 pM, .param .u32 pN, .param .u32 pK, .param .u32 pLda, .param .u32 pLdb, .param .u32 pLdc,\n  .param .u64 pSB, .param .u64 pSC, .param .u32 pRelu, .param .u32 pSplits, .param .u32 pKc)\n{{"
    );
    let _ = writeln!(
        w,
        "  .reg .pred %p<8>;\n  .reg .pred %pam, %pbk, %pdone, %prow, %pcol, %phb, %phr, %prelu;\n  .reg .b32 %r<16>;\n  .reg .b32 %th, %tx, %ty, %bx, %by, %bz, %M, %N, %K, %lda, %ldb, %ldc, %relu, %k0, %kend, %gm, %gn, %ak, %bk, %row, %col, %kk, %splits, %kc, %bb, %sp, %k1;\n  .reg .b64 %rd<16>;\n  .reg .b64 %A, %B, %C, %Bias, %R, %SB, %SC, %Arow, %sAst, %sBst, %sAld, %sBld, %cur, %nxt, %rAld, %rBld;\n  .reg .f32 %acc<{}>;\n  .reg .f32 %a<{tm}>;\n  .reg .f32 %b<{tn}>;\n  .reg .f32 %la<{ea}>;\n  .reg .f32 %lb<{eb}>;\n  .reg .f32 %v, %t;\n  .shared .align 16 .f32 sA[{}];\n  .shared .align 16 .f32 sB[{}];",
        tm * tn,
        2 * BK * bm,
        2 * BK * bn
    );
    for (r, p) in [("%A", "pA"), ("%B", "pB"), ("%C", "pC"), ("%Bias", "pBias"), ("%R", "pR"), ("%SB", "pSB"), ("%SC", "pSC")] {
        let _ = writeln!(w, "  ld.param.u64 {r}, [{p}];");
    }
    for (r, p) in [("%M", "pM"), ("%N", "pN"), ("%K", "pK"), ("%lda", "pLda"), ("%ldb", "pLdb"), ("%ldc", "pLdc"), ("%relu", "pRelu"), ("%splits", "pSplits"), ("%kc", "pKc")] {
        let _ = writeln!(w, "  ld.param.u32 {r}, [{p}];");
    }
    let _ = writeln!(
        w,
        "  mov.u32 %th, %tid.x;\n  mov.u32 %bx, %ctaid.x;\n  mov.u32 %by, %ctaid.y;\n  mov.u32 %bz, %ctaid.z;\n  and.b32 %tx, %th, {};\n  shr.u32 %ty, %th, {};",
        bn / tn - 1,
        (bn / tn).trailing_zeros()
    );
    // z -> (batch entry, split); K range of this split
    let _ = writeln!(
        w,
        "  div.u32 %bb, %bz, %splits;\n  rem.u32 %sp, %bz, %splits;\n  mul.lo.u32 %k0, %sp, %kc;\n  add.u32 %kend, %k0, %kc;\n  min.u32 %kend, %kend, %K;"
    );
    // B += bb*SB; C/R += bz*SC (elements)
    let _ = writeln!(
        w,
        "  cvt.u64.u32 %rd0, %bb;\n  mul.lo.u64 %rd1, %rd0, %SB;\n  shl.b64 %rd1, %rd1, 2;\n  add.u64 %B, %B, %rd1;\n  cvt.u64.u32 %rd0, %bz;\n  mul.lo.u64 %rd1, %rd0, %SC;\n  shl.b64 %rd1, %rd1, 2;\n  add.u64 %C, %C, %rd1;\n  setp.ne.u64 %phr, %R, 0;\n  @%phr add.u64 %R, %R, %rd1;\n  setp.ne.u64 %phb, %Bias, 0;\n  setp.ne.u32 %prelu, %relu, 0;"
    );
    // A loads: row = th / (BK/ea), k = (th % (BK/ea)) * ea
    let apr = BK / ea;
    let _ = writeln!(
        w,
        "  shr.u32 %r0, %th, {};\n  and.b32 %ak, %th, {};\n  mul.lo.u32 %ak, %ak, {ea};\n  mad.lo.u32 %gm, %by, {bm}, %r0;\n  setp.lt.u32 %pam, %gm, %M;\n  mul.wide.u32 %rd2, %gm, %lda;\n  shl.b64 %rd2, %rd2, 2;\n  add.u64 %Arow, %A, %rd2;",
        apr.trailing_zeros(),
        apr - 1
    );
    let _ = writeln!(w, "  mad.lo.u32 %r1, %ak, {bm}, %r0;\n  shl.b32 %r1, %r1, 2;\n  mov.u64 %rd3, sA;\n  cvt.u64.u32 %rd4, %r1;\n  add.u64 %sAst, %rd3, %rd4;");
    // B loads: k = th / (BN/eb), n = (th % (BN/eb)) * eb
    let bpr = bn / eb;
    let _ = writeln!(
        w,
        "  shr.u32 %bk, %th, {};\n  and.b32 %r2, %th, {};\n  mul.lo.u32 %r2, %r2, {eb};\n  mad.lo.u32 %gn, %bx, {bn}, %r2;\n  mad.lo.u32 %r3, %bk, {bn}, %r2;\n  shl.b32 %r3, %r3, 2;\n  mov.u64 %rd5, sB;\n  cvt.u64.u32 %rd6, %r3;\n  add.u64 %sBst, %rd5, %rd6;",
        bpr.trailing_zeros(),
        bpr - 1
    );
    let _ = writeln!(
        w,
        "  mul.lo.u32 %r4, %ty, {};\n  cvt.u64.u32 %rd7, %r4;\n  add.u64 %sAld, %rd3, %rd7;\n  mul.lo.u32 %r5, %tx, {};\n  cvt.u64.u32 %rd8, %r5;\n  add.u64 %sBld, %rd5, %rd8;",
        tm * 4,
        tn * 4
    );
    for i in 0..tm * tn {
        let _ = writeln!(w, "  mov.f32 %acc{i}, 0f00000000;");
    }
    // Double buffering: tile k+1 is loaded from global memory (into registers) while tile k
    // is multiplied out of shared memory, then stored into the other shared buffer. One
    // barrier per step suffices: buffer (i+1)%2 was last read in step i-1, before its barrier.
    let half = BK * bm * 4; // bytes per buffer (bm == bn)
    let loads = |w: &mut String, k: &str| {
        for q in 0..ea {
            let _ = writeln!(
                w,
                "  add.u32 %kk, {k}, %ak;\n  add.u32 %kk, %kk, {q};\n  setp.lt.u32 %p0, %kk, %kend;\n  and.pred %p0, %p0, %pam;\n  mul.wide.u32 %rd9, %kk, 4;\n  add.u64 %rd9, %Arow, %rd9;\n  mov.f32 %la{q}, 0f00000000;\n  @%p0 ld.global.nc.f32 %la{q}, [%rd9];"
            );
        }
        let _ = writeln!(w, "  add.u32 %kk, {k}, %bk;\n  setp.lt.u32 %pbk, %kk, %kend;\n  mul.wide.u32 %rd10, %kk, %ldb;\n  shl.b64 %rd10, %rd10, 2;\n  add.u64 %rd10, %B, %rd10;");
        for q in 0..eb {
            let _ = writeln!(
                w,
                "  add.u32 %col, %gn, {q};\n  setp.lt.u32 %p1, %col, %N;\n  and.pred %p1, %p1, %pbk;\n  mul.wide.u32 %rd11, %col, 4;\n  add.u64 %rd11, %rd10, %rd11;\n  mov.f32 %lb{q}, 0f00000000;\n  @%p1 ld.global.nc.f32 %lb{q}, [%rd11];"
            );
        }
    };
    let lbs: Vec<String> = (0..eb).map(|q| format!("%lb{q}")).collect();
    let stores = |w: &mut String, off: &str| {
        let _ = writeln!(w, "  add.u64 %rd12, %sAst, {off};\n  add.u64 %rd13, %sBst, {off};");
        for q in 0..ea {
            let _ = writeln!(w, "  st.shared.f32 [%rd12+{}], %la{q};", q * bm * 4);
        }
        let _ = writeln!(w, "  st.shared.v{eb}.f32 [%rd13], {{{}}};", lbs.join(", "));
    };
    loads(w, "%k0");
    stores(w, "0");
    let _ = writeln!(w, "  bar.sync 0;\n  mov.u64 %cur, 0;");
    let _ = writeln!(w, "LOOP:\n  setp.ge.u32 %pdone, %k0, %kend;\n  @%pdone bra END;\n  add.u32 %k1, %k0, {BK};");
    loads(w, "%k1");
    let _ = writeln!(w, "  add.u64 %rAld, %sAld, %cur;\n  add.u64 %rBld, %sBld, %cur;");
    let v4 = |w: &mut String, reg: &str, n: usize, base: &str, off: usize| {
        for c in 0..n / 4 {
            let _ = writeln!(w, "  ld.shared.v4.f32 {{%{reg}{}, %{reg}{}, %{reg}{}, %{reg}{}}}, [{base}+{}];", c * 4, c * 4 + 1, c * 4 + 2, c * 4 + 3, off + c * 16);
        }
    };
    for k in 0..BK {
        v4(w, "a", tm, "%rAld", k * bm * 4);
        v4(w, "b", tn, "%rBld", k * bn * 4);
        for i in 0..tm {
            for j in 0..tn {
                let _ = writeln!(w, "  fma.rn.f32 %acc{}, %a{i}, %b{j}, %acc{};", i * tn + j, i * tn + j);
            }
        }
    }
    let _ = writeln!(w, "  mov.u64 %rd14, {half};\n  sub.u64 %nxt, %rd14, %cur;");
    stores(w, "%nxt");
    let _ = writeln!(w, "  bar.sync 0;\n  mov.u64 %cur, %nxt;\n  mov.u32 %k0, %k1;\n  bra LOOP;\nEND:");
    for i in 0..tm {
        let _ = writeln!(
            w,
            "  mul.lo.u32 %row, %by, {bm};\n  add.u32 %row, %row, {i};\n  mad.lo.u32 %row, %ty, {tm}, %row;\n  setp.lt.u32 %prow, %row, %M;\n  @!%prow bra SKIP{i};\n  mov.f32 %t, 0f00000000;\n  mul.wide.u32 %rd12, %row, 4;\n  add.u64 %rd12, %Bias, %rd12;\n  @%phb ld.global.nc.f32 %t, [%rd12];\n  mul.wide.u32 %rd13, %row, %ldc;"
        );
        for j in 0..tn {
            let _ = writeln!(
                w,
                "  mul.lo.u32 %col, %bx, {bn};\n  add.u32 %col, %col, {j};\n  mad.lo.u32 %col, %tx, {tn}, %col;\n  setp.lt.u32 %pcol, %col, %N;\n  cvt.u64.u32 %rd14, %col;\n  add.u64 %rd14, %rd13, %rd14;\n  shl.b64 %rd14, %rd14, 2;\n  add.f32 %v, %acc{}, %t;\n  add.u64 %rd15, %R, %rd14;\n  and.pred %p2, %pcol, %phr;\n  @%p2 ld.global.f32 %a0, [%rd15];\n  @%p2 add.f32 %v, %v, %a0;\n  @%prelu max.f32 %v, %v, 0f00000000;\n  add.u64 %rd15, %C, %rd14;\n  @%pcol st.global.f32 [%rd15], %v;",
                i * tn + j
            );
        }
        let _ = writeln!(w, "SKIP{i}:");
    }
    let _ = writeln!(w, "  ret;\n}}\n");
    s
}

/// `C[b][e] = act(sum_s W[b*splits + s][e] + bias[e / n] + R[b][e])`, `e < m*n`, one thread
/// per element; summing in a fixed order keeps split-K deterministic.
fn splitk_reduce_ptx() -> &'static str {
    r#".visible .entry vc_splitk_reduce(.param .u64 pW, .param .u64 pC, .param .u64 pBias, .param .u64 pR,
  .param .u32 pMN, .param .u32 pN, .param .u32 pTotal, .param .u32 pSplits, .param .u32 pRelu)
{
  .reg .pred %p<4>;
  .reg .b32 %i, %mn, %n, %tot, %sp, %relu, %b, %e, %s, %row;
  .reg .b64 %W, %C, %Bias, %R, %a, %o;
  .reg .f32 %acc, %x;
  ld.param.u64 %W, [pW];
  ld.param.u64 %C, [pC];
  ld.param.u64 %Bias, [pBias];
  ld.param.u64 %R, [pR];
  ld.param.u32 %mn, [pMN];
  ld.param.u32 %n, [pN];
  ld.param.u32 %tot, [pTotal];
  ld.param.u32 %sp, [pSplits];
  ld.param.u32 %relu, [pRelu];
  mov.u32 %i, %ctaid.x;
  mov.u32 %e, %ntid.x;
  mov.u32 %s, %tid.x;
  mad.lo.u32 %i, %i, %e, %s;
  setp.ge.u32 %p0, %i, %tot;
  @%p0 bra DONE;
  div.u32 %b, %i, %mn;
  rem.u32 %e, %i, %mn;
  mul.lo.u32 %s, %b, %sp;
  mad.lo.u32 %s, %s, %mn, %e;
  mul.wide.u32 %a, %s, 4;
  add.u64 %a, %W, %a;
  mul.wide.u32 %o, %mn, 4;
  mov.f32 %acc, 0f00000000;
  mov.u32 %s, 0;
LOOP:
  ld.global.f32 %x, [%a];
  add.f32 %acc, %acc, %x;
  add.u64 %a, %a, %o;
  add.u32 %s, %s, 1;
  setp.lt.u32 %p1, %s, %sp;
  @%p1 bra LOOP;
  setp.ne.u64 %p2, %Bias, 0;
  div.u32 %row, %e, %n;
  mul.wide.u32 %a, %row, 4;
  add.u64 %a, %Bias, %a;
  @%p2 ld.global.f32 %x, [%a];
  @%p2 add.f32 %acc, %acc, %x;
  mul.wide.u32 %o, %i, 4;
  setp.ne.u64 %p2, %R, 0;
  add.u64 %a, %R, %o;
  @%p2 ld.global.f32 %x, [%a];
  @%p2 add.f32 %acc, %acc, %x;
  setp.ne.u32 %p3, %relu, 0;
  @%p3 max.f32 %acc, %acc, 0f00000000;
  add.u64 %a, %C, %o;
  st.global.f32 [%a], %acc;
DONE:
  ret;
}
"#
}

// ---------------------------------------------------------------------------
// Conv support kernels (NCHW): im2col, max-pool, global average pool
// ---------------------------------------------------------------------------

/// Shared prologue: `%i` = global thread index, exit when `%i >= %tot`.
const INDEX: &str = "  mov.u32 %i, %ctaid.x;\n  mov.u32 %t0, %ntid.x;\n  mov.u32 %t1, %tid.x;\n  mad.lo.u32 %i, %i, %t0, %t1;\n  setp.ge.u32 %pq, %i, %tot;\n  @%pq bra DONE;";

fn misc_ptx() -> String {
    let mut s = String::new();
    // im2col: Col[n][c*kh*kw + ki*kw + kj][oy*ow + ox] = X[n][c][oy*sh - ph + ki*dh][ox*sw - pw + kj*dw] (0 outside)
    let _ = write!(
        s,
        r#".visible .entry vc_im2col(.param .u64 pX, .param .u64 pCol, .param .u32 pC, .param .u32 pH, .param .u32 pW,
  .param .u32 pKH, .param .u32 pKW, .param .u32 pOH, .param .u32 pOW, .param .u32 pSH, .param .u32 pSW,
  .param .u32 pPH, .param .u32 pPW, .param .u32 pDH, .param .u32 pDW, .param .u32 pTot)
{{
  .reg .pred %pq, %p<4>;
  .reg .b32 %i, %t0, %t1, %tot, %C, %H, %W, %KH, %KW, %OH, %OW, %SH, %SW, %PH, %PW, %DH, %DW;
  .reg .b32 %ohw, %kk, %img, %r, %kidx, %pos, %c, %ki, %kj, %oy, %ox, %iy, %ix, %khw;
  .reg .b64 %X, %Col, %a;
  .reg .f32 %v;
  ld.param.u64 %X, [pX];
  ld.param.u64 %Col, [pCol];
  ld.param.u32 %C, [pC];
  ld.param.u32 %H, [pH];
  ld.param.u32 %W, [pW];
  ld.param.u32 %KH, [pKH];
  ld.param.u32 %KW, [pKW];
  ld.param.u32 %OH, [pOH];
  ld.param.u32 %OW, [pOW];
  ld.param.u32 %SH, [pSH];
  ld.param.u32 %SW, [pSW];
  ld.param.u32 %PH, [pPH];
  ld.param.u32 %PW, [pPW];
  ld.param.u32 %DH, [pDH];
  ld.param.u32 %DW, [pDW];
  ld.param.u32 %tot, [pTot];
{INDEX}
  mul.lo.u32 %ohw, %OH, %OW;
  mul.lo.u32 %khw, %KH, %KW;
  mul.lo.u32 %kk, %khw, %C;
  mul.lo.u32 %kk, %kk, %ohw;
  div.u32 %img, %i, %kk;
  rem.u32 %r, %i, %kk;
  div.u32 %kidx, %r, %ohw;
  rem.u32 %pos, %r, %ohw;
  div.u32 %c, %kidx, %khw;
  rem.u32 %r, %kidx, %khw;
  div.u32 %ki, %r, %KW;
  rem.u32 %kj, %r, %KW;
  div.u32 %oy, %pos, %OW;
  rem.u32 %ox, %pos, %OW;
  mul.lo.u32 %iy, %oy, %SH;
  mad.lo.u32 %iy, %ki, %DH, %iy;
  sub.s32 %iy, %iy, %PH;
  mul.lo.u32 %ix, %ox, %SW;
  mad.lo.u32 %ix, %kj, %DW, %ix;
  sub.s32 %ix, %ix, %PW;
  setp.lt.u32 %p0, %iy, %H;
  setp.lt.u32 %p1, %ix, %W;
  and.pred %p0, %p0, %p1;
  mov.f32 %v, 0f00000000;
  mad.lo.u32 %r, %img, %C, %c;
  mad.lo.u32 %r, %r, %H, %iy;
  mad.lo.u32 %r, %r, %W, %ix;
  mul.wide.u32 %a, %r, 4;
  add.u64 %a, %X, %a;
  @%p0 ld.global.nc.f32 %v, [%a];
  mul.wide.u32 %a, %i, 4;
  add.u64 %a, %Col, %a;
  st.global.f32 [%a], %v;
DONE:
  ret;
}}

"#
    );
    // max-pool over planes: Y[p][oy][ox] = max over the window, NaN-propagating, padding ignored
    let _ = write!(
        s,
        r#".visible .entry vc_maxpool(.param .u64 pX, .param .u64 pY, .param .u32 pH, .param .u32 pW, .param .u32 pOH, .param .u32 pOW,
  .param .u32 pK, .param .u32 pS, .param .u32 pP, .param .u32 pTot)
{{
  .reg .pred %pq, %pn, %pin, %p<4>;
  .reg .b32 %i, %t0, %t1, %tot, %H, %W, %OH, %OW, %K, %S, %P, %ohw, %pl, %r, %oy, %ox, %y0, %x0, %ky, %kx, %iy, %ix;
  .reg .b64 %X, %Y, %a, %base;
  .reg .f32 %m, %v;
  ld.param.u64 %X, [pX];
  ld.param.u64 %Y, [pY];
  ld.param.u32 %H, [pH];
  ld.param.u32 %W, [pW];
  ld.param.u32 %OH, [pOH];
  ld.param.u32 %OW, [pOW];
  ld.param.u32 %K, [pK];
  ld.param.u32 %S, [pS];
  ld.param.u32 %P, [pP];
  ld.param.u32 %tot, [pTot];
{INDEX}
  mul.lo.u32 %ohw, %OH, %OW;
  div.u32 %pl, %i, %ohw;
  rem.u32 %r, %i, %ohw;
  div.u32 %oy, %r, %OW;
  rem.u32 %ox, %r, %OW;
  mul.lo.u32 %y0, %oy, %S;
  sub.s32 %y0, %y0, %P;
  mul.lo.u32 %x0, %ox, %S;
  sub.s32 %x0, %x0, %P;
  mul.lo.u32 %r, %H, %W;
  mul.wide.u32 %base, %pl, %r;
  shl.b64 %base, %base, 2;
  add.u64 %base, %X, %base;
  mov.f32 %m, 0fFF800000;
  setp.ne.u32 %pn, 0, 0;
  mov.u32 %ky, 0;
LY:
  add.u32 %iy, %y0, %ky;
  mov.u32 %kx, 0;
LX:
  add.u32 %ix, %x0, %kx;
  setp.lt.u32 %p0, %iy, %H;
  setp.lt.u32 %p1, %ix, %W;
  and.pred %pin, %p0, %p1;
  mad.lo.u32 %r, %iy, %W, %ix;
  mul.wide.u32 %a, %r, 4;
  add.u64 %a, %base, %a;
  @%pin ld.global.nc.f32 %v, [%a];
  @%pin max.f32 %m, %m, %v;
  setp.nan.f32 %p2, %v, %v;
  and.pred %p2, %p2, %pin;
  or.pred %pn, %pn, %p2;
  add.u32 %kx, %kx, 1;
  setp.lt.u32 %p3, %kx, %K;
  @%p3 bra LX;
  add.u32 %ky, %ky, 1;
  setp.lt.u32 %p3, %ky, %K;
  @%p3 bra LY;
  @%pn mov.f32 %m, 0f7FC00000;
  mul.wide.u32 %a, %i, 4;
  add.u64 %a, %Y, %a;
  st.global.f32 [%a], %m;
DONE:
  ret;
}}

"#
    );
    // global average pool: Y[p] = mean of plane p
    let _ = write!(
        s,
        r#".visible .entry vc_gap(.param .u64 pX, .param .u64 pY, .param .u32 pHW, .param .u32 pTot)
{{
  .reg .pred %pq, %p0;
  .reg .b32 %i, %t0, %t1, %tot, %hw, %j;
  .reg .b64 %X, %Y, %a;
  .reg .f32 %s, %v, %d;
  ld.param.u64 %X, [pX];
  ld.param.u64 %Y, [pY];
  ld.param.u32 %hw, [pHW];
  ld.param.u32 %tot, [pTot];
{INDEX}
  mul.wide.u32 %a, %i, %hw;
  shl.b64 %a, %a, 2;
  add.u64 %a, %X, %a;
  mov.f32 %s, 0f00000000;
  mov.u32 %j, 0;
L:
  ld.global.nc.f32 %v, [%a];
  add.f32 %s, %s, %v;
  add.u64 %a, %a, 4;
  add.u32 %j, %j, 1;
  setp.lt.u32 %p0, %j, %hw;
  @%p0 bra L;
  cvt.rn.f32.u32 %d, %hw;
  div.rn.f32 %s, %s, %d;
  mul.wide.u32 %a, %i, 4;
  add.u64 %a, %Y, %a;
  st.global.f32 [%a], %s;
DONE:
  ret;
}}
"#
    );
    s
}

/// The PTX of the GEMM module (for inspection: `examples/gpu.rs --dump-ptx`).
#[doc(hidden)]
pub fn gemm_module_ptx() -> String {
    format!(".version 6.0\n.target sm_50\n.address_size 64\n\n{}{}{}{}", sgemm_ptx("vc_sgemm_128", BIG), sgemm_ptx("vc_sgemm_64", SMALL), splitk_reduce_ptx(), misc_ptx())
}

struct Kernels {
    _module: Module,
    big: Kernel,
    small: Kernel,
    reduce: Kernel,
    im2col: Kernel,
    maxpool: Kernel,
    gap: Kernel,
}

fn kernels() -> Result<&'static Kernels> {
    static K: OnceLock<std::result::Result<Kernels, String>> = OnceLock::new();
    K.get_or_init(|| {
        let go = || -> Result<Kernels> {
            let gpu = Gpu::get()?;
            let ptx = format!(".version 6.0\n.target sm_50\n.address_size 64\n\n{}{}{}{}", sgemm_ptx("vc_sgemm_128", BIG), sgemm_ptx("vc_sgemm_64", SMALL), splitk_reduce_ptx(), misc_ptx());
            let m = gpu.load_ptx(&ptx)?;
            Ok(Kernels {
                big: m.function("vc_sgemm_128")?,
                small: m.function("vc_sgemm_64")?,
                reduce: m.function("vc_splitk_reduce")?,
                im2col: m.function("vc_im2col")?,
                maxpool: m.function("vc_maxpool")?,
                gap: m.function("vc_gap")?,
                _module: m,
            })
        };
        go().map_err(|e| e.0)
    })
    .as_ref()
    .map_err(|e| crate::runtime::cuda::CudaError(e.clone()))
}

/// Split-K workspace, grown on demand and reused.
static WORKSPACE: std::sync::Mutex<Option<crate::runtime::cuda::DevBuf>> = std::sync::Mutex::new(None);

/// `C[b] = epilogue(A * B[b])` for `b in 0..batch`, row-major, on the GPU (asynchronous).
/// `A` is `m x k` (leading dimension `lda`), shared by every batch entry; `B[b]` is `k x n`
/// at `b_ptr + b * stride_b`; `C[b]` is `m x n` at `c_ptr + b * stride_c` (strides in floats).
///
/// Picks a 128x128 or 64x64 tile so the GPU has enough blocks, and splits K across blocks
/// (with a deterministic reduction) when the output is too small to fill it.
#[allow(clippy::too_many_arguments)]
pub fn sgemm(m: usize, n: usize, k: usize, a: DevPtr, lda: usize, b: DevPtr, ldb: usize, stride_b: usize, c: DevPtr, ldc: usize, stride_c: usize, batch: usize, epi: GpuEpilogue) -> Result<()> {
    let ks = kernels()?;
    let gpu = Gpu::get()?;
    let sms = gpu.sm_count.max(1);
    let blocks = |t: Tile| m.div_ceil(t.bm) * n.div_ceil(t.bn) * batch;
    let (tile, kern) = if blocks(BIG) >= 2 * sms { (BIG, &ks.big) } else { (SMALL, &ks.small) };
    // Split K when even small tiles leave SMs idle and K is long enough to share.
    let nb = blocks(tile);
    let mut splits = 1;
    if nb < 2 * sms && k >= 512 && ldc == n && stride_c == m * n {
        splits = (2 * sms).div_ceil(nb).min(k / 256).clamp(1, 16);
    }
    let kc = k.div_ceil(splits).div_ceil(BK) * BK;
    let splits = k.div_ceil(kc);
    let grid = [n.div_ceil(tile.bn) as u32, m.div_ceil(tile.bm) as u32, (batch * splits) as u32];
    let launch = |cp: DevPtr, sc: usize, e: GpuEpilogue| {
        kern.launch(
            grid,
            [THREADS as u32, 1, 1],
            0,
            &[
                Arg::Ptr(a),
                Arg::Ptr(b),
                Arg::Ptr(cp),
                Arg::Ptr(e.bias),
                Arg::Ptr(e.residual),
                Arg::U32(m as u32),
                Arg::U32(n as u32),
                Arg::U32(k as u32),
                Arg::U32(lda as u32),
                Arg::U32(ldb as u32),
                Arg::U32(ldc as u32),
                Arg::U64(stride_b as u64),
                Arg::U64(sc as u64),
                Arg::U32(e.relu as u32),
                Arg::U32(splits as u32),
                Arg::U32(kc as u32),
            ],
        )
    };
    if splits == 1 {
        return launch(c, stride_c, epi);
    }
    let need = splits * batch * m * n;
    let mut ws = WORKSPACE.lock().unwrap();
    if ws.as_ref().map_or(true, |w| w.len < need) {
        *ws = Some(gpu.alloc(need.max(1 << 20))?);
    }
    let wp = ws.as_ref().unwrap().ptr;
    launch(wp, m * n, GpuEpilogue::default())?;
    let total = batch * m * n;
    ks.reduce.launch(
        [total.div_ceil(256) as u32, 1, 1],
        [256, 1, 1],
        0,
        &[Arg::Ptr(wp), Arg::Ptr(c), Arg::Ptr(epi.bias), Arg::Ptr(epi.residual), Arg::U32((m * n) as u32), Arg::U32(n as u32), Arg::U32(total as u32), Arg::U32(splits as u32), Arg::U32(epi.relu as u32)],
    )
}

// ---------------------------------------------------------------------------
// GPU tensors and layers
// ---------------------------------------------------------------------------

/// A dense f32 tensor in GPU memory (row-major, like [`Tensor`]).
pub struct GpuTensor {
    pub buf: DevBuf,
    pub dims: Vec<usize>,
}

impl GpuTensor {
    pub fn from_host(t: &Tensor) -> Result<GpuTensor> {
        Ok(GpuTensor { buf: Gpu::get()?.upload(t.data())?, dims: t.dims().to_vec() })
    }
    pub fn to_host(&self) -> Result<Tensor> {
        let mut out = Tensor::empty(self.dims.clone());
        self.buf.read(out.data_mut())?;
        Ok(out)
    }
    pub fn empty(dims: &[usize]) -> Result<GpuTensor> {
        Ok(GpuTensor { buf: Gpu::get()?.alloc(dims.iter().product())?, dims: dims.to_vec() })
    }
    pub fn numel(&self) -> usize {
        self.dims.iter().product()
    }
}

fn launch_1d(k: &Kernel, total: usize, args: &[Arg]) -> Result<()> {
    k.launch([total.div_ceil(256).max(1) as u32, 1, 1], [256, 1, 1], 0, args)
}

/// im2col workspace, reused across layers (all work is ordered on one stream).
static COLS: std::sync::Mutex<Option<DevBuf>> = std::sync::Mutex::new(None);

/// A 2-d convolution (groups = 1) prepared for the GPU: folded weights `[cout, cin*kh*kw]`,
/// bias, and a ReLU fused into the GEMM epilogue.
pub struct GpuConv {
    w: DevBuf,
    b: DevBuf,
    cin: usize,
    cout: usize,
    k: [usize; 2],
    s: [usize; 2],
    p: [usize; 2],
    d: [usize; 2],
    relu: bool,
}

impl GpuConv {
    /// `Ok(None)` if this conv is not supported on the GPU path yet (grouped, not 2-d, or an
    /// activation other than ReLU).
    pub fn new(weight: &Tensor, bias: &Tensor, p: &ConvParams, act: Act) -> Result<Option<GpuConv>> {
        let wd = weight.dims();
        let relu = match act {
            Act::None => false,
            Act::Relu => true,
            _ => return Ok(None),
        };
        if wd.len() != 4 || p.groups != 1 {
            return Ok(None);
        }
        let gpu = Gpu::get()?;
        Ok(Some(GpuConv {
            w: gpu.upload(weight.data())?,
            b: gpu.upload(bias.data())?,
            cin: wd[1],
            cout: wd[0],
            k: [wd[2], wd[3]],
            s: [p.stride[1], p.stride[2]],
            p: [p.padding[1], p.padding[2]],
            d: [p.dilation[1], p.dilation[2]],
            relu,
        }))
    }

    /// `act(conv(x) + bias + residual)`.
    pub fn run(&self, x: &GpuTensor, residual: Option<&GpuTensor>) -> Result<GpuTensor> {
        let ks = kernels()?;
        let gpu = Gpu::get()?;
        let [n, c, h, w] = [x.dims[0], x.dims[1], x.dims[2], x.dims[3]];
        assert_eq!(c, self.cin, "GpuConv: channel mismatch");
        let oh = (h + 2 * self.p[0] - self.d[0] * (self.k[0] - 1) - 1) / self.s[0] + 1;
        let ow = (w + 2 * self.p[1] - self.d[1] * (self.k[1] - 1) - 1) / self.s[1] + 1;
        let (ohw, kk) = (oh * ow, c * self.k[0] * self.k[1]);
        let y = GpuTensor::empty(&[n, self.cout, oh, ow])?;
        if let Some(r) = residual {
            assert_eq!(r.dims, y.dims, "GpuConv: residual shape");
        }
        let epi = GpuEpilogue { bias: self.b.ptr, residual: residual.map_or(0, |r| r.buf.ptr), relu: self.relu };
        let pointwise = self.k == [1, 1] && self.s == [1, 1] && self.p == [0, 0];
        if pointwise {
            // B is the input itself: [cin, h*w] per image
            return sgemm(self.cout, ohw, kk, self.w.ptr, kk, x.buf.ptr, ohw, c * h * w, y.buf.ptr, ohw, self.cout * ohw, n, epi).map(|_| y);
        }
        let need = n * kk * ohw;
        let mut cols = COLS.lock().unwrap();
        if cols.as_ref().map_or(true, |b| b.len < need) {
            *cols = Some(gpu.alloc(need)?);
        }
        let cp = cols.as_ref().unwrap().ptr;
        let u = |v: usize| Arg::U32(v as u32);
        launch_1d(
            &ks.im2col,
            need,
            &[Arg::Ptr(x.buf.ptr), Arg::Ptr(cp), u(c), u(h), u(w), u(self.k[0]), u(self.k[1]), u(oh), u(ow), u(self.s[0]), u(self.s[1]), u(self.p[0]), u(self.p[1]), u(self.d[0]), u(self.d[1]), u(need)],
        )?;
        sgemm(self.cout, ohw, kk, self.w.ptr, kk, cp, ohw, kk * ohw, y.buf.ptr, ohw, self.cout * ohw, n, epi)?;
        Ok(y)
    }
}

impl GpuConv {
    /// The conv into `y` (`[n, cout, oh, ow]`), reading `x` (`[n, cin, h, w]`): the executor's entry point, which owns the
    /// buffers. ReLU (or nothing) is fused; `Ok(false)` means this conv's activation must be applied afterwards.
    pub fn run_into(&self, x: DevPtr, dims: [usize; 4], residual: Option<DevPtr>, y: DevPtr) -> Result<()> {
        let ks = kernels()?;
        let gpu = Gpu::get()?;
        let [n, c, h, w] = dims;
        assert_eq!(c, self.cin, "GpuConv: channel mismatch");
        let [oh, ow] = self.out_hw(h, w);
        let (ohw, kk) = (oh * ow, c * self.k[0] * self.k[1]);
        let epi = GpuEpilogue { bias: self.b.ptr, residual: residual.unwrap_or(0), relu: self.relu };
        if self.k == [1, 1] && self.s == [1, 1] && self.p == [0, 0] {
            return sgemm(self.cout, ohw, kk, self.w.ptr, kk, x, ohw, c * h * w, y, ohw, self.cout * ohw, n, epi);
        }
        let need = n * kk * ohw;
        let mut cols = COLS.lock().unwrap();
        if cols.as_ref().map_or(true, |b| b.len < need) {
            *cols = Some(gpu.alloc(need)?);
        }
        let cp = cols.as_ref().unwrap().ptr;
        let u = |v: usize| Arg::U32(v as u32);
        launch_1d(
            &ks.im2col,
            need,
            &[Arg::Ptr(x), Arg::Ptr(cp), u(c), u(h), u(w), u(self.k[0]), u(self.k[1]), u(oh), u(ow), u(self.s[0]), u(self.s[1]), u(self.p[0]), u(self.p[1]), u(self.d[0]), u(self.d[1]), u(need)],
        )?;
        sgemm(self.cout, ohw, kk, self.w.ptr, kk, cp, ohw, kk * ohw, y, ohw, self.cout * ohw, n, epi)
    }

    pub fn out_hw(&self, h: usize, w: usize) -> [usize; 2] {
        [(h + 2 * self.p[0] - self.d[0] * (self.k[0] - 1) - 1) / self.s[0] + 1, (w + 2 * self.p[1] - self.d[1] * (self.k[1] - 1) - 1) / self.s[1] + 1]
    }

    pub fn cout(&self) -> usize {
        self.cout
    }
}

// ---------------------------------------------------------------------------
// Graph ops: the kernels of ops.cu (compiled to ops.ptx by tools/gen_ptx.sh)
// ---------------------------------------------------------------------------

/// Activation codes of `act()` in ops.cu.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ActCode {
    pub code: i32,
    pub a: f32,
    pub b: f32,
}

impl ActCode {
    pub const NONE: ActCode = ActCode { code: 0, a: 0.0, b: 0.0 };
    pub fn of_act(a: Act) -> ActCode {
        match a {
            Act::None => ActCode::NONE,
            Act::Relu => ActCode { code: 1, a: 0.0, b: 0.0 },
            Act::Relu6 => ActCode { code: 2, a: 0.0, b: 0.0 },
            Act::LeakyRelu(s) => ActCode { code: 3, a: s, b: 0.0 },
        }
    }
}

pub struct Ops {
    _module: (),
    pub unary: Kernel,
    pub affine: Kernel,
    pub binary4: Kernel,
    pub concat_part: Kernel,
    pub concat_part4: Kernel,
    pub slice4: Kernel,
    pub binary_same4: Kernel,
    pub upsample4: Kernel,
    pub upsample: Kernel,
    pub slice: Kernel,
    pub permute: Kernel,
    pub pad: Kernel,
    pub maxpool: Kernel,
    pub avgpool: Kernel,
    pub plane_mean: Kernel,
    pub softmax: Kernel,
    pub transpose: Kernel,
    pub gconv: Kernel,
    /// Implicit-GEMM conv tiles (BM x BN): 128x128, 64x128, 128x64, 64x64, 32x256.
    /// 128x128, 64x128, 128x64, 64x64, 32x256; then 64x128, 128x64, 64x64, 32x256 with 16 rows of K per tile.
    pub igemm: [Kernel; 9],
    pub igemm_reduce: Kernel,
    pub igemm1: [Kernel; 5],
    /// `igemm` with a fused input batch norm.
    pub igemmp: [Kernel; 9],
    /// The same three families for 1x1 convolutions (stride 1, no padding, plane % 4 == 0): 16-byte input loads.
    pub igemmo: [Kernel; 9],
    pub igemmpo: [Kernel; 9],
    pub igemm1o: [Kernel; 5],
    pub dwconv: Kernel,
    /// Grouped 3x3 convolutions with 4, 8, 16 outputs per group.
    pub gconv3: [Kernel; 3],
    /// Batched GEMM tiles (as `igemm`), one GEMM per blockIdx.z.
    pub bgemm: [Kernel; 5],
    pub bgemm1: [Kernel; 5],
    /// Winograd GEMMs with the input transform fused: two-level, single-level (K <= 64), with a fused batch norm.
    pub wgemm: [Kernel; 5],
    pub wgemm1: [Kernel; 5],
    pub wgemmp: [Kernel; 5],
    pub wino_in: Kernel,
    pub wino_out: Kernel,
    /// Depthwise 3x3 / 5x5 at stride 1 / 2.
    pub dwconv_k: [[Kernel; 2]; 2],
}

/// (BM, BN, threads) of the conv/GEMM tiles.
const IGEMM_TILES: [(usize, usize, u32); 9] =
    [(128, 128, 256), (64, 128, 256), (128, 64, 256), (64, 64, 256), (32, 256, 256), (64, 128, 256), (128, 64, 256), (64, 64, 256), (32, 256, 256)];
/// Tiles every kernel family has (the rest: `igemm` only).
const BASE_TILES: usize = 5;

/// A dense 2-d convolution (groups = 1) by implicit GEMM, with any activation (and a second one) fused.
pub struct IgemmConv {
    wt: DevBuf,
    b: DevBuf,
    cin: usize,
    cout: usize,
    k: [usize; 2],
    s: [usize; 2],
    p: [usize; 2],
    d: [usize; 2],
    acts: [ActCode; 2],
    /// Per input size (h, w): the k-offset table. Per (n, h, w): the fastest tile.
    ktabs: std::sync::Mutex<std::collections::HashMap<(usize, usize), std::sync::Arc<DevBuf>>>,
    tiles: std::sync::Mutex<std::collections::HashMap<(usize, usize, usize), usize>>,
    /// A per-channel affine (+ relu) applied to the input as it is read: (scale, shift) per k, and relu.
    pre: Option<(DevBuf, bool)>,
}

/// A 3x3 stride-1 convolution (groups = 1, dilation 1) by Winograd F(2x2, 3x3): 2.25x fewer multiplies than direct.
/// The filter transform `U = G g G^T` is done in f64 and rounded once; the data transforms are adds and subtracts.
pub struct WinoConv {
    u: DevBuf,
    b: DevBuf,
    zeros: DevBuf,
    cin: usize,
    cout: usize,
    p: [usize; 2],
    acts: [ActCode; 2],
    ktabs: std::sync::Mutex<std::collections::HashMap<usize, std::sync::Arc<DevBuf>>>,
    tiles: std::sync::Mutex<std::collections::HashMap<usize, usize>>,
    /// scale, shift, relu, and (scale, shift) per channel padded for the fused GEMMs
    pre: Option<(DevBuf, DevBuf, bool, DevBuf)>,
}

impl WinoConv {
    /// Whether a convolution can run this way.
    pub fn fits(weight: &Tensor, p: &ConvParams) -> bool {
        let wd = weight.dims();
        wd.len() == 4 && wd[2] == 3 && wd[3] == 3 && p.groups == 1 && p.stride[1..] == [1, 1] && p.dilation[1..] == [1, 1] && p.padding[1] <= 2 && p.padding[2] <= 2
    }

    pub fn new(weight: &Tensor, bias: &Tensor, p: &ConvParams, acts: [ActCode; 2]) -> Result<WinoConv> {
        assert!(Self::fits(weight, p));
        let wd = weight.dims();
        let (m, c) = (wd[0], wd[1]);
        const G: [[f64; 3]; 4] = [[1.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0.0, 0.0, 1.0]];
        let w = weight.data();
        // u[xi][ci][m]
        let mut u = vec![0.0f32; 16 * c * m];
        for mo in 0..m {
            for ci in 0..c {
                let g = &w[(mo * c + ci) * 9..][..9];
                let mut gg = [[0.0f64; 3]; 4]; // G g
                for i in 0..4 {
                    for j in 0..3 {
                        gg[i][j] = (0..3).map(|k| G[i][k] * g[k * 3 + j] as f64).sum();
                    }
                }
                for i in 0..4 {
                    for j in 0..4 {
                        let v: f64 = (0..3).map(|k| gg[i][k] * G[j][k]).sum(); // (G g) G^T
                        u[((i * 4 + j) * c + ci) * m + mo] = v as f32;
                    }
                }
            }
        }
        let gpu = Gpu::get()?;
        Ok(WinoConv {
            u: gpu.upload(&u)?,
            b: gpu.upload(bias.data())?,
            zeros: gpu.alloc_zeroed(m)?,
            cin: c,
            cout: m,
            p: [p.padding[1], p.padding[2]],
            acts,
            ktabs: Default::default(),
            tiles: Default::default(),
            pre: None,
        })
    }

    /// As `IgemmConv::set_pre`.
    pub fn set_pre(&mut self, scale: &[f32], shift: &[f32], relu: bool) -> Result<()> {
        assert!(scale.len() == self.cin && shift.len() == self.cin);
        let g = Gpu::get()?;
        let mut ss: Vec<f32> = scale.iter().zip(shift).flat_map(|(a, b)| [*a, *b]).collect();
        ss.extend([0.0f32; 32]);
        self.pre = Some((g.upload(scale)?, g.upload(shift)?, relu, g.upload(&ss)?));
        Ok(())
    }

    pub fn out_hw(&self, h: usize, w: usize) -> [usize; 2] {
        [h + 2 * self.p[0] - 2, w + 2 * self.p[1] - 2]
    }

    pub fn run_into(&self, x: DevPtr, dims: [usize; 4], residual: Option<DevPtr>, y: DevPtr) -> Result<()> {
        let [n, c, h, w] = dims;
        assert_eq!(c, self.cin, "WinoConv: channel mismatch");
        let [oh, ow] = self.out_hw(h, w);
        let (th, tw) = (oh.div_ceil(2), ow.div_ceil(2));
        let t = n * th * tw;
        let gpu = Gpu::get()?;
        let o = ops()?;
        let mb = gpu.alloc(16 * self.cout * t)?;
        let u = |v: usize| Arg::U32(v as u32);
        let (ps, pf, pr) = self.pre.as_ref().map_or((0, 0, false), |p| (p.0.ptr, p.1.ptr, p.2));
        let ktab = {
            let mut m = self.ktabs.lock().unwrap();
            match m.get(&t) {
                Some(b) => b.clone(),
                None => {
                    let mut tab = Vec::with_capacity((c + 8) * 4);
                    for ci in 0..c {
                        tab.extend([f32::from_bits((ci * t) as u32), 0.0, 0.0, 0.0]);
                    }
                    tab.extend(std::iter::repeat(0.0f32).take(16 * 4));
                    let b = std::sync::Arc::new(gpu.upload(&tab)?);
                    m.insert(t, b.clone());
                    b
                }
            }
        };
        // option = tile + 5 * fused. Fused: the GEMMs read the image and form the transformed input themselves (no V
        // buffer); otherwise vk_wino_in writes V first. The same operations either way: the same bits.
        let run = |opt: usize| -> Result<()> {
            let (tile, fused) = (opt % BASE_TILES, opt >= BASE_TILES);
            let (bm, bn, nt) = IGEMM_TILES[tile];
            let grid = [t.div_ceil(bn) as u32, self.cout.div_ceil(bm) as u32, 16];
            if fused {
                let (ss, relu) = self.pre.as_ref().map_or((0, false), |p| (p.3.ptr, p.2));
                let args = [
                    Arg::Ptr(x), Arg::Ptr(self.u.ptr), Arg::Ptr(self.zeros.ptr), Arg::Ptr(0), Arg::Ptr(mb.ptr), Arg::Ptr(0), Arg::Ptr(ktab.ptr),
                    u(self.cout), u(t), u(c), u(c * h * w), u(h), u(w), u(th * tw), u(tw), u(1), u(1), u(self.p[0]), u(self.p[1]), u(c),
                    Arg::U32(0), Arg::F32(0.0), Arg::F32(0.0), Arg::U32(0), Arg::F32(0.0), Arg::F32(0.0), Arg::Ptr(ss), Arg::U32(relu as u32),
                    u(0), u(c * self.cout), u(self.cout * t),
                ];
                let ks = if self.pre.is_some() { &o.wgemmp } else if c <= 64 { &o.wgemm1 } else { &o.wgemm };
                return ks[tile].launch(grid, [nt, 1, 1], 0, &args);
            }
            let v = gpu.alloc(16 * c * t)?;
            launch_n(&o.wino_in, c * t, &[Arg::Ptr(x), Arg::Ptr(v.ptr), u(c), u(h), u(w), u(th), u(tw), u(t), u(self.p[0]), u(self.p[1]), u(c * t), Arg::Ptr(ps), Arg::Ptr(pf), Arg::U32(pr as u32)])?;
            // the plain float4 GEMMs where rows allow (the same bits; they pick their own tile, so every unfused
            // option runs the same thing)
            if self.cout % 4 == 0 && t % 4 == 0 && v.ptr % 16 == 0 && mb.ptr % 16 == 0 && self.u.ptr % 16 == 0 {
                return batched_matmul(self.u.ptr, v.ptr, mb.ptr, 16, self.cout, t, c);
            }
            let args = [
                Arg::Ptr(v.ptr), Arg::Ptr(self.u.ptr), Arg::Ptr(self.zeros.ptr), Arg::Ptr(0), Arg::Ptr(mb.ptr), Arg::Ptr(0), Arg::Ptr(ktab.ptr),
                u(self.cout), u(t), u(c), u(c * t), u(1), u(t), u(t), u(t), u(1), u(1), u(0), u(0), u(c),
                Arg::U32(0), Arg::F32(0.0), Arg::F32(0.0), Arg::U32(0), Arg::F32(0.0), Arg::F32(0.0), Arg::Ptr(0), Arg::U32(0),
                u(c * t), u(c * self.cout), u(self.cout * t),
            ];
            // K = channels <= 64: single-level sums, the same bits
            let ks = if c <= 64 { &o.bgemm1 } else { &o.bgemm };
            ks[tile].launch(grid, [nt, 1, 1], 0, &args)
        };
        let known = self.tiles.lock().unwrap().get(&t).copied();
        let opt = match known {
            Some(k) => k,
            None => {
                // every option gives the same bits; keep the fastest
                let mut best = (f32::INFINITY, 0);
                for k in 0..2 * BASE_TILES {
                    run(k)?;
                    let mut ms = f32::INFINITY;
                    for _ in 0..3 {
                        ms = ms.min(gpu.time_ms(|| run(k))?);
                    }
                    if ms < best.0 {
                        best = (ms, k);
                    }
                }
                if std::env::var_os("VANILLA_CUDA_TILES").is_some() {
                    eprintln!("wino {}->{} T={t}: tile {:?} fused {}", self.cin, self.cout, IGEMM_TILES[best.1 % BASE_TILES], best.1 >= BASE_TILES);
                }
                self.tiles.lock().unwrap().insert(t, best.1);
                best.1
            }
        };
        run(opt)?;
        let fused = opt >= BASE_TILES;
        let [a1, a2] = self.acts;
        launch_n(
            &o.wino_out,
            self.cout * t,
            &[Arg::Ptr(mb.ptr), Arg::Ptr(self.b.ptr), Arg::Ptr(residual.unwrap_or(0)), Arg::Ptr(y), u(self.cout), u(t), u(th), u(tw), u(oh), u(ow), u(self.cout * t),
              Arg::U32(a1.code as u32), Arg::F32(a1.a), Arg::F32(a1.b), Arg::U32(a2.code as u32), Arg::F32(a2.a), Arg::F32(a2.b), Arg::U32(fused as u32)],
        )
    }
}

/// `y[b] = a[b] . x[b]` for `b < batch`, with `at` holding each `a[b]` transposed (`[K, M]`), `x[b]` `[K, N]`, `y[b]`
/// `[M, N]`: the batched two-level-sum GEMMs (every tile the same bits).
pub fn batched_matmul(at: DevPtr, x: DevPtr, y: DevPtr, batch: usize, m: usize, n: usize, k: usize) -> Result<()> {
    batched_matmul_sums(at, x, y, batch, m, n, k, false)
}

/// The plain GEMM tiles (vk_gemm_*): (name suffix, BM, BN, threads).
const GEMM_TILES: [(&str, usize, usize, u32); 6] =
    [("128x128", 128, 128, 256), ("64x128", 64, 128, 256), ("128x64", 128, 64, 256), ("64x64", 64, 64, 256), ("64x128t", 64, 128, 128), ("128x64t", 128, 64, 128)];

/// As [`batched_matmul`]; `single`: one-level f32 sums over all of K (training, where cuDNN's error is the bar), else the
/// two-level sums. For K <= 64 the two are the same bits.
pub fn batched_matmul_sums(at: DevPtr, x: DevPtr, y: DevPtr, batch: usize, m: usize, n: usize, k: usize, single: bool) -> Result<()> {
    // the plain kernels: float4 rows (M, N multiples of 4, 16-byte aligned); the same bits as vk_bgemm_* when two-level
    if m % 4 == 0 && n % 4 == 0 && at % 16 == 0 && x % 16 == 0 && y % 16 == 0 && k > 0 {
        let one = single || k <= 64;
        let u = |v: usize| Arg::U32(v as u32);
        let args = [Arg::Ptr(at), Arg::Ptr(x), Arg::Ptr(y), u(m), u(n), u(k), u(k * m), u(k * n), u(m * n)];
        static NAMES: std::sync::OnceLock<[[&'static str; 6]; 2]> = std::sync::OnceLock::new();
        let names = NAMES.get_or_init(|| {
            let f = |pre: &str| GEMM_TILES.map(|(t, ..)| &*Box::leak(format!("{pre}{t}").into_boxed_str()));
            [f("vk_gemm_"), f("vk_gemm1_")]
        });
        let go = |t: usize| {
            let (_, bm, bn, nt) = GEMM_TILES[t];
            kern(names[one as usize][t])?.launch([n.div_ceil(bn) as u32, m.div_ceil(bm) as u32, batch as u32], [nt, 1, 1], 0, &args)
        };
        static TILE: std::sync::Mutex<Option<std::collections::HashMap<(usize, usize, usize, usize, bool), usize>>> = std::sync::Mutex::new(None);
        let key = (batch, m, n, k, one);
        let known = TILE.lock().unwrap().get_or_insert_with(Default::default).get(&key).copied();
        let tile = match known {
            Some(t) => t,
            None => {
                let gpu = Gpu::get()?;
                let mut best = (f32::INFINITY, 0);
                for t in 0..GEMM_TILES.len() {
                    go(t)?;
                    let mut ms = f32::INFINITY;
                    for _ in 0..3 {
                        ms = ms.min(gpu.time_ms(|| go(t))?);
                    }
                    if ms < best.0 {
                        best = (ms, t);
                    }
                }
                TILE.lock().unwrap().get_or_insert_with(Default::default).insert(key, best.1);
                best.1
            }
        };
        return go(tile);
    }
    static TABS: std::sync::Mutex<Option<std::collections::HashMap<(usize, usize, usize), std::sync::Arc<(DevBuf, DevBuf)>>>> = std::sync::Mutex::new(None);
    let gpu = Gpu::get()?;
    let o = ops()?;
    let tabs = {
        let mut g = TABS.lock().unwrap();
        let map = g.get_or_insert_with(Default::default);
        // the offset table depends on (k, n); the zero bias covers m
        match map.get(&(k, n, m)) {
            Some(t) => t.clone(),
            None => {
                let mut tab = Vec::with_capacity((k + 16) * 4);
                for ci in 0..k {
                    tab.extend([f32::from_bits((ci * n) as u32), 0.0, 0.0, 0.0]);
                }
                tab.extend(std::iter::repeat(0.0f32).take(16 * 4));
                let t = std::sync::Arc::new((gpu.upload(&tab)?, gpu.alloc_zeroed(m)?));
                map.insert((k, n, m), t.clone());
                t
            }
        }
    };
    let u = |v: usize| Arg::U32(v as u32);
    let args = [
        Arg::Ptr(x), Arg::Ptr(at), Arg::Ptr(tabs.1.ptr), Arg::Ptr(0), Arg::Ptr(y), Arg::Ptr(0), Arg::Ptr(tabs.0.ptr),
        u(m), u(n), u(k), u(k * n), u(1), u(n), u(n), u(n), u(1), u(1), u(0), u(0), u(k),
        Arg::U32(0), Arg::F32(0.0), Arg::F32(0.0), Arg::U32(0), Arg::F32(0.0), Arg::F32(0.0), Arg::Ptr(0), Arg::U32(0),
        u(k * n), u(k * m), u(m * n),
    ];
    let ks = if k <= 64 { &o.bgemm1 } else { &o.bgemm };
    let go = |t: usize| {
        let (bm, bn, nt) = IGEMM_TILES[t];
        ks[t].launch([n.div_ceil(bn) as u32, m.div_ceil(bm) as u32, batch as u32], [nt, 1, 1], 0, &args)
    };
    // the tiles give the same bits: time them once per shape and keep the fastest
    static TILE: std::sync::Mutex<Option<std::collections::HashMap<(usize, usize, usize, usize), usize>>> = std::sync::Mutex::new(None);
    let key = (batch, m, n, k);
    let known = TILE.lock().unwrap().get_or_insert_with(Default::default).get(&key).copied();
    let tile = match known {
        Some(t) => t,
        None => {
            let mut best = (f32::INFINITY, 3);
            for t in 0..BASE_TILES {
                go(t)?;
                let mut ms = f32::INFINITY;
                for _ in 0..3 {
                    ms = ms.min(gpu.time_ms(|| go(t))?);
                }
                if ms < best.0 {
                    best = (ms, t);
                }
            }
            TILE.lock().unwrap().get_or_insert_with(Default::default).insert(key, best.1);
            best.1
        }
    };
    go(tile)
}

/// Split-K workspace for the conv kernels.
static IGEMM_WS: std::sync::Mutex<Option<DevBuf>> = std::sync::Mutex::new(None);

impl IgemmConv {
    /// `weight` `[cout, cin, kh, kw]`; `acts` applied in order after bias and residual.
    pub fn new(weight: &Tensor, bias: &Tensor, p: &ConvParams, acts: [ActCode; 2]) -> Result<IgemmConv> {
        let wd = weight.dims();
        assert!(wd.len() == 4 && p.groups == 1);
        let (m, k) = (wd[0], wd[1] * wd[2] * wd[3]);
        // Wt [K, M]
        let w = weight.data();
        let mut wt = vec![0.0f32; k * m];
        for (r, row) in w.chunks(k).enumerate() {
            for (c, v) in row.iter().enumerate() {
                wt[c * m + r] = *v;
            }
        }
        let gpu = Gpu::get()?;
        Ok(IgemmConv {
            wt: gpu.upload(&wt)?,
            b: gpu.upload(bias.data())?,
            cin: wd[1],
            cout: wd[0],
            k: [wd[2], wd[3]],
            s: [p.stride[1], p.stride[2]],
            p: [p.padding[1], p.padding[2]],
            d: [p.dilation[1], p.dilation[2]],
            acts,
            ktabs: Default::default(),
            tiles: Default::default(),
            pre: None,
        })
    }

    /// The geometry alone: the weights and bias come with each call (`run_with`), as in training.
    pub fn geometry(cin: usize, cout: usize, k: [usize; 2], s: [usize; 2], p: [usize; 2], d: [usize; 2]) -> Result<IgemmConv> {
        let gpu = Gpu::get()?;
        Ok(IgemmConv { wt: gpu.alloc(1)?, b: gpu.alloc(1)?, cin, cout, k, s, p, d, acts: [ActCode::NONE; 2], ktabs: Default::default(), tiles: Default::default(), pre: None })
    }

    /// Read the input through `relu?(x * scale[c] + shift[c])` (a batch norm before the conv), padding still 0.
    pub fn set_pre(&mut self, scale: &[f32], shift: &[f32], relu: bool) -> Result<()> {
        assert!(scale.len() == self.cin && shift.len() == self.cin);
        let per = self.k[0] * self.k[1];
        let mut v = Vec::with_capacity((self.cin * per + 8) * 2);
        for c in 0..self.cin {
            for _ in 0..per {
                v.extend([scale[c], shift[c]]);
            }
        }
        v.extend([0.0f32; 32]);
        self.pre = Some((Gpu::get()?.upload(&v)?, relu));
        Ok(())
    }

    pub fn out_hw(&self, h: usize, w: usize) -> [usize; 2] {
        [(h + 2 * self.p[0] - self.d[0] * (self.k[0] - 1) - 1) / self.s[0] + 1, (w + 2 * self.p[1] - self.d[1] * (self.k[1] - 1) - 1) / self.s[1] + 1]
    }

    fn ktab(&self, h: usize, w: usize) -> Result<std::sync::Arc<DevBuf>> {
        let mut t = self.ktabs.lock().unwrap();
        if let Some(b) = t.get(&(h, w)) {
            return Ok(b.clone());
        }
        let (kh, kw) = (self.k[0], self.k[1]);
        let mut v = Vec::with_capacity(self.cin * kh * kw * 4);
        for ci in 0..self.cin {
            for ky in 0..kh {
                for kx in 0..kw {
                    let (dy, dx) = (ky * self.d[0], kx * self.d[1]);
                    for x in [(ci * h * w + dy * w + dx) as u32, dy as u32, dx as u32, 0] {
                        v.push(f32::from_bits(x));
                    }
                }
            }
        }
        // 8 zero entries past K: the kernel loads one tile ahead without bounds checks (the values are masked)
        v.extend(std::iter::repeat(0.0f32).take(16 * 4));
        let b = std::sync::Arc::new(Gpu::get()?.upload(&v)?);
        t.insert((h, w), b.clone());
        Ok(b)
    }

    /// K splits, from the shape alone (never from timing, so results never depend on it): enough blocks of the
    /// smallest tile to fill a GPU, each with at least 256 of K.
    fn splits(&self, n_pix: usize) -> usize {
        let kk = self.cin * self.k[0] * self.k[1];
        let blocks = self.cout.div_ceil(64) * n_pix.div_ceil(64);
        let mut s = 1;
        while blocks * s < 48 && kk / (s * 2) >= 256 && s < 16 {
            s *= 2;
        }
        s
    }

    /// `y` (`[n, cout, oh, ow]`) from `x` (`[n, cin, h, w]`), with the bias, the residual and the activations.
    pub fn run_into(&self, x: DevPtr, dims: [usize; 4], residual: Option<DevPtr>, y: DevPtr) -> Result<()> {
        self.run_with((self.wt.ptr, self.b.ptr), x, dims, residual, y)
    }

    /// As `run_into`, with the weights `wt` (`[K, cout]`) and bias given.
    pub fn run_with(&self, wb: (DevPtr, DevPtr), x: DevPtr, dims: [usize; 4], residual: Option<DevPtr>, y: DevPtr) -> Result<()> {
        let [n, c, h, w] = dims;
        assert_eq!(c, self.cin, "IgemmConv: channel mismatch");
        let tile = {
            let known = self.tiles.lock().unwrap().get(&(n, h, w)).copied();
            match known {
                Some(t) => t,
                None => {
                    // time each tile (they give identical bits) and keep the fastest
                    let gpu = Gpu::get()?;
                    let mut best = (f32::INFINITY, 0);
                    let kk = c * self.k[0] * self.k[1];
                    // K <= 64: the single-level families (five tiles); otherwise every tile, fused batch norm included
                    let n_tiles = if kk <= 64 && self.pre.is_none() { BASE_TILES } else { IGEMM_TILES.len() };
                    for t in 0..n_tiles {
                        self.launch(t, wb, x, dims, residual, y)?;
                        let mut ms = f32::INFINITY;
                        for _ in 0..3 {
                            ms = ms.min(gpu.time_ms(|| self.launch(t, wb, x, dims, residual, y))?);
                        }
                        if ms < best.0 {
                            best = (ms, t);
                        }
                    }
                    if std::env::var_os("VANILLA_CUDA_TILES").is_some() {
                        eprintln!("igemm {}->{} k{}x{} n{n} {h}x{w}: tile {:?}", self.cin, self.cout, self.k[0], self.k[1], IGEMM_TILES[best.1]);
                    }
                    self.tiles.lock().unwrap().insert((n, h, w), best.1);
                    best.1
                }
            }
        };
        self.launch(tile, wb, x, dims, residual, y)
    }

    fn launch(&self, tile: usize, wb: (DevPtr, DevPtr), x: DevPtr, dims: [usize; 4], residual: Option<DevPtr>, y: DevPtr) -> Result<()> {
        let o = ops()?;
        let [n, c, h, w] = dims;
        let [oh, ow] = self.out_hw(h, w);
        let (m, n_pix, kk) = (self.cout, n * oh * ow, c * self.k[0] * self.k[1]);
        let splits = self.splits(n_pix);
        // split points at multiples of 64: the fold points of every tile variant line up
        let kc = (kk.div_ceil(splits)).div_ceil(64) * 64;
        let splits = kk.div_ceil(kc);
        let ktab = self.ktab(h, w)?;
        let mut ws_guard = IGEMM_WS.lock().unwrap();
        let ws = if splits > 1 {
            let need = splits * m * n_pix;
            if ws_guard.as_ref().map_or(true, |b| b.len < need) {
                *ws_guard = Some(Gpu::get()?.alloc(need)?);
            }
            ws_guard.as_ref().unwrap().ptr
        } else {
            0
        };
        let u = |v: usize| Arg::U32(v as u32);
        let [a1, a2] = self.acts;
        let args = [
            Arg::Ptr(x), Arg::Ptr(wb.0), Arg::Ptr(wb.1), Arg::Ptr(residual.unwrap_or(0)), Arg::Ptr(y), Arg::Ptr(ws), Arg::Ptr(ktab.ptr),
            u(m), u(n_pix), u(kk), u(c * h * w), u(h), u(w), u(oh * ow), u(ow), u(self.s[0]), u(self.s[1]), u(self.p[0]), u(self.p[1]), u(kc),
            Arg::U32(a1.code as u32), Arg::F32(a1.a), Arg::F32(a1.b), Arg::U32(a2.code as u32), Arg::F32(a2.a), Arg::F32(a2.b),
            Arg::Ptr(self.pre.as_ref().map_or(0, |p| p.0.ptr)), Arg::U32(self.pre.as_ref().is_some_and(|p| p.1) as u32),
        ];
        let (bm, bn, nt) = IGEMM_TILES[tile];
        // with K <= 64 the two-level sum folds once, at the end, into zero: the single-level kernels give the same bits
        // (a fused batch norm: the two-level kernels with it, whatever K is)
        let one = self.k == [1, 1] && self.s == [1, 1] && self.p == [0, 0] && (oh * ow) % 4 == 0;
        let ks: &[Kernel] = match (self.pre.is_some(), kk <= 64, one) {
            (true, _, false) => &o.igemmp,
            (true, _, true) => &o.igemmpo,
            (false, true, false) => &o.igemm1,
            (false, true, true) => &o.igemm1o,
            (false, false, false) => &o.igemm,
            (false, false, true) => &o.igemmo,
        };
        ks[tile].launch([n_pix.div_ceil(bn) as u32, m.div_ceil(bm) as u32, splits as u32], [nt, 1, 1], 0, &args)?;
        if splits > 1 {
            let mut a = args.to_vec();
            a.push(u(splits));
            launch_n(&o.igemm_reduce, m * n_pix, &a)?;
        }
        Ok(())
    }
}

fn ops_module() -> Result<&'static crate::runtime::cuda::Module> {
    static M: OnceLock<std::result::Result<crate::runtime::cuda::Module, String>> = OnceLock::new();
    M.get_or_init(|| Gpu::get().and_then(|g| g.load_ptx(include_str!("cuda/ops.ptx"))).map_err(|e| e.0)).as_ref().map_err(|e| crate::runtime::cuda::CudaError(e.clone()))
}

/// A kernel of the ops module by name (looked up once).
pub fn kern(name: &'static str) -> Result<&'static Kernel> {
    static T: std::sync::Mutex<Vec<(&'static str, &'static Kernel)>> = std::sync::Mutex::new(Vec::new());
    let mut t = T.lock().unwrap();
    if let Some((_, k)) = t.iter().find(|(n, _)| *n == name) {
        return Ok(k);
    }
    let k: &'static Kernel = Box::leak(Box::new(ops_module()?.function(name)?));
    t.push((name, k));
    Ok(k)
}

pub fn ops() -> Result<&'static Ops> {
    static K: OnceLock<std::result::Result<Ops, String>> = OnceLock::new();
    K.get_or_init(|| {
        let go = || -> Result<Ops> {
            let m = ops_module()?;
            let f = |n: &str| m.function(n);
            Ok(Ops {
                unary: f("vk_unary")?,
                affine: f("vk_affine")?,
                binary4: f("vk_binary4")?,
                concat_part: f("vk_concat_part")?,
                concat_part4: f("vk_concat_part4")?,
                slice4: f("vk_slice4")?,
                binary_same4: f("vk_binary_same4")?,
                upsample4: f("vk_upsample4")?,
                upsample: f("vk_upsample")?,
                slice: f("vk_slice")?,
                permute: f("vk_permute")?,
                pad: f("vk_pad")?,
                maxpool: f("vk_maxpool")?,
                avgpool: f("vk_avgpool")?,
                plane_mean: f("vk_plane_mean")?,
                softmax: f("vk_softmax")?,
                transpose: f("vk_transpose")?,
                gconv: f("vk_gconv")?,
                igemm: [f("vk_igemm_128x128")?, f("vk_igemm_64x128")?, f("vk_igemm_128x64")?, f("vk_igemm_64x64")?, f("vk_igemm_32x256")?,
                    f("vk_igemm_64x128k16")?, f("vk_igemm_128x64k16")?, f("vk_igemm_64x64k16")?, f("vk_igemm_32x256k16")?],
                igemm_reduce: f("vk_igemm_reduce")?,
                igemm1: [f("vk_igemm1_128x128")?, f("vk_igemm1_64x128")?, f("vk_igemm1_128x64")?, f("vk_igemm1_64x64")?, f("vk_igemm1_32x256")?],
                igemmp: [
                    f("vk_igemmp_128x128")?, f("vk_igemmp_64x128")?, f("vk_igemmp_128x64")?, f("vk_igemmp_64x64")?, f("vk_igemmp_32x256")?,
                    f("vk_igemmp_64x128k16")?, f("vk_igemmp_128x64k16")?, f("vk_igemmp_64x64k16")?, f("vk_igemmp_32x256k16")?,
                ],
                igemmo: [
                    f("vk_igemmo_128x128")?, f("vk_igemmo_64x128")?, f("vk_igemmo_128x64")?, f("vk_igemmo_64x64")?, f("vk_igemmo_32x256")?,
                    f("vk_igemmo_64x128k16")?, f("vk_igemmo_128x64k16")?, f("vk_igemmo_64x64k16")?, f("vk_igemmo_32x256k16")?,
                ],
                igemmpo: [
                    f("vk_igemmpo_128x128")?, f("vk_igemmpo_64x128")?, f("vk_igemmpo_128x64")?, f("vk_igemmpo_64x64")?, f("vk_igemmpo_32x256")?,
                    f("vk_igemmpo_64x128k16")?, f("vk_igemmpo_128x64k16")?, f("vk_igemmpo_64x64k16")?, f("vk_igemmpo_32x256k16")?,
                ],
                igemm1o: [f("vk_igemm1o_128x128")?, f("vk_igemm1o_64x128")?, f("vk_igemm1o_128x64")?, f("vk_igemm1o_64x64")?, f("vk_igemm1o_32x256")?],
                dwconv: f("vk_dwconv")?,
                gconv3: [f("vk_gconv3_4")?, f("vk_gconv3_8")?, f("vk_gconv3_16")?],
                bgemm: [f("vk_bgemm_128x128")?, f("vk_bgemm_64x128")?, f("vk_bgemm_128x64")?, f("vk_bgemm_64x64")?, f("vk_bgemm_32x256")?],
                bgemm1: [f("vk_bgemm1_128x128")?, f("vk_bgemm1_64x128")?, f("vk_bgemm1_128x64")?, f("vk_bgemm1_64x64")?, f("vk_bgemm1_32x256")?],
                wgemm: [f("vk_wgemm_128x128")?, f("vk_wgemm_64x128")?, f("vk_wgemm_128x64")?, f("vk_wgemm_64x64")?, f("vk_wgemm_32x256")?],
                wgemm1: [f("vk_wgemm1_128x128")?, f("vk_wgemm1_64x128")?, f("vk_wgemm1_128x64")?, f("vk_wgemm1_64x64")?, f("vk_wgemm1_32x256")?],
                wgemmp: [f("vk_wgemmp_128x128")?, f("vk_wgemmp_64x128")?, f("vk_wgemmp_128x64")?, f("vk_wgemmp_64x64")?, f("vk_wgemmp_32x256")?],
                wino_in: f("vk_wino_in")?,
                wino_out: f("vk_wino_out")?,
                dwconv_k: [[f("vk_dwconv3s1")?, f("vk_dwconv3s2")?], [f("vk_dwconv5s1")?, f("vk_dwconv5s2")?]],
                _module: (),
            })
        };
        go().map_err(|e| e.0)
    })
    .as_ref()
    .map_err(|e| crate::runtime::cuda::CudaError(e.clone()))
}

/// Grid for a grid-stride elementwise kernel over `n` items.
pub fn launch_n(k: &Kernel, n: usize, args: &[Arg]) -> Result<()> {
    let blocks = n.div_ceil(256).clamp(1, 65535) as u32;
    k.launch([blocks, 1, 1], [256, 1, 1], 0, args)
}

/// One warp per item (`vk_plane_mean`, `vk_softmax`).
pub fn launch_warps(k: &Kernel, items: usize, args: &[Arg]) -> Result<()> {
    k.launch([items.div_ceil(8).max(1) as u32, 1, 1], [256, 1, 1], 0, args)
}

/// Square max-pool (kernel `k`, stride `s`, padding `p`, floor mode) on `[n, c, h, w]`.
pub fn max_pool(x: &GpuTensor, k: usize, s: usize, p: usize) -> Result<GpuTensor> {
    let [n, c, h, w] = [x.dims[0], x.dims[1], x.dims[2], x.dims[3]];
    let (oh, ow) = ((h + 2 * p - k) / s + 1, (w + 2 * p - k) / s + 1);
    let y = GpuTensor::empty(&[n, c, oh, ow])?;
    let tot = y.numel();
    let u = |v: usize| Arg::U32(v as u32);
    launch_1d(&kernels()?.maxpool, tot, &[Arg::Ptr(x.buf.ptr), Arg::Ptr(y.buf.ptr), u(h), u(w), u(oh), u(ow), u(k), u(s), u(p), u(tot)])?;
    Ok(y)
}

/// Global average pool `[n, c, h, w] -> [n, c]`.
pub fn global_avg_pool(x: &GpuTensor) -> Result<GpuTensor> {
    let (nc, hw) = (x.dims[0] * x.dims[1], x.dims[2] * x.dims[3]);
    let y = GpuTensor::empty(&[x.dims[0], x.dims[1]])?;
    launch_1d(&kernels()?.gap, nc, &[Arg::Ptr(x.buf.ptr), Arg::Ptr(y.buf.ptr), Arg::U32(hw as u32), Arg::U32(nc as u32)])?;
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ptx_is_well_formed_text() {
        for (t, fmas) in [(BIG, 64 * BK), (SMALL, 16 * BK)] {
            let p = sgemm_ptx("k", t);
            assert_eq!(p.matches('{').count(), p.matches('}').count());
            assert_eq!(p.matches("fma.rn.f32").count(), fmas);
        }
    }

    /// Runs only where a CUDA GPU is present.
    #[test]
    fn conv_and_pools_match_cpu() {
        if Gpu::get().is_err() {
            return;
        }
        let mut rng = crate::tensor::rng::Rng::new(9);
        for (xd, wd, s, p, d, relu, res) in [([2, 5, 9, 11], [7, 5, 3, 3], 1, 1, 1, true, true), ([1, 3, 20, 20], [16, 3, 7, 7], 2, 3, 1, true, false), ([3, 16, 8, 8], [32, 16, 1, 1], 1, 0, 1, false, true), ([2, 8, 10, 10], [12, 8, 1, 1], 2, 0, 1, false, false), ([1, 4, 12, 12], [6, 4, 3, 3], 1, 2, 2, true, false)] {
            let prm = ConvParams::uniform(2, s, p, d, 1);
            let x = Tensor::randn(xd, &mut rng);
            let w = Tensor::randn(wd, &mut rng);
            let b = Tensor::randn([wd[0]], &mut rng);
            let y0 = crate::kernels::conv::conv_forward(&x, &w, Some(&b), &prm);
            let r = res.then(|| Tensor::randn(y0.dims(), &mut rng));
            let act = if relu { Act::Relu } else { Act::None };
            let want = crate::kernels::conv::conv_forward_fused(&x, &w, Some(&b), r.as_ref(), &prm, act, None);
            let gc = GpuConv::new(&w, &b, &prm, act).unwrap().unwrap();
            let gr = r.as_ref().map(|r| GpuTensor::from_host(r).unwrap());
            let got = gc.run(&GpuTensor::from_host(&x).unwrap(), gr.as_ref()).unwrap().to_host().unwrap();
            assert!(got.allclose(&want, 1e-4, 1e-4), "conv {xd:?} {wd:?}: max diff {}", got.max_abs_diff(&want));
        }
        let mut x = Tensor::randn([2, 3, 13, 12], &mut rng);
        x.data_mut()[7] = f32::NAN;
        for (k, s, p) in [(3, 2, 1), (2, 2, 0)] {
            let want = crate::kernels::pool::max_pool_forward(&x, &crate::kernels::PoolParams::uniform(2, k, s, p), false).0;
            let got = max_pool(&GpuTensor::from_host(&x).unwrap(), k, s, p).unwrap().to_host().unwrap();
            for (a, b) in got.data().iter().zip(want.data()) {
                assert!(a == b || (a.is_nan() && b.is_nan()), "maxpool {a} vs {b}");
            }
        }
        let x = Tensor::randn([2, 3, 7, 7], &mut rng);
        let want = crate::kernels::pool::global_avg_pool(&x).flatten_from(1);
        let got = global_avg_pool(&GpuTensor::from_host(&x).unwrap()).unwrap().to_host().unwrap();
        assert!(got.allclose(&want, 1e-5, 1e-5));
    }

    #[test]
    fn sgemm_matches_cpu() {
        let Ok(gpu) = Gpu::get() else { return };
        let mut rng = crate::tensor::rng::Rng::new(5);
        // covers both tiles, split-K (small output, long K) and ragged edges
        for (m, n, k, batch) in [(1, 1, 1, 1), (37, 53, 29, 2), (128, 128, 8, 1), (130, 257, 300, 3), (64, 3136, 576, 2), (256, 196, 2304, 1), (512, 49, 4608, 2), (1000, 3, 777, 1), (600, 700, 50, 1)] {
            let a: Vec<f32> = (0..m * k).map(|_| rng.normal()).collect();
            let b: Vec<f32> = (0..batch * k * n).map(|_| rng.normal()).collect();
            let bias: Vec<f32> = (0..m).map(|_| rng.normal()).collect();
            let res: Vec<f32> = (0..batch * m * n).map(|_| rng.normal()).collect();
            let (da, db, dbias, dres) = (gpu.upload(&a).unwrap(), gpu.upload(&b).unwrap(), gpu.upload(&bias).unwrap(), gpu.upload(&res).unwrap());
            let dc = gpu.alloc(batch * m * n).unwrap();
            sgemm(m, n, k, da.ptr, k, db.ptr, n, k * n, dc.ptr, n, m * n, batch, GpuEpilogue { bias: dbias.ptr, residual: dres.ptr, relu: true }).unwrap();
            let got = dc.to_vec().unwrap();
            for bi in 0..batch {
                for i in 0..m {
                    for j in 0..n {
                        let mut s = 0.0f64;
                        for p in 0..k {
                            s += a[i * k + p] as f64 * b[bi * k * n + p * n + j] as f64;
                        }
                        let want = (s + bias[i] as f64 + res[bi * m * n + i * n + j] as f64).max(0.0) as f32;
                        let g = got[bi * m * n + i * n + j];
                        assert!((g - want).abs() <= 1e-4 * (1.0 + want.abs()) + 1e-5 * k as f32, "({m},{n},{k}) b{bi} [{i},{j}]: {g} vs {want}");
                    }
                }
            }
        }
    }
}
