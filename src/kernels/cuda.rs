//! CUDA kernels, written as PTX by the engine itself.
//!
//! The PTX text is generated here (fully unrolled inner loops, explicit registers) and
//! JIT-compiled by the NVIDIA driver for the installed GPU on first use. Targets PTX ISA 6.0 /
//! sm_50, so one module runs on every GPU from Maxwell on.

use crate::runtime::cuda::{Arg, DevPtr, Gpu, Kernel, Module, Result};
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
// SGEMM: C[b] = A * B[b] (row-major), 128x128 block tile, 8x8 per thread
// ---------------------------------------------------------------------------

const BM: usize = 128;
const BN: usize = 128;
const BK: usize = 8;
const THREADS: usize = 256;

fn sgemm_ptx() -> String {
    let mut s = String::new();
    let w = &mut s;
    let _ = writeln!(w, ".version 6.0\n.target sm_50\n.address_size 64\n");
    let _ = writeln!(
        w,
        ".visible .entry vc_sgemm(\n  .param .u64 pA, .param .u64 pB, .param .u64 pC, .param .u64 pBias, .param .u64 pR,\n  .param .u32 pM, .param .u32 pN, .param .u32 pK, .param .u32 pLda, .param .u32 pLdb, .param .u32 pLdc,\n  .param .u64 pSB, .param .u64 pSC, .param .u32 pRelu)\n{{"
    );
    let _ = writeln!(
        w,
        "  .reg .pred %p<8>;\n  .reg .pred %pam, %pbk, %pdone, %prow, %pcol, %phb, %phr, %prelu;\n  .reg .b32 %r<16>;\n  .reg .b32 %th, %tx, %ty, %bx, %by, %bz, %M, %N, %K, %lda, %ldb, %ldc, %relu, %k0, %gm, %gn, %ak, %bk, %row, %col, %kk;\n  .reg .b64 %rd<16>;\n  .reg .b64 %A, %B, %C, %Bias, %R, %SB, %SC, %Arow, %sAst, %sBst, %sAld, %sBld;\n  .reg .f32 %acc<64>;\n  .reg .f32 %a<8>;\n  .reg .f32 %b<8>;\n  .reg .f32 %la<4>;\n  .reg .f32 %lb<4>;\n  .reg .f32 %v, %t;\n  .shared .align 16 .f32 sA[{}];\n  .shared .align 16 .f32 sB[{}];",
        BK * BM,
        BK * BN
    );
    // parameters and coordinates
    for (r, p) in [("%A", "pA"), ("%B", "pB"), ("%C", "pC"), ("%Bias", "pBias"), ("%R", "pR"), ("%SB", "pSB"), ("%SC", "pSC")] {
        let _ = writeln!(w, "  ld.param.u64 {r}, [{p}];");
    }
    for (r, p) in [("%M", "pM"), ("%N", "pN"), ("%K", "pK"), ("%lda", "pLda"), ("%ldb", "pLdb"), ("%ldc", "pLdc"), ("%relu", "pRelu")] {
        let _ = writeln!(w, "  ld.param.u32 {r}, [{p}];");
    }
    let _ = writeln!(
        w,
        "  mov.u32 %th, %tid.x;\n  mov.u32 %bx, %ctaid.x;\n  mov.u32 %by, %ctaid.y;\n  mov.u32 %bz, %ctaid.z;\n  and.b32 %tx, %th, 15;\n  shr.u32 %ty, %th, 4;"
    );
    // batch offsets: B += bz*SB, C/R += bz*SC (elements)
    let _ = writeln!(
        w,
        "  cvt.u64.u32 %rd0, %bz;\n  mul.lo.u64 %rd1, %rd0, %SB;\n  shl.b64 %rd1, %rd1, 2;\n  add.u64 %B, %B, %rd1;\n  mul.lo.u64 %rd1, %rd0, %SC;\n  shl.b64 %rd1, %rd1, 2;\n  add.u64 %C, %C, %rd1;\n  setp.ne.u64 %phr, %R, 0;\n  @%phr add.u64 %R, %R, %rd1;\n  setp.ne.u64 %phb, %Bias, 0;\n  setp.ne.u32 %prelu, %relu, 0;"
    );
    // A tile loads: row = tid>>1, k = (tid&1)*4 ; gm = by*128 + row
    let _ = writeln!(
        w,
        "  shr.u32 %r0, %th, 1;\n  and.b32 %ak, %th, 1;\n  shl.b32 %ak, %ak, 2;\n  mad.lo.u32 %gm, %by, {BM}, %r0;\n  setp.lt.u32 %pam, %gm, %M;\n  mul.wide.u32 %rd2, %gm, %lda;\n  shl.b64 %rd2, %rd2, 2;\n  add.u64 %Arow, %A, %rd2;"
    );
    // shared store address for A: sA[(ak)*128 + row] (transposed: [k][m])
    let _ = writeln!(w, "  mad.lo.u32 %r1, %ak, {BM}, %r0;\n  shl.b32 %r1, %r1, 2;\n  mov.u64 %rd3, sA;\n  cvt.u64.u32 %rd4, %r1;\n  add.u64 %sAst, %rd3, %rd4;");
    // B tile loads: k = tid>>5, n = (tid&31)*4 ; gn = bx*128 + n
    let _ = writeln!(
        w,
        "  shr.u32 %bk, %th, 5;\n  and.b32 %r2, %th, 31;\n  shl.b32 %r2, %r2, 2;\n  mad.lo.u32 %gn, %bx, {BN}, %r2;\n  mad.lo.u32 %r3, %bk, {BN}, %r2;\n  shl.b32 %r3, %r3, 2;\n  mov.u64 %rd5, sB;\n  cvt.u64.u32 %rd6, %r3;\n  add.u64 %sBst, %rd5, %rd6;"
    );
    // shared read bases: sA[k][ty*8], sB[k][tx*8]
    let _ = writeln!(w, "  shl.b32 %r4, %ty, 5;\n  cvt.u64.u32 %rd7, %r4;\n  add.u64 %sAld, %rd3, %rd7;\n  shl.b32 %r5, %tx, 5;\n  cvt.u64.u32 %rd8, %r5;\n  add.u64 %sBld, %rd5, %rd8;");
    for i in 0..64 {
        let _ = writeln!(w, "  mov.f32 %acc{i}, 0f00000000;");
    }
    let _ = writeln!(w, "  mov.u32 %k0, 0;\nLOOP:\n  setp.ge.u32 %pdone, %k0, %K;\n  @%pdone bra END;");
    // global -> registers (predicated, zero fill)
    for q in 0..4 {
        let _ = writeln!(
            w,
            "  add.u32 %kk, %k0, %ak;\n  add.u32 %kk, %kk, {q};\n  setp.lt.u32 %p0, %kk, %K;\n  and.pred %p0, %p0, %pam;\n  mul.wide.u32 %rd9, %kk, 4;\n  add.u64 %rd9, %Arow, %rd9;\n  mov.f32 %la{q}, 0f00000000;\n  @%p0 ld.global.nc.f32 %la{q}, [%rd9];"
        );
    }
    let _ = writeln!(w, "  add.u32 %kk, %k0, %bk;\n  setp.lt.u32 %pbk, %kk, %K;\n  mul.wide.u32 %rd10, %kk, %ldb;\n  shl.b64 %rd10, %rd10, 2;\n  add.u64 %rd10, %B, %rd10;");
    for q in 0..4 {
        let _ = writeln!(
            w,
            "  add.u32 %col, %gn, {q};\n  setp.lt.u32 %p1, %col, %N;\n  and.pred %p1, %p1, %pbk;\n  mul.wide.u32 %rd11, %col, 4;\n  add.u64 %rd11, %rd10, %rd11;\n  mov.f32 %lb{q}, 0f00000000;\n  @%p1 ld.global.nc.f32 %lb{q}, [%rd11];"
        );
    }
    // registers -> shared
    for q in 0..4 {
        let _ = writeln!(w, "  st.shared.f32 [%sAst+{}], %la{q};", q * BM * 4);
    }
    let _ = writeln!(w, "  st.shared.v4.f32 [%sBst], {{%lb0, %lb1, %lb2, %lb3}};\n  bar.sync 0;");
    // compute: 8 k-steps of an 8x8 outer product
    for k in 0..BK {
        let off = k * BM * 4;
        let _ = writeln!(
            w,
            "  ld.shared.v4.f32 {{%a0, %a1, %a2, %a3}}, [%sAld+{off}];\n  ld.shared.v4.f32 {{%a4, %a5, %a6, %a7}}, [%sAld+{}];\n  ld.shared.v4.f32 {{%b0, %b1, %b2, %b3}}, [%sBld+{off}];\n  ld.shared.v4.f32 {{%b4, %b5, %b6, %b7}}, [%sBld+{}];",
            off + 16,
            off + 16
        );
        for i in 0..8 {
            for j in 0..8 {
                let _ = writeln!(w, "  fma.rn.f32 %acc{}, %a{i}, %b{j}, %acc{};", i * 8 + j, i * 8 + j);
            }
        }
    }
    let _ = writeln!(w, "  bar.sync 0;\n  add.u32 %k0, %k0, {BK};\n  bra LOOP;\nEND:");
    // epilogue: row = by*128 + ty*8 + i, col = bx*128 + tx*8 + j
    for i in 0..8 {
        let _ = writeln!(
            w,
            "  mul.lo.u32 %row, %by, {BM};\n  add.u32 %row, %row, {i};\n  mad.lo.u32 %row, %ty, 8, %row;\n  setp.lt.u32 %prow, %row, %M;\n  @!%prow bra SKIP{i};\n  mov.f32 %t, 0f00000000;\n  mul.wide.u32 %rd12, %row, 4;\n  add.u64 %rd12, %Bias, %rd12;\n  @%phb ld.global.nc.f32 %t, [%rd12];\n  mul.wide.u32 %rd13, %row, %ldc;"
        );
        for j in 0..8 {
            let _ = writeln!(
                w,
                "  mul.lo.u32 %col, %bx, {BN};\n  add.u32 %col, %col, {j};\n  mad.lo.u32 %col, %tx, 8, %col;\n  setp.lt.u32 %pcol, %col, %N;\n  cvt.u64.u32 %rd14, %col;\n  add.u64 %rd14, %rd13, %rd14;\n  shl.b64 %rd14, %rd14, 2;\n  add.f32 %v, %acc{}, %t;\n  add.u64 %rd15, %R, %rd14;\n  and.pred %p2, %pcol, %phr;\n  @%p2 ld.global.f32 %a0, [%rd15];\n  @%p2 add.f32 %v, %v, %a0;\n  @%prelu max.f32 %v, %v, 0f00000000;\n  add.u64 %rd15, %C, %rd14;\n  @%pcol st.global.f32 [%rd15], %v;",
                i * 8 + j
            );
        }
        let _ = writeln!(w, "SKIP{i}:");
    }
    let _ = writeln!(w, "  ret;\n}}");
    s
}

struct Kernels {
    _module: Module,
    sgemm: Kernel,
}

fn kernels() -> Result<&'static Kernels> {
    static K: OnceLock<std::result::Result<Kernels, String>> = OnceLock::new();
    K.get_or_init(|| {
        let go = || -> Result<Kernels> {
            let gpu = Gpu::get()?;
            let m = gpu.load_ptx(&sgemm_ptx())?;
            Ok(Kernels { sgemm: m.function("vc_sgemm")?, _module: m })
        };
        go().map_err(|e| e.0)
    })
    .as_ref()
    .map_err(|e| crate::runtime::cuda::CudaError(e.clone()))
}

/// `C[b] = epilogue(A * B[b])` for `b in 0..batch`, row-major, on the GPU (asynchronous).
/// `A` is `m x k` (leading dimension `lda`), shared by every batch entry; `B[b]` is `k x n`
/// at `b_ptr + b * stride_b`; `C[b]` is `m x n` at `c_ptr + b * stride_c` (strides in floats).
#[allow(clippy::too_many_arguments)]
pub fn sgemm(m: usize, n: usize, k: usize, a: DevPtr, lda: usize, b: DevPtr, ldb: usize, stride_b: usize, c: DevPtr, ldc: usize, stride_c: usize, batch: usize, epi: GpuEpilogue) -> Result<()> {
    let ks = kernels()?;
    let grid = [n.div_ceil(BN) as u32, m.div_ceil(BM) as u32, batch as u32];
    ks.sgemm.launch(
        grid,
        [THREADS as u32, 1, 1],
        0,
        &[
            Arg::Ptr(a),
            Arg::Ptr(b),
            Arg::Ptr(c),
            Arg::Ptr(epi.bias),
            Arg::Ptr(epi.residual),
            Arg::U32(m as u32),
            Arg::U32(n as u32),
            Arg::U32(k as u32),
            Arg::U32(lda as u32),
            Arg::U32(ldb as u32),
            Arg::U32(ldc as u32),
            Arg::U64(stride_b as u64),
            Arg::U64(stride_c as u64),
            Arg::U32(epi.relu as u32),
        ],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ptx_is_well_formed_text() {
        let p = sgemm_ptx();
        assert!(p.starts_with(".version 6.0"));
        assert_eq!(p.matches('{').count(), p.matches('}').count());
        assert_eq!(p.matches("fma.rn.f32").count(), 64 * BK);
    }

    /// Runs only where a CUDA GPU is present.
    #[test]
    fn sgemm_matches_cpu() {
        let Ok(gpu) = Gpu::get() else { return };
        let mut rng = crate::tensor::rng::Rng::new(5);
        for (m, n, k, batch) in [(1, 1, 1, 1), (37, 53, 29, 2), (128, 128, 8, 1), (130, 257, 300, 3), (64, 3136, 576, 2)] {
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
