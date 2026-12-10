//! Runtime CPU feature detection.
//!
//! The crate is compiled for the baseline target (so one binary runs everywhere)
//! and hot kernels are compiled several times with `#[target_feature]`, picking
//! the best one at runtime.

use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isa {
    /// Portable Rust (auto-vectorised for the baseline target).
    Scalar,
    /// x86-64 AVX (Sandy/Ivy Bridge): 256-bit, no FMA.
    Avx,
    /// x86-64 AVX2 + FMA3 (Haswell+, Zen+).
    Avx2Fma,
    /// AArch64 Advanced SIMD (Apple Silicon, Graviton, ...).
    Neon,
}

static ISA: OnceLock<Isa> = OnceLock::new();

/// The best instruction set available (overridable with `VANILLA_ISA=scalar|avx|avx2|neon`).
pub fn isa() -> Isa {
    *ISA.get_or_init(|| {
        let detected = detect();
        match std::env::var("VANILLA_ISA").ok().as_deref() {
            Some("scalar") => Isa::Scalar,
            Some("avx") if detected == Isa::Avx2Fma => Isa::Avx,
            _ => detected,
        }
    })
}

#[allow(unreachable_code)]
fn detect() -> Isa {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return Isa::Avx2Fma;
        }
        if is_x86_feature_detected!("avx") {
            return Isa::Avx;
        }
        return Isa::Scalar;
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return Isa::Neon;
        }
    }
    Isa::Scalar
}

/// Generate a function that dispatches to AVX2/FMA, AVX, or baseline copies of
/// the same `#[inline(always)]` body. On aarch64 NEON is part of the baseline,
/// so the plain copy is already vectorised.
#[macro_export]
#[doc(hidden)]
macro_rules! multiversion {
    ($(#[$m:meta])* $vis:vis fn $name:ident($($arg:ident : $ty:ty),* $(,)?) $(-> $ret:ty)? $body:block) => {
        $(#[$m])*
        $vis fn $name($($arg: $ty),*) $(-> $ret)? {
            #[inline(always)]
            fn inner($($arg: $ty),*) $(-> $ret)? $body
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,fma")]
                unsafe fn v_avx2($($arg: $ty),*) $(-> $ret)? { inner($($arg),*) }
                #[target_feature(enable = "avx")]
                unsafe fn v_avx($($arg: $ty),*) $(-> $ret)? { inner($($arg),*) }
                match $crate::simd::isa() {
                    // SAFETY: the feature was detected at runtime.
                    $crate::simd::Isa::Avx2Fma => return unsafe { v_avx2($($arg),*) },
                    $crate::simd::Isa::Avx => return unsafe { v_avx($($arg),*) },
                    _ => {}
                }
            }
            inner($($arg),*)
        }
    };
}
