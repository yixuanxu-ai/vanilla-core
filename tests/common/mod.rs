//! Shared pieces of the test suite: float64 reference arrays, comparison against them, random data and the
//! GPU backends present on this machine.
#![allow(dead_code)]

use vanilla_core::tensor::{rng::Rng, Tensor};

/// A float64 array in row-major order: the reference every kernel is measured against.
#[derive(Clone, Debug)]
pub struct A {
    pub d: Vec<usize>,
    pub v: Vec<f64>,
}

impl A {
    pub fn zeros(d: &[usize]) -> A {
        A { d: d.to_vec(), v: vec![0.0; d.iter().product()] }
    }
    pub fn of(t: &Tensor) -> A {
        A { d: t.dims().to_vec(), v: t.data().iter().map(|&x| x as f64).collect() }
    }
    pub fn numel(&self) -> usize {
        self.v.len()
    }
    pub fn strides(&self) -> Vec<usize> {
        let mut s = vec![1; self.d.len()];
        for i in (0..self.d.len().saturating_sub(1)).rev() {
            s[i] = s[i + 1] * self.d[i + 1];
        }
        s
    }
    pub fn map(&self, f: impl Fn(f64) -> f64) -> A {
        A { d: self.d.clone(), v: self.v.iter().map(|&x| f(x)).collect() }
    }
    pub fn at4(&self, n: usize, c: usize, y: usize, x: usize) -> f64 {
        self.v[((n * self.d[1] + c) * self.d[2] + y) * self.d[3] + x]
    }
    pub fn max_abs(&self) -> f64 {
        self.v.iter().fold(0.0, |a, x| a.max(x.abs()))
    }
}

/// Error of `got` against the float64 reference, relative to the reference's largest magnitude (floor 1e-3, so
/// tiny outputs are judged in absolute terms).
pub fn rel_err(got: &Tensor, want: &A) -> f64 {
    assert_eq!(got.dims(), &want.d[..], "shape");
    let scale = want.max_abs().max(1e-3);
    let mut e = 0f64;
    for (&g, &w) in got.data().iter().zip(&want.v) {
        if w.is_nan() {
            assert!(g.is_nan(), "NaN expected, got {g}");
            continue;
        }
        if w.is_infinite() {
            assert_eq!(g as f64, w, "infinity expected");
            continue;
        }
        let d = (g as f64 - w).abs();
        e = e.max(if d.is_nan() { f64::INFINITY } else { d });
    }
    e / scale
}

pub fn randn(d: &[usize], r: &mut Rng) -> Tensor {
    Tensor::randn(d.to_vec(), r)
}

/// Uniform in [lo, hi).
pub fn uniform(d: &[usize], lo: f32, hi: f32, r: &mut Rng) -> Tensor {
    Tensor::rand_uniform(d.to_vec(), lo, hi, r)
}

/// erf in float64 (series below 2.5, continued fraction for the tail; ~1e-15).
pub fn erf(x: f64) -> f64 {
    if x < 0.0 {
        return -erf(-x);
    }
    if x < 2.5 {
        let (mut term, mut sum, x2) = (x, x, x * x);
        for n in 1..200 {
            term *= -x2 / n as f64;
            let t = term / (2 * n + 1) as f64;
            sum += t;
            if t.abs() < 1e-17 * sum.abs() {
                break;
            }
        }
        return sum * 2.0 / std::f64::consts::PI.sqrt();
    }
    // erfc(x) = exp(-x^2)/sqrt(pi) * 1/(x + 1/2/(x + 1/(x + 3/2/(x + ...)))) (Lentz)
    let tiny = 1e-300;
    let (mut f, mut c, mut d) = (x, x, 0.0);
    for n in 1..300 {
        let a = n as f64 / 2.0;
        d = x + a * d;
        d = if d.abs() < tiny { tiny } else { d };
        c = x + a / c;
        c = if c.abs() < tiny { tiny } else { c };
        d = 1.0 / d;
        let delta = c * d;
        f *= delta;
        if (delta - 1.0).abs() < 1e-16 {
            break;
        }
    }
    1.0 - (-x * x).exp() / std::f64::consts::PI.sqrt() / f
}

/// The GPU backends this machine has, each as a function running a model there. Absent ones are skipped, so the
/// same suite runs on every machine and covers what it has.
pub type GpuRun = Box<dyn Fn(&vanilla_core::graph::exec::Model, &[Tensor]) -> Result<Vec<Tensor>, String>>;

pub fn gpus(m: &vanilla_core::graph::exec::Model) -> Vec<(&'static str, GpuRun)> {
    let mut v: Vec<(&'static str, GpuRun)> = Vec::new();
    if m.cuda().is_ok() {
        v.push(("cuda", Box::new(|m, xs| m.cuda().map_err(|e| e.to_string())?.run(xs).map_err(|e| e.to_string()))));
    }
    #[cfg(target_os = "macos")]
    if m.metal().is_ok() {
        v.push(("metal", Box::new(|m, xs| m.metal().map_err(|e| e.to_string())?.run(xs).map_err(|e| e.to_string()))));
    }
    if m.opencl().is_ok() {
        v.push(("opencl", Box::new(|m, xs| m.opencl().map_err(|e| e.to_string())?.run(xs).map_err(|e| e.to_string()))));
    }
    v
}
