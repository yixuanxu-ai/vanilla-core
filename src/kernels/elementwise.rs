//! Element-wise arithmetic with NumPy broadcasting.

use crate::runtime::parallel::{parallel_chunks, SyncConstPtr, SyncPtr};
use crate::tensor::shape::{Shape, MAX_DIMS};
use crate::tensor::Tensor;

/// Elements per parallel task for cheap element-wise kernels.
pub(crate) const EW_GRAIN: usize = 1 << 15;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
}

impl BinOp {
    #[inline(always)]
    fn ap(self, a: f32, b: f32) -> f32 {
        match self {
            BinOp::Add => a + b,
            BinOp::Sub => a - b,
            BinOp::Mul => a * b,
            BinOp::Div => a / b,
        }
    }
}

crate::multiversion! {
    fn bin_same(op: BinOp, a: &[f32], b: &[f32], o: &mut [f32]) {
        match op {
            BinOp::Add => for ((o, a), b) in o.iter_mut().zip(a).zip(b) { *o = *a + *b },
            BinOp::Sub => for ((o, a), b) in o.iter_mut().zip(a).zip(b) { *o = *a - *b },
            BinOp::Mul => for ((o, a), b) in o.iter_mut().zip(a).zip(b) { *o = *a * *b },
            BinOp::Div => for ((o, a), b) in o.iter_mut().zip(a).zip(b) { *o = *a / *b },
        }
    }
}

crate::multiversion! {
    fn bin_scalar_rhs(op: BinOp, a: &[f32], b: f32, o: &mut [f32]) {
        match op {
            BinOp::Add => for (o, a) in o.iter_mut().zip(a) { *o = *a + b },
            BinOp::Sub => for (o, a) in o.iter_mut().zip(a) { *o = *a - b },
            BinOp::Mul => for (o, a) in o.iter_mut().zip(a) { *o = *a * b },
            BinOp::Div => for (o, a) in o.iter_mut().zip(a) { *o = *a / b },
        }
    }
}

crate::multiversion! {
    fn bin_scalar_lhs(op: BinOp, a: f32, b: &[f32], o: &mut [f32]) {
        match op {
            BinOp::Add => for (o, b) in o.iter_mut().zip(b) { *o = a + *b },
            BinOp::Sub => for (o, b) in o.iter_mut().zip(b) { *o = a - *b },
            BinOp::Mul => for (o, b) in o.iter_mut().zip(b) { *o = a * *b },
            BinOp::Div => for (o, b) in o.iter_mut().zip(b) { *o = a / *b },
        }
    }
}

/// `a op b` with broadcasting.
pub fn binary(op: BinOp, a: &Tensor, b: &Tensor) -> Tensor {
    if a.is_cuda() || b.is_cuda() {
        let code = match op {
            BinOp::Add => 0,
            BinOp::Sub => 1,
            BinOp::Mul => 2,
            BinOp::Div => 3,
        };
        if let Some(y) = crate::kernels::cuda_train::binary_same(code, a, b) {
            return y;
        }
        if op == BinOp::Mul && b.numel() == 1 {
            if let Some(y) = crate::kernels::cuda_train::scale(a, b.data()[0]) {
                return y;
            }
        }
    }
    let shape = Shape::broadcast(&a.shape(), &b.shape()).unwrap_or_else(|| panic!("cannot broadcast {:?} and {:?}", a.shape(), b.shape()));
    let mut out = Tensor::empty(shape);
    let n = shape.numel();
    let op_ = SyncPtr(out.data_mut().as_mut_ptr());
    let (ad, bd) = (SyncConstPtr(a.as_ptr()), SyncConstPtr(b.as_ptr()));
    if a.dims() == b.dims() {
        parallel_chunks(n, EW_GRAIN, |r| unsafe {
            let len = r.len();
            bin_same(op, std::slice::from_raw_parts(ad.get().add(r.start), len), std::slice::from_raw_parts(bd.get().add(r.start), len), std::slice::from_raw_parts_mut(op_.get().add(r.start), len));
        });
        return out;
    }
    if b.numel() == 1 && a.numel() == n {
        let bv = b.data()[0];
        parallel_chunks(n, EW_GRAIN, |r| unsafe {
            let len = r.len();
            bin_scalar_rhs(op, std::slice::from_raw_parts(ad.get().add(r.start), len), bv, std::slice::from_raw_parts_mut(op_.get().add(r.start), len));
        });
        return out;
    }
    if a.numel() == 1 && b.numel() == n {
        let av = a.data()[0];
        parallel_chunks(n, EW_GRAIN, |r| unsafe {
            let len = r.len();
            bin_scalar_lhs(op, av, std::slice::from_raw_parts(bd.get().add(r.start), len), std::slice::from_raw_parts_mut(op_.get().add(r.start), len));
        });
        return out;
    }
    // General broadcast: strides (0 on broadcast axes), rows over the last axis.
    let nd = shape.ndim();
    let bstr = |t: &Tensor| -> [usize; MAX_DIMS] {
        let mut s = [0usize; MAX_DIMS];
        let ts = t.shape().strides();
        let off = nd - t.ndim();
        for i in 0..t.ndim() {
            s[off + i] = if t.dims()[i] == 1 { 0 } else { ts[i] };
        }
        s
    };
    let (sa, sb) = (bstr(a), bstr(b));
    let dims = shape.dims().to_vec();
    let inner = dims[nd - 1];
    let rows = n / inner.max(1);
    parallel_chunks(rows, (EW_GRAIN / inner.max(1)).max(1), |r| {
        let mut idx = [0usize; MAX_DIMS];
        let mut rem = r.start;
        for ax in (0..nd - 1).rev() {
            idx[ax] = rem % dims[ax];
            rem /= dims[ax];
        }
        for row in r {
            let (mut oa, mut ob) = (0, 0);
            for ax in 0..nd - 1 {
                oa += idx[ax] * sa[ax];
                ob += idx[ax] * sb[ax];
            }
            unsafe {
                let o = std::slice::from_raw_parts_mut(op_.get().add(row * inner), inner);
                let (ia, ib) = (sa[nd - 1], sb[nd - 1]);
                if ia == 1 && ib == 1 {
                    bin_same(op, std::slice::from_raw_parts(ad.get().add(oa), inner), std::slice::from_raw_parts(bd.get().add(ob), inner), o);
                } else if ia == 1 && ib == 0 {
                    bin_scalar_rhs(op, std::slice::from_raw_parts(ad.get().add(oa), inner), *bd.get().add(ob), o);
                } else if ia == 0 && ib == 1 {
                    bin_scalar_lhs(op, *ad.get().add(oa), std::slice::from_raw_parts(bd.get().add(ob), inner), o);
                } else {
                    for (j, v) in o.iter_mut().enumerate() {
                        *v = op.ap(*ad.get().add(oa + j * ia), *bd.get().add(ob + j * ib));
                    }
                }
            }
            for ax in (0..nd - 1).rev() {
                idx[ax] += 1;
                if idx[ax] < dims[ax] {
                    break;
                }
                idx[ax] = 0;
            }
        }
    });
    out
}

pub fn add(a: &Tensor, b: &Tensor) -> Tensor {
    binary(BinOp::Add, a, b)
}
pub fn sub(a: &Tensor, b: &Tensor) -> Tensor {
    binary(BinOp::Sub, a, b)
}
pub fn mul(a: &Tensor, b: &Tensor) -> Tensor {
    binary(BinOp::Mul, a, b)
}
pub fn div(a: &Tensor, b: &Tensor) -> Tensor {
    binary(BinOp::Div, a, b)
}

pub fn scale(a: &Tensor, s: f32) -> Tensor {
    binary(BinOp::Mul, a, &Tensor::scalar(s))
}
pub fn add_scalar(a: &Tensor, s: f32) -> Tensor {
    binary(BinOp::Add, a, &Tensor::scalar(s))
}

crate::multiversion! {
    fn axpy_slice(alpha: f32, x: &[f32], y: &mut [f32]) {
        for (y, x) in y.iter_mut().zip(x) {
            *y += alpha * *x;
        }
    }
}

/// `y += alpha * x` in place (same shapes).
pub fn axpy(alpha: f32, x: &Tensor, y: &mut Tensor) {
    assert_eq!(x.numel(), y.numel());
    let n = x.numel();
    let xp = SyncConstPtr(x.as_ptr());
    let yp = SyncPtr(y.data_mut().as_mut_ptr());
    parallel_chunks(n, EW_GRAIN, |r| unsafe {
        axpy_slice(alpha, std::slice::from_raw_parts(xp.get().add(r.start), r.len()), std::slice::from_raw_parts_mut(yp.get().add(r.start), r.len()));
    });
}

/// `a + b`, reusing `a`'s buffer when it is uniquely owned (no allocation).
pub fn add_into(mut a: Tensor, b: &Tensor) -> Tensor {
    if a.is_cuda() || b.is_cuda() {
        match crate::kernels::cuda_train::add_into(a, b) {
            Ok(y) => return y,
            Err(back) => a = back,
        }
    }
    if a.dims() == b.dims() && a.is_unique() {
        axpy(1.0, b, &mut a);
        a
    } else {
        add(&a, b)
    }
}

/// Apply `f` element-wise in place (copies first only if the buffer is shared).
pub fn map_(mut x: Tensor, f: impl Fn(f32) -> f32 + Sync) -> Tensor {
    let n = x.numel();
    let p = SyncPtr(x.data_mut().as_mut_ptr());
    parallel_chunks(n, EW_GRAIN, |r| unsafe {
        for v in std::slice::from_raw_parts_mut(p.get().add(r.start), r.len()) {
            *v = f(*v);
        }
    });
    x
}

/// Apply `f` element-wise (parallel).
pub fn map(x: &Tensor, f: impl Fn(f32) -> f32 + Sync) -> Tensor {
    let mut out = Tensor::empty(x.shape());
    let n = x.numel();
    let xp = SyncConstPtr(x.as_ptr());
    let op = SyncPtr(out.data_mut().as_mut_ptr());
    parallel_chunks(n, EW_GRAIN, |r| unsafe {
        let s = std::slice::from_raw_parts(xp.get().add(r.start), r.len());
        let o = std::slice::from_raw_parts_mut(op.get().add(r.start), r.len());
        for (o, s) in o.iter_mut().zip(s) {
            *o = f(*s);
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn broadcasting() {
        let a = Tensor::arange([2, 3, 4]);
        let b = Tensor::arange([3, 1]);
        let c = add(&a, &b);
        for i in 0..2 {
            for j in 0..3 {
                for k in 0..4 {
                    assert_eq!(c.data()[i * 12 + j * 4 + k], (i * 12 + j * 4 + k) as f32 + j as f32);
                }
            }
        }
        let d = sub(&Tensor::arange([4]), &a);
        assert_eq!(d.data()[5], 1.0 - 5.0);
        let e = mul(&a, &Tensor::scalar(2.0));
        assert_eq!(e.data()[7], 14.0);
        let f = div(&Tensor::scalar(1.0), &Tensor::full([3], 4.0));
        assert_eq!(f.data(), &[0.25, 0.25, 0.25]);
    }
}
