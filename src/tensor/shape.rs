//! Tensor shapes: small, `Copy`, stored inline (no heap).

use std::fmt;

/// Maximum supported rank.
pub const MAX_DIMS: usize = 6;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Shape {
    dims: [usize; MAX_DIMS],
    ndim: u8,
}

impl Shape {
    pub fn new(dims: &[usize]) -> Shape {
        assert!(dims.len() <= MAX_DIMS, "rank {} > MAX_DIMS ({MAX_DIMS})", dims.len());
        let mut d = [1usize; MAX_DIMS];
        d[..dims.len()].copy_from_slice(dims);
        Shape { dims: d, ndim: dims.len() as u8 }
    }

    pub fn scalar() -> Shape {
        Shape::new(&[])
    }

    #[inline]
    pub fn ndim(&self) -> usize {
        self.ndim as usize
    }

    #[inline]
    pub fn dims(&self) -> &[usize] {
        &self.dims[..self.ndim as usize]
    }

    #[inline]
    pub fn numel(&self) -> usize {
        self.dims().iter().product()
    }

    /// Dimension `i`; negative indices count from the back.
    #[inline]
    pub fn dim(&self, i: isize) -> usize {
        self.dims[self.axis(i)]
    }

    /// Normalise a possibly-negative axis.
    pub fn axis(&self, i: isize) -> usize {
        let n = self.ndim as isize;
        let a = if i < 0 { i + n } else { i };
        assert!(a >= 0 && a < n, "axis {i} out of range for rank {n}");
        a as usize
    }

    /// Contiguous (row-major) strides.
    pub fn strides(&self) -> [usize; MAX_DIMS] {
        let mut s = [0usize; MAX_DIMS];
        let mut acc = 1;
        for i in (0..self.ndim()).rev() {
            s[i] = acc;
            acc *= self.dims[i];
        }
        s
    }

    /// NumPy-style broadcast of two shapes.
    pub fn broadcast(a: &Shape, b: &Shape) -> Option<Shape> {
        let n = a.ndim().max(b.ndim());
        let mut out = [1usize; MAX_DIMS];
        for i in 0..n {
            let da = if i < n - a.ndim() { 1 } else { a.dims[i - (n - a.ndim())] };
            let db = if i < n - b.ndim() { 1 } else { b.dims[i - (n - b.ndim())] };
            out[i] = if da == db {
                da
            } else if da == 1 {
                db
            } else if db == 1 {
                da
            } else {
                return None;
            };
        }
        Some(Shape::new(&out[..n]))
    }
}

impl fmt::Debug for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.dims())
    }
}

impl From<&[usize]> for Shape {
    fn from(d: &[usize]) -> Self {
        Shape::new(d)
    }
}
impl<const N: usize> From<[usize; N]> for Shape {
    fn from(d: [usize; N]) -> Self {
        Shape::new(&d)
    }
}
impl From<Vec<usize>> for Shape {
    fn from(d: Vec<usize>) -> Self {
        Shape::new(&d)
    }
}
impl From<&Vec<usize>> for Shape {
    fn from(d: &Vec<usize>) -> Self {
        Shape::new(d)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn broadcast_rules() {
        let a = Shape::new(&[4, 1, 3]);
        let b = Shape::new(&[5, 1]);
        assert_eq!(Shape::broadcast(&a, &b).unwrap().dims(), &[4, 5, 3]);
        assert!(Shape::broadcast(&Shape::new(&[2]), &Shape::new(&[3])).is_none());
        assert_eq!(Shape::new(&[2, 3, 4]).strides()[..3], [12, 4, 1]);
    }
}
