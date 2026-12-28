//! Reverse-mode automatic differentiation.
//!
//! A [`Var`] wraps a [`Tensor`] plus (for results of differentiable ops) the
//! backward function that produced it. The graph is built dynamically as you
//! compute. `backward()`:
//!
//! * walks the graph once in reverse topological order,
//! * asks each op only for the input gradients that are actually needed
//!   (e.g. the first conv never computes `dL/dx` for the image batch),
//! * accumulates gradients in place when the buffer is uniquely owned,
//! * and frees each node's saved tensors as soon as it has been processed,
//!   so peak memory falls during the backward pass.

pub mod functions;

use crate::tensor::Tensor;
use std::cell::Cell;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock};

/// A backward function: given the gradient of the output, produce gradients
/// for the inputs (`None` where `needs[i]` is false or the input is not differentiable).
pub trait Backward: Send + Sync {
    fn backward(&self, grad_out: &Tensor, needs: &[bool]) -> Vec<Option<Tensor>>;
    fn name(&self) -> &'static str {
        "op"
    }
}

struct GradFn {
    inputs: Vec<Var>,
    f: Box<dyn Backward>,
}

struct Node {
    value: RwLock<Tensor>,
    grad: Mutex<Option<Tensor>>,
    requires_grad: bool,
    grad_fn: Mutex<Option<GradFn>>,
}

/// A differentiable tensor handle (cheap to clone).
#[derive(Clone)]
pub struct Var(Arc<Node>);

thread_local! {
    static GRAD_ENABLED: Cell<bool> = const { Cell::new(true) };
}

/// Is graph recording enabled on this thread?
pub fn is_grad_enabled() -> bool {
    GRAD_ENABLED.with(|g| g.get())
}

/// Run `f` without recording a graph (inference / evaluation).
pub fn no_grad<T>(f: impl FnOnce() -> T) -> T {
    let prev = GRAD_ENABLED.with(|g| g.replace(false));
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            GRAD_ENABLED.with(|g| g.set(self.0));
        }
    }
    let _r = Restore(prev);
    f()
}

impl Var {
    fn make(t: Tensor, requires_grad: bool, grad_fn: Option<GradFn>) -> Var {
        Var(Arc::new(Node { value: RwLock::new(t), grad: Mutex::new(None), requires_grad, grad_fn: Mutex::new(grad_fn) }))
    }

    /// A leaf that does not require gradients (inputs, targets...).
    pub fn constant(t: Tensor) -> Var {
        Var::make(t, false, None)
    }

    /// A trainable leaf (parameters).
    pub fn param(t: Tensor) -> Var {
        Var::make(t, true, None)
    }

    pub fn new(t: Tensor, requires_grad: bool) -> Var {
        Var::make(t, requires_grad, None)
    }

    /// Record the result of a differentiable op.
    pub fn from_op(value: Tensor, inputs: Vec<Var>, f: impl Backward + 'static) -> Var {
        let rg = is_grad_enabled() && inputs.iter().any(|v| v.requires_grad());
        if rg {
            Var::make(value, true, Some(GradFn { inputs, f: Box::new(f) }))
        } else {
            Var::constant(value)
        }
    }

    /// Whether any op on this var would be recorded (cheap check for op implementations).
    pub fn any_requires_grad(inputs: &[&Var]) -> bool {
        is_grad_enabled() && inputs.iter().any(|v| v.requires_grad())
    }

    #[inline]
    pub fn requires_grad(&self) -> bool {
        self.0.requires_grad
    }

    /// The current value (shares storage; cheap).
    pub fn value(&self) -> Tensor {
        self.0.value.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn dims(&self) -> Vec<usize> {
        self.0.value.read().unwrap_or_else(|e| e.into_inner()).dims().to_vec()
    }

    pub fn shape(&self) -> crate::Shape {
        self.0.value.read().unwrap_or_else(|e| e.into_inner()).shape()
    }

    /// Replace the value (used by optimisers and weight loading).
    pub fn set_value(&self, t: Tensor) {
        *self.0.value.write().unwrap_or_else(|e| e.into_inner()) = t;
    }

    /// Mutate the value in place (copy-on-write if shared).
    pub fn update_value(&self, f: impl FnOnce(&mut Tensor)) {
        let mut g = self.0.value.write().unwrap_or_else(|e| e.into_inner());
        f(&mut g);
    }

    pub fn grad(&self) -> Option<Tensor> {
        self.0.grad.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Take the gradient out (leaves `None`).
    pub fn take_grad(&self) -> Option<Tensor> {
        self.0.grad.lock().unwrap_or_else(|e| e.into_inner()).take()
    }

    /// Replace the accumulated gradient (optimizer tests, gradient surgery).
    pub fn set_grad(&self, g: Tensor) {
        *self.0.grad.lock().unwrap_or_else(|e| e.into_inner()) = Some(g);
    }

    pub fn zero_grad(&self) {
        *self.0.grad.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// A new leaf with the same value and no history.
    pub fn detach(&self) -> Var {
        Var::constant(self.value())
    }

    pub fn item(&self) -> f32 {
        self.value().item()
    }

    fn key(&self) -> usize {
        Arc::as_ptr(&self.0) as usize
    }

    /// Backpropagate from a scalar.
    pub fn backward(&self) {
        let v = self.value();
        assert_eq!(v.numel(), 1, "backward() needs a scalar; use backward_with for tensors");
        self.backward_with(Tensor::ones(v.shape()));
    }

    /// Backpropagate with an explicit output gradient.
    pub fn backward_with(&self, grad: Tensor) {
        if !self.requires_grad() {
            return;
        }
        // Iterative post-order DFS -> topological order.
        let mut order: Vec<Var> = Vec::new();
        let mut visited: HashMap<usize, ()> = HashMap::new();
        let mut stack: Vec<(Var, bool)> = vec![(self.clone(), false)];
        while let Some((v, expanded)) = stack.pop() {
            if expanded {
                order.push(v);
                continue;
            }
            if visited.insert(v.key(), ()).is_some() {
                continue;
            }
            stack.push((v.clone(), true));
            let gf = v.0.grad_fn.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(gf) = gf.as_ref() {
                for inp in &gf.inputs {
                    if inp.requires_grad() && !visited.contains_key(&inp.key()) {
                        stack.push((inp.clone(), false));
                    }
                }
            }
        }
        let mut grads: HashMap<usize, Tensor> = HashMap::new();
        grads.insert(self.key(), grad);
        for v in order.iter().rev() {
            let Some(g) = grads.remove(&v.key()) else { continue };
            let gf = v.0.grad_fn.lock().unwrap_or_else(|e| e.into_inner()).take();
            match gf {
                None => {
                    // leaf: accumulate
                    let mut slot = v.0.grad.lock().unwrap_or_else(|e| e.into_inner());
                    *slot = Some(match slot.take() {
                        Some(old) => crate::kernels::elementwise::add_into(old, &g),
                        None => g,
                    });
                }
                Some(GradFn { inputs, f }) => {
                    let needs: Vec<bool> = inputs.iter().map(|i| i.requires_grad()).collect();
                    let outs = f.backward(&g, &needs);
                    drop(g);
                    drop(f); // free saved tensors now
                    for (inp, og) in inputs.iter().zip(outs) {
                        if let (true, Some(og)) = (inp.requires_grad(), og) {
                            debug_assert_eq!(og.dims(), &inp.dims()[..], "gradient shape mismatch in backward");
                            let k = inp.key();
                            let ng = match grads.remove(&k) {
                                Some(old) => crate::kernels::elementwise::add_into(old, &og),
                                None => og,
                            };
                            grads.insert(k, ng);
                        }
                    }
                }
            }
        }
    }
}

impl std::fmt::Debug for Var {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Var({:?}, requires_grad={})", self.value(), self.requires_grad())
    }
}

/// A backward function from a closure.
pub struct FnBackward<F: Fn(&Tensor, &[bool]) -> Vec<Option<Tensor>> + Send + Sync>(pub &'static str, pub F);

impl<F: Fn(&Tensor, &[bool]) -> Vec<Option<Tensor>> + Send + Sync> Backward for FnBackward<F> {
    fn backward(&self, g: &Tensor, needs: &[bool]) -> Vec<Option<Tensor>> {
        (self.1)(g, needs)
    }
    fn name(&self) -> &'static str {
        self.0
    }
}
