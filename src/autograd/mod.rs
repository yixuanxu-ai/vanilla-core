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
    /// handles held outside the graph (by users and ops); graph edges (a node's inputs) are not counted
    handles: std::sync::atomic::AtomicUsize,
    /// made by an op (not a leaf): its value may go once no handle outside the graph is left
    op_result: bool,
}

/// A differentiable tensor handle (cheap to clone).
///
/// The second field tells a user handle from a graph edge (a node's reference to its inputs). When the last user
/// handle of an op's result is dropped, the result's value is released: backward never reads values through edges
/// (each op's backward keeps the tensors it needs itself), so an intermediate that no backward needs (a batch norm's
/// output feeding an add, a sum feeding a ReLU that saves its own output) is freed during the forward pass instead
/// of living until backward. Leaves (parameters, inputs, constants) keep their values.
pub struct Var(Arc<Node>, bool);

impl Clone for Var {
    fn clone(&self) -> Var {
        if self.1 {
            self.0.handles.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        Var(self.0.clone(), self.1)
    }
}

impl Drop for Var {
    fn drop(&mut self) {
        if self.1 && self.0.handles.fetch_sub(1, std::sync::atomic::Ordering::AcqRel) == 1 && self.0.op_result {
            // no user can read it any more: drop this node's reference to the storage (tensors captured by
            // backward functions are separate references and stay)
            let mut v = self.0.value.write().unwrap_or_else(|e| e.into_inner());
            *v = Tensor::empty([0]);
        }
    }
}

thread_local! {
    static GRAD_ENABLED: Cell<bool> = const { Cell::new(true) };
}

/// What a forward pass on this thread is for, as stateful layers need to know (BatchNorm updates its running
/// statistics once per training step: in a checkpoint's first pass, not in its recompute).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Phase {
    Normal,
    /// the first, unrecorded pass of a [`checkpoint`]ed function
    CheckpointForward,
    /// the recompute in backward
    Recompute,
}

thread_local! {
    static PHASE: Cell<Phase> = const { Cell::new(Phase::Normal) };
}

pub fn phase() -> Phase {
    PHASE.with(|p| p.get())
}

fn with_phase<T>(ph: Phase, f: impl FnOnce() -> T) -> T {
    let prev = PHASE.with(|p| p.replace(ph));
    struct Restore(Phase);
    impl Drop for Restore {
        fn drop(&mut self) {
            PHASE.with(|p| p.set(self.0));
        }
    }
    let _r = Restore(prev);
    f()
}

/// Activation checkpointing: `f(x)` (a function of `x` and of the parameters `params` it uses) is run without
/// keeping its intermediate values; backward reruns it, recording, and backpropagates through the rerun. Memory of
/// the segment's activations is traded for one more forward pass. The random generator is replayed (dropout draws
/// the same masks), and BatchNorm updates its statistics in the first pass only (see [`Phase`]). `params` must list
/// every parameter `f` reads, or it gets no gradient. Gradients of `params` are accumulated on them during the
/// rerun (with [`Var::backward_hooked`], the hook still receives them).
pub fn checkpoint(x: &Var, params: &[Var], f: std::sync::Arc<dyn Fn(&Var) -> Var + Send + Sync>) -> Var {
    let mut inputs = vec![x.clone()];
    inputs.extend(params.iter().cloned());
    if !Var::any_requires_grad(&inputs.iter().collect::<Vec<_>>()) {
        return f(x);
    }
    let rng0 = crate::tensor::rng::with_rng(|r| r.clone());
    let y = with_phase(Phase::CheckpointForward, || no_grad(|| f(x))).value();
    let (xv, x_rg) = (x.value(), x.requires_grad());
    let np = params.len();
    Var::from_op(y, inputs, FnBackward("checkpoint", move |g: &Tensor, need: &[bool]| {
        let after = crate::tensor::rng::with_rng(|r| std::mem::replace(r, rng0.clone()));
        let xi = Var::new(xv.clone(), x_rg);
        let yo = with_phase(Phase::Recompute, || f(&xi));
        crate::tensor::rng::with_rng(|r| *r = after);
        yo.backward_with(g.clone());
        let mut out = vec![if need[0] { xi.take_grad() } else { None }];
        out.extend((0..np).map(|_| None));
        out
    }))
}

/// Receives each leaf's finished gradient in [`Var::backward_hooked`].
type GradHook<'a> = &'a mut dyn FnMut(&Var, Tensor);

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
        let op_result = grad_fn.is_some();
        Var(Arc::new(Node { value: RwLock::new(t), grad: Mutex::new(None), requires_grad, grad_fn: Mutex::new(grad_fn), handles: std::sync::atomic::AtomicUsize::new(1), op_result }), true)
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
            // the node keeps its inputs as graph edges, which do not keep their values alive
            let inputs = inputs.into_iter().map(Var::into_edge).collect();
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

    /// This handle as a graph edge (not counted as a user of the value).
    fn into_edge(self) -> Var {
        let edge = Var(self.0.clone(), false);
        drop(self);
        edge
    }

    fn key(&self) -> usize {
        Arc::as_ptr(&self.0) as usize
    }

    /// Identity of the underlying node (equal for clones of one Var).
    pub fn id(&self) -> usize {
        self.key()
    }

    /// Backpropagate from a scalar.
    pub fn backward(&self) {
        let v = self.value();
        assert_eq!(v.numel(), 1, "backward() needs a scalar; use backward_with for tensors");
        self.backward_with(Tensor::ones(v.shape()));
    }

    /// Backpropagate with an explicit output gradient.
    pub fn backward_with(&self, grad: Tensor) {
        self.backward_impl(grad, None)
    }

    /// Backpropagate from a scalar, handing every leaf its finished gradient through `hook` instead of storing it
    /// (any gradient already accumulated on the leaf is added first, and the slot is left empty). A leaf's gradient is
    /// complete when the walk reaches it (every op that used it comes before it), so an optimizer can update the
    /// parameter there and the gradient is freed at once: the gradients of all parameters never exist together.
    pub fn backward_hooked(&self, hook: &mut dyn FnMut(&Var, Tensor)) {
        let v = self.value();
        assert_eq!(v.numel(), 1, "backward_hooked() needs a scalar");
        self.backward_impl(Tensor::ones(v.shape()), Some(hook))
    }

    fn backward_impl(&self, grad: Tensor, mut hook: Option<GradHook<'_>>) {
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
        // consumers of each node within this graph: a leaf is finished when its last consumer has contributed
        // (not when the walk reaches it, which for parameters is near the end: their gradients would all coexist)
        let mut deps: HashMap<usize, usize> = HashMap::new();
        for v in &order {
            if let Some(gf) = v.0.grad_fn.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                for inp in gf.inputs.iter().filter(|i| i.requires_grad()) {
                    *deps.entry(inp.key()).or_insert(0) += 1;
                }
            }
        }
        // a leaf's finished gradient: added to what it holds, stored or handed to the hook
        let finish = |v: &Var, g: Option<Tensor>, hook: &mut Option<GradHook<'_>>| {
            let mut slot = v.0.grad.lock().unwrap_or_else(|e| e.into_inner());
            let total = match (slot.take(), g) {
                (Some(old), Some(g)) => Some(crate::kernels::elementwise::add_into(old, &g)),
                (old, None) => old,
                (None, Some(g)) => Some(g),
            };
            match hook.as_mut() {
                Some(h) => {
                    drop(slot);
                    if let Some(t) = total {
                        h(v, t);
                    }
                }
                None => *slot = total,
            }
        };
        let is_leaf = |v: &Var| v.0.grad_fn.lock().unwrap_or_else(|e| e.into_inner()).is_none();
        if is_leaf(self) {
            finish(self, Some(grad), &mut hook);
            return;
        }
        let mut grads: HashMap<usize, Tensor> = HashMap::new();
        grads.insert(self.key(), grad);
        for v in order.iter().rev() {
            if is_leaf(v) {
                continue; // finished when its consumers were done
            }
            let g = grads.remove(&v.key());
            let (inputs, outs) = match g {
                Some(g) => {
                    let Some(GradFn { inputs, f }) = v.0.grad_fn.lock().unwrap_or_else(|e| e.into_inner()).take() else { continue };
                    let needs: Vec<bool> = inputs.iter().map(|i| i.requires_grad()).collect();
                    let outs = f.backward(&g, &needs);
                    drop(g);
                    drop(f); // free saved tensors now
                    (inputs, outs)
                }
                None => {
                    // no gradient reached this node: its inputs get nothing from it, but it no longer holds them up
                    let gf = v.0.grad_fn.lock().unwrap_or_else(|e| e.into_inner());
                    let inputs = gf.as_ref().map(|gf| gf.inputs.clone()).unwrap_or_default();
                    let n = inputs.len();
                    (inputs, (0..n).map(|_| None).collect())
                }
            };
            for (inp, og) in inputs.iter().zip(outs) {
                if !inp.requires_grad() {
                    continue;
                }
                let k = inp.key();
                if let Some(og) = og {
                    // (an intermediate whose value was released has no shape to compare)
                    debug_assert!(inp.0.op_result && inp.0.handles.load(std::sync::atomic::Ordering::Relaxed) == 0 || og.dims() == &inp.dims()[..], "gradient shape mismatch in backward");
                    let ng = match grads.remove(&k) {
                        Some(old) => crate::kernels::elementwise::add_into(old, &og),
                        None => og,
                    };
                    grads.insert(k, ng);
                }
                let d = deps.get_mut(&k).expect("consumer counted");
                *d -= 1;
                if *d == 0 && is_leaf(inp) {
                    finish(inp, grads.remove(&k), &mut hook);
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
