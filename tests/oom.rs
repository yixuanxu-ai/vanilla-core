//! The memory limit (its own process: the limit is process-wide and would hit tests running beside it).
use vanilla_core::tensor::memory::{catch_oom, release_cached, set_memory_limit, size_class, stats};
use vanilla_core::tensor::Tensor;

/// The limit is process-wide: one test at a time.
static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn memory_limit_is_a_catchable_error() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    release_cached();
    let held = stats().resident_bytes;
    set_memory_limit(held + (64 << 20));
    let small = catch_oom(|| Tensor::zeros([1 << 20]).numel());
    let big = catch_oom(|| Tensor::zeros([1 << 25]).numel()); // 128 MiB
    // the idle cache is released before giving up: a cached 48 MiB buffer does not block a fresh 48 MiB one
    let cached = catch_oom(|| {
        drop(Tensor::zeros([12 << 20]));
        Tensor::zeros([12 << 20 | 1]).numel()
    });
    set_memory_limit(0);
    assert_eq!(small, Ok(1 << 20));
    assert_eq!(cached, Ok(12 << 20 | 1));
    let e = big.expect_err("over the limit");
    assert_eq!(e.requested, size_class(1 << 25) * 4);
    assert!(e.to_string().starts_with("out of memory"), "{e}");
    // after the error allocation works again, and the failed attempt left nothing behind
    assert!(stats().resident_bytes < held + (80 << 20));
    assert_eq!(Tensor::zeros([1 << 25]).numel(), 1 << 25);
    // other panics pass through
    assert!(std::panic::catch_unwind(|| catch_oom(|| panic!("other"))).is_err());
}

/// A training step that does not fit fails with the error, and a smaller one then runs.
#[test]
fn training_step_over_the_limit() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    use vanilla_core::autograd::{functions as F, Var};
    use vanilla_core::nn::layers::Linear;
    use vanilla_core::nn::Module;
    let step = |width: usize| {
        let m = Linear::new(width, width);
        let x = Var::constant(Tensor::ones([8, width]));
        let y = m.forward(&x);
        F::mul(&y, &y).mean().backward();
        m.weight.grad().unwrap().numel()
    };
    release_cached();
    set_memory_limit(stats().resident_bytes + (96 << 20));
    let big = catch_oom(|| step(4096)); // 64 MiB weight + 64 MiB gradient
    let small = catch_oom(|| step(512));
    set_memory_limit(0);
    assert!(big.is_err());
    assert_eq!(small, Ok(512 * 512));
}

/// An allocation over the limit inside one of the thread pool's tasks reaches catch_oom as the same error (the
/// pool re-raises the task's own panic payload on the calling thread).
#[test]
fn out_of_memory_inside_parallel_tasks() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    release_cached();
    set_memory_limit(stats().resident_bytes + (32 << 20));
    let r = catch_oom(|| {
        vanilla_core::runtime::parallel::parallel_for(8, |i| {
            let n = if i == 5 { 16 << 20 } else { 1 << 10 }; // task 5 alone asks for 64 MiB
            assert!(Tensor::zeros([n]).numel() == n);
        })
    });
    set_memory_limit(0);
    let e = r.expect_err("over the limit inside a task");
    assert!(e.requested >= 64 << 20, "{e}");
}
