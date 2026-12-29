//! One blocked conv layer, timed: `convbench CIN COUT H W K STRIDE PAD [--threads N] [--groups G] [--plain]`.
//! Prints the median ms and GFLOP/s of `BlockedConv::run` (input already in the blocked layout), for kernel tuning.
use std::time::Instant;
use vanilla_core::kernels::blocked::{to_blocked, BlockedConv};
use vanilla_core::kernels::conv::ConvParams;
use vanilla_core::kernels::gemm::Act;
use vanilla_core::runtime::parallel;
use vanilla_core::{tensor::rng::Rng, Tensor};

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let n = |i: usize| a[i].parse::<usize>().unwrap();
    let (cin, cout, h, w, k, s, p) = (n(0), n(1), n(2), n(3), n(4), n(5), n(6));
    if let Some(i) = a.iter().position(|x| x == "--threads") {
        parallel::set_num_threads(a[i + 1].parse().unwrap());
    }
    let groups = a.iter().position(|x| x == "--groups").map_or(1, |i| a[i + 1].parse::<usize>().unwrap());
    let mut r = Rng::new(1);
    let xp = Tensor::randn([1, cin, h, w], &mut r);
    let x = to_blocked(&xp);
    // --plain: time the conversion from NCHW too, as a model's first conv does
    let plain = a.iter().any(|v| v == "--plain");
    let wt = Tensor::randn([cout, cin / groups, k, k], &mut r);
    let b = Tensor::randn([cout], &mut r);
    let bc = BlockedConv::new(&wt, &b, &ConvParams::uniform(2, s, p, 1, groups), Act::Relu).unwrap();
    let (oh, ow) = bc.out_hw(h, w);
    let flops = 2.0 * (cout * cin / groups * k * k * oh * ow) as f64;
    for _ in 0..3 {
        bc.run(&x, None);
    }
    let mut ts = vec![];
    let t0 = Instant::now();
    while ts.len() < 10 || t0.elapsed().as_secs_f64() < 1.0 {
        let t = Instant::now();
        if plain {
            std::hint::black_box(bc.run(&to_blocked(&xp), None));
        } else {
            std::hint::black_box(bc.run(&x, None));
        }
        ts.push(t.elapsed().as_secs_f64() * 1e3);
    }
    ts.sort_by(f64::total_cmp);
    let med = ts[ts.len() / 2];
    println!(
        "{cin}->{cout} {h}x{w} k{k} s{s}: {med:.3} ms, {:.1} GFLOP/s",
        flops / med / 1e6
    );
}
