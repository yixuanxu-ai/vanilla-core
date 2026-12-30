//! Deformable conv (DCNv2) timing and dumps for comparison with torchvision.
//!
//! `cargo run --release --example deform_bench -- DIR N,C,COUT,H,W[,OG] [--threads T]`: random inputs (seeded), the
//! forward output and every gradient for a seeded upstream gradient, written to DIR as raw float32
//! (x, w, b, off, mask, dy, y, dx, dw, db, doff, dmask .f32); prints median forward and backward ms as JSON.
use std::time::Instant;
use vanilla_core::kernels::deform::{deform_conv_backward, deform_conv_forward, DeformParams};
use vanilla_core::tensor::{rng::Rng, Tensor};

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let dir = std::path::PathBuf::from(&a[0]);
    let s: Vec<usize> = a[1].split(',').map(|v| v.parse().unwrap()).collect();
    if let Some(i) = a.iter().position(|v| v == "--threads") {
        vanilla_core::runtime::parallel::set_num_threads(a[i + 1].parse().unwrap());
    }
    let (n, c, cout, h, w) = (s[0], s[1], s[2], s[3], s[4]);
    let og = s.get(5).copied().unwrap_or(1);
    let p = DeformParams { pad: [1, 1], offset_groups: og, ..Default::default() };
    let mut r = Rng::new(9);
    let x = Tensor::randn([n, c, h, w], &mut r);
    let wt = Tensor::from_vec(Tensor::randn([cout * c * 9], &mut r).data().iter().map(|v| v / (c as f32 * 9.0).sqrt()).collect(), [cout, c, 3, 3]);
    let b = Tensor::randn([cout], &mut r);
    let off = Tensor::from_vec(Tensor::randn([n * 2 * og * 9 * h * w], &mut r).data().iter().map(|v| v * 1.3).collect(), [n, 2 * og * 9, h, w]);
    let mask = Tensor::from_vec(Tensor::randn([n * og * 9 * h * w], &mut r).data().iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect(), [n, og * 9, h, w]);
    let dy = Tensor::randn([n, cout, h, w], &mut r);
    let time = |f: &mut dyn FnMut()| {
        f();
        let mut v = Vec::new();
        let t_end = Instant::now() + std::time::Duration::from_secs(2);
        while Instant::now() < t_end || v.len() < 5 {
            let t = Instant::now();
            f();
            v.push(t.elapsed().as_secs_f64() * 1e3);
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    let mut y = None;
    let fwd = time(&mut || y = Some(deform_conv_forward(&x, &wt, &off, Some(&mask), Some(&b), &p).unwrap()));
    let mut gr = None;
    let bwd = time(&mut || gr = Some(deform_conv_backward(&x, &wt, &off, Some(&mask), &dy, &p, [true; 5]).unwrap()));
    let gr = gr.unwrap();
    let put = |name: &str, t: &Tensor| {
        let bytes: Vec<u8> = t.data().iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(dir.join(format!("{name}.f32")), bytes).unwrap();
    };
    for (name, t) in [("x", &x), ("w", &wt), ("b", &b), ("off", &off), ("mask", &mask), ("dy", &dy), ("y", y.as_ref().unwrap())] {
        put(name, t);
    }
    for (name, t) in [("dx", &gr.dx), ("dw", &gr.dw), ("db", &gr.db), ("doff", &gr.doffset), ("dmask", &gr.dmask)] {
        put(name, t.as_ref().unwrap());
    }
    println!("{{\"framework\": \"vanilla-core\", \"shape\": \"{}\", \"forward_ms\": {fwd:.3}, \"backward_ms\": {bwd:.3}}}", a[1]);
}
