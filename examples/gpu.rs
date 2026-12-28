//! GPU microbenchmarks (internal tooling): JSON lines on stdout, GPU time via CUDA events.

use vanilla_core::kernels::cuda::{sgemm, GpuEpilogue};
use vanilla_core::nn::{models, Module};
use vanilla_core::runtime::cuda::Gpu;
use vanilla_core::{tensor::rng::Rng, Tensor};

/// Median wall time of `f` in ms (each call ends with the result on the host).
fn wall_ms(mut f: impl FnMut()) -> f64 {
    for _ in 0..5 {
        f();
    }
    let t0 = std::time::Instant::now();
    f();
    let one = t0.elapsed().as_secs_f64();
    let reps = ((0.5 / one.max(1e-6)) as usize).clamp(5, 300);
    let mut ts: Vec<f64> = (0..reps)
        .map(|_| {
            let t = std::time::Instant::now();
            f();
            t.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    ts[reps / 2]
}

fn main() {
    let gpu = match Gpu::get() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("no GPU: {e}");
            std::process::exit(1);
        }
    };
    eprintln!("device: {} (sm_{}{}, {} SMs)", gpu.name, gpu.compute_capability.0, gpu.compute_capability.1, gpu.sm_count);
    if std::env::args().any(|a| a == "--dump-ptx") {
        print!("{}", vanilla_core::kernels::cuda::gemm_module_ptx());
        return;
    }
    if std::env::args().any(|a| a == "--dw") {
        use vanilla_core::runtime::cuda::Arg;
        let o = vanilla_core::kernels::cuda::ops().unwrap();
        {
            // reference: a plain copy-like elementwise kernel over the same bytes
            let n = 8 * 144 * 56 * 56;
            let x = gpu.alloc_zeroed(n).unwrap();
            let y = gpu.alloc(n).unwrap();
            let args = [Arg::Ptr(x.ptr), Arg::Ptr(y.ptr), Arg::U32(n as u32), Arg::U32(0), Arg::F32(0.0), Arg::F32(0.0)];
            let run = || vanilla_core::kernels::cuda::launch_n(&o.unary, n, &args);
            run().unwrap();
            let mut ts: Vec<f32> = (0..20).map(|_| gpu.time_ms(run).unwrap()).collect();
            ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!("unary copy {n}: {:.3} ms, {:.0} GB/s", ts[10], 8.0 * n as f64 / ts[10] as f64 / 1e6);
        }
        for &(n, c, h, s) in &[(8usize, 144usize, 56usize, 1usize), (8, 96, 112, 2), (1, 144, 56, 1)] {
            let oh = (h + 2 - 3) / s + 1;
            let x = gpu.alloc_zeroed(n * c * h * h).unwrap();
            let w = gpu.alloc_zeroed(c * 9).unwrap();
            let b = gpu.alloc_zeroed(c).unwrap();
            let y = gpu.alloc(n * c * oh * oh).unwrap();
            let t = oh.div_ceil(32) as u32;
            let th = 31 * s + 3;
            let u = |v: usize| Arg::U32(v as u32);
            for code in [0u32, 2] {
                let args = [Arg::Ptr(x.ptr), Arg::Ptr(w.ptr), Arg::Ptr(b.ptr), Arg::Ptr(0), Arg::Ptr(y.ptr), u(c), u(h), u(h), u(oh), u(oh), u(3), u(3), u(s), u(s), u(1), u(1), u(1), u(1), Arg::U32(t), Arg::U32(code), Arg::F32(0.0), Arg::F32(6.0), Arg::U32(0), Arg::F32(0.0), Arg::F32(0.0)];
                let run = || o.dwconv_k[0][s - 1].launch([t * t, c as u32, n as u32], [256, 1, 1], (th * th * 4) as u32, &args);
                run().unwrap();
                let mut ts: Vec<f32> = (0..20).map(|_| gpu.time_ms(run).unwrap()).collect();
                ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let bytes = 4.0 * (n * c * (h * h + oh * oh)) as f64;
                println!("dw n{n} c{c} {h}x{h} s{s} act{code}: {:.3} ms, {:.0} GB/s", ts[10], bytes / ts[10] as f64 / 1e6);
            }
        }
        return;
    }
    if std::env::args().any(|a| a == "--bn") {
        use vanilla_core::kernels::norm::{batch_norm_backward, batch_norm_train};
        use vanilla_core::tensor::device::Device;
        for &(n, c, h) in &[(16usize, 64usize, 64usize), (16, 64, 32), (16, 128, 16), (16, 256, 8), (16, 512, 4)] {
            let mut rng = Rng::new(1);
            let x = Tensor::randn([n, c, h, h], &mut rng).to(Device::Cuda);
            let dy = Tensor::randn([n, c, h, h], &mut rng).to(Device::Cuda);
            let (g, b) = (Tensor::ones([c]).to(Device::Cuda), Tensor::zeros([c]).to(Device::Cuda));
            let (mut rm, mut rv) = (Tensor::zeros([c]).to(Device::Cuda), Tensor::ones([c]).to(Device::Cuda));
            let (y, st) = batch_norm_train(&x, Some(&g), Some(&b), 1e-5, 0.1, Some((&mut rm, &mut rv)), true);
            let time = |f: &mut dyn FnMut()| {
                f();
                gpu.synchronize().unwrap();
                let t = std::time::Instant::now();
                for _ in 0..20 {
                    f();
                }
                gpu.synchronize().unwrap();
                t.elapsed().as_secs_f64() * 50.0
            };
            let tf = time(&mut || drop(batch_norm_train(&x, Some(&g), Some(&b), 1e-5, 0.1, Some((&mut rm, &mut rv)), true)));
            let tb = time(&mut || drop(batch_norm_backward(&x, &dy, Some(&g), &st, Some(&y), true)));
            let mb = (n * c * h * h * 4) as f64 / 1e6;
            println!("bn {n}x{c}x{h}x{h} ({mb:.1} MB): fwd {tf:.3} ms  bwd {tb:.3} ms");
        }
        return;
    }
    if std::env::args().any(|a| a == "--gemm") {
        use vanilla_core::tensor::device::Device;
        let mut rng = Rng::new(1);
        for &(b, m, n, k) in &[(1usize, 2048usize, 2048usize, 2048usize), (1, 1024, 1024, 1024), (36, 64, 1024, 64), (36, 128, 256, 128), (16, 512, 64, 512)] {
            let a = Tensor::randn([b * k * m], &mut rng).to(Device::Cuda);
            let x = Tensor::randn([b * k * n], &mut rng).to(Device::Cuda);
            let y = Tensor::zeros([b * m * n]).to(Device::Cuda);
            let go = || vanilla_core::kernels::cuda::batched_matmul(a.dev_ptr(), x.dev_ptr(), y.dev_ptr(), b, m, n, k).unwrap();
            go();
            gpu.synchronize().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..10 {
                go();
            }
            gpu.synchronize().unwrap();
            let ms = t.elapsed().as_secs_f64() * 100.0;
            println!("gemm {b}x {m}x{n}x{k}: {ms:.3} ms, {:.2} TFLOP/s", (2 * b * m * n * k) as f64 / ms / 1e9);
            // the plain GEMM kernels, each tile: time and agreement with batched_matmul (bits for the two-level ones)
            let want = y.data().to_vec();
            for (name, bm, bn, nt) in [("vk_gemm_128x128", 128, 128, 256), ("vk_gemm_64x128", 64, 128, 256), ("vk_gemm_128x64", 128, 64, 256), ("vk_gemm_64x64", 64, 64, 256), ("vk_gemm_64x128t", 64, 128, 128), ("vk_gemm_128x64t", 128, 64, 128), ("vk_gemm1_128x128", 128, 128, 256), ("vk_gemm1_64x128", 64, 128, 256), ("vk_gemm1_128x64", 128, 64, 256), ("vk_gemm1_64x64", 64, 64, 256), ("vk_gemm1_64x128t", 64, 128, 128), ("vk_gemm1_128x64t", 128, 64, 128)] {
                let k2 = vanilla_core::kernels::cuda::kern(name).unwrap();
                let z = Tensor::zeros([b * m * n]).to(Device::Cuda);
                let u = |v: usize| vanilla_core::runtime::cuda::Arg::U32(v as u32);
                let args = [vanilla_core::runtime::cuda::Arg::Ptr(a.dev_ptr()), vanilla_core::runtime::cuda::Arg::Ptr(x.dev_ptr()), vanilla_core::runtime::cuda::Arg::Ptr(z.dev_ptr()), u(m), u(n), u(k), u(k * m), u(k * n), u(m * n)];
                let go = || k2.launch([n.div_ceil(bn) as u32, m.div_ceil(bm) as u32, b as u32], [nt, 1, 1], 0, &args).unwrap();
                go();
                gpu.synchronize().unwrap();
                let t = std::time::Instant::now();
                for _ in 0..10 {
                    go();
                }
                gpu.synchronize().unwrap();
                let ms = t.elapsed().as_secs_f64() * 100.0;
                let got = z.data();
                let same = got.iter().zip(&want).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
                let err = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                println!("   {name}: {ms:.3} ms, {:.2} TFLOP/s, bits equal {:.1}%, max diff {err:.1e}", (2 * b * m * n * k) as f64 / ms / 1e9, 100.0 * same as f64 / want.len() as f64);
            }
        }
        return;
    }
    if std::env::args().any(|a| a == "--pool") {
        use vanilla_core::kernels::cuda_train::{max_pool, max_pool_backward};
        use vanilla_core::kernels::pool::PoolParams;
        use vanilla_core::tensor::device::Device;
        let mut rng = Rng::new(1);
        let x = Tensor::randn([16, 64, 64, 64], &mut rng).to(Device::Cuda);
        let prm = PoolParams::uniform(2, 3, 2, 1);
        let (y, idx) = max_pool(&x, &prm).unwrap();
        let dy = Tensor::randn(y.dims().to_vec(), &mut rng).to(Device::Cuda);
        for name in ["fw", "bw", "relu"] {
            let f = || match name {
                "fw" => drop(max_pool(&x, &prm)),
                "bw" => drop(max_pool_backward(x.dims(), &idx, &dy, &prm)),
                _ => drop(vanilla_core::kernels::activation::activation(&x, vanilla_core::kernels::activation::Activation::Relu)),
            };
            f();
            gpu.synchronize().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..20 {
                f();
            }
            gpu.synchronize().unwrap();
            println!("max pool {name}: {:.3} ms", t.elapsed().as_secs_f64() * 50.0);
        }
        return;
    }
    if std::env::args().any(|a| a == "--train") {
        // training convs (forward, dx, dw on GPU tensors) against float64, and their time; as bench cudnn_train_acc.py
        use vanilla_core::kernels::conv::{conv_backward, conv_forward, ConvParams};
        use vanilla_core::tensor::device::Device;
        for &(n, c, h, m, k, s) in &[(16usize, 64usize, 32usize, 64usize, 3usize, 1usize), (16, 128, 16, 128, 3, 1), (16, 256, 8, 256, 3, 1), (16, 512, 4, 512, 3, 1), (16, 64, 32, 128, 3, 2), (16, 3, 128, 64, 7, 2)] {
            let mut rng = Rng::new(0);
            let x = Tensor::randn([n, c, h, h], &mut rng);
            let w = vanilla_core::kernels::elementwise::scale(&Tensor::randn([m, c, k, k], &mut rng), 1.0 / ((c * k * k) as f32).sqrt());
            let pd = k / 2;
            let oh = (h + 2 * pd - k) / s + 1;
            let dy = Tensor::randn([n, m, oh, oh], &mut rng);
            let p = ConvParams::uniform(2, s, pd, 1, 1);
            // float64 references
            let (xd, wd, gd) = (x.data(), w.data(), dy.data());
            let (mut y64, mut dx64, mut dw64) = (vec![0f64; n * m * oh * oh], vec![0f64; x.numel()], vec![0f64; w.numel()]);
            for b in 0..n {
                for mo in 0..m {
                    for oy in 0..oh {
                        for ox in 0..oh {
                            let yi = ((b * m + mo) * oh + oy) * oh + ox;
                            let g = gd[yi] as f64;
                            let mut acc = 0f64;
                            for ci in 0..c {
                                for ky in 0..k {
                                    let iy = (oy * s + ky) as isize - pd as isize;
                                    if iy < 0 || iy as usize >= h {
                                        continue;
                                    }
                                    for kx in 0..k {
                                        let ix = (ox * s + kx) as isize - pd as isize;
                                        if ix < 0 || ix as usize >= h {
                                            continue;
                                        }
                                        let xi = ((b * c + ci) * h + iy as usize) * h + ix as usize;
                                        let wi = ((mo * c + ci) * k + ky) * k + kx;
                                        acc += xd[xi] as f64 * wd[wi] as f64;
                                        dx64[xi] += g * wd[wi] as f64;
                                        dw64[wi] += g * xd[xi] as f64;
                                    }
                                }
                            }
                            y64[yi] = acc;
                        }
                    }
                }
            }
            let score = |t: &Tensor, r: &[f64]| {
                let t = t.to(Device::Cpu);
                let mx = r.iter().fold(0f64, |a, v| a.max(v.abs()));
                let e = t.data().iter().zip(r).fold(0f64, |a, (p, q)| a.max((*p as f64 - q).abs()));
                let rms_e = (t.data().iter().zip(r).map(|(p, q)| (*p as f64 - q).powi(2)).sum::<f64>() / r.len() as f64).sqrt();
                let rms = (r.iter().map(|q| q * q).sum::<f64>() / r.len() as f64).sqrt();
                format!("{:.1e}/{:.1e}", e / mx, rms_e / rms)
            };
            let (xg, wg, gg) = (x.to(Device::Cuda), w.to(Device::Cuda), dy.to(Device::Cuda));
            let step = || {
                let y = conv_forward(&xg, &wg, None, &p);
                let gr = conv_backward(&xg, &wg, &gg, &p, true, true, false);
                (y, gr)
            };
            let (y, gr) = step();
            for _ in 0..3 {
                step();
            }
            gpu.synchronize().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..10 {
                step();
            }
            gpu.synchronize().unwrap();
            let ms = t.elapsed().as_secs_f64() * 100.0;
            let part = |f: &dyn Fn()| {
                f();
                gpu.synchronize().unwrap();
                let t = std::time::Instant::now();
                for _ in 0..10 {
                    f();
                }
                gpu.synchronize().unwrap();
                t.elapsed().as_secs_f64() * 100.0
            };
            let tf = part(&|| drop(conv_forward(&xg, &wg, None, &p)));
            let tx = part(&|| drop(conv_backward(&xg, &wg, &gg, &p, true, false, false)));
            let tw = part(&|| drop(conv_backward(&xg, &wg, &gg, &p, false, true, false)));
            let gf = 2.0 * (n * m * oh * oh * c * k * k) as f64 / 1e9;
            println!("   fwd {tf:.2} ms ({:.2} TFLOP/s direct-equivalent)  dx {tx:.2} ms  dw {tw:.2} ms ({:.2})", gf / tf, gf / tw);
            println!(
                "{n}x{c}x{h} -> {m} k{k}s{s}: fwd max/rms {}  dx {}  dw {}  fwd+bwd {ms:.2} ms",
                score(&y, &y64),
                score(gr.dx.as_ref().unwrap(), &dx64),
                score(gr.dw.as_ref().unwrap(), &dw64)
            );
        }
        return;
    }
    if std::env::args().any(|a| a == "--acc") {
        // the conv kernels against a float64 direct convolution: max |err| / max |ref|, and rms err / rms ref
        use vanilla_core::kernels::conv::ConvParams;
        use vanilla_core::kernels::cuda::{ActCode, IgemmConv, WinoConv};
        for &(n, cin, h, cout) in &[(1usize, 64usize, 56usize, 64usize), (1, 256, 14, 256), (1, 512, 7, 512)] {
            let mut rng = Rng::new(7);
            let wt = Tensor::randn([cout, cin, 3, 3], &mut rng);
            let b = Tensor::zeros([cout]);
            let x = Tensor::rand_uniform([n, cin, h, h], 0.0, 1.0, &mut rng);
            let (xd, wd) = (x.data(), wt.data());
            let mut r = vec![0f64; n * cout * h * h];
            for m in 0..cout {
                for oy in 0..h {
                    for ox in 0..h {
                        let mut acc = 0f64;
                        for c in 0..cin {
                            for ky in 0..3 {
                                for kx in 0..3 {
                                    let (iy, ix) = (oy as isize + ky as isize - 1, ox as isize + kx as isize - 1);
                                    if iy >= 0 && ix >= 0 && (iy as usize) < h && (ix as usize) < h {
                                        acc += xd[(c * h + iy as usize) * h + ix as usize] as f64 * wd[((m * cin + c) * 3 + ky) * 3 + kx] as f64;
                                    }
                                }
                            }
                        }
                        r[(m * h + oy) * h + ox] = acc;
                    }
                }
            }
            let score = |y: &[f32]| {
                let mx = r.iter().fold(0f64, |a, v| a.max(v.abs()));
                let e = y.iter().zip(&r).fold(0f64, |a, (p, q)| a.max((*p as f64 - q).abs()));
                let rms_e = (y.iter().zip(&r).map(|(p, q)| (*p as f64 - q).powi(2)).sum::<f64>() / r.len() as f64).sqrt();
                let rms = (r.iter().map(|q| q * q).sum::<f64>() / r.len() as f64).sqrt();
                format!("max {:.2e} rms {:.2e}", e / mx, rms_e / rms)
            };
            let p = ConvParams::uniform(2, 1, 1, 1, 1);
            let xg = gpu.upload(x.data()).unwrap();
            let y = gpu.alloc(r.len()).unwrap();
            IgemmConv::new(&wt, &b, &p, [ActCode::NONE, ActCode::NONE]).unwrap().run_into(xg.ptr, [n, cin, h, h], None, y.ptr).unwrap();
            let gi = score(&y.to_vec().unwrap());
            WinoConv::new(&wt, &b, &p, [ActCode::NONE, ActCode::NONE]).unwrap().run_into(xg.ptr, [n, cin, h, h], None, y.ptr).unwrap();
            let gw = score(&y.to_vec().unwrap());
            let cpu = vanilla_core::nn::FusedConv::from_parts(wt.clone(), b.clone(), p.clone(), vanilla_core::kernels::gemm::Act::None);
            let gc = score(cpu.run(&x, None).data());
            println!("{cin}->{cout} {h}x{h} K={}: igemm {gi} | wino {gw} | cpu {gc}", cin * 9);
        }
        return;
    }
    if std::env::args().any(|a| a == "--igemm") {
        // the implicit-GEMM conv on GEMM-like and conv shapes: (n, cin, h, w, cout, k)
        use vanilla_core::kernels::conv::ConvParams;
        use vanilla_core::kernels::cuda::{ActCode, IgemmConv};
        for &(n, cin, h, w, cout, k) in &[(8, 128, 56, 56, 32, 3), (1, 128, 56, 56, 32, 3), (8, 128, 7, 7, 32, 3), (8, 576, 56, 56, 64, 1), (1, 128, 28, 28, 128, 3), (1, 256, 14, 14, 256, 3), (1, 512, 7, 7, 512, 3), (8, 256, 14, 14, 256, 3), (1, 64, 112, 112, 64, 3), (8, 64, 56, 56, 64, 3), (8, 512, 7, 7, 512, 3), (8, 128, 28, 28, 128, 3), (1, 64, 56, 56, 64, 3)] {
            let mut rng = Rng::new(1);
            let wt = Tensor::randn([cout, cin, k, k], &mut rng);
            let b = Tensor::zeros([cout]);
            let conv = IgemmConv::new(&wt, &b, &ConvParams::uniform(2, 1, k / 2, 1, 1), [ActCode::NONE, ActCode::NONE]).unwrap();
            let x = gpu.alloc_zeroed(n * cin * h * w).unwrap();
            let y = gpu.alloc(n * cout * h * w).unwrap();
            conv.run_into(x.ptr, [n, cin, h, w], None, y.ptr).unwrap();
            let mut ts: Vec<f32> = (0..20).map(|_| gpu.time_ms(|| conv.run_into(x.ptr, [n, cin, h, w], None, y.ptr)).unwrap()).collect();
            ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let ms = ts[10] as f64;
            let flops = 2.0 * (n * cout * h * w * cin * k * k) as f64;
            println!(r#"{{"workload": "igemm n{n} {cin}->{cout} {h}x{w} k{k}", "ms": {ms:.4}, "tflops": {:.3}}}"#, flops / ms / 1e9);
            if k == 3 {
                use vanilla_core::kernels::cuda::WinoConv;
                let wc = WinoConv::new(&wt, &b, &ConvParams::uniform(2, 1, 1, 1, 1), [ActCode::NONE, ActCode::NONE]).unwrap();
                let y2 = gpu.alloc(n * cout * h * w).unwrap();
                // same random input for both, compare outputs
                let xs = Tensor::randn([n, cin, h, w], &mut rng);
                let xg = gpu.upload(xs.data()).unwrap();
                conv.run_into(xg.ptr, [n, cin, h, w], None, y.ptr).unwrap();
                wc.run_into(xg.ptr, [n, cin, h, w], None, y2.ptr).unwrap();
                let (a, bb) = (y.to_vec().unwrap(), y2.to_vec().unwrap());
                let num: f64 = a.iter().zip(&bb).map(|(p, q)| ((p - q) as f64).powi(2)).sum();
                let den: f64 = a.iter().map(|p| (*p as f64).powi(2)).sum();
                let mut ts: Vec<f32> = (0..20).map(|_| gpu.time_ms(|| wc.run_into(xg.ptr, [n, cin, h, w], None, y2.ptr)).unwrap()).collect();
                ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
                println!(r#"{{"workload": "wino  n{n} {cin}->{cout} {h}x{w}", "ms": {:.4}, "rel_l2_vs_direct": {:.2e}}}"#, ts[10], (num / den).sqrt());
            }
        }
        return;
    }
    for &(m, n, k) in &[(512, 512, 512), (1024, 1024, 1024), (2048, 2048, 2048), (4096, 4096, 4096), (64, 3136, 576), (256, 196, 2304), (512, 49, 4608)] {
        let a = gpu.alloc_zeroed(m * k).unwrap();
        let b = gpu.alloc_zeroed(k * n).unwrap();
        let c = gpu.alloc(m * n).unwrap();
        let run = || sgemm(m, n, k, a.ptr, k, b.ptr, n, 0, c.ptr, n, 0, 1, GpuEpilogue::default());
        for _ in 0..3 {
            run().unwrap();
        }
        gpu.synchronize().unwrap();
        let reps = (2e10 / (2.0 * (m * n * k) as f64)).clamp(5.0, 200.0) as usize;
        let mut ts = Vec::new();
        for _ in 0..5 {
            let ms = gpu.time_ms(|| (0..reps).try_for_each(|_| run())).unwrap() as f64 / reps as f64;
            ts.push(ms);
        }
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let ms = ts[2];
        println!("{{\"framework\": \"vanilla-core\", \"workload\": \"sgemm_{m}x{n}x{k}\", \"ms\": {ms:.4}, \"tflops\": {:.3}}}", 2.0 * (m * n * k) as f64 / ms / 1e9);
    }
    // Whole-model inference, host tensor in -> host logits out (upload + compute + download).
    let mut rng = Rng::new(0);
    for (name, batch, spatial) in [("resnet18", 1, 224), ("resnet18", 8, 224), ("resnet20", 1, 32), ("resnet20", 64, 32), ("simplecnn", 64, 32)] {
        let x = Tensor::randn([batch, 3, spatial, spatial], &mut rng);
        let ms = match name {
            "simplecnn" => {
                let m = models::simple_cnn(3, 10, 32);
                m.set_training(false);
                m.prepare_inference();
                let (c, g) = (m.infer(&x), m.infer_cuda(&x).unwrap());
                eprintln!("{name} b{batch}: max |gpu - cpu| = {:.2e}", g.max_abs_diff(&c));
                wall_ms(|| {
                    m.infer_cuda(&x).unwrap();
                })
            }
            _ => {
                let m = if name == "resnet18" { models::ResNet::resnet18(1000) } else { models::ResNet::cifar(3, 10) };
                m.set_training(false);
                m.prepare_inference();
                let (c, g) = (m.infer(&x), m.infer_cuda(&x).unwrap());
                eprintln!("{name} b{batch}: max |gpu - cpu| = {:.2e}", g.max_abs_diff(&c));
                wall_ms(|| {
                    m.infer_cuda(&x).unwrap();
                })
            }
        };
        println!("{{\"framework\": \"vanilla-core\", \"workload\": \"infer_{name}_b{batch}\", \"ms\": {ms:.4}}}");
    }
}
