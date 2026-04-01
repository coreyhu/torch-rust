//! Benchmarks for cakelamp-core tensor operations.
//!
//! Run with: cargo bench -p cakelamp-core
//!
//! These benchmarks measure raw performance of the Rust backend.
//! All measurements are self-contained — no external library comparisons.

use std::time::Instant;

fn main() {
    println!("=== CakeLamp-Core Benchmarks ===\n");

    bench_matmul();
    bench_elementwise();
    bench_reductions();
    bench_to_vec();
    bench_inplace_ops();
}

fn bench_matmul() {
    use cakelamp_core::ops;
    use cakelamp_core::tensor::Tensor;

    println!("--- Matrix Multiplication ---");

    for &n in &[32, 64, 128, 256] {
        let a = Tensor::rand(vec![n, n]);
        let b = Tensor::rand(vec![n, n]);

        // Warmup
        let _ = ops::matmul(&a, &b);

        let iters = if n <= 64 { 100 } else if n <= 128 { 20 } else { 5 };
        let start = Instant::now();
        for _ in 0..iters {
            let _ = ops::matmul(&a, &b);
        }
        let elapsed = start.elapsed();
        let per_iter = elapsed / iters as u32;
        let gflops = 2.0 * (n as f64).powi(3) / per_iter.as_secs_f64() / 1e9;
        println!(
            "  matmul({n}x{n}): {:?}/iter ({:.3} GFLOP/s)",
            per_iter, gflops
        );
    }

    // Benchmark matmul with transposed B (common in linear layers)
    for &n in &[64, 128] {
        let a = Tensor::rand(vec![n, n]);
        let b = Tensor::rand(vec![n, n]);
        let bt = b.t(); // Non-contiguous

        let iters = if n <= 64 { 100 } else { 20 };
        let start = Instant::now();
        for _ in 0..iters {
            let _ = ops::matmul(&a, &bt);
        }
        let elapsed = start.elapsed();
        let per_iter = elapsed / iters as u32;
        println!("  matmul({n}x{n}, B transposed): {:?}/iter", per_iter);
    }

    println!();
}

fn bench_elementwise() {
    use cakelamp_core::ops;
    use cakelamp_core::tensor::Tensor;

    println!("--- Element-wise Operations ---");

    for &n in &[1000, 10_000, 100_000] {
        let a = Tensor::rand(vec![n]);
        let b = Tensor::rand(vec![n]);

        let iters = 100;

        // Add (contiguous fast path)
        let start = Instant::now();
        for _ in 0..iters {
            let _ = ops::add(&a, &b);
        }
        let elapsed = start.elapsed();
        println!(
            "  add({}): {:?}/iter",
            n,
            elapsed / iters
        );

        // ReLU
        let start = Instant::now();
        for _ in 0..iters {
            let _ = ops::relu(&a);
        }
        let elapsed = start.elapsed();
        println!(
            "  relu({}): {:?}/iter",
            n,
            elapsed / iters
        );

        // Exp
        let start = Instant::now();
        for _ in 0..iters {
            let _ = ops::exp(&a);
        }
        let elapsed = start.elapsed();
        println!(
            "  exp({}): {:?}/iter",
            n,
            elapsed / iters
        );
    }

    println!();
}

fn bench_reductions() {
    use cakelamp_core::ops;
    use cakelamp_core::tensor::Tensor;

    println!("--- Reductions ---");

    for &n in &[1000, 10_000, 100_000] {
        let a = Tensor::rand(vec![n]);

        let iters = 200;

        let start = Instant::now();
        for _ in 0..iters {
            let _ = ops::sum(&a);
        }
        let elapsed = start.elapsed();
        println!("  sum({}): {:?}/iter", n, elapsed / iters);

        let start = Instant::now();
        for _ in 0..iters {
            let _ = ops::mean(&a);
        }
        let elapsed = start.elapsed();
        println!("  mean({}): {:?}/iter", n, elapsed / iters);
    }

    // 2D sum along dim
    let a = Tensor::rand(vec![100, 100]);
    let iters = 200;
    let start = Instant::now();
    for _ in 0..iters {
        let _ = ops::sum_dim(&a, 1, false);
    }
    let elapsed = start.elapsed();
    println!("  sum_dim(100x100, dim=1): {:?}/iter", elapsed / iters);

    println!();
}

fn bench_to_vec() {
    use cakelamp_core::tensor::Tensor;

    println!("--- to_vec (contiguous vs strided) ---");

    for &n in &[1000, 10_000, 100_000] {
        let a = Tensor::rand(vec![n]);
        let iters = 200;

        // Contiguous
        let start = Instant::now();
        for _ in 0..iters {
            let _ = a.to_vec();
        }
        let elapsed = start.elapsed();
        println!("  to_vec({}, contiguous): {:?}/iter", n, elapsed / iters);
    }

    // Non-contiguous (transposed)
    let a = Tensor::rand(vec![100, 100]);
    let at = a.t();
    let iters = 200;
    let start = Instant::now();
    for _ in 0..iters {
        let _ = at.to_vec();
    }
    let elapsed = start.elapsed();
    println!(
        "  to_vec(100x100, transposed): {:?}/iter",
        elapsed / iters
    );

    println!();
}

fn bench_inplace_ops() {
    use cakelamp_core::ops;
    use cakelamp_core::tensor::Tensor;

    println!("--- In-place Operations ---");

    for &n in &[1000, 10_000, 100_000] {
        let iters = 100;

        // In-place add (contiguous)
        let b = Tensor::rand(vec![n]);
        let start = Instant::now();
        for _ in 0..iters {
            let mut a = Tensor::rand(vec![n]);
            ops::add_(&mut a, &b);
        }
        let elapsed = start.elapsed();
        println!("  add_({}, contiguous): {:?}/iter", n, elapsed / iters);

        // In-place mul_scalar
        let start = Instant::now();
        for _ in 0..iters {
            let mut a = Tensor::rand(vec![n]);
            ops::mul_scalar_(&mut a, 0.5);
        }
        let elapsed = start.elapsed();
        println!("  mul_scalar_({}, contiguous): {:?}/iter", n, elapsed / iters);
    }

    println!();
}
