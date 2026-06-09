//! Define your own AIR and prove it out of core.
//!
//! This is the whole public surface: implement [`Air`] for your computation, then
//! call [`prove_ooc`] and [`verify`]. The trace, its low-degree extension, the
//! composition, and the proof all stream through a fixed memory budget — so you
//! can prove a computation whose trace is far larger than RAM.
//!
//! Run it:
//! ```text
//! cargo run --release --example custom_air -- 18 /var/tmp
//! ```
//! And under an enforced memory limit (the in-core prover would OOM; this won't):
//! ```text
//! cargo build --release --example custom_air
//! systemd-run --user --scope -p MemoryMax=256M -p MemorySwapMax=0 -- \
//!     ./target/release/examples/custom_air 22 /var/tmp
//! ```

use std::path::Path;
use std::time::Instant;

use zk_stream::stark::{prove_ooc, verify, Air, Field, F};

/// Prove an arithmetic progression: `x_0 = 3`, `x_{i+1} = x_i + 7`, for `2^log_n`
/// steps. One column, one degree-1 transition constraint, one boundary.
struct ArithProgression;

impl Air for ArithProgression {
    fn n_cols(&self) -> usize {
        1
    }
    fn n_transition(&self) -> usize {
        1
    }
    fn n_boundary_first(&self) -> usize {
        1
    }
    fn max_constraint_degree(&self) -> usize {
        1
    }

    // The trace: how each row follows from the previous, and the first row.
    fn initial_row(&self) -> Vec<F> {
        vec![F::from_canonical_u64(3)]
    }
    fn next_row(&self, local: &[F]) -> Vec<F> {
        vec![local[0] + F::from_canonical_u64(7)]
    }

    // The constraints: each must evaluate to zero on a valid trace.
    fn eval_transition(&self, local: &[F], next: &[F], _challenges: &[F], out: &mut Vec<F>) {
        out.clear();
        out.push(next[0] - local[0] - F::from_canonical_u64(7)); // x_{i+1} − x_i − 7 = 0
    }
    fn eval_boundary_first(&self, local: &[F], _challenges: &[F], out: &mut Vec<F>) {
        out.clear();
        out.push(local[0] - F::from_canonical_u64(3)); // x_0 − 3 = 0
    }
}

fn rss_mb() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|kb| kb.parse::<u64>().ok())
        })
        .map(|kb| kb / 1024)
        .unwrap_or(0)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let log_n: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(16);
    let dir = args.get(2).map(String::as_str).unwrap_or("/var/tmp");

    let air = ArithProgression;
    let t = Instant::now();

    // prove_ooc(air, dir, log_n, log_blowup, final_log, num_queries, chunk, block)
    // The trace has 2^log_n rows and never lives in RAM. `dir` must be fast
    // storage (NVMe), not tmpfs.
    let proof = prove_ooc(&air, Path::new(dir), log_n, 3, 5, 40, 8192, 1024).expect("prove");

    // The verifier is in-core and tiny. This AIR has no preprocessed (public)
    // columns, so the public-input slice is empty.
    let ok = verify(&air, &proof, &[]);

    println!(
        "arithmetic progression, 2^{log_n} rows: verified={ok}  time={:.2}s  peakRSS={} MB",
        t.elapsed().as_secs_f64(),
        rss_mb()
    );
    assert!(ok, "proof failed to verify");
}
