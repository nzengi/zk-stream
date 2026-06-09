//! Compute a single large NTT either in core or out of core, and report time +
//! peak RSS. Wrap it in a memory cgroup to see the difference: the in-core
//! transform of an array larger than the limit is OOM-killed; the out-of-core
//! one runs in a fixed budget set by `block`.
//!
//!   cargo run --release -- incore 26
//!   cargo run --release -- ooc 26 2048 /var/tmp
//!
//! Under a limit:
//!   systemd-run --user --scope -p MemoryMax=512M -- ./zk-stream incore 26
//!   systemd-run --user --scope -p MemoryMax=512M -- ./zk-stream ooc 26 2048 /var/tmp

use std::path::Path;
use std::time::Instant;

use plonky2::field::goldilocks_field::GoldilocksField as F;
use plonky2::field::types::{Field, Field64, PrimeField64};
use zk_stream::fri::{prove_fri, prove_fri_from_file, verify_fri};
use zk_stream::merkle::merkle_root_ooc;
use zk_stream::transform::{lde_ooc_streamed, ntt, ntt_ooc_streamed, ntt_ooc_to_file};

fn rss_mb() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|kb| kb.parse::<u64>().ok())
        })
        .map_or(0, |kb| kb / 1024)
}

fn gen(i: usize) -> F {
    F::from_canonical_u64((i as u64).wrapping_mul(2_654_435_761) % F::ORDER)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map_or("ooc", String::as_str);
    let log_n: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(26);
    let n = 1usize << log_n;
    let bytes_mb = n * 8 / (1024 * 1024);

    let t = Instant::now();
    let checksum = match mode {
        "incore" => {
            // Materialize the whole array and transform it in RAM.
            let v: Vec<F> = (0..n).map(gen).collect();
            let out = ntt(v);
            let mut acc = 0u128;
            for (i, e) in out.iter().enumerate() {
                acc = (acc + u128::from(e.to_canonical_u64()) * (i as u128 + 1))
                    % u128::from(F::ORDER);
            }
            acc as u64
        }
        "ooc" => {
            let block: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(2048);
            let dir = args.get(4).map_or("/var/tmp", String::as_str);
            ntt_ooc_streamed(Path::new(dir), log_n, block, gen).expect("ooc ntt")
        }
        "lde" => {
            // lde <log_n> <log_m> <block> <dir>: extend a 2^log_n-coeff poly to
            // 2^log_m coset evaluations, out of core.
            let log_m: usize = args
                .get(3)
                .and_then(|s| s.parse().ok())
                .unwrap_or(log_n + 3);
            let block: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(2048);
            let dir = args.get(5).map_or("/var/tmp", String::as_str);
            let shift = F::from_canonical_u64(7);
            let cs =
                lde_ooc_streamed(Path::new(dir), log_n, log_m, shift, block, gen).expect("lde");
            let bytes_mb = (1usize << log_m) * 8 / (1024 * 1024);
            println!(
                "mode=lde 2^{log_n} coeffs -> 2^{log_m} evals ({bytes_mb} MB)  time={:.2}s  peakRSS={} MB  checksum={cs}",
                t.elapsed().as_secs_f64(),
                rss_mb()
            );
            return;
        }
        "fri" => {
            // fri <log_n0> <final_log> <blowup_log> <queries> <chunk> <dir>
            let final_log: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(5);
            let blowup_log: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(3);
            let queries: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(40);
            let chunk: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(1024);
            let dir = args.get(7).map_or("/var/tmp", String::as_str);
            // A genuinely low-degree f0: random coeffs of degree < n/2^blowup, NTT'd.
            let deg = 1usize << (log_n - blowup_log);
            let mut coeffs: Vec<F> = (0..deg).map(gen).collect();
            coeffs.resize(n, F::ZERO);
            let evals = ntt(coeffs);
            let proof = prove_fri(Path::new(dir), log_n, final_log, queries, chunk, |i| {
                evals[i]
            })
            .expect("prove_fri");
            let ok = verify_fri(&proof, queries, blowup_log);
            println!(
                "mode=fri n=2^{log_n} final=2^{final_log} rate=1/2^{blowup_log} queries={queries}  time={:.2}s  peakRSS={} MB  verified={ok}",
                t.elapsed().as_secs_f64(),
                rss_mb()
            );
            assert!(ok, "self-proof failed to verify");
            return;
        }
        "fribig" => {
            // fribig <log_n0> <final_log> <blowup_log> <queries> <chunk> <block> <dir>:
            // the whole pipeline out of core — stream the low-degree evaluations to
            // disk with an out-of-core NTT, then FRI-prove straight from that file.
            // Nothing the size of the transform ever lives in RAM.
            let final_log: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(6);
            let blowup_log: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(3);
            let queries: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(60);
            let chunk: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(8192);
            let block: usize = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(2048);
            let dir = args.get(8).map_or("/var/tmp", String::as_str);
            let deg = 1usize << (log_n - blowup_log);
            let evals = Path::new(dir).join(format!("zkfribig_{}_evals.bin", std::process::id()));
            // Low-degree f0: coeffs of degree < n/2^blowup, zero-padded, NTT'd to disk.
            ntt_ooc_to_file(Path::new(dir), &evals, log_n, block, |i| {
                if i < deg {
                    gen(i)
                } else {
                    F::ZERO
                }
            })
            .expect("ntt_ooc_to_file");
            let proof =
                prove_fri_from_file(Path::new(dir), &evals, log_n, final_log, queries, chunk)
                    .expect("prove_fri_from_file");
            let _ = std::fs::remove_file(&evals);
            let ok = verify_fri(&proof, queries, blowup_log);
            let data_mb = n * 8 / (1024 * 1024);
            println!(
                "mode=fribig n=2^{log_n} ({data_mb} MB evals) final=2^{final_log} rate=1/2^{blowup_log} queries={queries}  time={:.2}s  peakRSS={} MB  verified={ok}",
                t.elapsed().as_secs_f64(),
                rss_mb()
            );
            assert!(ok, "self-proof failed to verify");
            return;
        }
        "stark" | "starkin" => {
            // stark[in] <log_n> <log_blowup> <final_log> <queries> <chunk> <block> <dir>
            // Prove a Fibonacci STARK whose trace has 2^log_n rows. `stark` runs
            // the out-of-core prover (trace/LDE/composition/DEEP on disk); `starkin`
            // the in-core reference (holds them in RAM) — wrap it in a tight cgroup
            // to see the in-core one OOM where the streaming one survives.
            let log_blowup: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(3);
            let final_log: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(5);
            let queries: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(40);
            let chunk: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(8192);
            let block: usize = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(2048);
            let dir = args.get(8).map_or("/var/tmp", String::as_str);
            let air = zk_stream::stark::Fibonacci;
            let proof = if mode == "stark" {
                zk_stream::stark::prove_ooc(
                    &air,
                    Path::new(dir),
                    log_n,
                    log_blowup,
                    final_log,
                    queries,
                    chunk,
                    block,
                )
            } else {
                zk_stream::stark::prove(
                    &air,
                    Path::new(dir),
                    log_n,
                    log_blowup,
                    final_log,
                    queries,
                    chunk,
                )
            }
            .expect("prove");
            let ok = zk_stream::stark::verify(&air, &proof, &[]);
            let rows_mb = (1usize << log_n) * 8 / (1024 * 1024);
            println!(
                "mode={mode} fib-trace 2^{log_n} rows ({rows_mb} MB/col) blowup=2^{log_blowup} queries={queries}  time={:.2}s  peakRSS={} MB  verified={ok}",
                t.elapsed().as_secs_f64(),
                rss_mb()
            );
            assert!(ok, "stark proof failed to verify");
            return;
        }
        "combined" | "combinedin" => {
            // combined[in] <log_n> <log_blowup> <final_log> <queries> <chunk> <block> <dir>
            // A real circuit shape — a transition constraint AND a public-table
            // LogUp lookup (RangeStep) — proved out of core (`combined`) or in core
            // (`combinedin`). The full feature set with a trace bigger than RAM.
            let log_blowup: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(3);
            let final_log: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(6);
            let queries: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(40);
            let chunk: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(131_072);
            let block: usize = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(2048);
            let dir = args.get(8).map_or("/var/tmp", String::as_str);
            let air = zk_stream::stark::RangeStep { tamper: false };
            // Preprocess the public table out of core too, so the table need not
            // fit in RAM (it is a one-time, offline step).
            let public = zk_stream::stark::preprocess_ooc(
                &air,
                Path::new(dir),
                log_n,
                log_blowup,
                chunk,
                block,
            )
            .expect("preprocess");
            let proof = if mode == "combined" {
                zk_stream::stark::prove_ooc(
                    &air,
                    Path::new(dir),
                    log_n,
                    log_blowup,
                    final_log,
                    queries,
                    chunk,
                    block,
                )
            } else {
                zk_stream::stark::prove(
                    &air,
                    Path::new(dir),
                    log_n,
                    log_blowup,
                    final_log,
                    queries,
                    chunk,
                )
            }
            .expect("prove");
            let ok = zk_stream::stark::verify(&air, &proof, &public);
            let rows_mb = (1usize << log_n) * 8 / (1024 * 1024);
            println!(
                "mode={mode} transition+lookup trace 2^{log_n} rows ({rows_mb} MB/col) blowup=2^{log_blowup} queries={queries}  time={:.2}s  peakRSS={} MB  verified={ok}",
                t.elapsed().as_secs_f64(),
                rss_mb()
            );
            assert!(ok, "combined proof failed to verify");
            return;
        }
        "hash" | "hashin" => {
            // hash[in] <log_n> <log_blowup> <final_log> <queries> <chunk> <block> <dir>
            // An 8-column degree-7 hash-permutation round chain (PoseidonRound) —
            // the wide AIR where batched commitment pays off: its 8 state columns
            // commit under one Merkle tree instead of eight. `hash` runs out of
            // core, `hashin` the in-core reference. Needs blow-up ≥ 2^4.
            let log_blowup: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(4);
            let final_log: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(6);
            let queries: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(40);
            let chunk: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(131_072);
            let block: usize = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(2048);
            let dir = args.get(8).map_or("/var/tmp", String::as_str);
            let air = zk_stream::stark::PoseidonRound::new(
                [zk_stream::stark::F::from_canonical_u64(11); 8],
            );
            let proof = if mode == "hash" {
                zk_stream::stark::prove_ooc(
                    &air,
                    Path::new(dir),
                    log_n,
                    log_blowup,
                    final_log,
                    queries,
                    chunk,
                    block,
                )
            } else {
                zk_stream::stark::prove(
                    &air,
                    Path::new(dir),
                    log_n,
                    log_blowup,
                    final_log,
                    queries,
                    chunk,
                )
            }
            .expect("prove");
            let ok = zk_stream::stark::verify(&air, &proof, &[]);
            let rows_mb = (1usize << log_n) * 8 / (1024 * 1024);
            println!(
                "mode={mode} hash-perm 8-col degree-7 trace 2^{log_n} rows ({rows_mb} MB/col) blowup=2^{log_blowup} queries={queries}  time={:.2}s  peakRSS={} MB  verified={ok}",
                t.elapsed().as_secs_f64(),
                rss_mb()
            );
            assert!(ok, "hash proof failed to verify");
            return;
        }
        "hashlo" | "hashloin" => {
            // hashlo[in] <log_n> <log_blowup> <final_log> <queries> <chunk> <block> <dir>
            // The SAME hash permutation as `hash`, degree-reduced: the x^7 S-box is
            // split with a cube witness lane per element, so the AIR is degree 3 and
            // needs only a 2^2 blow-up (vs 2^4) — 4× smaller LDE domain — at the
            // cost of 16 columns instead of 8 (all in one batched tree). Faster
            // proof for the same statement.
            let log_blowup: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(2);
            let final_log: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(6);
            let queries: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(40);
            let chunk: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(131_072);
            let block: usize = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(2048);
            let dir = args.get(8).map_or("/var/tmp", String::as_str);
            let air = zk_stream::stark::PoseidonRoundLowDeg::new(
                [zk_stream::stark::F::from_canonical_u64(11); 8],
            );
            let proof = if mode == "hashlo" {
                zk_stream::stark::prove_ooc(
                    &air,
                    Path::new(dir),
                    log_n,
                    log_blowup,
                    final_log,
                    queries,
                    chunk,
                    block,
                )
            } else {
                zk_stream::stark::prove(
                    &air,
                    Path::new(dir),
                    log_n,
                    log_blowup,
                    final_log,
                    queries,
                    chunk,
                )
            }
            .expect("prove");
            let ok = zk_stream::stark::verify(&air, &proof, &[]);
            let rows_mb = (1usize << log_n) * 8 / (1024 * 1024);
            println!(
                "mode={mode} hash-perm 16-col degree-3 trace 2^{log_n} rows ({rows_mb} MB/lane) blowup=2^{log_blowup} queries={queries}  time={:.2}s  peakRSS={} MB  verified={ok}",
                t.elapsed().as_secs_f64(),
                rss_mb()
            );
            assert!(ok, "hashlo proof failed to verify");
            return;
        }
        "sponge" | "spongein" => {
            // sponge[in] <log_n> <log_blowup> <final_log> <queries> <chunk> <block> <dir>
            // A sponge hash on a real multi-round permutation (distinct per-round
            // constants, absorb/squeeze). Each of the 2^log_n rows absorbs one
            // message block and runs the permutation — so this proves the hash of a
            // 2^log_n·RATE-element message, streamed. A wide trace (54 columns) all
            // under one batched tree; degree 3, blow-up 2^2.
            let log_blowup: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(2);
            let final_log: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(6);
            let queries: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(40);
            let chunk: usize = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(131_072);
            let block: usize = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(2048);
            let dir = args.get(8).map_or("/var/tmp", String::as_str);
            // The full statement: the message is a public (preprocessed) input and
            // the digest is pinned, so the proof certifies Sponge(public msg)=digest.
            let air = zk_stream::stark::Sponge::verifiable(log_n);
            let digest = air.hash(log_n);
            let public = zk_stream::stark::preprocess_ooc(
                &air,
                Path::new(dir),
                log_n,
                log_blowup,
                chunk,
                block,
            )
            .expect("preprocess");
            let proof = if mode == "sponge" {
                zk_stream::stark::prove_ooc(
                    &air,
                    Path::new(dir),
                    log_n,
                    log_blowup,
                    final_log,
                    queries,
                    chunk,
                    block,
                )
            } else {
                zk_stream::stark::prove(
                    &air,
                    Path::new(dir),
                    log_n,
                    log_blowup,
                    final_log,
                    queries,
                    chunk,
                )
            }
            .expect("prove");
            let ok = zk_stream::stark::verify(&air, &proof, &public);
            let msg_mb = (1usize << log_n) * 2 * 8 / (1024 * 1024);
            println!(
                "mode={mode} sponge hash of a 2^{log_n}-block ({msg_mb} MB) message, 54-col trace blowup=2^{log_blowup} queries={queries}  digest[0]={}  time={:.2}s  peakRSS={} MB  verified={ok}",
                digest[0].to_canonical_u64(),
                t.elapsed().as_secs_f64(),
                rss_mb()
            );
            assert!(ok, "sponge proof failed to verify");
            return;
        }
        "merkle" => {
            // merkle <log_m> <chunk> <dir>: Merkle-commit 2^log_m leaves.
            let log_m = log_n;
            let chunk: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(65_536);
            let dir = args.get(4).map_or("/var/tmp", String::as_str);
            let root = merkle_root_ooc(Path::new(dir), log_m, chunk, gen).expect("merkle");
            let data_mb = (1usize << log_m) * 8 / (1024 * 1024);
            println!(
                "mode=merkle 2^{log_m} leaves ({data_mb} MB)  time={:.2}s  peakRSS={} MB  root[0]={}",
                t.elapsed().as_secs_f64(),
                rss_mb(),
                root.elements[0].to_canonical_u64()
            );
            return;
        }
        other => {
            eprintln!(
                "unknown mode {other:?} (use incore|ooc|lde|merkle|fri|fribig|\
                 stark|starkin|combined|combinedin|hash|hashin|hashlo|hashloin|sponge|spongein)"
            );
            std::process::exit(2);
        }
    };
    let secs = t.elapsed().as_secs_f64();

    println!(
        "mode={mode} n=2^{log_n} ({bytes_mb} MB array)  time={secs:.2}s  peakRSS={} MB  checksum={checksum}",
        rss_mb()
    );
}
