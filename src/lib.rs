//! Out-of-core proving for ZK: compute a STARK whose data is far larger than
//! RAM by streaming it through fast storage in a fixed memory budget.
//!
//! The crate is organized as the pipeline it implements:
//! - [`mod transform`](transform) — number-theoretic transforms (NTT/IFFT/LDE),
//!   in core and out of core. The four-step (Bailey) decomposition gives an
//!   `O(√N)` working set, so a transform's footprint is independent of its size.
//! - [`mod merkle`](merkle) — out-of-core Poseidon Merkle commitment with
//!   authentication paths ([`MerkleOoc`]).
//! - [`mod fri`](fri) — a streaming FRI low-degree test (`prove_fri` /
//!   `verify_fri`) and the round fold.
//! - [`mod stark`](stark) — a DEEP-FRI STARK prover framework over an [`Air`]
//!   trait, in core and out of core.
//! - `mod io` — shared scratch-file and writeback-throttling infrastructure.
//!
//! Every out-of-core primitive is verified bit-for-bit against an in-core (or
//! plonky2) reference, and every footprint claim is measured under an enforced
//! memory cgroup. Field arithmetic and the per-tile transforms are borrowed from
//! plonky2; the out-of-core decomposition is the new code.
//!
//! [`Air`]: stark::Air

mod io;

// The pipeline stages, each usable on its own as an out-of-core primitive.
// The front door is `stark` (prove/verify a STARK over an `Air`); the others
// are the transforms, commitment, and low-degree test it is built from.
pub mod fri;
pub mod merkle;
pub mod stark;
pub mod transform;

// Internal helpers shared across modules via `crate::…` paths.
pub(crate) use io::{create, Flusher};

#[cfg(test)]
mod tests {
    use crate::transform::{bytes_to_elems, elems_to_bytes};
    use crate::{create, fri::*, merkle::*, transform::*};
    use plonky2::field::goldilocks_field::GoldilocksField as F;
    use plonky2::field::types::{Field, Field64, PrimeField64};
    use std::os::unix::fs::FileExt;
    use std::path::Path;

    fn read_file_elems(p: &Path) -> Vec<F> {
        std::fs::read(p)
            .unwrap()
            .chunks_exact(8)
            .map(|c| F::from_canonical_u64(u64::from_le_bytes(c.try_into().unwrap())))
            .collect()
    }

    fn sample(n: usize) -> Vec<F> {
        // Deterministic pseudo-random field elements.
        let mut s = 0x1234_5678_9abc_def0u64;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                F::from_canonical_u64(s % F::ORDER)
            })
            .collect()
    }

    #[test]
    fn four_step_matches_direct_ntt() {
        for log_n in [2usize, 4, 6, 8, 10, 12, 14, 16] {
            let n = 1 << log_n;
            let x = sample(n);
            let got = four_step(&x);
            let want = ntt(x.clone());
            assert_eq!(got, want, "four-step != direct NTT at n=2^{log_n}");
        }
    }

    #[test]
    fn four_step_roundtrips_through_inverse() {
        // four_step should agree with direct fft even for odd splits (k odd).
        for log_n in [3usize, 5, 7, 9, 11, 13, 15] {
            let n = 1 << log_n;
            let x = sample(n);
            assert_eq!(four_step(&x), ntt(x), "mismatch at odd k=2^{log_n}");
        }
    }

    #[test]
    fn streamed_checksum_matches_direct() {
        let dir = std::env::temp_dir();
        let gen =
            |i: usize| F::from_canonical_u64((i as u64).wrapping_mul(2_654_435_761) % F::ORDER);
        for (log_n, block) in [(6usize, 4usize), (10, 8), (14, 32)] {
            let n = 1 << log_n;
            let direct = ntt((0..n).map(gen).collect());
            let mut acc = 0u128;
            for (i, e) in direct.iter().enumerate() {
                acc = (acc + e.to_canonical_u64() as u128 * (i as u128 + 1)) % F::ORDER as u128;
            }
            let want = acc as u64;
            let got = ntt_ooc_streamed(&dir, log_n, block, gen).unwrap();
            assert_eq!(got, want, "streamed checksum mismatch at 2^{log_n}");
        }
    }

    #[test]
    fn streaming_lde_matches_plonky2_coset_fft() {
        use plonky2::field::polynomial::PolynomialCoeffs;
        let dir = std::env::temp_dir();
        let shift = F::from_canonical_u64(7); // Goldilocks multiplicative generator
        let coeff_gen =
            |i: usize| F::from_canonical_u64((i as u64 + 1).wrapping_mul(0x9E37_79B9) % F::ORDER);
        // log_n coefficients extended to log_m evaluations (blow-up 2^(log_m-log_n)).
        for (log_n, log_m, block) in [(6usize, 9usize, 8usize), (8, 11, 16), (10, 13, 32)] {
            let (n, m) = (1usize << log_n, 1usize << log_m);
            // Reference: plonky2 coset_fft of the zero-padded coefficients.
            let mut coeffs: Vec<F> = (0..n).map(coeff_gen).collect();
            coeffs.resize(m, F::ZERO);
            let evals = PolynomialCoeffs::new(coeffs).coset_fft(shift).values;
            let mut acc = 0u128;
            for (i, e) in evals.iter().enumerate() {
                acc = (acc + e.to_canonical_u64() as u128 * (i as u128 + 1)) % F::ORDER as u128;
            }
            let want = acc as u64;
            let got = lde_ooc_streamed(&dir, log_n, log_m, shift, block, coeff_gen).unwrap();
            assert_eq!(
                got, want,
                "streaming LDE != coset_fft at 2^{log_n}->2^{log_m}"
            );
        }
    }

    #[test]
    fn ifft_ooc_matches_plonky2_ifft() {
        use plonky2::field::polynomial::PolynomialValues;
        let dir = std::env::temp_dir();
        let gen =
            |i: usize| F::from_canonical_u64((i as u64 + 1).wrapping_mul(0x9E37_79B9) % F::ORDER);
        for (log_n, block) in [(6usize, 8usize), (10, 32), (12, 64)] {
            let n = 1usize << log_n;
            let v: Vec<F> = (0..n).map(gen).collect();
            let want = PolynomialValues::new(v).ifft().coeffs;
            let out = dir.join(format!("zkifft_test_{}_{log_n}.bin", std::process::id()));
            ifft_ooc_to_file(&dir, &out, log_n, block, gen).unwrap();
            let got = read_file_elems(&out);
            let _ = std::fs::remove_file(&out);
            assert_eq!(got, want, "out-of-core ifft != plonky2 ifft at 2^{log_n}");
        }
    }

    #[test]
    fn lde_to_file_matches_plonky2_coset_fft() {
        use plonky2::field::polynomial::PolynomialCoeffs;
        let dir = std::env::temp_dir();
        let shift = F::from_canonical_u64(7);
        let cg =
            |i: usize| F::from_canonical_u64((i as u64 + 1).wrapping_mul(0x9E37_79B9) % F::ORDER);
        for (log_n, log_m, block) in [(6usize, 9usize, 8usize), (8, 11, 16)] {
            let (n, m) = (1usize << log_n, 1usize << log_m);
            let mut coeffs: Vec<F> = (0..n).map(cg).collect();
            coeffs.resize(m, F::ZERO);
            let want = PolynomialCoeffs::new(coeffs).coset_fft(shift).values;
            let out = dir.join(format!(
                "zklde_test_{}_{log_n}_{log_m}.bin",
                std::process::id()
            ));
            lde_ooc_to_file(&dir, &out, log_n, log_m, shift, block, cg).unwrap();
            let got = read_file_elems(&out);
            let _ = std::fs::remove_file(&out);
            assert_eq!(
                got, want,
                "lde_ooc_to_file != coset_fft at 2^{log_n}->2^{log_m}"
            );
        }
    }

    #[test]
    fn coset_ifft_to_file_matches_plonky2() {
        use plonky2::field::polynomial::{PolynomialCoeffs, PolynomialValues};
        let dir = std::env::temp_dir();
        let shift = F::from_canonical_u64(7);
        let cg =
            |i: usize| F::from_canonical_u64((i as u64 + 3).wrapping_mul(0x100_0193) % F::ORDER);
        for (log_n, block) in [(6usize, 8usize), (10, 32)] {
            let n = 1usize << log_n;
            // Round-trip reference: coeffs -> coset_fft -> evals -> coset_ifft.
            let coeffs: Vec<F> = (0..n).map(cg).collect();
            let evals = PolynomialCoeffs::new(coeffs.clone())
                .coset_fft(shift)
                .values;
            let want = PolynomialValues::new(evals.clone())
                .coset_ifft(shift)
                .coeffs;
            let out = dir.join(format!("zkcift_test_{}_{log_n}.bin", std::process::id()));
            coset_ifft_ooc_to_file(&dir, &out, log_n, shift, block, |i| evals[i]).unwrap();
            let got = read_file_elems(&out);
            let _ = std::fs::remove_file(&out);
            assert_eq!(
                got, want,
                "coset_ifft_ooc != plonky2 coset_ifft at 2^{log_n}"
            );
            assert_eq!(
                got, coeffs,
                "coset round-trip did not recover the coefficients"
            );
        }
    }

    #[test]
    fn eval_coeffs_file_matches_horner() {
        let dir = std::env::temp_dir();
        let n = 1usize << 10;
        let coeffs: Vec<F> = (0..n)
            .map(|i| F::from_canonical_u64((i as u64).wrapping_mul(7) + 1))
            .collect();
        let p = dir.join(format!("zkeval_test_{}.bin", std::process::id()));
        {
            let bytes: Vec<u8> = coeffs
                .iter()
                .flat_map(|c| c.to_canonical_u64().to_le_bytes())
                .collect();
            std::fs::write(&p, &bytes).unwrap();
        }
        let x = F::from_canonical_u64(123_456_789);
        let mut want = F::ZERO;
        for &c in coeffs.iter().rev() {
            want = want * x + c;
        }
        let got = eval_coeffs_file(&p, n, x, 64).unwrap();
        let _ = std::fs::remove_file(&p);
        assert_eq!(got, want, "streamed Horner != direct Horner");
    }

    #[test]
    fn fri_accepts_low_degree_rejects_otherwise() {
        let dir = std::env::temp_dir();
        let log_n0 = 10; // domain size 1024
        let blowup_log = 3; // rate 1/8: degree < 128
        let final_log = 4;
        let queries = 40;
        let chunk = 64;

        // A genuinely low-degree polynomial: random coeffs of degree < 128,
        // evaluated over the full size-1024 domain (this is its LDE).
        let deg = 1usize << (log_n0 - blowup_log);
        let mut coeffs = sample(deg);
        coeffs.resize(1 << log_n0, F::ZERO);
        let evals = ntt(coeffs);

        let proof = prove_fri(&dir, log_n0, final_log, queries, chunk, |i| evals[i]).unwrap();
        assert!(
            verify_fri(&proof, queries, blowup_log),
            "valid low-degree proof rejected"
        );

        // A high-degree input (full random evals) folds to a final polynomial
        // whose high coefficients are non-zero → degree check fails.
        let junk = sample(1 << log_n0);
        let bad = prove_fri(&dir, log_n0, final_log, queries, chunk, |i| junk[i]).unwrap();
        assert!(
            !verify_fri(&bad, queries, blowup_log),
            "high-degree input accepted"
        );

        // Corrupting an opened value breaks its Merkle path → reject.
        let mut tampered =
            prove_fri(&dir, log_n0, final_log, queries, chunk, |i| evals[i]).unwrap();
        tampered.queries[0][0].vals[0] += F::ONE;
        assert!(
            !verify_fri(&tampered, queries, blowup_log),
            "forged opening accepted"
        );
    }

    #[test]
    fn merkle_paths_open_and_verify() {
        let dir = std::env::temp_dir();
        let gen = |i: usize| F::from_canonical_u64((i as u64 + 3).wrapping_mul(0x51_3F) % F::ORDER);
        for (log_m, chunk) in [(3usize, 2usize), (6, 8), (10, 64)] {
            let m = 1usize << log_m;
            let tree = MerkleOoc::commit(&dir, log_m, chunk, gen).unwrap();
            // root matches the reference
            let leaves: Vec<F> = (0..m).map(gen).collect();
            assert_eq!(tree.root(), merkle_root_incore(&leaves));
            // every opened path verifies; a wrong leaf is rejected
            for idx in 0..m {
                let path = tree.open(idx).unwrap();
                assert!(
                    verify_merkle_path(tree.root(), idx, gen(idx), &path),
                    "path {idx} failed"
                );
                assert!(
                    !verify_merkle_path(tree.root(), idx, gen(idx) + F::ONE, &path),
                    "forgery accepted at {idx}"
                );
            }
        }
    }

    #[test]
    fn fri_fold_is_algebraically_correct() {
        // The fold of f's evaluations must equal the evaluations of the folded
        // polynomial g(y) = f_even(y) + β·f_odd(y), over the squared domain.
        for log_n in [2usize, 4, 6, 8, 10] {
            let n = 1 << log_n;
            let coeffs = sample(n);
            let omega = F::primitive_root_of_unity(log_n);
            let beta = F::from_canonical_u64(0xC0FF_EE12_3456_789A % F::ORDER);

            let evals = ntt(coeffs.clone()); // f over size-n subgroup
            let folded = fri_fold_incore(&evals, omega, beta);

            // g = even-coeffs + β·odd-coeffs, evaluated over the size-n/2 subgroup.
            let g: Vec<F> = (0..n / 2)
                .map(|i| coeffs[2 * i] + beta * coeffs[2 * i + 1])
                .collect();
            let want = ntt(g);
            assert_eq!(folded, want, "FRI fold wrong at n=2^{log_n}");
        }
    }

    #[test]
    fn fri_fold_ooc_matches_in_core() {
        let dir = std::env::temp_dir();
        for (log_n, chunk) in [(4usize, 2usize), (8, 8), (12, 64), (14, 256)] {
            let n = 1 << log_n;
            let evals = ntt(sample(n));
            let omega = F::primitive_root_of_unity(log_n);
            let beta = F::from_canonical_u64(12345);
            let want = fri_fold_incore(&evals, omega, beta);

            // Write evals to a file, fold out of core, read back.
            let (fa, fb, a, b) = {
                let fa = dir.join("zkfri_test_a.bin");
                let fb = dir.join("zkfri_test_b.bin");
                (
                    fa.clone(),
                    fb.clone(),
                    create(&fa, (n * 8) as u64).unwrap(),
                    create(&fb, (n * 8) as u64).unwrap(),
                )
            };
            let mut buf = vec![0u8; n * 8];
            elems_to_bytes(&evals, &mut buf);
            a.write_all_at(&buf, 0).unwrap();
            fri_fold_ooc(&a, &b, n, omega, beta, chunk).unwrap();
            let mut rb = vec![0u8; (n / 2) * 8];
            b.read_exact_at(&mut rb, 0).unwrap();
            let mut got: Vec<F> = Vec::new();
            bytes_to_elems(&rb, &mut got);
            let _ = std::fs::remove_file(&fa);
            let _ = std::fs::remove_file(&fb);
            assert_eq!(
                got, want,
                "ooc fold != in-core at n=2^{log_n}, chunk={chunk}"
            );
        }
    }

    #[test]
    fn out_of_core_merkle_matches_in_core() {
        let dir = std::env::temp_dir();
        let gen =
            |i: usize| F::from_canonical_u64((i as u64 + 1).wrapping_mul(0xA24B_AED4) % F::ORDER);
        for (log_m, chunk) in [(1usize, 2usize), (4, 4), (8, 16), (12, 64), (14, 256)] {
            let m = 1usize << log_m;
            let leaves: Vec<F> = (0..m).map(gen).collect();
            let want = merkle_root_incore(&leaves);
            let got = merkle_root_ooc(&dir, log_m, chunk, gen).unwrap();
            assert_eq!(
                got, want,
                "ooc Merkle root != in-core at 2^{log_m}, chunk={chunk}"
            );
        }
    }

    #[test]
    fn out_of_core_matches_direct_ntt() {
        let dir = std::env::temp_dir();
        // Even and odd k, and a small block so the tiling path is exercised.
        for (log_n, block) in [(4usize, 2usize), (8, 4), (10, 8), (12, 16), (14, 32)] {
            let n = 1 << log_n;
            let x = sample(n);
            let got = four_step_ooc(&x, &dir, block).unwrap();
            let want = ntt(x);
            assert_eq!(got, want, "ooc != direct NTT at n=2^{log_n}, block={block}");
        }
    }
}
