//! A streaming FRI low-degree test — prover out of core, verifier in core (it
//! only ever touches a handful of openings).
//!
//! This is the opening phase of a STARK, end to end: commit to a polynomial's
//! evaluations, fold it round by round with Fiat-Shamir challenges, send the
//! tiny final polynomial, and answer random queries with Merkle authentication
//! paths. The prover never holds a whole layer in RAM — commitments, folds, and
//! openings all stream through the out-of-core primitives. A normal verifier
//! checks fold consistency at each query and the final low-degree polynomial.
//!
//! Correctness is pinned by the same discipline as the rest of the crate: a
//! valid proof verifies, and tampering with a single evaluation makes a query
//! reject.

use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use plonky2::field::fft::ifft;
use plonky2::field::goldilocks_field::GoldilocksField as F;
use plonky2::field::polynomial::PolynomialValues;
use plonky2::field::types::{Field, PrimeField64};
use plonky2::hash::hash_types::HashOut;
use plonky2::hash::poseidon::PoseidonHash;
use plonky2::plonk::config::Hasher;
use rayon::prelude::*;

use crate::merkle::{verify_merkle_path, MerkleOoc};
use crate::{create, Flusher};

/// A tiny Fiat-Shamir transcript over Poseidon: absorb commitments, squeeze
/// challenges. Prover and verifier must drive it identically.
struct Transcript {
    state: HashOut<F>,
}

impl Transcript {
    fn new() -> Self {
        Self {
            state: HashOut {
                elements: [F::ZERO; 4],
            },
        }
    }
    fn absorb(&mut self, h: HashOut<F>) {
        self.state = PoseidonHash::two_to_one(self.state, h);
    }
    fn challenge(&mut self) -> F {
        let c = self.state.elements[0];
        self.state = PoseidonHash::hash_no_pad(&self.state.elements);
        c
    }
    fn challenge_index(&mut self, bound: usize) -> usize {
        (self.challenge().to_canonical_u64() % bound as u64) as usize
    }
}

/// FRI folds the codeword by 2 each round but **commits only every
/// `COMMIT_STRIDE` rounds** — the intermediate rounds are recomputed by the
/// verifier from the committed endpoints, so they need no Merkle tree. This is
/// the folding-arity optimization: arity `2^COMMIT_STRIDE`. `1` = classic
/// commit-every-round; `2` = arity 4 (≈⅓ fewer commits, the prover's cost is
/// Poseidon-commitment-bound). Soundness is unchanged: each committed round still
/// binds the polynomial that the intermediate folds are derived from.
const COMMIT_STRIDE: usize = 2;

/// The committed segments as `(first_fold_index, n_folds)` pairs: a commitment at
/// fold index 0, `COMMIT_STRIDE`, …, each covering up to `COMMIT_STRIDE` folds
/// (the last may be shorter). Prover and verifier derive this identically from `k`.
fn committed_segments(k: usize) -> Vec<(usize, usize)> {
    let mut segs = Vec::new();
    let mut l = 0;
    while l < k {
        let steps = COMMIT_STRIDE.min(k - l);
        segs.push((l, steps));
        l += steps;
    }
    segs
}

/// One committed layer's opening for one query: the `2^steps` sibling values that
/// fold (over `steps` rounds) to the next committed layer, and their Merkle paths.
/// With `COMMIT_STRIDE = 1` this is just the classic fold pair.
#[derive(Clone, PartialEq, Eq)]
pub struct LayerOpen {
    pub vals: Vec<F>,
    pub paths: Vec<Vec<HashOut<F>>>,
}

/// A FRI low-degree proof.
#[derive(Clone, PartialEq, Eq)]
pub struct FriProof {
    pub log_n0: usize,
    pub final_log: usize,
    pub layer_roots: Vec<HashOut<F>>,
    pub final_coeffs: Vec<F>,
    pub queries: Vec<Vec<LayerOpen>>,
}

#[inline]
fn read_elem(f: &File, i: usize) -> io::Result<F> {
    let mut b = [0u8; 8];
    f.read_exact_at(&mut b, (i * 8) as u64)?;
    Ok(F::from_canonical_u64(u64::from_le_bytes(b)))
}

fn write_layer(f: &File, n: usize, chunk: usize, gen: impl Fn(usize) -> F) -> io::Result<()> {
    let mut buf = vec![0u8; chunk * 8];
    let mut w = 0;
    while w < n {
        let c = chunk.min(n - w);
        for i in 0..c {
            buf[i * 8..i * 8 + 8].copy_from_slice(&gen(w + i).to_canonical_u64().to_le_bytes());
        }
        f.write_all_at(&buf[..c * 8], (w * 8) as u64)?;
        w += c;
    }
    Ok(())
}

fn unique(dir: &Path, name: &str) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let id = SEQ.fetch_add(1, Ordering::Relaxed);
    dir.join(format!("zkfri_{}_{id}_{name}.bin", std::process::id()))
}

/// Prove that the evaluations from `eval_gen` (over the size-`2^log_n0`
/// subgroup) are a low-degree polynomial, folding down to `2^final_log` and
/// answering `num_queries` queries. Out of core: footprint is `O(chunk)`.
pub fn prove_fri(
    dir: &Path,
    log_n0: usize,
    final_log: usize,
    num_queries: usize,
    chunk: usize,
    eval_gen: impl Fn(usize) -> F,
) -> io::Result<FriProof> {
    // Materialize layer 0 from the generator, then prove from it. We own this
    // file, so it goes on the cleanup list.
    let p0 = unique(dir, "layer0");
    let f0 = create(&p0, ((1usize << log_n0) * 8) as u64)?;
    write_layer(&f0, 1 << log_n0, chunk, eval_gen)?;
    prove_fri_inner(dir, f0, Some(p0), log_n0, final_log, num_queries, chunk)
}

/// Prove low-degreeness of evaluations **already on disk** at `layer0` (natural
/// order, little-endian `u64`s — e.g. the output of [`crate::ntt_ooc_to_file`]).
/// The whole pipeline then runs out of core end to end: the evaluations are
/// never materialized in RAM, not even to seed the proof. The caller owns
/// `layer0` and is responsible for removing it.
pub fn prove_fri_from_file(
    dir: &Path,
    layer0: &Path,
    log_n0: usize,
    final_log: usize,
    num_queries: usize,
    chunk: usize,
) -> io::Result<FriProof> {
    let f0 = File::open(layer0)?;
    prove_fri_inner(dir, f0, None, log_n0, final_log, num_queries, chunk)
}

/// Shared FRI proving over a layer-0 file. `clean0` is `Some(path)` when this
/// function owns layer 0 (so it should delete it) and `None` when the caller does.
fn prove_fri_inner(
    dir: &Path,
    f0: File,
    clean0: Option<PathBuf>,
    log_n0: usize,
    final_log: usize,
    num_queries: usize,
    chunk: usize,
) -> io::Result<FriProof> {
    assert!(final_log < log_n0);
    let k = log_n0 - final_log; // number of committed layers / folds

    // `files[l]` is layer l's evaluations; `paths` lists only the files we should
    // delete at the end (layer 0 is on it only when we own it).
    let mut paths: Vec<PathBuf> = Vec::with_capacity(k + 1);
    let mut files: Vec<File> = Vec::with_capacity(k + 1);
    if let Some(p0) = clean0 {
        paths.push(p0);
    }
    files.push(f0);

    let segs = committed_segments(k);
    let mut transcript = Transcript::new();
    let mut roots = Vec::with_capacity(segs.len());
    let mut betas = Vec::with_capacity(k);
    let mut trees = Vec::with_capacity(segs.len());
    let mut omega = F::primitive_root_of_unity(log_n0);

    // Fold all `k` rounds, but commit only at the start of each segment. The
    // intermediate (uncommitted) rounds are folded too — they are recomputed by
    // the verifier from the committed endpoints.
    for &(seg_l, steps) in &segs {
        let tree = MerkleOoc::commit_from_file(dir, log_n0 - seg_l, chunk, &files[seg_l])?;
        transcript.absorb(tree.root());
        roots.push(tree.root());
        trees.push(tree);
        for _ in 0..steps {
            let l = files.len() - 1; // current top layer's fold index
            let n_l = 1usize << (log_n0 - l);
            let beta = transcript.challenge();
            betas.push(beta);
            let p_next = unique(dir, &format!("layer{}", l + 1));
            let f_next = create(&p_next, ((n_l / 2) * 8) as u64)?;
            fri_fold_ooc(&files[l], &f_next, n_l, omega, beta, chunk)?;
            paths.push(p_next);
            files.push(f_next);
            omega = omega * omega;
        }
    }

    // Final layer (size 2^final_log): interpolate to coefficients.
    let final_n = 1usize << final_log;
    let mut final_evals = Vec::with_capacity(final_n);
    for i in 0..final_n {
        final_evals.push(read_elem(&files[k], i)?);
    }
    let final_coeffs = ifft(PolynomialValues::new(final_evals)).coeffs;
    transcript.absorb(PoseidonHash::hash_no_pad(&final_coeffs));

    // Queries: for each committed segment, open the `2^steps` siblings that fold
    // to the next committed layer, then descend the query position.
    let n0 = 1usize << log_n0;
    let mut queries = Vec::with_capacity(num_queries);
    for _ in 0..num_queries {
        let s = transcript.challenge_index(n0);
        let mut opens = Vec::with_capacity(segs.len());
        let mut p = s;
        for (si, &(seg_l, steps)) in segs.iter().enumerate() {
            let n_l = 1usize << (log_n0 - seg_l);
            let step = n_l >> steps; // n_l / 2^steps
            let q = p % step;
            let count = 1usize << steps;
            let mut vals = Vec::with_capacity(count);
            let mut sib_paths = Vec::with_capacity(count);
            for i in 0..count {
                let pos = q + i * step;
                vals.push(read_elem(&files[seg_l], pos)?);
                sib_paths.push(trees[si].open(pos)?);
            }
            opens.push(LayerOpen {
                vals,
                paths: sib_paths,
            });
            p = q;
        }
        queries.push(opens);
    }

    for p in &paths {
        let _ = std::fs::remove_file(p);
    }
    Ok(FriProof {
        log_n0,
        final_log,
        layer_roots: roots,
        final_coeffs,
        queries,
    })
}

/// Replay the FRI transcript to recover the per-layer fold challenges `β` and
/// the layer-0 query positions. The single source of truth for both the FRI
/// verifier and any caller (e.g. a STARK) that must open *other* commitments at
/// the same random positions FRI chose.
pub fn fri_challenges(proof: &FriProof, num_queries: usize) -> (Vec<F>, Vec<usize>) {
    let k = proof.log_n0 - proof.final_log;
    let segs = committed_segments(k);
    let mut transcript = Transcript::new();
    let mut betas = Vec::with_capacity(k); // one per fold, in fold order
    for (&root, &(_, steps)) in proof.layer_roots.iter().zip(&segs) {
        transcript.absorb(root);
        for _ in 0..steps {
            betas.push(transcript.challenge());
        }
    }
    transcript.absorb(PoseidonHash::hash_no_pad(&proof.final_coeffs));
    let n0 = 1usize << proof.log_n0;
    let positions: Vec<usize> = (0..num_queries)
        .map(|_| transcript.challenge_index(n0))
        .collect();
    (betas, positions)
}

/// The layer-0 (DEEP) codeword value at position `pos` for query `qi`. A caller
/// that opened its *own* commitments at the FRI query positions (a STARK matching
/// its DEEP value against FRI's input) reads it through here, since the value now
/// lives among the first committed segment's siblings rather than as a bare pair.
pub fn fri_codeword_value(proof: &FriProof, qi: usize, pos: usize) -> F {
    let k = proof.log_n0 - proof.final_log;
    let steps = COMMIT_STRIDE.min(k);
    let step = (1usize << proof.log_n0) >> steps;
    proof.queries[qi][0].vals[pos / step]
}

/// Verify a [`FriProof`]. In core and tiny — only the openings are touched.
///
/// `blowup_log` is the rate: the original polynomial has degree
/// `< 2^(log_n0 − blowup_log)`, so the final polynomial must have degree
/// `< 2^(final_log − blowup_log)`. That degree bound on the final polynomial is
/// what actually certifies low-degreeness — honest folding alone is consistent
/// for *any* input, but only a genuinely low-degree input folds to a final
/// polynomial whose high coefficients vanish.
#[must_use]
pub fn verify_fri(proof: &FriProof, num_queries: usize, blowup_log: usize) -> bool {
    let k = proof.log_n0 - proof.final_log;
    let segs = committed_segments(k);
    if proof.layer_roots.len() != segs.len() || proof.queries.len() != num_queries {
        return false;
    }
    if proof.final_coeffs.len() != (1usize << proof.final_log) {
        return false;
    }
    // The final polynomial must respect the degree bound: its top coefficients
    // are zero. This is the low-degree certificate.
    if blowup_log > proof.final_log {
        return false;
    }
    let final_degree = 1usize << (proof.final_log - blowup_log);
    if proof.final_coeffs[final_degree..]
        .iter()
        .any(|c| *c != F::ZERO)
    {
        return false;
    }
    let inv2 = F::TWO.inverse();

    // Replay the transcript to recover the fold challenges and query positions.
    let (betas, positions) = fri_challenges(proof, num_queries);
    let n0 = 1usize << proof.log_n0;
    let omega0 = F::primitive_root_of_unity(proof.log_n0);

    for (qi, opens) in proof.queries.iter().enumerate() {
        if opens.len() != segs.len() {
            return false;
        }
        let mut p = positions[qi];
        let mut expected: Option<F> = None;
        let mut omega = omega0; // generator of the current committed layer's domain
        let mut bi = 0; // global fold index into `betas`
        for (si, (&(seg_l, steps), open)) in segs.iter().zip(opens).enumerate() {
            let n_l = n0 >> seg_l;
            let step = n_l >> steps; // n_l / 2^steps
            let q = p % step;
            let count = 1usize << steps;
            if open.vals.len() != count || open.paths.len() != count {
                return false;
            }

            // Each of the 2^steps siblings (positions q + i·step) must open against
            // this committed layer's root.
            for i in 0..count {
                if !verify_merkle_path(
                    proof.layer_roots[si],
                    q + i * step,
                    open.vals[i],
                    &open.paths[i],
                ) {
                    return false;
                }
            }

            // The value at position p must equal the previous segment's fold.
            let i_p = (p - q) / step;
            if let Some(v) = expected {
                if open.vals[i_p] != v {
                    return false;
                }
            }

            // Fold the segment's `steps` rounds down to one value at position q.
            let mut cur = open.vals.clone();
            let mut cur_omega = omega;
            for _ in 0..steps {
                let half = cur.len() / 2;
                let beta = betas[bi];
                bi += 1;
                let mut nxt = Vec::with_capacity(half);
                for i in 0..half {
                    let x = cur_omega.exp_u64((q + i * step) as u64);
                    let f_even = (cur[i] + cur[i + half]) * inv2;
                    let f_odd = (cur[i] - cur[i + half]) * inv2 * x.inverse();
                    nxt.push(f_even + beta * f_odd);
                }
                cur = nxt;
                cur_omega = cur_omega * cur_omega;
            }
            expected = Some(cur[0]);
            p = q;
            omega = cur_omega; // advanced by `steps` squarings
        }

        // The final fold must match the sent polynomial evaluated at the point.
        let point = omega.exp_u64(p as u64); // omega = omega0^(2^k)
        let mut acc = F::ZERO;
        for &c in proof.final_coeffs.iter().rev() {
            acc = acc * point + c;
        }
        if expected != Some(acc) {
            return false;
        }
    }
    true
}

// ===========================================================================
// FRI folding (the round primitive — streams beautifully)
// ===========================================================================
//
// One FRI round halves a polynomial's evaluations using a challenge β:
//   f(x) = f_even(x²) + x·f_odd(x²)
//   fold(x²) = f_even(x²) + β·f_odd(x²)
//            = (f(x)+f(-x))/2 + β·(f(x)-f(-x))/(2x)
// Over the size-n subgroup ⟨ω⟩, x = ω^j and −x = ω^{j+n/2}, so each output reads
// exactly two inputs n/2 apart — two contiguous streams in lockstep. The folded
// evaluations live over ⟨ω²⟩ of size n/2.

/// In-core reference fold, used to check the streamed version.
pub fn fri_fold_incore(evals: &[F], omega: F, beta: F) -> Vec<F> {
    let n = evals.len();
    let half = n / 2;
    let inv2 = F::TWO.inverse();
    let omega_inv = omega.inverse();
    let mut out = Vec::with_capacity(half);
    let mut w = F::ONE; // ω^{-j}
    for j in 0..half {
        let (a, b) = (evals[j], evals[j + half]);
        let f_even = (a + b) * inv2;
        let f_odd = (a - b) * inv2 * w;
        out.push(f_even + beta * f_odd);
        w *= omega_inv;
    }
    out
}

/// Stream one FRI fold: size-`n` evaluations in `src` (subgroup generator
/// `omega`) -> size-`n/2` evaluations in `dst` (generator `omega²`), holding a
/// few `chunk`-sized tiles. Identical to [`fri_fold_incore`].
pub fn fri_fold_ooc(
    src: &File,
    dst: &File,
    n: usize,
    omega: F,
    beta: F,
    chunk: usize,
) -> io::Result<()> {
    let half = n / 2;
    let inv2 = F::TWO.inverse();
    let omega_inv = omega.inverse();
    let mut lo = vec![0u8; chunk * 8];
    let mut hi = vec![0u8; chunk * 8];
    let mut ob = vec![0u8; chunk * 8];
    let mut wb = Flusher::new(dst);
    let mut j = 0;
    while j < half {
        let c = chunk.min(half - j);
        src.read_exact_at(&mut lo[..c * 8], (j * 8) as u64)?;
        src.read_exact_at(&mut hi[..c * 8], ((j + half) * 8) as u64)?;
        let mut pw = Vec::with_capacity(c); // ω^{-(j+k)} for k in 0..c
        let mut w = omega_inv.exp_u64(j as u64);
        for _ in 0..c {
            pw.push(w);
            w *= omega_inv;
        }
        // Each output element is independent — fold the chunk across the cores.
        ob[..c * 8]
            .par_chunks_mut(8)
            .enumerate()
            .for_each(|(k, slot)| {
                let a = F::from_canonical_u64(u64::from_le_bytes(
                    lo[k * 8..k * 8 + 8].try_into().unwrap(),
                ));
                let b = F::from_canonical_u64(u64::from_le_bytes(
                    hi[k * 8..k * 8 + 8].try_into().unwrap(),
                ));
                let f_even = (a + b) * inv2;
                let f_odd = (a - b) * inv2 * pw[k];
                let g = f_even + beta * f_odd;
                slot.copy_from_slice(&g.to_canonical_u64().to_le_bytes());
            });
        dst.write_all_at(&ob[..c * 8], (j * 8) as u64)?;
        wb.wrote((c * 8) as u64);
        j += c;
    }
    Ok(())
}
