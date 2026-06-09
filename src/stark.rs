//! A minimal but *sound* DEEP-FRI STARK — the in-core reference and the oracle
//! for the streaming prover. Generic over the AIR, so it is a small prover
//! framework, not a one-off: the same `prove`/`verify`/`prove_ooc` handle any
//! [`Air`] (a linear Fibonacci and a degree-2 square chain are provided and
//! tested).
//!
//! The construction is the standard DEEP-ALI / FRI one used by production STARKs
//! (ethSTARK, plonky2), not a shortcut. For an AIR with `W` trace columns:
//!
//! 1. Interpolate the columns to polynomials `Pᵢ` (degree `< N`), extend them to
//!    a coset LDE domain `D`, and commit each. Derive constraint challenges `α`.
//! 2. Build the composition `H = Σⱼ αⱼ·constraintⱼ / zerofierⱼ`, degree `< N`
//!    **iff** every AIR constraint holds on the trace. Commit `H`. Derive an
//!    out-of-domain point `z`.
//! 3. Send the out-of-domain evaluations `Pᵢ(z)`, `Pᵢ(g·z)`, `H(z)` and check the
//!    identity `H(z) == composition(P(z), P(g·z))` — both sides degree-`<N`, so
//!    agreement at random `z` means equality (Schwartz–Zippel).
//! 4. Batch the trace and `H` into one **DEEP quotient** `(P(x)−P(pt))/(x−pt)`
//!    and run FRI on it: this certifies the trace and `H` are degree `<N` and the
//!    openings are correct (a wrong opening makes a quotient non-polynomial).
//!
//! Soundness is *demonstrated, not asserted*: the honest prover run on a trace
//! that violates the AIR produces a proof that fails to verify (tests below).

use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use plonky2::field::polynomial::{PolynomialCoeffs, PolynomialValues};
use plonky2::hash::poseidon::PoseidonHash;
use plonky2::plonk::config::Hasher;
use rayon::prelude::*;

use crate::fri::{
    fri_challenges, fri_codeword_value, prove_fri, prove_fri_from_file, verify_fri, FriProof,
};
use crate::merkle::{verify_merkle_path, verify_merkle_path_hashed, MerkleOoc};
use crate::transform::{
    coset_ifft_ooc_to_file, eval_coeffs_file, ifft_ooc_to_file, lde_ooc_to_file,
};
use crate::{create, Flusher};

// Re-export the field, its arithmetic trait, and the commitment hash type, so a
// user can define an [`Air`] and read [`StarkProof`]s without depending on
// plonky2 directly. `use zk_stream::stark::{Air, F, Field, prove_ooc, verify};`.
pub use plonky2::field::goldilocks_field::GoldilocksField as F;
pub use plonky2::field::types::{Field, PrimeField64};
pub use plonky2::hash::hash_types::HashOut;

/// The coset shift for the LDE domain `D = shift·⟨ω⟩`. `7` is a multiplicative
/// generator of Goldilocks, so `D ∩ H = ∅` and the zerofiers never vanish on `D`.
const SHIFT: u64 = 7;

// ---------------------------------------------------------------------------
// The AIR interface
// ---------------------------------------------------------------------------

/// An algebraic intermediate representation: some main trace columns, optional
/// auxiliary columns (e.g. a permutation running product) committed in a second
/// phase after the permutation challenges, and the constraints — transition (on
/// every row but the last), boundary-at-first-row, and boundary-at-last-row.
pub trait Air: Sync {
    /// Number of main trace columns.
    fn n_cols(&self) -> usize;
    /// Number of auxiliary columns, generated from the main trace and the
    /// permutation challenges after the main commitment. Default 0.
    fn n_aux(&self) -> usize {
        0
    }
    /// Challenges drawn from the transcript *after* the main trace is committed
    /// and *before* the auxiliary columns — the permutation challenges. Default 0.
    fn n_perm_challenges(&self) -> usize {
        0
    }
    /// Number of transition constraints (vanish on every row but the last).
    fn n_transition(&self) -> usize;
    /// Number of *cyclic* transition constraints — they vanish on **every** row,
    /// so the pair at the last row wraps to row 0. Used by grand-product
    /// arguments (a running product that closes); their large zerofier `xᴺ−1`
    /// keeps the composition degree `< N` even for degree-2 constraints. Default 0.
    fn n_transition_cyclic(&self) -> usize {
        0
    }
    /// Number of boundary constraints at the first row.
    fn n_boundary_first(&self) -> usize;
    /// Number of boundary constraints at the last row. Default 0.
    fn n_boundary_last(&self) -> usize {
        0
    }
    /// Highest total degree of any constraint in the columns; the LDE blow-up
    /// must be at least this so the constraint polynomial has no aliasing.
    fn max_constraint_degree(&self) -> usize;
    /// How much larger than `N` the composition polynomial's degree bound is, as
    /// a log2 factor: the composition degree is `< N·2^degree_bonus`. Transition
    /// constraints absorb a factor of `N` via their large zerofier, so a degree-2
    /// transition still gives degree `< N` (bonus 0); a degree-3 cyclic constraint
    /// or a degree-2 *boundary* needs bonus 1 (degree `< 2N`). **Must be at least
    /// the true bound** (too small rejects valid proofs); must be `< log_blowup`.
    /// Default 0.
    fn degree_bonus(&self) -> usize {
        0
    }
    /// Indices of the **preprocessed** (fixed, public) main columns — e.g. a
    /// lookup table. Their commitments are computed once offline ([`preprocess`])
    /// and given to the verifier as public inputs, which checks the proof's
    /// commitments match, so the prover cannot substitute a convenient table.
    /// Default: none.
    fn preprocessed_indices(&self) -> Vec<usize> {
        Vec::new()
    }

    /// Row 0 of the main trace (used by the default [`Air::generate_main`]).
    fn initial_row(&self) -> Vec<F> {
        unimplemented!("AIR must provide initial_row/next_row or override generate_main")
    }
    /// The next main row from the current one (used by the default generator).
    fn next_row(&self, _local: &[F]) -> Vec<F> {
        unimplemented!("AIR must provide initial_row/next_row or override generate_main")
    }
    /// Generate the `n_cols` main columns of length `2^log_n`. Defaults to
    /// iterating `next_row` from `initial_row`.
    fn generate_main(&self, log_n: usize) -> Vec<Vec<F>> {
        let n = 1usize << log_n;
        let w = self.n_cols();
        let mut cols = vec![Vec::with_capacity(n); w];
        let mut row = self.initial_row();
        for _ in 0..n {
            for (c, &v) in cols.iter_mut().zip(row.iter()) {
                c.push(v);
            }
            row = self.next_row(&row);
        }
        cols
    }
    /// Generate the `n_aux` auxiliary columns from the main trace and the
    /// permutation challenges. Default: none.
    fn gen_aux(&self, _main: &[Vec<F>], _beta: &[F]) -> Vec<Vec<F>> {
        Vec::new()
    }

    /// Stream the main columns straight to disk (one row resident), returning a
    /// file per column. Defaults to the recurrence; override for traces that are
    /// not a simple `next_row` (e.g. a permutation's data columns).
    fn generate_main_to_disk(&self, dir: &Path, log_n: usize) -> io::Result<Vec<PathBuf>> {
        let n = 1usize << log_n;
        let w = self.n_cols();
        let paths: Vec<PathBuf> = (0..w).map(|i| tmp_path(dir, &format!("col{i}"))).collect();
        let files: Vec<File> = paths
            .iter()
            .map(|p| create(p, (n * 8) as u64))
            .collect::<io::Result<_>>()?;
        let cz = (1usize << 16).min(n);
        let mut bufs = vec![vec![0u8; cz * 8]; w];
        let mut flushers: Vec<Flusher> = files.iter().map(Flusher::new).collect();
        let mut row = self.initial_row();
        let mut written = 0;
        while written < n {
            let c = cz.min(n - written);
            for t in 0..c {
                for i in 0..w {
                    bufs[i][t * 8..t * 8 + 8]
                        .copy_from_slice(&row[i].to_canonical_u64().to_le_bytes());
                }
                row = self.next_row(&row);
            }
            for i in 0..w {
                files[i].write_all_at(&bufs[i][..c * 8], (written * 8) as u64)?;
                flushers[i].wrote((c * 8) as u64);
            }
            written += c;
        }
        Ok(paths)
    }
    /// Stream the auxiliary columns to disk from the on-disk main columns and the
    /// permutation challenges. Default: none. Override alongside [`Air::gen_aux`]
    /// for out-of-core support.
    fn gen_aux_to_disk(
        &self,
        _dir: &Path,
        _main: &[PathBuf],
        _beta: &[F],
        _log_n: usize,
    ) -> io::Result<Vec<PathBuf>> {
        Ok(Vec::new())
    }

    /// Transition constraints at a row pair `(local, next)` over ALL columns
    /// (main then aux), with the permutation challenges `beta`. Writes
    /// `n_transition` values into `out` (cleared first); zero on a valid pair.
    fn eval_transition(&self, local: &[F], next: &[F], beta: &[F], out: &mut Vec<F>);
    /// Cyclic transition constraints — same shape as [`Air::eval_transition`] but
    /// holding on every row (at the last row, `next` is row 0). Default none.
    fn eval_transition_cyclic(&self, _local: &[F], _next: &[F], _beta: &[F], out: &mut Vec<F>) {
        out.clear();
    }
    /// Boundary constraints at the first row (`n_boundary_first` values).
    fn eval_boundary_first(&self, local: &[F], beta: &[F], out: &mut Vec<F>);
    /// Boundary constraints at the last row (`n_boundary_last` values). Default none.
    fn eval_boundary_last(&self, _local: &[F], _beta: &[F], out: &mut Vec<F>) {
        out.clear();
    }
}

/// Fibonacci: two columns, `a_{i+1}=b_i`, `b_{i+1}=a_i+b_i`. Linear (degree 1).
pub struct Fibonacci;

impl Air for Fibonacci {
    fn n_cols(&self) -> usize {
        2
    }
    fn n_transition(&self) -> usize {
        2
    }
    fn n_boundary_first(&self) -> usize {
        2
    }
    fn max_constraint_degree(&self) -> usize {
        1
    }
    fn initial_row(&self) -> Vec<F> {
        vec![F::ZERO, F::ONE]
    }
    fn next_row(&self, local: &[F]) -> Vec<F> {
        vec![local[1], local[0] + local[1]]
    }
    fn eval_transition(&self, local: &[F], next: &[F], _beta: &[F], out: &mut Vec<F>) {
        out.clear();
        out.push(next[0] - local[1]); // a_{i+1} − b_i
        out.push(next[1] - local[0] - local[1]); // b_{i+1} − a_i − b_i
    }
    fn eval_boundary_first(&self, local: &[F], _beta: &[F], out: &mut Vec<F>) {
        out.clear();
        out.push(local[0] - F::ZERO); // a_0 = 0
        out.push(local[1] - F::ONE); // b_0 = 1
    }
}

/// A degree-2 square chain: one column, `x_{i+1} = x_i² + k`. Exercises a
/// non-linear constraint (and so the composition's degree blow-up).
pub struct SquareChain {
    pub seed: F,
    pub k: F,
}

impl Air for SquareChain {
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
        2
    }
    fn initial_row(&self) -> Vec<F> {
        vec![self.seed]
    }
    fn next_row(&self, local: &[F]) -> Vec<F> {
        vec![local[0] * local[0] + self.k]
    }
    fn eval_transition(&self, local: &[F], next: &[F], _beta: &[F], out: &mut Vec<F>) {
        out.clear();
        out.push(next[0] - local[0] * local[0] - self.k); // x_{i+1} − x_i² − k
    }
    fn eval_boundary_first(&self, local: &[F], _beta: &[F], out: &mut Vec<F>) {
        out.clear();
        out.push(local[0] - self.seed); // x_0 = seed
    }
}

/// A degree-5 power chain: one column, `x_{i+1} = x_i^5`. This is the algebraic
/// shape of a hash S-box (`x^d`, as in Poseidon), so it exercises the
/// higher-degree machinery: the composition degree reaches `~4N`, handled by
/// `degree_bonus = 2` (the verifier sets FRI's degree bound to `4N`). Confirms
/// the framework is not wired to constraint degree ≤ 3.
pub struct PowerChain {
    pub seed: F,
}

impl Air for PowerChain {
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
        5
    }
    fn degree_bonus(&self) -> usize {
        2 // composition degree < 4N
    }
    fn initial_row(&self) -> Vec<F> {
        vec![self.seed]
    }
    fn next_row(&self, local: &[F]) -> Vec<F> {
        let x = local[0];
        let x2 = x * x;
        vec![x2 * x2 * x] // x^5
    }
    fn eval_transition(&self, local: &[F], next: &[F], _beta: &[F], out: &mut Vec<F>) {
        let x = local[0];
        let x2 = x * x;
        out.clear();
        out.push(next[0] - x2 * x2 * x); // x_{i+1} − x_i^5
    }
    fn eval_boundary_first(&self, local: &[F], _beta: &[F], out: &mut Vec<F>) {
        out.clear();
        out.push(local[0] - self.seed);
    }
}

/// Width of the [`PoseidonRound`] hash-permutation state.
const HASH_WIDTH: usize = 8;

/// A degree-7 hash-permutation round chain — a **wide, non-linear** AIR, the case
/// where the batched commitment pays off (its `HASH_WIDTH` state columns commit
/// under one Merkle tree instead of `HASH_WIDTH` of them).
///
/// Each row holds the `HASH_WIDTH`-element state; the transition applies one
/// round of a Poseidon/Rescue-style permutation:
/// `next = MDS · sbox(state + RC)`, with the S-box `x ↦ x⁷`. Goldilocks has
/// `gcd(7, p−1) = 1`, so `x⁷` is a bijection — which is exactly why production
/// Goldilocks hashes (plonky2's Poseidon) use it. `MDS` is a Cauchy matrix
/// (`M[i][j] = 1/(xᵢ+yⱼ)` for distinct `xᵢ`, `yⱼ`), MDS by construction, so the
/// linear layer gives full diffusion; `RC` is a fixed round-constant vector.
///
/// Scope, stated honestly: this is a **uniform** round (the same `RC`/`MDS` every
/// row), a simplification of a real hash's per-round schedule (distinct constants,
/// full vs. partial rounds) — it is *not* bit-compatible with any standard. What
/// it demonstrates is a genuine wide degree-7 constraint system proved out of
/// core, cross-checked against a plain reference evaluation (the tests).
pub struct PoseidonRound {
    init: Vec<F>,
    rc: Vec<F>,
    mds: Vec<Vec<F>>,
}

impl PoseidonRound {
    pub fn new(init: [F; HASH_WIDTH]) -> Self {
        let w = HASH_WIDTH;
        // Fixed round constants — arbitrary nonzero values (not a standard's).
        let rc: Vec<F> = (0..w)
            .map(|j| F::from_canonical_u64(0x1000_0003 * (j as u64 + 1) + 7))
            .collect();
        // Cauchy MDS: xᵢ = i, yⱼ = w + j, all sums in [w, 3w) are nonzero/distinct.
        let mds: Vec<Vec<F>> = (0..w)
            .map(|i| {
                (0..w)
                    .map(|j| F::from_canonical_u64((i + w + j) as u64).inverse())
                    .collect()
            })
            .collect();
        Self {
            init: init.to_vec(),
            rc,
            mds,
        }
    }
    /// One permutation round on `state`, the shared definition the trace generator
    /// and the transition constraint both use.
    fn round(&self, state: &[F]) -> Vec<F> {
        let y: Vec<F> = state
            .iter()
            .zip(&self.rc)
            .map(|(&s, &c)| sbox7(s + c))
            .collect();
        self.mds
            .iter()
            .map(|row| {
                row.iter()
                    .zip(&y)
                    .fold(F::ZERO, |acc, (&m, &yj)| acc + m * yj)
            })
            .collect()
    }
}

/// The Poseidon S-box on Goldilocks: `x⁷` (a field bijection).
#[inline]
fn sbox7(x: F) -> F {
    let x2 = x * x;
    let x4 = x2 * x2;
    x4 * x2 * x
}

impl Air for PoseidonRound {
    fn n_cols(&self) -> usize {
        HASH_WIDTH
    }
    fn n_transition(&self) -> usize {
        HASH_WIDTH
    }
    fn n_boundary_first(&self) -> usize {
        HASH_WIDTH
    }
    fn max_constraint_degree(&self) -> usize {
        7
    }
    fn degree_bonus(&self) -> usize {
        3 // composition degree < 6N, bounded by N·2³ = 8N
    }
    fn initial_row(&self) -> Vec<F> {
        self.init.clone()
    }
    fn next_row(&self, local: &[F]) -> Vec<F> {
        self.round(local)
    }
    fn eval_transition(&self, local: &[F], next: &[F], _beta: &[F], out: &mut Vec<F>) {
        out.clear();
        // next state == one round applied to local
        for (&n, r) in next.iter().zip(self.round(local)) {
            out.push(n - r);
        }
    }
    fn eval_boundary_first(&self, local: &[F], _beta: &[F], out: &mut Vec<F>) {
        out.clear();
        for (&l, &i) in local.iter().zip(&self.init) {
            out.push(l - i); // pin the initial state
        }
    }
}

/// The same hash-permutation round as [`PoseidonRound`], **degree-reduced** so it
/// needs only a `2²` blow-up instead of `2⁴`. The degree-7 S-box is split with an
/// intermediate witness column per lane: `w_j = (state_j + RC_j)³` (a degree-3
/// constraint), and then `(state_j+RC_j)⁷ = w_j²·(state_j+RC_j)`, so the round
/// constraint `next = MDS·(w²·p)` is degree 3 too. This is the standard prover
/// trick — trade a higher LDE blow-up for more (cheap-to-commit) columns.
///
/// So the trace is `2·HASH_WIDTH` columns — the 8 state lanes followed by the 8
/// cube lanes — all committed under one batched tree (16 → 1). It evolves exactly
/// the same state as [`PoseidonRound`] (the tests cross-check the two), but proves
/// in a `4×`-smaller LDE domain. `max_constraint_degree = 3`, `degree_bonus = 1`.
pub struct PoseidonRoundLowDeg {
    base: PoseidonRound,
}

impl PoseidonRoundLowDeg {
    pub fn new(init: [F; HASH_WIDTH]) -> Self {
        Self {
            base: PoseidonRound::new(init),
        }
    }
    /// The cube lanes `w_j = (state_j + RC_j)³` for a state.
    fn cubes(&self, state: &[F]) -> Vec<F> {
        state
            .iter()
            .zip(&self.base.rc)
            .map(|(&s, &c)| {
                let p = s + c;
                p * p * p
            })
            .collect()
    }
    /// A full row: the state lanes followed by their cube lanes.
    fn row(&self, state: Vec<F>) -> Vec<F> {
        let mut r = self.cubes(&state);
        let mut out = state;
        out.append(&mut r);
        out
    }
}

impl Air for PoseidonRoundLowDeg {
    fn n_cols(&self) -> usize {
        2 * HASH_WIDTH // state lanes + cube lanes
    }
    fn n_transition(&self) -> usize {
        2 * HASH_WIDTH // HASH_WIDTH cube constraints + HASH_WIDTH round constraints
    }
    fn n_boundary_first(&self) -> usize {
        HASH_WIDTH // pin the initial state (the cubes follow from it)
    }
    fn max_constraint_degree(&self) -> usize {
        3
    }
    fn degree_bonus(&self) -> usize {
        1 // composition degree < 2N
    }
    fn initial_row(&self) -> Vec<F> {
        self.row(self.base.init.clone())
    }
    fn next_row(&self, local: &[F]) -> Vec<F> {
        self.row(self.base.round(&local[..HASH_WIDTH]))
    }
    fn eval_transition(&self, local: &[F], next: &[F], _beta: &[F], out: &mut Vec<F>) {
        out.clear();
        let (state, w) = local.split_at(HASH_WIDTH);
        // Cube lanes: w_j == (state_j + RC_j)³.
        for ((&s, &c), &wj) in state.iter().zip(&self.base.rc).zip(w) {
            let p = s + c;
            out.push(wj - p * p * p);
        }
        // Round: next_state_k == Σ_j MDS[k][j]·w_j²·(state_j+RC_j)  (= Σ M·p_j⁷).
        for (row, &nk) in self.base.mds.iter().zip(next) {
            let mut acc = nk;
            for ((&m, (&s, &c)), &wj) in row.iter().zip(state.iter().zip(&self.base.rc)).zip(w) {
                acc -= m * (wj * wj * (s + c));
            }
            out.push(acc);
        }
    }
    fn eval_boundary_first(&self, local: &[F], _beta: &[F], out: &mut Vec<F>) {
        out.clear();
        for (&l, &i) in local.iter().take(HASH_WIDTH).zip(&self.base.init) {
            out.push(l - i); // pin the initial state; the cubes follow by the constraint
        }
    }
}

// --- Sponge hash: a real multi-round permutation wrapped in a sponge ---------

/// Sponge state width.
const SP_W: usize = 4;
/// Sponge rate (lanes a message block is absorbed into / the digest is read from).
const SP_RATE: usize = 2;
/// Rounds in the permutation (reduced — this demonstrates the construction, not a
/// security level).
const SP_R: usize = 6;
/// Column of the first cube witness lane: states `st_0..st_R` occupy `SP_W·(R+1)`.
const SP_CUBE: usize = SP_W * (SP_R + 1);
/// Column of the message block: after the `SP_W·R` cube lanes.
const SP_MSG: usize = SP_CUBE + SP_W * SP_R;
/// Total columns.
const SP_COLS: usize = SP_MSG + SP_RATE;

/// A **sponge hash** built on a real multi-round permutation — the next realism
/// step past [`PoseidonRound`]: not one round but a full `SP_R`-round permutation
/// with a **distinct round-constant schedule** (not the uniform single round),
/// and the sponge construction (absorb / squeeze) wrapped around it. Each row is
/// one sponge step — absorb a message block into the rate lanes, then run the
/// permutation — so a `2^log_n`-row trace hashes a `2^log_n·SP_RATE`-element
/// message, streamed out of core.
///
/// The whole round trajectory lives in the (wide, `SP_COLS`-column) row so every
/// constraint stays degree 3 (the x⁷ S-box split with a cube witness lane, as in
/// [`PoseidonRoundLowDeg`]) and the blow-up is only `2²`. All `SP_COLS` columns
/// commit under one batched tree. The message is a counter
/// (`m_i[k] = i·SP_RATE + k + 1`), so the trace is a plain recurrence and the
/// default streaming generator applies.
///
/// Honest scope: reduced rounds, a Cauchy MDS, arbitrary fixed round constants —
/// a faithful sponge *construction*, not a standardized hash. The tests
/// cross-check the trace against an independent reference sponge (so the
/// permutation schedule and absorption are demonstrably correct) and the digest
/// is the final row's rate lanes.
pub struct Sponge {
    rc: Vec<Vec<F>>,  // SP_R × SP_W round constants
    mds: Vec<Vec<F>>, // SP_W × SP_W Cauchy MDS
    /// The claimed output digest (the `SP_RATE` squeezed lanes of the final row).
    /// When `Some`, a last-row boundary constraint pins the trace's output to it,
    /// so the proof certifies `Sponge(message) = digest` for this public digest —
    /// i.e. knowledge of a message hashing to it. `None` leaves the output free.
    digest: Option<Vec<F>>,
    /// When set, the message lanes are **preprocessed** (public) columns: their
    /// commitment is a public input the verifier pins (via [`preprocess`]), so the
    /// prover cannot substitute a different message. With the digest also pinned,
    /// the statement becomes the verifiable computation `Sponge(public msg) =
    /// digest`, not just knowledge of *a* preimage.
    public_message: bool,
}

impl Default for Sponge {
    fn default() -> Self {
        Self::new()
    }
}

impl Sponge {
    pub fn new() -> Self {
        let rc: Vec<Vec<F>> = (0..SP_R)
            .map(|r| {
                (0..SP_W)
                    .map(|j| F::from_canonical_u64(0x1000_0003 * ((r * SP_W + j) as u64 + 1) + 7))
                    .collect()
            })
            .collect();
        let mds: Vec<Vec<F>> = (0..SP_W)
            .map(|i| {
                (0..SP_W)
                    .map(|j| F::from_canonical_u64((i + SP_W + j) as u64).inverse())
                    .collect()
            })
            .collect();
        Self {
            rc,
            mds,
            digest: None,
            public_message: false,
        }
    }

    /// The sponge with its output **pinned** to the digest of a `2^log_n`-block
    /// message — the prover side: it computes the real digest and pins it, so the
    /// proof states `Sponge(message) = digest` (knowledge of a preimage).
    pub fn pinned(log_n: usize) -> Self {
        let base = Self::new();
        let digest = base.hash(log_n);
        Self {
            digest: Some(digest),
            ..base
        }
    }

    /// The full **verifiable computation**: the digest is pinned *and* the message
    /// is a public (preprocessed) input, so the proof states `Sponge(public msg) =
    /// digest` and the verifier needs the message commitment ([`preprocess`]).
    pub fn verifiable(log_n: usize) -> Self {
        Self {
            public_message: true,
            ..Self::pinned(log_n)
        }
    }

    /// The sponge with its output pinned to a **caller-supplied** claimed digest —
    /// the verifier side (and the way to test that a wrong claim is rejected).
    pub fn with_digest(digest: Vec<F>) -> Self {
        Self {
            digest: Some(digest),
            ..Self::new()
        }
    }

    /// The digest of the `2^log_n`-block counter message: run the sponge (absorb
    /// each block, permute) and return the `SP_RATE` squeezed lanes. Reference
    /// evaluation — the trace's final output must equal this (a test checks it).
    #[allow(clippy::needless_range_loop)]
    pub fn hash(&self, log_n: usize) -> Vec<F> {
        let n = 1usize << log_n;
        let mut state = vec![F::ZERO; SP_W];
        for i in 0..n {
            for k in 0..SP_RATE {
                state[k] += F::from_canonical_u64((i * SP_RATE + k) as u64 + 1);
                // absorb
            }
            for r in 0..SP_R {
                let p: Vec<F> = (0..SP_W).map(|j| state[j] + self.rc[r][j]).collect();
                let sbox: Vec<F> = p
                    .iter()
                    .map(|&pj| pj * pj * pj * pj * pj * pj * pj)
                    .collect(); // p⁷
                state = (0..SP_W)
                    .map(|k| (0..SP_W).fold(F::ZERO, |a, j| a + self.mds[k][j] * sbox[j]))
                    .collect();
            }
        }
        state[..SP_RATE].to_vec()
    }

    /// One full row from a round-0 input state and the message block it absorbed:
    /// `[st_0 .. st_R, cube_1 .. cube_R, msg]`, running the `SP_R`-round
    /// permutation and recording every intermediate state and cube.
    #[allow(clippy::needless_range_loop)]
    fn build_row(&self, st0: &[F], msg: &[F]) -> Vec<F> {
        let mut row = vec![F::ZERO; SP_COLS];
        row[0..SP_W].copy_from_slice(st0);
        let mut cur = st0.to_vec();
        for r in 1..=SP_R {
            let p: Vec<F> = (0..SP_W).map(|j| cur[j] + self.rc[r - 1][j]).collect();
            let cube: Vec<F> = p.iter().map(|&pj| pj * pj * pj).collect();
            let sbox: Vec<F> = (0..SP_W).map(|j| cube[j] * cube[j] * p[j]).collect(); // p⁷
            let next: Vec<F> = (0..SP_W)
                .map(|k| (0..SP_W).fold(F::ZERO, |a, j| a + self.mds[k][j] * sbox[j]))
                .collect();
            row[SP_W * r..SP_W * r + SP_W].copy_from_slice(&next);
            row[SP_CUBE + SP_W * (r - 1)..SP_CUBE + SP_W * (r - 1) + SP_W].copy_from_slice(&cube);
            cur = next;
        }
        row[SP_MSG..SP_MSG + SP_RATE].copy_from_slice(msg);
        row
    }
}

impl Air for Sponge {
    fn n_cols(&self) -> usize {
        SP_COLS
    }
    fn n_transition(&self) -> usize {
        SP_W // the between-row absorption (sponge chaining)
    }
    fn n_transition_cyclic(&self) -> usize {
        2 * SP_W * SP_R // per round: SP_W cube constraints + SP_W round-output constraints
    }
    fn n_boundary_first(&self) -> usize {
        SP_W // row 0's input = absorb(IV=0, m_0)
    }
    fn n_boundary_last(&self) -> usize {
        if self.digest.is_some() {
            SP_RATE
        } else {
            0
        } // pin the squeezed digest
    }
    fn preprocessed_indices(&self) -> Vec<usize> {
        if self.public_message {
            (SP_MSG..SP_MSG + SP_RATE).collect() // the message lanes are public
        } else {
            Vec::new()
        }
    }
    fn max_constraint_degree(&self) -> usize {
        3
    }
    fn degree_bonus(&self) -> usize {
        1
    }
    fn initial_row(&self) -> Vec<F> {
        let msg: Vec<F> = (0..SP_RATE)
            .map(|k| F::from_canonical_u64(k as u64 + 1))
            .collect();
        let mut st0 = vec![F::ZERO; SP_W];
        st0[..SP_RATE].copy_from_slice(&msg); // absorb m_0 into the zero IV
        self.build_row(&st0, &msg)
    }
    fn next_row(&self, local: &[F]) -> Vec<F> {
        let prev_out = &local[SP_W * SP_R..SP_W * SP_R + SP_W]; // st_R of this row
        let rate = F::from_canonical_u64(SP_RATE as u64);
        let msg: Vec<F> = (0..SP_RATE).map(|k| local[SP_MSG + k] + rate).collect(); // counter += RATE
        let mut st0 = prev_out.to_vec();
        for k in 0..SP_RATE {
            st0[k] += msg[k]; // absorb the next block into the rate lanes
        }
        self.build_row(&st0, &msg)
    }
    #[allow(clippy::needless_range_loop)]
    fn eval_transition_cyclic(&self, local: &[F], _next: &[F], _beta: &[F], out: &mut Vec<F>) {
        // Within-row: each round maps st_{r-1} to st_r. Holds on every row.
        out.clear();
        for r in 1..=SP_R {
            let stp = &local[SP_W * (r - 1)..SP_W * (r - 1) + SP_W]; // st_{r-1}
            let stc = &local[SP_W * r..SP_W * r + SP_W]; // st_r
            let cb = &local[SP_CUBE + SP_W * (r - 1)..SP_CUBE + SP_W * (r - 1) + SP_W]; // cube_r
            for j in 0..SP_W {
                let p = stp[j] + self.rc[r - 1][j];
                out.push(cb[j] - p * p * p); // cube_r[j] == (st_{r-1}[j] + RC)³
            }
            for k in 0..SP_W {
                let mut acc = stc[k];
                for j in 0..SP_W {
                    let p = stp[j] + self.rc[r - 1][j];
                    acc -= self.mds[k][j] * (cb[j] * cb[j] * p); // Σ MDS·(cube²·p) = Σ MDS·p⁷
                }
                out.push(acc);
            }
        }
    }
    #[allow(clippy::needless_range_loop)]
    fn eval_transition(&self, local: &[F], next: &[F], _beta: &[F], out: &mut Vec<F>) {
        // Between rows: next input == this output with the next block absorbed.
        out.clear();
        let prev_out = &local[SP_W * SP_R..SP_W * SP_R + SP_W];
        for k in 0..SP_W {
            let absorb = if k < SP_RATE {
                next[SP_MSG + k]
            } else {
                F::ZERO
            };
            out.push(next[k] - prev_out[k] - absorb);
        }
    }
    #[allow(clippy::needless_range_loop)]
    fn eval_boundary_first(&self, local: &[F], _beta: &[F], out: &mut Vec<F>) {
        // Row 0: state == absorb(zero IV, m_0).
        out.clear();
        for k in 0..SP_W {
            let absorb = if k < SP_RATE {
                local[SP_MSG + k]
            } else {
                F::ZERO
            };
            out.push(local[k] - absorb);
        }
    }
    fn eval_boundary_last(&self, local: &[F], _beta: &[F], out: &mut Vec<F>) {
        // Last row: the squeezed output (st_R rate lanes) == the claimed digest.
        out.clear();
        if let Some(digest) = &self.digest {
            let out_state = &local[SP_W * SP_R..SP_W * SP_R + SP_W];
            for (&o, &d) in out_state.iter().take(SP_RATE).zip(digest) {
                out.push(o - d);
            }
        }
    }
}

/// A permutation (multiset-equality) argument — the classic STARK building block
/// for memory consistency, copy constraints, and lookups. Two main columns `a`,
/// `b` are permutations of one another; an auxiliary running-product column `z`
/// and a grand-product constraint prove `∏(a_i+γ) = ∏(b_i+γ)`, which (for random
/// `γ`) certifies the multisets are equal.
///
/// Here `a_i = i` and `b_i = (i + rotate) mod N`: a genuine permutation (both are
/// `{0,…,N−1}`). Set `tamper` to break it — `b` then has a duplicate and no `z`
/// closes the product, so the proof must fail to verify.
pub struct PermutationCheck {
    pub rotate: usize,
    pub tamper: bool,
}

impl Air for PermutationCheck {
    fn n_cols(&self) -> usize {
        2 // a, b
    }
    fn n_aux(&self) -> usize {
        1 // z, the running product
    }
    fn n_perm_challenges(&self) -> usize {
        1 // γ
    }
    fn n_transition(&self) -> usize {
        0
    }
    fn n_transition_cyclic(&self) -> usize {
        1 // the grand-product step, holding on every row (so z closes)
    }
    fn n_boundary_first(&self) -> usize {
        1 // z_0 = 1
    }
    fn max_constraint_degree(&self) -> usize {
        2
    }
    fn generate_main(&self, log_n: usize) -> Vec<Vec<F>> {
        let n = 1usize << log_n;
        let a: Vec<F> = (0..n).map(|i| F::from_canonical_u64(i as u64)).collect();
        let b: Vec<F> = (0..n)
            .map(|i| {
                let mut v = (i + self.rotate) % n;
                if self.tamper && i == 0 {
                    v = (1 + self.rotate) % n; // duplicate a value → not a permutation
                }
                F::from_canonical_u64(v as u64)
            })
            .collect();
        vec![a, b]
    }
    fn gen_aux(&self, main: &[Vec<F>], beta: &[F]) -> Vec<Vec<F>> {
        let (a, b) = (&main[0], &main[1]);
        let g = beta[0];
        let mut z = Vec::with_capacity(a.len());
        let mut acc = F::ONE;
        for i in 0..a.len() {
            z.push(acc); // z_i = ∏_{j<i} (a_j+γ)/(b_j+γ), z_0 = 1
            acc *= (a[i] + g) * (b[i] + g).inverse();
        }
        vec![z]
    }
    fn generate_main_to_disk(&self, dir: &Path, log_n: usize) -> io::Result<Vec<PathBuf>> {
        let n = 1usize << log_n;
        let pa = tmp_path(dir, "cola");
        let pb = tmp_path(dir, "colb");
        let fa = create(&pa, (n * 8) as u64)?;
        let fb = create(&pb, (n * 8) as u64)?;
        let cz = (1usize << 16).min(n);
        let (mut ba, mut bb) = (vec![0u8; cz * 8], vec![0u8; cz * 8]);
        let mut wa = Flusher::new(&fa);
        let mut wb = Flusher::new(&fb);
        let mut w = 0;
        while w < n {
            let c = cz.min(n - w);
            for t in 0..c {
                let i = w + t;
                let av = F::from_canonical_u64(i as u64);
                let mut bi = (i + self.rotate) % n;
                if self.tamper && i == 0 {
                    bi = (1 + self.rotate) % n;
                }
                let bv = F::from_canonical_u64(bi as u64);
                ba[t * 8..t * 8 + 8].copy_from_slice(&av.to_canonical_u64().to_le_bytes());
                bb[t * 8..t * 8 + 8].copy_from_slice(&bv.to_canonical_u64().to_le_bytes());
            }
            fa.write_all_at(&ba[..c * 8], (w * 8) as u64)?;
            fb.write_all_at(&bb[..c * 8], (w * 8) as u64)?;
            wa.wrote((c * 8) as u64);
            wb.wrote((c * 8) as u64);
            w += c;
        }
        Ok(vec![pa, pb])
    }
    fn gen_aux_to_disk(
        &self,
        dir: &Path,
        main: &[PathBuf],
        beta: &[F],
        log_n: usize,
    ) -> io::Result<Vec<PathBuf>> {
        let n = 1usize << log_n;
        let g = beta[0];
        let fa = File::open(&main[0])?;
        let fb = File::open(&main[1])?;
        let cz = (1usize << 16).min(n);
        let ra = SeqReader::new(&fa, n, cz);
        let rb = SeqReader::new(&fb, n, cz);
        let pz = tmp_path(dir, "colz");
        let fz = create(&pz, (n * 8) as u64)?;
        let mut bz = vec![0u8; cz * 8];
        let mut wz = Flusher::new(&fz);
        let mut acc = F::ONE; // z_0 = 1, running product
        let mut w = 0;
        while w < n {
            let c = cz.min(n - w);
            for t in 0..c {
                let i = w + t;
                bz[t * 8..t * 8 + 8].copy_from_slice(&acc.to_canonical_u64().to_le_bytes());
                acc *= (ra.get(i) + g) * (rb.get(i) + g).inverse();
            }
            fz.write_all_at(&bz[..c * 8], (w * 8) as u64)?;
            wz.wrote((c * 8) as u64);
            w += c;
        }
        Ok(vec![pz])
    }
    fn eval_transition_cyclic(&self, local: &[F], next: &[F], beta: &[F], out: &mut Vec<F>) {
        // columns: 0=a, 1=b, 2=z.  z_{i+1}(b_i+γ) − z_i(a_i+γ) = 0 on every row.
        // At the last row `next` is row 0 (z_0 = 1), which forces the product to
        // close: z_{N-1}(a_{N-1}+γ) = b_{N-1}+γ ⇒ ∏(a+γ) = ∏(b+γ).
        let g = beta[0];
        out.clear();
        out.push(next[2] * (local[1] + g) - local[2] * (local[0] + g));
    }
    fn eval_transition(&self, _local: &[F], _next: &[F], _beta: &[F], out: &mut Vec<F>) {
        out.clear(); // no non-cyclic transition constraints
    }
    fn eval_boundary_first(&self, local: &[F], _beta: &[F], out: &mut Vec<F>) {
        out.clear();
        out.push(local[2] - F::ONE); // z_0 = 1
    }
}

/// A **lookup** argument (LogUp / logarithmic-derivative style) — proves every
/// value of a witness column `f` is drawn from a table column `t`, with declared
/// multiplicities `m`. The identity is `Σ 1/(f_i+γ) = Σ m_j/(t_j+γ)`, checked by
/// a running-sum auxiliary column `s` that closes (cyclically) to 0. This is the
/// argument behind range checks and table-driven gates.
///
/// Here `t_i = i`, `f_i = i mod (N/2)` (so `f` reuses the lower half of the
/// table, each entry twice), and `m_j` records those counts. `tamper` points `f`
/// at a table entry whose multiplicity is not accounted, breaking the sum.
///
/// The constraint is degree 3, so the composition degree bound is `2N`
/// (`degree_bonus = 1`). Soundness note: because `m` is committed *before* the
/// challenge `γ`, the identity at a random `γ` pins each `m_j` to the true count
/// (residue matching) and a value of `f` outside `t` leaves an unmatched pole —
/// so no separate range-check on `m` is needed (see the tests, which reject both
/// a tampered `f` and a tampered `m`). The genuine scope limit is that the table
/// `t` is prover-committed here; a production lookup pins `t` to a public or
/// preprocessed table so the prover cannot choose a convenient one.
#[derive(Default)]
pub struct LookupCheck {
    pub tamper: bool,
    /// Commit a different (but internally consistent) table than the public one,
    /// to test that the preprocessed table is pinned.
    pub tamper_table: bool,
}

impl LookupCheck {
    fn columns(&self, n: usize) -> (Vec<F>, Vec<F>, Vec<F>) {
        let h = n / 2; // f uses table entries 0..h, each n/h = 2 times
        let mult = (n / h) as u64;
        // tamper_table shifts BOTH t and f by n: the lookup stays internally valid
        // (f ⊆ t), but the table differs from the public one and is rejected.
        let off = if self.tamper_table { n as u64 } else { 0 };
        let f: Vec<F> = (0..n)
            .map(|i| {
                let v = if self.tamper && i == 0 { h } else { i % h };
                F::from_canonical_u64(v as u64 + off)
            })
            .collect();
        let t: Vec<F> = (0..n)
            .map(|i| F::from_canonical_u64(i as u64 + off))
            .collect();
        let m: Vec<F> = (0..n)
            .map(|i| {
                if i < h {
                    F::from_canonical_u64(mult)
                } else {
                    F::ZERO
                }
            })
            .collect();
        (f, t, m)
    }
}

impl Air for LookupCheck {
    fn n_cols(&self) -> usize {
        3 // f, t, m
    }
    fn n_aux(&self) -> usize {
        1 // s, the running logarithmic-derivative sum
    }
    fn n_perm_challenges(&self) -> usize {
        1 // γ
    }
    fn n_transition(&self) -> usize {
        0
    }
    fn n_transition_cyclic(&self) -> usize {
        1
    }
    fn n_boundary_first(&self) -> usize {
        1 // s_0 = 0
    }
    fn max_constraint_degree(&self) -> usize {
        3 // (s_{i+1}−s_i)·(f+γ)·(t+γ)
    }
    fn degree_bonus(&self) -> usize {
        1 // composition degree < 2N
    }
    fn preprocessed_indices(&self) -> Vec<usize> {
        vec![1] // the table column t is fixed/public
    }
    fn generate_main(&self, log_n: usize) -> Vec<Vec<F>> {
        let (f, t, m) = self.columns(1usize << log_n);
        vec![f, t, m]
    }
    fn gen_aux(&self, main: &[Vec<F>], beta: &[F]) -> Vec<Vec<F>> {
        let (f, t, m) = (&main[0], &main[1], &main[2]);
        let g = beta[0];
        let mut s = Vec::with_capacity(f.len());
        let mut acc = F::ZERO; // s_0 = 0
        for i in 0..f.len() {
            s.push(acc);
            acc += (f[i] + g).inverse() - m[i] * (t[i] + g).inverse();
        }
        vec![s]
    }
    fn eval_transition_cyclic(&self, local: &[F], next: &[F], beta: &[F], out: &mut Vec<F>) {
        // columns 0=f, 1=t, 2=m, 3=s.
        // (s_{i+1}−s_i)(f_i+γ)(t_i+γ) − (t_i+γ) + m_i(f_i+γ) = 0 on every row,
        // so s closes to 0 ⟺ Σ 1/(f+γ) = Σ m/(t+γ).
        let g = beta[0];
        let fg = local[0] + g;
        let tg = local[1] + g;
        out.clear();
        out.push((next[3] - local[3]) * fg * tg - tg + local[2] * fg);
    }
    fn eval_transition(&self, _local: &[F], _next: &[F], _beta: &[F], out: &mut Vec<F>) {
        out.clear();
    }
    fn eval_boundary_first(&self, local: &[F], _beta: &[F], out: &mut Vec<F>) {
        out.clear();
        out.push(local[3]); // s_0 = 0
    }
    fn generate_main_to_disk(&self, dir: &Path, log_n: usize) -> io::Result<Vec<PathBuf>> {
        let (f, t, m) = self.columns(1usize << log_n);
        let cols = [("colf", f), ("colt", t), ("colm", m)];
        let mut paths = Vec::with_capacity(3);
        for (tag, col) in cols {
            let p = tmp_path(dir, tag);
            let file = create(&p, (col.len() * 8) as u64)?;
            let mut buf = vec![0u8; col.len() * 8];
            elems_to_le(&col, &mut buf);
            file.write_all_at(&buf, 0)?;
            let _ = file.sync_data();
            paths.push(p);
        }
        Ok(paths)
    }
    fn gen_aux_to_disk(
        &self,
        dir: &Path,
        main: &[PathBuf],
        beta: &[F],
        log_n: usize,
    ) -> io::Result<Vec<PathBuf>> {
        let n = 1usize << log_n;
        let g = beta[0];
        let (ff, tf, mf) = (
            File::open(&main[0])?,
            File::open(&main[1])?,
            File::open(&main[2])?,
        );
        let cz = (1usize << 16).min(n);
        let (rf, rt, rm) = (
            SeqReader::new(&ff, n, cz),
            SeqReader::new(&tf, n, cz),
            SeqReader::new(&mf, n, cz),
        );
        let ps = tmp_path(dir, "cols");
        let fs = create(&ps, (n * 8) as u64)?;
        let mut bs = vec![0u8; cz * 8];
        let mut ws = Flusher::new(&fs);
        let mut acc = F::ZERO;
        let mut w = 0;
        while w < n {
            let c = cz.min(n - w);
            for t in 0..c {
                let i = w + t;
                bs[t * 8..t * 8 + 8].copy_from_slice(&acc.to_canonical_u64().to_le_bytes());
                acc += (rf.get(i) + g).inverse() - rm.get(i) * (rt.get(i) + g).inverse();
            }
            fs.write_all_at(&bs[..c * 8], (w * 8) as u64)?;
            ws.wrote((c * 8) as u64);
            w += c;
        }
        Ok(vec![ps])
    }
}

/// A **combined** circuit: a real transition constraint *and* a lookup in one
/// AIR — the shape of an actual ZK circuit. A column `a` increments
/// (`a_{i+1} = a_i + 1`, `a_0 = 0`) and every value `a_i` is range-checked to lie
/// in the table `t = {0,…,N−1}` by a LogUp argument (multiplicities `m`, running
/// sum `s`). It exercises a degree-1 transition and a degree-3 lookup constraint
/// together, with the lookup's witness being the trace column itself.
pub struct RangeStep {
    pub tamper: bool,
}

impl Air for RangeStep {
    fn n_cols(&self) -> usize {
        3 // a (value), t (table), m (multiplicities)
    }
    fn n_aux(&self) -> usize {
        1 // s (lookup running sum)
    }
    fn n_perm_challenges(&self) -> usize {
        1 // γ
    }
    fn n_transition(&self) -> usize {
        1 // a_{i+1} = a_i + 1
    }
    fn n_transition_cyclic(&self) -> usize {
        1 // the lookup
    }
    fn n_boundary_first(&self) -> usize {
        2 // a_0 = 0, s_0 = 0
    }
    fn max_constraint_degree(&self) -> usize {
        3
    }
    fn degree_bonus(&self) -> usize {
        1
    }
    fn preprocessed_indices(&self) -> Vec<usize> {
        vec![1] // the range table t is fixed/public
    }
    fn generate_main(&self, log_n: usize) -> Vec<Vec<F>> {
        let n = 1usize << log_n;
        let a: Vec<F> = (0..n)
            .map(|i| {
                // tamper breaks the increment at one row (and is caught).
                let v = if self.tamper && i == 5 { i + 1 } else { i };
                F::from_canonical_u64(v as u64)
            })
            .collect();
        let t: Vec<F> = (0..n).map(|i| F::from_canonical_u64(i as u64)).collect();
        let m: Vec<F> = vec![F::ONE; n]; // a uses each table entry once (a_i = i)
        vec![a, t, m]
    }
    fn gen_aux(&self, main: &[Vec<F>], beta: &[F]) -> Vec<Vec<F>> {
        let (a, t, m) = (&main[0], &main[1], &main[2]);
        let g = beta[0];
        let mut s = Vec::with_capacity(a.len());
        let mut acc = F::ZERO;
        for i in 0..a.len() {
            s.push(acc);
            acc += (a[i] + g).inverse() - m[i] * (t[i] + g).inverse();
        }
        vec![s]
    }
    fn eval_transition(&self, local: &[F], next: &[F], _beta: &[F], out: &mut Vec<F>) {
        out.clear();
        out.push(next[0] - local[0] - F::ONE); // a_{i+1} = a_i + 1
    }
    fn eval_transition_cyclic(&self, local: &[F], next: &[F], beta: &[F], out: &mut Vec<F>) {
        // lookup of column a in table t (cols 0=a, 1=t, 2=m, 3=s).
        let g = beta[0];
        let ag = local[0] + g;
        let tg = local[1] + g;
        out.clear();
        out.push((next[3] - local[3]) * ag * tg - tg + local[2] * ag);
    }
    fn eval_boundary_first(&self, local: &[F], _beta: &[F], out: &mut Vec<F>) {
        out.clear();
        out.push(local[0]); // a_0 = 0
        out.push(local[3]); // s_0 = 0
    }
    fn generate_main_to_disk(&self, dir: &Path, log_n: usize) -> io::Result<Vec<PathBuf>> {
        let cols = self.generate_main(log_n);
        let tags = ["cola", "colt", "colm"];
        let mut paths = Vec::with_capacity(3);
        for (tag, col) in tags.iter().zip(&cols) {
            let p = tmp_path(dir, tag);
            let file = create(&p, (col.len() * 8) as u64)?;
            let mut buf = vec![0u8; col.len() * 8];
            elems_to_le(col, &mut buf);
            file.write_all_at(&buf, 0)?;
            let _ = file.sync_data();
            paths.push(p);
        }
        Ok(paths)
    }
    fn gen_aux_to_disk(
        &self,
        dir: &Path,
        main: &[PathBuf],
        beta: &[F],
        log_n: usize,
    ) -> io::Result<Vec<PathBuf>> {
        let n = 1usize << log_n;
        let g = beta[0];
        let (af, tf, mf) = (
            File::open(&main[0])?,
            File::open(&main[1])?,
            File::open(&main[2])?,
        );
        let cz = (1usize << 16).min(n);
        let (ra, rt, rm) = (
            SeqReader::new(&af, n, cz),
            SeqReader::new(&tf, n, cz),
            SeqReader::new(&mf, n, cz),
        );
        let ps = tmp_path(dir, "cols");
        let fs = create(&ps, (n * 8) as u64)?;
        let mut bs = vec![0u8; cz * 8];
        let mut ws = Flusher::new(&fs);
        let mut acc = F::ZERO;
        let mut w = 0;
        while w < n {
            let c = cz.min(n - w);
            for t in 0..c {
                let i = w + t;
                bs[t * 8..t * 8 + 8].copy_from_slice(&acc.to_canonical_u64().to_le_bytes());
                acc += (ra.get(i) + g).inverse() - rm.get(i) * (rt.get(i) + g).inverse();
            }
            fs.write_all_at(&bs[..c * 8], (w * 8) as u64)?;
            ws.wrote((c * 8) as u64);
            w += c;
        }
        Ok(vec![ps])
    }
}

/// Pack field elements into a little-endian byte buffer.
fn elems_to_le(v: &[F], out: &mut [u8]) {
    for (e, chunk) in v.iter().zip(out.chunks_exact_mut(8)) {
        chunk.copy_from_slice(&e.to_canonical_u64().to_le_bytes());
    }
}

/// Generate an AIR's main trace columns in core.
pub fn generate_columns(air: &dyn Air, log_n: usize) -> Vec<Vec<F>> {
    air.generate_main(log_n)
}

// ---------------------------------------------------------------------------
// Composition (the constraint polynomial)
// ---------------------------------------------------------------------------

/// The composition value at a domain point `d`, given the trace evaluations at
/// `d` (`local`) and at the next row `g·d` (`next`). Applied by the prover across
/// the whole domain to build `H`, and by the verifier once at the out-of-domain
/// `z`. `scratch` is a reusable buffer for the transition values.
#[allow(clippy::too_many_arguments)] // the AIR's natural inputs; a struct would only obscure it
fn composition_at(
    air: &dyn Air,
    local: &[F],
    next: &[F],
    d: F,
    n: u64,
    g_last: F,
    alpha: &[F],
    perm: &[F],
    scratch: &mut Vec<F>,
) -> F {
    let z_h = d.exp_u64(n) - F::ONE; // dᴺ − 1, vanishes on H
    let z_trans = z_h / (d - g_last); // vanishes on H∖{last}
    let z_first = d - F::ONE; // vanishes at the first row (g^0 = 1)
    let z_last = d - g_last; // vanishes at the last row (g^{N-1})

    let mut acc = F::ZERO;
    let mut a = 0;
    air.eval_transition(local, next, perm, scratch);
    for &c in scratch.iter() {
        acc += alpha[a] * c / z_trans;
        a += 1;
    }
    air.eval_transition_cyclic(local, next, perm, scratch);
    for &c in scratch.iter() {
        acc += alpha[a] * c / z_h; // vanishes on every row (grand-product close)
        a += 1;
    }
    air.eval_boundary_first(local, perm, scratch);
    for &c in scratch.iter() {
        acc += alpha[a] * c / z_first;
        a += 1;
    }
    air.eval_boundary_last(local, perm, scratch);
    for &c in scratch.iter() {
        acc += alpha[a] * c / z_last;
        a += 1;
    }
    acc
}

/// Number of constraint-combination challenges `α`: one per constraint.
fn n_alpha(air: &dyn Air) -> usize {
    air.n_transition() + air.n_transition_cyclic() + air.n_boundary_first() + air.n_boundary_last()
}

/// The **batched commitment groups**: each group is a set of column indices (into
/// the full column array — main `0..n_cols`, then aux) committed under a *single*
/// Merkle tree, whose leaf at row `j` is the Poseidon hash of the group's columns
/// at that row. Committing `g` columns this way costs one tree's Poseidon work
/// instead of `g`, which is the prover's measured bottleneck.
///
/// Order (and so transcript-absorption order): the preprocessed columns first as
/// group 0 (pinned to the public root by [`verify`]), then the remaining main
/// columns, then the aux columns. The returned `n_main_groups` is how many groups
/// are committed in phase 1 (bound before the permutation challenge); the rest are
/// the aux groups committed in phase 2. Prover and verifier both call this, so the
/// grouping cannot diverge between them.
fn commitment_groups(air: &dyn Air) -> (Vec<Vec<usize>>, usize) {
    let n_main = air.n_cols();
    let pre = air.preprocessed_indices();
    let mut groups: Vec<Vec<usize>> = Vec::new();
    if !pre.is_empty() {
        groups.push(pre.clone());
    }
    let witness: Vec<usize> = (0..n_main).filter(|i| !pre.contains(i)).collect();
    if !witness.is_empty() {
        groups.push(witness);
    }
    let n_main_groups = groups.len();
    let aux: Vec<usize> = (n_main..n_main + air.n_aux()).collect();
    if !aux.is_empty() {
        groups.push(aux);
    }
    (groups, n_main_groups)
}

/// The composition codeword `H` over the coset domain `D` of size `dn`, from the
/// trace LDEs `e[i]`. The next-row value `Pᵢ(g·d_j)` is `e[i][(j+β) mod dn]`,
/// since `g = ω_D^β` so `g·d_j = d_{j+β}`.
#[allow(clippy::too_many_arguments)]
fn composition_codeword(
    air: &dyn Air,
    e: &[Vec<F>],
    dn: usize,
    beta: usize,
    shift: F,
    omega_d: F,
    n: u64,
    g_last: F,
    alpha: &[F],
    perm: &[F],
) -> Vec<F> {
    let w = e.len(); // all columns (main then aux)
    let mut out = Vec::with_capacity(dn);
    let mut scratch = Vec::new();
    let (mut local, mut next) = (vec![F::ZERO; w], vec![F::ZERO; w]);
    let mut d = shift;
    for j in 0..dn {
        let jn = (j + beta) & (dn - 1);
        for i in 0..w {
            local[i] = e[i][j];
            next[i] = e[i][jn];
        }
        out.push(composition_at(
            air,
            &local,
            &next,
            d,
            n,
            g_last,
            alpha,
            perm,
            &mut scratch,
        ));
        d *= omega_d;
    }
    out
}

/// Reference: the composition's coefficients (degree `< N` for a valid trace).
/// `cols` is the full column set (main then aux); `perm` the permutation
/// challenges.
pub fn composition_coeffs(
    air: &dyn Air,
    cols: &[Vec<F>],
    alpha: &[F],
    perm: &[F],
    log_blowup: usize,
) -> Vec<F> {
    let log_n = cols[0].len().trailing_zeros() as usize;
    let n = 1usize << log_n;
    let dn = 1usize << (log_n + log_blowup);
    let beta = 1usize << log_blowup;
    let shift = F::from_canonical_u64(SHIFT);
    let omega_d = F::primitive_root_of_unity(log_n + log_blowup);
    let g_last = F::primitive_root_of_unity(log_n).inverse();
    let e: Vec<Vec<F>> = cols.iter().map(|c| coset_eval_vals(c, shift, dn)).collect();
    let codeword = composition_codeword(
        air, &e, dn, beta, shift, omega_d, n as u64, g_last, alpha, perm,
    );
    PolynomialValues::new(codeword).coset_ifft(shift).coeffs
}

/// Interpolate a column (evaluations over `H`) and evaluate it over the coset `D`.
fn coset_eval_vals(col: &[F], shift: F, dn: usize) -> Vec<F> {
    let p = PolynomialValues::new(col.to_vec()).ifft();
    coset_eval(&p, shift, dn)
}

fn coset_eval(p: &PolynomialCoeffs<F>, shift: F, dn: usize) -> Vec<F> {
    let mut coeffs = p.coeffs.clone();
    coeffs.resize(dn, F::ZERO);
    PolynomialCoeffs::new(coeffs).coset_fft(shift).values
}

/// Horner evaluation of a coefficient polynomial at `x`.
fn eval_at(coeffs: &[F], x: F) -> F {
    let mut acc = F::ZERO;
    for &c in coeffs.iter().rev() {
        acc = acc * x + c;
    }
    acc
}

// ---------------------------------------------------------------------------
// Fiat–Shamir transcript (Poseidon)
// ---------------------------------------------------------------------------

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
    fn absorb_elem(&mut self, x: F) {
        self.state = PoseidonHash::two_to_one(self.state, PoseidonHash::hash_no_pad(&[x]));
    }
    fn challenge(&mut self) -> F {
        let c = self.state.elements[0];
        self.state = PoseidonHash::hash_no_pad(&self.state.elements);
        c
    }
    fn challenges(&mut self, k: usize) -> Vec<F> {
        (0..k).map(|_| self.challenge()).collect()
    }
}

// ---------------------------------------------------------------------------
// In-core Merkle tree with authentication paths (the reference commitment)
// ---------------------------------------------------------------------------

struct Merkle {
    layers: Vec<Vec<HashOut<F>>>,
}

impl Merkle {
    fn commit(codeword: &[F]) -> Self {
        Self::from_leaves(
            codeword
                .iter()
                .map(|&x| PoseidonHash::hash_no_pad(&[x]))
                .collect(),
        )
    }
    /// Commit several columns under one tree: leaf `j` is the Poseidon hash of
    /// the columns' values at row `j` (a **batched** commitment). With one column
    /// this equals [`Merkle::commit`] (`hash_no_pad([x])`).
    fn commit_batched(cols: &[&[F]]) -> Self {
        let m = cols[0].len();
        let mut row = Vec::with_capacity(cols.len());
        let leaves = (0..m)
            .map(|j| {
                row.clear();
                row.extend(cols.iter().map(|c| c[j]));
                PoseidonHash::hash_no_pad(&row)
            })
            .collect();
        Self::from_leaves(leaves)
    }
    fn from_leaves(mut level: Vec<HashOut<F>>) -> Self {
        let mut layers = vec![level.clone()];
        while level.len() > 1 {
            level = level
                .chunks_exact(2)
                .map(|p| PoseidonHash::two_to_one(p[0], p[1]))
                .collect();
            layers.push(level.clone());
        }
        Self { layers }
    }
    fn root(&self) -> HashOut<F> {
        self.layers.last().unwrap()[0]
    }
    fn open(&self, mut i: usize) -> Vec<HashOut<F>> {
        let mut path = Vec::with_capacity(self.layers.len() - 1);
        for level in &self.layers[..self.layers.len() - 1] {
            path.push(level[i ^ 1]);
            i >>= 1;
        }
        path
    }
}

// ---------------------------------------------------------------------------
// The proof
// ---------------------------------------------------------------------------

/// Out-of-domain evaluations the prover sends and the verifier checks.
#[derive(Clone, PartialEq, Eq)]
pub struct Ood {
    pub t_z: Vec<F>,  // Pᵢ(z)
    pub t_gz: Vec<F>, // Pᵢ(g·z)
    pub hz: F,        // H(z)
}

/// Per-query openings of the trace and composition commitments at a FRI position.
/// `t` holds every column's value at the position (column order); `group_paths`
/// is one authentication path per batched commitment group (see
/// [`commitment_groups`]) — the verifier rehashes the group's `t` values into a
/// leaf and checks the path.
#[derive(Clone, PartialEq, Eq)]
pub struct DeepOpen {
    pub t: Vec<F>,
    pub group_paths: Vec<Vec<HashOut<F>>>,
    pub h: F,
    pub h_path: Vec<HashOut<F>>,
}

/// A DEEP-FRI STARK proof.
#[derive(Clone, PartialEq, Eq)]
pub struct StarkProof {
    pub log_n: usize,
    pub log_blowup: usize,
    pub num_queries: usize,
    pub group_roots: Vec<HashOut<F>>, // one per batched commitment group
    pub root_h: HashOut<F>,
    pub ood: Ood,
    pub fri: FriProof,
    pub opens: Vec<DeepOpen>,
}

// ---------------------------------------------------------------------------
// In-core prover
// ---------------------------------------------------------------------------

/// Prove `air`'s statement over a `2^log_n`-row trace, in core. `dir` is fast
/// storage for the FRI's streaming files.
pub fn prove(
    air: &dyn Air,
    dir: &Path,
    log_n: usize,
    log_blowup: usize,
    final_log: usize,
    num_queries: usize,
    chunk: usize,
) -> io::Result<StarkProof> {
    let cols = generate_columns(air, log_n);
    prove_columns(air, dir, &cols, log_blowup, final_log, num_queries, chunk)
}

/// Prove an arbitrary (possibly invalid) set of trace columns — the honest
/// prover run on whatever it is handed. The soundness tests use this to confirm
/// an invalid trace yields a proof the verifier rejects.
pub fn prove_columns(
    air: &dyn Air,
    dir: &Path,
    cols: &[Vec<F>],
    log_blowup: usize,
    final_log: usize,
    num_queries: usize,
    chunk: usize,
) -> io::Result<StarkProof> {
    assert!(
        1 << log_blowup >= air.max_constraint_degree(),
        "blow-up < constraint degree"
    );
    let log_n = cols[0].len().trailing_zeros() as usize;
    let n = 1usize << log_n;
    let beta = 1usize << log_blowup;
    let log_d = log_n + log_blowup;
    let dn = 1usize << log_d;
    let shift = F::from_canonical_u64(SHIFT);
    let g = F::primitive_root_of_unity(log_n);
    let g_last = g.inverse();
    let omega_d = F::primitive_root_of_unity(log_d);

    let (groups, n_main_groups) = commitment_groups(air);
    let mut p: Vec<PolynomialCoeffs<F>> = Vec::new();
    let mut e: Vec<Vec<F>> = Vec::new();
    let mut trees: Vec<Merkle> = Vec::new();
    let mut tr = Transcript::new();

    // Interpolate and extend the main columns; commit them as batched groups (the
    // preprocessed group first, then the rest). The permutation challenges come
    // from the transcript only after the main commitments are bound.
    for c in cols {
        let pi = PolynomialValues::new(c.clone()).ifft();
        e.push(coset_eval(&pi, shift, dn));
        p.push(pi);
    }
    for grp in &groups[..n_main_groups] {
        let refs: Vec<&[F]> = grp.iter().map(|&i| e[i].as_slice()).collect();
        let ti = Merkle::commit_batched(&refs);
        tr.absorb(ti.root());
        trees.push(ti);
    }
    let perm = tr.challenges(air.n_perm_challenges());

    // Phase 2: build the auxiliary columns from the main trace and `perm`, extend
    // and commit them as their own batched group(s), then draw the
    // constraint-combination challenges α.
    let aux = air.gen_aux(cols, &perm);
    for c in &aux {
        let pi = PolynomialValues::new(c.clone()).ifft();
        e.push(coset_eval(&pi, shift, dn));
        p.push(pi);
    }
    for grp in &groups[n_main_groups..] {
        let refs: Vec<&[F]> = grp.iter().map(|&i| e[i].as_slice()).collect();
        let ti = Merkle::commit_batched(&refs);
        tr.absorb(ti.root());
        trees.push(ti);
    }
    let alpha = tr.challenges(n_alpha(air));
    let w = e.len(); // total columns (main + aux)

    // Composition codeword + coefficients; commit; derive z.
    let h_evals = composition_codeword(
        air, &e, dn, beta, shift, omega_d, n as u64, g_last, &alpha, &perm,
    );
    let h_coeffs = PolynomialValues::new(h_evals.clone())
        .coset_ifft(shift)
        .coeffs;
    let mh = Merkle::commit(&h_evals);
    tr.absorb(mh.root());
    let z = tr.challenge();
    let gz = g * z;

    // Out-of-domain evaluations; derive the DEEP batching γ (2W + 1 of them).
    let ood = Ood {
        t_z: p.iter().map(|pi| eval_at(&pi.coeffs, z)).collect(),
        t_gz: p.iter().map(|pi| eval_at(&pi.coeffs, gz)).collect(),
        hz: eval_at(&h_coeffs, z),
    };
    for &v in ood
        .t_z
        .iter()
        .chain(&ood.t_gz)
        .chain(std::iter::once(&ood.hz))
    {
        tr.absorb_elem(v);
    }
    let gamma = tr.challenges(2 * w + 1);

    // DEEP quotient codeword over D.
    let mut deep = Vec::with_capacity(dn);
    let mut d = shift;
    for j in 0..dn {
        deep.push(deep_at(&e, &h_evals, j, d, z, gz, &ood, &gamma, w));
        d *= omega_d;
    }
    let fri = prove_fri(dir, log_d, final_log, num_queries, chunk, |i| deep[i])?;

    // Open the trace + composition at FRI's query positions.
    let (_, positions) = fri_challenges(&fri, num_queries);
    let opens = positions
        .iter()
        .map(|&s| DeepOpen {
            t: e.iter().map(|ei| ei[s]).collect(),
            group_paths: trees.iter().map(|t| t.open(s)).collect(),
            h: h_evals[s],
            h_path: mh.open(s),
        })
        .collect();

    Ok(StarkProof {
        log_n,
        log_blowup,
        num_queries,
        group_roots: trees.iter().map(Merkle::root).collect(),
        root_h: mh.root(),
        ood,
        fri,
        opens,
    })
}

/// The DEEP quotient value at domain index `j` (point `d`), from the codewords.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn deep_at(
    e: &[Vec<F>],
    h: &[F],
    j: usize,
    d: F,
    z: F,
    gz: F,
    ood: &Ood,
    gamma: &[F],
    w: usize,
) -> F {
    let inv_dz = (d - z).inverse();
    let inv_dgz = (d - gz).inverse();
    let mut acc = F::ZERO;
    for i in 0..w {
        acc += gamma[i] * (e[i][j] - ood.t_z[i]) * inv_dz;
    }
    for i in 0..w {
        acc += gamma[w + i] * (e[i][j] - ood.t_gz[i]) * inv_dgz;
    }
    acc + gamma[2 * w] * (h[j] - ood.hz) * inv_dz
}

/// The same DEEP value from opened scalars (verifier side).
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn deep_from_open(o: &DeepOpen, d: F, z: F, gz: F, ood: &Ood, gamma: &[F], w: usize) -> F {
    let inv_dz = (d - z).inverse();
    let inv_dgz = (d - gz).inverse();
    let mut acc = F::ZERO;
    for i in 0..w {
        acc += gamma[i] * (o.t[i] - ood.t_z[i]) * inv_dz;
    }
    for i in 0..w {
        acc += gamma[w + i] * (o.t[i] - ood.t_gz[i]) * inv_dgz;
    }
    acc + gamma[2 * w] * (o.h - ood.hz) * inv_dz
}

// ---------------------------------------------------------------------------
// Preprocessing (fixed/public columns) + verifier
// ---------------------------------------------------------------------------

/// Commit the AIR's preprocessed (fixed/public) columns — done once, offline.
/// The roots become the verifier's public inputs; [`verify`] checks the proof's
/// commitments for those columns match, pinning e.g. a lookup table.
pub fn preprocess(air: &dyn Air, log_n: usize, log_blowup: usize) -> Vec<HashOut<F>> {
    let pre = air.preprocessed_indices();
    if pre.is_empty() {
        return Vec::new();
    }
    let dn = 1usize << (log_n + log_blowup);
    let shift = F::from_canonical_u64(SHIFT);
    let cols = air.generate_main(log_n);
    // The preprocessed columns are committed as one batched group (commitment
    // group 0), so this is a single root — matching the prover's group-0 root.
    let e: Vec<Vec<F>> = pre
        .iter()
        .map(|&i| coset_eval_vals(&cols[i], shift, dn))
        .collect();
    let refs: Vec<&[F]> = e.iter().map(|v| v.as_slice()).collect();
    vec![Merkle::commit_batched(&refs).root()]
}

/// Out-of-core [`preprocess`]: commit the fixed/public columns in a small memory
/// budget (a large table need not fit in RAM either). Produces the same roots.
pub fn preprocess_ooc(
    air: &dyn Air,
    dir: &Path,
    log_n: usize,
    log_blowup: usize,
    chunk: usize,
    block: usize,
) -> io::Result<Vec<HashOut<F>>> {
    let pre = air.preprocessed_indices();
    if pre.is_empty() {
        return Ok(Vec::new());
    }
    let n = 1usize << log_n;
    let log_d = log_n + log_blowup;
    let shift = F::from_canonical_u64(SHIFT);
    let main = air.generate_main_to_disk(dir, log_n)?;

    // Extend each preprocessed column to its LDE file, then commit them all as one
    // batched group (commitment group 0) — the single root the prover pins to.
    let mut epaths = Vec::with_capacity(pre.len());
    for &idx in &pre {
        let pc = tmp_path(dir, "ppc");
        {
            let fc = File::open(&main[idx])?;
            let r = SeqReader::new(&fc, n, chunk);
            ifft_ooc_to_file(dir, &pc, log_n, block, |k| r.get(k))?;
        }
        let e = tmp_path(dir, "ppe");
        {
            let fp = File::open(&pc)?;
            let r = SeqReader::new(&fp, n, chunk);
            lde_ooc_to_file(dir, &e, log_n, log_d, shift, block, |k| r.get(k))?;
        }
        let _ = std::fs::remove_file(&pc);
        epaths.push(e);
    }
    let all: Vec<usize> = (0..epaths.len()).collect();
    let root = commit_group(dir, &epaths, &all, log_d, chunk)?.root();
    for p in epaths.iter().chain(&main) {
        let _ = std::fs::remove_file(p);
    }
    Ok(vec![root])
}

/// Verify a [`StarkProof`] for `air`. `public` is the preprocessed columns'
/// commitments (from [`preprocess`]) — empty when the AIR has none. In core and
/// tiny — only the openings (and the constant-size preprocessed roots).
#[must_use]
pub fn verify(air: &dyn Air, proof: &StarkProof, public: &[HashOut<F>]) -> bool {
    let n_main = air.n_cols();
    let w = n_main + air.n_aux(); // total committed columns
    let (groups, n_main_groups) = commitment_groups(air);

    // The preprocessed (public) columns are committed as group 0; its root must
    // equal the single public root, pinning e.g. a lookup table. AIRs with no
    // preprocessed columns take an empty public slice.
    let pre = air.preprocessed_indices();
    if pre.is_empty() {
        if !public.is_empty() {
            return false;
        }
    } else if public.len() != 1 || proof.group_roots.is_empty() || proof.group_roots[0] != public[0]
    {
        return false;
    }
    if proof.group_roots.len() != groups.len() {
        return false;
    }
    let log_n = proof.log_n;
    let log_blowup = proof.log_blowup;
    let n = 1usize << log_n;
    let log_d = log_n + log_blowup;
    let shift = F::from_canonical_u64(SHIFT);
    let g = F::primitive_root_of_unity(log_n);
    let g_last = g.inverse();
    let omega_d = F::primitive_root_of_unity(log_d);

    if proof.opens.len() != proof.num_queries
        || proof.ood.t_z.len() != w
        || proof.ood.t_gz.len() != w
    {
        return false;
    }

    // 1. FRI certifies the DEEP codeword is degree < N·2^degree_bonus — the
    //    composition's degree bound (larger when constraints exceed degree 2).
    if log_blowup < air.degree_bonus() {
        return false;
    }
    if !verify_fri(
        &proof.fri,
        proof.num_queries,
        log_blowup - air.degree_bonus(),
    ) {
        return false;
    }

    // 2. Replay the transcript for the permutation challenges, α, z, γ — in the
    //    same two phases as the prover (main roots → perm → aux roots → α).
    let mut tr = Transcript::new();
    for &r in &proof.group_roots[..n_main_groups] {
        tr.absorb(r);
    }
    let perm = tr.challenges(air.n_perm_challenges());
    for &r in &proof.group_roots[n_main_groups..] {
        tr.absorb(r);
    }
    let alpha = tr.challenges(n_alpha(air));
    tr.absorb(proof.root_h);
    let z = tr.challenge();
    let gz = g * z;
    for &v in proof
        .ood
        .t_z
        .iter()
        .chain(&proof.ood.t_gz)
        .chain(std::iter::once(&proof.ood.hz))
    {
        tr.absorb_elem(v);
    }
    let gamma = tr.challenges(2 * w + 1);

    // 3. Out-of-domain constraint check: H(z) == composition(T(z), T(g·z)).
    let mut scratch = Vec::new();
    let expected_hz = composition_at(
        air,
        &proof.ood.t_z,
        &proof.ood.t_gz,
        z,
        n as u64,
        g_last,
        &alpha,
        &perm,
        &mut scratch,
    );
    if expected_hz != proof.ood.hz {
        return false;
    }

    // 4. Per query: open the commitments, reconstruct the DEEP value, and check
    //    it equals what FRI committed at that position.
    let (_, positions) = fri_challenges(&proof.fri, proof.num_queries);
    for (q, &s) in positions.iter().enumerate() {
        let o = &proof.opens[q];
        if o.t.len() != w || o.group_paths.len() != groups.len() {
            return false;
        }
        // Each batched group: rehash its columns' opened values into a leaf and
        // check that leaf's path to the group root.
        for (gi, grp) in groups.iter().enumerate() {
            let leaf_vals: Vec<F> = grp.iter().map(|&i| o.t[i]).collect();
            let leaf = PoseidonHash::hash_no_pad(&leaf_vals);
            if !verify_merkle_path_hashed(proof.group_roots[gi], s, leaf, &o.group_paths[gi]) {
                return false;
            }
        }
        if !verify_merkle_path(proof.root_h, s, o.h, &o.h_path) {
            return false;
        }
        let d = shift * omega_d.exp_u64(s as u64);
        let deep_s = deep_from_open(o, d, z, gz, &proof.ood, &gamma, w);
        // The DEEP value at position s must equal FRI's input (layer-0) value there.
        if deep_s != fri_codeword_value(&proof.fri, q, s) {
            return false;
        }
    }
    true
}

// ---------------------------------------------------------------------------
// Out-of-core prover
// ---------------------------------------------------------------------------

fn tmp_path(dir: &Path, tag: &str) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let id = SEQ.fetch_add(1, Ordering::Relaxed);
    dir.join(format!("zkstark_{}_{id}_{tag}.bin", std::process::id()))
}

fn read_elem(f: &File, i: usize) -> io::Result<F> {
    let mut b = [0u8; 8];
    f.read_exact_at(&mut b, (i * 8) as u64)?;
    Ok(F::from_canonical_u64(u64::from_le_bytes(b)))
}

/// A buffered reader over a file of field elements, served through an
/// `Fn(usize) -> F`. The transforms request indices in nondecreasing order, so
/// this turns the per-element `pread` the gen closure would do into one read per
/// `chunk` elements. Not the prover's bottleneck (the Poseidon commitments are),
/// but doing millions of single-element preads is the wrong way to stream a file.
struct SeqReader<'a> {
    f: &'a File,
    n: usize,
    chunk: usize,
    state: std::cell::RefCell<(usize, Vec<F>)>,
}

impl<'a> SeqReader<'a> {
    fn new(f: &'a File, n: usize, chunk: usize) -> Self {
        Self {
            f,
            n,
            chunk,
            state: std::cell::RefCell::new((usize::MAX, Vec::new())),
        }
    }
    fn get(&self, i: usize) -> F {
        if i >= self.n {
            return F::ZERO;
        }
        let mut st = self.state.borrow_mut();
        let (base, buf) = &mut *st;
        if i < *base || i >= *base + buf.len() {
            let c = self.chunk.min(self.n - i);
            let mut bytes = vec![0u8; c * 8];
            if self.f.read_exact_at(&mut bytes, (i * 8) as u64).is_err() {
                return F::ZERO;
            }
            buf.clear();
            buf.extend(
                bytes
                    .chunks_exact(8)
                    .map(|b| F::from_canonical_u64(u64::from_le_bytes(b.try_into().unwrap()))),
            );
            *base = i;
        }
        buf[i - *base]
    }
}

/// Out-of-core per-column work: interpolate the column file to coefficients
/// (`pc`) and extend it to the LDE (`e`). Returns `(pc, e)`; the commitment is
/// done afterwards over a *group* of columns (see [`commitment_groups`]) so
/// several columns share one tree. The next-row evaluations `Pᵢ(g·x)` are *not*
/// materialized — they equal `e[(j+β) mod dn]`, read directly by
/// [`stream_composition`].
#[allow(clippy::too_many_arguments)]
fn make_lde(
    dir: &Path,
    col: &Path,
    idx: usize,
    log_n: usize,
    log_d: usize,
    shift: F,
    block: usize,
    chunk: usize,
) -> io::Result<(PathBuf, PathBuf)> {
    let n = 1usize << log_n;
    let pc = tmp_path(dir, &format!("p{idx}"));
    {
        let fc = File::open(col)?;
        let r = SeqReader::new(&fc, n, chunk);
        ifft_ooc_to_file(dir, &pc, log_n, block, |k| r.get(k))?;
    }
    let e = tmp_path(dir, &format!("e{idx}"));
    {
        let fp = File::open(&pc)?;
        let r = SeqReader::new(&fp, n, chunk);
        lde_ooc_to_file(dir, &e, log_n, log_d, shift, block, |k| r.get(k))?;
    }
    Ok((pc, e))
}

/// Commit a batched group of already-extended columns (their `e` LDE files) into
/// one out-of-core Merkle tree. A single-column group takes the pipelined
/// fast path (its leaf `hash_no_pad([x])` is exactly the batched hash of one
/// element, so the root is identical) and keeps the commit's I/O overlapped.
fn commit_group(
    dir: &Path,
    e: &[PathBuf],
    grp: &[usize],
    log_d: usize,
    chunk: usize,
) -> io::Result<MerkleOoc> {
    if let [only] = grp {
        return MerkleOoc::commit_from_file(dir, log_d, chunk, &File::open(&e[*only])?);
    }
    let files: Vec<File> = grp
        .iter()
        .map(|&i| File::open(&e[i]))
        .collect::<io::Result<_>>()?;
    let refs: Vec<&File> = files.iter().collect();
    MerkleOoc::commit_batched_from_files(dir, log_d, chunk, &refs)
}

/// Stream a `dn`-element codeword to `out`, computing each element from the
/// same-index values of the input files via `f(vals, d)`, where `d = shift·ω^idx`.
/// Each chunk's rows are independent, so they are evaluated across the cores; the
/// reads and the write stay sequential per chunk.
#[allow(clippy::too_many_arguments)] // streaming parameters; a struct would only scatter them
fn stream_codeword(
    dir: &Path,
    tag: &str,
    inputs: &[&File],
    dn: usize,
    chunk: usize,
    shift: F,
    omega: F,
    f: impl Fn(&[F], F) -> F + Sync,
) -> io::Result<PathBuf> {
    let nin = inputs.len();
    let out = tmp_path(dir, tag);
    let of = create(&out, (dn * 8) as u64)?;
    let mut bufs: Vec<Vec<u8>> = inputs.iter().map(|_| vec![0u8; chunk * 8]).collect();
    let mut ob = vec![0u8; chunk * 8];
    let mut wb = Flusher::new(&of);
    let mut d = shift; // shift·ω^j at the top of each chunk
    let mut j = 0;
    while j < dn {
        let c = chunk.min(dn - j);
        for (k, inp) in inputs.iter().enumerate() {
            inp.read_exact_at(&mut bufs[k][..c * 8], (j * 8) as u64)?;
        }
        let mut pw = Vec::with_capacity(c); // d_t = shift·ω^(j+t), built once per chunk
        let mut dd = d;
        for _ in 0..c {
            pw.push(dd);
            dd *= omega;
        }
        ob[..c * 8].par_chunks_mut(8).enumerate().for_each_init(
            || vec![F::ZERO; nin],
            |vals, (t, slot)| {
                for (v, b) in vals.iter_mut().zip(&bufs) {
                    *v = F::from_canonical_u64(u64::from_le_bytes(
                        b[t * 8..t * 8 + 8].try_into().unwrap(),
                    ));
                }
                let val = f(vals, pw[t]);
                slot.copy_from_slice(&val.to_canonical_u64().to_le_bytes());
            },
        );
        of.write_all_at(&ob[..c * 8], (j * 8) as u64)?;
        wb.wrote((c * 8) as u64);
        d = dd;
        j += c;
    }
    Ok(out)
}

/// Read `count` elements from `f` starting at index `start mod dn`, wrapping
/// around the end of the file (up to two `pread`s) — used to fetch the next-row
/// values `e[(j+β) mod dn]` without materializing a separate next-row LDE.
fn read_window(f: &File, start: usize, count: usize, dn: usize, buf: &mut [u8]) -> io::Result<()> {
    let s = start % dn;
    if s + count <= dn {
        f.read_exact_at(&mut buf[..count * 8], (s * 8) as u64)?;
    } else {
        let first = dn - s;
        f.read_exact_at(&mut buf[..first * 8], (s * 8) as u64)?;
        f.read_exact_at(&mut buf[first * 8..count * 8], 0)?;
    }
    Ok(())
}

/// Stream the composition codeword over `D`: for each column file, read the
/// current value `e[i][j]` and the next-row value `e[i][(j+β) mod dn]` (the
/// `+β` neighbor, which equals `Pᵢ(g·d_j)`), and apply `f(local, next, d)`. No
/// separate next-row LDE is materialized.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn stream_composition(
    dir: &Path,
    e: &[&File],
    dn: usize,
    beta: usize,
    chunk: usize,
    shift: F,
    omega_d: F,
    f: impl Fn(&[F], &[F], F, &mut Vec<F>) -> F + Sync,
) -> io::Result<PathBuf> {
    let w = e.len();
    let out = tmp_path(dir, "h");
    let of = create(&out, (dn * 8) as u64)?;
    let mut cur: Vec<Vec<u8>> = (0..w).map(|_| vec![0u8; chunk * 8]).collect();
    let mut nbr: Vec<Vec<u8>> = (0..w).map(|_| vec![0u8; chunk * 8]).collect();
    let mut ob = vec![0u8; chunk * 8];
    let mut wb = Flusher::new(&of);
    let elem = |b: &[u8], t: usize| {
        F::from_canonical_u64(u64::from_le_bytes(b[t * 8..t * 8 + 8].try_into().unwrap()))
    };
    let mut d = shift; // shift·ω^j at the top of each chunk
    let mut j = 0;
    while j < dn {
        let c = chunk.min(dn - j);
        for i in 0..w {
            e[i].read_exact_at(&mut cur[i][..c * 8], (j * 8) as u64)?;
            read_window(e[i], j + beta, c, dn, &mut nbr[i])?;
        }
        let mut pw = Vec::with_capacity(c); // d_t = shift·ω^(j+t)
        let mut dd = d;
        for _ in 0..c {
            pw.push(dd);
            dd *= omega_d;
        }
        // Each row is independent — evaluate the chunk across the cores, each
        // worker reusing its own local/next/scratch buffers.
        ob[..c * 8].par_chunks_mut(8).enumerate().for_each_init(
            || (vec![F::ZERO; w], vec![F::ZERO; w], Vec::<F>::new()),
            |(local, next, scratch), (t, slot)| {
                for i in 0..w {
                    local[i] = elem(&cur[i], t);
                    next[i] = elem(&nbr[i], t);
                }
                let v = f(local, next, pw[t], scratch);
                slot.copy_from_slice(&v.to_canonical_u64().to_le_bytes());
            },
        );
        of.write_all_at(&ob[..c * 8], (j * 8) as u64)?;
        wb.wrote((c * 8) as u64);
        d = dd;
        j += c;
    }
    Ok(out)
}

/// Prove `air`'s statement over a `2^log_n`-row trace **out of core**: the trace,
/// its LDE, the composition, and the DEEP codeword all live on disk and stream
/// through an `O(chunk + block²)` budget. Produces a [`StarkProof`] identical to
/// the in-core [`prove`], checked by the same [`verify`].
#[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
pub fn prove_ooc(
    air: &dyn Air,
    dir: &Path,
    log_n: usize,
    log_blowup: usize,
    final_log: usize,
    num_queries: usize,
    chunk: usize,
    block: usize,
) -> io::Result<StarkProof> {
    assert!(
        1 << log_blowup >= air.max_constraint_degree(),
        "blow-up < constraint degree"
    );
    let n = 1usize << log_n;
    let log_d = log_n + log_blowup;
    let dn = 1usize << log_d;
    let beta = 1usize << log_blowup; // next-row neighbor offset: g·d_j = d_{j+β}
    let shift = F::from_canonical_u64(SHIFT);
    let g = F::primitive_root_of_unity(log_n);
    let g_last = g.inverse();
    let omega_d = F::primitive_root_of_unity(log_d);
    let mut trash: Vec<PathBuf> = Vec::new();

    let (groups, n_main_groups) = commitment_groups(air);
    let n_main = air.n_cols();
    let mut pc: Vec<PathBuf> = Vec::new();
    let mut e: Vec<PathBuf> = Vec::new();
    let mut trees: Vec<MerkleOoc> = Vec::new();
    let mut tr = Transcript::new();

    // Phase 1: main columns to disk; interpolate and extend each, then commit them
    // as batched groups (preprocessed group first) and derive perm.
    let main_cols = air.generate_main_to_disk(dir, log_n)?;
    for (i, col) in main_cols.iter().enumerate() {
        let (pci, ei) = make_lde(dir, col, i, log_n, log_d, shift, block, chunk)?;
        pc.push(pci);
        e.push(ei);
    }
    for grp in &groups[..n_main_groups] {
        let tree = commit_group(dir, &e, grp, log_d, chunk)?;
        tr.absorb(tree.root());
        trees.push(tree);
    }
    let perm = tr.challenges(air.n_perm_challenges());

    // Phase 2: auxiliary columns to disk from the main columns + perm; extend,
    // commit as their own batched group(s); α.
    let aux_cols = air.gen_aux_to_disk(dir, &main_cols, &perm, log_n)?;
    for (j, col) in aux_cols.iter().enumerate() {
        let (pci, ei) = make_lde(dir, col, n_main + j, log_n, log_d, shift, block, chunk)?;
        pc.push(pci);
        e.push(ei);
    }
    for grp in &groups[n_main_groups..] {
        let tree = commit_group(dir, &e, grp, log_d, chunk)?;
        tr.absorb(tree.root());
        trees.push(tree);
    }
    let alpha = tr.challenges(n_alpha(air));
    let w = e.len(); // total columns (main + aux)
    trash.extend(main_cols);
    trash.extend(aux_cols);

    // 4. Composition codeword H on D — local = e[i][j], next = e[i][(j+β) mod dn].
    let h_evals = {
        let fe: Vec<File> = e.iter().map(File::open).collect::<io::Result<_>>()?;
        let refs: Vec<&File> = fe.iter().collect();
        stream_composition(
            dir,
            &refs,
            dn,
            beta,
            chunk,
            shift,
            omega_d,
            |local, next, d, scratch| {
                composition_at(
                    air, local, next, d, n as u64, g_last, &alpha, &perm, scratch,
                )
            },
        )?
    };

    // 5. Commit H; derive z. Interpolate H to coefficients for the OOD eval.
    let mh = MerkleOoc::commit_from_file(dir, log_d, chunk, &File::open(&h_evals)?)?;
    tr.absorb(mh.root());
    let z = tr.challenge();
    let gz = g * z;
    let h_coeffs = tmp_path(dir, "hc");
    {
        let fh = File::open(&h_evals)?;
        let rh = SeqReader::new(&fh, dn, chunk);
        coset_ifft_ooc_to_file(dir, &h_coeffs, log_d, shift, block, |i| rh.get(i))?;
    }

    // 6. Out-of-domain evaluations (streamed Horner); derive γ.
    let ood = {
        let mut t_z = Vec::with_capacity(w);
        let mut t_gz = Vec::with_capacity(w);
        for p in &pc {
            t_z.push(eval_coeffs_file(p, n, z, chunk)?);
            t_gz.push(eval_coeffs_file(p, n, gz, chunk)?);
        }
        Ood {
            t_z,
            t_gz,
            hz: eval_coeffs_file(&h_coeffs, dn, z, chunk)?,
        }
    };
    for &v in ood
        .t_z
        .iter()
        .chain(&ood.t_gz)
        .chain(std::iter::once(&ood.hz))
    {
        tr.absorb_elem(v);
    }
    let gamma = tr.challenges(2 * w + 1);
    trash.extend(pc);
    trash.push(h_coeffs);

    // 7. DEEP quotient codeword on D (same-index read of e[i] and H).
    let deep = {
        let mut fe: Vec<File> = e.iter().map(File::open).collect::<io::Result<_>>()?;
        fe.push(File::open(&h_evals)?);
        let refs: Vec<&File> = fe.iter().collect();
        stream_codeword(dir, "deep", &refs, dn, chunk, shift, omega_d, |vals, d| {
            let inv_dz = (d - z).inverse();
            let inv_dgz = (d - gz).inverse();
            let mut acc = F::ZERO;
            for i in 0..w {
                acc += gamma[i] * (vals[i] - ood.t_z[i]) * inv_dz;
            }
            for i in 0..w {
                acc += gamma[w + i] * (vals[i] - ood.t_gz[i]) * inv_dgz;
            }
            acc + gamma[2 * w] * (vals[w] - ood.hz) * inv_dz
        })?
    };

    // 8. Low-degree test on the DEEP codeword.
    let fri = prove_fri_from_file(dir, &deep, log_d, final_log, num_queries, chunk)?;
    trash.push(deep);

    // 9. Open the trace + composition at FRI's query positions.
    let (_, positions) = fri_challenges(&fri, num_queries);
    let fe: Vec<File> = e.iter().map(File::open).collect::<io::Result<_>>()?;
    let fh = File::open(&h_evals)?;
    let mut opens = Vec::with_capacity(num_queries);
    for &s in &positions {
        opens.push(DeepOpen {
            t: fe
                .iter()
                .map(|f| read_elem(f, s))
                .collect::<io::Result<_>>()?,
            group_paths: trees.iter().map(|t| t.open(s)).collect::<io::Result<_>>()?,
            h: read_elem(&fh, s)?,
            h_path: mh.open(s)?,
        });
    }

    let proof = StarkProof {
        log_n,
        log_blowup,
        num_queries,
        group_roots: trees.iter().map(|t| t.root()).collect(),
        root_h: mh.root(),
        ood,
        fri,
        opens,
    };
    trash.extend(e);
    trash.push(h_evals);
    drop((trees, mh)); // MerkleOoc removes its level files on drop
    for p in &trash {
        let _ = std::fs::remove_file(p);
    }
    Ok(proof)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square_chain() -> SquareChain {
        SquareChain {
            seed: F::from_canonical_u64(3),
            k: F::from_canonical_u64(5),
        }
    }

    #[test]
    fn traces_satisfy_their_recurrences() {
        let fib = generate_columns(&Fibonacci, 8);
        for i in 0..fib[0].len() - 1 {
            assert_eq!(fib[0][i + 1], fib[1][i]);
            assert_eq!(fib[1][i + 1], fib[0][i] + fib[1][i]);
        }
        let sc = square_chain();
        let t = generate_columns(&sc, 8);
        for i in 0..t[0].len() - 1 {
            assert_eq!(t[0][i + 1], t[0][i] * t[0][i] + sc.k);
        }
    }

    #[test]
    fn valid_trace_gives_low_degree_composition() {
        for air in [&Fibonacci as &dyn Air, &square_chain() as &dyn Air] {
            for log_n in [4usize, 6, 8] {
                let n = 1usize << log_n;
                let cols = generate_columns(air, log_n);
                let alpha: Vec<F> = (0..n_alpha(air))
                    .map(|i| F::from_canonical_u64(i as u64 + 3))
                    .collect();
                let coeffs = composition_coeffs(air, &cols, &alpha, &[], 2);
                for (i, c) in coeffs.iter().enumerate() {
                    if i >= n {
                        assert_eq!(*c, F::ZERO, "C nonzero at {i} (>= N={n}) for a valid trace");
                    }
                }
                assert!(
                    coeffs[..n].iter().any(|c| *c != F::ZERO),
                    "C is identically zero?"
                );
            }
        }
    }

    #[test]
    fn tampered_trace_breaks_low_degree() {
        let air = &Fibonacci;
        let log_n = 6;
        let n = 1usize << log_n;
        let mut cols = generate_columns(air, log_n);
        cols[1][10] += F::ONE;
        let alpha: Vec<F> = (0..n_alpha(air))
            .map(|i| F::from_canonical_u64(i as u64 + 3))
            .collect();
        let coeffs = composition_coeffs(air, &cols, &alpha, &[], 2);
        assert!(
            coeffs[n..].iter().any(|c| *c != F::ZERO),
            "tampered trace still low-degree — UNSOUND"
        );
    }

    #[test]
    fn valid_proofs_verify() {
        let dir = std::env::temp_dir();
        let fib = prove(&Fibonacci, &dir, 8, 3, 5, 40, 256).unwrap();
        assert!(
            verify(&Fibonacci, &fib, &[]),
            "Fibonacci proof should verify"
        );
        let sc = square_chain();
        let p = prove(&sc, &dir, 8, 3, 5, 40, 256).unwrap();
        assert!(
            verify(&sc, &p, &[]),
            "square-chain (degree-2) proof should verify"
        );
    }

    #[test]
    fn high_degree_constraint_verifies() {
        // x_{i+1} = x_i^5 (degree 5, a hash S-box shape): composition degree ~4N,
        // handled by degree_bonus = 2. Valid verifies in and out of core
        // (bit-identical); a broken step is rejected.
        let dir = std::env::temp_dir();
        let air = PowerChain {
            seed: F::from_canonical_u64(2),
        };
        let p = prove(&air, &dir, 8, 3, 5, 40, 256).unwrap();
        assert!(verify(&air, &p, &[]), "valid power chain must verify");
        let po = prove_ooc(&air, &dir, 8, 3, 5, 40, 256, 64).unwrap();
        assert!(po == p, "out-of-core power chain differs from in-core");
        assert!(verify(&air, &po, &[]), "ooc power chain must verify");
        let mut cols = generate_columns(&air, 8);
        cols[0][10] += F::ONE; // break one degree-5 step
        let bad = prove_columns(&air, &dir, &cols, 3, 5, 40, 256).unwrap();
        assert!(
            !verify(&air, &bad, &[]),
            "a broken degree-5 step must be rejected"
        );
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn hash_round_chain_matches_reference() {
        // The AIR's trace must equal an independent reference evaluation of the
        // same round (S-box x⁷, add round constants, Cauchy-MDS mix), row by row.
        let init = [
            F::from_canonical_u64(1),
            F::from_canonical_u64(2),
            F::from_canonical_u64(3),
            F::from_canonical_u64(4),
            F::from_canonical_u64(5),
            F::from_canonical_u64(6),
            F::from_canonical_u64(7),
            F::from_canonical_u64(8),
        ];
        let air = PoseidonRound::new(init);
        let cols = generate_columns(&air, 7);
        let n = cols[0].len();
        let mut state: Vec<F> = init.to_vec();
        for i in 0..n {
            for k in 0..HASH_WIDTH {
                assert_eq!(
                    cols[k][i], state[k],
                    "row {i} col {k} differs from the reference"
                );
            }
            // reference round, recomputed from scratch
            let y: Vec<F> = (0..HASH_WIDTH)
                .map(|j| sbox7(state[j] + F::from_canonical_u64(0x1000_0003 * (j as u64 + 1) + 7)))
                .collect();
            state = (0..HASH_WIDTH)
                .map(|r| {
                    (0..HASH_WIDTH).fold(F::ZERO, |acc, c| {
                        acc + F::from_canonical_u64((r + HASH_WIDTH + c) as u64).inverse() * y[c]
                    })
                })
                .collect();
        }
    }

    #[test]
    fn hash_round_air_is_sound() {
        // A wide (8-column) degree-7 AIR proved out of core. Valid verifies in and
        // out of core, bit-for-bit identical; a single broken round is rejected.
        // The 8 state columns commit under ONE batched tree (where batching pays
        // off). Needs blow-up 2⁴ (degree_bonus 3 < log_blowup 4).
        let dir = std::env::temp_dir();
        let air = PoseidonRound::new([F::from_canonical_u64(11); HASH_WIDTH]);
        let p = prove(&air, &dir, 6, 4, 5, 40, 256).unwrap();
        assert!(verify(&air, &p, &[]), "valid hash-round chain must verify");
        assert_eq!(
            p.group_roots.len(),
            1,
            "8 state columns must commit as one group"
        );
        let po = prove_ooc(&air, &dir, 6, 4, 5, 40, 256, 64).unwrap();
        assert!(po == p, "out-of-core hash-round proof differs from in-core");
        assert!(
            verify(&air, &po, &[]),
            "out-of-core hash-round chain must verify"
        );
        let mut cols = generate_columns(&air, 6);
        cols[3][9] += F::ONE; // break one element of one round
        let bad = prove_columns(&air, &dir, &cols, 4, 5, 40, 256).unwrap();
        assert!(!verify(&air, &bad, &[]), "a broken round must be rejected");
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn low_deg_hash_matches_full_degree() {
        // The degree-reduced encoding must evolve EXACTLY the same state as the
        // degree-7 one (same init/RC/MDS), and its cube lanes must be the real
        // cubes — i.e. the S-box split is correct, not a different permutation.
        let init = [F::from_canonical_u64(13); HASH_WIDTH];
        let full = generate_columns(&PoseidonRound::new(init), 7);
        let lo = PoseidonRoundLowDeg::new(init);
        let cols = generate_columns(&lo, 7);
        assert_eq!(cols.len(), 2 * HASH_WIDTH);
        for k in 0..HASH_WIDTH {
            assert_eq!(
                cols[k], full[k],
                "state lane {k} differs from the degree-7 trace"
            );
        }
        for i in 0..cols[0].len() {
            for j in 0..HASH_WIDTH {
                let p = cols[j][i] + lo.base.rc[j];
                assert_eq!(
                    cols[HASH_WIDTH + j][i],
                    p * p * p,
                    "cube lane {j} row {i} wrong"
                );
            }
        }
    }

    #[test]
    fn low_deg_hash_is_sound_with_small_blowup() {
        // Same permutation as the degree-7 AIR, but proved with a 2² blow-up
        // instead of 2⁴ (degree 3, degree_bonus 1). 16 columns → one batched tree.
        // Valid verifies in and out of core (bit-identical); a broken lane rejected.
        let dir = std::env::temp_dir();
        let air = PoseidonRoundLowDeg::new([F::from_canonical_u64(11); HASH_WIDTH]);
        let p = prove(&air, &dir, 6, 2, 4, 40, 256).unwrap();
        assert!(
            verify(&air, &p, &[]),
            "valid low-degree hash round must verify"
        );
        assert_eq!(
            p.group_roots.len(),
            1,
            "16 columns must commit as one group"
        );
        let po = prove_ooc(&air, &dir, 6, 2, 4, 40, 256, 64).unwrap();
        assert!(
            po == p,
            "out-of-core low-degree hash proof differs from in-core"
        );
        assert!(
            verify(&air, &po, &[]),
            "out-of-core low-degree hash round must verify"
        );
        let mut cols = generate_columns(&air, 6);
        cols[2][9] += F::ONE; // break a state lane
        let bad = prove_columns(&air, &dir, &cols, 2, 4, 40, 256).unwrap();
        assert!(!verify(&air, &bad, &[]), "a broken lane must be rejected");
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn sponge_trace_matches_reference() {
        // The whole point: the AIR's trace must equal an independent reference
        // sponge — absorb a message block, run the SP_R-round permutation, repeat —
        // column for column, including every intermediate round state and cube.
        let air = Sponge::new();
        let cols = generate_columns(&air, 7);
        let n = cols[0].len();
        let mut state = vec![F::ZERO; SP_W]; // zero IV
        for i in 0..n {
            let msg: Vec<F> = (0..SP_RATE)
                .map(|k| F::from_canonical_u64((i * SP_RATE + k) as u64 + 1))
                .collect();
            for k in 0..SP_RATE {
                state[k] += msg[k]; // absorb → st_0
            }
            for k in 0..SP_W {
                assert_eq!(cols[k][i], state[k], "row {i} st_0 lane {k}");
            }
            for k in 0..SP_RATE {
                assert_eq!(cols[SP_MSG + k][i], msg[k], "row {i} msg lane {k}");
            }
            for r in 1..=SP_R {
                let p: Vec<F> = (0..SP_W).map(|j| state[j] + air.rc[r - 1][j]).collect();
                let cube: Vec<F> = p.iter().map(|&pj| pj * pj * pj).collect();
                for j in 0..SP_W {
                    assert_eq!(
                        cols[SP_CUBE + SP_W * (r - 1) + j][i],
                        cube[j],
                        "row {i} round {r} cube {j}"
                    );
                }
                let sbox: Vec<F> = (0..SP_W).map(|j| cube[j] * cube[j] * p[j]).collect();
                state = (0..SP_W)
                    .map(|k| (0..SP_W).fold(F::ZERO, |a, j| a + air.mds[k][j] * sbox[j]))
                    .collect();
                for k in 0..SP_W {
                    assert_eq!(
                        cols[SP_W * r + k][i],
                        state[k],
                        "row {i} round {r} state {k}"
                    );
                }
            }
        }
        // The digest is the final row's output rate lanes.
        let digest: Vec<F> = (0..SP_RATE).map(|k| cols[SP_W * SP_R + k][n - 1]).collect();
        assert!(
            digest.iter().any(|&x| x != F::ZERO),
            "digest is trivially zero?"
        );
    }

    #[test]
    fn sponge_is_sound() {
        // The full sponge hash — multi-round permutation + absorption chain, 54
        // columns under one batched tree — proved out of core with a 2² blow-up.
        // Valid verifies in and out of core, bit-identical; a tampered round state
        // (so the permutation no longer holds) is rejected.
        let dir = std::env::temp_dir();
        let air = Sponge::new();
        let p = prove(&air, &dir, 6, 2, 4, 40, 256).unwrap();
        assert!(verify(&air, &p, &[]), "valid sponge hash must verify");
        assert_eq!(
            p.group_roots.len(),
            1,
            "all sponge columns must commit as one group"
        );
        let po = prove_ooc(&air, &dir, 6, 2, 4, 40, 256, 64).unwrap();
        assert!(po == p, "out-of-core sponge proof differs from in-core");
        assert!(
            verify(&air, &po, &[]),
            "out-of-core sponge hash must verify"
        );
        let mut cols = generate_columns(&air, 6);
        cols[SP_W + 1][10] += F::ONE; // corrupt one intermediate round state
        let bad = prove_columns(&air, &dir, &cols, 2, 4, 40, 256).unwrap();
        assert!(
            !verify(&air, &bad, &[]),
            "a broken permutation round must be rejected"
        );
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn sponge_pins_the_digest() {
        // With the output pinned, the proof states `Sponge(message) = digest` for a
        // public digest. The real digest verifies (in and out of core) and equals
        // the trace's squeezed output; a wrong claimed digest is rejected.
        let dir = std::env::temp_dir();
        let air = Sponge::pinned(6);
        let p = prove(&air, &dir, 6, 2, 4, 40, 256).unwrap();
        assert!(verify(&air, &p, &[]), "the real digest must verify");
        let po = prove_ooc(&air, &dir, 6, 2, 4, 40, 256, 64).unwrap();
        assert!(
            po == p,
            "out-of-core pinned-digest proof differs from in-core"
        );
        assert!(
            verify(&air, &po, &[]),
            "out-of-core pinned digest must verify"
        );

        let cols = generate_columns(&air, 6);
        let n = cols[0].len();
        let trace_digest: Vec<F> = (0..SP_RATE).map(|k| cols[SP_W * SP_R + k][n - 1]).collect();
        assert_eq!(
            air.hash(6),
            trace_digest,
            "hash() disagrees with the trace's squeezed output"
        );

        let mut wrong = air.hash(6);
        wrong[0] += F::ONE;
        let liar = Sponge::with_digest(wrong);
        let pb = prove(&liar, &dir, 6, 2, 4, 40, 256).unwrap();
        assert!(
            !verify(&liar, &pb, &[]),
            "a wrong claimed digest must be rejected"
        );
    }

    #[test]
    fn sponge_verifiable_computation() {
        // The full statement: the message is a public (preprocessed) input and the
        // digest is pinned, so the proof is `Sponge(public msg) = digest`. The
        // verifier needs the message commitment; a wrong or missing one is rejected.
        let dir = std::env::temp_dir();
        let air = Sponge::verifiable(6);
        let public = preprocess(&air, 6, 2); // the message commitment (public input)
        assert_eq!(
            public.len(),
            1,
            "the message lanes commit to one batched root"
        );
        let p = prove(&air, &dir, 6, 2, 4, 40, 256).unwrap();
        assert!(
            verify(&air, &p, &public),
            "H(public msg) = digest must verify"
        );

        let public_ooc = preprocess_ooc(&air, &dir, 6, 2, 256, 64).unwrap();
        assert_eq!(public_ooc, public, "out-of-core message commitment differs");
        let po = prove_ooc(&air, &dir, 6, 2, 4, 40, 256, 64).unwrap();
        assert!(
            po == p,
            "out-of-core verifiable-sponge proof differs from in-core"
        );
        assert!(
            verify(&air, &po, &public),
            "out-of-core H(public msg) = digest must verify"
        );

        let mut bad = public.clone();
        bad[0].elements[0] += F::ONE;
        assert!(
            !verify(&air, &p, &bad),
            "a wrong message commitment must be rejected"
        );
        assert!(
            !verify(&air, &p, &[]),
            "a missing message commitment must be rejected"
        );
    }

    #[test]
    fn lookup_argument_is_sound() {
        // LogUp: every value of f is in the table t with the declared
        // multiplicities → the running sum closes and the proof verifies; tamper
        // f to break the multiplicity bookkeeping → it must NOT verify.
        let dir = std::env::temp_dir();
        let ok = LookupCheck::default();
        let public = preprocess(&ok, 8, 3); // the table's public commitment
        let p = prove(&ok, &dir, 8, 3, 5, 40, 256).unwrap();
        assert!(verify(&ok, &p, &public), "a valid lookup must verify");
        let bad = LookupCheck {
            tamper: true,
            tamper_table: false,
        };
        let pb = prove(&bad, &dir, 8, 3, 5, 40, 256).unwrap();
        assert!(
            !verify(&bad, &pb, &public),
            "an invalid lookup must NOT verify"
        );
        // Out of core too — same proof, streamed.
        let po = prove_ooc(&ok, &dir, 8, 3, 5, 40, 256, 64).unwrap();
        assert!(po == p, "out-of-core lookup proof differs from in-core");
        assert!(
            verify(&ok, &po, &public),
            "out-of-core valid lookup must verify"
        );
    }

    #[test]
    fn preprocess_ooc_matches_in_core() {
        let dir = std::env::temp_dir();
        let air = LookupCheck::default();
        let want = preprocess(&air, 8, 3);
        let got = preprocess_ooc(&air, &dir, 8, 3, 256, 64).unwrap();
        assert_eq!(got, want, "out-of-core preprocess differs from in-core");
    }

    #[test]
    fn lookup_pins_the_table() {
        // The preprocessed table is a public input: a prover that commits a
        // different table than the public one is rejected, even if its own
        // (table, f, m) are internally consistent.
        let dir = std::env::temp_dir();
        let honest = LookupCheck::default();
        let public = preprocess(&honest, 8, 3); // the agreed-upon table root
        let cheat = LookupCheck {
            tamper_table: true,
            ..Default::default()
        };
        let p = prove(&cheat, &dir, 8, 3, 5, 40, 256).unwrap();
        assert!(
            !verify(&cheat, &p, &public),
            "a substituted table must be rejected"
        );
    }

    #[test]
    fn lookup_rejects_wrong_multiplicities() {
        // Keep f valid but lie about a multiplicity. m is committed before γ, so
        // the identity at the random γ pins each m_j to the true count (residue
        // matching) — a wrong count cannot balance the sum, so it is rejected.
        // This is why the committed-multiplicity LogUp needs no separate
        // range-check on m.
        let dir = std::env::temp_dir();
        let air = LookupCheck::default();
        let public = preprocess(&air, 8, 3);
        let mut cols = generate_columns(&air, 8); // [f, t, m]
        cols[2][0] += F::ONE; // inflate one multiplicity
        let proof = prove_columns(&air, &dir, &cols, 3, 5, 40, 256).unwrap();
        assert!(
            !verify(&air, &proof, &public),
            "wrong multiplicities must be rejected"
        );
    }

    #[test]
    fn combined_circuit_transition_and_lookup() {
        // A real circuit shape: a transition constraint AND a lookup in one AIR.
        // Valid → verifies; breaking the increment → rejected. In and out of core.
        let dir = std::env::temp_dir();
        let ok = RangeStep { tamper: false };
        let public = preprocess(&ok, 8, 3);
        let p = prove(&ok, &dir, 8, 3, 5, 40, 256).unwrap();
        assert!(
            verify(&ok, &p, &public),
            "valid combined circuit must verify"
        );
        let po = prove_ooc(&ok, &dir, 8, 3, 5, 40, 256, 64).unwrap();
        assert!(po == p, "out-of-core combined proof differs from in-core");
        assert!(
            verify(&ok, &po, &public),
            "out-of-core combined circuit must verify"
        );
        let bad = RangeStep { tamper: true };
        let pb = prove(&bad, &dir, 8, 3, 5, 40, 256).unwrap();
        assert!(
            !verify(&bad, &pb, &public),
            "a broken transition must NOT verify"
        );
    }

    #[test]
    fn columns_are_committed_in_batched_groups() {
        // The point of batching: fewer Merkle commitments than columns. Fibonacci's
        // two columns share one tree; RangeStep's four columns (preprocessed table,
        // two witness, one aux) collapse to three groups — the table pinned alone,
        // the two witness columns batched together, the aux on its own. Locks in
        // that the prover does not silently revert to one tree per column.
        let dir = std::env::temp_dir();
        let fib = prove(&Fibonacci, &dir, 6, 3, 5, 40, 256).unwrap();
        assert_eq!(
            fib.group_roots.len(),
            1,
            "Fibonacci's 2 columns must share one group"
        );

        let air = RangeStep { tamper: false };
        let p = prove(&air, &dir, 6, 3, 5, 40, 256).unwrap();
        let w = air.n_cols() + air.n_aux();
        assert_eq!(w, 4);
        assert_eq!(
            p.group_roots.len(),
            3,
            "4 columns must commit as 3 batched groups"
        );
        // And every opening still carries all four column values.
        assert_eq!(p.opens[0].t.len(), w);
    }

    #[test]
    fn out_of_core_proof_matches_in_core() {
        let dir = std::env::temp_dir();
        let perm = PermutationCheck {
            rotate: 3,
            tamper: false,
        };
        let lookup = LookupCheck::default();
        let combined = RangeStep { tamper: false };
        let airs: [&dyn Air; 5] = [&Fibonacci, &square_chain(), &perm, &lookup, &combined];
        for air in airs {
            let public = preprocess(air, 8, 3);
            let incore = prove(air, &dir, 8, 3, 5, 40, 256).unwrap();
            let ooc = prove_ooc(air, &dir, 8, 3, 5, 40, 256, 64).unwrap();
            assert!(
                ooc == incore,
                "out-of-core proof differs from the in-core reference"
            );
            assert!(verify(air, &ooc, &public), "out-of-core proof must verify");
        }
    }

    #[test]
    fn out_of_core_permutation_is_sound() {
        // The whole permutation argument — two-phase commit, streamed aux running
        // product — out of core. Valid permutation verifies; a tampered one does not.
        let dir = std::env::temp_dir();
        let ok = PermutationCheck {
            rotate: 5,
            tamper: false,
        };
        let p = prove_ooc(&ok, &dir, 8, 3, 5, 40, 256, 64).unwrap();
        assert!(
            verify(&ok, &p, &[]),
            "out-of-core valid permutation must verify"
        );
        let bad = PermutationCheck {
            rotate: 5,
            tamper: true,
        };
        let pb = prove_ooc(&bad, &dir, 8, 3, 5, 40, 256, 64).unwrap();
        assert!(
            !verify(&bad, &pb, &[]),
            "out-of-core non-permutation must NOT verify"
        );
    }

    #[test]
    fn invalid_trace_cannot_be_proved() {
        // The honest prover on a trace that violates the AIR must not verify.
        let dir = std::env::temp_dir();
        for air in [&Fibonacci as &dyn Air, &square_chain() as &dyn Air] {
            let mut cols = generate_columns(air, 8);
            cols[0][17] += F::ONE;
            let proof = prove_columns(air, &dir, &cols, 3, 5, 40, 256).unwrap();
            assert!(
                !verify(air, &proof, &[]),
                "a trace that violates the AIR must not verify"
            );
        }
    }

    #[test]
    fn permutation_argument_is_sound() {
        // The grand-product permutation argument: b is a rotation of the counter
        // a (a genuine permutation) → the proof verifies; tamper b into a
        // non-permutation → the product cannot close, so it must NOT verify.
        let dir = std::env::temp_dir();
        let ok = PermutationCheck {
            rotate: 3,
            tamper: false,
        };
        let p = prove(&ok, &dir, 8, 3, 5, 40, 256).unwrap();
        assert!(verify(&ok, &p, &[]), "a valid permutation must verify");

        let bad = PermutationCheck {
            rotate: 3,
            tamper: true,
        };
        let pb = prove(&bad, &dir, 8, 3, 5, 40, 256).unwrap();
        assert!(!verify(&bad, &pb, &[]), "a non-permutation must NOT verify");
    }

    #[test]
    fn every_proof_field_is_checked() {
        // Adversarial: corrupt one field at a time across the whole proof; the
        // verifier must reject every mutation. Catches any field it fails to check.
        let dir = std::env::temp_dir();
        let proof = prove(&Fibonacci, &dir, 8, 3, 5, 40, 256).unwrap();
        assert!(verify(&Fibonacci, &proof, &[]), "baseline must verify");

        let rejects = |mutate: &dyn Fn(&mut StarkProof)| -> bool {
            let mut p = proof.clone();
            mutate(&mut p);
            !verify(&Fibonacci, &p, &[])
        };
        let one = F::ONE;
        assert!(
            rejects(&|p| p.group_roots[0].elements[0] += one),
            "trace group root unchecked"
        );
        assert!(
            rejects(&|p| p.root_h.elements[0] += one),
            "H root unchecked"
        );
        assert!(rejects(&|p| p.ood.t_z[0] += one), "ood.t_z unchecked");
        assert!(rejects(&|p| p.ood.t_gz[0] += one), "ood.t_gz unchecked");
        assert!(rejects(&|p| p.ood.hz += one), "ood.hz unchecked");
        assert!(
            rejects(&|p| p.fri.layer_roots[0].elements[0] += one),
            "fri layer root unchecked"
        );
        assert!(
            rejects(&|p| p.fri.final_coeffs[0] += one),
            "fri final coeff unchecked"
        );
        assert!(
            rejects(&|p| p.fri.queries[0][0].vals[0] += one),
            "fri query val[0] unchecked"
        );
        assert!(
            rejects(&|p| p.fri.queries[0][0].vals[1] += one),
            "fri query val[1] unchecked"
        );
        assert!(
            rejects(&|p| p.fri.queries[0][0].paths[0][0].elements[0] += one),
            "fri path unchecked"
        );
        // Both columns share one batched leaf — corrupting either must break it.
        assert!(rejects(&|p| p.opens[0].t[0] += one), "open.t[0] unchecked");
        assert!(
            rejects(&|p| p.opens[0].t[1] += one),
            "open.t[1] (batched) unchecked"
        );
        assert!(rejects(&|p| p.opens[0].h += one), "open.h unchecked");
        assert!(
            rejects(&|p| p.opens[0].group_paths[0][0].elements[0] += one),
            "group path unchecked"
        );
        assert!(
            rejects(&|p| p.opens[0].h_path[0].elements[0] += one),
            "open h_path unchecked"
        );
    }

    #[test]
    fn tampered_opening_and_ood_are_rejected() {
        let dir = std::env::temp_dir();
        let mut p = prove(&Fibonacci, &dir, 8, 3, 5, 40, 256).unwrap();
        p.opens[0].t[0] += F::ONE;
        assert!(
            !verify(&Fibonacci, &p, &[]),
            "tampered opening must be rejected"
        );
        let mut p2 = prove(&Fibonacci, &dir, 8, 3, 5, 40, 256).unwrap();
        p2.ood.hz += F::ONE;
        assert!(
            !verify(&Fibonacci, &p2, &[]),
            "tampered OOD evaluation must be rejected"
        );
    }
}
