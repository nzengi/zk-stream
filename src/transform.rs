//! Number-theoretic transforms, in core and out of core.
//!
//! The four-step (Bailey) algorithm factors a size-`N = n1·n2` transform into
//! many small transforms over the rows and columns of an `n1 × n2` matrix, with
//! a twiddle multiply between. Each small transform touches only one row or
//! column, so the working set is `O(√N)`, not `O(N)`. The in-core `four_step` is
//! proved bit-for-bit identical to a direct NTT; the out-of-core versions lay the
//! matrix on storage and stream tiles through a fixed RAM budget, so they can
//! transform an array far larger than RAM. Field arithmetic and the per-tile
//! transforms are borrowed from plonky2.

use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use plonky2::field::fft::fft;
use plonky2::field::goldilocks_field::GoldilocksField as F;
use plonky2::field::polynomial::PolynomialCoeffs;
use plonky2::field::types::{Field, Field64, PrimeField64};
use rayon::prelude::*;

use crate::io::{create, Flusher};

/// Direct size-`m` NTT (evaluations of the coefficient vector over the size-`m`
/// subgroup). `m` must be a power of two. Used for the per-tile transforms and
/// as the reference oracle.
pub fn ntt(v: Vec<F>) -> Vec<F> {
    fft(PolynomialCoeffs::new(v)).values
}

/// Split `n = 2^k` into `n1·n2` with the exponents as balanced as possible.
fn factor(n: usize) -> (usize, usize) {
    let k = n.trailing_zeros();
    let k1 = k / 2;
    (1usize << k1, 1usize << (k - k1))
}

/// The four-step NTT, computed in core. Produces exactly the same result as
/// [`ntt`] on the same input; the point is the access pattern, which the
/// out-of-core version exploits.
///
/// Layout convention (verified against the direct NTT):
/// - input  `x[k1 + n1·k2]`  — an `n1 × n2` matrix, column index `k2`;
/// - step 1: size-`n2` NTT of each row `k1`;
/// - step 2: multiply entry `(k1, j2)` by `ω_N^{k1·j2}`;
/// - step 3: size-`n1` NTT of each column `j2`;
/// - output `y[j2 + n2·j1]`.
pub fn four_step(x: &[F]) -> Vec<F> {
    let n = x.len();
    assert!(n.is_power_of_two());
    let log_n = n.trailing_zeros() as usize;
    let (n1, n2) = factor(n);
    let omega_n = F::primitive_root_of_unity(log_n);

    // Steps 1 & 2: row transforms, then twiddle. `a[k1·n2 + j2]`.
    let mut a = vec![F::ZERO; n];
    for k1 in 0..n1 {
        let row: Vec<F> = (0..n2).map(|k2| x[k1 + n1 * k2]).collect();
        let r = ntt(row);
        for (j2, &val) in r.iter().enumerate() {
            let twiddle = omega_n.exp_u64((k1 as u64) * (j2 as u64));
            a[k1 * n2 + j2] = val * twiddle;
        }
    }

    // Step 3: column transforms, written to the transposed output index.
    let mut y = vec![F::ZERO; n];
    for j2 in 0..n2 {
        let col: Vec<F> = (0..n1).map(|k1| a[k1 * n2 + j2]).collect();
        let r = ntt(col);
        for (j1, &val) in r.iter().enumerate() {
            y[j2 + n2 * j1] = val;
        }
    }
    y
}

// ===========================================================================
// Out-of-core four-step NTT
// ===========================================================================
//
// The matrix lives in a file of canonical `u64` little-endian field elements.
// Every step reads and writes contiguous rows, so the resident working set is a
// single tile, not the whole transform. The strided accesses of the in-core
// version are replaced by explicit out-of-core transposes.

#[inline]
pub(crate) fn elems_to_bytes(v: &[F], out: &mut [u8]) {
    for (e, chunk) in v.iter().zip(out.chunks_exact_mut(8)) {
        chunk.copy_from_slice(&e.to_canonical_u64().to_le_bytes());
    }
}

#[inline]
pub(crate) fn bytes_to_elems(buf: &[u8], out: &mut Vec<F>) {
    out.clear();
    for chunk in buf.chunks_exact(8) {
        let w = u64::from_le_bytes(chunk.try_into().unwrap());
        out.push(F::from_canonical_u64(w));
    }
}

/// Out-of-core transpose of a `rows × cols` matrix of `u64` (row-major) into a
/// `cols × rows` matrix in `dst`, moving `block × block` tiles so RAM use is
/// `O(block²)`.
fn transpose(src: &File, dst: &File, rows: usize, cols: usize, block: usize) -> io::Result<()> {
    let mut row_buf = vec![0u8; block * 8];
    let mut tile = vec![0u64; block * block];
    let mut col_buf = vec![0u8; block * 8];

    let mut wb = Flusher::new(dst);
    let mut i0 = 0;
    while i0 < rows {
        let bi = block.min(rows - i0);
        let mut j0 = 0;
        while j0 < cols {
            let bj = block.min(cols - j0);
            // Read tile rows from src.
            for i in 0..bi {
                let off = (((i0 + i) * cols + j0) * 8) as u64;
                let bytes = &mut row_buf[..bj * 8];
                src.read_exact_at(bytes, off)?;
                for (j, chunk) in bytes.chunks_exact(8).enumerate() {
                    tile[i * bj + j] = u64::from_le_bytes(chunk.try_into().unwrap());
                }
            }
            // Write transposed columns to dst (dst is cols × rows).
            for j in 0..bj {
                let dst_bytes = &mut col_buf[..bi * 8];
                for i in 0..bi {
                    dst_bytes[i * 8..i * 8 + 8].copy_from_slice(&tile[i * bj + j].to_le_bytes());
                }
                let off = (((j0 + j) * rows + i0) * 8) as u64;
                dst.write_all_at(dst_bytes, off)?;
            }
            wb.wrote((bi * bj * 8) as u64);
            j0 += bj;
        }
        i0 += bi;
    }
    Ok(())
}

/// For each contiguous row (length `row_len`) of a `num_rows × row_len` matrix,
/// transform it with a size-`row_len` NTT and, if `twiddle_for` is given,
/// multiply entry `(row, col)` by `ω_N^{row·col}`. Working set is one row.
fn ntt_rows(f: &File, num_rows: usize, row_len: usize, twiddle_for: Option<F>) -> io::Result<()> {
    // The rows are independent transforms, so a batch of them is read at once and
    // transformed across the cores. The batch is bounded (~256K elements) so the
    // resident set stays small and independent of `num_rows`.
    let batch = ((1usize << 18) / row_len).clamp(1, num_rows);
    let mut buf = vec![0u8; batch * row_len * 8];
    let mut wb = Flusher::new(f);
    let mut r0 = 0;
    while r0 < num_rows {
        let rb = batch.min(num_rows - r0);
        let off = ((r0 * row_len) * 8) as u64;
        f.read_exact_at(&mut buf[..rb * row_len * 8], off)?;
        buf[..rb * row_len * 8]
            .par_chunks_mut(row_len * 8)
            .enumerate()
            .for_each(|(i, rowbuf)| {
                let r = r0 + i;
                let elems: Vec<F> = rowbuf
                    .chunks_exact(8)
                    .map(|c| F::from_canonical_u64(u64::from_le_bytes(c.try_into().unwrap())))
                    .collect();
                let mut out = ntt(elems);
                if let Some(omega) = twiddle_for {
                    for (col, e) in out.iter_mut().enumerate() {
                        *e *= omega.exp_u64((r as u64) * (col as u64));
                    }
                }
                elems_to_bytes(&out, rowbuf);
            });
        f.write_all_at(&buf[..rb * row_len * 8], off)?;
        wb.wrote((rb * row_len * 8) as u64);
        r0 += rb;
    }
    Ok(())
}

/// The five out-of-core steps, operating on files whose `a` already holds the
/// input in `P[k2][k1]` (n2 × n1) row-major layout. Leaves the NTT result in
/// `a`, in final `y[j2 + n2·j1]` (n1 × n2) row-major layout.
fn transform_files(
    a: &File,
    b: &File,
    c: &File,
    n1: usize,
    n2: usize,
    omega_n: F,
    block: usize,
) -> io::Result<()> {
    transpose(a, b, n2, n1, block)?; // P (n2×n1) -> Q (n1×n2): row k1 contiguous
    ntt_rows(b, n1, n2, Some(omega_n))?; // steps 1&2: size-n2 row NTT + twiddle
    transpose(b, c, n1, n2, block)?; // Q (n1×n2) -> R (n2×n1): col j2 contiguous
    ntt_rows(c, n2, n1, None)?; // step 3: size-n1 column NTT
    transpose(c, a, n2, n1, block)?; // S (n2×n1) -> final (n1×n2)
    Ok(())
}

fn temp_files(dir: &Path, bytes: u64) -> io::Result<(PathBuf, PathBuf, PathBuf, File, File, File)> {
    // Unique per call so concurrent transforms (and parallel tests) never share
    // a scratch file.
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let id = SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let p = |name: &str| -> PathBuf { dir.join(format!("zkstream_{pid}_{id}_{name}.bin")) };
    let (fa, fb, fc) = (p("a"), p("b"), p("c"));
    let a = create(&fa, bytes)?;
    let b = create(&fb, bytes)?;
    let c = create(&fc, bytes)?;
    Ok((fa, fb, fc, a, b, c))
}

/// Compute the size-`n` NTT of `input` entirely out of core, holding at most
/// roughly `block²` elements resident at once. `dir` is where the temporary
/// matrix files live — point it at fast storage. Bit-for-bit identical to
/// [`ntt`]; the difference is the memory footprint.
pub fn four_step_ooc(input: &[F], dir: &Path, block: usize) -> io::Result<Vec<F>> {
    let n = input.len();
    assert!(n.is_power_of_two());
    let log_n = n.trailing_zeros() as usize;
    let (n1, n2) = factor(n);
    let omega_n = F::primitive_root_of_unity(log_n);
    let (fa, fb, fc, a, b, c) = temp_files(dir, (n * 8) as u64)?;

    // Write input: logical i = k1 + n1·k2 is already P[k2][k1] (n2 × n1) order.
    let mut buf = vec![0u8; n1 * 8];
    for k2 in 0..n2 {
        elems_to_bytes(&input[k2 * n1..k2 * n1 + n1], &mut buf);
        a.write_all_at(&buf, ((k2 * n1) * 8) as u64)?;
    }

    transform_files(&a, &b, &c, n1, n2, omega_n, block)?;

    let mut out = vec![F::ZERO; n];
    let mut row: Vec<F> = Vec::with_capacity(n2);
    let mut rbuf = vec![0u8; n2 * 8];
    for j1 in 0..n1 {
        a.read_exact_at(&mut rbuf, ((j1 * n2) * 8) as u64)?;
        bytes_to_elems(&rbuf, &mut row);
        out[j1 * n2..j1 * n2 + n2].copy_from_slice(&row);
    }
    for f in [&fa, &fb, &fc] {
        let _ = std::fs::remove_file(f);
    }
    Ok(out)
}

/// Out-of-core NTT of a size-`2^log_n` array whose elements come from `gen(i)`,
/// without ever holding the whole array in RAM: the input is streamed to disk,
/// transformed in tiles, and the result is reduced to a checksum streamed back.
/// Resident memory stays at roughly `block²` elements regardless of `log_n`.
///
/// Returns a position-weighted checksum of the output — enough to confirm a run
/// computed the same transform as the in-core reference.
pub fn ntt_ooc_streamed(
    dir: &Path,
    log_n: usize,
    block: usize,
    gen: impl Fn(usize) -> F,
) -> io::Result<u64> {
    let n = 1usize << log_n;
    let (n1, n2) = factor(n);
    let omega_n = F::primitive_root_of_unity(log_n);
    let (fa, fb, fc, a, b, c) = temp_files(dir, (n * 8) as u64)?;

    // Stream the generated input to `a` in P[k2][k1] (n2 × n1) row-major order.
    let mut buf = vec![0u8; n1 * 8];
    let mut row: Vec<F> = Vec::with_capacity(n1);
    for k2 in 0..n2 {
        row.clear();
        for k1 in 0..n1 {
            row.push(gen(k1 + n1 * k2));
        }
        elems_to_bytes(&row, &mut buf);
        a.write_all_at(&buf, ((k2 * n1) * 8) as u64)?;
    }

    transform_files(&a, &b, &c, n1, n2, omega_n, block)?;

    // Stream the result back (output index i = j1·n2 + j2 increases in order)
    // and reduce to a position-weighted checksum — a non-trivial witness that
    // the whole transform was computed, not just its sum.
    let mut acc = 0u128;
    let mut i = 0u128;
    let mut rbuf = vec![0u8; n2 * 8];
    for j1 in 0..n1 {
        a.read_exact_at(&mut rbuf, ((j1 * n2) * 8) as u64)?;
        for chunk in rbuf.chunks_exact(8) {
            let val = u128::from(u64::from_le_bytes(chunk.try_into().unwrap()));
            acc = (acc + val * (i + 1)) % u128::from(F::ORDER);
            i += 1;
        }
    }
    for f in [&fa, &fb, &fc] {
        let _ = std::fs::remove_file(f);
    }
    Ok(acc as u64)
}

/// Out-of-core NTT that **leaves the result on disk** at `out` (in natural
/// order, `2^log_n` little-endian `u64`s), instead of reducing it to a checksum.
/// This is what hands a transform's output to a later out-of-core stage — e.g. a
/// FRI prover that commits to the evaluations — without the array ever living in
/// RAM. Footprint is the same `O(block²)` as [`ntt_ooc_streamed`].
pub fn ntt_ooc_to_file(
    dir: &Path,
    out: &Path,
    log_n: usize,
    block: usize,
    gen: impl Fn(usize) -> F,
) -> io::Result<()> {
    let n = 1usize << log_n;
    let (n1, n2) = factor(n);
    let omega_n = F::primitive_root_of_unity(log_n);

    // `out` plays the role of scratch file `a` (transform_files leaves the result
    // there, already in natural order); `b`/`c` are private temporaries.
    let a = create(out, (n * 8) as u64)?;
    let (pb, pc, b, c) = {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let pb = dir.join(format!("zkntt_{pid}_{id}_b.bin"));
        let pc = dir.join(format!("zkntt_{pid}_{id}_c.bin"));
        let b = create(&pb, (n * 8) as u64)?;
        let c = create(&pc, (n * 8) as u64)?;
        (pb, pc, b, c)
    };

    // Stream the generated input to `a` in P[k2][k1] (n2 × n1) row-major order.
    let mut buf = vec![0u8; n1 * 8];
    let mut row: Vec<F> = Vec::with_capacity(n1);
    let mut wb = Flusher::new(&a);
    for k2 in 0..n2 {
        row.clear();
        for k1 in 0..n1 {
            row.push(gen(k1 + n1 * k2));
        }
        elems_to_bytes(&row, &mut buf);
        a.write_all_at(&buf, ((k2 * n1) * 8) as u64)?;
        wb.wrote((n1 * 8) as u64);
    }

    transform_files(&a, &b, &c, n1, n2, omega_n, block)?;
    for f in [&pb, &pc] {
        let _ = std::fs::remove_file(f);
    }
    Ok(())
}

/// Out-of-core **inverse** NTT, result on disk at `out` (natural order). Maps the
/// `2^log_n` evaluations from `gen` to the polynomial's coefficients — identical
/// to plonky2's `ifft`. Interpolation is the step a STARK needs to turn trace
/// columns (evaluations over a subgroup) into coefficients, out of core.
///
/// It reuses the verified forward transform via the identity
/// `ifft(v)[k] = fft(v)[(n−k) mod n] / n`: run the out-of-core forward NTT, then
/// stream one reindex-and-scale pass. No second transform to get right.
pub fn ifft_ooc_to_file(
    dir: &Path,
    out: &Path,
    log_n: usize,
    block: usize,
    gen: impl Fn(usize) -> F,
) -> io::Result<()> {
    let n = 1usize << log_n;
    let tmp = {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        dir.join(format!("zkifft_{}_{id}_fwd.bin", std::process::id()))
    };
    ntt_ooc_to_file(dir, &tmp, log_n, block, gen)?; // y = fft(v)
    let yf = File::open(&tmp)?;
    let of = create(out, (n * 8) as u64)?;
    let inv_n = F::from_canonical_u64(n as u64).inverse();

    // out[0] = y[0] / n.
    let mut b0 = [0u8; 8];
    yf.read_exact_at(&mut b0, 0)?;
    let y0 = F::from_canonical_u64(u64::from_le_bytes(b0)) * inv_n;
    of.write_all_at(&y0.to_canonical_u64().to_le_bytes(), 0)?;

    // out[k] = y[n−k] / n for k = 1..n. For a block of outputs [k, k+c) the
    // sources y[n−k .. n−k−c+1] are a contiguous descending run, so read the run
    // and write it reversed.
    let cz = (1usize << 16).min(n.max(2));
    let mut inbuf = vec![0u8; cz * 8];
    let mut outbuf = vec![0u8; cz * 8];
    let mut wb = Flusher::new(&of);
    let mut k = 1usize;
    while k < n {
        let c = cz.min(n - k);
        let s_lo = n - (k + c - 1); // smallest source index in this block
        yf.read_exact_at(&mut inbuf[..c * 8], (s_lo * 8) as u64)?;
        for t in 0..c {
            let src = c - 1 - t; // y[n−(k+t)] = inbuf[c−1−t]
            let v = F::from_canonical_u64(u64::from_le_bytes(
                inbuf[src * 8..src * 8 + 8].try_into().unwrap(),
            )) * inv_n;
            outbuf[t * 8..t * 8 + 8].copy_from_slice(&v.to_canonical_u64().to_le_bytes());
        }
        of.write_all_at(&outbuf[..c * 8], (k * 8) as u64)?;
        wb.wrote((c * 8) as u64);
        k += c;
    }
    let _ = std::fs::remove_file(&tmp);
    Ok(())
}

/// Out-of-core coset LDE with the **result on disk** at `out`: evaluate the
/// `2^log_n`-coefficient polynomial from `coeff_gen` over the coset
/// `shift·⟨ω⟩` of size `2^log_m`. The file form of [`lde_ooc_streamed`] (which
/// only returns a checksum) — what a streaming prover commits to. Footprint
/// `O(block²)`.
pub fn lde_ooc_to_file(
    dir: &Path,
    out: &Path,
    log_n: usize,
    log_m: usize,
    shift: F,
    block: usize,
    coeff_gen: impl Fn(usize) -> F,
) -> io::Result<()> {
    let n = 1usize << log_n;
    ntt_ooc_to_file(dir, out, log_m, block, |i| {
        if i < n {
            coeff_gen(i) * shift.exp_u64(i as u64)
        } else {
            F::ZERO // degree-<n polynomial padded to the size-2^log_m domain
        }
    })
}

/// Out-of-core **inverse** coset transform, result on disk at `out`: map the
/// `2^log_n` evaluations over the coset `shift·⟨ω⟩` back to coefficients —
/// identical to plonky2's `coset_ifft`. Used to interpolate a codeword that
/// lives on a coset (e.g. the composition) so it can be evaluated off-domain.
///
/// `coset_ifft(v) = ifft(v)` then divide coefficient `k` by `shift^k`.
pub fn coset_ifft_ooc_to_file(
    dir: &Path,
    out: &Path,
    log_n: usize,
    shift: F,
    block: usize,
    gen: impl Fn(usize) -> F,
) -> io::Result<()> {
    let n = 1usize << log_n;
    let tmp = {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        dir.join(format!("zkcift_{}_{id}.bin", std::process::id()))
    };
    ifft_ooc_to_file(dir, &tmp, log_n, block, gen)?;
    let tf = File::open(&tmp)?;
    let of = create(out, (n * 8) as u64)?;
    let inv_shift = shift.inverse();

    let cz = (1usize << 16).min(n);
    let mut buf = vec![0u8; cz * 8];
    let mut wb = Flusher::new(&of);
    let mut i = 0usize;
    let mut w = F::ONE; // inv_shift^i at the block start
    while i < n {
        let c = cz.min(n - i);
        tf.read_exact_at(&mut buf[..c * 8], (i * 8) as u64)?;
        for t in 0..c {
            let coeff = F::from_canonical_u64(u64::from_le_bytes(
                buf[t * 8..t * 8 + 8].try_into().unwrap(),
            )) * w;
            buf[t * 8..t * 8 + 8].copy_from_slice(&coeff.to_canonical_u64().to_le_bytes());
            w *= inv_shift;
        }
        of.write_all_at(&buf[..c * 8], (i * 8) as u64)?;
        wb.wrote((c * 8) as u64);
        i += c;
    }
    let _ = std::fs::remove_file(&tmp);
    Ok(())
}

/// Evaluate the polynomial whose `n` coefficients live in `coeffs_file`
/// (little-endian, natural order) at `x`, by streamed Horner from the top
/// coefficient down — `O(chunk)` memory regardless of degree. The out-of-domain
/// evaluations a streaming STARK sends.
pub fn eval_coeffs_file(coeffs_file: &Path, n: usize, x: F, chunk: usize) -> io::Result<F> {
    let f = File::open(coeffs_file)?;
    let mut acc = F::ZERO;
    let mut buf = vec![0u8; chunk * 8];
    let mut done = 0; // coefficients consumed, counting from the highest
    while done < n {
        let c = chunk.min(n - done);
        let start = n - done - c; // this block covers indices [start, start+c)
        f.read_exact_at(&mut buf[..c * 8], (start * 8) as u64)?;
        for t in (0..c).rev() {
            // Highest index first: Horner acc = acc·x + coeff.
            let coeff = F::from_canonical_u64(u64::from_le_bytes(
                buf[t * 8..t * 8 + 8].try_into().unwrap(),
            ));
            acc = acc * x + coeff;
        }
        done += c;
    }
    Ok(acc)
}

/// Streaming low-degree extension — the polynomial-extension step at the heart
/// of a STARK prover's commit phase, and usually its largest memory consumer.
///
/// Takes the `2^log_n` coefficients of a polynomial from `coeff_gen` and
/// evaluates it over a coset (shift `shift`) of the size-`2^log_m` subgroup,
/// `2^log_m ≥ 2^log_n` — a blow-up of `2^(log_m − log_n)`. The whole `2^log_m`
/// evaluation array (the expensive thing) never lives in RAM; the footprint is
/// the same `O(block²)` as [`ntt_ooc_streamed`].
///
/// A coset FFT is just the FFT of the coefficients pre-scaled by `shift^i`, so
/// this composes the coset scaling with the out-of-core NTT and the extension's
/// zero-padding into one streamed generator.
pub fn lde_ooc_streamed(
    dir: &Path,
    log_n: usize,
    log_m: usize,
    shift: F,
    block: usize,
    coeff_gen: impl Fn(usize) -> F,
) -> io::Result<u64> {
    assert!(log_m >= log_n);
    let n = 1usize << log_n;
    ntt_ooc_streamed(dir, log_m, block, |i| {
        if i < n {
            coeff_gen(i) * shift.exp_u64(i as u64)
        } else {
            F::ZERO // degree-<n polynomial padded out to the size-2^log_m domain
        }
    })
}
