//! Out-of-core Merkle commitment over Poseidon.
//!
//! The other half of a STARK's commit phase: hash the (out-of-core) evaluations
//! into a Merkle tree, holding only a chunk of one level in RAM at a time.
//! [`MerkleOoc`] keeps every level on disk so it can open authentication paths
//! (needed by FRI queries). Hashing is plonky2's Poseidon over Goldilocks, fanned
//! across the cores, with the I/O pipelined behind it.

use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use plonky2::field::goldilocks_field::GoldilocksField as F;
use plonky2::field::types::{Field, PrimeField64};
use plonky2::hash::hash_types::HashOut;
use plonky2::hash::poseidon::PoseidonHash;
use plonky2::plonk::config::Hasher;
use rayon::prelude::*;

use crate::io::{create, Flusher};

#[inline]
fn leaf_hash(x: F) -> HashOut<F> {
    PoseidonHash::hash_no_pad(&[x])
}

#[inline]
fn node_to_bytes(h: &HashOut<F>, out: &mut [u8]) {
    for (e, c) in h.elements.iter().zip(out.chunks_exact_mut(8)) {
        c.copy_from_slice(&e.to_canonical_u64().to_le_bytes());
    }
}

#[inline]
fn node_from_bytes(buf: &[u8]) -> HashOut<F> {
    let mut e = [F::ZERO; 4];
    for (slot, c) in e.iter_mut().zip(buf.chunks_exact(8)) {
        *slot = F::from_canonical_u64(u64::from_le_bytes(c.try_into().unwrap()));
    }
    HashOut { elements: e }
}

const NODE: usize = 32; // 4 × u64

/// In-core Merkle root over `m` leaves, used as the reference. `m` is a power of
/// two. Each leaf is `hash_no_pad([eval])`; internal nodes are `two_to_one`.
pub fn merkle_root_incore(leaves: &[F]) -> HashOut<F> {
    let mut level: Vec<HashOut<F>> = leaves.iter().map(|&x| leaf_hash(x)).collect();
    while level.len() > 1 {
        level = level
            .chunks_exact(2)
            .map(|p| PoseidonHash::two_to_one(p[0], p[1]))
            .collect();
    }
    level[0]
}

/// Write the `m` leaf hashes of `leaf_gen` into `dst`, a `chunk` of nodes at a
/// time.
fn write_leaves(
    dst: &File,
    m: usize,
    chunk: usize,
    leaf_gen: impl Fn(usize) -> F,
) -> io::Result<()> {
    let mut buf = vec![0u8; chunk * NODE];
    let mut wb = Flusher::new(dst);
    let mut written = 0;
    while written < m {
        let c = chunk.min(m - written);
        for i in 0..c {
            node_to_bytes(
                &leaf_hash(leaf_gen(written + i)),
                &mut buf[i * NODE..i * NODE + NODE],
            );
        }
        dst.write_all_at(&buf[..c * NODE], (written * NODE) as u64)?;
        wb.wrote((c * NODE) as u64);
        written += c;
    }
    Ok(())
}

/// A read → hash → write pipeline over `n` output items in `chunk`-sized
/// batches. A reader thread fetches the next batch and a writer thread drains the
/// previous one while the main thread hashes the current batch across the cores —
/// so the commit's I/O overlaps its Poseidon work instead of stalling the cores.
///
/// `in_stride`/`out_stride` are bytes per output item (input batch is read at
/// `off·in_stride`, output written at `off·out_stride`); `hash(in, out, c)` fills
/// `c` output items, in parallel. Bounded channels keep memory at `O(chunk)`.
fn pipe(
    src: &File,
    dst: &File,
    n: usize,
    chunk: usize,
    in_stride: usize,
    out_stride: usize,
    hash: impl Fn(&[u8], &mut [u8], usize),
) -> io::Result<()> {
    use std::sync::mpsc::sync_channel;
    let (tx_in, rx_in) = sync_channel::<(usize, usize, Vec<u8>)>(2);
    let (tx_out, rx_out) = sync_channel::<(usize, usize, Vec<u8>)>(2);
    std::thread::scope(|s| -> io::Result<()> {
        let reader = s.spawn(move || -> io::Result<()> {
            let mut off = 0;
            while off < n {
                let c = chunk.min(n - off);
                let mut ib = vec![0u8; c * in_stride];
                src.read_exact_at(&mut ib, (off * in_stride) as u64)?;
                if tx_in.send((off, c, ib)).is_err() {
                    break; // consumer gone (an error downstream)
                }
                off += c;
            }
            Ok(())
        });
        let writer = s.spawn(move || -> io::Result<()> {
            let mut wb = Flusher::new(dst);
            for (off, c, ob) in rx_out {
                dst.write_all_at(&ob[..c * out_stride], (off * out_stride) as u64)?;
                wb.wrote((c * out_stride) as u64);
            }
            Ok(())
        });
        for (off, c, ib) in rx_in {
            let mut ob = vec![0u8; c * out_stride];
            hash(&ib, &mut ob, c);
            if tx_out.send((off, c, ob)).is_err() {
                break;
            }
        }
        drop(tx_out); // signal the writer to finish
        writer.join().expect("writer panicked")?;
        reader.join().expect("reader panicked")?;
        Ok(())
    })
}

/// Like [`write_leaves`], but the leaves already live in `src` as little-endian
/// `u64` elements (a FRI layer's evaluation file, say). Reads a `chunk` of
/// elements per `pread` and hashes them, instead of one syscall per leaf — the
/// fast path when committing data that is already on disk. Pipelined so the I/O
/// overlaps the hashing.
fn write_leaves_from_file(dst: &File, src: &File, m: usize, chunk: usize) -> io::Result<()> {
    pipe(src, dst, m, chunk, 8, NODE, |in_ref, out_buf, c| {
        out_buf[..c * NODE]
            .par_chunks_mut(NODE)
            .enumerate()
            .for_each(|(i, slot)| {
                let x = F::from_canonical_u64(u64::from_le_bytes(
                    in_ref[i * 8..i * 8 + 8].try_into().unwrap(),
                ));
                node_to_bytes(&leaf_hash(x), slot);
            });
    })
}

/// Like [`write_leaves_from_file`], but the leaf at row `j` is the Poseidon hash
/// of one element drawn from *each* of `srcs` — a **batched** commitment to
/// several columns under a single tree. `srcs` are evaluation files of equal
/// length (little-endian `u64` elements). With one source this is bit-identical
/// to [`write_leaves_from_file`] (leaf = `hash_no_pad([x])`); with several it
/// commits a whole row at once, so committing `g` columns costs one tree's worth
/// of Poseidon work instead of `g`. Hashing stays parallel across the cores.
fn write_leaves_from_files(dst: &File, srcs: &[&File], m: usize, chunk: usize) -> io::Result<()> {
    let g = srcs.len();
    let mut inbufs = vec![vec![0u8; chunk * 8]; g];
    let mut out = vec![0u8; chunk * NODE];
    let mut wb = Flusher::new(dst);
    let mut off = 0;
    while off < m {
        let c = chunk.min(m - off);
        for (k, s) in srcs.iter().enumerate() {
            s.read_exact_at(&mut inbufs[k][..c * 8], (off * 8) as u64)?;
        }
        out[..c * NODE]
            .par_chunks_mut(NODE)
            .enumerate()
            .for_each(|(i, slot)| {
                let vals: Vec<F> = inbufs
                    .iter()
                    .map(|b| {
                        F::from_canonical_u64(u64::from_le_bytes(
                            b[i * 8..i * 8 + 8].try_into().unwrap(),
                        ))
                    })
                    .collect();
                node_to_bytes(&PoseidonHash::hash_no_pad(&vals), slot);
            });
        dst.write_all_at(&out[..c * NODE], (off * NODE) as u64)?;
        wb.wrote((c * NODE) as u64);
        off += c;
    }
    Ok(())
}

/// Reduce one Merkle level: `n` nodes in `src` -> `n/2` parents in `dst`.
fn reduce_level(src: &File, dst: &File, n: usize, chunk: usize) -> io::Result<()> {
    let pairs = n / 2;
    let c_per = (chunk / 2).max(1); // output parents per batch
    pipe(
        src,
        dst,
        pairs,
        c_per,
        2 * NODE,
        NODE,
        |in_ref, out_buf, c| {
            out_buf[..c * NODE]
                .par_chunks_mut(NODE)
                .enumerate()
                .for_each(|(k, slot)| {
                    let l = node_from_bytes(&in_ref[2 * k * NODE..2 * k * NODE + NODE]);
                    let r = node_from_bytes(&in_ref[(2 * k + 1) * NODE..(2 * k + 1) * NODE + NODE]);
                    node_to_bytes(&PoseidonHash::two_to_one(l, r), slot);
                });
        },
    )
}

/// An out-of-core Merkle tree that **retains every level on disk**, so it can
/// open authentication paths (needed by FRI queries), not just produce a root.
pub struct MerkleOoc {
    levels: Vec<PathBuf>, // levels[0] = leaves; last = the single root node
    log_m: usize,
    root: HashOut<F>,
}

impl MerkleOoc {
    /// Commit to `2^log_m` leaves from `leaf_gen`, keeping all levels.
    pub fn commit(
        dir: &Path,
        log_m: usize,
        chunk: usize,
        leaf_gen: impl Fn(usize) -> F,
    ) -> io::Result<Self> {
        Self::build(dir, log_m, chunk, |f0, m| {
            write_leaves(f0, m, chunk, leaf_gen)
        })
    }

    /// Fast path: commit to `2^log_m` leaves that already live in `src` as
    /// little-endian `u64` elements (e.g. a FRI layer's evaluation file). Reads
    /// the leaves a `chunk` at a time, one `pread` per chunk, rather than one
    /// syscall per leaf — what makes a commit of a layer bigger than RAM run at
    /// speed.
    pub fn commit_from_file(
        dir: &Path,
        log_m: usize,
        chunk: usize,
        src: &File,
    ) -> io::Result<Self> {
        Self::build(dir, log_m, chunk, |f0, m| {
            write_leaves_from_file(f0, src, m, chunk)
        })
    }

    /// Batched fast path: commit to `2^log_m` leaves where each leaf is the
    /// Poseidon hash of one element from every file in `srcs` (equal-length
    /// evaluation files). Commits several columns under one tree; with one source
    /// it is identical to [`commit_from_file`].
    pub fn commit_batched_from_files(
        dir: &Path,
        log_m: usize,
        chunk: usize,
        srcs: &[&File],
    ) -> io::Result<Self> {
        Self::build(dir, log_m, chunk, |f0, m| {
            write_leaves_from_files(f0, srcs, m, chunk)
        })
    }

    /// Shared tree construction: lay down level 0 via `fill`, then reduce level
    /// by level on disk. `fill(level0_file, m)` writes the `m` leaf hashes.
    fn build(
        dir: &Path,
        log_m: usize,
        chunk: usize,
        fill: impl FnOnce(&File, usize) -> io::Result<()>,
    ) -> io::Result<Self> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let tag = SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let m = 1usize << log_m;

        let mut levels = Vec::with_capacity(log_m + 1);
        let p0 = dir.join(format!("zkmt_{pid}_{tag}_l0.bin"));
        let f0 = create(&p0, (m * NODE) as u64)?;
        fill(&f0, m)?;
        levels.push(p0);

        let mut prev = f0;
        let mut n = m;
        let mut li = 1;
        while n > 1 {
            let pk = dir.join(format!("zkmt_{pid}_{tag}_l{li}.bin"));
            let fk = create(&pk, ((n / 2) * NODE) as u64)?;
            reduce_level(&prev, &fk, n, chunk)?;
            levels.push(pk);
            prev = fk;
            n /= 2;
            li += 1;
        }
        let mut rb = [0u8; NODE];
        prev.read_exact_at(&mut rb, 0)?;
        let root = node_from_bytes(&rb);
        Ok(Self {
            levels,
            log_m,
            root,
        })
    }

    pub fn root(&self) -> HashOut<F> {
        self.root
    }

    /// The authentication path for leaf `index`: the sibling node at each level.
    pub fn open(&self, mut index: usize) -> io::Result<Vec<HashOut<F>>> {
        let mut path = Vec::with_capacity(self.log_m);
        let mut buf = [0u8; NODE];
        for l in 0..self.log_m {
            let f = File::open(&self.levels[l])?;
            f.read_exact_at(&mut buf, ((index ^ 1) * NODE) as u64)?;
            path.push(node_from_bytes(&buf));
            index >>= 1;
        }
        Ok(path)
    }
}

impl Drop for MerkleOoc {
    fn drop(&mut self) {
        for p in &self.levels {
            let _ = std::fs::remove_file(p);
        }
    }
}

/// Verify a Merkle authentication path: recompute the root from `leaf` and
/// `path` and compare. `index` is the leaf position.
#[must_use]
pub fn verify_merkle_path(root: HashOut<F>, index: usize, leaf: F, path: &[HashOut<F>]) -> bool {
    verify_merkle_path_hashed(root, index, leaf_hash(leaf), path)
}

/// Verify a Merkle path from an already-hashed leaf — for a **batched** leaf, the
/// Poseidon hash of several columns' values at one row (see
/// [`MerkleOoc::commit_batched_from_files`]). [`verify_merkle_path`] is the
/// single-element case (`leaf_hash(x)`).
#[must_use]
pub fn verify_merkle_path_hashed(
    root: HashOut<F>,
    mut index: usize,
    leaf: HashOut<F>,
    path: &[HashOut<F>],
) -> bool {
    let mut node = leaf;
    for &sib in path {
        node = if index & 1 == 0 {
            PoseidonHash::two_to_one(node, sib)
        } else {
            PoseidonHash::two_to_one(sib, node)
        };
        index >>= 1;
    }
    node == root
}

/// Out-of-core Merkle root over `2^log_m` leaves drawn from `leaf_gen`, holding
/// at most `chunk` nodes resident. Identical to [`merkle_root_incore`] on the
/// same leaves; the difference is that the tree never lives in RAM.
pub fn merkle_root_ooc(
    dir: &Path,
    log_m: usize,
    chunk: usize,
    leaf_gen: impl Fn(usize) -> F,
) -> io::Result<HashOut<F>> {
    let m = 1usize << log_m;
    let bytes = (m * NODE) as u64;
    let (fa, fb, mut src, mut dst) = {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let fa = dir.join(format!("zkmerkle_{pid}_{id}_a.bin"));
        let fb = dir.join(format!("zkmerkle_{pid}_{id}_b.bin"));
        let a = create(&fa, bytes)?;
        let b = create(&fb, bytes)?;
        (fa, fb, a, b)
    };

    write_leaves(&src, m, chunk, leaf_gen)?;
    let mut n = m;
    while n > 1 {
        reduce_level(&src, &dst, n, chunk)?;
        std::mem::swap(&mut src, &mut dst);
        n /= 2;
    }
    let mut rb = [0u8; NODE];
    src.read_exact_at(&mut rb, 0)?;
    let root = node_from_bytes(&rb);
    let _ = std::fs::remove_file(&fa);
    let _ = std::fs::remove_file(&fb);
    Ok(root)
}
