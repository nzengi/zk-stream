//! Shared disk infrastructure: scratch-file creation and writeback control.
//!
//! The out-of-core code spills to files on fast storage. `create` makes a sized
//! scratch file; `Flusher` bounds the dirty page-cache a long streaming write
//! leaves behind so a tight memory cgroup does not OOM on it.

use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::io::AsRawFd;
use std::path::Path;

/// Create (or truncate) `path` and size it to `bytes`, opened read+write.
pub(crate) fn create(path: &Path, bytes: u64) -> io::Result<File> {
    let f = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)?;
    f.set_len(bytes)?;
    Ok(f)
}

/// Bounds the dirty page-cache that a long streaming write leaves behind. Every
/// ~64 MiB written, push the file's data to disk and drop its pages from cache.
///
/// Without this, transforming an array far larger than RAM piles up dirty pages
/// that a tight memory cgroup counts against the process — and with swap off it
/// cannot reclaim them until they are written, so the run OOMs even though the
/// heap footprint is flat. Flushing as we go keeps the resident page-cache, and
/// thus the cgroup footprint, bounded regardless of the transform's size.
/// Best-effort: syscall failures are ignored.
pub(crate) struct Flusher<'a> {
    f: &'a File,
    since: u64,
}

impl<'a> Flusher<'a> {
    pub(crate) fn new(f: &'a File) -> Self {
        Self { f, since: 0 }
    }

    /// Record `bytes` just written; flush and evict once enough has accumulated.
    #[inline]
    pub(crate) fn wrote(&mut self, bytes: u64) {
        const FLUSH_BYTES: u64 = 64 << 20;
        self.since += bytes;
        if self.since >= FLUSH_BYTES {
            self.flush();
        }
    }

    fn flush(&mut self) {
        let _ = self.f.sync_data();
        // posix_fadvise len 0 means "to end of file": drop the whole file's
        // now-clean pages from cache.
        unsafe {
            libc::posix_fadvise(self.f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
        }
        self.since = 0;
    }
}
