//! The disk that holds the base, when it fills up.
//!
//! The engine appends to its log, then writes into its files through memory. Without room, the first fails: what the disk
//! holds is then unknown, and the base answers nothing until it is opened again. The second kills the process.
//!
//! So a write asks for room before it starts. When there is none it is refused, and nothing of it was written; what is
//! read is still read, and the next write goes through once there is room again.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::neo4j::Unavailable;

const MO: u64 = 1024 * 1024;

/// What stays free: for the write under way, for the log to go into the files, and to close.
const GARDE: u64 = 256 * MO;

pub(super) struct Disque {
    garde: AtomicU64,
    /// What the last write found, to say it once.
    plein: AtomicBool,
}

impl Default for Disque {
    fn default() -> Self {
        Self {
            garde: AtomicU64::new(GARDE),
            plein: AtomicBool::new(false),
        }
    }
}

impl Disque {
    /// Whether there is room for a write in the files of this base.
    pub(super) fn de_la_place(&self, base: &Path) -> Result<(), Unavailable> {
        let garde = self.garde.load(Ordering::Relaxed);
        // A disk that does not say how much it has left is taken for one that has enough.
        let libre = libre(base).unwrap_or(u64::MAX);
        let (left, kept) = (libre / MO, garde / MO);
        let plein = libre < garde;
        if self.plein.swap(plein, Ordering::Relaxed) != plein {
            let base = base.display();
            match plein {
                true => {
                    tracing::error!(%base, left, kept, "the disk of the base is full (MB): nothing is written any more")
                }
                false => tracing::info!(%base, left, kept, "the disk of the base has room again"),
            }
        }
        match plein {
            true => Err(Unavailable::NoRoom { left, kept }),
            false => Ok(()),
        }
    }

    /// A test hook: this much has to stay free.
    #[cfg(any(test, feature = "mock-store"))]
    pub(super) fn garder(&self, octets: u64) {
        self.garde.store(octets, Ordering::Relaxed);
    }
}

#[cfg(unix)]
fn libre(base: &Path) -> Option<u64> {
    let disque = rustix::fs::statvfs(base).ok()?;
    disque.f_bavail.checked_mul(disque.f_frsize)
}

#[cfg(not(unix))]
fn libre(_: &Path) -> Option<u64> {
    None
}
