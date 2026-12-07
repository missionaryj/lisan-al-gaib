//! Opt-in log of every time between the title's presents, for 1% lows and
//! stutter counts that the frame line's per-second average hides.
//!
//! `RUST_FRAME_TIMES=<path>`: a CSV with one row per presented title frame,
//! `seconds,ms`: seconds since the first present and the time since the
//! present before, in milliseconds. Rows are kept in memory and written once
//! a second at the frame line ([`flush`]), on the presenting thread; a
//! minute of 60 frames a second is about 50 KB.

use std::io::Write;
use std::sync::{Mutex, OnceLock};

struct Log {
    out: std::io::BufWriter<std::fs::File>,
    started: Option<std::time::Instant>,
    rows: Vec<(f64, f64)>,
}

fn log() -> Option<&'static Mutex<Log>> {
    static LOG: OnceLock<Option<Mutex<Log>>> = OnceLock::new();
    LOG.get_or_init(|| {
        let path = std::env::var_os("RUST_FRAME_TIMES")?;
        match std::fs::File::create(&path) {
            Ok(file) => {
                let mut out = std::io::BufWriter::new(file);
                let _ = writeln!(out, "seconds,ms");
                tracing::info!(path = %std::path::Path::new(&path).display(), "frame times: one row per presented frame");
                Some(Mutex::new(Log { out, started: None, rows: Vec::with_capacity(256) }))
            }
            Err(error) => {
                tracing::warn!(%error, "frame times: the file could not be made");
                None
            }
        }
    })
    .as_ref()
}

/// A title frame was presented at `now`, `interval` after the one before.
pub(crate) fn note(now: std::time::Instant, interval: std::time::Duration) {
    let Some(log) = log() else { return };
    let mut log = log.lock().unwrap_or_else(|e| e.into_inner());
    let started = *log.started.get_or_insert(now - interval);
    log.rows.push(((now - started).as_secs_f64(), interval.as_secs_f64() * 1e3));
}

/// Writes the rows noted since the last call.
pub(crate) fn flush() {
    let Some(log) = log() else { return };
    let mut log = log.lock().unwrap_or_else(|e| e.into_inner());
    let Log { out, rows, .. } = &mut *log;
    for (seconds, ms) in rows.drain(..) {
        let _ = writeln!(out, "{seconds:.4},{ms:.3}");
    }
    let _ = out.flush();
}
