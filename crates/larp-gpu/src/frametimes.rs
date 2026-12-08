//! Opt-in log of every time between the title's presents, for 1% lows and
//! stutter counts that the frame line's per-second average hides.
//!
//! `RUST_FRAME_TIMES=<path>`: a CSV with one row per presented title frame,
//! `seconds,ms,prep_ms,gpu_wait_ms,copy_ms,draws,compiled,loaded`: seconds
//! since the first present and the time since the present before, in
//! milliseconds; then what that frame cost the layer: ms preparing
//! submissions, ms waiting for the card, ms copying title memory, draws, and
//! host pipelines the driver compiled and loaded from its library (by any
//! thread; a compile in a hitch frame is a pipeline it waited for); then ms
//! in each place and stage of the submit path (`crate::submitzones`, by any
//! thread, so a frame's places can add up to more than the frame). Rows are
//! kept in memory and written once
//! a second at the frame line ([`flush`]), on the presenting thread; a
//! minute of 60 frames a second is about 50 KB.

use std::io::Write;
use std::sync::{Mutex, OnceLock};

struct Log {
    out: std::io::BufWriter<std::fs::File>,
    started: Option<std::time::Instant>,
    rows: Vec<(f64, f64, [u64; 6], [u64; P])>,
    /// The counters at the last present: [`RESET`] ones go back to 0 at each
    /// [`flush`] (the frame line takes them), the rest only grow.
    last: [u64; 6],
    /// The places' times at the last present (they only grow).
    last_places: [u64; P],
}

const P: usize = crate::submitzones::PLACES;

/// Which of the counters given to [`note`] the frame line sets back to 0.
const RESET: [bool; 6] = [true, true, true, false, false, false];

fn log() -> Option<&'static Mutex<Log>> {
    static LOG: OnceLock<Option<Mutex<Log>>> = OnceLock::new();
    LOG.get_or_init(|| {
        let path = std::env::var_os("RUST_FRAME_TIMES")?;
        match std::fs::File::create(&path) {
            Ok(file) => {
                let mut out = std::io::BufWriter::new(file);
                let _ = writeln!(
                    out,
                    "seconds,ms,prep_ms,gpu_wait_ms,copy_ms,draws,compiled,loaded,{}",
                    crate::submitzones::NAMES.join(",")
                );
                tracing::info!(path = %std::path::Path::new(&path).display(), "frame times: one row per presented frame");
                Some(Mutex::new(Log { out, started: None, rows: Vec::with_capacity(256), last: [0; 6], last_places: [0; P] }))
            }
            Err(error) => {
                tracing::warn!(%error, "frame times: the file could not be made");
                None
            }
        }
    })
    .as_ref()
}

/// A title frame was presented at `now`, `interval` after the one before;
/// `counters` are where the layer's counters stand now (µs preparing, µs
/// waiting for the card, µs copying, draws, compiled, loaded).
pub(crate) fn note(now: std::time::Instant, interval: std::time::Duration, counters: [u64; 6]) {
    let Some(log) = log() else { return };
    let mut log = log.lock().unwrap_or_else(|e| e.into_inner());
    let started = *log.started.get_or_insert(now - interval);
    let delta = std::array::from_fn(|i| counters[i].saturating_sub(log.last[i]));
    log.last = counters;
    let places = crate::submitzones::spent();
    let in_places = std::array::from_fn(|i| places[i].saturating_sub(log.last_places[i]));
    log.last_places = places;
    log.rows.push(((now - started).as_secs_f64(), interval.as_secs_f64() * 1e3, delta, in_places));
}

/// Whether frame times are logged (so the caller can skip reading counters).
pub(crate) fn on() -> bool {
    log().is_some()
}

/// Writes the rows noted since the last call.
pub(crate) fn flush() {
    let Some(log) = log() else { return };
    let mut log = log.lock().unwrap_or_else(|e| e.into_inner());
    let Log { out, rows, last, .. } = &mut *log;
    for (seconds, ms, d, places) in rows.drain(..) {
        let [prep, gpu, copy] = [d[0], d[1], d[2]].map(|us| us as f64 / 1e3);
        let _ = write!(out, "{seconds:.4},{ms:.3},{prep:.2},{gpu:.2},{copy:.2},{},{},{}", d[3], d[4], d[5]);
        for us in places {
            let _ = write!(out, ",{:.2}", us as f64 / 1e3);
        }
        let _ = writeln!(out);
    }
    for (i, reset) in RESET.iter().enumerate() {
        if *reset {
            last[i] = 0;
        }
    }
    let _ = out.flush();
}
