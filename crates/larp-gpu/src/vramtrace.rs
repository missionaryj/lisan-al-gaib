//! `LARP_VRAM_TRACE`: which of the layer's driver calls the card's memory
//! grows in, for the memory the account of `crate::hostmem` names as in no
//! pool (the runtime's and the driver's own).
//!
//! Each traced call ([`scope`]) reads the system's count of the process's use
//! of the card's own memory (`QueryVideoMemoryInfo`, local segment group)
//! before and after itself and adds the difference to its site. Traced calls
//! run one at a time while the switch is on (a lock), so that two threads'
//! creations do not count into each other; a traced call inside another on
//! the same thread counts into the outer one. What grows outside every traced
//! call (command lists recording into their allocators, the driver's own
//! work, the title's pages) is the difference between the whole change and
//! the sites' sum. Every 30 seconds [`second`] writes the sums since the
//! start at info level.
//!
//! Off (the default) a traced call costs one relaxed load of a set flag.

use std::cell::Cell;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use windows::Win32::Graphics::Dxgi::*;

/// Where a traced call is.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum Site {
    GraphicsPipeline,
    ComputePipeline,
    StreamPipeline,
    CommandAllocator,
    CommandList,
    DescriptorHeap,
    QueryHeap,
    Heap,
    Texture,
    Buffer,
    Reserved,
    TileMapping,
    SwapChain,
    Ffx,
    Streamed,
}

const SITES: usize = 15;
const NAMES: [&str; SITES] = [
    "graphics pipelines",
    "compute pipelines",
    "stream pipelines",
    "command allocators",
    "command lists",
    "descriptor heaps",
    "query heaps",
    "heaps",
    "textures",
    "buffers",
    "reserved buffers",
    "tile mappings",
    "swap chain",
    "FidelityFX contexts",
    "streamed textures (the allocator's heaps)",
];

static DELTA: [AtomicI64; SITES] = [const { AtomicI64::new(0) }; SITES];
/// Of the traced calls the account counted bytes for right after
/// ([`counted`]): their growth less those bytes, and how many.
static OVER: [AtomicI64; SITES] = [const { AtomicI64::new(0) }; SITES];
static PAIRED: [AtomicU64; SITES] = [const { AtomicU64::new(0) }; SITES];
static CALLS: [AtomicU64; SITES] = [const { AtomicU64::new(0) }; SITES];
static LOCK: Mutex<()> = Mutex::new(());

struct Adapter(IDXGIAdapter3);
// SAFETY: DXGI adapters are free-threaded; only `QueryVideoMemoryInfo` is called.
unsafe impl Send for Adapter {}
// SAFETY: as above.
unsafe impl Sync for Adapter {}
static ADAPTER: OnceLock<Adapter> = OnceLock::new();
/// When the adapter was given, and the use then: what [`second`] counts from.
static BASE: OnceLock<(Instant, u64)> = OnceLock::new();

thread_local! {
    static INSIDE: Cell<bool> = const { Cell::new(false) };
    /// The last traced call's site and growth on this thread, for [`counted`].
    static LAST: Cell<Option<(usize, i64)>> = const { Cell::new(None) };
}

/// The account (`crate::hostmem`) counted `bytes` for what this thread
/// made last: paired with the traced call that made it, the rest of its
/// growth is the driver's own for it.
pub(crate) fn counted(bytes: u64) {
    if !on() {
        return;
    }
    if let Some((site, delta)) = LAST.with(Cell::take) {
        OVER[site].fetch_add(delta - bytes as i64, Relaxed);
        PAIRED[site].fetch_add(1, Relaxed);
    }
}

/// Whether `LARP_VRAM_TRACE` is set.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_VRAM_TRACE").is_some())
}

/// The host device's adapter, given once it is made (before any traced call
/// of the host's own making).
pub(crate) fn set_adapter(adapter: Option<&IDXGIAdapter3>) {
    if let (true, Some(a)) = (on(), adapter) {
        let _ = ADAPTER.set(Adapter(a.clone()));
        if let Some(now) = usage() {
            let _ = BASE.set((Instant::now(), now));
        }
        tracing::info!("video memory trace (LARP_VRAM_TRACE): on; traced creations run one at a time");
    }
}

fn usage() -> Option<u64> {
    let adapter = &ADAPTER.get()?.0;
    let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
    // SAFETY: a plain query that fills our structure.
    unsafe { adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info) }.ok()?;
    Some(info.CurrentUsage)
}

/// A traced call in progress: its growth is counted when it is dropped.
pub(crate) struct Scope {
    site: usize,
    start: u64,
    _lock: MutexGuard<'static, ()>,
}

/// Starts tracing a call at `site`; `None` while the switch is off, before
/// the adapter is known, or inside another traced call on this thread.
pub(crate) fn scope(site: Site) -> Option<Scope> {
    if !on() || INSIDE.with(Cell::get) {
        return None;
    }
    LAST.with(|l| l.set(None));
    ADAPTER.get()?;
    let lock = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let start = usage()?;
    INSIDE.with(|i| i.set(true));
    Some(Scope { site: site as usize, start, _lock: lock })
}

impl Drop for Scope {
    fn drop(&mut self) {
        INSIDE.with(|i| i.set(false));
        if let Some(now) = usage() {
            let delta = now as i64 - self.start as i64;
            DELTA[self.site].fetch_add(delta, Relaxed);
            CALLS[self.site].fetch_add(1, Relaxed);
            LAST.with(|l| l.set(Some((self.site, delta))));
        }
    }
}

/// Once a second: every 30 seconds, the sites' sums since the adapter was given.
pub(crate) fn second() {
    if !on() {
        return;
    }
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let Some(now) = usage() else { return };
    let Some(&(start, base)) = BASE.get() else { return };
    let secs = start.elapsed().as_secs();
    if secs < NEXT.load(Relaxed) {
        return;
    }
    NEXT.store(secs + 30, Relaxed);
    let mb = |b: i64| b as f64 / (1u64 << 20) as f64;
    let mut sites: Vec<(usize, i64)> = (0..SITES).map(|i| (i, DELTA[i].load(Relaxed))).collect();
    let traced: i64 = sites.iter().map(|s| s.1).sum();
    sites.sort_by_key(|s| -s.1.abs());
    let parts: Vec<String> = sites
        .iter()
        .filter(|s| CALLS[s.0].load(Relaxed) > 0)
        .map(|&(i, d)| format!("{} {:+.0} ({} calls)", NAMES[i], mb(d), CALLS[i].load(Relaxed)))
        .collect();
    let whole = now as i64 - base as i64;
    let over: Vec<String> = (0..SITES)
        .filter(|&i| PAIRED[i].load(Relaxed) > 0)
        .map(|i| format!("{} {:+.0} over {} made", NAMES[i], mb(OVER[i].load(Relaxed)), PAIRED[i].load(Relaxed)))
        .collect();
    tracing::info!(
        "video memory trace: the card's memory in use {:.0} MB, {:+.0} since the device was made {} s ago; in traced calls {:+.0}: {}; \
         outside them {:+.0}; beyond the bytes the account counted for them: {}",
        mb(now as i64),
        mb(whole),
        secs,
        mb(traced),
        if parts.is_empty() { "none".to_string() } else { parts.join(", ") },
        mb(whole - traced),
        if over.is_empty() { "none".to_string() } else { over.join(", ") }
    );
}
