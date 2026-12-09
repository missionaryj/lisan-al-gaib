//! Environment-variable feature flags for GPU CPU-overhead optimizations.
//! Every optimization defaults to ON; set `<FLAG>=0` or `<FLAG>=off` to
//! disable it for A/B testing without rebuilding.

use std::sync::OnceLock;

#[inline]
pub(crate) fn env_bool(cell: &OnceLock<bool>, var: &str, label: &str) -> bool {
    *cell.get_or_init(|| {
        let on = std::env::var_os(var)
            .is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("off"));
        tracing::info!(on, "perf: {label} ({var})");
        on
    })
}

#[inline]
pub(crate) fn fast_heap_tables() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_FAST_HEAP_TABLES", "fast heap table cache")
}

#[inline]
pub(crate) fn opt_copy_batch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_COPY_BATCH", "copy-upload batching & coalescing")
}

#[inline]
pub(crate) fn opt_view_mirror() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_VIEW_MIRROR", "descriptor view mirror fast path")
}

#[inline]
pub(crate) fn opt_list_reuse() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_LIST_REUSE", "command-list reset/recycle fast path")
}

#[inline]
pub(crate) fn opt_release_held() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_RELEASE_HELD",
        "non-blocking release_held + bounded COM reaper",
    )
}

/// Opt-in (`LARP_HEAP_COALESCE=1`): defaults to OFF because moving fed-heap
/// staging copies and arena allocations onto the single submit thread regresses
/// submission prep time and frame pacing without reducing copy-queue fence waits.
#[inline]
pub(crate) fn opt_heap_coalesce() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("LARP_HEAP_COALESCE")
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true"));
        tracing::info!(on, "perf: fed graphics heap mirror coalescing & overlap elimination (LARP_HEAP_COALESCE)");
        on
    })
}

/// The fed graphics heap is written by the CPU straight into the card's
/// memory, through a `D3D12_HEAP_TYPE_GPU_UPLOAD` heap the CPU maps
/// (`LARP_FED_GPU_UPLOAD=0` turns it off). Off where the device has no such
/// heaps (no resizable BAR), where the feed stages through upload arenas and
/// the copy queue as before.
///
/// The feed queues thousands of small `CopyBufferRegion`s a frame through the
/// staging arenas, and every host submission's graphics queue then waits on
/// the copy queue's fence for them: 0.85 ms a frame on a smooth 5 s window and
/// 2.1 ms on a choppy one, up to 124 ms, with the card standing idle. Writing
/// the bytes where they are read removes the copies, the arenas, and the
/// cross-queue wait whole.
#[inline]
pub(crate) fn fed_gpu_upload() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_FED_GPU_UPLOAD", "the fed graphics heap written by the CPU in the card's memory")
}

/// Streamed geometry's pieces are committed whole rather than mapped tile by
/// tile (`LARP_GEOMETRY_WHOLE=0` turns it off). Only where the card has
/// [`GEOMETRY_WHOLE_VRAM`] or more: the buffers are 256 MiB each and a drive
/// holds four.
///
/// A mapping is an operation on the graphics queue that the copy queue then
/// waits for (`Host::copies_behind_tiles`), so a piece taken or given back
/// stalls both queues: the profile showed 62.6 ms and 123.8 ms stretches of
/// "a submission sent and not begun, behind a wait for the copy queue" beside
/// "mip handles' copies" and "a submission not yet sent", at the moments the
/// title streams a new part of the map in.
#[inline]
pub(crate) fn geometry_whole() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_GEOMETRY_WHOLE", "streamed geometry's pieces committed whole, not mapped tile by tile")
}

/// The card memory, in bytes, from which [`geometry_whole`] is worth it: 16 GiB.
pub(crate) const GEOMETRY_WHOLE_VRAM: u64 = 16 << 30;
