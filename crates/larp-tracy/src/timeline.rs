//! A timeline of a few seconds of play, for finding what a frame waits on:
//! `LARP_TIMELINE=<file>` records, from `LARP_TIMELINE_AT` seconds after
//! the start (default 80) for `LARP_TIMELINE_SECS` (default 4), every
//! [`crate::zone!`]'s start and end (with `LARP_TIMELINE_FINE=1` also
//! [`crate::zone_fine!`]'s), the title's waits, wakes and sleeps (its
//! imports, hooked by the runner) and the layer's own marks ([`ev`]), each
//! with the time stamp counter and the thread; then writes them, the zone
//! names and the threads' names to the file. Read with
//! `tools/timeline_chain.py`. Unset, every call here is one relaxed load.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};

/// One event: the time stamp counter, the thread, the kind ([`kind`]) and
/// two words whose meaning the kind gives.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Ev {
    pub t: u64,
    pub tid: u32,
    pub kind: u32,
    pub a: u64,
    pub b: u64,
}

/// What an [`Ev`] is; `a` and `b` in brackets.
pub mod kind {
    /// A zone starts (its name's address, length) / ends (its name's address).
    pub const ZONE_BEGIN: u32 = 1;
    pub const ZONE_END: u32 = 2;
    /// The title's `WaitForSingleObject(Ex)` starts (handle, timeout ms) / returns (handle, result).
    pub const WAIT_BEGIN: u32 = 10;
    pub const WAIT_END: u32 = 11;
    /// `WaitForMultipleObjects` starts (count, wait all; one WAIT_HANDLE per handle) / returns (count, result).
    pub const WAIT_MANY_BEGIN: u32 = 12;
    pub const WAIT_HANDLE: u32 = 13;
    pub const WAIT_MANY_END: u32 = 14;
    /// The title sets an event (handle), releases a semaphore (handle, count), a mutex (handle), resets an event (handle).
    pub const SET_EVENT: u32 = 20;
    pub const RELEASE_SEMAPHORE: u32 = 21;
    pub const RELEASE_MUTEX: u32 = 22;
    pub const RESET_EVENT: u32 = 23;
    /// The title's `Sleep` starts (ms) / ends.
    pub const SLEEP_BEGIN: u32 = 30;
    pub const SLEEP_END: u32 = 31;
    /// `SleepConditionVariableCS` starts (variable, section) / returns (variable, result); `WakeAllConditionVariable` (variable).
    pub const CV_SLEEP_BEGIN: u32 = 40;
    pub const CV_SLEEP_END: u32 = 41;
    pub const CV_WAKE_ALL: u32 = 42;
    /// An `EnterCriticalSection` / `AcquireSRWLockExclusive` that took more than 20 µs (lock, ticks it took); stamped at its end.
    pub const CS_SLOW: u32 = 50;
    pub const SRW_SLOW: u32 = 51;
    /// The layer sets an event of the title's (handle): a fence reached.
    pub const LAYER_SET_EVENT: u32 = 60;
    /// The title asks for an event at a fence value (event, value); the layer moves a fence (fence, value).
    pub const FENCE_ASK: u32 = 61;
    pub const FENCE_SET: u32 = 62;
    /// The title's Present starts (planes) / returns.
    pub const PRESENT_BEGIN: u32 = 70;
    pub const PRESENT_END: u32 = 71;
    /// The title's ExecuteCommandLists starts (queue, lists) / returns.
    pub const EXECUTE_BEGIN: u32 = 72;
    pub const EXECUTE_END: u32 = 73;
    /// The title's queue Signal (fence, value) and Wait (fence, value).
    pub const QUEUE_SIGNAL: u32 = 74;
    pub const QUEUE_WAIT: u32 = 75;
    /// The title resets a list (list, this thread's cycles so far) / closes one (list, cycles).
    pub const LIST_RESET: u32 = 80;
    pub const LIST_CLOSE: u32 = 81;
}

const CAP: usize = 1 << 23;
static ON: AtomicBool = AtomicBool::new(false);
static FINE: AtomicBool = AtomicBool::new(false);
static NEXT: AtomicUsize = AtomicUsize::new(0);
static BUF: AtomicPtr<Ev> = AtomicPtr::new(std::ptr::null_mut());
static NAMES: Mutex<Vec<(u32, String)>> = Mutex::new(Vec::new());

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentThreadId() -> u32;
    fn GetCurrentThread() -> *mut core::ffi::c_void;
    fn QueryThreadCycleTime(thread: *mut core::ffi::c_void, cycles: *mut u64) -> i32;
}

/// The cycles this thread has run so far (`QueryThreadCycleTime`).
pub fn cycles() -> u64 {
    let mut c = 0;
    // SAFETY: the pseudo handle of this thread and a place for the count.
    unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut c) };
    c
}

/// The time stamp counter.
#[inline(always)]
pub fn now() -> u64 {
    // SAFETY: an instruction every x86-64 has.
    unsafe { core::arch::x86_64::_rdtsc() }
}

/// Whether events are being recorded now.
#[inline(always)]
pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// Whether [`crate::zone_fine!`]'s zones are recorded too.
#[inline(always)]
pub fn fine() -> bool {
    FINE.load(Ordering::Relaxed) && on()
}

/// Records an event of `kind` on this thread, if recording.
#[inline(always)]
pub fn ev(kind: u32, a: u64, b: u64) {
    if on() {
        put(now(), kind, a, b);
    }
}

/// Records an event stamped `t` (taken earlier with [`now`]).
#[inline(always)]
pub fn ev_at(t: u64, kind: u32, a: u64, b: u64) {
    if on() {
        put(t, kind, a, b);
    }
}

#[inline(never)]
fn put(t: u64, kind: u32, a: u64, b: u64) {
    let i = NEXT.fetch_add(1, Ordering::Relaxed);
    let buf = BUF.load(Ordering::Relaxed);
    if i < CAP && !buf.is_null() {
        // SAFETY: a slot of the buffer, taken by this thread alone.
        unsafe { buf.add(i).write(Ev { t, tid: GetCurrentThreadId(), kind, a, b }) };
    }
}

/// Names this thread in the timeline's file (the layer's threads; the
/// title's are named by their own descriptions).
pub fn thread_name(name: &str) {
    if BUF.load(Ordering::Relaxed).is_null() {
        return;
    }
    // SAFETY: a plain query.
    let tid = unsafe { GetCurrentThreadId() };
    let mut names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    if !names.iter().any(|(t, _)| *t == tid) {
        names.push((tid, name.to_owned()));
    }
}

/// The file `LARP_TIMELINE` names, if any.
pub fn wanted() -> Option<std::path::PathBuf> {
    std::env::var_os("LARP_TIMELINE").filter(|v| !v.is_empty()).map(Into::into)
}

/// Starts the recording's timer if `LARP_TIMELINE` is set (once, before
/// the title runs).
pub fn init() {
    let Some(path) = wanted() else { return };
    let secs = |name: &str, default: f64| std::env::var(name).ok().and_then(|v| v.trim().parse::<f64>().ok()).unwrap_or(default);
    let (at, length) = (secs("LARP_TIMELINE_AT", 80.0), secs("LARP_TIMELINE_SECS", 4.0));
    FINE.store(std::env::var("LARP_TIMELINE_FINE").is_ok_and(|v| v.trim() == "1"), Ordering::Relaxed);
    let buf: &'static mut [Ev] = Box::leak(vec![Ev { t: 0, tid: 0, kind: 0, a: 0, b: 0 }; CAP].into_boxed_slice());
    BUF.store(buf.as_mut_ptr(), Ordering::Relaxed);
    let _ = std::thread::Builder::new().name("larp timeline".into()).spawn(move || {
        std::thread::sleep(std::time::Duration::from_secs_f64(at));
        let (t0, i0) = (now(), std::time::Instant::now());
        ON.store(true, Ordering::Relaxed);
        std::thread::sleep(std::time::Duration::from_secs_f64(length));
        ON.store(false, Ordering::Relaxed);
        let (t1, i1) = (now(), std::time::Instant::now());
        std::thread::sleep(std::time::Duration::from_millis(100));
        let per_second = (t1 - t0) as f64 / (i1 - i0).as_secs_f64();
        match write(&path, per_second) {
            Ok(n) => eprintln!("larp: timeline: {n} events written to {}", path.display()),
            Err(e) => eprintln!("larp: timeline: not written to {}: {e}", path.display()),
        }
    });
}

/// The file: `LTL1`, ticks a second (f64), the event count (u64), the
/// events; the zone names (count u32; address u64, length u32, bytes);
/// the threads' names (count u32; thread u32, length u32, UTF-8 bytes).
fn write(path: &std::path::Path, per_second: f64) -> std::io::Result<usize> {
    use std::io::Write;
    let n = NEXT.load(Ordering::Relaxed).min(CAP);
    let buf = BUF.load(Ordering::Relaxed);
    // SAFETY: the first `n` slots were written; recording has stopped.
    let events = unsafe { std::slice::from_raw_parts(buf, n) };
    let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
    out.write_all(b"LTL1")?;
    out.write_all(&per_second.to_le_bytes())?;
    out.write_all(&(n as u64).to_le_bytes())?;
    for e in events {
        out.write_all(&e.t.to_le_bytes())?;
        out.write_all(&e.tid.to_le_bytes())?;
        out.write_all(&e.kind.to_le_bytes())?;
        out.write_all(&e.a.to_le_bytes())?;
        out.write_all(&e.b.to_le_bytes())?;
    }
    let mut zones: Vec<(u64, u64)> = events.iter().filter(|e| e.kind == kind::ZONE_BEGIN).map(|e| (e.a, e.b)).collect();
    zones.sort_unstable();
    zones.dedup();
    out.write_all(&(zones.len() as u32).to_le_bytes())?;
    for (ptr, len) in zones {
        // SAFETY: the address and length of a `&'static str` literal.
        let name = unsafe { std::slice::from_raw_parts(ptr as *const u8, len as usize) };
        out.write_all(&ptr.to_le_bytes())?;
        out.write_all(&(len as u32).to_le_bytes())?;
        out.write_all(name)?;
    }
    let mut tids: Vec<u32> = events.iter().map(|e| e.tid).collect();
    tids.sort_unstable();
    tids.dedup();
    let named = NAMES.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let threads: Vec<(u32, String)> = tids
        .into_iter()
        .map(|tid| {
            let label = named.iter().find(|(t, _)| *t == tid).map(|(_, n)| n.clone());
            let name = match (description(tid), label) {
                (Some(d), Some(l)) if d != l => format!("{d} / {l}"),
                (Some(d), _) => d,
                (None, Some(l)) => l,
                (None, None) => String::new(),
            };
            (tid, name)
        })
        .collect();
    out.write_all(&(threads.len() as u32).to_le_bytes())?;
    for (tid, name) in threads {
        out.write_all(&tid.to_le_bytes())?;
        out.write_all(&(name.len() as u32).to_le_bytes())?;
        out.write_all(name.as_bytes())?;
    }
    out.flush()?;
    Ok(n)
}

/// A thread's description (`SetThreadDescription`), if it has one.
fn description(tid: u32) -> Option<String> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn OpenThread(access: u32, inherit: i32, tid: u32) -> *mut core::ffi::c_void;
        fn CloseHandle(h: *mut core::ffi::c_void) -> i32;
        fn GetThreadDescription(h: *mut core::ffi::c_void, out: *mut *mut u16) -> i32;
        fn LocalFree(p: *mut core::ffi::c_void) -> *mut core::ffi::c_void;
    }
    const THREAD_QUERY_LIMITED_INFORMATION: u32 = 0x0800;
    // SAFETY: plain queries; the description is freed as documented.
    unsafe {
        let h = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, tid);
        if h.is_null() {
            return None;
        }
        let mut text: *mut u16 = std::ptr::null_mut();
        let ok = GetThreadDescription(h, &mut text) >= 0 && !text.is_null();
        CloseHandle(h);
        if !ok {
            return None;
        }
        let mut len = 0;
        while *text.add(len) != 0 {
            len += 1;
        }
        let name = String::from_utf16_lossy(std::slice::from_raw_parts(text, len));
        LocalFree(text.cast());
        (!name.is_empty()).then_some(name)
    }
}

/// A begin event now and its end (the next kind) when dropped, if recording.
#[must_use = "the end is recorded when this is dropped"]
pub struct Span(u32);

/// [`Span`] of `begin` (whose end is `begin + 1`) with words `a`, `b`.
#[inline(always)]
pub fn span(begin: u32, a: u64, b: u64) -> Span {
    if on() {
        put(now(), begin, a, b);
        Span(begin + 1)
    } else {
        Span(0)
    }
}

impl Drop for Span {
    #[inline(always)]
    fn drop(&mut self) {
        if self.0 != 0 {
            ev(self.0, 0, 0);
        }
    }
}
