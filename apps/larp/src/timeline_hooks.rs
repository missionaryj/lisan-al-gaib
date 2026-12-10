//! The title's waits, wakes and sleeps on the timeline (`LARP_TIMELINE`,
//! `larp_tracy::timeline`): its imports of them go through these, which
//! record an event and call on. Put in only when the timeline is asked for.

use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};

use larp_tracy::timeline::{self, kind};

type Handle = *mut c_void;

macro_rules! original {
    ($slot:ident, $ty:ty) => {{
        // SAFETY: the slot holds the bound import of this signature (set
        // before the title runs, never changed after).
        unsafe { std::mem::transmute::<usize, $ty>($slot.load(Ordering::Relaxed)) }
    }};
}

static WAIT_ONE: AtomicUsize = AtomicUsize::new(0);
static WAIT_ONE_EX: AtomicUsize = AtomicUsize::new(0);
static WAIT_MANY: AtomicUsize = AtomicUsize::new(0);
static SET_EVENT: AtomicUsize = AtomicUsize::new(0);
static RESET_EVENT: AtomicUsize = AtomicUsize::new(0);
static RELEASE_SEMAPHORE: AtomicUsize = AtomicUsize::new(0);
static RELEASE_MUTEX: AtomicUsize = AtomicUsize::new(0);
static SLEEP: AtomicUsize = AtomicUsize::new(0);
static CV_SLEEP: AtomicUsize = AtomicUsize::new(0);
static CV_WAKE_ALL: AtomicUsize = AtomicUsize::new(0);
static ENTER_CS: AtomicUsize = AtomicUsize::new(0);
static ACQUIRE_SRW: AtomicUsize = AtomicUsize::new(0);

extern "system" fn wait_one(h: Handle, ms: u32) -> u32 {
    timeline::ev(kind::WAIT_BEGIN, h as u64, u64::from(ms));
    let r = original!(WAIT_ONE, extern "system" fn(Handle, u32) -> u32)(h, ms);
    timeline::ev(kind::WAIT_END, h as u64, u64::from(r));
    r
}

extern "system" fn wait_one_ex(h: Handle, ms: u32, alertable: i32) -> u32 {
    timeline::ev(kind::WAIT_BEGIN, h as u64, u64::from(ms));
    let r = original!(WAIT_ONE_EX, extern "system" fn(Handle, u32, i32) -> u32)(h, ms, alertable);
    timeline::ev(kind::WAIT_END, h as u64, u64::from(r));
    r
}

extern "system" fn wait_many(n: u32, hs: *const Handle, all: i32, ms: u32) -> u32 {
    if timeline::on() {
        timeline::ev(kind::WAIT_MANY_BEGIN, u64::from(n), all as u64);
        for i in 0..n.min(64) as usize {
            // SAFETY: the title passes `n` handles.
            timeline::ev(kind::WAIT_HANDLE, unsafe { *hs.add(i) } as u64, i as u64);
        }
    }
    let r = original!(WAIT_MANY, extern "system" fn(u32, *const Handle, i32, u32) -> u32)(n, hs, all, ms);
    timeline::ev(kind::WAIT_MANY_END, u64::from(n), u64::from(r));
    r
}

extern "system" fn set_event(h: Handle) -> i32 {
    timeline::ev(kind::SET_EVENT, h as u64, 0);
    original!(SET_EVENT, extern "system" fn(Handle) -> i32)(h)
}

extern "system" fn reset_event(h: Handle) -> i32 {
    timeline::ev(kind::RESET_EVENT, h as u64, 0);
    original!(RESET_EVENT, extern "system" fn(Handle) -> i32)(h)
}

extern "system" fn release_semaphore(h: Handle, count: i32, previous: *mut i32) -> i32 {
    timeline::ev(kind::RELEASE_SEMAPHORE, h as u64, count as u64);
    original!(RELEASE_SEMAPHORE, extern "system" fn(Handle, i32, *mut i32) -> i32)(h, count, previous)
}

extern "system" fn release_mutex(h: Handle) -> i32 {
    timeline::ev(kind::RELEASE_MUTEX, h as u64, 0);
    original!(RELEASE_MUTEX, extern "system" fn(Handle) -> i32)(h)
}

extern "system" fn sleep(ms: u32) {
    timeline::ev(kind::SLEEP_BEGIN, u64::from(ms), 0);
    original!(SLEEP, extern "system" fn(u32))(ms);
    timeline::ev(kind::SLEEP_END, u64::from(ms), 0);
}

extern "system" fn cv_sleep(cv: *mut c_void, cs: *mut c_void, ms: u32) -> i32 {
    timeline::ev(kind::CV_SLEEP_BEGIN, cv as u64, cs as u64);
    let r = original!(CV_SLEEP, extern "system" fn(*mut c_void, *mut c_void, u32) -> i32)(cv, cs, ms);
    timeline::ev(kind::CV_SLEEP_END, cv as u64, r as u64);
    r
}

extern "system" fn cv_wake_all(cv: *mut c_void) {
    timeline::ev(kind::CV_WAKE_ALL, cv as u64, 0);
    original!(CV_WAKE_ALL, extern "system" fn(*mut c_void))(cv);
}

/// Ticks of the time stamp counter over which a lock's taking is recorded.
fn slow() -> u64 {
    // About 20 µs at 4.5 GHz.
    90_000
}

extern "system" fn enter_cs(cs: *mut c_void) {
    if !timeline::on() {
        return original!(ENTER_CS, extern "system" fn(*mut c_void))(cs);
    }
    let t = timeline::now();
    original!(ENTER_CS, extern "system" fn(*mut c_void))(cs);
    let took = timeline::now() - t;
    if took > slow() {
        timeline::ev(kind::CS_SLOW, cs as u64, took);
    }
}

extern "system" fn acquire_srw(lock: *mut c_void) {
    if !timeline::on() {
        return original!(ACQUIRE_SRW, extern "system" fn(*mut c_void))(lock);
    }
    let t = timeline::now();
    original!(ACQUIRE_SRW, extern "system" fn(*mut c_void))(lock);
    let took = timeline::now() - t;
    if took > slow() {
        timeline::ev(kind::SRW_SLOW, lock as u64, took);
    }
}

/// Puts the hooks in `image`'s import slots, if the timeline is asked for.
pub(crate) fn install(image: &larp_loader::LoadedImage) {
    if timeline::wanted().is_none() {
        return;
    }
    let table: [(&str, &AtomicUsize, usize); 12] = [
        ("WaitForSingleObject", &WAIT_ONE, wait_one as usize),
        ("WaitForSingleObjectEx", &WAIT_ONE_EX, wait_one_ex as usize),
        ("WaitForMultipleObjects", &WAIT_MANY, wait_many as usize),
        ("SetEvent", &SET_EVENT, set_event as usize),
        ("ResetEvent", &RESET_EVENT, reset_event as usize),
        ("ReleaseSemaphore", &RELEASE_SEMAPHORE, release_semaphore as usize),
        ("ReleaseMutex", &RELEASE_MUTEX, release_mutex as usize),
        ("Sleep", &SLEEP, sleep as usize),
        ("SleepConditionVariableCS", &CV_SLEEP, cv_sleep as usize),
        ("WakeAllConditionVariable", &CV_WAKE_ALL, cv_wake_all as usize),
        ("EnterCriticalSection", &ENTER_CS, enter_cs as usize),
        ("AcquireSRWLockExclusive", &ACQUIRE_SRW, acquire_srw as usize),
    ];
    let mut hooked = Vec::new();
    for (name, slot, hook) in table {
        // The title does not run yet: the slot and the original are set together.
        match image.hook_import_exact(name, hook) {
            Ok(Some(original)) => {
                slot.store(original, Ordering::Relaxed);
                hooked.push(name);
            }
            Ok(None) => {}
            Err(e) => eprintln!("larp: timeline: {name} not hooked: {e}"),
        }
    }
    println!("timeline       the title's {} hooked: {}", hooked.len(), hooked.join(", "));
}
