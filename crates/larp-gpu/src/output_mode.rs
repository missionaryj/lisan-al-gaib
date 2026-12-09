//! The size of the window's picture, apart from the sizes of the display planes composited
//! into it: a 1080p scene can carry a 4K interface plane (the title's Series S preset draws
//! its interface at 3840x2160 whatever it renders).
//!
//! Ported from larpcity/larp 3bde102 (yyc160: an output size chosen in the settings keeps
//! the swap chain at that size) and b274006 (ZerefDragnee1l: a cap on the size picked
//! without one, there for the Series S preset at 1080p). Here the cap is the monitor's own
//! size, for any preset: a picture larger than the screen is drawn, generated between
//! (frame generation) and presented at its size, and then shrunk by the system to the
//! screen. `LARP_PRESENT_CAP=0` leaves the picture at the largest plane's size, as before.
use std::sync::OnceLock;

type Size = (u32, u32);
static SELECTED: OnceLock<Size> = OnceLock::new();

/// The output size chosen in the settings (`LARP_RESOLUTION`, `settings.ini`): set at launch
/// only, as the title's resolution setting takes a restart.
pub fn set_present_size(width: u32, height: u32) {
    if width != 0 && height != 0 {
        let _ = SELECTED.set((width, height));
    }
}

fn capped() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var("LARP_PRESENT_CAP").is_ok_and(|v| matches!(v.trim(), "0" | "off")))
}

/// The picture's size for a first plane of size `scene` with the planes `overlays` over it,
/// on a monitor of `monitor` pixels where it is known.
pub(crate) fn for_planes(scene: Size, overlays: impl Iterator<Item = Size>, monitor: Option<Size>) -> Size {
    resolve(SELECTED.get().copied(), monitor.filter(|_| capped()), scene, overlays)
}

fn resolve(selected: Option<Size>, monitor: Option<Size>, scene: Size, overlays: impl Iterator<Item = Size>) -> Size {
    if let Some(size) = selected {
        return size;
    }
    let (w, h) = overlays.fold(scene, |(w, h), (x, y)| (w.max(x), h.max(y)));
    match monitor {
        // Shrunk to fit, its shape kept, never below the scene's own size along both sides
        // (a scene larger than the screen is the title's choice, presented as it is).
        Some((mw, mh)) if mw > 0 && mh > 0 && (w > mw || h > mh) && (w, h) != scene => {
            let s = (f64::from(mw) / f64::from(w)).min(f64::from(mh) / f64::from(h));
            let fit = (((f64::from(w) * s).round() as u32).max(1), ((f64::from(h) * s).round() as u32).max(1));
            if fit.0 < scene.0 && fit.1 < scene.1 { scene } else { fit }
        }
        _ => (w, h),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HD: Size = (1920, 1080);
    const UHD: Size = (3840, 2160);

    #[test]
    fn a_chosen_output_size_holds_through_menus_gameplay_and_hud_toggles() {
        for output in [HD, (2560, 1440), UHD] {
            for (scene, planes) in [(UHD, &[][..]), (HD, &[UHD][..]), (HD, &[][..])] {
                assert_eq!(resolve(Some(output), Some(HD), scene, planes.iter().copied()), output);
            }
        }
    }

    #[test]
    fn without_a_monitor_the_largest_plane_sizes_the_picture() {
        assert_eq!(resolve(None, None, (1280, 720), [].into_iter()), (1280, 720));
        assert_eq!(resolve(None, None, HD, [UHD].into_iter()), UHD);
        assert_eq!(resolve(None, None, (1920, 1200), [(2560, 1080)].into_iter()), (2560, 1200));
    }

    #[test]
    fn a_4k_interface_plane_on_a_1080p_monitor_gives_a_1080p_picture() {
        assert_eq!(resolve(None, Some(HD), HD, [UHD].into_iter()), HD);
        assert_eq!(resolve(None, Some((2560, 1440)), HD, [UHD].into_iter()), (2560, 1440));
        assert_eq!(resolve(None, Some(UHD), HD, [UHD].into_iter()), UHD);
        // Smaller than the screen: as before.
        assert_eq!(resolve(None, Some(HD), (1280, 720), [].into_iter()), (1280, 720));
    }

    #[test]
    fn a_scene_larger_than_the_monitor_is_kept() {
        assert_eq!(resolve(None, Some(HD), UHD, [].into_iter()), UHD);
        assert_eq!(resolve(None, Some(HD), (2560, 1440), [UHD].into_iter()), (2560, 1440));
    }
}
