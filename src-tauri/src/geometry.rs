//! Pure overlay window geometry for the attached Pinned Questions wing.
//!
//! The copilot overlay is a single native window. When the wing opens the
//! window grows to the left by the wing width and shifts its x left so the
//! card's right edge stays fixed (including the Full preset). All sizes here
//! are logical pixels unless a `_phys` suffix / `WorkArea` is used.

use serde::{Deserialize, Serialize};

pub const WING_WIDTH_LOGICAL: f64 = 328.0;
pub const TRANSCRIPT_WIDTH_LOGICAL: f64 = 330.0;
pub const MAX_PANEL_COMBINED_RATIO: f64 = 0.72;
pub const MIN_PANEL_WIDTH_LOGICAL: f64 = 220.0;
pub const COLLAPSED_WIDTH: f64 = 280.0;
pub const COLLAPSED_HEIGHT: f64 = 44.0;
/// A win32/tauri work area in physical pixels: (x, y, width, height).
pub type WorkArea = (i32, i32, u32, u32);

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MonitorInfo {
    pub work: WorkArea,
    pub scale: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Placement {
    /// Window = [wing][card]; the card right edge stays fixed when the wing opens.
    Outer,
}

impl Placement {
    pub fn as_str(self) -> &'static str {
        match self {
            Placement::Outer => "outer",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LayoutRequest {
    pub preset: String,
    pub collapsed: bool,
    pub wing_open: bool,
    pub right_open: bool,
    pub os_maximized: bool,
    /// Saved copilot card anchor, physical pixels (top-left of the card).
    pub anchor: (i32, i32),
    pub monitors: Vec<MonitorInfo>,
    pub primary: Option<WorkArea>,
    pub fallback_scale: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ComputedGeometry {
    pub placement: Placement,
    pub collapsed: bool,
    pub card_w: f64,
    pub card_h: f64,
    pub wing_w: f64,
    pub right_w: f64,
    pub scale: f64,
    /// Native window rect in physical pixels: (x, y, width, height).
    pub window_rect: (i32, i32, u32, u32),
    /// Corrected card anchor in physical pixels (after clamping on-screen).
    pub anchor: (i32, i32),
    /// Physical distance from the window's left edge to the card's left edge.
    pub wing_offset: i32,
}

pub fn overlay_base_size_logical(preset: &str, collapsed: bool) -> (f64, f64) {
    if collapsed {
        return (COLLAPSED_WIDTH, COLLAPSED_HEIGHT);
    }
    match preset {
        "s" => (420.0, 260.0),
        "m" => (540.0, 330.0),
        "l" => (640.0, 420.0),
        "xl" => (720.0, 500.0),
        "full" => (960.0, 640.0),
        _ => (540.0, 330.0),
    }
}

pub fn intersect_area(a: WorkArea, b: WorkArea) -> i64 {
    let ax2 = a.0 as i64 + a.2 as i64;
    let ay2 = a.1 as i64 + a.3 as i64;
    let bx2 = b.0 as i64 + b.2 as i64;
    let by2 = b.1 as i64 + b.3 as i64;
    let w = (ax2.min(bx2) - (a.0 as i64).max(b.0 as i64)).max(0);
    let h = (ay2.min(by2) - (a.1 as i64).max(b.1 as i64)).max(0);
    w * h
}

/// A window that covers nearly the whole work area counts as maximized even
/// if the OS does not report the maximized flag (e.g. snapped/tiled).
pub fn is_near_maximized(win_w_phys: f64, win_h_phys: f64, work: WorkArea) -> bool {
    let w = work.2.max(1) as f64;
    let h = work.3.max(1) as f64;
    win_w_phys >= w * 0.92 && win_h_phys >= h * 0.92
}

fn choose_monitor(
    anchor: (i32, i32),
    card_w: f64,
    card_h: f64,
    monitors: &[MonitorInfo],
    primary: Option<WorkArea>,
    fallback_scale: f64,
) -> Option<MonitorInfo> {
    if monitors.is_empty() {
        return None;
    }
    let mut best: Option<(i64, MonitorInfo)> = None;
    for m in monitors {
        let s = m.scale.max(0.1);
        let rect = (
            anchor.0,
            anchor.1,
            (card_w * s).round().max(1.0) as u32,
            (card_h * s).round().max(1.0) as u32,
        );
        let inter = intersect_area(rect, m.work);
        if inter > 0 && best.map(|(area, _)| inter > area).unwrap_or(true) {
            best = Some((inter, *m));
        }
    }
    if let Some((_, m)) = best {
        return Some(m);
    }
    if let Some(p) = primary {
        if let Some(m) = monitors.iter().find(|m| m.work == p) {
            return Some(*m);
        }
    }
    monitors
        .iter()
        .copied()
        .max_by(|a, b| a.scale.partial_cmp(&b.scale).unwrap_or(std::cmp::Ordering::Equal))
        .or_else(|| {
            if fallback_scale > 0.0 {
                monitors.first().copied()
            } else {
                None
            }
        })
}

fn clamp_rect_into(
    x: i32,
    y: i32,
    w: u32,
    h: u32,
    work: Option<WorkArea>,
) -> (i32, i32) {
    let Some(area) = work else {
        return (x, y);
    };
    let min_x = area.0 as i64;
    let min_y = area.1 as i64;
    let max_x = min_x + (area.2 as i64 - w as i64).max(0);
    let max_y = min_y + (area.3 as i64 - h as i64).max(0);
    (
        (x as i64).clamp(min_x, max_x) as i32,
        (y as i64).clamp(min_y, max_y) as i32,
    )
}

pub fn compute_layout(req: &LayoutRequest) -> ComputedGeometry {
    let (card_w, card_h) = overlay_base_size_logical(&req.preset, req.collapsed);
    let fallback_scale = if req.fallback_scale > 0.1 {
        req.fallback_scale
    } else {
        1.0
    };
    let chosen = choose_monitor(
        req.anchor,
        card_w,
        card_h,
        &req.monitors,
        req.primary,
        fallback_scale,
    );
    let scale = chosen.map(|m| m.scale).unwrap_or(fallback_scale).max(0.1);
    let work = chosen.map(|m| m.work);

    // The pinned wing always opens as an attached outer panel (window expands
    // left, card right edge stays fixed) — including Full / maximized.
    let placement = Placement::Outer;

    let wing_open = req.wing_open && !req.collapsed;
    let right_open = req.right_open && !req.collapsed;
    let wing_w = if wing_open { WING_WIDTH_LOGICAL } else { 0.0 };
    let right_w = if right_open {
        TRANSCRIPT_WIDTH_LOGICAL.min(card_w * 0.86)
    } else {
        0.0
    };

    let win_w_logical = card_w + wing_w;
    let win_h_logical = card_h;
    let win_w_phys = (win_w_logical * scale).round().max(1.0) as u32;
    let win_h_phys = (win_h_logical * scale).round().max(1.0) as u32;
    let wing_offset = if wing_w > 0.0 {
        (wing_w * scale).round() as i32
    } else {
        0
    };
    let desired_x = req.anchor.0 - wing_offset;
    let desired_y = req.anchor.1;
    let (final_x, final_y) = clamp_rect_into(desired_x, desired_y, win_w_phys, win_h_phys, work);

    ComputedGeometry {
        placement,
        collapsed: req.collapsed,
        card_w,
        card_h,
        wing_w,
        right_w,
        scale,
        window_rect: (final_x, final_y, win_w_phys, win_h_phys),
        anchor: (final_x + wing_offset, final_y),
        wing_offset,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(preset: &str, wing: bool, right: bool) -> LayoutRequest {
        LayoutRequest {
            preset: preset.into(),
            collapsed: false,
            wing_open: wing,
            right_open: right,
            os_maximized: false,
            anchor: (500, 200),
            monitors: vec![MonitorInfo {
                work: (0, 0, 1920, 1040),
                scale: 1.0,
            }],
            primary: Some((0, 0, 1920, 1040)),
            fallback_scale: 1.0,
        }
    }

    #[test]
    fn base_sizes_match_overlay_presets() {
        assert_eq!(overlay_base_size_logical("s", false), (420.0, 260.0));
        assert_eq!(overlay_base_size_logical("m", false), (540.0, 330.0));
        assert_eq!(overlay_base_size_logical("l", false), (640.0, 420.0));
        assert_eq!(overlay_base_size_logical("xl", false), (720.0, 500.0));
        assert_eq!(overlay_base_size_logical("full", false), (960.0, 640.0));
        assert_eq!(overlay_base_size_logical("m", true), (280.0, 44.0));
    }

    #[test]
    fn outer_wing_expands_left_and_keeps_card_anchor() {
        let closed = compute_layout(&req("m", false, false));
        assert_eq!(closed.placement, Placement::Outer);
        assert_eq!(closed.window_rect, (500, 200, 540, 330));
        assert_eq!(closed.anchor, (500, 200));
        assert_eq!(closed.wing_w, 0.0);

        let open = compute_layout(&req("m", true, false));
        assert_eq!(open.placement, Placement::Outer);
        assert_eq!(open.wing_w, WING_WIDTH_LOGICAL);
        // Window grows left by 328 and shifts x left; the card anchor (its
        // left edge, and therefore the card's right edge too) is unchanged.
        assert_eq!(open.window_rect, (500 - 328, 200, 540 + 328, 330));
        assert_eq!(open.anchor, (500, 200));
        assert_eq!(open.wing_offset, 328);
    }

    #[test]
    fn outer_wing_clamps_into_work_area_and_reports_corrected_anchor() {
        let mut r = req("m", true, false);
        r.anchor = (100, 200);
        let g = compute_layout(&r);
        assert_eq!(g.window_rect.0, 0);
        assert_eq!(g.window_rect.2, 868);
        assert_eq!(g.anchor.0, 328);
        // Without wing, the same anchor fits at x=100.
        let mut r2 = req("m", false, false);
        r2.anchor = (100, 200);
        assert_eq!(compute_layout(&r2).anchor, (100, 200));
    }

    #[test]
    fn dpi_scales_window_and_wing_offset() {
        let mut r = req("m", true, false);
        r.monitors = vec![MonitorInfo {
            work: (0, 0, 3840, 2080),
            scale: 2.0,
        }];
        r.primary = Some((0, 0, 3840, 2080));
        r.fallback_scale = 2.0;
        r.anchor = (1000, 400);
        let g = compute_layout(&r);
        assert_eq!(g.scale, 2.0);
        assert_eq!(g.wing_offset, 656);
        assert_eq!(g.window_rect, (344, 400, (540 + 328) * 2, 660));
        assert_eq!(g.anchor, (1000, 400));
    }

    #[test]
    fn full_preset_opens_outward_like_other_presets() {
        let closed = compute_layout(&req("full", false, false));
        assert_eq!(closed.placement, Placement::Outer);
        assert_eq!(closed.window_rect, (500, 200, 960, 640));

        let open = compute_layout(&req("full", true, false));
        assert_eq!(open.placement, Placement::Outer);
        assert_eq!(open.window_rect, (500 - 328, 200, 960 + 328, 640));
        assert_eq!(open.wing_w, 328.0);
        assert_eq!(open.anchor, (500, 200));
        assert_eq!(open.wing_offset, 328);
    }

    #[test]
    fn maximized_window_still_opens_outward() {
        let mut r = req("m", true, false);
        r.os_maximized = true;
        let g = compute_layout(&r);
        assert_eq!(g.placement, Placement::Outer);
        assert_eq!(g.window_rect, (500 - 328, 200, 540 + 328, 330));
        assert_eq!(g.anchor, (500, 200));
    }

    #[test]
    fn right_panel_width_is_capped_inside_card() {
        let open = compute_layout(&req("m", false, true));
        assert_eq!(open.placement, Placement::Outer);
        assert_eq!(open.right_w, 330.0);
        // Window width is unchanged by the right panel (it overlays the card).
        assert_eq!(open.window_rect, (500, 200, 540, 330));

        let both = compute_layout(&req("full", true, true));
        assert_eq!(both.wing_w, 328.0);
        assert_eq!(both.right_w, 330.0);
        assert_eq!(both.window_rect, (500 - 328, 200, 960 + 328, 640));
    }

    #[test]
    fn collapsed_overlay_never_keeps_the_wing_open() {
        let mut r = req("m", true, true);
        r.collapsed = true;
        let g = compute_layout(&r);
        assert_eq!(g.placement, Placement::Outer);
        assert_eq!(g.window_rect, (500, 200, 280, 44));
        assert_eq!(g.wing_w, 0.0);
        assert_eq!(g.right_w, 0.0);
        assert_eq!(g.wing_offset, 0);
    }

    #[test]
    fn monitor_choice_prefers_the_display_under_the_card() {
        let left = MonitorInfo {
            work: (-1920, 0, 1920, 1040),
            scale: 1.0,
        };
        let main = MonitorInfo {
            work: (0, 0, 1920, 1040),
            scale: 1.0,
        };
        let mut r = req("m", true, false);
        r.monitors = vec![main, left];
        r.primary = Some(main.work);
        r.anchor = (-800, 200);
        let g = compute_layout(&r);
        assert_eq!(g.window_rect, (-800 - 328, 200, 868, 330));
        // Off-screen anchor snaps onto the primary monitor.
        r.anchor = (9000, 9000);
        let g = compute_layout(&r);
        assert_eq!(g.window_rect.2, 868);
        assert!(g.window_rect.0 + g.window_rect.2 as i32 <= 1920);
    }
}
