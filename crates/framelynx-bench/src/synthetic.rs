//! Programmatic synthetic UI scenes for reproducible benchmarks and numerical parity tests.

use framelynx::{
    ColorKey, CompiledTemplate, FrameBuffer, GrayImage, PixelFormat, Rect, TemplateCompileOpts,
    apply_color_key_to_gray, resize_gray_lanczos3, stamp_digits_5x7_gray,
};

/// Color key for the amber status badge in [`SyntheticDashboard`].
pub const AMBER_BADGE_KEY: ColorKey = ColorKey::new([185, 115, 45], 28);
/// Color key for the cyan progress bar in [`SyntheticDashboard`].
pub const PROGRESS_BAR_KEY: ColorKey = ColorKey::new([48, 172, 224], 25);

/// Complete synthetic desktop UI scene with known ground-truth bounding boxes.
#[derive(Debug)]
pub struct SyntheticDashboard {
    /// Full BGRA frame (e.g. `1280×960` or `1920×1080`).
    pub frame: FrameBuffer,
    /// Primary 64×48 UI action card template.
    pub primary_card: CompiledTemplate,
    /// Exact ground-truth bounding box of `primary_card`.
    pub primary_card_rect: Rect,
    /// Large 120×60 toolbar banner template (exercises 1/4 pyramid).
    pub large_banner: CompiledTemplate,
    /// Exact ground-truth bounding box of `large_banner`.
    pub large_banner_rect: Rect,
    /// Scaled-variant template (rendered at `1.1×` inside the scene).
    pub scaled_icon: CompiledTemplate,
    /// Exact ground-truth bounding box of the `1.1×` rendered icon.
    pub scaled_icon_rect: Rect,
    /// Color-keyed amber badge template (scene also includes a same-shape magenta decoy).
    pub amber_badge: CompiledTemplate,
    /// Exact ground-truth bounding box of the amber badge.
    pub amber_badge_rect: Rect,
    /// Repeated 32×24 list-item icon template (for `match_all`).
    pub list_icon: CompiledTemplate,
    /// Ground-truth placements of all repeated `list_icon` occurrences.
    pub list_icon_rects: Vec<Rect>,
    /// Progress bar ROI (65% filled).
    pub progress_bar_roi: Rect,
    /// Numeric counter ROI containing `"128450"` in 5×7 light-on-dark bitmap font.
    pub counter_roi: Rect,
}

/// Generates a deterministic patterned UI card texture (`variant`: 0=cross+box, 1=X decoy, 2=stripes, 3=diamond).
#[must_use]
pub fn make_ui_pattern(w: u32, h: u32, variant: u8) -> GrayImage {
    let mut img = GrayImage::new(w, h);
    img.pixels.fill(44);
    for y in 0..h {
        for x in 0..w {
            if x == 3 || x == w.saturating_sub(4) || y == 3 || y == h.saturating_sub(4) {
                img.set(x, y, 232);
                continue;
            }
            if x > 3 && x < w.saturating_sub(4) && y > 3 && y < h.saturating_sub(4) {
                img.set(x, y, 86);
            }
            match variant {
                0 => {
                    if (x as i32 - w as i32 / 2).abs() <= 2 || (y as i32 - h as i32 / 2).abs() <= 2
                    {
                        img.set(x, y, 245);
                    }
                    if (8..=15).contains(&x) && (8..=15).contains(&y) {
                        img.set(x, y, 18);
                    }
                }
                1 => {
                    let dx = (x as f32 / w.max(1) as f32) - (y as f32 / h.max(1) as f32);
                    let dx2 = (x as f32 / w.max(1) as f32) + (y as f32 / h.max(1) as f32) - 1.0;
                    if dx.abs() < 0.08 || dx2.abs() < 0.08 {
                        img.set(x, y, 244);
                    }
                }
                2 => {
                    if y % 6 < 2 && x > 6 && x < w.saturating_sub(6) {
                        img.set(x, y, 238);
                    }
                }
                _ => {
                    let cx = (x as i32 - w as i32 / 2).abs();
                    let cy = (y as i32 - h as i32 / 2).abs();
                    if cx + cy <= (w.min(h) as i32 / 3) && cx + cy >= (w.min(h) as i32 / 5) {
                        img.set(x, y, 240);
                    }
                    if x % 11 == 0 && y > 6 && y < h.saturating_sub(6) {
                        img.set(x, y, 24);
                    }
                }
            }
        }
    }
    img
}

fn set_bgra(fb: &mut FrameBuffer, x: u32, y: u32, r: u8, g: u8, b: u8) {
    if x >= fb.width() || y >= fb.height() {
        return;
    }
    let off = ((y as usize) * (fb.width() as usize) + (x as usize)) * 4;
    if let Some(slot) = fb.as_bytes_mut().get_mut(off..off + 4) {
        slot.copy_from_slice(&[b, g, r, 255]);
    }
}

fn blit_gray_to_bgra(fb: &mut FrameBuffer, src: &GrayImage, ox: u32, oy: u32) {
    for y in 0..src.height {
        for x in 0..src.width {
            let v = src.get(x, y);
            set_bgra(fb, ox + x, oy + y, v, v, v);
        }
    }
}

fn make_badge_bgra(color: [u8; 3]) -> FrameBuffer {
    let mut fb = FrameBuffer::new(32, 32, PixelFormat::Bgra8);
    for y in 0..32u32 {
        for x in 0..32u32 {
            set_bgra(&mut fb, x, y, 224, 218, 206);
        }
    }
    for y in 5..27u32 {
        for x in 5..27u32 {
            let dx = x as i32 - 16;
            let dy = y as i32 - 16;
            if dx * dx + dy * dy <= 72 {
                set_bgra(&mut fb, x, y, color[0], color[1], color[2]);
            }
        }
    }
    fb
}

fn blit_bgra(dst: &mut FrameBuffer, src: &FrameBuffer, ox: u32, oy: u32) {
    let sw = src.width();
    let sh = src.height();
    let dw = dst.width();
    for y in 0..sh {
        for x in 0..sw {
            let soff = ((y * sw + x) * 4) as usize;
            let doff = (((oy + y) * dw + (ox + x)) * 4) as usize;
            if let (Some(sp), Some(dp)) = (
                src.as_bytes().get(soff..soff + 4),
                dst.as_bytes_mut().get_mut(doff..doff + 4),
            ) {
                dp.copy_from_slice(sp);
            }
        }
    }
}

/// Builds a synthetic desktop dashboard of size `width × height` (minimum `640×480`).
#[must_use]
pub fn build_synthetic_dashboard(width: u32, height: u32) -> SyntheticDashboard {
    let w = width.max(640);
    let h = height.max(480);
    let mut fb = FrameBuffer::new(w, h, PixelFormat::Bgra8);

    // Subtle dark desktop gradient + structural grid + bright flat modal panel.
    for y in 0..h {
        for x in 0..w {
            let base = ((x / 16 + y / 16) % 28 + 26) as u8;
            let grid = if x % 80 == 0 || y % 80 == 0 { 12 } else { 0 };
            let v = base.saturating_add(grid);
            set_bgra(&mut fb, x, y, v, v.saturating_add(2), v.saturating_add(5));
        }
    }
    // Bright flat modal box (stress-tests CCORR flat-background defense).
    for y in 60..220u32 {
        for x in 60..340u32 {
            set_bgra(&mut fb, x, y, 224, 224, 224);
        }
    }

    // 1. Primary UI card + 2 isomorphic decoys (same outer border, different inner geometry).
    let card_gray = make_ui_pattern(64, 48, 0);
    let decoy_a = make_ui_pattern(64, 48, 1);
    let decoy_b = make_ui_pattern(64, 48, 2);
    blit_gray_to_bgra(&mut fb, &decoy_a, 380, 90);
    blit_gray_to_bgra(&mut fb, &decoy_b, 480, 90);
    let primary_card_rect = Rect::new(w - 220, h - 180, 64, 48);
    blit_gray_to_bgra(
        &mut fb,
        &card_gray,
        primary_card_rect.x,
        primary_card_rect.y,
    );

    // 2. Large 120×60 banner (triggers 1/4 pyramid coarse scan).
    let banner_gray = make_ui_pattern(120, 60, 3);
    let large_banner_rect = Rect::new(w / 2 - 60, h / 2 - 30, 120, 60);
    blit_gray_to_bgra(
        &mut fb,
        &banner_gray,
        large_banner_rect.x,
        large_banner_rect.y,
    );

    // 3. Scaled icon: 60×40 template rendered at 1.1x (66×44).
    let scaled_src = make_ui_pattern(60, 40, 0);
    let scaled_rendered = resize_gray_lanczos3(&scaled_src, 66, 44);
    let scaled_icon_rect = Rect::new(100, h - 140, 66, 44);
    blit_gray_to_bgra(
        &mut fb,
        &scaled_rendered,
        scaled_icon_rect.x,
        scaled_icon_rect.y,
    );

    // 4. Same-shape, different-color badges (magenta decoy + amber target).
    let magenta_badge = make_badge_bgra([230, 60, 145]);
    let amber_badge_buf = make_badge_bgra(AMBER_BADGE_KEY.target);
    blit_bgra(&mut fb, &magenta_badge, 400, 220);
    let amber_badge_rect = Rect::new(500, 220, 32, 32);
    blit_bgra(
        &mut fb,
        &amber_badge_buf,
        amber_badge_rect.x,
        amber_badge_rect.y,
    );

    let amber_tmpl_gray =
        apply_color_key_to_gray(amber_badge_buf.as_view(), Rect::default(), AMBER_BADGE_KEY);
    let amber_badge = CompiledTemplate::from_gray_with_opts(
        "amber_badge",
        amber_tmpl_gray,
        &TemplateCompileOpts {
            color_key: Some(AMBER_BADGE_KEY),
            ..TemplateCompileOpts::default()
        },
    );

    // 5. Eight repeated 32×24 list-item icons along a vertical column (for `match_all`).
    let list_gray = make_ui_pattern(32, 24, 0);
    let mut list_icon_rects = Vec::with_capacity(8);
    let col_x = w - 96;
    for idx in 0..8u32 {
        let y = 40 + idx * 42;
        if y + 24 < h {
            blit_gray_to_bgra(&mut fb, &list_gray, col_x, y);
            list_icon_rects.push(Rect::new(col_x, y, 32, 24));
        }
    }

    // 6. Horizontal progress bar (100×12, 65% filled).
    let progress_bar_roi = Rect::new(80, 260, 100, 12);
    for y in progress_bar_roi.y..progress_bar_roi.bottom() {
        for x in progress_bar_roi.x..progress_bar_roi.right() {
            if x < progress_bar_roi.x + 65 {
                set_bgra(
                    &mut fb,
                    x,
                    y,
                    PROGRESS_BAR_KEY.target[0],
                    PROGRESS_BAR_KEY.target[1],
                    PROGRESS_BAR_KEY.target[2],
                );
            } else {
                set_bgra(&mut fb, x, y, 42, 42, 48);
            }
        }
    }

    // 7. 5×7 numeric counter ("128450" at scale 2).
    let counter_roi = Rect::new(80, 300, 160, 30);
    let mut counter_patch = GrayImage::from_pixels(
        counter_roi.width,
        counter_roi.height,
        vec![22; (counter_roi.width * counter_roi.height) as usize],
    )
    .unwrap_or_default();
    stamp_digits_5x7_gray(&mut counter_patch, 8, 6, 2, "128450", 242);
    blit_gray_to_bgra(&mut fb, &counter_patch, counter_roi.x, counter_roi.y);

    SyntheticDashboard {
        frame: fb,
        primary_card: CompiledTemplate::from_gray("primary_card", card_gray),
        primary_card_rect,
        large_banner: CompiledTemplate::from_gray("large_banner", banner_gray),
        large_banner_rect,
        scaled_icon: CompiledTemplate::from_gray("scaled_icon", scaled_src),
        scaled_icon_rect,
        amber_badge,
        amber_badge_rect,
        list_icon: CompiledTemplate::from_gray("list_icon", list_gray),
        list_icon_rects,
        progress_bar_roi,
        counter_roi,
    }
}
