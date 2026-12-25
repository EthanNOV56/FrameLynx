//! Lightweight, asset-free visual sensor primitives (frame difference, cropping, progress bars).

use crate::color_key::{color_key_matches_rgb, rgb_to_luma};
use crate::frame::PreparedFrame;
use crate::types::{ColorKey, FrameView, GrayImage, PixelFormat, Rect};

/// Computes the mean absolute grayscale difference (`0.0..=255.0`) within `roi`.
///
/// An empty `roi` compares the intersecting region of `a` and `b`. Returns `0.0` if empty.
#[must_use]
pub fn mean_abs_diff(a: &GrayImage, b: &GrayImage, roi: Rect) -> f32 {
    let common_w = a.width.min(b.width);
    let common_h = a.height.min(b.height);
    if common_w == 0 || common_h == 0 {
        return 0.0;
    }
    let eff = if roi.is_empty() {
        Rect::new(0, 0, common_w, common_h)
    } else {
        roi.clamp_to(common_w, common_h)
    };
    if eff.is_empty() {
        return 0.0;
    }

    let x0 = eff.x as usize;
    let y0 = eff.y as usize;
    let w = eff.width as usize;
    let h = eff.height as usize;
    let aw = a.width as usize;
    let bw = b.width as usize;

    let mut sum = 0u64;
    for row in 0..h {
        let a_off = (y0 + row).saturating_mul(aw) + x0;
        let b_off = (y0 + row).saturating_mul(bw) + x0;
        if let (Some(a_slice), Some(b_slice)) = (
            a.pixels.get(a_off..a_off + w),
            b.pixels.get(b_off..b_off + w),
        ) {
            for (&pa, &pb) in a_slice.iter().zip(b_slice.iter()) {
                sum += u64::from(pa.abs_diff(pb));
            }
        }
    }

    (sum as f64 / ((w.saturating_mul(h)) as f64)) as f32
}

/// Computes the mean absolute grayscale difference between two [`PreparedFrame`]s within `roi`.
#[inline]
#[must_use]
pub fn frame_mean_abs_diff(a: &PreparedFrame, b: &PreparedFrame, roi: Rect) -> f32 {
    mean_abs_diff(&a.gray, &b.gray, roi)
}

/// Crops `roi` from `gray` into an independent [`GrayImage`] (empty `roi` clones the full image).
#[must_use]
pub fn crop_gray_region(gray: &GrayImage, roi: Rect) -> GrayImage {
    if gray.width == 0 || gray.height == 0 {
        return GrayImage::default();
    }
    let eff = if roi.is_empty() {
        Rect::new(0, 0, gray.width, gray.height)
    } else {
        roi.clamp_to(gray.width, gray.height)
    };
    if eff.is_empty() {
        return GrayImage::default();
    }
    if eff.x == 0 && eff.y == 0 && eff.width == gray.width && eff.height == gray.height {
        return gray.clone();
    }
    let x0 = eff.x as usize;
    let y0 = eff.y as usize;
    let w = eff.width as usize;
    let h = eff.height as usize;
    let src_w = gray.width as usize;
    let mut pixels = Vec::with_capacity(w.saturating_mul(h));
    for row in 0..h {
        let off = (y0 + row).saturating_mul(src_w) + x0;
        if let Some(slice) = gray.pixels.get(off..off + w) {
            pixels.extend_from_slice(slice);
        }
    }
    GrayImage {
        width: eff.width,
        height: eff.height,
        pixels,
    }
}

/// Measures the horizontal fill ratio `(0.0, 1.0]` of a progress, health, or status bar within `roi`.
///
/// Columns where more than 25% of vertical pixels match `fill_color` are treated as filled
/// (filtering out overlaid text or 1px borders). Returns `None` if no column qualifies.
#[must_use]
pub fn horizontal_bar_ratio(frame: FrameView<'_>, roi: Rect, fill_color: ColorKey) -> Option<f32> {
    horizontal_bar_ratio_with_min_coverage(frame, roi, fill_color, 0.25)
}

/// Measures the horizontal fill ratio of a bar with a custom per-column vertical coverage threshold.
#[must_use]
pub fn horizontal_bar_ratio_with_min_coverage(
    frame: FrameView<'_>,
    roi: Rect,
    fill_color: ColorKey,
    min_col_coverage: f32,
) -> Option<f32> {
    if frame.is_empty() || roi.is_empty() {
        return None;
    }
    let eff = roi.clamp_to(frame.width, frame.height);
    if eff.is_empty() {
        return None;
    }

    let x0 = eff.x as usize;
    let y0 = eff.y as usize;
    let w = eff.width as usize;
    let h = eff.height as usize;
    let min_hits = ((h as f32) * min_col_coverage.clamp(0.0, 1.0)).floor() as usize;

    let mut rightmost: Option<usize> = None;

    match frame.format {
        PixelFormat::Bgra8 => {
            for col in 0..w {
                let mut hits = 0usize;
                let px_x = (x0 + col).saturating_mul(4);
                for row in 0..h {
                    let off = (y0 + row).saturating_mul(frame.stride) + px_x;
                    if let Some(&[b, g, r]) = frame.data.get(off..off + 3)
                        && color_key_matches_rgb(r, g, b, fill_color)
                    {
                        hits += 1;
                    }
                }
                if hits > min_hits {
                    rightmost = Some(col);
                }
            }
        }
        PixelFormat::Rgba8 => {
            for col in 0..w {
                let mut hits = 0usize;
                let px_x = (x0 + col).saturating_mul(4);
                for row in 0..h {
                    let off = (y0 + row).saturating_mul(frame.stride) + px_x;
                    if let Some(&[r, g, b]) = frame.data.get(off..off + 3)
                        && color_key_matches_rgb(r, g, b, fill_color)
                    {
                        hits += 1;
                    }
                }
                if hits > min_hits {
                    rightmost = Some(col);
                }
            }
        }
        PixelFormat::Gray8 => {
            let target_luma = i32::from(rgb_to_luma(
                fill_color.target[0],
                fill_color.target[1],
                fill_color.target[2],
            ));
            let tol = i32::from(fill_color.tolerance);
            for col in 0..w {
                let mut hits = 0usize;
                let px_x = x0 + col;
                for row in 0..h {
                    if let Some(&v) = frame
                        .data
                        .get((y0 + row).saturating_mul(frame.stride) + px_x)
                        && (i32::from(v) - target_luma).abs() <= tol
                    {
                        hits += 1;
                    }
                }
                if hits > min_hits {
                    rightmost = Some(col);
                }
            }
        }
    }

    rightmost.map(|rx| (rx + 1) as f32 / w as f32)
}
