//! Pure-function RGB color-key filtering for ROI matching and visualization.
//!
//! Pixels whose RGB channels deviate from `key.target` by more than `key.tolerance` are
//! flattened to a high-contrast extreme luma (`255` for dark targets, `0` for bright targets),
//! while matching pixels retain their luma. This lets grayscale and edge matchers cleanly
//! separate identically shaped icons that differ only by color.

#[cfg(feature = "image-io")]
use image::DynamicImage;

use crate::types::{ColorKey, FrameBuffer, FrameView, GrayImage, PixelFormat, Rect};

/// Integer BT.601 luma approximation (`(77*R + 150*G + 29*B) >> 8`).
#[inline(always)]
pub(crate) fn rgb_to_luma(r: u8, g: u8, b: u8) -> u8 {
    ((77 * u32::from(r) + 150 * u32::from(g) + 29 * u32::from(b)) >> 8) as u8
}

/// Computes the contrasting fill luma for rejected pixels (`0` for bright targets, `255` for dark).
#[inline(always)]
#[must_use]
pub fn color_key_fill_luma(target: [u8; 3]) -> u8 {
    let target_luma =
        0.299 * f32::from(target[0]) + 0.587 * f32::from(target[1]) + 0.114 * f32::from(target[2]);
    if target_luma > 128.0 { 0u8 } else { 255u8 }
}

/// Returns `true` if `(r, g, b)` falls within `key.tolerance` on every channel.
#[inline(always)]
#[must_use]
pub fn color_key_matches_rgb(r: u8, g: u8, b: u8, key: ColorKey) -> bool {
    let tol = i32::from(key.tolerance);
    (i32::from(r) - i32::from(key.target[0])).abs() <= tol
        && (i32::from(g) - i32::from(key.target[1])).abs() <= tol
        && (i32::from(b) - i32::from(key.target[2])).abs() <= tol
}

/// Applies color-key filtering directly to a [`FrameView`] ROI, producing a single-channel [`GrayImage`].
///
/// An empty `roi` filters the full frame; out-of-bounds rectangles are clamped.
#[must_use]
pub fn apply_color_key_to_gray(frame: FrameView<'_>, roi: Rect, key: ColorKey) -> GrayImage {
    let eff = if roi.is_empty() {
        frame.full_rect()
    } else {
        roi.clamp_to(frame.width, frame.height)
    };
    if eff.is_empty() {
        return GrayImage::new(0, 0);
    }

    let x0 = eff.x as usize;
    let y0 = eff.y as usize;
    let w = eff.width as usize;
    let h = eff.height as usize;
    let fill = color_key_fill_luma(key.target);
    let mut pixels = vec![0u8; w.saturating_mul(h)];

    match frame.format {
        PixelFormat::Bgra8 => {
            let row_bytes = w.saturating_mul(4);
            for (row_idx, dst) in pixels.chunks_exact_mut(w).enumerate() {
                let src_start = (y0 + row_idx).saturating_mul(frame.stride) + x0.saturating_mul(4);
                if let Some(src) = frame.data.get(src_start..src_start + row_bytes) {
                    for (&[b, g, r, _], out) in src.as_chunks::<4>().0.iter().zip(dst.iter_mut()) {
                        *out = if color_key_matches_rgb(r, g, b, key) {
                            rgb_to_luma(r, g, b)
                        } else {
                            fill
                        };
                    }
                }
            }
        }
        PixelFormat::Rgba8 => {
            let row_bytes = w.saturating_mul(4);
            for (row_idx, dst) in pixels.chunks_exact_mut(w).enumerate() {
                let src_start = (y0 + row_idx).saturating_mul(frame.stride) + x0.saturating_mul(4);
                if let Some(src) = frame.data.get(src_start..src_start + row_bytes) {
                    for (&[r, g, b, _], out) in src.as_chunks::<4>().0.iter().zip(dst.iter_mut()) {
                        *out = if color_key_matches_rgb(r, g, b, key) {
                            rgb_to_luma(r, g, b)
                        } else {
                            fill
                        };
                    }
                }
            }
        }
        PixelFormat::Gray8 => {
            let target_gray = i32::from(rgb_to_luma(key.target[0], key.target[1], key.target[2]));
            let tol = i32::from(key.tolerance);
            for (row_idx, dst) in pixels.chunks_exact_mut(w).enumerate() {
                let src_start = (y0 + row_idx).saturating_mul(frame.stride) + x0;
                if let Some(src) = frame.data.get(src_start..src_start + w) {
                    for (&v, out) in src.iter().zip(dst.iter_mut()) {
                        *out = if (i32::from(v) - target_gray).abs() <= tol {
                            v
                        } else {
                            fill
                        };
                    }
                }
            }
        }
    }

    GrayImage {
        width: eff.width,
        height: eff.height,
        pixels,
    }
}

/// Applies color-key filtering to a [`FrameView`] ROI and outputs an owned `Rgba8` [`FrameBuffer`].
#[must_use]
pub fn apply_color_key_rgba(frame: FrameView<'_>, roi: Rect, key: ColorKey) -> FrameBuffer {
    let eff = if roi.is_empty() {
        frame.full_rect()
    } else {
        roi.clamp_to(frame.width, frame.height)
    };
    if eff.is_empty() {
        return FrameBuffer::new(0, 0, PixelFormat::Rgba8);
    }

    let x0 = eff.x as usize;
    let y0 = eff.y as usize;
    let w = eff.width as usize;
    let fill = color_key_fill_luma(key.target);
    let mut out = FrameBuffer::new(eff.width, eff.height, PixelFormat::Rgba8);
    let dst_bytes = out.as_bytes_mut();

    let row_bytes = w.saturating_mul(4);
    match frame.format {
        PixelFormat::Bgra8 => {
            for (row_idx, dst) in dst_bytes.chunks_exact_mut(row_bytes).enumerate() {
                let src_start = (y0 + row_idx).saturating_mul(frame.stride) + x0.saturating_mul(4);
                if let Some(src) = frame.data.get(src_start..src_start + row_bytes) {
                    for (&[b, g, r, _], d) in src
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .zip(dst.as_chunks_mut::<4>().0.iter_mut())
                    {
                        *d = if color_key_matches_rgb(r, g, b, key) {
                            [r, g, b, 255]
                        } else {
                            [fill, fill, fill, 255]
                        };
                    }
                }
            }
        }
        PixelFormat::Rgba8 => {
            for (row_idx, dst) in dst_bytes.chunks_exact_mut(row_bytes).enumerate() {
                let src_start = (y0 + row_idx).saturating_mul(frame.stride) + x0.saturating_mul(4);
                if let Some(src) = frame.data.get(src_start..src_start + row_bytes) {
                    for (&[r, g, b, _], d) in src
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .zip(dst.as_chunks_mut::<4>().0.iter_mut())
                    {
                        *d = if color_key_matches_rgb(r, g, b, key) {
                            [r, g, b, 255]
                        } else {
                            [fill, fill, fill, 255]
                        };
                    }
                }
            }
        }
        PixelFormat::Gray8 => {
            let target_gray = i32::from(rgb_to_luma(key.target[0], key.target[1], key.target[2]));
            let tol = i32::from(key.tolerance);
            for (row_idx, dst) in dst_bytes.chunks_exact_mut(row_bytes).enumerate() {
                let src_start = (y0 + row_idx).saturating_mul(frame.stride) + x0;
                if let Some(src) = frame.data.get(src_start..src_start + w) {
                    for (&v, d) in src.iter().zip(dst.as_chunks_mut::<4>().0.iter_mut()) {
                        let c = if (i32::from(v) - target_gray).abs() <= tol {
                            v
                        } else {
                            fill
                        };
                        *d = [c, c, c, 255];
                    }
                }
            }
        }
    }

    out
}

/// Applies color-key filtering to an [`image::DynamicImage`], producing a [`GrayImage`].
#[cfg(feature = "image-io")]
#[must_use]
pub fn apply_color_key_dynamic(img: &DynamicImage, key: ColorKey) -> GrayImage {
    let rgb = img.to_rgb8();
    let w = rgb.width() as usize;
    let h = rgb.height() as usize;
    let fill = color_key_fill_luma(key.target);
    let raw = rgb.as_raw();
    let mut pixels = vec![0u8; w.saturating_mul(h)];
    for (&[r, g, b], out) in raw.as_chunks::<3>().0.iter().zip(pixels.iter_mut()) {
        *out = if color_key_matches_rgb(r, g, b, key) {
            rgb_to_luma(r, g, b)
        } else {
            fill
        };
    }
    GrayImage {
        width: rgb.width(),
        height: rgb.height(),
        pixels,
    }
}
