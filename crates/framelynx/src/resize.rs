//! Pure-Rust separable Lanczos3 grayscale image resampler (zero third-party dependencies).
//!
//! Used internally for multi-scale template variant generation so that multi-scale matching
//! works identically with `--no-default-features` and matches `image::imageops::FilterType::Lanczos3`
//! within `<= 1` gray level per pixel.

use std::f32::consts::PI;

use crate::types::GrayImage;

const LANCZOS3_SUPPORT: f32 = 3.0;

#[inline]
fn sinc(x: f32) -> f32 {
    if x == 0.0 {
        1.0
    } else {
        let px = PI * x;
        px.sin() / px
    }
}

#[inline]
fn lanczos3_kernel(x: f32) -> f32 {
    let ax = x.abs();
    if ax < LANCZOS3_SUPPORT {
        sinc(ax) * sinc(ax / LANCZOS3_SUPPORT)
    } else {
        0.0
    }
}

/// Precomputed 1D resampling weights for one output coordinate.
struct TapRange {
    start: usize,
    weight_offset: usize,
    count: usize,
}

fn build_1d_plan(src_len: usize, dst_len: usize) -> (Vec<TapRange>, Vec<f32>) {
    let ratio = src_len as f32 / dst_len as f32;
    let scale = ratio.max(1.0);
    let support = LANCZOS3_SUPPORT * scale;
    let max_taps = (2.0 * support).ceil() as usize + 2;

    let mut ranges = Vec::with_capacity(dst_len);
    let mut weights = Vec::with_capacity(dst_len.saturating_mul(max_taps));

    for out_idx in 0..dst_len {
        let center = (out_idx as f32 + 0.5) * ratio;
        let left = (center - support).floor().max(0.0) as usize;
        let right = ((center + support).ceil().min(src_len as f32) as usize).min(src_len);
        let weight_offset = weights.len();

        let mut sum = 0.0f32;
        for src_idx in left..right {
            let dist = ((src_idx as f32 + 0.5) - center) / scale;
            let w = lanczos3_kernel(dist);
            weights.push(w);
            sum += w;
        }

        let count = right.saturating_sub(left);
        if sum.abs() > 1e-12 {
            let inv = 1.0 / sum;
            if let Some(slice) = weights.get_mut(weight_offset..weight_offset + count) {
                for w in slice {
                    *w *= inv;
                }
            }
        } else if count > 0 {
            let inv = 1.0 / (count as f32);
            if let Some(slice) = weights.get_mut(weight_offset..weight_offset + count) {
                slice.fill(inv);
            }
        }

        ranges.push(TapRange {
            start: left,
            weight_offset,
            count,
        });
    }

    (ranges, weights)
}

/// Resizes a [`GrayImage`] to `new_width × new_height` using a separable Lanczos3 filter.
///
/// Returns an empty image if `src.is_empty()`, `new_width == 0`, or `new_height == 0`.
#[must_use]
pub fn resize_gray_lanczos3(src: &GrayImage, new_width: u32, new_height: u32) -> GrayImage {
    let sw = src.width as usize;
    let sh = src.height as usize;
    let dw = new_width as usize;
    let dh = new_height as usize;

    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return GrayImage::new(new_width, new_height);
    }
    if sw == dw && sh == dh {
        return src.clone();
    }

    // Pass 1: Vertical resampling (sw × sh -> sw × dh) in f32 precision.
    let (v_ranges, v_weights) = build_1d_plan(sh, dh);
    let mut vert = vec![0.0f32; sw.saturating_mul(dh)];

    for (dy, range) in v_ranges.iter().enumerate() {
        let dst_off = dy.saturating_mul(sw);
        let Some(dst_row) = vert.get_mut(dst_off..dst_off + sw) else {
            continue;
        };
        let Some(w_slice) = v_weights.get(range.weight_offset..range.weight_offset + range.count)
        else {
            continue;
        };
        for (tap, &w) in w_slice.iter().enumerate() {
            let sy = range.start + tap;
            let src_off = sy.saturating_mul(sw);
            if let Some(src_row) = src.pixels.get(src_off..src_off + sw) {
                for (acc, &px) in dst_row.iter_mut().zip(src_row.iter()) {
                    *acc += (px as f32) * w;
                }
            }
        }
        // Keep unclamped intermediate f32 values to preserve exact 2D separable Lanczos3 ringing.
    }

    // Pass 2: Horizontal resampling (sw × dh -> dw × dh) to u8.
    let (h_ranges, h_weights) = build_1d_plan(sw, dw);
    let mut out = vec![0u8; dw.saturating_mul(dh)];

    for dy in 0..dh {
        let src_off = dy.saturating_mul(sw);
        let dst_off = dy.saturating_mul(dw);
        let (Some(src_row), Some(dst_row)) = (
            vert.get(src_off..src_off + sw),
            out.get_mut(dst_off..dst_off + dw),
        ) else {
            continue;
        };

        for (dst_px, range) in dst_row.iter_mut().zip(h_ranges.iter()) {
            let Some(w_slice) =
                h_weights.get(range.weight_offset..range.weight_offset + range.count)
            else {
                continue;
            };
            let Some(s_slice) = src_row.get(range.start..range.start + range.count) else {
                continue;
            };
            let mut acc = 0.0f32;
            for (&s, &w) in s_slice.iter().zip(w_slice.iter()) {
                acc += s * w;
            }
            *dst_px = acc.round().clamp(0.0, 255.0) as u8;
        }
    }

    GrayImage {
        width: new_width,
        height: new_height,
        pixels: out,
    }
}
