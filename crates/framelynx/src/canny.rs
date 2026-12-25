//! Local-ROI pure-Rust Canny edge detection, 3×3 dilation, and edge similarity metrics.
//!
//! Designed for template compile-time edge extraction and microsecond-class verification
//! on top refined candidate patches (never full-frame Canny on every tick).
//!
//! Pipeline: separable `Gaussian 7×7 (σ = 1.4, BORDER_REPLICATE)` -> `Sobel 3×3` ->
//! `L2 magnitude` -> `4-direction NMS` -> `hysteresis (50.0, 100.0)` -> optional `3×3 dilation`.
//!
//! All scratch-taking variants accept `&mut CannyScratch` explicitly, eliminating hidden
//! `thread_local!` memory retention.

use crate::types::GrayImage;
use crate::workspace::CannyScratch;

/// Normalized 7-tap Gaussian kernel (`σ = 1.4`); coefficients sum to 1.0.
const GAUSS7_SIGMA14: [f32; 7] = [
    0.028_995_403,
    0.103_818_34,
    0.223_173_29,
    0.288_025_95,
    0.223_173_29,
    0.103_818_34,
    0.028_995_403,
];

/// Default Canny hysteresis lower threshold (L2 gradient magnitude).
pub const CANNY_LOW_THRESHOLD: f32 = 50.0;
/// Default Canny hysteresis upper threshold (L2 gradient magnitude).
pub const CANNY_HIGH_THRESHOLD: f32 = 100.0;
/// Default border padding for local-ROI Canny (covers Gaussian radius 3 + Sobel radius 1).
pub const LOCAL_CANNY_PAD: u32 = 4;

fn canny_core(
    src_pixels: &[u8],
    w: usize,
    h: usize,
    low: f32,
    high: f32,
    scratch: &mut CannyScratch,
) {
    let len = w.saturating_mul(h);
    if w < 3 || h < 3 || src_pixels.len() < len {
        scratch.edges.clear();
        scratch.edges.resize(len, 0);
        return;
    }

    // 1. Separable Gaussian 7x7 (sigma = 1.4, BORDER_REPLICATE)
    scratch.tmp.resize(len, 0.0);
    scratch.blurred.resize(len, 0.0);
    let [k0, k1, k2, k3, k4, k5, k6] = GAUSS7_SIGMA14;
    let last_x = w - 1;
    let last_y = h - 1;

    for (src, dst) in src_pixels
        .chunks_exact(w)
        .zip(scratch.tmp.chunks_exact_mut(w))
    {
        let px = |idx: usize| f32::from(src.get(idx).copied().unwrap_or(0));
        for (x, out_val) in dst.iter_mut().enumerate() {
            *out_val = px(x.saturating_sub(3)) * k0
                + px(x.saturating_sub(2)) * k1
                + px(x.saturating_sub(1)) * k2
                + px(x) * k3
                + px((x + 1).min(last_x)) * k4
                + px((x + 2).min(last_x)) * k5
                + px((x + 3).min(last_x)) * k6;
        }
    }

    for (y, dst) in scratch.blurred.chunks_exact_mut(w).enumerate() {
        let row = |ry: usize| scratch.tmp.get(ry * w..(ry + 1) * w).unwrap_or(&[]);
        let r_m3 = row(y.saturating_sub(3));
        let r_m2 = row(y.saturating_sub(2));
        let r_m1 = row(y.saturating_sub(1));
        let r_0 = row(y);
        let r_p1 = row((y + 1).min(last_y));
        let r_p2 = row((y + 2).min(last_y));
        let r_p3 = row((y + 3).min(last_y));
        for (((((((out_val, &v0), &v1), &v2), &v3), &v4), &v5), &v6) in dst
            .iter_mut()
            .zip(r_m3)
            .zip(r_m2)
            .zip(r_m1)
            .zip(r_0)
            .zip(r_p1)
            .zip(r_p2)
            .zip(r_p3)
        {
            *out_val = v0 * k0 + v1 * k1 + v2 * k2 + v3 * k3 + v4 * k4 + v5 * k5 + v6 * k6;
        }
    }

    // 2. Sobel 3x3 + L2 magnitude + 4-direction quantization (0=0°, 1=45°, 2=90°, 3=135°)
    scratch.mag.clear();
    scratch.mag.resize(len, 0.0);
    scratch.dir.resize(len, 0);

    const TAN_22_5: f32 = 0.414_213_56;

    for y in 1..h - 1 {
        let (Some(r0), Some(r1), Some(r2)) = (
            scratch.blurred.get((y - 1) * w..y * w),
            scratch.blurred.get(y * w..(y + 1) * w),
            scratch.blurred.get((y + 1) * w..(y + 2) * w),
        ) else {
            continue;
        };
        let (Some(mag_inner), Some(dir_inner)) = (
            scratch.mag.get_mut(y * w + 1..(y + 1) * w - 1),
            scratch.dir.get_mut(y * w + 1..(y + 1) * w - 1),
        ) else {
            continue;
        };

        for ((((w0, w1), w2), m_slot), d_slot) in r0
            .windows(3)
            .zip(r1.windows(3))
            .zip(r2.windows(3))
            .zip(mag_inner.iter_mut())
            .zip(dir_inner.iter_mut())
        {
            let (&[p00, p01, p02], &[p10, _, p12], &[p20, p21, p22]) = (w0, w1, w2) else {
                continue;
            };
            let gx = (p02 + 2.0 * p12 + p22) - (p00 + 2.0 * p10 + p20);
            let gy = (p20 + 2.0 * p21 + p22) - (p00 + 2.0 * p01 + p02);
            *m_slot = (gx * gx + gy * gy).sqrt();

            let ax = gx.abs();
            let ay = gy.abs();
            *d_slot = if ay <= TAN_22_5 * ax {
                0
            } else if ax <= TAN_22_5 * ay {
                2
            } else if (gx >= 0.0) == (gy >= 0.0) {
                1
            } else {
                3
            };
        }
    }

    // 3. 4-direction NMS + double-threshold classification (0=none, 128=weak, 255=strong)
    scratch.edges.clear();
    scratch.edges.resize(len, 0);
    scratch.stack.clear();

    for y in 1..h - 1 {
        let (Some(m0), Some(m1), Some(m2), Some(dir_inner), Some(out_inner)) = (
            scratch.mag.get((y - 1) * w..y * w),
            scratch.mag.get(y * w..(y + 1) * w),
            scratch.mag.get((y + 1) * w..(y + 2) * w),
            scratch.dir.get(y * w + 1..(y + 1) * w - 1),
            scratch.edges.get_mut(y * w + 1..(y + 1) * w - 1),
        ) else {
            continue;
        };

        for (x_off, ((((w0, w1), w2), &d), out_slot)) in m0
            .windows(3)
            .zip(m1.windows(3))
            .zip(m2.windows(3))
            .zip(dir_inner.iter())
            .zip(out_inner.iter_mut())
            .enumerate()
        {
            let (&[nw, n, ne], &[west, m, east], &[sw, s, se]) = (w0, w1, w2) else {
                continue;
            };
            if m < low {
                continue;
            }
            let (n1, n2) = match d {
                0 => (west, east),
                1 => (nw, se),
                2 => (n, s),
                _ => (ne, sw),
            };
            if m >= n1 && m >= n2 {
                if m >= high {
                    *out_slot = 255;
                    scratch.stack.push((x_off + 1, y));
                } else {
                    *out_slot = 128;
                }
            }
        }
    }

    // 4. 8-connected hysteresis tracking
    while let Some((cx, cy)) = scratch.stack.pop() {
        let x_start = cx.saturating_sub(1);
        let x_end = (cx + 1).min(last_x);
        let y_start = cy.saturating_sub(1);
        let y_end = (cy + 1).min(last_y);
        for ny in y_start..=y_end {
            let row_off = ny * w;
            for nx in x_start..=x_end {
                if let Some(cell) = scratch.edges.get_mut(row_off + nx)
                    && *cell == 128
                {
                    *cell = 255;
                    scratch.stack.push((nx, ny));
                }
            }
        }
    }

    for v in &mut scratch.edges {
        if *v != 255 {
            *v = 0;
        }
    }
}

/// Extracts a padded patch around `[x..x+w, y..y+h]` using `BORDER_REPLICATE`.
fn extract_padded_patch(
    gray: &GrayImage,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    pad: u32,
    patch: &mut Vec<u8>,
) -> (usize, usize) {
    let gw = gray.width as i32;
    let gh = gray.height as i32;
    let pw = (w + pad * 2) as usize;
    let ph = (h + pad * 2) as usize;
    patch.resize(pw.saturating_mul(ph), 0);

    let base_x = x as i32 - pad as i32;
    let base_y = y as i32 - pad as i32;
    let gwu = gw as usize;

    for (py, dst_row) in patch.chunks_exact_mut(pw).enumerate() {
        let sy = (base_y + py as i32).clamp(0, gh - 1) as usize;
        let Some(src_row) = gray.pixels.get(sy * gwu..(sy + 1) * gwu) else {
            dst_row.fill(0);
            continue;
        };
        if base_x >= 0 && base_x + pw as i32 <= gw {
            let sx = base_x as usize;
            if let Some(src_slice) = src_row.get(sx..sx + pw) {
                dst_row.copy_from_slice(src_slice);
            } else {
                dst_row.fill(0);
            }
        } else {
            for (px, dst_px) in dst_row.iter_mut().enumerate() {
                let sx = (base_x + px as i32).clamp(0, gw - 1) as usize;
                *dst_px = src_row.get(sx).copied().unwrap_or(0);
            }
        }
    }
    (pw, ph)
}

/// Crops the central `w × h` region from padded Canny output, zeroing the outer 1px border
/// to stay symmetric with template Sobel support.
fn crop_padded_edges(padded_edges: &[u8], pw: usize, w: u32, h: u32, pad: u32, out: &mut Vec<u8>) {
    let pad_u = pad as usize;
    let wu = w as usize;
    let hu = h as usize;
    out.clear();
    out.resize(wu.saturating_mul(hu), 0);
    if wu < 3 || hu < 3 {
        return;
    }
    let inner_w = wu - 2;
    for ry in 1..hu - 1 {
        let src_start = (ry + pad_u) * pw + pad_u + 1;
        let dst_start = ry * wu + 1;
        if let (Some(dst_slice), Some(src_slice)) = (
            out.get_mut(dst_start..dst_start + inner_w),
            padded_edges.get(src_start..src_start + inner_w),
        ) {
            dst_slice.copy_from_slice(src_slice);
        }
    }
}

fn run_canny_core_on_patch(
    gray: &GrayImage,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    pad: u32,
    scratch: &mut CannyScratch,
) {
    let mut patch = std::mem::take(&mut scratch.patch);
    let (pw, ph) = extract_padded_patch(gray, x, y, w, h, pad, &mut patch);
    canny_core(
        &patch,
        pw,
        ph,
        CANNY_LOW_THRESHOLD,
        CANNY_HIGH_THRESHOLD,
        scratch,
    );
    scratch.patch = patch;
    let mut roi_out = std::mem::take(&mut scratch.roi_out);
    crop_padded_edges(&scratch.edges, pw, w, h, pad, &mut roi_out);
    scratch.roi_out = roi_out;
}

/// Runs Canny edge detection on `gray` with default thresholds `(50.0, 100.0)`.
#[must_use]
pub fn canny_edges(gray: &GrayImage) -> GrayImage {
    canny_edges_with_thresholds(gray, CANNY_LOW_THRESHOLD, CANNY_HIGH_THRESHOLD)
}

/// Runs Canny edge detection with custom hysteresis thresholds.
#[must_use]
pub fn canny_edges_with_thresholds(gray: &GrayImage, low: f32, high: f32) -> GrayImage {
    let mut scratch = CannyScratch::new();
    canny_edges_with_scratch(gray, low, high, &mut scratch)
}

/// Runs Canny edge detection using caller-owned reusable [`CannyScratch`].
#[must_use]
pub fn canny_edges_with_scratch(
    gray: &GrayImage,
    low: f32,
    high: f32,
    scratch: &mut CannyScratch,
) -> GrayImage {
    let w = gray.width as usize;
    let h = gray.height as usize;
    if w < 3 || h < 3 {
        return GrayImage::new(gray.width, gray.height);
    }
    canny_core(&gray.pixels, w, h, low, high, scratch);
    GrayImage {
        width: gray.width,
        height: gray.height,
        pixels: scratch.edges.clone(),
    }
}

/// Extracts Canny edge coordinates from `gray` using a local scratch buffer.
pub(crate) fn canny_edge_points(gray: &GrayImage) -> Vec<(u16, u16)> {
    let w = gray.width as usize;
    let h = gray.height as usize;
    if w < 3 || h < 3 {
        return Vec::new();
    }
    let mut scratch = CannyScratch::new();
    canny_core(
        &gray.pixels,
        w,
        h,
        CANNY_LOW_THRESHOLD,
        CANNY_HIGH_THRESHOLD,
        &mut scratch,
    );
    extract_edge_points_slice(&scratch.edges, w)
}

/// Extracts local-ROI Canny edges into `out` using caller-owned [`CannyScratch`] (zero heap
/// allocation once `scratch` and `out` are warmed).
#[allow(
    clippy::too_many_arguments,
    reason = "Explicit ROI coordinates + padding + scratch + output buffer keep the zero-alloc API flat."
)]
pub fn canny_roi_into_with_scratch(
    gray: &GrayImage,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    pad: u32,
    scratch: &mut CannyScratch,
    out: &mut Vec<u8>,
) {
    let total = (w as usize).saturating_mul(h as usize);
    if w < 3 || h < 3 || gray.is_empty() {
        out.clear();
        out.resize(total, 0);
        return;
    }
    let mut patch = std::mem::take(&mut scratch.patch);
    let (pw, ph) = extract_padded_patch(gray, x, y, w, h, pad, &mut patch);
    canny_core(
        &patch,
        pw,
        ph,
        CANNY_LOW_THRESHOLD,
        CANNY_HIGH_THRESHOLD,
        scratch,
    );
    scratch.patch = patch;
    crop_padded_edges(&scratch.edges, pw, w, h, pad, out);
}

/// Stateless convenience wrapper for [`canny_roi_into_with_scratch`].
pub fn canny_roi_into(
    gray: &GrayImage,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    pad: u32,
    out: &mut Vec<u8>,
) {
    let mut scratch = CannyScratch::new();
    canny_roi_into_with_scratch(gray, x, y, w, h, pad, &mut scratch, out);
}

/// Extracts local-ROI Canny edges for `[x..x+w, y..y+h]` with `pad`-pixel context.
#[must_use]
pub fn canny_roi(gray: &GrayImage, x: u32, y: u32, w: u32, h: u32, pad: u32) -> GrayImage {
    if w < 3 || h < 3 || gray.is_empty() {
        return GrayImage::new(w, h);
    }
    let mut out = Vec::with_capacity((w as usize).saturating_mul(h as usize));
    canny_roi_into(gray, x, y, w, h, pad, &mut out);
    GrayImage {
        width: w,
        height: h,
        pixels: out,
    }
}

/// Hot-path fused local Canny + binary edge normalized cross-correlation (`CcorrNormed`).
#[allow(
    clippy::too_many_arguments,
    reason = "Fused hot-path kernel avoids constructing temporary wrapper structs."
)]
pub(crate) fn canny_roi_edge_ccorr(
    gray: &GrayImage,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    pad: u32,
    tmpl_points: &[(u16, u16)],
    scratch: &mut CannyScratch,
) -> f32 {
    if tmpl_points.is_empty() || w < 3 || h < 3 || gray.is_empty() {
        return 0.0;
    }
    run_canny_core_on_patch(gray, x, y, w, h, pad, scratch);
    edge_ccorr_similarity_slice(tmpl_points, w as usize, &scratch.roi_out)
}

/// Hot-path fused local Canny + 3×3 dilation + symmetric F1 edge similarity (`Zncc`).
#[allow(
    clippy::too_many_arguments,
    reason = "Fused hot-path kernel avoids constructing temporary wrapper structs."
)]
pub(crate) fn canny_roi_symmetric_edge(
    gray: &GrayImage,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    pad: u32,
    tmpl_points: &[(u16, u16)],
    tmpl_dilated: &GrayImage,
    scratch: &mut CannyScratch,
) -> f32 {
    if tmpl_points.is_empty()
        || w < 3
        || h < 3
        || gray.is_empty()
        || tmpl_dilated.width != w
        || tmpl_dilated.height != h
    {
        return 0.0;
    }
    run_canny_core_on_patch(gray, x, y, w, h, pad, scratch);
    dilate_3x3_into(
        &scratch.roi_out,
        w as usize,
        h as usize,
        &mut scratch.dilate_horiz,
        &mut scratch.dilate_out,
    );
    symmetric_edge_similarity_slice(
        tmpl_points,
        tmpl_dilated,
        w,
        h,
        &scratch.roi_out,
        &scratch.dilate_out,
    )
}

fn dilate_3x3_into(edges: &[u8], w: usize, h: usize, horiz: &mut Vec<u8>, out: &mut Vec<u8>) {
    let len = w.saturating_mul(h);
    if w == 0 || h == 0 || edges.len() < len {
        out.clear();
        out.resize(len, 0);
        return;
    }

    horiz.resize(len, 0);
    for (src, dst) in edges.chunks_exact(w).zip(horiz.chunks_exact_mut(w)) {
        if w == 1 {
            if let (Some(&s0), Some(d0)) = (src.first(), dst.first_mut()) {
                *d0 = s0;
            }
            continue;
        }
        if let (Some(&s0), Some(&s1), Some(d0)) = (src.first(), src.get(1), dst.first_mut()) {
            *d0 = s0 | s1;
        }
        if let Some(dst_mid) = dst.get_mut(1..w - 1) {
            for (win, d) in src.windows(3).zip(dst_mid.iter_mut()) {
                if let &[a, b, c] = win {
                    *d = a | b | c;
                }
            }
        }
        if let (Some(&sp), Some(&sl), Some(dl)) = (src.get(w - 2), src.last(), dst.last_mut()) {
            *dl = sp | sl;
        }
    }

    out.resize(len, 0);
    let last_y = h - 1;
    for (y, dst) in out.chunks_exact_mut(w).enumerate() {
        let row = |ry: usize| horiz.get(ry * w..(ry + 1) * w).unwrap_or(&[]);
        let r_prev = row(y.saturating_sub(1));
        let r_curr = row(y);
        let r_next = row((y + 1).min(last_y));
        for (((d, &a), &b), &c) in dst.iter_mut().zip(r_prev).zip(r_curr).zip(r_next) {
            *d = a | b | c;
        }
    }
}

/// Applies separable 3×3 binary max dilation (provides ±1px spatial tolerance for edge matching).
#[must_use]
pub fn dilate_3x3(edges: &GrayImage) -> GrayImage {
    let w = edges.width as usize;
    let h = edges.height as usize;
    if w == 0 || h == 0 {
        return GrayImage::new(edges.width, edges.height);
    }
    let mut horiz = Vec::with_capacity(w.saturating_mul(h));
    let mut out = Vec::with_capacity(w.saturating_mul(h));
    dilate_3x3_into(&edges.pixels, w, h, &mut horiz, &mut out);
    GrayImage {
        width: edges.width,
        height: edges.height,
        pixels: out,
    }
}

/// Builds a 3×3 dilated edge image directly from a list of edge coordinates.
pub(crate) fn dilate_edge_points(width: u32, height: u32, edge_points: &[(u16, u16)]) -> GrayImage {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 {
        return GrayImage::new(width, height);
    }
    let mut pixels = vec![0u8; w.saturating_mul(h)];
    let max_x = w - 1;
    let max_y = h - 1;
    for &(px, py) in edge_points {
        let cx = px as usize;
        let cy = py as usize;
        if cx >= w || cy >= h {
            continue;
        }
        let x0 = cx.saturating_sub(1);
        let x1 = (cx + 1).min(max_x);
        let y0 = cy.saturating_sub(1);
        let y1 = (cy + 1).min(max_y);
        for ny in y0..=y1 {
            let row_off = ny * w;
            if let Some(slice) = pixels.get_mut(row_off + x0..=row_off + x1) {
                slice.fill(255);
            }
        }
    }
    GrayImage {
        width,
        height,
        pixels,
    }
}

fn extract_edge_points_slice(edges: &[u8], w: usize) -> Vec<(u16, u16)> {
    if w == 0 {
        return Vec::new();
    }
    let mut pts = Vec::new();
    for (y, row) in edges.chunks_exact(w).enumerate() {
        for (x, &v) in row.iter().enumerate() {
            if v > 0 {
                pts.push((x as u16, y as u16));
            }
        }
    }
    pts
}

/// Extracts all non-zero edge pixel coordinates `(x, y)` from a binary edge image.
#[must_use]
pub fn extract_edge_points(edges: &GrayImage) -> Vec<(u16, u16)> {
    extract_edge_points_slice(&edges.pixels, edges.width as usize)
}

fn symmetric_edge_similarity_slice(
    tmpl_points: &[(u16, u16)],
    tmpl_dilated: &GrayImage,
    cand_w: u32,
    cand_h: u32,
    cand_edges: &[u8],
    cand_dilated: &[u8],
) -> f32 {
    if tmpl_points.is_empty() || tmpl_dilated.width != cand_w || tmpl_dilated.height != cand_h {
        return 0.0;
    }

    let w = cand_w as usize;
    let mut hit_tmpl = 0usize;
    for &(px, py) in tmpl_points {
        if cand_dilated
            .get((py as usize) * w + (px as usize))
            .copied()
            .unwrap_or(0)
            > 0
        {
            hit_tmpl += 1;
        }
    }

    let mut cand_total = 0usize;
    let mut hit_cand = 0usize;
    for (&ce, &td) in cand_edges.iter().zip(tmpl_dilated.pixels.iter()) {
        if ce > 0 {
            cand_total += 1;
            if td > 0 {
                hit_cand += 1;
            }
        }
    }

    if cand_total == 0 {
        return 0.0;
    }

    let recall = hit_tmpl as f32 / tmpl_points.len() as f32;
    let precision = hit_cand as f32 / cand_total as f32;
    let denom = precision + recall;
    if denom <= 1e-6 {
        0.0
    } else {
        (2.0 * precision * recall / denom).clamp(0.0, 1.0)
    }
}

/// Computes symmetric dilated F1/Dice edge similarity in `[0.0, 1.0]`.
///
/// Returns `0.0` if either side contains no edge pixels.
#[must_use]
pub fn symmetric_edge_similarity(
    tmpl_points: &[(u16, u16)],
    tmpl_dilated: &GrayImage,
    cand_edges: &GrayImage,
    cand_dilated: &GrayImage,
) -> f32 {
    symmetric_edge_similarity_slice(
        tmpl_points,
        tmpl_dilated,
        cand_edges.width,
        cand_edges.height,
        &cand_edges.pixels,
        &cand_dilated.pixels,
    )
}

fn edge_ccorr_similarity_slice(tmpl_points: &[(u16, u16)], w: usize, cand_edges: &[u8]) -> f32 {
    if tmpl_points.is_empty() || w == 0 || cand_edges.is_empty() {
        return 0.0;
    }
    let mut cand_total = 0usize;
    for &v in cand_edges {
        if v > 0 {
            cand_total += 1;
        }
    }
    if cand_total == 0 {
        return 0.0;
    }
    let mut overlap = 0usize;
    for &(px, py) in tmpl_points {
        if cand_edges
            .get((py as usize) * w + (px as usize))
            .copied()
            .unwrap_or(0)
            > 0
        {
            overlap += 1;
        }
    }
    let denom = ((tmpl_points.len() as f64) * (cand_total as f64)).sqrt();
    if denom <= 1e-6 {
        0.0
    } else {
        (overlap as f64 / denom).clamp(0.0, 1.0) as f32
    }
}

/// Computes exact binary normalized cross-correlation (`TM_CCORR_NORMED`) between template edge
/// coordinates and a candidate binary edge map (`0` / `255`).
#[must_use]
pub fn edge_ccorr_similarity(tmpl_points: &[(u16, u16)], cand_edges: &GrayImage) -> f32 {
    edge_ccorr_similarity_slice(tmpl_points, cand_edges.width as usize, &cand_edges.pixels)
}
