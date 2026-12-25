//! Single-pass frame preprocessing: grayscale conversion, integral images, and lazy pyramids.

use std::sync::OnceLock;

use crate::types::{FrameBuffer, FrameView, GrayImage, PixelFormat};
use crate::workspace::FramePool;

/// Grayscale integral image (`sum` and `sq_sum`) for O(1) rectangular window statistics.
///
/// Stored as `(width + 1) × (height + 1)` with zeroed row 0 and column 0 to eliminate
/// boundary branches in inner loops.
///
/// `sum` uses `u32` (supports frames up to `4096 × 4096 × 255 < u32::MAX` while halving memory
/// compared to `u64`).
#[derive(Debug, Clone, Default)]
pub struct IntegralImage {
    /// Source image width in pixels.
    pub width: u32,
    /// Source image height in pixels.
    pub height: u32,
    /// Row stride (`width + 1`).
    pub stride: usize,
    /// Prefix sum table (`sum[y * stride + x]`).
    pub sum: Vec<u32>,
    /// Prefix sum-of-squares table (`sq_sum[y * stride + x]`).
    pub sq_sum: Vec<u64>,
}

impl IntegralImage {
    /// Builds an integral image from an existing [`GrayImage`].
    #[must_use]
    pub fn from_gray(gray: &GrayImage) -> Self {
        let stride = (gray.width as usize).saturating_add(1);
        let total = stride.saturating_mul((gray.height as usize).saturating_add(1));
        Self::from_gray_with_buffers(gray, vec![0u32; total], vec![0u64; total])
    }

    pub(crate) fn from_gray_in_pool(gray: &GrayImage, pool: &mut FramePool) -> Self {
        let (sum, sq_sum) = pool.checkout_integral(gray.width, gray.height);
        Self::from_gray_with_buffers(gray, sum, sq_sum)
    }

    pub(crate) fn from_gray_with_buffers(
        gray: &GrayImage,
        mut sum: Vec<u32>,
        mut sq_sum: Vec<u64>,
    ) -> Self {
        let w = gray.width as usize;
        let h = gray.height as usize;
        let stride = w + 1;
        let total = stride.saturating_mul(h + 1);
        if sum.len() != total {
            sum.resize(total, 0);
        }
        if sq_sum.len() != total {
            sq_sum.resize(total, 0);
        }

        if w > 0 && h > 0 {
            let mut sum_rows = sum.chunks_exact_mut(stride);
            let mut sq_rows = sq_sum.chunks_exact_mut(stride);
            if let (Some(mut prev_s), Some(mut prev_sq)) = (sum_rows.next(), sq_rows.next()) {
                for ((src_row, cur_s), cur_sq) in
                    gray.pixels.chunks_exact(w).zip(sum_rows).zip(sq_rows)
                {
                    let mut row_s = 0u32;
                    let mut row_sq = 0u64;
                    for ((((&px, &ps), cs), &psq), csq) in src_row
                        .iter()
                        .zip(prev_s.iter().skip(1))
                        .zip(cur_s.iter_mut().skip(1))
                        .zip(prev_sq.iter().skip(1))
                        .zip(cur_sq.iter_mut().skip(1))
                    {
                        let v32 = u32::from(px);
                        let v64 = u64::from(px);
                        row_s = row_s.wrapping_add(v32);
                        row_sq += v64 * v64;
                        *cs = ps.wrapping_add(row_s);
                        *csq = psq + row_sq;
                    }
                    prev_s = cur_s;
                    prev_sq = cur_sq;
                }
            }
        }

        Self {
            width: gray.width,
            height: gray.height,
            stride,
            sum,
            sq_sum,
        }
    }

    /// Returns `(sum, sq_sum)` over `[x..x+w, y..y+h]` in O(1) time.
    ///
    /// Returns `(0, 0)` if coordinates fall out of bounds.
    #[inline(always)]
    #[must_use]
    pub fn window_sums(&self, x: usize, y: usize, w: usize, h: usize) -> (u64, u64) {
        let s = self.stride;
        let top = y.saturating_mul(s);
        let bot = y.saturating_add(h).saturating_mul(s);
        let x0 = x;
        let x1 = x.saturating_add(w);

        let (Some(&s_br), Some(&s_tl), Some(&s_tr), Some(&s_bl)) = (
            self.sum.get(bot + x1),
            self.sum.get(top + x0),
            self.sum.get(top + x1),
            self.sum.get(bot + x0),
        ) else {
            return (0, 0);
        };
        let (Some(&q_br), Some(&q_tl), Some(&q_tr), Some(&q_bl)) = (
            self.sq_sum.get(bot + x1),
            self.sq_sum.get(top + x0),
            self.sq_sum.get(top + x1),
            self.sq_sum.get(bot + x0),
        ) else {
            return (0, 0);
        };

        let sum = u64::from(
            s_br.wrapping_add(s_tl)
                .wrapping_sub(s_tr)
                .wrapping_sub(s_bl),
        );
        let sq = q_br
            .wrapping_add(q_tl)
            .wrapping_sub(q_tr)
            .wrapping_sub(q_bl);
        (sum, sq)
    }

    /// Returns `(mean, sum((I - mean)^2))` over `[x..x+w, y..y+h]` in O(1) time.
    #[inline(always)]
    #[must_use]
    pub fn window_mean_and_energy(&self, x: usize, y: usize, w: usize, h: usize) -> (f64, f64) {
        let n = w.saturating_mul(h);
        if n == 0 {
            return (0.0, 0.0);
        }
        let (sum, sq) = self.window_sums(x, y, w, h);
        let nf = n as f64;
        let s = sum as f64;
        let mean = s / nf;
        let energy = (sq as f64 - s * mean).max(0.0);
        (mean, energy)
    }

    /// Returns `sum(I^2)` over `[x..x+w, y..y+h]` in O(1) time.
    #[inline(always)]
    #[must_use]
    pub fn window_sq_sum(&self, x: usize, y: usize, w: usize, h: usize) -> u64 {
        let s = self.stride;
        let top = y.saturating_mul(s);
        let bot = y.saturating_add(h).saturating_mul(s);
        let x0 = x;
        let x1 = x.saturating_add(w);

        let (Some(&q_br), Some(&q_tl), Some(&q_tr), Some(&q_bl)) = (
            self.sq_sum.get(bot + x1),
            self.sq_sum.get(top + x0),
            self.sq_sum.get(top + x1),
            self.sq_sum.get(bot + x0),
        ) else {
            return 0;
        };

        q_br.wrapping_add(q_tl)
            .wrapping_sub(q_tr)
            .wrapping_sub(q_bl)
    }

    /// Returns `(sum(I^2), sum((I - mean)^2))` over `[x..x+w, y..y+h]` in O(1) time.
    #[inline(always)]
    #[must_use]
    pub fn window_sq_and_var(&self, x: usize, y: usize, w: usize, h: usize) -> (u64, f64) {
        let n = w.saturating_mul(h);
        if n == 0 {
            return (0, 0.0);
        }
        let (sum, sq) = self.window_sums(x, y, w, h);
        let nf = n as f64;
        let s = sum as f64;
        let var_energy = (sq as f64 - s * s / nf).max(0.0);
        (sq, var_energy)
    }
}

/// 2×2 box-downsampled pyramid level paired with its integral image.
#[derive(Debug, Clone)]
pub(crate) struct HalfPyramid {
    pub gray: GrayImage,
    pub integral: IntegralImage,
}

impl HalfPyramid {
    pub(crate) fn from_full_gray(full: &GrayImage) -> Self {
        let hw = (full.width / 2) as usize;
        let hh = (full.height / 2) as usize;
        let stride = hw + 1;
        let pixels = vec![0u8; hw.saturating_mul(hh)];
        let sum = vec![0u32; stride.saturating_mul(hh + 1)];
        let sq_sum = vec![0u64; stride.saturating_mul(hh + 1)];
        Self::from_full_gray_with_buffers(full, pixels, sum, sq_sum)
    }

    pub(crate) fn from_full_gray_with_buffers(
        full: &GrayImage,
        mut pixels: Vec<u8>,
        mut sum: Vec<u32>,
        mut sq_sum: Vec<u64>,
    ) -> Self {
        let hw = (full.width / 2) as usize;
        let hh = (full.height / 2) as usize;
        let fw = full.width as usize;
        let stride = hw + 1;
        let gray_total = hw.saturating_mul(hh);
        let int_total = stride.saturating_mul(hh + 1);
        if pixels.len() != gray_total {
            pixels.resize(gray_total, 0);
        }
        if sum.len() != int_total {
            sum.resize(int_total, 0);
        }
        if sq_sum.len() != int_total {
            sq_sum.resize(int_total, 0);
        }

        if hw > 0 && hh > 0 {
            let mut sum_rows = sum.chunks_exact_mut(stride);
            let mut sq_rows = sq_sum.chunks_exact_mut(stride);
            if let (Some(mut prev_s), Some(mut prev_sq)) = (sum_rows.next(), sq_rows.next()) {
                for (hy, ((dst, cur_s), cur_sq)) in pixels
                    .chunks_exact_mut(hw)
                    .zip(sum_rows)
                    .zip(sq_rows)
                    .enumerate()
                {
                    let r0_off = (hy * 2).saturating_mul(fw);
                    let r1_off = (hy * 2 + 1).saturating_mul(fw);
                    let (Some(r0), Some(r1)) = (
                        full.pixels.get(r0_off..r0_off + fw),
                        full.pixels.get(r1_off..r1_off + fw),
                    ) else {
                        dst.fill(0);
                        cur_s.copy_from_slice(prev_s);
                        cur_sq.copy_from_slice(prev_sq);
                        prev_s = cur_s;
                        prev_sq = cur_sq;
                        continue;
                    };
                    let mut row_s = 0u32;
                    let mut row_sq = 0u64;
                    for ((((((&[a0, a1], &[b0, b1]), out), &ps), cs), &psq), csq) in r0
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .zip(r1.as_chunks::<2>().0.iter())
                        .zip(dst.iter_mut())
                        .zip(prev_s.iter().skip(1))
                        .zip(cur_s.iter_mut().skip(1))
                        .zip(prev_sq.iter().skip(1))
                        .zip(cur_sq.iter_mut().skip(1))
                    {
                        let avg =
                            ((u32::from(a0) + u32::from(a1) + u32::from(b0) + u32::from(b1) + 2)
                                >> 2) as u8;
                        *out = avg;
                        let v32 = u32::from(avg);
                        let v64 = u64::from(avg);
                        row_s = row_s.wrapping_add(v32);
                        row_sq += v64 * v64;
                        *cs = ps.wrapping_add(row_s);
                        *csq = psq + row_sq;
                    }
                    prev_s = cur_s;
                    prev_sq = cur_sq;
                }
            }
        }

        Self {
            gray: GrayImage {
                width: hw as u32,
                height: hh as u32,
                pixels,
            },
            integral: IntegralImage {
                width: hw as u32,
                height: hh as u32,
                stride,
                sum,
                sq_sum,
            },
        }
    }
}

/// Converts a [`FrameView`] into a single-channel [`GrayImage`] using integer BT.601 weights.
#[must_use]
pub fn frame_view_to_gray(frame: FrameView<'_>) -> GrayImage {
    let w = frame.width as usize;
    let h = frame.height as usize;
    if w == 0 || h == 0 {
        return GrayImage {
            width: frame.width,
            height: frame.height,
            pixels: Vec::new(),
        };
    }
    let mut pixels = vec![0u8; w.saturating_mul(h)];

    match frame.format {
        PixelFormat::Gray8 => {
            for (y, dst) in pixels.chunks_exact_mut(w).enumerate() {
                let start = y.saturating_mul(frame.stride);
                if let Some(row) = frame.data.get(start..start + w) {
                    dst.copy_from_slice(row);
                } else {
                    dst.fill(0);
                }
            }
        }
        PixelFormat::Bgra8 => {
            let row_bytes = w.saturating_mul(4);
            for (y, dst) in pixels.chunks_exact_mut(w).enumerate() {
                let start = y.saturating_mul(frame.stride);
                if let Some(row) = frame.data.get(start..start + row_bytes) {
                    for (&[b, g, r, _], out) in row.as_chunks::<4>().0.iter().zip(dst.iter_mut()) {
                        *out = ((77 * u32::from(r) + 150 * u32::from(g) + 29 * u32::from(b)) >> 8)
                            as u8;
                    }
                } else {
                    dst.fill(0);
                }
            }
        }
        PixelFormat::Rgba8 => {
            let row_bytes = w.saturating_mul(4);
            for (y, dst) in pixels.chunks_exact_mut(w).enumerate() {
                let start = y.saturating_mul(frame.stride);
                if let Some(row) = frame.data.get(start..start + row_bytes) {
                    for (&[r, g, b, _], out) in row.as_chunks::<4>().0.iter().zip(dst.iter_mut()) {
                        *out = ((77 * u32::from(r) + 150 * u32::from(g) + 29 * u32::from(b)) >> 8)
                            as u8;
                    }
                } else {
                    dst.fill(0);
                }
            }
        }
    }
    GrayImage {
        width: frame.width,
        height: frame.height,
        pixels,
    }
}

/// Fused single-pass grayscale + integral image construction into caller-supplied buffers.
pub(crate) fn frame_view_to_gray_and_integral_with_buffers(
    frame: FrameView<'_>,
    mut pixels: Vec<u8>,
    mut sum: Vec<u32>,
    mut sq_sum: Vec<u64>,
) -> (GrayImage, IntegralImage) {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let stride = w + 1;
    let gray_total = w.saturating_mul(h);
    let int_total = stride.saturating_mul(h + 1);
    if pixels.len() != gray_total {
        pixels.resize(gray_total, 0);
    }
    if sum.len() != int_total {
        sum.resize(int_total, 0);
    }
    if sq_sum.len() != int_total {
        sq_sum.resize(int_total, 0);
    }

    if w > 0 && h > 0 {
        let mut sum_rows = sum.chunks_exact_mut(stride);
        let mut sq_rows = sq_sum.chunks_exact_mut(stride);
        if let (Some(mut prev_s), Some(mut prev_sq)) = (sum_rows.next(), sq_rows.next()) {
            match frame.format {
                PixelFormat::Gray8 => {
                    for (y, ((dst, cur_s), cur_sq)) in pixels
                        .chunks_exact_mut(w)
                        .zip(sum_rows)
                        .zip(sq_rows)
                        .enumerate()
                    {
                        let start = y.saturating_mul(frame.stride);
                        if let Some(row) = frame.data.get(start..start + w) {
                            dst.copy_from_slice(row);
                            let mut row_s = 0u32;
                            let mut row_sq = 0u64;
                            for ((((&px, &ps), cs), &psq), csq) in row
                                .iter()
                                .zip(prev_s.iter().skip(1))
                                .zip(cur_s.iter_mut().skip(1))
                                .zip(prev_sq.iter().skip(1))
                                .zip(cur_sq.iter_mut().skip(1))
                            {
                                let v32 = u32::from(px);
                                let v64 = u64::from(px);
                                row_s = row_s.wrapping_add(v32);
                                row_sq += v64 * v64;
                                *cs = ps.wrapping_add(row_s);
                                *csq = psq + row_sq;
                            }
                        } else {
                            dst.fill(0);
                            cur_s.copy_from_slice(prev_s);
                            cur_sq.copy_from_slice(prev_sq);
                        }
                        prev_s = cur_s;
                        prev_sq = cur_sq;
                    }
                }
                PixelFormat::Bgra8 => {
                    let row_bytes = w.saturating_mul(4);
                    for (y, ((dst, cur_s), cur_sq)) in pixels
                        .chunks_exact_mut(w)
                        .zip(sum_rows)
                        .zip(sq_rows)
                        .enumerate()
                    {
                        let start = y.saturating_mul(frame.stride);
                        if let Some(row) = frame.data.get(start..start + row_bytes) {
                            let mut row_s = 0u32;
                            let mut row_sq = 0u64;
                            for (((((&[b, g, r, _], out), &ps), cs), &psq), csq) in row
                                .as_chunks::<4>()
                                .0
                                .iter()
                                .zip(dst.iter_mut())
                                .zip(prev_s.iter().skip(1))
                                .zip(cur_s.iter_mut().skip(1))
                                .zip(prev_sq.iter().skip(1))
                                .zip(cur_sq.iter_mut().skip(1))
                            {
                                let luma =
                                    ((77 * u32::from(r) + 150 * u32::from(g) + 29 * u32::from(b))
                                        >> 8) as u8;
                                *out = luma;
                                let v32 = u32::from(luma);
                                let v64 = u64::from(luma);
                                row_s = row_s.wrapping_add(v32);
                                row_sq += v64 * v64;
                                *cs = ps.wrapping_add(row_s);
                                *csq = psq + row_sq;
                            }
                        } else {
                            dst.fill(0);
                            cur_s.copy_from_slice(prev_s);
                            cur_sq.copy_from_slice(prev_sq);
                        }
                        prev_s = cur_s;
                        prev_sq = cur_sq;
                    }
                }
                PixelFormat::Rgba8 => {
                    let row_bytes = w.saturating_mul(4);
                    for (y, ((dst, cur_s), cur_sq)) in pixels
                        .chunks_exact_mut(w)
                        .zip(sum_rows)
                        .zip(sq_rows)
                        .enumerate()
                    {
                        let start = y.saturating_mul(frame.stride);
                        if let Some(row) = frame.data.get(start..start + row_bytes) {
                            let mut row_s = 0u32;
                            let mut row_sq = 0u64;
                            for (((((&[r, g, b, _], out), &ps), cs), &psq), csq) in row
                                .as_chunks::<4>()
                                .0
                                .iter()
                                .zip(dst.iter_mut())
                                .zip(prev_s.iter().skip(1))
                                .zip(cur_s.iter_mut().skip(1))
                                .zip(prev_sq.iter().skip(1))
                                .zip(cur_sq.iter_mut().skip(1))
                            {
                                let luma =
                                    ((77 * u32::from(r) + 150 * u32::from(g) + 29 * u32::from(b))
                                        >> 8) as u8;
                                *out = luma;
                                let v32 = u32::from(luma);
                                let v64 = u64::from(luma);
                                row_s = row_s.wrapping_add(v32);
                                row_sq += v64 * v64;
                                *cs = ps.wrapping_add(row_s);
                                *csq = psq + row_sq;
                            }
                        } else {
                            dst.fill(0);
                            cur_s.copy_from_slice(prev_s);
                            cur_sq.copy_from_slice(prev_sq);
                        }
                        prev_s = cur_s;
                        prev_sq = cur_sq;
                    }
                }
            }
        }
    }

    (
        GrayImage {
            width: frame.width,
            height: frame.height,
            pixels,
        },
        IntegralImage {
            width: frame.width,
            height: frame.height,
            stride,
            sum,
            sq_sum,
        },
    )
}

/// Preprocessed frame holding grayscale pixels, integral images, and lazily initialized pyramids.
///
/// Build once per captured frame and share across all template queries on that frame.
#[derive(Debug, Clone)]
pub struct PreparedFrame {
    /// Caller-assigned frame sequence number.
    pub seq: u64,
    /// Full-resolution 8-bit grayscale image.
    pub gray: GrayImage,
    integral: IntegralImage,
    half: OnceLock<HalfPyramid>,
    quarter: OnceLock<HalfPyramid>,
    raw_color: Option<FrameBuffer>,
}

impl PreparedFrame {
    /// Constructs a [`PreparedFrame`] from an existing [`GrayImage`].
    #[must_use]
    pub fn new(seq: u64, gray: GrayImage) -> Self {
        let integral = IntegralImage::from_gray(&gray);
        Self {
            seq,
            gray,
            integral,
            half: OnceLock::new(),
            quarter: OnceLock::new(),
            raw_color: None,
        }
    }

    /// Constructs a [`PreparedFrame`] from a [`GrayImage`] using a caller-owned [`FramePool`].
    #[must_use]
    pub fn new_in_pool(seq: u64, gray: GrayImage, pool: &mut FramePool) -> Self {
        let integral = IntegralImage::from_gray_in_pool(&gray, pool);
        Self {
            seq,
            gray,
            integral,
            half: OnceLock::new(),
            quarter: OnceLock::new(),
            raw_color: None,
        }
    }

    /// Converts a raw [`FrameView`] into a [`PreparedFrame`] in a single memory pass.
    #[must_use]
    pub fn from_view(seq: u64, frame: FrameView<'_>) -> Self {
        let w = frame.width as usize;
        let h = frame.height as usize;
        let stride = w + 1;
        let pixels = vec![0u8; w.saturating_mul(h)];
        let sum = vec![0u32; stride.saturating_mul(h + 1)];
        let sq_sum = vec![0u64; stride.saturating_mul(h + 1)];
        Self::from_view_with_buffers(seq, frame, pixels, sum, sq_sum)
    }

    /// Converts a raw [`FrameView`] using buffers checked out from `pool`.
    #[must_use]
    pub fn from_view_in_pool(seq: u64, frame: FrameView<'_>, pool: &mut FramePool) -> Self {
        let pixels = pool.checkout_gray(frame.width, frame.height);
        let (sum, sq_sum) = pool.checkout_integral(frame.width, frame.height);
        Self::from_view_with_buffers(seq, frame, pixels, sum, sq_sum)
    }

    pub(crate) fn from_view_with_buffers(
        seq: u64,
        frame: FrameView<'_>,
        pixels: Vec<u8>,
        sum: Vec<u32>,
        sq_sum: Vec<u64>,
    ) -> Self {
        let (gray, integral) =
            frame_view_to_gray_and_integral_with_buffers(frame, pixels, sum, sq_sum);
        Self {
            seq,
            gray,
            integral,
            half: OnceLock::new(),
            quarter: OnceLock::new(),
            raw_color: None,
        }
    }

    /// Converts a raw [`FrameView`] and retains an owned color copy for color-keyed templates.
    #[must_use]
    pub fn from_view_with_color(seq: u64, frame: FrameView<'_>) -> Self {
        let mut prepared = Self::from_view(seq, frame);
        prepared.raw_color = Some(FrameBuffer::from_view(frame));
        prepared
    }

    /// Attaches an owned color buffer for color-keyed template matching.
    pub fn attach_color(&mut self, color: FrameBuffer) {
        self.raw_color = Some(color);
    }

    /// Returns a borrowed view of the attached color buffer, if present.
    #[must_use]
    pub fn color_view(&self) -> Option<FrameView<'_>> {
        self.raw_color.as_ref().map(FrameBuffer::as_view)
    }

    /// Returns a reference to the full-resolution [`IntegralImage`].
    #[inline]
    #[must_use]
    pub const fn integral(&self) -> &IntegralImage {
        &self.integral
    }

    /// Lazily computes and caches the 1/2-scale pyramid level (optionally using pooled buffers).
    #[inline]
    pub(crate) fn half_pyramid(&self) -> &HalfPyramid {
        self.half
            .get_or_init(|| HalfPyramid::from_full_gray(&self.gray))
    }

    /// Lazily computes and caches the 1/4-scale pyramid level.
    #[inline]
    pub(crate) fn quarter_pyramid(&self) -> &HalfPyramid {
        self.quarter
            .get_or_init(|| HalfPyramid::from_full_gray(&self.half_pyramid().gray))
    }

    /// Pre-warms the 1/2 (and optionally 1/4) pyramid levels using buffers from `pool`
    /// so that matching never allocates pyramid buffers on the hot path.
    pub fn warm_pyramids_in_pool(&self, pool: &mut FramePool) {
        let hw = self.gray.width / 2;
        let hh = self.gray.height / 2;
        let half = self.half.get_or_init(|| {
            let pixels = pool.checkout_gray(hw, hh);
            let (sum, sq_sum) = pool.checkout_integral(hw, hh);
            HalfPyramid::from_full_gray_with_buffers(&self.gray, pixels, sum, sq_sum)
        });
        let qw = hw / 2;
        let qh = hh / 2;
        let _ = self.quarter.get_or_init(|| {
            let pixels = pool.checkout_gray(qw, qh);
            let (sum, sq_sum) = pool.checkout_integral(qw, qh);
            HalfPyramid::from_full_gray_with_buffers(&half.gray, pixels, sum, sq_sum)
        });
    }

    pub(crate) fn into_parts(
        self,
    ) -> (
        GrayImage,
        IntegralImage,
        Option<HalfPyramid>,
        Option<HalfPyramid>,
    ) {
        (
            self.gray,
            self.integral,
            self.half.into_inner(),
            self.quarter.into_inner(),
        )
    }

    /// Frame width in pixels.
    #[inline]
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.gray.width
    }

    /// Frame height in pixels.
    #[inline]
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.gray.height
    }
}
