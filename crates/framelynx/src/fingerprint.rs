//! Compact frame fingerprinting, 64-bit perceptual region hashing, and VLM change-debounce gating.
//!
//! - [`FrameFingerprint`]: 8×8 grid-sampled grayscale summary (64× memory reduction, e.g.
//!   1280×960 -> 19.2 KB) with zero-allocation in-place `diff_and_update`.
//! - [`RegionHash64`]: 8×8 mean-thresholded 64-bit perceptual hash (`aHash`) with Hamming distance.
//! - [`ChangeDetector`]: `Idle -> Changing -> Settled` debounce state machine built on
//!   [`FrameFingerprint`], designed to gate expensive VLM/OCR calls until screen animations finish.

use crate::frame::PreparedFrame;
use crate::types::{GrayImage, Rect};

/// Default horizontal and vertical sampling stride for [`FrameFingerprint`] (64× area reduction).
pub const FINGERPRINT_STRIDE: usize = 8;

/// Uniform grid-downsampled grayscale frame fingerprint supporting zero-allocation diffing.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FrameFingerprint {
    stride: usize,
    width: u32,
    height: u32,
    samples: Vec<u8>,
}

impl Default for FrameFingerprint {
    fn default() -> Self {
        Self::with_stride(FINGERPRINT_STRIDE)
    }
}

#[inline]
fn sampling_grid(w: usize, h: usize, stride: usize) -> (usize, usize, usize, usize, usize, usize) {
    let eff_stride = stride.max(1);
    let step_x = if w < eff_stride { 1 } else { eff_stride };
    let step_y = if h < eff_stride { 1 } else { eff_stride };
    let off_x = step_x / 2;
    let off_y = step_y / 2;
    let sw = w.div_ceil(step_x);
    let sh = h.div_ceil(step_y);
    (step_x, step_y, off_x, off_y, sw, sh)
}

impl FrameFingerprint {
    /// Creates an empty fingerprint configured with a custom sampling stride (`>= 1`).
    #[must_use]
    pub fn with_stride(stride: usize) -> Self {
        Self {
            stride: stride.max(1),
            width: 0,
            height: 0,
            samples: Vec::new(),
        }
    }

    /// Samples a full [`GrayImage`] with the default stride (`8`).
    #[must_use]
    pub fn from_gray(gray: &GrayImage) -> Self {
        Self::from_gray_with_stride(gray, FINGERPRINT_STRIDE)
    }

    /// Samples a full [`GrayImage`] with a custom stride (`>= 1`).
    #[must_use]
    pub fn from_gray_with_stride(gray: &GrayImage, stride: usize) -> Self {
        let mut fp = Self::with_stride(stride);
        fp.update_from_gray(gray);
        fp
    }

    /// Samples `region` of `gray` using the default stride (empty `region` falls back to full frame).
    #[must_use]
    pub fn from_gray_region(gray: &GrayImage, region: Rect) -> Self {
        let mut fp = Self::default();
        fp.update_from_gray_region(gray, region);
        fp
    }

    /// Configured sampling stride.
    #[must_use]
    pub const fn stride(&self) -> usize {
        self.stride
    }

    /// Sampled grid width.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Sampled grid height.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Total sampled byte count.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.samples.len()
    }

    /// Returns `true` if no samples are stored.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.width == 0 || self.height == 0
    }

    /// Updates this fingerprint in place from `gray`, reusing existing capacity.
    pub fn update_from_gray(&mut self, gray: &GrayImage) {
        let w = gray.width as usize;
        let h = gray.height as usize;
        self.samples.clear();
        if w == 0 || h == 0 {
            self.width = 0;
            self.height = 0;
            return;
        }

        let (step_x, step_y, off_x, off_y, sw, sh) = sampling_grid(w, h, self.stride);
        self.width = sw as u32;
        self.height = sh as u32;
        let needed = sw.saturating_mul(sh);
        if self.samples.capacity() < needed {
            self.samples.reserve(needed - self.samples.capacity());
        }

        let last_x = w - 1;
        let last_y = h - 1;
        for sy in 0..sh {
            let y = sy.saturating_mul(step_y).saturating_add(off_y).min(last_y);
            let row_base = y.saturating_mul(w);
            for sx in 0..sw {
                let x = sx.saturating_mul(step_x).saturating_add(off_x).min(last_x);
                let px = gray.pixels.get(row_base + x).copied().unwrap_or(0);
                self.samples.push(px);
            }
        }
    }

    /// Updates this fingerprint in place from `region` (empty `region` falls back to full frame).
    pub fn update_from_gray_region(&mut self, gray: &GrayImage, region: Rect) {
        if region.is_empty() {
            self.update_from_gray(gray);
            return;
        }
        let eff = region.clamp_to(gray.width, gray.height);
        let fw = gray.width as usize;
        let rw = eff.width as usize;
        let rh = eff.height as usize;
        self.samples.clear();
        if fw == 0 || rw == 0 || rh == 0 {
            self.width = 0;
            self.height = 0;
            return;
        }

        let (step_x, step_y, off_x, off_y, sw, sh) = sampling_grid(rw, rh, self.stride);
        self.width = sw as u32;
        self.height = sh as u32;
        let needed = sw.saturating_mul(sh);
        if self.samples.capacity() < needed {
            self.samples.reserve(needed - self.samples.capacity());
        }

        let rx = eff.x as usize;
        let ry = eff.y as usize;
        let last_dx = rw - 1;
        let last_dy = rh - 1;
        for sy in 0..sh {
            let y = ry.saturating_add(sy.saturating_mul(step_y).saturating_add(off_y).min(last_dy));
            let row_base = y.saturating_mul(fw);
            for sx in 0..sw {
                let x =
                    rx.saturating_add(sx.saturating_mul(step_x).saturating_add(off_x).min(last_dx));
                let px = gray.pixels.get(row_base + x).copied().unwrap_or(0);
                self.samples.push(px);
            }
        }
    }

    /// Computes mean absolute grayscale difference (`0.0..=255.0`) against another fingerprint.
    #[must_use]
    pub fn mean_abs_diff(&self, other: &Self) -> f32 {
        let common_w = self.width.min(other.width) as usize;
        let common_h = self.height.min(other.height) as usize;
        if common_w == 0 || common_h == 0 {
            return 0.0;
        }
        if self.width == other.width && self.height == other.height {
            let count = self.samples.len().min(other.samples.len());
            if count == 0 {
                return 0.0;
            }
            let mut sum = 0u64;
            for (&a, &b) in self.samples.iter().zip(other.samples.iter()) {
                sum = sum.saturating_add(u64::from(a.abs_diff(b)));
            }
            return (sum as f64 / (count as f64)) as f32;
        }

        let aw = self.width as usize;
        let bw = other.width as usize;
        let mut sum = 0u64;
        for row in 0..common_h {
            let a_off = row.saturating_mul(aw);
            let b_off = row.saturating_mul(bw);
            if let (Some(a_slice), Some(b_slice)) = (
                self.samples.get(a_off..a_off + common_w),
                other.samples.get(b_off..b_off + common_w),
            ) {
                for (&pa, &pb) in a_slice.iter().zip(b_slice.iter()) {
                    sum = sum.saturating_add(u64::from(pa.abs_diff(pb)));
                }
            }
        }
        (sum as f64 / ((common_w.saturating_mul(common_h)) as f64)) as f32
    }

    /// Zero-allocation mean absolute difference against a full [`GrayImage`].
    #[must_use]
    pub fn mean_abs_diff_gray(&self, gray: &GrayImage) -> f32 {
        let w = gray.width as usize;
        let h = gray.height as usize;
        if self.is_empty() || w == 0 || h == 0 {
            return 0.0;
        }
        let (step_x, step_y, off_x, off_y, sw, sh) = sampling_grid(w, h, self.stride);
        let common_w = (self.width as usize).min(sw);
        let common_h = (self.height as usize).min(sh);
        if common_w == 0 || common_h == 0 {
            return 0.0;
        }

        let aw = self.width as usize;
        let last_x = w - 1;
        let last_y = h - 1;
        let mut sum = 0u64;
        for sy in 0..common_h {
            let y = sy.saturating_mul(step_y).saturating_add(off_y).min(last_y);
            let row_base = y.saturating_mul(w);
            let fp_row_base = sy.saturating_mul(aw);
            if let Some(fp_row) = self.samples.get(fp_row_base..fp_row_base + common_w) {
                for (sx, &prev_px) in fp_row.iter().enumerate() {
                    let x = sx.saturating_mul(step_x).saturating_add(off_x).min(last_x);
                    let cur_px = gray.pixels.get(row_base + x).copied().unwrap_or(0);
                    sum = sum.saturating_add(u64::from(prev_px.abs_diff(cur_px)));
                }
            }
        }
        (sum as f64 / ((common_w.saturating_mul(common_h)) as f64)) as f32
    }

    /// Single-pass in-place diff and update against `gray` (zero heap allocation after warm-up).
    pub fn diff_and_update(&mut self, gray: &GrayImage) -> f32 {
        let w = gray.width as usize;
        let h = gray.height as usize;
        if w == 0 || h == 0 {
            self.width = 0;
            self.height = 0;
            self.samples.clear();
            return 0.0;
        }

        let (step_x, step_y, off_x, off_y, sw, sh) = sampling_grid(w, h, self.stride);
        let total = sw.saturating_mul(sh);
        if self.width as usize == sw && self.height as usize == sh && self.samples.len() == total {
            let last_x = w - 1;
            let last_y = h - 1;
            let mut sum = 0u64;
            let mut idx = 0usize;
            for sy in 0..sh {
                let y = sy.saturating_mul(step_y).saturating_add(off_y).min(last_y);
                let row_base = y.saturating_mul(w);
                for sx in 0..sw {
                    let x = sx.saturating_mul(step_x).saturating_add(off_x).min(last_x);
                    let new_px = gray.pixels.get(row_base + x).copied().unwrap_or(0);
                    if let Some(slot) = self.samples.get_mut(idx) {
                        sum = sum.saturating_add(u64::from((*slot).abs_diff(new_px)));
                        *slot = new_px;
                    }
                    idx += 1;
                }
            }
            return (sum as f64 / (total as f64)) as f32;
        }

        let diff = self.mean_abs_diff_gray(gray);
        self.update_from_gray(gray);
        diff
    }

    /// Zero-allocation mean absolute difference against `region` of `gray`.
    #[must_use]
    pub fn mean_abs_diff_gray_region(&self, gray: &GrayImage, region: Rect) -> f32 {
        if region.is_empty() {
            return self.mean_abs_diff_gray(gray);
        }
        let eff = region.clamp_to(gray.width, gray.height);
        let fw = gray.width as usize;
        let rw = eff.width as usize;
        let rh = eff.height as usize;
        if self.is_empty() || fw == 0 || rw == 0 || rh == 0 {
            return 0.0;
        }
        let (step_x, step_y, off_x, off_y, sw, sh) = sampling_grid(rw, rh, self.stride);
        let common_w = (self.width as usize).min(sw);
        let common_h = (self.height as usize).min(sh);
        if common_w == 0 || common_h == 0 {
            return 0.0;
        }

        let aw = self.width as usize;
        let rx = eff.x as usize;
        let ry = eff.y as usize;
        let last_dx = rw - 1;
        let last_dy = rh - 1;
        let mut sum = 0u64;
        for sy in 0..common_h {
            let y = ry.saturating_add(sy.saturating_mul(step_y).saturating_add(off_y).min(last_dy));
            let row_base = y.saturating_mul(fw);
            let fp_row_base = sy.saturating_mul(aw);
            if let Some(fp_row) = self.samples.get(fp_row_base..fp_row_base + common_w) {
                for (sx, &prev_px) in fp_row.iter().enumerate() {
                    let x = rx.saturating_add(
                        sx.saturating_mul(step_x).saturating_add(off_x).min(last_dx),
                    );
                    let cur_px = gray.pixels.get(row_base + x).copied().unwrap_or(0);
                    sum = sum.saturating_add(u64::from(prev_px.abs_diff(cur_px)));
                }
            }
        }
        (sum as f64 / ((common_w.saturating_mul(common_h)) as f64)) as f32
    }

    /// Single-pass in-place diff and update against `region` of `gray` (zero heap allocation).
    pub fn diff_and_update_region(&mut self, gray: &GrayImage, region: Rect) -> f32 {
        if region.is_empty() {
            return self.diff_and_update(gray);
        }
        let eff = region.clamp_to(gray.width, gray.height);
        let fw = gray.width as usize;
        let rw = eff.width as usize;
        let rh = eff.height as usize;
        if fw == 0 || rw == 0 || rh == 0 {
            self.width = 0;
            self.height = 0;
            self.samples.clear();
            return 0.0;
        }

        let (step_x, step_y, off_x, off_y, sw, sh) = sampling_grid(rw, rh, self.stride);
        let total = sw.saturating_mul(sh);
        if self.width as usize == sw && self.height as usize == sh && self.samples.len() == total {
            let rx = eff.x as usize;
            let ry = eff.y as usize;
            let last_dx = rw - 1;
            let last_dy = rh - 1;
            let mut sum = 0u64;
            let mut idx = 0usize;
            for sy in 0..sh {
                let y =
                    ry.saturating_add(sy.saturating_mul(step_y).saturating_add(off_y).min(last_dy));
                let row_base = y.saturating_mul(fw);
                for sx in 0..sw {
                    let x = rx.saturating_add(
                        sx.saturating_mul(step_x).saturating_add(off_x).min(last_dx),
                    );
                    let new_px = gray.pixels.get(row_base + x).copied().unwrap_or(0);
                    if let Some(slot) = self.samples.get_mut(idx) {
                        sum = sum.saturating_add(u64::from((*slot).abs_diff(new_px)));
                        *slot = new_px;
                    }
                    idx += 1;
                }
            }
            return (sum as f64 / (total as f64)) as f32;
        }

        let diff = self.mean_abs_diff_gray_region(gray, region);
        self.update_from_gray_region(gray, region);
        diff
    }
}

/// 64-bit 8×8 mean-thresholded perceptual hash (`aHash`) for a grayscale region.
///
/// Low-contrast / uniform regions (dynamic range `< 16`) yield `RegionHash64(0)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RegionHash64(pub u64);

impl RegionHash64 {
    /// Computes the 64-bit perceptual hash for `roi` inside `gray`.
    #[must_use]
    pub fn compute(gray: &GrayImage, roi: Rect) -> Self {
        Self(compute_region_signature_64(gray, roi))
    }

    /// Returns the raw `u64` bitmask.
    #[inline]
    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }

    /// Returns `true` if the region lacked sufficient contrast (`0`).
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns the Hamming distance (`0..=64`) between two hashes.
    #[inline]
    #[must_use]
    pub const fn hamming_distance(self, other: Self) -> u32 {
        (self.0 ^ other.0).count_ones()
    }
}

/// Computes a 64-bit 8×8 mean-thresholded perceptual signature for `roi` (returns `0` on flat regions).
#[must_use]
pub fn compute_region_signature_64(gray: &GrayImage, roi: Rect) -> u64 {
    if gray.is_empty() || roi.is_empty() {
        return 0;
    }
    let eff = roi.clamp_to(gray.width, gray.height);
    if eff.width < 4 || eff.height < 4 {
        return 0;
    }

    let mut cells = [0u32; 64];
    let mut min_v = u32::MAX;
    let mut max_v = 0u32;
    let mut total = 0u32;

    for (idx, cell_out) in cells.iter_mut().enumerate() {
        let gx = (idx % 8) as u32;
        let gy = (idx / 8) as u32;
        let x0 = eff.x + (gx * eff.width) / 8;
        let x1 = (eff.x + ((gx + 1) * eff.width) / 8).max(x0 + 1);
        let y0 = eff.y + (gy * eff.height) / 8;
        let y1 = (eff.y + ((gy + 1) * eff.height) / 8).max(y0 + 1);

        let mut sum = 0u32;
        let mut cnt = 0u32;
        for y in y0..y1.min(eff.bottom()) {
            for x in x0..x1.min(eff.right()) {
                sum = sum.saturating_add(u32::from(gray.get(x, y)));
                cnt = cnt.saturating_add(1);
            }
        }
        let avg = sum.checked_div(cnt).unwrap_or(0);
        *cell_out = avg;
        min_v = min_v.min(avg);
        max_v = max_v.max(avg);
        total = total.saturating_add(avg);
    }

    if max_v.saturating_sub(min_v) < 16 {
        return 0;
    }
    let mean = total / 64;
    let mut sig = 0u64;
    for (idx, &v) in cells.iter().enumerate() {
        if v > mean {
            sig |= 1u64 << idx;
        }
    }
    sig
}

/// Configuration for [`ChangeDetector`], a debounce state machine for VLM / OCR gating.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ChangeDetectorConfig {
    /// Mean absolute grayscale difference threshold that triggers transition from `Idle` to `Changing`.
    pub change_threshold: f32,
    /// Mean absolute grayscale difference at or below which consecutive frames count as settled.
    pub settle_threshold: f32,
    /// Number of consecutive settled frames required before emitting [`ChangeEvent::Settled`].
    pub settle_frames: u32,
    /// Optional ROI to monitor (empty `Rect` monitors the full frame).
    pub roi: Rect,
    /// Fingerprint sampling stride (default `8`).
    pub stride: usize,
}

impl Default for ChangeDetectorConfig {
    fn default() -> Self {
        Self {
            change_threshold: 2.5,
            settle_threshold: 0.8,
            settle_frames: 2,
            roi: Rect::default(),
            stride: FINGERPRINT_STRIDE,
        }
    }
}

/// Internal state of [`ChangeDetector`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ChangeState {
    /// No baseline frame has been observed yet.
    Uninitialized,
    /// Scene is quiescent; waiting for a change exceeding `change_threshold`.
    Idle,
    /// Significant visual change occurred; waiting for `settle_frames` consecutive quiet frames.
    Changing,
}

/// Event emitted by [`ChangeDetector::observe`] on each incoming frame.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ChangeEvent {
    /// First frame captured as the initial baseline.
    Initialized,
    /// Scene remained below `change_threshold` while `Idle`.
    Unchanged {
        /// Frame-to-frame mean absolute difference.
        diff: f32,
    },
    /// Scene is actively changing or still settling after a change.
    Changing {
        /// Current frame-to-frame difference.
        diff: f32,
        /// Peak difference observed since leaving `Idle`.
        peak_diff: f32,
    },
    /// Scene changed and subsequently stayed below `settle_threshold` for `settle_frames` frames.
    ///
    /// This is the ideal trigger to dispatch a downstream VLM / OCR inspection.
    Settled {
        /// Final settling frame difference.
        diff: f32,
        /// Peak difference observed during the transition burst.
        peak_diff: f32,
        /// Number of consecutive quiet frames that satisfied settlement.
        stable_frames: u32,
    },
}

/// Stateful screen-change debounce detector built on [`FrameFingerprint`].
#[derive(Debug, Clone)]
pub struct ChangeDetector {
    config: ChangeDetectorConfig,
    fingerprint: FrameFingerprint,
    state: ChangeState,
    peak_diff: f32,
    stable_count: u32,
}

impl Default for ChangeDetector {
    fn default() -> Self {
        Self::new(ChangeDetectorConfig::default())
    }
}

impl ChangeDetector {
    /// Creates a new [`ChangeDetector`] with the given configuration.
    #[must_use]
    pub fn new(config: ChangeDetectorConfig) -> Self {
        Self {
            fingerprint: FrameFingerprint::with_stride(config.stride),
            config,
            state: ChangeState::Uninitialized,
            peak_diff: 0.0,
            stable_count: 0,
        }
    }

    /// Returns the detector configuration.
    #[must_use]
    pub const fn config(&self) -> &ChangeDetectorConfig {
        &self.config
    }

    /// Returns the current state-machine phase.
    #[must_use]
    pub const fn state(&self) -> ChangeState {
        self.state
    }

    /// Resets the detector back to [`ChangeState::Uninitialized`].
    pub fn reset(&mut self) {
        self.fingerprint = FrameFingerprint::with_stride(self.config.stride);
        self.state = ChangeState::Uninitialized;
        self.peak_diff = 0.0;
        self.stable_count = 0;
    }

    /// Ingests a grayscale frame, updating the internal fingerprint in place (zero heap allocation
    /// once initialized) and returning the resulting [`ChangeEvent`].
    pub fn observe(&mut self, gray: &GrayImage) -> ChangeEvent {
        if self.state == ChangeState::Uninitialized {
            self.fingerprint
                .update_from_gray_region(gray, self.config.roi);
            self.state = ChangeState::Idle;
            self.peak_diff = 0.0;
            self.stable_count = 0;
            return ChangeEvent::Initialized;
        }

        let diff = self
            .fingerprint
            .diff_and_update_region(gray, self.config.roi);

        match self.state {
            ChangeState::Uninitialized => ChangeEvent::Initialized,
            ChangeState::Idle => {
                if diff >= self.config.change_threshold {
                    if self.config.settle_frames == 0 {
                        return ChangeEvent::Settled {
                            diff,
                            peak_diff: diff,
                            stable_frames: 0,
                        };
                    }
                    self.state = ChangeState::Changing;
                    self.peak_diff = diff;
                    self.stable_count = 0;
                    ChangeEvent::Changing {
                        diff,
                        peak_diff: diff,
                    }
                } else {
                    ChangeEvent::Unchanged { diff }
                }
            }
            ChangeState::Changing => {
                if diff <= self.config.settle_threshold {
                    self.stable_count = self.stable_count.saturating_add(1);
                    if self.stable_count >= self.config.settle_frames {
                        let peak_diff = self.peak_diff;
                        let stable_frames = self.stable_count;
                        self.state = ChangeState::Idle;
                        self.peak_diff = 0.0;
                        self.stable_count = 0;
                        return ChangeEvent::Settled {
                            diff,
                            peak_diff,
                            stable_frames,
                        };
                    }
                    ChangeEvent::Changing {
                        diff,
                        peak_diff: self.peak_diff,
                    }
                } else {
                    self.stable_count = 0;
                    if diff > self.peak_diff {
                        self.peak_diff = diff;
                    }
                    ChangeEvent::Changing {
                        diff,
                        peak_diff: self.peak_diff,
                    }
                }
            }
        }
    }

    /// Convenience wrapper over [`Self::observe`] for [`PreparedFrame`].
    pub fn observe_frame(&mut self, frame: &PreparedFrame) -> ChangeEvent {
        self.observe(&frame.gray)
    }
}
