//! Deterministic lightweight OCR primitives (`ocr` feature):
//! - [`TextRecognizer`] trait unifying label and integer recognition;
//! - [`BitmapDigitRecognizer`]: configurable column-projection 5×7 bitmap digit recognizer supporting
//!   light-on-dark, dark-on-light, and automatic polarity detection;
//! - [`SignatureLabelMatcher`]: dictionary label matcher using [`RegionHash64`] Hamming distance;
//! - [`stamp_digits_5x7_gray`]: helper for rendering synthetic 5×7 digits into grayscale frames.

use crate::fingerprint::RegionHash64;
use crate::types::{FrameView, GrayImage, Rect};

/// Standard 5×7 bitmap digit glyphs (`0..=9`, low 5 bits per row, MSB on the left).
pub const DIGIT_FONT_5X7: [[u8; 7]; 10] = [
    // 0
    [
        0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110,
    ],
    // 1
    [
        0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
    ],
    // 2
    [
        0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111,
    ],
    // 3
    [
        0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110,
    ],
    // 4
    [
        0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
    ],
    // 5
    [
        0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110,
    ],
    // 6
    [
        0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110,
    ],
    // 7
    [
        0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
    ],
    // 8
    [
        0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
    ],
    // 9
    [
        0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100,
    ],
];

/// Renders ASCII digits from `text` into `gray` using [`DIGIT_FONT_5X7`] at integer `scale`.
pub fn stamp_digits_5x7_gray(
    gray: &mut GrayImage,
    origin_x: u32,
    origin_y: u32,
    scale: u32,
    text: &str,
    fg_luma: u8,
) {
    let sc = scale.max(1);
    let mut cursor_x = origin_x;
    for ch in text.chars() {
        let Some(digit_idx) = ch.to_digit(10).map(|d| d as usize) else {
            cursor_x = cursor_x.saturating_add(3 * sc);
            continue;
        };
        if let Some(glyph) = DIGIT_FONT_5X7.get(digit_idx) {
            for (ry, &row_bits) in glyph.iter().enumerate() {
                for cx in 0..5u32 {
                    let bit_set = ((row_bits >> (4 - cx)) & 1) == 1;
                    if !bit_set {
                        continue;
                    }
                    for dy in 0..sc {
                        for dx in 0..sc {
                            let px = cursor_x.saturating_add(cx * sc + dx);
                            let py = origin_y.saturating_add((ry as u32) * sc + dy);
                            gray.set(px, py, fg_luma);
                        }
                    }
                }
            }
        }
        cursor_x = cursor_x.saturating_add(6 * sc);
    }
}

/// Recognized text label paired with a confidence score in `[0.0, 1.0]`.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RecognizedText {
    /// Recognized text string.
    pub text: String,
    /// Confidence score in `[0.0, 1.0]`.
    pub confidence: f32,
}

/// Unified trait for lightweight label and unsigned integer recognition on a UI ROI.
pub trait TextRecognizer: Send + Sync {
    /// Attempts to recognize a known text label inside `roi`.
    fn recognize_label(
        &self,
        gray: &GrayImage,
        view: FrameView<'_>,
        roi: Rect,
    ) -> Option<RecognizedText>;

    /// Attempts to recognize an unsigned base-10 integer inside `roi`.
    fn recognize_uint(&self, gray: &GrayImage, view: FrameView<'_>, roi: Rect) -> Option<u64>;
}

/// Foreground-vs-background polarity for bitmap digit segmentation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Polarity {
    /// Bright digits rendered on a darker background (default).
    #[default]
    LightOnDark,
    /// Dark digits rendered on a brighter background.
    DarkOnLight,
    /// Automatically infer polarity by comparing the ROI border mean to the full ROI extrema.
    Auto,
}

/// Configuration for [`BitmapDigitRecognizer`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BitmapDigitConfig {
    /// Foreground/background contrast polarity.
    pub polarity: Polarity,
    /// Maximum number of digit segments accepted in one ROI (default `12`).
    pub max_digits: usize,
    /// Minimum dynamic range `max_luma - min_luma` required to treat ROI as non-empty (default `40`).
    pub min_contrast: u8,
    /// Optional absolute floor (for `LightOnDark`) or ceiling (for `DarkOnLight`) clamped onto the
    /// adaptive midpoint threshold.
    pub absolute_threshold_guard: Option<u8>,
    /// Minimum 5×7 glyph agreement score in `[0.0, 1.0]` per digit (default `0.68`).
    pub min_score: f32,
}

impl Default for BitmapDigitConfig {
    fn default() -> Self {
        Self {
            polarity: Polarity::LightOnDark,
            max_digits: 12,
            min_contrast: 40,
            absolute_threshold_guard: None,
            min_score: 0.68,
        }
    }
}

/// Deterministic 5×7 bitmap unsigned-integer recognizer using adaptive column projection.
#[derive(Debug, Clone)]
pub struct BitmapDigitRecognizer {
    config: BitmapDigitConfig,
    font: [[u8; 7]; 10],
}

impl Default for BitmapDigitRecognizer {
    fn default() -> Self {
        Self::new(BitmapDigitConfig::default())
    }
}

impl BitmapDigitRecognizer {
    /// Creates a recognizer with `config` and the default [`DIGIT_FONT_5X7`] glyphs.
    #[must_use]
    pub const fn new(config: BitmapDigitConfig) -> Self {
        Self {
            config,
            font: DIGIT_FONT_5X7,
        }
    }

    /// Replaces the 5×7 bitmap font table with custom glyphs (`0..=9`).
    #[must_use]
    pub const fn with_font(mut self, font: [[u8; 7]; 10]) -> Self {
        self.font = font;
        self
    }

    /// Returns the active configuration.
    #[must_use]
    pub const fn config(&self) -> &BitmapDigitConfig {
        &self.config
    }

    /// Recognizes an unsigned integer directly from `gray` inside `roi`.
    #[must_use]
    pub fn recognize_uint_gray(&self, gray: &GrayImage, roi: Rect) -> Option<u64> {
        if gray.is_empty() || roi.is_empty() || self.config.max_digits == 0 {
            return None;
        }
        let eff = roi.clamp_to(gray.width, gray.height);
        if eff.width < 3 || eff.height < 5 {
            return None;
        }

        let mut min_v = 255u8;
        let mut max_v = 0u8;
        let mut sum = 0u64;
        let mut total_px = 0u64;
        for y in eff.y..eff.bottom() {
            for x in eff.x..eff.right() {
                let v = gray.get(x, y);
                min_v = min_v.min(v);
                max_v = max_v.max(v);
                sum += u64::from(v);
                total_px += 1;
            }
        }
        if total_px == 0 || max_v.saturating_sub(min_v) < self.config.min_contrast {
            return None;
        }
        let mean = (sum / total_px) as u8;

        let light_on_dark = match self.config.polarity {
            Polarity::LightOnDark => true,
            Polarity::DarkOnLight => false,
            Polarity::Auto => {
                // Compare mean intensity to midpoint: if most pixels are darker than midpoint,
                // foreground strokes are bright on a dark background.
                let mid = u16::from(min_v) + (u16::from(max_v) - u16::from(min_v)) / 2;
                u16::from(mean) <= mid
            }
        };

        let threshold = if light_on_dark {
            let adaptive = mean.saturating_add(max_v.saturating_sub(mean) / 2);
            match self.config.absolute_threshold_guard {
                Some(floor) => adaptive.max(floor),
                None => adaptive,
            }
        } else {
            let adaptive = mean.saturating_sub(mean.saturating_sub(min_v) / 2);
            match self.config.absolute_threshold_guard {
                Some(ceil) => adaptive.min(ceil),
                None => adaptive,
            }
        };

        let is_fg = |v: u8| -> bool {
            if light_on_dark {
                v >= threshold
            } else {
                v <= threshold
            }
        };

        let mut segments: Vec<(u32, u32)> = Vec::new();
        let mut cur_start: Option<u32> = None;
        for x in eff.x..eff.right() {
            let mut has_fg = false;
            for y in eff.y..eff.bottom() {
                if is_fg(gray.get(x, y)) {
                    has_fg = true;
                    break;
                }
            }
            match (cur_start, has_fg) {
                (None, true) => cur_start = Some(x),
                (Some(sx), false) => {
                    segments.push((sx, x - sx));
                    cur_start = None;
                }
                _ => {}
            }
        }
        if let Some(sx) = cur_start {
            segments.push((sx, eff.right() - sx));
        }
        if segments.is_empty() || segments.len() > self.config.max_digits {
            return None;
        }

        let mut value = 0u64;
        let mut parsed_any = false;
        for (sx, sw) in segments {
            let mut top = eff.bottom();
            let mut bot = eff.y;
            for y in eff.y..eff.bottom() {
                for x in sx..sx + sw {
                    if is_fg(gray.get(x, y)) {
                        top = top.min(y);
                        bot = bot.max(y + 1);
                    }
                }
            }
            if bot <= top {
                continue;
            }
            let (digit, _) = self.match_single_digit_box(gray, sx, top, sw, bot - top, &is_fg)?;
            value = value.checked_mul(10)?.checked_add(u64::from(digit))?;
            parsed_any = true;
        }
        parsed_any.then_some(value)
    }

    fn match_single_digit_box(
        &self,
        gray: &GrayImage,
        bx: u32,
        by: u32,
        bw: u32,
        bh: u32,
        is_fg: &impl Fn(u8) -> bool,
    ) -> Option<(u32, f32)> {
        if bw == 0 || bh < 4 {
            return None;
        }
        // Very narrow vertical stroke resolves directly to digit '1'.
        if bw.saturating_mul(5) <= bh.saturating_mul(2) {
            let mut lit = 0u32;
            let mut tot = 0u32;
            for y in by..by + bh {
                for x in bx..bx + bw {
                    tot += 1;
                    if is_fg(gray.get(x, y)) {
                        lit += 1;
                    }
                }
            }
            if tot > 0 && lit.saturating_mul(2) >= tot {
                return Some((1, 0.92));
            }
        }

        let mut grid = [[false; 5]; 7];
        for (ry, row_arr) in grid.iter_mut().enumerate() {
            let y0 = by + ((ry as u32) * bh) / 7;
            let y1 = (by + (((ry as u32) + 1) * bh) / 7).max(y0 + 1);
            for (cx, cell) in row_arr.iter_mut().enumerate() {
                let x0 = bx + ((cx as u32) * bw) / 5;
                let x1 = (bx + (((cx as u32) + 1) * bw) / 5).max(x0 + 1);
                let mut lit = 0u32;
                let mut cnt = 0u32;
                for y in y0..y1 {
                    for x in x0..x1 {
                        cnt += 1;
                        if is_fg(gray.get(x, y)) {
                            lit += 1;
                        }
                    }
                }
                *cell = cnt > 0 && lit.saturating_mul(2) >= cnt;
            }
        }

        let mut best_digit = 0u32;
        let mut best_score = -1.0f32;
        for (digit_idx, glyph) in self.font.iter().enumerate() {
            let mut matches = 0u32;
            for (ry, &glyph_row) in glyph.iter().enumerate() {
                if let Some(obs_row) = grid.get(ry) {
                    for (cx, &obs_on) in obs_row.iter().enumerate() {
                        let exp_on = ((glyph_row >> (4 - cx)) & 1) == 1;
                        if obs_on == exp_on {
                            matches += 1;
                        }
                    }
                }
            }
            let score = matches as f32 / 35.0;
            if score > best_score {
                best_score = score;
                best_digit = digit_idx as u32;
            }
        }

        (best_score >= self.config.min_score).then_some((best_digit, best_score))
    }
}

impl TextRecognizer for BitmapDigitRecognizer {
    fn recognize_label(
        &self,
        _gray: &GrayImage,
        _view: FrameView<'_>,
        _roi: Rect,
    ) -> Option<RecognizedText> {
        None
    }

    fn recognize_uint(&self, gray: &GrayImage, _view: FrameView<'_>, roi: Rect) -> Option<u64> {
        self.recognize_uint_gray(gray, roi)
    }
}

/// Deterministic dictionary label matcher backed by [`RegionHash64`] Hamming distance.
#[derive(Debug, Clone)]
pub struct SignatureLabelMatcher {
    entries: Vec<(RegionHash64, String)>,
    max_hamming: u32,
}

impl Default for SignatureLabelMatcher {
    fn default() -> Self {
        Self::new()
    }
}

impl SignatureLabelMatcher {
    /// Creates an empty matcher with default `max_hamming = 12`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
            max_hamming: 12,
        }
    }

    /// Configures the maximum accepted Hamming distance (`0..=32`).
    #[must_use]
    pub const fn with_max_hamming(mut self, max_hamming: u32) -> Self {
        self.max_hamming = if max_hamming > 32 { 32 } else { max_hamming };
        self
    }

    /// Registers a precomputed [`RegionHash64`] with a label string.
    pub fn register_signature(&mut self, hash: RegionHash64, label: impl Into<String>) {
        if !hash.is_empty() {
            self.entries.push((hash, label.into()));
        }
    }

    /// Computes a [`RegionHash64`] from `template` and registers it under `label`.
    pub fn register_template(&mut self, template: &GrayImage, label: impl Into<String>) {
        let roi = Rect::new(0, 0, template.width, template.height);
        let hash = RegionHash64::compute(template, roi);
        self.register_signature(hash, label);
    }

    /// Matches `roi` inside `gray` against registered label signatures.
    #[must_use]
    pub fn match_region(&self, gray: &GrayImage, roi: Rect) -> Option<RecognizedText> {
        let hash = RegionHash64::compute(gray, roi);
        if hash.is_empty() {
            return None;
        }
        let mut best: Option<(u32, &str)> = None;
        for (ref_hash, label) in &self.entries {
            let dist = ref_hash.hamming_distance(hash);
            if dist <= self.max_hamming && best.is_none_or(|(best_dist, _)| dist < best_dist) {
                best = Some((dist, label.as_str()));
            }
        }
        best.map(|(dist, matched)| RecognizedText {
            text: matched.to_string(),
            confidence: (1.0 - (dist as f32 / 64.0)).clamp(0.5, 1.0),
        })
    }
}

impl TextRecognizer for SignatureLabelMatcher {
    fn recognize_label(
        &self,
        gray: &GrayImage,
        _view: FrameView<'_>,
        roi: Rect,
    ) -> Option<RecognizedText> {
        self.match_region(gray, roi)
    }

    fn recognize_uint(&self, _gray: &GrayImage, _view: FrameView<'_>, _roi: Rect) -> Option<u64> {
        None
    }
}
