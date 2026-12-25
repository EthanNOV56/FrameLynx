//! Precompiled templates with lock-free lazy multi-scale variants, pyramid summaries, and edge maps.

use std::path::PathBuf;
use std::sync::OnceLock;

#[cfg(feature = "image-io")]
use std::path::Path;

#[cfg(feature = "image-io")]
use image::{DynamicImage, imageops::FilterType};

use crate::canny::{canny_edge_points, dilate_edge_points};
#[cfg(feature = "image-io")]
use crate::color_key::apply_color_key_dynamic;
#[cfg(feature = "image-io")]
use crate::error::{Result, VisionError};
use crate::resize::resize_gray_lanczos3;
use crate::types::{ColorKey, GrayImage};

/// Default five-tier lazy scale order: `1.0` fast path first, then `[0.9, 1.1, 0.8, 1.2]` on miss.
pub const DEFAULT_SCALES: [f32; 5] = [1.0, 0.9, 1.1, 0.8, 1.2];

/// Default extra fallback scales beyond the `1.0` base scale.
pub const DEFAULT_EXTRA_SCALES: [f32; 4] = [0.9, 1.1, 0.8, 1.2];

/// Fixed-point scaling factor for quantized `i16` zero-mean coarse weights (`255 * 64 = 16320 < i16::MAX`).
pub(crate) const ZERO_MEAN_I16_SCALE: f32 = 64.0;

const HALF_PYRAMID_MIN_W: u32 = 24;
const HALF_PYRAMID_MIN_H: u32 = 20;
const QUARTER_PYRAMID_MIN_W: u32 = 96;
const QUARTER_PYRAMID_MIN_H: u32 = 44;

/// Compilation options controlling configured multi-scale factors and eager precompilation.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TemplateCompileOpts {
    /// Ordered scale factors to associate with the template (any `1.0` entry is served by `base`).
    ///
    /// Defaults to `[0.9, 1.1, 0.8, 1.2]`.
    pub extra_scales: Vec<f32>,
    /// Optional RGB color-key metadata associated with this template.
    pub color_key: Option<ColorKey>,
    /// When `true`, eagerly compiles all `extra_scales` during construction; when `false` (default),
    /// each extra scale compiles lazily and lock-free on its first cache miss.
    pub precompile_extra_scales: bool,
}

impl Default for TemplateCompileOpts {
    fn default() -> Self {
        Self {
            extra_scales: DEFAULT_EXTRA_SCALES.to_vec(),
            color_key: None,
            precompile_extra_scales: false,
        }
    }
}

/// File-loading and optional DPI/resolution pre-scaling options (`image-io` feature).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TemplateLoadOpts {
    /// Optional authoring resolution width; when paired with `target_width`, prescales the loaded
    /// image by `target_width / base_width` before compilation.
    pub base_width: Option<u32>,
    /// Optional runtime target resolution width paired with `base_width`.
    pub target_width: Option<u32>,
    /// Optional color-key filter applied during template compilation.
    pub color_key: Option<ColorKey>,
    /// Extra scale factors to configure (defaults to `[0.9, 1.1, 0.8, 1.2]`).
    pub extra_scales: Vec<f32>,
    /// Eagerly compile all configured extra scales at load time instead of lazily.
    pub precompile_extra_scales: bool,
}

impl Default for TemplateLoadOpts {
    fn default() -> Self {
        Self {
            base_width: None,
            target_width: None,
            color_key: None,
            extra_scales: DEFAULT_EXTRA_SCALES.to_vec(),
            precompile_extra_scales: false,
        }
    }
}

impl TemplateLoadOpts {
    /// Computes the effective prescale factor for this load configuration.
    #[must_use]
    pub fn effective_prescale(&self) -> f32 {
        match (self.target_width, self.base_width) {
            (Some(tw), Some(bw)) => prescale_for_base_width(tw, bw),
            _ => 1.0,
        }
    }
}

/// Computes the one-time prescale ratio from `base_width` to `target_width`.
///
/// Ratios within `1.0 ± 0.03` snap to exact `1.0` to avoid unnecessary resampling blur.
#[must_use]
pub fn prescale_for_base_width(target_width: u32, base_width: u32) -> f32 {
    if target_width == 0 || base_width == 0 {
        return 1.0;
    }
    let ratio = target_width as f32 / base_width as f32;
    if (ratio - 1.0).abs() < 0.03 {
        1.0
    } else {
        ratio
    }
}

#[derive(Debug, Clone)]
pub(crate) struct HalfZnccData {
    pub zero_mean_i16: Vec<i16>,
    pub zero_mean_i16_sum: i64,
    pub top_i16_sum: i64,
}

#[derive(Debug, Clone)]
pub(crate) struct HalfTemplate {
    pub width: u32,
    pub height: u32,
    pub gray: Vec<u8>,
    pub l2_norm: f64,
    pub bot_l2_norm: f64,
    pub std_dev: f32,
    pub norm: f32,
    pub split_row: usize,
    pub bot_norm: f32,
    mean: f64,
    zncc: OnceLock<HalfZnccData>,
}

impl HalfTemplate {
    pub(crate) fn zncc_data(&self) -> &HalfZnccData {
        self.zncc.get_or_init(|| {
            let split_idx = self.split_row.saturating_mul(self.width as usize);
            let mut zero_mean_i16 = Vec::with_capacity(self.gray.len());
            let mut zero_mean_i16_sum = 0i64;
            let mut top_i16_sum = 0i64;
            for (i, &px) in self.gray.iter().enumerate() {
                let d = f64::from(px) - self.mean;
                let q = (d as f32 * ZERO_MEAN_I16_SCALE)
                    .round()
                    .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16;
                zero_mean_i16.push(q);
                zero_mean_i16_sum += i64::from(q);
                if i < split_idx {
                    top_i16_sum += i64::from(q);
                }
            }
            HalfZnccData {
                zero_mean_i16,
                zero_mean_i16_sum,
                top_i16_sum,
            }
        })
    }

    fn from_downsampled(full: &GrayImage, min_w: u32, min_h: u32) -> Option<(Self, GrayImage)> {
        if full.width < min_w || full.height < min_h {
            return None;
        }
        let hw = (full.width / 2) as usize;
        let hh = (full.height / 2) as usize;
        let fw = full.width as usize;
        let len = hw.saturating_mul(hh);
        let mut pixels = Vec::with_capacity(len);
        let mut sum = 0u64;

        for hy in 0..hh {
            let r0_off = (hy * 2).saturating_mul(fw);
            let r1_off = (hy * 2 + 1).saturating_mul(fw);
            let (Some(r0), Some(r1)) = (
                full.pixels.get(r0_off..r0_off + fw),
                full.pixels.get(r1_off..r1_off + fw),
            ) else {
                break;
            };
            for (&[a0, a1], &[b0, b1]) in r0
                .as_chunks::<2>()
                .0
                .iter()
                .zip(r1.as_chunks::<2>().0.iter())
                .take(hw)
            {
                let avg = ((u32::from(a0) + u32::from(a1) + u32::from(b0) + u32::from(b1) + 2) >> 2)
                    as u8;
                pixels.push(avg);
                sum += u64::from(avg);
            }
        }

        let mean = sum as f64 / (len.max(1) as f64);
        let mut energy = 0.0f64;
        let mut sq_energy = 0u64;

        let split_row = if hh >= 12 { (hh / 3).max(4) } else { 0 };
        let split_idx = split_row.saturating_mul(hw);
        let mut bot_energy = 0.0f64;
        let mut bot_sq_energy = 0u64;

        for (i, &px) in pixels.iter().enumerate() {
            let pv = u64::from(px);
            sq_energy += pv * pv;

            let d = f64::from(px) - mean;
            energy += d * d;
            if i >= split_idx {
                bot_energy += d * d;
                bot_sq_energy += pv * pv;
            }
        }

        let norm = energy.sqrt() as f32;
        let l2_norm = (sq_energy as f64).sqrt();
        if norm <= 1e-4 || l2_norm <= 1e-4 {
            return None;
        }
        let std_dev = (energy / (len.max(1) as f64)).sqrt() as f32;

        let gray = GrayImage {
            width: hw as u32,
            height: hh as u32,
            pixels: pixels.clone(),
        };
        let half_tmpl = Self {
            width: hw as u32,
            height: hh as u32,
            gray: pixels,
            mean,
            l2_norm,
            bot_l2_norm: (bot_sq_energy as f64).sqrt(),
            std_dev,
            norm,
            split_row,
            bot_norm: bot_energy.sqrt() as f32,
            zncc: OnceLock::new(),
        };
        Some((half_tmpl, gray))
    }

    fn build_pyramid(full: &GrayImage) -> (Option<Self>, Option<Self>) {
        let Some((half, half_gray)) =
            Self::from_downsampled(full, HALF_PYRAMID_MIN_W, HALF_PYRAMID_MIN_H)
        else {
            return (None, None);
        };
        let quarter = if full.width >= QUARTER_PYRAMID_MIN_W && full.height >= QUARTER_PYRAMID_MIN_H
        {
            Self::from_downsampled(&half_gray, 16, 12).map(|(q, _)| q)
        } else {
            None
        };
        (Some(half), quarter)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct VariantZnccData {
    pub zero_mean: Vec<f32>,
    pub zero_mean_i16: Vec<i16>,
    pub zero_mean_i16_sum: i64,
    pub dilated_edges: GrayImage,
}

/// Precompiled statistics, pyramid summaries, and edge map for a single template scale.
#[derive(Debug, Clone)]
pub struct TemplateScaleVariant {
    /// Scale factor relative to the template's base image.
    pub scale: f32,
    /// Variant width in pixels.
    pub width: u32,
    /// Variant height in pixels.
    pub height: u32,
    /// Grayscale template pixels at this scale.
    pub gray: GrayImage,
    /// Mean grayscale intensity.
    pub mean: f32,
    /// Grayscale standard deviation.
    pub std_dev: f32,
    /// L2 norm of zero-mean intensities `sqrt(sum((t - mean)^2))` (for ZNCC).
    pub norm: f32,
    /// L2 norm of raw intensities `sqrt(sum(t^2))` (for `CcorrNormed`).
    pub l2_norm: f64,
    /// Precomputed Canny edge pixel coordinates `(x, y)`.
    pub edge_points: Vec<(u16, u16)>,
    pub(crate) half: Option<HalfTemplate>,
    pub(crate) quarter: Option<HalfTemplate>,
    zncc: OnceLock<VariantZnccData>,
}

impl TemplateScaleVariant {
    pub(crate) fn zncc_data(&self) -> &VariantZnccData {
        self.zncc.get_or_init(|| {
            let len = self.gray.pixels.len();
            let mean_f64 = f64::from(self.mean);
            let mut zero_mean = Vec::with_capacity(len);
            let mut zero_mean_i16 = Vec::with_capacity(len);
            let mut zero_mean_i16_sum = 0i64;
            for &px in &self.gray.pixels {
                let d = f64::from(px) - mean_f64;
                let df = d as f32;
                zero_mean.push(df);
                let q = (df * ZERO_MEAN_I16_SCALE)
                    .round()
                    .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16;
                zero_mean_i16.push(q);
                zero_mean_i16_sum += i64::from(q);
            }
            let dilated_edges = dilate_edge_points(self.width, self.height, &self.edge_points);
            VariantZnccData {
                zero_mean,
                zero_mean_i16,
                zero_mean_i16_sum,
                dilated_edges,
            }
        })
    }

    /// Lazily returns the 3×3 dilated binary edge image used by symmetric edge similarity.
    #[inline]
    #[must_use]
    pub fn dilated_edges(&self) -> &GrayImage {
        &self.zncc_data().dilated_edges
    }

    /// Precomputes statistics, L2 norms, pyramid summaries, and Canny edges from `gray`.
    #[must_use]
    pub fn from_gray(scale: f32, gray: GrayImage) -> Self {
        let len = gray.pixels.len();
        let n = len.max(1) as f64;
        let sum: u64 = gray.pixels.iter().map(|&v| u64::from(v)).sum();
        let mean_f64 = sum as f64 / n;
        let mean = mean_f64 as f32;

        let mut energy = 0.0f64;
        let mut sq_energy = 0u64;

        for &px in &gray.pixels {
            let pv = u64::from(px);
            sq_energy += pv * pv;
            let d = f64::from(px) - mean_f64;
            energy += d * d;
        }

        let std_dev = (energy / n).sqrt() as f32;
        let norm = energy.sqrt() as f32;
        let l2_norm = (sq_energy as f64).sqrt();

        let edge_points = canny_edge_points(&gray);
        let (half, quarter) = HalfTemplate::build_pyramid(&gray);

        Self {
            scale,
            width: gray.width,
            height: gray.height,
            gray,
            mean,
            std_dev,
            norm,
            l2_norm,
            edge_points,
            half,
            quarter,
            zncc: OnceLock::new(),
        }
    }

    /// Returns `true` if this variant has non-zero dimensions and non-degenerate pixel variance.
    #[inline]
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.width > 0 && self.height > 0 && self.norm > 1e-4 && self.l2_norm > 1e-4
    }
}

/// Read-only precompiled template with lock-free lazy multi-scale variant caching.
#[derive(Debug, Clone)]
pub struct CompiledTemplate {
    /// Human-readable template identifier.
    pub id: String,
    /// Optional source file path if loaded from disk.
    pub source_path: Option<PathBuf>,
    /// Prescale factor applied relative to the original source image (`1.0` if unscaled).
    pub prescale: f32,
    /// Mean grayscale intensity of the `1.0` base variant.
    pub mean: f32,
    /// Standard deviation of the `1.0` base variant.
    pub std_dev: f32,
    /// Optional RGB color-key filter associated with this template.
    pub color_key: Option<ColorKey>,
    /// `1.0` base-scale precompiled variant.
    pub base: TemplateScaleVariant,
    /// Configured extra scales stored lock-free for lazy compilation on first miss.
    extra_scales: Box<[(f32, OnceLock<Option<TemplateScaleVariant>>)]>,
}

fn sanitize_extra_scales(scales: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(scales.len());
    for &s in scales {
        if !s.is_finite() || s <= 0.0 || (s - 1.0).abs() < 1e-4 {
            continue;
        }
        if !out
            .iter()
            .any(|&existing: &f32| (existing - s).abs() < 1e-4)
        {
            out.push(s);
        }
    }
    out
}

impl CompiledTemplate {
    /// Compiles a template from a grayscale image using default extra scales (`[0.9, 1.1, 0.8, 1.2]`).
    #[must_use]
    pub fn from_gray(id: impl Into<String>, gray: GrayImage) -> Self {
        Self::from_gray_with_opts(id, gray, &TemplateCompileOpts::default())
    }

    /// Compiles a template from a grayscale image with custom multi-scale and color-key options.
    #[must_use]
    pub fn from_gray_with_opts(
        id: impl Into<String>,
        gray: GrayImage,
        opts: &TemplateCompileOpts,
    ) -> Self {
        let base = TemplateScaleVariant::from_gray(1.0, gray);
        let clean_scales = sanitize_extra_scales(&opts.extra_scales);
        let extra_scales: Box<[(f32, OnceLock<Option<TemplateScaleVariant>>)]> = clean_scales
            .into_iter()
            .map(|scale| {
                let slot = OnceLock::new();
                if opts.precompile_extra_scales {
                    let _ = slot.set(build_single_scale(&base.gray, scale));
                }
                (scale, slot)
            })
            .collect();

        Self {
            id: id.into(),
            source_path: None,
            prescale: 1.0,
            mean: base.mean,
            std_dev: base.std_dev,
            color_key: opts.color_key,
            base,
            extra_scales,
        }
    }

    /// Compiles a template from an [`image::DynamicImage`] with optional prescaling and color-key filtering.
    #[cfg(feature = "image-io")]
    #[must_use]
    pub fn from_dynamic_image(
        id: impl Into<String>,
        source_path: Option<PathBuf>,
        img: &DynamicImage,
        prescale: f32,
        opts: &TemplateCompileOpts,
    ) -> Self {
        let effective_prescale = if prescale.is_finite() && prescale > 0.0 {
            if (prescale - 1.0).abs() >= 0.03 {
                prescale
            } else {
                1.0
            }
        } else {
            1.0
        };
        let scaled_img;
        let working = if (effective_prescale - 1.0).abs() >= 0.03 {
            let nw = ((img.width() as f32 * effective_prescale).round().max(1.0)) as u32;
            let nh = ((img.height() as f32 * effective_prescale).round().max(1.0)) as u32;
            scaled_img = img.resize_exact(nw, nh, FilterType::Lanczos3);
            &scaled_img
        } else {
            img
        };

        let gray = match opts.color_key {
            Some(ck) => apply_color_key_dynamic(working, ck),
            None => dynamic_to_gray(working),
        };

        let mut compiled = Self::from_gray_with_opts(id, gray, opts);
        compiled.source_path = source_path;
        compiled.prescale = effective_prescale;
        compiled
    }

    /// Loads and compiles a template image from disk (`image-io` feature).
    ///
    /// # Errors
    /// Returns [`VisionError::ImageDecode`] if the file cannot be read or decoded.
    #[cfg(feature = "image-io")]
    pub fn from_file(path: impl AsRef<Path>, opts: &TemplateLoadOpts) -> Result<Self> {
        let path_ref = path.as_ref();
        let img = image::open(path_ref).map_err(|err| VisionError::ImageDecode {
            path: Some(path_ref.to_path_buf()),
            message: err.to_string(),
        })?;
        let prescale = opts.effective_prescale();
        let id = path_ref
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("template")
            .to_string();
        let compile_opts = TemplateCompileOpts {
            extra_scales: opts.extra_scales.clone(),
            color_key: opts.color_key,
            precompile_extra_scales: opts.precompile_extra_scales,
        };
        Ok(Self::from_dynamic_image(
            id,
            Some(path_ref.to_path_buf()),
            &img,
            prescale,
            &compile_opts,
        ))
    }

    /// Borrows the `1.0` base grayscale image.
    #[inline]
    #[must_use]
    pub const fn gray(&self) -> &GrayImage {
        &self.base.gray
    }

    /// Borrows the `1.0` base-scale variant.
    #[inline]
    #[must_use]
    pub const fn base_variant(&self) -> &TemplateScaleVariant {
        &self.base
    }

    /// Returns the number of configured extra scale slots.
    #[inline]
    #[must_use]
    pub fn extra_scale_count(&self) -> usize {
        self.extra_scales.len()
    }

    /// Returns the configured extra scale factor at `idx`, if in bounds.
    #[inline]
    #[must_use]
    pub fn extra_scale_factor(&self, idx: usize) -> Option<f32> {
        self.extra_scales.get(idx).map(|(scale, _)| *scale)
    }

    /// Lazily compiles and returns the configured extra scale variant at `idx`.
    #[must_use]
    pub fn extra_scale_variant(&self, idx: usize) -> Option<&TemplateScaleVariant> {
        let (scale, slot) = self.extra_scales.get(idx)?;
        slot.get_or_init(|| build_single_scale(&self.base.gray, *scale))
            .as_ref()
    }

    /// Looks up a configured scale factor (within `1e-4` tolerance) and lazily compiles it if found.
    #[must_use]
    pub fn find_configured_scale(&self, scale: f32) -> Option<&TemplateScaleVariant> {
        if (scale - 1.0).abs() < 1e-4 {
            return Some(&self.base);
        }
        for (configured, slot) in &self.extra_scales {
            if (*configured - scale).abs() < 1e-4 {
                return slot
                    .get_or_init(|| build_single_scale(&self.base.gray, *configured))
                    .as_ref();
            }
        }
        None
    }

    /// Lazily compiles and collects all configured extra scale variants.
    #[must_use]
    pub fn extra_scale_variants(&self) -> Vec<&TemplateScaleVariant> {
        (0..self.extra_scales.len())
            .filter_map(|idx| self.extra_scale_variant(idx))
            .collect()
    }

    /// Attaches or clears color-key metadata on this template.
    #[must_use]
    pub const fn with_color_key(mut self, color_key: Option<ColorKey>) -> Self {
        self.color_key = color_key;
        self
    }

    /// Builds a resized copy of this template using the pure-Rust Lanczos3 resampler.
    #[must_use]
    pub fn resized_copy(&self, scale: f32) -> Option<Self> {
        let base_gray = self.gray();
        if !scale.is_finite() || scale <= 0.0 || base_gray.width < 2 || base_gray.height < 2 {
            return None;
        }
        let nw = ((base_gray.width as f32 * scale).round().max(1.0)) as u32;
        let nh = ((base_gray.height as f32 * scale).round().max(1.0)) as u32;
        if nw < 2 || nh < 2 {
            return None;
        }
        let gray = resize_gray_lanczos3(base_gray, nw, nh);
        let extra_scales_cfg: Vec<f32> = self.extra_scales.iter().map(|(s, _)| *s).collect();
        let compile_opts = TemplateCompileOpts {
            extra_scales: extra_scales_cfg,
            color_key: self.color_key,
            precompile_extra_scales: false,
        };
        let mut copy = Self::from_gray_with_opts(self.id.clone(), gray, &compile_opts);
        copy.source_path = self.source_path.clone();
        copy.prescale = self.prescale * scale;
        Some(copy)
    }

    /// Builds a transient ad-hoc scale variant (used by [`crate::ScaleMode::Custom`]).
    pub(crate) fn build_adhoc_scale(&self, scale: f32) -> Option<TemplateScaleVariant> {
        build_single_scale(&self.base.gray, scale)
    }
}

#[cfg(feature = "image-io")]
pub(crate) fn dynamic_to_gray(img: &DynamicImage) -> GrayImage {
    let rgb = img.to_rgb8();
    let w = rgb.width();
    let h = rgb.height();
    let raw = rgb.as_raw();
    let mut pixels = vec![0u8; (w as usize).saturating_mul(h as usize)];
    for (&[r, g, b], out) in raw.as_chunks::<3>().0.iter().zip(pixels.iter_mut()) {
        *out = ((77 * u32::from(r) + 150 * u32::from(g) + 29 * u32::from(b)) >> 8) as u8;
    }
    GrayImage {
        width: w,
        height: h,
        pixels,
    }
}

pub(crate) fn build_single_scale(
    base_gray: &GrayImage,
    scale: f32,
) -> Option<TemplateScaleVariant> {
    if !scale.is_finite()
        || scale <= 0.0
        || base_gray.width < 3
        || base_gray.height < 3
        || (scale - 1.0).abs() < 1e-4
    {
        return None;
    }
    let nw = ((base_gray.width as f32 * scale).round().max(1.0)) as u32;
    let nh = ((base_gray.height as f32 * scale).round().max(1.0)) as u32;
    if nw < 3 || nh < 3 || (nw == base_gray.width && nh == base_gray.height) {
        return None;
    }
    let gray = resize_gray_lanczos3(base_gray, nw, nh);
    let variant = TemplateScaleVariant::from_gray(scale, gray);
    variant.is_valid().then_some(variant)
}
