//! Core geometry, pixel buffers, matching configuration, and engine traits.

use crate::error::{Result, VisionError};
use crate::frame::PreparedFrame;
use crate::template::CompiledTemplate;

/// 2D integer pixel coordinate relative to the top-left of a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Point {
    /// Horizontal coordinate in pixels.
    pub x: i32,
    /// Vertical coordinate in pixels.
    pub y: i32,
}

impl Point {
    /// Creates a new 2D integer point.
    #[must_use]
    pub const fn new(x: i32, y: i32) -> Self {
        Self { x, y }
    }
}

/// Axis-aligned rectangular region of interest `(x, y, width, height)` in pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Rect {
    /// Left coordinate in pixels.
    pub x: u32,
    /// Top coordinate in pixels.
    pub y: u32,
    /// Region width in pixels.
    pub width: u32,
    /// Region height in pixels.
    pub height: u32,
}

impl Rect {
    /// Creates a new rectangle from origin and dimensions.
    #[must_use]
    pub const fn new(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Returns `true` if either `width` or `height` is zero.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.width == 0 || self.height == 0
    }

    /// Exclusive right edge coordinate (`x + width`, saturating on overflow).
    #[must_use]
    pub const fn right(&self) -> u32 {
        self.x.saturating_add(self.width)
    }

    /// Exclusive bottom edge coordinate (`y + height`, saturating on overflow).
    #[must_use]
    pub const fn bottom(&self) -> u32 {
        self.y.saturating_add(self.height)
    }

    /// Integer center point of the rectangle.
    #[must_use]
    pub const fn center(&self) -> Point {
        Point {
            x: (self.x.saturating_add(self.width / 2)) as i32,
            y: (self.y.saturating_add(self.height / 2)) as i32,
        }
    }

    /// Clamps this rectangle to fit within `[0..max_width, 0..max_height]`.
    #[must_use]
    pub fn clamp_to(&self, max_width: u32, max_height: u32) -> Self {
        let x = self.x.min(max_width);
        let y = self.y.min(max_height);
        let width = self.width.min(max_width.saturating_sub(x));
        let height = self.height.min(max_height.saturating_sub(y));
        Self {
            x,
            y,
            width,
            height,
        }
    }
}

/// RGB color-key filter specification for distinguishing same-shape, different-color UI elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ColorKey {
    /// Target RGB triplet `[r, g, b]`.
    pub target: [u8; 3],
    /// Maximum allowed per-channel absolute deviation.
    pub tolerance: u8,
}

impl ColorKey {
    /// Creates a new color-key filter.
    #[must_use]
    pub const fn new(target: [u8; 3], tolerance: u8) -> Self {
        Self { target, tolerance }
    }
}

/// Pixel channel layout of a raw frame buffer or view.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PixelFormat {
    /// 32-bit BGRA (native format of desktop capture APIs such as Win32 `BitBlt`/DXGI and macOS CoreGraphics).
    #[default]
    Bgra8,
    /// Standard 32-bit RGBA.
    Rgba8,
    /// Single-channel 8-bit grayscale.
    Gray8,
}

impl PixelFormat {
    /// Number of bytes per pixel for this format.
    #[must_use]
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Bgra8 | Self::Rgba8 => 4,
            Self::Gray8 => 1,
        }
    }
}

/// Zero-copy borrowed view over raw frame pixels with arbitrary row stride.
#[derive(Debug, Clone, Copy)]
pub struct FrameView<'a> {
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Distance in bytes between consecutive rows (`>= width * bytes_per_pixel`).
    pub stride: usize,
    /// Pixel format of `data`.
    pub format: PixelFormat,
    /// Borrowed raw pixel bytes.
    pub data: &'a [u8],
}

impl<'a> FrameView<'a> {
    /// Creates a tightly packed 32-bit BGRA view (`stride = width * 4`).
    #[must_use]
    pub const fn bgra(width: u32, height: u32, data: &'a [u8]) -> Self {
        Self {
            width,
            height,
            stride: (width as usize) * 4,
            format: PixelFormat::Bgra8,
            data,
        }
    }

    /// Creates a tightly packed 32-bit RGBA view (`stride = width * 4`).
    #[must_use]
    pub const fn rgba(width: u32, height: u32, data: &'a [u8]) -> Self {
        Self {
            width,
            height,
            stride: (width as usize) * 4,
            format: PixelFormat::Rgba8,
            data,
        }
    }

    /// Creates a tightly packed 8-bit grayscale view (`stride = width`).
    #[must_use]
    pub const fn gray(width: u32, height: u32, data: &'a [u8]) -> Self {
        Self {
            width,
            height,
            stride: width as usize,
            format: PixelFormat::Gray8,
            data,
        }
    }

    /// Creates an empty frame view.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            width: 0,
            height: 0,
            stride: 0,
            format: PixelFormat::Bgra8,
            data: &[],
        }
    }

    /// Returns a [`Rect`] covering the entire frame.
    #[must_use]
    pub const fn full_rect(&self) -> Rect {
        Rect::new(0, 0, self.width, self.height)
    }

    /// Returns `true` if either dimension is zero.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.width == 0 || self.height == 0
    }
}

/// Owned reusable raw frame buffer.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FrameBuffer {
    width: u32,
    height: u32,
    stride: usize,
    format: PixelFormat,
    data: Vec<u8>,
}

impl FrameBuffer {
    /// Allocates a zero-initialized tightly packed frame buffer.
    #[must_use]
    pub fn new(width: u32, height: u32, format: PixelFormat) -> Self {
        let stride = (width as usize).saturating_mul(format.bytes_per_pixel());
        let len = stride.saturating_mul(height as usize);
        Self {
            width,
            height,
            stride,
            format,
            data: vec![0u8; len],
        }
    }

    /// Wraps an owned raw pixel vector after validating its exact byte length.
    ///
    /// # Errors
    /// Returns [`VisionError::InvalidDimensions`] on arithmetic overflow or
    /// [`VisionError::BufferLengthMismatch`] when `data.len() != width * height * bpp`.
    pub fn from_raw(width: u32, height: u32, format: PixelFormat, data: Vec<u8>) -> Result<Self> {
        let stride = (width as usize)
            .checked_mul(format.bytes_per_pixel())
            .ok_or(VisionError::InvalidDimensions { width, height })?;
        let expected = stride
            .checked_mul(height as usize)
            .ok_or(VisionError::InvalidDimensions { width, height })?;
        if data.len() != expected {
            return Err(VisionError::BufferLengthMismatch {
                expected,
                actual: data.len(),
            });
        }
        Ok(Self {
            width,
            height,
            stride,
            format,
            data,
        })
    }

    /// Deep-copies a borrowed [`FrameView`] into a tightly packed owned [`FrameBuffer`].
    #[must_use]
    pub fn from_view(view: FrameView<'_>) -> Self {
        let bpp = view.format.bytes_per_pixel();
        let row_bytes = (view.width as usize).saturating_mul(bpp);
        let h = view.height as usize;
        let mut data = vec![0u8; row_bytes.saturating_mul(h)];
        if view.stride == row_bytes {
            let total = row_bytes.saturating_mul(h);
            if let Some(src) = view.data.get(..total) {
                data.copy_from_slice(src);
            }
        } else if row_bytes > 0 {
            for (y, dst_row) in data.chunks_exact_mut(row_bytes).enumerate() {
                let src_start = y.saturating_mul(view.stride);
                if let Some(src_row) = view.data.get(src_start..src_start + row_bytes) {
                    dst_row.copy_from_slice(src_row);
                }
            }
        }
        Self {
            width: view.width,
            height: view.height,
            stride: row_bytes,
            format: view.format,
            data,
        }
    }

    /// Resizes the buffer in place, reusing existing heap capacity when possible.
    pub fn resize(&mut self, width: u32, height: u32, format: PixelFormat) {
        let stride = (width as usize).saturating_mul(format.bytes_per_pixel());
        let needed = stride.saturating_mul(height as usize);
        if self.data.len() != needed {
            self.data.resize(needed, 0);
        }
        self.width = width;
        self.height = height;
        self.stride = stride;
        self.format = format;
    }

    /// Buffer width in pixels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Buffer height in pixels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Row stride in bytes.
    #[must_use]
    pub const fn stride(&self) -> usize {
        self.stride
    }

    /// Pixel format.
    #[must_use]
    pub const fn format(&self) -> PixelFormat {
        self.format
    }

    /// Immutable slice of the underlying pixel bytes.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.data
    }

    /// Mutable slice of the underlying pixel bytes.
    #[must_use]
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        &mut self.data
    }

    /// Current allocated capacity in bytes of the backing vector.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.data.capacity()
    }

    /// Clears dimensions and immediately frees backing heap memory.
    pub fn release(&mut self) {
        self.width = 0;
        self.height = 0;
        self.stride = 0;
        if self.data.capacity() > 0 {
            self.data = Vec::new();
        }
    }

    /// Borrows this buffer as a zero-copy [`FrameView`].
    #[must_use]
    pub fn as_view(&self) -> FrameView<'_> {
        FrameView {
            width: self.width,
            height: self.height,
            stride: self.stride,
            format: self.format,
            data: &self.data,
        }
    }
}

/// Tightly packed single-channel 8-bit grayscale image.
///
/// `GrayImage` is a pure value type with no hidden global memory pools or side-effecting `Drop`.
/// For zero-allocation frame loops, allocate and recycle frames via [`crate::VisionWorkspace`]
/// or [`crate::SharedFramePool`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct GrayImage {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Row-major 8-bit luma pixels (`len == width * height`).
    pub pixels: Vec<u8>,
}

impl GrayImage {
    /// Allocates a zero-initialized `width × height` grayscale image.
    #[must_use]
    pub fn new(width: u32, height: u32) -> Self {
        let len = (width as usize).saturating_mul(height as usize);
        Self {
            width,
            height,
            pixels: vec![0u8; len],
        }
    }

    /// Constructs a grayscale image from an existing pixel vector, validating length.
    ///
    /// # Errors
    /// Returns [`VisionError::InvalidDimensions`] on arithmetic overflow or
    /// [`VisionError::BufferLengthMismatch`] if `pixels.len() != width * height`.
    pub fn from_pixels(width: u32, height: u32, pixels: Vec<u8>) -> Result<Self> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .ok_or(VisionError::InvalidDimensions { width, height })?;
        if pixels.len() != expected {
            return Err(VisionError::BufferLengthMismatch {
                expected,
                actual: pixels.len(),
            });
        }
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    /// Returns `true` if either dimension is zero.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.width == 0 || self.height == 0
    }

    /// Returns the pixel value at `(x, y)`, or `0` if out of bounds.
    #[inline]
    #[must_use]
    pub fn get(&self, x: u32, y: u32) -> u8 {
        if x >= self.width || y >= self.height {
            return 0;
        }
        let idx = (y as usize)
            .saturating_mul(self.width as usize)
            .saturating_add(x as usize);
        self.pixels.get(idx).copied().unwrap_or(0)
    }

    /// Sets the pixel value at `(x, y)` if in bounds.
    #[inline]
    pub fn set(&mut self, x: u32, y: u32, value: u8) {
        if x >= self.width || y >= self.height {
            return;
        }
        let idx = (y as usize)
            .saturating_mul(self.width as usize)
            .saturating_add(x as usize);
        if let Some(slot) = self.pixels.get_mut(idx) {
            *slot = value;
        }
    }

    /// Returns a slice of row `y`, or an empty slice if `y >= height`.
    #[inline]
    #[must_use]
    pub fn row(&self, y: u32) -> &[u8] {
        let w = self.width as usize;
        let start = (y as usize).saturating_mul(w);
        self.pixels.get(start..start + w).unwrap_or(&[])
    }

    /// Returns the entire pixel buffer as a flat slice.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self.pixels
    }
}

/// Grayscale template-matching similarity metric.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum MatchMetric {
    /// Zero-mean normalized cross-correlation (`ZNCC` / `TM_CCOEFF_NORMED`, default).
    ///
    /// Invariant to linear brightness/contrast shifts and immune to flat bright false positives.
    #[default]
    Zncc,
    /// Normalized cross-correlation (`TM_CCORR_NORMED`):
    /// `sum(I * T) / sqrt(sum(I^2) * sum(T^2))`.
    ///
    /// Uses fast exact integer `u8 × u8` SIMD dot products with O(1) flat-window variance defense.
    CcorrNormed,
}

/// Explicit local Canny edge verification policy applied to top refined match candidates.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum EdgeVerify {
    /// Do not run local Canny edge verification (default).
    #[default]
    Off,
    /// Enable a minimum edge-similarity guardrail only when the template itself has at least
    /// `min_template_points` Canny edge pixels.
    AutoFloor {
        /// Minimum required edge similarity in `[0.0, 1.0]`.
        min_edge_score: f32,
        /// Minimum number of template edge pixels required to activate the floor.
        min_template_points: usize,
    },
    /// Always run local Canny edge verification and require `edge_score >= threshold`.
    Threshold(f32),
}

impl EdgeVerify {
    /// Resolves the effective edge threshold for a variant with `template_edge_points` edge pixels.
    #[inline]
    #[must_use]
    pub fn effective_threshold(self, template_edge_points: usize) -> Option<f32> {
        match self {
            Self::Off => None,
            Self::AutoFloor {
                min_edge_score,
                min_template_points,
            } => (template_edge_points >= min_template_points).then_some(min_edge_score),
            Self::Threshold(th) => Some(th),
        }
    }
}

/// Controls which template scales are searched during matching.
#[derive(Debug, Clone, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ScaleMode {
    /// Search only the `1.0` base scale (fastest when resolution is guaranteed 1:1).
    BaseOnly,
    /// Search `1.0` first; on miss, lazily search the template's configured extra scales in order.
    #[default]
    Configured,
    /// Search a custom ordered list of scale factors (reusing preconfigured slots when present,
    /// compiling ad-hoc scales on demand otherwise).
    Custom(Vec<f32>),
}

impl ScaleMode {
    /// Convenience constructor for [`ScaleMode::Custom`].
    #[must_use]
    pub fn custom(scales: impl Into<Vec<f32>>) -> Self {
        Self::Custom(scales.into())
    }
}

/// Configuration for a single template-matching query.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MatchOpts {
    /// Grayscale similarity threshold in `[-1.0, 1.0]` (typically `0.75..=0.95`).
    pub threshold: f32,
    /// Local Canny edge verification policy (default [`EdgeVerify::Off`]).
    #[cfg_attr(feature = "serde", serde(default))]
    pub edge_verify: EdgeVerify,
    /// Multi-scale search mode (default [`ScaleMode::Configured`]).
    #[cfg_attr(feature = "serde", serde(default))]
    pub scale_mode: ScaleMode,
    /// Grayscale similarity metric (default [`MatchMetric::Zncc`]).
    #[cfg_attr(feature = "serde", serde(default))]
    pub metric: MatchMetric,
}

impl Default for MatchOpts {
    fn default() -> Self {
        Self {
            threshold: 0.85,
            edge_verify: EdgeVerify::Off,
            scale_mode: ScaleMode::Configured,
            metric: MatchMetric::Zncc,
        }
    }
}

impl MatchOpts {
    /// Sets the grayscale similarity threshold.
    #[must_use]
    pub const fn with_threshold(mut self, threshold: f32) -> Self {
        self.threshold = threshold;
        self
    }

    /// Sets the local Canny edge verification policy.
    #[must_use]
    pub const fn with_edge_verify(mut self, edge_verify: EdgeVerify) -> Self {
        self.edge_verify = edge_verify;
        self
    }

    /// Sets the multi-scale search mode.
    #[must_use]
    pub fn with_scale_mode(mut self, scale_mode: ScaleMode) -> Self {
        self.scale_mode = scale_mode;
        self
    }

    /// Sets the grayscale similarity metric.
    #[must_use]
    pub const fn with_metric(mut self, metric: MatchMetric) -> Self {
        self.metric = metric;
        self
    }
}

/// Output of a template-matching query.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MatchResult {
    /// Whether the candidate satisfied both grayscale and (if enabled) edge thresholds.
    pub matched: bool,
    /// Best grayscale similarity score found.
    pub score: f32,
    /// Optional local Canny edge similarity score when edge verification ran.
    pub edge_score: Option<f32>,
    /// Matched bounding box in full-frame pixel coordinates (`Some` iff `matched == true`).
    pub location: Option<Rect>,
    /// Template scale factor at which the result was produced.
    pub scale: f32,
}

impl MatchResult {
    /// Constructs a non-matching result carrying a diagnostic grayscale score.
    #[must_use]
    pub const fn miss(score: f32) -> Self {
        Self {
            matched: false,
            score,
            edge_score: None,
            location: None,
            scale: 1.0,
        }
    }

    /// Center point of the matched location, if matched.
    #[must_use]
    pub fn center(&self) -> Option<Point> {
        self.location.map(|r| r.center())
    }
}

/// Core vision backend trait implemented by [`crate::PureRustMatcher`] and optional oracle backends.
pub trait VisionEngine: Send + Sync {
    /// Converts a raw frame view into a [`PreparedFrame`] (single-pass grayscale + integral image).
    fn prepare_frame(&self, frame: FrameView<'_>) -> PreparedFrame;

    /// Searches for `tmpl` inside `roi` (an empty `roi` searches the full frame).
    fn match_template(
        &self,
        frame: &PreparedFrame,
        tmpl: &CompiledTemplate,
        roi: Rect,
        opts: &MatchOpts,
    ) -> MatchResult;
}
