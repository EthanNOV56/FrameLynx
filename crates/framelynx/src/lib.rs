//! # FrameLynx (`framelynx`)
//!
//! Pure-Rust, zero-C++ millisecond-class screen & UI template matching, edge verification,
//! and visual perception engine for desktop automation, RPA, and AI computer-use agents.
//!
//! ## Core Guarantees
//! - **Zero third-party dependencies in core** (`--no-default-features`) with `#![forbid(unsafe_code)]`.
//! - **Zero hidden global mutable state**: choose stateless convenience calls, lock-free
//!   [`VisionWorkspace`] for single-thread loops, or [`SharedFramePool`] for multi-worker sharing.
//! - **Consistent coarse-to-fine matching**: 1/4 -> 1/2 -> full-resolution pyramids with O(1)
//!   integral-image window energy, Cauchy-Schwarz early-exit pruning, and local-ROI Canny edge
//!   verification (`EdgeVerify`).
//! - **VLM / System-1 perception primitives**: compact 8×8 [`FrameFingerprint`], 64-bit
//!   [`RegionHash64`], [`ChangeDetector`] debounce gating, horizontal bar readers, and optional
//!   deterministic bitmap OCR (`ocr` feature).
//!
//! ## Example
//!
//! ```
//! use framelynx::{
//!     CompiledTemplate, EdgeVerify, GrayImage, MatchOpts, PreparedFrame,
//!     PureRustMatcher, Rect, ScaleMode, VisionWorkspace,
//! };
//!
//! let mut bg = GrayImage::new(64, 48);
//! let mut pat = GrayImage::new(16, 16);
//! for y in 0..16u32 {
//!     for x in 0..16u32 {
//!         let v = if x == 8 || y == 8 { 240 } else { 40 };
//!         pat.set(x, y, v);
//!         bg.set(20 + x, 12 + y, v);
//!     }
//! }
//!
//! let mut ws = VisionWorkspace::new();
//! let frame = PreparedFrame::new(1, bg);
//! let tmpl = CompiledTemplate::from_gray("cross", pat);
//! let opts = MatchOpts::default()
//!     .with_threshold(0.95)
//!     .with_edge_verify(EdgeVerify::Off)
//!     .with_scale_mode(ScaleMode::BaseOnly);
//!
//! let hit = PureRustMatcher.match_template_with_workspace(&frame, &tmpl, Rect::default(), &opts, &mut ws);
//! assert!(hit.matched);
//! assert_eq!(hit.location, Some(Rect::new(20, 12, 16, 16)));
//! ```

#![cfg_attr(not(feature = "simd"), forbid(unsafe_code))]

#[cfg(feature = "image-io")]
pub mod cache;
pub mod canny;
pub mod color_key;
pub mod error;
pub mod fingerprint;
pub mod frame;
pub mod matcher;
#[cfg(feature = "ocr")]
pub mod ocr;
#[cfg(feature = "perception")]
pub mod perception;
pub mod resize;
pub mod sensors;
#[cfg(feature = "simd")]
mod simd;
pub mod template;
pub mod types;
pub mod workspace;

#[cfg(feature = "image-io")]
pub use cache::{TemplateCache, TemplateCacheKey};
pub use canny::{
    CANNY_HIGH_THRESHOLD, CANNY_LOW_THRESHOLD, LOCAL_CANNY_PAD, canny_edges,
    canny_edges_with_scratch, canny_edges_with_thresholds, canny_roi, canny_roi_into,
    canny_roi_into_with_scratch, dilate_3x3, edge_ccorr_similarity, extract_edge_points,
    symmetric_edge_similarity,
};
#[cfg(feature = "image-io")]
pub use color_key::apply_color_key_dynamic;
pub use color_key::{
    apply_color_key_rgba, apply_color_key_to_gray, color_key_fill_luma, color_key_matches_rgb,
};
pub use error::{Result, VisionError};
pub use fingerprint::{
    ChangeDetector, ChangeDetectorConfig, ChangeEvent, ChangeState, FINGERPRINT_STRIDE,
    FrameFingerprint, RegionHash64, compute_region_signature_64,
};
pub use frame::{IntegralImage, PreparedFrame, frame_view_to_gray};
pub use matcher::PureRustMatcher;
#[cfg(feature = "ocr")]
pub use ocr::{
    BitmapDigitConfig, BitmapDigitRecognizer, DIGIT_FONT_5X7, Polarity, RecognizedText,
    SignatureLabelMatcher, TextRecognizer, stamp_digits_5x7_gray,
};
#[cfg(feature = "perception")]
pub use perception::{Perception, WorldState};
pub use resize::resize_gray_lanczos3;
pub use sensors::{
    crop_gray_region, frame_mean_abs_diff, horizontal_bar_ratio,
    horizontal_bar_ratio_with_min_coverage, mean_abs_diff,
};
pub use template::{
    CompiledTemplate, DEFAULT_EXTRA_SCALES, DEFAULT_SCALES, TemplateCompileOpts, TemplateLoadOpts,
    TemplateScaleVariant, prescale_for_base_width,
};
pub use types::{
    ColorKey, EdgeVerify, FrameBuffer, FrameView, GrayImage, MatchMetric, MatchOpts, MatchResult,
    PixelFormat, Point, Rect, ScaleMode, VisionEngine,
};
pub use workspace::{CannyScratch, FramePool, PoolConfig, SharedFramePool, VisionWorkspace};

#[cfg(all(test, feature = "simd"))]
mod simd_parity_tests {
    use crate::matcher::{
        dot_block_u8_f32_dispatch, dot_block_u8_f32_scalar, dot_block_u8_i16_dispatch,
        dot_block_u8_i16_scalar, dot_block_u8_u8_dispatch, dot_block_u8_u8_scalar,
    };
    use crate::simd::{block_bounds_valid, has_avx2};

    #[test]
    fn avx2_matches_scalar_across_widths_and_batch_flushes() {
        let img_w = 200usize;
        let img_h = 260usize;
        let pixels: Vec<u8> = (0..img_w * img_h)
            .map(|i| ((i.wrapping_mul(37) ^ (i >> 3)).wrapping_add(11) & 0xFF) as u8)
            .collect();

        let dims = [
            (1, 1),
            (7, 5),
            (15, 9),
            (16, 16),
            (17, 13),
            (31, 19),
            (32, 32),
            (33, 21),
            (65, 70),   // > 3,500 SIMD elements -> exercises i16 batch flush
            (160, 220), // > 32,768 SIMD elements -> exercises u8 batch flush
        ];
        let use_avx2 = has_avx2();

        for &(tw, th) in &dims {
            let x = 7usize;
            let y = 5usize;
            let len = tw * th;
            let tmpl_u8: Vec<u8> = (0..len)
                .map(|i: usize| ((i.wrapping_mul(53).wrapping_add(19)) & 0xFF) as u8)
                .collect();
            let tmpl_i16: Vec<i16> = (0..len)
                .map(|i: usize| (((i.wrapping_mul(97) % 32001) as i32) - 16000) as i16)
                .collect();
            let tmpl_f32: Vec<f32> = tmpl_i16.iter().map(|&v| f32::from(v) / 64.0).collect();

            let s_u8 = dot_block_u8_u8_scalar(&pixels, img_w, x, y, tw, th, &tmpl_u8);
            let v_u8 = dot_block_u8_u8_dispatch(&pixels, img_w, x, y, tw, th, &tmpl_u8, use_avx2);
            assert_eq!(s_u8, v_u8, "u8×u8 mismatch for {tw}x{th}");

            let s_i16 = dot_block_u8_i16_scalar(&pixels, img_w, x, y, tw, th, &tmpl_i16);
            let v_i16 =
                dot_block_u8_i16_dispatch(&pixels, img_w, x, y, tw, th, &tmpl_i16, use_avx2);
            assert_eq!(s_i16, v_i16, "u8×i16 mismatch for {tw}x{th}");

            let s_f32 = dot_block_u8_f32_scalar(&pixels, img_w, x, y, tw, th, &tmpl_f32);
            let v_f32 =
                dot_block_u8_f32_dispatch(&pixels, img_w, x, y, tw, th, &tmpl_f32, use_avx2);
            // Measure forward error relative to L1 magnitude (proper bound for f32 accumulation
            // under cancellation, directly bounding ZNCC score drift).
            let mut l1_bound = 0.0f64;
            for r in 0..th {
                for c in 0..tw {
                    let pv = f64::from(pixels.get((y + r) * img_w + x + c).copied().unwrap_or(0));
                    let tv = f64::from(tmpl_f32.get(r * tw + c).copied().unwrap_or(0.0));
                    l1_bound += (pv * tv).abs();
                }
            }
            let norm_err = (s_f32 - v_f32).abs() / l1_bound.max(1.0);
            assert!(
                norm_err < 1e-6,
                "u8×f32 mismatch for {tw}x{th}: scalar={s_f32}, simd={v_f32}, norm_err={norm_err}"
            );
        }
    }

    #[test]
    fn bounds_guard_rejects_out_of_range_and_overflow() {
        assert!(!block_bounds_valid(100, 16, 10, 0, 0, 0, 4));
        assert!(!block_bounds_valid(100, 16, 10, 0, 0, 4, 0));
        assert!(!block_bounds_valid(100, 16, 10, 8, 8, 4, 4));
        assert!(!block_bounds_valid(100, 15, 10, 0, 0, 4, 4));
        assert!(!block_bounds_valid(100, 16, usize::MAX, 0, 2, 4, 4));
        assert!(block_bounds_valid(100, 16, 10, 6, 6, 4, 4));
    }
}
