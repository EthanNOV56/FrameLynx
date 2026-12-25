//! Optional single-threaded OpenCV C++ parity oracle (`--features opencv`).
//!
//! Isolated in `framelynx-bench` (`publish = false`) so the core `framelynx` crate remains
//! 100% free of OpenCV / `libclang` build dependencies.

use std::sync::Once;

use framelynx::{
    CompiledTemplate, FrameView, GrayImage, LOCAL_CANNY_PAD, MatchMetric, MatchOpts, MatchResult,
    PreparedFrame, Rect, ScaleMode, TemplateScaleVariant, VisionEngine, apply_color_key_to_gray,
    dilate_3x3, edge_ccorr_similarity, symmetric_edge_similarity,
};
use opencv::core::{self, AlgorithmHint, BORDER_REPLICATE, Mat, Point as CvPoint, Size, no_array};
use opencv::imgproc;
use opencv::prelude::*;

fn ensure_opencv_single_thread() {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        let _ = core::set_num_threads(1);
    });
}

/// Single-threaded OpenCV reference matcher implementing [`VisionEngine`] for parity verification.
#[derive(Debug, Default, Clone, Copy)]
pub struct OpenCvOracle;

impl OpenCvOracle {
    /// Creates an [`OpenCvOracle`] after locking OpenCV to a single worker thread.
    #[must_use]
    pub fn new() -> Self {
        ensure_opencv_single_thread();
        Self
    }
}

impl VisionEngine for OpenCvOracle {
    fn prepare_frame(&self, frame: FrameView<'_>) -> PreparedFrame {
        let _ = self;
        ensure_opencv_single_thread();
        PreparedFrame::from_view(0, frame)
    }

    fn match_template(
        &self,
        frame: &PreparedFrame,
        tmpl: &CompiledTemplate,
        roi: Rect,
        opts: &MatchOpts,
    ) -> MatchResult {
        let _ = self;
        ensure_opencv_single_thread();

        if let (Some(ck), Some(color_view)) = (tmpl.color_key, frame.color_view()) {
            let eff_roi = if roi.is_empty() {
                color_view.full_rect()
            } else {
                roi.clamp_to(color_view.width, color_view.height)
            };
            if eff_roi.is_empty() {
                return MatchResult::miss(0.0);
            }
            let filtered = apply_color_key_to_gray(color_view, eff_roi, ck);
            let local_roi = Rect::new(0, 0, filtered.width, filtered.height);
            let mut res = match_variants_opencv(&filtered, tmpl, local_roi, opts);
            if let Some(loc) = res.location.as_mut() {
                loc.x = loc.x.saturating_add(eff_roi.x);
                loc.y = loc.y.saturating_add(eff_roi.y);
            }
            return res;
        }

        let eff_roi = if roi.is_empty() {
            Rect::new(0, 0, frame.width(), frame.height())
        } else {
            roi.clamp_to(frame.width(), frame.height())
        };
        if eff_roi.is_empty() {
            return MatchResult::miss(0.0);
        }

        match_variants_opencv(&frame.gray, tmpl, eff_roi, opts)
    }
}

fn match_variants_opencv(
    gray: &GrayImage,
    tmpl: &CompiledTemplate,
    roi: Rect,
    opts: &MatchOpts,
) -> MatchResult {
    match &opts.scale_mode {
        ScaleMode::BaseOnly => match_single_variant_opencv(gray, tmpl.base_variant(), roi, opts),
        ScaleMode::Configured => {
            let mut best = match_single_variant_opencv(gray, tmpl.base_variant(), roi, opts);
            if best.matched {
                return best;
            }
            for idx in 0..tmpl.extra_scale_count() {
                let Some(variant) = tmpl.extra_scale_variant(idx) else {
                    continue;
                };
                let cand = match_single_variant_opencv(gray, variant, roi, opts);
                if cand.matched {
                    return cand;
                }
                if cand.score > best.score {
                    best = cand;
                }
            }
            best
        }
        ScaleMode::Custom(scales) => {
            let mut best: Option<MatchResult> = None;
            for &scale in scales {
                let Some(variant) = tmpl.find_configured_scale(scale) else {
                    continue;
                };
                let cand = match_single_variant_opencv(gray, variant, roi, opts);
                if cand.matched {
                    return cand;
                }
                if best.as_ref().is_none_or(|b| cand.score > b.score) {
                    best = Some(cand);
                }
            }
            best.unwrap_or_else(|| MatchResult::miss(0.0))
        }
    }
}

fn match_single_variant_opencv(
    gray: &GrayImage,
    variant: &TemplateScaleVariant,
    roi: Rect,
    opts: &MatchOpts,
) -> MatchResult {
    if !variant.is_valid() || roi.width < variant.width || roi.height < variant.height {
        return MatchResult {
            matched: false,
            score: 0.0,
            edge_score: None,
            location: None,
            scale: variant.scale,
        };
    }

    let run = || -> opencv::Result<MatchResult> {
        let rw = roi.width as usize;
        let rh = roi.height as usize;
        let gw = gray.width as usize;
        let mut roi_buf = vec![0u8; rw.saturating_mul(rh)];
        for (r, dst_row) in roi_buf.chunks_exact_mut(rw).enumerate() {
            let src = (roi.y as usize + r).saturating_mul(gw) + roi.x as usize;
            if let Some(src_row) = gray.pixels.get(src..src + rw) {
                dst_row.copy_from_slice(src_row);
            }
        }

        let roi_mat =
            Mat::new_rows_cols_with_data::<u8>(roi.height as i32, roi.width as i32, &roi_buf)?;
        let tmpl_mat = Mat::new_rows_cols_with_data::<u8>(
            variant.height as i32,
            variant.width as i32,
            &variant.gray.pixels,
        )?;
        let mut res_mat = Mat::default();
        let cv_method = match opts.metric {
            MatchMetric::CcorrNormed => imgproc::TM_CCORR_NORMED,
            MatchMetric::Zncc => imgproc::TM_CCOEFF_NORMED,
        };
        imgproc::match_template(&roi_mat, &tmpl_mat, &mut res_mat, cv_method, &no_array())?;

        let mut max_val = 0.0f64;
        let mut max_loc = CvPoint::default();
        core::min_max_loc(
            &res_mat,
            None,
            Some(&mut max_val),
            None,
            Some(&mut max_loc),
            &no_array(),
        )?;

        let score = (max_val as f32).clamp(-1.0, 1.0);
        let match_x = roi.x + max_loc.x.max(0) as u32;
        let match_y = roi.y + max_loc.y.max(0) as u32;

        let effective_edge_th = opts
            .edge_verify
            .effective_threshold(variant.edge_points.len());
        let edge_score = if effective_edge_th.is_some() {
            Some(opencv_local_edge_score(
                gray,
                variant,
                match_x,
                match_y,
                opts.metric,
            )?)
        } else {
            None
        };

        let edge_ok = match (effective_edge_th, edge_score) {
            (Some(th), Some(es)) => es >= th,
            _ => true,
        };
        let matched = score >= opts.threshold && edge_ok;

        Ok(MatchResult {
            matched,
            score,
            edge_score,
            location: matched.then_some(Rect::new(match_x, match_y, variant.width, variant.height)),
            scale: variant.scale,
        })
    };

    run().unwrap_or(MatchResult {
        matched: false,
        score: 0.0,
        edge_score: None,
        location: None,
        scale: variant.scale,
    })
}

fn opencv_local_edge_score(
    gray: &GrayImage,
    variant: &TemplateScaleVariant,
    x: u32,
    y: u32,
    metric: MatchMetric,
) -> opencv::Result<f32> {
    let pad = LOCAL_CANNY_PAD;
    let w = variant.width;
    let h = variant.height;
    let pw = (w + pad * 2) as usize;
    let ph = (h + pad * 2) as usize;
    let gw = gray.width as i32;
    let gh = gray.height as i32;
    let mut patch = vec![0u8; pw.saturating_mul(ph)];

    let bx = x as i32 - pad as i32;
    let by = y as i32 - pad as i32;
    let gwu = gw as usize;
    for (py, dst_row) in patch.chunks_exact_mut(pw).enumerate() {
        let sy = (by + py as i32).clamp(0, gh - 1) as usize;
        for (px, dst_px) in dst_row.iter_mut().enumerate() {
            let sx = (bx + px as i32).clamp(0, gw - 1) as usize;
            *dst_px = gray.pixels.get(sy * gwu + sx).copied().unwrap_or(0);
        }
    }

    let src = Mat::new_rows_cols_with_data::<u8>(ph as i32, pw as i32, &patch)?;
    let mut mid = Mat::default();
    imgproc::gaussian_blur(
        &src,
        &mut mid,
        Size::new(7, 7),
        1.4,
        0.0,
        BORDER_REPLICATE,
        AlgorithmHint::ALGO_HINT_DEFAULT,
    )?;
    let mut dst = Mat::default();
    imgproc::canny(&mid, &mut dst, 50.0, 100.0, 3, true)?;
    let bytes = dst.data_bytes()?;

    let mut cropped = vec![0u8; (w as usize).saturating_mul(h as usize)];
    let pad_u = pad as usize;
    let wu = w as usize;
    let hu = h as usize;
    let inner_w = wu.saturating_sub(2);
    for ry in 1..hu.saturating_sub(1) {
        let s = (ry + pad_u) * pw + pad_u + 1;
        let d = ry * wu + 1;
        if let (Some(dst_slice), Some(src_slice)) =
            (cropped.get_mut(d..d + inner_w), bytes.get(s..s + inner_w))
        {
            dst_slice.copy_from_slice(src_slice);
        }
    }
    let cand_edges = GrayImage {
        width: w,
        height: h,
        pixels: cropped,
    };
    Ok(match metric {
        MatchMetric::CcorrNormed => edge_ccorr_similarity(&variant.edge_points, &cand_edges),
        MatchMetric::Zncc => {
            let cand_dilated = dilate_3x3(&cand_edges);
            symmetric_edge_similarity(
                &variant.edge_points,
                variant.dilated_edges(),
                &cand_edges,
                &cand_dilated,
            )
        }
    })
}
