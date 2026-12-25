//! Pure-Rust millisecond-class pyramid template matcher with Cauchy-Schwarz pruning,
//! local Canny edge verification, and Top-N non-maximum suppression (`match_all`).

use crate::canny::{LOCAL_CANNY_PAD, canny_roi_edge_ccorr, canny_roi_symmetric_edge};
use crate::color_key::apply_color_key_to_gray;
use crate::frame::{HalfPyramid, IntegralImage, PreparedFrame};
use crate::template::{CompiledTemplate, HalfTemplate, TemplateScaleVariant, ZERO_MEAN_I16_SCALE};
use crate::types::{
    ColorKey, FrameView, GrayImage, MatchMetric, MatchOpts, MatchResult, Rect, ScaleMode,
    VisionEngine,
};
use crate::workspace::{CannyScratch, VisionWorkspace};

const COARSE_TOP_K: usize = 16;
const QUARTER_TOP_K: usize = 16;
const EDGE_VERIFY_TOP_N: usize = 12;
const REFINE_RADIUS: i32 = 2;

#[derive(Debug, Clone, Copy, Default)]
struct Candidate {
    x: u32,
    y: u32,
    score: f32,
}

/// Fixed-capacity stack NMS Top-K collector (zero heap allocation for `match_template`).
struct TopK<const K: usize> {
    items: [Candidate; K],
    len: usize,
}

impl<const K: usize> TopK<K> {
    #[inline]
    fn new() -> Self {
        Self {
            items: [Candidate::default(); K],
            len: 0,
        }
    }

    #[inline]
    fn push_nms(&mut self, x: u32, y: u32, score: f32, nms_rx: u32, nms_ry: u32) {
        let mut i = 0;
        let mut replaced_idx: Option<usize> = None;
        while i < self.len {
            let Some(cur) = self.items.get(i).copied() else {
                break;
            };
            if x.abs_diff(cur.x) <= nms_rx && y.abs_diff(cur.y) <= nms_ry {
                if score <= cur.score {
                    return;
                }
                if replaced_idx.is_none() {
                    if let Some(slot) = self.items.get_mut(i) {
                        *slot = Candidate { x, y, score };
                    }
                    replaced_idx = Some(i);
                    i += 1;
                } else {
                    self.len -= 1;
                    if let Some(last) = self.items.get(self.len).copied()
                        && let Some(slot) = self.items.get_mut(i)
                    {
                        *slot = last;
                    }
                }
            } else {
                i += 1;
            }
        }
        if replaced_idx.is_some() {
            return;
        }

        if let Some(slot) = self.items.get_mut(self.len) {
            *slot = Candidate { x, y, score };
            self.len += 1;
            return;
        }

        if let Some(min_slot) = self
            .items
            .iter_mut()
            .min_by(|a, b| a.score.total_cmp(&b.score))
            && score > min_slot.score
        {
            *min_slot = Candidate { x, y, score };
        }
    }

    #[inline]
    fn as_slice(&self) -> &[Candidate] {
        self.items.get(..self.len).unwrap_or(&self.items)
    }

    #[inline]
    fn min_score_for_pruning(&self) -> f32 {
        if self.len < K {
            return -2.0;
        }
        self.items
            .iter()
            .map(|c| c.score)
            .fold(f32::INFINITY, f32::min)
    }
}

/// Dynamic-capacity NMS Top-K collector used by `match_all` when `max_results` may exceed `16`.
struct DynTopK {
    items: Vec<Candidate>,
    cap: usize,
}

impl DynTopK {
    fn with_capacity(cap: usize) -> Self {
        let cap = cap.max(1);
        Self {
            items: Vec::with_capacity(cap),
            cap,
        }
    }

    fn push_nms(&mut self, x: u32, y: u32, score: f32, nms_rx: u32, nms_ry: u32) {
        let mut i = 0;
        let mut replaced_idx: Option<usize> = None;
        while i < self.items.len() {
            let Some(cur) = self.items.get(i).copied() else {
                break;
            };
            if x.abs_diff(cur.x) <= nms_rx && y.abs_diff(cur.y) <= nms_ry {
                if score <= cur.score {
                    return;
                }
                if replaced_idx.is_none() {
                    if let Some(slot) = self.items.get_mut(i) {
                        *slot = Candidate { x, y, score };
                    }
                    replaced_idx = Some(i);
                    i += 1;
                } else {
                    self.items.swap_remove(i);
                }
            } else {
                i += 1;
            }
        }
        if replaced_idx.is_some() {
            return;
        }

        if self.items.len() < self.cap {
            self.items.push(Candidate { x, y, score });
            return;
        }

        if let Some(min_slot) = self
            .items
            .iter_mut()
            .min_by(|a, b| a.score.total_cmp(&b.score))
            && score > min_slot.score
        {
            *min_slot = Candidate { x, y, score };
        }
    }

    fn min_score_for_pruning(&self) -> f32 {
        if self.items.len() < self.cap {
            return -2.0;
        }
        self.items
            .iter()
            .map(|c| c.score)
            .fold(f32::INFINITY, f32::min)
    }

    fn as_slice(&self) -> &[Candidate] {
        &self.items
    }

    fn capacity(&self) -> usize {
        self.cap
    }
}

/// Trait abstracting stack `TopK<K>` and heap `DynTopK` so coarse scan paths stay unified.
trait NmsSink {
    fn push_nms(&mut self, x: u32, y: u32, score: f32, nms_rx: u32, nms_ry: u32);
    fn capacity(&self) -> usize;
}

impl<const K: usize> NmsSink for TopK<K> {
    #[inline]
    fn push_nms(&mut self, x: u32, y: u32, score: f32, nms_rx: u32, nms_ry: u32) {
        TopK::push_nms(self, x, y, score, nms_rx, nms_ry);
    }

    #[inline]
    fn capacity(&self) -> usize {
        K
    }
}

impl NmsSink for DynTopK {
    #[inline]
    fn push_nms(&mut self, x: u32, y: u32, score: f32, nms_rx: u32, nms_ry: u32) {
        DynTopK::push_nms(self, x, y, score, nms_rx, nms_ry);
    }

    #[inline]
    fn capacity(&self) -> usize {
        DynTopK::capacity(self)
    }
}

/// Pure-Rust screen & UI template matcher.
///
/// Stateless unit struct that can be invoked directly (allocating temporary local scratch as
/// needed) or paired with a caller-owned [`VisionWorkspace`] / [`CannyScratch`] for zero-allocation
/// steady-state frame loops.
#[derive(Debug, Default, Clone, Copy)]
pub struct PureRustMatcher;

impl PureRustMatcher {
    /// Prepares a frame while also retaining an owned color copy for color-keyed templates.
    #[must_use]
    pub fn prepare_frame_with_color(&self, frame: FrameView<'_>) -> PreparedFrame {
        let _ = self;
        PreparedFrame::from_view_with_color(0, frame)
    }

    /// Matches `tmpl` within `roi` using caller-supplied [`CannyScratch`] (zero Canny heap allocs).
    #[must_use]
    pub fn match_template_with_scratch(
        &self,
        frame: &PreparedFrame,
        tmpl: &CompiledTemplate,
        roi: Rect,
        opts: &MatchOpts,
        scratch: &mut CannyScratch,
    ) -> MatchResult {
        let _ = self;
        if let (Some(ck), Some(color_view)) = (tmpl.color_key, frame.color_view()) {
            return match_with_color_key_view(color_view, tmpl, roi, opts, ck, scratch);
        }
        let eff_roi = resolve_roi(roi, frame.width(), frame.height());
        if eff_roi.is_empty() {
            return MatchResult::miss(0.0);
        }
        match_variants_on_prepared(frame, tmpl, eff_roi, opts, scratch)
    }

    /// Matches `tmpl` within `roi` using the [`CannyScratch`] inside `workspace`.
    #[must_use]
    pub fn match_template_with_workspace(
        &self,
        frame: &PreparedFrame,
        tmpl: &CompiledTemplate,
        roi: Rect,
        opts: &MatchOpts,
        workspace: &mut VisionWorkspace,
    ) -> MatchResult {
        self.match_template_with_scratch(frame, tmpl, roi, opts, workspace.canny_scratch_mut())
    }

    /// Zero-full-frame-copy matching for color-keyed templates when the caller holds `view`.
    #[must_use]
    pub fn match_template_with_view(
        &self,
        view: FrameView<'_>,
        frame: &PreparedFrame,
        tmpl: &CompiledTemplate,
        roi: Rect,
        opts: &MatchOpts,
    ) -> MatchResult {
        let mut scratch = CannyScratch::new();
        self.match_template_with_view_and_scratch(view, frame, tmpl, roi, opts, &mut scratch)
    }

    /// Combines [`Self::match_template_with_view`] with caller-owned [`CannyScratch`].
    #[must_use]
    pub fn match_template_with_view_and_scratch(
        &self,
        view: FrameView<'_>,
        frame: &PreparedFrame,
        tmpl: &CompiledTemplate,
        roi: Rect,
        opts: &MatchOpts,
        scratch: &mut CannyScratch,
    ) -> MatchResult {
        if let Some(ck) = tmpl.color_key {
            return match_with_color_key_view(view, tmpl, roi, opts, ck, scratch);
        }
        self.match_template_with_scratch(frame, tmpl, roi, opts, scratch)
    }

    /// Finds up to `max_results` non-overlapping NMS matches sorted descending by grayscale score.
    #[must_use]
    pub fn match_all(
        &self,
        frame: &PreparedFrame,
        tmpl: &CompiledTemplate,
        roi: Rect,
        opts: &MatchOpts,
        max_results: usize,
    ) -> Vec<MatchResult> {
        let mut scratch = CannyScratch::new();
        self.match_all_with_scratch(frame, tmpl, roi, opts, max_results, &mut scratch)
    }

    /// [`Self::match_all`] backed by caller-owned [`CannyScratch`].
    #[must_use]
    pub fn match_all_with_scratch(
        &self,
        frame: &PreparedFrame,
        tmpl: &CompiledTemplate,
        roi: Rect,
        opts: &MatchOpts,
        max_results: usize,
        scratch: &mut CannyScratch,
    ) -> Vec<MatchResult> {
        let _ = self;
        if max_results == 0 {
            return Vec::new();
        }
        if let (Some(ck), Some(color_view)) = (tmpl.color_key, frame.color_view()) {
            return match_all_with_color_key_view(
                color_view,
                tmpl,
                roi,
                opts,
                ck,
                max_results,
                scratch,
            );
        }
        let eff_roi = resolve_roi(roi, frame.width(), frame.height());
        if eff_roi.is_empty() {
            return Vec::new();
        }
        match_all_variants_on_prepared(frame, tmpl, eff_roi, opts, max_results, scratch)
    }

    /// [`Self::match_all`] backed by a [`VisionWorkspace`].
    #[must_use]
    pub fn match_all_with_workspace(
        &self,
        frame: &PreparedFrame,
        tmpl: &CompiledTemplate,
        roi: Rect,
        opts: &MatchOpts,
        max_results: usize,
        workspace: &mut VisionWorkspace,
    ) -> Vec<MatchResult> {
        self.match_all_with_scratch(
            frame,
            tmpl,
            roi,
            opts,
            max_results,
            workspace.canny_scratch_mut(),
        )
    }

    /// [`Self::match_all`] with zero-copy color-key ROI filtering using borrowed `view`.
    #[must_use]
    pub fn match_all_with_view(
        &self,
        view: FrameView<'_>,
        frame: &PreparedFrame,
        tmpl: &CompiledTemplate,
        roi: Rect,
        opts: &MatchOpts,
        max_results: usize,
    ) -> Vec<MatchResult> {
        let mut scratch = CannyScratch::new();
        if max_results == 0 {
            return Vec::new();
        }
        if let Some(ck) = tmpl.color_key {
            return match_all_with_color_key_view(
                view,
                tmpl,
                roi,
                opts,
                ck,
                max_results,
                &mut scratch,
            );
        }
        self.match_all_with_scratch(frame, tmpl, roi, opts, max_results, &mut scratch)
    }
}

impl VisionEngine for PureRustMatcher {
    fn prepare_frame(&self, frame: FrameView<'_>) -> PreparedFrame {
        let _ = self;
        PreparedFrame::from_view(0, frame)
    }

    fn match_template(
        &self,
        frame: &PreparedFrame,
        tmpl: &CompiledTemplate,
        roi: Rect,
        opts: &MatchOpts,
    ) -> MatchResult {
        let mut scratch = CannyScratch::new();
        self.match_template_with_scratch(frame, tmpl, roi, opts, &mut scratch)
    }
}

fn match_with_color_key_view(
    view: FrameView<'_>,
    tmpl: &CompiledTemplate,
    roi: Rect,
    opts: &MatchOpts,
    ck: ColorKey,
    scratch: &mut CannyScratch,
) -> MatchResult {
    let eff_roi = resolve_roi(roi, view.width, view.height);
    if eff_roi.is_empty() {
        return MatchResult::miss(0.0);
    }
    let filtered_gray = apply_color_key_to_gray(view, eff_roi, ck);
    let local_prepared = PreparedFrame::new(0, filtered_gray);
    let local_roi = Rect::new(0, 0, local_prepared.width(), local_prepared.height());
    let mut res = match_variants_on_prepared(&local_prepared, tmpl, local_roi, opts, scratch);
    if let Some(loc) = res.location.as_mut() {
        loc.x = loc.x.saturating_add(eff_roi.x);
        loc.y = loc.y.saturating_add(eff_roi.y);
    }
    res
}

fn match_all_with_color_key_view(
    view: FrameView<'_>,
    tmpl: &CompiledTemplate,
    roi: Rect,
    opts: &MatchOpts,
    ck: ColorKey,
    max_results: usize,
    scratch: &mut CannyScratch,
) -> Vec<MatchResult> {
    let eff_roi = resolve_roi(roi, view.width, view.height);
    if eff_roi.is_empty() {
        return Vec::new();
    }
    let filtered_gray = apply_color_key_to_gray(view, eff_roi, ck);
    let local_prepared = PreparedFrame::new(0, filtered_gray);
    let local_roi = Rect::new(0, 0, local_prepared.width(), local_prepared.height());
    let mut results = match_all_variants_on_prepared(
        &local_prepared,
        tmpl,
        local_roi,
        opts,
        max_results,
        scratch,
    );
    for res in &mut results {
        if let Some(loc) = res.location.as_mut() {
            loc.x = loc.x.saturating_add(eff_roi.x);
            loc.y = loc.y.saturating_add(eff_roi.y);
        }
    }
    results
}

#[inline]
fn resolve_roi(roi: Rect, frame_w: u32, frame_h: u32) -> Rect {
    if roi.is_empty() {
        Rect::new(0, 0, frame_w, frame_h)
    } else {
        roi.clamp_to(frame_w, frame_h)
    }
}

fn match_variants_on_prepared(
    frame: &PreparedFrame,
    tmpl: &CompiledTemplate,
    roi: Rect,
    opts: &MatchOpts,
    scratch: &mut CannyScratch,
) -> MatchResult {
    match &opts.scale_mode {
        ScaleMode::BaseOnly => match_single_variant(frame, tmpl.base_variant(), roi, opts, scratch),
        ScaleMode::Configured => {
            let mut best = match_single_variant(frame, tmpl.base_variant(), roi, opts, scratch);
            if best.matched {
                return best;
            }
            for idx in 0..tmpl.extra_scale_count() {
                let Some(variant) = tmpl.extra_scale_variant(idx) else {
                    continue;
                };
                let cand = match_single_variant(frame, variant, roi, opts, scratch);
                if cand.matched {
                    return cand;
                }
                if is_better_result(&cand, &best) {
                    best = cand;
                }
            }
            best
        }
        ScaleMode::Custom(scales) => {
            let mut best: Option<MatchResult> = None;
            for &scale in scales {
                if !scale.is_finite() || scale <= 0.0 {
                    continue;
                }
                let cand = if let Some(variant) = tmpl.find_configured_scale(scale) {
                    match_single_variant(frame, variant, roi, opts, scratch)
                } else if let Some(adhoc) = tmpl.build_adhoc_scale(scale) {
                    match_single_variant(frame, &adhoc, roi, opts, scratch)
                } else {
                    continue;
                };
                if cand.matched {
                    return cand;
                }
                if best.as_ref().is_none_or(|b| is_better_result(&cand, b)) {
                    best = Some(cand);
                }
            }
            best.unwrap_or_else(|| MatchResult::miss(0.0))
        }
    }
}

fn match_all_variants_on_prepared(
    frame: &PreparedFrame,
    tmpl: &CompiledTemplate,
    roi: Rect,
    opts: &MatchOpts,
    max_results: usize,
    scratch: &mut CannyScratch,
) -> Vec<MatchResult> {
    let mut hits = Vec::new();

    match &opts.scale_mode {
        ScaleMode::BaseOnly => {
            match_all_single_variant(
                frame,
                tmpl.base_variant(),
                roi,
                opts,
                max_results,
                scratch,
                &mut hits,
            );
        }
        ScaleMode::Configured => {
            match_all_single_variant(
                frame,
                tmpl.base_variant(),
                roi,
                opts,
                max_results,
                scratch,
                &mut hits,
            );
            for idx in 0..tmpl.extra_scale_count() {
                if let Some(variant) = tmpl.extra_scale_variant(idx) {
                    match_all_single_variant(
                        frame,
                        variant,
                        roi,
                        opts,
                        max_results,
                        scratch,
                        &mut hits,
                    );
                }
            }
        }
        ScaleMode::Custom(scales) => {
            for &scale in scales {
                if !scale.is_finite() || scale <= 0.0 {
                    continue;
                }
                if let Some(variant) = tmpl.find_configured_scale(scale) {
                    match_all_single_variant(
                        frame,
                        variant,
                        roi,
                        opts,
                        max_results,
                        scratch,
                        &mut hits,
                    );
                } else if let Some(adhoc) = tmpl.build_adhoc_scale(scale) {
                    match_all_single_variant(
                        frame,
                        &adhoc,
                        roi,
                        opts,
                        max_results,
                        scratch,
                        &mut hits,
                    );
                }
            }
        }
    }

    hits.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));

    // Cross-scale NMS deduplication by overlapping bounding centers.
    let mut deduped: Vec<MatchResult> = Vec::with_capacity(hits.len().min(max_results));
    for hit in hits {
        let Some(loc) = hit.location else {
            continue;
        };
        let overlaps = deduped.iter().any(|kept| {
            let Some(kl) = kept.location else {
                return false;
            };
            let rx = (loc.width.min(kl.width) / 2).max(4);
            let ry = (loc.height.min(kl.height) / 2).max(4);
            let c1 = loc.center();
            let c2 = kl.center();
            c1.x.abs_diff(c2.x) <= rx && c1.y.abs_diff(c2.y) <= ry
        });
        if !overlaps {
            deduped.push(hit);
            if deduped.len() >= max_results {
                break;
            }
        }
    }
    deduped
}

#[inline(always)]
fn ccorr_min_var_energy(tmpl_std_dev: f32, pixel_count: usize, require_edge: bool) -> f64 {
    if tmpl_std_dev <= 1.0 {
        return 0.0;
    }
    let n = pixel_count as f64;
    if require_edge {
        let min_std = (f64::from(tmpl_std_dev) * 0.15).clamp(0.5, 2.0);
        min_std * min_std * n
    } else {
        1e-4 * n
    }
}

#[inline]
fn is_better_result(cand: &MatchResult, cur: &MatchResult) -> bool {
    match (cand.matched, cur.matched) {
        (true, false) => true,
        (false, true) => false,
        _ => cand.score > cur.score,
    }
}

#[inline(always)]
fn has_avx2() -> bool {
    #[cfg(feature = "simd")]
    {
        crate::simd::has_avx2()
    }
    #[cfg(not(feature = "simd"))]
    {
        false
    }
}

/// Runs the unified coarse scan phase into `topk` and returns whether candidates are already exact.
#[allow(
    clippy::too_many_arguments,
    reason = "Internal coarse scan dispatcher shares precomputed ROI/metric scalars across 4 paths."
)]
fn run_coarse_scan<S: NmsSink>(
    frame: &PreparedFrame,
    variant: &TemplateScaleVariant,
    roi: Rect,
    x_start: usize,
    y_start: usize,
    x_end: usize,
    y_end: usize,
    nms_rx: u32,
    nms_ry: u32,
    metric: MatchMetric,
    require_edge: bool,
    full_min_var: f64,
    use_avx2: bool,
    topk: &mut S,
) -> bool {
    let gray = &frame.gray;
    let integral = frame.integral();
    let tw = variant.width as usize;
    let th = variant.height as usize;
    let search_area = (x_end - x_start + 1).saturating_mul(y_end - y_start + 1);
    let min_tmpl_dim = tw.min(th);

    if let (Some(q_tmpl), Some(h_tmpl)) = (variant.quarter.as_ref(), variant.half.as_ref())
        && search_area >= 16_000
        && frame.width() >= 128
        && frame.height() >= 128
    {
        let q_frame = frame.quarter_pyramid();
        let h_frame = frame.half_pyramid();
        coarse_scan_quarter_pyramid(
            q_frame,
            h_frame,
            q_tmpl,
            h_tmpl,
            roi,
            x_start,
            y_start,
            x_end,
            y_end,
            nms_rx,
            nms_ry,
            metric,
            require_edge,
            use_avx2,
            topk,
        );
        false
    } else if let Some(half_tmpl) = variant.half.as_ref()
        && search_area >= 4096
        && frame.width() >= 64
        && frame.height() >= 64
    {
        let half_frame = frame.half_pyramid();
        coarse_scan_half_pyramid(
            half_frame,
            half_tmpl,
            roi,
            x_start,
            y_start,
            x_end,
            y_end,
            nms_rx,
            nms_ry,
            metric,
            require_edge,
            use_avx2,
            topk,
        );
        false
    } else if search_area <= 2048 || min_tmpl_dim < 12 {
        for y in y_start..=y_end {
            for x in x_start..=x_end {
                let score = score_exact(
                    gray,
                    integral,
                    variant,
                    x,
                    y,
                    metric,
                    full_min_var,
                    use_avx2,
                );
                topk.push_nms(x as u32, y as u32, score, nms_rx, nms_ry);
            }
        }
        true
    } else {
        let stride = if search_area >= 250_000 && min_tmpl_dim >= 24 {
            3
        } else {
            2
        };
        let mut y = y_start;
        while y <= y_end {
            let mut x = x_start;
            while x <= x_end {
                let score = score_full_coarse(
                    gray,
                    integral,
                    variant,
                    x,
                    y,
                    metric,
                    full_min_var,
                    use_avx2,
                );
                topk.push_nms(x as u32, y as u32, score, nms_rx, nms_ry);
                x += stride;
            }
            if x - stride < x_end && (x_end - (x - stride)) > REFINE_RADIUS as usize {
                let score = score_full_coarse(
                    gray,
                    integral,
                    variant,
                    x_end,
                    y,
                    metric,
                    full_min_var,
                    use_avx2,
                );
                topk.push_nms(x_end as u32, y as u32, score, nms_rx, nms_ry);
            }
            y += stride;
        }
        if y - stride < y_end && (y_end - (y - stride)) > REFINE_RADIUS as usize {
            let mut x = x_start;
            while x <= x_end {
                let score = score_full_coarse(
                    gray,
                    integral,
                    variant,
                    x,
                    y_end,
                    metric,
                    full_min_var,
                    use_avx2,
                );
                topk.push_nms(x as u32, y_end as u32, score, nms_rx, nms_ry);
                x += stride;
            }
        }
        false
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Refinement helper avoids allocating temporary parameter structs on the hot path."
)]
fn refine_candidate(
    gray: &GrayImage,
    integral: &IntegralImage,
    variant: &TemplateScaleVariant,
    cand: Candidate,
    x_start: usize,
    y_start: usize,
    x_end: usize,
    y_end: usize,
    metric: MatchMetric,
    full_min_var: f64,
    use_avx2: bool,
) -> Candidate {
    let rx0 = (cand.x as i32 - REFINE_RADIUS).max(x_start as i32) as usize;
    let rx1 = (cand.x as i32 + REFINE_RADIUS).min(x_end as i32) as usize;
    let ry0 = (cand.y as i32 - REFINE_RADIUS).max(y_start as i32) as usize;
    let ry1 = (cand.y as i32 + REFINE_RADIUS).min(y_end as i32) as usize;

    let mut best_c = Candidate {
        x: cand.x,
        y: cand.y,
        score: f32::NEG_INFINITY,
    };
    for ry in ry0..=ry1 {
        for rx in rx0..=rx1 {
            let s = score_exact(
                gray,
                integral,
                variant,
                rx,
                ry,
                metric,
                full_min_var,
                use_avx2,
            );
            if s > best_c.score {
                best_c = Candidate {
                    x: rx as u32,
                    y: ry as u32,
                    score: s,
                };
            }
        }
    }
    best_c
}

#[inline]
fn compute_local_edge_score(
    gray: &GrayImage,
    variant: &TemplateScaleVariant,
    x: u32,
    y: u32,
    metric: MatchMetric,
    scratch: &mut CannyScratch,
) -> f32 {
    match metric {
        MatchMetric::CcorrNormed => canny_roi_edge_ccorr(
            gray,
            x,
            y,
            variant.width,
            variant.height,
            LOCAL_CANNY_PAD,
            &variant.edge_points,
            scratch,
        ),
        MatchMetric::Zncc => canny_roi_symmetric_edge(
            gray,
            x,
            y,
            variant.width,
            variant.height,
            LOCAL_CANNY_PAD,
            &variant.edge_points,
            variant.dilated_edges(),
            scratch,
        ),
    }
}

fn match_single_variant(
    frame: &PreparedFrame,
    variant: &TemplateScaleVariant,
    roi: Rect,
    opts: &MatchOpts,
    scratch: &mut CannyScratch,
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

    let gray = &frame.gray;
    let integral = frame.integral();
    let tw = variant.width as usize;
    let th = variant.height as usize;
    let x_start = roi.x as usize;
    let y_start = roi.y as usize;
    let x_end = (roi.x + roi.width - variant.width) as usize;
    let y_end = (roi.y + roi.height - variant.height) as usize;

    let use_avx2 = has_avx2();
    let metric = opts.metric;
    let effective_edge_th = opts
        .edge_verify
        .effective_threshold(variant.edge_points.len());
    let require_edge = effective_edge_th.is_some_and(|e| e > 0.0);
    let full_min_var = ccorr_min_var_energy(variant.std_dev, tw.saturating_mul(th), require_edge);

    let nms_rx = (variant.width / 2).max(4);
    let nms_ry = (variant.height / 2).max(4);
    let mut topk = TopK::<COARSE_TOP_K>::new();

    let already_exact = run_coarse_scan(
        frame,
        variant,
        roi,
        x_start,
        y_start,
        x_end,
        y_end,
        nms_rx,
        nms_ry,
        metric,
        require_edge,
        full_min_var,
        use_avx2,
        &mut topk,
    );

    let coarse_slice = topk.as_slice();
    if coarse_slice.is_empty() {
        return MatchResult {
            matched: false,
            score: 0.0,
            edge_score: None,
            location: None,
            scale: variant.scale,
        };
    }

    let mut refined = [Candidate::default(); COARSE_TOP_K];
    let refined_len = coarse_slice.len().min(COARSE_TOP_K);
    for (dst, &cand) in refined.iter_mut().zip(coarse_slice.iter()) {
        *dst = if already_exact {
            cand
        } else {
            refine_candidate(
                gray,
                integral,
                variant,
                cand,
                x_start,
                y_start,
                x_end,
                y_end,
                metric,
                full_min_var,
                use_avx2,
            )
        };
    }

    let Some((refined_slice, _)) = refined.split_at_mut_checked(refined_len) else {
        return MatchResult {
            matched: false,
            score: 0.0,
            edge_score: None,
            location: None,
            scale: variant.scale,
        };
    };
    refined_slice.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));

    let Some(&best_gray) = refined_slice.first() else {
        return MatchResult {
            matched: false,
            score: 0.0,
            edge_score: None,
            location: None,
            scale: variant.scale,
        };
    };

    let Some(edge_th) = effective_edge_th else {
        let matched = best_gray.score >= opts.threshold;
        return MatchResult {
            matched,
            score: best_gray.score,
            edge_score: None,
            location: matched.then_some(Rect::new(
                best_gray.x,
                best_gray.y,
                variant.width,
                variant.height,
            )),
            scale: variant.scale,
        };
    };

    let mut best_miss_edge: Option<f32> = None;
    for cand in refined_slice.iter().take(EDGE_VERIFY_TOP_N) {
        if cand.score < opts.threshold && best_miss_edge.is_some() {
            break;
        }
        let es = compute_local_edge_score(gray, variant, cand.x, cand.y, metric, scratch);
        if best_miss_edge.is_none() {
            best_miss_edge = Some(es);
        }
        if cand.score >= opts.threshold && es >= edge_th {
            return MatchResult {
                matched: true,
                score: cand.score,
                edge_score: Some(es),
                location: Some(Rect::new(cand.x, cand.y, variant.width, variant.height)),
                scale: variant.scale,
            };
        }
    }

    MatchResult {
        matched: false,
        score: best_gray.score,
        edge_score: best_miss_edge,
        location: None,
        scale: variant.scale,
    }
}

fn match_all_single_variant(
    frame: &PreparedFrame,
    variant: &TemplateScaleVariant,
    roi: Rect,
    opts: &MatchOpts,
    max_results: usize,
    scratch: &mut CannyScratch,
    out: &mut Vec<MatchResult>,
) {
    if !variant.is_valid() || roi.width < variant.width || roi.height < variant.height {
        return;
    }

    let gray = &frame.gray;
    let integral = frame.integral();
    let tw = variant.width as usize;
    let th = variant.height as usize;
    let x_start = roi.x as usize;
    let y_start = roi.y as usize;
    let x_end = (roi.x + roi.width - variant.width) as usize;
    let y_end = (roi.y + roi.height - variant.height) as usize;

    let use_avx2 = has_avx2();
    let metric = opts.metric;
    let effective_edge_th = opts
        .edge_verify
        .effective_threshold(variant.edge_points.len());
    let require_edge = effective_edge_th.is_some_and(|e| e > 0.0);
    let full_min_var = ccorr_min_var_energy(variant.std_dev, tw.saturating_mul(th), require_edge);

    let nms_rx = (variant.width / 2).max(4);
    let nms_ry = (variant.height / 2).max(4);
    let cap = max_results.saturating_mul(2).max(COARSE_TOP_K);
    let mut topk = DynTopK::with_capacity(cap);

    let already_exact = run_coarse_scan(
        frame,
        variant,
        roi,
        x_start,
        y_start,
        x_end,
        y_end,
        nms_rx,
        nms_ry,
        metric,
        require_edge,
        full_min_var,
        use_avx2,
        &mut topk,
    );

    let mut refined: Vec<Candidate> = topk
        .as_slice()
        .iter()
        .map(|&cand| {
            if already_exact {
                cand
            } else {
                refine_candidate(
                    gray,
                    integral,
                    variant,
                    cand,
                    x_start,
                    y_start,
                    x_end,
                    y_end,
                    metric,
                    full_min_var,
                    use_avx2,
                )
            }
        })
        .collect();
    refined.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));

    // Re-apply NMS after ±2px refinement so two coarse seeds converging on the same peak merge.
    let mut post_nms: Vec<Candidate> = Vec::with_capacity(refined.len());
    for cand in refined {
        if cand.score < opts.threshold {
            break;
        }
        let dup = post_nms
            .iter()
            .any(|k| cand.x.abs_diff(k.x) <= nms_rx && cand.y.abs_diff(k.y) <= nms_ry);
        if !dup {
            post_nms.push(cand);
        }
    }

    let mut emitted_for_variant = 0usize;
    for cand in post_nms {
        let (edge_score, edge_ok) = match effective_edge_th {
            None => (None, true),
            Some(th) => {
                let es = compute_local_edge_score(gray, variant, cand.x, cand.y, metric, scratch);
                (Some(es), es >= th)
            }
        };
        if edge_ok {
            out.push(MatchResult {
                matched: true,
                score: cand.score,
                edge_score,
                location: Some(Rect::new(cand.x, cand.y, variant.width, variant.height)),
                scale: variant.scale,
            });
            emitted_for_variant += 1;
            if emitted_for_variant >= max_results {
                break;
            }
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Hot-path 1/4 pyramid scan avoids struct indirection."
)]
fn coarse_scan_quarter_pyramid<S: NmsSink>(
    q_frame: &HalfPyramid,
    h_frame: &HalfPyramid,
    q_tmpl: &HalfTemplate,
    h_tmpl: &HalfTemplate,
    roi: Rect,
    full_x_start: usize,
    full_y_start: usize,
    full_x_end: usize,
    full_y_end: usize,
    full_nms_rx: u32,
    full_nms_ry: u32,
    metric: MatchMetric,
    require_edge: bool,
    use_avx2: bool,
    out_topk: &mut S,
) {
    let qtw = q_tmpl.width as usize;
    let qth = q_tmpl.height as usize;
    let qfw = q_frame.gray.width as usize;
    let qfh = q_frame.gray.height as usize;
    if qtw == 0 || qth == 0 || qfw < qtw || qfh < qth {
        return;
    }

    let qx_start = (roi.x as usize / 4).min(qfw - qtw);
    let qy_start = (roi.y as usize / 4).min(qfh - qth);
    let qx_max_roi = ((roi.right() as usize).div_ceil(4)).min(qfw);
    let qy_max_roi = ((roi.bottom() as usize).div_ceil(4)).min(qfh);
    if qx_max_roi < qx_start + qtw || qy_max_roi < qy_start + qth {
        return;
    }
    let qx_end = qx_max_roi - qtw;
    let qy_end = qy_max_roi - qth;

    let q_nms_rx = (q_tmpl.width / 3).max(2);
    let q_nms_ry = (q_tmpl.height / 3).max(2);
    let q_min_var = ccorr_min_var_energy(q_tmpl.std_dev, qtw.saturating_mul(qth), require_edge);

    let mut q_stack = TopK::<QUARTER_TOP_K>::new();
    let mut q_dyn =
        (out_topk.capacity() > QUARTER_TOP_K).then(|| DynTopK::with_capacity(out_topk.capacity()));
    for qy in qy_start..=qy_end {
        for qx in qx_start..=qx_end {
            let cutoff = match q_dyn.as_ref() {
                Some(d) => d.min_score_for_pruning(),
                None => q_stack.min_score_for_pruning(),
            };
            let s = score_half_pruned(
                &q_frame.gray,
                &q_frame.integral,
                q_tmpl,
                qx,
                qy,
                cutoff,
                metric,
                q_min_var,
                use_avx2,
            );
            if s > cutoff {
                match q_dyn.as_mut() {
                    Some(d) => d.push_nms(qx as u32, qy as u32, s, q_nms_rx, q_nms_ry),
                    None => q_stack.push_nms(qx as u32, qy as u32, s, q_nms_rx, q_nms_ry),
                }
            }
        }
    }
    let q_slice = match q_dyn.as_ref() {
        Some(d) => d.as_slice(),
        None => q_stack.as_slice(),
    };

    let htw = h_tmpl.width as usize;
    let hth = h_tmpl.height as usize;
    let hfw = h_frame.gray.width as usize;
    let hfh = h_frame.gray.height as usize;
    if hfw < htw || hfh < hth {
        return;
    }
    let hx_min = (roi.x as usize / 2).min(hfw - htw);
    let hy_min = (roi.y as usize / 2).min(hfh - hth);
    let hx_max = ((roi.right() as usize).div_ceil(2))
        .min(hfw)
        .saturating_sub(htw)
        .max(hx_min);
    let hy_max = ((roi.bottom() as usize).div_ceil(2))
        .min(hfh)
        .saturating_sub(hth)
        .max(hy_min);
    let h_min_var = ccorr_min_var_energy(h_tmpl.std_dev, htw.saturating_mul(hth), require_edge);

    for &qc in q_slice {
        let base_hx = (qc.x as usize * 2).clamp(hx_min, hx_max);
        let base_hy = (qc.y as usize * 2).clamp(hy_min, hy_max);
        let rx0 = (base_hx as i32 - 2).max(hx_min as i32) as usize;
        let rx1 = (base_hx as i32 + 2).min(hx_max as i32) as usize;
        let ry0 = (base_hy as i32 - 2).max(hy_min as i32) as usize;
        let ry1 = (base_hy as i32 + 2).min(hy_max as i32) as usize;

        let mut best_hx = base_hx;
        let mut best_hy = base_hy;
        let mut best_s = f32::NEG_INFINITY;
        for ry in ry0..=ry1 {
            for rx in rx0..=rx1 {
                let s = score_half_unpruned(
                    &h_frame.gray,
                    &h_frame.integral,
                    h_tmpl,
                    rx,
                    ry,
                    metric,
                    h_min_var,
                    use_avx2,
                );
                if s > best_s {
                    best_s = s;
                    best_hx = rx;
                    best_hy = ry;
                }
            }
        }

        let fx = (best_hx * 2).clamp(full_x_start, full_x_end) as u32;
        let fy = (best_hy * 2).clamp(full_y_start, full_y_end) as u32;
        out_topk.push_nms(fx, fy, best_s, full_nms_rx, full_nms_ry);
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Hot-path 1/2 pyramid scan avoids struct indirection."
)]
fn coarse_scan_half_pyramid<S: NmsSink>(
    half_frame: &HalfPyramid,
    half_tmpl: &HalfTemplate,
    roi: Rect,
    full_x_start: usize,
    full_y_start: usize,
    full_x_end: usize,
    full_y_end: usize,
    full_nms_rx: u32,
    full_nms_ry: u32,
    metric: MatchMetric,
    require_edge: bool,
    use_avx2: bool,
    out_topk: &mut S,
) {
    let htw = half_tmpl.width as usize;
    let hth = half_tmpl.height as usize;
    let hfw = half_frame.gray.width as usize;
    let hfh = half_frame.gray.height as usize;
    if htw == 0 || hth == 0 || hfw < htw || hfh < hth {
        return;
    }

    let hx_start = (roi.x as usize / 2).min(hfw - htw);
    let hy_start = (roi.y as usize / 2).min(hfh - hth);
    let hx_max_roi = ((roi.right() as usize).div_ceil(2)).min(hfw);
    let hy_max_roi = ((roi.bottom() as usize).div_ceil(2)).min(hfh);
    if hx_max_roi < hx_start + htw || hy_max_roi < hy_start + hth {
        return;
    }
    let hx_end = hx_max_roi - htw;
    let hy_end = hy_max_roi - hth;

    let h_search_area = (hx_end - hx_start + 1).saturating_mul(hy_end - hy_start + 1);
    let use_checkerboard = h_search_area > 10_000;
    let h_nms_rx = (half_tmpl.width / 3).max(2);
    let h_nms_ry = (half_tmpl.height / 3).max(2);
    let h_min_var = ccorr_min_var_energy(half_tmpl.std_dev, htw.saturating_mul(hth), require_edge);

    let mut h_stack = TopK::<COARSE_TOP_K>::new();
    let mut h_dyn =
        (out_topk.capacity() > COARSE_TOP_K).then(|| DynTopK::with_capacity(out_topk.capacity()));
    if use_checkerboard {
        for hy in hy_start..=hy_end {
            let parity = (hy - hy_start) & 1;
            let mut hx = hx_start + parity;
            while hx <= hx_end {
                let cutoff = match h_dyn.as_ref() {
                    Some(d) => d.min_score_for_pruning(),
                    None => h_stack.min_score_for_pruning(),
                };
                let s = score_half_pruned(
                    &half_frame.gray,
                    &half_frame.integral,
                    half_tmpl,
                    hx,
                    hy,
                    cutoff,
                    metric,
                    h_min_var,
                    use_avx2,
                );
                if s > cutoff {
                    match h_dyn.as_mut() {
                        Some(d) => d.push_nms(hx as u32, hy as u32, s, h_nms_rx, h_nms_ry),
                        None => h_stack.push_nms(hx as u32, hy as u32, s, h_nms_rx, h_nms_ry),
                    }
                }
                hx += 2;
            }
        }
    } else {
        for hy in hy_start..=hy_end {
            for hx in hx_start..=hx_end {
                let cutoff = match h_dyn.as_ref() {
                    Some(d) => d.min_score_for_pruning(),
                    None => h_stack.min_score_for_pruning(),
                };
                let s = score_half_pruned(
                    &half_frame.gray,
                    &half_frame.integral,
                    half_tmpl,
                    hx,
                    hy,
                    cutoff,
                    metric,
                    h_min_var,
                    use_avx2,
                );
                if s > cutoff {
                    match h_dyn.as_mut() {
                        Some(d) => d.push_nms(hx as u32, hy as u32, s, h_nms_rx, h_nms_ry),
                        None => h_stack.push_nms(hx as u32, hy as u32, s, h_nms_rx, h_nms_ry),
                    }
                }
            }
        }
    }

    let h_slice = match h_dyn.as_ref() {
        Some(d) => d.as_slice(),
        None => h_stack.as_slice(),
    };
    for &hc in h_slice {
        let mut best_hx = hc.x as usize;
        let mut best_hy = hc.y as usize;
        let mut best_s = hc.score;

        if use_checkerboard {
            let cx = hc.x as usize;
            let cy = hc.y as usize;
            let neighbors = [
                (cx.saturating_sub(1), cy),
                ((cx + 1).min(hx_end), cy),
                (cx, cy.saturating_sub(1)),
                (cx, (cy + 1).min(hy_end)),
            ];
            for (nx, ny) in neighbors {
                if nx < hx_start || ny < hy_start || (nx == cx && ny == cy) {
                    continue;
                }
                let s = score_half_unpruned(
                    &half_frame.gray,
                    &half_frame.integral,
                    half_tmpl,
                    nx,
                    ny,
                    metric,
                    h_min_var,
                    use_avx2,
                );
                if s > best_s {
                    best_s = s;
                    best_hx = nx;
                    best_hy = ny;
                }
            }
        }

        let fx = (best_hx * 2).clamp(full_x_start, full_x_end) as u32;
        let fy = (best_hy * 2).clamp(full_y_start, full_y_end) as u32;
        out_topk.push_nms(fx, fy, best_s, full_nms_rx, full_nms_ry);
    }
}

#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "Hot-path scoring dispatcher keeps operands in registers."
)]
fn score_exact(
    gray: &GrayImage,
    integral: &IntegralImage,
    variant: &TemplateScaleVariant,
    x: usize,
    y: usize,
    metric: MatchMetric,
    min_var: f64,
    use_avx2: bool,
) -> f32 {
    match metric {
        MatchMetric::CcorrNormed => ccorr_exact(gray, integral, variant, x, y, min_var, use_avx2),
        MatchMetric::Zncc => zncc_exact(gray, integral, variant, x, y, use_avx2),
    }
}

#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "Hot-path scoring dispatcher keeps operands in registers."
)]
fn score_full_coarse(
    gray: &GrayImage,
    integral: &IntegralImage,
    variant: &TemplateScaleVariant,
    x: usize,
    y: usize,
    metric: MatchMetric,
    min_var: f64,
    use_avx2: bool,
) -> f32 {
    match metric {
        MatchMetric::CcorrNormed => ccorr_exact(gray, integral, variant, x, y, min_var, use_avx2),
        MatchMetric::Zncc => {
            let zd = variant.zncc_data();
            zncc_coarse_i16(
                gray,
                integral,
                variant.width as usize,
                variant.height as usize,
                &zd.zero_mean_i16,
                zd.zero_mean_i16_sum,
                variant.norm,
                x,
                y,
                use_avx2,
            )
        }
    }
}

#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "Hot-path scoring dispatcher keeps operands in registers."
)]
fn score_half_pruned(
    gray: &GrayImage,
    integral: &IntegralImage,
    tmpl: &HalfTemplate,
    x: usize,
    y: usize,
    cutoff: f32,
    metric: MatchMetric,
    min_var: f64,
    use_avx2: bool,
) -> f32 {
    match metric {
        MatchMetric::CcorrNormed => {
            ccorr_half_pruned(gray, integral, tmpl, x, y, cutoff, min_var, use_avx2)
        }
        MatchMetric::Zncc => zncc_half_pruned(gray, integral, tmpl, x, y, cutoff, use_avx2),
    }
}

#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "Hot-path scoring dispatcher keeps operands in registers."
)]
fn score_half_unpruned(
    gray: &GrayImage,
    integral: &IntegralImage,
    tmpl: &HalfTemplate,
    x: usize,
    y: usize,
    metric: MatchMetric,
    min_var: f64,
    use_avx2: bool,
) -> f32 {
    match metric {
        MatchMetric::CcorrNormed => ccorr_block(
            gray,
            integral,
            tmpl.width as usize,
            tmpl.height as usize,
            &tmpl.gray,
            tmpl.l2_norm,
            x,
            y,
            min_var,
            use_avx2,
        ),
        MatchMetric::Zncc => {
            let zd = tmpl.zncc_data();
            zncc_coarse_i16(
                gray,
                integral,
                tmpl.width as usize,
                tmpl.height as usize,
                &zd.zero_mean_i16,
                zd.zero_mean_i16_sum,
                tmpl.norm,
                x,
                y,
                use_avx2,
            )
        }
    }
}

#[inline(always)]
fn ccorr_exact(
    gray: &GrayImage,
    integral: &IntegralImage,
    variant: &TemplateScaleVariant,
    x: usize,
    y: usize,
    min_var: f64,
    use_avx2: bool,
) -> f32 {
    ccorr_block(
        gray,
        integral,
        variant.width as usize,
        variant.height as usize,
        &variant.gray.pixels,
        variant.l2_norm,
        x,
        y,
        min_var,
        use_avx2,
    )
}

#[inline(always)]
#[allow(clippy::too_many_arguments, reason = "Hot-path CCORR block kernel.")]
fn ccorr_block(
    gray: &GrayImage,
    integral: &IntegralImage,
    tw: usize,
    th: usize,
    tmpl_u8: &[u8],
    tmpl_l2_norm: f64,
    x: usize,
    y: usize,
    min_var: f64,
    use_avx2: bool,
) -> f32 {
    let (sq_i, var_i) = integral.window_sq_and_var(x, y, tw, th);
    if sq_i == 0 || var_i <= min_var {
        return 0.0;
    }
    let denom = (sq_i as f64).sqrt() * tmpl_l2_norm;
    if denom <= 1e-9 {
        return 0.0;
    }
    let dot = dot_block_u8_u8_dispatch(
        &gray.pixels,
        gray.width as usize,
        x,
        y,
        tw,
        th,
        tmpl_u8,
        use_avx2,
    );
    (dot as f64 / denom).clamp(0.0, 1.0) as f32
}

#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "Hot-path pruned CCORR block kernel."
)]
fn ccorr_half_pruned(
    gray: &GrayImage,
    integral: &IntegralImage,
    tmpl: &HalfTemplate,
    x: usize,
    y: usize,
    cutoff: f32,
    min_var: f64,
    use_avx2: bool,
) -> f32 {
    let tw = tmpl.width as usize;
    let th = tmpl.height as usize;
    let (sq_i, var_i) = integral.window_sq_and_var(x, y, tw, th);
    if sq_i == 0 || var_i <= min_var {
        return 0.0;
    }
    let denom = (sq_i as f64).sqrt() * tmpl.l2_norm;
    if denom <= 1e-9 {
        return 0.0;
    }

    let img_w = gray.width as usize;
    let pixels = &gray.pixels;
    let split = tmpl.split_row;

    if split > 0
        && cutoff > 0.10
        && let Some((top_u8, bot_u8)) = tmpl.gray.split_at_checked(split * tw)
    {
        let dot_top = dot_block_u8_u8_dispatch(pixels, img_w, x, y, tw, split, top_u8, use_avx2);
        let bot_h = th - split;
        let sq_bot = integral.window_sq_sum(x, y + split, tw, bot_h);
        let max_dot_bot = (sq_bot as f64).sqrt() * tmpl.bot_l2_norm;

        if (dot_top as f64) + max_dot_bot <= f64::from(cutoff - 0.002) * denom {
            return -1.0;
        }

        let dot_bot =
            dot_block_u8_u8_dispatch(pixels, img_w, x, y + split, tw, bot_h, bot_u8, use_avx2);
        return ((dot_top + dot_bot) as f64 / denom).clamp(0.0, 1.0) as f32;
    }

    let dot = dot_block_u8_u8_dispatch(pixels, img_w, x, y, tw, th, &tmpl.gray, use_avx2);
    (dot as f64 / denom).clamp(0.0, 1.0) as f32
}

#[inline(always)]
fn zncc_half_pruned(
    gray: &GrayImage,
    integral: &IntegralImage,
    tmpl: &HalfTemplate,
    x: usize,
    y: usize,
    cutoff: f32,
    use_avx2: bool,
) -> f32 {
    let tw = tmpl.width as usize;
    let th = tmpl.height as usize;
    let (mean_i, var_i) = integral.window_mean_and_energy(x, y, tw, th);
    if var_i <= 1e-4 * (tw.saturating_mul(th)) as f64 {
        return 0.0;
    }

    let denom = var_i.sqrt() * f64::from(tmpl.norm);
    if denom <= 1e-9 {
        return 0.0;
    }

    let img_w = gray.width as usize;
    let pixels = &gray.pixels;
    let split = tmpl.split_row;
    let zd = tmpl.zncc_data();

    if split > 0
        && cutoff > 0.10
        && let Some((top_i16, bot_i16)) = zd.zero_mean_i16.split_at_checked(split * tw)
    {
        let dot_top = dot_block_u8_i16_dispatch(pixels, img_w, x, y, tw, split, top_i16, use_avx2);
        let c_top =
            (dot_top as f64 - mean_i * zd.top_i16_sum as f64) / f64::from(ZERO_MEAN_I16_SCALE);

        let bot_h = th - split;
        let (s1_bot, s2_bot) = integral.window_sums(x, y + split, tw, bot_h);
        let n_bot = (tw.saturating_mul(bot_h)) as f64;
        let var_bot =
            (s2_bot as f64 - 2.0 * mean_i * (s1_bot as f64) + n_bot * mean_i * mean_i).max(0.0);
        let max_c_bot = var_bot.sqrt() * f64::from(tmpl.bot_norm);

        if c_top + max_c_bot <= f64::from(cutoff - 0.015) * denom {
            return -1.0;
        }

        let dot_bot =
            dot_block_u8_i16_dispatch(pixels, img_w, x, y + split, tw, bot_h, bot_i16, use_avx2);
        let numer = ((dot_top + dot_bot) as f64 - mean_i * zd.zero_mean_i16_sum as f64)
            / f64::from(ZERO_MEAN_I16_SCALE);
        return (numer / denom).clamp(-1.0, 1.0) as f32;
    }

    let dot_i64 =
        dot_block_u8_i16_dispatch(pixels, img_w, x, y, tw, th, &zd.zero_mean_i16, use_avx2);
    let numer =
        (dot_i64 as f64 - mean_i * zd.zero_mean_i16_sum as f64) / f64::from(ZERO_MEAN_I16_SCALE);
    (numer / denom).clamp(-1.0, 1.0) as f32
}

#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "Hot-path ZNCC quantized coarse kernel."
)]
fn zncc_coarse_i16(
    gray: &GrayImage,
    integral: &IntegralImage,
    tw: usize,
    th: usize,
    tmpl_i16: &[i16],
    tmpl_i16_sum: i64,
    tmpl_norm: f32,
    x: usize,
    y: usize,
    use_avx2: bool,
) -> f32 {
    let (mean_i, var_i) = integral.window_mean_and_energy(x, y, tw, th);
    if var_i <= 1e-4 * (tw.saturating_mul(th)) as f64 {
        return 0.0;
    }

    let img_w = gray.width as usize;
    let pixels = &gray.pixels;
    let dot_i64 = dot_block_u8_i16_dispatch(pixels, img_w, x, y, tw, th, tmpl_i16, use_avx2);

    let numer = (dot_i64 as f64 - mean_i * tmpl_i16_sum as f64) / f64::from(ZERO_MEAN_I16_SCALE);
    let denom = var_i.sqrt() * f64::from(tmpl_norm);
    if denom <= 1e-9 {
        0.0
    } else {
        (numer / denom).clamp(-1.0, 1.0) as f32
    }
}

#[inline(always)]
fn zncc_exact(
    gray: &GrayImage,
    integral: &IntegralImage,
    variant: &TemplateScaleVariant,
    x: usize,
    y: usize,
    use_avx2: bool,
) -> f32 {
    let tw = variant.width as usize;
    let th = variant.height as usize;
    let (_mean_i, var_i) = integral.window_mean_and_energy(x, y, tw, th);
    if var_i <= 1e-4 * (tw.saturating_mul(th)) as f64 {
        return 0.0;
    }

    let img_w = gray.width as usize;
    let pixels = &gray.pixels;
    let tmpl = &variant.zncc_data().zero_mean;
    let numer = dot_block_u8_f32_dispatch(pixels, img_w, x, y, tw, th, tmpl, use_avx2);

    let denom = var_i.sqrt() * f64::from(variant.norm);
    if denom <= 1e-9 {
        0.0
    } else {
        (numer / denom).clamp(-1.0, 1.0) as f32
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments, reason = "Hot-path dot dispatch.")]
pub(crate) fn dot_block_u8_u8_dispatch(
    pixels: &[u8],
    img_w: usize,
    x: usize,
    y: usize,
    tw: usize,
    th: usize,
    tmpl_u8: &[u8],
    use_avx2: bool,
) -> u64 {
    #[cfg(feature = "simd")]
    if let Some(res) = crate::simd::dot_block_u8_u8(pixels, img_w, x, y, tw, th, tmpl_u8, use_avx2)
    {
        return res;
    }
    #[cfg(not(feature = "simd"))]
    let _ = use_avx2;
    dot_block_u8_u8_scalar(pixels, img_w, x, y, tw, th, tmpl_u8)
}

#[inline(always)]
#[allow(clippy::too_many_arguments, reason = "Hot-path dot dispatch.")]
pub(crate) fn dot_block_u8_i16_dispatch(
    pixels: &[u8],
    img_w: usize,
    x: usize,
    y: usize,
    tw: usize,
    th: usize,
    tmpl_i16: &[i16],
    use_avx2: bool,
) -> i64 {
    #[cfg(feature = "simd")]
    if let Some(res) =
        crate::simd::dot_block_u8_i16(pixels, img_w, x, y, tw, th, tmpl_i16, use_avx2)
    {
        return res;
    }
    #[cfg(not(feature = "simd"))]
    let _ = use_avx2;
    dot_block_u8_i16_scalar(pixels, img_w, x, y, tw, th, tmpl_i16)
}

#[inline(always)]
#[allow(clippy::too_many_arguments, reason = "Hot-path dot dispatch.")]
pub(crate) fn dot_block_u8_f32_dispatch(
    pixels: &[u8],
    img_w: usize,
    x: usize,
    y: usize,
    tw: usize,
    th: usize,
    tmpl_f32: &[f32],
    use_avx2: bool,
) -> f64 {
    #[cfg(feature = "simd")]
    if let Some(res) =
        crate::simd::dot_block_u8_f32(pixels, img_w, x, y, tw, th, tmpl_f32, use_avx2)
    {
        return res;
    }
    #[cfg(not(feature = "simd"))]
    let _ = use_avx2;
    dot_block_u8_f32_scalar(pixels, img_w, x, y, tw, th, tmpl_f32)
}

#[inline(always)]
pub(crate) fn dot_block_u8_u8_scalar(
    pixels: &[u8],
    img_w: usize,
    x: usize,
    y: usize,
    tw: usize,
    th: usize,
    tmpl: &[u8],
) -> u64 {
    let mut total = 0u64;
    for row in 0..th {
        let img_off = (y + row).saturating_mul(img_w) + x;
        let tmpl_off = row.saturating_mul(tw);
        let (Some(img_row), Some(tmpl_row)) = (
            pixels.get(img_off..img_off + tw),
            tmpl.get(tmpl_off..tmpl_off + tw),
        ) else {
            continue;
        };
        let (i_chunks, i_rem) = img_row.as_chunks::<64>();
        let (t_chunks, t_rem) = tmpl_row.as_chunks::<64>();
        for (ic, tc) in i_chunks.iter().zip(t_chunks.iter()) {
            let mut acc = 0u32;
            for (&iv, &tv) in ic.iter().zip(tc.iter()) {
                acc += u32::from(iv) * u32::from(tv);
            }
            total += u64::from(acc);
        }
        let mut tail = 0u32;
        for (&iv, &tv) in i_rem.iter().zip(t_rem.iter()) {
            tail += u32::from(iv) * u32::from(tv);
        }
        total += u64::from(tail);
    }
    total
}

#[inline(always)]
pub(crate) fn dot_block_u8_i16_scalar(
    pixels: &[u8],
    img_w: usize,
    x: usize,
    y: usize,
    tw: usize,
    th: usize,
    tmpl: &[i16],
) -> i64 {
    let mut total = 0i64;
    for row in 0..th {
        let img_off = (y + row).saturating_mul(img_w) + x;
        let tmpl_off = row.saturating_mul(tw);
        let (Some(img_row), Some(tmpl_row)) = (
            pixels.get(img_off..img_off + tw),
            tmpl.get(tmpl_off..tmpl_off + tw),
        ) else {
            continue;
        };
        let (i_chunks, i_rem) = img_row.as_chunks::<64>();
        let (t_chunks, t_rem) = tmpl_row.as_chunks::<64>();
        for (ic, tc) in i_chunks.iter().zip(t_chunks.iter()) {
            let mut acc = 0i32;
            for (&iv, &tv) in ic.iter().zip(tc.iter()) {
                acc += i32::from(iv) * i32::from(tv);
            }
            total += i64::from(acc);
        }
        let mut tail = 0i32;
        for (&iv, &tv) in i_rem.iter().zip(t_rem.iter()) {
            tail += i32::from(iv) * i32::from(tv);
        }
        total += i64::from(tail);
    }
    total
}

#[inline(always)]
pub(crate) fn dot_block_u8_f32_scalar(
    pixels: &[u8],
    img_w: usize,
    x: usize,
    y: usize,
    tw: usize,
    th: usize,
    tmpl: &[f32],
) -> f64 {
    let mut numer = 0.0f64;
    for row in 0..th {
        let img_off = (y + row).saturating_mul(img_w) + x;
        let tmpl_off = row.saturating_mul(tw);
        if let (Some(img_row), Some(tmpl_row)) = (
            pixels.get(img_off..img_off + tw),
            tmpl.get(tmpl_off..tmpl_off + tw),
        ) {
            let mut sum = 0.0f32;
            for (&iv, &tv) in img_row.iter().zip(tmpl_row.iter()) {
                sum += f32::from(iv) * tv;
            }
            numer += f64::from(sum);
        }
    }
    numer
}
