//! Criterion micro & end-to-end benchmarks on programmatic synthetic UI frames.

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use framelynx::{
    CannyScratch, ChangeDetector, ChangeDetectorConfig, EdgeVerify, FrameFingerprint,
    LOCAL_CANNY_PAD, MatchMetric, MatchOpts, PureRustMatcher, Rect, ScaleMode, VisionEngine,
    VisionWorkspace, canny_roi_into_with_scratch,
};
use framelynx_bench::synthetic::build_synthetic_dashboard;

fn bench_vision_pipeline(c: &mut Criterion) {
    let scene_720 = build_synthetic_dashboard(1280, 960);
    let scene_1080 = build_synthetic_dashboard(1920, 1080);
    let matcher = PureRustMatcher;

    c.bench_function("prepare_frame/1280x960_bgra_workspace", |b| {
        let mut ws = VisionWorkspace::new();
        let warm = ws.prepare_frame(0, scene_720.frame.as_view());
        ws.recycle_frame(warm);
        b.iter(|| {
            let pf = ws.prepare_frame(1, black_box(scene_720.frame.as_view()));
            ws.recycle_frame(black_box(pf));
        });
    });

    c.bench_function("prepare_frame/1920x1080_bgra_workspace", |b| {
        let mut ws = VisionWorkspace::new();
        let warm = ws.prepare_frame(0, scene_1080.frame.as_view());
        ws.recycle_frame(warm);
        b.iter(|| {
            let pf = ws.prepare_frame(1, black_box(scene_1080.frame.as_view()));
            ws.recycle_frame(black_box(pf));
        });
    });

    let prepared_720 = matcher.prepare_frame(scene_720.frame.as_view());
    // Pre-warm lazy pyramids once per frame (matching steady-state multi-query tick behavior).
    let roi_local = Rect::new(
        scene_720.primary_card_rect.x - 88,
        scene_720.primary_card_rect.y - 56,
        240,
        160,
    );

    let opts_zncc = MatchOpts::default()
        .with_threshold(0.90)
        .with_edge_verify(EdgeVerify::Threshold(0.75))
        .with_scale_mode(ScaleMode::BaseOnly)
        .with_metric(MatchMetric::Zncc);
    let opts_ccorr = MatchOpts::default()
        .with_threshold(0.90)
        .with_edge_verify(EdgeVerify::Threshold(0.75))
        .with_scale_mode(ScaleMode::BaseOnly)
        .with_metric(MatchMetric::CcorrNormed);

    c.bench_function("match_roi/240x160_card_64x48_zncc_edge", |b| {
        let mut ws = VisionWorkspace::new();
        b.iter(|| {
            black_box(matcher.match_template_with_workspace(
                &prepared_720,
                &scene_720.primary_card,
                roi_local,
                &opts_zncc,
                &mut ws,
            ))
        });
    });

    c.bench_function("match_roi/240x160_card_64x48_ccorr_edge", |b| {
        let mut ws = VisionWorkspace::new();
        b.iter(|| {
            black_box(matcher.match_template_with_workspace(
                &prepared_720,
                &scene_720.primary_card,
                roi_local,
                &opts_ccorr,
                &mut ws,
            ))
        });
    });

    c.bench_function("match_full/1280x960_card_64x48_zncc_edge", |b| {
        let mut ws = VisionWorkspace::new();
        b.iter(|| {
            black_box(matcher.match_template_with_workspace(
                &prepared_720,
                &scene_720.primary_card,
                Rect::default(),
                &opts_zncc,
                &mut ws,
            ))
        });
    });

    c.bench_function("match_full/1280x960_card_64x48_ccorr_edge", |b| {
        let mut ws = VisionWorkspace::new();
        b.iter(|| {
            black_box(matcher.match_template_with_workspace(
                &prepared_720,
                &scene_720.primary_card,
                Rect::default(),
                &opts_ccorr,
                &mut ws,
            ))
        });
    });

    c.bench_function("match_full/1280x960_banner_120x60_quarter_pyramid", |b| {
        let mut ws = VisionWorkspace::new();
        b.iter(|| {
            black_box(matcher.match_template_with_workspace(
                &prepared_720,
                &scene_720.large_banner,
                Rect::default(),
                &opts_ccorr,
                &mut ws,
            ))
        });
    });

    c.bench_function("match_all/1280x960_8_list_icons_ccorr", |b| {
        let mut ws = VisionWorkspace::new();
        let opts = MatchOpts::default()
            .with_threshold(0.92)
            .with_scale_mode(ScaleMode::BaseOnly)
            .with_metric(MatchMetric::CcorrNormed);
        b.iter(|| {
            black_box(matcher.match_all_with_workspace(
                &prepared_720,
                &scene_720.list_icon,
                Rect::default(),
                &opts,
                12,
                &mut ws,
            ))
        });
    });

    c.bench_function("canny_local_roi/64x48_with_scratch", |b| {
        let mut scratch = CannyScratch::new();
        let mut out = Vec::new();
        b.iter(|| {
            canny_roi_into_with_scratch(
                &prepared_720.gray,
                scene_720.primary_card_rect.x,
                scene_720.primary_card_rect.y,
                64,
                48,
                LOCAL_CANNY_PAD,
                &mut scratch,
                &mut out,
            );
            black_box(out.len())
        });
    });

    c.bench_function("fingerprint/diff_and_update_1280x960", |b| {
        let mut fp = FrameFingerprint::from_gray(&prepared_720.gray);
        b.iter(|| black_box(fp.diff_and_update(&prepared_720.gray)));
    });

    c.bench_function("change_detector/observe_1280x960", |b| {
        let mut det = ChangeDetector::new(ChangeDetectorConfig::default());
        let _ = det.observe(&prepared_720.gray);
        b.iter(|| black_box(det.observe(&prepared_720.gray)));
    });
}

criterion_group!(benches, bench_vision_pipeline);
criterion_main!(benches);
