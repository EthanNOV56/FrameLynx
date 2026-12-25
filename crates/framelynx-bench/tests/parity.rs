//! Synthetic UI numerical parity and end-to-end validation suite.

use framelynx::{
    BitmapDigitRecognizer, EdgeVerify, MatchMetric, MatchOpts, PureRustMatcher, Rect, ScaleMode,
    VisionWorkspace, horizontal_bar_ratio,
};
use framelynx_bench::brute_force_best_match;
use framelynx_bench::synthetic::{PROGRESS_BAR_KEY, build_synthetic_dashboard};

#[test]
fn synthetic_1280x960_dashboard_full_pipeline_parity() {
    let scene = build_synthetic_dashboard(1280, 960);
    let mut ws = VisionWorkspace::new();
    let prepared = ws.prepare_frame(1, scene.frame.as_view());
    let matcher = PureRustMatcher;

    // 1. Primary 64×48 card (ZNCC & CCORR + EdgeVerify against isomorphic decoys + bright flat modal).
    for metric in [MatchMetric::Zncc, MatchMetric::CcorrNormed] {
        let opts = MatchOpts::default()
            .with_threshold(0.92)
            .with_edge_verify(EdgeVerify::Threshold(0.75))
            .with_scale_mode(ScaleMode::BaseOnly)
            .with_metric(metric);
        let res = matcher.match_template_with_workspace(
            &prepared,
            &scene.primary_card,
            Rect::default(),
            &opts,
            &mut ws,
        );
        assert!(res.matched, "primary_card miss ({metric:?}): {res:?}");
        assert_eq!(res.location, Some(scene.primary_card_rect));
        assert!(res.score > 0.999);

        // Verify exact score parity against brute-force reference inside local ROI.
        let local_roi = Rect::new(
            scene.primary_card_rect.x - 24,
            scene.primary_card_rect.y - 24,
            scene.primary_card_rect.width + 48,
            scene.primary_card_rect.height + 48,
        );
        let (bx, by, bscore) =
            brute_force_best_match(&prepared.gray, scene.primary_card.gray(), local_roi, metric)
                .unwrap();
        assert_eq!(bx, scene.primary_card_rect.x);
        assert_eq!(by, scene.primary_card_rect.y);
        assert!(
            (res.score - bscore).abs() < 1e-3,
            "score drift vs brute-force: fast={} ref={bscore}",
            res.score
        );
    }

    // 2. Large 120×60 banner (exercises 1/4 pyramid).
    let banner_res = matcher.match_template_with_workspace(
        &prepared,
        &scene.large_banner,
        Rect::default(),
        &MatchOpts::default()
            .with_threshold(0.95)
            .with_edge_verify(EdgeVerify::Threshold(0.80))
            .with_scale_mode(ScaleMode::BaseOnly),
        &mut ws,
    );
    assert!(banner_res.matched);
    assert_eq!(banner_res.location, Some(scene.large_banner_rect));

    // 3. 1.1× scaled icon (lazy multi-scale fallback).
    let scaled_res = matcher.match_template_with_workspace(
        &prepared,
        &scene.scaled_icon,
        Rect::default(),
        &MatchOpts::default()
            .with_threshold(0.92)
            .with_edge_verify(EdgeVerify::Threshold(0.70)),
        &mut ws,
    );
    assert!(scaled_res.matched, "scaled_icon miss: {scaled_res:?}");
    assert!((scaled_res.scale - 1.1).abs() < 1e-3);
    assert_eq!(scaled_res.location, Some(scene.scaled_icon_rect));

    // 4. Color-key amber badge (zero-copy view path ignores same-shape magenta decoy).
    let badge_res = matcher.match_template_with_view(
        scene.frame.as_view(),
        &prepared,
        &scene.amber_badge,
        Rect::default(),
        &MatchOpts::default()
            .with_threshold(0.90)
            .with_edge_verify(EdgeVerify::Threshold(0.70))
            .with_scale_mode(ScaleMode::BaseOnly),
    );
    assert!(badge_res.matched);
    assert_eq!(badge_res.location, Some(scene.amber_badge_rect));

    // 5. `match_all` detects all 8 repeated list icons.
    let list_hits = matcher.match_all_with_workspace(
        &prepared,
        &scene.list_icon,
        Rect::default(),
        &MatchOpts::default()
            .with_threshold(0.95)
            .with_scale_mode(ScaleMode::BaseOnly),
        12,
        &mut ws,
    );
    assert_eq!(list_hits.len(), scene.list_icon_rects.len());
    for expected in &scene.list_icon_rects {
        assert!(list_hits.iter().any(|h| h.location == Some(*expected)));
    }

    // 6. Progress bar (65%) & 5×7 numeric counter ("128450").
    let bar = horizontal_bar_ratio(
        scene.frame.as_view(),
        scene.progress_bar_roi,
        PROGRESS_BAR_KEY,
    );
    assert!((bar.unwrap() - 0.65).abs() < 1e-3);

    let ocr = BitmapDigitRecognizer::default();
    assert_eq!(
        ocr.recognize_uint_gray(&prepared.gray, scene.counter_roi),
        Some(128_450)
    );

    ws.recycle_frame(prepared);
    assert!(ws.pool().integral_len() >= 1);
}

#[cfg(feature = "opencv")]
#[test]
fn opencv_oracle_parity_on_synthetic_dashboard() {
    use framelynx::VisionEngine;
    use framelynx_bench::OpenCvOracle;

    let scene = build_synthetic_dashboard(1280, 960);
    let pure = PureRustMatcher;
    let cv = OpenCvOracle::new();
    let prepared = pure.prepare_frame_with_color(scene.frame.as_view());

    for metric in [MatchMetric::Zncc, MatchMetric::CcorrNormed] {
        let opts = MatchOpts::default()
            .with_threshold(0.90)
            .with_edge_verify(EdgeVerify::Threshold(0.70))
            .with_scale_mode(ScaleMode::BaseOnly)
            .with_metric(metric);
        let r_pure = pure.match_template(&prepared, &scene.primary_card, Rect::default(), &opts);
        let r_cv = cv.match_template(&prepared, &scene.primary_card, Rect::default(), &opts);
        assert_eq!(r_pure.matched, r_cv.matched);
        assert_eq!(r_pure.location, r_cv.location);
        assert!(
            (r_pure.score - r_cv.score).abs() < 1e-3,
            "OpenCV parity drift ({metric:?}): pure={} cv={}",
            r_pure.score,
            r_cv.score
        );
    }
}
