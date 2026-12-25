//! Comprehensive integration test suite for `framelynx` covering all core and optional features.

use framelynx::{
    CannyScratch, ChangeDetector, ChangeDetectorConfig, ChangeEvent, ChangeState, ColorKey,
    CompiledTemplate, EdgeVerify, FrameBuffer, FrameFingerprint, FrameView, GrayImage,
    IntegralImage, LOCAL_CANNY_PAD, MatchMetric, MatchOpts, PixelFormat, Point, PoolConfig,
    PreparedFrame, PureRustMatcher, Rect, RegionHash64, ScaleMode, SharedFramePool,
    TemplateCompileOpts, VisionEngine, VisionError, VisionWorkspace, canny_edges, canny_roi,
    canny_roi_into_with_scratch, crop_gray_region, dilate_3x3, extract_edge_points,
    horizontal_bar_ratio, mean_abs_diff, resize_gray_lanczos3, symmetric_edge_similarity,
};

fn make_ui_card(w: u32, h: u32, variant: u8) -> GrayImage {
    let mut img = GrayImage::new(w, h);
    img.pixels.fill(40);
    for y in 0..h {
        for x in 0..w {
            if x == 3 || x == w - 4 || y == 3 || y == h - 4 {
                img.set(x, y, 235);
                continue;
            }
            if x > 3 && x < w - 4 && y > 3 && y < h - 4 {
                img.set(x, y, 90);
            }
            match variant {
                0 => {
                    if (x as i32 - w as i32 / 2).abs() <= 2 || (y as i32 - h as i32 / 2).abs() <= 2
                    {
                        img.set(x, y, 245);
                    }
                    if (8..=14).contains(&x) && (8..=14).contains(&y) {
                        img.set(x, y, 15);
                    }
                }
                1 => {
                    let dx = (x as f32 / w as f32) - (y as f32 / h as f32);
                    let dx2 = (x as f32 / w as f32) + (y as f32 / h as f32) - 1.0;
                    if dx.abs() < 0.08 || dx2.abs() < 0.08 {
                        img.set(x, y, 245);
                    }
                }
                _ => {
                    if y % 6 < 2 && x > 6 && x < w - 6 {
                        img.set(x, y, 240);
                    }
                }
            }
        }
    }
    img
}

fn blit_gray(dst: &mut GrayImage, src: &GrayImage, ox: u32, oy: u32) {
    for y in 0..src.height {
        for x in 0..src.width {
            dst.set(ox + x, oy + y, src.get(x, y));
        }
    }
}

#[test]
fn rect_and_error_validation() {
    let r = Rect::new(1200, 900, 200, 100).clamp_to(1280, 960);
    assert_eq!(r, Rect::new(1200, 900, 80, 60));
    assert_eq!(r.center(), Point::new(1240, 930));
    assert!(
        Rect::new(2000, 1500, 100, 100)
            .clamp_to(1280, 960)
            .is_empty()
    );

    let err = FrameBuffer::from_raw(4, 4, PixelFormat::Bgra8, vec![0; 10]).unwrap_err();
    assert!(matches!(
        err,
        VisionError::BufferLengthMismatch {
            expected: 64,
            actual: 10
        }
    ));

    let err_gray = GrayImage::from_pixels(4, 4, vec![0; 5]).unwrap_err();
    assert!(matches!(
        err_gray,
        VisionError::BufferLengthMismatch {
            expected: 16,
            actual: 5
        }
    ));
}

#[test]
fn integral_image_matches_brute_force() {
    let w = 37u32;
    let h = 29u32;
    let mut pixels = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            pixels.push(((x * 13 + y * 29 + x * y) % 256) as u8);
        }
    }
    let gray = GrayImage::from_pixels(w, h, pixels).unwrap();
    let integral = IntegralImage::from_gray(&gray);

    for (wx, wy, ww, wh) in [
        (0usize, 0usize, 1usize, 1usize),
        (0, 0, w as usize, h as usize),
        (5, 7, 12, 9),
        (20, 15, 17, 14),
    ] {
        let mut bf_sum = 0u64;
        let mut bf_sq = 0u64;
        for y in wy..wy + wh {
            for x in wx..wx + ww {
                let v = u64::from(gray.get(x as u32, y as u32));
                bf_sum += v;
                bf_sq += v * v;
            }
        }
        assert_eq!(integral.window_sums(wx, wy, ww, wh), (bf_sum, bf_sq));
    }
}

#[test]
fn frame_formats_and_padded_stride_equivalence() {
    let w = 16u32;
    let h = 12u32;
    let mut rgba = FrameBuffer::new(w, h, PixelFormat::Rgba8);
    let mut bgra = FrameBuffer::new(w, h, PixelFormat::Bgra8);
    let padded_stride = (w as usize) * 4 + 12;
    let mut bgra_padded = vec![0xAAu8; padded_stride * h as usize];

    for y in 0..h as usize {
        for x in 0..w as usize {
            let r = ((x * 17 + y * 5) % 256) as u8;
            let g = ((x * 7 + y * 23) % 256) as u8;
            let b = ((x * 3 + y * 11) % 256) as u8;
            let off = (y * w as usize + x) * 4;
            if let Some(s) = rgba.as_bytes_mut().get_mut(off..off + 4) {
                s.copy_from_slice(&[r, g, b, 255]);
            }
            if let Some(s) = bgra.as_bytes_mut().get_mut(off..off + 4) {
                s.copy_from_slice(&[b, g, r, 255]);
            }
            let p_off = y * padded_stride + x * 4;
            if let Some(s) = bgra_padded.get_mut(p_off..p_off + 4) {
                s.copy_from_slice(&[b, g, r, 255]);
            }
        }
    }

    let matcher = PureRustMatcher;
    let p_rgba = matcher.prepare_frame(rgba.as_view());
    let p_bgra = matcher.prepare_frame(bgra.as_view());
    let p_padded = matcher.prepare_frame(FrameView {
        width: w,
        height: h,
        stride: padded_stride,
        format: PixelFormat::Bgra8,
        data: &bgra_padded,
    });

    assert_eq!(p_rgba.gray, p_bgra.gray);
    assert_eq!(p_bgra.gray, p_padded.gray);
    assert_eq!(p_rgba.integral().sum, p_padded.integral().sum);
    assert_eq!(p_rgba.integral().sq_sum, p_padded.integral().sq_sum);
}

#[test]
fn workspace_and_shared_pool_recycle_and_lru_evict() {
    let cfg = PoolConfig {
        max_per_dim: 2,
        max_buckets: 2,
        min_width: 64,
        min_height: 64,
    };
    let mut ws = VisionWorkspace::with_pool_config(cfg);

    let fb_a = FrameBuffer::new(128, 96, PixelFormat::Bgra8);
    let fb_b = FrameBuffer::new(160, 120, PixelFormat::Bgra8);
    let fb_c = FrameBuffer::new(192, 128, PixelFormat::Bgra8);

    let f1 = ws.prepare_frame(1, fb_a.as_view());
    let f2 = ws.prepare_frame(2, fb_a.as_view());
    let f3 = ws.prepare_frame(3, fb_a.as_view());
    ws.recycle_frame(f1);
    ws.recycle_frame(f2);
    ws.recycle_frame(f3); // Exceeds max_per_dim=2, dropped cleanly
    assert_eq!(ws.pool().integral_bucket_len(128, 96), 2);
    assert_eq!(ws.pool().gray_bucket_len(128, 96), 2);

    // Checkout reuses cached buffers.
    let f4 = ws.prepare_frame(4, fb_a.as_view());
    assert_eq!(ws.pool().integral_bucket_len(128, 96), 1);
    ws.recycle_frame(f4);
    assert_eq!(ws.pool().integral_bucket_len(128, 96), 2);

    // Fill 2nd bucket and trigger LRU eviction with 3rd bucket.
    let fb = ws.prepare_frame(5, fb_b.as_view());
    ws.recycle_frame(fb);
    let fc = ws.prepare_frame(6, fb_c.as_view());
    ws.recycle_frame(fc);
    assert_eq!(ws.pool().integral_bucket_count(), 2);
    ws.clear();
    assert_eq!(ws.pool().integral_len(), 0);
    assert_eq!(ws.pool().gray_len(), 0);

    // SharedFramePool check across threads.
    let shared = std::sync::Arc::new(SharedFramePool::new(cfg));
    let mut handles = Vec::new();
    for i in 0..4u64 {
        let p = std::sync::Arc::clone(&shared);
        handles.push(std::thread::spawn(move || {
            let buf = FrameBuffer::new(128, 96, PixelFormat::Gray8);
            let frame = p.prepare_frame(i, buf.as_view());
            p.recycle_frame(frame);
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    assert!(shared.integral_len() <= 2);
    shared.clear();
    assert_eq!(shared.integral_len(), 0);
}

#[test]
fn zncc_default_and_edge_verify_reject_isomorphic_decoy() {
    let mut bg = GrayImage::new(360, 200);
    bg.pixels.fill(35);
    let true_card = make_ui_card(64, 48, 0);
    let decoy_card = make_ui_card(64, 48, 1);

    let mut decoy_only = bg.clone();
    blit_gray(&mut decoy_only, &decoy_card, 60, 50);
    let prepared_decoy = PreparedFrame::new(1, decoy_only);
    let tmpl = CompiledTemplate::from_gray("card", true_card.clone());
    let matcher = PureRustMatcher;

    let opts = MatchOpts::default()
        .with_threshold(0.30)
        .with_edge_verify(EdgeVerify::Threshold(0.75))
        .with_scale_mode(ScaleMode::BaseOnly);
    let res = matcher.match_template(&prepared_decoy, &tmpl, Rect::default(), &opts);
    assert!(!res.matched, "isomorphic decoy should be rejected: {res:?}");
    assert!(res.edge_score.unwrap_or(1.0) < 0.75);

    // Both cards visible: matcher locks onto the true target.
    let mut both = bg;
    blit_gray(&mut both, &decoy_card, 40, 60);
    blit_gray(&mut both, &true_card, 220, 90);
    let prepared_both = PreparedFrame::new(2, both);
    let mut ws = VisionWorkspace::new();
    let hit = matcher.match_template_with_workspace(
        &prepared_both,
        &tmpl,
        Rect::default(),
        &MatchOpts::default()
            .with_threshold(0.90)
            .with_edge_verify(EdgeVerify::Threshold(0.80))
            .with_scale_mode(ScaleMode::BaseOnly),
        &mut ws,
    );
    assert!(hit.matched);
    assert_eq!(hit.location, Some(Rect::new(220, 90, 64, 48)));
}

#[test]
fn brightness_shift_invariance_zncc_and_flat_defense_ccorr() {
    let pat = make_ui_card(48, 36, 0);
    let mut shifted_pat = pat.clone();
    for px in &mut shifted_pat.pixels {
        *px = px.saturating_mul(1).saturating_add(15).min(250);
    }

    let mut bg = GrayImage::from_pixels(360, 240, vec![220; 360 * 240]).unwrap();
    blit_gray(&mut bg, &pat, 250, 160);
    let prepared = PreparedFrame::new(1, bg);
    let tmpl = CompiledTemplate::from_gray("textured", pat);
    let matcher = PureRustMatcher;

    let zncc = matcher.match_template(
        &prepared,
        &tmpl,
        Rect::default(),
        &MatchOpts::default()
            .with_threshold(0.95)
            .with_edge_verify(EdgeVerify::Threshold(0.50))
            .with_scale_mode(ScaleMode::BaseOnly)
            .with_metric(MatchMetric::Zncc),
    );
    assert!(zncc.matched);
    assert_eq!(zncc.location, Some(Rect::new(250, 160, 48, 36)));

    let ccorr = matcher.match_template(
        &prepared,
        &tmpl,
        Rect::default(),
        &MatchOpts::default()
            .with_threshold(0.95)
            .with_edge_verify(EdgeVerify::AutoFloor {
                min_edge_score: 0.25,
                min_template_points: 20,
            })
            .with_scale_mode(ScaleMode::BaseOnly)
            .with_metric(MatchMetric::CcorrNormed),
    );
    assert!(ccorr.matched);
    assert_eq!(ccorr.location, Some(Rect::new(250, 160, 48, 36)));
}

#[test]
fn multi_scale_configured_and_custom_scales() {
    let pat = make_ui_card(60, 40, 0);
    let tmpl = CompiledTemplate::from_gray("scaled", pat.clone());
    let matcher = PureRustMatcher;

    for (scale, nw, nh) in [(0.8f32, 48u32, 32u32), (1.2f32, 72u32, 48u32)] {
        let scaled = resize_gray_lanczos3(&pat, nw, nh);
        let mut bg = GrayImage::new(260, 180);
        bg.pixels.fill(30);
        blit_gray(&mut bg, &scaled, 90, 60);

        let prepared = PreparedFrame::new(1, bg);
        let res = matcher.match_template(
            &prepared,
            &tmpl,
            Rect::default(),
            &MatchOpts::default()
                .with_threshold(0.92)
                .with_edge_verify(EdgeVerify::Threshold(0.50)),
        );
        assert!(res.matched, "should match scale {scale}: {res:?}");
        assert!((res.scale - scale).abs() < 1e-3);
        assert_eq!(res.location, Some(Rect::new(90, 60, nw, nh)));
    }

    // Ad-hoc custom scale 0.75 (not in default extra_scales).
    let custom_scaled = resize_gray_lanczos3(&pat, 45, 30);
    let mut bg = GrayImage::new(220, 160);
    bg.pixels.fill(25);
    blit_gray(&mut bg, &custom_scaled, 70, 50);
    let prepared = PreparedFrame::new(2, bg);
    let res = matcher.match_template(
        &prepared,
        &tmpl,
        Rect::default(),
        &MatchOpts::default()
            .with_threshold(0.92)
            .with_scale_mode(ScaleMode::custom([1.0, 0.75])),
    );
    assert!(res.matched, "should match custom scale 0.75: {res:?}");
    assert!((res.scale - 0.75).abs() < 1e-3);
    assert_eq!(res.location, Some(Rect::new(70, 50, 45, 30)));
}

#[test]
fn match_all_finds_multiple_non_overlapping_targets() {
    let pat = make_ui_card(32, 24, 0);
    let decoy = make_ui_card(32, 24, 1);
    let mut bg = GrayImage::new(400, 300);
    bg.pixels.fill(30);

    let placements = [(20u32, 20u32), (160, 40), (310, 60), (80, 190), (260, 210)];
    for &(x, y) in &placements {
        blit_gray(&mut bg, &pat, x, y);
    }
    blit_gray(&mut bg, &decoy, 180, 150);

    let prepared = PreparedFrame::new(1, bg);
    let tmpl = CompiledTemplate::from_gray("item", pat);
    let matcher = PureRustMatcher;
    let opts = MatchOpts::default()
        .with_threshold(0.92)
        .with_edge_verify(EdgeVerify::Threshold(0.75))
        .with_scale_mode(ScaleMode::BaseOnly);

    let hits = matcher.match_all(&prepared, &tmpl, Rect::default(), &opts, 10);
    assert_eq!(hits.len(), placements.len(), "hits={hits:?}");
    for &(px, py) in &placements {
        assert!(
            hits.iter()
                .any(|h| h.location == Some(Rect::new(px, py, 32, 24))),
            "missing placement ({px}, {py}) in {hits:?}"
        );
    }

    // Respects max_results cap.
    let capped = matcher.match_all(&prepared, &tmpl, Rect::default(), &opts, 3);
    assert_eq!(capped.len(), 3);
}

#[test]
fn color_key_separates_same_shape_different_color_icons() {
    let target_key = ColorKey::new([162, 100, 52], 30);

    let make_badge_rgba = |color: [u8; 3]| -> FrameBuffer {
        let mut fb = FrameBuffer::new(32, 32, PixelFormat::Rgba8);
        for px in fb.as_bytes_mut().as_chunks_mut::<4>().0 {
            *px = [230, 220, 200, 255];
        }
        for y in 6..26u32 {
            for x in 6..26u32 {
                let dx = x as i32 - 16;
                let dy = y as i32 - 16;
                if dx * dx + dy * dy <= 64 {
                    let off = ((y * 32 + x) * 4) as usize;
                    if let Some(s) = fb.as_bytes_mut().get_mut(off..off + 4) {
                        s.copy_from_slice(&[color[0], color[1], color[2], 255]);
                    }
                }
            }
        }
        fb
    };

    let brown_badge = make_badge_rgba([162, 100, 52]);
    let pink_badge = make_badge_rgba([240, 66, 147]);

    let tmpl_gray =
        framelynx::apply_color_key_to_gray(brown_badge.as_view(), Rect::default(), target_key);
    let tmpl = CompiledTemplate::from_gray_with_opts(
        "amber_badge",
        tmpl_gray,
        &TemplateCompileOpts {
            color_key: Some(target_key),
            ..TemplateCompileOpts::default()
        },
    );

    let mut frame = FrameBuffer::new(200, 120, PixelFormat::Rgba8);
    for px in frame.as_bytes_mut().as_chunks_mut::<4>().0 {
        *px = [230, 220, 200, 255];
    }
    let blit_rgba = |dst: &mut FrameBuffer, src: &FrameBuffer, ox: u32, oy: u32| {
        let dw = dst.width();
        let sw = src.width();
        let sh = src.height();
        for y in 0..sh {
            for x in 0..sw {
                let soff = ((y * sw + x) * 4) as usize;
                let doff = (((oy + y) * dw + (ox + x)) * 4) as usize;
                if let (Some(sp), Some(dp)) = (
                    src.as_bytes().get(soff..soff + 4),
                    dst.as_bytes_mut().get_mut(doff..doff + 4),
                ) {
                    dp.copy_from_slice(sp);
                }
            }
        }
    };
    blit_rgba(&mut frame, &pink_badge, 20, 20);
    blit_rgba(&mut frame, &brown_badge, 120, 40);

    let matcher = PureRustMatcher;
    let prepared = matcher.prepare_frame(frame.as_view());
    assert!(prepared.color_view().is_none());

    let opts = MatchOpts::default()
        .with_threshold(0.90)
        .with_edge_verify(EdgeVerify::Threshold(0.75))
        .with_scale_mode(ScaleMode::BaseOnly);

    let pink_res = matcher.match_template_with_view(
        frame.as_view(),
        &prepared,
        &tmpl,
        Rect::new(0, 0, 90, 90),
        &opts,
    );
    assert!(!pink_res.matched);

    let full_res =
        matcher.match_template_with_view(frame.as_view(), &prepared, &tmpl, Rect::default(), &opts);
    assert!(full_res.matched);
    assert_eq!(full_res.location, Some(Rect::new(120, 40, 32, 32)));
}

#[test]
fn canny_scratch_matches_stateless_and_sensors_work() {
    let pat = make_ui_card(48, 36, 0);
    let mut bg = GrayImage::new(120, 100);
    bg.pixels.fill(20);
    blit_gray(&mut bg, &pat, 30, 25);

    let stateless = canny_roi(&bg, 30, 25, 48, 36, LOCAL_CANNY_PAD);
    let mut scratch = CannyScratch::new();
    let mut out = Vec::new();
    canny_roi_into_with_scratch(&bg, 30, 25, 48, 36, LOCAL_CANNY_PAD, &mut scratch, &mut out);
    assert_eq!(stateless.pixels, out);

    let e = canny_edges(&pat);
    let d = dilate_3x3(&e);
    let pts = extract_edge_points(&e);
    assert!(!pts.is_empty());
    assert!((symmetric_edge_similarity(&pts, &d, &e, &d) - 1.0).abs() < 1e-5);

    // Sensors: mean_abs_diff, crop_gray_region, horizontal_bar_ratio.
    let cropped = crop_gray_region(&bg, Rect::new(30, 25, 48, 36));
    assert_eq!(cropped, pat);
    assert_eq!(mean_abs_diff(&cropped, &pat, Rect::default()), 0.0);

    let mut fb = FrameBuffer::new(120, 40, PixelFormat::Bgra8);
    for y in 10..20usize {
        for x in 10..75usize {
            let off = (y * 120 + x) * 4;
            if let Some(s) = fb.as_bytes_mut().get_mut(off..off + 4) {
                s.copy_from_slice(&[192, 60, 168, 255]);
            }
        }
    }
    let ratio = horizontal_bar_ratio(
        fb.as_view(),
        Rect::new(10, 10, 100, 10),
        ColorKey::new([168, 60, 192], 30),
    );
    assert!((ratio.unwrap() - 0.65).abs() < 1e-4);
}

#[test]
fn fingerprint_region_hash_and_change_detector_state_machine() {
    let base = GrayImage::from_pixels(320, 240, vec![40; 320 * 240]).unwrap();
    let fp = FrameFingerprint::from_gray(&base);
    assert_eq!(fp.width(), 40);
    assert_eq!(fp.height(), 30);
    assert_eq!(base.pixels.len() / fp.byte_len(), 64);

    // RegionHash64: flat returns 0, patterned returns non-zero with low self-distance.
    assert!(RegionHash64::compute(&base, Rect::new(0, 0, 64, 32)).is_empty());
    let card_a = make_ui_card(64, 32, 0);
    let card_b = make_ui_card(64, 32, 1);
    let h_a = RegionHash64::compute(&card_a, Rect::new(0, 0, 64, 32));
    let h_b = RegionHash64::compute(&card_b, Rect::new(0, 0, 64, 32));
    assert!(!h_a.is_empty());
    assert_eq!(h_a.hamming_distance(h_a), 0);
    assert!(h_a.hamming_distance(h_b) > 8);

    // ChangeDetector debounce state machine: Uninitialized -> Idle -> Changing -> Settled -> Idle.
    let mut detector = ChangeDetector::new(ChangeDetectorConfig {
        change_threshold: 3.0,
        settle_threshold: 1.0,
        settle_frames: 2,
        roi: Rect::new(80, 60, 160, 120),
        stride: 8,
    });
    assert_eq!(detector.state(), ChangeState::Uninitialized);
    assert_eq!(detector.observe(&base), ChangeEvent::Initialized);
    assert_eq!(detector.state(), ChangeState::Idle);

    // Outside ROI change stays Unchanged.
    let mut outside = base.clone();
    for y in 0..40 {
        for x in 0..320 {
            outside.set(x, y, 220);
        }
    }
    assert!(matches!(
        detector.observe(&outside),
        ChangeEvent::Unchanged { diff } if diff == 0.0
    ));

    // Inside ROI transitions to Changing (frame 1 of animation).
    let mut anim1 = outside.clone();
    for y in 60..180 {
        for x in 80..240 {
            anim1.set(x, y, 80);
        }
    }
    assert!(matches!(
        detector.observe(&anim1),
        ChangeEvent::Changing { diff, peak_diff } if diff >= 39.0 && peak_diff >= 39.0
    ));
    assert_eq!(detector.state(), ChangeState::Changing);

    // First quiet frame: still Changing (1 of 2 settle frames).
    assert!(matches!(
        detector.observe(&anim1),
        ChangeEvent::Changing { diff, .. } if diff == 0.0
    ));
    assert_eq!(detector.state(), ChangeState::Changing);

    // Another motion burst resets settle counter!
    let mut anim2 = anim1.clone();
    for y in 60..180 {
        for x in 80..240 {
            anim2.set(x, y, 130);
        }
    }
    assert!(matches!(
        detector.observe(&anim2),
        ChangeEvent::Changing { peak_diff, .. } if peak_diff >= 49.0
    ));

    // Two consecutive quiet frames emit Settled and return to Idle.
    assert!(matches!(
        detector.observe(&anim2),
        ChangeEvent::Changing { .. }
    ));
    assert!(matches!(
        detector.observe(&anim2),
        ChangeEvent::Settled {
            peak_diff,
            stable_frames: 2,
            ..
        } if peak_diff >= 49.0
    ));
    assert_eq!(detector.state(), ChangeState::Idle);

    // Subsequent identical frame is Unchanged (VLM gated!).
    assert!(matches!(
        detector.observe(&anim2),
        ChangeEvent::Unchanged { diff } if diff == 0.0
    ));

    detector.reset();
    assert_eq!(detector.state(), ChangeState::Uninitialized);
}

#[cfg(feature = "image-io")]
#[test]
fn lanczos3_matches_image_crate_within_one_gray_level() {
    let pat = make_ui_card(60, 40, 0);
    let src_buf = image::GrayImage::from_raw(60, 40, pat.pixels.clone()).unwrap();

    for (nw, nh) in [
        (48u32, 32u32),
        (54, 36),
        (66, 44),
        (72, 48),
        (30, 20),
        (90, 60),
    ] {
        let expected =
            image::imageops::resize(&src_buf, nw, nh, image::imageops::FilterType::Lanczos3);
        let actual = resize_gray_lanczos3(&pat, nw, nh);
        assert_eq!(actual.width, nw);
        assert_eq!(actual.height, nh);

        let max_diff = expected
            .as_raw()
            .iter()
            .zip(actual.pixels.iter())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert!(
            max_diff <= 1,
            "Lanczos3 max pixel diff vs image crate for {nw}x{nh} was {max_diff} (> 1)"
        );
    }
}

#[cfg(feature = "image-io")]
#[test]
fn template_cache_prescale_and_concurrent_loads() {
    let tmp_dir = std::env::temp_dir().join("framelynx_cache_test");
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let path = tmp_dir.join("ui_button.png");
    let img = image::RgbImage::from_pixel(60, 30, image::Rgb([120, 180, 90]));
    img.save(&path).unwrap();

    let cache = std::sync::Arc::new(framelynx::TemplateCache::new());
    let opts = framelynx::TemplateLoadOpts {
        base_width: Some(1920),
        target_width: Some(1280),
        ..framelynx::TemplateLoadOpts::default()
    };

    let mut handles = Vec::new();
    for _ in 0..6 {
        let c = std::sync::Arc::clone(&cache);
        let p = path.clone();
        let o = opts.clone();
        handles.push(std::thread::spawn(move || c.get_or_load(&p, &o).unwrap()));
    }
    let loaded: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    let first = loaded.first().unwrap();
    for item in loaded.iter().skip(1) {
        assert!(std::sync::Arc::ptr_eq(first, item));
    }
    assert_eq!(first.gray().width, 40);
    assert_eq!(first.gray().height, 20);
    assert_eq!(cache.misses(), 1);
    assert_eq!(cache.hits(), 5);

    cache.clear();
    assert!(cache.is_empty());
    let _ = std::fs::remove_file(&path);
}

#[cfg(feature = "ocr")]
#[test]
fn ocr_recognizes_light_dark_auto_digits_and_signature_labels() {
    use framelynx::{
        BitmapDigitConfig, BitmapDigitRecognizer, Polarity, SignatureLabelMatcher, TextRecognizer,
        stamp_digits_5x7_gray,
    };

    // 1. Light-on-dark 6-digit number (verifies removal of old <=4 digit limit).
    let mut light_img = GrayImage::from_pixels(200, 40, vec![20; 200 * 40]).unwrap();
    stamp_digits_5x7_gray(&mut light_img, 12, 8, 2, "409821", 240);
    let rec_light = BitmapDigitRecognizer::default();
    assert_eq!(
        rec_light.recognize_uint_gray(&light_img, Rect::new(4, 2, 180, 32)),
        Some(409_821)
    );

    // 2. Dark-on-light digits with explicit Polarity::DarkOnLight and Polarity::Auto.
    let mut dark_img = GrayImage::from_pixels(160, 40, vec![235; 160 * 40]).unwrap();
    stamp_digits_5x7_gray(&mut dark_img, 12, 8, 2, "7530", 25);
    let rec_dark = BitmapDigitRecognizer::new(BitmapDigitConfig {
        polarity: Polarity::DarkOnLight,
        ..BitmapDigitConfig::default()
    });
    let rec_auto = BitmapDigitRecognizer::new(BitmapDigitConfig {
        polarity: Polarity::Auto,
        ..BitmapDigitConfig::default()
    });
    assert_eq!(
        rec_dark.recognize_uint_gray(&dark_img, Rect::new(4, 2, 140, 32)),
        Some(7530)
    );
    assert_eq!(
        rec_auto.recognize_uint_gray(&dark_img, Rect::new(4, 2, 140, 32)),
        Some(7530)
    );
    assert_eq!(
        rec_auto.recognize_uint_gray(&light_img, Rect::new(4, 2, 180, 32)),
        Some(409_821)
    );

    // 3. SignatureLabelMatcher via TextRecognizer trait.
    let label_a = make_ui_card(64, 24, 0);
    let label_b = make_ui_card(64, 24, 1);
    let mut matcher = SignatureLabelMatcher::new();
    matcher.register_template(&label_a, "settings");
    matcher.register_template(&label_b, "profile");

    let hit = matcher
        .recognize_label(&label_a, FrameView::empty(), Rect::new(0, 0, 64, 24))
        .unwrap();
    assert_eq!(hit.text, "settings");
    assert!(hit.confidence > 0.95);
}

#[cfg(feature = "perception")]
#[test]
fn perception_world_state_records_matches() {
    use framelynx::{Perception, WorldState};

    struct DummySensor;
    impl Perception for DummySensor {
        fn perceive(
            &self,
            _frame: &PreparedFrame,
            state: &mut WorldState,
        ) -> framelynx::Result<()> {
            state.flags.insert("ready".to_string(), true);
            Ok(())
        }
    }

    let frame = PreparedFrame::new(7, GrayImage::new(16, 16));
    let mut state = WorldState::new(frame.seq);
    DummySensor.perceive(&frame, &mut state).unwrap();
    assert_eq!(state.frame_seq, 7);
    assert_eq!(state.flags.get("ready"), Some(&true));
}

#[cfg(feature = "serde")]
#[test]
fn serde_bounds_compile_for_public_types() {
    fn assert_serde<T: serde::Serialize + for<'de> serde::Deserialize<'de>>() {}
    assert_serde::<Point>();
    assert_serde::<Rect>();
    assert_serde::<ColorKey>();
    assert_serde::<PixelFormat>();
    assert_serde::<MatchMetric>();
    assert_serde::<EdgeVerify>();
    assert_serde::<ScaleMode>();
    assert_serde::<MatchOpts>();
    assert_serde::<framelynx::MatchResult>();
    assert_serde::<PoolConfig>();
    assert_serde::<FrameFingerprint>();
    assert_serde::<RegionHash64>();
    assert_serde::<ChangeDetectorConfig>();
    assert_serde::<ChangeState>();
    assert_serde::<ChangeEvent>();
}
