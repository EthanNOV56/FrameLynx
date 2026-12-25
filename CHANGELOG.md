# Changelog

All notable changes to **FrameLynx** (`framelynx`) are documented in this file.

## [0.1.0] - 2026-12-25

### Added

- **Zero-dependency pure-safe core (`--no-default-features`)**:
  - Core geometry & buffers (`Point`, `Rect`, `ColorKey`, `PixelFormat`, `FrameView`, `FrameBuffer`, `GrayImage`, `VisionError`).
  - Single-pass `BGRA/RGBA/Gray8 -> GrayImage + IntegralImage` (`u32` sum + `u64` sq_sum) with lazy 1/2 and 1/4 pyramids.
  - Explicit caller-owned memory contexts: lock-free single-thread `VisionWorkspace`, thread-safe `SharedFramePool`, and reusable `CannyScratch` (zero hidden global pools or TLS).
  - Pure-Rust separable Lanczos3 grayscale resampler (`resize_gray_lanczos3`) matching `image::imageops::FilterType::Lanczos3` within `<= 1` gray level.
  - Coarse-to-fine `PureRustMatcher` with `MatchMetric::Zncc` (default) and `MatchMetric::CcorrNormed`, Cauchy-Schwarz early-exit pruning, explicit `EdgeVerify` (`Off` / `AutoFloor` / `Threshold`), lock-free custom `ScaleMode`, and Top-N NMS `match_all`.
  - Local-ROI Canny edge detection (`Gaussian 7×7 σ=1.4` + `Sobel 3×3` + L2 + 4-dir NMS + hysteresis + separable 3×3 dilation), color-key filtering, and visual sensors (`mean_abs_diff`, `crop_gray_region`, `horizontal_bar_ratio`).
  - `FrameFingerprint` (64× downsampled zero-alloc frame diffing), `RegionHash64` (8×8 aHash), and `ChangeDetector` (`Idle -> Changing -> Settled` VLM gating state machine).
- **Optional Cargo features**:
  - `simd` (default): runtime-detected x86/x86_64 AVX2 block dot-product kernels isolated in `simd.rs` with strict bounds guards.
  - `image-io` (default): disk template loading (`from_file`, `from_dynamic_image`) and non-global `TemplateCache`.
  - `serde`: `Serialize` / `Deserialize` derives on public config, geometry, and result types.
  - `perception`: `WorldState` and `Perception` orchestration trait.
  - `ocr`: `TextRecognizer`, `BitmapDigitRecognizer` (light/dark/auto polarity, configurable max digits & font), `SignatureLabelMatcher`, and `stamp_digits_5x7_gray`.
- **Verification & Benchmarks (`crates/framelynx-bench`, `publish = false`)**:
  - Programmatic synthetic UI dashboard generator, brute-force `f64` numerical parity tests, Criterion benchmarks, and optional `--features opencv` C++ oracle.
