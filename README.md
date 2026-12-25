# <picture><source media="(prefers-color-scheme: dark)" srcset="brand/logo-dark.svg"><img src="brand/logo.svg" width="316" alt="FrameLynx"></picture>

**Frames in. Coordinates out.**

FrameLynx locates UI elements on screen in milliseconds using template matching and edge verification. It runs entirely in Rust with no C++ dependencies.

[![Crates.io](https://img.shields.io/crates/v/framelynx.svg)](https://crates.io/crates/framelynx)
[![Docs.rs](https://docs.rs/framelynx/badge.svg)](https://docs.rs/framelynx)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![MSRV](https://img.shields.io/badge/MSRV-1.88-orange.svg)](#install)

[Documentation](https://framelynx.ethannov56.dev) · [API Reference](https://docs.rs/framelynx) · [Changelog](CHANGELOG.md)

---

FrameLynx is built for desktop automation, RPA, and AI computer-use agents that need deterministic, sub-millisecond to few-millisecond visual perception without dragging OpenCV, CMake, or `libclang` into their build pipeline.

### Why FrameLynx?

- **Zero third-party dependencies in core**: `--no-default-features` compiles with **zero external crates** and enforces `#![forbid(unsafe_code)]`.
- **No hidden global state**: No process-wide `static Mutex` pools or `thread_local!` caches. Choose stateless calls, lock-free single-thread [`VisionWorkspace`], or explicit `Arc<SharedFramePool>` sharing.
- **Fast & numerically strict**: Single-pass BGRA/RGBA -> Gray + Integral Image, lazy 1/4 -> 1/2 -> full pyramids, mathematically exact Cauchy-Schwarz early-exit pruning, and runtime-detected x86/x86_64 AVX2 block dot products isolated in a single module.
- **Built for UI & Computer-Use**: Illumination-invariant `ZNCC` (default) + fast integer `CcorrNormed`, explicit local-ROI Canny `EdgeVerify` to reject isomorphic decoy cards, `ColorKey` filtering for same-shape different-color icons, Top-N NMS `match_all`, pure-Rust Lanczos3 multi-scale matching, and `FrameFingerprint` + `ChangeDetector` VLM gating.

---

## Install

```toml
[dependencies]
framelynx = "0.1"
```

Minimum Supported Rust Version (MSRV): **Rust 1.88** (Edition 2024).

### Cargo Features

| Feature | Default | External Deps | Description |
| :--- | :---: | :--- | :--- |
| *(core / `--no-default-features`)* | — | **None (0 crates)** | Full geometry, frame preparation, integral images, Lanczos3 resizer, pyramid matcher, local Canny, color-key, sensors, `FrameFingerprint`, `RegionHash64`, `ChangeDetector` (`#![forbid(unsafe_code)]`) |
| `simd` | Yes | None (`std::arch`) | Runtime-detected x86/x86_64 AVX2 dot-product kernels isolated in `simd.rs` with bounds guards |
| `image-io` | Yes | `image` (`png`/`jpeg`/`bmp`) | `CompiledTemplate::from_file`, `from_dynamic_image`, `apply_color_key_dynamic`, and `TemplateCache` |
| `serde` | No | `serde` (`derive`) | `Serialize` / `Deserialize` derives on public geometry, config, and result types |
| `perception` | No | None | High-level `WorldState` and `Perception` orchestration trait |
| `ocr` | No | None | `TextRecognizer`, configurable 5×7 `BitmapDigitRecognizer` (light/dark/auto polarity), `SignatureLabelMatcher`, and `stamp_digits_5x7_gray` |

---

## Quick Start

### 1. Zero-Allocation Frame Loop with `VisionWorkspace`

```rust
use framelynx::{
    CompiledTemplate, EdgeVerify, FrameBuffer, MatchOpts, PixelFormat,
    PureRustMatcher, Rect, VisionWorkspace,
};

let mut ws = VisionWorkspace::new();
let matcher = PureRustMatcher;

// Load or compile your template once (lock-free lazy multi-scale variants).
let tmpl = CompiledTemplate::from_gray("confirm_btn", /* GrayImage */ framelynx::GrayImage::new(48, 32));
let opts = MatchOpts::default()
    .with_threshold(0.90)
    .with_edge_verify(EdgeVerify::Threshold(0.75));

// Per-frame loop: prepare once, query many ROIs, then recycle buffers back into `ws`.
let raw = FrameBuffer::new(1280, 960, PixelFormat::Bgra8);
let prepared = ws.prepare_frame(1, raw.as_view());

let hit = matcher.match_template_with_workspace(
    &prepared,
    &tmpl,
    Rect::new(400, 300, 480, 360),
    &opts,
    &mut ws,
);
if let Some(center) = hit.center() {
    // Dispatch click at (center.x, center.y)
    let _ = center;
}

// Find all non-overlapping matches (e.g. list items or icons) with Top-N NMS.
let all_hits = matcher.match_all_with_workspace(&prepared, &tmpl, Rect::default(), &opts, 10, &mut ws);
let _ = all_hits;

ws.recycle_frame(prepared);
```

### 2. VLM / Computer-Use Gating with `ChangeDetector`

Skip redundant screenshots and wait for UI animations to settle before invoking a multimodal LLM:

```rust
use framelynx::{ChangeDetector, ChangeDetectorConfig, ChangeEvent, GrayImage, Rect};

let mut gate = ChangeDetector::new(ChangeDetectorConfig {
    change_threshold: 2.5,
    settle_threshold: 0.8,
    settle_frames: 2,
    roi: Rect::default(),
    stride: 8, // 64x memory reduction (1280x960 -> 19.2 KB)
});

let frame = GrayImage::new(1280, 960);
match gate.observe(&frame) {
    ChangeEvent::Settled { peak_diff, stable_frames, .. } => {
        // Screen changed and stayed quiet for `stable_frames` frames -> trigger VLM!
        let _ = (peak_diff, stable_frames);
    }
    ChangeEvent::Unchanged { .. } | ChangeEvent::Changing { .. } | ChangeEvent::Initialized => {}
}
```

---

## Benchmarks

Measured with Criterion on a single thread of an **Intel Core Ultra 9 285H** (Linux, Rust 1.100, `--release`, default `simd` enabled) over programmatic synthetic desktop dashboards (`crates/framelynx-bench`):

| Operation | Resolution / ROI | Median Time |
| :--- | :--- | :---: |
| `prepare_frame` (BGRA -> Gray + Integral, recycled workspace) | `1280×960` | **1.19 ms** |
| `prepare_frame` (BGRA -> Gray + Integral, recycled workspace) | `1920×1080` | **2.30 ms** |
| `match_template` (64×48 card, `CcorrNormed` + local Canny) | `240×160` ROI | **237 µs** |
| `match_template` (64×48 card, `Zncc` + local Canny) | `240×160` ROI | **309 µs** |
| `match_template` (64×48 card, `CcorrNormed` + local Canny) | Full `1280×960` | **5.00 ms** |
| `match_template` (64×48 card, `Zncc` + local Canny) | Full `1280×960` | **7.88 ms** |
| `match_template` (120×60 banner, 1/4 pyramid + local Canny) | Full `1280×960` | **4.60 ms** |
| `match_all` (8 repeated 32×24 list icons, `CcorrNormed`) | Full `1280×960` | **4.05 ms** |
| `canny_roi_into_with_scratch` (64×48 local patch, 0 heap allocs) | `64×48` + 4px pad | **18.5 µs** |
| `FrameFingerprint::diff_and_update` (8×8 grid, 0 heap allocs) | `1280×960` | **18.8 µs** |
| `ChangeDetector::observe` (debounce state machine) | `1280×960` | **18.7 µs** |

Reproduce locally:

```bash
cargo bench -p framelynx-bench --bench vision_bench
```

To run optional OpenCV C++ numerical parity tests (isolated inside `crates/framelynx-bench`, never part of the published `framelynx` crate):

```bash
cargo test -p framelynx-bench --features opencv
```

---

## Documentation

- [Overview & Architecture](docs/README.md)
- [Algorithms & Math](docs/algorithms.md)
- [Zero-Allocation Tuning Guide](docs/zero-alloc.md)
- [Benchmarks & Verification](docs/benchmarks.md)
- [Silian & Computer-Use Integration](docs/silian-integration.md)
- [Changelog](CHANGELOG.md)

## License

Dual-licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.
