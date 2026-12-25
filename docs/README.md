# FrameLynx Overview

**FrameLynx** (`framelynx`) is a pure-Rust, zero-C++ millisecond-class screen and UI template matching, edge verification, and visual perception engine.

It is intentionally **not** a general-purpose "pure-Rust OpenCV" clone. Instead, FrameLynx focuses relentlessly on the hot loop required by desktop automation, RPA, and AI computer-use agents:

1. **Single-pass frame preprocessing**: Convert raw `BGRA8`/`RGBA8`/`Gray8` capture views into grayscale + integral images in one memory pass.
2. **Coarse-to-fine pyramid matching**: Search `1/4 -> 1/2 -> full` pyramids with mathematically exact Cauchy-Schwarz early-exit pruning and runtime-detected AVX2 dot products.
3. **Local-ROI Canny verification**: Run Canny only on the top refined candidate patches (microseconds, never full-screen) to reject isomorphic UI decoy cards and flat backgrounds.
4. **System-1 perception & VLM gating**: Compact 64× downsampled `FrameFingerprint`, 64-bit `RegionHash64` perceptual hashes, `ChangeDetector` animation-settlement debouncing, progress-bar readers, and optional deterministic 5×7 bitmap OCR.

## Workspace Layout

```text
framelynx/
├── crates/
│   ├── framelynx/          # Publishable crate (zero third-party deps in core)
│   └── framelynx-bench/    # publish = false: Criterion benches, synthetic UI suite & optional OpenCV oracle
```

OpenCV and `libclang` are strictly isolated inside `crates/framelynx-bench` behind an opt-in `--features opencv` flag. The published `framelynx` crate has zero C/C++ build dependencies and compiles cleanly everywhere—including `docs.rs`, musl, Windows, macOS, and ARM64.

## Safety & Dependency Boundaries

- With `--no-default-features`, `framelynx` has **zero third-party dependencies** and enforces `#![forbid(unsafe_code)]` at the crate root.
- With the default `simd` feature enabled, all `unsafe` code is isolated inside `crates/framelynx/src/simd.rs`, gated behind both runtime `std::is_x86_feature_detected!("avx2")` detection and an upfront `block_bounds_valid` check.
- There is **no hidden global mutable state**: no process-wide `static Mutex` pools, no `thread_local!` scratch buffers, and no global template cache singletons.

## Where to Go Next

- [Getting started](/docs/start/) — installation, feature flags, and quick-start examples.
- [Algorithms & math](algorithms.md) — integral images, Cauchy-Schwarz pruning bounds, Canny, Lanczos3, and AVX2 kernels.
- [Zero-allocation tuning](zero-alloc.md) — `VisionWorkspace`, `SharedFramePool`, and `CannyScratch` lifecycle patterns.
- [Benchmarks & verification](benchmarks.md) — Criterion latency tables and brute-force / OpenCV parity testing.
- [Silian & computer-use integration](silian-integration.md) — using FrameLynx as a System-1 perception outpost and VLM token gate.
