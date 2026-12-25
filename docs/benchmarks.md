# Benchmarks & Verification

All performance measurements and numerical parity checks live in `crates/framelynx-bench` (`publish = false`) using programmatic synthetic desktop UI scenes so anyone can reproduce them without proprietary screenshots or external assets.

## Hardware & Build Environment

- **CPU**: Intel Core Ultra 9 285H (single-threaded execution, AVX2 detected at runtime)
- **OS**: Linux x86_64
- **Toolchain**: Rust 1.100.0 (`--release`, `lto = "thin"`, `codegen-units = 1`)
- **Harness**: Criterion 0.5 (`cargo bench -p framelynx-bench --bench vision_bench`)

## Synthetic UI Dashboard Results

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
| `ChangeDetector::observe` (VLM debounce gate) | `1280×960` | **18.7 µs** |

## Numerical Parity Guardrails

Every CI run executes:

1. **Zero-dependency core audit**: `cargo tree -p framelynx --no-default-features` must print exactly one node (`framelynx` itself) and compile under `#![forbid(unsafe_code)]`.
2. **AVX2 vs Scalar differential tests**: `dot_block_u8_u8` and `dot_block_u8_i16` must be **bit-exact** (`diff == 0`) across odd widths (`1, 7, 15, 16, 17, 31, 32, 33, 65, 160`) and batch flush boundaries (`> 3,500` and `> 32,768` SIMD elements); `dot_block_u8_f32` must stay within `< 1e-6` L1-normalized forward error.
3. **Pure-Rust Lanczos3 vs `image` crate parity**: `resize_gray_lanczos3` is verified against `image::imageops::resize(..., FilterType::Lanczos3)` across 6 scale ratios (`0.5×` to `1.5×`) with max per-pixel error `<= 1`.
4. **Brute-force `f64` reference oracle**: `crates/framelynx-bench/tests/parity.rs` compares pyramid + Cauchy-Schwarz matches against an unpruned `f64` brute-force scan (`0 px` offset, score drift `< 1e-3`).
5. **Optional OpenCV C++ oracle**: On machines with OpenCV 4 and `libclang` installed, run:

```bash
cargo test -p framelynx-bench --features opencv
```
