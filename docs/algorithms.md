# Algorithms & Math

This page documents the exact numerical formulations used in FrameLynx.

## 1. Single-Pass Grayscale & Integral Images

Desktop capture APIs typically deliver 32-bit `BGRA8` (Win32 `BitBlt`/DXGI, macOS CoreGraphics) or `RGBA8` frames. `PreparedFrame::from_view` fuses luma conversion and prefix-sum construction into a single sequential memory pass:

$$
Y = \lfloor (77 R + 150 G + 29 B) / 256 \rfloor
$$

Simultaneously it constructs `(width + 1) × (height + 1)` prefix tables $S(x, y)$ (`u32`, halving memory footprint compared to `u64` while supporting frames up to `4096 × 4096`) and $Q(x, y)$ (`u64` sum of squares). Any rectangular window $[x, x+w) \times [y, y+h)$ then yields its exact pixel sum $\sum I$, energy $\sum I^2$, mean $\mu_I$, and zero-mean variance energy $\sum (I - \mu_I)^2$ in $O(1)$ time with 4 table lookups.

## 2. Similarity Metrics: `Zncc` vs `CcorrNormed`

FrameLynx supports two normalized correlation metrics—and strictly enforces **metric consistency** between coarse pyramid scanning and full-resolution refinement so coarse pruning never discards a high-scoring candidate.

### Zero-Mean Normalized Cross-Correlation (`MatchMetric::Zncc`, default)

$$
\mathrm{ZNCC}(I, T) = \frac{\sum (I_i - \mu_I)(T_i - \mu_T)}{\sqrt{\sum (I_i - \mu_I)^2 \cdot \sum (T_i - \mu_T)^2}} \in [-1, 1]
$$

`Zncc` is invariant to affine brightness and contrast shifts ($I' = a I + b, a > 0$) and naturally returns `0.0` on flat regions. Coarse pyramid stages quantize $(T_i - \mu_T)$ into fixed-point `i16` (`scale = 64.0`) for fast integer SIMD dot products, while exact refinement uses `f32` dot products accumulated in `f64`.

### Normalized Cross-Correlation (`MatchMetric::CcorrNormed`)

$$
\mathrm{CCORR\_NORMED}(I, T) = \frac{\sum I_i T_i}{\sqrt{\sum I_i^2 \cdot \sum T_i^2}} \in [0, 1]
$$

`CcorrNormed` executes exact integer `u8 × u8 -> u64` dot products (zero quantization error). Because raw `CCORR` can score bright flat backgrounds artificially high, FrameLynx performs an $O(1)$ integral-image variance check on every candidate window to skip degenerate flat patches before running any dot product.

## 3. Pyramid Coarse-to-Fine & Cauchy-Schwarz Pruning

For medium and large templates, FrameLynx lazily builds `1/2` (2×2 box average) and `1/4` pyramids per `PreparedFrame`:

1. **Coarse scan** (`1/4 -> 1/2` for templates $\ge 96 \times 44$, `1/2` for $\ge 24 \times 20$, or direct full-resolution scan for small templates/ROIs) maintains a stack-allocated non-maximum suppression `TopK<16>` container (zero heap allocation).
2. **Two-stage Cauchy-Schwarz upper-bound pruning**: Split the pyramid template horizontally into top rows $T_{\text{top}}$ (first $1/3$ of rows) and bottom rows $T_{\text{bot}}$. Once the `TopK` heap is full with minimum score $\tau$, compute the top-part correlation first. By Cauchy-Schwarz:

$$
\langle I_{\text{bot}}, T_{\text{bot}} \rangle \le \| I_{\text{bot}} \|_2 \cdot \| T_{\text{bot}} \|_2
$$

where $\|I_{\text{bot}}\|_2$ is obtained in $O(1)$ from the integral image and $\|T_{\text{bot}}\|_2$ is precompiled. If the top partial sum plus this strict mathematical upper bound cannot exceed $\tau$ (with a conservative safety margin), the remaining $2/3$ of the dot product is skipped with **zero false rejections**.

3. **Exact refinement**: Each coarse peak is refined in a $\pm 2\text{px}$ full-resolution neighborhood (up to 25 points) using exact unpruned scoring.

## 4. Local-ROI Canny Edge Verification (`EdgeVerify`)

Isomorphic UI cards (identical borders and backgrounds, different internal icons or text) often produce high grayscale correlation scores. Running full-frame Canny every tick is expensive; instead, FrameLynx compiles each template's Canny edge coordinates once and runs local-ROI Canny **only on the top refined candidates** (padded by `4px` with `BORDER_REPLICATE` to avoid crop artifacts):

- Separable 7×7 Gaussian blur ($\sigma = 1.4$)
- 3×3 Sobel gradients with L2 magnitude
- 4-direction non-maximum suppression
- Double-threshold hysteresis (`50.0`, `100.0`)
- Under `Zncc`: symmetric dilated F1/Dice similarity with 3×3 max dilation ($\pm 1\text{px}$ spatial tolerance)
- Under `CcorrNormed`: exact binary edge `TM_CCORR_NORMED` (no dilation, strictly separating thin glyph strokes)

On a `64×48` candidate patch with a warmed `CannyScratch`, local Canny executes in **~18.5 µs** with zero heap allocations.

## 5. Pure-Rust Separable Lanczos3 Resampling

Multi-scale variants (`ScaleMode::Configured` and `ScaleMode::Custom`) use an internal zero-dependency separable Lanczos3 filter (`resize_gray_lanczos3`) with support $a = 3$:

$$
L_3(x) = \begin{cases} 1 & x = 0 \\ \mathrm{sinc}(x)\,\mathrm{sinc}(x / 3) & 0 < |x| < 3 \\ 0 & |x| \ge 3 \end{cases}
$$

The vertical pass retains unclamped `f32` intermediates before the horizontal pass clamps and rounds to `u8`, matching `image::imageops::resize(..., FilterType::Lanczos3)` within `<= 1` gray level per pixel while requiring zero external crates.

## 6. Isolated AVX2 Block Kernels (`simd` Feature)

On `x86` / `x86_64`, the `simd` feature accelerates `u8×u8`, `u8×i16`, and `u8×f32` 2D strided block dot products using `_mm256_madd_epi16` and cross-row `__m256i` accumulators (batch-reduced well below `i32::MAX` overflow bounds). Every unsafe entry point is guarded by runtime `is_x86_feature_detected!("avx2")` and `block_bounds_valid`, and compiled out completely when `simd` is disabled.
