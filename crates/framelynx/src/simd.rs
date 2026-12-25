//! Runtime-detected x86/x86_64 AVX2 block dot-product kernels.
//!
//! This module is the **only** file in `framelynx` permitted to contain `unsafe` code, and it is
//! compiled out completely when the `simd` feature is disabled (`#![forbid(unsafe_code)]`).
//!
//! Every unsafe AVX2 entry point is preceded by `block_bounds_valid` and a runtime
//! `std::is_x86_feature_detected!("avx2")` check.

/// Verifies that every pixel read in `[x..x+tw, y..y+th]` and `tmpl[0..tw*th]` is strictly in bounds.
#[cfg(any(target_arch = "x86", target_arch = "x86_64", test))]
#[inline(always)]
pub(crate) fn block_bounds_valid(
    pixels_len: usize,
    tmpl_len: usize,
    img_w: usize,
    x: usize,
    y: usize,
    tw: usize,
    th: usize,
) -> bool {
    if tw == 0 || th == 0 {
        return false;
    }
    let Some(last_row) = y.checked_add(th - 1) else {
        return false;
    };
    let Some(img_end) = last_row
        .checked_mul(img_w)
        .and_then(|o| o.checked_add(x))
        .and_then(|o| o.checked_add(tw))
    else {
        return false;
    };
    let Some(tmpl_need) = th.checked_mul(tw) else {
        return false;
    };
    img_end <= pixels_len && tmpl_need <= tmpl_len
}

/// Returns `true` if the current CPU supports AVX2 instructions (cached by `std`).
#[inline(always)]
pub(crate) fn has_avx2() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

/// Dispatches `u8 × u8 -> u64` block dot product to AVX2 when available and bounds-checked.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "Hot-path 2D strided dot product keeps coordinates flat in registers."
)]
pub(crate) fn dot_block_u8_u8(
    pixels: &[u8],
    img_w: usize,
    x: usize,
    y: usize,
    tw: usize,
    th: usize,
    tmpl_u8: &[u8],
    use_avx2: bool,
) -> Option<u64> {
    if !use_avx2 {
        return None;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if !block_bounds_valid(pixels.len(), tmpl_u8.len(), img_w, x, y, tw, th) {
            return Some(0);
        }
        #[allow(
            unsafe_code,
            reason = "Caller checked `has_avx2()` and `block_bounds_valid` guarantees in-bounds access."
        )]
        // SAFETY: `use_avx2` is obtained from `std::is_x86_feature_detected!("avx2")` and
        // `block_bounds_valid` verified that all reads lie strictly within `pixels` and `tmpl_u8`.
        Some(unsafe { dot_block_u8_u8_avx2(pixels, img_w, x, y, tw, th, tmpl_u8) })
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        let _ = (pixels, img_w, x, y, tw, th, tmpl_u8);
        None
    }
}

/// Dispatches `u8 × i16 -> i64` block dot product to AVX2 when available and bounds-checked.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "Hot-path 2D strided dot product keeps coordinates flat in registers."
)]
pub(crate) fn dot_block_u8_i16(
    pixels: &[u8],
    img_w: usize,
    x: usize,
    y: usize,
    tw: usize,
    th: usize,
    tmpl_i16: &[i16],
    use_avx2: bool,
) -> Option<i64> {
    if !use_avx2 {
        return None;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if !block_bounds_valid(pixels.len(), tmpl_i16.len(), img_w, x, y, tw, th) {
            return Some(0);
        }
        #[allow(
            unsafe_code,
            reason = "Caller checked `has_avx2()` and `block_bounds_valid` guarantees in-bounds access."
        )]
        // SAFETY: `use_avx2` is obtained from `std::is_x86_feature_detected!("avx2")` and
        // `block_bounds_valid` verified that all reads lie strictly within `pixels` and `tmpl_i16`.
        Some(unsafe { dot_block_u8_i16_avx2(pixels, img_w, x, y, tw, th, tmpl_i16) })
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        let _ = (pixels, img_w, x, y, tw, th, tmpl_i16);
        None
    }
}

/// Dispatches `u8 × f32 -> f64` block dot product to AVX2 when available and bounds-checked.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "Hot-path 2D strided dot product keeps coordinates flat in registers."
)]
pub(crate) fn dot_block_u8_f32(
    pixels: &[u8],
    img_w: usize,
    x: usize,
    y: usize,
    tw: usize,
    th: usize,
    tmpl_f32: &[f32],
    use_avx2: bool,
) -> Option<f64> {
    if !use_avx2 {
        return None;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if !block_bounds_valid(pixels.len(), tmpl_f32.len(), img_w, x, y, tw, th) {
            return Some(0.0);
        }
        #[allow(
            unsafe_code,
            reason = "Caller checked `has_avx2()` and `block_bounds_valid` guarantees in-bounds access."
        )]
        // SAFETY: `use_avx2` is obtained from `std::is_x86_feature_detected!("avx2")` and
        // `block_bounds_valid` verified that all reads lie strictly within `pixels` and `tmpl_f32`.
        Some(unsafe { dot_block_u8_f32_avx2(pixels, img_w, x, y, tw, th, tmpl_f32) })
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        let _ = (pixels, img_w, x, y, tw, th, tmpl_f32);
        None
    }
}

/// AVX2 exact `u8 × u8 -> u64` block dot product with cross-row `__m256i` accumulation.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(
    unsafe_code,
    clippy::multiple_unsafe_ops_per_block,
    reason = "Tight AVX2 inner loop performs bounds-checked unaligned vector loads and pointer arithmetic."
)]
unsafe fn dot_block_u8_u8_avx2(
    pixels: &[u8],
    img_w: usize,
    x: usize,
    y: usize,
    tw: usize,
    th: usize,
    tmpl: &[u8],
) -> u64 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    // Each i32 lane accumulates 2 u8×u8 products (max 130,050). Reducing every 32,768 SIMD pixels
    // (<= 2,048 madd iterations) bounds each lane below 2.7e8 << i32::MAX.
    let mut total = 0u64;
    let img_base = pixels.as_ptr();
    let tmpl_base = tmpl.as_ptr();
    let simd_cols = tw & !15;
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let mut batch_simd_elems = 0usize;
    let mut tail_sum = 0u64;

    // SAFETY: Caller verified `block_bounds_valid`, so for every `0 <= row < th` and `0 <= col < tw`,
    // `(y + row) * img_w + x + col < pixels.len()` and `row * tw + col < tmpl.len()`. All loads and
    // stores are unaligned (`_mm_loadu_si128`, `_mm256_storeu_si256`) and AVX2 is enabled via `target_feature`.
    unsafe {
        for row in 0..th {
            let img_ptr = img_base.add((y + row) * img_w + x);
            let tmpl_ptr = tmpl_base.add(row * tw);
            let mut col = 0usize;

            while col + 32 <= tw {
                let raw_i0 = _mm_loadu_si128(img_ptr.add(col).cast::<__m128i>());
                let i16_0 = _mm256_cvtepu8_epi16(raw_i0);
                let raw_t0 = _mm_loadu_si128(tmpl_ptr.add(col).cast::<__m128i>());
                let t16_0 = _mm256_cvtepu8_epi16(raw_t0);
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(i16_0, t16_0));

                let raw_i1 = _mm_loadu_si128(img_ptr.add(col + 16).cast::<__m128i>());
                let i16_1 = _mm256_cvtepu8_epi16(raw_i1);
                let raw_t1 = _mm_loadu_si128(tmpl_ptr.add(col + 16).cast::<__m128i>());
                let t16_1 = _mm256_cvtepu8_epi16(raw_t1);
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(i16_1, t16_1));

                col += 32;
            }
            if col + 16 <= tw {
                let raw_i0 = _mm_loadu_si128(img_ptr.add(col).cast::<__m128i>());
                let i16_0 = _mm256_cvtepu8_epi16(raw_i0);
                let raw_t0 = _mm_loadu_si128(tmpl_ptr.add(col).cast::<__m128i>());
                let t16_0 = _mm256_cvtepu8_epi16(raw_t0);
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(i16_0, t16_0));
                col += 16;
            }

            while col < tw {
                let iv = u64::from(*img_ptr.add(col));
                let tv = u64::from(*tmpl_ptr.add(col));
                tail_sum += iv * tv;
                col += 1;
            }

            batch_simd_elems += simd_cols;
            if batch_simd_elems >= 32_768 {
                let sum_vec = _mm256_add_epi32(acc0, acc1);
                let mut lanes = [0i32; 8];
                _mm256_storeu_si256(lanes.as_mut_ptr().cast::<__m256i>(), sum_vec);
                for v in lanes {
                    total += v as u64;
                }
                acc0 = _mm256_setzero_si256();
                acc1 = _mm256_setzero_si256();
                batch_simd_elems = 0;
            }
        }

        if batch_simd_elems > 0 {
            let sum_vec = _mm256_add_epi32(acc0, acc1);
            let mut lanes = [0i32; 8];
            _mm256_storeu_si256(lanes.as_mut_ptr().cast::<__m256i>(), sum_vec);
            for v in lanes {
                total += v as u64;
            }
        }
    }

    total + tail_sum
}

/// AVX2 `u8 × i16 -> i64` block dot product with cross-row `__m256i` accumulation.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(
    unsafe_code,
    clippy::multiple_unsafe_ops_per_block,
    reason = "Tight AVX2 inner loop performs bounds-checked unaligned vector loads and pointer arithmetic."
)]
unsafe fn dot_block_u8_i16_avx2(
    pixels: &[u8],
    img_w: usize,
    x: usize,
    y: usize,
    tw: usize,
    th: usize,
    tmpl: &[i16],
) -> i64 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    // Each i32 lane accumulates 2 products bounded by 2 * 255 * 16,320 = 8.32e6.
    // Flushing at 3,500 SIMD pixels keeps every lane safely below i32::MAX.
    let mut total = 0i64;
    let img_base = pixels.as_ptr();
    let tmpl_base = tmpl.as_ptr();
    let simd_cols = tw & !15;
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let mut batch_simd_elems = 0usize;
    let mut tail_sum = 0i64;

    // SAFETY: Caller verified `block_bounds_valid`, so all pointer offsets lie strictly in bounds.
    // All loads and stores are unaligned and AVX2 is enabled via `target_feature`.
    unsafe {
        for row in 0..th {
            let img_ptr = img_base.add((y + row) * img_w + x);
            let tmpl_ptr = tmpl_base.add(row * tw);
            let mut col = 0usize;

            while col + 32 <= tw {
                let raw0 = _mm_loadu_si128(img_ptr.add(col).cast::<__m128i>());
                let i16_0 = _mm256_cvtepu8_epi16(raw0);
                let t16_0 = _mm256_loadu_si256(tmpl_ptr.add(col).cast::<__m256i>());
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(i16_0, t16_0));

                let raw1 = _mm_loadu_si128(img_ptr.add(col + 16).cast::<__m128i>());
                let i16_1 = _mm256_cvtepu8_epi16(raw1);
                let t16_1 = _mm256_loadu_si256(tmpl_ptr.add(col + 16).cast::<__m256i>());
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(i16_1, t16_1));

                col += 32;
            }
            if col + 16 <= tw {
                let raw0 = _mm_loadu_si128(img_ptr.add(col).cast::<__m128i>());
                let i16_0 = _mm256_cvtepu8_epi16(raw0);
                let t16_0 = _mm256_loadu_si256(tmpl_ptr.add(col).cast::<__m256i>());
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(i16_0, t16_0));
                col += 16;
            }

            while col < tw {
                let iv = i32::from(*img_ptr.add(col));
                let tv = i32::from(*tmpl_ptr.add(col));
                tail_sum += i64::from(iv * tv);
                col += 1;
            }

            batch_simd_elems += simd_cols;
            if batch_simd_elems >= 3500 {
                let sum_vec = _mm256_add_epi32(acc0, acc1);
                let mut lanes = [0i32; 8];
                _mm256_storeu_si256(lanes.as_mut_ptr().cast::<__m256i>(), sum_vec);
                for v in lanes {
                    total += i64::from(v);
                }
                acc0 = _mm256_setzero_si256();
                acc1 = _mm256_setzero_si256();
                batch_simd_elems = 0;
            }
        }

        if batch_simd_elems > 0 {
            let sum_vec = _mm256_add_epi32(acc0, acc1);
            let mut lanes = [0i32; 8];
            _mm256_storeu_si256(lanes.as_mut_ptr().cast::<__m256i>(), sum_vec);
            for v in lanes {
                total += i64::from(v);
            }
        }
    }

    total + tail_sum
}

/// AVX2 `u8 × f32 -> f64` exact block dot product processing 16 pixels per iteration.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(
    unsafe_code,
    clippy::multiple_unsafe_ops_per_block,
    reason = "Tight AVX2 inner loop performs bounds-checked unaligned vector loads and pointer arithmetic."
)]
unsafe fn dot_block_u8_f32_avx2(
    pixels: &[u8],
    img_w: usize,
    x: usize,
    y: usize,
    tw: usize,
    th: usize,
    tmpl: &[f32],
) -> f64 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let img_base = pixels.as_ptr();
    let tmpl_base = tmpl.as_ptr();
    let mut total = 0.0f64;

    for row in 0..th {
        // SAFETY: Caller verified `block_bounds_valid`, so every offset for `0 <= row < th`
        // and `0 <= col < tw` is strictly in bounds; loads/stores are unaligned and AVX2 is enabled.
        let row_sum = unsafe {
            let img_ptr = img_base.add((y + row) * img_w + x);
            let tmpl_ptr = tmpl_base.add(row * tw);
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut col = 0usize;

            while col + 16 <= tw {
                let raw0 = _mm_loadl_epi64(img_ptr.add(col).cast::<__m128i>());
                let i32_0 = _mm256_cvtepu8_epi32(raw0);
                let f32_0 = _mm256_cvtepi32_ps(i32_0);
                let t0 = _mm256_loadu_ps(tmpl_ptr.add(col));
                acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(f32_0, t0));

                let raw1 = _mm_loadl_epi64(img_ptr.add(col + 8).cast::<__m128i>());
                let i32_1 = _mm256_cvtepu8_epi32(raw1);
                let f32_1 = _mm256_cvtepi32_ps(i32_1);
                let t1 = _mm256_loadu_ps(tmpl_ptr.add(col + 8));
                acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(f32_1, t1));

                col += 16;
            }
            if col + 8 <= tw {
                let raw0 = _mm_loadl_epi64(img_ptr.add(col).cast::<__m128i>());
                let i32_0 = _mm256_cvtepu8_epi32(raw0);
                let f32_0 = _mm256_cvtepi32_ps(i32_0);
                let t0 = _mm256_loadu_ps(tmpl_ptr.add(col));
                acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(f32_0, t0));
                col += 8;
            }

            let sum_vec = _mm256_add_ps(acc0, acc1);
            let mut lanes = [0.0f32; 8];
            _mm256_storeu_ps(lanes.as_mut_ptr(), sum_vec);
            let mut sum: f64 = lanes.iter().map(|&v| f64::from(v)).sum();

            while col < tw {
                let iv = f32::from(*img_ptr.add(col));
                let tv = *tmpl_ptr.add(col);
                sum += f64::from(iv * tv);
                col += 1;
            }
            sum
        };
        total += row_sum;
    }

    total
}
