//! Synthetic UI benchmark scenarios, brute-force exact reference matcher, and optional OpenCV oracle.

pub mod synthetic;

#[cfg(feature = "opencv")]
pub mod opencv_oracle;

#[cfg(feature = "opencv")]
pub use opencv_oracle::OpenCvOracle;

use framelynx::{GrayImage, MatchMetric, Rect};

/// Brute-force exact `f64` reference matcher (no pyramids, no pruning) used to validate
/// [`framelynx::PureRustMatcher`] coordinates and scores on every platform without C++ deps.
#[must_use]
pub fn brute_force_best_match(
    haystack: &GrayImage,
    needle: &GrayImage,
    roi: Rect,
    metric: MatchMetric,
) -> Option<(u32, u32, f32)> {
    let eff = if roi.is_empty() {
        Rect::new(0, 0, haystack.width, haystack.height)
    } else {
        roi.clamp_to(haystack.width, haystack.height)
    };
    if needle.is_empty() || eff.width < needle.width || eff.height < needle.height {
        return None;
    }

    let tw = needle.width as usize;
    let th = needle.height as usize;
    let n = (tw * th) as f64;
    let t_sum: f64 = needle.pixels.iter().map(|&v| f64::from(v)).sum();
    let t_mean = t_sum / n;
    let t_var: f64 = needle
        .pixels
        .iter()
        .map(|&v| {
            let d = f64::from(v) - t_mean;
            d * d
        })
        .sum();
    let t_sq: f64 = needle
        .pixels
        .iter()
        .map(|&v| {
            let vf = f64::from(v);
            vf * vf
        })
        .sum();

    let x_end = eff.x + eff.width - needle.width;
    let y_end = eff.y + eff.height - needle.height;
    let mut best: Option<(u32, u32, f32)> = None;

    for y in eff.y..=y_end {
        for x in eff.x..=x_end {
            let mut i_sum = 0.0f64;
            let mut i_sq = 0.0f64;
            let mut dot = 0.0f64;
            for ty in 0..th {
                for tx in 0..tw {
                    let iv = f64::from(haystack.get(x + tx as u32, y + ty as u32));
                    let tv = f64::from(needle.get(tx as u32, ty as u32));
                    i_sum += iv;
                    i_sq += iv * iv;
                    dot += iv * tv;
                }
            }
            let i_mean = i_sum / n;
            let i_var = (i_sq - i_sum * i_mean).max(0.0);
            let score = match metric {
                MatchMetric::Zncc => {
                    let denom = (i_var * t_var).sqrt();
                    if denom <= 1e-9 || i_var <= 1e-4 * n {
                        0.0
                    } else {
                        ((dot - i_sum * t_mean) / denom).clamp(-1.0, 1.0) as f32
                    }
                }
                MatchMetric::CcorrNormed => {
                    let denom = (i_sq * t_sq).sqrt();
                    if denom <= 1e-9 || i_var <= 1e-4 * n {
                        0.0
                    } else {
                        (dot / denom).clamp(0.0, 1.0) as f32
                    }
                }
            };
            if best.is_none_or(|(_, _, bs)| score > bs) {
                best = Some((x, y, score));
            }
        }
    }
    best
}
