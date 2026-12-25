# Silian & Computer-Use Integration

Modern multimodal AI agents (such as **Silian**'s screen-sharing and embodied sidecar pipeline) face a fundamental latency and cost bottleneck: sending raw 1080p frames to a Vision-Language Model (VLM) at 5–30 FPS burns tokens on static screens and catches half-finished UI transitions.

FrameLynx acts as a **System-1 local visual outpost** in front of your VLM:

1. **19 µs VLM Token Gating (`ChangeDetector`)**: Compress each `1280×960` grayscale frame 64× into a `19.2 KB` `FrameFingerprint`, compute in-place mean absolute difference with zero heap allocations, and suppress VLM calls while the screen is idle or mid-animation. Only emit `ChangeEvent::Settled` once the UI stops moving for `settle_frames` consecutive frames.
2. **Sub-millisecond Deterministic UI Anchors**: Locate known dialog buttons, modal close icons, or repeated list rows (`match_all`) locally in `0.2–5 ms` without waiting 800 ms for a cloud VLM round-trip.
3. **Lightweight Sensors & Deterministic OCR**: Read progress/health bars (`horizontal_bar_ratio`), hash text regions (`RegionHash64`), and decode bitmap counters (`BitmapDigitRecognizer` with `Polarity::Auto`).

## End-to-End VLM Gating Loop

```rust
use framelynx::{
    ChangeDetector, ChangeDetectorConfig, ChangeEvent, FrameView,
    Rect, VisionWorkspace,
};

pub enum SidecarDecision {
    SkipFrame,
    AwaitAnimation,
    DispatchToVlm { peak_diff: f32 },
}

pub fn gate_vlm_frame(
    ws: &mut VisionWorkspace,
    detector: &mut ChangeDetector,
    seq: u64,
    view: FrameView<'_>,
) -> SidecarDecision {
    let prepared = ws.prepare_frame(seq, view);
    let event = detector.observe_frame(&prepared);
    ws.recycle_frame(prepared);

    match event {
        ChangeEvent::Initialized | ChangeEvent::Unchanged { .. } => SidecarDecision::SkipFrame,
        ChangeEvent::Changing { .. } => SidecarDecision::AwaitAnimation,
        ChangeEvent::Settled { peak_diff, .. } => SidecarDecision::DispatchToVlm { peak_diff },
    }
}

let _cfg = ChangeDetectorConfig {
    change_threshold: 2.5,
    settle_threshold: 0.8,
    settle_frames: 2,
    roi: Rect::default(),
    stride: 8,
};
```

## Pairing with `perception` Feature

Enable `--features perception` to aggregate template matches, flags, and scalar sensor readings into a serializable `WorldState` before handing a structured context snapshot to your agent planner.
