# Zero-Allocation Tuning

FrameLynx deliberately avoids hidden `static Mutex` buffer pools and `thread_local!` scratch caches so library consumers never pay surprise process-resident memory costs. Instead, choose the memory context that matches your threading model.

## Choosing a Memory Mode

| Mode | Lock Overhead | Steady-State Heap Allocs | Best For |
| :--- | :--- | :--- | :--- |
| Stateless (`PreparedFrame::from_view`, `matcher.match_template`) | None | Per call (freed on drop) | One-off scripts, low-FPS polling, unit tests |
| `VisionWorkspace` | **None (lock-free)** | **0** after warm-up | Single-threaded capture/perception worker loops |
| `Arc<SharedFramePool>` + per-thread `CannyScratch` | Minimal (checkout/recycle only) | **0** after warm-up | Multi-worker pools sharing frame dimensions |

## Single-Thread Worker Loop (`VisionWorkspace`)

A `VisionWorkspace` owns both a bounded LRU `FramePool` (separating full, half, and quarter pyramid resolutions into independent dimension buckets) and a reusable `CannyScratch`:

```rust
use framelynx::{
    CompiledTemplate, EdgeVerify, FrameView, MatchOpts, PoolConfig,
    PureRustMatcher, Rect, VisionWorkspace,
};

fn run_worker_tick(
    ws: &mut VisionWorkspace,
    seq: u64,
    view: FrameView<'_>,
    tmpl: &CompiledTemplate,
) {
    let matcher = PureRustMatcher;
    let prepared = ws.prepare_frame(seq, view);

    // Optional: pre-warm 1/2 and 1/4 pyramids from pooled buffers too.
    prepared.warm_pyramids_in_pool(ws.pool_mut());

    let opts = MatchOpts::default()
        .with_threshold(0.90)
        .with_edge_verify(EdgeVerify::Threshold(0.75));

    let _hit = matcher.match_template_with_workspace(
        &prepared,
        tmpl,
        Rect::default(),
        &opts,
        ws,
    );

    // Return full, integral, and pyramid buffers to the workspace pool.
    ws.recycle_frame(prepared);
}

let mut ws = VisionWorkspace::with_pool_config(PoolConfig {
    max_per_dim: 2,
    max_buckets: 4,
    min_width: 320,
    min_height: 200,
});
let _ = &mut ws;
```

Call `ws.clear()` whenever a session pauses or transitions to idle to immediately return all pooled memory to the OS allocator.

## Multi-Worker Sharing (`SharedFramePool`)

When several worker threads process frames of the same resolution, share an `Arc<SharedFramePool>` across threads while keeping one lightweight `CannyScratch` per worker thread:

```rust
use std::sync::Arc;
use framelynx::{CannyScratch, PoolConfig, SharedFramePool};

let pool = Arc::new(SharedFramePool::new(PoolConfig {
    max_per_dim: 3,
    max_buckets: 4,
    min_width: 320,
    min_height: 200,
}));

// Inside each worker thread:
let mut scratch = CannyScratch::new();
let _ = (&pool, &mut scratch);
```

All pixel conversion, integral-image accumulation, and overflow buffer deallocation happen **outside** the internal mutex lock so worker threads never contend during heavy frame processing.

## Zero-Copy Color-Key Matching

If only a small subset of templates require `ColorKey` filtering, avoid copying the entire 5 MB `BGRA8` buffer into `PreparedFrame`. Prepare the grayscale frame normally and pass the borrowed `FrameView` to `match_template_with_view`:

```rust
use framelynx::{CompiledTemplate, FrameView, MatchOpts, PureRustMatcher, Rect, VisionEngine};

fn match_color_keyed(view: FrameView<'_>, tmpl: &CompiledTemplate) {
    let matcher = PureRustMatcher;
    let prepared = matcher.prepare_frame(view); // No 5 MB color copy!
    let opts = MatchOpts::default();
    let _hit = matcher.match_template_with_view(
        view,
        &prepared,
        tmpl,
        Rect::new(100, 100, 200, 200), // Color-key applied only to this 200x200 ROI
        &opts,
    );
}
```
