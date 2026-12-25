//! Explicit, caller-owned memory pools and scratch workspaces (zero global mutable state).
//!
//! FrameLynx never allocates hidden `static Mutex` pools or `thread_local!` caches:
//! - Use stateless functions when simplicity matters (buffers drop immediately).
//! - Use [`VisionWorkspace`] on a single worker thread for lock-free zero-allocation frame loops.
//! - Use [`SharedFramePool`] (typically inside an `Arc`) to share frame buffers across worker threads.

use std::collections::BTreeMap;
use std::sync::{Mutex, PoisonError};

use crate::error::{Result, VisionError};
use crate::frame::{HalfPyramid, IntegralImage, PreparedFrame};
use crate::types::{FrameBuffer, FrameView, GrayImage};

type DimKey = (u32, u32);

/// Bounded LRU buffer pool configuration for [`FramePool`], [`VisionWorkspace`], and [`SharedFramePool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PoolConfig {
    /// Maximum number of recycled buffers retained per `(width, height)` dimension bucket.
    pub max_per_dim: usize,
    /// Maximum number of distinct `(width, height)` buckets retained (LRU eviction when exceeded).
    pub max_buckets: usize,
    /// Minimum frame width eligible for pooling (smaller frames/templates are dropped directly).
    pub min_width: u32,
    /// Minimum frame height eligible for pooling.
    pub min_height: u32,
}

impl Default for PoolConfig {
    fn default() -> Self {
        Self {
            max_per_dim: 3,
            max_buckets: 4,
            min_width: 320,
            min_height: 200,
        }
    }
}

impl PoolConfig {
    /// Validates pool parameters.
    ///
    /// # Errors
    /// Returns [`VisionError::InvalidPoolConfig`] if `max_per_dim == 0` or `max_buckets == 0`.
    pub const fn validate(self) -> Result<Self> {
        if self.max_per_dim == 0 {
            return Err(VisionError::InvalidPoolConfig("max_per_dim must be >= 1"));
        }
        if self.max_buckets == 0 {
            return Err(VisionError::InvalidPoolConfig("max_buckets must be >= 1"));
        }
        Ok(self)
    }
}

#[derive(Debug)]
pub(crate) struct PooledIntegral {
    pub sum: Vec<u32>,
    pub sq_sum: Vec<u64>,
}

#[derive(Debug)]
struct DimBucket<T> {
    items: Vec<T>,
    last_used: u64,
}

#[derive(Debug)]
struct BucketedPool<T> {
    buckets: BTreeMap<DimKey, DimBucket<T>>,
    clock: u64,
    max_per_dim: usize,
    max_buckets: usize,
}

impl<T> BucketedPool<T> {
    fn new(max_per_dim: usize, max_buckets: usize) -> Self {
        Self {
            buckets: BTreeMap::new(),
            clock: 0,
            max_per_dim: max_per_dim.max(1),
            max_buckets: max_buckets.max(1),
        }
    }

    #[inline]
    fn next_stamp(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }

    fn checkout(&mut self, key: DimKey, mut is_valid: impl FnMut(&T) -> bool) -> Option<T> {
        let mut found = None;
        let mut should_remove = false;
        let stamp = self.next_stamp();
        if let Some(bucket) = self.buckets.get_mut(&key) {
            while let Some(entry) = bucket.items.pop() {
                if is_valid(&entry) {
                    found = Some(entry);
                    break;
                }
            }
            if bucket.items.is_empty() {
                should_remove = true;
            } else {
                bucket.last_used = stamp;
            }
        }
        if should_remove {
            self.buckets.remove(&key);
        }
        found
    }

    fn recycle(&mut self, key: DimKey, item: T) -> (Option<T>, Option<Vec<T>>) {
        let stamp = self.next_stamp();
        if let Some(bucket) = self.buckets.get_mut(&key) {
            bucket.last_used = stamp;
            if bucket.items.len() < self.max_per_dim {
                bucket.items.push(item);
                return (None, None);
            }
            return (Some(item), None);
        }

        let mut evicted = None;
        if self.buckets.len() >= self.max_buckets
            && let Some(lru_key) = self
                .buckets
                .iter()
                .min_by_key(|(_, b)| b.last_used)
                .map(|(&k, _)| k)
        {
            evicted = self.buckets.remove(&lru_key).map(|b| b.items);
        }

        let mut items = Vec::with_capacity(self.max_per_dim);
        items.push(item);
        self.buckets.insert(
            key,
            DimBucket {
                items,
                last_used: stamp,
            },
        );
        (None, evicted)
    }

    fn total_len(&self) -> usize {
        self.buckets.values().map(|b| b.items.len()).sum()
    }

    fn bucket_len(&self, key: DimKey) -> usize {
        self.buckets.get(&key).map_or(0, |b| b.items.len())
    }

    fn bucket_count(&self) -> usize {
        self.buckets.len()
    }

    fn drain_all(&mut self) -> BTreeMap<DimKey, DimBucket<T>> {
        std::mem::take(&mut self.buckets)
    }
}

/// Reusable scratch buffers for local Canny edge detection and 3×3 dilation.
///
/// Passing `&mut CannyScratch` (or `&mut VisionWorkspace`) across consecutive calls avoids
/// allocating intermediate `Vec` buffers during template edge verification.
#[derive(Debug, Default)]
pub struct CannyScratch {
    pub(crate) patch: Vec<u8>,
    pub(crate) tmp: Vec<f32>,
    pub(crate) blurred: Vec<f32>,
    pub(crate) mag: Vec<f32>,
    pub(crate) dir: Vec<u8>,
    pub(crate) edges: Vec<u8>,
    pub(crate) roi_out: Vec<u8>,
    pub(crate) dilate_horiz: Vec<u8>,
    pub(crate) dilate_out: Vec<u8>,
    pub(crate) stack: Vec<(usize, usize)>,
}

impl CannyScratch {
    /// Creates an empty scratch workspace.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Clears logical lengths while keeping allocated heap capacities for reuse.
    pub fn clear(&mut self) {
        self.patch.clear();
        self.tmp.clear();
        self.blurred.clear();
        self.mag.clear();
        self.dir.clear();
        self.edges.clear();
        self.roi_out.clear();
        self.dilate_horiz.clear();
        self.dilate_out.clear();
        self.stack.clear();
    }

    /// Releases all retained heap memory back to the allocator.
    pub fn release(&mut self) {
        *self = Self::default();
    }
}

/// Single-threaded, lock-free bucketed buffer pool for grayscale and integral images.
#[derive(Debug)]
pub struct FramePool {
    config: PoolConfig,
    integrals: BucketedPool<PooledIntegral>,
    grays: BucketedPool<Vec<u8>>,
}

impl Default for FramePool {
    fn default() -> Self {
        Self::new(PoolConfig::default())
    }
}

impl FramePool {
    /// Creates a new lock-free [`FramePool`] with the given configuration.
    #[must_use]
    pub fn new(config: PoolConfig) -> Self {
        let max_per_dim = config.max_per_dim.max(1);
        let max_buckets = config.max_buckets.max(1);
        Self {
            config: PoolConfig {
                max_per_dim,
                max_buckets,
                ..config
            },
            integrals: BucketedPool::new(max_per_dim, max_buckets),
            grays: BucketedPool::new(max_per_dim, max_buckets),
        }
    }

    /// Returns the active pool configuration.
    #[must_use]
    pub const fn config(&self) -> PoolConfig {
        self.config
    }

    /// Checks out a grayscale pixel buffer of `width * height` bytes (contents unspecified).
    pub(crate) fn checkout_gray(&mut self, width: u32, height: u32) -> Vec<u8> {
        let total = (width as usize).saturating_mul(height as usize);
        if width >= self.config.min_width
            && height >= self.config.min_height
            && let Some(buf) = self.grays.checkout((width, height), |b| b.len() == total)
        {
            return buf;
        }
        vec![0u8; total]
    }

    /// Checks out an integral-image `(sum, sq_sum)` pair sized for `(width + 1) * (height + 1)`.
    pub(crate) fn checkout_integral(&mut self, width: u32, height: u32) -> (Vec<u32>, Vec<u64>) {
        let stride = (width as usize).saturating_add(1);
        let total = stride.saturating_mul((height as usize).saturating_add(1));
        if width >= self.config.min_width
            && height >= self.config.min_height
            && let Some(mut entry) = self.integrals.checkout((width, height), |e| {
                e.sum.len() == total && e.sq_sum.len() == total
            })
        {
            // Zero top row and left column (row 0 and col 0 are read as 0 during prefix-sum scan).
            if let Some(first_sum) = entry.sum.get_mut(..stride) {
                first_sum.fill(0);
            }
            if let Some(first_sq) = entry.sq_sum.get_mut(..stride) {
                first_sq.fill(0);
            }
            for row in 1..=(height as usize) {
                let idx = row.saturating_mul(stride);
                if let Some(s0) = entry.sum.get_mut(idx) {
                    *s0 = 0;
                }
                if let Some(q0) = entry.sq_sum.get_mut(idx) {
                    *q0 = 0;
                }
            }
            return (entry.sum, entry.sq_sum);
        }
        (vec![0u32; total], vec![0u64; total])
    }

    /// Recycles a grayscale image's pixel buffer into the pool if eligible.
    pub fn recycle_gray(&mut self, mut gray: GrayImage) {
        if gray.width < self.config.min_width || gray.height < self.config.min_height {
            return;
        }
        let expected = (gray.width as usize).saturating_mul(gray.height as usize);
        if gray.pixels.len() != expected {
            return;
        }
        let buf = std::mem::take(&mut gray.pixels);
        let _ = self.grays.recycle((gray.width, gray.height), buf);
    }

    /// Recycles an [`IntegralImage`]'s backing vectors into the pool if eligible.
    pub fn recycle_integral(&mut self, mut integral: IntegralImage) {
        if integral.width < self.config.min_width || integral.height < self.config.min_height {
            return;
        }
        let expected = (integral.width as usize + 1).saturating_mul(integral.height as usize + 1);
        if integral.sum.len() != expected || integral.sq_sum.len() != expected {
            return;
        }
        let entry = PooledIntegral {
            sum: std::mem::take(&mut integral.sum),
            sq_sum: std::mem::take(&mut integral.sq_sum),
        };
        let _ = self
            .integrals
            .recycle((integral.width, integral.height), entry);
    }

    pub(crate) fn recycle_half_pyramid(&mut self, half: HalfPyramid) {
        self.recycle_gray(half.gray);
        self.recycle_integral(half.integral);
    }

    /// Recycles all buffers owned by a [`PreparedFrame`] (full gray, integral, and any built pyramids).
    pub fn recycle_frame(&mut self, frame: PreparedFrame) {
        let (gray, integral, half, quarter) = frame.into_parts();
        self.recycle_gray(gray);
        self.recycle_integral(integral);
        if let Some(h) = half {
            self.recycle_half_pyramid(h);
        }
        if let Some(q) = quarter {
            self.recycle_half_pyramid(q);
        }
    }

    /// Drops all cached buffers, returning memory to the allocator.
    pub fn clear(&mut self) {
        let _ = self.integrals.drain_all();
        let _ = self.grays.drain_all();
    }

    /// Total number of cached integral buffers across all dimension buckets.
    #[must_use]
    pub fn integral_len(&self) -> usize {
        self.integrals.total_len()
    }

    /// Number of cached integral buffers for a specific `(width, height)`.
    #[must_use]
    pub fn integral_bucket_len(&self, width: u32, height: u32) -> usize {
        self.integrals.bucket_len((width, height))
    }

    /// Number of active integral dimension buckets.
    #[must_use]
    pub fn integral_bucket_count(&self) -> usize {
        self.integrals.bucket_count()
    }

    /// Total number of cached grayscale buffers across all dimension buckets.
    #[must_use]
    pub fn gray_len(&self) -> usize {
        self.grays.total_len()
    }

    /// Number of cached grayscale buffers for a specific `(width, height)`.
    #[must_use]
    pub fn gray_bucket_len(&self, width: u32, height: u32) -> usize {
        self.grays.bucket_len((width, height))
    }

    /// Number of active grayscale dimension buckets.
    #[must_use]
    pub fn gray_bucket_count(&self) -> usize {
        self.grays.bucket_count()
    }
}

/// Lock-free single-threaded workspace combining a [`FramePool`] and [`CannyScratch`].
///
/// Recommended for tight per-frame perception loops on a single worker thread:
/// prepare a frame, run matches with `&mut workspace`, then call [`Self::recycle_frame`].
#[derive(Debug, Default)]
pub struct VisionWorkspace {
    pool: FramePool,
    canny: CannyScratch,
}

impl VisionWorkspace {
    /// Creates a new workspace with default [`PoolConfig`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a new workspace with a custom [`PoolConfig`].
    #[must_use]
    pub fn with_pool_config(config: PoolConfig) -> Self {
        Self {
            pool: FramePool::new(config),
            canny: CannyScratch::new(),
        }
    }

    /// Prepares a frame using buffers checked out from this workspace's [`FramePool`].
    #[must_use]
    pub fn prepare_frame(&mut self, seq: u64, frame: FrameView<'_>) -> PreparedFrame {
        PreparedFrame::from_view_in_pool(seq, frame, &mut self.pool)
    }

    /// Prepares a frame and keeps an owned color copy for color-keyed template matching.
    #[must_use]
    pub fn prepare_frame_with_color(&mut self, seq: u64, frame: FrameView<'_>) -> PreparedFrame {
        let mut prepared = PreparedFrame::from_view_in_pool(seq, frame, &mut self.pool);
        prepared.attach_color(FrameBuffer::from_view(frame));
        prepared
    }

    /// Returns a [`PreparedFrame`]'s buffers to this workspace's pool for future reuse.
    pub fn recycle_frame(&mut self, frame: PreparedFrame) {
        self.pool.recycle_frame(frame);
    }

    /// Borrows the underlying [`FramePool`].
    #[must_use]
    pub const fn pool(&self) -> &FramePool {
        &self.pool
    }

    /// Mutably borrows the underlying [`FramePool`].
    #[must_use]
    pub const fn pool_mut(&mut self) -> &mut FramePool {
        &mut self.pool
    }

    /// Borrows the reusable [`CannyScratch`].
    #[must_use]
    pub const fn canny_scratch(&self) -> &CannyScratch {
        &self.canny
    }

    /// Mutably borrows the reusable [`CannyScratch`].
    #[must_use]
    pub const fn canny_scratch_mut(&mut self) -> &mut CannyScratch {
        &mut self.canny
    }

    /// Clears and releases all pooled frame buffers and Canny scratch memory.
    pub fn clear(&mut self) {
        self.pool.clear();
        self.canny.release();
    }
}

/// Thread-safe explicit frame buffer pool for multi-worker pipelines.
///
/// Hold this in an `Arc<SharedFramePool>` so the caller owns its lifetime and can drop or
/// [`Self::clear`] it explicitly without global process-resident memory.
#[derive(Debug)]
pub struct SharedFramePool {
    inner: Mutex<FramePool>,
}

impl Default for SharedFramePool {
    fn default() -> Self {
        Self::new(PoolConfig::default())
    }
}

impl SharedFramePool {
    /// Creates a thread-safe pool with the specified [`PoolConfig`].
    #[must_use]
    pub fn new(config: PoolConfig) -> Self {
        Self {
            inner: Mutex::new(FramePool::new(config)),
        }
    }

    /// Prepares a frame by checking out buffers from this shared pool (computation runs outside the lock).
    #[must_use]
    pub fn prepare_frame(&self, seq: u64, frame: FrameView<'_>) -> PreparedFrame {
        let (gray_buf, sum_buf, sq_buf) = {
            let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            let gray_buf = guard.checkout_gray(frame.width, frame.height);
            let (sum_buf, sq_buf) = guard.checkout_integral(frame.width, frame.height);
            (gray_buf, sum_buf, sq_buf)
        };
        PreparedFrame::from_view_with_buffers(seq, frame, gray_buf, sum_buf, sq_buf)
    }

    /// Prepares a frame with an owned color copy using buffers from this shared pool.
    #[must_use]
    pub fn prepare_frame_with_color(&self, seq: u64, frame: FrameView<'_>) -> PreparedFrame {
        let mut prepared = self.prepare_frame(seq, frame);
        prepared.attach_color(FrameBuffer::from_view(frame));
        prepared
    }

    /// Checks out a zeroed `width × height` grayscale buffer from the shared pool.
    #[must_use]
    pub fn checkout_gray_zeroed(&self, width: u32, height: u32) -> GrayImage {
        let mut pixels = {
            let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            guard.checkout_gray(width, height)
        };
        pixels.fill(0);
        GrayImage {
            width,
            height,
            pixels,
        }
    }

    /// Recycles a grayscale image into the shared pool (overflow dropped outside the lock).
    pub fn recycle_gray(&self, mut gray: GrayImage) {
        let overflow = {
            let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            if gray.width < guard.config.min_width || gray.height < guard.config.min_height {
                return;
            }
            let expected = (gray.width as usize).saturating_mul(gray.height as usize);
            if gray.pixels.len() != expected {
                return;
            }
            let buf = std::mem::take(&mut gray.pixels);
            guard.grays.recycle((gray.width, gray.height), buf)
        };
        drop(overflow);
    }

    /// Recycles an integral image into the shared pool (overflow dropped outside the lock).
    pub fn recycle_integral(&self, mut integral: IntegralImage) {
        let overflow = {
            let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            if integral.width < guard.config.min_width || integral.height < guard.config.min_height
            {
                return;
            }
            let expected =
                (integral.width as usize + 1).saturating_mul(integral.height as usize + 1);
            if integral.sum.len() != expected || integral.sq_sum.len() != expected {
                return;
            }
            let entry = PooledIntegral {
                sum: std::mem::take(&mut integral.sum),
                sq_sum: std::mem::take(&mut integral.sq_sum),
            };
            guard
                .integrals
                .recycle((integral.width, integral.height), entry)
        };
        drop(overflow);
    }

    /// Recycles all buffers held by `frame` back into the shared pool.
    pub fn recycle_frame(&self, frame: PreparedFrame) {
        let (gray, integral, half, quarter) = frame.into_parts();
        self.recycle_gray(gray);
        self.recycle_integral(integral);
        if let Some(h) = half {
            self.recycle_gray(h.gray);
            self.recycle_integral(h.integral);
        }
        if let Some(q) = quarter {
            self.recycle_gray(q.gray);
            self.recycle_integral(q.integral);
        }
    }

    /// Drains all cached buffers and frees them outside the mutex lock.
    pub fn clear(&self) {
        let (drained_i, drained_g) = {
            let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            (guard.integrals.drain_all(), guard.grays.drain_all())
        };
        drop(drained_i);
        drop(drained_g);
    }

    /// Total number of cached integral buffers across all buckets.
    #[must_use]
    pub fn integral_len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .integral_len()
    }

    /// Number of cached integral buffers in a specific `(width, height)` bucket.
    #[must_use]
    pub fn integral_bucket_len(&self, width: u32, height: u32) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .integral_bucket_len(width, height)
    }

    /// Total number of cached grayscale buffers across all buckets.
    #[must_use]
    pub fn gray_len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .gray_len()
    }

    /// Number of cached grayscale buffers in a specific `(width, height)` bucket.
    #[must_use]
    pub fn gray_bucket_len(&self, width: u32, height: u32) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .gray_bucket_len(width, height)
    }
}
