//! Caller-owned thread-safe template cache (`image-io` feature).
//!
//! Unlike process-global singletons, `TemplateCache` is explicitly instantiated and owned by
//! the caller (typically behind an `Arc<TemplateCache>`), giving full control over lifecycle
//! and memory reclamation.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

use crate::error::{Result, VisionError};
use crate::template::{CompiledTemplate, TemplateCompileOpts, TemplateLoadOpts};
use crate::types::ColorKey;

/// Cache key uniquely identifying a compiled template by path, prescale bits, and color key.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TemplateCacheKey {
    /// Source image path on disk.
    pub path: PathBuf,
    /// Canonical `f32::to_bits()` representation of the prescale factor.
    pub prescale_bits: u32,
    /// Optional RGB color-key filter.
    pub color_key: Option<ColorKey>,
}

impl TemplateCacheKey {
    /// Constructs a canonical cache key (normalizing `-0.0` to `+0.0`).
    #[must_use]
    pub fn new(path: impl Into<PathBuf>, prescale: f32, color_key: Option<ColorKey>) -> Self {
        let norm = if prescale == 0.0 { 0.0f32 } else { prescale };
        Self {
            path: path.into(),
            prescale_bits: norm.to_bits(),
            color_key,
        }
    }
}

/// Thread-safe, caller-owned cache of compiled read-only templates.
#[derive(Debug, Default)]
pub struct TemplateCache {
    entries: RwLock<HashMap<TemplateCacheKey, Arc<CompiledTemplate>>>,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl TemplateCache {
    /// Creates an empty template cache.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn read_entries(
        &self,
    ) -> RwLockReadGuard<'_, HashMap<TemplateCacheKey, Arc<CompiledTemplate>>> {
        self.entries.read().unwrap_or_else(PoisonError::into_inner)
    }

    fn write_entries(
        &self,
    ) -> RwLockWriteGuard<'_, HashMap<TemplateCacheKey, Arc<CompiledTemplate>>> {
        self.entries.write().unwrap_or_else(PoisonError::into_inner)
    }

    /// Loads, compiles, and caches the template at `path` according to `opts`.
    ///
    /// Disk I/O and compilation occur outside the write lock so concurrent readers are never blocked.
    ///
    /// # Errors
    /// Returns [`VisionError::ImageDecode`] if loading or decoding `path` fails.
    pub fn get_or_load(
        &self,
        path: impl AsRef<Path>,
        opts: &TemplateLoadOpts,
    ) -> Result<Arc<CompiledTemplate>> {
        let prescale = opts.effective_prescale();
        let compile_opts = TemplateCompileOpts {
            extra_scales: opts.extra_scales.clone(),
            color_key: opts.color_key,
            precompile_extra_scales: opts.precompile_extra_scales,
        };
        self.get_or_load_with_prescale(path, prescale, &compile_opts)
    }

    /// Loads or retrieves a cached template using an explicit prescale ratio and compile options.
    ///
    /// # Errors
    /// Returns [`VisionError::ImageDecode`] if loading or decoding `path` fails.
    pub fn get_or_load_with_prescale(
        &self,
        path: impl AsRef<Path>,
        prescale: f32,
        opts: &TemplateCompileOpts,
    ) -> Result<Arc<CompiledTemplate>> {
        let path_ref = path.as_ref();
        let key = TemplateCacheKey::new(path_ref.to_path_buf(), prescale, opts.color_key);

        {
            let guard = self.read_entries();
            if let Some(found) = guard.get(&key) {
                self.hits.fetch_add(1, Ordering::Relaxed);
                return Ok(Arc::clone(found));
            }
        }

        let img = image::open(path_ref).map_err(|err| VisionError::ImageDecode {
            path: Some(path_ref.to_path_buf()),
            message: err.to_string(),
        })?;
        let id = path_ref
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("template")
            .to_string();
        let compiled = Arc::new(CompiledTemplate::from_dynamic_image(
            id,
            Some(path_ref.to_path_buf()),
            &img,
            prescale,
            opts,
        ));

        let mut guard = self.write_entries();
        if let Some(existing) = guard.get(&key) {
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Ok(Arc::clone(existing));
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        guard.insert(key, Arc::clone(&compiled));
        Ok(compiled)
    }

    /// Inserts an already compiled template directly into the cache.
    pub fn insert(&self, key: TemplateCacheKey, tmpl: Arc<CompiledTemplate>) {
        let mut guard = self.write_entries();
        guard.insert(key, tmpl);
    }

    /// Number of cache hits since creation or last [`Self::clear`].
    #[must_use]
    pub fn hits(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }

    /// Number of cache misses (disk loads) since creation or last [`Self::clear`].
    #[must_use]
    pub fn misses(&self) -> u64 {
        self.misses.load(Ordering::Relaxed)
    }

    /// Number of currently cached template entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.read_entries().len()
    }

    /// Returns `true` if no templates are cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Clears all entries, shrinks internal storage, and resets hit/miss counters.
    pub fn clear(&self) {
        let mut guard = self.write_entries();
        guard.clear();
        guard.shrink_to_fit();
        self.hits.store(0, Ordering::Relaxed);
        self.misses.store(0, Ordering::Relaxed);
    }
}
