//! High-level perception orchestration abstractions (`perception` feature).

use std::collections::HashMap;

use crate::error::Result;
use crate::frame::PreparedFrame;
use crate::types::MatchResult;

/// Aggregated visual observations emitted by template sensors, OCR, or neural detectors on a frame.
#[derive(Debug, Clone, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WorldState {
    /// Monotonic frame sequence number.
    pub frame_seq: u64,
    /// Named template match results recorded on this frame.
    pub matches: HashMap<String, MatchResult>,
    /// Named boolean state flags.
    pub flags: HashMap<String, bool>,
    /// Named scalar sensor metrics (e.g. progress bar fill ratios, frame diffs).
    pub metrics: HashMap<String, f32>,
}

impl WorldState {
    /// Creates an empty [`WorldState`] tagged with `frame_seq`.
    #[must_use]
    pub fn new(frame_seq: u64) -> Self {
        Self {
            frame_seq,
            ..Self::default()
        }
    }

    /// Records a named [`MatchResult`].
    pub fn record_match(&mut self, key: impl Into<String>, result: MatchResult) {
        self.matches.insert(key.into(), result);
    }

    /// Returns `true` if a match recorded under `key` succeeded.
    #[must_use]
    pub fn is_matched(&self, key: &str) -> bool {
        self.matches.get(key).is_some_and(|m| m.matched)
    }
}

/// Trait implemented by composable perception stages (template sensors, OCR, or future ML models).
pub trait Perception: Send + Sync {
    /// Inspects `frame` and writes structured observations into `state`.
    ///
    /// # Errors
    /// Returns [`crate::VisionError`] if perception fails.
    fn perceive(&self, frame: &PreparedFrame, state: &mut WorldState) -> Result<()>;
}
