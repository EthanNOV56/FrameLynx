//! Structured error types for FrameLynx (zero third-party error dependencies).

use std::fmt;

/// Result alias using [`VisionError`].
pub type Result<T> = std::result::Result<T, VisionError>;

/// Errors returned by FrameLynx image construction, template loading, or perception routines.
#[derive(Debug)]
pub enum VisionError {
    /// Provided raw pixel buffer length did not match `width * height * bytes_per_pixel`.
    BufferLengthMismatch {
        /// Expected byte length.
        expected: usize,
        /// Actual byte length provided.
        actual: usize,
    },
    /// Invalid image or template dimensions (for example zero or overflowing product).
    InvalidDimensions {
        /// Requested width in pixels.
        width: u32,
        /// Requested height in pixels.
        height: u32,
    },
    /// Scale factor was non-finite or non-positive.
    InvalidScaleFactor(f32),
    /// Invalid buffer pool configuration.
    InvalidPoolConfig(&'static str),
    /// Underlying filesystem or I/O error.
    Io(std::io::Error),
    /// Image decoding failure when `image-io` is enabled.
    #[cfg(feature = "image-io")]
    ImageDecode {
        /// Optional path associated with the failed decode.
        path: Option<std::path::PathBuf>,
        /// Human-readable decode failure message.
        message: String,
    },
    /// Domain-specific error raised by a [`crate::Perception`] implementation.
    #[cfg(feature = "perception")]
    Perception(String),
}

impl fmt::Display for VisionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BufferLengthMismatch { expected, actual } => {
                write!(
                    f,
                    "pixel buffer length mismatch: expected {expected} bytes, got {actual}"
                )
            }
            Self::InvalidDimensions { width, height } => {
                write!(f, "invalid image dimensions: {width}x{height}")
            }
            Self::InvalidScaleFactor(scale) => {
                write!(f, "invalid scale factor: {scale} (must be finite and > 0)")
            }
            Self::InvalidPoolConfig(msg) => write!(f, "invalid pool configuration: {msg}"),
            Self::Io(err) => write!(f, "I/O error: {err}"),
            #[cfg(feature = "image-io")]
            Self::ImageDecode {
                path: Some(path),
                message,
            } => write!(f, "failed to decode image '{}': {message}", path.display()),
            #[cfg(feature = "image-io")]
            Self::ImageDecode {
                path: None,
                message,
            } => write!(f, "failed to decode image: {message}"),
            #[cfg(feature = "perception")]
            Self::Perception(msg) => write!(f, "perception error: {msg}"),
        }
    }
}

impl std::error::Error for VisionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for VisionError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}
