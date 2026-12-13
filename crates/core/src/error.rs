//! Error type for the deterministic conversion core.
//!
//! Every fallible public entry point returns `Result<T, KansoError>` so that
//! user input (tiny/huge/transparent images, invalid configs) can never cause
//! a panic (CLAUDE.md invariant 6).

use std::fmt;

/// Errors produced by `kanso-core`.
///
/// The `String` payloads carry human-readable context (expected vs. actual
/// dimensions, the offending config field, ...). No variant ever leaks a
/// panic or an aborted process.
#[derive(Debug, Clone, PartialEq)]
pub enum KansoError {
    /// The requested pipeline stage has not been implemented yet.
    ///
    /// In Milestone 0 this is what `convert` returns for otherwise-valid
    /// input: Stages 1-6 land in Milestones 2-3.
    NotImplemented,
    /// A `PipelineConfig` field is out of its supported range.
    InvalidConfig(String),
    /// Two buffers that must share dimensions do not.
    DimensionMismatch(String),
    /// The input image itself is malformed (empty, wrong data length, ...).
    InvalidImageData(String),
    /// An I/O-flavoured failure (kept for parity with host-side callers;
    /// `kanso-core` itself performs no filesystem access).
    Io(String),
}

impl fmt::Display for KansoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            // Exact string required by the shared API contract.
            KansoError::NotImplemented => write!(f, "not implemented (Milestone 2)"),
            KansoError::InvalidConfig(msg) => write!(f, "invalid config: {msg}"),
            KansoError::DimensionMismatch(msg) => write!(f, "dimension mismatch: {msg}"),
            KansoError::InvalidImageData(msg) => write!(f, "invalid image data: {msg}"),
            KansoError::Io(msg) => write!(f, "io error: {msg}"),
        }
    }
}

impl std::error::Error for KansoError {}

#[cfg(test)]
mod tests {
    use super::KansoError;

    #[test]
    fn not_implemented_display_is_exact() {
        assert_eq!(
            KansoError::NotImplemented.to_string(),
            "not implemented (Milestone 2)"
        );
    }

    #[test]
    fn payload_variants_embed_their_message() {
        assert!(KansoError::InvalidConfig("palette_size".into())
            .to_string()
            .contains("palette_size"));
        assert!(KansoError::DimensionMismatch("expected 4 got 3".into())
            .to_string()
            .contains("expected 4 got 3"));
        assert!(KansoError::InvalidImageData("empty".into())
            .to_string()
            .contains("empty"));
        assert!(KansoError::Io("nope".into()).to_string().contains("nope"));
    }

    #[test]
    fn is_std_error_and_cloneable() {
        fn assert_error<E: std::error::Error>() {}
        assert_error::<KansoError>();
        let err = KansoError::InvalidConfig("x".into());
        assert_eq!(err.clone(), err);
    }
}
