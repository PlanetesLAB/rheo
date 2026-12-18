//! Typed domain errors for `rheo`.

use std::io;
use std::path::{Path, PathBuf};

use thiserror::Error;

/// Errors returned by hydrodynamic simulation readers.
#[derive(Debug, Error)]
pub enum RheoError {
    /// Underlying filesystem I/O error.
    #[error("I/O error{}: {source}", path.as_ref().map_or_default(|p| format!(" reading {}", p.display())))]
    Io {
        path: Option<PathBuf>,
        #[source]
        source: io::Error,
    },

    /// Required simulation file does not exist.
    #[error("missing required file: {}", .0.display())]
    MissingFile(PathBuf),

    /// Malformed header, parameter file, or metadata text.
    #[error("parse error{}: {message}", path.as_ref().map_or_default(|p| format!(" in {}", p.display())))]
    Parse {
        path: Option<PathBuf>,
        message: String,
    },

    /// Array length or binary byte count does not match grid metadata.
    #[error("dimension mismatch in {context}: expected {expected}, found {actual}")]
    InvalidDimensions {
        context: String,
        expected: usize,
        actual: usize,
    },

    /// Coordinate geometry is not recognized.
    #[error("unsupported coordinate system: {0}")]
    UnsupportedCoordinateSystem(String),

    /// File format, precision, or layout variant is not supported.
    #[error("unsupported format: {0}")]
    UnsupportedFormat(String),

    /// Physical unit scaling parameter is invalid.
    #[error("invalid unit scale: {0}")]
    InvalidUnitScale(&'static str),

    /// Error propagated from `hdf5-metno`.
    #[error("HDF5 error: {0}")]
    Hdf5(#[from] hdf5_metno::Error),

    /// Error propagated from `ndarray` reshaping.
    #[error("array shape error: {0}")]
    Shape(#[from] ndarray::ShapeError),
}

impl RheoError {
    pub(crate) fn io(path: impl AsRef<Path>, source: io::Error) -> Self {
        Self::Io {
            path: Some(path.as_ref().to_path_buf()),
            source,
        }
    }

    pub(crate) fn parse(path: impl AsRef<Path>, message: impl Into<String>) -> Self {
        Self::Parse {
            path: Some(path.as_ref().to_path_buf()),
            message: message.into(),
        }
    }

    pub(crate) fn parse_msg(message: impl Into<String>) -> Self {
        Self::Parse {
            path: None,
            message: message.into(),
        }
    }
}

impl From<io::Error> for RheoError {
    fn from(source: io::Error) -> Self {
        Self::Io { path: None, source }
    }
}

/// Convenience result alias for `rheo` operations.
pub type Result<T> = std::result::Result<T, RheoError>;
