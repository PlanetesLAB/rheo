pub enum AthenaError {
    MissingHeader,
    InvalidHeader,
    TimeColumnNotFound,
    ImproperDimension,
    MalformattedFile,
    GhostZonesDetected,
    GhostZonessWithRefinement,
    UnrecognizedCoordinates,
    SubSamplingNotSupportedWithGhostZones,
    BlockBoundariesNotAligned,
}

impl From<std::io::Error> for AthenaError {
    fn from(_: std::io::Error) -> Self {
        AthenaError::MalformattedFile
    }
}

pub type Result<T> = std::result::Result<T, AthenaError>;
