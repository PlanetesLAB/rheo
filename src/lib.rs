//! Readers for `FARGO3D`, `Athena++`, and `RAMSES` (magneto-)hydrodynamical
//! simulation outputs.

#![doc(
    html_root_url = "https://docs.planeteslab.org/rheo/",
    html_logo_url = "https://raw.githubusercontent.com/PlanetesLAB/release-workflows/refs/heads/main/rustdoc-logo.jpg"
)]
#![allow(clippy::doc_markdown)]

pub mod athena;
pub mod error;
pub mod fargo3d;
pub mod ramses;
pub mod units;

pub use error::Result;
pub use error::RheoError;
pub use units::CoordinateSystem;
pub use units::UnitScale;
